import Foundation

public enum KVBlockUnit {}
public enum KVSequenceUnit {}

public struct KVBlockTable: Sendable, Equatable {
    public typealias BlockID = Tagged<KVBlockUnit, Int>
    public typealias SequenceID = Tagged<KVSequenceUnit, Int>

    public static let defaultBlockTokens = 256

    public enum Write: Sendable, Equatable {
        case copy(from: BlockID, to: BlockID, tokens: Int)
        case fill(block: BlockID, at: Int, source: Range<Int>)
    }

    public struct Change: Sendable, Equatable {
        public var writes: [Write] = []
        public var freed: [BlockID] = []
    }

    public struct Usage: Sendable, Equatable {
        public var blocks = 0
        public var sharedBlocks = 0
        public var sharedTokens = 0
        public var privateTokens = 0
        public var capacityTokens = 0

        public var fragmentation: Double {
            capacityTokens == 0 ? 0 : 1 - Double(sharedTokens + privateTokens) / Double(capacityTokens)
        }
    }

    public struct Cut: Sendable, Equatable {
        public let segment: Int
        public let range: Range<Int>
    }

    struct Entry: Sendable, Equatable {
        var blocks: [BlockID] = []
        var tokens = 0
    }

    public let blockTokens: Int
    private(set) var references: [Int] = []
    private(set) var borrowed: [Bool] = []
    private(set) var free: [BlockID] = []
    private(set) var sequences: [SequenceID: Entry] = [:]
    private var issued = 0

    public init(blockTokens: Int = KVBlockTable.defaultBlockTokens) {
        self.blockTokens = max(1, blockTokens)
    }

    public func tokens(of sequence: SequenceID) -> Int {
        sequences[sequence]?.tokens ?? 0
    }

    public func blocks(of sequence: SequenceID) -> [BlockID] {
        sequences[sequence]?.blocks ?? []
    }

    public func tailTokens(of sequence: SequenceID) -> Int {
        guard let entry = sequences[sequence], !entry.blocks.isEmpty else { return 0 }
        return entry.tokens - (entry.blocks.count - 1) * blockTokens
    }

    public func isWritable(_ block: BlockID) -> Bool {
        references.indices.contains(block.rawValue) && references[block.rawValue] == 1 && !borrowed[block.rawValue]
    }

    public mutating func open() -> SequenceID {
        issued += 1
        let sequence = SequenceID(rawValue: issued)
        sequences[sequence] = Entry()
        return sequence
    }

    public mutating func fork(_ sequence: SequenceID) -> SequenceID? {
        guard let entry = sequences[sequence] else { return nil }
        for block in entry.blocks { references[block.rawValue] += 1 }
        issued += 1
        let copy = SequenceID(rawValue: issued)
        sequences[copy] = entry
        return copy
    }

    public mutating func borrow(_ tokens: Int, into sequence: SequenceID) -> BlockID? {
        guard var entry = sequences[sequence], tokens >= 1, tokens <= blockTokens,
              entry.tokens == entry.blocks.count * blockTokens
        else { return nil }
        let block = allocate(borrowed: true)
        entry.blocks.append(block)
        entry.tokens += tokens
        sequences[sequence] = entry
        return block
    }

    public mutating func attachShared(_ block: BlockID, tokens: Int, to sequence: SequenceID) -> Bool {
        guard var entry = sequences[sequence],
              tokens >= 1, tokens <= blockTokens,
              entry.tokens == entry.blocks.count * blockTokens,
              references.indices.contains(block.rawValue),
              references[block.rawValue] > 0,
              !entry.blocks.contains(block)
        else { return false }
        references[block.rawValue] += 1
        entry.blocks.append(block)
        entry.tokens += tokens
        sequences[sequence] = entry
        return true
    }

    public mutating func append(_ count: Int, to sequence: SequenceID) -> Change {
        guard var entry = sequences[sequence], count > 0 else { return Change() }
        var change = Change()
        var written = 0
        if let tail = entry.blocks.last, entry.tokens < entry.blocks.count * blockTokens {
            let used = entry.tokens - (entry.blocks.count - 1) * blockTokens
            var target = tail
            if !isWritable(tail) {
                target = allocate()
                entry.blocks[entry.blocks.count - 1] = target
                change.writes.append(.copy(from: tail, to: target, tokens: used))
                drop(tail, into: &change.freed)
            }
            written = min(count, blockTokens - used)
            change.writes.append(.fill(block: target, at: used, source: 0 ..< written))
        }
        while written < count {
            let taken = min(count - written, blockTokens)
            let block = allocate()
            entry.blocks.append(block)
            change.writes.append(.fill(block: block, at: 0, source: written ..< written + taken))
            written += taken
        }
        entry.tokens += count
        sequences[sequence] = entry
        free.append(contentsOf: change.freed)
        return change
    }

    public mutating func truncate(_ sequence: SequenceID, to tokens: Int) -> [BlockID] {
        guard var entry = sequences[sequence], tokens >= 0, tokens < entry.tokens else { return [] }
        let kept = (tokens + blockTokens - 1) / blockTokens
        var freed: [BlockID] = []
        for block in entry.blocks[kept...] { drop(block, into: &freed) }
        entry.blocks.removeSubrange(kept...)
        entry.tokens = tokens
        sequences[sequence] = entry
        free.append(contentsOf: freed)
        return freed
    }

    public mutating func release(_ sequence: SequenceID) -> [BlockID] {
        guard let entry = sequences.removeValue(forKey: sequence) else { return [] }
        var freed: [BlockID] = []
        for block in entry.blocks { drop(block, into: &freed) }
        free.append(contentsOf: freed)
        return freed
    }

    private mutating func allocate(borrowed lent: Bool = false) -> BlockID {
        if let block = free.popLast() {
            references[block.rawValue] = 1
            borrowed[block.rawValue] = lent
            return block
        }
        references.append(1)
        borrowed.append(lent)
        return BlockID(rawValue: references.count - 1)
    }

    private mutating func drop(_ block: BlockID, into freed: inout [BlockID]) {
        references[block.rawValue] -= 1
        guard references[block.rawValue] == 0 else { return }
        borrowed[block.rawValue] = false
        freed.append(block)
    }
}

extension KVBlockTable {
    public var usage: Usage {
        var stored = [Int](repeating: 0, count: references.count)
        for entry in sequences.values {
            for (index, block) in entry.blocks.enumerated() {
                stored[block.rawValue] = max(stored[block.rawValue], min(blockTokens, entry.tokens - index * blockTokens))
            }
        }
        var usage = Usage()
        for (block, count) in references.enumerated() where count > 0 {
            let shared = count > 1 || borrowed[block]
            usage.blocks += 1
            usage.sharedBlocks += shared ? 1 : 0
            usage.sharedTokens += shared ? stored[block] : 0
            usage.privateTokens += shared ? 0 : stored[block]
            usage.capacityTokens += borrowed[block] ? stored[block] : blockTokens
        }
        return usage
    }

    public static func cuts(_ range: Range<Int>, across lengths: [Int]) -> [Cut] {
        var cuts: [Cut] = []
        var start = 0
        for (segment, length) in lengths.enumerated() {
            let lower = max(range.lowerBound, start)
            let upper = min(range.upperBound, start + length)
            if lower < upper { cuts.append(Cut(segment: segment, range: lower - start ..< upper - start)) }
            start += length
        }
        return cuts
    }

    public func checkInvariants() -> [String] {
        var problems: [String] = []
        var listed = [Int](repeating: 0, count: references.count)
        for (sequence, entry) in sequences {
            if entry.blocks.count != (entry.tokens + blockTokens - 1) / blockTokens {
                problems.append("sequence \(sequence) lists \(entry.blocks.count) blocks for \(entry.tokens) tokens")
            }
            if Set(entry.blocks).count != entry.blocks.count { problems.append("sequence \(sequence) lists a block twice") }
            for block in entry.blocks {
                guard listed.indices.contains(block.rawValue) else {
                    problems.append("sequence \(sequence) lists block \(block), which was never allocated")
                    continue
                }
                listed[block.rawValue] += 1
            }
        }
        let idle = Set(free)
        if idle.count != free.count { problems.append("the free list names a block twice") }
        for (block, count) in references.enumerated() {
            if count != listed[block] { problems.append("block \(block) counts \(count) references but \(listed[block]) sequences list it") }
            if (count == 0) != idle.contains(BlockID(rawValue: block)) {
                problems.append("block \(block) with \(count) references is \(count == 0 ? "missing from" : "on") the free list")
            }
            if count == 0, borrowed[block] { problems.append("free block \(block) is still marked borrowed") }
        }
        return problems
    }
}

public struct PagedKVUsage: Sendable, Equatable {
    public var requests = 0
    public var blocks = 0
    public var sharedBlocks = 0
    public var sharedBytes = ByteCount.zero
    public var privateBytes = ByteCount.zero
    public var copiedBytes = ByteCount.zero
    public var capacityBytes = ByteCount.zero

    public var fragmentation: Double {
        capacityBytes == .zero ? 0 : 1 - Double((sharedBytes + privateBytes).rawValue) / Double(capacityBytes.rawValue)
    }

    public init() {}

    public init(_ usage: KVBlockTable.Usage, copiedTokens: Int, bytesPerToken: Int) {
        let bytes = { (tokens: Int) in ByteCount(rawValue: Int64(tokens) * Int64(bytesPerToken)) }
        blocks = usage.blocks
        sharedBlocks = usage.sharedBlocks
        sharedBytes = bytes(usage.sharedTokens)
        privateBytes = bytes(usage.privateTokens)
        copiedBytes = bytes(copiedTokens)
        capacityBytes = bytes(usage.capacityTokens)
    }

    public mutating func add(_ other: PagedKVUsage) {
        requests += other.requests
        blocks += other.blocks
        sharedBlocks += other.sharedBlocks
        sharedBytes += other.sharedBytes
        privateBytes += other.privateBytes
        copiedBytes += other.copiedBytes
        capacityBytes += other.capacityBytes
    }
}
