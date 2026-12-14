import Foundation
import Testing
@testable import BasaltCore

struct PagedSimulation {
    typealias BlockID = KVBlockTable.BlockID
    typealias SequenceID = KVBlockTable.SequenceID

    var table: KVBlockTable
    var storage: [BlockID: [Int]] = [:]
    var lent: Set<BlockID> = []
    var expected: [SequenceID: [Int]] = [:]
    var stamp = 0

    init(blockTokens: Int) {
        table = KVBlockTable(blockTokens: blockTokens)
    }

    mutating func stamps(_ count: Int) -> [Int] {
        guard count > 0 else { return [] }
        let values = Array(stamp + 1 ... stamp + count)
        stamp += count
        return values
    }

    mutating func open(borrowing tokens: Int = 0) -> SequenceID {
        let sequence = table.open()
        expected[sequence] = []
        var left = tokens
        while left > 0 {
            let values = stamps(min(left, table.blockTokens))
            guard let block = table.borrow(values.count, into: sequence) else {
                Issue.record("a block-aligned sequence refused to borrow \(values.count) tokens")
                break
            }
            storage[block] = values
            lent.insert(block)
            expected[sequence, default: []] += values
            left -= values.count
        }
        return sequence
    }

    mutating func append(_ count: Int, to sequence: SequenceID) {
        let values = stamps(count)
        let change = table.append(count, to: sequence)
        for write in change.writes {
            switch write {
            case .copy(let from, let to, let tokens):
                storage[to] = Array((storage[from] ?? []).prefix(tokens)) + [Int](repeating: 0, count: table.blockTokens - tokens)
            case .fill(let block, let offset, let source):
                let owned = table.isWritable(block) && !lent.contains(block)
                #expect(owned, "a write landed in a block another holder still reads")
                var content = storage[block] ?? [Int](repeating: 0, count: table.blockTokens)
                content.replaceSubrange(offset ..< offset + source.count, with: values[source])
                storage[block] = content
            }
        }
        forget(change.freed)
        expected[sequence, default: []] += values
    }

    mutating func fork(_ sequence: SequenceID) {
        guard let copy = table.fork(sequence) else { return }
        expected[copy] = expected[sequence]
    }

    mutating func truncate(_ sequence: SequenceID, to tokens: Int) {
        forget(table.truncate(sequence, to: tokens))
        expected[sequence] = Array((expected[sequence] ?? []).prefix(tokens))
    }

    mutating func release(_ sequence: SequenceID) {
        forget(table.release(sequence))
        expected[sequence] = nil
    }

    mutating func forget(_ freed: [BlockID]) {
        for block in freed {
            storage[block] = nil
            lent.remove(block)
        }
    }

    func content(of sequence: SequenceID) -> [Int] {
        let blocks = table.blocks(of: sequence)
        var content: [Int] = []
        for (index, block) in blocks.enumerated() {
            let used = index == blocks.count - 1 ? table.tailTokens(of: sequence) : table.blockTokens
            content += (storage[block] ?? []).prefix(used)
        }
        return content
    }

    mutating func step(using generator: inout SplitMix64) {
        let live = expected.keys.sorted()
        let pick = live.randomElement(using: &generator)
        switch (Int.random(in: 0 ..< 10, using: &generator), pick) {
        case (0, _) where live.count < 6:
            _ = open(borrowing: Int.random(in: 0 ... 3 * table.blockTokens, using: &generator))
        case (1, let sequence?) where live.count < 6:
            fork(sequence)
        case (2, let sequence?):
            truncate(sequence, to: Int.random(in: 0 ... table.tokens(of: sequence), using: &generator))
        case (3, let sequence?) where live.count > 3:
            release(sequence)
        case (_, let sequence?):
            append(Int.random(in: 1 ... 2 * table.blockTokens + 1, using: &generator), to: sequence)
        case (_, nil):
            _ = open()
        }
    }
}

@Suite("KVBlockTable: fixed-size KV blocks with reference counts, copy-on-write of a shared tail block, release and accounting (#999 P1)")
struct KVBlockTableTests {
    @Test("Ten tokens appended to an empty sequence of 4-token blocks fill three blocks in order, and the next append tops up the half-full tail before it opens a new block")
    func appendFillsBlocksInOrder() {
        var table = KVBlockTable(blockTokens: 4)
        let sequence = table.open()
        let first = table.append(10, to: sequence)
        #expect(first.writes == [.fill(block: 0, at: 0, source: 0 ..< 4), .fill(block: 1, at: 0, source: 4 ..< 8), .fill(block: 2, at: 0, source: 8 ..< 10)])
        #expect(first.freed.isEmpty)
        #expect(table.tokens(of: sequence) == 10 && table.tailTokens(of: sequence) == 2)
        let second = table.append(3, to: sequence)
        #expect(second.writes == [.fill(block: 2, at: 2, source: 0 ..< 2), .fill(block: 3, at: 0, source: 2 ..< 3)])
        #expect(table.blocks(of: sequence) == [0, 1, 2, 3])
        #expect(table.usage == KVBlockTable.Usage(blocks: 4, sharedBlocks: 0, sharedTokens: 0, privateTokens: 13, capacityTokens: 16))
        #expect(table.checkInvariants() == [])
    }

    @Test("A sequence that appends after a borrowed prefix copies only the partial tail block: the full borrowed blocks stay shared and the borrowed tail is given back")
    func borrowedTailIsCopiedOnWrite() {
        var table = KVBlockTable(blockTokens: 4)
        let sequence = table.open()
        let borrowed = [4, 4, 2].map { table.borrow($0, into: sequence) }
        let refused = table.borrow(1, into: sequence)
        #expect(borrowed == [0, 1, 2])
        #expect(refused == nil)
        #expect(table.usage == KVBlockTable.Usage(blocks: 3, sharedBlocks: 3, sharedTokens: 10, privateTokens: 0, capacityTokens: 10))
        let change = table.append(1, to: sequence)
        #expect(change.writes == [.copy(from: 2, to: 3, tokens: 2), .fill(block: 3, at: 2, source: 0 ..< 1)])
        #expect(change.freed == [2])
        #expect(table.blocks(of: sequence) == [0, 1, 3])
        #expect(!table.isWritable(0) && !table.isWritable(1) && table.isWritable(3))
        #expect(table.usage == KVBlockTable.Usage(blocks: 3, sharedBlocks: 2, sharedTokens: 8, privateTokens: 3, capacityTokens: 12))
        #expect(table.usage.fragmentation == 1 - 11.0 / 12.0)
        let next = table.append(2, to: sequence)
        #expect(next.writes == [.fill(block: 3, at: 3, source: 0 ..< 1), .fill(block: 2, at: 0, source: 1 ..< 2)])
        #expect(table.checkInvariants() == [])
    }

    @Test("Borrowing refuses an empty or oversized block, a partial tail and an unknown sequence")
    func borrowRefusals() {
        var table = KVBlockTable(blockTokens: 4)
        let sequence = table.open()
        let empty = table.borrow(0, into: sequence)
        let oversized = table.borrow(5, into: sequence)
        let unknown = table.borrow(4, into: KVBlockTable.SequenceID(rawValue: 99))
        _ = table.append(1, to: sequence)
        let afterPartialTail = table.borrow(4, into: sequence)
        #expect(empty == nil && oversized == nil && unknown == nil && afterPartialTail == nil)
        #expect(table.usage.blocks == 1)
        #expect(table.checkInvariants() == [])
    }

    @Test("Two forks share every block; the first to append copies the partial tail, the second then owns the old tail and writes in place, and the full block stays shared")
    func forkCopiesTheTailOnce() throws {
        var table = KVBlockTable(blockTokens: 4)
        let first = table.open()
        _ = table.append(6, to: first)
        let forked = table.fork(first)
        let second = try #require(forked)
        #expect(table.usage.sharedBlocks == 2 && table.usage.sharedTokens == 6)
        let copied = table.append(1, to: first)
        #expect(copied.writes == [.copy(from: 1, to: 2, tokens: 2), .fill(block: 2, at: 2, source: 0 ..< 1)])
        #expect(copied.freed.isEmpty)
        let inPlace = table.append(1, to: second)
        #expect(inPlace.writes == [.fill(block: 1, at: 2, source: 0 ..< 1)])
        #expect(table.blocks(of: first) == [0, 2] && table.blocks(of: second) == [0, 1])
        #expect(!table.isWritable(0))
        #expect(table.usage == KVBlockTable.Usage(blocks: 3, sharedBlocks: 1, sharedTokens: 4, privateTokens: 6, capacityTokens: 12))
        #expect(table.checkInvariants() == [])
    }

    @Test("Truncating frees the blocks past the new length, keeps a partial tail writable in place, and releasing the last holder frees the rest for reuse")
    func truncateAndRelease() {
        var table = KVBlockTable(blockTokens: 4)
        let sequence = table.open()
        _ = table.append(10, to: sequence)
        let sameLength = table.truncate(sequence, to: 10)
        let shortened = table.truncate(sequence, to: 3)
        let topUp = table.append(1, to: sequence)
        let fork = table.fork(sequence)
        let whileShared = table.truncate(sequence, to: 0)
        let lastHolder = fork.map { table.release($0) }
        let emptied = table.release(sequence)
        let again = table.release(sequence)
        #expect(sameLength.isEmpty)
        #expect(shortened == [1, 2])
        #expect(topUp.writes == [.fill(block: 0, at: 3, source: 0 ..< 1)])
        #expect(whileShared.isEmpty)
        #expect(lastHolder == [0])
        #expect(emptied.isEmpty && again.isEmpty)
        #expect(table.usage == KVBlockTable.Usage())
        #expect(Set(table.free) == [0, 1, 2])
        #expect(table.checkInvariants() == [])
    }

    @Test("A block range is cut along the segments it crosses, in segment-local positions")
    func cutsAcrossSegments() {
        typealias Cut = KVBlockTable.Cut
        #expect(KVBlockTable.cuts(0 ..< 4, across: [6, 6]) == [Cut(segment: 0, range: 0 ..< 4)])
        #expect(KVBlockTable.cuts(4 ..< 8, across: [6, 6]) == [Cut(segment: 0, range: 4 ..< 6), Cut(segment: 1, range: 0 ..< 2)])
        #expect(KVBlockTable.cuts(8 ..< 12, across: [6, 0, 6]) == [Cut(segment: 2, range: 2 ..< 6)])
        #expect(KVBlockTable.cuts(12 ..< 16, across: [6, 6]).isEmpty)
    }

    @Test("Byte accounting scales the table's token counts by the layer's bytes per token and sums over layers")
    func usageInBytes() {
        var table = KVBlockTable(blockTokens: 4)
        let sequence = table.open()
        _ = [4, 2].map { table.borrow($0, into: sequence) }
        _ = table.append(3, to: sequence)
        var total = PagedKVUsage(table.usage, copiedTokens: 2, bytesPerToken: 64)
        #expect(total.sharedBytes == ByteCount(256) && total.privateBytes == ByteCount(320) && total.copiedBytes == ByteCount(128))
        #expect(total.capacityBytes == ByteCount(768) && total.blocks == 3 && total.sharedBlocks == 1)
        #expect(total.fragmentation == 0.25)
        total.add(total)
        #expect(total.sharedBytes == ByteCount(512) && total.blocks == 6 && total.fragmentation == 0.25)
        #expect(PagedKVUsage().fragmentation == 0)
    }

    @Test("Random opens, borrows, appends, forks, truncations and releases keep every sequence's tokens intact, never write into a block another holder reads, and leak no block",
          arguments: [1, 3, 4, 16], [UInt64(1), 2, 3])
    func randomJoinsAndLeaves(blockTokens: Int, seed: UInt64) {
        var generator = SplitMix64(seed: seed &* 7919 &+ UInt64(blockTokens))
        var simulation = PagedSimulation(blockTokens: blockTokens)
        for _ in 0 ..< 400 {
            simulation.step(using: &generator)
            #expect(simulation.table.checkInvariants() == [])
            for (sequence, tokens) in simulation.expected {
                #expect(simulation.content(of: sequence) == tokens)
            }
        }
        #expect(Set(simulation.storage.keys).count == simulation.table.usage.blocks)
        for sequence in simulation.expected.keys.sorted() { simulation.release(sequence) }
        #expect(simulation.table.usage == KVBlockTable.Usage())
        #expect(simulation.storage.isEmpty)
        #expect(simulation.table.checkInvariants() == [])
    }
}
