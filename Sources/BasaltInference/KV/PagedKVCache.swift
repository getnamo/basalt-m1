import Foundation
import MLX
import MLXLMCommon
import BasaltCore

final class PagedKVPool {
    typealias BlockID = KVBlockTable.BlockID
    typealias SequenceID = KVBlockTable.SequenceID

    struct SharedOrigin: Equatable, Hashable {
        let sourceID: UInt64
        let range: Range<Int>
    }

    enum ExportedBlock {
        case shared(origin: SharedOrigin, keys: MLXArray, values: MLXArray, length: Int)
        case owned(keys: MLXArray, values: MLXArray, length: Int)
    }

    private typealias Run = (segment: Int?, block: BlockID, range: Range<Int>)

    private(set) var table: KVBlockTable
    private var blocks: [BlockID: [MLXArray]] = [:]
    private var lent: [[MLXArray]] = []
    private var lentSources: [(id: UInt64, arrays: [MLXArray])] = []
    private var origins: [BlockID: (segment: Int, range: Range<Int>)] = [:]
    private(set) var copiedTokens = 0

    init(blockTokens: Int) {
        table = KVBlockTable(blockTokens: blockTokens)
    }

    var usage: PagedKVUsage {
        let bytesPerToken = blocks.values.first.map { block in block.reduce(0) { $0 + $1.nbytes / max(1, $1.dim(2)) } } ?? 0
        return PagedKVUsage(table.usage, copiedTokens: copiedTokens, bytesPerToken: bytesPerToken)
    }

    func open() -> SequenceID {
        table.open()
    }

    func fork(_ sequence: SequenceID) -> SequenceID {
        table.fork(sequence) ?? table.open()
    }

    func release(_ sequence: SequenceID) {
        forget(table.release(sequence))
    }

    func truncate(_ sequence: SequenceID, to tokens: Int) {
        forget(table.truncate(sequence, to: tokens))
    }

    func arrays(of sequence: SequenceID) -> [MLXArray] {
        table.blocks(of: sequence).flatMap { blocks[$0] ?? [] }
    }

    func operands(of sequence: SequenceID) -> [MLXArray] {
        let spans = runs(of: sequence)
        guard let first = spans.first, let parts = blocks[first.block]?.indices else { return [] }
        var gathered: [MLXArray] = []
        for part in parts {
            var pieces: [MLXArray] = []
            for span in spans {
                guard let source = span.segment.map({ lent[$0][part] }) ?? blocks[span.block]?[part] else { return [] }
                pieces.append(source.dim(2) == span.range.count ? source : source[.ellipsis, span.range, 0...])
            }
            gathered.append(pieces.count == 1 ? pieces[0] : concatenated(pieces, axis: 2))
        }
        return gathered
    }

    private func runs(of sequence: SequenceID) -> [Run] {
        let ids = table.blocks(of: sequence)
        let tail = table.tailTokens(of: sequence)
        var merged: [Run] = []
        for (index, id) in ids.enumerated() {
            let used = index == ids.count - 1 ? tail : table.blockTokens
            guard let origin = origins[id] else {
                merged.append((segment: nil, block: id, range: 0 ..< used))
                continue
            }
            let range = origin.range.lowerBound ..< origin.range.lowerBound + used
            if let last = merged.last, last.segment == origin.segment, last.range.upperBound == range.lowerBound {
                merged[merged.count - 1].range = last.range.lowerBound ..< range.upperBound
            } else {
                merged.append((segment: origin.segment, block: id, range: range))
            }
        }
        return merged
    }

    func exportBlocks(of sequence: SequenceID) -> [ExportedBlock] {
        let ids = table.blocks(of: sequence)
        let tail = table.tailTokens(of: sequence)
        var exported: [ExportedBlock] = []
        exported.reserveCapacity(ids.count)
        for (index, id) in ids.enumerated() {
            let used = index == ids.count - 1 ? tail : table.blockTokens
            if let origin = origins[id], origin.segment < lentSources.count {
                let source = lentSources[origin.segment]
                if source.arrays.count == 2 {
                    let range = origin.range.lowerBound ..< (origin.range.lowerBound + used)
                    exported.append(.shared(
                        origin: SharedOrigin(sourceID: source.id, range: range),
                        keys: source.arrays[0],
                        values: source.arrays[1],
                        length: used))
                    continue
                }
            }
            if let pair = blocks[id], pair.count == 2 {
                exported.append(.owned(keys: pair[0], values: pair[1], length: used))
            }
        }
        return exported
    }

    func borrow(
        _ segments: [[MLXArray]],
        sourceIDs: [UInt64]? = nil,
        backing: [[MLXArray]]? = nil,
        into sequence: SequenceID
    ) {
        let lengths = segments.map { $0.first?.dim(2) ?? 0 }
        let total = lengths.reduce(0, +)
        let base = lent.count
        lent += segments
        for index in segments.indices {
            let id: UInt64
            if let sourceIDs, index < sourceIDs.count {
                id = sourceIDs[index]
            } else {
                id = PromptCacheNode.allocateLayersID()
            }
            let raw = backing.flatMap { index < $0.count ? $0[index] : nil } ?? segments[index]
            lentSources.append((id: id, arrays: raw))
        }
        var position = 0
        while position < total {
            let range = position ..< min(total, position + table.blockTokens)
            let cuts = KVBlockTable.cuts(range, across: lengths)
            if cuts.count == 1, let block = table.borrow(range.count, into: sequence) {
                blocks[block] = segments[cuts[0].segment].map { $0[.ellipsis, cuts[0].range, 0...] }
                origins[block] = (base + cuts[0].segment, cuts[0].range)
            } else if let parts = cuts.first.map({ segments[$0.segment].indices }) {
                let straddling = parts.map { part in
                    concatenated(cuts.map { segments[$0.segment][part][.ellipsis, $0.range, 0...] }, axis: 2)
                }
                append(straddling, to: sequence)
                copiedTokens += range.count
            }
            position = range.upperBound
        }
    }

    func append(_ parts: [MLXArray], to sequence: SequenceID) {
        guard let count = parts.first?.dim(2), count > 0 else { return }
        let change = table.append(count, to: sequence)
        for write in change.writes {
            switch write {
            case .copy(let from, let to, let tokens):
                blocks[to] = blocks[from]?.map { Self.widened($0, used: tokens, to: table.blockTokens) }
                copiedTokens += tokens
            case .fill(let block, let offset, let source):
                let target = blocks[block] ?? parts.map { Self.room(like: $0, tokens: table.blockTokens) }
                for (array, part) in zip(target, parts) {
                    let incoming = source.count == count ? part : part[.ellipsis, source, 0...]
                    array[.ellipsis, offset ..< offset + source.count, 0...] = incoming
                }
                blocks[block] = target
            }
        }
        forget(change.freed)
    }

    private func forget(_ freed: [BlockID]) {
        for block in freed {
            blocks[block] = nil
            origins[block] = nil
        }
    }

    private static func widened(_ array: MLXArray, used: Int, to capacity: Int) -> MLXArray {
        concatenated([array[.ellipsis, ..<used, 0...], room(like: array, tokens: capacity - used)], axis: 2)
    }

    private static func room(like template: MLXArray, tokens: Int) -> MLXArray {
        var shape = template.shape
        shape[2] = tokens
        return MLXArray.zeros(shape, dtype: template.dtype)
    }
}

final class PagedKVCache: KVCache {
    let pool: PagedKVPool
    private let sequence: KVBlockTable.SequenceID

    init(blockTokens: Int = KVBlockTable.defaultBlockTokens) {
        pool = PagedKVPool(blockTokens: blockTokens)
        sequence = pool.open()
    }

    private init(sharing pool: PagedKVPool, sequence: KVBlockTable.SequenceID) {
        self.pool = pool
        self.sequence = sequence
    }

    var offset: Int { pool.table.tokens(of: sequence) }
    var maxSize: Int? { nil }
    var isTrimmable: Bool { true }

    func innerState() -> [MLXArray] { pool.arrays(of: sequence) }

    var state: [MLXArray] {
        get { pool.operands(of: sequence) }
        set {
            pool.truncate(sequence, to: 0)
            if newValue.count == 2 { pool.borrow([newValue], into: sequence) }
        }
    }

    var metaState: [String] {
        get { [] }
        set {}
    }

    func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
        guard n > 1 else { return .none }
        if returnArray || (windowSize.map { n > $0 } ?? false) {
            return .array(createCausalMask(n: n, offset: offset, windowSize: windowSize))
        }
        return .causal
    }

    func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        pool.append([keys, values], to: sequence)
        let all = pool.operands(of: sequence)
        guard all.count == 2 else { return (keys, values) }
        return (all[0], all[1])
    }

    @discardableResult
    func trim(_ n: Int) -> Int {
        let trimmed = min(offset, max(0, n))
        pool.truncate(sequence, to: offset - trimmed)
        return trimmed
    }

    func copy() -> any KVCache {
        PagedKVCache(sharing: pool, sequence: pool.fork(sequence))
    }

    func release() {
        pool.release(sequence)
    }

    func exportBlocks() -> [PagedKVPool.ExportedBlock] {
        pool.exportBlocks(of: sequence)
    }

    static func replacingFullAttention(_ caches: [any KVCache], blockTokens: Int = KVBlockTable.defaultBlockTokens) -> [any KVCache] {
        caches.map { type(of: $0) == KVCacheSimple.self ? PagedKVCache(blockTokens: blockTokens) : $0 }
    }

    static func borrowing(_ path: [PromptCacheTree.Step], layer: Int, blockTokens: Int) -> PagedKVCache? {
        guard !path.isEmpty, path.allSatisfy({ $0.node.layers.indices.contains(layer) && $0.node.layers[layer].count == 2 }) else { return nil }
        let cache = PagedKVCache(blockTokens: blockTokens)
        let segments = path.map { step in step.node.layers[layer].map { $0[.ellipsis, ..<step.used, 0...] } }
        let sourceIDs = path.map(\.node.layersID)
        let backing = path.map { $0.node.layers[layer] }
        cache.pool.borrow(segments, sourceIDs: sourceIDs, backing: backing, into: cache.sequence)
        return cache
    }

    static func summarizeUsage(of layers: [any KVCache]) -> PagedKVUsage? {
        let pools = layers.compactMap { ($0 as? PagedKVCache)?.pool }
        guard !pools.isEmpty else { return nil }
        var usage = PagedKVUsage()
        usage.requests = 1
        for pool in pools { usage.add(pool.usage) }
        return usage
    }
}

extension PromptCacheTree {
    mutating func notePaged(_ layers: [any KVCache]) {
        guard let usage = PagedKVCache.summarizeUsage(of: layers) else { return }
        pagedKV.add(usage)
    }
}
