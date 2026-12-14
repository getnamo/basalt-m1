import Foundation
import MLX
import MLXLMCommon

protocol RingPartialTransport {
    func gathered(_ local: [RingAttentionCore.Partial]) -> [RingAttentionCore.Partial]
    func reportFailure(_ reason: String)
}

extension RingPartialTransport {
    func reportFailure(_ reason: String) {}
}

struct InProcessRingTransport: RingPartialTransport {
    func gathered(_ local: [RingAttentionCore.Partial]) -> [RingAttentionCore.Partial] { local }
}

final class ShardedKVCache: KVCacheAttentionProtocol {
    let shardCount: Int
    let transport: any RingPartialTransport
    private var shards: [KVCacheSimple]
    private var planner: RingShardPlanner?
    private(set) var materializedForCaller = false
    private(set) var mergedSteps = 0
    private(set) var denseSteps = 0

    var requiresAttentionThroughCache: Bool { true }
    var localRank: Int? { planner?.localRank }
    var localShardBytes: Int { shards.flatMap { $0.innerState() }.reduce(0) { $0 + $1.nbytes } }

    init(shards: Int, localRank: Int? = nil, transport: any RingPartialTransport = InProcessRingTransport()) {
        precondition(shards >= 1, "a ring has at least one shard")
        shardCount = shards
        self.transport = transport
        if let localRank {
            self.planner = RingShardPlanner(shardCount: shards, localRank: localRank)
            self.shards = [KVCacheSimple()]
        } else {
            self.planner = nil
            self.shards = (0 ..< shards).map { _ in KVCacheSimple() }
        }
    }

    static func replacingFullAttention(
        _ caches: [any KVCache], shards: Int, localRank: Int? = nil, transport: any RingPartialTransport = InProcessRingTransport()
    ) -> [any KVCache] {
        caches.map { cache -> any KVCache in
            guard type(of: cache) == KVCacheSimple.self else { return cache }
            let sharded = ShardedKVCache(shards: shards, localRank: localRank, transport: transport)
            if localRank == nil { sharded.state = cache.state }
            return sharded
        }
    }

    static func modelAttendsThroughShards(_ model: any LanguageModel) throws -> Bool {
        let caches = replacingFullAttention(try model.newCache(parameters: nil), shards: 2)
        let sharded = caches.compactMap { $0 as? ShardedKVCache }
        let nonSharded = caches.filter { !($0 is ShardedKVCache) }
        guard !sharded.isEmpty, nonSharded.allSatisfy(\.isSnapshotOnly), !model.usesLatentMLACache else { return false }
        let blocks = LeJEPABackbone.transformerBlocks(of: model)
        guard blocks.isEmpty || caches.count == blocks.count else { return false }
        _ = model(LMInput.Text(tokens: MLXArray([Int32(0)]).reshaped(1, 1)), cache: caches, state: nil)
        return sharded.allSatisfy { !$0.materializedForCaller && $0.offset == 1 && $0.mergedSteps == 1 }
    }

    var offset: Int { planner?.total ?? shards.reduce(0) { $0 + $1.offset } }
    var maxSize: Int? { nil }
    var isTrimmable: Bool { true }
    var shardSizes: [Int] { planner?.counts ?? shards.map(\.offset) }

    func innerState() -> [MLXArray] { shards.flatMap { $0.innerState() } }

    var state: [MLXArray] {
        get {
            let held = shards.filter { $0.offset > 0 }.map(\.state)
            guard let first = held.first else { return [] }
            return held.count == 1 ? first : first.indices.map { part in concatenated(held.map { $0[part] }, axis: 2) }
        }
        set { adopt(newValue) }
    }

    var metaState: [String] {
        get { [""] }
        set { precondition(newValue == [""], "ShardedKVCache keeps the stock KV cache's empty meta state") }
    }

    func updateAndAttend(
        queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        if planner != nil {
            return updateAndAttendDistributed(queries: queries, keys: keys, values: values, scale: scale, mask: mask)
        }
        append(keys: keys, values: values)
        let total = offset
        guard RingAttentionCore.covers(mask, keys: total) else {
            denseSteps += 1
            let whole = state
            return MLXFast.scaledDotProductAttention(queries: queries, keys: whole[0], values: whole[1], scale: scale, mask: mask)
        }
        var partials: [RingAttentionCore.Partial] = []
        var start = 0
        for shard in shards where shard.offset > 0 {
            let range = start ..< (start + shard.offset)
            start = range.upperBound
            let held = shard.state
            partials.append(RingAttentionCore.partial(
                queries: queries, keys: held[0], values: held[1], scale: scale,
                mask: RingAttentionCore.shardMask(mask, queries: queries.dim(2), shard: range, total: total)))
        }
        mergedSteps += 1
        return RingAttentionCore.merge(transport.gathered(partials)).output
    }

    func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        materializedForCaller = true
        if let slice = planner?.append(length: keys.dim(2)) {
            _ = shards[0].update(keys: keys[.ellipsis, slice, 0...], values: values[.ellipsis, slice, 0...])
        } else if planner == nil {
            append(keys: keys, values: values)
        }
        let whole = state
        return (whole[0], whole[1])
    }

    @discardableResult
    func trim(_ n: Int) -> Int {
        if var distributed = planner {
            let (trimmed, dropped) = distributed.trim(n)
            planner = distributed
            if dropped > 0 { _ = shards[0].trim(dropped) }
            return trimmed
        }
        let trimmed = max(0, min(n, offset))
        var remaining = trimmed
        for shard in shards.reversed() where remaining > 0 {
            remaining -= shard.trim(remaining)
        }
        return trimmed
    }

    func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
        if n == 1 { return .none }
        guard returnArray || windowSize.map({ n > $0 }) == true else { return .causal }
        return .array(createCausalMask(n: n, offset: offset, windowSize: windowSize))
    }

    func copy() -> any KVCache {
        let copied = ShardedKVCache(shards: shardCount, localRank: planner?.localRank, transport: transport)
        copied.planner = planner
        copied.shards = shards.map { shard in
            guard let duplicate = shard.copy() as? KVCacheSimple else {
                preconditionFailure("KVCacheSimple copies to its own type")
            }
            return duplicate
        }
        (copied.materializedForCaller, copied.mergedSteps, copied.denseSteps) = (materializedForCaller, mergedSteps, denseSteps)
        return copied
    }

    private func updateAndAttendDistributed(
        queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        if let slice = planner?.append(length: keys.dim(2)) {
            _ = shards[0].update(keys: keys[.ellipsis, slice, 0...], values: values[.ellipsis, slice, 0...])
        }
        let total = offset
        guard RingAttentionCore.covers(mask, keys: total) else {
            transport.reportFailure("distributed Ring Attention received a non-covering attention mask for \(total) cached keys")
            return RingAttentionCore.emptyPartial(
                batch: queries.dim(0), heads: queries.dim(1), rows: queries.dim(2), valueDim: values.dim(3), dtype: values.dtype
            ).output
        }
        let local: RingAttentionCore.Partial
        if shards[0].offset > 0, let ranges = planner?.localRanges {
            let held = shards[0].state
            let localMask = RingAttentionCore.shardMask(mask, queries: queries.dim(2), ranges: ranges, total: total)
            local = RingAttentionCore.partial(queries: queries, keys: held[0], values: held[1], scale: scale, mask: localMask)
        } else {
            local = RingAttentionCore.emptyPartial(
                batch: queries.dim(0), heads: queries.dim(1), rows: queries.dim(2), valueDim: values.dim(3), dtype: values.dtype)
        }
        mergedSteps += 1
        return RingAttentionCore.merge(transport.gathered([local])).output
    }

    private func append(keys: MLXArray, values: MLXArray) {
        _ = shards[shardCount - 1].update(keys: keys, values: values)
        if keys.dim(2) > 1 { adopt(state) }
    }

    private func adopt(_ whole: [MLXArray]) {
        if planner != nil {
            planner?.reset()
            shards = [KVCacheSimple()]
            return
        }
        shards = (0 ..< shardCount).map { _ in KVCacheSimple() }
        guard whole.count == 2, whole[0].dim(2) > 0 else { return }
        for (shard, range) in zip(shards, RingAttentionCore.split(whole[0].dim(2), into: shardCount)) where !range.isEmpty {
            shard.state = [whole[0][.ellipsis, range, 0...], whole[1][.ellipsis, range, 0...]]
        }
    }
}

extension ShardedKVCache {
    static func fullAttentionSummary(_ caches: [any KVCache]) -> (layers: Int, localTokens: Int, totalTokens: Int, localBytes: Int) {
        let sharded = caches.compactMap { $0 as? ShardedKVCache }
        guard let first = sharded.first else { return (0, 0, 0, 0) }
        let localTokens = first.localRank.map { first.shardSizes[$0] } ?? first.offset
        let localBytes = sharded.reduce(0) { $0 + $1.localShardBytes }
        return (sharded.count, localTokens, first.offset, localBytes)
    }
}
