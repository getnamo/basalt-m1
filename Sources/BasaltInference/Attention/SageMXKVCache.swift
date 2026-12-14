import BasaltCore
import Foundation
import MLX
import MLXLMCommon

final class SageMXKVCache: KVCacheAttentionProtocol {
    enum Mode: Equatable, Sendable {
        case sagemx
        case moba(topBlocks: Int)
        case nsa(topBlocks: Int, window: Int)

        static func from(backend: AttentionBackend, topBlocks: Int, nsaWindow: Int) -> Mode? {
            switch backend {
            case .standard: nil
            case .sagemx: .sagemx
            case .moba: .moba(topBlocks: topBlocks)
            case .nsa: .nsa(topBlocks: topBlocks, window: nsaWindow)
            }
        }
    }

    static let blockTokens = 64
    static let minTokensForKernel = 64
    static let maxDenseSageMXHeadDim = 256

    let mode: Mode
    let base = KVCacheSimple()
    var centroids: MLXArray?
    var valueCentroids: MLXArray?
    var indexedBlocks = 0
    private(set) var kernelSteps = 0
    private(set) var observedHeadDim = 0
    private(set) var materializedForCaller = false

    var requiresAttentionThroughCache: Bool { true }

    init(mode: Mode) {
        self.mode = mode
    }

    static func replacingFullAttention(_ caches: [any KVCache], mode: Mode) -> [any KVCache] {
        caches.map { type(of: $0) == KVCacheSimple.self ? SageMXKVCache(mode: mode) : $0 }
    }

    static func probe(_ model: any LanguageModel, mode: Mode = .sagemx) throws -> (attendsThroughCache: Bool, headDim: Int) {
        let caches = replacingFullAttention(try model.newCache(parameters: nil), mode: mode)
        let probes = caches.compactMap { $0 as? SageMXKVCache }
        guard !probes.isEmpty, !model.usesLatentMLACache, LeJEPABackbone.ownsAllLayerCaches(model, caches: caches) else {
            return (false, 0)
        }
        _ = model(LMInput.Text(tokens: MLXArray([Int32(0)]).reshaped(1, 1)), cache: caches, state: nil)
        let maxDim = probes.map(\.observedHeadDim).max() ?? 0
        let attends = probes.allSatisfy { !$0.materializedForCaller }
        if case .sagemx = mode, maxDim > maxDenseSageMXHeadDim { return (false, maxDim) }
        return (attends, maxDim)
    }

    static func modelAttendsThroughCache(_ model: any LanguageModel, mode: Mode = .sagemx) throws -> Bool {
        try probe(model, mode: mode).attendsThroughCache
    }

    var offset: Int { base.offset }
    var maxSize: Int? { nil }
    var isTrimmable: Bool { true }

    func innerState() -> [MLXArray] {
        base.innerState() + [centroids, valueCentroids].compactMap { $0 }
    }

    var state: [MLXArray] {
        get { base.state }
        set { preconditionFailure("SageMXKVCache is never restored from a serialized prompt cache") }
    }

    var metaState: [String] {
        get {
            switch mode {
            case .sagemx: ["sagemx"]
            case .moba(let k): ["moba", String(k)]
            case .nsa(let k, let window): ["nsa", String(k), String(window)]
            }
        }
        set { preconditionFailure("SageMXKVCache is never restored from a serialized prompt cache") }
    }

    func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        materializedForCaller = true
        return base.update(keys: keys, values: values)
    }

    @discardableResult
    func trim(_ n: Int) -> Int {
        let removed = base.trim(n)
        let kept = min(indexedBlocks, offset / Self.blockTokens)
        if kept < indexedBlocks {
            centroids = kept == 0 ? nil : centroids?[0..., 0..., ..<kept]
            valueCentroids = kept == 0 ? nil : valueCentroids?[0..., 0..., ..<kept]
            indexedBlocks = kept
        }
        return removed
    }

    func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
        base.makeMask(n: n, windowSize: windowSize, returnArray: returnArray)
    }

    func copy() -> any KVCache {
        let copied = SageMXKVCache(mode: mode)
        if !base.state.isEmpty { copied.base.state = base.state }
        copied.centroids = centroids
        copied.valueCentroids = valueCentroids
        copied.indexedBlocks = indexedBlocks
        copied.kernelSteps = kernelSteps
        copied.materializedForCaller = materializedForCaller
        return copied
    }

    func updateAndAttend(
        queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        observedHeadDim = queries.dim(-1)
        let (k, v) = base.update(keys: keys, values: values)
        updateCentroidsForMode(keys: k, values: v)
        guard Self.supports(queries: queries, keys: k, mask: mask, mode: mode) else {
            return MLXFast.scaledDotProductAttention(queries: queries, keys: k, values: v, scale: scale, mask: mask)
        }
        return attendForMode(queries: queries, keys: k, values: v, scale: scale, mask: mask)
    }

    private func attendForMode(
        queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        switch mode {
        case .sagemx:
            guard keys.dim(2) >= Self.minTokensForKernel else {
                return MLXFast.scaledDotProductAttention(queries: queries, keys: keys, values: values, scale: scale, mask: mask)
            }
            kernelSteps += 1
            let isCausal = Self.isCausal(mask) && queries.dim(2) > 1
            let (kExp, vExp) = Self.expandGQA(k: keys, v: values, qHeads: queries.dim(1))
            return SageMXAttentionMetal.attention(
                q: queries, k: kExp, v: vExp,
                options: SageMXAttentionMetal.Options(scale: scale, causal: isCausal))
        case .moba(let topBlocks):
            guard queries.dim(2) == 1, topBlocks > 0, let centroids, indexedBlocks > topBlocks + 2 else {
                return MLXFast.scaledDotProductAttention(queries: queries, keys: keys, values: values, scale: scale, mask: mask)
            }
            kernelSteps += 1
            return mobaAttention(queries: queries, keys: keys, values: values, centroids: centroids, topBlocks: topBlocks, scale: scale)
        case .nsa(let topBlocks, let window):
            guard Self.canRunNSA(keys: keys, topBlocks: topBlocks, indexedBlocks: indexedBlocks) else {
                return MLXFast.scaledDotProductAttention(queries: queries, keys: keys, values: values, scale: scale, mask: mask)
            }
            kernelSteps += 1
            let isCausal = Self.isCausal(mask) && queries.dim(2) > 1
            let cfg = BlockSparseRoutingMetal.Config(
                blockSize: Self.blockTokens, topBlocks: topBlocks,
                slidingWindow: window, scale: scale, causal: isCausal)
            return nsaAttention(queries: queries, keys: keys, values: values, config: cfg)
        }
    }
}

extension SageMXKVCache {
    func updateCentroidsForMode(keys: MLXArray, values: MLXArray) {
        switch mode {
        case .sagemx: break
        case .moba: indexCentroids(keys)
        case .nsa: indexNSACentroids(keys: keys, values: values)
        }
    }

    func mobaAttention(
        queries: MLXArray, keys: MLXArray, values: MLXArray, centroids: MLXArray, topBlocks: Int, scale: Float
    ) -> MLXArray {
        let qHeads = queries.dim(1)
        let kvHeads = keys.dim(1)
        let group = qHeads / kvHeads
        let lastFull = indexedBlocks - 1
        let middleCount = max(0, lastFull - 1)
        let kSel = min(topBlocks, middleCount)
        let middleCentroids = centroids[0..., 0..., 1 ..< lastFull, 0...]
        let qGrouped = queries.asType(.float32).reshaped(1, kvHeads, group, queries.dim(3))
        let scores = matmul(qGrouped, middleCentroids.swappedAxes(-1, -2)).reshaped(qHeads, 1, middleCount)
        let picked = argPartition(-scores, kth: kSel - 1, axis: -1)[0..., 0..., ..<kSel].asType(.int32) + Int32(1)
        let hasTail = offset > indexedBlocks * Self.blockTokens
        var fixedIds: [Int32] = [0, Int32(lastFull)]
        if hasTail { fixedIds.append(Int32(indexedBlocks)) }
        let fixed = broadcast(MLXArray(fixedIds).reshaped(1, 1, fixedIds.count), to: [qHeads, 1, fixedIds.count])
        let selected = concatenated([fixed, picked], axis: -1)
        return BlockSparseRoutingMetal.sparseSelectedAttention(
            q: queries, k: keys, v: values, selectedBlocks: selected, blockSize: Self.blockTokens, scale: scale)
    }

    func indexCentroids(_ keys: MLXArray) {
        let complete = offset / Self.blockTokens
        guard complete > indexedBlocks else { return }
        let slice = keys[.ellipsis, (indexedBlocks * Self.blockTokens) ..< (complete * Self.blockTokens), 0...]
            .asType(.float32)
            .reshaped(keys.dim(0), keys.dim(1), complete - indexedBlocks, Self.blockTokens, keys.dim(3))
        let meanBlock = mean(slice, axis: 3)
        centroids = centroids.map { concatenated([$0, meanBlock], axis: 2) } ?? meanBlock
        indexedBlocks = complete
    }

    static func supports(
        queries: MLXArray, keys: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, mode: Mode = .sagemx
    ) -> Bool {
        if case .array = mask { return false }
        let d = queries.dim(-1)
        let maxDim = mode == .sagemx ? maxDenseSageMXHeadDim : BlockSparseRoutingMetal.maxHeadDim
        return queries.dim(0) == 1 && d.isMultiple(of: 32) && d <= maxDim
            && SageMXAttentionMetal.supportedDTypes.contains(queries.dtype)
            && queries.dim(1).isMultiple(of: max(1, keys.dim(1)))
    }

    static func isCausal(_ mask: MLXFast.ScaledDotProductAttentionMaskMode) -> Bool {
        if case .causal = mask { return true }
        return false
    }

    static func expandGQA(k: MLXArray, v: MLXArray, qHeads: Int) -> (MLXArray, MLXArray) {
        let kvHeads = k.dim(1)
        guard kvHeads < qHeads else { return (k, v) }
        let group = qHeads / kvHeads
        let shape = [k.dim(0), kvHeads, group, k.dim(2), k.dim(3)]
        let kExp = broadcast(k.expandedDimensions(axis: 2), to: shape).reshaped(k.dim(0), qHeads, k.dim(2), k.dim(3))
        let vExp = broadcast(v.expandedDimensions(axis: 2), to: shape).reshaped(v.dim(0), qHeads, v.dim(2), v.dim(3))
        return (kExp, vExp)
    }
}
