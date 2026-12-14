import Foundation
import MLX
import MLXLMCommon

struct FusedPrefillD512Plan: Sendable, Equatable {
    let layerIndices: Set<Int>
    let coversAllD512Layers: Bool

    static func detect(
        config: [String: Any]?,
        nax: Bool = PrefillAttentionScratch.deviceHasNAX,
        optIn: Bool = FusedPrefillD512Kernel.isEnabled
    ) -> Self? {
        guard FusedPrefillD512Kernel.shouldFuseRuntime(nax: nax, optIn: optIn) else { return nil }
        let text = config?["text_config"] as? [String: Any] ?? config ?? [:]
        guard let hiddenLayers = text["num_hidden_layers"] as? Int, hiddenLayers > 0 else {
            return nil
        }
        let globalHeadDim = text["global_head_dim"] as? Int
        let headDim = text["head_dim"] as? Int
        let target = FusedPrefillD512Kernel.headDim
        let fullDim = globalHeadDim ?? headDim
        guard fullDim == target else { return nil }

        let types = layerTypes(in: text, hiddenLayers: hiddenLayers, hasGlobal: globalHeadDim != nil)
        let sharedCount = max(0, min(hiddenLayers, (text["num_kv_shared_layers"] as? Int) ?? 0))
        let owningCount = hiddenLayers - sharedCount
        guard owningCount > 0 else { return nil }

        var candidates = (0 ..< owningCount).filter { types[$0] == "full_attention" }
        let hasSharedFullD512 = sharedCount > 0 && (owningCount ..< hiddenLayers).contains {
            types[$0] == "full_attention"
        }
        if hasSharedFullD512, let donor = candidates.indices.last {
            candidates.remove(at: donor)
        }
        guard !candidates.isEmpty else { return nil }

        let hasNonFullD512 = headDim == target && types.contains { $0 != "full_attention" }
        let allFused = !hasSharedFullD512
            && !hasNonFullD512
            && otherDimsAreFused(config: config, text: text, dims: [headDim, globalHeadDim].compactMap { $0 }, target: target)
        return Self(layerIndices: Set(candidates), coversAllD512Layers: allFused)
    }

    func canWrapAll(_ layers: [any KVCache]) -> Bool {
        layerIndices.allSatisfy { index in
            layers.indices.contains(index) && (
                type(of: layers[index]) == KVCacheSimple.self
                || layers[index] is FusedPrefillD512KVCache
            )
        }
    }

    func wrap(_ layers: [any KVCache]) -> [any KVCache] {
        layers.enumerated().map { index, layer in
            guard layerIndices.contains(index), type(of: layer) == KVCacheSimple.self,
                  let simple = layer as? KVCacheSimple else {
                return layer
            }
            return FusedPrefillD512KVCache(wrapping: simple)
        }
    }

    static func effectiveScratch(
        options: LaunchOptions,
        prompt: CachedPrompt,
        hasProbe: Bool
    ) -> PrefillAttentionScratch? {
        guard let plan = options.fusedPrefillD512Plan,
              plan.coversAllD512Layers,
              !FusedPrefillD512Kernel.isDisabled,
              usesStockAttentionOptions(options: options, prompt: prompt, hasProbe: hasProbe),
              prompt.reuse.map({ plan.canWrapAll($0.cache.layers) }) ?? true
        else {
            return options.prefillScratch
        }
        return nil
    }

    private static func usesStockAttentionOptions(
        options: LaunchOptions,
        prompt: CachedPrompt,
        hasProbe: Bool
    ) -> Bool {
        let noKVQuant = options.params.kvBits == nil && options.params.kvScheme == nil
        let noCustomBackend = !options.mtp
            && options.ringShards == nil
            && options.diffusion == nil
            && options.kEqVRow == nil
        let noAdapters = options.patchResiduals.isEmpty
            && options.servedAdapterWeights == nil
            && !hasProbe
            && prompt.blend == nil
            && prompt.sharedACapture == nil
        guard noKVQuant, noCustomBackend, noAdapters else { return false }
        if case .stock = FreshCache.plan(options: options) { return true }
        return false
    }

    private static func otherDimsAreFused(
        config: [String: Any]?,
        text: [String: Any],
        dims: [Int],
        target: Int
    ) -> Bool {
        let mla = PrefillAttentionScratch.mlaDims(config: config, text: text)
        if mla.unfused || mla.dims.contains(where: { !PrefillAttentionScratch.fusedHeadDims.contains($0) }) {
            return false
        }
        return dims.allSatisfy { $0 == target || PrefillAttentionScratch.fusedHeadDims.contains($0) }
    }

    private static func layerTypes(
        in text: [String: Any],
        hiddenLayers: Int,
        hasGlobal: Bool
    ) -> [String] {
        if let explicit = text["layer_types"] as? [String], !explicit.isEmpty {
            let trimmed = Array(explicit.prefix(hiddenLayers))
            if trimmed.count == hiddenLayers { return trimmed }
            return trimmed + Array(repeating: "full_attention", count: hiddenLayers - trimmed.count)
        }
        let pattern = (text["sliding_window_pattern"] as? Int)
            ?? (text["_sliding_window_pattern"] as? Int)
            ?? (hasGlobal ? 5 : 1)
        let block = Array(repeating: "sliding_attention", count: max(pattern - 1, 0)) + ["full_attention"]
        return (0 ..< hiddenLayers).map { block[$0 % block.count] }
    }
}

final class FusedPrefillD512KVCache: KVCacheAttentionProtocol {
    let base: KVCacheSimple
    private(set) var fusedInvocationCount = 0

    var requiresAttentionThroughCache: Bool { true }
    var offset: Int {
        get { base.offset }
        set { base.offset = newValue }
    }
    var maxSize: Int? { base.maxSize }
    var isTrimmable: Bool { base.isTrimmable }

    var state: [MLXArray] {
        get { base.state }
        set { base.state = newValue }
    }

    var metaState: [String] {
        get { base.metaState }
        set { base.metaState = newValue }
    }

    init(wrapping base: KVCacheSimple = KVCacheSimple()) {
        self.base = base
    }

    func innerState() -> [MLXArray] {
        base.innerState()
    }

    func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        base.update(keys: keys, values: values)
    }

    @discardableResult
    func trim(_ n: Int) -> Int {
        base.trim(n)
    }

    func isTrimmable(after positions: Int) -> Bool {
        base.isTrimmable(after: positions)
    }

    func makeMask(
        n: Int, windowSize: Int?, returnArray: Bool
    ) -> MLXFast.ScaledDotProductAttentionMaskMode {
        base.makeMask(n: n, windowSize: windowSize, returnArray: returnArray)
    }

    func copy() -> any KVCache {
        let cloned = (base.copy() as? KVCacheSimple) ?? KVCacheSimple()
        let copy = FusedPrefillD512KVCache(wrapping: cloned)
        copy.fusedInvocationCount = fusedInvocationCount
        return copy
    }

    func resetStorage() {
        base.state = [MLXArray.zeros([1, 1, 0, 1]), MLXArray.zeros([1, 1, 0, 1])]
    }

    func updateAndAttend(
        queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        let freshSharedKV = base.offset == 0 && keys === values
        let (allKeys, allValues) = base.update(keys: keys, values: values)
        let activeValues = freshSharedKV ? allKeys : allValues
        if !FusedPrefillD512Kernel.isDisabled,
           queries.dim(2) > 1,
           let out = FusedPrefillD512Kernel.attention(
               queries: queries, keys: allKeys, values: activeValues, scale: scale, mask: mask)
        {
            fusedInvocationCount += 1
            return out
        }
        return MLXFast.scaledDotProductAttention(
            queries: queries, keys: allKeys, values: activeValues, scale: scale, mask: mask)
    }

    static func unwrapping(_ caches: [any KVCache]) -> [any KVCache] {
        caches.map { ($0 as? FusedPrefillD512KVCache)?.base ?? $0 }
    }
}

extension PromptCache {
    static func unwrappedFusedD512(_ cache: PromptCache) -> PromptCache {
        guard cache.layers.contains(where: { $0 is FusedPrefillD512KVCache }) else { return cache }
        let unwrapped = PromptCache(FusedPrefillD512KVCache.unwrapping(cache.layers))
        unwrapped.state = cache.state
        return unwrapped
    }
}

extension GenerationLauncher {
    func applyingFusedPrefillD512(
        to layers: [any KVCache],
        launchParams: GenerateParameters,
        classicRuntime: ClassicPEFTServingRuntime? = nil,
        extraPatchResiduals: [Int: PatchKVLowRankResidual] = [:]
    ) -> [any KVCache] {
        guard let fusedPrefillD512Plan,
              !FusedPrefillD512Kernel.isDisabled,
              launchParams.kvBits == nil,
              launchParams.kvScheme == nil,
              context.probe == nil,
              classicRuntime == nil,
              patchResiduals.isEmpty,
              extraPatchResiduals.isEmpty,
              servedAdapterWeights == nil
        else {
            return FusedPrefillD512KVCache.unwrapping(layers)
        }
        return fusedPrefillD512Plan.wrap(layers)
    }

    func applyingFusedPrefillD512(
        to cache: PromptCache,
        launchParams: GenerateParameters,
        extraPatchResiduals: [Int: PatchKVLowRankResidual] = [:]
    ) -> PromptCache {
        let updated = applyingFusedPrefillD512(
            to: cache.layers, launchParams: launchParams, extraPatchResiduals: extraPatchResiduals)
        let changed = zip(updated, cache.layers).contains {
            ($0 as AnyObject) !== ($1 as AnyObject)
        }
        guard changed else { return cache }
        let adapted = PromptCache(updated)
        adapted.state = cache.state
        return adapted
    }
}
