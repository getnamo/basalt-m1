import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public final class PrefixLayerModule: Module {
    public let kvHeads: Int
    public let headDim: Int
    public let length: Int
    @ParameterInfo(key: "prefix_k") public var prefixK: MLXArray
    @ParameterInfo(key: "prefix_v") public var prefixV: MLXArray
    @ParameterInfo(key: "reparam_latent") public var reparamLatent: MLXArray?
    @ModuleInfo(key: "reparam_fc1") public var reparamFc1: Linear?
    @ModuleInfo(key: "reparam_fc2") public var reparamFc2: Linear?

    public init(kvHeads: Int, headDim: Int, config: SoftPromptConfig) {
        self.kvHeads = kvHeads
        self.headDim = headDim
        self.length = config.length
        let kvFlat = kvHeads * headDim
        if let reparamDim = config.reparamHiddenDim {
            let latent = MLXRandom.normal([config.length, kvFlat], dtype: .float32) * config.initStd
            let dummy = MLXArray.zeros([1], dtype: .float32)
            eval(latent, dummy)
            self._reparamLatent.wrappedValue = latent
            self._reparamFc1.wrappedValue = Linear(kvFlat, reparamDim)
            self._reparamFc2.wrappedValue = Linear(reparamDim, 2 * kvFlat)
            self._prefixK.wrappedValue = dummy
            self._prefixV.wrappedValue = dummy
        } else {
            let k = MLXRandom.normal([1, kvHeads, config.length, headDim], dtype: .float32) * config.initStd
            let v = MLXRandom.normal([1, kvHeads, config.length, headDim], dtype: .float32) * config.initStd
            eval(k, v)
            self._prefixK.wrappedValue = k
            self._prefixV.wrappedValue = v
        }
        super.init()
        if config.reparamHiddenDim != nil {
            freeze(recursive: false, keys: ["prefix_k", "prefix_v"])
            eval(self)
        }
    }

    public func materializedKV() -> (keys: MLXArray, values: MLXArray) {
        guard let fc1 = reparamFc1, let fc2 = reparamFc2, let latent = reparamLatent else {
            return (prefixK, prefixV)
        }
        let kvFlat = kvHeads * headDim
        let projected = fc2(gelu(fc1(latent)))
        let k = projected[0..., ..<kvFlat].reshaped([length, kvHeads, headDim]).transposed(1, 0, 2).expandedDimensions(axis: 0)
        let v = projected[0..., kvFlat...].reshaped([length, kvHeads, headDim]).transposed(1, 0, 2).expandedDimensions(axis: 0)
        return (k, v)
    }
}

public final class PrefixTuningModule: Module {
    public let config: SoftPromptConfig
    @ModuleInfo(key: "prefix_layers") public var prefixLayers: [PrefixLayerModule]

    package init(graph: CoDesignModelGraph, config: SoftPromptConfig) throws(BasaltError) {
        try config.validate(prefix: "prefix_tuning")
        guard config.variant == .prefixTuning else {
            throw .invalidRequestStructure(details: "prefix_tuning: invalid variant \(config.variant.rawValue)")
        }
        self.config = config
        self._prefixLayers.wrappedValue = graph.layers.map {
            PrefixLayerModule(kvHeads: $0.kvHeads, headDim: $0.headDim, config: config)
        }
        super.init()
    }

    package func materializedSlices() -> [PrefixKVSlice] {
        prefixLayers.map { layer in
            let (k, v) = layer.materializedKV()
            return PrefixKVSlice(keys: k, values: v)
        }
    }

    public func savedMaterializedArrays() -> [String: MLXArray] {
        var arrays: [String: MLXArray] = [:]
        for (idx, layer) in prefixLayers.enumerated() {
            let (k, v) = layer.materializedKV()
            eval(k, v)
            arrays["prefix_layers.\(idx).prefix_k"] = k
            arrays["prefix_layers.\(idx).prefix_v"] = v
        }
        return arrays
    }
}

package enum SoftPromptForward {
    package static func forward(
        tokens: MLXArray,
        cache: [any KVCache]?,
        graph: CoDesignModelGraph,
        softPrompt: MLXArray
    ) -> MLXArray {
        let batch = tokens.dim(0)
        var hidden = graph.embedInput(tokens)
        let promptLen = softPrompt.dim(0)
        let shouldPrepend = (cache == nil) || (cache?.first?.offset ?? 0) == 0
        if shouldPrepend {
            let prompt3d = broadcast(
                softPrompt.asType(hidden.dtype).expandedDimensions(axis: 0),
                to: [batch, promptLen, graph.hiddenDim]
            )
            hidden = concatenated([prompt3d, hidden], axis: 1)
        }
        for idx in graph.layers.indices {
            var ctx = CoDesignStepContext()
            ctx.cache = cache.flatMap { idx < $0.count ? $0[idx] : nil }
            hidden = graph.layers[idx].causalLayerAttention(hidden: hidden, context: ctx).hiddenOut
        }
        let logits = graph.projectLogits(hidden)
        return shouldPrepend ? logits[0..., promptLen..., 0...] : logits
    }

    package static func forwardPrefix(
        tokens: MLXArray,
        cache: [any KVCache]?,
        graph: CoDesignModelGraph,
        prefixKV: [PrefixKVSlice]
    ) -> MLXArray {
        let batch = tokens.dim(0)
        var hidden = graph.embedInput(tokens)
        let uncached = cache == nil
        let seedEmptyCaches = !uncached && (cache?.first?.offset ?? 0) == 0 && cache?.count == prefixKV.count
        for idx in graph.layers.indices {
            let layer = graph.layers[idx]
            let kv = prefixKV[idx]
            var ctx = CoDesignStepContext()
            let layerCache = cache.flatMap { idx < $0.count ? $0[idx] : nil }
            ctx.cache = layerCache
            let len = kv.keys.dim(2)
            let shape = [batch, layer.kvHeads, len, layer.headDim]
            if uncached {
                ctx.prefixKeys = broadcast(kv.keys.asType(hidden.dtype), to: shape)
                ctx.prefixValues = broadcast(kv.values.asType(hidden.dtype), to: shape)
                ctx.offset = len
            } else if seedEmptyCaches, let targetCache = layerCache, targetCache.offset == 0 {
                let kPre = broadcast(kv.keys.asType(hidden.dtype), to: shape)
                let vPre = broadcast(kv.values.asType(hidden.dtype), to: shape)
                if let qCache = targetCache as? QuantizedKVCacheProtocol {
                    _ = qCache.updateQuantized(keys: kPre, values: vPre)
                } else {
                    _ = targetCache.update(keys: kPre, values: vPre)
                }
            }
            hidden = layer.causalLayerAttention(hidden: hidden, context: ctx).hiddenOut
        }
        return graph.projectLogits(hidden)
    }

    package static func makeConfiguration(
        graph: CoDesignModelGraph,
        config: SoftPromptConfig
    ) -> SoftPromptAdapterConfiguration {
        SoftPromptAdapterConfiguration(
            fineTuneType: config.variant.rawValue,
            numLayers: graph.layers.count,
            hiddenDim: graph.hiddenDim,
            kvHeadsPerLayer: graph.layers.map(\.kvHeads),
            headDimsPerLayer: graph.layers.map(\.headDim),
            softPromptParameters: config
        )
    }
}
