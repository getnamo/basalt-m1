import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package enum MAMUniPELTForward {
    package static func forward(
        tokens: MLXArray,
        cache: [any KVCache]?,
        graph: CoDesignModelGraph,
        module: MAMUniPELTModule
    ) -> MLXArray {
        var hidden = graph.embedInput(tokens)
        for idx in graph.layers.indices {
            let layer = graph.layers[idx]
            let adapterLayer = module.layers[idx]
            let layerCache = cache.flatMap { idx < $0.count ? $0[idx] : nil }
            hidden = forwardLayer(hidden: hidden, layer: layer, adapter: adapterLayer, cache: layerCache)
        }
        return graph.projectLogits(hidden)
    }

    private static func forwardLayer(
        hidden: MLXArray,
        layer: CoDesignAttentionLayer,
        adapter: MAMUniPELTLayerModule,
        cache: KVCache?
    ) -> MLXArray {
        let (batch, seqLen) = (hidden.dim(0), hidden.dim(1))
        let xNorm = layer.inputNorm(hidden)
        let gates = adapter.computeGates(xNorm)
        let qkv = projectedQKV(xNorm: xNorm, layer: layer, adapter: adapter, loraGate: gates.lora, batch: batch, seqLen: seqLen)
        let ropeOffset = cache?.offset ?? 0
        let queries = layer.rope(qkv.queries, offset: ropeOffset)
        let rotK = layer.rope(qkv.keys, offset: ropeOffset)
        let attended = causalAttend(queries: queries, rotK: rotK, rawV: qkv.values, layer: layer, cache: cache, seqLen: seqLen)
        let parallelPrefix = parallelPrefixAttention(queries: queries, layer: layer, adapter: adapter, batch: batch, prefixGate: gates.prefix)
        let combinedAttn = layer.o(((attended + parallelPrefix).transposed(0, 2, 1, 3)).reshaped(batch, seqLen, -1))
        let mid = hidden + combinedAttn
        let postNormH = layer.postNorm(mid)
        let baseMLP = layer.applyMLP(postNormH, patchResidual: nil)
        let bnRaw = adapter.ffnUp(gelu(adapter.ffnDown(postNormH.asType(.float32))))
        let bnScale = gates.adapter.map { $0 * adapter.config.scaling } ?? MLXArray(adapter.config.scaling)
        let bnOut = (bnRaw * bnScale).asType(baseMLP.dtype)
        var out = mid + baseMLP + bnOut
        if let layerScalar = layer.layerScalar {
            out = out * layerScalar.asType(out.dtype)
        }
        return out
    }

    private static func projectedQKV(
        xNorm: MLXArray,
        layer: CoDesignAttentionLayer,
        adapter: MAMUniPELTLayerModule,
        loraGate: MLXArray?,
        batch: Int,
        seqLen: Int
    ) -> (queries: MLXArray, keys: MLXArray, values: MLXArray) {
        var qRaw = layer.q(xNorm)
        if let qa = adapter.loraQA, let qb = adapter.loraQB, let loraGate {
            let scale = adapter.config.loraScale / Float(max(1, adapter.config.loraRank))
            let delta = matmul(matmul(xNorm.asType(.float32), qa.asType(.float32)), qb.asType(.float32))
            qRaw = qRaw + (delta * loraGate * scale).asType(qRaw.dtype)
        }
        var queries = qRaw.reshaped(batch, seqLen, layer.attentionHeads, layer.headDim)
        if let qNorm = layer.qNorm { queries = qNorm(queries) }

        let kRaw = (layer.k?(xNorm) ?? xNorm).reshaped(batch, seqLen, layer.kvHeads, layer.headDim)
        let keys = (layer.kNorm?(kRaw) ?? kRaw).transposed(0, 2, 1, 3)

        var vLinear = layer.v?(xNorm) ?? xNorm
        if let va = adapter.loraVA, let vb = adapter.loraVB, let loraGate {
            let scale = adapter.config.loraScale / Float(max(1, adapter.config.loraRank))
            let delta = matmul(matmul(xNorm.asType(.float32), va.asType(.float32)), vb.asType(.float32))
            vLinear = vLinear + (delta * loraGate * scale).asType(vLinear.dtype)
        }
        let vRaw = vLinear.reshaped(batch, seqLen, layer.kvHeads, layer.headDim)
        let values = layer.applyVNorm(vRaw).transposed(0, 2, 1, 3)
        return (queries.transposed(0, 2, 1, 3), keys, values)
    }

    private static func causalAttend(
        queries: MLXArray,
        rotK: MLXArray,
        rawV: MLXArray,
        layer: CoDesignAttentionLayer,
        cache: KVCache?,
        seqLen: Int
    ) -> MLXArray {
        let allK: MLXArray
        let allV: MLXArray
        let mask: MLXFast.ScaledDotProductAttentionMaskMode
        if let cache {
            (allK, allV) = cache.update(keys: rotK, values: rawV)
            mask = layer.attentionMaskMode(seqLen: seqLen, keyLen: allK.dim(2), cache: cache)
        } else {
            (allK, allV) = (rotK, rawV)
            mask = layer.attentionMaskMode(seqLen: seqLen, keyLen: allK.dim(2), cache: nil)
        }
        return MLXFast.scaledDotProductAttention(
            queries: queries,
            keys: allK,
            values: allV,
            scale: layer.attentionScale,
            mask: mask
        )
    }

    private static func parallelPrefixAttention(
        queries: MLXArray,
        layer: CoDesignAttentionLayer,
        adapter: MAMUniPELTLayerModule,
        batch: Int,
        prefixGate: MLXArray?
    ) -> MLXArray {
        let pLen = adapter.prefixK.dim(2)
        let shape = [batch, layer.kvHeads, pLen, layer.headDim]
        let pk = broadcast(adapter.prefixK.asType(queries.dtype), to: shape)
        let pv = broadcast(adapter.prefixV.asType(queries.dtype), to: shape)
        let out = MLXFast.scaledDotProductAttention(
            queries: queries,
            keys: pk,
            values: pv,
            scale: layer.attentionScale,
            mask: .none
        )
        guard let prefixGate else { return out }
        let gate4d = prefixGate.expandedDimensions(axis: 1).asType(out.dtype)
        return out * gate4d
    }

    package static func makeConfiguration(
        graph: CoDesignModelGraph,
        config: BottleneckAdapterConfig
    ) -> MAMAndUniPELTConfiguration {
        MAMAndUniPELTConfiguration(
            fineTuneType: config.variant.rawValue,
            numLayers: graph.layers.count,
            hiddenDim: graph.hiddenDim,
            kvHeadsPerLayer: graph.layers.map(\.kvHeads),
            headDimsPerLayer: graph.layers.map(\.headDim),
            bottleneckParameters: config
        )
    }
}
