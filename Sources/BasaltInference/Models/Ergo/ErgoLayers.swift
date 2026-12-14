import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package enum ErgoActivation {
    package static func relu2(_ x: MLXArray) -> MLXArray {
        let clamped = maximum(x, MLXArray(Float(0), dtype: x.dtype))
        return clamped * clamped
    }
}

package final class ErgoRMSNorm: Module, UnaryLayer {
    let eps: Float
    @ParameterInfo(key: "weight") var weight: MLXArray

    package init(dimensions: Int, eps: Float) {
        self.eps = eps
        self._weight.wrappedValue = MLXArray.ones([dimensions], dtype: .float32)
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        let w = weight.dtype == .float32 ? weight : weight.asType(.float32)
        let out = MLXFast.rmsNorm(x.asType(.float32), weight: w, eps: eps)
        return out.dtype == x.dtype ? out : out.asType(x.dtype)
    }
}

package final class ErgoResidualGate: Module {
    @ParameterInfo(key: "weight") var weight: MLXArray

    package init(hiddenSize: Int) {
        self._weight.wrappedValue = MLXArray.zeros([hiddenSize], dtype: .float32)
    }

    package func callAsFunction(_ x: MLXArray, residual: MLXArray) -> MLXArray {
        let w = weight.dtype == .float32 ? weight : weight.asType(.float32)
        let branchGate = sigmoid(w)
        let residualGate = sqrt(Float(1.0) + branchGate) * exp(-Float(0.5) * softplus(w))
        return branchGate * x.asType(.float32) + residualGate * residual.asType(.float32)
    }
}

package final class ErgoMLP: Module, UnaryLayer {
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    package init(hiddenSize: Int, intermediateSize: Int) {
        self._upProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: false)
        self._downProj.wrappedValue = Linear(intermediateSize, hiddenSize, bias: false)
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(ErgoActivation.relu2(upProj(x)))
    }
}

package final class ErgoSharedExpert: Module, UnaryLayer {
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear
    @ModuleInfo(key: "norm") var norm: ErgoRMSNorm

    package init(_ config: ErgoConfiguration) {
        self._upProj.wrappedValue = Linear(config.hiddenSize, config.sharedIntermediateSize, bias: false)
        self._downProj.wrappedValue = Linear(config.sharedIntermediateSize, config.hiddenSize, bias: false)
        self._norm.wrappedValue = ErgoRMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        norm(downProj(ErgoActivation.relu2(upProj(x))))
    }
}

package final class ErgoExpertNorm: Module {
    let eps: Float
    @ParameterInfo(key: "weight") var weight: MLXArray

    package init(numExperts: Int, hiddenSize: Int, eps: Float) {
        self.eps = eps
        self._weight.wrappedValue = MLXArray.ones([numExperts, hiddenSize], dtype: .float32)
    }

    package func callAsFunction(_ x: MLXArray, expertIndices: MLXArray) -> MLXArray {
        let normalized = MLXFast.rmsNorm(x.asType(.float32), weight: MLXArray.mlxNone, eps: eps)
        let scales = weight[expertIndices].asType(.float32)
        return (normalized * scales).asType(x.dtype)
    }
}

package final class ErgoSwitchReLU2: Module {
    @ModuleInfo(key: "up_proj") var upProj: SwitchLinear
    @ModuleInfo(key: "down_proj") var downProj: SwitchLinear
    @ModuleInfo(key: "post_expert_norm") var postExpertNorm: ErgoExpertNorm?

    package init(_ config: ErgoConfiguration) {
        self._upProj.wrappedValue = SwitchLinear(
            inputDims: config.hiddenSize, outputDims: config.moeIntermediateSize, numExperts: config.numExperts, bias: false)
        self._downProj.wrappedValue = SwitchLinear(
            inputDims: config.moeIntermediateSize, outputDims: config.hiddenSize, numExperts: config.numExperts, bias: false)
        self._postExpertNorm.wrappedValue = config.moeExpertOutputRMSNorm
            ? ErgoExpertNorm(numExperts: config.numExperts, hiddenSize: config.hiddenSize, eps: config.rmsNormEps)
            : nil
    }

    package func callAsFunction(_ x: MLXArray, _ indices: MLXArray) -> MLXArray {
        var expanded = MLX.expandedDimensions(x, axes: [-2, -3])
        let doSort = indices.size >= 64
        var idx = indices
        var inverseOrder = MLXArray()
        if doSort {
            (expanded, idx, inverseOrder) = gatherSort(x: expanded, indices: indices)
        }
        let activated = ErgoActivation.relu2(upProj(expanded, idx, sortedIndices: doSort))
        var out = downProj(activated, idx, sortedIndices: doSort)
        if doSort {
            out = scatterUnsort(x: out, invOrder: inverseOrder, shape: indices.shape)
        }
        out = out.squeezed(axis: -2)
        if let postExpertNorm {
            out = postExpertNorm(out, expertIndices: indices)
        }
        return out.asType(x.dtype)
    }
}

package final class ErgoTopkRouter: Module {
    let topK: Int
    let routedScalingFactor: Float
    @ModuleInfo(key: "linear") var linear: Linear
    @ParameterInfo(key: "e_score_correction_bias") var eScoreCorrectionBias: MLXArray

    package init(_ config: ErgoConfiguration) {
        self.topK = min(max(1, config.numExpertsPerTok), max(1, config.numExperts))
        self.routedScalingFactor = config.moeRoutedScalingFactor
        self._linear.wrappedValue = Linear(config.hiddenSize, config.numExperts, bias: false)
        self._eScoreCorrectionBias.wrappedValue = MLXArray.zeros([config.numExperts], dtype: .float32)
    }

    package func callAsFunction(_ x: MLXArray, layerIdx: Int, probe: (any ForwardProbe)?) -> FusedMoERouterOutput {
        let prefix = Array(x.shape.dropLast())
        let flat = x.reshaped(-1, x.dim(-1))
        let logits: MLXArray
        if linear is any Quantized {
            logits = linear(flat).asType(.float32)
        } else {
            let weight = linear.weight.asType(flat.dtype).asType(.float32)
            logits = matmul(flat.asType(.float32), weight.T)
        }
        let reshapedLogits = logits.reshaped(prefix + [logits.dim(-1)])
        probe?.routerLogits(layer: layerIdx, reshapedLogits)
        var scores = sigmoid(logits)
        var choice = scores + eScoreCorrectionBias.asType(.float32)
        if let mask = probe?.expertMask(layer: layerIdx) {
            let keep = broadcast(mask.asType(.float32), to: logits.shape) .> 0
            scores = MLX.where(keep, scores, MLXArray(Float(0), dtype: .float32))
            choice = MLX.where(keep, choice, MLXArray(-Float.infinity, dtype: .float32))
        }
        let flatIndices = stopGradient(argSort(-choice, axis: -1)[.ellipsis, ..<topK]).asType(.int32)
        let selected = takeAlong(scores, flatIndices, axis: -1)
        let norm = selected / (selected.sum(axis: -1, keepDims: true) + MLXArray(Float(1e-20), dtype: .float32))
        let flatWeights = (norm * routedScalingFactor).asType(x.dtype).asType(.float32)
        let indices = flatIndices.reshaped(prefix + [topK])
        let weights = flatWeights.reshaped(prefix + [topK])
        probe?.routerTopK(layer: layerIdx, indices: indices, gates: weights)
        return FusedMoERouterOutput(indices: indices, weights: weights)
    }
}

package final class ErgoMoE: Module, UnaryLayer {
    let layerIdx: Int
    @ModuleInfo(key: "gate") var gate: ErgoTopkRouter
    @ModuleInfo(key: "switch_mlp") var switchMLP: ErgoSwitchReLU2
    @ModuleInfo(key: "shared_experts") var sharedExperts: ErgoSharedExpert?

    package init(_ config: ErgoConfiguration, layerIdx: Int) {
        self.layerIdx = layerIdx
        self._gate.wrappedValue = ErgoTopkRouter(config)
        self._switchMLP.wrappedValue = ErgoSwitchReLU2(config)
        self._sharedExperts.wrappedValue = config.sharedIntermediateSize > 0 ? ErgoSharedExpert(config) : nil
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        callAsFunction(x, probe: nil)
    }

    package func callAsFunction(_ x: MLXArray, probe: (any ForwardProbe)?) -> MLXArray {
        let routed = gate(x, layerIdx: layerIdx, probe: probe)
        let expertOut = switchMLP(x, routed.indices).asType(.float32)
        var out = (expertOut * routed.weights.expandedDimensions(axis: -1)).sum(axis: -2).asType(x.dtype)
        if let sharedExperts {
            out = out + sharedExperts(x)
        }
        return out
    }
}

package final class ErgoAttention: Module {
    let layerIdx: Int
    let numHeads: Int
    let numKVHeads: Int
    let headDim: Int
    let scale: Float
    let qkScale: Float?
    let isSliding: Bool
    let rope: RoPE?

    @ModuleInfo(key: "qkv_proj") var qkvProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: ErgoRMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: ErgoRMSNorm

    package init(_ config: ErgoConfiguration, layerIdx: Int) {
        self.layerIdx = layerIdx
        self.numHeads = config.numAttentionHeads
        self.numKVHeads = config.numKeyValueHeads
        self.headDim = config.headDim
        self.scale = 1.0 / Float(config.headDim).squareRoot()
        self.isSliding = config.isSlidingLayer(layerIdx)
        self.qkScale = (!self.isSliding ? config.globalAttentionScale.map { Float($0).squareRoot() } : nil)
        let qkvOut = (config.numAttentionHeads + 2 * config.numKeyValueHeads) * config.headDim
        self._qkvProj.wrappedValue = Linear(config.hiddenSize, qkvOut, bias: false)
        self._oProj.wrappedValue = Linear(config.numAttentionHeads * config.headDim, config.hiddenSize, bias: false)
        self._qNorm.wrappedValue = ErgoRMSNorm(dimensions: config.headDim, eps: config.rmsNormEps)
        self._kNorm.wrappedValue = ErgoRMSNorm(dimensions: config.headDim, eps: config.rmsNormEps)
        self.rope = self.isSliding ? RoPE(dimensions: config.headDim, traditional: true, base: config.ropeTheta) : nil
    }

    package func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        let (b, l) = (x.dim(0), x.dim(1))
        let qWidth = numHeads * headDim
        let kvWidth = numKVHeads * headDim
        let parts = split(qkvProj(x), indices: [qWidth, qWidth + kvWidth], axis: -1)
        var queries = qNorm(parts[0].reshaped(b, l, numHeads, headDim)).transposed(0, 2, 1, 3)
        var keys = kNorm(parts[1].reshaped(b, l, numKVHeads, headDim)).transposed(0, 2, 1, 3)
        let values = parts[2].reshaped(b, l, numKVHeads, headDim).transposed(0, 2, 1, 3)

        if let rope {
            let offset = cache?.ropeOffset
            queries = applyRotaryPosition(rope, to: queries.asType(.float32), offset: offset).asType(queries.dtype)
            keys = applyRotaryPosition(rope, to: keys.asType(.float32), offset: offset).asType(keys.dtype)
        }
        if let qkScale {
            let factor = MLXArray(qkScale, dtype: queries.dtype)
            queries = queries * factor
            keys = keys * factor
        }

        var attended = attend(queries: queries, keys: keys, values: values, mask: mask, cache: cache)
        if let probe {
            if let hMask = probe.headMask(layer: layerIdx) {
                let perHead = hMask.ndim == 2
                    ? hMask.transposed().expandedDimensions(axes: [0, 3])
                    : hMask.reshaped(1, -1, 1, 1)
                attended = attended * perHead.asType(attended.dtype)
            }
            probe.headOutputs(layer: layerIdx, attended)
        }
        return oProj(attended.transposed(0, 2, 1, 3).reshaped(b, l, -1))
    }

    private func attend(
        queries: MLXArray, keys: MLXArray, values: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        guard let cache else {
            return MLXFast.scaledDotProductAttention(
                queries: queries, keys: keys, values: values, scale: scale, mask: mask)
        }
        if let qcache = cache as? QuantizedKVCacheProtocol {
            let (qKeys, qValues) = qcache.updateQuantized(keys: keys, values: values)
            return quantizedScaledDotProductAttention(
                queries: queries, quantizedKeys: qKeys, quantizedValues: qValues,
                scale: scale, mask: mask, groupSize: qcache.groupSize, bits: qcache.bits, mode: qcache.mode)
        }
        if let attnCache = cache as? KVCacheAttentionProtocol {
            return attnCache.updateAndAttend(queries: queries, keys: keys, values: values, scale: scale, mask: mask)
        }
        let (cachedK, cachedV) = cache.update(keys: keys, values: values)
        return MLXFast.scaledDotProductAttention(
            queries: queries, keys: cachedK, values: cachedV, scale: scale, mask: mask)
    }
}
