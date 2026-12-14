import Foundation
import MLX
import MLXLMCommon
import MLXNN

package enum Qwen4ForwardProbe {
    package static func applyHeadMask(
        _ perHead: MLXArray,
        layerIdx: Int,
        probe: any ForwardProbe
    ) -> MLXArray {
        let masked: MLXArray
        if let mask = probe.headMask(layer: layerIdx) {
            let shaped = mask.ndim == 2
                ? mask.transposed().expandedDimensions(axes: [0, 3])
                : mask.reshaped(1, -1, 1, 1)
            masked = perHead * shaped.asType(perHead.dtype)
        } else {
            masked = perHead
        }
        probe.headOutputs(layer: layerIdx, masked)
        return masked
    }

    package struct AttentionInputs {
        package let queries: MLXArray
        package let keys: MLXArray
        package let values: MLXArray
        package let scale: Float
        package let mask: MLXFast.ScaledDotProductAttentionMaskMode
    }

    package static func explicitAttention(
        _ inputs: AttentionInputs,
        layerIdx: Int,
        probe: any ForwardProbe
    ) -> MLXArray {
        let groups = inputs.queries.dim(1) / inputs.keys.dim(1)
        let k = groups > 1 ? repeated(inputs.keys, count: groups, axis: 1) : inputs.keys
        let v = groups > 1 ? repeated(inputs.values, count: groups, axis: 1) : inputs.values
        var scores = matmul(
            inputs.queries.asType(.float32) * inputs.scale,
            k.asType(.float32).transposed(0, 1, 3, 2)
        )
        scores = applyMask(inputs.mask, to: scores)
        let weights = softmax(scores, axis: -1)
        probe.attentionWeights(layer: layerIdx, weights)
        return matmul(weights, v.asType(.float32)).asType(inputs.values.dtype)
    }

    private static func applyMask(
        _ mask: MLXFast.ScaledDotProductAttentionMaskMode,
        to scores: MLXArray
    ) -> MLXArray {
        switch mask {
        case .causal:
            let l = scores.dim(-2)
            let s = scores.dim(-1)
            let allowed = MLXArray.arange(s).reshaped(1, s) .<= (MLXArray.arange(l) + (s - l)).reshaped(l, 1)
            return MLX.where(allowed, scores, MLXArray(-Float.infinity))
        case .array(let maskArray):
            return maskArray.dtype == .bool
                ? MLX.where(maskArray, scores, MLXArray(-Float.infinity))
                : scores + maskArray.asType(.float32)
        case .arrays(let maskArrays):
            guard let maskArray = maskArrays.first else { return scores }
            return maskArray.dtype == .bool
                ? MLX.where(maskArray, scores, MLXArray(-Float.infinity))
                : scores + maskArray.asType(.float32)
        case .none:
            return scores
        }
    }

    package static func maskRouterLogits(
        _ rawLogits: MLXArray,
        layerIdx: Int,
        probe: any ForwardProbe
    ) -> (logits: MLXArray, masked: Bool) {
        probe.routerLogits(layer: layerIdx, rawLogits)
        guard let mask = probe.expertMask(layer: layerIdx) else {
            return (rawLogits, false)
        }
        return (MLX.where(mask .> 0, rawLogits, MLXArray(-Float.infinity, dtype: rawLogits.dtype)), true)
    }

    package static func forwardMLP(
        _ mlp: Module,
        input: MLXArray,
        layerIdx: Int,
        probe: (any ForwardProbe)?
    ) -> MLXArray {
        if let sparse = mlp as? Qwen4ExpSparseMoeBlock {
            return sparse.forward(input, layerIdx: layerIdx, probe: probe)
        }
        if let latent = mlp as? GroupLatentMoEMixer {
            return latent.forward(input, layerIdx: layerIdx, probe: probe)
        }
        return (mlp as? UnaryLayer)?(input) ?? input
    }
}
