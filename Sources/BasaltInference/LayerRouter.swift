import BasaltCore
import Foundation
import MLX
import MLXNN

struct LayerRouter {
    let scores: (MLXArray) -> MLXArray?
    let expectsHyperInput: Bool

    init(expectsHyperInput: Bool = false, scores: @escaping (MLXArray) -> MLXArray?) {
        self.expectsHyperInput = expectsHyperInput
        self.scores = scores
    }

    static func resolve(
        parent: String, modules: [String: Module], parameters: [String: MLXArray]
    ) -> (router: LayerRouter?, normWeight: MLXArray?) {
        let parts = parent.split(separator: ".")
        guard parts.count >= 3 else { return (nil, nil) }
        let moePath = parts.dropLast().joined(separator: ".")
        let layerPath = parts.dropLast(2).joined(separator: ".")
        if let hc = modules["\(layerPath).mlp_hyper_connection"] as? Qwen4GatedResidual {
            return resolveHyperConnectionRouter(moePath: moePath, layerPath: layerPath, hc: hc, modules: modules, parameters: parameters)
        }
        let normEntry = resolveNormEntry(layerPath: layerPath, modules: modules, parameters: parameters)
        if let gate = (modules["\(moePath).gate"] ?? modules["\(moePath).gate.linear"] ?? modules["\(moePath).router.gate"]) as? Linear, let (norm, weight) = normEntry {
            let expertBias = parameters["\(moePath).expert_bias"] ?? parameters["\(moePath).gate.e_score_correction_bias"]
            return (LayerRouter { hidden in
                guard hidden.size == hidden.dim(-1), weight.map({ hidden.dim(-1) == $0.dim(0) }) ?? true else { return nil }
                let normed = norm(hidden)
                let logits: MLXArray = gate is Quantized
                    ? gate(normed).asType(.float32)
                    : (expertBias != nil ? normed.asType(.float32).matmul(gate.weight.asType(.float32).T) : gate(normed))
                guard let expertBias else { return logits }
                return MLX.sigmoid(logits.asType(.float32)) + expertBias.asType(.float32)
            }, weight)
        }
        if let gateWeight = parameters["\(moePath).gate.weight"], let (norm, weight) = normEntry {
            let bias = parameters["\(moePath).gate.e_score_correction_bias"]
            return (LayerRouter { hidden in
                guard hidden.size == hidden.dim(-1), hidden.dim(-1) == gateWeight.dim(1) else { return nil }
                let normed = norm(hidden)
                let logits = matmul(normed.asType(gateWeight.dtype), gateWeight.transposed(1, 0))
                guard let bias else { return logits }
                return MLX.sigmoid(logits.asType(.float32)) + bias.asType(.float32)
            }, weight)
        }
        if let proj = modules["\(layerPath).router.proj"] as? Linear {
            let scale = parameters["\(layerPath).router.scale"]
            return (LayerRouter { hidden in
                guard hidden.size == hidden.dim(-1), hidden.dim(-1) == proj.shape.1 else { return nil }
                let rootSize = pow(Float(hidden.dim(-1)), -0.5)
                let normed = scale.map { MLXFast.rmsNorm(hidden, weight: ($0 * rootSize).asType(hidden.dtype), eps: 1e-6) } ?? hidden
                return proj(normed)
            }, normEntry?.1)
        }
        return (nil, normEntry?.1)
    }

    private static func resolveNormEntry(
        layerPath: String,
        modules: [String: Module],
        parameters: [String: MLXArray]
    ) -> (any UnaryLayer, MLXArray?)? {
        let normNames = ["pre_feedforward_layernorm", "ffn_norm", "pre_feedforward_layernorm_2", "post_attention_layernorm", "norm"]
        return normNames.lazy.compactMap { name -> (any UnaryLayer, MLXArray?)? in
            guard let norm = modules["\(layerPath).\(name)"] as? any UnaryLayer else { return nil }
            let rawWeight = parameters["\(layerPath).\(name).weight"]
            if norm is AliceAIZeroCenteredRMSNorm, let rawWeight {
                let effective = MLXArray(Float(1), dtype: .float32) + rawWeight.asType(.float32)
                eval(effective)
                return (norm, effective)
            }
            return (norm, rawWeight)
        }.first
    }

    private static func resolveHyperConnectionRouter(
        moePath: String,
        layerPath: String,
        hc: Qwen4GatedResidual,
        modules: [String: Module],
        parameters: [String: MLXArray]
    ) -> (router: LayerRouter?, normWeight: MLXArray?) {
        let logger = BasaltLogger(module: "ExpertStreaming")
        guard let gate = (modules["\(moePath).gate"] ?? modules["\(moePath).router.gate"]) as? Linear else {
            if let gateWeight = parameters["\(moePath).gate.weight"] {
                return (LayerRouter(expectsHyperInput: true) { hidden in
                    guard let mixed = mixHyperResidual(hidden, hc: hc) else { return nil }
                    return matmul(mixed.asType(gateWeight.dtype), gateWeight.transposed(1, 0))
                }, nil)
            }
            logger.debug("HC prefetch skipped for \(layerPath): router gate missing")
            return (nil, nil)
        }
        return (LayerRouter(expectsHyperInput: true) { hidden in
            guard let mixed = mixHyperResidual(hidden, hc: hc) else { return nil }
            return gate(mixed)
        }, nil)
    }

    private static func mixHyperResidual(_ hidden: MLXArray, hc: Qwen4GatedResidual) -> MLXArray? {
        let width = hidden.dim(-1)
        guard width > 0, hidden.size == width else { return nil }
        let expected = hc.hcCount * hc.hiddenSize
        let hyper3D: MLXArray
        if width == expected {
            hyper3D = hidden.reshaped(1, 1, expected)
        } else if width == hc.hiddenSize {
            hyper3D = MLX.tiled(hidden.reshaped(1, 1, width), repetitions: [1, 1, hc.hcCount])
        } else {
            return nil
        }
        return hc.mix(hyper3D).mixed.reshaped(1, hc.hiddenSize)
    }
}
