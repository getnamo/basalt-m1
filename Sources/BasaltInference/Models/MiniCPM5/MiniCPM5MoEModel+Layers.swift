import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package enum MiniCPM5Router {
    package struct Config: Sendable, Equatable {
        package let topK: Int
        package let nGroup: Int
        package let topkGroup: Int
        package let normTopkProb: Bool
        package let routedScalingFactor: Float
        package let scoringFunc: String

        package init(
            topK: Int,
            nGroup: Int,
            topkGroup: Int,
            normTopkProb: Bool,
            routedScalingFactor: Float,
            scoringFunc: String
        ) {
            self.topK = topK
            self.nGroup = nGroup
            self.topkGroup = topkGroup
            self.normTopkProb = normTopkProb
            self.routedScalingFactor = routedScalingFactor
            self.scoringFunc = scoringFunc
        }

        package init(_ config: MiniCPM5Configuration) {
            self.init(
                topK: config.numExpertsPerTok,
                nGroup: config.nGroup,
                topkGroup: config.topkGroup,
                normTopkProb: config.normTopkProb,
                routedScalingFactor: config.routedScalingFactor,
                scoringFunc: config.scoringFunc
            )
        }
    }

    package static func route(
        logits: MLXArray,
        expertBias: MLXArray?,
        config: Config,
        expertMask: MLXArray? = nil
    ) -> FusedMoERouterOutput {
        let k = min(max(1, config.topK), max(1, logits.dim(-1)))
        if config.scoringFunc == "softmax" {
            if config.nGroup <= 1, expertBias == nil, expertMask == nil,
               FusedMoERouterKernel.supports(logits, k: k) {
                let routed = FusedMoERouterKernel.route(
                    logits, k: k, normTopkProb: config.normTopkProb, softmaxBeforeTopK: true, weightDType: .float32
                )
                return scaled(routed, factor: config.routedScalingFactor)
            }
            return referenceSoftmax(logits: logits, expertBias: expertBias, config: config, expertMask: expertMask)
        }
        if config.nGroup <= 1, expertMask == nil,
           FlintRouterKernel.supports(logits, expertBias: expertBias, k: k) {
            let routed = FlintRouterKernel.route(
                logits, expertBias: expertBias, k: k,
                normTopkProb: config.normTopkProb, scoreFunction: "sigmoid", weightDType: .float32
            )
            return scaled(routed, factor: config.routedScalingFactor)
        }
        return referenceSigmoid(logits: logits, expertBias: expertBias, config: config, expertMask: expertMask)
    }

    package static func reference(
        logits: MLXArray,
        expertBias: MLXArray?,
        config: Config,
        expertMask: MLXArray? = nil
    ) -> FusedMoERouterOutput {
        if config.scoringFunc == "softmax" {
            return referenceSoftmax(logits: logits, expertBias: expertBias, config: config, expertMask: expertMask)
        }
        return referenceSigmoid(logits: logits, expertBias: expertBias, config: config, expertMask: expertMask)
    }

    private static func referenceSoftmax(
        logits: MLXArray,
        expertBias: MLXArray?,
        config: Config,
        expertMask: MLXArray?
    ) -> FusedMoERouterOutput {
        let k = min(max(1, config.topK), max(1, logits.dim(-1)))
        if config.nGroup <= 1, expertBias == nil, expertMask == nil {
            let routed = FusedMoERouterKernel.reference(
                logits, k: k, normTopkProb: config.normTopkProb, softmaxBeforeTopK: true, weightDType: .float32
            )
            return scaled(routed, factor: config.routedScalingFactor)
        }
        let z = logits.asType(.float32)
        var safeZ = MLX.where(isNaN(z), MLXArray(-Float.infinity, dtype: .float32), z)
        if let expertMask {
            safeZ = MLX.where(expertMask .> 0, safeZ, MLXArray(-Float.infinity, dtype: .float32))
        }
        let scores = FusedMoERouterKernel.safeSoftmax(safeZ)
        return selectTopK(scores: scores, expertBias: expertBias, config: config, expertMask: expertMask)
    }

    private static func referenceSigmoid(
        logits: MLXArray,
        expertBias: MLXArray?,
        config: Config,
        expertMask: MLXArray?
    ) -> FusedMoERouterOutput {
        let k = min(max(1, config.topK), max(1, logits.dim(-1)))
        if config.nGroup <= 1, expertMask == nil {
            let routed = FlintRouterKernel.referenceSigmoid(
                logits, expertBias: expertBias, k: k, normTopkProb: config.normTopkProb, weightDType: .float32
            )
            return scaled(routed, factor: config.routedScalingFactor)
        }
        let z = logits.asType(.float32)
        let safeZ = MLX.where(isNaN(z), MLXArray(-Float.infinity, dtype: .float32), z)
        let scores = sigmoid(safeZ)
        return selectTopK(scores: scores, expertBias: expertBias, config: config, expertMask: expertMask)
    }

    private static func selectTopK(
        scores rawScores: MLXArray,
        expertBias: MLXArray?,
        config: Config,
        expertMask: MLXArray?
    ) -> FusedMoERouterOutput {
        let k = min(max(1, config.topK), max(1, rawScores.dim(-1)))
        var scores = rawScores
        var choice = expertBias.map { scores + sanitizedBias($0) } ?? scores
        if let expertMask {
            let keep = expertMask .> 0
            scores = MLX.where(keep, scores, MLXArray(Float(0), dtype: .float32))
            choice = MLX.where(keep, choice, MLXArray(-Float.infinity, dtype: .float32))
        }
        if config.nGroup > 1, config.nGroup > config.topkGroup {
            choice = maskInactiveGroups(choice, nGroup: config.nGroup, topkGroup: config.topkGroup)
        }
        let indices = stopGradient(argSort(-choice, axis: -1)[.ellipsis, ..<k]).asType(.int32)
        var selected = takeAlong(scores, indices, axis: -1)
        if config.normTopkProb {
            let denom = selected.sum(axis: -1, keepDims: true) + MLXArray(Float(1e-20), dtype: .float32)
            selected = selected / denom
        }
        return scaled(FusedMoERouterOutput(indices: indices, weights: selected), factor: config.routedScalingFactor)
    }

    private static func maskInactiveGroups(_ choice: MLXArray, nGroup: Int, topkGroup: Int) -> MLXArray {
        let experts = choice.dim(-1)
        let perGroup = experts / max(1, nGroup)
        let prefix = Array(choice.shape.dropLast())
        let grouped = choice.reshaped(prefix + [nGroup, perGroup])
        let groupScores = MLX.top(grouped, k: min(2, perGroup), axis: -1).sum(axis: -1, keepDims: true)
        let dropCount = nGroup - topkGroup
        let dropIdx = stopGradient(argPartition(groupScores, kth: dropCount - 1, axis: -2)[.ellipsis, ..<dropCount, 0...])
        let expandedDrop = broadcast(dropIdx, to: prefix + [dropCount, perGroup])
        let masked = putAlong(grouped, expandedDrop, values: MLXArray(-Float.infinity, dtype: grouped.dtype), axis: -2)
        return masked.reshaped(choice.shape)
    }

    private static func sanitizedBias(_ expertBias: MLXArray) -> MLXArray {
        let bias = expertBias.asType(.float32)
        return MLX.where(isFinite(bias), bias, MLXArray(Float(0), dtype: .float32))
    }

    private static func scaled(_ output: FusedMoERouterOutput, factor: Float) -> FusedMoERouterOutput {
        guard factor != 1.0 else { return output }
        return FusedMoERouterOutput(indices: output.indices, weights: output.weights * factor)
    }
}

package final class MiniCPM5Attention: Module {
    let layerIdx: Int
    let numHeads: Int
    let numKVHeads: Int
    let headDim: Int
    let scale: Float
    let useGatedAttention: Bool
    let rope: any RoPELayer

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm?
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm?

    package init(_ config: MiniCPM5Configuration, layerIdx: Int) {
        self.layerIdx = layerIdx
        self.numHeads = config.numAttentionHeads
        self.numKVHeads = config.numKeyValueHeads
        self.headDim = config.headDim
        self.scale = 1.0 / Float(config.headDim).squareRoot()
        self.useGatedAttention = config.useGatedAttention

        let qMultiplier = config.useGatedAttention ? 2 : 1
        self._qProj.wrappedValue = Linear(
            config.hiddenSize, qMultiplier * config.numAttentionHeads * config.headDim, bias: config.attentionBias
        )
        self._kProj.wrappedValue = Linear(
            config.hiddenSize, config.numKeyValueHeads * config.headDim, bias: config.attentionBias
        )
        self._vProj.wrappedValue = Linear(
            config.hiddenSize, config.numKeyValueHeads * config.headDim, bias: config.attentionBias
        )
        self._oProj.wrappedValue = Linear(
            config.numAttentionHeads * config.headDim, config.hiddenSize, bias: config.attentionBias
        )
        if config.useQKNorm {
            self._qNorm.wrappedValue = RMSNorm(dimensions: config.headDim, eps: config.rmsNormEps)
            self._kNorm.wrappedValue = RMSNorm(dimensions: config.headDim, eps: config.rmsNormEps)
        }
        self.rope = initializeRope(
            dims: config.headDim,
            base: config.ropeTheta,
            traditional: false,
            scalingConfig: Self.mlxRoPEScaling(config.ropeScaling),
            maxPositionEmbeddings: config.maxPositionEmbeddings
        )
    }

    package func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        let b = x.dim(0)
        let l = x.dim(1)
        let qRaw = qProj(x)
        var queries: MLXArray
        let gate: MLXArray?
        if useGatedAttention {
            let qg = qRaw.reshaped(b, l, numHeads, 2 * headDim)
            queries = qg[0..., 0..., 0..., ..<headDim]
            gate = qg[0..., 0..., 0..., headDim...].reshaped(b, l, numHeads * headDim)
        } else {
            queries = qRaw.reshaped(b, l, numHeads, headDim)
            gate = nil
        }
        if let qNorm { queries = qNorm(queries) }
        queries = queries.transposed(0, 2, 1, 3)

        var keys = kProj(x).reshaped(b, l, numKVHeads, headDim)
        if let kNorm { keys = kNorm(keys) }
        keys = keys.transposed(0, 2, 1, 3)
        let values = vProj(x).reshaped(b, l, numKVHeads, headDim).transposed(0, 2, 1, 3)

        let offset = cache?.ropeOffset
        queries = applyRotaryPosition(rope, to: queries, offset: offset)
        keys = applyRotaryPosition(rope, to: keys, offset: offset)

        var attended = attentionWithCacheUpdate(
            queries: queries,
            keys: keys,
            values: values,
            cache: cache,
            scale: scale,
            mask: mask
        )
        .transposed(0, 2, 1, 3)
        .reshaped(b, l, numHeads * headDim)

        if let gate {
            attended = attended * sigmoid(gate)
        }
        return oProj(attended)
    }

    private static func mlxRoPEScaling(_ raw: [String: MiniCPM5RopeScalar]?) -> [String: StringOrNumber]? {
        raw?.mapValues { scalar in
            switch scalar {
            case .bool(let v): .bool(v)
            case .int(let v): .int(v)
            case .float(let v): .float(v)
            case .ints(let v): .ints(v)
            case .floats(let v): .floats(v)
            case .string(let v): .string(v)
            }
        }
    }
}

package final class MiniCPM5MLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    package init(hiddenSize: Int, intermediateSize: Int) {
        self._gateProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: false)
        self._upProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: false)
        self._downProj.wrappedValue = Linear(intermediateSize, hiddenSize, bias: false)
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(silu(gateProj(x)) * upProj(x))
    }
}

package final class MiniCPM5MoEGate: Module {
    let routerConfig: MiniCPM5Router.Config

    @ParameterInfo(key: "weight") var weight: MLXArray
    @ParameterInfo(key: "e_score_correction_bias") var eScoreCorrectionBias: MLXArray?

    package init(_ config: MiniCPM5Configuration) {
        self.routerConfig = MiniCPM5Router.Config(config)
        self._weight.wrappedValue = MLXArray.zeros([config.numExperts, config.hiddenSize], dtype: .float32)
        if config.scoringFunc == "sigmoid" && config.routerExpertBias {
            self._eScoreCorrectionBias.wrappedValue = MLXArray.zeros([config.numExperts], dtype: .float32)
        }
    }

    package func callAsFunction(
        _ x: MLXArray,
        layerIdx: Int = 0,
        probe: (any ForwardProbe)? = nil
    ) -> FusedMoERouterOutput {
        let logits = matmul(x.asType(.float32), weight.asType(.float32).T)
        probe?.routerLogits(layer: layerIdx, logits)
        let mask = probe?.expertMask(layer: layerIdx)
        let routed = !training
            ? MiniCPM5Router.route(logits: logits, expertBias: eScoreCorrectionBias, config: routerConfig, expertMask: mask)
            : MiniCPM5Router.reference(logits: logits, expertBias: eScoreCorrectionBias, config: routerConfig, expertMask: mask)
        probe?.routerTopK(layer: layerIdx, indices: routed.indices, gates: routed.weights)
        return routed
    }
}

package final class MiniCPM5SparseMoEBlock: Module, UnaryLayer {
    let layerIdx: Int

    @ModuleInfo(key: "gate") var gate: MiniCPM5MoEGate
    @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchGLU
    @ModuleInfo(key: "shared_experts") var sharedExperts: MiniCPM5MLP?

    package init(_ config: MiniCPM5Configuration, layerIdx: Int = 0) {
        self.layerIdx = layerIdx
        self._gate.wrappedValue = MiniCPM5MoEGate(config)
        self._switchMLP.wrappedValue = SwitchGLU(
            inputDims: config.hiddenSize,
            hiddenDims: config.moeIntermediateSize,
            numExperts: config.numExperts
        )
        if config.hasSharedExpert {
            self._sharedExperts.wrappedValue = MiniCPM5MLP(
                hiddenSize: config.hiddenSize,
                intermediateSize: config.sharedExpertIntermediateSize
            )
        }
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        callAsFunction(x, probe: nil)
    }

    package func callAsFunction(_ x: MLXArray, probe: (any ForwardProbe)?) -> MLXArray {
        let routed = gate(x, layerIdx: layerIdx, probe: probe)
        let expertOut = switchMLP(x, routed.indices)
        var out = (expertOut.asType(.float32) * routed.weights.expandedDimensions(axis: -1))
            .sum(axis: -2)
            .asType(x.dtype)
        if let sharedExperts {
            out = out + sharedExperts(x)
        }
        return out
    }
}

package final class MiniCPM5DecoderLayer: Module {
    let residualScale: Float

    @ModuleInfo(key: "self_attn") var selfAttn: MiniCPM5Attention
    @ModuleInfo(key: "mlp") var mlp: Module
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm

    package init(_ config: MiniCPM5Configuration, layerIdx: Int) {
        self.residualScale = config.residualScale
        self._selfAttn.wrappedValue = MiniCPM5Attention(config, layerIdx: layerIdx)
        if config.isMoELayer(layerIdx) {
            self._mlp.wrappedValue = MiniCPM5SparseMoEBlock(config, layerIdx: layerIdx)
        } else {
            self._mlp.wrappedValue = MiniCPM5MLP(
                hiddenSize: config.hiddenSize,
                intermediateSize: config.intermediateSize
            )
        }
        self._inputLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._postAttentionLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
    }

    package func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        let attnOut = selfAttn(inputLayerNorm(x), mask: mask, cache: cache, probe: probe)
        let hidden = residualScale == 1.0 ? (x + attnOut) : (x + attnOut * residualScale)
        let normed = postAttentionLayerNorm(hidden)
        let mlpOut: MLXArray
        if let moe = mlp as? MiniCPM5SparseMoEBlock {
            mlpOut = moe(normed, probe: probe)
        } else if let dense = mlp as? MiniCPM5MLP {
            mlpOut = dense(normed)
        } else {
            preconditionFailure("MiniCPM5DecoderLayer missing MLP module")
        }
        return residualScale == 1.0 ? (hidden + mlpOut) : (hidden + mlpOut * residualScale)
    }
}
