import BasaltSolver
import Foundation
import MLX
import MLXNN

public enum SolverMath {
    public static func rmsNorm0(_ x: MLXArray, eps: Float = 1e-8) -> MLXArray {
        let f = x.asType(.float32)
        return f * MLX.rsqrt(MLX.mean(f * f, axis: -1, keepDims: true) + MLXArray(eps))
    }

    public static func l2Normalize(_ x: MLXArray, eps: Float = 1e-12) -> MLXArray {
        let f = x.asType(.float32)
        let norm = MLX.maximum(MLX.sqrt(MLX.sum(f * f, axis: -1, keepDims: true)), MLXArray(eps))
        return f / norm
    }

    public static func smoothDeltaNorm(_ delta: MLXArray) -> MLXArray {
        let f = delta.asType(.float32)
        return MLX.sqrt(MLX.mean(f * f, axis: -1) + MLXArray(Float(1e-8)))
    }

    public static func crelu(_ x: MLXArray, maxVal: Float = 1.0) -> MLXArray {
        clip(x.asType(.float32), min: Float(0), max: maxVal)
    }

    public static func screlu(_ x: MLXArray, maxVal: Float = 1.0) -> MLXArray {
        let c = crelu(x, maxVal: maxVal)
        return c * c
    }

    public static func clampQuantizationAware(_ x: MLXArray, limit: Float = 1.98) -> MLXArray {
        clip(x.asType(.float32), min: -limit, max: limit)
    }
}

public final class SolverAttention: Module {
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear

    let heads: Int
    let headDim: Int
    let scale: Float

    public init(dimensions: Int, heads: Int) {
        self.heads = heads
        self.headDim = dimensions / heads
        self.scale = 1.0 / sqrt(Float(self.headDim))
        _qProj.wrappedValue = Linear(dimensions, dimensions, bias: false)
        _kProj.wrappedValue = Linear(dimensions, dimensions, bias: false)
        _vProj.wrappedValue = Linear(dimensions, dimensions, bias: false)
        _oProj.wrappedValue = Linear(dimensions, dimensions, bias: false)
        super.init()
    }

    public func callAsFunction(_ queries: MLXArray, keysValues: MLXArray) -> MLXArray {
        let b = queries.dim(0)
        let lq = queries.dim(1)
        let lk = keysValues.dim(1)
        let q = qProj(queries).reshaped(b, lq, heads, headDim).transposed(0, 2, 1, 3)
        let k = kProj(keysValues).reshaped(b, lk, heads, headDim).transposed(0, 2, 1, 3)
        let v = vProj(keysValues).reshaped(b, lk, heads, headDim).transposed(0, 2, 1, 3)
        let attended = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: .none)
        let merged = attended.transposed(0, 2, 1, 3).reshaped(b, lq, heads * headDim)
        return oProj(merged)
    }
}

public final class SolverTransformerBlock: Module {
    @ModuleInfo(key: "norm1") var norm1: RMSNorm
    @ModuleInfo(key: "attn") var attn: SolverAttention
    @ModuleInfo(key: "norm2") var norm2: RMSNorm
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear

    public init(dimensions: Int, heads: Int, mlpMultiplier: Int = 2) {
        let hidden = dimensions * mlpMultiplier
        _norm1.wrappedValue = RMSNorm(dimensions: dimensions)
        _attn.wrappedValue = SolverAttention(dimensions: dimensions, heads: heads)
        _norm2.wrappedValue = RMSNorm(dimensions: dimensions)
        _fc1.wrappedValue = Linear(dimensions, hidden)
        _fc2.wrappedValue = Linear(hidden, dimensions)
        super.init()
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let n1 = norm1(x)
        let h = x + attn(n1, keysValues: n1)
        return h + fc2(silu(fc1(norm2(h))))
    }
}

public final class SolverConditionEncoder: Module {
    @ModuleInfo(key: "token_embed") var tokenEmbed: Embedding
    @ParameterInfo(key: "pos_embed") var posEmbed: MLXArray
    @ModuleInfo(key: "blocks") var blocks: [SolverTransformerBlock]

    public let config: SolverModelConfig

    public init(config: SolverModelConfig, layers: Int = 4, seed: UInt64 = 1) {
        self.config = config
        let d = config.latentDimensions
        _tokenEmbed.wrappedValue = Embedding(embeddingCount: config.vocabSize, dimensions: d)
        let key = MLXRandom.key(seed)
        _posEmbed.wrappedValue = MLXArray(Float(0.5)) * MLXRandom.normal([1, config.observationLength, d], dtype: .float32, key: key)
        _blocks.wrappedValue = (0 ..< layers).map { _ in
            SolverTransformerBlock(dimensions: d, heads: config.attentionHeads)
        }
        super.init()
    }

    public func callAsFunction(_ tokens: MLXArray) -> MLXArray {
        var h = tokenEmbed(tokens).asType(.float32) + posEmbed
        for block in blocks {
            h = block(h)
        }
        return SolverMath.rmsNorm0(MLX.mean(SolverMath.rmsNorm0(h), axis: 1))
    }
}

public final class SolverGoalEncoder: Module {
    @ModuleInfo(key: "goal_embed") var goalEmbed: Embedding
    @ParameterInfo(key: "goal_pos") var goalPos: MLXArray
    @ModuleInfo(key: "blocks") var blocks: [SolverTransformerBlock]

    public let config: SolverModelConfig
    public internal(set) var encodeGoalCallCount: Int = 0

    public init(config: SolverModelConfig, layers: Int = 2, seed: UInt64 = 2) {
        self.config = config
        let d = config.latentDimensions
        _goalEmbed.wrappedValue = Embedding(embeddingCount: config.goalVocabSize, dimensions: d)
        let key = MLXRandom.key(seed)
        _goalPos.wrappedValue = MLXArray(Float(0.5)) * MLXRandom.normal([1, config.goalLength, d], dtype: .float32, key: key)
        _blocks.wrappedValue = (0 ..< layers).map { _ in
            SolverTransformerBlock(dimensions: d, heads: config.attentionHeads)
        }
        super.init()
    }

    public func encodeGoalTokens(_ goalTokens: MLXArray) -> MLXArray {
        encodeGoalCallCount += 1
        var h = goalEmbed(goalTokens).asType(.float32) + goalPos
        for block in blocks {
            h = block(h)
        }
        return h
    }

    public func goalSubgoalSequence(from hGoal: MLXArray) -> MLXArray {
        let z0 = SolverMath.rmsNorm0(MLX.mean(hGoal, axis: 1, keepDims: true))
        let hNorm = SolverMath.rmsNorm0(hGoal)
        return concatenated([hNorm, z0], axis: 1)
    }
}

public final class SolverCrossSynthesis: Module {
    public static let virtualCondSlots = 4

    @ModuleInfo(key: "cond_expand") var condExpand: Linear
    @ModuleInfo(key: "cond_norm") var condNorm: RMSNorm
    @ModuleInfo(key: "goal_norm") var goalNorm: RMSNorm
    @ModuleInfo(key: "cond_cross") var condCross: SolverAttention
    @ModuleInfo(key: "goal_cross") var goalCross: SolverAttention
    @ModuleInfo(key: "cond_mlp_norm") var condMlpNorm: RMSNorm
    @ModuleInfo(key: "cond_fc1") var condFc1: Linear
    @ModuleInfo(key: "cond_fc2") var condFc2: Linear
    @ModuleInfo(key: "goal_mlp_norm") var goalMlpNorm: RMSNorm
    @ModuleInfo(key: "goal_fc1") var goalFc1: Linear
    @ModuleInfo(key: "goal_fc2") var goalFc2: Linear

    public let dimensions: Int

    public init(config: SolverModelConfig) {
        let d = config.latentDimensions
        self.dimensions = d
        _condExpand.wrappedValue = Linear(d, Self.virtualCondSlots * d)
        _condNorm.wrappedValue = RMSNorm(dimensions: d)
        _goalNorm.wrappedValue = RMSNorm(dimensions: d)
        _condCross.wrappedValue = SolverAttention(dimensions: d, heads: config.attentionHeads)
        _goalCross.wrappedValue = SolverAttention(dimensions: d, heads: config.attentionHeads)
        _condMlpNorm.wrappedValue = RMSNorm(dimensions: d)
        _condFc1.wrappedValue = Linear(d, d * 2)
        _condFc2.wrappedValue = Linear(d * 2, d)
        _goalMlpNorm.wrappedValue = RMSNorm(dimensions: d)
        _goalFc1.wrappedValue = Linear(d, d * 2)
        _goalFc2.wrappedValue = Linear(d * 2, d)
        super.init()
    }

    public func callAsFunction(zCond: MLXArray, hSubTemplate: MLXArray) -> (zTildeCond: MLXArray, zTildeSub: MLXArray, delta: MLXArray) {
        let b = zCond.dim(0)
        let d = dimensions
        let expanded = SolverMath.rmsNorm0(condExpand(zCond).reshaped(b, Self.virtualCondSlots, d))
        let hSub = broadcast(hSubTemplate, to: [b, hSubTemplate.dim(1), d])
        let cAttended = expanded + condCross(condNorm(expanded), keysValues: goalNorm(hSub))
        let gAttended = hSub + goalCross(goalNorm(hSub), keysValues: condNorm(expanded))
        let hTildeCond = cAttended + condFc2(silu(condFc1(condMlpNorm(cAttended))))
        let hTildeSub = gAttended + goalFc2(silu(goalFc1(goalMlpNorm(gAttended))))
        let zTildeCond = SolverMath.rmsNorm0(MLX.mean(hTildeCond, axis: 1))
        let lastIndex = hSubTemplate.dim(1) - 1
        let zTildeSub = SolverMath.rmsNorm0(hTildeSub[0..., lastIndex, 0...])
        return (zTildeCond, zTildeSub, zTildeSub - zTildeCond)
    }
}
