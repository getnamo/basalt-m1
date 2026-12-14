import BasaltSolver
import Foundation
import MLX
import MLXNN

public final class SolverInverseModel: Module {
    @ModuleInfo(key: "horizon_embed") var horizonEmbed: Embedding
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear
    @ModuleInfo(key: "fc3") var fc3: Linear

    public init(config: SolverModelConfig) {
        let d = config.latentDimensions
        let op = config.operatorDimensions
        let hDim = max(16, op)
        _horizonEmbed.wrappedValue = Embedding(embeddingCount: SolverModelConfig.horizons.upperBound, dimensions: hDim)
        _fc1.wrappedValue = Linear(2 * d + hDim, d)
        _fc2.wrappedValue = Linear(d, d)
        _fc3.wrappedValue = Linear(d, op)
        super.init()
    }

    public func callAsFunction(zStart: MLXArray, zEnd: MLXArray, horizon: Int) -> MLXArray {
        let b = zStart.dim(0)
        let idx = MLXArray([Int32(max(0, min(horizon - 1, SolverModelConfig.horizons.upperBound - 1)))])
        let hVec = broadcast(horizonEmbed(idx), to: [b, horizonEmbed.weight.dim(1)])
        let joined = concatenated([zStart, zEnd, hVec], axis: -1)
        let h = silu(fc1(joined))
        return SolverMath.l2Normalize(fc3(h + silu(fc2(h))))
    }
}

public final class SolverActionEncoder: Module {
    @ModuleInfo(key: "action_embed") var actionEmbed: Embedding
    @ModuleInfo(key: "horizon_embed") var horizonEmbed: Embedding
    @ModuleInfo(key: "single_fc1") var singleFc1: Linear
    @ModuleInfo(key: "single_fc2") var singleFc2: Linear
    @ModuleInfo(key: "macro_fc1") var macroFc1: Linear
    @ModuleInfo(key: "macro_fc2") var macroFc2: Linear

    public let opDimensions: Int

    public init(config: SolverModelConfig) {
        let d = config.latentDimensions
        let op = config.operatorDimensions
        let hDim = max(16, op)
        self.opDimensions = op
        _actionEmbed.wrappedValue = Embedding(embeddingCount: config.actionCount, dimensions: op)
        _horizonEmbed.wrappedValue = Embedding(embeddingCount: SolverModelConfig.horizons.upperBound, dimensions: hDim)
        _singleFc1.wrappedValue = Linear(d + op, d)
        _singleFc2.wrappedValue = Linear(d, op)
        _macroFc1.wrappedValue = Linear(d + op + hDim, d)
        _macroFc2.wrappedValue = Linear(d, op)
        super.init()
    }

    public func encodeSingle(z: MLXArray, actions: MLXArray) -> MLXArray {
        let emb = actionEmbed(actions)
        let h = silu(singleFc1(concatenated([z, emb], axis: -1)))
        return SolverMath.l2Normalize(singleFc2(h))
    }

    public func encodeMacro(z: MLXArray, actionSequence: MLXArray, horizon: Int) -> MLXArray {
        let b = z.dim(0)
        let seqEmb = actionEmbed(actionSequence)
        let pooled = MLX.mean(seqEmb, axis: 1)
        let idx = MLXArray([Int32(max(0, min(horizon - 1, SolverModelConfig.horizons.upperBound - 1)))])
        let hVec = broadcast(horizonEmbed(idx), to: [b, horizonEmbed.weight.dim(1)])
        let h = silu(macroFc1(concatenated([z, pooled, hVec], axis: -1)))
        return SolverMath.l2Normalize(macroFc2(h))
    }
}

public final class SolverActionClassifier: Module {
    @ParameterInfo(key: "weights") var weights: MLXArray
    @ParameterInfo(key: "log_scale") var logScale: MLXArray

    public let maxScale: Float

    public init(config: SolverModelConfig, initialScale: Float = 16.0, maxScale: Float = 64.0, seed: UInt64 = 3) {
        self.maxScale = maxScale
        let key = MLXRandom.key(seed)
        _weights.wrappedValue = MLXRandom.normal([config.actionCount, config.operatorDimensions], dtype: .float32, key: key) * MLXArray(Float(0.05))
        _logScale.wrappedValue = MLXArray([Float(log(initialScale))])
        super.init()
    }

    public var currentScale: MLXArray {
        MLX.minimum(MLXArray(maxScale), MLX.exp(logScale))
    }

    public func callAsFunction(_ u: MLXArray) -> MLXArray {
        let w = SolverMath.l2Normalize(weights)
        let cosSim = matmul(SolverMath.l2Normalize(u), w.swappedAxes(-1, -2))
        return currentScale * cosSim
    }
}

public final class SolverTurnPredictor: Module {
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear

    public init(config: SolverModelConfig) {
        let hidden = max(32, config.operatorDimensions * 2)
        _fc1.wrappedValue = Linear(config.latentDimensions + config.operatorDimensions, hidden)
        _fc2.wrappedValue = Linear(hidden, 1)
        super.init()
    }

    public func logits(z: MLXArray, uHat: MLXArray) -> MLXArray {
        fc2(silu(fc1(concatenated([z, uHat], axis: -1)))).squeezed(axis: -1)
    }

    public func probabilities(z: MLXArray, uHat: MLXArray) -> MLXArray {
        sigmoid(logits(z: z, uHat: uHat))
    }
}

public final class SolverPredictor: Module {
    @ModuleInfo(key: "step_fc1") var stepFc1: Linear
    @ModuleInfo(key: "step_fc2") var stepFc2: Linear
    @ModuleInfo(key: "macro_horizon_embed") var macroHorizonEmbed: Embedding
    @ModuleInfo(key: "macro_fc1") var macroFc1: Linear
    @ModuleInfo(key: "macro_fc2") var macroFc2: Linear

    public init(config: SolverModelConfig) {
        let d = config.latentDimensions
        let op = config.operatorDimensions
        let hDim = max(16, op)
        _stepFc1.wrappedValue = Linear(d + op, d)
        _stepFc2.wrappedValue = Linear(d, d)
        _macroHorizonEmbed.wrappedValue = Embedding(embeddingCount: SolverModelConfig.horizons.upperBound, dimensions: hDim)
        _macroFc1.wrappedValue = Linear(d + op + hDim, d)
        _macroFc2.wrappedValue = Linear(d, d)
        super.init()
    }

    public func step(z: MLXArray, operatorVector u: MLXArray) -> MLXArray {
        let residual = stepFc2(silu(stepFc1(concatenated([z, u], axis: -1))))
        return SolverMath.rmsNorm0(z + residual)
    }

    public func macroStep(z: MLXArray, operatorVector u: MLXArray, horizon: Int) -> MLXArray {
        let b = z.dim(0)
        let idx = MLXArray([Int32(max(0, min(horizon - 1, SolverModelConfig.horizons.upperBound - 1)))])
        let hVec = broadcast(macroHorizonEmbed(idx), to: [b, macroHorizonEmbed.weight.dim(1)])
        let residual = macroFc2(silu(macroFc1(concatenated([z, u, hVec], axis: -1))))
        return SolverMath.rmsNorm0(z + residual)
    }
}
