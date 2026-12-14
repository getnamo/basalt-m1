import BasaltSolver
import Foundation
import MLX
import MLXNN
import MLXOptimizers

public final class DepthRegulatorModule: Module {
    @ParameterInfo(key: "weights") public var weights: MLXArray
    @ParameterInfo(key: "bias") public var bias: MLXArray

    public let sigmaD: Float
    public let dCap: Float

    public init(config: DepthRegulatorConfig = DepthRegulatorConfig()) {
        self.sigmaD = config.sigmaD
        self.dCap = config.dCap
        _weights.wrappedValue = MLXArray([config.weights.distance, config.weights.focus, config.weights.curiosity, config.weights.entropy])
        _bias.wrappedValue = MLXArray([config.bias])
        super.init()
    }

    public func psi(features: MLXArray) -> MLXArray {
        sigmoid(matmul(features.asType(.float32), weights.reshaped(4, 1)).squeezed(axis: -1) + bias)
    }

    public func logProbabilities(features: MLXArray, allowedMask: MLXArray) -> MLXArray {
        let p = psi(features: features).expandedDimensions(axis: -1)
        let bins = MLXArray((0 ..< 6).map(Float.init)).reshaped(1, 6)
        let diff = bins - MLXArray(Float(5)) * p
        let logits = -(diff * diff) / MLXArray(Float(2) * sigmaD * sigmaD)
        let masked = MLX.where(allowedMask, logits, MLXArray(-Float.infinity, dtype: .float32))
        let maxL = stopGradient(MLX.max(MLX.where(allowedMask, masked, MLXArray(-1e9, dtype: .float32)), axis: -1, keepDims: true))
        let sumExp = MLX.sum(MLX.where(allowedMask, MLX.exp(masked - maxL), MLXArray(Float(0))), axis: -1, keepDims: true)
        let logZ = maxL + MLX.log(MLX.maximum(sumExp, MLXArray(Float(1e-12))))
        return masked - logZ
    }

    public func snapshotConfig() -> DepthRegulatorConfig {
        let w = weights.asArray(Float.self)
        let b = bias.asArray(Float.self).first ?? -0.7
        return DepthRegulatorConfig(
            weights: DepthRegulatorWeights(distance: w[0], focus: w[1], curiosity: w[2], entropy: w[3]),
            bias: b, sigmaD: sigmaD, dCap: dCap)
    }
}

public enum SolverPhaseThreeTrainer {
    public struct StepBatch {
        public let features: MLXArray
        public let allowedMask: MLXArray
        public let chosenBins: MLXArray
        public let advantages: MLXArray
        public let teacherProbs: MLXArray?

        public init(features: MLXArray, allowedMask: MLXArray, chosenBins: MLXArray, advantages: MLXArray, teacherProbs: MLXArray? = nil) {
            self.features = features
            self.allowedMask = allowedMask
            self.chosenBins = chosenBins
            self.advantages = advantages
            self.teacherProbs = teacherProbs
        }
    }

    public static func trainDepthStep(
        regulator: DepthRegulatorModule,
        optimizer: AdamW,
        batch: StepBatch,
        betaKL: Float = 0.05
    ) -> Float {
        let vg = valueAndGrad(model: regulator) { mod, arrays -> [MLXArray] in
            let logP = mod.logProbabilities(features: arrays[0], allowedMask: batch.allowedMask)
            let safeLogP = MLX.where(batch.allowedMask, logP, MLXArray(Float(0)))
            let pickedLogP = takeAlong(safeLogP, stopGradient(batch.chosenBins).expandedDimensions(axis: -1), axis: -1).squeezed(axis: -1)
            let pgLoss = -MLX.mean(pickedLogP * stopGradient(batch.advantages))
            let klLoss: MLXArray
            if let tProbs = batch.teacherProbs, betaKL > 0 {
                let tp = MLX.where(batch.allowedMask, tProbs.asType(.float32), MLXArray(Float(0)))
                let logTP = MLX.log(MLX.maximum(tp, MLXArray(Float(1e-8))))
                let kl = MLX.sum(MLX.where(batch.allowedMask, tp * (logTP - safeLogP), MLXArray(Float(0))), axis: -1)
                klLoss = MLXArray(betaKL) * MLX.mean(kl)
            } else {
                klLoss = MLXArray(Float(0))
            }
            return [pgLoss + klLoss]
        }
        let (vals, grads) = vg(regulator, [batch.features])
        optimizer.update(model: regulator, gradients: grads)
        eval(vals, optimizer, regulator.parameters())
        return vals[0].item(Float.self)
    }
}
