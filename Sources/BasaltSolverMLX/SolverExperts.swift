import BasaltSolver
import Foundation
import MLX
import MLXNN

public final class TacticalExpert: Module {
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear

    public init(config: SolverModelConfig) {
        let d = config.latentDimensions
        let hidden = max(64, d)
        _fc1.wrappedValue = Linear(2 * d, hidden)
        _fc2.wrappedValue = Linear(hidden, config.operatorDimensions)
        super.init()
    }

    public func callAsFunction(zTildeCond: MLXArray, delta: MLXArray) -> MLXArray {
        fc2(silu(fc1(concatenated([zTildeCond, delta], axis: -1))))
    }
}

public final class StructuralExpert: Module {
    @ModuleInfo(key: "selector_proj") var selectorProj: Linear
    @ModuleInfo(key: "reflectors") var reflectors: [Linear]
    @ModuleInfo(key: "out_proj") var outProj: Linear

    public let reflectionCount: Int
    public let latentDimensions: Int
    public let opDimensions: Int
    public let tauSelector: Float

    public init(config: SolverModelConfig, reflectionCount: Int = 3, tauSelector: Float = 0.1) {
        let d = config.latentDimensions
        let op = config.operatorDimensions
        self.reflectionCount = reflectionCount
        self.latentDimensions = d
        self.opDimensions = op
        self.tauSelector = tauSelector
        _selectorProj.wrappedValue = Linear(2 * d, op)
        _reflectors.wrappedValue = (0 ..< reflectionCount).map { _ in Linear(op, d) }
        _outProj.wrappedValue = Linear(d, op)
        super.init()
    }

    public func selectPrototype(zTildeCond: MLXArray, delta: MLXArray, centroids: MLXArray) -> MLXArray {
        let q = SolverMath.l2Normalize(selectorProj(concatenated([zTildeCond, delta], axis: -1)))
        let c = centroids.asType(.float32)
        let sims = matmul(q, c.swappedAxes(-1, -2)) / MLXArray(tauSelector)
        let alpha = softmax(sims, axis: -1)
        let cSoft = matmul(alpha, c)
        let kStar = stopGradient(argMax(alpha, axis: -1))
        let cHard = stopGradient(c[kStar])
        return cHard + (cSoft - stopGradient(cSoft))
    }

    public func reflectionVectors(from prototype: MLXArray) -> [MLXArray] {
        reflectors.map { $0(prototype).asType(.float32) }
    }

    public static func applyHouseholderReflections(_ vectors: [MLXArray], to state: MLXArray) -> MLXArray {
        var z = state.asType(.float32)
        let eps = MLXArray(Float(1e-6))
        for rawV in vectors {
            let v = rawV.asType(.float32)
            let vHat = v * MLX.rsqrt(MLX.sum(v * v, axis: -1, keepDims: true) + eps)
            let dot = MLX.sum(z * vHat, axis: -1, keepDims: true)
            z = z - MLXArray(Float(2)) * dot * vHat
        }
        return z
    }

    public func callAsFunction(zTildeCond: MLXArray, delta: MLXArray, bankCentroids: MLXArray) -> MLXArray {
        let cST = selectPrototype(zTildeCond: zTildeCond, delta: delta, centroids: bankCentroids)
        let refs = reflectionVectors(from: cST)
        let zRot = Self.applyHouseholderReflections(refs, to: zTildeCond)
        return cST + outProj(zRot) / MLXArray(sqrt(Float(opDimensions)))
    }
}

public final class SubgoalExpertModule: Module {
    @ModuleInfo(key: "gate") var gate: Linear
    @ModuleInfo(key: "alpha_heads") var alphaHeads: [Linear]
    @ModuleInfo(key: "delta_heads") var deltaHeads: [Linear]

    public let expertCount: Int = 2
    public internal(set) var callCount: Int = 0

    public init(config: SolverModelConfig) {
        let d = config.latentDimensions
        let inDim = 3 * d
        _gate.wrappedValue = Linear(inDim, 2)
        _alphaHeads.wrappedValue = (0 ..< 2).map { _ in Linear(inDim, 1) }
        _deltaHeads.wrappedValue = (0 ..< 2).map { _ in Linear(inDim, d) }
        super.init()
    }

    public func callAsFunction(zCond: MLXArray, zSub: MLXArray, zGoalCond: MLXArray) -> MLXArray {
        callCount += 1
        let input = concatenated([zCond.asType(.float32), zSub.asType(.float32), zGoalCond.asType(.float32)], axis: -1)
        let weights = softmax(gate(input), axis: -1)
        var blendedAlpha = MLXArray.zeros([zCond.dim(0), 1], dtype: .float32)
        var blendedDelta = MLXArray.zeros(like: zCond.asType(.float32))
        for m in 0 ..< expertCount {
            let wm = weights[0..., m ..< (m + 1)]
            let am = sigmoid(alphaHeads[m](input).asType(.float32))
            let dm = deltaHeads[m](input).asType(.float32)
            blendedAlpha = blendedAlpha + wm * am
            blendedDelta = blendedDelta + wm * dm
        }
        let mixed = (MLXArray(Float(1)) - blendedAlpha) * zCond.asType(.float32)
            + blendedAlpha * zGoalCond.asType(.float32) + blendedDelta
        return SolverMath.rmsNorm0(mixed)
    }
}

public final class VerifierModule: Module {
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "val_head") var valHead: Linear
    @ModuleInfo(key: "win_head") var winHead: Linear
    @ModuleInfo(key: "loss_head") var lossHead: Linear

    public init(config: SolverModelConfig) {
        let d = config.latentDimensions
        let hidden = max(64, d)
        _fc1.wrappedValue = Linear(3 * d, hidden)
        _valHead.wrappedValue = Linear(hidden, 1)
        _winHead.wrappedValue = Linear(hidden, 1)
        _lossHead.wrappedValue = Linear(hidden, 1)
        super.init()
    }

    public func callAsFunction(zTildeCond: MLXArray, zTildeSub: MLXArray, delta: MLXArray) -> (value: MLXArray, dWin: MLXArray, dLoss: MLXArray) {
        let h = silu(fc1(concatenated([zTildeCond, zTildeSub, delta], axis: -1)).asType(.float32))
        let val = tanh(valHead(h).squeezed(axis: -1))
        let dWin = softplus(winHead(h).squeezed(axis: -1))
        let dLoss = softplus(lossHead(h).squeezed(axis: -1))
        return (val, dWin, dLoss)
    }
}
