import BasaltEnvs
import BasaltSolver
import Foundation
import MLX
import MLXNN
import MLXOptimizers

public final class SolverAuxiliaryHeads: Module {
    @ModuleInfo(key: "proj") public var proj: Linear
    @ModuleInfo(key: "material_head") public var materialHead: Linear
    @ModuleInfo(key: "mobility_head") public var mobilityHead: Linear
    @ModuleInfo(key: "progress_head") public var progressHead: Linear
    @ModuleInfo(key: "phase_buckets") public var phaseBuckets: [PhaseBucketHead]

    public init(latentDimensions: Int) {
        let hidden = max(32, latentDimensions)
        let bucketHidden = max(16, hidden / 2)
        _proj.wrappedValue = Linear(3 * latentDimensions, hidden)
        _materialHead.wrappedValue = Linear(hidden, 1)
        _mobilityHead.wrappedValue = Linear(hidden, 1)
        _progressHead.wrappedValue = Linear(hidden, 1)
        _phaseBuckets.wrappedValue = (0 ..< PhaseBucket.count).map { _ in
            PhaseBucketHead(inputDimensions: hidden, hiddenDimensions: bucketHidden)
        }
        super.init()
    }

    func baseProjectionAndHeads(
        zTildeCond: MLXArray,
        zTildeSub: MLXArray,
        delta: MLXArray
    ) -> (h: MLXArray, materialBalance: MLXArray, legalMobility: MLXArray, reductionProgress: MLXArray) {
        let h = silu(proj(concatenated([zTildeCond, zTildeSub, delta], axis: -1).asType(.float32)))
        let material = tanh(materialHead(h).squeezed(axis: -1))
        let mobility = sigmoid(mobilityHead(h).squeezed(axis: -1))
        let progress = sigmoid(progressHead(h).squeezed(axis: -1))
        return (h, material, mobility, progress)
    }

    public func callAsFunction(
        zTildeCond: MLXArray,
        zTildeSub: MLXArray,
        delta: MLXArray
    ) -> (materialBalance: MLXArray, legalMobility: MLXArray, reductionProgress: MLXArray) {
        let base = baseProjectionAndHeads(zTildeCond: zTildeCond, zTildeSub: zTildeSub, delta: delta)
        return (base.materialBalance, base.legalMobility, base.reductionProgress)
    }

    public static func loss(
        heads: SolverAuxiliaryHeads,
        trunk: (zTildeCond: MLXArray, zTildeSub: MLXArray, delta: MLXArray),
        targets: [SolverAuxiliaryTargets]
    ) -> MLXArray {
        let preds = heads(zTildeCond: trunk.zTildeCond, zTildeSub: trunk.zTildeSub, delta: trunk.delta)
        let targetMat = MLXArray(targets.map(\.materialBalance))
        let targetMob = MLXArray(targets.map(\.legalMobility))
        let targetProg = MLXArray(targets.map(\.reductionProgress))
        let lMat = MLX.mean((preds.materialBalance - targetMat).square())
        let lMob = MLX.mean((preds.legalMobility - targetMob).square())
        let lProg = MLX.mean((preds.reductionProgress - targetProg).square())
        return lMat + lMob + lProg
    }

    public static func trainStep(
        heads: SolverAuxiliaryHeads,
        optimizer: AdamW,
        trunk: (zTildeCond: MLXArray, zTildeSub: MLXArray, delta: MLXArray),
        targets: [SolverAuxiliaryTargets]
    ) -> Float {
        let stoppedCond = stopGradient(trunk.zTildeCond)
        let stoppedSub = stopGradient(trunk.zTildeSub)
        let stoppedDelta = stopGradient(trunk.delta)
        let vg = valueAndGrad(model: heads) { mod, _ -> [MLXArray] in
            [Self.loss(heads: mod, trunk: (stoppedCond, stoppedSub, stoppedDelta), targets: targets)]
        }
        let (vals, grads) = vg(heads, [])
        optimizer.update(model: heads, gradients: grads)
        eval(vals, optimizer, heads.parameters())
        return vals[0].item(Float.self)
    }
}
