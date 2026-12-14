import BasaltEnvs
import BasaltSolver
import Foundation
import MLX
import MLXNN
import MLXOptimizers

public final class PhaseBucketHead: Module {
    @ModuleInfo(key: "fc1") public var fc1: Linear
    @ModuleInfo(key: "fc2") public var fc2: Linear
    @ModuleInfo(key: "score_head") public var scoreHead: Linear
    @ModuleInfo(key: "wdl_head") public var wdlHead: Linear
    @ModuleInfo(key: "mlh_head") public var mlhHead: Linear

    public let scoreScale: Float

    public init(inputDimensions: Int, hiddenDimensions: Int, scoreScale: Float = 410.0) {
        self.scoreScale = scoreScale
        _fc1.wrappedValue = Linear(inputDimensions, hiddenDimensions)
        _fc2.wrappedValue = Linear(hiddenDimensions, hiddenDimensions)
        _scoreHead.wrappedValue = Linear(hiddenDimensions, 1)
        _wdlHead.wrappedValue = Linear(hiddenDimensions, 3)
        _mlhHead.wrappedValue = Linear(hiddenDimensions, 1)
        super.init()
    }

    public func callAsFunction(_ h: MLXArray) -> (scoreCp: MLXArray, wdlLogits: MLXArray, mlh: MLXArray) {
        let a1 = SolverMath.screlu(fc1(h))
        let a2 = SolverMath.screlu(fc2(a1))
        let scoreCp = scoreHead(a2).squeezed(axis: -1) * MLXArray(scoreScale)
        let wdlLogits = wdlHead(a2)
        let mlh = softplus(mlhHead(a2).squeezed(axis: -1))
        return (scoreCp, wdlLogits, mlh)
    }

    public func clampWeights(limit: Float) {
        let clamped: [String: MLXArray] = [
            "fc1.weight": SolverMath.clampQuantizationAware(fc1.weight, limit: limit),
            "fc2.weight": SolverMath.clampQuantizationAware(fc2.weight, limit: limit),
            "score_head.weight": SolverMath.clampQuantizationAware(scoreHead.weight, limit: limit),
            "wdl_head.weight": SolverMath.clampQuantizationAware(wdlHead.weight, limit: limit),
            "mlh_head.weight": SolverMath.clampQuantizationAware(mlhHead.weight, limit: limit),
        ]
        update(parameters: ModuleParameters.unflattened(clamped))
    }
}

public struct AuxTrunkLatents {
    public let zTildeCond: MLXArray
    public let zTildeSub: MLXArray
    public let delta: MLXArray

    public init(zTildeCond: MLXArray, zTildeSub: MLXArray, delta: MLXArray) {
        self.zTildeCond = zTildeCond
        self.zTildeSub = zTildeSub
        self.delta = delta
    }

    public func stopped() -> AuxTrunkLatents {
        AuxTrunkLatents(
            zTildeCond: stopGradient(zTildeCond),
            zTildeSub: stopGradient(zTildeSub),
            delta: stopGradient(delta))
    }
}

public struct PhaseBucketAuxOutput {
    public let scoreCp: MLXArray
    public let wdlLogits: MLXArray
    public let mlh: MLXArray
    public let materialBalance: MLXArray
    public let legalMobility: MLXArray
    public let reductionProgress: MLXArray
}

public struct NNUEPhaseBucketBatch: Sendable {
    public let bucketIndices: [Int32]
    public let teacherEvalCp: [Float]
    public let outcomeZ: [Float]
    public let valueMask: [Float]
    public let mlhTargets: [Float]
    public let mlhMask: [Float]
    public let auxTargets: [SolverAuxiliaryTargets]?

    public init(
        samples: [TaggedChessTrainingSample],
        auxTargets: [SolverAuxiliaryTargets]? = nil
    ) {
        self.bucketIndices = samples.map { Int32($0.phaseBucket) }
        self.teacherEvalCp = samples.map { $0.record.evalCentipawns }
        self.outcomeZ = samples.map { $0.record.outcomeZ }
        self.valueMask = samples.map { $0.valueWeight }
        self.mlhTargets = samples.map { $0.mlhTarget }
        self.mlhMask = samples.map { $0.mlhWeight }
        self.auxTargets = auxTargets
    }
}

public struct NNUEAuxTrainMetrics: Sendable, Equatable {
    public let totalLoss: Float
    public let scoreLoss: Float
    public let wdlLoss: Float
    public let mlhLoss: Float
    public let auxLoss: Float
}

extension SolverAuxiliaryHeads {
    public func forwardPhaseBucketed(
        zTildeCond: MLXArray,
        zTildeSub: MLXArray,
        delta: MLXArray,
        bucketIndices: MLXArray
    ) -> PhaseBucketAuxOutput {
        let base = baseProjectionAndHeads(zTildeCond: zTildeCond, zTildeSub: zTildeSub, delta: delta)
        let h = base.h
        let b = h.dim(0)
        var scores: [MLXArray] = []
        var wdls: [MLXArray] = []
        var mlhs: [MLXArray] = []
        scores.reserveCapacity(phaseBuckets.count)
        wdls.reserveCapacity(phaseBuckets.count)
        mlhs.reserveCapacity(phaseBuckets.count)
        for head in phaseBuckets {
            let out = head(h)
            scores.append(out.scoreCp)
            wdls.append(out.wdlLogits)
            mlhs.append(out.mlh)
        }
        let allScores = stacked(scores, axis: 1)
        let allWDL = stacked(wdls, axis: 1)
        let allMLH = stacked(mlhs, axis: 1)

        let idx = stopGradient(clip(bucketIndices.asType(.int32), min: Int32(0), max: Int32(PhaseBucket.count - 1)))
        let idx1 = idx.expandedDimensions(axis: -1)
        let idx3 = MLX.broadcast(idx.reshaped(b, 1, 1), to: [b, 1, 3])
        return PhaseBucketAuxOutput(
            scoreCp: takeAlong(allScores, idx1, axis: 1).squeezed(axis: 1),
            wdlLogits: takeAlong(allWDL, idx3, axis: 1).squeezed(axis: 1),
            mlh: takeAlong(allMLH, idx1, axis: 1).squeezed(axis: 1),
            materialBalance: base.materialBalance,
            legalMobility: base.legalMobility,
            reductionProgress: base.reductionProgress
        )
    }

    public static func nnuePhaseBucketedLoss(
        heads: SolverAuxiliaryHeads,
        trunk: AuxTrunkLatents,
        batch: NNUEPhaseBucketBatch,
        config: NNUELossConfig = NNUELossConfig()
    ) -> (total: MLXArray, score: MLXArray, wdl: MLXArray, mlh: MLXArray, aux: MLXArray) {
        let bucketArr = MLXArray(batch.bucketIndices)
        let out = heads.forwardPhaseBucketed(
            zTildeCond: trunk.zTildeCond, zTildeSub: trunk.zTildeSub, delta: trunk.delta, bucketIndices: bucketArr)
        let teacherArr = MLXArray(batch.teacherEvalCp)
        let zArr = MLXArray(batch.outcomeZ)
        let valMask = MLXArray(batch.valueMask)
        let nnue = SolverLosses.nnueCombinedLoss(
            scorePredCp: out.scoreCp, wdlLogits: out.wdlLogits,
            teacherEvalCp: teacherArr, outcomeZ: zArr, mask: valMask, config: config)
        let mlhErr = SolverPhaseTwoTrainer.huberLoss(out.mlh - MLXArray(batch.mlhTargets))
        let mlhLoss = SolverLosses.maskedMean(mlhErr, mask: MLXArray(batch.mlhMask))
        let auxLoss: MLXArray
        if let auxTargets = batch.auxTargets {
            let tMat = MLXArray(auxTargets.map(\.materialBalance))
            let tMob = MLXArray(auxTargets.map(\.legalMobility))
            let tProg = MLXArray(auxTargets.map(\.reductionProgress))
            auxLoss = MLX.mean((out.materialBalance - tMat).square())
                + MLX.mean((out.legalMobility - tMob).square())
                + MLX.mean((out.reductionProgress - tProg).square())
        } else {
            auxLoss = MLXArray(Float(0))
        }
        let total = nnue.total + MLXArray(config.mlhWeight) * mlhLoss + auxLoss
        return (total, nnue.score, nnue.wdl, mlhLoss, auxLoss)
    }

    public static func trainPhaseBucketedStep(
        heads: SolverAuxiliaryHeads,
        optimizer: AdamW,
        trunk: AuxTrunkLatents,
        batch: NNUEPhaseBucketBatch,
        config: NNUELossConfig = NNUELossConfig()
    ) -> NNUEAuxTrainMetrics {
        let stoppedTrunk = trunk.stopped()
        let vg = valueAndGrad(model: heads) { mod, _ -> [MLXArray] in
            let losses = Self.nnuePhaseBucketedLoss(
                heads: mod, trunk: stoppedTrunk, batch: batch, config: config)
            return [losses.total, losses.score, losses.wdl, losses.mlh, losses.aux]
        }
        let (vals, grads) = vg(heads, [])
        optimizer.update(model: heads, gradients: grads)
        if let limit = config.quantWeightLimit {
            for bucket in heads.phaseBuckets { bucket.clampWeights(limit: limit) }
        }
        eval(vals, optimizer, heads.parameters())
        return NNUEAuxTrainMetrics(
            totalLoss: vals[0].item(Float.self),
            scoreLoss: vals[1].item(Float.self),
            wdlLoss: vals[2].item(Float.self),
            mlhLoss: vals[3].item(Float.self),
            auxLoss: vals[4].item(Float.self)
        )
    }
}
