import BasaltEnvs
import BasaltSolver
import Foundation
import MLX

struct RolloutCosineStats {
    var model: [Double]
    var identity: [Double]
    var shift: [Double]
    var counts: [Double]

    init(horizon: Int) {
        self.model = [Double](repeating: 0, count: horizon)
        self.identity = [Double](repeating: 0, count: horizon)
        self.shift = [Double](repeating: 0, count: horizon)
        self.counts = [Double](repeating: 0, count: horizon)
    }
}

extension SolverPhaseOneTrainer {
    public static func validate(
        model: SolverDualLatentModel,
        bankS: OnlineSphericalEMeansBank,
        bankO: OnlineSphericalEMeansBank,
        batches: [PhaseOneBatch],
        horizon: Int = 8
    ) -> PhaseOneValidationStats {
        var sqErrors: [Float] = []
        var correctAct = 0
        var totalAct = 0
        var rollStats = RolloutCosineStats(horizon: horizon)

        for batch in batches {
            let t = DualLatentBatchTensors(batch)
            let b = t.tokens.dim(0)
            let z0 = stopGradient(model.emaCondEncoder(t.tokens[0..., 0, 0...]))
            let z1 = stopGradient(model.emaCondEncoder(t.tokens[0..., 1, 0...]))
            let u1 = model.inverseModel(zStart: z0, zEnd: z1, horizon: 1)
            let preds = argMax(model.actionClassifier(u1), axis: -1).asArray(Int32.self)
            let trues = t.actions[0..., 0].asArray(Int32.self)
            let mask0 = t.validTransition[0..., 0].asArray(Float.self)
            for row in 0 ..< b where mask0[row] > 0 {
                totalAct += 1
                if preds[row] == trues[row] { correctAct += 1 }
            }

            let uHat0 = model.actionEncoder.encodeSingle(z: z0, actions: t.actions[0..., 0])
            let oneStepErr = SolverLosses.coordinateMSE(model.predictor.step(z: z0, operatorVector: uHat0), z1).asArray(Float.self)
            for row in 0 ..< b where mask0[row] > 0 { sqErrors.append(oneStepErr[row]) }

            let kMax = min(horizon, t.tokens.dim(1) - 1)
            accumulateRollout(model: model, tensors: t, z0: z0, kMax: kMax, stats: &rollStats)
        }

        let n = max(1, sqErrors.count)
        let mu = sqErrors.reduce(Float(0), +) / Float(n)
        let variance = sqErrors.reduce(Float(0)) { $0 + ($1 - mu) * ($1 - mu) } / Float(n)
        return PhaseOneValidationStats(
            muError: mu,
            sigmaErrorSq: variance,
            top1ActionAccuracy: totalAct > 0 ? Float(correctAct) / Float(totalAct) : 0,
            rolloutCosines: (0 ..< horizon).map { rollStats.counts[$0] > 0 ? Float(rollStats.model[$0] / rollStats.counts[$0]) : 0 },
            identityCosines: (0 ..< horizon).map { rollStats.counts[$0] > 0 ? Float(rollStats.identity[$0] / rollStats.counts[$0]) : 0 },
            shiftCosines: (0 ..< horizon).map { rollStats.counts[$0] > 0 ? Float(rollStats.shift[$0] / rollStats.counts[$0]) : 0 },
            bankSUtilization: utilization(of: bankS),
            bankOUtilization: utilization(of: bankO)
        )
    }

    private static func accumulateRollout(
        model: SolverDualLatentModel,
        tensors: DualLatentBatchTensors,
        z0: MLXArray,
        kMax: Int,
        stats: inout RolloutCosineStats
    ) {
        guard kMax >= 1 else { return }
        let b = z0.dim(0)
        var zRoll = z0
        for k in 1 ... kMax {
            let target = stopGradient(model.emaCondEncoder(tensors.tokens[0..., k, 0...]))
            let uHat = model.actionEncoder.encodeSingle(z: zRoll, actions: tensors.actions[0..., k - 1])
            zRoll = model.predictor.step(z: zRoll, operatorVector: uHat)
            let rowMask = tensors.validTransition[0..., k - 1].asArray(Float.self)
            let cMod = cosineRows(zRoll, target)
            let cId = cosineRows(z0, target)
            let cSh = cosineRows(zRoll - z0, target - z0)
            for row in 0 ..< b where rowMask[row] > 0 {
                stats.model[k - 1] += Double(cMod[row])
                stats.identity[k - 1] += Double(cId[row])
                stats.shift[k - 1] += Double(cSh[row])
                stats.counts[k - 1] += 1
            }
        }
    }

    private static func cosineRows(_ a: MLXArray, _ b: MLXArray) -> [Float] {
        let an = SolverMath.l2Normalize(a)
        let bn = SolverMath.l2Normalize(b)
        return MLX.sum(an * bn, axis: -1).asArray(Float.self)
    }

    private static func utilization(of bank: OnlineSphericalEMeansBank) -> Float {
        guard bank.isInitialized else { return 0 }
        let alive = bank.weights.asArray(Float.self).count { $0 >= bank.config.deadWeightCutoff }
        return Float(alive) / Float(max(1, bank.config.clusters))
    }
}
