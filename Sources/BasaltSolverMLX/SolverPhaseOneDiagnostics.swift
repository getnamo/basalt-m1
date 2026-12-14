import BasaltCore
import BasaltEnvs
import BasaltSolver
import Foundation
import MLX
import MLXNN

public struct PhaseOneFullReport: Sendable {
    public let val: PhaseOneValidationStats
    public let minCoordStd: Float
    public let meanNormRatio: Float
    public let top1ByHorizon: [Float]
    public let actionCosByHorizon: [Float]
    public let crossHorizonCos: [Float]
    public let macroMSE: Float
    public let macroIdentityMSE: Float
    public let macroShuffledMSE: Float
    public let stateSubFollowCos: Float
    public let stateSubOldTargetCos: Float
    public let sameActionCos: Float
    public let diffActionCos: Float
    public let deficitEffectiveRank: Float
    public let deficitMeanPairCos: Float
    public let turnMinorityRecall: Float
    public let turnMacroF1: Float
    public let winnerTermDeltaNorm: Float
    public let loserTermDeltaNorm: Float
    public let qSoftEntropy: Float
    public let logKS: Float
    public let maxLatentRMSDiff: Float
    public let maxOpNormDiff: Float
}

public enum SolverPhaseOneDiagnostics {
    public static func evaluate(
        model: SolverDualLatentModel,
        bankS: OnlineSphericalEMeansBank,
        bankO: OnlineSphericalEMeansBank,
        batches: [PhaseOneBatch],
        goalTokens: [UInt8]
    ) -> PhaseOneFullReport {
        let val = SolverPhaseOneTrainer.validate(model: model, bankS: bankS, bankO: bankO, batches: batches)
        let flat = batches.flatMap { b -> [MLXArray] in
            let t = DualLatentBatchTensors(b)
            return [stopGradient(model.emaCondEncoder(t.tokens[0..., 0, 0...]))]
        }
        let zAll = concatenated(flat, axis: 0)
        let zStats = representationStats(zAll)

        let goalArr = MLXArray(goalTokens.map(Int32.init)).reshaped(1, goalTokens.count)
        let hSub = stopGradient(model.goalEncoder.goalSubgoalSequence(from: model.goalEncoder.encodeGoalTokens(goalArr)))
        let t0 = DualLatentBatchTensors(batches[0])
        let delta0 = stopGradient(model.crossSynth(zCond: flat[0], hSubTemplate: hSub).delta)
        let defStats = deficitStats(delta0)
        let assignS = bankS.assign(delta0)
        let entropy = meanEntropy(assignS.soft)
        let opStats = operatorDiagnostics(model: model, t: t0, z0: flat[0])
        let termStats = terminalNormStats(model: model, batches: batches, hSub: hSub)
        let turnStats = turnDiagnostics(model: model, t: t0, z0: flat[0])

        return PhaseOneFullReport(
            val: val, minCoordStd: zStats.minStd, meanNormRatio: zStats.meanRatio,
            top1ByHorizon: opStats.top1, actionCosByHorizon: opStats.uCos, crossHorizonCos: opStats.crossCos,
            macroMSE: opStats.macroMSE, macroIdentityMSE: opStats.macroIdMSE, macroShuffledMSE: opStats.macroShufMSE,
            stateSubFollowCos: opStats.subFollowCos, stateSubOldTargetCos: opStats.subOldCos,
            sameActionCos: opStats.sameCos, diffActionCos: opStats.diffCos,
            deficitEffectiveRank: defStats.effRank, deficitMeanPairCos: defStats.pairCos,
            turnMinorityRecall: turnStats.recall, turnMacroF1: turnStats.macroF1,
            winnerTermDeltaNorm: termStats.winnerNorm, loserTermDeltaNorm: termStats.loserNorm,
            qSoftEntropy: entropy, logKS: log(Float(bankS.config.clusters)),
            maxLatentRMSDiff: zStats.maxRMSDiff, maxOpNormDiff: opStats.maxNormDiff
        )
    }

    private static func representationStats(_ z: MLXArray) -> (minStd: Float, meanRatio: Float, maxRMSDiff: Float) {
        let f = z.asType(.float32)
        let meanVec = MLX.mean(f, axis: 0)
        let centered = f - meanVec.expandedDimensions(axis: 0)
        let variance = MLX.sum(centered * centered, axis: 0) / MLXArray(Float(max(1, f.dim(0) - 1)))
        let minStd = MLX.min(MLX.sqrt(variance)).item(Float.self)
        let meanRatio = (MLX.sqrt(MLX.sum(meanVec * meanVec)) / MLXArray(sqrt(Float(f.dim(1))))).item(Float.self)
        let rms = MLX.sqrt(MLX.mean(f * f, axis: -1))
        let maxRMSDiff = MLX.max(MLX.abs(rms - MLXArray(Float(1)))).item(Float.self)
        return (minStd, meanRatio, maxRMSDiff)
    }

    private static func deficitStats(_ deltas: MLXArray) -> (effRank: Float, pairCos: Float) {
        let v = SolverMath.l2Normalize(deltas)
        let n = Float(max(1, v.dim(0)))
        let cov = matmul(v.swappedAxes(-1, -2), v) / MLXArray(n)
        let pairMat = matmul(v, v.swappedAxes(-1, -2))
        let eye = MLXArray.identity(v.dim(0), type: Float.self)
        let offSum = MLX.sum(pairMat * (MLXArray(Float(1)) - eye)).item(Float.self)
        let pairCos = offSum / max(1, n * (n - 1))
        let hostCov = cov.asArray(Float.self)
        let d = v.dim(1)
        let trace = (0 ..< d).reduce(Float(0)) { $0 + hostCov[$1 * d + $1] }
        var sqSum: Float = 0
        for row in 0 ..< d {
            for col in 0 ..< d { sqSum += hostCov[row * d + col] * hostCov[row * d + col] }
        }
        let participationRatio = sqSum > 1e-12 ? (trace * trace) / sqSum : 0
        return (participationRatio, pairCos)
    }

    private static func meanEntropy(_ probs: MLXArray) -> Float {
        let clamped = MLX.maximum(probs, MLXArray(Float(1e-8)))
        let h = -MLX.sum(probs * MLX.log(clamped), axis: -1)
        return MLX.mean(h).item(Float.self)
    }

    private static func terminalNormStats(model: SolverDualLatentModel, batches: [PhaseOneBatch], hSub: MLXArray) -> (winnerNorm: Float, loserNorm: Float) {
        var winSum: Float = 0; var winN = 0
        var losSum: Float = 0; var losN = 0
        for batch in batches {
            let t = DualLatentBatchTensors(batch)
            let b = t.tokens.dim(0)
            let len = t.tokens.dim(1)
            let flatZ = stopGradient(model.emaCondEncoder(t.tokens.reshaped(-1, batch.observationLength)))
            let delta = stopGradient(model.crossSynth(zCond: flatZ, hSubTemplate: hSub).delta)
            let norms = SolverMath.smoothDeltaNorm(delta).reshaped(b, len).asArray(Float.self)
            let validT = t.validTerminal.asArray(Float.self)
            let tIdx = t.terminalIndex.asArray(Int32.self)
            let winMask = t.winnerToMove.asArray(Float.self)
            for row in 0 ..< b where validT[row] > 0 && tIdx[row] >= 0 {
                let col = Int(tIdx[row])
                let val = norms[row * len + col]
                if winMask[row * len + col] > 0.5 { winSum += val; winN += 1 } else { losSum += val; losN += 1 }
            }
        }
        return (winN > 0 ? winSum / Float(winN) : 0, losN > 0 ? losSum / Float(losN) : 0)
    }
}
