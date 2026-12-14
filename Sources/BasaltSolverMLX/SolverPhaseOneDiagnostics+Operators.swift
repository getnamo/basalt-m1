import BasaltCore
import BasaltEnvs
import BasaltSolver
import Foundation
import MLX
import MLXNN

extension SolverPhaseOneDiagnostics {
    struct OpCoreStats {
        let top1: [Float]
        let uCos: [Float]
        let crossCos: [Float]
        let u1Saved: MLXArray
        let macroMSE: Float
        let macroIdMSE: Float
        let macroShufMSE: Float
        let maxNormDiff: Float
    }

    static func operatorDiagnostics(
        model: SolverDualLatentModel,
        t: DualLatentBatchTensors,
        z0: MLXArray
    ) -> (top1: [Float], uCos: [Float], crossCos: [Float], macroMSE: Float, macroIdMSE: Float, macroShufMSE: Float, subFollowCos: Float, subOldCos: Float, sameCos: Float, diffCos: Float, maxNormDiff: Float) {
        let core = operatorCoreStats(model: model, t: t, z0: z0)
        let b = z0.dim(0)
        let acts0 = t.actions[0..., 0].asArray(Int32.self)
        let valid0 = t.validTransition[0..., 0].asArray(Float.self)
        let uMat = MLX.matmul(core.u1Saved, core.u1Saved.swappedAxes(-1, -2)).asArray(Float.self)
        let z1 = stopGradient(model.emaCondEncoder(t.tokens[0..., 1, 0...]))
        let shiftIdx = MLXArray((0 ..< b).map { Int32(($0 + 1) % b) })
        let uSub = model.actionEncoder.encodeSingle(z: z0[shiftIdx], actions: t.actions[0..., 0])
        let predSub = model.predictor.step(z: z0[shiftIdx], operatorVector: uSub)
        let followCos = MLX.sum(SolverMath.l2Normalize(predSub) * SolverMath.l2Normalize(z1[shiftIdx]), axis: -1).asArray(Float.self)
        let oldCos = MLX.sum(SolverMath.l2Normalize(predSub) * SolverMath.l2Normalize(z1), axis: -1).asArray(Float.self)
        var sameSum: Float = 0; var sameN = 0; var diffSum: Float = 0; var diffN = 0
        var subFollowSum: Float = 0; var subOldSum: Float = 0; var subN = 0
        for i in 0 ..< min(b, 64) where valid0[i] > 0 {
            if valid0[(i + 1) % b] > 0 { subFollowSum += followCos[i]; subOldSum += oldCos[i]; subN += 1 }
            for j in (i + 1) ..< min(b, 64) where valid0[j] > 0 {
                let c = uMat[i * b + j]
                if acts0[i] == acts0[j] { sameSum += c; sameN += 1 } else { diffSum += c; diffN += 1 }
            }
        }
        return (
            core.top1, core.uCos, core.crossCos, core.macroMSE, core.macroIdMSE, core.macroShufMSE,
            subN > 0 ? subFollowSum / Float(subN) : 0, subN > 0 ? subOldSum / Float(subN) : 0,
            sameN > 0 ? sameSum / Float(sameN) : 0, diffN > 0 ? diffSum / Float(diffN) : 0, core.maxNormDiff
        )
    }

    static func operatorCoreStats(model: SolverDualLatentModel, t: DualLatentBatchTensors, z0: MLXArray) -> OpCoreStats {
        let b = z0.dim(0)
        var top1: [Float] = []; var uCos: [Float] = []; var crossCos: [Float] = []
        var macroMSE: [Float] = []; var macroId: [Float] = []; var macroShuf: [Float] = []
        var maxNormDiff: Float = 0
        var u1Saved = z0
        let acts0 = t.actions[0..., 0].asArray(Int32.self)
        for m in 1 ... 4 where m < t.tokens.dim(1) {
            let zm = stopGradient(model.emaCondEncoder(t.tokens[0..., m, 0...]))
            let u = model.inverseModel(zStart: z0, zEnd: zm, horizon: m)
            let uHat = m == 1
                ? model.actionEncoder.encodeSingle(z: z0, actions: t.actions[0..., 0])
                : model.actionEncoder.encodeMacro(z: z0, actionSequence: t.actions[0..., 0 ..< m], horizon: m)
            maxNormDiff = max(maxNormDiff, MLX.max(MLX.abs(MLX.sqrt(MLX.sum(u * u, axis: -1)) - MLXArray(Float(1)))).item(Float.self))
            let mask = (m == 1 ? t.validTransition[0..., 0] : t.validMacro[0..., m - 2]).asArray(Float.self)
            let preds = argMax(model.actionClassifier(u), axis: -1).asArray(Int32.self)
            let valIdx = (0 ..< b).filter { mask[$0] > 0 }
            let hit = valIdx.count { preds[$0] == acts0[$0] }
            top1.append(valIdx.isEmpty ? 0 : Float(hit) / Float(valIdx.count))
            let cUU = MLX.sum(u * uHat, axis: -1).asArray(Float.self)
            uCos.append(valIdx.isEmpty ? 0 : valIdx.reduce(Float(0)) { $0 + cUU[$1] } / Float(valIdx.count))
            if m == 1 {
                u1Saved = u
            } else {
                let cCross = MLX.sum(u * u1Saved, axis: -1).asArray(Float.self)
                crossCos.append(valIdx.isEmpty ? 0 : valIdx.reduce(Float(0)) { $0 + cCross[$1] } / Float(valIdx.count))
                let predM = model.predictor.macroStep(z: z0, operatorVector: u, horizon: m)
                let predShuf = model.predictor.macroStep(z: z0, operatorVector: u[MLXArray((0 ..< b).map { Int32(($0 + max(1, b / 2)) % b) })], horizon: m)
                let mMask = t.validMacro[0..., m - 2]
                macroMSE.append(SolverLosses.maskedMean(SolverLosses.coordinateMSE(predM, zm), mask: mMask).item(Float.self))
                macroId.append(SolverLosses.maskedMean(SolverLosses.coordinateMSE(z0, zm), mask: mMask).item(Float.self))
                macroShuf.append(SolverLosses.maskedMean(SolverLosses.coordinateMSE(predShuf, zm), mask: mMask).item(Float.self))
            }
        }
        return OpCoreStats(
            top1: top1, uCos: uCos, crossCos: crossCos, u1Saved: u1Saved,
            macroMSE: macroMSE.reduce(0, +) / Float(max(1, macroMSE.count)),
            macroIdMSE: macroId.reduce(0, +) / Float(max(1, macroId.count)),
            macroShufMSE: macroShuf.reduce(0, +) / Float(max(1, macroShuf.count)), maxNormDiff: maxNormDiff)
    }

    static func turnDiagnostics(model: SolverDualLatentModel, t: DualLatentBatchTensors, z0: MLXArray) -> (recall: Float, macroF1: Float) {
        let uHat = model.actionEncoder.encodeSingle(z: z0, actions: t.actions[0..., 0])
        let probs = model.turnPredictor.probabilities(z: z0, uHat: uHat).asArray(Float.self)
        let sameTargets = (MLXArray(Float(1)) - t.turnChanged[0..., 0]).asArray(Float.self)
        let mask = t.validTransition[0..., 0].asArray(Float.self)
        var tp = 0; var fp = 0; var fn = 0; var tn = 0
        for i in mask.indices where mask[i] > 0 {
            let predPos = probs[i] >= 0.5
            let truePos = sameTargets[i] > 0.5
            switch (predPos, truePos) {
            case (true, true): tp += 1
            case (true, false): fp += 1
            case (false, true): fn += 1
            case (false, false): tn += 1
            }
        }
        let recall = tp + fn > 0 ? Float(tp) / Float(tp + fn) : 1.0
        let f1Pos = (2 * tp + fp + fn) > 0 ? Float(2 * tp) / Float(2 * tp + fp + fn) : 1.0
        let f1Neg = (2 * tn + fp + fn) > 0 ? Float(2 * tn) / Float(2 * tn + fp + fn) : 1.0
        return (recall, 0.5 * (f1Pos + f1Neg))
    }
}
