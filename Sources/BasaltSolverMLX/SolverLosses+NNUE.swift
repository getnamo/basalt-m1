import BasaltSolver
import Foundation
import MLX
import MLXNN

extension SolverLosses {
    public static func nnueScoreProbability(_ scoreCp: MLXArray, cpScale: Float = 410.0) -> MLXArray {
        sigmoid(scoreCp.asType(.float32) / MLXArray(max(Float(1), cpScale)))
    }

    public static func nnueInterpolatedTarget(
        teacherEvalCp: MLXArray,
        outcomeZ: MLXArray,
        config: NNUELossConfig
    ) -> MLXArray {
        let pTeacher = stopGradient(nnueScoreProbability(teacherEvalCp, cpScale: config.cpScale))
        let z = stopGradient(clip(outcomeZ.asType(.float32), min: Float(0), max: Float(1)))
        let lam = MLXArray(config.lambda)
        let oneMinus = MLXArray(Float(1) - config.lambda)
        return lam * pTeacher + oneMinus * z
    }

    public static func nnueInterpolatedWDLTarget(
        teacherEvalCp: MLXArray,
        outcomeZ: MLXArray,
        config: NNUELossConfig
    ) -> MLXArray {
        let pT = stopGradient(nnueScoreProbability(teacherEvalCp, cpScale: config.cpScale))
        let oneMinusT = MLXArray(Float(1)) - pT
        let wTeacher = stacked([pT * pT, MLXArray(Float(2)) * pT * oneMinusT, oneMinusT * oneMinusT], axis: -1)

        let z = stopGradient(clip(outcomeZ.asType(.float32), min: Float(0), max: Float(1)))
        let twoZ = MLXArray(Float(2)) * z
        let zWin = MLX.maximum(MLXArray(Float(0)), twoZ - MLXArray(Float(1)))
        let zLoss = MLX.maximum(MLXArray(Float(0)), MLXArray(Float(1)) - twoZ)
        let zDraw = MLX.maximum(MLXArray(Float(0)), MLXArray(Float(1)) - MLX.abs(twoZ - MLXArray(Float(1))))
        let wOutcome = stacked([zWin, zDraw, zLoss], axis: -1)

        return MLXArray(config.lambda) * wTeacher + MLXArray(Float(1) - config.lambda) * wOutcome
    }

    public static func nnueInterpolatedScoreLoss(
        scorePredCp: MLXArray,
        teacherEvalCp: MLXArray,
        outcomeZ: MLXArray,
        mask: MLXArray,
        config: NNUELossConfig
    ) -> MLXArray {
        let pPred = nnueScoreProbability(scorePredCp, cpScale: config.cpScale)
        let pTarget = nnueInterpolatedTarget(teacherEvalCp: teacherEvalCp, outcomeZ: outcomeZ, config: config)
        let diff = pPred - pTarget
        let perItem = MLX.pow(diff * diff + MLXArray(Float(1e-12)), MLXArray(Float(0.5) * config.gamma))
        return maskedMean(perItem, mask: mask)
    }

    public static func nnueWDLCrossEntropy(
        wdlLogits: MLXArray,
        teacherEvalCp: MLXArray,
        outcomeZ: MLXArray,
        mask: MLXArray,
        config: NNUELossConfig
    ) -> MLXArray {
        let targets = nnueInterpolatedWDLTarget(teacherEvalCp: teacherEvalCp, outcomeZ: outcomeZ, config: config)
        let logProbs = logSoftmax(wdlLogits.asType(.float32), axis: -1)
        let ce = -MLX.sum(targets * logProbs, axis: -1)
        return maskedMean(ce, mask: mask)
    }

    public static func nnueCombinedLoss(
        scorePredCp: MLXArray,
        wdlLogits: MLXArray,
        teacherEvalCp: MLXArray,
        outcomeZ: MLXArray,
        mask: MLXArray,
        config: NNUELossConfig
    ) -> (total: MLXArray, score: MLXArray, wdl: MLXArray) {
        let scoreLoss = nnueInterpolatedScoreLoss(
            scorePredCp: scorePredCp, teacherEvalCp: teacherEvalCp, outcomeZ: outcomeZ, mask: mask, config: config)
        let wdlLoss = nnueWDLCrossEntropy(
            wdlLogits: wdlLogits, teacherEvalCp: teacherEvalCp, outcomeZ: outcomeZ, mask: mask, config: config)
        let total = scoreLoss + MLXArray(config.wdlWeight) * wdlLoss
        return (total, scoreLoss, wdlLoss)
    }
}
