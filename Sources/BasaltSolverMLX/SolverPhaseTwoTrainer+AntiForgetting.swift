import BasaltSolver
import Foundation
import MLX
import MLXNN
import MLXOptimizers

public struct PhaseTwoBankPair {
    public let bankS: OnlineSphericalEMeansBank
    public let bankO: OnlineSphericalEMeansBank

    public init(bankS: OnlineSphericalEMeansBank, bankO: OnlineSphericalEMeansBank) {
        self.bankS = bankS
        self.bankO = bankO
    }
}

public struct PhaseTwoAnchorState {
    public let model: SolverSystemTwoModel
    public let bankS: OnlineSphericalEMeansBank
    public let bankO: OnlineSphericalEMeansBank

    public init(
        model: SolverSystemTwoModel,
        bankS: OnlineSphericalEMeansBank,
        bankO: OnlineSphericalEMeansBank
    ) {
        self.model = model
        self.bankS = bankS
        self.bankO = bankO
    }
}

public struct PhaseTwoAnchorTargets {
    public let logits: MLXArray
    public let value: MLXArray
}

extension PhaseTwoTrainConfig {
    public static func warmStartFineTune() -> PhaseTwoTrainConfig {
        var cfg = PhaseTwoTrainConfig(teacherMode: .oracle)
        cfg.learningRate = 2.5e-5
        cfg.backboneLRScale = 0.25
        cfg.emaAnchorWeight = 0.45
        cfg.maxGradNorm = 5.0
        cfg.nnueValueBlend = 0.35
        cfg.twoPlayerDistWeight = 0.02
        cfg.distLossWeight = 0.20
        return cfg
    }
}

extension SolverPhaseTwoTrainer {
    public static func makeOptimizer(config: PhaseTwoTrainConfig) -> MultiOptimizer {
        let backboneLR = config.learningRate * max(0.0, config.backboneLRScale)
        let backboneOpt = AdamW(learningRate: backboneLR)
        let headOpt = AdamW(learningRate: config.learningRate)
        return MultiOptimizer(
            optimizers: [backboneOpt, headOpt],
            filters: [{ key, _ in key.hasPrefix("phase1.") }]
        )
    }

    public static func maskedLogProbs(logits: MLXArray, legalBoolMask: MLXArray) -> MLXArray {
        let safeLogits = MLX.where(legalBoolMask, logits.asType(.float32), MLXArray(-1e9, dtype: .float32))
        let maxL = stopGradient(MLX.max(safeLogits, axis: -1, keepDims: true))
        let shifted = MLX.where(legalBoolMask, safeLogits - maxL, MLXArray(-1e9, dtype: .float32))
        let sumExp = MLX.sum(MLX.where(legalBoolMask, MLX.exp(shifted), MLXArray(Float(0))), axis: -1, keepDims: true)
        let logZ = maxL + MLX.log(MLX.maximum(sumExp, MLXArray(Float(1e-12))))
        return MLX.where(legalBoolMask, safeLogits - logZ, MLXArray(Float(0)))
    }

    public static func maskedPolicyKL(
        studentLogits: MLXArray,
        teacherLogits: MLXArray,
        legalBoolMask: MLXArray,
        sampleWeights: MLXArray? = nil
    ) -> MLXArray {
        let logQ = maskedLogProbs(logits: studentLogits, legalBoolMask: legalBoolMask)
        let logP = stopGradient(maskedLogProbs(logits: teacherLogits, legalBoolMask: legalBoolMask))
        let p = stopGradient(MLX.where(legalBoolMask, MLX.exp(logP), MLXArray(Float(0))))
        let klPerRow = MLX.sum(MLX.where(legalBoolMask, p * (logP - logQ), MLXArray(Float(0))), axis: -1)
        if let sampleWeights {
            return SolverLosses.maskedMean(klPerRow, mask: sampleWeights)
        }
        return MLX.mean(klPerRow)
    }
}

extension SolverPhaseTwoTrainer {
    static func computeAnchorTargets(
        anchor: PhaseTwoAnchorState?,
        observations: (zCond: MLXArray, zFuture: MLXArray, zGoal: MLXArray),
        batch: PhaseTwoBatch,
        weight: Float
    ) -> PhaseTwoAnchorTargets? {
        guard let anchor, weight > 0 else { return nil }
        anchor.model.freeze()
        anchor.bankS.isFrozen = true
        anchor.bankO.isFrozen = true
        let zGoalCond = stopGradient(anchor.model.projectGoalToConditionSpace(observations.zGoal))
        let hsMask = batch.hindsightActive.expandedDimensions(axis: -1)
        let zSubIn = MLX.where(hsMask, observations.zFuture, zGoalCond)
        let out = anchor.model.forwardStep(
            input: SystemTwoInput(
                zCond: observations.zCond,
                zSub: zSubIn,
                z0Goal: observations.zGoal,
                motivation: batch.motivation
            ),
            bankS: anchor.bankS,
            bankO: anchor.bankO,
            subgoalActive: true
        )
        let logits = stopGradient(anchor.model.phase1.actionClassifier(out.operatorVector))
        let value = stopGradient(out.value)
        eval(logits, value)
        return PhaseTwoAnchorTargets(logits: logits, value: value)
    }

    static func valueLossWithNNUE(
        outValue: MLXArray,
        batch: PhaseTwoBatch,
        config: PhaseTwoTrainConfig,
        sampleWeights: MLXArray
    ) -> MLXArray {
        let msePerRow = (outValue - batch.targetValue).square()
        let blend = min(1.0, max(0.0, config.nnueValueBlend))
        guard blend > 0,
              let isQuiet = batch.isQuietNNUE,
              let teacherCp = batch.teacherEvalCp,
              let outcomeZ = batch.outcomeZ,
              isQuiet.contains(true) else {
            return SolverLosses.maskedMean(msePerRow, mask: sampleWeights)
        }
        let quietFloat = MLXArray(isQuiet.map { $0 ? Float(1) : Float(0) })
        let quietMask = quietFloat * sampleWeights
        let nonQuietMask = (MLXArray(Float(1)) - quietFloat) * sampleWeights
        let pPred = clip(MLXArray(Float(0.5)) * (MLXArray(Float(1)) + outValue.asType(.float32)), min: Float(1e-5), max: Float(1 - 1e-5))
        let scorePredCp = MLXArray(config.nnueLossConfig.cpScale) * MLX.log(pPred / (MLXArray(Float(1)) - pPred))
        let oneMinusP = MLXArray(Float(1)) - pPred
        let wdlProbs = stacked([pPred * pPred, MLXArray(Float(2)) * pPred * oneMinusP, oneMinusP * oneMinusP], axis: -1)
        let wdlLogits = MLX.log(MLX.maximum(wdlProbs, MLXArray(Float(1e-6))))
        let nnue = SolverLosses.nnueCombinedLoss(
            scorePredCp: scorePredCp,
            wdlLogits: wdlLogits,
            teacherEvalCp: MLXArray(teacherCp),
            outcomeZ: MLXArray(outcomeZ),
            mask: quietMask,
            config: config.nnueLossConfig
        )
        let mseQuiet = SolverLosses.maskedMean(msePerRow, mask: quietMask)
        let quietBlended = MLXArray(blend) * nnue.total + MLXArray(Float(1) - blend) * mseQuiet
        if !isQuiet.contains(false) {
            return quietBlended
        }
        let mseNonQuiet = SolverLosses.maskedMean(msePerRow, mask: nonQuietMask)
        let totalW = MLX.maximum(MLX.sum(sampleWeights), MLXArray(Float(1e-6)))
        let quietFrac = MLX.sum(quietMask) / totalW
        return (MLXArray(Float(1)) - quietFrac) * mseNonQuiet + quietFrac * quietBlended
    }

    static func maskedDistanceLoss(
        out: SystemTwoForwardOutput,
        batch: PhaseTwoBatch,
        config: PhaseTwoTrainConfig,
        twoPlayer: Bool,
        sampleWeights: MLXArray
    ) -> MLXArray {
        let b = out.dWin.dim(0)
        let wErr = huberLoss(out.dWin - batch.targetDWin)
        let lErr = huberLoss(out.dLoss - batch.targetDLoss)
        let is2pFlags = batch.isTwoPlayer ?? Array(repeating: twoPlayer, count: b)
        let scaleW = MLXArray(is2pFlags.map { $0 ? config.twoPlayerDistWeight : Float(1.0) })
        let scaleL = MLXArray(is2pFlags.map { $0 ? config.twoPlayerDistWeight : Float(0.0) })
        let distMask: MLXArray
        if let hasDist = batch.hasDist {
            distMask = MLXArray(hasDist.map { $0 ? Float(1) : Float(0) }) * sampleWeights
        } else {
            distMask = sampleWeights
        }
        return SolverLosses.maskedMean(wErr * scaleW + lErr * scaleL, mask: distMask)
    }

    static func anchorPenalty(
        logits: MLXArray,
        value: MLXArray,
        batch: PhaseTwoBatch,
        anchorTargets: PhaseTwoAnchorTargets?,
        sampleWeights: MLXArray
    ) -> MLXArray {
        guard let anchorTargets else { return MLXArray(Float(0)) }
        let kl = maskedPolicyKL(
            studentLogits: logits,
            teacherLogits: anchorTargets.logits,
            legalBoolMask: batch.legalMaskTensor,
            sampleWeights: sampleWeights
        )
        let vMSE = SolverLosses.maskedMean((value - anchorTargets.value).square(), mask: sampleWeights)
        return kl + MLXArray(Float(0.5)) * vMSE
    }

    static func computePhaseTwoLossBreakdown(
        model: SolverSystemTwoModel,
        out: SystemTwoForwardOutput,
        zFuture: MLXArray,
        batch: PhaseTwoBatch,
        config: PhaseTwoTrainConfig,
        anchorTargets: PhaseTwoAnchorTargets?
    ) -> [MLXArray] {
        let b = out.value.dim(0)
        let sampleWeights = batch.sampleWeights.map { MLXArray($0) } ?? MLXArray.ones([b], dtype: .float32)
        let vLoss = valueLossWithNNUE(outValue: out.value, batch: batch, config: config, sampleWeights: sampleWeights)
        let dLoss = maskedDistanceLoss(
            out: out, batch: batch, config: config, twoPlayer: model.phase1.config.isTwoPlayer, sampleWeights: sampleWeights)
        let logits = model.phase1.actionClassifier(out.operatorVector)
        let piLoss = maskedPolicyCrossEntropy(
            logits: logits, legalBoolMask: batch.legalMaskTensor, targets: batch.policyTargets, sampleWeights: sampleWeights)
        let subCos = MLXArray(Float(1)) - MLX.sum(SolverMath.l2Normalize(out.updatedSubgoal) * SolverMath.l2Normalize(zFuture), axis: -1)
        let subLoss = SolverLosses.maskedMean(subCos, mask: batch.shiftMask * sampleWeights)
        let aLoss = anchorPenalty(
            logits: logits, value: out.value, batch: batch, anchorTargets: anchorTargets, sampleWeights: sampleWeights)
        let total = MLXArray(config.lambdaV) * vLoss
            + MLXArray(config.distLossWeight) * dLoss
            + MLXArray(config.lambdaPi) * piLoss
            + MLXArray(config.lambdaSub) * subLoss
            + MLXArray(config.emaAnchorWeight) * aLoss
        return [total, vLoss, dLoss, piLoss, subLoss, out.router.selectedIndices, aLoss]
    }
}
