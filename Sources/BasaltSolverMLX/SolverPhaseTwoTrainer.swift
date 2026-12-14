import BasaltEnvs
import BasaltSolver
import Foundation
import MLX
import MLXNN
import MLXOptimizers

public enum SolverTeacherMode: String, Sendable, Equatable, CaseIterable {
    case oracle
    case none
}

public struct PhaseTwoTrainConfig: Sendable, Equatable {
    public var teacherMode: SolverTeacherMode = .oracle
    public var learningRate: Float = 3e-4
    public var maxGradNorm: Float = 1.0
    public var lambdaV: Float = 1.0
    public var lambdaD: Float = 0.5
    public var lambdaPi: Float = 1.0
    public var lambdaSub: Float = 0.5
    public var hindsightProbability: Float = 0.5
    public var dCap: Float = 32.0
    public var loadBiasStepRate: Float = 0.05
    public var backboneLRScale: Float = 1.0
    public var emaAnchorWeight: Float = 0.0
    public var nnueValueBlend: Float = 0.0
    public var twoPlayerDistWeight: Float = 1.0
    public var nnueLossConfig: NNUELossConfig = NNUELossConfig()

    public var distLossWeight: Float {
        get { lambdaD }
        set { lambdaD = newValue }
    }

    public init(teacherMode: SolverTeacherMode = .oracle) {
        self.teacherMode = teacherMode
    }
}

public typealias PhaseTwoTrainingConfig = PhaseTwoTrainConfig

public struct PhaseTwoTargets {
    public let value: MLXArray
    public let dWin: MLXArray
    public let dLoss: MLXArray

    public init(value: MLXArray, dWin: MLXArray, dLoss: MLXArray) {
        self.value = value
        self.dWin = dWin
        self.dLoss = dLoss
    }
}

public struct PhaseTwoMasks {
    public let hindsightActive: MLXArray
    public let shiftMask: MLXArray
    public let motivation: MLXArray

    public init(hindsightActive: MLXArray, shiftMask: MLXArray, motivation: MLXArray) {
        self.hindsightActive = hindsightActive
        self.shiftMask = shiftMask
        self.motivation = motivation
    }
}

public struct PhaseTwoObservations {
    public let obsTokens: MLXArray
    public let hindsightTokens: MLXArray
    public let goalTokens: MLXArray

    public init(obsTokens: MLXArray, hindsightTokens: MLXArray, goalTokens: MLXArray) {
        self.obsTokens = obsTokens
        self.hindsightTokens = hindsightTokens
        self.goalTokens = goalTokens
    }
}

public struct PhaseTwoBatchMetadata: Sendable, Equatable {
    public var hasDist: [Bool]?
    public var isTwoPlayer: [Bool]?
    public var isQuietNNUE: [Bool]?
    public var teacherEvalCp: [Float]?
    public var outcomeZ: [Float]?
    public var sampleWeights: [Float]?

    public init(
        hasDist: [Bool]? = nil,
        isTwoPlayer: [Bool]? = nil,
        isQuietNNUE: [Bool]? = nil,
        teacherEvalCp: [Float]? = nil,
        outcomeZ: [Float]? = nil,
        sampleWeights: [Float]? = nil
    ) {
        self.hasDist = hasDist
        self.isTwoPlayer = isTwoPlayer
        self.isQuietNNUE = isQuietNNUE
        self.teacherEvalCp = teacherEvalCp
        self.outcomeZ = outcomeZ
        self.sampleWeights = sampleWeights
    }
}

public struct PhaseTwoBatch {
    public let obsTokens: MLXArray
    public let hindsightTokens: MLXArray
    public let goalTokens: MLXArray
    public let legalMaskTensor: MLXArray
    public let policyTargets: MLXArray
    public let targetValue: MLXArray
    public let targetDWin: MLXArray
    public let targetDLoss: MLXArray
    public let hindsightActive: MLXArray
    public let shiftMask: MLXArray
    public let motivation: MLXArray
    public var hasDist: [Bool]?
    public var isTwoPlayer: [Bool]?
    public var isQuietNNUE: [Bool]?
    public var teacherEvalCp: [Float]?
    public var outcomeZ: [Float]?
    public var sampleWeights: [Float]?

    public init(
        observations: PhaseTwoObservations,
        legalMaskTensor: MLXArray,
        policyTargets: MLXArray,
        targets: PhaseTwoTargets,
        masks: PhaseTwoMasks,
        metadata: PhaseTwoBatchMetadata = PhaseTwoBatchMetadata()
    ) {
        self.obsTokens = observations.obsTokens
        self.hindsightTokens = observations.hindsightTokens
        self.goalTokens = observations.goalTokens
        self.legalMaskTensor = legalMaskTensor
        self.policyTargets = policyTargets
        self.targetValue = targets.value
        self.targetDWin = targets.dWin
        self.targetDLoss = targets.dLoss
        self.hindsightActive = masks.hindsightActive
        self.shiftMask = masks.shiftMask
        self.motivation = masks.motivation
        self.hasDist = metadata.hasDist
        self.isTwoPlayer = metadata.isTwoPlayer
        self.isQuietNNUE = metadata.isQuietNNUE
        self.teacherEvalCp = metadata.teacherEvalCp
        self.outcomeZ = metadata.outcomeZ
        self.sampleWeights = metadata.sampleWeights
    }
}

public struct PhaseTwoStepReport: Sendable, Equatable {
    public let totalLoss: Float
    public let valueLoss: Float
    public let distanceLoss: Float
    public let policyLoss: Float
    public let subgoalLoss: Float
    public let usageFractions: [Float]
    public internal(set) var anchorLoss: Float = 0.0

    public init(
        totalLoss: Float,
        valueLoss: Float,
        distanceLoss: Float,
        policyLoss: Float,
        subgoalLoss: Float,
        usageFractions: [Float]
    ) {
        self.totalLoss = totalLoss
        self.valueLoss = valueLoss
        self.distanceLoss = distanceLoss
        self.policyLoss = policyLoss
        self.subgoalLoss = subgoalLoss
        self.usageFractions = usageFractions
    }
}

public enum SolverPhaseTwoTrainer {
    public static func huberLoss(_ diff: MLXArray, delta: Float = 1.0) -> MLXArray {
        let absD = MLX.abs(diff)
        let dArr = MLXArray(delta)
        let quad = MLXArray(Float(0.5)) * absD * absD
        let lin = dArr * (absD - MLXArray(Float(0.5)) * dArr)
        return MLX.where(absD .<= dArr, quad, lin)
    }

    public static func maskedPolicyCrossEntropy(
        logits: MLXArray,
        legalBoolMask: MLXArray,
        targets: MLXArray,
        sampleWeights: MLXArray? = nil
    ) -> MLXArray {
        let logProbs = maskedLogProbs(logits: logits, legalBoolMask: legalBoolMask)
        let terms = MLX.where(legalBoolMask, targets.asType(.float32) * logProbs, MLXArray(Float(0)))
        let perRow = -MLX.sum(terms, axis: -1)
        if let sampleWeights {
            return SolverLosses.maskedMean(perRow, mask: sampleWeights)
        }
        return MLX.mean(perRow)
    }

    public static func trainStep(
        model: SolverSystemTwoModel,
        optimizer: some Optimizer,
        bankS: OnlineSphericalEMeansBank,
        bankO: OnlineSphericalEMeansBank,
        batch: PhaseTwoBatch,
        config: PhaseTwoTrainConfig
    ) -> PhaseTwoStepReport {
        trainStep(
            model: model,
            optimizer: optimizer,
            banks: PhaseTwoBankPair(bankS: bankS, bankO: bankO),
            batch: batch,
            config: config,
            anchor: nil
        )
    }

    public static func trainStep(
        model: SolverSystemTwoModel,
        optimizer: some Optimizer,
        banks: PhaseTwoBankPair,
        batch: PhaseTwoBatch,
        config: PhaseTwoTrainConfig,
        anchor: PhaseTwoAnchorState? = nil
    ) -> PhaseTwoStepReport {
        model.freezePhaseOneBackbone(unfreezeCrossSynth: true)
        let zCondPre = stopGradient(model.phase1.emaCondEncoder(batch.obsTokens))
        let zFuturePre = stopGradient(model.phase1.emaCondEncoder(batch.hindsightTokens))
        let hGoalPre = stopGradient(model.phase1.goalEncoder.encodeGoalTokens(batch.goalTokens))
        let z0GoalPre = SolverMath.rmsNorm0(MLX.mean(hGoalPre, axis: 1))
        let zGoalBroadcastPre = broadcast(z0GoalPre, to: [zCondPre.dim(0), zCondPre.dim(1)])
        let anchorTargets = computeAnchorTargets(
            anchor: anchor,
            observations: (zCondPre, zFuturePre, zGoalBroadcastPre),
            batch: batch,
            weight: config.emaAnchorWeight
        )
        eval(zCondPre, zFuturePre, zGoalBroadcastPre)
        let vg = valueAndGrad(model: model) { m, arrays -> [MLXArray] in
            let zCond = arrays[0]
            let zFuture = arrays[1]
            let zGoalBroadcast = arrays[2]
            let zGoalCond = m.projectGoalToConditionSpace(zGoalBroadcast)
            let hsMask = batch.hindsightActive.expandedDimensions(axis: -1)
            let zSubIn = MLX.where(hsMask, zFuture, zGoalCond)
            let out = m.forwardStep(
                input: SystemTwoInput(zCond: zCond, zSub: zSubIn, z0Goal: zGoalBroadcast, motivation: batch.motivation),
                bankS: banks.bankS, bankO: banks.bankO, subgoalActive: true)
            return computePhaseTwoLossBreakdown(
                model: m, out: out, zFuture: zFuture, batch: batch, config: config, anchorTargets: anchorTargets)
        }

        let (values, grads) = vg(model, [zCondPre, zFuturePre, zGoalBroadcastPre])
        let finalGrads = config.maxGradNorm > 0
            ? clipGradNorm(gradients: grads, maxNorm: config.maxGradNorm).0
            : grads
        optimizer.update(model: model, gradients: finalGrads)
        eval(values, optimizer, model.parameters())
        let usage = model.router.computeUsageFractions(selectedIndices: values[5])
        model.router.updateLoadBias(usageFractions: usage, stepRate: config.loadBiasStepRate)

        var report = PhaseTwoStepReport(
            totalLoss: values[0].item(Float.self),
            valueLoss: values[1].item(Float.self),
            distanceLoss: values[2].item(Float.self),
            policyLoss: values[3].item(Float.self),
            subgoalLoss: values[4].item(Float.self),
            usageFractions: usage)
        report.anchorLoss = values[6].item(Float.self)
        return report
    }
}
