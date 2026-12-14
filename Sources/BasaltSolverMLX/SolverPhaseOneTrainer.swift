import BasaltCore
import BasaltEnvs
import BasaltSolver
import Foundation
import MLX
import MLXNN
import MLXOptimizers

public struct PhaseOneTrainConfig: Sendable, Equatable {
    public var learningRate: Float = 3e-4
    public var maxGradNorm: Float = 1.0
    public var totalSteps: Int = 100
    public var warmupSteps: Int = 10
    public var ksClusters: Int = 64
    public var koClusters: Int = 32
    public var seed: UInt64 = 1
    public var lossWeights: SolverLossWeights = SolverLossWeights()

    public init() {}
}

public struct PhaseOneStepReport {
    public let step: Int
    public let totalLoss: Float
    public let predLoss: Float
    public let regLoss: Float
    public let actLoss: Float
    public let priorLoss: Float
    public let turnLoss: Float
    public let goalLoss: Float
    public let rolloutHorizon: Int
    public let tauEMA: Float
    public let deltas: MLXArray
    public let macroOperators: MLXArray
    public let macroValidMask: MLXArray
}

public struct PhaseOneValidationStats: Sendable {
    public let muError: Float
    public let sigmaErrorSq: Float
    public let top1ActionAccuracy: Float
    public let rolloutCosines: [Float]
    public let identityCosines: [Float]
    public let shiftCosines: [Float]
    public let bankSUtilization: Float
    public let bankOUtilization: Float
}

public struct PhaseOneStepInput: Sendable {
    public let batch: PhaseOneBatch
    public let goalTokens: [UInt8]
    public let stepIndex: Int
    public let config: PhaseOneTrainConfig

    public init(batch: PhaseOneBatch, goalTokens: [UInt8], stepIndex: Int, config: PhaseOneTrainConfig) {
        self.batch = batch
        self.goalTokens = goalTokens
        self.stepIndex = stepIndex
        self.config = config
    }
}

public enum SolverPhaseOneTrainer {
    public static func trainStep(
        model: SolverDualLatentModel,
        optimizer: AdamW,
        bankS: OnlineSphericalEMeansBank,
        bankO: OnlineSphericalEMeansBank,
        input: PhaseOneStepInput
    ) -> PhaseOneStepReport {
        let tensors = DualLatentBatchTensors(input.batch)
        let rolloutHorizon = PhaseOneSchedule.rolloutHorizon(
            step: input.stepIndex, totalSteps: input.config.totalSteps, full: model.config.rolloutHorizon)
        let tauEMA = Float(PhaseOneSchedule.targetMomentum(step: input.stepIndex, totalSteps: input.config.totalSteps))
        let goalArray = MLXArray(input.goalTokens.map(Int32.init)).reshaped(1, input.goalTokens.count)
        let flatPre = tensors.tokens.reshaped(-1, model.config.observationLength)
        let zBarPre = stopGradient(model.emaCondEncoder(flatPre))
        eval(zBarPre)

        let vg = valueAndGrad(model: model) { m, arrays -> [MLXArray] in
            let meta = PhaseOneForwardMeta(
                tensors: tensors, rolloutHorizon: rolloutHorizon,
                weights: input.config.lossWeights, stepSeed: input.config.seed &+ UInt64(input.stepIndex),
                precomputedZBarFlat: zBarPre)
            let breakdown = forwardLosses(model: m, tokens: arrays[0], goalTokensArray: arrays[1], meta: meta)
            return [breakdown.total, breakdown.pred, breakdown.reg, breakdown.act, breakdown.prior, breakdown.turn, breakdown.goal]
        }

        optimizer.learningRate = scheduledLR(step: input.stepIndex, config: input.config)
        let (values, grads) = vg(model, [tensors.tokens, goalArray])
        let (clipped, _) = clipGradNorm(gradients: grads, maxNorm: input.config.maxGradNorm)
        optimizer.update(model: model, gradients: clipped)
        model.updateEMA(momentum: tauEMA)

        let bankInputs = extractBankInputs(model: model, tensors: tensors, goalArray: goalArray)
        bankS.update(bankInputs.deltas)
        bankO.update(bankInputs.macroOps, validMask: bankInputs.macroValid)
        eval(values, optimizer, model.parameters(), bankS.sums, bankS.weights, bankS.step, bankO.sums, bankO.weights, bankO.step)

        return PhaseOneStepReport(
            step: input.stepIndex,
            totalLoss: values[0].item(Float.self),
            predLoss: values[1].item(Float.self),
            regLoss: values[2].item(Float.self),
            actLoss: values[3].item(Float.self),
            priorLoss: values[4].item(Float.self),
            turnLoss: values[5].item(Float.self),
            goalLoss: values[6].item(Float.self),
            rolloutHorizon: rolloutHorizon,
            tauEMA: tauEMA,
            deltas: bankInputs.deltas,
            macroOperators: bankInputs.macroOps,
            macroValidMask: bankInputs.macroValid
        )
    }

    public struct PhaseOneForwardMeta {
        public let tensors: DualLatentBatchTensors
        public let rolloutHorizon: Int
        public let weights: SolverLossWeights
        public let stepSeed: UInt64
        public let precomputedZBarFlat: MLXArray?

        public init(
            tensors: DualLatentBatchTensors,
            rolloutHorizon: Int,
            weights: SolverLossWeights,
            stepSeed: UInt64,
            precomputedZBarFlat: MLXArray? = nil
        ) {
            self.tensors = tensors
            self.rolloutHorizon = rolloutHorizon
            self.weights = weights
            self.stepSeed = stepSeed
            self.precomputedZBarFlat = precomputedZBarFlat
        }
    }

    public static func forwardLosses(
        model: SolverDualLatentModel,
        tokens: MLXArray,
        goalTokensArray: MLXArray,
        meta: PhaseOneForwardMeta
    ) -> SolverLossBreakdown {
        let tensors = meta.tensors
        let rolloutHorizon = meta.rolloutHorizon
        let weights = meta.weights
        let stepSeed = meta.stepSeed
        let b = tokens.dim(0)
        let len = tokens.dim(1)
        let lObs = tokens.dim(2)
        let flatTokens = tokens.reshaped(b * len, lObs)
        let zOnlineFlat = model.condEncoder(flatTokens)
        let zBarFlat = meta.precomputedZBarFlat ?? stopGradient(model.emaCondEncoder(flatTokens))
        let zOnlineSeqAll = zOnlineFlat.reshaped(b, len, model.config.latentDimensions)
        let zBarSeqAll = zBarFlat.reshaped(b, len, model.config.latentDimensions)
        let zOnlineSeq = (0 ..< len).map { zOnlineSeqAll[0..., $0, 0...] }
        let zBarSeq = (0 ..< len).map { zBarSeqAll[0..., $0, 0...] }

        let predLoss = SolverLosses.predictionLoss(
            model: model, zOnlineSeq: zOnlineSeq, zBarSeq: zBarSeq,
            batch: tensors, rolloutHorizon: rolloutHorizon, gamma: weights.gammaRollout)
        let regStates = zOnlineSeq.count > 1 ? concatenated([zOnlineSeq[0], zOnlineSeq[1]], axis: 0) : zOnlineSeq[0]
        let regLoss = weights.regularizer == .vicreg
            ? SolverLosses.vicRegLoss(regStates, lambdaMean: weights.lambdaMean)
            : SolverLosses.sigRegLoss(regStates, seed: stepSeed)
        let effectiveLambdaReg = weights.regularizer == .sigreg ? weights.lambdaReg * 20.0 : weights.lambdaReg
        let priorAndAct = SolverLosses.priorAndActionLoss(
            model: model, zOnlineSeq: zOnlineSeq, zBarSeq: zBarSeq, batch: tensors, betaCommit: weights.betaCommit)
        let effectiveTurn = model.config.isTwoPlayer ? weights.lambdaTurn : 0
        let turnLoss = SolverLosses.turnLoss(
            model: model, z0: zOnlineSeq[0], uHat1: priorAndAct.uHat1, batch: tensors, lambdaTurn: effectiveTurn)

        let hGoal = model.goalEncoder.encodeGoalTokens(goalTokensArray)
        let hSub = model.goalEncoder.goalSubgoalSequence(from: hGoal)
        let deltaFlat = model.crossSynth(zCond: zBarFlat, hSubTemplate: hSub).delta
        let deltaSeqAll = deltaFlat.reshaped(b, len, model.config.latentDimensions)
        let deltaSeq = (0 ..< len).map { deltaSeqAll[0..., $0, 0...] }
        let goalLoss = model.config.isTwoPlayer
            ? SolverLosses.goalLoss2P(deltaSeq: deltaSeq, batch: tensors, weights: weights)
            : SolverLosses.goalLoss1P(deltaSeq: deltaSeq, batch: tensors, margin: weights.goalMargin)

        let total = predLoss
            + MLXArray(effectiveLambdaReg) * regLoss
            + MLXArray(weights.lambdaAct) * priorAndAct.action
            + MLXArray(weights.lambdaPrior) * priorAndAct.prior
            + MLXArray(effectiveTurn) * turnLoss
            + MLXArray(weights.lambdaGoal) * goalLoss
        return SolverLossBreakdown(
            total: total, pred: predLoss, reg: regLoss,
            act: priorAndAct.action, prior: priorAndAct.prior, turn: turnLoss, goal: goalLoss)
    }

    private static func extractBankInputs(
        model: SolverDualLatentModel,
        tensors: DualLatentBatchTensors,
        goalArray: MLXArray
    ) -> (deltas: MLXArray, macroOps: MLXArray, macroValid: MLXArray) {
        let z0Bar = stopGradient(model.emaCondEncoder(tensors.tokens[0..., 0, 0...]))
        let hSub = stopGradient(model.goalEncoder.goalSubgoalSequence(from: model.goalEncoder.encodeGoalTokens(goalArray)))
        let deltas = stopGradient(model.crossSynth(zCond: z0Bar, hSubTemplate: hSub).delta)
        var ops: [MLXArray] = []
        var masks: [MLXArray] = []
        for (slot, m) in PhaseOneBatch.macroHorizons.enumerated() where m < tensors.tokens.dim(1) {
            let zmBar = stopGradient(model.emaCondEncoder(tensors.tokens[0..., m, 0...]))
            ops.append(stopGradient(model.inverseModel(zStart: z0Bar, zEnd: zmBar, horizon: m)))
            masks.append(tensors.validMacro[0..., slot] .> MLXArray(Float(0)))
        }
        return (deltas, concatenated(ops, axis: 0), concatenated(masks, axis: 0))
    }

    private static func scheduledLR(step: Int, config: PhaseOneTrainConfig) -> Float {
        if step < config.warmupSteps {
            return config.learningRate * Float(step + 1) / Float(max(1, config.warmupSteps))
        }
        let prog = PhaseOneSchedule.progress(step: step - config.warmupSteps, totalSteps: max(1, config.totalSteps - config.warmupSteps))
        return config.learningRate * Float(0.1 + 0.45 * (1.0 + cos(Double.pi * prog)))
    }
}
