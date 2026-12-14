import BasaltEnvs
import BasaltSolver
import Foundation
import MLX

public enum SolverSearchAlgorithm: Sendable, Equatable {
    case puct
    case gumbelRoot(GumbelMuZeroConfig)
    case auto

    public func resolved(isTwoPlayer: Bool, sims: Int, legalCount: Int) -> SolverSearchAlgorithm {
        switch self {
        case .puct:
            return .puct
        case .gumbelRoot(var cfg):
            cfg.numSimulations = max(1, sims)
            cfg.maxConsideredActions = max(1, min(cfg.maxConsideredActions, legalCount))
            return .gumbelRoot(cfg)
        case .auto:
            guard isTwoPlayer, sims > 0, sims <= 32 else { return .puct }
            return .gumbelRoot(GumbelMuZeroConfig(
                maxConsideredActions: max(1, min(16, legalCount)),
                numSimulations: sims))
        }
    }
}

public struct SearchStepOptions: Sendable, Equatable {
    public var sampleDepth: Bool = false
    public var useEncoderInsteadOfPredictor: Bool = false
    public var temperature: Float = 0
    public var vPrune: Float = -0.9
    public var moveDeadline: ContinuousClock.Instant? = nil
    public var evalDiagnostics: Bool = false
    public var searchAlgorithm: SolverSearchAlgorithm = .auto

    public init(
        sampleDepth: Bool = false,
        useEncoderInsteadOfPredictor: Bool = false,
        temperature: Float = 0,
        vPrune: Float = -0.9,
        moveDeadline: ContinuousClock.Instant? = nil,
        evalDiagnostics: Bool = false
    ) {
        self.sampleDepth = sampleDepth
        self.useEncoderInsteadOfPredictor = useEncoderInsteadOfPredictor
        self.temperature = temperature
        self.vPrune = vPrune
        self.moveDeadline = moveDeadline
        self.evalDiagnostics = evalDiagnostics
    }
}

public struct SearchStepSummary: Sendable {
    public let chosenAction: Int
    public let value: Float
    public let dWin: Float
    public let dLoss: Float
    public let entropy: Float
    public let depthChosen: Int
    public let depthBin: Int
    public let depthLogProb: Float
    public let expectedCostRatio: Float
    public let prunedLeaves: Int
    public let predictionError: Float
    public let novelty: Float
    public let flopsSpent: Int
    public let envSteps: Int
    public let envCopies: Int
    public let visitCounts: [Int: Int]
    public let timedOut: Bool
    public let priors: [Int: Float]
    public let tacticalExpertShare: Float
    public let latentNorm: Float
}

public actor SolverLatentActor {
    var model: SolverSystemTwoModel?
    var bankS: OnlineSphericalEMeansBank?
    var bankO: OnlineSphericalEMeansBank?
    var subgoalVector: MLXArray?
    var globalGoalCond: MLXArray?
    var globalGoalRaw: MLXArray?
    private var epoch: UInt64 = 0

    public init(
        model: sending SolverSystemTwoModel,
        bankS: sending OnlineSphericalEMeansBank,
        bankO: sending OnlineSphericalEMeansBank
    ) {
        self.model = model
        self.bankS = bankS
        self.bankO = bankO
    }

    public init(checkpointDirectory directory: URL) throws {
        let raw = try SolverCheckpointLoader.loadRaw(from: directory)
        self.model = raw.model
        self.bankS = raw.bankS
        self.bankO = raw.bankO
    }

    public init(
        modelConfig: SolverModelConfig, ksClusters: Int = 64, koClusters: Int = 32,
        condLayers: Int = 2, goalLayers: Int = 1, seed: UInt64 = 1
    ) {
        let p1 = SolverDualLatentModel(config: modelConfig, condLayers: condLayers, goalLayers: goalLayers, seed: seed)
        let bS = OnlineSphericalEMeansBank(config: SphericalEMeansConfig(clusters: ksClusters, dimensions: modelConfig.latentDimensions, totalSteps: 100))
        let bO = OnlineSphericalEMeansBank(config: SphericalEMeansConfig(clusters: koClusters, dimensions: modelConfig.operatorDimensions, totalSteps: 100))
        bS.update(MLXRandom.normal([128, modelConfig.latentDimensions], dtype: .float32, key: MLXRandom.key(seed)))
        bO.update(MLXRandom.normal([64, modelConfig.operatorDimensions], dtype: .float32, key: MLXRandom.key(seed + 10)))
        eval(bS.sums, bS.weights, bO.sums, bO.weights)
        self.model = SolverSystemTwoModel(phase1: p1, routerConfig: SystemTwoRouterConfig(ksClusters: ksClusters))
        self.bankS = bS
        self.bankO = bO
    }

    public func currentEpoch() -> UInt64 { epoch }

    public func resetGoal(goalTokens: [UInt8]) {
        epoch &+= 1
        guard let model else { return }
        let arr = MLXArray(goalTokens.map(Int32.init)).reshaped(1, goalTokens.count)
        let hGoal = stopGradient(model.phase1.goalEncoder.encodeGoalTokens(arr))
        let z0Goal = SolverMath.rmsNorm0(MLX.mean(hGoal, axis: 1))
        let zGoalCond = stopGradient(model.projectGoalToConditionSpace(z0Goal))
        eval(z0Goal, zGoalCond)
        self.globalGoalRaw = z0Goal
        self.globalGoalCond = zGoalCond
        self.subgoalVector = zGoalCond
    }

    public func searchMove<Environment: TaskEnvironment>(
        state: Environment,
        motivation: MotivationOutput,
        depthConfig: DepthRegulatorConfig,
        budget: inout SolverResourceBudget,
        options: SearchStepOptions = SearchStepOptions()
    ) throws -> SearchStepSummary {
        guard let model, let bankS, let bankO, let globalRaw = globalGoalRaw, let zSub = subgoalVector else {
            throw SolverDecodeError.emptyLegalMask
        }
        guard budget.canRunRoot else { throw SolverDecodeError.emptyLegalMask }

        let rootCtx = EvalContext(model: model, bankS: bankS, bankO: bankO, zSub: zSub, globalRaw: globalRaw)
        let rootEval = try evaluateRootNode(state: state, motivation: motivation, ctx: rootCtx, evalDiagnostics: options.evalDiagnostics)
        let obsHash = ProtocolNode<Environment>.hashObservation(state.observation)
        var localRNG = EnvRNG(seed: epoch ^ obsHash ^ (UInt64(budget.ledger.steps) &* 0x9E37_79B9_7F4A_7C15))
        let depthDist = DepthRegulator.evaluate(
            config: depthConfig,
            query: DepthQuery(
                distances: DepthDistances(win: rootEval.dWin, loss: rootEval.dLoss, isTwoPlayer: Environment.spec.isTwoPlayer),
                signals: DepthSignals(focus: motivation.focus, curiosity: motivation.curiosity, normalizedEntropy: rootEval.normEntropy),
                budget: budget),
            sample: options.sampleDepth, rng: &localRNG)
        var chosenBin = depthDist.selectedBin
        var chosenDepth = depthDist.selectedDepth
        if !budget.consume(depthIndex: chosenBin) {
            guard chosenBin != 0, budget.consume(depthIndex: 0) else {
                throw SolverDecodeError.emptyLegalMask
            }
            chosenBin = 0
            chosenDepth = DepthRegulator.depthValues[0]
        }
        let sims = chosenBin == 0 ? 0 : chosenDepth
        let flopsSpent = budget.stepCost(forDepthIndex: chosenBin)
        let deadlineExceeded = options.moveDeadline.map { ContinuousClock.now >= $0 } ?? false
        guard sims > 0, !deadlineExceeded else {
            let greedyAction = selectActionFromPriors(
                rootEval.priors, legalMask: state.legalMask, temperature: options.temperature, using: &localRNG)
            return SearchStepSummary(
                chosenAction: greedyAction, value: rootEval.value, dWin: rootEval.dWin, dLoss: rootEval.dLoss,
                entropy: rootEval.normEntropy, depthChosen: chosenDepth, depthBin: chosenBin,
                depthLogProb: depthDist.selectedLogProb, expectedCostRatio: depthDist.expectedCostRatio,
                prunedLeaves: 0, predictionError: 0, novelty: rootEval.novelty,
                flopsSpent: flopsSpent, envSteps: 0, envCopies: 0, visitCounts: [:], timedOut: deadlineExceeded,
                priors: options.evalDiagnostics ? rootEval.priors : [:],
                tacticalExpertShare: rootEval.tacticalExpertShare, latentNorm: rootEval.latentNorm)
        }

        let input = TreeSearchInput(
            model: model, bankS: bankS, bankO: bankO, zSub: zSub, globalRaw: globalRaw,
            motivation: motivation, options: options)
        let treeOut = executeTreeSearch(state: state, rootEval: rootEval, sims: sims, input: input, rng: &localRNG)
        return SearchStepSummary(
            chosenAction: treeOut.action, value: rootEval.value, dWin: rootEval.dWin, dLoss: rootEval.dLoss,
            entropy: rootEval.normEntropy, depthChosen: chosenDepth, depthBin: chosenBin,
            depthLogProb: depthDist.selectedLogProb, expectedCostRatio: depthDist.expectedCostRatio,
            prunedLeaves: treeOut.pruned, predictionError: treeOut.predictionError, novelty: rootEval.novelty,
            flopsSpent: flopsSpent, envSteps: treeOut.envSteps, envCopies: treeOut.envCopies, visitCounts: treeOut.visits,
            timedOut: treeOut.timedOut,
            priors: options.evalDiagnostics ? rootEval.priors : [:],
            tacticalExpertShare: rootEval.tacticalExpertShare, latentNorm: rootEval.latentNorm)
    }

    public consuming func releaseResources() {
        model = nil
        bankS = nil
        bankO = nil
        subgoalVector = nil
        globalGoalCond = nil
        globalGoalRaw = nil
    }
}
