import BasaltEnvs
import BasaltSolver
import Foundation

public enum RubikHybridError: Error, Sendable, Equatable {
    case missingActor(RubikCubeSize)
    case invalidState(String)
    case verificationFailed(String)
}

public struct RubikNeuralBudgetConfig: Sendable, Codable, Equatable {
    public var maxSteps: Int
    public var totalFlops: Int
    public var flopsBase: Int
    public var flopsPerSim: Int
    public var maxDepthBin: Int

    enum CodingKeys: String, CodingKey {
        case maxSteps = "max_steps"
        case totalFlops = "total_flops"
        case flopsBase = "flops_base"
        case flopsPerSim = "flops_per_sim"
        case maxDepthBin = "max_depth_bin"
    }

    public init(
        maxSteps: Int = 8,
        totalFlops: Int = 2000,
        flopsBase: Int = 25,
        flopsPerSim: Int = 10,
        maxDepthBin: Int = 3
    ) {
        self.maxSteps = max(0, maxSteps)
        self.totalFlops = max(0, totalFlops)
        self.flopsBase = max(1, flopsBase)
        self.flopsPerSim = max(0, flopsPerSim)
        self.maxDepthBin = max(0, min(5, maxDepthBin))
    }
}

public struct RubikHybridSolverConfig: Sendable, Codable, Equatable {
    public var neuralBudget: RubikNeuralBudgetConfig
    public var depthBias: Float
    public var allowCompleteFallback: Bool

    public static let defaultHybrid = RubikHybridSolverConfig()
    public static let zeroNeural = RubikHybridSolverConfig(
        neuralBudget: RubikNeuralBudgetConfig(maxSteps: 0, totalFlops: 0),
        allowCompleteFallback: true)

    enum CodingKeys: String, CodingKey {
        case neuralBudget = "neural_budget"
        case depthBias = "depth_bias"
        case allowCompleteFallback = "allow_complete_fallback"
    }

    public init(
        neuralBudget: RubikNeuralBudgetConfig = RubikNeuralBudgetConfig(),
        depthBias: Float = -0.7,
        allowCompleteFallback: Bool = true
    ) {
        self.neuralBudget = neuralBudget
        self.depthBias = depthBias
        self.allowCompleteFallback = allowCompleteFallback
    }
}

public struct RubikHybridSuiteOutcome: Sendable, Codable, Equatable {
    public let report: RubikMasteryReport
    public let records: [RubikCaseSolveRecord]

    public var solvedByNeuralOnly: Int { report.neuralOnlySolvedCount }
    public var solvedByCompleteFallback: Int { report.completeFallbackSolvedCount }
    public var neuralOnlySolveRate: Double { report.neuralOnlySolveRate }
    public var rubikCompleteSolveRate: Double { report.rubikCompleteSolveRate }
    public var hybridGuaranteedSolveRate: Double { report.hybridGuaranteedSolveRate }

    public init(report: RubikMasteryReport, records: [RubikCaseSolveRecord]) {
        self.report = report
        self.records = records
    }
}

private struct NeuralPhaseResult: Sendable {
    let moves: [Int]
    let remainingStickers: [UInt8]
    let solved: Bool
    let nodesExpanded: Int
}

public enum RubikHierarchicalHybridSolver {
    public static func makeActorSet(
        latentDimensions: Int = 32,
        operatorDimensions: Int = 16,
        attentionHeads: Int = 4,
        seed: UInt64 = 1
    ) -> [RubikCubeSize: SolverLatentActor] {
        var actors: [RubikCubeSize: SolverLatentActor] = [:]
        for (offset, size) in RubikCubeSize.allCases.enumerated() {
            var cfg = SolverModelConfig(spec: size.spec)
            cfg.latentDimensions = latentDimensions
            cfg.operatorDimensions = operatorDimensions
            cfg.attentionHeads = attentionHeads
            actors[size] = SolverLatentActor(
                modelConfig: cfg,
                ksClusters: 8,
                koClusters: 8,
                condLayers: 1,
                goalLayers: 1,
                seed: seed &+ UInt64(offset))
        }
        return actors
    }

    public static func solveCase(
        _ item: RubikCubeScrambleCase,
        actor: SolverLatentActor,
        config: RubikHybridSolverConfig = .defaultHybrid
    ) async throws -> RubikCaseSolveRecord {
        let clock = ContinuousClock()
        let start = clock.now
        let neural = try await dispatchNeuralSearch(item: item, actor: actor, config: config)
        let elapsed = RubikCompleteMasteryCore.elapsedSeconds(since: start, on: clock)
        return try finalizeHybridRecord(item: item, neural: neural, config: config, elapsed: elapsed)
    }

    public static func solveSuite(
        _ cases: [RubikCubeScrambleCase],
        actors: [RubikCubeSize: SolverLatentActor],
        config: RubikHybridSolverConfig = .defaultHybrid,
        seed: UInt64 = RubikCompleteMasteryCore.defaultSeed
    ) async throws -> RubikHybridSuiteOutcome {
        let clock = ContinuousClock()
        let start = clock.now
        var records: [RubikCaseSolveRecord] = []
        records.reserveCapacity(cases.count)
        for item in cases {
            try Task.checkCancellation()
            guard let actor = actors[item.size] else {
                throw RubikHybridError.missingActor(item.size)
            }
            records.append(try await solveCase(item, actor: actor, config: config))
        }
        let elapsed = RubikCompleteMasteryCore.elapsedSeconds(since: start, on: clock)
        let report = RubikCompleteMasteryCore.buildReport(
            seed: seed,
            records: records,
            totalElapsedSeconds: elapsed)
        return RubikHybridSuiteOutcome(report: report, records: records)
    }
}

extension RubikHierarchicalHybridSolver {
    private static func dispatchNeuralSearch(
        item: RubikCubeScrambleCase,
        actor: SolverLatentActor,
        config: RubikHybridSolverConfig
    ) async throws -> NeuralPhaseResult {
        switch item.size {
        case .two:
            let cube = try RubikCube2x2(stickers: item.stickers)
            return try await runNeuralEpisode(initialState: cube, actor: actor, config: config)
        case .three:
            let cube = try RubikCube(stickers: item.stickers)
            return try await runNeuralEpisode(initialState: cube, actor: actor, config: config)
        case .four:
            let cube = try RubikCube4x4(stickers: item.stickers)
            return try await runNeuralEpisode(initialState: cube, actor: actor, config: config)
        case .five:
            let cube = try RubikCube5x5(stickers: item.stickers)
            return try await runNeuralEpisode(initialState: cube, actor: actor, config: config)
        }
    }

    private static func runNeuralEpisode<Environment: TaskEnvironment>(
        initialState: Environment,
        actor: SolverLatentActor,
        config: RubikHybridSolverConfig
    ) async throws -> NeuralPhaseResult {
        var state = initialState
        if state.outcome == .solved {
            return NeuralPhaseResult(moves: [], remainingStickers: state.observation, solved: true, nodesExpanded: 0)
        }
        let nb = config.neuralBudget
        guard nb.maxSteps > 0, nb.totalFlops >= nb.flopsBase else {
            return NeuralPhaseResult(moves: [], remainingStickers: state.observation, solved: false, nodesExpanded: 0)
        }
        await actor.resetGoal(goalTokens: state.goalTokens(solverToMove: true))
        var budget = SolverResourceBudget(
            maxSteps: nb.maxSteps,
            totalFlops: nb.totalFlops,
            flopsBase: nb.flopsBase,
            flopsPerSim: nb.flopsPerSim,
            maxDepthBin: nb.maxDepthBin)
        let depthConfig = DepthRegulatorConfig(
            weights: DepthRegulatorWeights(distance: 1.2, focus: 0.8, curiosity: 0.6, entropy: 0.5),
            bias: config.depthBias)
        var motTrace = EpisodeMotivationTrace(twoPlayer: false)
        var moves: [Int] = []
        var nodesExpanded = 0
        var lastSummary: SearchStepSummary?
        while state.outcome == .ongoing, moves.count < nb.maxSteps, budget.canRunRoot, !state.legalMask.isEmpty {
            try Task.checkCancellation()
            let motivation = motTrace.step(makeMotivationInput(from: lastSummary))
            let summary = try await actor.searchMove(
                state: state,
                motivation: motivation,
                depthConfig: depthConfig,
                budget: &budget,
                options: SearchStepOptions())
            _ = try state.step(summary.chosenAction)
            moves.append(summary.chosenAction)
            nodesExpanded += max(1, summary.envSteps)
            lastSummary = summary
        }
        return NeuralPhaseResult(
            moves: moves,
            remainingStickers: state.observation,
            solved: state.outcome == .solved,
            nodesExpanded: nodesExpanded)
    }

    private static func makeMotivationInput(from lastSummary: SearchStepSummary?) -> MotivationStepInput {
        MotivationStepInput(
            dRemOnPrevSub: lastSummary?.dWin ?? 10,
            dRemOnCurrentSub: lastSummary?.dWin ?? 10,
            valueNow: lastSummary?.value ?? 0,
            errorStats: MotivationErrorStats(
                predictionError: lastSummary?.predictionError ?? 0,
                novelty: lastSummary?.novelty ?? 0),
            context: MotivationStepContext(
                prunedLeaves: lastSummary?.prunedLeaves ?? 0,
                chosenDepth: lastSummary?.depthChosen ?? 1))
    }

    private static func finalizeHybridRecord(
        item: RubikCubeScrambleCase,
        neural: NeuralPhaseResult,
        config: RubikHybridSolverConfig,
        elapsed: Double
    ) throws -> RubikCaseSolveRecord {
        if neural.solved {
            let ok = RubikCompleteMasteryCore.verifyReplay(size: item.size, stickers: item.stickers, moves: neural.moves)
            guard ok else { throw RubikHybridError.verificationFailed("neural replay failed for \(item.id)") }
            return RubikCaseSolveRecord(
                item: item,
                solutionMoves: neural.moves,
                replayVerified: true,
                mode: .neuralOnly,
                metrics: RubikSolveMetrics(
                    neuralSteps: neural.moves.count,
                    neuralNodesExpanded: neural.nodesExpanded,
                    elapsedSeconds: elapsed))
        }
        guard config.allowCompleteFallback else {
            return RubikCaseSolveRecord(
                item: item,
                solutionMoves: neural.moves,
                replayVerified: false,
                mode: .failed,
                metrics: RubikSolveMetrics(
                    neuralSteps: neural.moves.count,
                    neuralNodesExpanded: neural.nodesExpanded,
                    elapsedSeconds: elapsed))
        }
        let clock = ContinuousClock()
        let fallbackStart = clock.now
        let fallback = try RubikCompleteMasteryCore.solveComplete(size: item.size, stickers: neural.remainingStickers)
        let fallbackElapsed = RubikCompleteMasteryCore.elapsedSeconds(since: fallbackStart, on: clock)
        let combined = neural.moves + fallback.moves
        let ok = RubikCompleteMasteryCore.verifyReplay(size: item.size, stickers: item.stickers, moves: combined)
        guard ok else { throw RubikHybridError.verificationFailed("hybrid replay failed for \(item.id)") }
        return RubikCaseSolveRecord(
            item: item,
            solutionMoves: combined,
            replayVerified: true,
            mode: .completeFallback,
            metrics: RubikSolveMetrics(
                neuralSteps: neural.moves.count,
                neuralNodesExpanded: neural.nodesExpanded,
                completeNodesExpanded: fallback.nodesExpanded,
                elapsedSeconds: elapsed + fallbackElapsed))
    }
}
