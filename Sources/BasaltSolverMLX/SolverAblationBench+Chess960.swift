import BasaltCore
import BasaltEnvs
import BasaltSolver
import Foundation
import MLX

public struct RapidChess960EvalConfig: Sendable, Equatable {
    public static let defaultScharnaglIndices = [0, 284, 518, 959]

    public var timeControl: RapidTimeControl
    public var maxPlies: Int
    public var scharnaglIndices: [Int]
    public var swapColors: Bool
    public var allowTimeoutFlagFall: Bool

    public init(
        timePreset: RapidTimePreset = .fastEval,
        maxPlies: Int = 160,
        scharnaglIndices: [Int] = Self.defaultScharnaglIndices,
        swapColors: Bool = true,
        allowTimeoutFlagFall: Bool = true
    ) {
        self.timeControl = RapidTimeControl.preset(timePreset)
        self.maxPlies = max(1, maxPlies)
        self.scharnaglIndices = scharnaglIndices.isEmpty ? [518] : scharnaglIndices
        self.swapColors = swapColors
        self.allowTimeoutFlagFall = allowTimeoutFlagFall
    }

    public init(
        timeControl: RapidTimeControl,
        maxPlies: Int = 160,
        scharnaglIndices: [Int] = Self.defaultScharnaglIndices,
        swapColors: Bool = true,
        allowTimeoutFlagFall: Bool = true
    ) {
        self.timeControl = timeControl
        self.maxPlies = max(1, maxPlies)
        self.scharnaglIndices = scharnaglIndices.isEmpty ? [518] : scharnaglIndices
        self.swapColors = swapColors
        self.allowTimeoutFlagFall = allowTimeoutFlagFall
    }
}

extension SolverAblationRunner {
    private struct RapidGameOutcome {
        let point: Double
        let totalFlops: Double
        let searchFlops: Double
        let envSteps: Int
    }

    private struct RapidGameLoopState {
        var pos: Chess
        var clock: RapidClockState
        var budgetA: SolverResourceBudget
        var budgetB: SolverResourceBudget
        var isFirstAgentTurn: Bool
        var plies = 0
        var totalFlops = 0.0
        var searchFlops = 0.0
        var envSteps = 0
        var flaggedPoint: Double?
    }

    public static func evaluateRapidChess960(
        actor: SolverLatentActor,
        opponentActor: SolverLatentActor,
        variant: SolverAblationVariant,
        config: RapidChess960EvalConfig = RapidChess960EvalConfig()
    ) async throws -> AblationMetricsRow {
        await actor.resetGoal(goalTokens: Chess().goalTokens(solverToMove: true))
        await opponentActor.resetGoal(goalTokens: Chess().goalTokens(solverToMove: true))
        var wins = 0.0; var draws = 0.0; var games = 0.0
        var pairScores: [Float] = []
        var flopsTotal: [Double] = []; var flopsSearch: [Double] = []; var envSteps: [Double] = []
        let t0 = CFAbsoluteTimeGetCurrent()
        let swaps = config.swapColors ? [false, true] : [false]

        for index in config.scharnaglIndices {
            let start = try Chess(fischerRandomIndex: index)
            for swapColor in swaps {
                let res = try await playRapidChess960Game(
                    start: start, actor: actor, opponent: opponentActor,
                    variant: variant, config: config, swapColor: swapColor)
                if res.point == 1.0 { wins += 1 } else if res.point == 0.5 { draws += 1 }
                games += 1
                pairScores.append(Float(res.point))
                flopsTotal.append(res.totalFlops); flopsSearch.append(res.searchFlops); envSteps.append(Double(res.envSteps))
            }
        }
        let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0 / max(1, games)
        return AblationMetricsRow(
            variant: variant, environment: "chess960_rapid",
            primaryMetric: (wins + 0.5 * draws) / max(1, games),
            smoothedElo: PairedTestStatistics.smoothedEloDelta(wins: wins, draws: draws, totalGames: games),
            avgTotalFLOPsPerEpisode: flopsTotal.reduce(0, +) / Double(max(1, flopsTotal.count)),
            avgSearchOnlyFLOPsPerEpisode: flopsSearch.reduce(0, +) / Double(max(1, flopsSearch.count)),
            avgEnvStepsPerEpisode: envSteps.reduce(0, +) / Double(max(1, envSteps.count)),
            avgMsPerEpisode: ms, rawPValue: 1.0, perDepthHolmP: 1.0, outcomes: pairScores, extended: nil)
    }

    private static func playRapidChess960Game(
        start: Chess,
        actor: SolverLatentActor,
        opponent: SolverLatentActor,
        variant: SolverAblationVariant,
        config: RapidChess960EvalConfig,
        swapColor: Bool
    ) async throws -> RapidGameOutcome {
        let costs = SolverFLOPsCosts()
        let gameBudget = config.maxPlies * (Int(costs.baseCost) + 32 * Int(costs.simCost))
        let initBudget = SolverResourceBudget(
            maxSteps: config.maxPlies, totalFlops: gameBudget,
            flopsBase: Int(costs.baseCost), flopsPerSim: Int(costs.simCost))
        var state = RapidGameLoopState(
            pos: start, clock: RapidClockState(control: config.timeControl),
            budgetA: initBudget, budgetB: initBudget, isFirstAgentTurn: !swapColor)

        while state.pos.outcome == .ongoing, state.plies < config.maxPlies, !state.pos.legalMask.isEmpty {
            let activeBudget = state.isFirstAgentTurn ? state.budgetA : state.budgetB
            guard activeBudget.canRunRoot else { break }
            let moved = try await stepRapidMove(
                state: &state, actor: actor, opponent: opponent,
                variant: variant, config: config)
            if !moved { break }
        }
        let point = state.flaggedPoint ?? (state.pos.outcome == .sideToMoveLost ? (state.isFirstAgentTurn ? 0.0 : 1.0) : 0.5)
        return RapidGameOutcome(point: point, totalFlops: state.totalFlops, searchFlops: state.searchFlops, envSteps: state.envSteps)
    }

    private static func stepRapidMove(
        state: inout RapidGameLoopState,
        actor: SolverLatentActor,
        opponent: SolverLatentActor,
        variant: SolverAblationVariant,
        config: RapidChess960EvalConfig
    ) async throws -> Bool {
        let activeBudget = state.isFirstAgentTurn ? state.budgetA : state.budgetB
        let allocation = RapidTimeControlPolicy.allocateMove(
            clock: state.clock, whiteToMove: state.pos.whiteToMove, ply: state.plies,
            control: config.timeControl, budget: activeBudget)
        let deadline = config.allowTimeoutFlagFall ? allocation.deadline(from: .now) : nil
        let moveStart = ContinuousClock.now
        let stepOut: SearchStepSummary
        if state.isFirstAgentTurn {
            stepOut = try await searchRapidMove(
                pos: state.pos, actor: actor, budget: &state.budgetA,
                variant: variant, allocation: allocation, deadline: deadline)
            state.totalFlops += Double(stepOut.flopsSpent)
            state.searchFlops += Double(max(0, stepOut.flopsSpent - state.budgetA.flopsBase))
            state.envSteps += stepOut.envSteps
        } else {
            stepOut = try await searchRapidMove(
                pos: state.pos, actor: opponent, budget: &state.budgetB,
                variant: .baselineDense, allocation: allocation, deadline: deadline)
        }
        let elapsed = moveStart.duration(to: .now)
        let elapsedMs = max(1, Int(elapsed.components.seconds) * 1000 + Int(elapsed.components.attoseconds / 1_000_000_000_000_000))
        let inTime = state.clock.recordMove(whiteToMove: state.pos.whiteToMove, elapsedMilliseconds: elapsedMs)
        if config.allowTimeoutFlagFall && !inTime {
            state.flaggedPoint = state.isFirstAgentTurn ? 0.0 : 1.0
            return false
        }
        guard let res = try? state.pos.step(stepOut.chosenAction) else { return false }
        if res.sideToMoveChanged { state.isFirstAgentTurn.toggle() }
        state.plies += 1
        return true
    }

    private static func searchRapidMove(
        pos: Chess,
        actor: SolverLatentActor,
        budget: inout SolverResourceBudget,
        variant: SolverAblationVariant,
        allocation: RapidMoveAllocation,
        deadline: ContinuousClock.Instant?
    ) async throws -> SearchStepSummary {
        let savedDepthBin = budget.maxDepthBin
        let savedFlopsCap = budget.maxFlopsPerMove
        budget.maxDepthBin = allocation.maxDepthBin
        budget.maxFlopsPerMove = allocation.maxFlopsForMove
        defer {
            budget.maxDepthBin = savedDepthBin
            budget.maxFlopsPerMove = savedFlopsCap
        }
        return try await actor.searchMove(
            state: pos, motivation: MotivationOutput.neutral,
            depthConfig: configuredDepth(variant: variant), budget: &budget,
            options: SearchStepOptions(useEncoderInsteadOfPredictor: variant == .noPredictor, moveDeadline: deadline))
    }
}

extension SolverAblationRunner {
    public static func evaluateChess960NNUECalibration(
        actor: SolverLatentActor,
        auxiliaryHeads: SolverAuxiliaryHeads,
        samples: [NNUECalibrationSample],
        quietThresholdCp: Float = 65.0
    ) async throws -> ChessNNUECalibrationReport {
        try await evaluateNNUECalibrationSuite(
            environment: "chess960",
            actor: actor,
            auxiliaryHeads: auxiliaryHeads,
            samples: samples,
            quietThresholdCp: quietThresholdCp)
    }
}
