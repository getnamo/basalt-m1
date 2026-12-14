import BasaltCore
import BasaltEnvs
import BasaltSolver
import Foundation
import MLX

extension SolverAblationRunner {
    private struct ChessMatchup {
        let actor: SolverLatentActor
        let opponent: SolverLatentActor
        let variant: SolverAblationVariant
        let maxPlies: Int
        let evalDiagnostics: Bool
    }

    private struct ChessEpisodeResult {
        let solvedMate: Bool
        let totalFlops: Double
        let searchFlops: Double
        let envSteps: Int
        let trace: EpisodeMetricTrace
    }

    private struct ChessSuiteConfig {
        let variant: SolverAblationVariant
        let maxPlies: Int
        let environment: String
        let options: SolverEvalOptions
    }

    public static func evaluateChessPuzzles(
        actor: SolverLatentActor,
        opponentActor: SolverLatentActor,
        variant: SolverAblationVariant,
        puzzles: [Chess],
        maxPlies: Int = 10,
        options: SolverEvalOptions = SolverEvalOptions()
    ) async throws -> AblationMetricsRow {
        try await evaluateChessSuite(
            actor: actor, opponentActor: opponentActor, puzzles: puzzles,
            suite: ChessSuiteConfig(variant: variant, maxPlies: maxPlies, environment: "chess", options: options))
    }

    public static func evaluateChess960Puzzles(
        actor: SolverLatentActor,
        opponentActor: SolverLatentActor,
        variant: SolverAblationVariant,
        puzzles: [Chess],
        maxPlies: Int = 10,
        options: SolverEvalOptions = SolverEvalOptions()
    ) async throws -> AblationMetricsRow {
        try await evaluateChessSuite(
            actor: actor, opponentActor: opponentActor, puzzles: puzzles,
            suite: ChessSuiteConfig(variant: variant, maxPlies: maxPlies, environment: "chess960", options: options))
    }

    private static func evaluateChessSuite(
        actor: SolverLatentActor,
        opponentActor: SolverLatentActor,
        puzzles: [Chess],
        suite: ChessSuiteConfig
    ) async throws -> AblationMetricsRow {
        await actor.resetGoal(goalTokens: Chess().goalTokens(solverToMove: true))
        await opponentActor.resetGoal(goalTokens: Chess().goalTokens(solverToMove: true))
        let matchup = ChessMatchup(
            actor: actor, opponent: opponentActor, variant: suite.variant,
            maxPlies: suite.maxPlies, evalDiagnostics: suite.options.evalDiagnostics)
        var scores: [Float] = []
        var flopsTotal: [Double] = []
        var flopsSearch: [Double] = []
        var envSteps: [Double] = []
        var acc = SolverMetricAccumulator()
        let t0 = CFAbsoluteTimeGetCurrent()

        for puzzle in puzzles {
            let ep = try await playChessPuzzle(start: puzzle, matchup: matchup)
            if suite.options.evalDiagnostics { acc.add(episode: ep.trace) }
            scores.append(ep.solvedMate ? 1.0 : 0.0)
            flopsTotal.append(ep.totalFlops)
            flopsSearch.append(ep.searchFlops)
            envSteps.append(Double(ep.envSteps))
        }
        let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0 / Double(max(1, puzzles.count))
        let meanScore = Double(scores.reduce(0, +)) / Double(max(1, scores.count))
        let rawP = pairedPValue(outcomes: scores, baseline: suite.options.baselineOutcomes)
        return AblationMetricsRow(
            variant: suite.variant, environment: suite.environment, primaryMetric: meanScore, smoothedElo: 0,
            avgTotalFLOPsPerEpisode: flopsTotal.reduce(0, +) / Double(max(1, flopsTotal.count)),
            avgSearchOnlyFLOPsPerEpisode: flopsSearch.reduce(0, +) / Double(max(1, flopsSearch.count)),
            avgEnvStepsPerEpisode: envSteps.reduce(0, +) / Double(max(1, envSteps.count)),
            avgMsPerEpisode: ms, rawPValue: rawP, perDepthHolmP: rawP, outcomes: scores,
            extended: suite.options.evalDiagnostics ? acc.finalize() : nil)
    }

    private static func playChessPuzzle(start: Chess, matchup: ChessMatchup) async throws -> ChessEpisodeResult {
        let costs = SolverFLOPsCosts()
        var pos = start
        let epCap = matchup.maxPlies * (Int(costs.baseCost) + 32 * Int(costs.simCost))
        var bA = SolverResourceBudget(maxSteps: matchup.maxPlies, totalFlops: epCap, flopsBase: Int(costs.baseCost), flopsPerSim: Int(costs.simCost))
        var bB = bA
        var epFlops = 0.0; var epSearch = 0.0; var epEnv = 0; var plies = 0
        var solverTurn = true
        var trace = EpisodeMetricTrace()
        let tEp = CFAbsoluteTimeGetCurrent()
        while pos.outcome == .ongoing, plies < matchup.maxPlies, !pos.legalMask.isEmpty {
            guard (solverTurn ? bA.canRunRoot : bB.canRunRoot) else { break }
            let stepOut: SearchStepSummary
            if solverTurn {
                let opts = SearchStepOptions(
                    useEncoderInsteadOfPredictor: matchup.variant == .noPredictor,
                    evalDiagnostics: matchup.evalDiagnostics)
                stepOut = try await matchup.actor.searchMove(
                    state: pos, motivation: MotivationOutput.neutral,
                    depthConfig: configuredDepth(variant: matchup.variant), budget: &bA, options: opts)
                epFlops += Double(stepOut.flopsSpent)
                epSearch += Double(max(0, stepOut.flopsSpent - bA.flopsBase))
                epEnv += stepOut.envSteps
                if matchup.evalDiagnostics {
                    trace.record(makeStepSample(summary: stepOut, shift: 0), environment: pos)
                }
            } else {
                stepOut = try await matchup.opponent.searchMove(
                    state: pos, motivation: MotivationOutput.neutral,
                    depthConfig: configuredDepth(variant: .baselineDense), budget: &bB)
            }
            guard let res = try? pos.step(stepOut.chosenAction) else { break }
            if res.sideToMoveChanged { solverTurn.toggle() }
            plies += 1
        }
        let solvedMate = pos.outcome == .sideToMoveLost && !solverTurn
        trace.finish(solved: solvedMate, elapsedSeconds: CFAbsoluteTimeGetCurrent() - tEp)
        return ChessEpisodeResult(solvedMate: solvedMate, totalFlops: epFlops, searchFlops: epSearch, envSteps: epEnv, trace: trace)
    }
}
