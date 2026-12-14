import BasaltCore
import BasaltEnvs
import BasaltSolver
import Foundation
import MLX

public enum SolverAblationVariant: String, Sendable, CaseIterable {
    case full
    case baselineDense
    case flatMLP
    case noEMeans
    case fixedDepth1
    case fixedDepth8
    case fixedDepth32
    case noMSub
    case noMotivation
    case noPredictor
}

public struct SolverEvalOptions: Sendable, Equatable {
    public var evalDiagnostics: Bool = false
    public var baselineOutcomes: [Float]?
    public var budgetPerEpisode: Int = 20000
    public var maxSteps: Int = 40

    public init(
        evalDiagnostics: Bool = false,
        baselineOutcomes: [Float]? = nil,
        budgetPerEpisode: Int = 20000,
        maxSteps: Int = 40
    ) {
        self.evalDiagnostics = evalDiagnostics
        self.baselineOutcomes = baselineOutcomes
        self.budgetPerEpisode = budgetPerEpisode
        self.maxSteps = maxSteps
    }
}

public struct AblationMetricsRow: Sendable {
    public let variant: SolverAblationVariant
    public let environment: String
    public let primaryMetric: Double
    public let smoothedElo: Double
    public let avgTotalFLOPsPerEpisode: Double
    public let avgSearchOnlyFLOPsPerEpisode: Double
    public let avgEnvStepsPerEpisode: Double
    public let avgMsPerEpisode: Double
    public let rawPValue: Double
    public let perDepthHolmP: Double
    public let outcomes: [Float]
    public let extended: SolverExtendedMetrics?

    public func withSignificance(rawPValue: Double, perDepthHolmP: Double) -> AblationMetricsRow {
        AblationMetricsRow(
            variant: variant, environment: environment, primaryMetric: primaryMetric,
            smoothedElo: smoothedElo, avgTotalFLOPsPerEpisode: avgTotalFLOPsPerEpisode,
            avgSearchOnlyFLOPsPerEpisode: avgSearchOnlyFLOPsPerEpisode, avgEnvStepsPerEpisode: avgEnvStepsPerEpisode,
            avgMsPerEpisode: avgMsPerEpisode, rawPValue: rawPValue, perDepthHolmP: perDepthHolmP,
            outcomes: outcomes, extended: extended)
    }
}

public enum SolverAblationRunner {
    public static func evaluateRubik(
        actor: SolverLatentActor,
        variant: SolverAblationVariant,
        positions: [(start: RubikCube, distance: Int)],
        budgetPerEpisode: Int = 20000,
        maxSteps: Int
    ) async throws -> AblationMetricsRow {
        try await evaluateRubik(
            actor: actor, variant: variant, positions: positions,
            options: SolverEvalOptions(budgetPerEpisode: budgetPerEpisode, maxSteps: maxSteps))
    }

    public static func evaluateRubik(
        actor: SolverLatentActor,
        variant: SolverAblationVariant,
        positions: [(start: RubikCube, distance: Int)],
        options: SolverEvalOptions = SolverEvalOptions()
    ) async throws -> AblationMetricsRow {
        await actor.resetGoal(goalTokens: RubikCube().goalTokens(solverToMove: true))
        var scores: [Float] = []
        var flopsTotal: [Double] = []
        var flopsSearch: [Double] = []
        var envSteps: [Double] = []
        var acc = SolverMetricAccumulator()
        let t0 = CFAbsoluteTimeGetCurrent()

        for (cube, oracleDist) in positions {
            let ep = try await runRubikEpisode(
                actor: actor, variant: variant, position: (cube, oracleDist), options: options)
            scores.append(ep.score)
            flopsTotal.append(ep.totalFlops)
            flopsSearch.append(ep.searchFlops)
            envSteps.append(Double(ep.envSteps))
            if options.evalDiagnostics { acc.add(episode: ep.trace) }
        }
        let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0 / Double(max(1, positions.count))
        let meanScore = Double(scores.reduce(0, +)) / Double(max(1, scores.count))
        let rawP = pairedPValue(outcomes: scores, baseline: options.baselineOutcomes)
        return AblationMetricsRow(
            variant: variant, environment: "rubik", primaryMetric: meanScore, smoothedElo: 0,
            avgTotalFLOPsPerEpisode: flopsTotal.reduce(0, +) / Double(max(1, flopsTotal.count)),
            avgSearchOnlyFLOPsPerEpisode: flopsSearch.reduce(0, +) / Double(max(1, flopsSearch.count)),
            avgEnvStepsPerEpisode: envSteps.reduce(0, +) / Double(max(1, envSteps.count)),
            avgMsPerEpisode: ms, rawPValue: rawP, perDepthHolmP: rawP, outcomes: scores,
            extended: options.evalDiagnostics ? acc.finalize() : nil)
    }

    private struct CheckersMatchup {
        let actor: SolverLatentActor
        let opponent: SolverLatentActor
        let variant: SolverAblationVariant
        let maxSteps: Int
        let evalDiagnostics: Bool
    }

    private struct CheckersGameResult {
        let point: Double
        let totalFlops: Double
        let searchFlops: Double
        let envSteps: Int
        let trace: EpisodeMetricTrace
    }

    public static func evaluateCheckersBallots(
        actor: SolverLatentActor,
        opponentActor: SolverLatentActor,
        variant: SolverAblationVariant,
        ballots: [CheckersBallot],
        maxSteps: Int = 80,
        options: SolverEvalOptions = SolverEvalOptions()
    ) async throws -> AblationMetricsRow {
        await actor.resetGoal(goalTokens: Checkers().goalTokens(solverToMove: true))
        await opponentActor.resetGoal(goalTokens: Checkers().goalTokens(solverToMove: true))
        let matchup = CheckersMatchup(
            actor: actor, opponent: opponentActor, variant: variant,
            maxSteps: maxSteps, evalDiagnostics: options.evalDiagnostics)
        var wins = 0.0; var draws = 0.0; var games = 0.0
        var pairScores: [Float] = []
        var flopsTotal: [Double] = []; var flopsSearch: [Double] = []; var envSteps: [Double] = []
        var acc = SolverMetricAccumulator()
        let t0 = CFAbsoluteTimeGetCurrent()

        for ballot in ballots {
            for swapColor in [false, true] {
                let res = try await playCheckersGame(start: ballot.start, matchup: matchup, swapColor: swapColor)
                if res.point == 1.0 { wins += 1 } else if res.point == 0.5 { draws += 1 }
                games += 1
                pairScores.append(Float(res.point))
                flopsTotal.append(res.totalFlops); flopsSearch.append(res.searchFlops); envSteps.append(Double(res.envSteps))
                if options.evalDiagnostics { acc.add(episode: res.trace) }
            }
        }
        let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0 / max(1, games)
        let baseline = options.baselineOutcomes ?? Array(repeating: Float(0.5), count: pairScores.count)
        let rawP = pairedPValue(outcomes: pairScores, baseline: baseline)
        return AblationMetricsRow(
            variant: variant, environment: "checkers", primaryMetric: (wins + 0.5 * draws) / max(1, games),
            smoothedElo: PairedTestStatistics.smoothedEloDelta(wins: wins, draws: draws, totalGames: games),
            avgTotalFLOPsPerEpisode: flopsTotal.reduce(0, +) / Double(max(1, flopsTotal.count)),
            avgSearchOnlyFLOPsPerEpisode: flopsSearch.reduce(0, +) / Double(max(1, flopsSearch.count)),
            avgEnvStepsPerEpisode: envSteps.reduce(0, +) / Double(max(1, envSteps.count)),
            avgMsPerEpisode: ms, rawPValue: rawP, perDepthHolmP: rawP, outcomes: pairScores,
            extended: options.evalDiagnostics ? acc.finalize() : nil)
    }

    private static func playCheckersGame(start: Checkers, matchup: CheckersMatchup, swapColor: Bool) async throws -> CheckersGameResult {
        let costs = SolverFLOPsCosts()
        var pos = start
        let gameBudget = matchup.maxSteps * (Int(costs.baseCost) + 32 * Int(costs.simCost))
        var bA = SolverResourceBudget(maxSteps: matchup.maxSteps, totalFlops: gameBudget, flopsBase: Int(costs.baseCost), flopsPerSim: Int(costs.simCost))
        var bB = bA
        var epFlops = 0.0; var epSearch = 0.0; var epEnv = 0; var plies = 0
        var isFirstAgentTurn = !swapColor
        var trace = EpisodeMetricTrace()
        let tEp = CFAbsoluteTimeGetCurrent()
        while pos.outcome == .ongoing, plies < matchup.maxSteps, !pos.legalMask.isEmpty {
            guard (isFirstAgentTurn ? bA.canRunRoot : bB.canRunRoot) else { break }
            let stepOut: SearchStepSummary
            if isFirstAgentTurn {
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
            if res.sideToMoveChanged { isFirstAgentTurn.toggle() }
            plies += 1
        }
        let point = pos.outcome == .sideToMoveLost ? (isFirstAgentTurn ? 0.0 : 1.0) : 0.5
        trace.finish(solved: point == 1.0, elapsedSeconds: CFAbsoluteTimeGetCurrent() - tEp)
        return CheckersGameResult(point: point, totalFlops: epFlops, searchFlops: epSearch, envSteps: epEnv, trace: trace)
    }

    static func configuredDepth(variant: SolverAblationVariant) -> DepthRegulatorConfig {
        switch variant {
        case .fixedDepth1: return DepthRegulatorConfig(weights: DepthRegulatorWeights(distance: 0, focus: 0, curiosity: 0, entropy: 0), bias: -10.0)
        case .fixedDepth8: return DepthRegulatorConfig(weights: DepthRegulatorWeights(distance: 0, focus: 0, curiosity: 0, entropy: 0), bias: 0.4)
        case .fixedDepth32: return DepthRegulatorConfig(weights: DepthRegulatorWeights(distance: 0, focus: 0, curiosity: 0, entropy: 0), bias: 10.0)
        default: return DepthRegulatorConfig()
        }
    }
}

extension SolverAblationRunner {
    public static func applySignificance(
        _ rows: [AblationMetricsRow],
        baselineVariant: SolverAblationVariant = .baselineDense
    ) -> [AblationMetricsRow] {
        guard !rows.isEmpty else { return rows }
        let baseIdx = rows.firstIndex { $0.variant == baselineVariant }
            ?? rows.firstIndex { $0.variant == .full }
            ?? 0
        let baseOutcomes = rows[baseIdx].outcomes
        var rawPs: [Double] = []
        var compareIndices: [Int] = []
        for idx in rows.indices where idx != baseIdx {
            compareIndices.append(idx)
            rawPs.append(pairedPValue(outcomes: rows[idx].outcomes, baseline: baseOutcomes))
        }
        let holm = PairedTestStatistics.holmBonferroni(rawPs)
        var out = rows
        out[baseIdx] = rows[baseIdx].withSignificance(rawPValue: 1.0, perDepthHolmP: 1.0)
        for (pos, idx) in compareIndices.enumerated() {
            out[idx] = rows[idx].withSignificance(rawPValue: rawPs[pos], perDepthHolmP: holm[pos])
        }
        return out
    }

    static func pairedPValue(outcomes: [Float], baseline: [Float]?) -> Double {
        guard let baseline, !outcomes.isEmpty, baseline.count == outcomes.count else { return 1.0 }
        let isBinary = outcomes.allSatisfy { abs($0) < 1e-6 || abs($0 - 1.0) < 1e-6 }
            && baseline.allSatisfy { abs($0) < 1e-6 || abs($0 - 1.0) < 1e-6 }
        if isBinary {
            var w2r = 0
            var r2w = 0
            for (b, c) in zip(baseline, outcomes) {
                if b < 0.5 && c > 0.5 { w2r += 1 }
                else if b > 0.5 && c < 0.5 { r2w += 1 }
            }
            return PairedTestStatistics.mcnemarExactPValue(wrongToRight: w2r, rightToWrong: r2w)
        }
        let deltas = zip(outcomes, baseline).map { Double($0 - $1) }
        return PairedTestStatistics.signFlipPermutationPValue(pairedDeltas: deltas)
    }

    static func makeStepSample(
        summary: SearchStepSummary,
        shift: Float,
        oracleDistance: Int? = nil,
        oracleValue: Float? = nil
    ) -> SolverMetricStepSample {
        var sample = SolverMetricStepSample(
            chosenAction: summary.chosenAction,
            predictedDistance: summary.dWin,
            predictedValue: summary.value,
            oracleDistance: oracleDistance,
            oracleValue: oracleValue,
            search: StepSearchDiagnostics(
                priors: summary.priors,
                visitCounts: summary.visitCounts,
                predictionError: summary.predictionError,
                latentNorm: summary.latentNorm,
                tacticalExpertShare: summary.tacticalExpertShare))
        sample.regulator = StepRegulatorDiagnostics(
            subgoalShift: shift,
            depthChosen: summary.depthChosen,
            entropy: summary.entropy,
            prunedLeaves: summary.prunedLeaves)
        return sample
    }

    private static func runRubikEpisode(
        actor: SolverLatentActor,
        variant: SolverAblationVariant,
        position: (start: RubikCube, distance: Int),
        options: SolverEvalOptions
    ) async throws -> (score: Float, totalFlops: Double, searchFlops: Double, envSteps: Int, trace: EpisodeMetricTrace) {
        let costs = SolverFLOPsCosts()
        var state = position.start
        let oracleDist = position.distance
        var budget = SolverResourceBudget(maxSteps: options.maxSteps, totalFlops: options.budgetPerEpisode, flopsBase: Int(costs.baseCost), flopsPerSim: Int(costs.simCost))
        var stepsTaken = 0
        var epFlops = 0.0
        var epSearchFlops = 0.0
        var epEnvSteps = 0
        var motTrace = EpisodeMotivationTrace(twoPlayer: false)
        var metricTrace = EpisodeMetricTrace(oracleOptimalSteps: oracleDist)
        let t0 = CFAbsoluteTimeGetCurrent()
        while state.outcome == .ongoing, stepsTaken < options.maxSteps, budget.canRunRoot {
            let mot = variant == .noMotivation
                ? MotivationOutput.neutral
                : motTrace.step(MotivationStepInput(dRemOnPrevSub: 10, dRemOnCurrentSub: 10, valueNow: 0))
            let effMot = variant == .noMSub
                ? MotivationOutput(focus: mot.focus, curiosity: mot.curiosity, shift: 0, resetToGlobalGoal: mot.resetToGlobalGoal, rho: mot.rho, branchPruneRate: mot.branchPruneRate)
                : mot
            let opts = SearchStepOptions(
                sampleDepth: false,
                useEncoderInsteadOfPredictor: variant == .noPredictor,
                temperature: 0,
                vPrune: -0.9,
                evalDiagnostics: options.evalDiagnostics)
            let summary = try await actor.searchMove(state: state, motivation: effMot, depthConfig: configuredDepth(variant: variant), budget: &budget, options: opts)
            if options.evalDiagnostics {
                let dOracle: Int? = stepsTaken == 0 ? oracleDist : nil
                let vOracle: Float? = stepsTaken == 0 ? SolverBellman.rubikTeacherValue(distance: oracleDist) : nil
                metricTrace.record(makeStepSample(summary: summary, shift: effMot.shift, oracleDistance: dOracle, oracleValue: vOracle), environment: state)
            }
            _ = try? state.step(summary.chosenAction)
            stepsTaken += 1
            epFlops += Double(summary.flopsSpent)
            epSearchFlops += Double(max(0, summary.flopsSpent - budget.flopsBase))
            epEnvSteps += summary.envSteps
        }
        let solved = state.outcome == .solved
        metricTrace.finish(solved: solved, elapsedSeconds: CFAbsoluteTimeGetCurrent() - t0)
        return (solved ? 1.0 : 0.0, epFlops, epSearchFlops, epEnvSteps, metricTrace)
    }
}
