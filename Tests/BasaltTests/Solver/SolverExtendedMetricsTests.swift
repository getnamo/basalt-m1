@testable import BasaltCLI
import BasaltCore
import BasaltEnvs
import BasaltSolver
@testable import BasaltSolverMLX
import Foundation
import Testing

@Suite("TS-11 Extended Solver Metrics & Statistical Wiring")
struct SolverExtendedMetricsTests {
    private static func makeStep(
        predDist: Float,
        predVal: Float,
        oracleDist: Int,
        oracleVal: Float,
        search: StepSearchDiagnostics,
        reg: StepRegulatorDiagnostics
    ) -> SolverMetricStepSample {
        var sample = SolverMetricStepSample(
            chosenAction: 33, predictedDistance: predDist, predictedValue: predVal,
            oracleDistance: oracleDist, oracleValue: oracleVal, search: search)
        sample.regulator = reg
        return sample
    }

    @Test("All 10 extended metrics accumulate with exact mathematical values")
    func allTenMetricsExactValues() {
        let quietBoard = Checkers()
        let tacticalBoard = Checkers(ownMen: 1 << 8, ownKings: 0, opponentMen: 1 << 12, opponentKings: 0)
        var ep1 = EpisodeMetricTrace(oracleOptimalSteps: 2)
        ep1.record(Self.makeStep(
            predDist: 3.0, predVal: 0.5, oracleDist: 2, oracleVal: 1.0,
            search: StepSearchDiagnostics(priors: [33: 0.5, 34: 0.5], visitCounts: [33: 9, 34: 1], predictionError: 0.2, latentNorm: 2.0, tacticalExpertShare: 0.8),
            reg: StepRegulatorDiagnostics(subgoalShift: 1.0, depthChosen: 8, entropy: 0.9, prunedLeaves: 2)), environment: tacticalBoard)
        ep1.record(Self.makeStep(
            predDist: 1.0, predVal: 1.0, oracleDist: 1, oracleVal: 1.0,
            search: StepSearchDiagnostics(priors: [33: 0.5, 34: 0.5], visitCounts: [33: 5, 34: 5], predictionError: 0.4, latentNorm: 2.0, tacticalExpertShare: 0.2),
            reg: StepRegulatorDiagnostics(subgoalShift: 0.0, depthChosen: 2, entropy: 0.2, prunedLeaves: 0)), environment: quietBoard)
        ep1.finish(solved: true, elapsedSeconds: 0.5)

        var ep2 = EpisodeMetricTrace(oracleOptimalSteps: 2)
        ep2.record(Self.makeStep(
            predDist: 4.0, predVal: -1.0, oracleDist: 4, oracleVal: -1.0,
            search: StepSearchDiagnostics(priors: [33: 0.5, 34: 0.5], visitCounts: [33: 5, 34: 5], predictionError: 0.2, latentNorm: 2.0, tacticalExpertShare: 0.2),
            reg: StepRegulatorDiagnostics(subgoalShift: 1.0, depthChosen: 16, entropy: 0.7, prunedLeaves: 4)), environment: quietBoard)
        ep2.finish(solved: false, elapsedSeconds: 1.5)

        var acc = SolverMetricAccumulator()
        acc.add(episode: ep1)
        acc.add(episode: ep2)
        let m = acc.finalize()

        #expect(abs((m.routeOptimalityRatio ?? -1) - 1.0) < 1e-9)
        #expect(abs(m.solutionsPerSecond - 0.5) < 1e-9)
        #expect(abs((m.verifierDistanceMAE ?? -1) - (1.0 / 3.0)) < 1e-9)
        #expect(abs((m.verifierValueBrier ?? -1) - (0.0625 / 3.0)) < 1e-9)
        #expect(m.searchPolicyGainKL > 0.1)
        #expect(abs(m.latentTreeDriftRatio - (0.4 / 3.0)) < 1e-5)
        #expect(abs(m.moeFamilySpecializationGap - 0.6) < 1e-5)
        #expect(abs((m.subgoalShiftRecoveryRate ?? -1) - 0.5) < 1e-9)
        #expect((m.depthDifficultyCorrelation ?? -2) > 0.5)
        #expect(abs(m.deadBranchPruneYield - (6.0 / 26.0)) < 1e-9)
    }

    @Test("Nil oracle guards skip unannotated steps cleanly while env.isTactical fallback still scores MoE gap")
    func nilOracleGuardsAndTacticalFallback() {
        let quietBoard = Checkers()
        let tacticalBoard = Checkers(ownMen: 1 << 8, ownKings: 0, opponentMen: 1 << 12, opponentKings: 0)
        var trace = EpisodeMetricTrace(oracleOptimalSteps: nil)

        var sQuiet = SolverMetricStepSample(
            chosenAction: 33, predictedDistance: 3.0, predictedValue: 0.0,
            search: StepSearchDiagnostics(priors: [33: 0.5, 34: 0.5], visitCounts: [33: 5, 34: 5], tacticalExpertShare: 0.25))
        sQuiet.regulator = StepRegulatorDiagnostics(subgoalShift: 0, depthChosen: 4, entropy: 0.3, prunedLeaves: 1)
        trace.record(sQuiet, environment: quietBoard)

        var sTactical = SolverMetricStepSample(
            chosenAction: 33, predictedDistance: 2.0, predictedValue: 0.5,
            search: StepSearchDiagnostics(priors: [33: 0.5, 34: 0.5], visitCounts: [33: 8, 34: 2], tacticalExpertShare: 0.75))
        sTactical.regulator = StepRegulatorDiagnostics(subgoalShift: 0, depthChosen: 8, entropy: 0.9, prunedLeaves: 1)
        trace.record(sTactical, environment: tacticalBoard)
        trace.finish(solved: false, elapsedSeconds: 2.0)

        var acc = SolverMetricAccumulator()
        acc.add(episode: trace)
        let m = acc.finalize()

        #expect(m.routeOptimalityRatio == nil)
        #expect(m.verifierDistanceMAE == nil)
        #expect(m.verifierValueBrier == nil)
        #expect(m.subgoalShiftRecoveryRate == nil)
        #expect(m.solutionsPerSecond == 0.0)
        #expect(abs(m.moeFamilySpecializationGap - 0.5) < 1e-9)
        #expect(abs((m.depthDifficultyCorrelation ?? 0.0) - 1.0) < 1e-9)
        #expect(abs(m.deadBranchPruneYield - (2.0 / 12.0)) < 1e-9)
    }

    @Test("SolverExtendedMetrics and SolverEvalReport serialize snake_case JSON with schema_version 2")
    func jsonSchemaAndSnakeCaseRoundTrip() throws {
        var metrics = SolverExtendedMetrics()
        metrics.solutionsPerSecond = 2.5
        metrics.searchPolicyGainKL = 0.42
        let row = AblationMetricsRow(
            variant: .full, environment: "rubik", primaryMetric: 0.875, smoothedElo: 120.0,
            avgTotalFLOPsPerEpisode: 1000, avgSearchOnlyFLOPsPerEpisode: 800,
            avgEnvStepsPerEpisode: 12.0, avgMsPerEpisode: 5.0,
            rawPValue: 0.03125, perDepthHolmP: 0.03125,
            outcomes: [1, 1, 1, 1, 1, 1, 1, 0], extended: metrics)
        let report = SolverEvalReport(
            environment: "rubik", teacherMode: "oracle", episodes: 8,
            variants: [SolverEvalVariantReport(row: row)])

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let data = try encoder.encode(report)
        let json = try #require(String(data: data, encoding: .utf8))
        #expect(json.contains("\"schema_version\":2"))
        #expect(json.contains("\"route_optimality_ratio\":null"))
        #expect(json.contains("\"solutions_per_second\":2.5"))
        #expect(json.contains("\"search_policy_gain_kl\":0.42"))
        #expect(json.contains("\"dead_branch_prune_yield\":0"))

        let decoded = try JSONDecoder().decode(SolverEvalReport.self, from: data)
        #expect(decoded == report)
    }

    @Test("SolverAblationRunner.applySignificance computes real McNemar and sign-flip Holm p-values")
    func significanceReplacesPlaceholders() {
        let baseBinary = AblationMetricsRow(
            variant: .baselineDense, environment: "rubik", primaryMetric: 0.0, smoothedElo: 0,
            avgTotalFLOPsPerEpisode: 100, avgSearchOnlyFLOPsPerEpisode: 80, avgEnvStepsPerEpisode: 10, avgMsPerEpisode: 1,
            rawPValue: 1.0, perDepthHolmP: 1.0, outcomes: [Float](repeating: 0, count: 10), extended: nil)
        let fullBinary = AblationMetricsRow(
            variant: .full, environment: "rubik", primaryMetric: 1.0, smoothedElo: 0,
            avgTotalFLOPsPerEpisode: 100, avgSearchOnlyFLOPsPerEpisode: 80, avgEnvStepsPerEpisode: 10, avgMsPerEpisode: 1,
            rawPValue: 1.0, perDepthHolmP: 1.0, outcomes: [Float](repeating: 1, count: 10), extended: nil)
        let tiedBinary = AblationMetricsRow(
            variant: .fixedDepth1, environment: "rubik", primaryMetric: 0.0, smoothedElo: 0,
            avgTotalFLOPsPerEpisode: 100, avgSearchOnlyFLOPsPerEpisode: 80, avgEnvStepsPerEpisode: 10, avgMsPerEpisode: 1,
            rawPValue: 1.0, perDepthHolmP: 1.0, outcomes: [Float](repeating: 0, count: 10), extended: nil)

        let binaryRes = SolverAblationRunner.applySignificance([baseBinary, fullBinary, tiedBinary], baselineVariant: .baselineDense)
        #expect(binaryRes[0].rawPValue == 1.0 && binaryRes[0].perDepthHolmP == 1.0)
        #expect(binaryRes[1].rawPValue < 0.005)
        #expect(binaryRes[1].perDepthHolmP >= binaryRes[1].rawPValue && binaryRes[1].perDepthHolmP < 0.01)
        #expect(binaryRes[2].rawPValue == 1.0)

        let baseCont = AblationMetricsRow(
            variant: .baselineDense, environment: "checkers", primaryMetric: 0.5, smoothedElo: 0,
            avgTotalFLOPsPerEpisode: 100, avgSearchOnlyFLOPsPerEpisode: 80, avgEnvStepsPerEpisode: 10, avgMsPerEpisode: 1,
            rawPValue: 1.0, perDepthHolmP: 1.0, outcomes: Array(repeating: Float(0.25), count: 8), extended: nil)
        let fullCont = AblationMetricsRow(
            variant: .full, environment: "checkers", primaryMetric: 0.75, smoothedElo: 100,
            avgTotalFLOPsPerEpisode: 100, avgSearchOnlyFLOPsPerEpisode: 80, avgEnvStepsPerEpisode: 10, avgMsPerEpisode: 1,
            rawPValue: 1.0, perDepthHolmP: 1.0, outcomes: Array(repeating: Float(0.75), count: 8), extended: nil)

        let contRes = SolverAblationRunner.applySignificance([baseCont, fullCont], baselineVariant: .baselineDense)
        #expect(contRes[1].rawPValue < 0.05)
        #expect(contRes[1].perDepthHolmP == contRes[1].rawPValue)
    }

    @Test("SearchStepOptions.evalDiagnostics gates expensive metrics cleanly and wires evaluateRubik")
    func evalDiagnosticsGateAndEvaluateRubik() async throws {
        var cfg = SolverModelConfig(spec: RubikCube.spec)
        cfg.latentDimensions = 32
        cfg.operatorDimensions = 16
        cfg.attentionHeads = 4
        let actor = SolverLatentActor(modelConfig: cfg, ksClusters: 8, koClusters: 8, seed: 3)
        await actor.resetGoal(goalTokens: RubikCube().goalTokens(solverToMove: true))
        var rng = EnvRNG(seed: 19)
        let (cube, _) = RubikCube.scramble(depth: 2, using: &rng)
        let depthCfg = DepthRegulatorConfig(weights: DepthRegulatorWeights(distance: 0, focus: 0, curiosity: 0, entropy: 0), bias: 0.4)

        var bFast = SolverResourceBudget(totalFlops: 1000, flopsBase: 25, flopsPerSim: 10)
        let fast = try await actor.searchMove(
            state: cube, motivation: .neutral, depthConfig: depthCfg, budget: &bFast,
            options: SearchStepOptions(evalDiagnostics: false))
        #expect(fast.predictionError == 0 && fast.priors.isEmpty && fast.tacticalExpertShare == 0 && fast.latentNorm == 1)

        var bDiag = SolverResourceBudget(totalFlops: 1000, flopsBase: 25, flopsPerSim: 10)
        let diag = try await actor.searchMove(
            state: cube, motivation: .neutral, depthConfig: depthCfg, budget: &bDiag,
            options: SearchStepOptions(evalDiagnostics: true))
        #expect(!diag.priors.isEmpty && diag.latentNorm > 0 && diag.tacticalExpertShare >= 0 && diag.tacticalExpertShare <= 1)

        let noExt = try await SolverAblationRunner.evaluateRubik(
            actor: actor, variant: .full, positions: [(start: cube, distance: 2)],
            options: SolverEvalOptions(evalDiagnostics: false, budgetPerEpisode: 1000, maxSteps: 2))
        #expect(noExt.extended == nil)

        let withExt = try await SolverAblationRunner.evaluateRubik(
            actor: actor, variant: .full, positions: [(start: cube, distance: 2)],
            options: SolverEvalOptions(evalDiagnostics: true, budgetPerEpisode: 1000, maxSteps: 2))
        #expect(withExt.extended != nil)
        await actor.releaseResources()
    }
}
