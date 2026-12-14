import BasaltEnvs
@testable import BasaltSolver
@testable import BasaltSolverMLX
import Foundation
import MLX
import Testing

@Suite("TS-16 & TS-17 V3 Milestone Ladder, Eval Metrics Schema, and Colab GPU Fallback")
struct TSV3MilestoneAndFallbackTests {
    @Test("Seven canonical milestones ckpt-50..ckpt-95 advance monotonically and reject complete-solver source")
    func milestoneProgressionAndSourceGuard() throws {
        #expect(TSV3MilestoneLadder.canonicalThresholds == [0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95])
        #expect(TSV3MilestoneLadder.canonicalTargets.map(\.label) == ["ckpt-50", "ckpt-60", "ckpt-70", "ckpt-80", "ckpt-85", "ckpt-90", "ckpt-95"])

        var ladder = TSV3MilestoneLadder()
        let step0 = try ladder.evaluate(solveRate: 0.49, source: .neuralOnly, rubikCompleteSolveRate: 1.0)
        #expect(step0.newlyReached.isEmpty && step0.highestReached == nil && !step0.allMilestonesReached)

        let step1 = try ladder.evaluate(solveRate: 0.62, source: .neuralOnly, rubikCompleteSolveRate: 1.0)
        #expect(step1.newlyReached.map(\.label) == ["ckpt-50", "ckpt-60"] && step1.checkpointLabel == "ckpt-60")

        let repeatStep = try ladder.evaluate(solveRate: 0.62, source: .neuralOnly)
        #expect(repeatStep.newlyReached.isEmpty && repeatStep.highestReached?.label == "ckpt-60")

        let step2 = try ladder.evaluate(solveRate: 0.85, source: .neuralOnly)
        #expect(step2.newlyReached.map(\.label) == ["ckpt-70", "ckpt-80", "ckpt-85"])

        let step3 = try ladder.evaluate(solveRate: 0.95, source: .neuralOnly)
        #expect(step3.newlyReached.map(\.label) == ["ckpt-90", "ckpt-95"] && step3.allMilestonesReached)

        #expect(throws: TSV3MilestoneValidationError.milestoneConflatesCompleteSolver(neuralOnly: 0.95, rubikComplete: 0.95, claimedLabel: "rubik_complete_solve_rate")) {
            _ = try ladder.evaluate(solveRate: 0.95, source: .rubikComplete)
        }
    }

    @Test("Fail-closed report validator rejects neural vs complete-solver conflation, mismatches, and missing buckets")
    func reportValidatorNonConflationGuards() throws {
        let claimedHighReport = Self.makeReport(checkpoint: "ckpt-95", neuralRate: 0.62, rubikCompleteRate: 1.0, milestoneTarget: 0.95)
        #expect(throws: TSV3MilestoneValidationError.milestoneConflatesCompleteSolver(neuralOnly: 0.62, rubikComplete: 1.0, claimedLabel: "ckpt-95")) {
            try TSV3MilestoneLadder.validateReport(claimedHighReport)
        }

        let badJson = try String(decoding: JSONEncoder().encode(Self.makeReport(checkpoint: "eval-01", neuralRate: 0.62, rubikCompleteRate: 1.0)), as: UTF8.self)
            .replacingOccurrences(of: "\"neural_only_solve_rate\":0.62", with: "\"neural_only_solve_rate\":0.80")
        let mismatched = try JSONDecoder().decode(TSV3EvalMetricsReport.self, from: Data(badJson.utf8))
        #expect(throws: TSV3MilestoneValidationError.neuralOnlyMismatchWithOverall(neuralOnly: 0.80, overall: 0.62)) {
            try TSV3MilestoneLadder.validateReport(mismatched)
        }

        let forgedReport = TSV3EvalMetricsReport(
            checkpoint: "ckpt-95", checkpointIndex: 1, overall: Self.makeOverall(solveRate: 1.0),
            byBucket: Self.uniformBuckets(rate: 0.62, completeRate: 1.0), rubikCompleteSolveRate: 1.0)
        do {
            try TSV3MilestoneLadder.validateReport(forgedReport)
            Issue.record("expected milestoneConflatesCompleteSolver error")
        } catch TSV3MilestoneValidationError.milestoneConflatesCompleteSolver(let neural, let complete, let label) {
            #expect(abs(neural - 0.62) < 1e-9 && complete == 1.0 && label == "ckpt-95")
        }

        var partialBuckets = Self.uniformBuckets(rate: 0.62, completeRate: 1.0)
        partialBuckets.removeValue(forKey: .chess960)
        let missingBucketReport = TSV3EvalMetricsReport(
            checkpoint: "eval-02", checkpointIndex: 2, overall: Self.makeOverall(solveRate: 0.62, episodes: 240),
            byBucket: partialBuckets)
        #expect(throws: TSV3MilestoneValidationError.missingRequiredBucket("chess960")) {
            try TSV3MilestoneLadder.validateReport(missingBucketReport)
        }

        var badBuckets = Self.uniformBuckets(rate: 0.62, completeRate: 1.0)
        badBuckets[.rubik2x2]?.rubikCompleteSolveRate = 0.40
        let badBucketReport = TSV3EvalMetricsReport(
            checkpoint: "eval-02", checkpointIndex: 2, overall: Self.makeOverall(solveRate: 0.62),
            byBucket: badBuckets, rubikCompleteSolveRate: 0.80)
        #expect(throws: TSV3MilestoneValidationError.completeRateBelowNeuralOnly(bucket: "rubik_2x2", neuralOnly: 0.62, complete: 0.40)) {
            try TSV3MilestoneLadder.validateReport(badBucketReport)
        }
    }

    @Test("TSV3EvalMetricsReport round-trips eval_metrics.json v3 schema and renders deterministic Markdown scorecard")
    func evalMetricsV3RoundTripAndScorecard() throws {
        let overall = Self.makeRichOverall(solveRate: 0.81, episodes: 280)
        let report = TSV3EvalMetricsReport(
            checkpoint: "ckpt-80", checkpointIndex: 8, overall: overall,
            byBucket: Self.uniformBuckets(rate: 0.81, completeRate: 1.0, episodesPerBucket: 40),
            rubikCompleteSolveRate: 1.0, milestoneTarget: 0.80)

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let data = try encoder.encode(report)
        let json = try #require(String(data: data, encoding: .utf8))
        #expect(json.contains("\"schema_version\":3") && json.contains("\"neural_only_solve_rate\":0.81") && json.contains("\"rubik_complete_solve_rate\":1"))
        #expect(json.contains("\"latent_tree_drift_ratio\":0.19") && json.contains("\"moe_family_specialization_gap\":0.27") && json.contains("\"subgoal_shift_recovery_rate\":0.83"))
        let jsonObj = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        let bucketDict = try #require(jsonObj["by_bucket"] as? [String: Any])
        for bucket in TSV3DomainBucket.allCases { #expect(bucketDict[bucket.rawValue] != nil) }

        let decoded = try JSONDecoder().decode(TSV3EvalMetricsReport.self, from: data)
        #expect(decoded == report)

        var ladder = TSV3MilestoneLadder()
        let decision = try ladder.advance(with: decoded)
        #expect(decision.highestReached?.label == "ckpt-80")

        let md1 = decoded.renderMarkdownScorecard(ladder: ladder)
        #expect(md1 == decoded.renderMarkdownScorecard(ladder: ladder) && md1.contains("Overall Neural-Only Solve Rate") && md1.contains("Rubik Complete Solve Rate"))
        for bucket in TSV3DomainBucket.allCases { #expect(md1.contains("`\(bucket.rawValue)`")) }

        let noCompleteReport = TSV3EvalMetricsReport(
            checkpoint: "eval-03", checkpointIndex: 3, overall: overall,
            byBucket: Self.uniformBuckets(rate: 0.81, completeRate: nil, episodesPerBucket: 40))
        let noCompleteJson = try #require(String(data: encoder.encode(noCompleteReport), encoding: .utf8))
        #expect(!noCompleteJson.contains("rubik_complete_solve_rate") && !noCompleteReport.renderMarkdownScorecard().contains("Rubik Complete Solve Rate"))
    }

    @Test("Colab GPU fallback cascade H100->A100->L4->G4->T4 selects AMP, batch size, and stopOnExit cleanup")
    func colabGPUFallbackCascadeAndCleanup() throws {
        #expect(TSV3ColabGPUTier.fallbackCascade == [.h100, .a100, .l4, .g4, .t4])
        let planner = TSV3ColabGPUFallbackPlanner()
        let plans = try planner.fullCascadePlans()
        #expect(plans.map(\.tier) == [.h100, .a100, .l4, .g4, .t4])
        #expect(plans.map(\.ampMode) == [.bfloat16, .bfloat16, .bfloat16, .bfloat16, .float16])
        #expect(plans.map(\.requiresGradScaler) == [false, false, false, false, true])
        #expect(plans.map(\.batchSize) == [512, 256, 192, 160, 128])
        #expect(plans.allSatisfy { $0.stopOnExit && $0.cleanup.isFailSafeConfigured && $0.pinCorpusInVRAM })

        let all = Set(TSV3ColabGPUTier.allCases)
        let pA100 = try planner.nextFallback(after: .h100, availableTiers: all)
        let pL4 = try planner.nextFallback(after: .a100, availableTiers: all)
        let pG4 = try planner.nextFallback(after: .l4, availableTiers: all)
        let pT4 = try planner.nextFallback(after: .g4, availableTiers: all)
        #expect([pA100.tier, pL4.tier, pG4.tier, pT4.tier] == [.a100, .l4, .g4, .t4])
        #expect(throws: TSV3ColabFallbackError.noAvailableTier) {
            _ = try planner.nextFallback(after: .t4, availableTiers: all)
        }

        let fp16Fallback = try planner.resolvePlan(availableTiers: [.h100], bf16Supported: false)
        #expect(fp16Fallback.ampMode == .float16 && fp16Fallback.requiresGradScaler)

        let unsafePlanner = TSV3ColabGPUFallbackPlanner(cleanup: TSV3ColabVMGuaranteedCleanup(stopOnExit: false))
        #expect(throws: TSV3ColabFallbackError.vmCleanupNotGuaranteed) {
            _ = try unsafePlanner.resolvePlan(availableTiers: all)
        }
    }
}

extension TSV3MilestoneAndFallbackTests {
    static func makeRichOverall(solveRate: Double, episodes: Int) -> TSV3OverallMetrics {
        var ext = SolverExtendedMetrics()
        ext.routeOptimalityRatio = 0.91
        ext.solutionsPerSecond = 14.5
        ext.verifierDistanceMAE = 0.72
        ext.verifierValueBrier = 0.08
        ext.searchPolicyGainKL = 0.34
        ext.latentTreeDriftRatio = 0.19
        ext.moeFamilySpecializationGap = 0.27
        ext.subgoalShiftRecoveryRate = 0.83
        ext.depthDifficultyCorrelation = 0.64
        ext.deadBranchPruneYield = 0.12
        return TSV3OverallMetrics(solveRate: solveRate, avgMsPerEpisode: 68.5, episodes: episodes, extended: ext)
    }

    static func makeOverall(solveRate: Double, episodes: Int = 280) -> TSV3OverallMetrics {
        var overall = TSV3OverallMetrics()
        overall.solveRate = solveRate
        overall.avgMsPerEpisode = 12.0
        overall.episodes = episodes
        return overall
    }

    static func uniformBuckets(rate: Double, completeRate: Double?, episodesPerBucket: Int = 40) -> [TSV3DomainBucket: TSV3BucketMetrics] {
        var map: [TSV3DomainBucket: TSV3BucketMetrics] = [:]
        for bucket in TSV3DomainBucket.allCases {
            var m = TSV3BucketMetrics(solveRate: rate, avgMsPerEpisode: 10.0, episodes: episodesPerBucket)
            if bucket.isRubik {
                m.neuralOnlySolveRate = rate
                m.rubikCompleteSolveRate = completeRate
            }
            map[bucket] = m
        }
        return map
    }

    static func makeReport(checkpoint: String, neuralRate: Double, rubikCompleteRate: Double?, milestoneTarget: Double? = nil) -> TSV3EvalMetricsReport {
        TSV3EvalMetricsReport(
            checkpoint: checkpoint, checkpointIndex: 5, overall: makeOverall(solveRate: neuralRate),
            byBucket: uniformBuckets(rate: neuralRate, completeRate: rubikCompleteRate),
            rubikCompleteSolveRate: rubikCompleteRate, milestoneTarget: milestoneTarget)
    }
}

@Suite("TS-16 & TS-17 Transposition Search, 1-Ply Tactical Check, Per-Size Rubik, and Open-Loop Drift", .serialized)
struct TSV3TranspositionSearchTests {
    @Test("Weighted A* vs PUCT modes, stateHash transposition table deduplication, and cycle prevention")
    func transpositionTableAndSearchModes() throws {
        #expect(SearchMode.resolved(forTwoPlayer: false) == .weightedAStar)
        #expect(SearchMode.resolved(forTwoPlayer: true) == .puct)

        let rubikCtx = Self.buildContext(spec: RubikCube.spec, goalTokens: RubikCube().goalTokens(solverToMove: true), seed: 11)
        var cube = RubikCube()
        cube.apply(1)
        cube.apply(6)
        cube.apply(12)
        var childZero = cube
        childZero.apply(0)

        let aStarCfg = TranspositionSearchConfig(mode: nil, maxSimsCap: 64, topActs: 24, waveSize: 8)
        let resAStar = try SolverTranspositionSearch.search(
            state: cube, context: rubikCtx, config: aStarCfg, visitedRootHashes: [childZero.stateCycleHash])
        #expect(resAStar.mode == .weightedAStar)
        #expect(cube.legalMask.contains(resAStar.chosenAction))
        #expect(resAStar.chosenAction != 0)
        #expect(resAStar.cyclePrunedCount >= 1)
        #expect(resAStar.transpositionHits >= 1)
        #expect(resAStar.visitedStateCount == resAStar.visitedHashes.count)
        #expect(resAStar.expansions <= 64)

        let boardCtx = Self.buildContext(spec: UnifiedSolverToken.boardSpec, goalTokens: UnifiedBoardEnv(chess: Chess()).goalTokens(solverToMove: true), seed: 17)
        let startChess = UnifiedBoardEnv(chess: Chess())
        let firstAction = try #require(startChess.legalMask.action(atRank: 0))
        var repeatChild = startChess
        _ = try repeatChild.step(firstAction)
        let puctCfg = TranspositionSearchConfig(mode: nil, maxSimsCap: 32, topActs: 24, waveSize: 8)
        let resPuct = try SolverTranspositionSearch.search(
            state: startChess, context: boardCtx, config: puctCfg, visitedRootHashes: [repeatChild.stateCycleHash])
        #expect(resPuct.mode == .puct)
        #expect(startChess.legalMask.contains(resPuct.chosenAction))
        #expect(resPuct.cyclePrunedCount >= 1)
        #expect(resPuct.expansions <= 32)
        #expect(resPuct.visitedStateCount >= startChess.legalMask.count)
    }

    @Test("1-ply immediate terminal check finds checkmate in Chess and forced win in Draughts100")
    func onePlyTerminalCheckOnChessAndDraughts100() throws {
        let boardCtx = Self.buildContext(
            spec: UnifiedSolverToken.boardSpec, goalTokens: UnifiedBoardEnv(chess: Chess()).goalTokens(solverToMove: true), seed: 23)
        let chessMate = try Chess(fen: "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1")
        let chessEnv = UnifiedBoardEnv(chess: chessMate)
        let chessRes = try SolverTranspositionSearch.search(state: chessEnv, context: boardCtx)
        #expect(chessRes.mode == .puct && chessRes.foundOnePlyTerminalWin && chessRes.solvedInSearch && chessRes.expansions == 1)
        var afterChess = chessEnv
        let chessStep = try afterChess.step(chessRes.chosenAction)
        #expect(chessStep.outcome == .sideToMoveLost && chessStep.sideToMoveChanged)

        let draughtsTrap = Draughts100(ownMen: 1 << 21, ownKings: 1 << 13, opponentMen: 1 << 9, opponentKings: 0)
        #expect(draughtsTrap.legalMask.count > 1)
        let draughtsEnv = UnifiedBoardEnv(draughts100: draughtsTrap)
        let draughtsRes = try SolverTranspositionSearch.search(state: draughtsEnv, context: boardCtx)
        #expect(draughtsRes.mode == .puct && draughtsRes.foundOnePlyTerminalWin && draughtsRes.solvedInSearch)
        var afterDraughts = draughtsEnv
        let draughtsStep = try afterDraughts.step(draughtsRes.chosenAction)
        #expect(draughtsStep.outcome == .sideToMoveLost && draughtsStep.sideToMoveChanged)
    }

    @Test("Separate open-loop latentTreeDriftRatio evaluates predictor rollout divergence over batches and trajectories")
    func openLoopLatentDriftRatio() throws {
        var cfg = SolverModelConfig(spec: RubikCube.spec)
        cfg.latentDimensions = 32; cfg.operatorDimensions = 16; cfg.attentionHeads = 4
        let model = SolverDualLatentModel(config: cfg, condLayers: 1, goalLayers: 1, seed: 31)
        var rng = EnvRNG(seed: 77)
        let trajs = (0 ..< 6).map { _ in TrajectoryGenerator.cubeSolution(depth: 4, using: &rng) }
        let pool = try #require(TrajectoryPool(trajs))
        let batch = try #require(pool.sample(batchSize: 8, horizon: 4, terminalFraction: 0.25, using: &rng))

        let batchDrift = SolverTranspositionSearch.computeLatentTreeDriftRatio(model: model, batch: batch, maxHorizon: 6)
        let batchDriftRepeat = SolverTranspositionSearch.computeLatentTreeDriftRatio(model: model, batch: batch, maxHorizon: 6)
        let trajDrift = SolverTranspositionSearch.computeLatentTreeDriftRatio(model: model, trajectories: trajs, maxHorizon: 6)
        #expect(batchDrift.isFinite && batchDrift > 0 && abs(batchDrift - batchDriftRepeat) < 1e-6)
        #expect(trajDrift.isFinite && trajDrift > 0)
        #expect(SolverTranspositionSearch.computeLatentTreeDriftRatio(model: model, trajectories: [], maxHorizon: 6) == 0.0)
    }

    @Test("Per-size Rubik evaluation covers rubik_2x2..rubik_5x5 and keeps neural-only vs complete rates distinct")
    func perSizeRubikMetricsAndSeparation() throws {
        let baseGoal = try UnifiedRubikEnv(size: 3).goalTokens(solverToMove: true)
        let ctx = Self.buildContext(spec: UnifiedSolverToken.baseSpec, goalTokens: baseGoal, seed: 41)
        var episodesBySize: [Int: [RubikSizeEvalEpisode]] = [:]
        for size in [2, 3, 4, 5] {
            var env1 = try UnifiedRubikEnv(size: size)
            _ = env1.scramble(depth: 1, seed: UInt64(size * 100 + 1))
            var env2 = try UnifiedRubikEnv(size: size)
            _ = env2.scramble(depth: 3, seed: UInt64(size * 100 + 2))
            episodesBySize[size] = [
                RubikSizeEvalEpisode(environment: env1, oracleDistance: 1, maxSteps: 10),
                RubikSizeEvalEpisode(environment: env2, oracleDistance: 3, maxSteps: 10),
            ]
        }

        var cfg = TranspositionSearchConfig(mode: .weightedAStar, maxSimsCap: 32, topActs: 24, waveSize: 8)
        cfg.maxEvalNodes = 8
        let neuralOnlyBuckets = try SolverTranspositionSearch.evaluateRubikBySize(
            context: ctx, episodesBySize: episodesBySize, config: cfg)
        let verifiedBuckets = try SolverTranspositionSearch.evaluateRubikBySize(
            context: ctx, episodesBySize: episodesBySize, config: cfg, completeVerifier: { _ in true })

        for size in [2, 3, 4, 5] {
            let bucket = try #require(TSV3DomainBucket.rubikBucket(for: size))
            let bNeural = try #require(neuralOnlyBuckets[bucket])
            let bVerified = try #require(verifiedBuckets[bucket])
            #expect(bNeural.episodes == 2 && bNeural.neuralOnlySolveRate == bNeural.solveRate && bNeural.rubikCompleteSolveRate == nil)
            #expect(bVerified.neuralOnlySolveRate == bVerified.solveRate && bVerified.rubikCompleteSolveRate == 1.0)
            #expect(bVerified.solveRate >= 0.5)
        }
    }
}

extension TSV3TranspositionSearchTests {
    static func buildContext(spec: EnvSpec, goalTokens: [UInt8], seed: UInt64) -> TranspositionSearchContext {
        var cfg = SolverModelConfig(spec: spec)
        cfg.latentDimensions = 32; cfg.operatorDimensions = 16; cfg.attentionHeads = 4
        let p1 = SolverDualLatentModel(config: cfg, condLayers: 1, goalLayers: 1, seed: seed)
        let bankS = OnlineSphericalEMeansBank(config: SphericalEMeansConfig(clusters: 8, dimensions: 32, totalSteps: 20))
        let bankO = OnlineSphericalEMeansBank(config: SphericalEMeansConfig(clusters: 8, dimensions: 16, totalSteps: 20))
        bankS.update(MLXRandom.normal([16, 32], dtype: .float32, key: MLXRandom.key(seed + 1)))
        bankO.update(MLXRandom.normal([16, 16], dtype: .float32, key: MLXRandom.key(seed + 2)))
        eval(bankS.sums, bankS.weights, bankO.sums, bankO.weights)
        let model = SolverSystemTwoModel(phase1: p1, routerConfig: SystemTwoRouterConfig(ksClusters: 8, tacticalCount: 2, structuralCount: 2))
        return TranspositionSearchContext(model: model, bankS: bankS, bankO: bankO, goalTokens: goalTokens)
    }
}
