import BasaltEnvs
import BasaltSolver
import BasaltSolverMLX
import Foundation
import Testing

@Suite("TS-14 & TS-v3 Scale Presets, Corpus Quotas, Held-Out Manifest, Depth Schedule & Soft Labels")
struct TSV3ScaleAndTS14Tests {
    @Test("TSV3ScalePreset 384 and 512 round-trip config.json with SolverCheckpointConfig and SolverModelConfig", arguments: TSV3ScalePreset.allCases)
    func v3ScalePresetConfigRoundTrip(preset: TSV3ScalePreset) throws {
        let expectedLatent = preset == .v3Dim384 ? 384 : 512
        let expectedOp = preset == .v3Dim384 ? 96 : 128
        #expect(preset.latentDim == expectedLatent)
        #expect(preset.operatorDim == expectedOp)
        #expect(preset.condLayers == 6 && preset.goalLayers == 3)
        #expect(preset.tacticalExperts == 6 && preset.structuralExperts == 4 && preset.totalExperts == 10)
        #expect(preset.eMeansClusters == TSV3EMeansClusterSpec(stateClusters: 96, operatorClusters: 48))
        #expect(preset.routerLoadBias == [Float](repeating: 0, count: 10))

        let modelCfg = preset.solverModelConfig()
        try modelCfg.validate()
        #expect(modelCfg.latentDimensions == expectedLatent && modelCfg.operatorDimensions == expectedOp)

        var unified = preset.unifiedConfig(step: 1200, stageIndex: 3, stageName: "stage-3")
        unified.routerLoadBias = [0.1, -0.1, 0.05, -0.05, 0.02, -0.02, 0.01, -0.01, 0.0, 0.0]
        try unified.validate()

        let jsonData = try unified.encodeConfigJSON(prettyPrinted: true)
        let decodedUnified = try UnifiedSolverConfig.decodeConfigJSON(jsonData)
        #expect(decodedUnified == unified)

        let loaderCfg = try JSONDecoder().decode(SolverCheckpointConfig.self, from: jsonData)
        #expect(loaderCfg.latentDimensions == expectedLatent && loaderCfg.operatorDimensions == expectedOp)
        #expect(loaderCfg.attentionHeads == 8 && loaderCfg.condLayers == 6 && loaderCfg.goalLayers == 3)
        #expect(loaderCfg.rolloutHorizon == 8 && loaderCfg.ksClusters == 96 && loaderCfg.koClusters == 48)
        #expect(loaderCfg.tacticalCount == 6 && loaderCfg.structuralCount == 4 && loaderCfg.topK == 2)
        #expect(loaderCfg.routerLoadBias == unified.routerLoadBias)
        #expect(loaderCfg.step == 1200 && loaderCfg.stageIndex == 3 && loaderCfg.stageName == "stage-3")

        let roundTrippedFromLoader = try UnifiedSolverConfig.decodeConfigJSON(try JSONEncoder().encode(loaderCfg))
        try roundTrippedFromLoader.validate()
        #expect(roundTrippedFromLoader.latentDimensions == expectedLatent)

        let routerCfg = SystemTwoRouterConfig(
            ksClusters: loaderCfg.ksClusters, tacticalCount: loaderCfg.tacticalCount,
            structuralCount: loaderCfg.structuralCount, topK: loaderCfg.topK,
            biasInsideSoftmax: loaderCfg.biasInsideSoftmax ?? false
        )
        let depthCfg = DepthRegulatorConfig(
            sigmaD: loaderCfg.depthRegulatorSigmaD ?? 0.68, dCap: loaderCfg.depthRegulatorDCap ?? 32.0
        )
        #expect(routerCfg.tacticalCount + routerCfg.structuralCount == 10 && depthCfg.dCap == 32.0)

        unified.routerLoadBias = [0.0, 0.0]
        #expect(throws: SolverConfigError.self) { try unified.validate() }
    }

    @Test("TS14DomainBucket and TS14CorpusQuotaConfig enforce 7 buckets and stratified minimums")
    func domainBucketsAndCorpusQuotas() throws {
        #expect(TS14DomainBucket.allCases.count == 7)
        for size in 2 ... 5 {
            let env = try UnifiedRubikEnv(size: size)
            #expect(TS14DomainBucket.from(observation: env.observation)?.rubikSize == size)
        }
        #expect(TS14DomainBucket.from(observation: UnifiedBoardEnv(draughts100: Draughts100()).observation) == .draughts100)
        #expect(TS14DomainBucket.from(observation: UnifiedBoardEnv(chess: Chess()).observation) == .chess)
        #expect(TS14DomainBucket.from(observation: UnifiedBoardEnv(chess: try Chess(fischerRandomIndex: 0)).observation) == .chess960)

        let minQuota = TS14CorpusQuotaConfig(phaseOneTrajectories: 50_000, phaseTwoTransitions: 250_000)
        let allocs = try minQuota.stratifiedAllocations()
        #expect(allocs.count == 7)
        let p1Vals = allocs.map(\.phaseOneTrajectories)
        let p2Vals = allocs.map(\.phaseTwoTransitions)
        #expect(p1Vals.reduce(0, +) == 50_000 && (p1Vals.max() ?? 0) - (p1Vals.min() ?? 0) <= 1)
        #expect(p2Vals.reduce(0, +) == 250_000 && (p2Vals.max() ?? 0) - (p2Vals.min() ?? 0) <= 1)

        let p1Map = Dictionary(uniqueKeysWithValues: allocs.map { ($0.bucket, $0.phaseOneTrajectories) })
        let p2Map = Dictionary(uniqueKeysWithValues: allocs.map { ($0.bucket, $0.phaseTwoTransitions) })
        try minQuota.validateCounts(phaseOne: p1Map, phaseTwo: p2Map)

        #expect(throws: TS14ValidationError.self) {
            try TS14CorpusQuotaConfig(phaseOneTrajectories: 49_999, phaseTwoTransitions: 250_000).validate()
        }
        #expect(throws: TS14ValidationError.self) {
            try TS14CorpusQuotaConfig(phaseOneTrajectories: 50_000, phaseTwoTransitions: 249_999).validate()
        }
    }

    @Test("TS14BenchmarkManifest builds deterministic 280-episode suite and rejects missing or short buckets")
    func benchmarkManifestValidation() throws {
        let m1 = TS14BenchmarkManifest.deterministicDefault()
        let m2 = TS14BenchmarkManifest.deterministicDefault()
        #expect(m1 == m2)
        #expect(m1.episodes.count == 280)
        #expect(Set(m1.episodes.map(\.stateHash)).count == 280)
        try m1.validate()

        let counts = m1.bucketCounts()
        for bucket in TS14DomainBucket.allCases { #expect(counts[bucket] == 40) }

        let test960 = Set(DatasetSplit.fischerRandomIndices(for: .test, seed: m1.seed))
        let c960Episodes = m1.episodes.filter { $0.bucket == .chess960 }
        #expect(c960Episodes.allSatisfy { ep in ep.fischerRandomIndex.map { test960.contains($0) } ?? false })
        #expect(m1.isDisjoint(fromTrainingHashes: [1, 2, 3]))
        #expect(!m1.isDisjoint(fromTrainingHashes: [try #require(m1.episodes.first?.stateHash)]))

        let missingBucketManifest = TS14BenchmarkManifest(episodes: m1.episodes.filter { $0.bucket != .chess960 })
        #expect(throws: TS14ValidationError.missingBucket(.chess960)) { try missingBucketManifest.validate() }

        var shortEpisodes = m1.episodes
        let removeIdx = try #require(shortEpisodes.lastIndex { $0.bucket == .draughts100 })
        shortEpisodes.remove(at: removeIdx)
        #expect(throws: TS14ValidationError.insufficientBucketEpisodes(bucket: .draughts100, actual: 39, required: 40)) {
            try TS14BenchmarkManifest(episodes: shortEpisodes).validate()
        }

        var dupEpisodes = m1.episodes
        dupEpisodes[1] = dupEpisodes[0]
        #expect(throws: TS14ValidationError.duplicateEpisodeID(dupEpisodes[0].id)) {
            try TS14BenchmarkManifest(episodes: dupEpisodes).validate()
        }
    }

    @Test("TS14ProgressiveDepthSchedule advances through 1..3, 1..6, 1..10, 1..16, 1..20+")
    func progressiveDepthSchedule() {
        let schedule = TS14ProgressiveDepthSchedule(finalMaxDepth: 22)
        #expect(schedule.depthRange(forStage: 0) == 1 ... 3)
        #expect(schedule.depthRange(forStage: 1) == 1 ... 6)
        #expect(schedule.depthRange(forStage: 2) == 1 ... 10)
        #expect(schedule.depthRange(forStage: 3) == 1 ... 16)
        #expect(schedule.depthRange(forStage: 4) == 1 ... 22)
        #expect(TS14ProgressiveDepthSchedule(finalMaxDepth: 12).depthRange(forStage: 4) == 1 ... 20)

        let sampled = [0, 150, 350, 550, 850, 1000].map { schedule.depthRange(step: $0, totalSteps: 1000) }
        #expect(sampled == [1 ... 3, 1 ... 6, 1 ... 10, 1 ... 16, 1 ... 22, 1 ... 22])
        #expect(schedule.depthRange(step: 50, totalSteps: 1000, isWarmStart: true) == 1 ... 16)
        #expect(schedule.depthRange(step: 300, totalSteps: 1000, isWarmStart: true) == 1 ... 22)
    }

    @Test("TS14SoftLabelNormalizer extracts commuting moves and normalizes distributions to sum 1")
    func commutingMoveSoftLabelNormalization() {
        #expect(TS14SoftLabelNormalizer.commutingFirstMoves(from: [0, 18, 3, 12, 9]) == [0, 18, 3])
        #expect(TS14SoftLabelNormalizer.commutingFirstMoves(from: [0, 1, 3, 6]) == [0, 3])
        #expect(TS14SoftLabelNormalizer.commutingFirstMoves(from: []).isEmpty)

        let smoothed = TS14SoftLabelNormalizer.normalizeCommutingMoves([0, 3], legalActions: [0, 3, 6, 9], backgroundSmoothing: 0.05)
        let smoothedMap = Dictionary(uniqueKeysWithValues: smoothed.map { ($0.action, $0.weight) })
        #expect(abs(smoothed.map(\.weight).reduce(0, +) - 1.0) < 1e-12)
        #expect(smoothed.allSatisfy { $0.weight.isFinite && $0.weight >= 0 })
        #expect(abs((smoothedMap[0] ?? 0) - 0.475) < 1e-12 && abs((smoothedMap[6] ?? 0) - 0.025) < 1e-12)

        let corrupted = [
            TS14WeightedActionTarget(action: -1, weight: 5.0),
            TS14WeightedActionTarget(action: 2, weight: .nan),
            TS14WeightedActionTarget(action: 4, weight: -3.0),
            TS14WeightedActionTarget(action: 6, weight: .infinity),
        ]
        let sanitized = TS14SoftLabelNormalizer.normalize(targets: corrupted, legalActions: [2, 4, 6])
        #expect(sanitized.count == 3)
        #expect(sanitized.allSatisfy { $0.weight.isFinite && $0.weight >= 0 })
        #expect(abs(sanitized.map(\.weight).reduce(0, +) - 1.0) < 1e-12)

        let dense = TS14SoftLabelNormalizer.denseDistribution(targets: sanitized, actionCount: 10)
        #expect(dense.count == 10 && dense.allSatisfy { $0.isFinite && $0 >= 0 })
        #expect(abs(dense.reduce(0, +) - 1.0) < 1e-12)
    }
}

@Suite("TS-15 Continuous AdamW Cosine LR, GPU AMP Policy, Mastery Replay & DAgger Allocation")
struct TS15MasteryReplayTests {
    @Test("TS15AdamWCosineSchedule increases monotonically in warmup and decays smoothly via cosine")
    func continuousWarmupCosineLRSchedule() {
        let schedule = TS15AdamWCosineSchedule(peakLearningRate: 3e-4, totalSteps: 1000, warmupSteps: 100, isWarmStart: false)
        #expect(abs(schedule.lr(step: 0) - 3e-4 * 0.25) < 1e-12)
        #expect(abs(schedule.lr(step: 100) - 3e-4) < 1e-12)
        #expect(abs(schedule.lr(step: 1000) - 3e-4 * 0.05) < 1e-12)

        for step in 0 ..< 100 {
            #expect(schedule.lr(step: step + 1) > schedule.lr(step: step))
        }
        for step in 100 ..< 1000 {
            #expect(schedule.lr(step: step + 1) <= schedule.lr(step: step))
        }
        #expect(schedule.lr(step: 501) <= schedule.lr(step: 499))
        #expect(schedule.backboneLR(step: 100) < schedule.lr(step: 100) && schedule.lr(step: 100) < schedule.headLR(step: 100))

        let warmCore = TS15MasteryReplayCore(
            lrSchedule: TS15AdamWCosineSchedule(peakLearningRate: 3e-4, totalSteps: 1000, isWarmStart: true)
        )
        #expect(warmCore.lr(step: warmCore.lrSchedule.warmupSteps) <= 1.2e-4 + 1e-12)
        #expect(warmCore.lr(step: -10).isFinite && warmCore.lr(step: 5000).isFinite)
    }

    @Test("GPU AMP policy selects bf16 on H100/A100/L4/G4 and fp16GradScaler on T4")
    func gpuAmpPolicySelection() {
        let cases: [(String, TS15GPUTier, TS15AMPDType, Bool)] = [
            ("NVIDIA H100 80GB HBM3", .h100, .bf16, false),
            ("NVIDIA A100-SXM4-40GB", .a100, .bf16, false),
            ("NVIDIA L4", .l4, .bf16, false),
            ("NVIDIA G4", .g4, .bf16, false),
            ("Tesla T4", .t4, .fp16GradScaler, true),
            ("CPU", .cpu, .fp32, false),
        ]
        for (name, tier, dtype, scaler) in cases {
            let policy = TS15MasteryReplayCore.ampPolicy(deviceName: name)
            #expect(policy.tier == tier && policy.dtype == dtype && policy.usesGradScaler == scaler)
            #expect(TS15MasteryReplayCore.ampPolicy(for: tier) == policy)
        }
    }

    @Test("Mastery weights enforce deficit and inverse-headroom bounds, normalization, and regression boost")
    func masteryWeightedSamplingPriorities() {
        #expect(abs(TS15MasteryReplayCore.deficitWeight(solveRate: 0.0) - 1.0) < 1e-12)
        #expect(abs(TS15MasteryReplayCore.deficitWeight(solveRate: 0.99) - 0.05) < 1e-12)
        #expect(abs(TS15MasteryReplayCore.deficitWeight(solveRate: .nan) - 1.0) < 1e-12)
        #expect(abs(TS15MasteryReplayCore.inverseHeadroomWeight(solveRate: 0.0) - 1.0) < 1e-12)
        #expect(abs(TS15MasteryReplayCore.inverseHeadroomWeight(solveRate: 0.5) - 2.0) < 1e-12)
        #expect(abs(TS15MasteryReplayCore.inverseHeadroomWeight(solveRate: 0.99) - 20.0) < 1e-12)

        let rates: [TS14DomainBucket: Double] = [
            .rubik2x2: 0.98, .rubik3x3: 0.96, .rubik4x4: 0.96, .rubik5x5: 0.96,
            .draughts100: 0.95, .chess: 0.95, .chess960: 0.90,
        ]
        let deficit = TS15MasteryReplayCore.masteryWeights(solveRates: rates, mode: .deficit, solvedCap: 0.06)
        #expect(abs(deficit.values.reduce(0, +) - 1.0) < 1e-12)
        #expect(deficit.values.allSatisfy { $0.isFinite && $0 > 0 })
        #expect((deficit[.rubik2x2] ?? 1) <= 0.06 + 1e-12)
        #expect((deficit[.chess960] ?? 0) > (deficit[.rubik2x2] ?? 1))

        let baseline: [TS14DomainBucket: Double] = [.rubik2x2: 0.98, .chess: 0.90, .chess960: 0.80]
        let current: [TS14DomainBucket: Double] = [.rubik2x2: 0.98, .chess: 0.80, .chess960: 0.80]
        let boosted = TS15MasteryReplayCore.masteryWeights(solveRates: current, mode: .deficit, baselineSolveRates: baseline)
        #expect((boosted[.chess] ?? 0) > (boosted[.chess960] ?? 1))

        let headroom = TS15MasteryReplayCore.masteryWeights(solveRates: current, mode: .inverseHeadroom)
        #expect(abs(headroom.values.reduce(0, +) - 1.0) < 1e-12)
        #expect((headroom[.rubik2x2] ?? 0) > (headroom[.chess] ?? 1))
    }

    @Test("DAgger replay allocation caps domain share, gates batch split on buffer readiness, and sums quotas")
    func daggerReplayBudgetAllocation() {
        let heavyChess: [TS14DomainBucket: Double] = [.chess: 0.90, .rubik2x2: 0.02]
        let capacities = TS15MasteryReplayCore.allocateBufferCapacities(
            totalCapacity: 80_000, priorityWeights: heavyChess, maxDomainShare: 0.20
        )
        #expect(capacities.values.reduce(0, +) == 80_000)
        #expect(capacities.values.allSatisfy { $0 >= 1 })
        #expect((capacities[.chess] ?? 80_000) <= 16_000)

        let unready = TS15MasteryReplayCore.allocateBatchSplit(batchSize: 256, bufferCount: 255)
        #expect(unready == TS15BatchReplaySplit(corpusSamples: 256, daggerSamples: 0))

        let partial = TS15MasteryReplayCore.allocateBatchSplit(batchSize: 256, bufferCount: 300)
        #expect(partial == TS15BatchReplaySplit(corpusSamples: 192, daggerSamples: 64))

        let rates: [TS14DomainBucket: Double] = [
            .rubik2x2: 0.97, .rubik3x3: 0.60, .rubik4x4: 0.40, .rubik5x5: 0.20,
            .draughts100: 0.70, .chess: 0.30, .chess960: 0.50,
        ]
        let quotas = TS15MasteryReplayCore.allocateFailureReplayQuotas(totalSamples: 1000, solveRates: rates)
        #expect(quotas.values.reduce(0, +) == 1000)
        #expect((quotas[.rubik5x5] ?? 0) > (quotas[.rubik3x3] ?? 0))
        #expect((quotas[.rubik2x2] ?? 1000) <= 60)
    }
}
