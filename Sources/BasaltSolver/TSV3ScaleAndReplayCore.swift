import BasaltEnvs
import Foundation

public struct TSV3EMeansClusterSpec: Sendable, Equatable, Codable {
    public let stateClusters: Int
    public let operatorClusters: Int
    public init(stateClusters: Int, operatorClusters: Int) {
        self.stateClusters = stateClusters; self.operatorClusters = operatorClusters
    }
}

public enum TSV3ScalePreset: String, Sendable, Equatable, Hashable, Codable, CaseIterable {
    case v3Dim384 = "v3_384"
    case v3Dim512 = "v3_512"

    public var latentDim: Int { self == .v3Dim384 ? 384 : 512 }
    public var operatorDim: Int { self == .v3Dim384 ? 96 : 128 }
    public var attentionHeads: Int { 8 }
    public var condLayers: Int { 6 }
    public var goalLayers: Int { 3 }
    public var rolloutHorizon: Int { 8 }
    public var tacticalExperts: Int { 6 }
    public var structuralExperts: Int { 4 }
    public var totalExperts: Int { tacticalExperts + structuralExperts }
    public var topK: Int { 2 }
    public var ksClusters: Int { 96 }
    public var koClusters: Int { 48 }
    public var reflectionCount: Int { 3 }
    public var eMeansClusters: TSV3EMeansClusterSpec { TSV3EMeansClusterSpec(stateClusters: ksClusters, operatorClusters: koClusters) }
    public var routerLoadBias: [Float] { [Float](repeating: 0, count: totalExperts) }

    public func solverModelConfig(isTwoPlayer: Bool = false) -> SolverModelConfig {
        var config = SolverModelConfig(spec: isTwoPlayer ? UnifiedSolverToken.boardSpec : UnifiedSolverToken.baseSpec)
        config.latentDimensions = latentDim
        config.operatorDimensions = operatorDim
        config.attentionHeads = attentionHeads
        config.rolloutHorizon = rolloutHorizon
        return config
    }

    public func unifiedConfig(step: Int? = nil, stageIndex: Int? = nil, stageName: String? = nil) -> UnifiedSolverConfig {
        UnifiedSolverConfig(preset: self, step: step, stageIndex: stageIndex, stageName: stageName)
    }
}

public struct UnifiedSolverConfig: Sendable, Equatable, Codable {
    public var vocabSize: Int, goalVocabSize: Int, observationLength: Int, goalLength: Int, actionCount: Int
    public var latentDimensions: Int, operatorDimensions: Int, attentionHeads: Int, condLayers: Int, goalLayers: Int
    public var rolloutHorizon: Int?, ksClusters: Int, koClusters: Int
    public var tacticalCount: Int, structuralCount: Int, topK: Int, reflectionCount: Int?
    public var biasInsideSoftmax: Bool?, depthRegulatorSigmaD: Float?, depthRegulatorDCap: Float?, routerLoadBias: [Float]?
    public var step: Int?, stageIndex: Int?, stageName: String?
    public var modelType: String?, architecture: String?, schemaVersion: Int?

    public var totalExperts: Int { tacticalCount + structuralCount }
    public var resolvedRouterLoadBias: [Float] { routerLoadBias ?? [Float](repeating: 0, count: max(0, totalExperts)) }

    enum CodingKeys: String, CodingKey {
        case vocabSize = "vocab_size", goalVocabSize = "goal_vocab_size"
        case observationLength = "observation_length", goalLength = "goal_length", actionCount = "action_count"
        case latentDimensions = "latent_dimensions", operatorDimensions = "operator_dimensions"
        case attentionHeads = "attention_heads", condLayers = "cond_layers", goalLayers = "goal_layers"
        case rolloutHorizon = "rollout_horizon", ksClusters = "ks_clusters", koClusters = "ko_clusters"
        case tacticalCount = "tactical_count", structuralCount = "structural_count", topK = "top_k"
        case reflectionCount = "reflection_count", biasInsideSoftmax = "bias_inside_softmax"
        case depthRegulatorSigmaD = "depth_regulator_sigma_d", depthRegulatorDCap = "depth_regulator_d_cap"
        case routerLoadBias = "router_load_bias", step, stageIndex = "stage_index", stageName = "stage_name"
        case modelType = "model_type", architecture, schemaVersion = "schema_version"
    }

    public init(preset: TSV3ScalePreset, step: Int? = nil, stageIndex: Int? = nil, stageName: String? = nil) {
        vocabSize = UnifiedSolverToken.vocabSize; goalVocabSize = UnifiedSolverToken.goalVocabSize
        observationLength = UnifiedSolverToken.observationLength; goalLength = UnifiedSolverToken.goalLength
        actionCount = UnifiedSolverToken.actionCount
        latentDimensions = preset.latentDim; operatorDimensions = preset.operatorDim
        attentionHeads = preset.attentionHeads; condLayers = preset.condLayers; goalLayers = preset.goalLayers
        rolloutHorizon = preset.rolloutHorizon; ksClusters = preset.ksClusters; koClusters = preset.koClusters
        tacticalCount = preset.tacticalExperts; structuralCount = preset.structuralExperts
        topK = preset.topK; reflectionCount = preset.reflectionCount; biasInsideSoftmax = false
        depthRegulatorSigmaD = 0.68; depthRegulatorDCap = 32.0; routerLoadBias = preset.routerLoadBias
        self.step = step; self.stageIndex = stageIndex; self.stageName = stageName
        modelType = "basalt-ts-v3-solver"; architecture = "TS-LAJEPA-MoE-v3"; schemaVersion = 3
    }

    public func solverModelConfig(isTwoPlayer: Bool = false) -> SolverModelConfig {
        let spec = EnvSpec(
            actionCount: actionCount, observationLength: observationLength, vocabSize: vocabSize,
            goalLength: goalLength, goalVocabSize: goalVocabSize, isTwoPlayer: isTwoPlayer
        )
        var config = SolverModelConfig(spec: spec)
        config.latentDimensions = latentDimensions; config.operatorDimensions = operatorDimensions
        config.attentionHeads = attentionHeads; config.rolloutHorizon = rolloutHorizon ?? 8
        return config
    }

    public func validate() throws(SolverConfigError) {
        try solverModelConfig().validate()
        guard condLayers > 0, goalLayers > 0, ksClusters > 0, koClusters > 0 else {
            throw .invalid("layer and e-means cluster counts must be positive")
        }
        guard tacticalCount > 0, structuralCount > 0, topK > 0, topK <= totalExperts else {
            throw .invalid("expert counts and topK must be positive with topK <= totalExperts")
        }
        let bias = resolvedRouterLoadBias
        guard bias.count == totalExperts, bias.allSatisfy(\.isFinite) else {
            throw .invalid("routerLoadBias must have \(totalExperts) finite entries")
        }
    }

    public func encodeConfigJSON(prettyPrinted: Bool = false) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = prettyPrinted ? [.prettyPrinted, .sortedKeys] : [.sortedKeys]
        return try encoder.encode(self)
    }
    public static func decodeConfigJSON(_ data: Data) throws -> UnifiedSolverConfig { try JSONDecoder().decode(Self.self, from: data) }
}

public enum TS14ValidationError: Error, Sendable, Equatable {
    case invalidCorpusQuota(String)
    case missingBucket(TS14DomainBucket)
    case insufficientBucketEpisodes(bucket: TS14DomainBucket, actual: Int, required: Int)
    case duplicateEpisodeID(String)
}

public enum TS14DomainBucket: String, Sendable, Equatable, Hashable, Codable, CaseIterable {
    case rubik2x2 = "rubik_2x2", rubik3x3 = "rubik_3x3", rubik4x4 = "rubik_4x4", rubik5x5 = "rubik_5x5"
    case draughts100 = "draughts100", chess = "chess", chess960 = "chess960"

    public var bucketIndex: Int { Self.allCases.firstIndex(of: self) ?? 0 }
    public var isTwoPlayer: Bool { self == .draughts100 || self == .chess || self == .chess960 }
    public var rubikSize: Int? { bucketIndex < 4 ? (bucketIndex + 2) : nil }
    public var envToken: UInt8 { rubikSize != nil ? UnifiedSolverToken.envRubik : (self == .draughts100 ? UnifiedSolverToken.envDraughts100 : UnifiedSolverToken.envChess) }

    public var variantToken: UInt8 {
        if let size = rubikSize { return UnifiedSolverToken.varRubikBase + UInt8(size - 2) }
        return self == .draughts100 ? UnifiedSolverToken.varDraughts100 : (self == .chess ? UnifiedSolverToken.varChessStandard : UnifiedSolverToken.varChess960)
    }

    public static func from(observation: [UInt8]) -> TS14DomainBucket? {
        guard observation.count >= 2 else { return nil }
        if observation[0] == UnifiedSolverToken.envRubik {
            let offset = Int(observation[1]) - Int(UnifiedSolverToken.varRubikBase)
            return (0 ..< 4).contains(offset) ? allCases[offset] : nil
        }
        if observation[0] == UnifiedSolverToken.envDraughts100 { return .draughts100 }
        if observation[0] == UnifiedSolverToken.envChess {
            return observation[1] == UnifiedSolverToken.varChess960 ? .chess960 : .chess
        }
        return nil
    }
}

public struct TS14BucketQuota: Sendable, Equatable, Codable {
    public let bucket: TS14DomainBucket, phaseOneTrajectories: Int, phaseTwoTransitions: Int
    public init(bucket: TS14DomainBucket, phaseOneTrajectories: Int, phaseTwoTransitions: Int) {
        self.bucket = bucket; self.phaseOneTrajectories = phaseOneTrajectories; self.phaseTwoTransitions = phaseTwoTransitions
    }
}

public struct TS14CorpusQuotaConfig: Sendable, Equatable, Codable {
    public static let minimumPhaseOneTrajectories = 50_000
    public static let minimumPhaseTwoTransitions = 250_000
    public let phaseOneTrajectories: Int, phaseTwoTransitions: Int

    public init(phaseOneTrajectories: Int = 56_000, phaseTwoTransitions: Int = 280_000) {
        self.phaseOneTrajectories = phaseOneTrajectories; self.phaseTwoTransitions = phaseTwoTransitions
    }

    public func validate() throws(TS14ValidationError) {
        guard phaseOneTrajectories >= Self.minimumPhaseOneTrajectories else { throw .invalidCorpusQuota("phaseOneTrajectories < \(Self.minimumPhaseOneTrajectories)") }
        guard phaseTwoTransitions >= Self.minimumPhaseTwoTransitions else { throw .invalidCorpusQuota("phaseTwoTransitions < \(Self.minimumPhaseTwoTransitions)") }
    }

    public func stratifiedAllocations() throws(TS14ValidationError) -> [TS14BucketQuota] {
        try validate()
        let buckets = TS14DomainBucket.allCases, uniform = [Double](repeating: 1.0, count: buckets.count)
        let p1 = TS15MasteryReplayCore.distributeBudget(total: phaseOneTrajectories, weights: uniform)
        let p2 = TS15MasteryReplayCore.distributeBudget(total: phaseTwoTransitions, weights: uniform)
        return buckets.enumerated().map { TS14BucketQuota(bucket: $0.element, phaseOneTrajectories: p1[$0.offset], phaseTwoTransitions: p2[$0.offset]) }
    }

    public func validateCounts(phaseOne: [TS14DomainBucket: Int], phaseTwo: [TS14DomainBucket: Int], maxImbalance: Int = 1) throws(TS14ValidationError) {
        try validate()
        try Self.checkStratified(counts: phaseOne, minimumTotal: phaseOneTrajectories, maxImbalance: maxImbalance)
        try Self.checkStratified(counts: phaseTwo, minimumTotal: phaseTwoTransitions, maxImbalance: maxImbalance)
    }

    private static func checkStratified(counts: [TS14DomainBucket: Int], minimumTotal: Int, maxImbalance: Int) throws(TS14ValidationError) {
        var values: [Int] = []
        for bucket in TS14DomainBucket.allCases {
            guard let count = counts[bucket], count > 0 else { throw .missingBucket(bucket) }
            values.append(count)
        }
        guard values.reduce(0, +) >= minimumTotal else { throw .invalidCorpusQuota("stratified total < \(minimumTotal)") }
        let spread = (values.max() ?? 0) - (values.min() ?? 0)
        guard spread <= max(0, maxImbalance) else { throw .invalidCorpusQuota("bucket spread \(spread) > \(maxImbalance)") }
    }
}

public struct TS14BenchmarkEpisode: Sendable, Equatable, Codable {
    public let id: String, bucket: TS14DomainBucket, difficultyLevel: Int, seed: UInt64, stateHash: UInt64
    public var fischerRandomIndex: Int?
    public init(id: String, bucket: TS14DomainBucket, difficultyLevel: Int, seed: UInt64, stateHash: UInt64) {
        self.id = id; self.bucket = bucket; self.difficultyLevel = difficultyLevel; self.seed = seed; self.stateHash = stateHash
    }
}

public struct TS14BenchmarkManifest: Sendable, Equatable, Codable {
    public static let requiredEpisodesPerBucket = 40, requiredTotalEpisodes = 280
    public static let defaultSeed: UInt64 = 20_261_203
    public let seed: UInt64
    public let episodes: [TS14BenchmarkEpisode]

    public init(seed: UInt64 = defaultSeed, episodes: [TS14BenchmarkEpisode]) { self.seed = seed; self.episodes = episodes }

    public static func deterministicDefault(seed: UInt64 = defaultSeed, episodesPerBucket: Int = requiredEpisodesPerBucket) -> TS14BenchmarkManifest {
        let count = max(1, episodesPerBucket)
        let testC960 = DatasetSplit.fischerRandomIndices(for: .test, seed: seed)
        var built: [TS14BenchmarkEpisode] = []
        built.reserveCapacity(count * TS14DomainBucket.allCases.count)
        for bucket in TS14DomainBucket.allCases {
            for idx in 0 ..< count {
                let epSeed = mix64(seed ^ (UInt64(bucket.bucketIndex + 1) &* 0x9E37_79B9_7F4A_7C15) ^ UInt64(idx))
                let diff = bucket.rubikSize != nil ? ((idx % 8) + 1) : ((idx % 3) + 1)
                var episode = TS14BenchmarkEpisode(
                    id: "\(bucket.rawValue)_\(idx)", bucket: bucket, difficultyLevel: diff,
                    seed: epSeed, stateHash: mix64(epSeed ^ 0xBF58_476D_1CE4_E5B9)
                )
                if bucket == .chess960, !testC960.isEmpty { episode.fischerRandomIndex = testC960[idx % testC960.count] }
                built.append(episode)
            }
        }
        return TS14BenchmarkManifest(seed: seed, episodes: built)
    }

    public func bucketCounts() -> [TS14DomainBucket: Int] { episodes.reduce(into: [:]) { $0[$1.bucket, default: 0] += 1 } }

    public func validate() throws(TS14ValidationError) {
        let counts = bucketCounts()
        for bucket in TS14DomainBucket.allCases {
            guard let count = counts[bucket], count > 0 else { throw .missingBucket(bucket) }
            guard count >= Self.requiredEpisodesPerBucket else {
                throw .insufficientBucketEpisodes(bucket: bucket, actual: count, required: Self.requiredEpisodesPerBucket)
            }
        }
        var seenIDs: Set<String> = []
        for episode in episodes where !seenIDs.insert(episode.id).inserted { throw .duplicateEpisodeID(episode.id) }
    }

    public func isDisjoint(fromTrainingHashes trainingHashes: Set<UInt64>) -> Bool { episodes.allSatisfy { !trainingHashes.contains($0.stateHash) } }

    private static func mix64(_ value: UInt64) -> UInt64 {
        var mixed = value &+ 0x9E37_79B9_7F4A_7C15
        mixed = (mixed ^ (mixed >> 30)) &* 0xBF58_476D_1CE4_E5B9
        mixed = (mixed ^ (mixed >> 27)) &* 0x94D0_49BB_1331_11EB
        return mixed ^ (mixed >> 31)
    }
}

public struct TS14DepthStage: Sendable, Equatable, Codable {
    public let stage: Int, minDepth: Int, maxDepth: Int
    public var range: ClosedRange<Int> { minDepth ... maxDepth }
    public init(stage: Int, minDepth: Int, maxDepth: Int) { self.stage = stage; self.minDepth = minDepth; self.maxDepth = maxDepth }
}

public struct TS14ProgressiveDepthSchedule: Sendable, Equatable, Codable {
    public let finalMaxDepth: Int
    public let stages: [TS14DepthStage]

    public init(finalMaxDepth: Int = 22) {
        let cappedFinal = max(20, finalMaxDepth)
        self.finalMaxDepth = cappedFinal
        self.stages = [
            TS14DepthStage(stage: 0, minDepth: 1, maxDepth: 3), TS14DepthStage(stage: 1, minDepth: 1, maxDepth: 6),
            TS14DepthStage(stage: 2, minDepth: 1, maxDepth: 10), TS14DepthStage(stage: 3, minDepth: 1, maxDepth: 16),
            TS14DepthStage(stage: 4, minDepth: 1, maxDepth: cappedFinal),
        ]
    }

    public func depthRange(forStage stage: Int) -> ClosedRange<Int> { stages[max(0, min(stages.count - 1, stage))].range }
    public func depthRange(step: Int, totalSteps: Int, isWarmStart: Bool = false) -> ClosedRange<Int> {
        depthRange(forStage: stageIndex(step: step, totalSteps: totalSteps, isWarmStart: isWarmStart))
    }

    public func stageIndex(step: Int, totalSteps: Int, isWarmStart: Bool = false) -> Int {
        let progress = min(1.0, max(0.0, Double(max(0, step)) / Double(max(1, totalSteps))))
        if isWarmStart { return progress < 0.15 ? 3 : 4 }
        if progress < 0.10 { return 0 }
        if progress < 0.25 { return 1 }
        return progress < 0.45 ? 2 : (progress < 0.70 ? 3 : 4)
    }
}

public struct TS14WeightedActionTarget: Sendable, Equatable, Codable {
    public let action: Int, weight: Double
    public init(action: Int, weight: Double) { self.action = action; self.weight = weight }
}

public enum TS14SoftLabelNormalizer {
    public static func commutingFirstMoves(from solution: [Int]) -> [Int] {
        guard let first = solution.first, first >= 0 else { return [] }
        let firstAxis = (first % 18) / 6
        var moves: [Int] = [], seenSlices: Set<Int> = []
        for action in solution {
            guard action >= 0, (action % 18) / 6 == firstAxis else { break }
            if seenSlices.insert(action / 3).inserted { moves.append(action) }
        }
        return moves
    }

    public static func normalize(
        targets: [TS14WeightedActionTarget],
        legalActions: Set<Int>? = nil,
        backgroundSmoothing: Double = 0.0
    ) -> [TS14WeightedActionTarget] {
        let merged = mergeTargets(targets, legalActions: legalActions)
        guard !merged.isEmpty else { return uniformFallback(legalActions: legalActions) }
        let targetProbs = TS15MasteryReplayCore.normalizePositive(merged.map(\.weight))
        let eps = backgroundSmoothing.isFinite ? min(1.0, max(0.0, backgroundSmoothing)) : 0.0
        let seen = Set(merged.map(\.action))
        let extras = legalActions?.filter { $0 >= 0 && !seen.contains($0) }.sorted() ?? []
        if eps <= 0 || extras.isEmpty {
            return zip(merged, targetProbs).map { TS14WeightedActionTarget(action: $0.action, weight: $1) }
        }
        var combined = zip(merged, targetProbs).map { TS14WeightedActionTarget(action: $0.action, weight: $1 * (1.0 - eps)) }
        let bgWeight = eps / Double(extras.count)
        for action in extras { combined.append(TS14WeightedActionTarget(action: action, weight: bgWeight)) }
        let finalProbs = TS15MasteryReplayCore.normalizePositive(combined.map(\.weight))
        return zip(combined, finalProbs).map { TS14WeightedActionTarget(action: $0.action, weight: $1) }
    }

    public static func normalizeCommutingMoves(_ actions: [Int], legalActions: Set<Int>? = nil, backgroundSmoothing: Double = 0.0) -> [TS14WeightedActionTarget] {
        normalize(targets: actions.map { TS14WeightedActionTarget(action: $0, weight: 1.0) }, legalActions: legalActions, backgroundSmoothing: backgroundSmoothing)
    }

    public static func denseDistribution(targets: [TS14WeightedActionTarget], actionCount: Int) -> [Double] {
        let count = max(0, actionCount)
        guard count > 0 else { return [] }
        var dense = [Double](repeating: 0.0, count: count)
        for item in normalize(targets: targets.filter { $0.action >= 0 && $0.action < count }) { dense[item.action] = item.weight }
        return dense
    }

    private static func mergeTargets(_ targets: [TS14WeightedActionTarget], legalActions: Set<Int>?) -> [TS14WeightedActionTarget] {
        var order: [Int] = [], sums: [Int: Double] = [:]
        for item in targets where item.action >= 0 {
            if let legalActions, !legalActions.contains(item.action) { continue }
            let clean = (item.weight.isFinite && item.weight > 0) ? item.weight : 0.0
            if sums[item.action] == nil { order.append(item.action) }
            sums[item.action, default: 0.0] += clean
        }
        return order.map { TS14WeightedActionTarget(action: $0, weight: sums[$0] ?? 0.0) }
    }

    private static func uniformFallback(legalActions: Set<Int>?) -> [TS14WeightedActionTarget] {
        guard let valid = legalActions?.filter({ $0 >= 0 }).sorted(), !valid.isEmpty else { return [] }
        let p = 1.0 / Double(valid.count)
        return valid.map { TS14WeightedActionTarget(action: $0, weight: p) }
    }
}

public enum TS15GPUTier: String, Sendable, Equatable, Hashable, Codable, CaseIterable {
    case h100 = "H100", a100 = "A100", l4 = "L4", g4 = "G4", t4 = "T4", appleSilicon = "AppleSilicon", cpu = "CPU"

    public static func detect(deviceName: String) -> TS15GPUTier {
        let upper = deviceName.uppercased()
        if upper.contains("H100") { return .h100 }
        if upper.contains("A100") { return .a100 }
        if upper.contains("G4") { return .g4 }
        if upper.contains("T4") { return .t4 }
        if upper.contains("L4") { return .l4 }
        if upper.contains("APPLE") || upper.contains("M1") || upper.contains("M2")
            || upper.contains("M3") || upper.contains("M4") || upper.contains("M5") { return .appleSilicon }
        return .cpu
    }
}

public enum TS15AMPDType: String, Sendable, Equatable, Codable { case bf16, fp16GradScaler, fp32 }

public struct TS15AMPPolicy: Sendable, Equatable, Codable {
    public let tier: TS15GPUTier, dtype: TS15AMPDType, usesGradScaler: Bool, allowsTF32Matmul: Bool, recommendedBatchSize: Int
    public init(tier: TS15GPUTier, dtype: TS15AMPDType, usesGradScaler: Bool, allowsTF32Matmul: Bool, recommendedBatchSize: Int) {
        self.tier = tier; self.dtype = dtype; self.usesGradScaler = usesGradScaler
        self.allowsTF32Matmul = allowsTF32Matmul; self.recommendedBatchSize = recommendedBatchSize
    }
}

public struct TS15AdamWCosineSchedule: Sendable, Equatable, Codable {
    public let peakLearningRate: Double, totalSteps: Int, warmupSteps: Int, isWarmStart: Bool
    public var warmupStartFraction = 0.25, minLRFraction = 0.05, backboneMultiplier = 0.65
    public var headMultiplier = 1.35, weightDecay = 1e-4, warmStartPeakCap = 1.2e-4
    public var effectivePeakLR: Double { isWarmStart ? min(peakLearningRate, warmStartPeakCap) : peakLearningRate }

    public init(peakLearningRate: Double = 2.8e-4, totalSteps: Int = 30_000, warmupSteps: Int? = nil, isWarmStart: Bool = false) {
        let cleanPeak = (peakLearningRate.isFinite && peakLearningRate > 0) ? peakLearningRate : 2.8e-4
        let steps = max(1, totalSteps)
        let defaultWarmup = steps > 1 ? min(200, max(10, steps / 30)) : 0
        self.peakLearningRate = cleanPeak; self.totalSteps = steps
        self.warmupSteps = steps > 1 ? max(0, min(warmupSteps ?? defaultWarmup, steps - 1)) : 0
        self.isWarmStart = isWarmStart
    }

    public func multiplier(step: Int) -> Double {
        let s = max(0, min(step, totalSteps))
        if warmupSteps > 0, s < warmupSteps {
            return warmupStartFraction + (1.0 - warmupStartFraction) * (Double(s) / Double(warmupSteps))
        }
        let progress = min(1.0, Double(s - warmupSteps) / Double(max(1, totalSteps - warmupSteps)))
        return minLRFraction + (1.0 - minLRFraction) * 0.5 * (1.0 + cos(Double.pi * progress))
    }

    public func lr(step: Int) -> Double { effectivePeakLR * multiplier(step: step) }
    public func backboneLR(step: Int) -> Double { lr(step: step) * backboneMultiplier }
    public func headLR(step: Int) -> Double { lr(step: step) * headMultiplier }
}

public enum TS15MasteryWeightMode: String, Sendable, Equatable, Codable { case deficit, inverseHeadroom }

public struct TS15BatchReplaySplit: Sendable, Equatable, Codable {
    public let corpusSamples: Int, daggerSamples: Int
    public init(corpusSamples: Int, daggerSamples: Int) { self.corpusSamples = corpusSamples; self.daggerSamples = daggerSamples }
}

public struct TS15MasteryReplayCore: Sendable, Equatable, Codable {
    public let lrSchedule: TS15AdamWCosineSchedule
    public let ampPolicy: TS15AMPPolicy
    public let daggerCapacity: Int
    public let masteryFloor: Double

    public init(
        lrSchedule: TS15AdamWCosineSchedule = TS15AdamWCosineSchedule(),
        ampPolicy: TS15AMPPolicy = TS15MasteryReplayCore.ampPolicy(for: .h100),
        daggerCapacity: Int = 80_000,
        masteryFloor: Double = 0.05
    ) {
        self.lrSchedule = lrSchedule; self.ampPolicy = ampPolicy
        self.daggerCapacity = max(7, daggerCapacity)
        self.masteryFloor = masteryFloor.isFinite ? min(1.0, max(1e-6, masteryFloor)) : 0.05
    }

    public func lr(step: Int) -> Double { lrSchedule.lr(step: step) }
}

extension TS15MasteryReplayCore {
    public static func ampPolicy(for tier: TS15GPUTier) -> TS15AMPPolicy {
        switch tier {
        case .h100, .a100, .g4: TS15AMPPolicy(tier: tier, dtype: .bf16, usesGradScaler: false, allowsTF32Matmul: true, recommendedBatchSize: 256)
        case .l4: TS15AMPPolicy(tier: tier, dtype: .bf16, usesGradScaler: false, allowsTF32Matmul: true, recommendedBatchSize: 192)
        case .t4: TS15AMPPolicy(tier: tier, dtype: .fp16GradScaler, usesGradScaler: true, allowsTF32Matmul: false, recommendedBatchSize: 128)
        case .appleSilicon: TS15AMPPolicy(tier: tier, dtype: .bf16, usesGradScaler: false, allowsTF32Matmul: false, recommendedBatchSize: 128)
        case .cpu: TS15AMPPolicy(tier: tier, dtype: .fp32, usesGradScaler: false, allowsTF32Matmul: false, recommendedBatchSize: 64)
        }
    }

    public static func ampPolicy(deviceName: String) -> TS15AMPPolicy { ampPolicy(for: TS15GPUTier.detect(deviceName: deviceName)) }

    public static func deficitWeight(solveRate: Double, floor: Double = 0.05) -> Double {
        max(sanitizeUnit(floor, fallback: 0.05, lower: 1e-6), 1.0 - sanitizeUnit(solveRate, fallback: 0.0, lower: 0.0))
    }

    public static func inverseHeadroomWeight(solveRate: Double, floor: Double = 0.05) -> Double {
        1.0 / deficitWeight(solveRate: solveRate, floor: floor)
    }

    public static func masteryWeights(
        solveRates: [TS14DomainBucket: Double],
        mode: TS15MasteryWeightMode = .deficit,
        baselineSolveRates: [TS14DomainBucket: Double]? = nil,
        floor: Double = 0.05,
        solvedCap: Double? = nil
    ) -> [TS14DomainBucket: Double] {
        let buckets = TS14DomainBucket.allCases
        var raw = buckets.map { bucket -> Double in
            let r = sanitizeUnit(solveRates[bucket] ?? 0.0, fallback: 0.0, lower: 0.0)
            var w = mode == .deficit ? deficitWeight(solveRate: r, floor: floor) : inverseHeadroomWeight(solveRate: r, floor: floor)
            if let base = baselineSolveRates?[bucket] {
                let drop = max(0.0, sanitizeUnit(base, fallback: 0.0, lower: 0.0) - r)
                if drop > 0.02 { w *= 1.0 + 3.0 * drop }
            }
            return w
        }
        raw = normalizePositive(raw)
        if let solvedCap {
            let solvedFlags = buckets.map { sanitizeUnit(solveRates[$0] ?? 0.0, fallback: 0.0, lower: 0.0) >= 0.95 }
            if solvedFlags.contains(true), solvedFlags.contains(false) {
                raw = capNormalizedShares(raw, eligibleToCap: solvedFlags, maxShare: min(1.0, max(1e-6, solvedCap)), iterative: false)
            }
        }
        return Dictionary(uniqueKeysWithValues: zip(buckets, raw))
    }

    private static func sanitizeUnit(_ value: Double, fallback: Double, lower: Double) -> Double {
        value.isFinite ? min(1.0, max(lower, value)) : fallback
    }
}

extension TS15MasteryReplayCore {
    public static func allocateBufferCapacities(
        totalCapacity: Int = 80_000,
        priorityWeights: [TS14DomainBucket: Double]? = nil,
        maxDomainShare: Double? = nil
    ) -> [TS14DomainBucket: Int] {
        let buckets = TS14DomainBucket.allCases
        var weights = normalizePositive(buckets.map { b in let w = priorityWeights?[b] ?? 1.0; return (w.isFinite && w > 0) ? w : 1.0 })
        var maxPerSlot: Int?
        if let maxDomainShare, maxDomainShare.isFinite, maxDomainShare > 0, maxDomainShare < 1.0 {
            let capFloor = max(maxDomainShare, 1.0 / Double(buckets.count))
            weights = capNormalizedShares(weights, eligibleToCap: [Bool](repeating: true, count: buckets.count), maxShare: capFloor, iterative: true)
            maxPerSlot = max(1, Int(floor(Double(max(0, totalCapacity)) * capFloor)))
        }
        let counts = distributeBudget(total: totalCapacity, weights: weights, minimumPerSlot: totalCapacity >= buckets.count ? 1 : 0, maxPerSlot: maxPerSlot)
        return Dictionary(uniqueKeysWithValues: zip(buckets, counts))
    }

    public static func allocateBatchSplit(
        batchSize: Int,
        bufferCount: Int,
        maxReplayFraction: Double = 0.25,
        minReadyCount: Int = 256
    ) -> TS15BatchReplaySplit {
        let total = max(0, batchSize)
        guard bufferCount >= max(0, minReadyCount), total > 0 else { return TS15BatchReplaySplit(corpusSamples: total, daggerSamples: 0) }
        let frac = maxReplayFraction.isFinite ? min(1.0, max(0.0, maxReplayFraction)) : 0.25
        let capped = min(Int(floor(Double(total) * frac)), max(0, bufferCount))
        return TS15BatchReplaySplit(corpusSamples: total - capped, daggerSamples: capped)
    }

    public static func allocateFailureReplayQuotas(
        totalSamples: Int,
        solveRates: [TS14DomainBucket: Double],
        baselineSolveRates: [TS14DomainBucket: Double]? = nil,
        mode: TS15MasteryWeightMode = .deficit
    ) -> [TS14DomainBucket: Int] {
        let buckets = TS14DomainBucket.allCases
        let weights = masteryWeights(solveRates: solveRates, mode: mode, baselineSolveRates: baselineSolveRates, solvedCap: mode == .deficit ? 0.06 : nil)
        let counts = distributeBudget(total: totalSamples, weights: buckets.map { weights[$0] ?? (1.0 / Double(buckets.count)) })
        return Dictionary(uniqueKeysWithValues: zip(buckets, counts))
    }

    static func distributeBudget(total: Int, weights: [Double], minimumPerSlot: Int = 0, maxPerSlot: Int? = nil) -> [Int] {
        let n = weights.count, budget = max(0, total)
        guard n > 0, budget > 0 else { return [Int](repeating: 0, count: n) }
        let floorSlot = (minimumPerSlot > 0 && budget >= n * minimumPerSlot) ? minimumPerSlot : 0
        var counts = [Int](repeating: floorSlot, count: n), remainders: [(idx: Int, frac: Double)] = []
        let normalized = normalizePositive(weights)
        for idx in 0 ..< n {
            let exact = normalized[idx] * Double(budget - n * floorSlot)
            let add = min(maxPerSlot.map { max(0, $0 - counts[idx]) } ?? Int.max, Int(floor(exact)))
            counts[idx] += add; remainders.append((idx, exact - Double(add)))
        }
        var leftover = budget - counts.reduce(0, +)
        for item in remainders.sorted(by: { $0.frac == $1.frac ? $0.idx < $1.idx : $0.frac > $1.frac }) where leftover > 0 {
            if let cap = maxPerSlot, counts[item.idx] >= cap { continue }
            counts[item.idx] += 1; leftover -= 1
        }
        return counts
    }

    static func normalizePositive(_ values: [Double]) -> [Double] {
        guard !values.isEmpty else { return [] }
        let clean = values.map { ($0.isFinite && $0 > 0) ? $0 : 0.0 }
        let sum = clean.reduce(0.0, +)
        return sum > 0 ? clean.map { $0 / sum } : [Double](repeating: 1.0 / Double(clean.count), count: clean.count)
    }

    static func capNormalizedShares(_ weights: [Double], eligibleToCap: [Bool], maxShare: Double, iterative: Bool) -> [Double] {
        var result = normalizePositive(weights)
        for _ in 0 ..< (iterative ? result.count : 1) {
            var excess = 0.0, receiverSum = 0.0
            for idx in result.indices {
                if eligibleToCap[idx], result[idx] > maxShare {
                    excess += result[idx] - maxShare
                    result[idx] = maxShare
                } else if !eligibleToCap[idx] || (iterative && result[idx] < maxShare) {
                    receiverSum += result[idx]
                }
            }
            guard excess > 1e-12, receiverSum > 0 else { break }
            for idx in result.indices where !eligibleToCap[idx] || (iterative && result[idx] < maxShare) {
                result[idx] += excess * (result[idx] / receiverSum)
            }
        }
        return normalizePositive(result)
    }
}
