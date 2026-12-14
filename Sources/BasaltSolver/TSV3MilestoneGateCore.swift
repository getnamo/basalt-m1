import Foundation

public enum TSV3DomainBucket: String, CaseIterable, Sendable, Codable, Equatable, Hashable {
    case rubik2x2 = "rubik_2x2"
    case rubik3x3 = "rubik_3x3"
    case rubik4x4 = "rubik_4x4"
    case rubik5x5 = "rubik_5x5"
    case draughts100 = "draughts100"
    case chess = "chess"
    case chess960 = "chess960"

    public var rubikSize: Int? {
        switch self {
        case .rubik2x2: 2
        case .rubik3x3: 3
        case .rubik4x4: 4
        case .rubik5x5: 5
        case .draughts100, .chess, .chess960: nil
        }
    }

    public var isRubik: Bool { rubikSize != nil }
    public var isTwoPlayer: Bool { !isRubik }

    public static func rubikBucket(for size: Int) -> TSV3DomainBucket? {
        switch size {
        case 2: .rubik2x2
        case 3: .rubik3x3
        case 4: .rubik4x4
        case 5: .rubik5x5
        default: nil
        }
    }
}

public enum TSV3SolveRateSource: String, Sendable, Codable, Equatable {
    case neuralOnly = "neural_only_solve_rate"
    case rubikComplete = "rubik_complete_solve_rate"
}

public struct TSV3MilestoneTarget: Sendable, Codable, Equatable, Hashable {
    public let threshold: Double
    public let label: String

    public init(threshold: Double, label: String? = nil) {
        self.threshold = threshold
        self.label = label ?? "ckpt-\(Int((threshold * 100.0).rounded()))"
    }
}

public enum TSV3MilestoneValidationError: Error, Sendable, Equatable {
    case invalidSchemaVersion(Int)
    case nonFiniteMetric(String)
    case outOfRangeRate(field: String, value: Double)
    case neuralOnlyMismatchWithOverall(neuralOnly: Double, overall: Double)
    case milestoneConflatesCompleteSolver(neuralOnly: Double, rubikComplete: Double?, claimedLabel: String)
    case completeRateBelowNeuralOnly(bucket: String, neuralOnly: Double, complete: Double)
    case missingRequiredBucket(String)
    case invalidMilestoneThreshold(Double)
}

public struct TSV3MilestoneDecision: Sendable, Equatable {
    public let source: TSV3SolveRateSource
    public let evaluatedNeuralOnlyRate: Double
    public let newlyReached: [TSV3MilestoneTarget]
    public let highestReached: TSV3MilestoneTarget?
    public let checkpointLabel: String?
    public let allMilestonesReached: Bool
}

public struct TSV3MilestoneLadder: Sendable, Codable, Equatable {
    public static let canonicalThresholds: [Double] = [0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95]
    public static let canonicalTargets: [TSV3MilestoneTarget] = canonicalThresholds.map {
        TSV3MilestoneTarget(threshold: $0)
    }

    public let targets: [TSV3MilestoneTarget]
    public private(set) var reachedLabels: [String]

    public init() {
        self.targets = Self.canonicalTargets
        self.reachedLabels = []
    }

    public init(validatedTargets: [TSV3MilestoneTarget], reachedLabels: [String] = []) throws(TSV3MilestoneValidationError) {
        guard !validatedTargets.isEmpty else { throw .invalidMilestoneThreshold(0) }
        var prev = 0.0
        for target in validatedTargets {
            guard target.threshold.isFinite, target.threshold > prev, target.threshold <= 1.0 else {
                throw .invalidMilestoneThreshold(target.threshold)
            }
            prev = target.threshold
        }
        self.targets = validatedTargets
        let known = Set(validatedTargets.map(\.label))
        self.reachedLabels = validatedTargets.map(\.label).filter { reachedLabels.contains($0) && known.contains($0) }
    }

    public var reachedTargets: [TSV3MilestoneTarget] {
        let reachedSet = Set(reachedLabels)
        return targets.filter { reachedSet.contains($0.label) }
    }
    public var highestReached: TSV3MilestoneTarget? { reachedTargets.last }
    public var isComplete: Bool { reachedLabels.count == targets.count }

    public mutating func evaluate(
        solveRate: Double,
        source: TSV3SolveRateSource = .neuralOnly,
        rubikCompleteSolveRate: Double? = nil
    ) throws(TSV3MilestoneValidationError) -> TSV3MilestoneDecision {
        if source != .neuralOnly {
            throw .milestoneConflatesCompleteSolver(
                neuralOnly: solveRate, rubikComplete: rubikCompleteSolveRate ?? solveRate, claimedLabel: source.rawValue)
        }
        try Self.validateRate(solveRate, field: TSV3SolveRateSource.neuralOnly.rawValue)
        if let rc = rubikCompleteSolveRate {
            try Self.validateRate(rc, field: TSV3SolveRateSource.rubikComplete.rawValue)
        }
        var newlyReached: [TSV3MilestoneTarget] = []
        var reachedSet = Set(reachedLabels)
        for target in targets where solveRate + 1e-9 >= target.threshold && !reachedSet.contains(target.label) {
            newlyReached.append(target)
            reachedSet.insert(target.label)
        }
        reachedLabels = targets.map(\.label).filter { reachedSet.contains($0) }
        let highest = highestReached
        return TSV3MilestoneDecision(
            source: .neuralOnly, evaluatedNeuralOnlyRate: solveRate, newlyReached: newlyReached,
            highestReached: highest, checkpointLabel: newlyReached.last?.label ?? highest?.label, allMilestonesReached: isComplete)
    }

    public mutating func advance(with report: TSV3EvalMetricsReport, requireAllBuckets: Bool = true) throws(TSV3MilestoneValidationError) -> TSV3MilestoneDecision {
        try Self.validateReport(report, requireAllBuckets: requireAllBuckets)
        return try evaluate(solveRate: report.neuralOnlySolveRate, source: .neuralOnly, rubikCompleteSolveRate: report.rubikCompleteSolveRate)
    }
}

extension TSV3MilestoneLadder {
    public static func validateRate(_ rate: Double, field: String) throws(TSV3MilestoneValidationError) {
        guard rate.isFinite else { throw .nonFiniteMetric(field) }
        guard rate >= 0.0, rate <= 1.0 else { throw .outOfRangeRate(field: field, value: rate) }
    }

    public static func validateReport(_ report: TSV3EvalMetricsReport, requireAllBuckets: Bool = true) throws(TSV3MilestoneValidationError) {
        guard report.schemaVersion == 3 else { throw .invalidSchemaVersion(report.schemaVersion) }
        try validateRate(report.neuralOnlySolveRate, field: "neural_only_solve_rate")
        try validateRate(report.overall.solveRate, field: "overall.solve_rate")
        if abs(report.neuralOnlySolveRate - report.overall.solveRate) > 1e-6 {
            throw .neuralOnlyMismatchWithOverall(neuralOnly: report.neuralOnlySolveRate, overall: report.overall.solveRate)
        }
        if let rc = report.rubikCompleteSolveRate { try validateRate(rc, field: "rubik_complete_solve_rate") }
        try validateBuckets(report: report, requireAllBuckets: requireAllBuckets)
        try validateNonConflation(report: report)
    }

    private static func validateBuckets(report: TSV3EvalMetricsReport, requireAllBuckets: Bool) throws(TSV3MilestoneValidationError) {
        if requireAllBuckets {
            for bucket in TSV3DomainBucket.allCases where report.byBucket[bucket.rawValue] == nil {
                throw .missingRequiredBucket(bucket.rawValue)
            }
        }
        for (name, bucket) in report.byBucket {
            try validateRate(bucket.solveRate, field: "by_bucket.\(name).solve_rate")
            if let neural = bucket.neuralOnlySolveRate {
                try validateRate(neural, field: "by_bucket.\(name).neural_only_solve_rate")
                if abs(neural - bucket.solveRate) > 1e-6 {
                    throw .neuralOnlyMismatchWithOverall(neuralOnly: neural, overall: bucket.solveRate)
                }
            }
            if let complete = bucket.rubikCompleteSolveRate {
                try validateRate(complete, field: "by_bucket.\(name).rubik_complete_solve_rate")
                let neuralRef = bucket.neuralOnlySolveRate ?? bucket.solveRate
                if complete + 1e-9 < neuralRef {
                    throw .completeRateBelowNeuralOnly(bucket: name, neuralOnly: neuralRef, complete: complete)
                }
            }
        }
    }

    private static func validateNonConflation(report: TSV3EvalMetricsReport) throws(TSV3MilestoneValidationError) {
        if let target = canonicalTargets.first(where: { $0.label == report.checkpoint }),
           report.neuralOnlySolveRate + 1e-9 < target.threshold {
            throw .milestoneConflatesCompleteSolver(
                neuralOnly: report.neuralOnlySolveRate, rubikComplete: report.rubikCompleteSolveRate, claimedLabel: report.checkpoint)
        }
        if let targetThreshold = report.milestoneTarget {
            guard targetThreshold.isFinite, targetThreshold > 0.0, targetThreshold <= 1.0 else {
                throw .invalidMilestoneThreshold(targetThreshold)
            }
            if report.neuralOnlySolveRate + 1e-9 < targetThreshold {
                throw .milestoneConflatesCompleteSolver(
                    neuralOnly: report.neuralOnlySolveRate, rubikComplete: report.rubikCompleteSolveRate, claimedLabel: report.checkpoint)
            }
        }
        let totalEpisodes = report.byBucket.values.reduce(0) { $0 + $1.episodes }
        if totalEpisodes > 0, totalEpisodes == report.overall.episodes {
            let weighted = report.byBucket.values.reduce(0.0) { $0 + $1.solveRate * Double($1.episodes) }
            let bucketMean = weighted / Double(totalEpisodes)
            if abs(report.neuralOnlySolveRate - bucketMean) > 1e-4 {
                throw .milestoneConflatesCompleteSolver(
                    neuralOnly: bucketMean, rubikComplete: report.rubikCompleteSolveRate ?? report.neuralOnlySolveRate, claimedLabel: report.checkpoint)
            }
        }
    }
}

public struct TSV3OverallMetrics: Sendable, Codable, Equatable {
    public var solveRate: Double = 0
    public var avgMsPerEpisode: Double = 0
    public var solutionsPerSecond: Double = 0
    public var routeOptimalityRatio: Double = 0
    public var verifierDistanceMAE: Double = 0
    public var verifierValueBrier: Double = 0
    public var searchPolicyGainKL: Double = 0
    public var latentTreeDriftRatio: Double = 0
    public var moeFamilySpecializationGap: Double = 0
    public var subgoalShiftRecoveryRate: Double = 0
    public var depthDifficultyCorrelation: Double = 0
    public var deadBranchPruneYield: Double = 0
    public var episodes: Int = 0

    enum CodingKeys: String, CodingKey {
        case episodes
        case solveRate = "solve_rate"
        case avgMsPerEpisode = "avg_ms_per_episode"
        case solutionsPerSecond = "solutions_per_second"
        case routeOptimalityRatio = "route_optimality_ratio"
        case verifierDistanceMAE = "verifier_distance_mae"
        case verifierValueBrier = "verifier_value_brier"
        case searchPolicyGainKL = "search_policy_gain_kl"
        case latentTreeDriftRatio = "latent_tree_drift_ratio"
        case moeFamilySpecializationGap = "moe_family_specialization_gap"
        case subgoalShiftRecoveryRate = "subgoal_shift_recovery_rate"
        case depthDifficultyCorrelation = "depth_difficulty_correlation"
        case deadBranchPruneYield = "dead_branch_prune_yield"
    }

    public init() {}

    public init(solveRate: Double, avgMsPerEpisode: Double, episodes: Int, extended: SolverExtendedMetrics) {
        self.solveRate = solveRate
        self.avgMsPerEpisode = avgMsPerEpisode
        self.solutionsPerSecond = extended.solutionsPerSecond
        self.routeOptimalityRatio = extended.routeOptimalityRatio ?? 0
        self.verifierDistanceMAE = extended.verifierDistanceMAE ?? 0
        self.verifierValueBrier = extended.verifierValueBrier ?? 0
        self.searchPolicyGainKL = extended.searchPolicyGainKL
        self.latentTreeDriftRatio = extended.latentTreeDriftRatio
        self.moeFamilySpecializationGap = extended.moeFamilySpecializationGap
        self.subgoalShiftRecoveryRate = extended.subgoalShiftRecoveryRate ?? 0
        self.depthDifficultyCorrelation = extended.depthDifficultyCorrelation ?? 0
        self.deadBranchPruneYield = extended.deadBranchPruneYield
        self.episodes = episodes
    }

    public var extendedMetrics: SolverExtendedMetrics {
        var ext = SolverExtendedMetrics()
        ext.routeOptimalityRatio = routeOptimalityRatio
        ext.solutionsPerSecond = solutionsPerSecond
        ext.verifierDistanceMAE = verifierDistanceMAE
        ext.verifierValueBrier = verifierValueBrier
        ext.searchPolicyGainKL = searchPolicyGainKL
        ext.latentTreeDriftRatio = latentTreeDriftRatio
        ext.moeFamilySpecializationGap = moeFamilySpecializationGap
        ext.subgoalShiftRecoveryRate = subgoalShiftRecoveryRate
        ext.depthDifficultyCorrelation = depthDifficultyCorrelation
        ext.deadBranchPruneYield = deadBranchPruneYield
        return ext
    }
}

public struct TSV3BucketMetrics: Sendable, Codable, Equatable {
    public var solveRate: Double = 0
    public var avgMsPerEpisode: Double = 0
    public var solutionsPerSecond: Double = 0
    public var routeOptimalityRatio: Double = 0
    public var verifierDistanceMAE: Double = 0
    public var verifierValueBrier: Double = 0
    public var searchPolicyGainKL: Double = 0
    public var depthDifficultyCorrelation: Double = 0
    public var deadBranchPruneYield: Double = 0
    public var episodes: Int = 0
    public var neuralOnlySolveRate: Double?
    public var rubikCompleteSolveRate: Double?

    enum CodingKeys: String, CodingKey {
        case episodes
        case solveRate = "solve_rate"
        case avgMsPerEpisode = "avg_ms_per_episode"
        case solutionsPerSecond = "solutions_per_second"
        case routeOptimalityRatio = "route_optimality_ratio"
        case verifierDistanceMAE = "verifier_distance_mae"
        case verifierValueBrier = "verifier_value_brier"
        case searchPolicyGainKL = "search_policy_gain_kl"
        case depthDifficultyCorrelation = "depth_difficulty_correlation"
        case deadBranchPruneYield = "dead_branch_prune_yield"
        case neuralOnlySolveRate = "neural_only_solve_rate"
        case rubikCompleteSolveRate = "rubik_complete_solve_rate"
    }

    public init() {}

    public init(
        solveRate: Double,
        avgMsPerEpisode: Double,
        episodes: Int,
        neuralOnlySolveRate: Double? = nil,
        rubikCompleteSolveRate: Double? = nil
    ) {
        self.solveRate = solveRate
        self.avgMsPerEpisode = avgMsPerEpisode
        self.episodes = episodes
        self.neuralOnlySolveRate = neuralOnlySolveRate
        self.rubikCompleteSolveRate = rubikCompleteSolveRate
    }
}

public struct TSV3EvalMetricsReport: Sendable, Codable, Equatable {
    public let schemaVersion: Int
    public let checkpoint: String
    public let checkpointIndex: Int
    public var milestoneTarget: Double?
    public let overall: TSV3OverallMetrics
    public let neuralOnlySolveRate: Double
    public var rubikCompleteSolveRate: Double?
    public let byBucket: [String: TSV3BucketMetrics]

    enum CodingKeys: String, CodingKey {
        case checkpoint, overall
        case schemaVersion = "schema_version"
        case checkpointIndex = "checkpoint_index"
        case milestoneTarget = "milestone_target"
        case neuralOnlySolveRate = "neural_only_solve_rate"
        case rubikCompleteSolveRate = "rubik_complete_solve_rate"
        case byBucket = "by_bucket"
    }

    public init(
        checkpoint: String,
        checkpointIndex: Int,
        overall: TSV3OverallMetrics,
        byBucket: [TSV3DomainBucket: TSV3BucketMetrics],
        rubikCompleteSolveRate: Double? = nil,
        milestoneTarget: Double? = nil
    ) {
        self.schemaVersion = 3
        self.checkpoint = checkpoint
        self.checkpointIndex = checkpointIndex
        self.milestoneTarget = milestoneTarget
        self.overall = overall
        self.neuralOnlySolveRate = overall.solveRate
        self.rubikCompleteSolveRate = rubikCompleteSolveRate
        var mapped: [String: TSV3BucketMetrics] = [:]
        for (bucket, value) in byBucket {
            mapped[bucket.rawValue] = value
        }
        self.byBucket = mapped
    }

    public func metrics(for bucket: TSV3DomainBucket) -> TSV3BucketMetrics? {
        byBucket[bucket.rawValue]
    }
}

extension TSV3EvalMetricsReport {
    public func renderMarkdownScorecard(ladder: TSV3MilestoneLadder? = nil) -> String {
        var lines: [String] = [
            "## TS-LAJEPA-MoE v3 Scorecard (`\(checkpoint)`, schema v\(schemaVersion))",
            "",
            "- **Overall Neural-Only Solve Rate**: **\(Self.pct(neuralOnlySolveRate))%** (\(overall.episodes) episodes)",
        ]
        if let rubikComplete = rubikCompleteSolveRate {
            lines.append("- **Rubik Complete Solve Rate (Neural + Stage Reduction)**: **\(Self.pct(rubikComplete))%**")
        }
        if let ladder {
            let reached = ladder.reachedLabels.isEmpty ? "none" : ladder.reachedLabels.joined(separator: ", ")
            lines.append("- **Milestones Reached**: \(reached)")
        }
        lines.append(contentsOf: [
            "- **Solve Speed**: \(Self.fixed(overall.avgMsPerEpisode, decimals: 2)) ms/ep (\(Self.fixed(overall.solutionsPerSecond, decimals: 2)) sol/s)",
            "- **Route Optimality Ratio**: \(Self.fixed(overall.routeOptimalityRatio, decimals: 4))",
            "- **Verifier Distance MAE**: \(Self.fixed(overall.verifierDistanceMAE, decimals: 4))",
            "- **Verifier Value Brier**: \(Self.fixed(overall.verifierValueBrier, decimals: 4))",
            "- **Search Policy Gain KL**: \(Self.fixed(overall.searchPolicyGainKL, decimals: 4))",
            "- **Latent Tree Drift Ratio**: \(Self.fixed(overall.latentTreeDriftRatio, decimals: 4))",
            "- **MoE Family Specialization Gap**: \(Self.fixed(overall.moeFamilySpecializationGap, decimals: 4))",
            "- **Subgoal Shift Recovery Rate**: \(Self.fixed(overall.subgoalShiftRecoveryRate, decimals: 4))",
            "- **Depth-Difficulty Correlation**: \(Self.fixed(overall.depthDifficultyCorrelation, decimals: 4))",
            "- **Dead Branch Prune Yield**: \(Self.fixed(overall.deadBranchPruneYield, decimals: 4))",
            "",
            "| Bucket | Neural-Only Solve % | Complete Solve % | Episodes | Avg ms/ep |",
            "|---|---:|---:|---:|---:|",
        ])
        for bucket in TSV3DomainBucket.allCases {
            let m = byBucket[bucket.rawValue] ?? TSV3BucketMetrics()
            let neural = Self.pct(m.neuralOnlySolveRate ?? m.solveRate) + "%"
            let complete = m.rubikCompleteSolveRate.map { Self.pct($0) + "%" } ?? "-"
            let avgMs = Self.fixed(m.avgMsPerEpisode, decimals: 1)
            lines.append("| `\(bucket.rawValue)` | \(neural) | \(complete) | \(m.episodes) | \(avgMs) |")
        }
        return lines.joined(separator: "\n") + "\n"
    }

    private static func pct(_ value: Double) -> String {
        fixed(value * 100.0, decimals: 1)
    }

    private static func fixed(_ value: Double, decimals: Int) -> String {
        String(format: "%.\(decimals)f", locale: Locale(identifier: "en_US_POSIX"), value)
    }
}

public enum TSV3ColabGPUTier: String, CaseIterable, Sendable, Codable, Equatable {
    case h100 = "H100"
    case a100 = "A100"
    case l4 = "L4"
    case g4 = "G4"
    case t4 = "T4"

    public static let fallbackCascade: [TSV3ColabGPUTier] = [.h100, .a100, .l4, .g4, .t4]

    public var nominalVRAMGB: Int {
        switch self {
        case .h100: 80
        case .a100: 40
        case .l4: 24
        case .g4: 24
        case .t4: 16
        }
    }

    public var defaultBatchSize: Int {
        switch self {
        case .h100: 512
        case .a100: 256
        case .l4: 192
        case .g4: 160
        case .t4: 128
        }
    }

    public var supportsBFloat16: Bool {
        switch self {
        case .h100, .a100, .l4, .g4: true
        case .t4: false
        }
    }
}

public enum TSV3AMPMode: String, Sendable, Codable, Equatable {
    case bfloat16 = "bfloat16"
    case float16 = "float16"
    case float32 = "float32"
}

public struct TSV3ColabVMGuaranteedCleanup: Sendable, Codable, Equatable {
    public let stopOnExit: Bool
    public let flushArtifactsBeforeStop: Bool
    public let releaseGPUMemoryOnExit: Bool
    public let terminateRuntimeAPI: Bool

    public var isFailSafeConfigured: Bool {
        stopOnExit && flushArtifactsBeforeStop && releaseGPUMemoryOnExit && terminateRuntimeAPI
    }

    public init(
        stopOnExit: Bool = true,
        flushArtifactsBeforeStop: Bool = true,
        releaseGPUMemoryOnExit: Bool = true,
        terminateRuntimeAPI: Bool = true
    ) {
        self.stopOnExit = stopOnExit
        self.flushArtifactsBeforeStop = flushArtifactsBeforeStop
        self.releaseGPUMemoryOnExit = releaseGPUMemoryOnExit
        self.terminateRuntimeAPI = terminateRuntimeAPI
    }
}

public enum TSV3ColabFallbackError: Error, Sendable, Equatable {
    case noAvailableTier
    case vmCleanupNotGuaranteed
}

public struct TSV3ColabExecutionPlan: Sendable, Codable, Equatable {
    public let tier: TSV3ColabGPUTier
    public let ampMode: TSV3AMPMode
    public let requiresGradScaler: Bool
    public let batchSize: Int
    public let pinCorpusInVRAM: Bool
    public let attemptIndex: Int
    public let remainingFallbackTiers: [TSV3ColabGPUTier]
    public let cleanup: TSV3ColabVMGuaranteedCleanup

    public var stopOnExit: Bool { cleanup.stopOnExit }
}

public struct TSV3ColabGPUFallbackPlanner: Sendable, Equatable {
    public let cascade: [TSV3ColabGPUTier]
    public let cleanup: TSV3ColabVMGuaranteedCleanup

    public init(
        cascade: [TSV3ColabGPUTier] = TSV3ColabGPUTier.fallbackCascade,
        cleanup: TSV3ColabVMGuaranteedCleanup = TSV3ColabVMGuaranteedCleanup()
    ) {
        self.cascade = cascade
        self.cleanup = cleanup
    }

    public func resolvePlan(
        availableTiers: Set<TSV3ColabGPUTier>,
        failedTiers: Set<TSV3ColabGPUTier> = [],
        bf16Supported: Bool = true
    ) throws(TSV3ColabFallbackError) -> TSV3ColabExecutionPlan {
        guard cleanup.stopOnExit else { throw .vmCleanupNotGuaranteed }
        for (idx, tier) in cascade.enumerated() where availableTiers.contains(tier) && !failedTiers.contains(tier) {
            let useBF16 = tier.supportsBFloat16 && bf16Supported
            let ampMode: TSV3AMPMode = useBF16 ? .bfloat16 : .float16
            let remaining = Array(cascade.dropFirst(idx + 1).filter { availableTiers.contains($0) && !failedTiers.contains($0) })
            return TSV3ColabExecutionPlan(
                tier: tier, ampMode: ampMode, requiresGradScaler: !useBF16, batchSize: tier.defaultBatchSize,
                pinCorpusInVRAM: tier.nominalVRAMGB >= 15, attemptIndex: idx, remainingFallbackTiers: remaining, cleanup: cleanup)
        }
        throw .noAvailableTier
    }

    public func nextFallback(
        after failedTier: TSV3ColabGPUTier,
        availableTiers: Set<TSV3ColabGPUTier>,
        bf16Supported: Bool = true
    ) throws(TSV3ColabFallbackError) -> TSV3ColabExecutionPlan {
        guard let pos = cascade.firstIndex(of: failedTier) else {
            return try resolvePlan(availableTiers: availableTiers, failedTiers: [failedTier], bf16Supported: bf16Supported)
        }
        return try resolvePlan(availableTiers: availableTiers, failedTiers: Set(cascade.prefix(pos + 1)), bf16Supported: bf16Supported)
    }

    public func fullCascadePlans(bf16Supported: Bool = true) throws(TSV3ColabFallbackError) -> [TSV3ColabExecutionPlan] {
        var plans: [TSV3ColabExecutionPlan] = []
        let all = Set(cascade)
        var failed: Set<TSV3ColabGPUTier> = []
        for tier in cascade {
            plans.append(try resolvePlan(availableTiers: all, failedTiers: failed, bf16Supported: bf16Supported))
            failed.insert(tier)
        }
        return plans
    }
}
