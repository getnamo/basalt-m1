import Foundation

public enum ConformanceExitCode: Int32, Sendable, Codable, Equatable, CaseIterable {
    case passed = 0
    case alignmentFailure = 10
    case signatureFailure = 11
    case lockFailure = 12
    case invariantFailure = 13
    case accuracyFailure = 14
    case kvStabilityFailure = 15

    public var label: String {
        switch self {
        case .passed: "passed"
        case .alignmentFailure: "alignment_failure"
        case .signatureFailure: "signature_failure"
        case .lockFailure: "lock_failure"
        case .invariantFailure: "invariant_failure"
        case .accuracyFailure: "accuracy_failure"
        case .kvStabilityFailure: "kv_stability_failure"
        }
    }
}

public enum ConformanceOutputFormat: String, Sendable, Codable, Equatable, CaseIterable {
    case json
    case markdown
    case both
}

public enum ConformanceEnergyStatus: String, Sendable, Codable, Equatable, CaseIterable {
    case unavailableUnprivileged = "unavailable_unprivileged"
    case measured = "measured"
}

public struct ConformanceEnergyMetric: Sendable, Codable, Equatable {
    public let joulesPerToken: Double?
    public let status: ConformanceEnergyStatus

    public init(joulesPerToken: Double?, status: ConformanceEnergyStatus) {
        self.joulesPerToken = joulesPerToken
        self.status = status
    }
}

public struct ConformanceSubGateResult: Sendable, Codable, Equatable {
    public let name: String
    public let passed: Bool
    public let exitCode: ConformanceExitCode
    public let detail: String
    public let durationMs: Double

    public init(
        name: String,
        passed: Bool,
        exitCode: ConformanceExitCode,
        detail: String,
        durationMs: Double = 0.0
    ) {
        self.name = name
        self.passed = passed
        self.exitCode = exitCode
        self.detail = detail
        self.durationMs = durationMs.isFinite ? max(0.0, durationMs) : 0.0
    }
}

public enum ConformanceContextTier: String, Sendable, Codable, Equatable, CaseIterable {
    case ctx4K = "4K"
    case ctx32K = "32K"
    case ctx128K = "128K"

    public var contextTokens: Int {
        switch self {
        case .ctx4K: 4096
        case .ctx32K: 32_768
        case .ctx128K: 131_072
        }
    }
}

public struct ConformanceTierThroughput: Sendable, Codable, Equatable {
    public let prefillTokPerSec: Double
    public let decodeTokPerSec: Double
    public let ttftMs: Double
    public let itlMs: Double

    public init(prefillTokPerSec: Double, decodeTokPerSec: Double, ttftMs: Double, itlMs: Double) {
        self.prefillTokPerSec = prefillTokPerSec
        self.decodeTokPerSec = decodeTokPerSec
        self.ttftMs = ttftMs
        self.itlMs = itlMs
    }
}

public struct ConformanceTierMemory: Sendable, Codable, Equatable {
    public let peakUMAMB: Double
    public let swapDeltaMB: Double

    public init(peakUMAMB: Double, swapDeltaMB: Double) {
        self.peakUMAMB = peakUMAMB
        self.swapDeltaMB = swapDeltaMB
    }
}

public struct ConformanceContextTierMetrics: Sendable, Codable, Equatable {
    public let tier: String
    public let contextTokens: Int
    public let prefillTokPerSec: Double
    public let decodeTokPerSec: Double
    public let ttftMs: Double
    public let itlMs: Double
    public let peakUMAMB: Double
    public let swapDeltaMB: Double

    public init(
        tier: ConformanceContextTier,
        throughput: ConformanceTierThroughput,
        memory: ConformanceTierMemory
    ) {
        self.tier = tier.rawValue
        self.contextTokens = tier.contextTokens
        self.prefillTokPerSec = throughput.prefillTokPerSec
        self.decodeTokPerSec = throughput.decodeTokPerSec
        self.ttftMs = throughput.ttftMs
        self.itlMs = throughput.itlMs
        self.peakUMAMB = memory.peakUMAMB
        self.swapDeltaMB = memory.swapDeltaMB
    }

    public init(
        tier: String,
        contextTokens: Int,
        throughput: ConformanceTierThroughput,
        memory: ConformanceTierMemory
    ) {
        self.tier = tier
        self.contextTokens = contextTokens
        self.prefillTokPerSec = throughput.prefillTokPerSec
        self.decodeTokPerSec = throughput.decodeTokPerSec
        self.ttftMs = throughput.ttftMs
        self.itlMs = throughput.itlMs
        self.peakUMAMB = memory.peakUMAMB
        self.swapDeltaMB = memory.swapDeltaMB
    }
}

public struct ConformanceAccuracyMetrics: Sendable, Codable, Equatable {
    public let sqnrDb: Double
    public let klDivergence: Double
    public let maxAbsLogitDelta: Double
    public let sampleCount: Int

    public init(sqnrDb: Double, klDivergence: Double, maxAbsLogitDelta: Double, sampleCount: Int = 0) {
        self.sqnrDb = sqnrDb
        self.klDivergence = klDivergence
        self.maxAbsLogitDelta = maxAbsLogitDelta
        self.sampleCount = sampleCount
    }
}

public struct ConformanceThresholds: Sendable, Codable, Equatable {
    public let minSqnrDb: Double
    public let maxKlDivergence: Double
    public let maxAbsLogitDelta: Double
    public let maxBpbGain: Double
    public let maxSwapDeltaMB: Double
    public let requireSignature: Bool

    public init(
        minSqnrDb: Double = 20.0,
        maxKlDivergence: Double = 0.15,
        maxAbsLogitDelta: Double = 2.5,
        maxBpbGain: Double = CausalityIsolationEvaluator.maxBpbGain,
        maxSwapDeltaMB: Double = 64.0,
        requireSignature: Bool = false
    ) {
        self.minSqnrDb = minSqnrDb
        self.maxKlDivergence = maxKlDivergence
        self.maxAbsLogitDelta = maxAbsLogitDelta
        self.maxBpbGain = maxBpbGain
        self.maxSwapDeltaMB = maxSwapDeltaMB
        self.requireSignature = requireSignature
    }
}

public struct ConformanceScorecardIdentity: Sendable, Codable, Equatable {
    public let modelId: String
    public let artifactPath: String
    public let hardwareChip: String

    public init(modelId: String, artifactPath: String, hardwareChip: String) {
        self.modelId = modelId
        self.artifactPath = artifactPath
        self.hardwareChip = hardwareChip
    }
}

public struct ConformanceBSLTMetadata: Sendable, Codable, Equatable {
    public let version: String
    public let pageSize: Int
    public let tensorCount: Int
    public let signed: Bool

    public init(version: String, pageSize: Int, tensorCount: Int, signed: Bool) {
        self.version = version
        self.pageSize = pageSize
        self.tensorCount = tensorCount
        self.signed = signed
    }
}

public struct ConformanceInvariantSummary: Sendable, Codable, Equatable {
    public let canonicalBPB: Double?
    public let causalityGain: Double?
    public let packedIsolationDelta: Double?
    public let kvRegimeTransitions: Int

    public init(
        canonicalBPB: Double? = nil,
        causalityGain: Double? = nil,
        packedIsolationDelta: Double? = nil,
        kvRegimeTransitions: Int = 0
    ) {
        self.canonicalBPB = canonicalBPB
        self.causalityGain = causalityGain
        self.packedIsolationDelta = packedIsolationDelta
        self.kvRegimeTransitions = kvRegimeTransitions
    }
}

public struct ConformanceScorecard: Sendable, Codable, Equatable {
    public let identity: ConformanceScorecardIdentity
    public let bslt: ConformanceBSLTMetadata
    public let contextTiers: [ConformanceContextTierMetrics]
    public let energy: ConformanceEnergyMetric
    public let accuracy: ConformanceAccuracyMetrics
    public let invariants: ConformanceInvariantSummary

    public init(
        identity: ConformanceScorecardIdentity,
        bslt: ConformanceBSLTMetadata,
        contextTiers: [ConformanceContextTierMetrics],
        energy: ConformanceEnergyMetric,
        accuracy: ConformanceAccuracyMetrics,
        invariants: ConformanceInvariantSummary
    ) {
        self.identity = identity
        self.bslt = bslt
        self.contextTiers = contextTiers
        self.energy = energy
        self.accuracy = accuracy
        self.invariants = invariants
    }
}

public struct ConformanceReport: Sendable, Codable, Equatable {
    public static let currentSchemaVersion = "1.0.0"

    public let schemaVersion: String
    public let passed: Bool
    public let exitCode: ConformanceExitCode
    public let gates: [ConformanceSubGateResult]
    public let scorecard: ConformanceScorecard
    public let failures: [String]

    public init(
        schemaVersion: String = ConformanceReport.currentSchemaVersion,
        passed: Bool,
        exitCode: ConformanceExitCode,
        gates: [ConformanceSubGateResult],
        scorecard: ConformanceScorecard,
        failures: [String]
    ) {
        self.schemaVersion = schemaVersion
        self.passed = passed
        self.exitCode = exitCode
        self.gates = gates
        self.scorecard = scorecard
        self.failures = failures
    }

    public func canonicalJSONData() throws(BasaltError) -> Data {
        let normalizedGates = gates.map {
            ConformanceSubGateResult(
                name: $0.name,
                passed: $0.passed,
                exitCode: $0.exitCode,
                detail: $0.detail,
                durationMs: 0.0
            )
        }
        let canonical = ConformanceReport(
            schemaVersion: schemaVersion,
            passed: passed,
            exitCode: exitCode,
            gates: normalizedGates,
            scorecard: scorecard,
            failures: failures
        )
        return try CanonicalManifestDigest.canonicalJSONData(canonical)
    }

    public func canonicalJSONString() throws(BasaltError) -> String {
        String(decoding: try canonicalJSONData(), as: UTF8.self)
    }

    public func renderMarkdown() -> String {
        ConformanceMarkdownRenderer.render(self)
    }
}
