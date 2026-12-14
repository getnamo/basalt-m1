import Darwin
import Foundation

public struct PairedScoreSample: Sendable, Codable, Equatable {
    public let itemId: String
    public let seed: UInt64
    public let basePassed: Bool
    public let editedPassed: Bool

    public init(
        itemId: String,
        seed: UInt64 = 0,
        basePassed: Bool,
        editedPassed: Bool
    ) {
        self.itemId = itemId
        self.seed = seed
        self.basePassed = basePassed
        self.editedPassed = editedPassed
    }

    public init(from sample: PairedSamplePair) {
        self.itemId = sample.problemId
        self.seed = sample.seed
        self.basePassed = sample.baseGrade.passed
        self.editedPassed = sample.editedGrade.passed
    }
}

public struct PairedDeltaSummary: Sendable, Codable, Equatable {
    public let totalPairs: Int
    public let uniqueItems: Int
    public let baseRate: Double
    public let editedRate: Double
    public let deltaHat: Double
    public let standardError: Double
    public let unclusteredStandardError: Double
    public let clusteredStandardError: Double
    public let improvedPairs: Int
    public let regressedPairs: Int
    public let mcNemarPValue: Double

    public var lowerBound95: Double { deltaHat - 1.96 * standardError }
    public var upperBound95: Double { deltaHat + 1.96 * standardError }
    public var discordantPairs: Int { improvedPairs + regressedPairs }

    public init(
        totalPairs: Int,
        baseRate: Double,
        editedRate: Double,
        standardError: Double,
        improvedPairs: Int,
        regressedPairs: Int
    ) {
        let clampedPairs = max(0, totalPairs)
        let clampedImproved = max(0, improvedPairs)
        let clampedRegressed = max(0, regressedPairs)
        let clampedSE = standardError.isFinite ? max(0.0, standardError) : standardError
        self.totalPairs = clampedPairs
        self.uniqueItems = clampedPairs
        self.baseRate = baseRate
        self.editedRate = editedRate
        self.deltaHat = editedRate - baseRate
        self.standardError = clampedSE
        self.unclusteredStandardError = clampedSE
        self.clusteredStandardError = clampedSE
        self.improvedPairs = clampedImproved
        self.regressedPairs = clampedRegressed
        self.mcNemarPValue = Self.exactMcNemarPValue(improved: clampedImproved, regressed: clampedRegressed)
    }

    public init(from summary: PairedTestSummary) {
        self.init(
            totalPairs: summary.problemCount,
            baseRate: summary.baseAccuracy,
            editedRate: summary.editedAccuracy,
            standardError: summary.standardError,
            improvedPairs: summary.wrongToRight,
            regressedPairs: summary.rightToWrong
        )
    }

    public init(samples: [PairedScoreSample]) {
        guard !samples.isEmpty else {
            self.totalPairs = 0
            self.uniqueItems = 0
            self.baseRate = 0.0
            self.editedRate = 0.0
            self.deltaHat = 0.0
            self.standardError = 0.0
            self.unclusteredStandardError = 0.0
            self.clusteredStandardError = 0.0
            self.improvedPairs = 0
            self.regressedPairs = 0
            self.mcNemarPValue = 1.0
            return
        }

        let counts = Self.countOutcomes(samples)
        let n = samples.count
        let nDouble = Double(n)
        let base = Double(counts.basePasses) / nDouble
        let edited = Double(counts.editedPasses) / nDouble
        let delta = edited - base
        let unclustered = Self.computeUnclusteredSE(samples: samples, meanDelta: delta)
        let clustered = Self.computeClusteredSE(samples: samples, meanDelta: delta, fallback: unclustered)

        self.totalPairs = n
        self.uniqueItems = counts.uniqueItemCount
        self.baseRate = base
        self.editedRate = edited
        self.deltaHat = delta
        self.unclusteredStandardError = unclustered
        self.clusteredStandardError = clustered
        self.standardError = max(unclustered, clustered)
        self.improvedPairs = counts.improved
        self.regressedPairs = counts.regressed
        self.mcNemarPValue = Self.exactMcNemarPValue(improved: counts.improved, regressed: counts.regressed)
    }
}

extension PairedDeltaSummary {
    private struct OutcomeCounts {
        let basePasses: Int
        let editedPasses: Int
        let improved: Int
        let regressed: Int
        let uniqueItemCount: Int
    }

    public static func summarize(_ samples: [PairedScoreSample]) -> PairedDeltaSummary {
        PairedDeltaSummary(samples: samples)
    }

    public static func summarize(_ samples: [PairedSamplePair]) -> PairedDeltaSummary {
        PairedDeltaSummary(samples: samples.map { PairedScoreSample(from: $0) })
    }

    public static func exactMcNemarPValue(improved: Int, regressed: Int) -> Double {
        guard improved >= 0, regressed >= 0 else { return 1.0 }
        let totalDiscordant = improved + regressed
        if totalDiscordant == 0 || abs(improved - regressed) <= 1 {
            return 1.0
        }
        let tail = min(improved, regressed)
        let logFactN = logGamma(Double(totalDiscordant + 1))
        let nLog2 = Double(totalDiscordant) * Foundation.log(2.0)
        let maxLogPMF = logBinomialPMF(
            total: totalDiscordant,
            k: tail,
            logFactTotal: logFactN,
            totalLog2: nLog2
        )
        var scaledTailSum = 0.0
        for k in stride(from: tail, through: 0, by: -1) {
            let logPMF = logBinomialPMF(
                total: totalDiscordant,
                k: k,
                logFactTotal: logFactN,
                totalLog2: nLog2
            )
            let shifted = logPMF - maxLogPMF
            if shifted < -745.0 { break }
            scaledTailSum += Foundation.exp(shifted)
        }
        let logTwoSided = Foundation.log(2.0) + maxLogPMF + Foundation.log(scaledTailSum)
        if logTwoSided >= 0.0 { return 1.0 }
        return min(1.0, max(0.0, Foundation.exp(logTwoSided)))
    }

    private static func logGamma(_ x: Double) -> Double {
        let (value, _): (Double, Int) = Darwin.lgamma(x)
        return value
    }

    private static func logBinomialPMF(
        total: Int,
        k: Int,
        logFactTotal: Double,
        totalLog2: Double
    ) -> Double {
        logFactTotal - logGamma(Double(k + 1)) - logGamma(Double(total - k + 1)) - totalLog2
    }

    private static func pairDelta(_ sample: PairedScoreSample) -> Double {
        (sample.editedPassed ? 1.0 : 0.0) - (sample.basePassed ? 1.0 : 0.0)
    }

    private static func countOutcomes(_ samples: [PairedScoreSample]) -> OutcomeCounts {
        var basePasses = 0
        var editedPasses = 0
        var improved = 0
        var regressed = 0
        var items = Set<String>()
        items.reserveCapacity(samples.count)
        for sample in samples {
            items.insert(sample.itemId)
            if sample.basePassed { basePasses += 1 }
            if sample.editedPassed { editedPasses += 1 }
            if !sample.basePassed && sample.editedPassed { improved += 1 }
            if sample.basePassed && !sample.editedPassed { regressed += 1 }
        }
        return OutcomeCounts(
            basePasses: basePasses,
            editedPasses: editedPasses,
            improved: improved,
            regressed: regressed,
            uniqueItemCount: items.count
        )
    }

    private static func computeUnclusteredSE(samples: [PairedScoreSample], meanDelta: Double) -> Double {
        let n = samples.count
        guard n > 1 else { return 0.0 }
        var sumSq = 0.0
        for sample in samples {
            let diff = pairDelta(sample) - meanDelta
            sumSq += diff * diff
        }
        let variance = max(0.0, sumSq) / Double(n - 1)
        return Foundation.sqrt(variance / Double(n))
    }

    private static func computeClusteredSE(
        samples: [PairedScoreSample],
        meanDelta: Double,
        fallback: Double
    ) -> Double {
        let n = samples.count
        guard n > 1 else { return 0.0 }
        var centeredSums: [String: Double] = [:]
        centeredSums.reserveCapacity(n)
        for sample in samples {
            centeredSums[sample.itemId, default: 0.0] += pairDelta(sample) - meanDelta
        }
        let clusterCount = centeredSums.count
        guard clusterCount > 1 else { return fallback }
        var sumClusterSq = 0.0
        for clusterSum in centeredSums.values {
            sumClusterSq += clusterSum * clusterSum
        }
        let nDouble = Double(n)
        let scale = Double(clusterCount) / Double(clusterCount - 1)
        let variance = scale * sumClusterSq / (nDouble * nDouble)
        return Foundation.sqrt(max(0.0, variance))
    }
}

public enum SelfRewriteGateVerdict: Sendable, Codable, Equatable {
    case go
    case noGo(reasons: [String])
    case insufficientSamples

    public var isGo: Bool {
        switch self {
        case .go: true
        case .noGo, .insufficientSamples: false
        }
    }

    public var label: String {
        switch self {
        case .go: "GO"
        case .noGo: "NO-GO"
        case .insufficientSamples: "INSUFFICIENT"
        }
    }
}

public struct SelfRewriteGatePolicy: Sendable, Codable, Equatable {
    public let minDelta: Double
    public let maxPValue: Double
    public let minPairs: Int
    public let requirePositiveLowerBound: Bool

    public init(
        minDelta: Double = 0.0,
        maxPValue: Double = 0.05,
        minPairs: Int = 200,
        requirePositiveLowerBound: Bool = true
    ) {
        self.minDelta = minDelta.isFinite ? minDelta : 0.0
        self.maxPValue = maxPValue.isFinite ? min(1.0, max(0.0, maxPValue)) : 0.05
        self.minPairs = max(1, minPairs)
        self.requirePositiveLowerBound = requirePositiveLowerBound
    }

    public func evaluate(_ summary: PairedDeltaSummary) -> SelfRewriteGateVerdict {
        if summary.totalPairs < minPairs {
            return .insufficientSamples
        }
        guard summary.deltaHat.isFinite, summary.standardError.isFinite, summary.mcNemarPValue.isFinite else {
            return .noGo(reasons: ["paired summary contains non-finite statistics"])
        }
        let locale = Locale(identifier: "en_US_POSIX")
        var reasons: [String] = []
        if summary.deltaHat < minDelta {
            reasons.append(String(format: "deltaHat %.4f < minDelta %.4f", locale: locale, summary.deltaHat, minDelta))
        } else if summary.deltaHat <= 0.0 {
            reasons.append(String(format: "deltaHat %.4f is not positive", locale: locale, summary.deltaHat))
        }
        if summary.mcNemarPValue > maxPValue {
            reasons.append(String(format: "McNemar p=%.4g > maxPValue %.4g", locale: locale, summary.mcNemarPValue, maxPValue))
        }
        if requirePositiveLowerBound && summary.lowerBound95 <= 0.0 {
            reasons.append(String(format: "95%% CI lower bound %.4f <= 0", locale: locale, summary.lowerBound95))
        }
        return reasons.isEmpty ? .go : .noGo(reasons: reasons)
    }
}

public enum SelfRewriteSessionOutcome: Sendable, Codable, Equatable {
    case submitted(rationale: String)
    case withdrawn(rationale: String)
    case exhausted(reason: String)

    public init(phase: EditSessionPhase) {
        switch phase {
        case .submitted(let rationale, _):
            self = .submitted(rationale: rationale)
        case .withdrawn(let rationale):
            self = .withdrawn(rationale: rationale)
        case .exhausted(let reason):
            self = .exhausted(reason: reason)
        case .running:
            self = .exhausted(reason: "session ended while still running")
        }
    }

    public var label: String {
        switch self {
        case .submitted: "submitted"
        case .withdrawn: "withdrawn"
        case .exhausted: "exhausted"
        }
    }
}

public struct SelfRewriteChainLedger: Sendable, Codable, Equatable {
    public struct SessionRecord: Sendable, Codable, Equatable {
        public let sessionIndex: Int
        public let outcome: SelfRewriteSessionOutcome
        public let pairedSummary: PairedDeltaSummary?
        public let gateVerdict: SelfRewriteGateVerdict?
        public let opCount: Int
        public let adapterVersionAfter: Int

        public var accepted: Bool {
            if case .submitted = outcome, gateVerdict == .go { return true }
            return false
        }

        public init(
            sessionIndex: Int,
            outcome: SelfRewriteSessionOutcome,
            pairedSummary: PairedDeltaSummary?,
            gateVerdict: SelfRewriteGateVerdict?,
            opCount: Int,
            adapterVersionAfter: Int
        ) {
            self.sessionIndex = sessionIndex
            self.outcome = outcome
            self.pairedSummary = pairedSummary
            self.gateVerdict = gateVerdict
            self.opCount = max(0, opCount)
            self.adapterVersionAfter = max(0, adapterVersionAfter)
        }
    }

    public private(set) var sessions: [SessionRecord] = []
    public private(set) var acceptedSessionIndices: [Int] = []
    public private(set) var withdrawnSessionIndices: [Int] = []
    public private(set) var cumulativeDelta: Double = 0.0
    public private(set) var activeAdapterVersion: Int = 0

    public init() {}

    public var rejectedSessionIndices: [Int] {
        var rejected: [Int] = []
        for record in sessions {
            if case .submitted = record.outcome, !record.accepted {
                rejected.append(record.sessionIndex)
            }
        }
        return rejected
    }

    public var consecutiveWithdrawals: Int {
        var streak = 0
        for record in sessions.reversed() {
            guard case .withdrawn = record.outcome else { break }
            streak += 1
        }
        return streak
    }

    @discardableResult
    public mutating func record(
        sessionIndex: Int,
        outcome: SelfRewriteSessionOutcome,
        pairedSummary: PairedDeltaSummary?,
        gatePolicy: SelfRewriteGatePolicy,
        opCount: Int
    ) -> Bool {
        let verdict: SelfRewriteGateVerdict?
        switch outcome {
        case .submitted:
            verdict = pairedSummary.map { gatePolicy.evaluate($0) } ?? .insufficientSamples
        case .withdrawn, .exhausted:
            verdict = pairedSummary.map { gatePolicy.evaluate($0) }
        }

        let isAccepted: Bool
        if case .submitted = outcome, verdict == .go, let summary = pairedSummary {
            activeAdapterVersion += 1
            acceptedSessionIndices.append(sessionIndex)
            cumulativeDelta += summary.deltaHat
            isAccepted = true
        } else {
            if case .withdrawn = outcome {
                withdrawnSessionIndices.append(sessionIndex)
            }
            isAccepted = false
        }

        sessions.append(SessionRecord(
            sessionIndex: sessionIndex,
            outcome: outcome,
            pairedSummary: pairedSummary,
            gateVerdict: verdict,
            opCount: opCount,
            adapterVersionAfter: activeAdapterVersion
        ))
        return isAccepted
    }
}

extension SelfRewriteChainLedger {
    public func markdownSummary() -> String {
        let locale = Locale(identifier: "en_US_POSIX")
        var lines = [
            "| Session | Outcome | Pairs (b/c) | Base | Edited | Delta ± SE | McNemar p | Gate | Ops | Adapter v |",
            "|---:|---|---|---:|---:|---:|---:|---|---:|---:|",
        ]
        for entry in sessions {
            lines.append(Self.formatRow(entry, locale: locale))
        }
        let deltaPct = String(format: "%+.2f%%", locale: locale, cumulativeDelta * 100.0)
        lines.append("")
        lines.append(
            "Campaign Summary: \(acceptedSessionIndices.count)/\(sessions.count) accepted, "
                + "\(withdrawnSessionIndices.count) withdrawn, "
                + "cumulative delta \(deltaPct), active adapter v\(activeAdapterVersion)"
        )
        return lines.joined(separator: "\n")
    }

    private static func formatRow(_ entry: SessionRecord, locale: Locale) -> String {
        let pairsCell: String
        let baseCell: String
        let editedCell: String
        let deltaCell: String
        let pCell: String
        if let summary = entry.pairedSummary {
            pairsCell = "\(summary.totalPairs) (\(summary.improvedPairs)/\(summary.regressedPairs))"
            baseCell = String(format: "%.1f%%", locale: locale, summary.baseRate * 100.0)
            editedCell = String(format: "%.1f%%", locale: locale, summary.editedRate * 100.0)
            deltaCell = String(
                format: "%+.2f%% ± %.2f%%",
                locale: locale,
                summary.deltaHat * 100.0,
                summary.standardError * 100.0
            )
            pCell = formatPValue(summary.mcNemarPValue, locale: locale)
        } else {
            pairsCell = "—"
            baseCell = "—"
            editedCell = "—"
            deltaCell = "—"
            pCell = "—"
        }
        let gateCell = entry.gateVerdict?.label ?? "—"
        return "| \(entry.sessionIndex) | \(entry.outcome.label) | \(pairsCell) | \(baseCell) | "
            + "\(editedCell) | \(deltaCell) | \(pCell) | \(gateCell) | \(entry.opCount) | v\(entry.adapterVersionAfter) |"
    }

    private static func formatPValue(_ value: Double, locale: Locale) -> String {
        if value < 0.001 && value > 0.0 {
            return String(format: "%.2e", locale: locale, value)
        }
        return String(format: "%.4f", locale: locale, value)
    }
}
