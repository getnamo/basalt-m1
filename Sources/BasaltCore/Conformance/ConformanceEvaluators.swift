import Foundation

enum ConformanceMarkdownRenderer {
    static func render(_ report: ConformanceReport) -> String {
        let s = report.scorecard
        let verdict = report.passed ? "PASS" : "FAIL"
        var lines = [
            "# Basalt Day-0 Conformance Scorecard",
            "",
            "- **Status**: \(verdict) (exit code `\(report.exitCode.rawValue)` `\(report.exitCode.label)`)",
            "- **Model**: `\(s.identity.modelId)`",
            "- **Artifact**: `\(s.identity.artifactPath)`",
            "- **Hardware**: \(s.identity.hardwareChip)",
            "- **BSLT**: v\(s.bslt.version), pageSize=\(s.bslt.pageSize), tensors=\(s.bslt.tensorCount), signed=\(s.bslt.signed)",
            "",
            "## Sub-Gates",
            "",
            "| Gate | Status | Exit Code | Detail |",
            "|---|---|---:|---|",
        ]
        for g in report.gates {
            let status = g.passed ? "PASS" : "FAIL"
            lines.append("| \(g.name) | \(status) | \(g.exitCode.rawValue) | \(escapeCell(g.detail)) |")
        }
        lines += renderTiers(s.contextTiers)
        lines += renderAccuracyAndEnergy(s)
        if !report.failures.isEmpty {
            lines.append("")
            lines.append("## Failures")
            lines.append("")
            for failure in report.failures {
                lines.append("- \(failure)")
            }
        }
        return lines.joined(separator: "\n") + "\n"
    }

    private static func renderTiers(_ tiers: [ConformanceContextTierMetrics]) -> [String] {
        var lines = [
            "",
            "## Context Tiers",
            "",
            "| Tier | Context | Prefill (tok/s) | Decode (tok/s) | TTFT (ms) | ITL (ms) | Peak UMA (MB) | Swap Delta (MB) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for t in tiers {
            let row = String(
                format: "| %@ | %d | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f |",
                t.tier, t.contextTokens, t.prefillTokPerSec, t.decodeTokPerSec,
                t.ttftMs, t.itlMs, t.peakUMAMB, t.swapDeltaMB
            )
            lines.append(row)
        }
        return lines
    }

    private static func renderAccuracyAndEnergy(_ s: ConformanceScorecard) -> [String] {
        let energyText = s.energy.joulesPerToken.map { String(format: "%.4f J/tok", $0) } ?? "null"
        var lines = [
            "",
            "## Accuracy & Telemetry",
            "",
            String(format: "- **SQNR**: %.4f dB", s.accuracy.sqnrDb),
            String(format: "- **KL Divergence**: %.6f", s.accuracy.klDivergence),
            String(format: "- **Max |Logit Delta|**: %.6f", s.accuracy.maxAbsLogitDelta),
            "- **Energy**: \(energyText) (`\(s.energy.status.rawValue)`)",
            "- **KV Regime Transitions**: \(s.invariants.kvRegimeTransitions)",
        ]
        if let bpb = s.invariants.canonicalBPB {
            lines.append(String(format: "- **Canonical BPB**: %.6f", bpb))
        }
        if let gain = s.invariants.causalityGain {
            lines.append(String(format: "- **Causality Gain**: %.6f", gain))
        }
        if let delta = s.invariants.packedIsolationDelta {
            lines.append(String(format: "- **Packed Isolation Delta**: %.6f", delta))
        }
        return lines
    }

    private static func escapeCell(_ text: String) -> String {
        text.replacingOccurrences(of: "|", with: "\\|").replacingOccurrences(of: "\n", with: " ")
    }
}

public enum ConformanceAccuracyEvaluator: Sendable {
    public static func evaluate(
        reference: [Double],
        candidate: [Double],
        thresholds: ConformanceThresholds = ConformanceThresholds()
    ) -> (metrics: ConformanceAccuracyMetrics, passed: Bool, detail: String) {
        evaluateBatch(referenceRows: [reference], candidateRows: [candidate], thresholds: thresholds)
    }

    public static func evaluateBatch(
        referenceRows: [[Double]],
        candidateRows: [[Double]],
        thresholds: ConformanceThresholds = ConformanceThresholds()
    ) -> (metrics: ConformanceAccuracyMetrics, passed: Bool, detail: String) {
        guard !referenceRows.isEmpty, referenceRows.count == candidateRows.count else {
            let empty = ConformanceAccuracyMetrics(sqnrDb: 0, klDivergence: 999.0, maxAbsLogitDelta: 999.0, sampleCount: 0)
            return (empty, false, "reference and candidate logit row counts differ or are empty")
        }
        var sigSum = 0.0
        var noiseSum = 0.0
        var klSum = 0.0
        var maxDelta = 0.0
        var elemCount = 0
        for (ref, cand) in zip(referenceRows, candidateRows) {
            guard !ref.isEmpty, ref.count == cand.count else {
                let bad = ConformanceAccuracyMetrics(sqnrDb: 0, klDivergence: 999.0, maxAbsLogitDelta: 999.0, sampleCount: 0)
                return (bad, false, "logit row dimensions mismatch")
            }
            guard ref.allSatisfy(\.isFinite), cand.allSatisfy(\.isFinite) else {
                let bad = ConformanceAccuracyMetrics(sqnrDb: 0, klDivergence: 999.0, maxAbsLogitDelta: 999.0, sampleCount: 0)
                return (bad, false, "non-finite logits encountered")
            }
            let rowStats = accumulateRow(ref: ref, cand: cand)
            sigSum += rowStats.sig
            noiseSum += rowStats.noise
            klSum += rowStats.kl
            maxDelta = max(maxDelta, rowStats.maxDelta)
            elemCount += ref.count
        }
        let sigMean = sigSum / Double(max(1, elemCount))
        let noiseMean = max(noiseSum / Double(max(1, elemCount)), 1e-12)
        let sqnr = sigMean > 0 ? 10.0 * Foundation.log10(sigMean / noiseMean) : (maxDelta == 0 ? 120.0 : 0.0)
        let klMean = max(0.0, klSum / Double(referenceRows.count))
        let metrics = ConformanceAccuracyMetrics(
            sqnrDb: sqnr,
            klDivergence: klMean,
            maxAbsLogitDelta: maxDelta,
            sampleCount: referenceRows.count
        )
        let check = evaluateMetrics(metrics, thresholds: thresholds)
        return (metrics, check.passed, check.detail)
    }

    public static func evaluateMetrics(
        _ metrics: ConformanceAccuracyMetrics,
        thresholds: ConformanceThresholds = ConformanceThresholds()
    ) -> (passed: Bool, detail: String) {
        guard metrics.sqnrDb.isFinite, metrics.klDivergence.isFinite, metrics.maxAbsLogitDelta.isFinite else {
            return (false, "accuracy metrics contain non-finite values")
        }
        var violations: [String] = []
        if metrics.sqnrDb < thresholds.minSqnrDb {
            violations.append(String(format: "sqnr %.2f < %.2f dB", metrics.sqnrDb, thresholds.minSqnrDb))
        }
        if metrics.klDivergence > thresholds.maxKlDivergence {
            violations.append(String(format: "kl %.6f > %.6f", metrics.klDivergence, thresholds.maxKlDivergence))
        }
        if metrics.maxAbsLogitDelta > thresholds.maxAbsLogitDelta {
            violations.append(String(format: "max_delta %.6f > %.6f", metrics.maxAbsLogitDelta, thresholds.maxAbsLogitDelta))
        }
        if violations.isEmpty {
            let ok = String(format: "sqnr=%.2fdB kl=%.6f max_delta=%.6f", metrics.sqnrDb, metrics.klDivergence, metrics.maxAbsLogitDelta)
            return (true, ok)
        }
        return (false, violations.joined(separator: "; "))
    }

    private static func accumulateRow(
        ref: [Double],
        cand: [Double]
    ) -> (sig: Double, noise: Double, kl: Double, maxDelta: Double) {
        let logP = logSoftmax(ref)
        let logQ = logSoftmax(cand)
        var sig = 0.0
        var noise = 0.0
        var kl = 0.0
        var maxDelta = 0.0
        for idx in ref.indices {
            let r = ref[idx]
            let c = cand[idx]
            let diff = r - c
            sig += r * r
            noise += diff * diff
            maxDelta = max(maxDelta, abs(diff))
            let p = Foundation.exp(logP[idx])
            if p > 0 { kl += p * (logP[idx] - logQ[idx]) }
        }
        return (sig, noise, max(0.0, kl), maxDelta)
    }

    private static func logSoftmax(_ values: [Double]) -> [Double] {
        let maxVal = values.max() ?? 0.0
        var sumExp = 0.0
        for v in values { sumExp += Foundation.exp(v - maxVal) }
        let lse = maxVal + Foundation.log(max(sumExp, 1e-30))
        return values.map { $0 - lse }
    }
}

public enum ConformanceKVStabilityEvaluator: Sendable {
    public static func evaluate(
        config: AdaptiveKVSchedulerConfig = .init(),
        contextTiers: [ConformanceContextTierMetrics] = [],
        maxSwapDeltaMB: Double = 64.0
    ) -> (passed: Bool, transitions: Int, detail: String) {
        guard config.nominalPrefillChunkFraction > 0,
              config.elevatedPrefillChunkFraction <= config.nominalPrefillChunkFraction,
              config.criticalPrefillChunkFraction <= config.elevatedPrefillChunkFraction else {
            return (false, 0, "AdaptiveKVSchedulerConfig chunk fractions are not monotone")
        }
        var state = AdaptiveKVSchedulerState(config: config, initialTimestampNs: 0)
        let cooldown = config.stepDownCooldownNs
        _ = state.reduce(event: .sample(thermal: .fair, pressure: .normal, atNs: 1_000_000_000))
        guard state.regime == .elevated else {
            return (false, Int(state.transitionCount), "scheduler failed to escalate to elevated under fair thermal")
        }
        _ = state.reduce(event: .sample(thermal: .critical, pressure: .critical, atNs: 2_000_000_000))
        guard state.regime == .critical,
              state.directive.isSpeculativeSuspended,
              state.directive.evictColdToNVMeL2,
              state.directive.paceCommandSubmissions else {
            return (false, Int(state.transitionCount), "scheduler failed critical defensive posture")
        }
        _ = state.reduce(event: .sample(thermal: .nominal, pressure: .normal, atNs: 3_000_000_000))
        if cooldown > 0 && state.regime != .critical {
            return (false, Int(state.transitionCount), "scheduler stepped down before cooldown elapsed")
        }
        _ = state.reduce(event: .tick(atNs: 3_000_000_000 &+ cooldown))
        _ = state.reduce(event: .tick(atNs: 3_000_000_000 &+ (cooldown &* 2)))
        guard state.regime == .nominal, state.escalationCount >= 2, state.recoveryCount >= 1 else {
            return (false, Int(state.transitionCount), "scheduler failed monotone cooldown recovery to nominal")
        }
        for tier in contextTiers {
            guard tier.swapDeltaMB.isFinite, tier.swapDeltaMB >= 0, tier.swapDeltaMB <= maxSwapDeltaMB else {
                return (false, Int(state.transitionCount), "tier \(tier.tier) swapDeltaMB \(tier.swapDeltaMB) exceeds \(maxSwapDeltaMB) MB")
            }
        }
        return (true, Int(state.transitionCount), "monotone escalation/recovery verified (\(state.transitionCount) transitions)")
    }
}

public struct ConformanceInvariantProbe: Sendable, Equatable {
    public let documentScores: [BPBMath.DocumentScore]
    public let isolatedPrefixBPB: Double
    public let prefixWithFutureBPB: Double
    public let isolatedBPB: Double
    public let packedBPB: Double
    public var cuSeqlens: [Int] = [0, 8, 16]
    public var maxLogitDiff: Double = 0.0

    public init(
        documentScores: [BPBMath.DocumentScore],
        isolatedPrefixBPB: Double,
        prefixWithFutureBPB: Double,
        isolatedBPB: Double,
        packedBPB: Double
    ) {
        self.documentScores = documentScores
        self.isolatedPrefixBPB = isolatedPrefixBPB
        self.prefixWithFutureBPB = prefixWithFutureBPB
        self.isolatedBPB = isolatedBPB
        self.packedBPB = packedBPB
    }
}

public enum ConformanceInvariantEvaluator: Sendable {
    public static func evaluate(
        probe: ConformanceInvariantProbe,
        maxBpbGain: Double = CausalityIsolationEvaluator.maxBpbGain
    ) throws(BasaltError) -> (canonicalBPB: Double, causality: VerifyCausalityResult, packed: VerifyPackedIsolationResult) {
        let canonicalBPB = try BPBMath.byteWeightedBPB(documents: probe.documentScores)
        let causality = try CausalityIsolationEvaluator.evaluateCausality(
            isolatedPrefixBPB: probe.isolatedPrefixBPB,
            prefixWithFutureBPB: probe.prefixWithFutureBPB,
            maxGain: maxBpbGain,
            maxLogitDiff: probe.maxLogitDiff
        )
        let packed = try CausalityIsolationEvaluator.evaluatePackedIsolation(
            isolatedBPB: probe.isolatedBPB,
            packedBPB: probe.packedBPB,
            cuSeqlens: probe.cuSeqlens,
            maxGain: maxBpbGain
        )
        return (canonicalBPB, causality, packed)
    }
}
