import Foundation

public enum QuantizationParetoMethod: String, Sendable, Codable, Equatable, CaseIterable, Hashable {
    case bf16 = "bf16"
    case affineRTN = "affine_rtn"
    case mxfp4 = "mxfp4"
    case nvfp4 = "nvfp4"
    case nf4 = "nf4"
    case sinq = "sinq"
    case macaqHadamard = "macaq_hadamard"
    case macaqProcrustes = "macaq_procrustes"
    case flatQuant = "flatquant"
    case macaqLV = "macaq_lv"
    case macaqVQ = "macaq_vq"
    case pvTuning = "pv_tuning"
    case hybridMoE = "hybrid_moe"

    public var displayName: String {
        switch self {
        case .bf16: "BF16"
        case .affineRTN: "Affine RTN"
        case .mxfp4: "MXFP4"
        case .nvfp4: "NVFP4"
        case .nf4: "NF4"
        case .sinq: "SINQ"
        case .macaqHadamard: "MACaQ-Hadamard"
        case .macaqProcrustes: "MACaQ-Procrustes"
        case .flatQuant: "FlatQuant"
        case .macaqLV: "MACaQ-LV"
        case .macaqVQ: "MACaQ-VQ"
        case .pvTuning: "PV-Tuning"
        case .hybridMoE: "Hybrid-MoE"
        }
    }

    public var family: String {
        switch self {
        case .bf16: "baseline"
        case .affineRTN: "rtn"
        case .mxfp4, .nvfp4: "microscaling"
        case .nf4, .macaqLV: "nonuniform_lut"
        case .sinq, .macaqHadamard, .macaqProcrustes, .flatQuant: "calibrated_rotation"
        case .macaqVQ: "vector_codebook"
        case .pvTuning: "subspace_finetuned"
        case .hybridMoE: "moe_budgeted"
        }
    }
}

public enum ParetoModelArchetype: String, Sendable, Codable, Equatable, CaseIterable, Hashable {
    case dense = "dense"
    case hybridRecurrent = "hybrid_recurrent"
    case sparseMoEPLE = "sparse_moe_ple"
    case visionMultimodal = "vision_multimodal"

    public var displayName: String {
        switch self {
        case .dense: "Dense"
        case .hybridRecurrent: "Hybrid-Recurrent"
        case .sparseMoEPLE: "Sparse-MoE+PLE"
        case .visionMultimodal: "Vision-Multimodal"
        }
    }
}

public enum ParetoQualityObjective: String, Sendable, Codable, Equatable, CaseIterable {
    case wikiTextPPL = "wikitext_ppl"
    case logitKLDivergence = "logit_kl_divergence"
    case wikiTextPPLAndKL = "wikitext_ppl_and_kl"
}

public struct ParetoSampleIdentity: Sendable, Codable, Equatable {
    public let modelID: String
    public let archetype: ParetoModelArchetype
    public let method: QuantizationParetoMethod
    public let timestampISO8601: String

    public init(
        modelID: String, archetype: ParetoModelArchetype, method: QuantizationParetoMethod,
        timestampISO8601: String = "2026-12-09T00:00:00Z"
    ) {
        (self.modelID, self.archetype, self.method, self.timestampISO8601) = (modelID, archetype, method, timestampISO8601)
    }
}

public struct ParetoMemoryMetrics: Sendable, Codable, Equatable {
    public let effectiveBPW: Double
    public let residentRAMGiB: Double
    public let ssdStreamedGB: Double
    public let peakRSSGiB: Double
    public let vmCompressions: Int
    public let vmSwapouts: Int

    public init(
        effectiveBPW: Double, residentRAMGiB: Double, ssdStreamedGB: Double,
        peakRSSGiB: Double, vmCompressions: Int = 0, vmSwapouts: Int = 0
    ) {
        (self.effectiveBPW, self.residentRAMGiB, self.ssdStreamedGB) = (effectiveBPW, residentRAMGiB, ssdStreamedGB)
        (self.peakRSSGiB, self.vmCompressions, self.vmSwapouts) = (peakRSSGiB, vmCompressions, vmSwapouts)
    }
}

public struct ParetoQualityMetrics: Sendable, Codable, Equatable {
    public let weightSQNRdB: Double
    public let wikiTextPPL: Double
    public let bpb: Double
    public let logitKLDivergence: Double
    public let top1Agreement: Double
    public let passkeyRetention: Double

    public init(
        weightSQNRdB: Double, wikiTextPPL: Double, bpb: Double,
        logitKLDivergence: Double, top1Agreement: Double, passkeyRetention: Double
    ) {
        (self.weightSQNRdB, self.wikiTextPPL, self.bpb) = (weightSQNRdB, wikiTextPPL, bpb)
        (self.logitKLDivergence, self.top1Agreement, self.passkeyRetention) = (logitKLDivergence, top1Agreement, passkeyRetention)
    }
}

public struct ParetoThroughputMetrics: Sendable, Codable, Equatable {
    public let decodeTokPerSec: Double
    public let prefillTokPerSec: Double
    public let ttftMs: Double
    public let mbuPercent: Double

    public init(decodeTokPerSec: Double, prefillTokPerSec: Double, ttftMs: Double, mbuPercent: Double) {
        (self.decodeTokPerSec, self.prefillTokPerSec, self.ttftMs, self.mbuPercent) = (decodeTokPerSec, prefillTokPerSec, ttftMs, mbuPercent)
    }
}

public struct QuantizationParetoSample: Sendable, Codable, Equatable {
    public let modelID: String
    public let archetype: ParetoModelArchetype
    public let method: QuantizationParetoMethod
    public let effectiveBPW: Double
    public let residentRAMGiB: Double
    public let ssdStreamedGB: Double
    public let peakRSSGiB: Double
    public let vmCompressions: Int
    public let vmSwapouts: Int
    public let weightSQNRdB: Double
    public let wikiTextPPL: Double
    public let bpb: Double
    public let logitKLDivergence: Double
    public let top1Agreement: Double
    public let passkeyRetention: Double
    public let decodeTokPerSec: Double
    public let prefillTokPerSec: Double
    public let ttftMs: Double
    public let mbuPercent: Double
    public let timestampISO8601: String

    public init(
        identity: ParetoSampleIdentity, memory: ParetoMemoryMetrics,
        quality: ParetoQualityMetrics, throughput: ParetoThroughputMetrics
    ) {
        (self.modelID, self.archetype, self.method, self.timestampISO8601) = (
            identity.modelID, identity.archetype, identity.method, identity.timestampISO8601
        )
        (self.effectiveBPW, self.residentRAMGiB, self.ssdStreamedGB) = (
            memory.effectiveBPW, memory.residentRAMGiB, memory.ssdStreamedGB
        )
        (self.peakRSSGiB, self.vmCompressions, self.vmSwapouts) = (
            memory.peakRSSGiB, memory.vmCompressions, memory.vmSwapouts
        )
        (self.weightSQNRdB, self.wikiTextPPL, self.bpb) = (
            quality.weightSQNRdB, quality.wikiTextPPL, quality.bpb
        )
        (self.logitKLDivergence, self.top1Agreement, self.passkeyRetention) = (
            quality.logitKLDivergence, quality.top1Agreement, quality.passkeyRetention
        )
        (self.decodeTokPerSec, self.prefillTokPerSec, self.ttftMs, self.mbuPercent) = (
            throughput.decodeTokPerSec, throughput.prefillTokPerSec, throughput.ttftMs, throughput.mbuPercent
        )
    }

    public var passesZeroSwap: Bool { vmCompressions == 0 && vmSwapouts == 0 }

    enum CodingKeys: String, CodingKey {
        case archetype, method, bpb
        case modelID = "model_id"
        case effectiveBPW = "effective_bpw"
        case residentRAMGiB = "resident_ram_gib"
        case ssdStreamedGB = "ssd_streamed_gb"
        case peakRSSGiB = "peak_rss_gib"
        case vmCompressions = "vm_compressions"
        case vmSwapouts = "vm_swapouts"
        case weightSQNRdB = "weight_sqnr_db"
        case wikiTextPPL = "wikitext_ppl"
        case logitKLDivergence = "logit_kl_divergence"
        case top1Agreement = "top1_agreement"
        case passkeyRetention = "passkey_retention"
        case decodeTokPerSec = "decode_tok_per_sec"
        case prefillTokPerSec = "prefill_tok_per_sec"
        case ttftMs = "ttft_ms"
        case mbuPercent = "mbu_percent"
        case timestampISO8601 = "timestamp_iso8601"
    }
}

public struct ParetoArchetypeChartGroup: Sendable, Codable, Equatable {
    public let archetype: ParetoModelArchetype
    public let displayName: String
    public let totalSamples: Int
    public let admissibleSamples: Int
    public let frontier: [QuantizationParetoSample]
    public let samples: [QuantizationParetoSample]

    public init(
        archetype: ParetoModelArchetype, totalSamples: Int, admissibleSamples: Int,
        frontier: [QuantizationParetoSample], samples: [QuantizationParetoSample]
    ) {
        (self.archetype, self.displayName) = (archetype, archetype.displayName)
        (self.totalSamples, self.admissibleSamples) = (totalSamples, admissibleSamples)
        (self.frontier, self.samples) = (frontier, samples)
    }

    enum CodingKeys: String, CodingKey {
        case archetype, frontier, samples
        case displayName = "display_name"
        case totalSamples = "total_samples"
        case admissibleSamples = "admissible_samples"
    }
}

public struct ParetoSiteChartPayload: Sendable, Codable, Equatable {
    public let schemaVersion: Int
    public let studyID: String
    public let hardware: String
    public let zeroSwapRequired: Bool
    public let archetypes: [ParetoArchetypeChartGroup]

    public init(
        schemaVersion: Int = 1, studyID: String = "apple-silicon-quantization-pareto-2026",
        hardware: String, zeroSwapRequired: Bool = true, archetypes: [ParetoArchetypeChartGroup]
    ) {
        (self.schemaVersion, self.studyID, self.hardware) = (schemaVersion, studyID, hardware)
        (self.zeroSwapRequired, self.archetypes) = (zeroSwapRequired, archetypes)
    }

    enum CodingKeys: String, CodingKey {
        case hardware, archetypes
        case schemaVersion = "schema_version"
        case studyID = "study_id"
        case zeroSwapRequired = "zero_swap_required"
    }
}

public enum QuantizationParetoAnalyzer {
    public static func passesZeroSwap(_ sample: QuantizationParetoSample) -> Bool {
        sample.vmCompressions == 0 && sample.vmSwapouts == 0
    }

    public static func isFiniteAndValid(_ sample: QuantizationParetoSample) -> Bool {
        let stringsOK = [sample.modelID, sample.timestampISO8601].allSatisfy {
            !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        }
        let doubles: [Double] = [
            sample.effectiveBPW, sample.residentRAMGiB, sample.ssdStreamedGB, sample.peakRSSGiB,
            sample.weightSQNRdB, sample.wikiTextPPL, sample.bpb, sample.logitKLDivergence,
            sample.top1Agreement, sample.passkeyRetention, sample.decodeTokPerSec,
            sample.prefillTokPerSec, sample.ttftMs, sample.mbuPercent,
        ]
        guard stringsOK, doubles.allSatisfy(\.isFinite) else { return false }
        let bounds: [Bool] = [
            sample.effectiveBPW > 0, sample.residentRAMGiB >= 0, sample.ssdStreamedGB >= 0,
            sample.peakRSSGiB >= 0, sample.vmCompressions >= 0, sample.vmSwapouts >= 0,
            sample.wikiTextPPL > 0, sample.bpb >= 0, sample.logitKLDivergence >= 0,
            (0.0 ... 1.0).contains(sample.top1Agreement),
            (0.0 ... 1.0).contains(sample.passkeyRetention),
            sample.decodeTokPerSec > 0, sample.prefillTokPerSec >= 0,
            sample.ttftMs >= 0, (0.0 ... 100.0).contains(sample.mbuPercent),
        ]
        return bounds.allSatisfy(\.self)
    }

    public static func isAdmissible(_ sample: QuantizationParetoSample) -> Bool {
        isFiniteAndValid(sample) && passesZeroSwap(sample)
    }

    public static func validateSample(_ sample: QuantizationParetoSample) throws(BasaltError) {
        guard isFiniteAndValid(sample) else {
            throw .invalidRequestStructure(
                details: "quant pareto: sample '\(sample.modelID)' (\(sample.method.rawValue)) contains non-finite or out-of-range metrics"
            )
        }
        guard passesZeroSwap(sample) else {
            throw .invalidRequestStructure(
                details: "quant pareto: zero-swap watchdog failed for '\(sample.modelID)' (compressions=\(sample.vmCompressions), swapouts=\(sample.vmSwapouts))"
            )
        }
    }

    public static func admissibleSamples(
        from samples: [QuantizationParetoSample],
        archetype: ParetoModelArchetype? = nil
    ) -> [QuantizationParetoSample] {
        canonicalSort(samples.filter { isAdmissible($0) && (archetype == nil || $0.archetype == archetype) })
    }

    public static func paretoFrontier(
        samples: [QuantizationParetoSample],
        archetype: ParetoModelArchetype,
        objective: ParetoQualityObjective = .wikiTextPPLAndKL
    ) -> [QuantizationParetoSample] {
        let pool = admissibleSamples(from: samples, archetype: archetype)
        let kept = pool.enumerated().filter { idx, candidate in
            !pool.enumerated().contains { otherIdx, other in
                otherIdx != idx && dominates(other, candidate, objective: objective)
            }
        }.map(\.element)
        return canonicalSort(kept)
    }

    public static func paretoFrontiersByArchetype(
        samples: [QuantizationParetoSample],
        objective: ParetoQualityObjective = .wikiTextPPLAndKL
    ) -> [ParetoModelArchetype: [QuantizationParetoSample]] {
        var result: [ParetoModelArchetype: [QuantizationParetoSample]] = [:]
        for archetype in ParetoModelArchetype.allCases {
            result[archetype] = paretoFrontier(samples: samples, archetype: archetype, objective: objective)
        }
        return result
    }

    public static func dominates(
        _ a: QuantizationParetoSample,
        _ b: QuantizationParetoSample,
        objective: ParetoQualityObjective = .wikiTextPPLAndKL
    ) -> Bool {
        guard isAdmissible(a), isAdmissible(b) else { return false }
        let av = objectiveVector(a, objective: objective)
        let bv = objectiveVector(b, objective: objective)
        return zip(av, bv).allSatisfy(<=) && zip(av, bv).contains(where: <)
    }

    private static func objectiveVector(
        _ s: QuantizationParetoSample,
        objective: ParetoQualityObjective
    ) -> [Double] {
        switch objective {
        case .wikiTextPPL: [s.effectiveBPW, s.wikiTextPPL, -s.decodeTokPerSec]
        case .logitKLDivergence: [s.effectiveBPW, s.logitKLDivergence, -s.decodeTokPerSec]
        case .wikiTextPPLAndKL: [s.effectiveBPW, s.wikiTextPPL, s.logitKLDivergence, -s.decodeTokPerSec]
        }
    }

    public static func canonicalSort(_ samples: [QuantizationParetoSample]) -> [QuantizationParetoSample] {
        samples.sorted { lhs, rhs in
            if lhs.archetype.rawValue != rhs.archetype.rawValue { return lhs.archetype.rawValue < rhs.archetype.rawValue }
            if lhs.effectiveBPW != rhs.effectiveBPW { return lhs.effectiveBPW < rhs.effectiveBPW }
            if lhs.wikiTextPPL != rhs.wikiTextPPL { return lhs.wikiTextPPL < rhs.wikiTextPPL }
            if lhs.logitKLDivergence != rhs.logitKLDivergence { return lhs.logitKLDivergence < rhs.logitKLDivergence }
            if lhs.decodeTokPerSec != rhs.decodeTokPerSec { return lhs.decodeTokPerSec > rhs.decodeTokPerSec }
            if lhs.modelID != rhs.modelID { return lhs.modelID < rhs.modelID }
            if lhs.method.rawValue != rhs.method.rawValue { return lhs.method.rawValue < rhs.method.rawValue }
            return lhs.timestampISO8601 < rhs.timestampISO8601
        }
    }
}

extension QuantizationParetoAnalyzer {
    public static func renderJSONL(_ samples: [QuantizationParetoSample]) throws(BasaltError) -> String {
        let sorted = canonicalSort(samples.filter(isFiniteAndValid))
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        var lines: [String] = []
        lines.reserveCapacity(sorted.count)
        for sample in sorted {
            do {
                lines.append(String(decoding: try encoder.encode(sample), as: UTF8.self))
            } catch {
                throw .invalidRequestStructure(details: "quant pareto: failed to encode JSONL sample '\(sample.modelID)'")
            }
        }
        return lines.joined(separator: "\n")
    }

    public static func renderCSV(_ samples: [QuantizationParetoSample]) -> String {
        let header = [
            "model_id", "archetype", "method", "effective_bpw",
            "resident_ram_gib", "ssd_streamed_gb", "peak_rss_gib",
            "vm_compressions", "vm_swapouts", "weight_sqnr_db",
            "wikitext_ppl", "bpb", "logit_kl_divergence", "top1_agreement",
            "passkey_retention", "decode_tok_per_sec", "prefill_tok_per_sec",
            "ttft_ms", "mbu_percent", "passes_zero_swap", "timestamp_iso8601",
        ].joined(separator: ",")
        let sorted = canonicalSort(samples.filter(isFiniteAndValid))
        var rows = [header]
        rows.reserveCapacity(sorted.count + 1)
        for s in sorted {
            let fields = [
                csvEscape(s.modelID), s.archetype.rawValue, s.method.rawValue,
                fmt(s.effectiveBPW, 3), fmt(s.residentRAMGiB, 3), fmt(s.ssdStreamedGB, 3),
                fmt(s.peakRSSGiB, 3), "\(s.vmCompressions)", "\(s.vmSwapouts)",
                fmt(s.weightSQNRdB, 2), fmt(s.wikiTextPPL, 4), fmt(s.bpb, 4),
                fmt(s.logitKLDivergence, 5), fmt(s.top1Agreement, 4), fmt(s.passkeyRetention, 4),
                fmt(s.decodeTokPerSec, 2), fmt(s.prefillTokPerSec, 2), fmt(s.ttftMs, 2),
                fmt(s.mbuPercent, 2), s.passesZeroSwap ? "true" : "false", csvEscape(s.timestampISO8601),
            ]
            rows.append(fields.joined(separator: ","))
        }
        return rows.joined(separator: "\n")
    }

    public static func buildSiteChartPayload(
        samples: [QuantizationParetoSample],
        hardwareLabel: String = "Apple Silicon",
        objective: ParetoQualityObjective = .wikiTextPPLAndKL
    ) -> ParetoSiteChartPayload {
        let groups = ParetoModelArchetype.allCases.map { archetype in
            let allForArchetype = canonicalSort(samples.filter { $0.archetype == archetype && isFiniteAndValid($0) })
            let admissible = allForArchetype.filter(passesZeroSwap)
            let frontier = paretoFrontier(samples: admissible, archetype: archetype, objective: objective)
            return ParetoArchetypeChartGroup(
                archetype: archetype, totalSamples: allForArchetype.count,
                admissibleSamples: admissible.count, frontier: frontier, samples: admissible
            )
        }
        return ParetoSiteChartPayload(hardware: hardwareLabel, archetypes: groups)
    }

    public static func renderSiteChartJSON(
        samples: [QuantizationParetoSample],
        hardwareLabel: String = "Apple Silicon",
        objective: ParetoQualityObjective = .wikiTextPPLAndKL
    ) throws(BasaltError) -> String {
        let payload = buildSiteChartPayload(samples: samples, hardwareLabel: hardwareLabel, objective: objective)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        do {
            return String(decoding: try encoder.encode(payload), as: UTF8.self)
        } catch {
            throw .invalidRequestStructure(details: "quant pareto: failed to encode site chart JSON")
        }
    }

    private static func csvEscape(_ raw: String) -> String {
        if raw.contains(",") || raw.contains("\"") || raw.contains("\n") {
            return "\"" + raw.replacingOccurrences(of: "\"", with: "\"\"") + "\""
        }
        return raw
    }

    private static func fmt(_ value: Double, _ decimals: Int) -> String {
        String(format: "%.\(decimals)f", locale: Locale(identifier: "en_US_POSIX"), value)
    }
}

extension QuantizationParetoAnalyzer {
    public static func renderMarkdownScorecard(
        samples: [QuantizationParetoSample],
        title: String = "Apple Silicon Quantization Pareto Frontier (2026)",
        hardwareLabel: String = "Apple Silicon",
        objective: ParetoQualityObjective = .wikiTextPPLAndKL
    ) -> String {
        let valid = canonicalSort(samples.filter(isFiniteAndValid))
        let admissible = valid.filter(passesZeroSwap)
        let rejected = valid.filter { !passesZeroSwap($0) }
        var lines = [
            "# \(title)",
            "",
            "- Hardware: \(hardwareLabel)",
            "- Total valid samples: \(valid.count) (Zero-Swap admissible: \(admissible.count), Watchdog rejected: \(rejected.count))",
            "",
        ]
        for archetype in ParetoModelArchetype.allCases {
            let frontier = paretoFrontier(samples: admissible, archetype: archetype, objective: objective)
            guard !frontier.isEmpty else { continue }
            lines.append("## \(archetype.displayName) Frontier")
            lines.append("")
            lines.append("| Model | Method | BPW | RAM (GiB) | WikiText PPL | KL Div | Top-1 | Passkey | Decode tok/s | TTFT (ms) | MBU % |")
            lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for s in frontier {
                lines.append(
                    "| `\(s.modelID)` | `\(s.method.rawValue)` | \(fmt(s.effectiveBPW, 2)) | \(fmt(s.residentRAMGiB, 2)) | \(fmt(s.wikiTextPPL, 4)) | \(fmt(s.logitKLDivergence, 4)) | \(fmt(s.top1Agreement, 3)) | \(fmt(s.passkeyRetention, 3)) | \(fmt(s.decodeTokPerSec, 1)) | \(fmt(s.ttftMs, 1)) | \(fmt(s.mbuPercent, 1)) |"
                )
            }
            lines.append("")
        }
        if !rejected.isEmpty {
            lines.append("## Zero-Swap Watchdog Disqualifications")
            lines.append("")
            lines.append("| Model | Method | Compressions | Swapouts |")
            lines.append("|---|---|---:|---:|")
            for s in rejected {
                lines.append("| `\(s.modelID)` | `\(s.method.rawValue)` | \(s.vmCompressions) | \(s.vmSwapouts) |")
            }
            lines.append("")
        }
        return lines.joined(separator: "\n")
    }

    public static func renderHFDatasetCard(
        samples: [QuantizationParetoSample],
        repoID: String = "goodmai/apple-silicon-quantization-pareto-2026",
        hardwareLabel: String = "Apple Silicon",
        objective: ParetoQualityObjective = .wikiTextPPLAndKL
    ) -> String {
        let valid = canonicalSort(samples.filter(isFiniteAndValid))
        let admissibleCount = valid.filter(passesZeroSwap).count
        let header = [
            "---",
            "license: apache-2.0",
            "task_categories:",
            "  - text-generation",
            "tags:",
            "  - quantization",
            "  - apple-silicon",
            "  - mlx",
            "  - pareto-frontier",
            "  - basalt",
            "pretty_name: Apple Silicon Quantization Pareto Study (2026)",
            "---",
            "",
            "# `\(repoID)`",
            "",
            "Empirical quantization Pareto frontier on \(hardwareLabel) unified memory under Basalt's Zero-Swap Watchdog (`vm_compressions == 0 && vm_swapouts == 0`).",
            "",
            "- Recorded valid rows: \(valid.count)",
            "- Zero-Swap admissible rows: \(admissibleCount)",
            "",
        ]
        let scorecard = renderMarkdownScorecard(
            samples: samples, title: "Pareto Frontier Summary", hardwareLabel: hardwareLabel, objective: objective
        )
        return header.joined(separator: "\n") + "\n" + scorecard
    }
}
