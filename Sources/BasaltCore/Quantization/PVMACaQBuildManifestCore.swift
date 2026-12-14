import Foundation

public enum PVMACaQArchitecture: String, Sendable, Codable, Equatable, CaseIterable {
    case qwen4Exp = "qwen4_exp"
    case qwen3Next = "qwen3_next"
}

public struct PVMACaQLayerSpec: Sendable, Codable, Equatable {
    public let bits: Int
    public let groupSize: Int
    public let mode: String
    public let hadamardBlock: Int
    public let perExpertPreScale: Bool?
    public let scaleDType: String?
    public let hasBias: Bool?

    enum CodingKeys: String, CodingKey {
        case bits
        case groupSize = "group_size"
        case mode
        case hadamardBlock = "hadamard_block"
        case perExpertPreScale = "per_expert_pre_scale"
        case scaleDType = "scale_dtype"
        case hasBias = "has_bias"
    }

    public init(
        bits: Int,
        groupSize: Int = 64,
        mode: String = "affine",
        hadamardBlock: Int = 64,
        perExpertPreScale: Bool? = nil
    ) {
        self.bits = bits
        self.groupSize = groupSize
        self.mode = mode
        self.hadamardBlock = hadamardBlock
        self.perExpertPreScale = perExpertPreScale
        self.scaleDType = "bfloat16"
        self.hasBias = false
    }
}

public struct PVMACaQBuildManifest: Sendable, Codable, Equatable {
    public let version: Int
    public let alpha: Double
    public let moeBPW: Double?
    public let bits: Int?
    public let groupSize: Int?
    public let hadamardBlock: Int?
    public let perExpertPreScale: Bool?
    public let modules: [String: PVMACaQLayerSpec]

    enum CodingKeys: String, CodingKey {
        case version
        case alpha
        case moeBPW = "moe_bpw"
        case bits
        case groupSize = "group_size"
        case hadamardBlock = "hadamard_block"
        case perExpertPreScale = "per_expert_pre_scale"
        case modules
    }

    public init(
        version: Int = 1,
        alpha: Double = 0.75,
        moeBPW: Double? = nil,
        bits: Int? = nil,
        hadamardBlock: Int? = 64,
        modules: [String: PVMACaQLayerSpec]
    ) {
        self.version = version
        self.alpha = alpha
        self.moeBPW = moeBPW
        self.bits = bits
        self.groupSize = 64
        self.hadamardBlock = hadamardBlock
        self.perExpertPreScale = true
        self.modules = modules
    }
}

public enum PVMACaQManifestValidator {
    private struct ConfigWrapper: Decodable {
        let modelType: String?
        let tieWordEmbeddings: Bool?
        let macaqQuantization: PVMACaQBuildManifest?

        enum CodingKeys: String, CodingKey {
            case modelType = "model_type"
            case tieWordEmbeddings = "tie_word_embeddings"
            case macaqQuantization = "macaq_quantization"
        }
    }

    public static func validate(
        configData: Data,
        path: String = "config.json",
        expectedArch: PVMACaQArchitecture? = nil
    ) throws(BasaltError) -> PVMACaQBuildManifest {
        guard let rawJSON = (try? JSONSerialization.jsonObject(with: configData)) as? [String: Any],
              let macaqRaw = rawJSON["macaq_quantization"] as? [String: Any]
        else {
            throw .modelConfigurationInvalid(path: path, reason: "missing macaq_quantization manifest")
        }
        try rejectHistoricalTypo(macaqRaw: macaqRaw, path: path)
        guard let wrapper = try? JSONDecoder().decode(ConfigWrapper.self, from: configData),
              let manifest = wrapper.macaqQuantization
        else {
            throw .modelConfigurationInvalid(path: path, reason: "unable to decode macaq_quantization manifest")
        }
        if let expectedArch, wrapper.modelType != expectedArch.rawValue {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "expected model_type \(expectedArch.rawValue), got \(wrapper.modelType ?? "nil")"
            )
        }
        try validateManifestFields(manifest, path: path)
        try validateQuantizationMap(rawJSON["quantization"] as? [String: Any], tied: wrapper.tieWordEmbeddings == true, path: path, arch: wrapper.modelType)
        return manifest
    }

    private static func rejectHistoricalTypo(macaqRaw: [String: Any], path: String) throws(BasaltError) {
        if macaqRaw["hadamard_block_size"] != nil {
            throw .modelConfigurationInvalid(path: path, reason: "rejecting hadamard_block_size typo; use hadamard_block")
        }
        guard let modulesRaw = macaqRaw["modules"] as? [String: [String: Any]] else {
            throw .modelConfigurationInvalid(path: path, reason: "missing macaq_quantization.modules dictionary")
        }
        for (modName, modSpec) in modulesRaw where modSpec["hadamard_block_size"] != nil {
            throw .modelConfigurationInvalid(path: path, reason: "module \(modName) uses hadamard_block_size typo; use hadamard_block")
        }
    }

    private static func validateManifestFields(_ manifest: PVMACaQBuildManifest, path: String) throws(BasaltError) {
        guard manifest.version == 1 else {
            throw .modelConfigurationInvalid(path: path, reason: "unsupported macaq_quantization version \(manifest.version)")
        }
        guard manifest.alpha.isFinite, manifest.alpha > 0, manifest.alpha <= 1.0 else {
            throw .modelConfigurationInvalid(path: path, reason: "invalid alpha \(manifest.alpha)")
        }
        if let rootBlock = manifest.hadamardBlock, rootBlock != 64 {
            throw .modelConfigurationInvalid(path: path, reason: "expected root hadamard_block == 64, got \(rootBlock)")
        }
        if let rootPerExpert = manifest.perExpertPreScale, !rootPerExpert {
            throw .modelConfigurationInvalid(path: path, reason: "expected root per_expert_pre_scale == true")
        }
        guard !manifest.modules.isEmpty else {
            throw .modelConfigurationInvalid(path: path, reason: "macaq_quantization.modules must not be empty")
        }
        for (name, spec) in manifest.modules {
            try validateLayerSpec(spec, name: name, path: path)
        }
    }

    private static func validateLayerSpec(_ spec: PVMACaQLayerSpec, name: String, path: String) throws(BasaltError) {
        guard spec.hadamardBlock == 64, spec.mode == "affine", [32, 64, 128].contains(spec.groupSize) else {
            throw .modelConfigurationInvalid(path: path, reason: "invalid MACaQ layer spec on \(name)")
        }
        if name.contains("switch_mlp.") {
            guard [2, 3, 4].contains(spec.bits), spec.perExpertPreScale == true else {
                throw .modelConfigurationInvalid(path: path, reason: "routed switch_mlp \(name) must have bits in 2..4 and per_expert_pre_scale == true")
            }
        } else if spec.bits != 4 {
            throw .modelConfigurationInvalid(path: path, reason: "dense PV-MACaQ module \(name) must use 4 bits, got \(spec.bits)")
        }
    }

    private static func validateQuantizationMap(
        _ quant: [String: Any]?,
        tied: Bool,
        path: String,
        arch: String?
    ) throws(BasaltError) {
        guard let quant else { return }
        if let emb = quant["model.embed_tokens"] as? [String: Any] {
            guard (emb["bits"] as? Int) == 6, (emb["group_size"] as? Int) == 64 else {
                throw .modelConfigurationInvalid(path: path, reason: "model.embed_tokens must use 6-bit affine g64")
            }
        }
        if !tied, let head = quant["lm_head"] as? [String: Any] {
            guard (head["bits"] as? Int) == 6, (head["group_size"] as? Int) == 64 else {
                throw .modelConfigurationInvalid(path: path, reason: "lm_head must use 6-bit affine g64")
            }
        }
        if arch == PVMACaQArchitecture.qwen4Exp.rawValue {
            let pleEntries = quant.filter { $0.key.contains("ngram_embedding.shards.") }
            for (k, rawVal) in pleEntries {
                guard let spec = rawVal as? [String: Any],
                      (spec["bits"] as? Int) == 4,
                      (spec["group_size"] as? Int) == 32
                else {
                    throw .modelConfigurationInvalid(path: path, reason: "PLE shard \(k) must use 4-bit affine g32")
                }
            }
        }
    }
}

public struct PVMACaQTierFootprint: Sendable, Codable, Equatable {
    public let denseBytes: Int64
    public let routedExpertBytes: Int64
    public let pleSSDBytes: Int64
    public let kvBudgetBytes: Int64
    public let scratchBytes: Int64
    public let arenaCacheBytes: Int64

    public init(
        denseBytes: Int64,
        routedExpertBytes: Int64,
        pleSSDBytes: Int64,
        kvBudgetBytes: Int64,
        scratchBytes: Int64,
        arenaCacheBytes: Int64
    ) {
        self.denseBytes = denseBytes
        self.routedExpertBytes = routedExpertBytes
        self.pleSSDBytes = pleSSDBytes
        self.kvBudgetBytes = kvBudgetBytes
        self.scratchBytes = scratchBytes
        self.arenaCacheBytes = arenaCacheBytes
    }
}

public struct PVMACaQTierBudget: Sendable, Codable, Equatable {
    public let arch: PVMACaQArchitecture
    public let tierRAMGB: Int
    public let routedBits: Int
    public let denseBytes: Int64
    public let routedExpertBytes: Int64
    public let pleSSDBytes: Int64
    public let kvBudgetBytes: Int64
    public let scratchBytes: Int64
    public let workingSetCapBytes: Int64
    public let mode: ExpertArenaPlan.Mode
    public let arenaCacheBytes: Int64

    public init(
        arch: PVMACaQArchitecture,
        tierRAMGB: Int,
        routedBits: Int,
        mode: ExpertArenaPlan.Mode,
        workingSetCapBytes: Int64,
        footprint: PVMACaQTierFootprint
    ) {
        self.arch = arch
        self.tierRAMGB = tierRAMGB
        self.routedBits = routedBits
        self.denseBytes = footprint.denseBytes
        self.routedExpertBytes = footprint.routedExpertBytes
        self.pleSSDBytes = footprint.pleSSDBytes
        self.kvBudgetBytes = footprint.kvBudgetBytes
        self.scratchBytes = footprint.scratchBytes
        self.workingSetCapBytes = workingSetCapBytes
        self.mode = mode
        self.arenaCacheBytes = footprint.arenaCacheBytes
    }

    public var totalWorkingSetBytes: Int64 {
        denseBytes + arenaCacheBytes + kvBudgetBytes + scratchBytes
    }

    public var fitsWorkingSet: Bool {
        totalWorkingSetBytes <= workingSetCapBytes
    }
}

public enum PVMACaQTierCatalog {
    private static func gib(_ value: Double) -> Int64 {
        Int64((value * Double(ExpertArenaPlanner.gib)).rounded())
    }

    private static func entry(
        arch: PVMACaQArchitecture,
        tierRAMGB: Int,
        routedBits: Int,
        mode: ExpertArenaPlan.Mode,
        capGiB: Double,
        footprint: PVMACaQTierFootprint
    ) -> PVMACaQTierBudget {
        PVMACaQTierBudget(
            arch: arch,
            tierRAMGB: tierRAMGB,
            routedBits: routedBits,
            mode: mode,
            workingSetCapBytes: gib(capGiB),
            footprint: footprint
        )
    }

    public static let qwen4ExpBudgets: [PVMACaQTierBudget] = [
        entry(arch: .qwen4Exp, tierRAMGB: 24, routedBits: 2, mode: .streaming, capGiB: 14.0, footprint: PVMACaQTierFootprint(denseBytes: gib(3.6), routedExpertBytes: gib(34.0), pleSSDBytes: gib(11.4), kvBudgetBytes: gib(0.5), scratchBytes: gib(1.5), arenaCacheBytes: gib(7.5))),
        entry(arch: .qwen4Exp, tierRAMGB: 36, routedBits: 2, mode: .streaming, capGiB: 27.0, footprint: PVMACaQTierFootprint(denseBytes: gib(3.6), routedExpertBytes: gib(34.0), pleSSDBytes: gib(11.4), kvBudgetBytes: gib(0.9), scratchBytes: gib(1.5), arenaCacheBytes: gib(19.5))),
        entry(arch: .qwen4Exp, tierRAMGB: 48, routedBits: 2, mode: .streaming, capGiB: 36.0, footprint: PVMACaQTierFootprint(denseBytes: gib(3.6), routedExpertBytes: gib(34.0), pleSSDBytes: gib(11.4), kvBudgetBytes: gib(0.9), scratchBytes: gib(1.5), arenaCacheBytes: gib(28.5))),
        entry(arch: .qwen4Exp, tierRAMGB: 64, routedBits: 2, mode: .resident, capGiB: 44.8, footprint: PVMACaQTierFootprint(denseBytes: gib(3.6), routedExpertBytes: gib(34.0), pleSSDBytes: gib(11.4), kvBudgetBytes: gib(0.9), scratchBytes: gib(2.0), arenaCacheBytes: gib(34.0))),
        entry(arch: .qwen4Exp, tierRAMGB: 96, routedBits: 3, mode: .resident, capGiB: 67.2, footprint: PVMACaQTierFootprint(denseBytes: gib(4.8), routedExpertBytes: gib(50.0), pleSSDBytes: gib(11.4), kvBudgetBytes: gib(1.7), scratchBytes: gib(2.5), arenaCacheBytes: gib(50.0))),
        entry(arch: .qwen4Exp, tierRAMGB: 128, routedBits: 4, mode: .resident, capGiB: 89.6, footprint: PVMACaQTierFootprint(denseBytes: gib(4.0), routedExpertBytes: gib(67.9), pleSSDBytes: gib(11.4), kvBudgetBytes: gib(1.7), scratchBytes: gib(2.5), arenaCacheBytes: gib(67.9))),
    ]

    public static let qwen3NextBudgets: [PVMACaQTierBudget] = [
        entry(arch: .qwen3Next, tierRAMGB: 24, routedBits: 2, mode: .streaming, capGiB: 14.0, footprint: PVMACaQTierFootprint(denseBytes: gib(2.2), routedExpertBytes: gib(22.5), pleSSDBytes: 0, kvBudgetBytes: gib(0.5), scratchBytes: gib(1.2), arenaCacheBytes: gib(9.0))),
        entry(arch: .qwen3Next, tierRAMGB: 36, routedBits: 2, mode: .streaming, capGiB: 27.0, footprint: PVMACaQTierFootprint(denseBytes: gib(2.2), routedExpertBytes: gib(22.5), pleSSDBytes: 0, kvBudgetBytes: gib(0.9), scratchBytes: gib(1.4), arenaCacheBytes: gib(21.0))),
        entry(arch: .qwen3Next, tierRAMGB: 48, routedBits: 3, mode: .resident, capGiB: 36.0, footprint: PVMACaQTierFootprint(denseBytes: gib(2.2), routedExpertBytes: gib(31.0), pleSSDBytes: 0, kvBudgetBytes: gib(0.9), scratchBytes: gib(1.5), arenaCacheBytes: gib(31.0))),
        entry(arch: .qwen3Next, tierRAMGB: 64, routedBits: 3, mode: .resident, capGiB: 44.8, footprint: PVMACaQTierFootprint(denseBytes: gib(2.2), routedExpertBytes: gib(31.0), pleSSDBytes: 0, kvBudgetBytes: gib(1.2), scratchBytes: gib(1.8), arenaCacheBytes: gib(31.0))),
        entry(arch: .qwen3Next, tierRAMGB: 96, routedBits: 4, mode: .resident, capGiB: 67.2, footprint: PVMACaQTierFootprint(denseBytes: gib(2.4), routedExpertBytes: gib(41.5), pleSSDBytes: 0, kvBudgetBytes: gib(1.6), scratchBytes: gib(2.0), arenaCacheBytes: gib(41.5))),
        entry(arch: .qwen3Next, tierRAMGB: 128, routedBits: 4, mode: .resident, capGiB: 89.6, footprint: PVMACaQTierFootprint(denseBytes: gib(2.4), routedExpertBytes: gib(41.5), pleSSDBytes: 0, kvBudgetBytes: gib(3.2), scratchBytes: gib(2.5), arenaCacheBytes: gib(41.5))),
    ]

    public static func budget(for arch: PVMACaQArchitecture, ramGB: Int) -> PVMACaQTierBudget? {
        let list = arch == .qwen4Exp ? qwen4ExpBudgets : qwen3NextBudgets
        return list.first { $0.tierRAMGB == ramGB }
    }
}

public struct PVMACaQLayerSQNR: Sendable, Codable, Equatable {
    public let bits: Int
    public let shape: [Int]
    public let sqnrRTNdB: Double
    public let sqnrBeforedB: Double
    public let sqnrAfterdB: Double
    public let deltadB: Double

    enum CodingKeys: String, CodingKey {
        case bits, shape
        case sqnrRTNdB = "sqnr_rtn_db"
        case sqnrBeforedB = "sqnr_before_db"
        case sqnrAfterdB = "sqnr_after_db"
        case deltadB = "delta_db"
    }
}

public struct PVMACaQShardProgress: Sendable, Codable, Equatable {
    public enum Status: String, Sendable, Codable, Equatable {
        case inProgress = "in_progress"
        case completed = "completed"
    }

    public let schemaVersion: Int
    public let arch: PVMACaQArchitecture
    public let bits: Int
    public let groupSize: Int
    public let hadamardBlock: Int
    public let completedShards: [String]
    public let completedTensors: [String]
    public let shardFiles: [String]
    public let weightMap: [String: String]
    public let layerSQNR: [String: PVMACaQLayerSQNR]
    public let status: Status

    enum CodingKeys: String, CodingKey {
        case arch, bits, status
        case schemaVersion = "schema_version"
        case groupSize = "group_size"
        case hadamardBlock = "hadamard_block"
        case completedShards = "completed_shards"
        case completedTensors = "completed_tensors"
        case shardFiles = "shard_files"
        case weightMap = "weight_map"
        case layerSQNR = "layer_sqnr"
    }

    public func pendingShards(expected: [String]) -> [String] {
        let done = Set(completedShards)
        return expected.filter { !done.contains($0) }
    }

    public static func decode(from data: Data, path: String = "progress.json") throws(BasaltError) -> PVMACaQShardProgress {
        guard let decoded = try? JSONDecoder().decode(PVMACaQShardProgress.self, from: data) else {
            throw .modelConfigurationInvalid(path: path, reason: "unable to decode PV-MACaQ progress.json")
        }
        return decoded
    }

    public static func validateRestartability(in directory: URL) throws(BasaltError) -> PVMACaQShardProgress {
        let progURL = directory.appending(component: "progress.json")
        guard let data = try? Data(contentsOf: progURL) else {
            throw .modelConfigurationInvalid(path: progURL.path, reason: "missing progress.json")
        }
        let prog = try decode(from: data, path: progURL.path)
        guard prog.schemaVersion == 1, prog.hadamardBlock == 64, [2, 3, 4].contains(prog.bits) else {
            throw .modelConfigurationInvalid(path: progURL.path, reason: "invalid progress.json header fields")
        }
        let shardSet = Set(prog.shardFiles)
        for shard in prog.completedShards {
            guard shardSet.contains(shard) else {
                throw .modelConfigurationInvalid(path: progURL.path, reason: "completed shard \(shard) missing from shard_files")
            }
            let fileURL = directory.appending(component: shard)
            let attrs = try? FileManager.default.attributesOfItem(atPath: fileURL.path)
            let size = (attrs?[.size] as? NSNumber)?.int64Value ?? 0
            guard size > 0 else {
                throw .modelConfigurationInvalid(path: fileURL.path, reason: "completed shard \(shard) is missing or empty")
            }
        }
        for (tensor, shard) in prog.weightMap where !shardSet.contains(shard) {
            throw .modelConfigurationInvalid(path: progURL.path, reason: "weight_map tensor \(tensor) points to unknown shard \(shard)")
        }
        for (layer, sqnr) in prog.layerSQNR {
            guard sqnr.sqnrAfterdB.isFinite, sqnr.sqnrBeforedB.isFinite, sqnr.sqnrAfterdB >= sqnr.sqnrBeforedB - 1e-6 else {
                throw .modelConfigurationInvalid(path: progURL.path, reason: "SQNR regression on \(layer)")
            }
        }
        return prog
    }
}

public enum PVMACaQBaselineReference: String, Sendable, Codable, Equatable {
    case istaQ2_0 = "Q2_0"
    case istaIQ3_XXS = "IQ3_XXS"

    public var minimumTop1Agreement: Double {
        switch self {
        case .istaQ2_0: 0.78
        case .istaIQ3_XXS: 0.85
        }
    }
}

public struct PVMACaQPhaseQualityMetrics: Sendable, Codable, Equatable {
    public let meanSQNRGaindB: Double
    public let wikiTextPPL: Double
    public let logitKLDivergence: Double
    public let top1Agreement: Double
    public let passkeyRetention: Double

    public init(
        meanSQNRGaindB: Double,
        wikiTextPPL: Double,
        logitKLDivergence: Double,
        top1Agreement: Double,
        passkeyRetention: Double
    ) {
        self.meanSQNRGaindB = meanSQNRGaindB
        self.wikiTextPPL = wikiTextPPL
        self.logitKLDivergence = logitKLDivergence
        self.top1Agreement = top1Agreement
        self.passkeyRetention = passkeyRetention
    }
}

public struct PVMACaQPhaseMemoryMetrics: Sendable, Codable, Equatable {
    public let effectiveBPW: Double
    public let peakRSSGiB: Double
    public let vmSwapouts: Int

    public init(effectiveBPW: Double, peakRSSGiB: Double, vmSwapouts: Int = 0) {
        self.effectiveBPW = effectiveBPW
        self.peakRSSGiB = peakRSSGiB
        self.vmSwapouts = vmSwapouts
    }
}

public struct PVMACaQPhaseGateMetrics: Sendable, Codable, Equatable {
    public let reference: PVMACaQBaselineReference
    public let meanSQNRGaindB: Double
    public let wikiTextPPL: Double
    public let logitKLDivergence: Double
    public let top1Agreement: Double
    public let passkeyRetention: Double
    public let effectiveBPW: Double
    public let peakRSSGiB: Double
    public let vmSwapouts: Int

    public init(
        reference: PVMACaQBaselineReference,
        quality: PVMACaQPhaseQualityMetrics,
        memory: PVMACaQPhaseMemoryMetrics
    ) {
        self.reference = reference
        self.meanSQNRGaindB = quality.meanSQNRGaindB
        self.wikiTextPPL = quality.wikiTextPPL
        self.logitKLDivergence = quality.logitKLDivergence
        self.top1Agreement = quality.top1Agreement
        self.passkeyRetention = quality.passkeyRetention
        self.effectiveBPW = memory.effectiveBPW
        self.peakRSSGiB = memory.peakRSSGiB
        self.vmSwapouts = memory.vmSwapouts
    }
}

public struct PVMACaQPhaseGateVerdict: Sendable, Codable, Equatable {
    public enum Phase: String, Sendable, Codable, Equatable {
        case phaseB = "phase_b_calibration"
        case phaseC = "phase_c_long_context"
        case phaseD = "phase_d_tier_parity"
    }

    public let phase: Phase
    public let passed: Bool
    public let failures: [String]
}

public enum PVMACaQQualityGates {
    public static func evaluate(
        phase: PVMACaQPhaseGateVerdict.Phase,
        candidate: PVMACaQPhaseGateMetrics,
        baseline: PVMACaQPhaseGateMetrics,
        tierCapGiB: Double = .infinity
    ) -> PVMACaQPhaseGateVerdict {
        let failures = switch phase {
        case .phaseB: evaluatePhaseB(candidate: candidate, baseline: baseline)
        case .phaseC: evaluatePhaseC(candidate: candidate, baseline: baseline)
        case .phaseD: evaluatePhaseD(candidate: candidate, baseline: baseline, tierCapGiB: tierCapGiB)
        }
        return PVMACaQPhaseGateVerdict(phase: phase, passed: failures.isEmpty, failures: failures)
    }

    private static func evaluatePhaseB(
        candidate: PVMACaQPhaseGateMetrics,
        baseline: PVMACaQPhaseGateMetrics
    ) -> [String] {
        var failures: [String] = []
        if candidate.meanSQNRGaindB <= 0 {
            failures.append("meanSQNRGaindB must be positive")
        }
        if candidate.wikiTextPPL > baseline.wikiTextPPL * 1.02 {
            failures.append("wikiTextPPL exceeds baseline by >2%")
        }
        if candidate.logitKLDivergence > 0.15 || candidate.logitKLDivergence > baseline.logitKLDivergence * 1.05 {
            failures.append("logitKLDivergence exceeds Phase B ceiling")
        }
        if candidate.top1Agreement < candidate.reference.minimumTop1Agreement {
            failures.append("top1Agreement below \(candidate.reference.rawValue) threshold")
        }
        return failures
    }

    private static func evaluatePhaseC(
        candidate: PVMACaQPhaseGateMetrics,
        baseline: PVMACaQPhaseGateMetrics
    ) -> [String] {
        var failures: [String] = []
        if candidate.passkeyRetention < 0.95 || candidate.passkeyRetention < baseline.passkeyRetention - 0.02 {
            failures.append("passkeyRetention below Phase C requirement")
        }
        if candidate.wikiTextPPL > baseline.wikiTextPPL * 1.015 {
            failures.append("long-context wikiTextPPL regressed beyond 1.5%")
        }
        return failures
    }

    private static func evaluatePhaseD(
        candidate: PVMACaQPhaseGateMetrics,
        baseline: PVMACaQPhaseGateMetrics,
        tierCapGiB: Double
    ) -> [String] {
        var failures: [String] = []
        if candidate.vmSwapouts != 0 {
            failures.append("vmSwapouts must be zero")
        }
        if candidate.peakRSSGiB > tierCapGiB {
            failures.append("peakRSSGiB \(candidate.peakRSSGiB) exceeds tierCapGiB \(tierCapGiB)")
        }
        if candidate.wikiTextPPL > baseline.wikiTextPPL || candidate.logitKLDivergence > baseline.logitKLDivergence {
            failures.append("candidate does not match or beat \(baseline.reference.rawValue) baseline")
        }
        return failures
    }
}
