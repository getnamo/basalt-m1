import Foundation

public enum HyMT3Variant: String, Sendable, Codable, Equatable, CaseIterable, Identifiable {
    case dense1_8B = "hy-mt3-1.8b-8bit"
    case dense7B = "hy-mt3-7b-4bit"
    case moe30B4Bit = "hy-mt3-30b-a3b-4bit"
    case moe30B8Bit = "hy-mt3-30b-a3b-8bit"

    public var id: String { rawValue }

    public var modelID: String {
        switch self {
        case .dense1_8B: ComposeProfileCatalog.hyMT3CompactPack
        case .dense7B: ComposeProfileCatalog.hyMT37BPack
        case .moe30B4Bit: ComposeProfileCatalog.hyMT330BPack
        case .moe30B8Bit: "Xylolabs/Hy-MT3-30B-A3B-MLX-8bit"
        }
    }

    public var modelType: String {
        isMoE ? "hy_v3" : "hunyuan_v1_dense"
    }

    public var isMoE: Bool {
        self == .moe30B4Bit || self == .moe30B8Bit
    }

    public var defaultFootprint: HyMT3FitFootprint {
        let nonExpert30B: Int64 = 1_794_222_592
        switch self {
        case .dense1_8B:
            return HyMT3FitFootprint(
                uncheckedNonExpertBytes: 1_932_735_283,
                expertBytes: 0,
                runtimeOverheadGiB: 0.4,
                expertCacheGiB: nil
            )
        case .dense7B:
            return HyMT3FitFootprint(
                uncheckedNonExpertBytes: 4_294_967_296,
                expertBytes: 0,
                runtimeOverheadGiB: 0.8,
                expertCacheGiB: nil
            )
        case .moe30B4Bit:
            return HyMT3FitFootprint(
                uncheckedNonExpertBytes: nonExpert30B,
                expertBytes: 17_500_000_000 - nonExpert30B,
                runtimeOverheadGiB: 2.5,
                expertCacheGiB: 10.5
            )
        case .moe30B8Bit:
            return HyMT3FitFootprint(
                uncheckedNonExpertBytes: nonExpert30B,
                expertBytes: 31_960_000_000 - nonExpert30B,
                runtimeOverheadGiB: 2.5,
                expertCacheGiB: 10.5
            )
        }
    }
}

public struct HyMT3FitFootprint: Sendable, Codable, Equatable {
    public let nonExpertBytes: Int64
    public let expertBytes: Int64
    public let runtimeOverheadGiB: Double
    public let expertCacheGiB: Double?

    public var totalBytes: Int64 { nonExpertBytes + expertBytes }

    fileprivate init(
        uncheckedNonExpertBytes: Int64,
        expertBytes: Int64,
        runtimeOverheadGiB: Double,
        expertCacheGiB: Double?
    ) {
        self.nonExpertBytes = uncheckedNonExpertBytes
        self.expertBytes = expertBytes
        self.runtimeOverheadGiB = runtimeOverheadGiB
        self.expertCacheGiB = expertCacheGiB
    }

    public init(
        nonExpertBytes: Int64,
        expertBytes: Int64,
        runtimeOverheadGiB: Double,
        expertCacheGiB: Double? = nil
    ) throws(BasaltError) {
        guard nonExpertBytes >= 0, expertBytes >= 0 else {
            throw .invalidRequestStructure(details: "Hy-MT3 byte counts must be non-negative")
        }
        guard nonExpertBytes.addingReportingOverflow(expertBytes).overflow == false else {
            throw .invalidRequestStructure(details: "Hy-MT3 byte counts overflow Int64")
        }
        guard runtimeOverheadGiB.isFinite, runtimeOverheadGiB >= 0 else {
            throw .invalidRequestStructure(details: "Hy-MT3 runtimeOverheadGiB must be finite and >= 0")
        }
        if let expertCacheGiB {
            guard expertCacheGiB.isFinite, expertCacheGiB > 0 else {
                throw .invalidRequestStructure(details: "Hy-MT3 expertCacheGiB must be finite and > 0")
            }
        }
        self.nonExpertBytes = nonExpertBytes
        self.expertBytes = expertBytes
        self.runtimeOverheadGiB = runtimeOverheadGiB
        self.expertCacheGiB = expertCacheGiB
    }
}

public struct HyMT3FitAssessment: Sendable, Codable, Equatable {
    public let variant: HyMT3Variant
    public let tier: ComposeMemoryTier
    public let totalGiB: Double
    public let nonExpertGiB: Double
    public let expertGiB: Double
    public let runtimeOverheadGiB: Double
    public let expertCacheGiB: Double?
    public let residentFootprintGiB: Double
    public let streamedPeakGiB: Double
    public let workingSetCapGiB: Double
    public let fitsResident: Bool
    public let fitsWorkingSet: Bool
    public let fits24GBStreamed: Bool
    public let recommendedProfileID: String?
}

public enum HyMT3FitAnalyzer {
    public static let gibBytes: Double = 1_073_741_824.0
    public static let default24GBExpertCacheGiB: Double = 10.5

    public static func assess(
        _ variant: HyMT3Variant,
        tier: ComposeMemoryTier = .gb24,
        expertCacheGiB: Double? = nil,
        runtimeOverheadGiB: Double? = nil
    ) throws(BasaltError) -> HyMT3FitAssessment {
        let base = variant.defaultFootprint
        let overhead = runtimeOverheadGiB ?? base.runtimeOverheadGiB
        let totalGiB = Double(base.totalBytes) / gibBytes
        let needsStreaming = variant.isMoE && (totalGiB + overhead > tier.workingSetGB)
        let resolvedCache = expertCacheGiB ?? (needsStreaming ? default24GBExpertCacheGiB : nil)
        let footprint = try HyMT3FitFootprint(
            nonExpertBytes: base.nonExpertBytes,
            expertBytes: base.expertBytes,
            runtimeOverheadGiB: overhead,
            expertCacheGiB: resolvedCache
        )
        return try assessCustom(variant: variant, footprint: footprint, tier: tier)
    }

    public static func assessCustom(
        variant: HyMT3Variant,
        footprint: HyMT3FitFootprint,
        tier: ComposeMemoryTier
    ) throws(BasaltError) -> HyMT3FitAssessment {
        let totalGiB = Double(footprint.totalBytes) / gibBytes
        let nonExpertGiB = Double(footprint.nonExpertBytes) / gibBytes
        let expertGiB = Double(footprint.expertBytes) / gibBytes
        let overhead = footprint.runtimeOverheadGiB
        let cap = tier.workingSetGB
        let residentTotal = totalGiB + overhead
        let fitsResident = residentTotal <= cap

        let activeCache = variant.isMoE ? footprint.expertCacheGiB : nil
        let residentFootprintGiB = nonExpertGiB + (activeCache ?? expertGiB)
        let streamedPeakGiB = residentFootprintGiB + overhead
        let fitsWorkingSet = streamedPeakGiB <= cap

        let peak24GB = nonExpertGiB + (footprint.expertCacheGiB ?? default24GBExpertCacheGiB) + overhead
        let fits24GBStreamed = variant.isMoE
            && nonExpertGiB < 4.0
            && peak24GB < 18.0
            && peak24GB <= ComposeMemoryTier.gb24.workingSetGB

        for value in [totalGiB, nonExpertGiB, expertGiB, residentFootprintGiB, streamedPeakGiB, cap] {
            guard value.isFinite else {
                throw .invalidRequestStructure(details: "non-finite Hy-MT3 fit calculation")
            }
        }

        return HyMT3FitAssessment(
            variant: variant,
            tier: tier,
            totalGiB: totalGiB,
            nonExpertGiB: nonExpertGiB,
            expertGiB: expertGiB,
            runtimeOverheadGiB: overhead,
            expertCacheGiB: activeCache,
            residentFootprintGiB: residentFootprintGiB,
            streamedPeakGiB: streamedPeakGiB,
            workingSetCapGiB: cap,
            fitsResident: fitsResident,
            fitsWorkingSet: fitsWorkingSet,
            fits24GBStreamed: fits24GBStreamed,
            recommendedProfileID: recommendedProfileID(for: variant, tier: tier)
        )
    }

    public static func recommendedProfileID(for variant: HyMT3Variant, tier: ComposeMemoryTier) -> String? {
        switch variant {
        case .dense1_8B:
            return "16gb-translate-hymt3-1.8b"
        case .dense7B:
            return tier.nominalGB >= 24 ? "24gb-translate-hymt3-7b" : "16gb-translate-hymt3-1.8b"
        case .moe30B4Bit:
            if tier.nominalGB >= 36 { return "36gb-translate-hymt3-30b" }
            if tier.nominalGB >= 24 { return "24gb-translate-hymt3-30b" }
            return nil
        case .moe30B8Bit:
            return nil
        }
    }
}

public struct HYV3AuditedConfig: Sendable, Codable, Equatable {
    public var modelType: String
    public var hiddenSize: Int
    public var hiddenLayers: Int
    public var intermediateSize: Int
    public var attentionHeads: Int
    public var kvHeads: Int
    public var headDim: Int
    public var numExperts: Int
    public var numExpertsPerToken: Int
    public var moeIntermediateSize: Int
    public var numSharedExperts: Int
    public var firstKDenseReplace: Int
    public var rmsNormEps: Double
    public var vocabularySize: Int
    public var ropeTheta: Double
    public var tieWordEmbeddings: Bool
    public var routeNorm: Bool
    public var enableLMHeadFP32: Bool
    public var routerScalingFactor: Double
    public var maxPositionEmbeddings: Int

    public var sharedMLPActive: Bool { numSharedExperts > 0 }
    public var hasMoELayers: Bool { firstKDenseReplace < hiddenLayers }
    public var denseLayerRange: Range<Int> { 0 ..< min(firstKDenseReplace, hiddenLayers) }
    public var moeLayerRange: Range<Int> { min(firstKDenseReplace, hiddenLayers) ..< hiddenLayers }

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case hiddenSize = "hidden_size"
        case hiddenLayers = "num_hidden_layers"
        case intermediateSize = "intermediate_size"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case numExperts = "num_experts"
        case numExpertsPerToken = "num_experts_per_tok"
        case moeIntermediateSize = "moe_intermediate_size"
        case numSharedExperts = "num_shared_experts"
        case firstKDenseReplace = "first_k_dense_replace"
        case rmsNormEps = "rms_norm_eps"
        case vocabularySize = "vocab_size"
        case ropeTheta = "rope_theta"
        case tieWordEmbeddings = "tie_word_embeddings"
        case routeNorm = "route_norm"
        case enableLMHeadFP32 = "enable_lm_head_fp32"
        case routerScalingFactor = "router_scaling_factor"
        case maxPositionEmbeddings = "max_position_embeddings"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? "hy_v3"
        self.hiddenSize = try c.decode(Int.self, forKey: .hiddenSize)
        self.hiddenLayers = try c.decode(Int.self, forKey: .hiddenLayers)
        self.intermediateSize = try c.decode(Int.self, forKey: .intermediateSize)
        self.attentionHeads = try c.decode(Int.self, forKey: .attentionHeads)
        self.kvHeads = try c.decode(Int.self, forKey: .kvHeads)
        self.headDim = try c.decode(Int.self, forKey: .headDim)
        self.numExperts = try c.decode(Int.self, forKey: .numExperts)
        self.numExpertsPerToken = try c.decode(Int.self, forKey: .numExpertsPerToken)
        self.moeIntermediateSize = try c.decode(Int.self, forKey: .moeIntermediateSize)
        self.numSharedExperts = try c.decode(Int.self, forKey: .numSharedExperts)
        self.firstKDenseReplace = try c.decode(Int.self, forKey: .firstKDenseReplace)
        self.rmsNormEps = try c.decode(Double.self, forKey: .rmsNormEps)
        self.vocabularySize = try c.decode(Int.self, forKey: .vocabularySize)
        self.ropeTheta = try c.decode(Double.self, forKey: .ropeTheta)
        self.tieWordEmbeddings = try c.decode(Bool.self, forKey: .tieWordEmbeddings)
        self.routeNorm = try c.decodeIfPresent(Bool.self, forKey: .routeNorm) ?? true
        self.enableLMHeadFP32 = try c.decodeIfPresent(Bool.self, forKey: .enableLMHeadFP32) ?? false
        self.routerScalingFactor = try c.decodeIfPresent(Double.self, forKey: .routerScalingFactor) ?? 1.0
        self.maxPositionEmbeddings = try c.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 262_144
    }

    public static func decodeAndValidate(from data: Data, path: String = "config.json") throws(BasaltError) -> HYV3AuditedConfig {
        let config: HYV3AuditedConfig
        do {
            config = try JSONDecoder().decode(HYV3AuditedConfig.self, from: data)
        } catch {
            throw .modelConfigurationInvalid(path: path, reason: "invalid HYV3 config JSON: \(error.localizedDescription)")
        }
        try config.validate(path: path)
        return config
    }

    public func validate(path: String = "config.json") throws(BasaltError) {
        guard hiddenSize > 0, hiddenLayers > 0, intermediateSize > 0, headDim > 0, vocabularySize > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "HYV3 dimensions and layer counts must be positive")
        }
        guard attentionHeads > 0, kvHeads > 0, kvHeads <= attentionHeads, attentionHeads % kvHeads == 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "HYV3 GQA heads invalid: q=\(attentionHeads) kv=\(kvHeads)")
        }
        guard firstKDenseReplace >= 0, firstKDenseReplace <= hiddenLayers else {
            throw .modelConfigurationInvalid(path: path, reason: "HYV3 first_k_dense_replace out of range: \(firstKDenseReplace)")
        }
        guard numSharedExperts >= 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "HYV3 num_shared_experts must be >= 0, got \(numSharedExperts)")
        }
        if hasMoELayers {
            guard numExperts > 0, numExpertsPerToken >= 1, numExpertsPerToken <= numExperts, moeIntermediateSize > 0 else {
                throw .modelConfigurationInvalid(
                    path: path,
                    reason: "HYV3 MoE parameters invalid: num_experts=\(numExperts), top_k=\(numExpertsPerToken)"
                )
            }
        }
        guard rmsNormEps.isFinite, rmsNormEps > 0, ropeTheta.isFinite, ropeTheta > 0,
              routerScalingFactor.isFinite, routerScalingFactor > 0, maxPositionEmbeddings > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "HYV3 floating-point parameters must be finite and positive")
        }
    }
}

public struct HYV3SanitizeAuditReport: Sendable, Codable, Equatable {
    public let sharedMLPActive: Bool
    public let sanitizedKeys: Set<String>
    public let droppedExcessLayerKeys: [String]
    public let remappedBiasKeys: [String]
    public let stackedExpertTargets: [String]
    public let incompletePerExpertTargets: [String]
    public let missingRequiredKeys: [String]
    public let unexpectedSharedMLPKeys: [String]

    public var isComplete: Bool {
        missingRequiredKeys.isEmpty && incompletePerExpertTargets.isEmpty && unexpectedSharedMLPKeys.isEmpty
    }
}

public enum HYV3ConfigAudit {
    public static func expectedTensorKeys(for config: HYV3AuditedConfig) -> Set<String> {
        var keys: Set<String> = ["model.embed_tokens.weight", "model.norm.weight"]
        if !config.tieWordEmbeddings {
            keys.insert("lm_head.weight")
        }
        for layer in 0 ..< config.hiddenLayers {
            let attn = "model.layers.\(layer).self_attn"
            for name in ["q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"] {
                keys.insert("\(attn).\(name).weight")
            }
            keys.insert("model.layers.\(layer).input_layernorm.weight")
            keys.insert("model.layers.\(layer).post_attention_layernorm.weight")
            let mlp = "model.layers.\(layer).mlp"
            if layer < config.firstKDenseReplace {
                for proj in ["gate_proj", "up_proj", "down_proj"] {
                    keys.insert("\(mlp).\(proj).weight")
                }
            } else {
                keys.insert("\(mlp).router.gate.weight")
                keys.insert("\(mlp).expert_bias")
                for proj in ["gate_proj", "up_proj", "down_proj"] {
                    keys.insert("\(mlp).switch_mlp.\(proj).weight")
                    if config.sharedMLPActive {
                        keys.insert("\(mlp).shared_mlp.\(proj).weight")
                    }
                }
            }
        }
        return keys
    }

    public static func auditSanitize(keys: Set<String>, config: HYV3AuditedConfig) -> HYV3SanitizeAuditReport {
        var sanitized: Set<String> = []
        var droppedExcess: [String] = []
        var remappedBias: [String] = []

        for key in keys.sorted() {
            let parts = key.split(separator: ".")
            if key.hasPrefix("model.layers."), parts.count > 2, let index = Int(parts[2]), index >= config.hiddenLayers {
                droppedExcess.append(key)
                continue
            }
            let normalized = key.replacingOccurrences(of: ".mlp.router.expert_bias", with: ".mlp.expert_bias")
            if normalized != key {
                remappedBias.append(key)
            }
            sanitized.insert(normalized)
        }

        if config.tieWordEmbeddings {
            for suffix in ["weight", "scales", "biases"] {
                sanitized.remove("lm_head.\(suffix)")
            }
        }

        var stackedTargets: [String] = []
        var incompleteTargets: [String] = []
        stackPerExpertKeys(
            in: &sanitized,
            config: config,
            stackedTargets: &stackedTargets,
            incompleteTargets: &incompleteTargets
        )

        let expected = expectedTensorKeys(for: config)
        let missing = expected.subtracting(sanitized).sorted()
        let unexpectedShared = config.sharedMLPActive
            ? []
            : sanitized.filter { $0.contains(".shared_mlp.") }.sorted()

        return HYV3SanitizeAuditReport(
            sharedMLPActive: config.sharedMLPActive,
            sanitizedKeys: sanitized,
            droppedExcessLayerKeys: droppedExcess,
            remappedBiasKeys: remappedBias,
            stackedExpertTargets: stackedTargets,
            incompletePerExpertTargets: incompleteTargets,
            missingRequiredKeys: missing,
            unexpectedSharedMLPKeys: unexpectedShared
        )
    }

    public static func auditOrThrow(
        keys: Set<String>,
        configData: Data,
        path: String = "config.json"
    ) throws(BasaltError) -> HYV3SanitizeAuditReport {
        let config = try HYV3AuditedConfig.decodeAndValidate(from: configData, path: path)
        let report = auditSanitize(keys: keys, config: config)
        guard report.isComplete else {
            var reasons: [String] = []
            if !report.missingRequiredKeys.isEmpty {
                reasons.append("missing tensors: \(report.missingRequiredKeys.prefix(6).joined(separator: ", "))")
            }
            if !report.incompletePerExpertTargets.isEmpty {
                reasons.append("incomplete expert tensors: \(report.incompletePerExpertTargets.prefix(4).joined(separator: ", "))")
            }
            if !report.unexpectedSharedMLPKeys.isEmpty {
                reasons.append("unexpected shared_mlp tensors when num_shared_experts == 0")
            }
            throw .weightsCorrupted(path: path, reason: reasons.joined(separator: "; "))
        }
        return report
    }

    private static func stackPerExpertKeys(
        in sanitized: inout Set<String>,
        config: HYV3AuditedConfig,
        stackedTargets: inout [String],
        incompleteTargets: inout [String]
    ) {
        guard config.numExperts > 0 else { return }
        for layer in config.moeLayerRange {
            let prefix = "model.layers.\(layer).mlp"
            guard sanitized.contains("\(prefix).experts.0.up_proj.weight") else { continue }
            for proj in ["up_proj", "down_proj", "gate_proj"] {
                for suffix in ["weight", "scales", "biases"] where sanitized.contains("\(prefix).experts.0.\(proj).\(suffix)") {
                    let perExpert = (0 ..< config.numExperts).map { "\(prefix).experts.\($0).\(proj).\(suffix)" }
                    let target = "\(prefix).switch_mlp.\(proj).\(suffix)"
                    if perExpert.allSatisfy({ sanitized.contains($0) }) {
                        for key in perExpert { sanitized.remove(key) }
                        sanitized.insert(target)
                        stackedTargets.append(target)
                    } else {
                        incompleteTargets.append(target)
                    }
                }
            }
        }
    }
}
