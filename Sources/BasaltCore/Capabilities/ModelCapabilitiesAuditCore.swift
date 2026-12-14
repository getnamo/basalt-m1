import Foundation

public struct ModelCapabilitiesAuditFinding: Sendable, Equatable, Codable, Hashable {
    public enum Kind: String, Sendable, Codable, Equatable, Hashable {
        case missingCapabilityEntry
        case missingFromHFCatalog
        case experimentalFlagMismatch
        case unexpectedCapabilityOnUnsupportedFamily
        case kvRefusalDrift
    }

    public let kind: Kind
    public let modelType: String
    public let detail: String

    public init(kind: Kind, modelType: String, detail: String) {
        self.kind = kind
        self.modelType = modelType
        self.detail = detail
    }
}

public struct ModelCapabilitiesAuditReport: Sendable, Equatable, Codable {
    public let implementedModelTypes: [String]
    public let capabilityModelTypes: [String]
    public let missingCapabilityTypes: [String]
    public let missingHFCatalogTypes: [String]
    public let blockedUnsupportedTypes: [String]
    public let experimentalFlagMismatches: [String]
    public let kvRefusalMissingTypes: [String]
    public let findings: [ModelCapabilitiesAuditFinding]

    public var passesAllInvariants: Bool { findings.isEmpty }
}

public enum ModelCapabilitiesAuditCore {
    public static let kvQuantizationFeatureKey = "KV quantization"
    public static let batchedDecodeFeatureKey = "batched decode"

    public static let unimplementedReferenceModelTypes: Set<String> = [
        "alien_transformer_v9",
        "unsupported_v1",
    ]

    public static let expectedKVRefusingImplementedTypes: Set<String> = [
        "gemma2", "apertus", "bitnet", "glm4_moe_lite", "gemma3n", "baichuan_m1",
        "deepseek_v3", "deepseek-v3", "bailing_hybrid", "raon1_nano", "raon1_mini",
        "paddleocr_vl", "deepseekocr", "deepseekocr_2", "whisper", "parakeet_tdt", "cohere_asr_v2",
        "llada", "nemotron_labs_diffusion", "flung", "flung_8b", "flung-8b", "photon",
        "qwen4", "qwen4_text", "qwen4_exp", "qwen4_exp_latent", "qwen4_edge",
        "qwen4_moe", "qwen4_moe_text", "alice_ai", "alice-ai", "rwkv7", "xlstm",
        "retnet", "ttt", "titans", "titans_mac", "titans_mag", "titans_mal",
        "lact", "lact_swiglu", "mamba2", "mamba3", "mamba_3", "mamba-3",
        "qwen3_next", "gdn2", "gated_deltanet_2", "gated-deltanet-2",
        "inkling2_loop", "inkling2", "iquestpltcoder",
        "gigachat4", "gigachat-4", "gigachat_4",
        "gigachat3_5_omni", "gigachat3_5", "gigachat-3.5-omni",
        "deepseek_v4", "deepseek_v41", "deepseek-v4", "deepseek-v4.1", "mirage", "theta",
        "sam3_video", "sam3", "sam-3d-body", "sam3d_body_dinov3", "sam_3d_body", "sam3d_body",
        "universal_brain", "universal_brain_base", "universal-brain-base",
        "ltx_2_5_av", "ltx-2.5", "ltx_2_5", "ltx2.5", "ltx2_video", "ltx_video", "ltx-2.5-av",
        "ideogram_4_6", "ideogram-4.6", "ideogram_4_6_dev", "ideogram46", "ideogram46pipeline", "ideogram46transformer2dmodel",
        "flux3_klein", "flux3transformer", "flux3_image_klein", "flux_3_klein",
        "kandinsky_image_sr_2", "kandinsky-image-sr-2", "kandinsky_image_sr", "kandinskyimagesrbakedtransformer3dmodel",
        "magenta_realtime_3", "magenta-realtime-3",
    ]

    public static let vlmNoBatchModelTypes: Set<String> = [
        "qwen2_vl", "qwen2_5_vl", "qwen3_vl", "qwen3_vl_moe", "glm_ocr",
    ]

    public static let cliGatedDiffusionTypes: Set<String> = [
        "llada",
    ]

    public static func audit(
        implementedModelTypes: Set<String>,
        capabilitiesByType: [String: Set<String>],
        experimentalFlagsByType: [String: String] = HFReadinessClassifier.experimentalFlagByModelType,
        knownHFTypes: Set<String> = HFReadinessClassifier.knownGoTypes.union(Set(HFReadinessClassifier.experimentalFlagByModelType.keys)),
        unsupportedReferenceTypes: Set<String> = unimplementedReferenceModelTypes
    ) -> ModelCapabilitiesAuditReport {
        let normalizedImplemented = Set(implementedModelTypes.map { $0.lowercased() })
        let normalizedCapabilities = Dictionary(
            capabilitiesByType.map { ($0.key.lowercased(), $0.value) },
            uniquingKeysWith: { _, latest in latest }
        )
        let normalizedHFTypes = Set(knownHFTypes.map { $0.lowercased() })
        let normalizedExpFlags = Dictionary(
            experimentalFlagsByType.map { ($0.key.lowercased(), $0.value) },
            uniquingKeysWith: { _, latest in latest }
        )
        let normalizedUnsupported = Set(unsupportedReferenceTypes.map { $0.lowercased() })

        let missingCap = normalizedImplemented.filter { normalizedCapabilities[$0] == nil }.sorted()
        let missingHF = normalizedImplemented.filter { !normalizedHFTypes.contains($0) }.sorted()
        let unexpectedUnsupported = normalizedUnsupported.filter { normalizedCapabilities[$0] != nil }.sorted()
        let blockedUnsupported = normalizedUnsupported.filter { normalizedCapabilities[$0] == nil }.sorted()
        let kvDrift = expectedKVRefusingImplementedTypes
            .filter { normalizedImplemented.contains($0) }
            .filter { normalizedCapabilities[$0]?.contains(kvQuantizationFeatureKey) ?? true }
            .sorted()
        let flagMismatches = cliGatedDiffusionTypes
            .filter { normalizedExpFlags[$0] != "--experimental-dllm" }
            .sorted()

        let findings = collectFindings(
            missingCap: missingCap,
            missingHF: missingHF,
            unexpectedUnsupported: unexpectedUnsupported,
            kvDrift: kvDrift,
            flagMismatches: flagMismatches
        )
        return ModelCapabilitiesAuditReport(
            implementedModelTypes: normalizedImplemented.sorted(),
            capabilityModelTypes: normalizedCapabilities.keys.sorted(),
            missingCapabilityTypes: missingCap,
            missingHFCatalogTypes: missingHF,
            blockedUnsupportedTypes: blockedUnsupported,
            experimentalFlagMismatches: flagMismatches,
            kvRefusalMissingTypes: kvDrift,
            findings: findings
        )
    }

    public static func validateTop20Remediation(
        entries: [HFRepoSnapshotEntry],
        loadableModelTypes: Set<String>,
        limit: Int = 20
    ) -> Top20CoverageAudit {
        let remediated = Top20CoverageAudit.remediateSupportedNoGos(entries, loadableModelTypes: loadableModelTypes)
        return Top20CoverageAudit.audit(entries: remediated, loadableModelTypes: loadableModelTypes, limit: limit)
    }

    private static func collectFindings(
        missingCap: [String],
        missingHF: [String],
        unexpectedUnsupported: [String],
        kvDrift: [String],
        flagMismatches: [String]
    ) -> [ModelCapabilitiesAuditFinding] {
        var findings: [ModelCapabilitiesAuditFinding] = []
        for modelType in missingCap {
            findings.append(ModelCapabilitiesAuditFinding(
                kind: .missingCapabilityEntry, modelType: modelType,
                detail: "implemented model_type '\(modelType)' has no entry in ModelCapabilities.families"))
        }
        for modelType in missingHF {
            findings.append(ModelCapabilitiesAuditFinding(
                kind: .missingFromHFCatalog, modelType: modelType,
                detail: "implemented model_type '\(modelType)' is missing from HFReadinessClassifier catalog"))
        }
        for modelType in unexpectedUnsupported {
            findings.append(ModelCapabilitiesAuditFinding(
                kind: .unexpectedCapabilityOnUnsupportedFamily, modelType: modelType,
                detail: "unimplemented model_type '\(modelType)' must stay unverified/blocked"))
        }
        for modelType in kvDrift {
            findings.append(ModelCapabilitiesAuditFinding(
                kind: .kvRefusalDrift, modelType: modelType,
                detail: "model_type '\(modelType)' must disallow KV quantization so --kv-bits refuses cleanly"))
        }
        for modelType in flagMismatches {
            findings.append(ModelCapabilitiesAuditFinding(
                kind: .experimentalFlagMismatch, modelType: modelType,
                detail: "diffusion model_type '\(modelType)' must map to --experimental-dllm"))
        }
        return findings
    }
}
