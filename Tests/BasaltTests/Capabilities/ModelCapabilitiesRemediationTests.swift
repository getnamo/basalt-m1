import Foundation
import MLXLLM
import MLXLMCommon
import MLXVLM
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Remediation of #670 NO-GO model families across ModelCapabilities and HFCoverageSnapshotCore", .serialized)
struct ModelCapabilitiesRemediationTests {
    static let standardAttentionTypes: [String] = [
        "qwen2", "mistral", "mixtral", "phi", "phi3", "phimoe", "gemma",
        "glm4", "glm4_moe", "deepseek_v2", "deepseek-v2", "granite", "helium",
        "internlm2", "cohere", "starcoder2", "minicpm", "nanbeige", "openelm",
        "acereason", "smollm3", "ernie4_5", "olmoe", "olmo2", "bailing_moe",
        "nanochat", "lille-130m", "paligemma", "idefics3", "smolvlm",
        "fastvlm", "llava_qwen2", "pixtral",
        "granite_docling", "granite-docling", "granite_docling_v2",
        "deepseek_vl_v2", "deepseek-vl-v2", "unlimited_svg", "unlimited-svg",
    ]

    static let vlmNoBatchTypes: [String] = [
        "qwen2_vl", "qwen2_5_vl", "qwen3_vl", "qwen3_vl_moe", "glm_ocr",
    ]

    static let hybridSlidingOrMambaTypes: [String] = [
        "mistral3", "afmoe", "exaone4", "olmo3", "lfm2_vl", "lfm2-vl",
        "granitemoehybrid", "jamba",
    ]

    static let kvTrappingFullTypes: [String] = [
        "gemma2", "apertus", "bitnet", "glm4_moe_lite",
    ]

    static let conservativeImplementedTypes: [String] = [
        "whisper", "parakeet_tdt", "cohere_asr_v2", "llada", "nemotron_labs_diffusion",
        "flung", "flung_8b", "flung-8b", "theta",
        "sam3_video", "sam3", "sam-3d-body", "sam3d_body_dinov3", "sam_3d_body", "sam3d_body",
        "flux3_klein", "flux3transformer", "flux3_image_klein", "flux_3_klein",
        "kandinsky_image_sr_2", "kandinsky-image-sr-2", "kandinsky_image_sr", "kandinskyimagesrbakedtransformer3dmodel",
        "magenta_realtime_3", "magenta-realtime-3",
    ] + UniversalBrainBaseModel.supportedModelTypes

    static func allCandidateModelTypes() -> Set<String> {
        let base: [String] = standardAttentionTypes
            + vlmNoBatchTypes
            + hybridSlidingOrMambaTypes
            + kvTrappingFullTypes
            + conservativeImplementedTypes
            + [
                "llama", "qwen3", "qwen3_moe", "qwen3_next", "qwen3_5", "qwen3_5_moe",
                "qwen3_5_text", "qwen3_5_moe_text", "gemma3", "gemma3_text", "gemma3n",
                "gemma4", "gemma4_text", "gemma4_unified", "gemma4_unified_text",
                "gpt_oss", "mamba2", "baichuan_m1", "bailing_hybrid", "deepseek_v3",
                "deepseek-v3", "minicpm5_moe", "minicpm5-moe", "minicpm5", "photon",
                "paddleocr_vl", "deepseekocr", "deepseekocr_2", "nemotron_h",
                "nemotron_lightning", "nemotron-lightning", "nemotron_transcribe",
                "lfm2", "lfm2_moe", "ricursive", "rcr", "ripple", "muse_glimmer",
                "muse_glimmer_text", "muse-glimmer", "flint", "ouro", "huginn_raven",
                "iquestpltcoder", "raon1_nano", "raon1_mini", "prism_hadamard_qwen35",
                "rwkv7", "xlstm", "retnet",
            ]
            + ModelFamilyAliases.llmModelTypes
            + ModelFamilyAliases.vlmModelTypes
            + HyperConnectionModel.modelTypes
            + Qwen4Model.supportedModelTypes
            + Qwen4ExpModel.supportedModelTypes
            + AliceAIModel.supportedModelTypes
            + Mamba3Model.supportedModelTypes
            + GatedDeltaNet2Model.supportedModelTypes
            + [TTTModel.modelType]
            + TitansModel.modelTypes
            + LaCTModel.modelTypes
            + Inkling2Model.modelTypes
            + MoshiModel.supportedModelTypes
            + GraniteDoclingModel.supportedModelTypes
            + DeepseekVLV2Model.supportedModelTypes
            + MirageModel.supportedModelTypes
            + LTX25AVDiTModel.supportedModelTypes
            + Ideogram46Model.supportedModelTypes
        return Set(base.map { $0.lowercased() })
    }

    @Test("Every implemented Basalt, MLXLLM, MLXVLM, and speech model_type has an explicit ModelCapabilities row and HF catalog entry")
    func auditAllImplementedFamilies() async {
        await MLXInferenceEngine.registerAliases()
        let implemented = Self.allCandidateModelTypes()
        let capMap = ModelCapabilities.families.mapValues { Set($0.verified.map(\.rawValue)) }
        let report = ModelCapabilitiesAuditCore.audit(
            implementedModelTypes: implemented,
            capabilitiesByType: capMap
        )
        #expect(report.missingCapabilityTypes.isEmpty)
        #expect(report.missingHFCatalogTypes.isEmpty)
        #expect(report.kvRefusalMissingTypes.isEmpty)
        #expect(report.experimentalFlagMismatches.isEmpty)
        #expect(report.blockedUnsupportedTypes == ["alien_transformer_v9", "unsupported_v1"])
        #expect(report.passesAllInvariants)
    }

    @Test("Standard attention LLMs and VLMs match full attention capabilities without MTP")
    func standardAttentionFamilies() {
        let expected = Set(ModelCapabilities.Feature.allCases).subtracting([.mtp])
        for modelType in Self.standardAttentionTypes {
            #expect(ModelCapabilities.of(modelType: modelType)?.verified == expected, "\(modelType)")
        }
    }

    @Test("Non-batchable MLXVLM OCR and vision-language models verify attention features without batchedDecode")
    func vlmNoBatchFamilies() {
        let expected = Set(ModelCapabilities.Feature.allCases).subtracting([.mtp, .batchedDecode])
        for modelType in Self.vlmNoBatchTypes {
            #expect(ModelCapabilities.of(modelType: modelType)?.verified == expected, "\(modelType)")
        }
    }

    @Test("Hybrid sliding-window and Mamba attention models verify recurrent capabilities without CacheBlend or MTP")
    func hybridFamilies() {
        let expected = Set(ModelCapabilities.Feature.allCases).subtracting([.mtp, .cacheBlend])
        for modelType in Self.hybridSlidingOrMambaTypes {
            #expect(ModelCapabilities.of(modelType: modelType)?.verified == expected, "\(modelType)")
        }
        let gptOSSExpected: Set<ModelCapabilities.Feature> = [
            .speculativeLookup, .batchedDecode, .promptCacheReuse, .kvQuantization, .grammarJumpForward,
        ]
        #expect(ModelCapabilities.of(modelType: "gpt_oss")?.verified == gptOSSExpected)
        #expect(ModelCapabilities.of(modelType: "mamba2")?.verified == [.promptCacheReuse, .grammarJumpForward])
    }

    @Test("KV-trapping, speech, diffusion, and Wave 15 families keep explicit safe capability subsets and refuse --kv-bits")
    func kvRefusalAndSpecializedFamilies() {
        let fullNoKV: Set<ModelCapabilities.Feature> = [
            .speculativeLookup, .batchedDecode, .promptCacheReuse, .grammarJumpForward,
        ]
        for modelType in Self.kvTrappingFullTypes {
            #expect(ModelCapabilities.of(modelType: modelType)?.verified == fullNoKV, "\(modelType)")
        }
        #expect(ModelCapabilities.of(modelType: "gemma3n")?.verified == [.speculativeLookup, .promptCacheReuse, .grammarJumpForward])
        #expect(ModelCapabilities.of(modelType: "baichuan_m1")?.verified == [.grammarJumpForward])
        for modelType in Self.conservativeImplementedTypes {
            #expect(ModelCapabilities.of(modelType: modelType)?.verified == [], "\(modelType)")
        }
        #expect(ModelCapabilities.of(modelType: "minicpm5_moe")?.verified == Set(ModelCapabilities.Feature.allCases).subtracting([.mtp, .cacheBlend]))
        #expect(ModelCapabilities.of(modelType: "photon")?.verified == [.promptCacheReuse, .grammarJumpForward])

        for modelType in Self.kvTrappingFullTypes + ["gemma3n", "baichuan_m1", "whisper", "parakeet_tdt", "cohere_asr_v2", "llada", "flung", "mirage", "theta", "sam3_video", "sam3", "sam-3d-body", "sam3d_body_dinov3", "ltx_2_5_av", "ideogram_4_6", "magenta_realtime_3", "magenta-realtime-3"] {
            #expect(throws: BasaltError.self) {
                try ModelCapabilities.refuseUnverifiedKVBits(.q4, modelType: modelType, path: modelType)
            }
        }
    }

    @Test("Unimplemented families remain unverified and blocked, while llada requires --experimental-dllm")
    func unimplementedAndExperimentalGates() {
        #expect(ModelCapabilities.of(modelType: "alien_transformer_v9") == nil)
        #expect(ModelCapabilities.of(modelType: "unsupported_v1") == nil)
        #expect(throws: BasaltError.self) {
            try ModelCapabilities.refuseDiffusionWithoutFlag(dllm: false, modelType: "llada", path: "tiny")
        }
        #expect(throws: Never.self) {
            try ModelCapabilities.refuseDiffusionWithoutFlag(dllm: true, modelType: "llada", path: "tiny")
        }

        let entries: [HFRepoSnapshotEntry] = [
            ("mlx-community/Qwen2.5-7B-Instruct-4bit", "text-generation", "qwen2", 10_000),
            ("mlx-community/Mistral-7B-Instruct-v0.3-4bit", "text-generation", "mistral", 9_500),
            ("mlx-community/Qwen2-VL-7B-Instruct-4bit", "image-text-to-text", "qwen2_vl", 9_000),
            ("mlx-community/Qwen3-VL-8B-Instruct-4bit", "image-text-to-text", "qwen3_vl", 8_500),
            ("zai-org/GLM-OCR", "image-text-to-text", "glm_ocr", 8_000),
            ("mlx-community/whisper-large-v3-turbo", "automatic-speech-recognition", "whisper", 7_500),
            ("mlx-community/parakeet-tdt-0.6b-v2", "automatic-speech-recognition", "parakeet_tdt", 7_000),
            ("GSAI-ML/LLaDA-8B-Instruct", "text-generation", "llada", 6_500),
            ("openbmb/MiniCPM5-MoE", "text-generation", "minicpm5_moe", 6_000),
            ("org/FLUNG-8B", "text-generation", "flung", 5_500),
            ("org/PHOTON-7B", "text-generation", "photon", 5_000),
            ("rapid-mlx/Ling-3.0-tiny-MLX-4bit", "text-generation", "bailing_hybrid", 4_500),
            ("mlx-community/gemma-2-9b-it-4bit", "text-generation", "gemma2", 4_000),
            ("mlx-community/DeepSeek-V2-Lite-Chat-4bit", "text-generation", "deepseek_v2", 3_500),
            ("ibm-granite/granite-docling-258M", "image-text-to-text", "granite_docling", 3_000),
            ("deepseek-ai/deepseek-vl2-tiny", "image-text-to-text", "deepseek_vl_v2", 2_500),
            ("unknown/mystery-arch", "text-generation", "alien_transformer_v9", 2_000),
        ].map { id, tag, kind, dl in
            HFRepoSnapshotEntry(
                id: id,
                downloads: dl,
                metadata: HFRepoMetadata(pipelineTag: tag, modelType: kind, tags: ["mlx", "safetensors"]),
                readiness: .blocked(reason: "pending")
            )
        }
        let audit = ModelCapabilitiesAuditCore.validateTop20Remediation(
            entries: entries,
            loadableModelTypes: Self.allCandidateModelTypes()
        )
        #expect(audit.passesSupportedNoGoInvariant)
        #expect(audit.unactionedSupportedNoGoIDs.isEmpty)
        #expect(audit.goCount == 15)
        #expect(audit.experimentalCount == 1)
        #expect(audit.blockedCount == 1)
    }
}
