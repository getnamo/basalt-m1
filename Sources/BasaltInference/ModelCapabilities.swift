import BasaltCore
import Foundation
import MLXLLM
import MLXLMCommon
import MLXVLM

public enum ModelFamilyAliases {
    public static let llmModelTypes: [String] = [
        "lfm3", "lfm-3", "lfm3_moe", "lfm-3-moe",
        "deepseek", "deepseek_v2", "deepseek-v2", "deepseek_v3", "deepseek-v3", "deepseek_v4", "deepseek_v41", "hy_v3",
        "gigachat4", "gigachat-4", "gigachat_4",
        "mimo", "mimo_v2_flash", "mimo-v2-flash",
        "minimax", "minimax_m1", "minimax-m1", "minimax_m2", "minimax-m2",
        "bitnet", "bitnet_b1_58", "bitnet-b1.58",
        "falcon_h1", "falcon-h1",
        "hunyuan", "hunyuan_mt", "hunyuan-mt", "hunyuan_v1_dense",
    ]

    public static let vlmModelTypes: [String] = [
        "lfm2_vl", "lfm2-vl", "lfm3_vl", "lfm3-vl", "lfm3_audio", "lfm3-audio", "lfm3_omni", "lfm3-omni", "gigachat3_5_omni", "gigachat3_5",
        "granite_docling", "granite-docling", "granite_docling_v2",
        "deepseek_vl_v2", "deepseek-vl-v2", "unlimited_svg", "unlimited-svg",
    ]

    public static func registerAll() async {
        let llm = LLMTypeRegistry.shared
        let decoder = JSONDecoder.json5()
        await registerQwen3Variants(llm: llm, vlm: VLMTypeRegistry.shared, decoder: decoder)
        await llm.registerModelType("lfm-3") { LFM3Model(try decoder.decode(LFM3Configuration.self, from: $0)) }
        for type in ["lfm3_moe", "lfm-3-moe"] {
            await llm.registerModelType(type) { LFM2MoEModel(try decoder.decode(LFM2MoEConfiguration.self, from: $0)) }
        }
        await llm.registerModelType("deepseek-v2") { DeepseekV2Model(try decoder.decode(DeepseekV2Configuration.self, from: $0)) }
        await llm.registerModelType("deepseek-v3") { DeepseekV3Model(try decoder.decode(DeepseekV3Configuration.self, from: $0)) }
        await llm.registerModelType("mimo-v2-flash") { MiMoV2FlashModel(try decoder.decode(MiMoV2FlashConfiguration.self, from: $0)) }
        for type in ["minimax_m1", "minimax-m1", "minimax_m2", "minimax-m2"] {
            await llm.registerModelType(type) { MiniMaxModel(try decoder.decode(MiniMaxConfiguration.self, from: $0)) }
        }
        for type in ["bitnet_b1_58", "bitnet-b1.58"] {
            await llm.registerModelType(type) { BitnetModel(try decoder.decode(BitnetConfiguration.self, from: $0)) }
        }
        await llm.registerModelType("falcon-h1") { FalconH1Model(try decoder.decode(FalconH1Configuration.self, from: $0)) }
        for type in ["hunyuan", "hunyuan_mt", "hunyuan-mt"] {
            await llm.registerModelType(type) { HunyuanModel(try decoder.decode(HunyuanConfiguration.self, from: $0)) }
        }
        await registerFastWeightModels()
    }

    private static let registerQwen3ProcessorResolver: Void = {
        VLMProcessorLoadingRegistry.shared.register(Qwen3VariantProcessorLoadingResolver())
    }()

    private static func registerQwen3Variants(
        llm: ModelTypeRegistry<LanguageModel>, vlm: ModelTypeRegistry<LanguageModel>, decoder: JSONDecoder
    ) async {
        _ = registerQwen3ProcessorResolver
        for type in ["qwen3_8", "qwen3.8", "qwen3_6", "qwen3.6"] {
            await llm.registerModelType(type) { MLXLLM.Qwen35Model(try decoder.decode(MLXLLM.Qwen35Configuration.self, from: $0)) }
            await vlm.registerModelType(type) { MLXVLM.Qwen35(try decoder.decode(MLXVLM.Qwen35Configuration.self, from: $0)) }
        }
        for type in ["qwen3_8_moe", "qwen3.8_moe", "qwen3_6_moe", "qwen3.6_moe"] {
            await llm.registerModelType(type) { MLXLLM.Qwen35MoEModel(try decoder.decode(MLXLLM.Qwen35Configuration.self, from: $0)) }
            await vlm.registerModelType(type) { MLXVLM.Qwen35MoE(try decoder.decode(MLXVLM.Qwen35Configuration.self, from: $0)) }
        }
        let textTypes = ["qwen3_5_moe_text", "qwen3_6_text", "qwen3.6_text", "qwen3_6_moe_text", "qwen3_8_text", "qwen3.8_text", "qwen3_8_moe_text", "qwen3.8_moe_text"]
        for type in textTypes {
            await llm.registerModelType(type) { Qwen35TextModel(try decoder.decode(Qwen35TextConfiguration.self, from: $0)) }
        }
    }

    private static func registerFastWeightModels() async {
        let registry = LLMTypeRegistry.shared
        await registry.registerModelType(TTTModel.modelType) { data in try TTTModel(configurationData: data) }
        for type in TitansModel.modelTypes {
            await registry.registerModelType(type) { data in try TitansModel(configurationData: data) }
        }
        for type in LaCTModel.modelTypes {
            await registry.registerModelType(type) { data in try LaCTModel(configurationData: data) }
        }
    }
}

struct ModelCapabilities: Equatable, Sendable {
    enum Feature: String, CaseIterable, Sendable {
        case speculativeLookup = "speculative lookup"
        case mtp = "MTP"
        case batchedDecode = "batched decode"
        case promptCacheReuse = "prompt-cache reuse"
        case cacheBlend = "CacheBlend"
        case kvZones = "KV zones"
        case kvQuantization = "KV quantization"
        case kvHeadSplit = "KV head split"
        case quest = "Quest"
        case grammarJumpForward = "grammar jump-forward"
    }

    let verified: Set<Feature>

    static let unrestricted = ModelCapabilities(verified: Set(Feature.allCases))
    static let conservative = ModelCapabilities(verified: [])

    func allows(_ feature: Feature) -> Bool { verified.contains(feature) }

    func kvBits(_ precision: KVPrecision?) -> Int? {
        allows(.kvQuantization) && precision?.turbo != true && precision?.isKVarN != true && precision?.isGaugeRoPE != true
            ? precision?.uniform.keyBits : nil
    }

    func kvScheme(_ precision: KVPrecision?) -> String? { allows(.kvQuantization) ? precision?.scheme : nil }

    static let peftKVCoDesignModelTypes: Set<String> = [
        "llama", "qwen3", "hunyuan", "hunyuan_mt", "hunyuan-mt", "hunyuan_v1_dense",
        "gemma3", "gemma3_text", "gemma4", "gemma4_text", "gemma4_unified", "gemma4_unified_text",
    ]

    static func supportsPEFTKVCoDesign(modelType: String?) -> Bool {
        modelType.map { peftKVCoDesignModelTypes.contains($0.lowercased()) } ?? false
    }

    static func refuseUnsupportedPEFTKVCoDesign(
        _ coDesign: PEFTKVCoDesignConfig, config: [String: Any]?, modelType: String?, path: String
    ) throws(BasaltError) {
        guard coDesign.sharedALoRAKV || coDesign.patchKV != nil else { return }
        let resolvedType = modelType?.lowercased() ?? "none"
        let textCfg = (config?["text_config"] as? [String: Any]) ?? config
        let isMoE = (textCfg?["enable_moe_block"] as? Bool == true)
            || ((textCfg?["num_experts"] as? Int ?? 0) > 0)
            || ((textCfg?["n_routed_experts"] as? Int ?? 0) > 0)
        guard supportsPEFTKVCoDesign(modelType: modelType), !isMoE else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "PEFT+KV co-design (--shared-a-kv / --patch-kv) requires dense attention layers and is refused on hybrid/SSM/MoE model_type '\(resolvedType)'")
        }
    }

    static func of(modelType: String?) -> ModelCapabilities? {
        modelType.flatMap { families[$0.lowercased()] }
    }

    func resolving(for model: any LanguageModel) -> ModelCapabilities {
        var resolved = resolving(supportsBatchedDecode: BatchedTokenIterator.supportsBatchedDecode(model))
        if model is Qwen4MoeVLModel {
            resolved = ModelCapabilities(verified: resolved.verified.subtracting([.mtp]))
        }
        return resolved
    }

    func resolving(supportsBatchedDecode: Bool) -> ModelCapabilities {
        supportsBatchedDecode
            ? self
            : ModelCapabilities(verified: verified.subtracting([.batchedDecode]))
    }

    static let diffusionModelTypes: Set<String> = [LLaDAModel.modelType]

    static func refuseDiffusionWithoutFlag(dllm: Bool, modelType: String?, path: String) throws(BasaltError) {
        guard !dllm, let modelType, diffusionModelTypes.contains(modelType.lowercased()) else { return }
        throw .modelConfigurationInvalid(
            path: path,
            reason: "model_type '\(modelType)' is a masked-diffusion language model and cannot decode token by token; serve it with --experimental-dllm (#819)")
    }

    static func refuseIncompleteCheckpoint(at directory: URL, modelType: String?, path: String) throws(BasaltError) {
        let files = (try? FileManager.default.contentsOfDirectory(atPath: directory.path)) ?? []
        if !files.contains(where: { $0.hasSuffix(".safetensors") }), files.contains(where: { $0.hasSuffix(".npz") }) {
            throw .modelConfigurationInvalid(path: path, reason: "the weights are an .npz archive (the old mlx-examples layout) and basalt reads only safetensors; use a safetensors build of this model or convert the archive")
        }
        guard modelType == WhisperModel.modelType, !files.contains("tokenizer.json") else { return }
        let source = WhisperTokenizerSource.repository(config: ModelCache.config(at: directory)) ?? "the matching openai/whisper-* repository"
        throw .modelConfigurationInvalid(path: path, reason: "this Whisper checkpoint ships no tokenizer.json; download the model again with basalt models download, which fetches it from \(source), or copy it into the folder")
    }

    static let qwen35DenseModelTypes: [String] = [
        "qwen3_5", "qwen3_5_text", "qwen3_6", "qwen3.6", "qwen3_6_text", "qwen3.6_text",
        "qwen3_8", "qwen3.8", "qwen3_8_text", "qwen3.8_text",
    ]

    static let qwen35MoEModelTypes: [String] = [
        "qwen3_5_moe", "qwen3_5_moe_text", "qwen3_6_moe", "qwen3.6_moe", "qwen3_6_moe_text", "qwen3.6_moe_text",
        "qwen3_8_moe", "qwen3.8_moe", "qwen3_8_moe_text", "qwen3.8_moe_text",
    ]

    static let gaugeRoPEModelTypes: Set<String> = Set(qwen35DenseModelTypes + qwen35MoEModelTypes)

    static func gaugeRoPELayout(
        _ precision: KVPrecision?, config: [String: Any]?, ropeYarn: Double?, path: String
    ) throws(BasaltError) -> GaugeRoPELayout? {
        guard precision?.isGaugeRoPE == true else { return nil }
        let modelType = (config?["model_type"] as? String)?.lowercased() ?? "none"
        guard gaugeRoPEModelTypes.contains(modelType) else {
            let why = modelType.hasPrefix("gemma4")
                ? "Gemma 4 rotates only part of each global-layer head with proportional RoPE (p-RoPE) and attends over the whole cache itself, so the per-frequency latent basis does not apply"
                : "the per-frequency latent basis is verified only on Qwen 3.5, 3.6 and 3.8 (qwen3_5)"
            throw .modelConfigurationInvalid(
                path: path, reason: "model_type '\(modelType)' cannot serve --kv-bits gaugerope (experimental, #647): \(why); serve it without --kv-bits gaugerope")
        }
        guard ropeYarn == nil, let layout = config.flatMap(GaugeRoPELayout.init(config:)) else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "--kv-bits gaugerope inverts plain RoPE (rope_type default with rope_theta) to build its position-independent code, and this checkpoint's RoPE is \(ropeYarn == nil ? "not plain" : "staged with --rope-yarn"); serve it without --kv-bits gaugerope (#647)")
        }
        return layout
    }

    static func unverifiedWarning(modelType: String?) -> String {
        "unverified model family '\(modelType ?? "no model_type")': features \(Feature.allCases.map(\.rawValue).joined(separator: ", ")) stay off"
    }

    static let families: [String: ModelCapabilities] = Dictionary(
        uniqueKeysWithValues: (coreCapabilityRows() + specializedCapabilityRows()).flatMap { types, cap in
            types.map { ($0, cap) }
        }
    )

    private static func coreCapabilityRows() -> [([String], ModelCapabilities)] {
        let all = Set(Feature.allCases)
        let attention = ModelCapabilities(verified: all.subtracting([.mtp]))
        let vlmNoBatch = ModelCapabilities(verified: all.subtracting([.mtp, .batchedDecode]))
        let qwen35 = ModelCapabilities(verified: all.subtracting([.cacheBlend]))
        let recurrent = ModelCapabilities(verified: all.subtracting([.mtp, .cacheBlend]))
        let nemotron = ModelCapabilities(verified: all.subtracting([.cacheBlend]))
        let gemma3 = ModelCapabilities(verified: all.subtracting([.mtp, .cacheBlend, .batchedDecode]))
        let gemma4 = ModelCapabilities(verified: all.subtracting([.mtp]))
        let gemma4Drafting = ModelCapabilities(verified: all)
        let standardAttention: [String] = [
            "llama", "qwen2", "qwen3", "qwen3_moe", "mistral", "mixtral", "phi", "phi3", "phimoe", "gemma",
            "glm4", "glm4_moe", "deepseek_v2", "deepseek-v2", "granite", "helium", "internlm2", "cohere",
            "starcoder2", "minicpm", "nanbeige", "openelm", "acereason", "smollm3", "ernie4_5", "olmoe",
            "olmo2", "bailing_moe", "nanochat", "lille-130m", "mimo", "minimax", "minimax_m1", "minimax-m1",
            "minimax_m2", "minimax-m2", "hunyuan", "hunyuan_mt", "hunyuan-mt", "hunyuan_v1_dense",
            "paligemma", "idefics3", "smolvlm", "fastvlm", "llava_qwen2", "pixtral",
        ]
        let recurrentTypes: [String] = [
            NemotronTranscribeModel.modelType, "lfm2", "lfm2_moe", "lfm2_vl", "lfm2-vl", "lfm3", "lfm-3",
            "lfm3_moe", "lfm-3-moe", "lfm3_vl", "lfm3-vl", "lfm3_audio", "lfm3-audio", "lfm3_omni", "lfm3-omni",
            "mimo_v2_flash", "mimo-v2-flash", "mistral3", "afmoe", "exaone4", "olmo3", "granitemoehybrid",
            "jamba", RicursiveModel.modelType, RicursiveModel.aliasModelType, "rcr",
            MuseGlimmerTextModel.multimodalModelType, MuseGlimmerTextModel.modelType, "muse-glimmer",
        ]
        return [
            (standardAttention + GraniteDoclingModel.supportedModelTypes + DeepseekVLV2Model.supportedModelTypes, attention),
            (["qwen2_vl", "qwen2_5_vl", "qwen3_vl", "qwen3_vl_moe", "glm_ocr"], vlmNoBatch),
            (qwen35DenseModelTypes + [PrismHadamard.modelType, "lumine2", "lumine_2", "lumine2_en"] + qwen35MoEModelTypes, qwen35),
            ([NemotronLightningModel.modelType, NemotronLightningModel.aliasModelType, "nemotron-lightning"], nemotron),
            (recurrentTypes, recurrent),
            (["gemma3", "gemma3_text"], gemma3),
            (["gemma4_text", "gemma4_unified_text", "cellgemma", "cellgemma_e4b"], gemma4),
            (["gemma4", "gemma4_unified", "gemma4_moe"], gemma4Drafting),
        ]
    }

    private static func specializedCapabilityRows() -> [([String], ModelCapabilities)] {
        let all = Set(Feature.allCases)
        let attention = ModelCapabilities(verified: all.subtracting([.mtp]))
        let flint = ModelCapabilities(verified: [.speculativeLookup, .batchedDecode, .promptCacheReuse, .kvQuantization, .grammarJumpForward])
        let falconH1 = ModelCapabilities(verified: [.speculativeLookup, .promptCacheReuse, .kvQuantization, .grammarJumpForward])
        let rwkv7 = ModelCapabilities(verified: [.promptCacheReuse, .grammarJumpForward])
        let hyperConnection = ModelCapabilities(verified: [.speculativeLookup, .batchedDecode, .promptCacheReuse, .kvQuantization, .quest, .grammarJumpForward])
        let mamba3 = ModelCapabilities(verified: [.promptCacheReuse, .grammarJumpForward])
        let raon1 = ModelCapabilities(verified: [.speculativeLookup, .promptCacheReuse, .grammarJumpForward])
        let attentionNoKV = ModelCapabilities(verified: all.subtracting([.mtp, .cacheBlend, .kvQuantization, .kvZones, .kvHeadSplit, .quest]))
        return [
            ([FlintModel.modelType, OuroModel.modelType, HuginnModel.modelType, "gpt_oss", ErgoModel.modelType], flint),
            (["gemma3n", PLTModel.modelType, Raon1NanoModel.modelType, Raon1MiniModel.modelType, MirageModel.modelType], raon1),
            (HyperConnectionModel.modelTypes, hyperConnection),
            (["falcon_h1", "falcon-h1"], falconH1),
            ([BailingHybridModel.modelType], ModelCapabilities(verified: [.batchedDecode, .promptCacheReuse, .grammarJumpForward])),
            (GigaChat4Model.supportedModelTypes, ModelCapabilities(verified: [.batchedDecode, .promptCacheReuse, .grammarJumpForward])),
            (["gigachat3_5_omni", "gigachat3_5", "gigachat-3.5-omni"], mamba3),
            (["deepseek_v4", "deepseek_v41", "deepseek-v4", "deepseek-v4.1"], ModelCapabilities(verified: [.mtp, .promptCacheReuse, .grammarJumpForward])),
            (Qwen4Model.supportedModelTypes, mamba3),
            (Qwen4ExpModel.supportedModelTypes, ModelCapabilities(verified: [.mtp, .promptCacheReuse, .grammarJumpForward])),
            (AliceAIModel.supportedModelTypes, ModelCapabilities(verified: [.mtp, .promptCacheReuse, .grammarJumpForward])),
            (["deepseek_v3", "deepseek-v3"], ModelCapabilities(verified: [.speculativeLookup, .batchedDecode, .promptCacheReuse, .grammarJumpForward])),
            (["hy_v3", "deepseek"], attention),
            ([RWKV7Model.modelType, XLSTMModel.modelType, RetNetModel.modelType], rwkv7),
            (Mamba3Model.supportedModelTypes + ["mamba2", "qwen3_next"], mamba3),
            (GatedDeltaNet2Model.supportedModelTypes, ModelCapabilities(verified: [.batchedDecode, .promptCacheReuse, .grammarJumpForward])),
            ([TTTModel.modelType] + TitansModel.modelTypes + LaCTModel.modelTypes, rwkv7),
            (Inkling2Model.modelTypes, ModelCapabilities(verified: [.speculativeLookup, .mtp, .promptCacheReuse, .grammarJumpForward])),
            ([PaddleOCRVL.modelType, DeepSeekOCR.modelType, DeepSeekOCR2.modelType, "gemma2", "apertus", "bitnet", "bitnet_b1_58", "bitnet-b1.58", "glm4_moe_lite"], attentionNoKV),
            (["baichuan_m1"], ModelCapabilities(verified: [.grammarJumpForward])),
            (MoshiModel.supportedModelTypes, attention),
            (MiniCPM5MoEModel.supportedModelTypes, ModelCapabilities(verified: all.subtracting([.mtp, .cacheBlend]))),
            (FLUNGModel.supportedModelTypes + UniversalBrainBaseModel.supportedModelTypes + SAM3VideoModel.supportedModelTypes + SAM3DBodyDINOv3Model.supportedModelTypes + [LLaDAModel.modelType, "nemotron_labs_diffusion", WhisperModel.modelType, ParakeetModel.modelType, CohereAsrV2Model.modelType, ThetaModel.modelType] + LTX25AVDiTModel.supportedModelTypes + Ideogram46Model.supportedModelTypes + Flux3KleinModel.supportedModelTypes + KandinskyImageSR2Model.supportedModelTypes + MagentaRealtime3Model.supportedModelTypes, ModelCapabilities(verified: [])),
            (PHOTONModel.supportedModelTypes, mamba3),
        ]
    }
}

extension ModelCapabilities {
    static func refuseUnverifiedKVBits(_ precision: KVPrecision?, modelType: String?, path: String) throws(BasaltError) {
        guard precision != nil, of(modelType: modelType)?.allows(.kvQuantization) != true else { return }
        if let modelType, ["deepseek_v3", "deepseek-v3"].contains(modelType.lowercased()) {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "model_type '\(modelType)' caches the MLA latent (kv_lora_rank + qk_rope_head_dim per token, #924), and a quantized cache would mix it with per-head keys mid-sequence, so --kv-bits cannot apply; serve it without --kv-bits or with --kv-bits auto")
        }
        if let modelType, ["deepseek_v4", "deepseek_v41", "deepseek-v4", "deepseek-v4.1"].contains(modelType.lowercased()) {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "model_type '\(modelType.lowercased())' stores an absorbed MQA-512 / DSA latent KV cache (kv_lora_rank + qk_rope_head_dim), so --kv-bits cannot apply; serve it without --kv-bits or with --kv-bits auto")
        }
        if let modelType, ([BailingHybridModel.modelType, Raon1NanoModel.modelType, Raon1MiniModel.modelType] + GigaChat4Model.supportedModelTypes + ["gigachat3_5_omni", "gigachat3_5", "gigachat-3.5-omni"]).contains(modelType.lowercased()) {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "model_type '\(modelType.lowercased())' stores an absorbed MLA latent KV cache (kv_lora_rank + qk_rope_head_dim), so --kv-bits cannot apply; serve it without --kv-bits or with --kv-bits auto")
        }
        throw .modelConfigurationInvalid(
            path: path,
            reason: "model_type '\(modelType ?? "none")' has no verified quantized KV cache, so --kv-bits cannot apply; serve it without --kv-bits or with --kv-bits auto")
    }
}

package struct Qwen3VariantProcessorLoadingResolver: VLMProcessorLoadingResolver {
    static let denseVLMTypes: Set<String> = ["qwen3_6", "qwen3.6", "qwen3_8", "qwen3.8"]
    static let moeVLMTypes: Set<String> = ["qwen3_6_moe", "qwen3.6_moe", "qwen3_8_moe", "qwen3.8_moe"]
    static let allQwen35VLMTypes: Set<String> = denseVLMTypes.union(moeVLMTypes).union(["qwen3_5", "qwen3_5_moe"])

    package init() {}

    package func fallbackProcessorConfiguration(
        for context: VLMProcessorLoadingContext
    ) throws -> VLMProcessorConfiguration? {
        let lowered = context.modelType.lowercased()
        let canonical: String
        if Self.denseVLMTypes.contains(lowered) {
            canonical = "qwen3_5"
        } else if Self.moeVLMTypes.contains(lowered) {
            canonical = "qwen3_5_moe"
        } else {
            return nil
        }
        let remapped = VLMProcessorLoadingContext(
            modelId: context.modelId, modelType: canonical, configurationData: context.configurationData)
        return try Qwen35ProcessorLoadingResolver().fallbackProcessorConfiguration(for: remapped)
    }

    package func processorType(
        for context: VLMProcessorLoadingContext,
        declaredProcessorType: String?
    ) throws -> String? {
        guard Self.allQwen35VLMTypes.contains(context.modelType.lowercased()) else { return nil }
        if let declaredProcessorType, !declaredProcessorType.isEmpty,
           !declaredProcessorType.hasPrefix("Qwen2VLImageProcessor") {
            return declaredProcessorType
        }
        return "Qwen3VLProcessor"
    }
}
