import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXLLM
import MLXVLM
@testable import BasaltInference

enum TinyModel {
    enum Family: String, CaseIterable, Sendable {
        case qwen3Small, qwen3, qwen3HeadDim32, qwen35, qwen35Moe, qwen3Next, qwen4, qwen4Exp, qwen4ExpLatent, qwen4Moe, gemma3, gemma4, gemma4Moe, gemma4KEqV, gemma4KEqV512, gemma4Unified, gemma4Vision, inkling2Loop, qwen3Moe, sigmoidMoe, nemotronH, lfm2, lfm2Moe, lfm3, lfm3VL, lfm3Audio, lfm3Omni, prism, paddleOCR, deepSeekOCR, deepSeekOCR2, graniteDocling, deepseekVLV2, unlimitedSVG, flint, ricursive, museGlimmer, museGlimmerText, ltxVideo, kandinskyCrossDiT, moeVideoDiT, ideogram46, bailingHybrid, ouro, llada, flung, huginn, rwkv7, retnet, xlstm, mhc, mamba3Siso, mamba3Mimo, gdn2, tttLinear, tttMlp, titans, lact, plt, deepseekV3, hyV3, hunyuanV1Dense, gigachatAudio, gigachat4, deepseekV1, aliceAI, raon1Nano, raon1Mini, moshi, minicpm5Moe, photon, gigachat35Omni, deepseekV4, cohereAsrV2, ergo, mirage, theta, sam3Video, sam3DBody, universalBrainBase, flux3Klein, kandinskyImageSR2, magentaRealtime3

        var decodesTokenByToken: Bool { self != .llada && self != .flung && self != .theta && self != .sam3Video && self != .sam3DBody && self != .universalBrainBase && self != .ideogram46 && self != .flux3Klein && self != .kandinskyImageSR2 && self != .magentaRealtime3 }

        func model(_ config: Data) throws -> any LanguageModel {
            let decoder = JSONDecoder.json5()
            return switch self {
            case .qwen3Small, .qwen3, .qwen3HeadDim32: Qwen3Model(try decoder.decode(Qwen3Configuration.self, from: config))
            case .qwen35, .qwen35Moe: Qwen35TextModel(try decoder.decode(Qwen35TextConfiguration.self, from: config))
            case .gemma3: Gemma3TextModel(try decoder.decode(Gemma3TextConfiguration.self, from: config))
            case .gemma4, .gemma4Moe, .gemma4KEqV, .gemma4KEqV512: Gemma4TextModel(try decoder.decode(Gemma4TextConfiguration.self, from: config))
            case .qwen3Moe, .deepseekV3, .hyV3, .hunyuanV1Dense, .deepseekV1, .gigachatAudio: try attentionMoEModel(config, decoder: decoder)
            case .sigmoidMoe, .nemotronH: NemotronHModel(try decoder.decode(NemotronHConfiguration.self, from: config))
            case .lfm2: LFM2Model(try decoder.decode(LFM2Configuration.self, from: config))
            case .lfm2Moe: LFM2MoEModel(try decoder.decode(LFM2MoEConfiguration.self, from: config))
            case .prism: MLXLLM.Qwen35Model(try decoder.decode(MLXLLM.Qwen35Configuration.self, from: config))
            case .flint: FlintModel(try decoder.decode(FlintConfiguration.self, from: config).validated())
            case .ricursive: RicursiveModel(try decoder.decode(RicursiveConfiguration.self, from: config).validated())
            case .museGlimmerText: MuseGlimmerTextModel(try MuseGlimmerTextConfiguration.decodeFlexible(from: config))
            case .ltxVideo, .kandinskyCrossDiT, .moeVideoDiT, .ideogram46: try videoModel(config, decoder: decoder)
            case .gemma4Unified, .gemma4Vision, .paddleOCR, .deepSeekOCR, .deepSeekOCR2, .graniteDocling, .deepseekVLV2, .unlimitedSVG, .museGlimmer, .inkling2Loop, .qwen3Next, .qwen4, .qwen4Exp, .qwen4ExpLatent, .qwen4Moe, .bailingHybrid, .ouro, .llada, .flung, .huginn, .rwkv7, .retnet, .xlstm, .mhc, .mamba3Siso, .mamba3Mimo, .gdn2, .lfm3, .lfm3VL, .lfm3Audio, .lfm3Omni, .tttLinear, .tttMlp, .titans, .lact, .plt, .aliceAI, .raon1Nano, .raon1Mini, .moshi, .minicpm5Moe, .photon, .gigachat4, .gigachat35Omni, .deepseekV4, .cohereAsrV2, .ergo, .mirage, .theta, .sam3Video, .sam3DBody, .universalBrainBase, .flux3Klein, .kandinskyImageSR2, .magentaRealtime3: try multimodalModel(config, decoder: decoder)
            }
        }

        private func attentionMoEModel(_ config: Data, decoder: JSONDecoder) throws -> any LanguageModel {
            if self == .deepseekV3 { return DeepseekV3Model(try decoder.decode(DeepseekV3Configuration.self, from: config)) }
            if self == .hyV3 { return HYV3Model(try decoder.decode(HYV3Configuration.self, from: config)) }
            if self == .deepseekV1 { return DeepseekV1Model(try decoder.decode(DeepseekV1Configuration.self, from: config)) }
            if self == .gigachatAudio { return try gigachatAudioModel(config) }
            return try extraAttentionModel(config, decoder: decoder)
        }

        private func videoModel(_ config: Data, decoder: JSONDecoder) throws -> any LanguageModel {
            if self == .ideogram46 { return try Ideogram46Model(configurationData: config) }
            let decoded = try decoder.decode(VideoDiTConfiguration.self, from: config)
            if self == .ltxVideo { return LTX25AVDiTModel(decoded) }
            if self == .kandinskyCrossDiT { return KandinskyCrossDiTModel(decoded) }
            return MoEVideoDiTModel(decoded)
        }

        private func multimodalModel(_ config: Data, decoder: JSONDecoder) throws -> any LanguageModel {
            if [.gemma4Unified, .gemma4Vision].contains(self) { return try TinyGemma4Unified.model(config) }
            if self == .inkling2Loop { return try Inkling2Model(configurationData: config) }
            if self == .qwen3Next { return Qwen3NextModel(try decoder.decode(Qwen3NextConfiguration.self, from: config)) }
            if self == .bailingHybrid { return try BailingHybridModel(configurationData: config) }
            if self == .ouro { return try OuroModel(configurationData: config) }
            if self == .llada { return try LLaDAModel(configurationData: config) }
            if self == .huginn { return try HuginnModel(configurationData: config) }
            if self == .rwkv7 { return try RWKV7Model(configurationData: config) }
            if let recurrent = try recurrentModel(config) { return recurrent }
            if let fastWeight = try fastWeightModel(config) { return fastWeight }
            return try vlmOrSpeechModel(config, decoder: decoder)
        }

        private func vlmOrSpeechModel(_ config: Data, decoder: JSONDecoder) throws -> any LanguageModel {
            if let mediaOrAudio = try mediaOrAudioModel(config) { return mediaOrAudio }
            if self == .plt { return try PLTModel(configurationData: config) }
            if self == .paddleOCR { return PaddleOCRVL(try decoder.decode(PaddleOCRVLConfiguration.self, from: config)) }
            if self == .deepSeekOCR { return DeepSeekOCR(try decoder.decode(DeepSeekOCRConfiguration.self, from: config).validated()) }
            if self == .graniteDocling { return try GraniteDoclingModel(configurationData: config) }
            if self == .deepseekVLV2 || self == .unlimitedSVG { return try DeepseekVLV2Model(configurationData: config) }
            if self == .museGlimmer { return MuseGlimmerVLM(try decoder.decode(MuseGlimmerConfiguration.self, from: config)) }
            if self == .cohereAsrV2 { return try CohereAsrV2Model(configurationData: config) }
            return DeepSeekOCR2(try decoder.decode(DeepSeekOCR2Configuration.self, from: config).validated())
        }

        private func mediaOrAudioModel(_ config: Data) throws -> (any LanguageModel)? {
            if self == .theta { return try ThetaModel(configurationData: config) }
            if self == .sam3Video { return try SAM3VideoModel(configurationData: config) }
            if self == .sam3DBody { return try SAM3DBodyDINOv3Model(configurationData: config) }
            if self == .universalBrainBase { return try UniversalBrainBaseModel(configurationData: config) }
            if self == .flux3Klein { return try Flux3KleinModel(configurationData: config) }
            if self == .kandinskyImageSR2 { return try KandinskyImageSR2Model(configurationData: config) }
            if self == .magentaRealtime3 { return try MagentaRealtime3Model(configurationData: config) }
            return nil
        }

        var weightScale: Float {
            switch self {
            case .qwen3Small, .gemma3: 4
            case .qwen3, .qwen3HeadDim32, .gemma4, .gemma4Moe, .gemma4KEqV, .gemma4KEqV512, .gemma4Unified, .gemma4Vision, .inkling2Loop, .qwen35, .qwen35Moe, .qwen3Next, .qwen4, .qwen4Exp, .qwen4ExpLatent, .qwen4Moe, .qwen3Moe, .sigmoidMoe, .nemotronH, .lfm2, .lfm2Moe, .lfm3, .lfm3VL, .lfm3Audio, .lfm3Omni, .prism, .paddleOCR, .deepSeekOCR, .deepSeekOCR2, .graniteDocling, .deepseekVLV2, .unlimitedSVG, .flint, .ricursive, .museGlimmer, .museGlimmerText, .ltxVideo, .kandinskyCrossDiT, .moeVideoDiT, .ideogram46, .bailingHybrid, .ouro, .llada, .flung, .huginn, .rwkv7, .retnet, .xlstm, .mhc, .mamba3Siso, .mamba3Mimo, .gdn2, .tttLinear, .tttMlp, .titans, .lact, .plt, .deepseekV3, .hyV3, .hunyuanV1Dense, .deepseekV1, .aliceAI, .raon1Nano, .raon1Mini, .moshi, .minicpm5Moe, .photon, .gigachatAudio, .gigachat4, .gigachat35Omni, .deepseekV4, .cohereAsrV2, .ergo, .mirage, .theta, .sam3Video, .sam3DBody, .universalBrainBase, .flux3Klein, .kandinskyImageSR2, .magentaRealtime3: 1
            }
        }

        var config: String {
            switch self {
            case .qwen3Small: Self.qwen3.config.replacingOccurrences(of: "\"num_hidden_layers\": 4", with: "\"num_hidden_layers\": 2")
            case .qwen3: """
                {"hidden_size": 64, "num_hidden_layers": 4, "intermediate_size": 128,
                 "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "rms_norm_eps": 1e-5,
                 "vocab_size": 256, "rope_theta": 10000.0, "tie_word_embeddings": false}
                """
            case .qwen3HeadDim32: Self.qwen3.config.replacingOccurrences(of: "\"head_dim\": 16", with: "\"head_dim\": 32")
            case .qwen35: """
                {"model_type": "qwen3_5_text", "hidden_size": 64, "num_hidden_layers": 4, "intermediate_size": 128,
                 "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
                 "linear_num_value_heads": 4, "linear_num_key_heads": 2,
                 "linear_key_head_dim": 16, "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4,
                 "full_attention_interval": 2, "rms_norm_eps": 1e-5, "vocab_size": 256,
                 "tie_word_embeddings": false}
                """
            case .qwen35Moe: Self.qwen35.config.replacingOccurrences(
                of: "\"tie_word_embeddings\": false",
                with: "\"tie_word_embeddings\": false, \"num_experts\": 4, \"num_experts_per_tok\": 2, \"moe_intermediate_size\": 32, \"shared_expert_intermediate_size\": 32")
            case .qwen3Next: """
                {"model_type": "qwen3_next", "hidden_size": 64, "num_hidden_layers": 4, "intermediate_size": 128,
                 "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32, "partial_rotary_factor": 0.25,
                 "linear_num_value_heads": 4, "linear_num_key_heads": 2,
                 "linear_key_head_dim": 16, "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4,
                 "full_attention_interval": 4, "num_experts": 16, "num_experts_per_tok": 4, "moe_intermediate_size": 32,
                 "shared_expert_intermediate_size": 32, "decoder_sparse_step": 1, "mlp_only_layers": [], "norm_topk_prob": true,
                 "rms_norm_eps": 1e-6, "vocab_size": 256, "rope_theta": 10000.0, "tie_word_embeddings": false}
                """
            case .gemma3: """
                {"model_type": "gemma3_text", "hidden_size": 64, "num_hidden_layers": 4, "intermediate_size": 128,
                 "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "vocab_size": 256,
                 "sliding_window": \(slidingWindow), "sliding_window_pattern": 2, "query_pre_attn_scalar": 16}
                """
            case .gemma4: """
                {"model_type": "gemma4_text", "hidden_size": 64, "num_hidden_layers": 4, "intermediate_size": 128,
                 "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "global_head_dim": 32,
                 "num_kv_shared_layers": 2, "hidden_size_per_layer_input": 16, "vocab_size": 256,
                 "vocab_size_per_layer_input": 256, "sliding_window": \(slidingWindow), "sliding_window_pattern": 2,
                 "use_double_wide_mlp": false, "rms_norm_eps": 1e-6}
                """
            case .inkling2Loop: """
                {"model_type": "inkling2_loop", "text_config": {"model_type": "inkling2_loop_text", "hidden_size": 64, "num_hidden_layers": 6,
                 "vocab_size": 272, "unpadded_vocab_size": 256, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
                 "d_rel": 4, "rel_extent": 8, "log_scaling_n_floor": 4, "log_scaling_alpha": 0.1, "rms_norm_eps": 1e-6,
                 "qk_l2_clip_threshold": 22.627416997969522, "rel_l2_clip_threshold": 8.0, "local_layer_ids": [0, 2, 4],
                 "sconv_kernel_size": 4, "final_logit_softcapping": 30.0, "sliding_window_size": 8, "n_layers_per_attn_res_block": 2,
                 "n_routed_experts": 8, "num_experts_per_tok": 2, "n_shared_experts": 0, "intermediate_size": 32,
                 "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0, "route_scale": 8.0,
                 "loop_config": {"core_start": 2, "core_end": 4, "num_passes": 3, "gate_rank": 8, "is_varloop": false}}}
                """
            case .gemma4KEqV: """
                {"model_type": "gemma4_text", "hidden_size": 64, "num_hidden_layers": 4, "intermediate_size": 128,
                 "num_attention_heads": 4, "num_key_value_heads": 2, "num_global_key_value_heads": 1, "head_dim": 16,
                 "global_head_dim": 64, "attention_k_eq_v": true, "num_kv_shared_layers": 0, "vocab_size": 256,
                 "sliding_window": 8, "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
                 "rope_parameters": {"full_attention": {"rope_type": "proportional", "partial_rotary_factor": 0.25, "rope_theta": 1000000.0},
                  "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0}},
                 "use_double_wide_mlp": false, "rms_norm_eps": 1e-6, "tie_word_embeddings": true}
                """
            case .gemma4Unified: """
                {"model_type": "gemma4_unified", "vocab_size": 256, "image_token_id": 255, "audio_token_id": 254, "video_token_id": 253,
                 "boa_token_id": 252, "eoa_token_index": 251,
                 "text_config": {"model_type": "gemma4_unified_text", "hidden_size": 64, "num_hidden_layers": 4, "intermediate_size": 128,
                  "num_attention_heads": 4, "num_key_value_heads": 2, "num_global_key_value_heads": 2, "head_dim": 16, "global_head_dim": 16,
                  "num_kv_shared_layers": 1, "hidden_size_per_layer_input": 16, "vocab_size": 256, "vocab_size_per_layer_input": 256,
                  "sliding_window": \(slidingWindow), "sliding_window_pattern": 2, "attention_k_eq_v": true, "use_double_wide_mlp": false,
                  "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"], "tie_word_embeddings": true},
                 "vision_config": null,
                 "audio_config": {"model_type": "gemma4_unified_audio", "audio_samples_per_token": 8, "audio_embed_dim": 8, "hidden_size": 8, "output_proj_dims": 8}}
                """
            case .gemma4Moe: Self.gemma4.config.replacingOccurrences(
                of: "\"rms_norm_eps\": 1e-6}",
                with: "\"rms_norm_eps\": 1e-6, \"enable_moe_block\": true, \"num_experts\": 8, \"top_k_experts\": 2, \"moe_intermediate_size\": 32}")
            case .qwen3Moe: """
                {"model_type": "qwen3_moe", "hidden_size": 64, "num_hidden_layers": 4, "intermediate_size": 128,
                 "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "rms_norm_eps": 1e-5,
                 "vocab_size": 256, "num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
                 "decoder_sparse_step": 1, "mlp_only_layers": [], "norm_topk_prob": true, "tie_word_embeddings": false}
                """
            case .sigmoidMoe: """
                {"model_type": "nemotron_h", "vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 4,
                 "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "mamba_num_heads": 4,
                 "mamba_head_dim": 16, "ssm_state_size": 16, "conv_kernel": 4, "n_groups": 2, "intermediate_size": 128,
                 "n_routed_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 32, "n_shared_experts": 1,
                 "moe_shared_expert_intermediate_size": 32, "n_group": 2, "topk_group": 1, "routed_scaling_factor": 2.5,
                 "hybrid_override_pattern": "ME*E", "layer_norm_epsilon": 1e-5, "tie_word_embeddings": true}
                """
            case .nemotronH: """
                {"model_type": "nemotron_h", "vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 4,
                 "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "mamba_num_heads": 4,
                 "mamba_head_dim": 16, "ssm_state_size": 16, "conv_kernel": 4, "n_groups": 2, "intermediate_size": 128,
                 "hybrid_override_pattern": "M*M-", "layer_norm_epsilon": 1e-5, "tie_word_embeddings": true}
                """
            case .lfm2: """
                {"model_type": "lfm2", "vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 4,
                 "num_attention_heads": 4, "num_key_value_heads": 2, "norm_eps": 1e-5, "conv_L_cache": 3,
                 "block_dim": 64, "block_ff_dim": 128, "block_multiple_of": 16,
                 "layer_types": ["conv", "full_attention", "conv", "full_attention"]}
                """
            case .lfm2Moe: """
                {"model_type": "lfm2_moe", "vocab_size": 256, "hidden_size": 64, "intermediate_size": 128,
                 "moe_intermediate_size": 32, "num_hidden_layers": 4, "num_experts": 4, "num_experts_per_tok": 2,
                 "norm_topk_prob": true, "num_attention_heads": 4, "num_key_value_heads": 2,
                 "max_position_embeddings": 4096, "use_expert_bias": true, "num_dense_layers": 1, "norm_eps": 1e-5,
                 "conv_bias": false, "conv_L_cache": 3, "layer_types": ["conv", "full_attention", "conv", "full_attention"]}
                """
            case .prism: """
                {"model_type": "qwen3_5", "text_config": \(Self.qwen35.config)}
                """
            case .paddleOCR: """
                {"model_type": "paddleocr_vl", "hidden_size": 64, "num_hidden_layers": 4, "intermediate_size": 128,
                 "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "rms_norm_eps": 1e-5,
                 "vocab_size": 256, "rope_theta": 500000.0, "rope_scaling": {"mrope_section": [2, 3, 3], "type": "default"},
                 "image_token_id": 250,
                 "vision_config": {"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 2,
                  "num_channels": 3, "image_size": 56, "patch_size": 14, "layer_norm_eps": 1e-6, "spatial_merge_size": 2}}
                """
            case .deepSeekOCR: """
                {"model_type": "deepseekocr", "image_token_index": 250,
                 "language_config": {"hidden_size": 64, "num_hidden_layers": 3, "intermediate_size": 128, "moe_intermediate_size": 32,
                  "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 256, "n_routed_experts": 4, "n_shared_experts": 1,
                  "num_experts_per_tok": 2, "first_k_dense_replace": 1, "qk_nope_head_dim": 0, "topk_method": "greedy",
                  "rms_norm_eps": 1e-6, "rope_theta": 10000.0},
                 "vision_config": {"image_size": 128, "width": {
                  "sam_vit_b": {"width": 32, "layers": 2, "heads": 2, "global_attn_indexes": [1], "downsample_channels": [512, 64], "window_size": 3},
                  "clip-l-14-224": {"width": 64, "layers": 2, "heads": 4, "patch_size": 14, "image_size": 224}}},
                 "projector_config": {"input_dim": 128, "n_embed": 64, "projector_type": "linear"}}
                """
            case .deepSeekOCR2: """
                {"model_type": "deepseekocr_2", "image_token_index": 250,
                 "language_config": {"hidden_size": 64, "num_hidden_layers": 3, "intermediate_size": 128, "moe_intermediate_size": 32,
                  "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 256, "n_routed_experts": 4, "n_shared_experts": 1,
                  "num_experts_per_tok": 2, "first_k_dense_replace": 1, "qk_nope_head_dim": 0, "topk_method": "greedy",
                  "rms_norm_eps": 1e-6, "rope_theta": 10000.0},
                 "vision_config": {"image_size": 1024, "width": {
                  "sam_vit_b": {"width": 32, "layers": 2, "heads": 2, "global_attn_indexes": [1], "downsample_channels": [512, 1024], "window_size": 14},
                  "qwen2-0-5b": {"dim": 64, "layers": 2, "heads": 4, "kv_heads": 2, "intermediate_size": 128}}},
                 "projector_config": {"input_dim": 64, "n_embed": 64, "projector_type": "linear"}}
                """
            case .graniteDocling, .deepseekVLV2, .unlimitedSVG, .gemma4Vision, .gemma4KEqV512, .flint, .ricursive, .museGlimmerText, .museGlimmer, .ltxVideo, .kandinskyCrossDiT, .moeVideoDiT, .ideogram46, .bailingHybrid, .ouro, .llada, .flung, .huginn, .rwkv7, .retnet, .xlstm, .mhc, .mamba3Siso, .mamba3Mimo, .gdn2, .lfm3, .lfm3VL, .lfm3Audio, .lfm3Omni, .tttLinear, .tttMlp, .titans, .lact, .plt, .deepseekV3, .hyV3, .hunyuanV1Dense, .deepseekV1, .aliceAI, .raon1Nano, .raon1Mini, .qwen4, .qwen4Exp, .qwen4ExpLatent, .qwen4Moe, .moshi, .minicpm5Moe, .photon, .gigachat4, .gigachat35Omni, .deepseekV4, .cohereAsrV2, .ergo, .mirage, .theta, .sam3Video, .sam3DBody, .universalBrainBase, .flux3Klein, .kandinskyImageSR2, .magentaRealtime3:
                extendedConfig
            case .gigachatAudio: Self.deepseekV3.config
            }
        }
    }

    static let slidingWindow = 8
    static let config = Family.qwen3Small.config
    static let weightScale = Family.qwen3Small.weightScale

    static func make(_ family: Family = .qwen3Small, adding extra: String = "") throws -> any LanguageModel {
        let config = "{" + extra + family.config.dropFirst()
        let model = try withRandomState(MLXRandom.RandomState(seed: family.seed)) {
            let model = try family.model(Data(config.utf8))
            seedSpecialParameters(model, family: family)
            return model
        }
        if family.weightScale != 1 {
            model.update(parameters: model.parameters().mapValues { $0 * family.weightScale })
        }
        try model.prepare()
        eval(model)
        return model
    }

    static func container(_ family: Family = .qwen3Small, processor: any UserInputProcessor = ByteInputProcessor()) throws -> ModelContainer {
        ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: "tiny-\(family.rawValue)"),
            model: try make(family),
            processor: processor,
            tokenizer: ByteTokenizer()))
    }

    static let cacheBytesPerToken = 2 * 2 * 16 * 4 * 2

    static func engine(
        _ family: Family = .qwen3Small, promptCacheBytes: Int? = nil, repetitionPenalty: Float? = nil,
        processor: any UserInputProcessor = ByteInputProcessor()
    ) async throws -> MLXInferenceEngine {
        let engine = MLXInferenceEngine(EngineConfiguration(promptCacheBytes: promptCacheBytes, repetitionPenalty: repetitionPenalty))
        await engine.attach(try container(family, processor: processor))
        return engine
    }

    static func tokens(_ prompt: String) -> [Int] {
        ByteTokenizer().encode(text: prompt, addSpecialTokens: false) + [ByteTokenizer.endOfUserTurn]
    }
}
extension TinyModel.Family {
    var extendedConfig: String {
        switch self {
        case .flint: """
            {"model_type": "flint", "hidden_size": 64, "num_hidden_layers": 4, "intermediate_size": 128,
             "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "vocab_size": 256,
             "sliding_window": \(TinyModel.slidingWindow), "use_sliding_window": true,
             "layer_types": ["full_attention", "sliding_attention", "sliding_attention", "full_attention"],
             "no_rope_layer_indices": [0, 3], "mlp_only_layers": [0, 1],
             "num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
             "shared_expert_intermediate_size": 32, "router_score_function": "sigmoid",
             "norm_topk_prob": true, "router_expert_bias": true, "softmax_type": "learnable",
             "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "tie_word_embeddings": false}
            """
        case .ricursive: """
            {"model_type": "ricursive", "hidden_size": 64, "num_hidden_layers": 5, "intermediate_size": 128,
             "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "vocab_size": 256,
             "sliding_window": \(TinyModel.slidingWindow),
             "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
             "use_gated_attention": true, "gate_full_precision": true, "use_valres": true,
             "ffn_clamp_threshold": 20.0, "embed_scale": 8.0, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
             "tie_word_embeddings": false}
            """
        case .museGlimmerText: """
            {"model_type": "muse_glimmer_text", "hidden_size": 64, "num_hidden_layers": 4, "intermediate_size": 128,
             "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "vocab_size": 256,
             "sliding_window": \(TinyModel.slidingWindow), "qk_scale_factor": 3.87, "output_multiplier": 0.19611613,
             "final_logit_softcapping": 20.0, "rms_norm_eps": 1e-5, "post_norm_eps": 1e-8,
             "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
             "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0.0], "tie_word_embeddings": false}
            """
        case .museGlimmer: """
            {"model_type": "muse_glimmer", "image_token_id": 254, "video_token_id": 253,
             "out_hidden_size": 64, "projector_hidden_size": 64,
             "text_config": \(Self.museGlimmerText.config),
             "vision_config": {"model_type": "muse_glimmer_vision", "hidden_size": 16, "intermediate_size": 32,
              "num_hidden_layers": 2, "num_attention_heads": 2, "patch_size": 14, "patch_temporal": 2, "merge_size": 2,
              "max_position_embeddings": 16, "pos_emb_height": 4, "pos_emb_width": 4, "layer_norm_eps": 1e-5,
              "layer_types": ["window_attention", "full_attention"]}}
            """
        case .ltxVideo: """
            {"model_type": "ltx_video", "vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 2,
             "num_attention_heads": 4, "intermediate_size": 128, "video_channels": 16, "audio_channels": 8}
            """
        case .kandinskyCrossDiT: """
            {"model_type": "kandinsky_cross_dit", "vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 2,
             "num_attention_heads": 4, "intermediate_size": 128, "video_channels": 16, "audio_channels": 8}
            """
        case .moeVideoDiT: """
            {"model_type": "moe_video_dit", "vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 2,
             "num_attention_heads": 4, "intermediate_size": 64, "video_channels": 16, "audio_channels": 8,
             "num_experts": 4, "num_experts_per_tok": 2}
            """
        case .bailingHybrid: """
            {"model_type": "bailing_hybrid", "vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 6,
             "layer_group_size": 3, "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 4,
             "head_dim": 32, "short_conv_kernel_size": 4, "no_kda_lora": true, "kda_safe_gate": true,
             "kda_lower_bound": -5.0, "q_lora_rank": 32, "kv_lora_rank": 32, "qk_nope_head_dim": 32,
             "qk_rope_head_dim": 16, "v_head_dim": 32, "rope_theta": 6000000.0, "rope_interleave": true,
             "gated_attention_proj_granularity_type": "head_wise", "num_experts": 8, "num_experts_per_tok": 2,
             "n_group": 4, "topk_group": 2, "num_shared_experts": 1, "moe_intermediate_size": 32,
             "moe_shared_expert_intermediate_size": 32, "first_k_dense_replace": 1, "routed_scaling_factor": 2.5,
             "norm_topk_prob": true, "moe_router_enable_expert_bias": true, "rms_norm_eps": 1e-6,
             "tie_word_embeddings": false}
            """
        case .plt: """
            {"model_type": "iquestpltcoder", "hidden_size": 64, "num_hidden_layers": 2, "intermediate_size": 128,
             "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "rms_norm_eps": 1e-6, "vocab_size": 256,
             "rope_theta": 10000.0, "plt_num_loops": 2, "plt_window_size": [8, 0], "plt_normalize_per_loop": true,
             "plt_emb_scale": 0.707, "plt_hidden_scale": 0.5, "plt_gate_use_hidden_states": true, "tie_word_embeddings": false}
            """
        case .ouro: """
            {"model_type": "ouro", "hidden_size": 64, "num_hidden_layers": 2, "intermediate_size": 128,
             "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "rms_norm_eps": 1e-6,
             "vocab_size": 256, "rope_theta": 10000.0, "total_ut_steps": 4, "tie_word_embeddings": false}
            """
        case .llada: """
            {"model_type": "llada", "d_model": 64, "n_layers": 2, "n_heads": 4, "n_kv_heads": 2, "mlp_hidden_size": 128,
             "vocab_size": 256, "embedding_size": 256, "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "mask_token_id": 255}
            """
        case .flung: """
            {"model_type": "flung", "vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 2,
             "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "intermediate_size": 128,
             "block_size": 128, "flow_steps": 32, "stable_stop": 4, "rms_norm_eps": 1e-5,
             "rope_theta": 10000.0, "tie_word_embeddings": false}
            """
        case .huginn: """
            {"model_type": "huginn_raven", "n_embd": 64, "n_heads": 4, "head_dim": 16, "n_layers_in_prelude": 1,
             "n_layers_in_recurrent_block": 2, "n_layers_in_coda": 1, "intermediate_size": 128, "vocab_size": 256,
             "norm_eps": 1e-6, "rope_base": 50000.0, "mean_recurrence": 3, "injection_type": "linear", "qk_bias": true,
             "bias": false, "tie_embeddings": true}
            """
        case .rwkv7: """
            {"model_type": "rwkv7", "vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 3,
             "head_dim": 16, "num_heads": 4, "decay_low_rank_dim": 16, "a_low_rank_dim": 16,
             "v_low_rank_dim": 16, "g_low_rank_dim": 16, "intermediate_size": 128, "norm_eps": 1e-5,
             "norm_first": true, "tie_word_embeddings": false}
            """
        case .xlstm: """
            {"model_type": "xlstm", "vocab_size": 256, "embedding_dim": 64, "num_blocks": 3,
             "num_heads": 4, "qk_dim_factor": 0.5, "v_dim_factor": 1.0, "ffn_proj_factor": 2.667,
             "ffn_round_up_to_multiple_of": 16, "chunk_size": 4, "gate_soft_cap": 15.0,
             "output_logit_soft_cap": 30.0, "norm_eps": 1e-6, "eps": 1e-6}
            """
        case .mhc: """
            {"model_type": "mhc", "vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 2,
             "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
             "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "tie_word_embeddings": false,
             "hc_variant": "mhc", "hc_expansion_rate": 4, "hc_sinkhorn_iterations": 20,
             "hc_gate_mode": "sigmoid", "hc_collapse_mode": "mean", "hc_dynamic": true, "hc_alpha_init": 0.01}
            """
        case .deepseekV3: """
            {"model_type": "deepseek_v3", "vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 3,
             "intermediate_size": 128, "moe_intermediate_size": 32, "num_attention_heads": 4, "num_key_value_heads": 4,
             "kv_lora_rank": 32, "q_lora_rank": null, "qk_nope_head_dim": 24, "qk_rope_head_dim": 8, "v_head_dim": 16,
             "n_routed_experts": 8, "num_experts_per_tok": 2, "n_shared_experts": 1, "n_group": 2, "topk_group": 1,
             "scoring_func": "sigmoid", "topk_method": "noaux_tc", "norm_topk_prob": true, "routed_scaling_factor": 2.5,
             "moe_layer_freq": 1, "first_k_dense_replace": 1, "max_position_embeddings": 256, "attention_bias": false,
             "rope_theta": 10000.0, "rope_scaling": {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 64,
              "beta_fast": 32, "beta_slow": 1, "mscale": 1.0, "mscale_all_dim": 1.0}, "rms_norm_eps": 1e-6}
            """
        case .hyV3: """
            {"model_type": "hy_v3", "vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 3, "intermediate_size": 128,
             "moe_intermediate_size": 32, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "num_experts": 8,
             "num_experts_per_tok": 2, "num_shared_experts": 1, "first_k_dense_replace": 1, "route_norm": true,
             "router_scaling_factor": 2.826, "enable_lm_head_fp32": true, "rms_norm_eps": 1e-5, "rope_theta": 11158840.0,
             "tie_word_embeddings": false, "max_position_embeddings": 256}
            """
        case .deepseekV1: """
            {"model_type": "deepseek", "vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 3, "intermediate_size": 128,
             "moe_intermediate_size": 32, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "n_routed_experts": 4,
             "n_shared_experts": 1, "num_experts_per_tok": 2, "first_k_dense_replace": 1, "moe_layer_freq": 1,
             "norm_topk_prob": false, "scoring_func": "softmax", "rms_norm_eps": 1e-5, "rope_theta": 10000.0,
             "attention_bias": false, "tie_word_embeddings": false, "max_position_embeddings": 256}
            """
        case .gemma4Vision: TinyGemma4Unified.visionConfig
        case .gemma4KEqV512: Self.gemma4KEqV.config.replacingOccurrences(of: "\"global_head_dim\": 64", with: "\"global_head_dim\": 512")
        case .graniteDocling: GraniteDoclingModel.tinyFixtureConfig
        case .deepseekVLV2: DeepseekVLV2Model.tinyFixtureConfig
        case .unlimitedSVG: DeepseekVLV2Model.tinyUnlimitedSVGFixtureConfig
        case .cohereAsrV2: Self.cohereAsrV2Config
        case .theta: Self.thetaConfig
        case .sam3Video: Self.sam3VideoConfig
        case .sam3DBody: Self.sam3DBodyConfig
        case .universalBrainBase: Self.universalBrainBaseConfig
        case .ideogram46: Ideogram46Configuration.tinyConfigJSON
        case .flux3Klein: #"{"model_type":"flux3_klein","in_channels":16,"cond_in_channels":16,"num_layers":1,"num_single_layers":1,"attention_head_dim":16,"num_attention_heads":2,"joint_attention_dim":24,"timestep_channels":8,"mlp_ratio":2.0,"axes_dims_rope":[4,4,4,4],"rope_theta":10000.0,"flow_map":true,"flow_alpha":6.93,"vocab_size":256}"#
        case .kandinskyImageSR2: #"{"model_type":"kandinsky_image_sr_2","in_visual_dim":4,"out_visual_dim":4,"time_dim":16,"patch_size":[1,2,2],"model_dim":32,"ff_dim":64,"num_visual_blocks":2,"axes_dims":[4,6,6],"baked_visual_modulation":true,"visual_cond":false,"baked_timesteps":[0.05,0.15,0.244],"upscale_factors":[1,2,4],"one_step_t_by_factor":{"1":0.05,"2":0.15,"4":0.244},"tile_size":16,"overlap":0.25,"vocab_size":256}"#
        case .magentaRealtime3: Self.magentaRealtime3Config
        case .mamba3Siso, .mamba3Mimo, .gdn2, .lfm3, .lfm3VL, .lfm3Audio, .lfm3Omni, .aliceAI, .retnet, .raon1Nano, .raon1Mini, .qwen4, .qwen4Exp, .qwen4ExpLatent, .qwen4Moe, .moshi, .minicpm5Moe, .photon, .gigachat4, .gigachat35Omni, .deepseekV4, .ergo, .mirage:
            recurrentConfig
        default:
            fastWeightConfig
        }
    }

    var seed: UInt64 {
        Self.familySeeds[self] ?? 0
    }

    private static let familySeeds: [TinyModel.Family: UInt64] = [
        .qwen3Small: 56, .qwen3: 36, .qwen3HeadDim32: 36, .qwen35: 79, .qwen35Moe: 79,
        .qwen3Next: 642, .gemma3: 103, .gemma4: 228, .gemma4Moe: 228, .qwen3Moe: 228,
        .sigmoidMoe: 228, .gemma4Unified: 274, .gemma4KEqV: 645, .gemma4KEqV512: 938, .inkling2Loop: 650,
        .nemotronH: 30, .lfm2: 97, .lfm2Moe: 83, .prism: 7, .paddleOCR: 400,
        .deepSeekOCR: 401, .deepSeekOCR2: 413, .flint: 518, .ricursive: 520,
        .museGlimmer: 533, .museGlimmerText: 533, .ltxVideo: 584, .kandinskyCrossDiT: 585,
        .moeVideoDiT: 586, .bailingHybrid: 672, .ouro: 820, .llada: 819, .flung: 1186, .huginn: 125,
        .rwkv7: 825, .retnet: 816, .xlstm: 843, .mhc: 844, .mamba3Siso: 8471, .mamba3Mimo: 8472,
        .gdn2: 8473, .tttLinear: 8481, .tttMlp: 8482, .titans: 8483, .lact: 8484,
        .plt: 8201, .deepseekV3: 893, .hyV3: 907, .gemma4Vision: 935, .lfm3: 971, .lfm3VL: 9712, .lfm3Audio: 9713, .lfm3Omni: 9714, .hunyuanV1Dense: 920, .deepseekV1: 896, .aliceAI: 982, .raon1Nano: 1055, .raon1Mini: 1056, .qwen4: 1084, .qwen4Exp: 639, .qwen4ExpLatent: 643, .qwen4Moe: 1205,
        .gigachatAudio: 897, .gigachat4: 894, .gigachat35Omni: 895, .deepseekV4: 974, .moshi: 826, .minicpm5Moe: 1185, .photon: 1229, .graniteDocling: 1190, .deepseekVLV2: 1191, .unlimitedSVG: 1191, .cohereAsrV2: 12531, .ergo: 12532, .mirage: 12581, .theta: 12582, .sam3Video: 12601, .sam3DBody: 12602, .universalBrainBase: 12603, .ideogram46: 12541, .flux3Klein: 12591, .kandinskyImageSR2: 12592, .magentaRealtime3: 1259,
    ]
}

extension TinyModel.Family {
    private static let recurrentFactories: [Self: @Sendable (Data) throws -> any LanguageModel] = [
        .xlstm: { try XLSTMModel(configurationData: $0) }, .mhc: { try HyperConnectionModel(configurationData: $0) }, .mamba3Siso: { try Mamba3Model(configurationData: $0) },
        .mamba3Mimo: { try Mamba3Model(configurationData: $0) }, .gdn2: { try GatedDeltaNet2Model(configurationData: $0) }, .lfm3: { LFM3Model(try JSONDecoder.json5().decode(LFM3Configuration.self, from: $0)) },
        .aliceAI: { try AliceAIModel(configurationData: $0) }, .retnet: { try RetNetModel(configurationData: $0) }, .raon1Nano: { try Raon1NanoModel(configurationData: $0) },
        .raon1Mini: { try Raon1MiniModel(configurationData: $0) }, .moshi: { try MoshiModel(configurationData: $0) },
        .flung: { try FLUNGModel(configurationData: $0) }, .minicpm5Moe: { try MiniCPM5MoEModel(configurationData: $0) }, .photon: { try PHOTONModel(configurationData: $0) },
        .gigachat4: { try GigaChat4Model(configurationData: $0) }, .gigachat35Omni: { try GigaChat35OmniModel(configurationData: $0) }, .deepseekV4: { try DeepseekV4Model(configurationData: $0) }, .ergo: { try ErgoModel(configurationData: $0) }, .mirage: { try MirageModel(configurationData: $0) }
    ]
    private static let extraRecurrentConfigs: [Self: String] = [
        .photon: Self.photonConfig,
        .gigachat4: GigaChat4Model.tinyFixtureConfig,
    ]

    func recurrentModel(_ config: Data) throws -> (any LanguageModel)? {
        if let factory = Self.recurrentFactories[self] { return try factory(config) }
        return switch self {
        case .lfm3VL: try lfm3VLModel(config)
        case .lfm3Audio: try lfm3AudioModel(config)
        case .lfm3Omni: try lfm3OmniModel(config)
        case .qwen4, .qwen4Exp, .qwen4ExpLatent, .qwen4Moe: try qwen4FamilyModel(config)
        default: nil
        }
    }

    private func qwen4FamilyModel(_ config: Data) throws -> any LanguageModel {
        self == .qwen4 ? try Qwen4Model(configurationData: config) : try Qwen4ExpModel(configurationData: config)
    }

    var recurrentConfig: String {
        if let cfg = Self.extraRecurrentConfigs[self] { return cfg }
        return switch self {
        case .mamba3Siso: """
            {"model_type": "mamba3", "vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 3,
             "expand": 2, "d_state": 16, "head_dim": 16, "n_groups": 2, "mimo_rank": 1,
             "chunk_size": 8, "heavy_tail": true, "use_gated_mlp": true, "intermediate_size": 128,
             "rms_norm_eps": 1e-5, "tie_word_embeddings": false}
            """
        case .mamba3Mimo: """
            {"model_type": "mamba3", "vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 3,
             "expand": 2, "d_state": 16, "head_dim": 16, "n_groups": 2, "mimo_rank": 4,
             "chunk_size": 8, "heavy_tail": true, "use_gated_mlp": true, "intermediate_size": 128,
             "rms_norm_eps": 1e-5, "tie_word_embeddings": false}
            """
        case .gdn2: """
            {"model_type": "gdn2", "vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 4,
             "intermediate_size": 128, "num_heads": 2, "num_v_heads": 4, "head_dim": 32, "head_v_dim": 32,
             "allow_neg_eigval": true, "beta_guard": true, "use_short_conv": true, "conv_kernel_size": 4,
             "chunk_size": 8, "attention_layer_indices": [3], "num_attention_heads": 4,
             "num_key_value_heads": 2, "attention_head_dim": 16, "rms_norm_eps": 1e-5,
             "tie_word_embeddings": false}
            """
        case .lfm3: """
            {"model_type": "lfm3", "vocab_size": 256, "hidden_size": 64, "intermediate_size": 128,
             "num_hidden_layers": 6, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
             "norm_eps": 1e-5, "conv_bias": false, "conv_L_cache": 7, "sliding_window": \(TinyModel.slidingWindow),
             "use_sandwich_norm": true, "tie_word_embeddings": true,
             "layer_types": ["conv", "full_attention", "conv", "sliding_attention", "conv", "full_attention"],
             "rope_parameters": {"full_attention": {"rope_type": "default", "rope_theta": 1000000.0, "partial_rotary_factor": 0.5},
              "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0}}}
            """
        case .lfm3VL: Self.lfm3VLConfig
        case .lfm3Audio: Self.lfm3AudioConfig
        case .lfm3Omni: Self.lfm3OmniConfig
        case .aliceAI, .moshi: self == .moshi ? Self.moshiConfig : Self.aliceAIConfig
        case .retnet: """
            {"model_type": "retnet", "vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 3,
             "num_heads": 4, "num_kv_heads": null, "expand_k": 1, "expand_v": 2, "hidden_ratio": 2,
             "intermediate_size": 128, "hidden_act": "swish", "use_output_gate": true, "use_short_conv": false,
             "feature_map": null, "elementwise_affine": true, "fuse_norm": true, "norm_eps": 1e-6,
             "attn": null, "tie_word_embeddings": false}
            """
        case .raon1Nano: """
            {"model_type": "raon1_nano", "vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 2,
             "num_attention_heads": 4, "head_dim": 16, "intermediate_size": 128, "hidden_act": "silu", "rms_norm_eps": 1e-6,
             "mla_latent_norm_eps": 1e-6, "q_lora_rank": 32, "kv_lora_rank": 16, "qk_nope_head_dim": 16, "qk_rope_head_dim": 8,
             "v_head_dim": 16, "mla_use_nope": true, "mla_use_output_gate": true, "raon_mhc_streams": 4, "rda_decay_rank": 16,
             "tie_word_embeddings": true, "per_layer_embedding_dim": 32, "per_layer_embedding_layout_version": 2,
             "ple_norm_backend": "quack", "rda_config": {"num_heads": 2, "head_dim": 32, "conv_kernel_size": 4, "full_rank_gate": true, "gate_lower_bound": -5.0, "rda_layers": [1], "mla_layers": [2]}}
            """
        case .raon1Mini: """
            {"model_type": "raon1_mini", "vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 3,
             "num_attention_heads": 4, "head_dim": 16, "intermediate_size": 128, "hidden_act": "situ", "activation_situ_beta": 4.0,
             "activation_situ_linear_beta": 25.0, "rms_norm_eps": 1e-5, "mla_latent_norm_eps": 1e-6, "first_k_dense_replace": 1,
             "moe_layer_freq": 1, "num_experts": 4, "num_experts_per_token": 2, "moe_intermediate_size": 32, "num_shared_experts": 1,
             "moe_router_activation_func": "sigmoid", "moe_renormalize": true, "routed_scaling_factor": 1.0, "q_lora_rank": 32,
             "kv_lora_rank": 16, "qk_nope_head_dim": 16, "qk_rope_head_dim": 8, "v_head_dim": 16, "mla_use_nope": true,
             "mla_use_output_gate": true, "raon_mhc_streams": 4, "rda_decay_rank": 16, "tie_word_embeddings": false,
             "rda_config": {"num_heads": 2, "head_dim": 32, "conv_kernel_size": 4, "full_rank_gate": true, "gate_lower_bound": -5.0, "rda_layers": [1, 2], "mla_layers": [3]},
             "reasoning_effort_steering": {"alpha": {"none": 0, "low": 0.3, "medium": 0.1, "high": 0.05, "xhigh": 0.02, "max": 0}, "default": "high", "layers": [2]}}
            """
        case .qwen4: """
            {"model_type": "qwen4_text", "vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 4, "intermediate_size": 128,
             "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32, "rms_norm_eps": 1e-6, "tie_word_embeddings": false,
             "layer_types": ["linear_attention", "linear_attention", "linear_attention", "indexed_attention"],
             "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 32, "linear_value_head_dim": 16,
             "linear_conv_kernel_dim": 4, "hc_count": 4, "hc_lowrank": 64,
             "indexer_n_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 32, "indexer_budget": 8, "indexer_compress_ratio": 2,
             "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25, "mrope_section": [1, 1, 2], "mrope_interleaved": true}}
            """
        case .qwen4Exp: """
            {"model_type": "qwen4_exp", "vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 4, "intermediate_size": 128,
             "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32, "rms_norm_eps": 1e-6, "tie_word_embeddings": false,
             "layer_types": ["linear_attention", "linear_attention", "linear_attention", "indexed_attention"],
             "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 32, "linear_value_head_dim": 16,
             "linear_conv_kernel_dim": 4, "hc_count": 4, "hc_lowrank": 64,
             "indexer_n_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 32, "indexer_budget": 8, "indexer_compress_ratio": 2,
             "num_experts": 8, "num_experts_per_token": 2, "moe_intermediate_size": 32, "shared_expert_intermediate_size": 32,
             "norm_topk_prob": true, "decoder_sparse_step": 1, "ple_layer_idx": 2, "ple_embedding_dim": 16, "ple_vocab_size": 64,
             "ple_ngram_size": 1, "ple_num_shards": 2,
             "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25, "mrope_section": [1, 1, 2], "mrope_interleaved": true}}
            """
        case .qwen4ExpLatent: """
            {"model_type": "qwen4_exp_latent", "vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 4, "intermediate_size": 128,
             "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32, "rms_norm_eps": 1e-6, "tie_word_embeddings": false,
             "layer_types": ["linear_attention", "linear_attention", "linear_attention", "indexed_attention"],
             "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 32, "linear_value_head_dim": 16,
             "linear_conv_kernel_dim": 4, "hc_count": 4, "hc_lowrank": 64,
             "indexer_n_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 32, "indexer_budget": 8, "indexer_compress_ratio": 2,
             "num_experts": 8, "num_experts_per_token": 2, "moe_intermediate_size": 32, "shared_expert_intermediate_size": 32,
             "norm_topk_prob": true, "decoder_sparse_step": 1, "ple_layer_idx": 2, "ple_embedding_dim": 16, "ple_vocab_size": 64,
             "ple_ngram_size": 1, "ple_num_shards": 2, "latent_size": 32, "latent_groups": 2, "expert_labels": [0, 1, 0, 1, 1, 0, 1, 0],
             "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25, "mrope_section": [1, 1, 2], "mrope_interleaved": true}}
            """
        case .qwen4Moe: Self.qwen4MoeConfig
        case .minicpm5Moe: Self.minicpm5MoeConfig
        case .gigachat35Omni: GigaChat35OmniModel.tinyConfigJSON
        case .deepseekV4: DeepseekV4Model.tinyConfigJSON
        case .ergo: ErgoModel.tinyConfigJSON
        case .mirage: MirageModel.tinyConfigJSON
        default:
            preconditionFailure("Unexpected TinyModel.Family in recurrentConfig: \(self)")
        }
    }
}
extension TinyModel.Family {
    func fastWeightModel(_ config: Data) throws -> (any LanguageModel)? {
        switch self {
        case .tttLinear, .tttMlp: return try TTTModel(configurationData: config)
        case .titans: return try TitansModel(configurationData: config)
        case .lact: return try LaCTModel(configurationData: config)
        default: return nil
        }
    }

    var fastWeightConfig: String {
        switch self {
        case .tttLinear: """
            {"model_type": "ttt", "vocab_size": 256, "hidden_size": 64, "intermediate_size": 128,
             "num_hidden_layers": 2, "num_attention_heads": 4, "head_dim": 16, "ttt_layer_type": "linear",
             "mini_batch_size": 4, "ttt_base_lr": 0.5, "conv_kernel": 4, "use_gate": true,
             "rms_norm_eps": 1e-6, "ttt_norm_eps": 1e-6, "rope_theta": 10000.0, "tie_word_embeddings": false}
            """
        case .tttMlp: """
            {"model_type": "ttt", "vocab_size": 256, "hidden_size": 64, "intermediate_size": 128,
             "num_hidden_layers": 2, "num_attention_heads": 4, "head_dim": 16, "ttt_layer_type": "mlp",
             "mini_batch_size": 4, "ttt_base_lr": 0.5, "conv_kernel": 4, "use_gate": true,
             "ttt_mlp_expansion": 2, "rms_norm_eps": 1e-6, "ttt_norm_eps": 1e-6, "rope_theta": 10000.0,
             "tie_word_embeddings": false}
            """
        case .titans: """
            {"model_type": "titans", "vocab_size": 256, "hidden_size": 64, "intermediate_size": 128,
             "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
             "titans_variant": "mag", "memory_depth": 2, "memory_hidden_multiplier": 2,
             "num_persistent_tokens": 2, "chunk_size": 4, "window_size": \(TinyModel.slidingWindow), "conv_kernel": 4,
             "base_lr": 0.1, "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "tie_word_embeddings": false}
            """
        case .lact: """
            {"model_type": "lact_swiglu", "vocab_size": 256, "hidden_size": 64, "intermediate_size": 128,
             "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
             "num_fw_heads": 4, "fw_head_dim": 16, "inter_multi": 1.0, "lact_chunk_size": 4,
             "window_size": \(TinyModel.slidingWindow), "objective": "dot_product", "update_rule": "muon",
             "memory_mode": "swiglu", "use_weight_norm": true, "muon_steps": 5, "base_lr": 0.05,
             "conv_kernel": 4, "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "tie_word_embeddings": false}
            """
        case .hunyuanV1Dense:
            Self.hunyuanV1DenseConfig
        default:
            preconditionFailure("Unexpected TinyModel.Family in fastWeightConfig: \(self)")
        }
    }
}

extension TinyModel {
    private static let specialParamSpecs: [Family: ([String], Float)] = [
        .sigmoidMoe: ([".gate.weight", ".e_score_correction_bias"], 1.0),
        .flint: ([".gate.weight", ".expert_bias", ".softmax_offset"], 0.25),
        .hyV3: ([".gate.weight", ".expert_bias", ".softmax_offset"], 0.25),
        .deepseekV1: ([".gate.weight", ".expert_bias", ".softmax_offset"], 0.25),
        .inkling2Loop: ([".query", ".proj", ".static_weight", "conv1d.weight", ".gate.weight", ".e_score_correction_bias"], 0.25),
        .deepseekV3: ([".query", ".proj", ".static_weight", "conv1d.weight", ".gate.weight", ".e_score_correction_bias"], 0.25),
        .gigachatAudio: ([".query", ".proj", ".static_weight", "conv1d.weight", ".gate.weight", ".e_score_correction_bias"], 0.25),
        .ricursive: ([".value_res_lambda"], 0.5),
        .museGlimmer: (["_layernorm.weight"], 0.2),
        .museGlimmerText: (["_layernorm.weight"], 0.2),
        .bailingHybrid: ([".gate.weight", ".gate.expert_bias", ".gate.e_score_correction_bias", ".A_log", ".a_log_bias", ".dt_bias"], 0.25),
        .aliceAI: ([".gate.weight", ".gate.expert_bias", ".gate.e_score_correction_bias", ".A_log", ".a_log_bias", ".dt_bias"], 0.25),
        .huginn: ([".qk_bias"], 0.25),
        .rwkv7: ([".x_r", ".x_w", ".x_k", ".x_v", ".x_a", ".x_g", ".k_k", ".k_a", ".r_k", ".lora_b.bias"], 0.25),
        .mhc: ([".phi_weight", ".bias_pre", ".bias_post", ".bias_res"], 0.25),
        .mamba3Siso: ([".dt_bias", ".A_log", ".D", ".B_bias", ".C_bias", ".mimo_x", ".mimo_z", ".mimo_o"], 0.25),
        .mamba3Mimo: ([".dt_bias", ".A_log", ".D", ".B_bias", ".C_bias", ".mimo_x", ".mimo_z", ".mimo_o"], 0.25),
        .gdn2: ([".A_log", ".dt_bias", ".g_norm_swish_gate.weight"], 0.25),
        .retnet: ([".A_log", ".dt_bias", ".g_norm_swish_gate.weight"], 0.25),
        .tttLinear: ([".b1_init", ".b2_init", ".ttt_norm_bias", ".ttt_lr_gate.bias", ".alpha_proj.bias", ".eta_proj.bias", ".theta_proj.bias", ".lr_proj.bias"], 0.2),
        .tttMlp: ([".b1_init", ".b2_init", ".ttt_norm_bias", ".ttt_lr_gate.bias", ".alpha_proj.bias", ".eta_proj.bias", ".theta_proj.bias", ".lr_proj.bias"], 0.2),
        .titans: ([".b1_init", ".b2_init", ".ttt_norm_bias", ".ttt_lr_gate.bias", ".alpha_proj.bias", ".eta_proj.bias", ".theta_proj.bias", ".lr_proj.bias"], 0.2),
        .lact: ([".b1_init", ".b2_init", ".ttt_norm_bias", ".ttt_lr_gate.bias", ".alpha_proj.bias", ".eta_proj.bias", ".theta_proj.bias", ".lr_proj.bias"], 0.2),
        .raon1Nano: ([".phi_pre", ".phi_post", ".res.phi_z", ".res.b_z", ".res.eta", ".b_pre", ".b_post", ".A_log", ".dt_bias", ".qkv_conv1d.weight", ".gate.weight", ".e_score_correction_bias", ".reasoning_effort_steering", ".global_scale"], 0.25),
        .raon1Mini: ([".phi_pre", ".phi_post", ".res.phi_z", ".res.b_z", ".res.eta", ".b_pre", ".b_post", ".A_log", ".dt_bias", ".qkv_conv1d.weight", ".gate.weight", ".e_score_correction_bias", ".reasoning_effort_steering", ".global_scale"], 0.25),
        .qwen4: ([".A_log", ".dt_bias", ".conv1d.weight"], 0.25),
        .qwen4Exp: ([".A_log", ".dt_bias", ".conv1d.weight", ".gate.weight", ".shared_expert_gate.weight"], 0.25),
        .qwen4ExpLatent: ([".A_log", ".dt_bias", ".conv1d.weight", ".gate.weight", ".shared_expert_gate.weight"], 0.25),
        .qwen4Moe: ([".A_log", ".dt_bias", ".conv1d.weight", ".gate.weight", ".shared_expert_gate.weight"], 0.25),
        .minicpm5Moe: ([".gate.weight", ".gate.e_score_correction_bias"], 0.25),
        .deepseekVLV2: ([".mlp.gate.weight", ".mlp.gate.e_score_correction_bias", "view_separator", "image_newline"], 0.25),
        .unlimitedSVG: ([".mlp.gate.weight", ".mlp.gate.e_score_correction_bias", "view_separator", "image_newline"], 0.25),
        .gigachat4: ([".mlp.gate.weight", ".mlp.gate.e_score_correction_bias", ".conv1d.weight", ".A_log", ".dt_bias"], 0.25),
        .gigachat35Omni: ([".mlp.gate.weight", ".mlp.gate.e_score_correction_bias", ".conv1d.weight", ".A_log", ".dt_bias"], 0.25),
        .deepseekV4: ([".mlp.gate.weight", ".mlp.gate.e_score_correction_bias", ".phi_weight", ".phi_pre", ".phi_post"], 0.25),
        .ergo: ([".gate.linear.weight", ".gate.e_score_correction_bias", ".attention_residual_gate.weight", ".feedforward_residual_gate.weight"], 0.25),
        .mirage: ([".mhc_phi_pre", ".mhc_phi_post", ".mhc_phi_res", ".cond_v", ".cond_u", "engrams.0.embedding", "engrams.1.embedding", ".gate_conv", ".value_conv", ".out_conv"], 0.25),
        .theta: ([".nulls.description"], 0.02),
        .sam3Video: ([".layer_norm.weight", ".layer_norm1.weight", ".layer_norm2.weight", ".layer_norm3.weight", ".layer_norm4.weight", ".upscale_layer_norm.weight", ".scale", "no_memory_embedding", "memory_temporal_positional_encoding", "shared_image_embedding.positional_embedding", "shared_embedding.positional_embedding"], 0.2),
        .sam3DBody: ([".layer_scale1.lambda1", ".layer_scale2.lambda1", ".pe_layer.positional_embedding", "init_pose.weight", "init_camera.weight", "vertex_basis", "joint_regressor"], 0.2),
        .universalBrainBase: (["register_tokens", ".encoder_modality_embed", ".unknown"], 0.02),
        .magentaRealtime3: ([".sink_scalars"], 0.1),
    ]

    static func seedSpecialParameters(_ model: any LanguageModel, family: Family) {
        guard let (suffixes, scale) = specialParamSpecs[family] else { return }
        let matching = model.parameters().flattened().filter { key, _ in suffixes.contains { key.hasSuffix($0) } }
        let values = matching.map { ($0.0, scale == 1 ? MLXRandom.normal($0.1.shape) : MLXRandom.normal($0.1.shape) * scale) }
        model.update(parameters: ModuleParameters.unflattened(values))
    }
}
extension TinyModel.Family {
    private static let minicpm5MoeConfig = """
        {"model_type":"minicpm5_moe","vocab_size":256,"hidden_size":64,"intermediate_size":128,"num_hidden_layers":3,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"moe_intermediate_size":32,"n_routed_experts":8,"num_experts_per_tok":2,"n_shared_experts":1,"first_k_dense_replace":1,"routed_scaling_factor":3.66,"use_gated_attention":true,"rms_norm_eps":1e-6,"rope_theta":5000000.0,"tie_word_embeddings":false}
        """

    private static let photonConfig = """
        {"model_type":"photon","vocab_size":256,"levels":2,"chunk_factors":[2,2],"conditioning_lengths":[2,2],"hidden_dim":64,"intermediate_dim":128,"num_layers":2,"num_heads":4,"num_kv_heads":2,"head_dim":16,"rms_norm_eps":1e-5,"rope_theta":10000.0,"tie_word_embeddings":false,"decoding_mode":"hier_gen","recursive_loss_alpha":0.3}
        """

    private static let cohereAsrV2Config = """
        {"model_type":"cohere_asr_v2","vocab_size":256,"tie_word_embeddings":true,"pad_token_id":2,"bos_token_id":4,"eos_token_id":3,"decoder_start_token_id":1,
         "encoder_config":{"hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,"intermediate_size":128,"attention_bias":false,"mlp_bias":true,"attention_output_bias":true,"rms_norm_eps":2.44140625e-10,"rope_parameters":{"rope_type":"default","rope_theta":10000.0},"convolution_bias":true,"conv_kernel_size":5,"subsampling_factor":8,"subsampling_conv_channels":32,"subsampling_conv_kernel_size":3,"subsampling_conv_stride":2,"num_mel_bins":16,"feed_forward_residual_scale":0.5},
         "decoder_config":{"vocab_size":256,"hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"intermediate_size":128,"rms_norm_eps":2.44140625e-10,"rope_parameters":{"rope_type":"default","rope_theta":10000.0},"attention_bias":false,"mlp_bias":false,"max_position_embeddings":64,"encoder_hidden_size":64}}
        """

    private static let thetaConfig = """
        {"model_type":"theta","pipeline_class":"WeightSpacePipeline","d_model":256,"num_layers":2,"head_dim":128,"input_dim":256,"latent_dim":128,"condition_dim":128,"signal_dims":{"description":512,"lape":512},"window_config":{"window_size":32,"pad_windows":true}}
        """
    private static let sam3VideoConfig = """
        {"model_type":"sam3_video","low_res_mask_size":16,"detector_config":{"vision_config":{"fpn_hidden_size":32,"scale_factors":[4.0,2.0,1.0,0.5],"backbone_config":{"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":4,"num_channels":3,"image_size":16,"patch_size":4,"window_size":2,"global_attn_indexes":[1],"pretrain_image_size":16,"rope_theta":10000.0}},"mask_decoder_config":{"hidden_size":32,"mlp_dim":64,"num_hidden_layers":2,"num_attention_heads":4,"attention_downsample_rate":2,"num_multimask_outputs":3,"iou_head_depth":2,"iou_head_hidden_dim":32}},"tracker_config":{"prompt_encoder_config":{"hidden_size":32,"image_size":16,"patch_size":4,"mask_input_channels":8,"num_point_embeddings":4},"mask_decoder_config":{"hidden_size":32,"mlp_dim":64,"num_hidden_layers":2,"num_attention_heads":4,"attention_downsample_rate":2,"num_multimask_outputs":3,"iou_head_depth":2,"iou_head_hidden_dim":32},"num_maskmem":4,"memory_attention_hidden_size":32,"memory_attention_num_layers":2,"memory_attention_num_attention_heads":2,"memory_attention_downsample_rate":1,"memory_attention_feed_forward_hidden_size":64,"memory_encoder_hidden_size":32,"memory_encoder_output_channels":16,"mask_downsampler_embed_dim":32,"mask_downsampler_total_stride":16,"memory_fuser_num_layers":1,"memory_fuser_embed_dim":32,"memory_fuser_intermediate_dim":64,"memory_fuser_kernel_size":3,"memory_fuser_padding":1}}
        """

    private static let sam3DBodyConfig = """
        {"model_type":"sam3d_body_dinov3","image_size":[32,32],"backbone_config":{"type":"dinov3_vith16plus","hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":4,"patch_size":8,"num_register_tokens":2,"use_gated_mlp":true,"hidden_act":"silu"},"decoder_config":{"type":"sam","dim":32,"depth":2,"heads":4,"mlp_dim":64,"dim_head":8,"condition_type":"cliff","do_interm_preds":true,"do_keypoint_tokens":true,"do_hand_detect_tokens":true,"num_keypoints":10},"head_config":{"pose_type":"mhr","mlp_channel_div_factor":4,"mlp_depth":2,"num_mesh_vertices":24,"num_joints":10,"mask_embed_type":"v2"}}
        """

    private static let universalBrainBaseConfig = """
        {
          "brain_model_config": {
            "name": "PretrainedModel",
            "encoder": {"name": "TitanTransformer", "heads": 4, "depth": 2, "causal": false, "pos_embed": "none"},
            "encoder_dim": 64,
            "n_register_tokens": 4,
            "modality_embedding": true,
            "tokenizers": {
              "eeg": {
                "extractor": {"frequency": 200.0},
                "patchifiers": {
                  "space": {"pos_embed": {"name": "ChannelPositionEmbeddings", "n_spatial_dims": 3, "coordinate_scale": 5.0, "min_frequency": 1.0, "max_frequency": 32.0, "unknown_position": true}},
                  "time": {"patch_size": 16, "pos_embed": {"name": "TimeInSeconds", "start_seconds": 0.0, "base": 640.0, "max_frequency": 10.0, "token_time": "center"}}
                },
                "input_proj": {"name": "ConvStackPatchCnn", "channels": [16, 16], "kernel_sizes": [5, 3], "strides": [2, 2], "paddings": [2, 1], "groups": 4}
              },
              "meg": {
                "extractor": {"frequency": 200.0},
                "patchifiers": {
                  "space": {"pos_embed": {"name": "MegSensorEmbeddings", "n_spatial_dims": 3, "n_direction_features": 3, "n_coil_classes": 2, "coordinate_scale": 5.0, "min_frequency": 1.0, "max_frequency": 32.0, "unknown_position": true, "encoding": "xyz"}},
                  "time": {"patch_size": 16, "pos_embed": {"name": "TimeInSeconds", "start_seconds": 0.0, "base": 640.0, "max_frequency": 10.0, "token_time": "center"}}
                },
                "input_proj": {"name": "ConvStackPatchCnn", "channels": [16, 16], "kernel_sizes": [5, 3], "strides": [2, 2], "paddings": [2, 1], "groups": 4}
              },
              "ieeg": {
                "extractor": {"frequency": 500.0},
                "patchifiers": {
                  "space": {"pos_embed": {"name": "ChannelFeatureEmbeddings", "n_spatial_dims": 3, "n_regions": 105, "coordinate_scale": 1.15, "min_frequency": 1.0, "max_frequency": 32.0, "unknown_position": true}},
                  "time": {"patch_size": 20, "pos_embed": {"name": "TimeInSeconds", "start_seconds": 0.0, "base": 640.0, "max_frequency": 10.0, "token_time": "center"}}
                },
                "input_proj": {"name": "ConvStackPatchCnn", "channels": [16, 16], "kernel_sizes": [5, 3], "strides": [2, 2], "paddings": [2, 1], "groups": 4}
              },
              "fmri": {
                "extractor": {"frequency": 1.0},
                "patchifiers": {
                  "space": {"pos_embed": {"name": "ChannelPositionEmbeddings", "n_spatial_dims": 3, "coordinate_scale": 5.0, "min_frequency": 1.0, "max_frequency": 32.0, "unknown_position": true}},
                  "time": {"patch_size": 2, "pos_embed": {"name": "TimeInSeconds", "start_seconds": 0.0, "base": 640.0, "max_frequency": 10.0, "token_time": "center"}}
                },
                "input_proj": {"name": "PatchLayers", "num_patches": 4, "in_features": 8, "rank": 4, "shared_stage": "second", "bias": true}
              },
              "fnirs": {
                "extractor": {"frequency": 5.0},
                "patchifiers": {
                  "space": {"pos_embed": {"name": "ChannelFeatureEmbeddings", "n_spatial_dims": 3, "n_regions": 105, "coordinate_scale": 5.0, "min_frequency": 1.0, "max_frequency": 32.0, "unknown_position": true}},
                  "time": {"patch_size": 4, "pos_embed": {"name": "TimeInSeconds", "start_seconds": 0.0, "base": 640.0, "max_frequency": 10.0, "token_time": "center"}}
                },
                "input_proj": {"name": "Mlp", "in_features": 8, "bias": true}
              }
            }
          },
          "intermediate_size": 128
        }
        """

    private static let magentaRealtime3Config = """
        {"model_type":"magenta_realtime_3","encoder":{"num_layers":2,"hidden_size":32,"intermediate_size":64,"num_attention_heads":4,"head_dim":8,"max_past_horizon":4,"use_rope":true,"use_sink_scalars":true,"rms_norm_eps":1e-6},"temporal_decoder":{"num_layers":2,"hidden_size":32,"intermediate_size":64,"num_attention_heads":4,"head_dim":8,"max_past_horizon":4,"use_rope":true,"use_sink_scalars":true,"rms_norm_eps":1e-6,"distance_aware_dropout_rate":0.999,"distance_aware_dropout_alpha":0.9},"depth_decoder":{"num_layers":2,"hidden_size":16,"intermediate_size":32,"num_attention_heads":2,"head_dim":8,"max_past_horizon":4,"use_rope":true,"use_sink_scalars":false,"rms_norm_eps":1e-6},"audio":{"sample_rate":16000,"frame_rate":25,"channels":2,"codec_num_quantizers":8,"codec_codebook_size":16,"codec_embedding_dim":16,"stft_frame_length":320,"stft_frame_step":160,"stft_fft_length":320,"num_freq_bins":16,"encoder_base_conv_depth":4,"decoder_base_conv_depth":4,"channel_splits":2,"channel_recombo_block":-2,"ratios":[[2,2],[2,2]],"mults":[1,1]},"style_codebook_size":16,"style_num_levels":4,"style_embedding_dim":16,"input_audio_codebook_size":16,"input_audio_num_levels":4,"role_codebook_size":7,"cfg_style_codebook_size":26,"cfg_audio_codebook_size":21,"cfg_role_codebook_size":26,"num_extra_tokens":6,"target_codebook_size":16,"target_num_codebooks":4,"sos_token_id":0,"soft_cap_logits":30.0}
        """
}
