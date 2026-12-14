import Foundation
import MLXLMCommon
import MLXVLM

extension TinyModel.Family {
    private static let lfm3AudioEncoderConfig = """
        {"model_type": "lfm3_audio_encoder", "conv_channels": 8, "hidden_size": 64, "num_mel_bins": 16,
         "sliding_window": \(TinyModel.slidingWindow),
         "text_config": {"model_type": "lfm2", "hidden_size": 64, "intermediate_size": 96,
          "block_auto_adjust_ff_dim": false, "num_hidden_layers": 2, "num_attention_heads": 4,
          "num_key_value_heads": 2, "head_dim": 16, "norm_eps": 1e-5, "conv_bias": false, "conv_L_cache": 3,
          "layer_types": ["conv", "full_attention"],
          "rope_parameters": {"rope_theta": 1000000.0, "rope_type": "default"}}}
        """

    private static let lfm3MultimodalTextConfig = """
        {"model_type": "lfm3", "vocab_size": 256, "hidden_size": 64, "intermediate_size": 128,
         "num_hidden_layers": 6, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
         "norm_eps": 1e-5, "conv_bias": false, "conv_L_cache": 7, "sliding_window": \(TinyModel.slidingWindow),
         "use_sandwich_norm": true, "tie_word_embeddings": true,
         "layer_types": ["conv", "full_attention", "conv", "sliding_attention", "conv", "full_attention"],
         "rope_parameters": {"full_attention": {"rope_type": "default", "rope_theta": 1000000.0, "partial_rotary_factor": 0.5},
          "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0}}}
        """

    static let lfm3AudioConfig = """
        {"model_type": "lfm3_audio", "audio_token_id": 242, "audio_out_token_id": 243,
         "tie_word_embeddings": true,
         "audio_encoder_config": \(lfm3AudioEncoderConfig),
         "text_config": \(lfm3MultimodalTextConfig)}
        """

    static let lfm3OmniConfig = """
        {"model_type": "lfm3_omni", "downsample_factor": 2, "image_token_id": 240, "video_token_id": 241,
         "audio_token_id": 242, "audio_out_token_id": 243, "vision_start_token_id": 238, "vision_end_token_id": 239,
         "projector_bias": true, "projector_hidden_act": "gelu", "projector_hidden_size": 48,
         "projector_layer_norm_eps": 1e-6, "tie_word_embeddings": true,
         "vision_config": {"model_type": "lfm3_vl_vision", "hidden_size": 32, "intermediate_size": 48,
          "num_hidden_layers": 3, "num_attention_heads": 4, "num_key_value_heads": 2, "in_channels": 3,
          "patch_size": 4, "temporal_patch_size": 2, "spatial_merge_size": 2, "conv_kernel_size": 3,
          "norm_eps": 1e-5, "layer_types": ["conv", "full_attention", "conv"],
          "rope_parameters": {"rope_theta": 1000000.0, "rope_type": "axial"}},
         "audio_encoder_config": \(lfm3AudioEncoderConfig),
         "text_config": \(lfm3MultimodalTextConfig)}
        """

    func lfm3AudioModel(_ config: Data) throws -> any LanguageModel {
        LFM3Audio(try JSONDecoder.json5().decode(LFM3AudioConfiguration.self, from: config))
    }

    func lfm3OmniModel(_ config: Data) throws -> any LanguageModel {
        LFM3Omni(try JSONDecoder.json5().decode(LFM3OmniConfiguration.self, from: config))
    }
}
