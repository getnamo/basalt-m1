import Foundation
import MLXLMCommon
import MLXVLM

extension TinyModel.Family {
    static let lfm3VLConfig = """
        {"model_type": "lfm3_vl", "downsample_factor": 2, "image_token_id": 240, "video_token_id": 241,
         "vision_start_token_id": 238, "vision_end_token_id": 239, "projector_bias": true,
         "projector_hidden_act": "gelu", "projector_hidden_size": 48, "projector_layer_norm_eps": 1e-6,
         "tie_word_embeddings": true,
         "vision_config": {"model_type": "lfm3_vl_vision", "hidden_size": 32, "intermediate_size": 48,
          "num_hidden_layers": 3, "num_attention_heads": 4, "num_key_value_heads": 2, "in_channels": 3,
          "patch_size": 4, "temporal_patch_size": 2, "spatial_merge_size": 2, "conv_kernel_size": 3,
          "norm_eps": 1e-5, "layer_types": ["conv", "full_attention", "conv"],
          "rope_parameters": {"rope_theta": 1000000.0, "rope_type": "axial"}},
         "text_config": {"model_type": "lfm3", "vocab_size": 256, "hidden_size": 64, "intermediate_size": 128,
          "num_hidden_layers": 6, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
          "norm_eps": 1e-5, "conv_bias": false, "conv_L_cache": 7, "sliding_window": \(TinyModel.slidingWindow),
          "use_sandwich_norm": true, "tie_word_embeddings": true,
          "layer_types": ["conv", "full_attention", "conv", "sliding_attention", "conv", "full_attention"],
          "rope_parameters": {"full_attention": {"rope_type": "default", "rope_theta": 1000000.0, "partial_rotary_factor": 0.5},
           "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0}}}}
        """

    func lfm3VLModel(_ config: Data) throws -> any LanguageModel {
        LFM3VL(try JSONDecoder.json5().decode(LFM3VLConfiguration.self, from: config))
    }
}
