import Foundation
import MLXLMCommon
import MLXVLM

enum TinyGemma4Unified {
    static func model(_ config: Data) throws -> any LanguageModel {
        let decoder = JSONDecoder.json5()
        if try decoder.decode(BaseConfiguration.self, from: config).modelType == "gemma4" {
            return MLXVLM.Gemma4(try decoder.decode(MLXVLM.Gemma4Configuration.self, from: config))
        }
        return Gemma4Unified(try decoder.decode(Gemma4UnifiedConfiguration.self, from: config))
    }

    static let visionConfig = """
        {"model_type": "gemma4", "vocab_size": 256, "image_token_id": 255, "audio_token_id": 254, "video_token_id": 253,
         "boi_token_id": 252, "eoi_token_id": 251,
         "text_config": {"model_type": "gemma4_text", "hidden_size": 64, "num_hidden_layers": 4, "intermediate_size": 128,
          "num_attention_heads": 4, "num_key_value_heads": 2, "num_global_key_value_heads": 2, "head_dim": 16, "global_head_dim": 16,
          "num_kv_shared_layers": 0, "hidden_size_per_layer_input": 0, "vocab_size": 256, "sliding_window": \(TinyModel.slidingWindow),
          "sliding_window_pattern": 2, "attention_k_eq_v": true, "use_double_wide_mlp": false,
          "enable_moe_block": true, "num_experts": 8, "top_k_experts": 2, "moe_intermediate_size": 32,
          "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"], "tie_word_embeddings": true},
         "vision_config": {"hidden_size": 16, "num_hidden_layers": 1, "intermediate_size": 32, "num_attention_heads": 2,
          "num_key_value_heads": 2, "head_dim": 8, "position_embedding_size": 64}}
        """
}

extension TinyModel.Family {
    var joinsSweeps: Bool { self != .gemma4Vision && self != .cohereAsrV2 && self != .theta && self != .magentaRealtime3 }
}
