import Foundation
import MLXLMCommon
@testable import BasaltInference

extension TinyModel.Family {
    static let moshiConfig = """
        {"model_type": "moshi", "vocab_size": 256, "text_card": 256, "text_padding_id": 3, "text_start_id": 1,
         "hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
         "head_dim": 16, "intermediate_size": 128, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
         "context": 256, "card": 64, "n_q": 16, "dep_q": 8, "num_agent_codebooks": 8, "num_user_codebooks": 8,
         "delays": [0, 0, 1, 1, 1, 1, 1, 1], "tie_word_embeddings": false,
         "depformer": {"depformer_dim": 32, "depformer_num_layers": 2, "depformer_num_heads": 4,
          "depformer_num_kv_heads": 2, "depformer_head_dim": 8, "depformer_dim_feedforward": 64,
          "depformer_weights_per_step": true}}
        """
}
