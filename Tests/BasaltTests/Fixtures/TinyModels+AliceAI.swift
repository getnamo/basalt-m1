import Foundation

extension TinyModel.Family {
    static let aliceAIConfig = """
        {"model_type": "alice_ai", "vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 4,
         "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
         "linear_num_key_heads": 2, "linear_num_value_heads": 2, "linear_key_head_dim": 32,
         "linear_value_head_dim": 32, "linear_conv_kernel_dim": 4,
         "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
         "partial_rotary_factor": 0.25, "rope_theta": 1000000.0,
         "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
         "shared_expert_intermediate_size": 32, "router_score_function": "sigmoid",
         "router_bias_correction": true, "block_attn_res_block_size": 2,
         "kda_allow_negative_eigenvalues": false, "rms_norm_eps": 1e-6, "tie_word_embeddings": false}
        """
}
