import Foundation

extension TinyModel.Family {
    static let qwen4MoeConfig = """
        {"model_type": "qwen4_moe_text", "vocab_size": 256, "eos_token_id": 255, "hidden_size": 64,
         "num_hidden_layers": 4, "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 2,
         "head_dim": 32, "rms_norm_eps": 1e-6, "tie_word_embeddings": false, "output_gate_type": "sigmoid",
         "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
         "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 32,
         "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4, "hc_count": 4, "hc_lowrank": 64,
         "indexer_n_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 32, "indexer_budget": 8,
         "indexer_compress_ratio": 2, "num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
         "shared_expert_intermediate_size": 32, "norm_topk_prob": true, "decoder_sparse_step": 1,
         "ple_layer_ids": [2], "ple_embed_dim": 256, "ngram_vocab_size_base": 31,
         "make_ngram_vocab_size_divisible_by": 16, "ngram_size": 3, "heads_per_ngram": 2,
         "split_ngram_parts": 4, "ple_conv_kernel_size": 4, "seed": 1234,
         "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
          "mrope_section": [1, 1, 2], "mrope_interleaved": true}}
        """
}
