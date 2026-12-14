import Foundation

enum ArchKeyCatalog {
    static let denseMLPLeaves: Set<String> = [
        "gate_proj", "up_proj", "down_proj", "up", "down", "gate_up_proj", "w1", "w2", "w3",
        "c_fc", "c_proj", "fc1", "fc2", "mlp_in", "mlp_out", "ffn_in", "ffn_out",
        "linear_fc1", "linear_fc2", "dense_h_to_4h", "dense_4h_to_h", "linear_in", "linear_out", "input_linear", "output_linear",
        "in_layer", "out_layer", "proj_mlp", "proj_out",
    ]
    static let standardTwoLayerLeaves: Set<String> = [
        "c_fc", "c_proj", "fc1", "fc2", "mlp_in", "mlp_out", "ffn_in", "ffn_out",
        "linear_fc1", "linear_fc2", "dense_h_to_4h", "dense_4h_to_h", "in_layer", "out_layer",
    ]
    static let layerNormNames: Set<String> = [
        "input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm",
        "pre_feedforward_layernorm_1", "pre_feedforward_layernorm_2", "post_feedforward_layernorm_1", "post_feedforward_layernorm_2",
        "pre_ff_layernorm", "post_ff_layernorm", "post_per_layer_input_norm", "operator_norm", "ffn_norm",
        "attention_norm", "attention_norm1", "attention_norm2", "post_attention_norm", "ffn_norm1", "ffn_norm2", "post_ffn_norm",
        "norm", "norm1", "norm2", "ln_1", "ln_2", "self_norm", "cross_norm", "ada_ln", "layer_scalar",
        "self_attn_layer_norm", "encoder_attn_layer_norm", "final_layer_norm", "norm_out", "scale_shift_table", "audio_scale_shift_table",
        "pre_norm", "post_norm", "pre_ffn_norm", "final_ln", "encoder_ln",
        "self_attn.pre_norm", "self_attn.post_norm", "cross_attn.pre_norm", "cross_attn.post_norm", "ffn.pre_norm", "ffn.post_norm",
    ]
    static let ergoMoEOnlyLeaves: Set<String> = [
        "gate_kernel", "router_bias", "up_proj_scale", "down_proj_scale",
        "expert_output_norm", "shared_up_proj", "shared_down_proj", "shared_expert_output_norm",
    ]
    static let moeLeaves: Set<String> = [
        "gate", "e_score_correction_bias", "expert_bias", "router", "proj", "scale", "layer",
        "gate_up_proj", "down_proj", "per_expert_scale", "gate_proj", "up_proj", "w1", "w2", "w3", "fc1", "fc2", "shared_expert_gate",
        "gate_kernel", "router_bias", "up_proj_scale", "down_proj_scale", "shared_up_proj", "shared_down_proj",
    ]
    static let moeContainers: Set<String> = [
        "experts", "switch_mlp", "switch_glu", "shared_expert", "shared_experts", "shared_mlp", "shared_expert_gate", "router",
    ]
    static let attnLeaves: Set<String> = [
        "q_proj", "k_proj", "v_proj", "o_proj", "out_proj", "dense", "wq", "wk", "wv", "wo", "proj",
        "linear_q", "linear_k", "linear_v", "linear_out", "qkv_proj", "wqkv", "qkv", "c_attn", "c_proj", "query_key_value",
        "in_proj", "in_proj_weight", "in_proj_bias", "q_norm", "k_norm", "v_norm", "q_layernorm", "k_layernorm",
        "norm_query", "norm_key", "kv_a_proj_with_mqa", "kv_a_layernorm", "kv_b_proj", "q_a_proj", "q_a_layernorm",
        "q_b_proj", "embed_q", "unembed_out", "g_proj", "o_norm", "alibi", "alibi_slopes", "sink_scalars",
        "to_q", "to_k", "to_v", "to_qkv", "to_out", "norm_q", "norm_k", "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out",
        "a_qkv", "c_qkv", "a_proj", "c_proj", "a_q_layernorm", "a_k_layernorm", "c_q_layernorm", "c_k_layernorm",
        "to_query", "to_key", "to_value", "out_layer", "query_norm", "key_norm",
    ]
    static let rootAttnLeaves: Set<String> = [
        "qkv", "out_proj", "self_qkv", "self_out", "cross_q", "cross_kv", "cross_out",
        "q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm", "v_norm", "c_attn", "c_proj", "in_proj_weight", "in_proj_bias",
        "to_q", "to_k", "to_v", "to_out", "a_qkv", "c_qkv", "a_proj", "c_proj",
    ]
    static let indexerLeaves: Set<String> = ["wk", "wq_b", "weights_proj", "k_norm", "index_qk_proj", "q_layernorm", "k_layernorm"]
    static let recurrenceLeaves: Set<String> = [
        "in_proj", "in_proj_qkv", "in_proj_qkvz", "in_proj_ba", "in_proj_z", "in_proj_b", "in_proj_a",
        "out_proj", "q_proj", "k_proj", "v_proj", "o_proj", "a_proj", "b_proj", "w_proj", "g_proj",
        "f_proj", "f_a_proj", "f_b_proj", "g_a_proj", "g_b_proj", "x_proj", "dt_proj", "delta_proj",
        "conv1d", "conv", "q_conv1d", "k_conv1d", "v_conv1d", "a_log", "a_log_bias", "dt_bias", "d",
        "norm", "o_norm", "dt_layernorm", "b_layernorm", "c_layernorm", "b_norm", "c_norm", "b_bias", "c_bias",
        "mimo_x", "mimo_z", "mimo_o", "norm_conv",
    ]
    static let visionLeaves: Set<String> = [
        "patch_embed", "patch_embedding", "patch_embeddings", "pos_embed", "position_embedding", "position_embeddings",
        "rotary_pos_emb", "class_embedding", "cls_token", "embeddings", "attn", "att", "self_attn",
        "mlp", "merger", "deepstack_merger_list", "deepstack_mergers", "mm_projector", "multi_modal_projector",
        "projector", "connector", "projection", "ln_in", "ln_mid", "ln_out", "mlp_fc2",
        "image_newline", "view_separator", "view_seperator",
        "norm", "norm1", "norm2", "layer_norm", "layer_norm1", "layer_norm2",
        "pre_layrnorm", "post_layernorm", "layernorm", "ln_pre", "ln_post",
        "linear_fc1", "linear_fc2", "linear_1", "linear_2", "lin1", "lin2",
        "qkv", "qkv_proj", "q_proj", "k_proj", "v_proj", "o_proj",
        "out_proj", "proj", "fc1", "fc2", "gate_proj", "up_proj", "down_proj",
        "neck", "net_2", "net_3", "rel_pos_h", "rel_pos_w", "conv", "conv1", "conv2",
        "input_layernorm", "post_attention_layernorm", "layers", "blocks",
    ]
    static let audioLeaves: Set<String> = [
        "conv", "conv1", "conv2", "conv_in", "conv_mid", "lin_mid", "conv_end", "lin_end", "lin_out",
        "pointwise_conv1", "pointwise_conv2", "depthwise_conv", "batch_norm", "linear_q", "linear_k", "linear_v", "linear_out",
        "q_proj", "k_proj", "v_proj", "o_proj", "out_proj", "q_layernorm", "k_layernorm", "norm", "norm1", "norm2",
        "layer_norm", "ln_post", "ln", "self_attn", "encoder_attn", "self_attn_layer_norm", "encoder_attn_layer_norm",
        "final_layer_norm", "norm_feed_forward1", "feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2",
        "feed_forward2", "norm_out", "fc1", "fc2", "w1", "w2", "w3", "linear", "linear_1", "linear_2",
        "projector", "audio_projector", "embed_positions", "embed_tokens", "token_embedding", "positional_embedding",
        "proj_out", "pre_encode", "joint", "pred", "enc", "dec", "dwconv", "pw1", "pw2", "text_emb", "text_conv",
        "mel_proj", "mel_in", "head_norm", "istft_head", "scale_codebooks", "audio_head", "embedding_norm",
        "downsample", "lfm", "operator_norm", "ffn_norm", "in_proj", "feed_forward", "pos_bias_u", "pos_bias_v", "linear_pos",
        "out", "proj", "out_norm", "final_norm", "q_norm", "k_norm", "gate_proj", "up_proj", "down_proj",
        "input_layernorm", "post_attention_layernorm", "final_layernorm", "self_norm", "cross_norm", "encoder_bridge",
        "subframe_embeddings", "mel_projection", "encoder_projection", "pointwise_conv", "classifier",
        "enc_proj", "pw", "sub", "net", "layers", "blocks", "word_timestamp_head", "fb", "window",
    ]
    static let weightSpaceTopLeaves: Set<String> = [
        "input_layer", "output_layer", "position_embedding", "final_adaln", "sampler", "signal_modules", "conditioning_dropout",
    ]
    static let mediaDiTTopLeaves: Set<String> = [
        "x_embedders", "context_embedder", "timestep_embedder", "target_timestep_embedder",
        "early_stream_modulations", "single_stream_modulations", "norm_out",
        "time_embed_table", "visual_embeddings", "out_layer",
    ]
}
