@testable import BasaltCore
import Foundation
import Testing

private struct SynthSpec {
    let name: String
    let shape: [Int]
    let dtype: String

    init(_ name: String, _ shape: [Int], _ dtype: String = "BF16") {
        (self.name, self.shape, self.dtype) = (name, shape, dtype)
    }
}

private enum SynthTopologyBuilder {
    private static let multimodalTokens: Set<String> = [
        "vision", "vision_tower", "vision_model", "visual", "vision_encoder",
        "audio", "audio_tower", "audio_model", "audio_encoder", "speech",
        "mm_projector", "multi_modal_projector", "projector", "merger", "connector", "image_newline",
    ]
    private static let auxiliaryTokens: Set<String> = [
        "inv_freq", "cos_cached", "sin_cached", "causal_mask", "running_mean",
        "running_var", "num_batches_tracked", "rotary_emb", "freqs_cis", "mtp", "draft",
    ]
    private static let layerContainers: Set<String> = [
        "layers", "layer", "h", "blocks", "block", "transformer_blocks", "decoder_layers", "encoder_layers",
    ]
    private static let embeddingTokens: Set<String> = [
        "embed_tokens", "tok_embeddings", "word_embeddings", "wte", "wpe",
        "position_embeddings", "shared", "lm_head", "output", "classifier", "score",
    ]

    static func build(
        _ id: String,
        specs: [SynthSpec],
        configFields: [String: TopologyConfigValue]? = nil
    ) -> CheckpointTopology {
        var offset: Int64 = 128
        var descriptors: [TensorDescriptor] = []
        for item in specs {
            let bytes = Int64(max(4, item.shape.reduce(1, *) * 2))
            descriptors.append(TensorDescriptor(
                name: item.name, shape: item.shape, dtype: item.dtype,
                byteOffset: offset, byteLength: bytes, shardID: "model-00001-of-00001.safetensors"
            ))
            offset += bytes
        }
        var layers: [Int: [TensorDescriptor]] = [:]
        var (emb, mm, aux) = ([TensorDescriptor](), [TensorDescriptor](), [TensorDescriptor]())
        for d in descriptors {
            let parts = d.normalizedPath.split(separator: ".").map { $0.lowercased() }
            if !multimodalTokens.isDisjoint(with: parts) { mm.append(d) }
            else if !auxiliaryTokens.isDisjoint(with: parts) { aux.append(d) }
            else if let idx = layerIdx(parts) { layers[idx, default: []].append(d) }
            else if !embeddingTokens.isDisjoint(with: parts) { emb.append(d) }
            else { aux.append(d) }
        }
        let cfg = configFields.map { ConfigSnapshot(rawFields: $0) }
        let quant = TensorTopologyScanner.detectQuantization(tensors: descriptors, config: cfg)
        let summary = CheckpointTopology.SourceSummary(
            sourcePath: "/synthetic/\(id)", shardNames: ["model-00001-of-00001.safetensors"],
            totalFileBytes: offset, tensorCount: descriptors.count, metadata: ["format": "mlx"]
        )
        let partitions = CheckpointTopology.Partitions(
            layers: layers, embeddingsAndHeads: emb, multimodalTowers: mm, auxiliaryBuffers: aux
        )
        return CheckpointTopology(summary: summary, partitions: partitions, quantization: quant, config: cfg)
    }

    private static func layerIdx(_ parts: [String]) -> Int? {
        for i in parts.indices where i + 1 < parts.count && layerContainers.contains(parts[i]) {
            if let idx = Int(parts[i + 1]), idx >= 0 { return idx }
        }
        return nil
    }

    static func swigluLayer(_ idx: Int, d: Int, inter: Int, prefix: String = "model.layers", bias: Bool = false) -> [SynthSpec] {
        var out = [
            SynthSpec("\(prefix).\(idx).input_layernorm.weight", [d]),
            SynthSpec("\(prefix).\(idx).post_attention_layernorm.weight", [d]),
            SynthSpec("\(prefix).\(idx).mlp.gate_proj.weight", [inter, d]),
            SynthSpec("\(prefix).\(idx).mlp.up_proj.weight", [inter, d]),
            SynthSpec("\(prefix).\(idx).mlp.down_proj.weight", [d, inter]),
        ]
        if bias {
            out.append(SynthSpec("\(prefix).\(idx).input_layernorm.bias", [d]))
            out.append(SynthSpec("\(prefix).\(idx).post_attention_layernorm.bias", [d]))
        }
        return out
    }

    static func splitAttn(_ idx: Int, d: Int, qOut: Int, kvOut: Int, qkNormDim: Int? = nil) -> [SynthSpec] {
        var out = [
            SynthSpec("model.layers.\(idx).self_attn.q_proj.weight", [qOut, d]),
            SynthSpec("model.layers.\(idx).self_attn.k_proj.weight", [kvOut, d]),
            SynthSpec("model.layers.\(idx).self_attn.v_proj.weight", [kvOut, d]),
            SynthSpec("model.layers.\(idx).self_attn.o_proj.weight", [d, qOut == 2 * d && kvOut < d ? d : qOut]),
        ]
        if let qkNormDim {
            out.append(SynthSpec("model.layers.\(idx).self_attn.q_norm.weight", [qkNormDim]))
            out.append(SynthSpec("model.layers.\(idx).self_attn.k_norm.weight", [qkNormDim]))
        }
        return out
    }

    static func mlaBlock(_ idx: Int, d: Int, kvLora: Int, qLora: Int?) -> [SynthSpec] {
        var out = [
            SynthSpec("model.layers.\(idx).self_attn.kv_a_proj_with_mqa.weight", [kvLora + 32, d]),
            SynthSpec("model.layers.\(idx).self_attn.kv_a_layernorm.weight", [kvLora]),
            SynthSpec("model.layers.\(idx).self_attn.kv_b_proj.weight", [4 * 96, kvLora]),
            SynthSpec("model.layers.\(idx).self_attn.o_proj.weight", [d, 4 * 64]),
        ]
        if let qLora {
            out.append(SynthSpec("model.layers.\(idx).self_attn.q_a_proj.weight", [qLora, d]))
            out.append(SynthSpec("model.layers.\(idx).self_attn.q_a_layernorm.weight", [qLora]))
            out.append(SynthSpec("model.layers.\(idx).self_attn.q_b_proj.weight", [4 * 96, qLora]))
        } else {
            out.append(SynthSpec("model.layers.\(idx).self_attn.q_proj.weight", [4 * 96, d]))
        }
        return out
    }
}

extension SynthTopologyBuilder {
    static func llama3GQA() -> CheckpointTopology {
        var t = [SynthSpec("model.embed_tokens.weight", [1024, 128]), SynthSpec("model.norm.weight", [128]), SynthSpec("lm_head.weight", [1024, 128])]
        for i in 0 ..< 4 {
            t += swigluLayer(i, d: 128, inter: 256) + splitAttn(i, d: 128, qOut: 128, kvOut: 64)
            t.append(SynthSpec("model.layers.\(i).self_attn.rotary_emb.inv_freq", [16], "F32"))
        }
        return build("llama3-gqa", specs: t)
    }

    static func llama2MHA() -> CheckpointTopology {
        var t = [SynthSpec("model.embed_tokens.weight", [1024, 128]), SynthSpec("model.norm.weight", [128])]
        for i in 0 ..< 4 { t += swigluLayer(i, d: 128, inter: 256) + splitAttn(i, d: 128, qOut: 128, kvOut: 128) }
        return build("llama2-mha", specs: t, configFields: ["num_attention_heads": .int(4), "num_key_value_heads": .int(4), "tie_word_embeddings": .bool(true)])
    }

    static func gptLayerNormAlibi() -> CheckpointTopology {
        var t = [SynthSpec("transformer.wte.weight", [512, 64]), SynthSpec("transformer.wpe.weight", [256, 64]), SynthSpec("transformer.ln_f.weight", [64]), SynthSpec("transformer.ln_f.bias", [64])]
        for i in 0 ..< 3 {
            t += [
                SynthSpec("transformer.h.\(i).ln_1.weight", [64]), SynthSpec("transformer.h.\(i).ln_1.bias", [64]),
                SynthSpec("transformer.h.\(i).attn.c_attn.weight", [192, 64]), SynthSpec("transformer.h.\(i).attn.c_attn.bias", [192]),
                SynthSpec("transformer.h.\(i).attn.c_proj.weight", [64, 64]), SynthSpec("transformer.h.\(i).ln_2.weight", [64]),
                SynthSpec("transformer.h.\(i).ln_2.bias", [64]), SynthSpec("transformer.h.\(i).mlp.c_fc.weight", [256, 64]),
                SynthSpec("transformer.h.\(i).mlp.c_proj.weight", [64, 256]),
            ]
        }
        return build("gpt-alibi", specs: t, configFields: ["alibi": .bool(true), "num_attention_heads": .int(4)])
    }

    static func qwen3Dense() -> CheckpointTopology {
        var t = [SynthSpec("model.embed_tokens.weight", [1024, 128]), SynthSpec("model.norm.weight", [128]), SynthSpec("lm_head.weight", [1024, 128])]
        for i in 0 ..< 4 { t += swigluLayer(i, d: 128, inter: 256) + splitAttn(i, d: 128, qOut: 256, kvOut: 64, qkNormDim: 32) }
        return build("qwen3-dense", specs: t)
    }

    static func qwen3MoE() -> CheckpointTopology {
        var t = [SynthSpec("model.embed_tokens.weight", [1024, 128]), SynthSpec("model.norm.weight", [128]), SynthSpec("lm_head.weight", [1024, 128])]
        for i in 0 ..< 2 {
            t += [SynthSpec("model.layers.\(i).input_layernorm.weight", [128]), SynthSpec("model.layers.\(i).post_attention_layernorm.weight", [128])]
            t += splitAttn(i, d: 128, qOut: 128, kvOut: 64, qkNormDim: 32)
            t.append(SynthSpec("model.layers.\(i).mlp.gate.weight", [8, 128]))
            for e in 0 ..< 8 {
                t += [
                    SynthSpec("model.layers.\(i).mlp.experts.\(e).gate_proj.weight", [64, 128]),
                    SynthSpec("model.layers.\(i).mlp.experts.\(e).up_proj.weight", [64, 128]),
                    SynthSpec("model.layers.\(i).mlp.experts.\(e).down_proj.weight", [128, 64]),
                ]
            }
        }
        return build("qwen3-moe", specs: t, configFields: ["num_experts_per_tok": .int(2)])
    }

    static func qwen35Hybrid() -> CheckpointTopology {
        var t = [SynthSpec("model.embed_tokens.weight", [1024, 128]), SynthSpec("model.norm.weight", [128]), SynthSpec("lm_head.weight", [1024, 128])]
        for i in 0 ..< 4 {
            t += swigluLayer(i, d: 128, inter: 256)
            if i == 3 {
                t += [
                    SynthSpec("model.layers.3.self_attn.q_proj.weight", [256, 128]),
                    SynthSpec("model.layers.3.self_attn.k_proj.weight", [64, 128]),
                    SynthSpec("model.layers.3.self_attn.v_proj.weight", [64, 128]),
                    SynthSpec("model.layers.3.self_attn.o_proj.weight", [128, 128]),
                    SynthSpec("model.layers.3.self_attn.q_norm.weight", [32]),
                    SynthSpec("model.layers.3.self_attn.k_norm.weight", [32]),
                ]
            } else {
                t += [
                    SynthSpec("model.layers.\(i).linear_attn.in_proj_qkv.weight", [384, 128]),
                    SynthSpec("model.layers.\(i).linear_attn.in_proj_z.weight", [128, 128]),
                    SynthSpec("model.layers.\(i).linear_attn.in_proj_b.weight", [4, 128]),
                    SynthSpec("model.layers.\(i).linear_attn.in_proj_a.weight", [4, 128]),
                    SynthSpec("model.layers.\(i).linear_attn.conv1d.weight", [384, 4, 1]),
                    SynthSpec("model.layers.\(i).linear_attn.A_log", [4], "F32"),
                    SynthSpec("model.layers.\(i).linear_attn.dt_bias", [4], "F32"),
                    SynthSpec("model.layers.\(i).linear_attn.norm.weight", [32]),
                    SynthSpec("model.layers.\(i).linear_attn.out_proj.weight", [128, 128]),
                ]
            }
        }
        return build("qwen35-hybrid", specs: t, configFields: [
            "rope_scaling": .object(["type": .string("yarn"), "factor": .double(2.0), "partial_rotary_factor": .double(0.25)]),
        ])
    }

    static func qwen35MoEHybrid() -> CheckpointTopology {
        var t = [SynthSpec("model.embed_tokens.weight", [1024, 128]), SynthSpec("model.norm.weight", [128])]
        for i in 0 ..< 4 {
            t += [SynthSpec("model.layers.\(i).input_layernorm.weight", [128]), SynthSpec("model.layers.\(i).post_attention_layernorm.weight", [128])]
            if i == 3 { t += splitAttn(3, d: 128, qOut: 128, kvOut: 64, qkNormDim: 32) } else {
                t += [
                    SynthSpec("model.layers.\(i).linear_attn.in_proj_qkv.weight", [384, 128]),
                    SynthSpec("model.layers.\(i).linear_attn.in_proj_b.weight", [4, 128]),
                    SynthSpec("model.layers.\(i).linear_attn.in_proj_a.weight", [4, 128]),
                    SynthSpec("model.layers.\(i).linear_attn.conv1d.weight", [384, 4, 1]),
                    SynthSpec("model.layers.\(i).linear_attn.A_log", [4]),
                    SynthSpec("model.layers.\(i).linear_attn.out_proj.weight", [128, 128]),
                ]
            }
            t += [
                SynthSpec("model.layers.\(i).mlp.gate.weight", [16, 128]),
                SynthSpec("model.layers.\(i).mlp.switch_mlp.gate_proj.weight", [16, 64, 128]),
                SynthSpec("model.layers.\(i).mlp.switch_mlp.up_proj.weight", [16, 64, 128]),
                SynthSpec("model.layers.\(i).mlp.switch_mlp.down_proj.weight", [16, 128, 64]),
                SynthSpec("model.layers.\(i).mlp.shared_expert.gate_proj.weight", [64, 128]),
                SynthSpec("model.layers.\(i).mlp.shared_expert.up_proj.weight", [64, 128]),
                SynthSpec("model.layers.\(i).mlp.shared_expert.down_proj.weight", [128, 64]),
                SynthSpec("model.layers.\(i).mlp.shared_expert_gate.weight", [1, 128]),
            ]
        }
        return build("qwen35-moe", specs: t)
    }

    static func qwen4HyperPLE() -> CheckpointTopology {
        var t = [
            SynthSpec("model.embed_tokens.weight", [1024, 128]),
            SynthSpec("model.hyper_connection_mixer.h_res", [4, 4]),
            SynthSpec("model.norm.weight", [128]),
        ]
        for i in 0 ..< 2 {
            t += swigluLayer(i, d: 128, inter: 256) + [
                SynthSpec("model.layers.\(i).attn_hyper_connection.alpha_pre", [1]),
                SynthSpec("model.layers.\(i).mlp_hyper_connection.alpha_post", [1]),
                SynthSpec("model.layers.\(i).ple.ple_proj.weight", [128, 64]),
                SynthSpec("model.layers.\(i).ple.ple_norm.weight", [128]),
            ]
            if i == 0 {
                t += [
                    SynthSpec("model.layers.0.linear_attn.in_proj_qkv.weight", [384, 128]),
                    SynthSpec("model.layers.0.linear_attn.in_proj_b.weight", [4, 128]),
                    SynthSpec("model.layers.0.linear_attn.in_proj_a.weight", [4, 128]),
                    SynthSpec("model.layers.0.linear_attn.conv1d.weight", [384, 4, 1]),
                    SynthSpec("model.layers.0.linear_attn.A_log", [4]),
                    SynthSpec("model.layers.0.linear_attn.out_proj.weight", [128, 128]),
                ]
            } else {
                t += splitAttn(1, d: 128, qOut: 128, kvOut: 64, qkNormDim: 32)
                t.append(SynthSpec("model.layers.1.self_attn.indexer.index_qk_proj.weight", [64, 128]))
            }
        }
        return build("qwen4-hyper-ple", specs: t)
    }
}

extension SynthTopologyBuilder {
    static func gemma4Dense() -> CheckpointTopology {
        var t = [
            SynthSpec("model.embed_tokens.weight", [1024, 128]),
            SynthSpec("model.embed_tokens_per_layer.weight", [1024, 32]),
            SynthSpec("model.per_layer_model_projection.weight", [64, 128]),
            SynthSpec("model.per_layer_projection_norm.weight", [32]),
            SynthSpec("model.norm.weight", [128]),
        ]
        for i in 0 ..< 6 {
            let hd = i >= 4 ? 64 : 32
            let inter = i == 5 ? 512 : 256
            t += [
                SynthSpec("model.layers.\(i).input_layernorm.weight", [128]),
                SynthSpec("model.layers.\(i).post_attention_layernorm.weight", [128]),
                SynthSpec("model.layers.\(i).pre_feedforward_layernorm.weight", [128]),
                SynthSpec("model.layers.\(i).post_feedforward_layernorm.weight", [128]),
                SynthSpec("model.layers.\(i).per_layer_input_gate.weight", [32, 128]),
                SynthSpec("model.layers.\(i).per_layer_projection.weight", [128, 32]),
                SynthSpec("model.layers.\(i).post_per_layer_input_norm.weight", [128]),
                SynthSpec("model.layers.\(i).layer_scalar", [1]),
                SynthSpec("model.layers.\(i).self_attn.q_proj.weight", [4 * hd, 128]),
                SynthSpec("model.layers.\(i).self_attn.q_norm.weight", [hd]),
                SynthSpec("model.layers.\(i).self_attn.o_proj.weight", [128, 4 * hd]),
                SynthSpec("model.layers.\(i).mlp.gate_proj.weight", [inter, 128]),
                SynthSpec("model.layers.\(i).mlp.up_proj.weight", [inter, 128]),
                SynthSpec("model.layers.\(i).mlp.down_proj.weight", [128, inter]),
            ]
            if i < 5 {
                t.append(SynthSpec("model.layers.\(i).self_attn.k_proj.weight", [hd, 128]))
                t.append(SynthSpec("model.layers.\(i).self_attn.k_norm.weight", [hd]))
                if i < 4 { t.append(SynthSpec("model.layers.\(i).self_attn.v_proj.weight", [hd, 128])) }
            }
        }
        return build("gemma4-dense", specs: t, configFields: [
            "sliding_window": .int(512), "sliding_window_pattern": .int(5),
            "global_partial_rotary_factor": .double(0.25),
        ])
    }

    static func gemma4MoE() -> CheckpointTopology {
        var t = [SynthSpec("model.embed_tokens.weight", [1024, 128]), SynthSpec("model.norm.weight", [128])]
        for i in 0 ..< 2 {
            t += [
                SynthSpec("model.layers.\(i).input_layernorm.weight", [128]),
                SynthSpec("model.layers.\(i).pre_feedforward_layernorm.weight", [128]),
                SynthSpec("model.layers.\(i).post_feedforward_layernorm_1.weight", [128]),
                SynthSpec("model.layers.\(i).pre_feedforward_layernorm_2.weight", [128]),
                SynthSpec("model.layers.\(i).post_feedforward_layernorm_2.weight", [128]),
                SynthSpec("model.layers.\(i).mlp.gate_proj.weight", [256, 128]),
                SynthSpec("model.layers.\(i).mlp.up_proj.weight", [256, 128]),
                SynthSpec("model.layers.\(i).mlp.down_proj.weight", [128, 256]),
                SynthSpec("model.layers.\(i).router.proj.weight", [16, 128]),
                SynthSpec("model.layers.\(i).router.scale", [128]),
                SynthSpec("model.layers.\(i).experts.per_expert_scale", [16]),
                SynthSpec("model.layers.\(i).experts.switch_glu.gate_proj.weight", [16, 64, 128]),
                SynthSpec("model.layers.\(i).experts.switch_glu.up_proj.weight", [16, 64, 128]),
                SynthSpec("model.layers.\(i).experts.switch_glu.down_proj.weight", [16, 128, 64]),
            ] + splitAttn(i, d: 128, qOut: 128, kvOut: 32, qkNormDim: 32)
        }
        return build("gemma4-moe", specs: t, configFields: ["top_k_experts": .int(4)])
    }

    static func deepseekV3MLA() -> CheckpointTopology {
        var t = [SynthSpec("model.embed_tokens.weight", [1024, 128]), SynthSpec("model.norm.weight", [128]), SynthSpec("lm_head.weight", [1024, 128])]
        for i in 0 ..< 2 {
            t += [SynthSpec("model.layers.\(i).input_layernorm.weight", [128]), SynthSpec("model.layers.\(i).post_attention_layernorm.weight", [128])]
            t += mlaBlock(i, d: 128, kvLora: 64, qLora: 48)
            t += [
                SynthSpec("model.layers.\(i).mlp.gate.weight", [4, 128]),
                SynthSpec("model.layers.\(i).mlp.gate.e_score_correction_bias", [4]),
                SynthSpec("model.layers.\(i).mlp.shared_experts.gate_proj.weight", [64, 128]),
                SynthSpec("model.layers.\(i).mlp.shared_experts.up_proj.weight", [64, 128]),
                SynthSpec("model.layers.\(i).mlp.shared_experts.down_proj.weight", [128, 64]),
            ]
            for e in 0 ..< 4 {
                t += [
                    SynthSpec("model.layers.\(i).mlp.experts.\(e).gate_proj.weight", [64, 128]),
                    SynthSpec("model.layers.\(i).mlp.experts.\(e).up_proj.weight", [64, 128]),
                    SynthSpec("model.layers.\(i).mlp.experts.\(e).down_proj.weight", [128, 64]),
                ]
            }
        }
        return build("deepseek-v3", specs: t, configFields: ["rope_scaling": .object(["type": .string("yarn"), "factor": .double(4.0)])])
    }

    static func deepseekV2Lite() -> CheckpointTopology {
        var t = [SynthSpec("model.embed_tokens.weight", [1024, 128]), SynthSpec("model.norm.weight", [128]), SynthSpec("lm_head.weight", [1024, 128])]
        t += swigluLayer(0, d: 128, inter: 256) + mlaBlock(0, d: 128, kvLora: 64, qLora: nil)
        t += [SynthSpec("model.layers.1.input_layernorm.weight", [128]), SynthSpec("model.layers.1.post_attention_layernorm.weight", [128])]
        t += mlaBlock(1, d: 128, kvLora: 64, qLora: nil) + [
            SynthSpec("model.layers.1.mlp.gate.weight", [8, 128]),
            SynthSpec("model.layers.1.mlp.switch_mlp.gate_proj.weight", [8, 64, 128]),
            SynthSpec("model.layers.1.mlp.switch_mlp.up_proj.weight", [8, 64, 128]),
            SynthSpec("model.layers.1.mlp.switch_mlp.down_proj.weight", [8, 128, 64]),
        ]
        return build("deepseek-v2", specs: t, configFields: ["rope_scaling": .object(["rope_type": .string("deepseek_yarn"), "factor": .double(2.0)])])
    }

    static func mixtralMoE() -> CheckpointTopology {
        var t = [SynthSpec("model.embed_tokens.weight", [1024, 128]), SynthSpec("model.norm.weight", [128]), SynthSpec("lm_head.weight", [1024, 128])]
        for i in 0 ..< 2 {
            t += [SynthSpec("model.layers.\(i).input_layernorm.weight", [128]), SynthSpec("model.layers.\(i).post_attention_layernorm.weight", [128])]
            t += splitAttn(i, d: 128, qOut: 128, kvOut: 64) + [SynthSpec("model.layers.\(i).block_sparse_moe.gate.weight", [4, 128])]
            for e in 0 ..< 4 {
                t += [
                    SynthSpec("model.layers.\(i).block_sparse_moe.experts.\(e).w1.weight", [64, 128]),
                    SynthSpec("model.layers.\(i).block_sparse_moe.experts.\(e).w2.weight", [128, 64]),
                    SynthSpec("model.layers.\(i).block_sparse_moe.experts.\(e).w3.weight", [64, 128]),
                ]
            }
        }
        return build("mixtral", specs: t, configFields: ["sliding_window": .int(4096), "num_experts_per_tok": .int(2)])
    }
}

extension SynthTopologyBuilder {
    static func bailingHybridKDA() -> CheckpointTopology {
        var t = [SynthSpec("model.embed_tokens.weight", [1024, 128]), SynthSpec("model.norm.weight", [128])]
        t += [
            SynthSpec("model.layers.0.input_layernorm.weight", [128]), SynthSpec("model.layers.0.post_attention_layernorm.weight", [128]),
            SynthSpec("model.layers.0.linear_attn.q_proj.weight", [128, 128]), SynthSpec("model.layers.0.linear_attn.k_proj.weight", [128, 128]),
            SynthSpec("model.layers.0.linear_attn.v_proj.weight", [128, 128]), SynthSpec("model.layers.0.linear_attn.q_conv1d.conv.weight", [128, 4, 1]),
            SynthSpec("model.layers.0.linear_attn.k_conv1d.conv.weight", [128, 4, 1]), SynthSpec("model.layers.0.linear_attn.v_conv1d.conv.weight", [128, 4, 1]),
            SynthSpec("model.layers.0.linear_attn.f_a_proj.weight", [32, 128]), SynthSpec("model.layers.0.linear_attn.f_b_proj.weight", [128, 32]),
            SynthSpec("model.layers.0.linear_attn.g_a_proj.weight", [32, 128]), SynthSpec("model.layers.0.linear_attn.g_b_proj.weight", [128, 32]),
            SynthSpec("model.layers.0.linear_attn.b_proj.weight", [4, 128]), SynthSpec("model.layers.0.linear_attn.A_log", [4]),
            SynthSpec("model.layers.0.linear_attn.dt_bias", [128]), SynthSpec("model.layers.0.linear_attn.o_norm.weight", [32]),
            SynthSpec("model.layers.0.linear_attn.o_proj.weight", [128, 128]),
            SynthSpec("model.layers.1.input_layernorm.weight", [128]), SynthSpec("model.layers.1.post_attention_layernorm.weight", [128]),
            SynthSpec("model.layers.1.self_attn.kv_a_proj_with_mqa.weight", [96, 128]),
            SynthSpec("model.layers.1.self_attn.kv_a_layernorm.weight", [64]),
            SynthSpec("model.layers.1.self_attn.kv_b_proj.weight", [4 * 96, 64]),
            SynthSpec("model.layers.1.self_attn.q_a_proj.weight", [48, 128]),
            SynthSpec("model.layers.1.self_attn.q_b_proj.weight", [4 * 96, 48]),
            SynthSpec("model.layers.1.self_attn.dense.weight", [128, 4 * 64]),
        ]
        for i in 0 ..< 2 {
            t += [
                SynthSpec("model.layers.\(i).mlp.gate.weight", [8, 128]),
                SynthSpec("model.layers.\(i).mlp.gate.expert_bias", [8]),
                SynthSpec("model.layers.\(i).mlp.switch_mlp.gate_proj.weight", [8, 64, 128]),
                SynthSpec("model.layers.\(i).mlp.switch_mlp.up_proj.weight", [8, 64, 128]),
                SynthSpec("model.layers.\(i).mlp.switch_mlp.down_proj.weight", [8, 128, 64]),
                SynthSpec("model.layers.\(i).mlp.shared_experts.gate_proj.weight", [64, 128]),
                SynthSpec("model.layers.\(i).mlp.shared_experts.up_proj.weight", [64, 128]),
                SynthSpec("model.layers.\(i).mlp.shared_experts.down_proj.weight", [128, 64]),
            ]
        }
        return build("bailing-kda-mla", specs: t)
    }

    static func gatedDeltaNet2Pure() -> CheckpointTopology {
        var t = [SynthSpec("model.embed_tokens.weight", [1024, 128]), SynthSpec("model.norm.weight", [128])]
        for i in 0 ..< 2 {
            t += swigluLayer(i, d: 128, inter: 256) + [
                SynthSpec("model.layers.\(i).linear_attn.q_proj.weight", [128, 128]),
                SynthSpec("model.layers.\(i).linear_attn.k_proj.weight", [128, 128]),
                SynthSpec("model.layers.\(i).linear_attn.v_proj.weight", [128, 128]),
                SynthSpec("model.layers.\(i).linear_attn.q_conv1d.conv.weight", [128, 4, 1]),
                SynthSpec("model.layers.\(i).linear_attn.k_conv1d.conv.weight", [128, 4, 1]),
                SynthSpec("model.layers.\(i).linear_attn.v_conv1d.conv.weight", [128, 4, 1]),
                SynthSpec("model.layers.\(i).linear_attn.b_proj.weight", [128, 128]),
                SynthSpec("model.layers.\(i).linear_attn.w_proj.weight", [128, 128]),
                SynthSpec("model.layers.\(i).linear_attn.a_proj.weight", [128, 128]),
                SynthSpec("model.layers.\(i).linear_attn.A_log", [4]),
                SynthSpec("model.layers.\(i).linear_attn.dt_bias", [4, 32]),
                SynthSpec("model.layers.\(i).linear_attn.g_proj.weight", [128, 128]),
                SynthSpec("model.layers.\(i).linear_attn.o_norm.weight", [32]),
                SynthSpec("model.layers.\(i).linear_attn.o_proj.weight", [128, 128]),
            ]
        }
        return build("gdn2-pure", specs: t)
    }

    static func mamba2Pure() -> CheckpointTopology {
        var t = [SynthSpec("backbone.embeddings.weight", [1024, 128]), SynthSpec("backbone.norm_f.weight", [128])]
        for i in 0 ..< 3 {
            t += [
                SynthSpec("backbone.layers.\(i).norm.weight", [128]),
                SynthSpec("backbone.layers.\(i).mixer.in_proj.weight", [512, 128]),
                SynthSpec("backbone.layers.\(i).mixer.conv1d.weight", [256, 4, 1]),
                SynthSpec("backbone.layers.\(i).mixer.A_log", [8]),
                SynthSpec("backbone.layers.\(i).mixer.dt_bias", [8]),
                SynthSpec("backbone.layers.\(i).mixer.D", [8]),
                SynthSpec("backbone.layers.\(i).mixer.norm.weight", [256]),
                SynthSpec("backbone.layers.\(i).mixer.out_proj.weight", [128, 256]),
            ]
        }
        return build("mamba2", specs: t)
    }

    static func mamba3MIMO() -> CheckpointTopology {
        var t = [SynthSpec("model.embed_tokens.weight", [1024, 128]), SynthSpec("model.norm.weight", [128])]
        for i in 0 ..< 2 {
            t += [
                SynthSpec("model.layers.\(i).norm.weight", [128]),
                SynthSpec("model.layers.\(i).mixer.in_proj.weight", [512, 128]),
                SynthSpec("model.layers.\(i).mixer.out_proj.weight", [128, 256]),
                SynthSpec("model.layers.\(i).mixer.dt_bias", [8]),
                SynthSpec("model.layers.\(i).mixer.D", [8]),
                SynthSpec("model.layers.\(i).mixer.B_norm.weight", [64]),
                SynthSpec("model.layers.\(i).mixer.C_norm.weight", [64]),
                SynthSpec("model.layers.\(i).mixer.B_bias", [8, 2, 64]),
                SynthSpec("model.layers.\(i).mixer.C_bias", [8, 2, 64]),
                SynthSpec("model.layers.\(i).mixer.mimo_x", [8, 2, 32]),
                SynthSpec("model.layers.\(i).mixer.mimo_z", [8, 2, 32]),
                SynthSpec("model.layers.\(i).mixer.mimo_o", [8, 2, 32]),
            ]
        }
        return build("mamba3-mimo", specs: t)
    }

    static func jambaHybridSSM() -> CheckpointTopology {
        var t = [SynthSpec("model.embed_tokens.weight", [1024, 128]), SynthSpec("model.final_layernorm.weight", [128])]
        t += [
            SynthSpec("model.layers.0.input_layernorm.weight", [128]), SynthSpec("model.layers.0.pre_ff_layernorm.weight", [128]),
            SynthSpec("model.layers.0.self_attn.q_proj.weight", [128, 128]), SynthSpec("model.layers.0.self_attn.k_proj.weight", [64, 128]),
            SynthSpec("model.layers.0.self_attn.v_proj.weight", [64, 128]), SynthSpec("model.layers.0.self_attn.o_proj.weight", [128, 128]),
            SynthSpec("model.layers.0.feed_forward.gate_proj.weight", [256, 128]), SynthSpec("model.layers.0.feed_forward.up_proj.weight", [256, 128]),
            SynthSpec("model.layers.0.feed_forward.down_proj.weight", [128, 256]),
            SynthSpec("model.layers.1.input_layernorm.weight", [128]), SynthSpec("model.layers.1.pre_ff_layernorm.weight", [128]),
            SynthSpec("model.layers.1.mamba.in_proj.weight", [512, 128]), SynthSpec("model.layers.1.mamba.conv1d.weight", [256, 4, 1]),
            SynthSpec("model.layers.1.mamba.x_proj.weight", [40, 256]), SynthSpec("model.layers.1.mamba.dt_proj.weight", [256, 8]),
            SynthSpec("model.layers.1.mamba.A_log", [8]), SynthSpec("model.layers.1.mamba.D", [8]),
            SynthSpec("model.layers.1.mamba.out_proj.weight", [128, 256]),
            SynthSpec("model.layers.1.mamba.dt_layernorm.weight", [8]), SynthSpec("model.layers.1.mamba.b_layernorm.weight", [16]),
            SynthSpec("model.layers.1.mamba.c_layernorm.weight", [16]),
            SynthSpec("model.layers.1.feed_forward.router.weight", [4, 128]),
            SynthSpec("model.layers.1.feed_forward.switch_mlp.gate_proj.weight", [4, 64, 128]),
            SynthSpec("model.layers.1.feed_forward.switch_mlp.up_proj.weight", [4, 64, 128]),
            SynthSpec("model.layers.1.feed_forward.switch_mlp.down_proj.weight", [4, 128, 64]),
        ]
        return build("jamba-hybrid", specs: t)
    }

    static func falconH1Parallel() -> CheckpointTopology {
        var t = [SynthSpec("model.embed_tokens.weight", [1024, 128]), SynthSpec("model.final_layernorm.weight", [128])]
        for i in 0 ..< 2 {
            t += [
                SynthSpec("model.layers.\(i).input_layernorm.weight", [128]), SynthSpec("model.layers.\(i).pre_ff_layernorm.weight", [128]),
                SynthSpec("model.layers.\(i).mamba.in_proj.weight", [512, 128]), SynthSpec("model.layers.\(i).mamba.A_log", [8]),
                SynthSpec("model.layers.\(i).mamba.dt_bias", [8]), SynthSpec("model.layers.\(i).mamba.D", [8]),
                SynthSpec("model.layers.\(i).mamba.out_proj.weight", [128, 256]),
                SynthSpec("model.layers.\(i).feed_forward.gate_proj.weight", [256, 128]),
                SynthSpec("model.layers.\(i).feed_forward.up_proj.weight", [256, 128]),
                SynthSpec("model.layers.\(i).feed_forward.down_proj.weight", [128, 256]),
            ] + splitAttn(i, d: 128, qOut: 128, kvOut: 64)
        }
        return build("falcon-h1", specs: t)
    }
}

extension SynthTopologyBuilder {
    static func qwen3VL() -> CheckpointTopology {
        var t = [
            SynthSpec("model.language_model.embed_tokens.weight", [1024, 128]),
            SynthSpec("model.language_model.norm.weight", [128]),
            SynthSpec("model.visual.patch_embed.proj.weight", [64, 3, 2, 14, 14]),
            SynthSpec("model.visual.pos_embed.weight", [64, 64]),
            SynthSpec("model.visual.blocks.0.norm1.weight", [64]),
            SynthSpec("model.visual.blocks.0.attn.qkv.weight", [192, 64]),
            SynthSpec("model.visual.blocks.0.attn.proj.weight", [64, 64]),
            SynthSpec("model.visual.blocks.0.mlp.linear_fc1.weight", [256, 64]),
            SynthSpec("model.visual.blocks.0.mlp.linear_fc2.weight", [64, 256]),
            SynthSpec("model.visual.merger.norm.weight", [64]),
            SynthSpec("model.visual.merger.linear_fc1.weight", [256, 256]),
            SynthSpec("model.visual.merger.linear_fc2.weight", [128, 256]),
            SynthSpec("model.visual.deepstack_merger_list.0.linear_fc1.weight", [256, 256]),
        ]
        for i in 0 ..< 2 { t += swigluLayer(i, d: 128, inter: 256, prefix: "language_model.model.layers") + splitAttn(i, d: 128, qOut: 128, kvOut: 64, qkNormDim: 32) }
        return build("qwen3-vl", specs: t, configFields: [
            "rope_scaling": .object(["mrope_section": .array([.int(11), .int(11), .int(10)])]),
        ])
    }

    static func qwen35VLQuantized() -> CheckpointTopology {
        let t = [
            SynthSpec("language_model.model.embed_tokens.weight", [1024, 128]),
            SynthSpec("language_model.model.norm.weight", [128]),
            SynthSpec("vision_tower.blocks.0.norm1.weight", [64]),
            SynthSpec("vision_tower.blocks.0.attn.qkv.weight", [192, 64]),
            SynthSpec("vision_tower.merger.linear_fc1.weight", [128, 64]),
            SynthSpec("language_model.model.layers.0.input_layernorm.weight", [128]),
            SynthSpec("language_model.model.layers.0.linear_attn.in_proj_qkv.weight", [384, 16], "U32"),
            SynthSpec("language_model.model.layers.0.linear_attn.in_proj_qkv.scales", [384, 2]),
            SynthSpec("language_model.model.layers.0.linear_attn.in_proj_qkv.biases", [384, 2]),
            SynthSpec("language_model.model.layers.0.linear_attn.in_proj_b.weight", [4, 128]),
            SynthSpec("language_model.model.layers.0.linear_attn.in_proj_a.weight", [4, 128]),
            SynthSpec("language_model.model.layers.0.linear_attn.conv1d.weight", [384, 4, 1]),
            SynthSpec("language_model.model.layers.0.linear_attn.A_log", [4]),
            SynthSpec("language_model.model.layers.0.linear_attn.out_proj.weight", [128, 16], "U32"),
            SynthSpec("language_model.model.layers.0.linear_attn.out_proj.scales", [128, 2]),
            SynthSpec("language_model.model.layers.0.linear_attn.out_proj.biases", [128, 2]),
            SynthSpec("language_model.model.layers.1.input_layernorm.weight", [128]),
            SynthSpec("language_model.model.layers.1.self_attn.q_proj.weight", [256, 16], "U32"),
            SynthSpec("language_model.model.layers.1.self_attn.q_proj.scales", [256, 2]),
            SynthSpec("language_model.model.layers.1.self_attn.q_proj.biases", [256, 2]),
            SynthSpec("language_model.model.layers.1.self_attn.k_proj.weight", [64, 16], "U32"),
            SynthSpec("language_model.model.layers.1.self_attn.k_proj.scales", [64, 2]),
            SynthSpec("language_model.model.layers.1.self_attn.k_proj.biases", [64, 2]),
            SynthSpec("language_model.model.layers.1.self_attn.v_proj.weight", [64, 16], "U32"),
            SynthSpec("language_model.model.layers.1.self_attn.v_proj.scales", [64, 2]),
            SynthSpec("language_model.model.layers.1.self_attn.v_proj.biases", [64, 2]),
            SynthSpec("language_model.model.layers.1.self_attn.o_proj.weight", [128, 16], "U32"),
            SynthSpec("language_model.model.layers.1.self_attn.o_proj.scales", [128, 2]),
            SynthSpec("language_model.model.layers.1.self_attn.o_proj.biases", [128, 2]),
            SynthSpec("language_model.model.layers.1.self_attn.q_norm.weight", [32]),
            SynthSpec("language_model.model.layers.1.self_attn.k_norm.weight", [32]),
        ]
        return build("qwen35-vl-q4", specs: t, configFields: ["quantization": .object(["bits": .int(4), "group_size": .int(64)])])
    }

    static func videoDiTAdaLN() -> CheckpointTopology {
        var t = [
            SynthSpec("patch_in.weight", [128, 32]), SynthSpec("cond_in.weight", [128, 128]),
            SynthSpec("proj_out.weight", [16, 128]), SynthSpec("audio_head.weight", [32, 128]),
        ]
        for i in 0 ..< 2 {
            t += [
                SynthSpec("blocks.\(i).norm1.weight", [128]), SynthSpec("blocks.\(i).qkv.weight", [384, 128]),
                SynthSpec("blocks.\(i).out_proj.weight", [128, 128]), SynthSpec("blocks.\(i).ada_ln.weight", [256, 128]),
                SynthSpec("blocks.\(i).mlp_in.weight", [256, 128]), SynthSpec("blocks.\(i).mlp_out.weight", [128, 256]),
            ]
        }
        return build("video-dit-adaln", specs: t, configFields: ["latent_channels": .int(16)])
    }

    static func videoDiTCrossAV() -> CheckpointTopology {
        let t = [
            SynthSpec("embed_tokens.weight", [512, 128]), SynthSpec("video_in.weight", [128, 16]),
            SynthSpec("audio_in.weight", [128, 8]), SynthSpec("time_proj.weight", [128, 128]),
            SynthSpec("final_norm.weight", [128]), SynthSpec("video_out.weight", [16, 128]),
            SynthSpec("audio_out.weight", [8, 128]), SynthSpec("lm_head.weight", [512, 128]),
            SynthSpec("blocks.0.self_norm.weight", [128]), SynthSpec("blocks.0.self_qkv.weight", [384, 128]),
            SynthSpec("blocks.0.self_out.weight", [128, 128]), SynthSpec("blocks.0.cross_norm.weight", [128]),
            SynthSpec("blocks.0.cross_q.weight", [128, 128]), SynthSpec("blocks.0.cross_kv.weight", [256, 128]),
            SynthSpec("blocks.0.cross_out.weight", [128, 128]), SynthSpec("blocks.0.ffn_norm.weight", [128]),
            SynthSpec("blocks.0.ffn_in.weight", [256, 128]), SynthSpec("blocks.0.ffn_out.weight", [128, 256]),
        ]
        return build("video-dit-cross-av", specs: t)
    }

    static func moshiDuplexSpeech() -> CheckpointTopology {
        var t = [
            SynthSpec("text_emb.weight", [2048, 128]), SynthSpec("out_norm.weight", [128]),
            SynthSpec("text_linear.weight", [2048, 128]), SynthSpec("depformer.depformer_in.0.weight", [64, 128]),
            SynthSpec("depformer.depformer_text_emb.weight", [2048, 64]), SynthSpec("depformer.linears.0.weight", [1024, 64]),
            SynthSpec("mimi.encoder.layers.0.conv.weight", [64, 1, 7]), SynthSpec("mimi.quantizer.codebook.embed", [1024, 64]),
        ]
        for q in 0 ..< 8 { t.append(SynthSpec("emb.\(q).weight", [1024, 128])) }
        for i in 0 ..< 2 {
            t += [
                SynthSpec("transformer.\(i).input_layernorm.weight", [128]),
                SynthSpec("transformer.\(i).self_attn.in_proj_weight", [384, 128]),
                SynthSpec("transformer.\(i).self_attn.out_proj.weight", [128, 128]),
                SynthSpec("transformer.\(i).post_attention_layernorm.weight", [128]),
                SynthSpec("transformer.\(i).mlp.gate_proj.weight", [256, 128]),
                SynthSpec("transformer.\(i).mlp.up_proj.weight", [256, 128]),
                SynthSpec("transformer.\(i).mlp.down_proj.weight", [128, 256]),
            ]
        }
        return build("moshi-duplex", specs: t)
    }

    static func eagle3DraftHead() -> CheckpointTopology {
        var t = [
            SynthSpec("model.embed_tokens.weight", [1024, 128]), SynthSpec("model.norm.weight", [128]),
            SynthSpec("lm_head.weight", [1024, 128]), SynthSpec("fc_fuse.weight", [128, 384]),
            SynthSpec("draft.norm.weight", [128]), SynthSpec("draft.gate_proj.weight", [256, 128]),
            SynthSpec("draft.up_proj.weight", [256, 128]), SynthSpec("draft.down_proj.weight", [128, 256]),
            SynthSpec("draft.lm_head.weight", [1024, 128]),
        ]
        for i in 0 ..< 2 { t += swigluLayer(i, d: 128, inter: 256) + splitAttn(i, d: 128, qOut: 128, kvOut: 64) }
        return build("eagle3-draft", specs: t)
    }

    static func whisperAudioModel() -> CheckpointTopology {
        let t = [
            SynthSpec("encoder.conv1.weight", [128, 80, 3]), SynthSpec("encoder.conv2.weight", [128, 128, 3]),
            SynthSpec("encoder.layers.0.self_attn.q_proj.weight", [128, 128]),
            SynthSpec("encoder.layers.0.fc1.weight", [512, 128]), SynthSpec("encoder.layers.0.fc2.weight", [128, 512]),
            SynthSpec("encoder.ln_post.weight", [128]),
            SynthSpec("decoder.token_embedding.weight", [2048, 128]),
            SynthSpec("decoder.layers.0.self_attn.q_proj.weight", [128, 128]),
            SynthSpec("decoder.layers.0.encoder_attn.k_proj.weight", [128, 128]),
            SynthSpec("decoder.layers.0.fc1.weight", [512, 128]),
        ]
        return build("whisper-audio", specs: t)
    }
}

@Suite("ArchitectureIntrospector 25-checkpoint registry-free topology suite (#1218)")
struct ArchitectureIntrospector25CheckpointTests {
    @Test("Achieves 100% registry-free topology match across all 25 synthetic checkpoints")
    func all25CheckpointsMatchWithoutStaticRegistration() throws {
        let introspector = ArchitectureIntrospector()
        let cases: [(String, CheckpointTopology)] = [
            ("llama3", SynthTopologyBuilder.llama3GQA()),
            ("llama2", SynthTopologyBuilder.llama2MHA()),
            ("gpt_alibi", SynthTopologyBuilder.gptLayerNormAlibi()),
            ("qwen3", SynthTopologyBuilder.qwen3Dense()),
            ("qwen3_moe", SynthTopologyBuilder.qwen3MoE()),
            ("qwen35", SynthTopologyBuilder.qwen35Hybrid()),
            ("qwen35_moe", SynthTopologyBuilder.qwen35MoEHybrid()),
            ("qwen4", SynthTopologyBuilder.qwen4HyperPLE()),
            ("gemma4_dense", SynthTopologyBuilder.gemma4Dense()),
            ("gemma4_moe", SynthTopologyBuilder.gemma4MoE()),
            ("deepseek_v3", SynthTopologyBuilder.deepseekV3MLA()),
            ("deepseek_v2", SynthTopologyBuilder.deepseekV2Lite()),
            ("mixtral", SynthTopologyBuilder.mixtralMoE()),
            ("bailing_kda", SynthTopologyBuilder.bailingHybridKDA()),
            ("gdn2", SynthTopologyBuilder.gatedDeltaNet2Pure()),
            ("mamba2", SynthTopologyBuilder.mamba2Pure()),
            ("mamba3", SynthTopologyBuilder.mamba3MIMO()),
            ("jamba", SynthTopologyBuilder.jambaHybridSSM()),
            ("falcon_h1", SynthTopologyBuilder.falconH1Parallel()),
            ("qwen3_vl", SynthTopologyBuilder.qwen3VL()),
            ("qwen35_vl_q4", SynthTopologyBuilder.qwen35VLQuantized()),
            ("video_dit_adaln", SynthTopologyBuilder.videoDiTAdaLN()),
            ("video_dit_cross_av", SynthTopologyBuilder.videoDiTCrossAV()),
            ("moshi_duplex", SynthTopologyBuilder.moshiDuplexSpeech()),
            ("eagle3", SynthTopologyBuilder.eagle3DraftHead()),
        ]
        #expect(cases.count == 25)
        for (label, topology) in cases {
            let spec = try introspector.validateFailClosed(topology)
            #expect(spec.unmappedTensors.isEmpty, "Unexpected unmapped in \(label): \(spec.unmappedTensors)")
            #expect(spec.confidence == 1.0, "Confidence < 1 in \(label)")
            #expect(spec.diagnostic == nil)
            #expect(spec.resolvedExecutionPath == .composedNative)
            #expect(spec.isComplete)
        }
    }

    @Test("Detects dense GQA, MHA, LayerNorm, ALiBi, QK-Norm, and MoE layouts accurately")
    func verifiesDenseAndMoEPrimitives() throws {
        let introspector = ArchitectureIntrospector()
        let llama3 = try introspector.validateFailClosed(SynthTopologyBuilder.llama3GQA())
        #expect(llama3.attention?.variant == .gqa && llama3.attention?.dModel == 128 && llama3.attention?.nKV == 2)
        #expect(llama3.norms.primaryNorm == .rmsNorm && llama3.mlp?.variant == .swiglu)

        let gpt = try introspector.validateFailClosed(SynthTopologyBuilder.gptLayerNormAlibi())
        #expect(gpt.norms.primaryNorm == .layerNorm && gpt.mlp?.variant == .standard)
        #expect(gpt.attention?.positionalEncoding.kind == .alibi)

        let qwen3 = try introspector.validateFailClosed(SynthTopologyBuilder.qwen3Dense())
        #expect(qwen3.attention?.qkNorm.hasQNorm == true && qwen3.attention?.qkNorm.hasKNorm == true && qwen3.norms.hasQKNorm)

        let mixtral = try introspector.validateFailClosed(SynthTopologyBuilder.mixtralMoE())
        #expect(mixtral.moe?.expertLayout == .indexedExperts && mixtral.moe?.numExperts == 4)
        #expect(mixtral.attention?.slidingWindow?.windowSize == 4096)
    }

    @Test("Detects MLA, hybrid GatedDelta/KDA/Mamba2/Mamba3/SSM, Gemma4 interleaved, and FalconH1 parallel")
    func verifiesHybridAndRecurrencePrimitives() throws {
        let introspector = ArchitectureIntrospector()
        let ds3 = try introspector.validateFailClosed(SynthTopologyBuilder.deepseekV3MLA())
        #expect(ds3.attention?.variant == .mla && ds3.attention?.mlaDims?.kvLoraRank == 64 && ds3.attention?.mlaDims?.qLoraRank == 48)
        #expect(ds3.moe?.routingKind == .sparsePlusShared && ds3.moe?.hasRouterCorrectionBias == true)
        #expect(ds3.attention?.positionalEncoding.kind == .yarn)

        let q35 = try introspector.validateFailClosed(SynthTopologyBuilder.qwen35Hybrid())
        #expect(q35.recurrence?.kind == .gatedDeltaNet && q35.recurrence?.layerIndices == [0, 1, 2])
        #expect(q35.attention?.layerIndices == [3] && q35.attention?.hasOutputGate == true)

        let g4 = try introspector.validateFailClosed(SynthTopologyBuilder.gemma4Dense())
        #expect(g4.attention?.headDim == 32 && g4.attention?.globalHeadDim == 64)
        #expect(g4.attention?.slidingWindow?.isInterleaved == true && g4.layerSchedule[5].isKVShared)
        #expect(g4.mlp?.hasDoubleWideLayers == true && g4.mlp?.variant == .geglu)

        let bailing = try introspector.validateFailClosed(SynthTopologyBuilder.bailingHybridKDA())
        #expect(bailing.recurrence?.kind == .kda && bailing.attention?.variant == .mla)

        let m2 = try introspector.validateFailClosed(SynthTopologyBuilder.mamba2Pure())
        #expect(m2.recurrence?.kind == .mamba2 && m2.recurrence?.signals.hasALog == true && m2.recurrence?.signals.hasSkipD == true)

        let m3 = try introspector.validateFailClosed(SynthTopologyBuilder.mamba3MIMO())
        #expect(m3.recurrence?.kind == .mamba3 && m3.recurrence?.signals.hasMIMO == true)

        let jamba = try introspector.validateFailClosed(SynthTopologyBuilder.jambaHybridSSM())
        #expect(jamba.recurrence?.kind == .ssm && jamba.recurrence?.signals.hasDtProj == true)

        let falcon = try introspector.validateFailClosed(SynthTopologyBuilder.falconH1Parallel())
        #expect(falcon.layerSchedule.allSatisfy { $0.mixerKind == .hybridParallel })
    }

    @Test("Detects Qwen-VL, quantized Qwen3.5-VL, VideoDiT AdaLN, Moshi duplex speech, Whisper, and EAGLE3")
    func verifiesMultimodalAndAuxiliaryTowers() throws {
        let introspector = ArchitectureIntrospector()
        let q3vl = try introspector.validateFailClosed(SynthTopologyBuilder.qwen3VL())
        #expect(q3vl.multimodalTowers.first?.modality == .vision && q3vl.multimodalTowers.first?.hasProjector == true)
        #expect(q3vl.attention?.positionalEncoding.kind == .mrope)

        let q35vl = try introspector.validateFailClosed(SynthTopologyBuilder.qwen35VLQuantized())
        #expect(q35vl.quantization.primaryScheme == .affine && q35vl.attention?.hasOutputGate == true)

        let dit = try introspector.validateFailClosed(SynthTopologyBuilder.videoDiTAdaLN())
        #expect(dit.multimodalTowers.first?.modality == .videoDiT && dit.multimodalTowers.first?.videoDiT?.hasAdaLN == true)

        let moshi = try introspector.validateFailClosed(SynthTopologyBuilder.moshiDuplexSpeech())
        let duplex = try #require(moshi.multimodalTowers.first { $0.modality == .duplexSpeech })
        #expect(duplex.duplexSpeech?.numAudioCodebooks == 8 && duplex.duplexSpeech?.hasDepthTransformer == true && duplex.duplexSpeech?.hasAudioCodec == true)

        let eagle = try introspector.validateFailClosed(SynthTopologyBuilder.eagle3DraftHead())
        let draft = try #require(eagle.multimodalTowers.first { $0.modality == .speculativeDraftHead })
        #expect(draft.speculativeDraft?.kind == .eagle3 && draft.speculativeDraft?.tapLayerCount == 3)

        let whisper = try introspector.validateFailClosed(SynthTopologyBuilder.whisperAudioModel())
        #expect(whisper.multimodalTowers.first?.modality == .audio)
    }
}

@Suite("ArchitectureIntrospector fail-closed BSL-401, non-parameter buffers, and override bypass (#1218)")
struct ArchitectureIntrospectorFailClosedTests {
    @Test("Fails closed with BSL-401 diagnostic when unmapped tensors exist and no override is set")
    func failsClosedWithBSL401OnUnmappedTensors() throws {
        var specs = [
            SynthSpec("model.embed_tokens.weight", [512, 64]),
            SynthSpec("model.norm.weight", [64]),
            SynthSpec("model.layers.0.input_layernorm.weight", [64]),
            SynthSpec("model.layers.0.self_attn.q_proj.weight", [64, 64]),
            SynthSpec("model.layers.0.self_attn.k_proj.weight", [64, 64]),
            SynthSpec("model.layers.0.self_attn.v_proj.weight", [64, 64]),
            SynthSpec("model.layers.0.self_attn.o_proj.weight", [64, 64]),
            SynthSpec("model.layers.0.exotic_hyper_kernel.weight", [64, 64]),
            SynthSpec("exotic_top_level_op.weight", [64, 64]),
        ]
        specs.append(SynthSpec("model.vision_tower.exotic_vision_op.weight", [64, 64]))
        let topology = SynthTopologyBuilder.build("unmapped-test", specs: specs)
        let introspector = ArchitectureIntrospector()
        let spec = introspector.inspect(topology)

        #expect(spec.unmappedTensors == [
            "exotic_top_level_op.weight",
            "model.layers.0.exotic_hyper_kernel.weight",
            "model.vision_tower.exotic_vision_op.weight",
        ])
        #expect(spec.confidence < 1.0)
        #expect(spec.resolvedExecutionPath == .exoticIRFallbackRequired)
        #expect(spec.requiresExoticIR)
        let diag = try #require(spec.diagnostic)
        #expect(diag.code == "BSL-401" && diag.severity == .error)
        #expect(diag.formattedMessage.contains("BSL-401"))

        let thrown = #expect(throws: BasaltError.self) {
            _ = try introspector.validateFailClosed(topology)
        }
        let message = thrown?.localizedDescription ?? ""
        #expect(message.contains("BSL-401"))
        #expect(message.contains("exotic_hyper_kernel"))
    }

    @Test("Allows explicit registryOverride to bypass fail-closed rejection while preserving unmapped audit")
    func explicitOverrideBypassesFailClosed() throws {
        let topology = SynthTopologyBuilder.build("override-test", specs: [
            SynthSpec("model.embed_tokens.weight", [512, 64]),
            SynthSpec("model.layers.0.input_layernorm.weight", [64]),
            SynthSpec("model.layers.0.self_attn.q_proj.weight", [64, 64]),
            SynthSpec("model.layers.0.self_attn.k_proj.weight", [64, 64]),
            SynthSpec("model.layers.0.self_attn.v_proj.weight", [64, 64]),
            SynthSpec("model.layers.0.self_attn.o_proj.weight", [64, 64]),
            SynthSpec("model.layers.0.custom_op.weight", [64, 64]),
        ])
        let introspector = ArchitectureIntrospector()
        let bypassed = try introspector.validateFailClosed(topology, registryOverride: "custom_registered_model")
        #expect(bypassed.registryOverride == "custom_registered_model")
        #expect(bypassed.resolvedExecutionPath == .registryOverride)
        #expect(bypassed.unmappedTensors == ["model.layers.0.custom_op.weight"])
        #expect(bypassed.diagnostic?.severity == .warning)
    }

    @Test("Excludes known non-parameter buffers from unmappedTensors and detects SpecTr/MTP draft head")
    func excludesNonParameterBuffersAndDetectsSpecTrMTP() throws {
        let topology = SynthTopologyBuilder.build("buffers-mtp", specs: [
            SynthSpec("model.embed_tokens.weight", [512, 64]),
            SynthSpec("model.norm.weight", [64]),
            SynthSpec("model.layers.0.input_layernorm.weight", [64]),
            SynthSpec("model.layers.0.self_attn.q_proj.weight", [64, 64]),
            SynthSpec("model.layers.0.self_attn.k_proj.weight", [64, 64]),
            SynthSpec("model.layers.0.self_attn.v_proj.weight", [64, 64]),
            SynthSpec("model.layers.0.self_attn.o_proj.weight", [64, 64]),
            SynthSpec("model.layers.0.self_attn.rotary_emb.inv_freq", [32], "F32"),
            SynthSpec("model.layers.0.self_attn.cos_cached", [128, 64], "F32"),
            SynthSpec("model.layers.0.self_attn.sin_cached", [128, 64], "F32"),
            SynthSpec("causal_mask", [1, 1, 128, 128], "F32"),
            SynthSpec("model.layers.0.bn.running_mean", [64], "F32"),
            SynthSpec("model.layers.0.bn.running_var", [64], "F32"),
            SynthSpec("mtp.pre_fc_norm_embedding.weight", [64]),
            SynthSpec("mtp.pre_fc_norm_hidden.weight", [64]),
            SynthSpec("mtp.fc.weight", [64, 128]),
            SynthSpec("mtp.layers.0.self_attn.q_proj.weight", [64, 64]),
            SynthSpec("mtp.norm.weight", [64]),
            SynthSpec("spec_head.weight", [512, 64]),
        ])
        let spec = try ArchitectureIntrospector().validateFailClosed(topology)
        #expect(spec.unmappedTensors.isEmpty && spec.confidence == 1.0)
        let draft = try #require(spec.multimodalTowers.first { $0.modality == .speculativeDraftHead })
        #expect(draft.speculativeDraft?.kind == .specTr && draft.speculativeDraft?.tapLayerCount == 2)
    }

    @Test("Round-trips InferredModelSpec via Codable and inspects real scanned safetensors directory")
    func codableRoundTripAndScannerIntegration() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "introspect-e2e-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let entries: [(String, String, [Int], Int)] = [
            ("model.embed_tokens.weight", "BF16", [64, 32], 4096),
            ("model.layers.0.input_layernorm.weight", "BF16", [32], 64),
            ("model.layers.0.self_attn.q_proj.weight", "BF16", [32, 32], 2048),
            ("model.layers.0.self_attn.k_proj.weight", "BF16", [16, 32], 1024),
            ("model.layers.0.self_attn.v_proj.weight", "BF16", [16, 32], 1024),
            ("model.layers.0.self_attn.o_proj.weight", "BF16", [32, 32], 2048),
            ("model.layers.0.mlp.gate_proj.weight", "BF16", [64, 32], 4096),
            ("model.layers.0.mlp.up_proj.weight", "BF16", [64, 32], 4096),
            ("model.layers.0.mlp.down_proj.weight", "BF16", [32, 64], 4096),
            ("model.norm.weight", "BF16", [32], 64),
        ]
        var root: [String: Any] = [:]
        var cursor = 0
        for (name, dtype, shape, len) in entries {
            root[name] = ["dtype": dtype, "shape": shape, "data_offsets": [cursor, cursor + len]]
            cursor += len
        }
        let header = try JSONSerialization.data(withJSONObject: root, options: [.sortedKeys])
        var payload = Data()
        var headerLenLE = UInt64(header.count).littleEndian
        withUnsafeBytes(of: &headerLenLE) { payload.append(contentsOf: $0) }
        payload.append(header)
        payload.append(Data(repeating: 0, count: cursor))
        try payload.write(to: dir.appending(component: "model.safetensors"))

        let topology = try TensorTopologyScanner().scan(directory: dir)
        let spec = try ArchitectureIntrospector().validateFailClosed(topology)
        #expect(spec.isComplete && spec.attention?.variant == .gqa && spec.dimensions.dModel == 32)
        let encoded = try JSONEncoder().encode(spec)
        let decoded = try JSONDecoder().decode(InferredModelSpec.self, from: encoded)
        #expect(decoded == spec)
    }
}

@Suite("ArchitectureIntrospector Top-25 regressions (#1252)")
struct ArchitectureIntrospectorTop25Tests {
    private static let flungConfig: [String: TopologyConfigValue] = [
        "model_type": .string("flung"),
        "vocab_size": .int(151936),
        "d_model": .int(3584),
        "depth": .int(34),
        "n_heads": .int(56),
        "mlp_type": .string("swiglu"),
    ]

    @Test("Introspects upstream black-forest-labs/flung-8b BF16 topology with zero unmapped tensors")
    func introspectsUpstreamFLUNGBF16() throws {
        let bf16Specs: [SynthSpec] = [
            SynthSpec("embed_table.weight", [151936, 3584]),
            SynthSpec("self_cond_proj.weight", [3584, 7168]),
            SynthSpec("self_cond_proj.bias", [3584]),
            SynthSpec("time_embed.mlp.in_layer.weight", [3584, 256]),
            SynthSpec("time_embed.mlp.in_layer.bias", [3584]),
            SynthSpec("time_embed.mlp.out_layer.weight", [3584, 3584]),
            SynthSpec("time_embed.mlp.out_layer.bias", [3584]),
            SynthSpec("ref_time_embed.mlp.in_layer.weight", [3584, 256]),
            SynthSpec("ref_time_embed.mlp.in_layer.bias", [3584]),
            SynthSpec("ref_time_embed.mlp.out_layer.weight", [3584, 3584]),
            SynthSpec("ref_time_embed.mlp.out_layer.bias", [3584]),
            SynthSpec("output_head.proj.weight", [151936, 3584]),
            SynthSpec("output_head.proj.bias", [151936]),
            SynthSpec("flow_velocity_head.weight", [3584, 3584]),
            SynthSpec("flow_velocity_head.bias", [3584]),
            SynthSpec("blocks.0.attn.qkv.weight", [10752, 3584]),
            SynthSpec("blocks.0.attn.proj.weight", [3584, 3584]),
            SynthSpec("blocks.0.attn.norm.query_norm.scale", [64]),
            SynthSpec("blocks.0.attn.norm.key_norm.scale", [64]),
            SynthSpec("blocks.0.mlp.0.weight", [19200, 3584]),
            SynthSpec("blocks.0.mlp.2.weight", [3584, 9600]),
            SynthSpec("blocks.0.mod1.lin.weight", [10752, 3584]),
            SynthSpec("blocks.0.mod2.lin.weight", [10752, 3584]),
        ]
        let bf16Spec = try ArchitectureIntrospector().validateFailClosed(
            SynthTopologyBuilder.build("flung-bf16", specs: bf16Specs, configFields: Self.flungConfig)
        )
        #expect(bf16Spec.unmappedTensors.isEmpty && bf16Spec.confidence == 1.0)
        #expect(bf16Spec.dimensions.dModel == 3584 && bf16Spec.dimensions.numLayers == 34)
        #expect(bf16Spec.dimensions.vocabSize == 151936 && bf16Spec.dimensions.intermediateSize == 9600)
        #expect(bf16Spec.attention?.variant == .mha && bf16Spec.attention?.projectionLayout == .fusedQKV)
        #expect(bf16Spec.attention?.nHeads == 56 && bf16Spec.attention?.headDim == 64)
        #expect(bf16Spec.attention?.qkNorm.hasQNorm == true && bf16Spec.attention?.qkNorm.hasKNorm == true)
        #expect(bf16Spec.mlp?.variant == .swiglu)
        #expect(bf16Spec.norms.primaryNorm == .adaLN)
        #expect(bf16Spec.multimodalTowers.isEmpty)
    }

    @Test("Introspects goodmai/flung-8b-PV-MACaQ-4bit-Affine-MLX topology with zero unmapped tensors")
    func introspectsUpstreamFLUNGMACaQ() throws {
        let macaqSpecs: [SynthSpec] = [
            SynthSpec("embed_table.weight", [151936, 672], "U32"),
            SynthSpec("embed_table.scales", [151936, 56], "BF16"),
            SynthSpec("embed_table.biases", [151936, 56], "BF16"),
            SynthSpec("output_head.proj.weight", [151936, 672], "U32"),
            SynthSpec("output_head.proj.scales", [151936, 56], "BF16"),
            SynthSpec("output_head.proj.biases", [151936, 56], "BF16"),
            SynthSpec("output_head.proj.bias", [151936], "BF16"),
            SynthSpec("blocks.0.attn.qkv.weight", [10752, 448], "U32"),
            SynthSpec("blocks.0.attn.qkv.scales", [10752, 56], "BF16"),
            SynthSpec("blocks.0.attn.qkv.biases", [10752, 56], "BF16"),
            SynthSpec("blocks.0.attn.qkv.pre_scale", [3584], "BF16"),
            SynthSpec("blocks.0.attn.proj.weight", [3584, 448], "U32"),
            SynthSpec("blocks.0.attn.proj.scales", [3584, 56], "BF16"),
            SynthSpec("blocks.0.attn.proj.biases", [3584, 56], "BF16"),
            SynthSpec("blocks.0.attn.proj.pre_scale", [3584], "BF16"),
            SynthSpec("blocks.0.attn.norm.query_norm.scale", [64], "BF16"),
            SynthSpec("blocks.0.attn.norm.key_norm.scale", [64], "BF16"),
            SynthSpec("blocks.0.mlp.0.weight", [19200, 448], "U32"),
            SynthSpec("blocks.0.mlp.0.scales", [19200, 56], "BF16"),
            SynthSpec("blocks.0.mlp.0.biases", [19200, 56], "BF16"),
            SynthSpec("blocks.0.mlp.0.pre_scale", [3584], "BF16"),
            SynthSpec("blocks.0.mlp.2.weight", [3584, 1200], "U32"),
            SynthSpec("blocks.0.mlp.2.scales", [3584, 150], "BF16"),
            SynthSpec("blocks.0.mlp.2.biases", [3584, 150], "BF16"),
            SynthSpec("blocks.0.mlp.2.pre_scale", [9600], "BF16"),
            SynthSpec("blocks.0.mod1.lin.weight", [10752, 3584], "BF16"),
            SynthSpec("blocks.0.mod2.lin.weight", [10752, 3584], "BF16"),
        ]
        var macaqCfg = Self.flungConfig
        macaqCfg["macaq_quantization"] = .object(["bits": .int(4), "group_size": .int(64), "version": .int(1)])
        let macaqSpec = try ArchitectureIntrospector().validateFailClosed(
            SynthTopologyBuilder.build("flung-macaq", specs: macaqSpecs, configFields: macaqCfg)
        )
        #expect(macaqSpec.unmappedTensors.isEmpty && macaqSpec.confidence == 1.0)
        #expect(macaqSpec.quantization.primaryScheme == .macaq)
        #expect(macaqSpec.dimensions.intermediateSize == 9600)
        #expect(macaqSpec.attention?.nHeads == 56 && macaqSpec.attention?.headDim == 64)
    }

    @Test("Recognizes GraniteDocling v2 coarse deepstack connector and encoder topology without unmapped tensors")
    func recognizesGraniteDoclingV2CoarseTopology() throws {
        var specs = [
            SynthSpec("language_model.model.embed_tokens.weight", [133800, 384], "U32"),
            SynthSpec("language_model.model.embed_tokens.scales", [133800, 32]),
            SynthSpec("language_model.model.embed_tokens.biases", [133800, 32]),
            SynthSpec("language_model.model.norm.weight", [2048]),
            SynthSpec("vision_model.embeddings.patch_embedding.weight", [1152, 3, 16, 16]),
            SynthSpec("vision_model.embeddings.patch_embedding.bias", [1152]),
            SynthSpec("vision_model.embeddings.position_embedding.weight", [1024, 1152]),
            SynthSpec("vision_model.encoder.layers.0.layer_norm1.weight", [1152]),
            SynthSpec("vision_model.encoder.layers.0.layer_norm2.weight", [1152]),
            SynthSpec("vision_model.encoder.layers.0.self_attn.q_proj.weight", [1152, 1152]),
            SynthSpec("vision_model.encoder.layers.0.mlp.fc1.weight", [4304, 1152]),
            SynthSpec("vision_model.encoder.layers.0.mlp.fc2.weight", [1152, 4304]),
            SynthSpec("vision_model.post_layernorm.weight", [1152]),
            SynthSpec("vision_model.connector.ln_in.weight", [1152]),
            SynthSpec("vision_model.connector.ln_mid.weight", [2048]),
            SynthSpec("vision_model.connector.ln_out.weight", [2048]),
            SynthSpec("vision_model.connector.mlp_fc2.weight", [2048, 2048]),
            SynthSpec("vision_model.connector.coarse.projection.weight", [2048, 4608]),
            SynthSpec("vision_model.connector.coarse.deepstack_mergers.0.layer_norm.weight", [4608]),
            SynthSpec("vision_model.connector.coarse.deepstack_mergers.0.linear_1.weight", [2048, 4608]),
            SynthSpec("vision_model.connector.coarse.deepstack_mergers.0.linear_2.weight", [2048, 2048]),
            SynthSpec("mtp.layers.0.eh_proj.weight", [2048, 4096]),
            SynthSpec("mtp.layers.0.enorm.weight", [2048]),
            SynthSpec("mtp.layers.0.hnorm.weight", [2048]),
            SynthSpec("mtp.layers.0.post_norm.weight", [2048]),
        ]
        specs += SynthTopologyBuilder.swigluLayer(0, d: 2048, inter: 8192, prefix: "language_model.model.layers")
        specs += SynthTopologyBuilder.splitAttn(0, d: 2048, qOut: 2048, kvOut: 512)
        let topology = SynthTopologyBuilder.build("granite-docling-v2-2b", specs: specs)
        let spec = try ArchitectureIntrospector().validateFailClosed(topology)
        #expect(spec.unmappedTensors.isEmpty && spec.resolvedExecutionPath == .composedNative)
        let vision = try #require(spec.multimodalTowers.first { $0.modality == .vision })
        #expect(vision.hasProjector && vision.patchSize == 16 && vision.hiddenSize == 1152)
    }
}
