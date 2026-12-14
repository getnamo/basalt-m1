import Foundation
import MLXLLM
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum Qwen3NextGGUFFixtures {
    static func coderNextMetadata(prefix: String = "qwen3next") -> [String: GGUFValue] {
        [
            "general.architecture": .string(prefix),
            "\(prefix).embedding_length": .uint(2048),
            "\(prefix).block_count": .uint(48),
            "\(prefix).attention.head_count": .uint(16),
            "\(prefix).attention.head_count_kv": .uint(2),
            "\(prefix).attention.key_length": .uint(256),
            "\(prefix).attention.layer_norm_rms_epsilon": .float(1e-6),
            "\(prefix).rope.dimension_count": .uint(64),
            "\(prefix).rope.freq_base": .float(10_000_000.0),
            "\(prefix).context_length": .uint(262_144),
            "\(prefix).vocab_size": .uint(151_936),
            "\(prefix).full_attention_interval": .uint(4),
            "\(prefix).ssm.group_count": .uint(16),
            "\(prefix).ssm.time_step_rank": .uint(32),
            "\(prefix).ssm.state_size": .uint(128),
            "\(prefix).ssm.inner_size": .uint(4096),
            "\(prefix).ssm.conv_kernel": .uint(4),
            "\(prefix).expert_count": .uint(512),
            "\(prefix).expert_used_count": .uint(10),
            "\(prefix).expert_feed_forward_length": .uint(512),
            "\(prefix).expert_shared_feed_forward_length": .uint(512),
            "\(prefix).feed_forward_length": .uint(5120),
            "\(prefix).expert_weights_norm": .bool(true),
        ]
    }

    static func coderNextTensors(
        expertType: GGMLType = .q4K,
        denseType: GGMLType = .q8_0,
        includeMTP: Bool = false
    ) -> [GGUFTensor] {
        var tensors: [GGUFTensor] = [
            GGUFTensor(name: "token_embd.weight", type: denseType, dims: [2048, 151_936], offset: 0),
            GGUFTensor(name: "output_norm.weight", type: .f32, dims: [2048], offset: 0),
            GGUFTensor(name: "output.weight", type: .q6K, dims: [2048, 151_936], offset: 0),
        ]
        for layer in 0 ..< 48 {
            tensors.append(contentsOf: blockTensors(layer: layer, expertType: expertType, denseType: denseType))
        }
        if includeMTP {
            tensors.append(GGUFTensor(name: "blk.48.attn_norm.weight", type: .f32, dims: [2048], offset: 0))
            tensors.append(GGUFTensor(name: "mtp.fc.weight", type: denseType, dims: [4096, 2048], offset: 0))
        }
        return tensors
    }

    private static func blockTensors(layer: Int, expertType: GGMLType, denseType: GGMLType) -> [GGUFTensor] {
        var list: [GGUFTensor] = [
            GGUFTensor(name: "blk.\(layer).attn_norm.weight", type: .f32, dims: [2048], offset: 0),
            GGUFTensor(name: "blk.\(layer).post_attention_norm.weight", type: .f32, dims: [2048], offset: 0),
        ]
        if (layer + 1) % 4 == 0 {
            list.append(contentsOf: [
                GGUFTensor(name: "blk.\(layer).attn_q.weight", type: denseType, dims: [2048, 8192], offset: 0),
                GGUFTensor(name: "blk.\(layer).attn_k.weight", type: denseType, dims: [2048, 512], offset: 0),
                GGUFTensor(name: "blk.\(layer).attn_v.weight", type: denseType, dims: [2048, 512], offset: 0),
                GGUFTensor(name: "blk.\(layer).attn_output.weight", type: denseType, dims: [4096, 2048], offset: 0),
                GGUFTensor(name: "blk.\(layer).attn_q_norm.weight", type: .f32, dims: [256], offset: 0),
                GGUFTensor(name: "blk.\(layer).attn_k_norm.weight", type: .f32, dims: [256], offset: 0),
            ])
        } else {
            list.append(contentsOf: [
                GGUFTensor(name: "blk.\(layer).ssm_in.weight", type: denseType, dims: [2048, 12_288], offset: 0),
                GGUFTensor(name: "blk.\(layer).ssm_ba.weight", type: denseType, dims: [2048, 64], offset: 0),
                GGUFTensor(name: "blk.\(layer).ssm_conv1d.weight", type: .f32, dims: [4, 8192], offset: 0),
                GGUFTensor(name: "blk.\(layer).ssm_a", type: .f32, dims: [32], offset: 0),
                GGUFTensor(name: "blk.\(layer).ssm_dt.bias", type: .f32, dims: [32], offset: 0),
                GGUFTensor(name: "blk.\(layer).ssm_norm.weight", type: .f32, dims: [128], offset: 0),
                GGUFTensor(name: "blk.\(layer).ssm_out.weight", type: denseType, dims: [4096, 2048], offset: 0),
            ])
        }
        list.append(contentsOf: [
            GGUFTensor(name: "blk.\(layer).ffn_gate_inp.weight", type: .f32, dims: [2048, 512], offset: 0),
            GGUFTensor(name: "blk.\(layer).ffn_gate_exps.weight", type: expertType, dims: [2048, 512, 512], offset: 0),
            GGUFTensor(name: "blk.\(layer).ffn_up_exps.weight", type: expertType, dims: [2048, 512, 512], offset: 0),
            GGUFTensor(name: "blk.\(layer).ffn_down_exps.weight", type: expertType, dims: [512, 2048, 512], offset: 0),
            GGUFTensor(name: "blk.\(layer).ffn_gate_shexp.weight", type: denseType, dims: [2048, 512], offset: 0),
            GGUFTensor(name: "blk.\(layer).ffn_up_shexp.weight", type: denseType, dims: [2048, 512], offset: 0),
            GGUFTensor(name: "blk.\(layer).ffn_down_shexp.weight", type: denseType, dims: [512, 2048], offset: 0),
            GGUFTensor(name: "blk.\(layer).ffn_gate_inp_shexp.weight", type: .f32, dims: [2048], offset: 0),
        ])
        return list
    }
}

@Suite("GGUF qwen3_next layout value core: detection, 48-layer 512-expert tensor plan, transforms, config reconstruction, and polar4 RoPE eligibility (#642 P5)")
struct GGUFQwen3NextLayoutTests {
    private static func expectInvalidConfig(_ metadata: [String: GGUFValue]) {
        do {
            _ = try GGUFQwen3NextLayout.config(from: metadata)
            Issue.record("expected BasaltError.modelConfigurationInvalid")
        } catch let error {
            guard case .modelConfigurationInvalid = error else {
                Issue.record("unexpected BasaltError: \(error)")
                return
            }
        }
    }

    @Test("matches recognizes qwen3_next spellings, prefixes, ssm_ba, and structural MoE+SSM signatures while rejecting dense qwen3_5 and unrelated architectures")
    func architectureDetection() {
        #expect(GGUFQwen3NextLayout.matches(architecture: "qwen3next"))
        #expect(GGUFQwen3NextLayout.matches(architecture: "qwen3_next"))
        #expect(GGUFQwen3NextLayout.matches(architecture: "  Qwen3-Next  "))
        #expect(GGUFQwen3NextLayout.matches(metadata: ["general.architecture": .string("qwen3next")]))
        #expect(GGUFQwen3NextLayout.matches(metadata: ["qwen3next.embedding_length": .uint(2048)]))
        #expect(GGUFQwen3NextLayout.matches(metadata: ["qwen3_next.block_count": .uint(48)]))
        #expect(GGUFQwen3NextLayout.matches(tensorNames: ["blk.0.ssm_ba.weight"]))
        #expect(GGUFQwen3NextLayout.matches(tensorNames: ["blk.0.ssm_ba"]))
        #expect(GGUFQwen3NextLayout.matches(
            metadata: ["custom.expert_count": .uint(512)],
            tensorNames: ["blk.0.ssm_in.weight", "blk.0.ffn_gate_shexp.weight"]
        ))
        #expect(GGUFQwen3NextLayout.matches(
            tensorNames: ["blk.0.ssm_conv1d.weight", "blk.0.ffn_gate_exps.weight", "blk.0.ffn_gate_inp_shexp.weight"]
        ))

        #expect(!GGUFQwen3NextLayout.matches())
        #expect(!GGUFQwen3NextLayout.matches(architecture: "qwen35", tensorNames: ["blk.0.ssm_ba.weight", "blk.0.ffn_gate_exps.weight"]))
        #expect(!GGUFQwen3NextLayout.matches(architecture: "qwen3_5"))
        #expect(!GGUFQwen3NextLayout.matches(architecture: "qwen3_5_moe"))
        #expect(!GGUFQwen3NextLayout.matches(metadata: ["general.architecture": .string("qwen35")]))
        #expect(!GGUFQwen3NextLayout.matches(metadata: ["qwen35.ssm.conv_kernel": .uint(4)], tensorNames: ["blk.0.ssm_conv1d.weight", "blk.0.ffn_gate.weight"]))
        #expect(!GGUFQwen3NextLayout.matches(tensorNames: ["blk.0.ssm_conv1d.weight", "blk.0.ssm_a", "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"]))
        #expect(!GGUFQwen3NextLayout.matches(tensorNames: ["blk.0.attn_q.weight", "blk.0.ffn_gate_exps.weight", "blk.0.ffn_gate_shexp.weight"]))
    }

    @Test("Full 48-layer 512-expert Qwen3-Coder-Next tensor plan maps all 807 model tensors across 36 GDN layers and 12 full-attention layers and skips MTP layers")
    func fullCoderNextPlan() throws {
        let config = try GGUFQwen3NextLayout.config(from: Qwen3NextGGUFFixtures.coderNextMetadata())
        let tensors = Qwen3NextGGUFFixtures.coderNextTensors(expertType: .q4K, denseType: .q8_0, includeMTP: true)
        let modelPlan = GGUFQwen3NextLayout.plan(tensors: tensors, config: config)

        #expect(modelPlan.tensors.count == 807)
        #expect(modelPlan.skipped == ["blk.48.attn_norm.weight", "mtp.fc.weight"])
        #expect(!modelPlan.hasSplitQKVZ && !modelPlan.hasSplitBA)

        let bySource = Dictionary(uniqueKeysWithValues: modelPlan.tensors.map { ($0.source, $0) })
        #expect(bySource["token_embd.weight"]?.target == "model.embed_tokens.weight")
        #expect(bySource["output_norm.weight"]?.target == "model.norm.weight")
        #expect(bySource["output.weight"]?.target == "lm_head.weight")
        #expect(bySource["blk.0.ssm_in.weight"]?.target == "model.layers.0.linear_attn.in_proj_qkvz.weight")
        #expect(bySource["blk.0.ssm_ba.weight"]?.target == "model.layers.0.linear_attn.in_proj_ba.weight")
        #expect(bySource["blk.0.ssm_conv1d.weight"]?.target == "model.layers.0.linear_attn.conv1d.weight")
        #expect(bySource["blk.0.ssm_a"]?.target == "model.layers.0.linear_attn.A_log")
        #expect(bySource["blk.0.ssm_dt.bias"]?.target == "model.layers.0.linear_attn.dt_bias")
        #expect(bySource["blk.0.ssm_norm.weight"]?.target == "model.layers.0.linear_attn.norm.weight")
        #expect(bySource["blk.0.ssm_out.weight"]?.target == "model.layers.0.linear_attn.out_proj.weight")
        #expect(bySource["blk.3.attn_q.weight"]?.target == "model.layers.3.self_attn.q_proj.weight")
        #expect(bySource["blk.3.attn_k.weight"]?.target == "model.layers.3.self_attn.k_proj.weight")
        #expect(bySource["blk.3.attn_v.weight"]?.target == "model.layers.3.self_attn.v_proj.weight")
        #expect(bySource["blk.3.attn_output.weight"]?.target == "model.layers.3.self_attn.o_proj.weight")
        #expect(bySource["blk.3.attn_q_norm.weight"]?.target == "model.layers.3.self_attn.q_norm.weight")
        #expect(bySource["blk.3.attn_k_norm.weight"]?.target == "model.layers.3.self_attn.k_norm.weight")
        #expect(bySource["blk.47.ffn_gate_inp.weight"]?.target == "model.layers.47.mlp.gate.weight")
        #expect(bySource["blk.47.ffn_gate_exps.weight"]?.target == "model.layers.47.mlp.switch_mlp.gate_proj.weight")
        #expect(bySource["blk.47.ffn_up_exps.weight"]?.target == "model.layers.47.mlp.switch_mlp.up_proj.weight")
        #expect(bySource["blk.47.ffn_down_exps.weight"]?.target == "model.layers.47.mlp.switch_mlp.down_proj.weight")
        #expect(bySource["blk.47.ffn_gate_shexp.weight"]?.target == "model.layers.47.mlp.shared_expert.gate_proj.weight")
        #expect(bySource["blk.47.ffn_up_shexp.weight"]?.target == "model.layers.47.mlp.shared_expert.up_proj.weight")
        #expect(bySource["blk.47.ffn_down_shexp.weight"]?.target == "model.layers.47.mlp.shared_expert.down_proj.weight")
        #expect(bySource["blk.47.ffn_gate_inp_shexp.weight"]?.target == "model.layers.47.mlp.shared_expert_gate.weight")

        let fullLayers = (0 ..< 48).filter { config.layerKind(for: $0) == .fullAttention }
        #expect(fullLayers == [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47])
    }

    @Test("Split GDN variants, dense MLP fallbacks, prefixes, protocol conformance, and layer-kind mismatches behave deterministically")
    func splitVariantsAndPrefixes() throws {
        let layout = GGUFQwen3NextLayout(keyHeads: 16, valueHeads: 32, keyHeadDim: 128, valueHeadDim: 128, prefix: "language_model.model.")
        #expect(layout.qkChannels == 4096)
        #expect(layout.headPrefix == "language_model.")
        #expect(layout.tiledToGrouped(128) == Array(0 ..< 4096))
        #expect(layout.mapTensorName("output.weight") == "language_model.lm_head.weight")
        #expect(layout.mapTensorName("blk.0.ffn_norm.weight") == "language_model.model.layers.0.post_attention_layernorm.weight")
        #expect(layout.mapTensorName("blk.0.ffn_gate.weight") == "language_model.model.layers.0.mlp.gate_proj.weight")
        #expect(layout.mapTensorName("blk.0.attn_q.weight") == nil)
        #expect(layout.mapTensorName("blk.3.ssm_in.weight") == nil)
        #expect(layout.mapTensorName("blk.-1.attn_norm.weight") == nil)

        let splitTensors = [
            GGUFTensor(name: "blk.0.attn_qkv.weight", type: .q8_0, dims: [2048, 8192], offset: 0),
            GGUFTensor(name: "blk.0.attn_gate.weight", type: .q8_0, dims: [2048, 4096], offset: 0),
            GGUFTensor(name: "blk.0.ssm_alpha.weight", type: .q8_0, dims: [2048, 32], offset: 0),
            GGUFTensor(name: "blk.0.ssm_beta.weight", type: .q8_0, dims: [2048, 32], offset: 0),
            GGUFTensor(name: "blk.0.unknown.weight", type: .f32, dims: [64], offset: 0),
        ]
        let plan = layout.plan(tensors: splitTensors)
        let targets = plan.tensors.map { $0.target }
        #expect(plan.hasSplitQKVZ && plan.hasSplitBA)
        #expect(plan.skipped == ["blk.0.unknown.weight"])
        #expect(targets == [
            "language_model.model.layers.0.linear_attn.in_proj_qkv.weight",
            "language_model.model.layers.0.linear_attn.in_proj_z.weight",
            "language_model.model.layers.0.linear_attn.in_proj_a.weight",
            "language_model.model.layers.0.linear_attn.in_proj_b.weight",
        ])

        let protocolPlan = try #require(layout.plan(GGUFTensor(name: "blk.0.ssm_a", type: .f32, dims: [32], offset: 0)))
        #expect(protocolPlan == GGUFTensorPlan(source: "blk.0.ssm_a", target: "language_model.model.layers.0.linear_attn.A_log", transform: .logOfNegated, bits: nil))
    }

    @Test("3D routed expert banks, 2D dense projections, conv1d, shared gate, and norm offsets emit exact transforms and native-grid flags")
    func transformsAndNativeGridEligibility() throws {
        let layout = GGUFQwen3NextLayout(keyHeads: 16, valueHeads: 32, keyHeadDim: 128, valueHeadDim: 128)
        let gateExp = try #require(layout.spec(for: GGUFTensor(name: "blk.0.ffn_gate_exps.weight", type: .q4K, dims: [2048, 512, 512], offset: 0)))
        #expect(gateExp.transform == .reverse3DExpertBank && gateExp.targetShape == [512, 512, 2048])
        #expect(gateExp.bits == 4 && gateExp.nativeGrid == .routedExpertBank3D)

        let downExp = try #require(layout.spec(for: GGUFTensor(name: "blk.0.ffn_down_exps.weight", type: .iq3S, dims: [512, 2048, 512], offset: 0)))
        #expect(downExp.transform == .reverse3DExpertBank && downExp.targetShape == [512, 2048, 512])
        #expect(downExp.bits == 3 && downExp.nativeGrid == .routedExpertBank3D)

        let unalignedExp = try #require(layout.spec(for: GGUFTensor(name: "blk.0.ffn_gate_exps.weight", type: .q4K, dims: [64, 32, 16], offset: 0)))
        let alignedSmallExp = try #require(layout.spec(for: GGUFTensor(name: "blk.0.ffn_gate_exps.weight", type: .q8_0, dims: [64, 32, 16], offset: 0)))
        let bf16Exp = try #require(layout.spec(for: GGUFTensor(name: "blk.0.ffn_gate_exps.weight", type: .bf16, dims: [2048, 512, 512], offset: 0)))
        #expect(unalignedExp.nativeGrid == nil && alignedSmallExp.nativeGrid == .routedExpertBank3D && bf16Exp.nativeGrid == nil)

        let denseProj = try #require(layout.spec(for: GGUFTensor(name: "blk.3.attn_q.weight", type: .q6K, dims: [2048, 8192], offset: 0)))
        #expect(denseProj.transform == .reverse2D && denseProj.targetShape == [8192, 2048] && denseProj.bits == 6 && denseProj.nativeGrid == .dense2D)

        let router = try #require(layout.spec(for: GGUFTensor(name: "blk.0.ffn_gate_inp.weight", type: .q8_0, dims: [2048, 512], offset: 0)))
        #expect(router.bits == nil && router.nativeGrid == nil && router.targetShape == [512, 2048])

        let shexpGate1D = try #require(layout.spec(for: GGUFTensor(name: "blk.0.ffn_gate_inp_shexp.weight", type: .f32, dims: [2048], offset: 0)))
        let shexpGate2D = try #require(layout.spec(for: GGUFTensor(name: "blk.0.ffn_gate_inp_shexp.weight", type: .f32, dims: [2048, 1], offset: 0)))
        #expect(shexpGate1D.transform == .unsqueezeLeadingRow && shexpGate1D.targetShape == [1, 2048] && shexpGate1D.bits == nil)
        #expect(shexpGate2D.transform == .reverse2D && shexpGate2D.targetShape == [1, 2048] && shexpGate2D.bits == nil)

        let conv2D = try #require(layout.spec(for: GGUFTensor(name: "blk.0.ssm_conv1d.weight", type: .f32, dims: [4, 8192], offset: 0)))
        let conv3D = try #require(layout.spec(for: GGUFTensor(name: "blk.0.ssm_conv1d.weight", type: .f32, dims: [4, 1, 8192], offset: 0)))
        #expect(conv2D.transform == .conv1dExpandTrailingChannel && conv2D.planTransform == .convChannels(from: 4096) && conv2D.targetShape == [8192, 4, 1] && conv2D.bits == nil)
        #expect(conv3D.targetShape == [8192, 4, 1])

        let attnNorm = try #require(layout.spec(for: GGUFTensor(name: "blk.0.attn_norm.weight", type: .f32, dims: [2048], offset: 0)))
        let outNorm = try #require(layout.spec(for: GGUFTensor(name: "output_norm.weight", type: .f32, dims: [2048], offset: 0)))
        let ssmNorm = try #require(layout.spec(for: GGUFTensor(name: "blk.0.ssm_norm.weight", type: .f32, dims: [128], offset: 0)))
        #expect(attnNorm.transform == .normOffset(0) && attnNorm.planTransform == .none && outNorm.transform == .normOffset(0) && ssmNorm.transform == .none)

        let decentered = layout.withNormOffset(-1)
        let qNormShift = try #require(decentered.spec(for: GGUFTensor(name: "blk.3.attn_q_norm.weight", type: .f32, dims: [256], offset: 0)))
        let outNormShift = try #require(decentered.spec(for: GGUFTensor(name: "output_norm.weight", type: .f32, dims: [2048], offset: 0)))
        let ssmNormUnshifted = try #require(decentered.spec(for: GGUFTensor(name: "blk.0.ssm_norm.weight", type: .f32, dims: [128], offset: 0)))
        #expect(qNormShift.transform == .normOffset(-1) && qNormShift.planTransform == .subtractOne)
        #expect(outNormShift.transform == .normOffset(-1) && outNormShift.planTransform == .subtractOne)
        #expect(ssmNormUnshifted.transform == .none && ssmNormUnshifted.planTransform == .none)
    }
}

extension GGUFQwen3NextLayoutTests {
    @Test("configJSON reconstructs a complete Qwen3-Coder-Next config.json that round-trips through Codable and decodes as MLXLLM Qwen3NextConfiguration")
    func configReconstructionAndMLXDecode() throws {
        let metadata = Qwen3NextGGUFFixtures.coderNextMetadata()
        let tensorNames = ["token_embd.weight", "output_norm.weight", "output.weight"]
        let config = try GGUFQwen3NextLayout.config(from: metadata, tensorNames: tensorNames)
        let json = try GGUFQwen3NextLayout.configJSON(from: metadata, tensorNames: tensorNames)
        let data = try GGUFQwen3NextLayout.configJSONData(from: metadata, tensorNames: tensorNames)

        #expect(json["model_type"] as? String == "qwen3_next")
        #expect(json["hidden_size"] as? Int == 2048 && json["num_hidden_layers"] as? Int == 48)
        #expect(json["num_attention_heads"] as? Int == 16 && json["num_key_value_heads"] as? Int == 2 && json["head_dim"] as? Int == 256)
        #expect(json["linear_num_key_heads"] as? Int == 16 && json["linear_num_value_heads"] as? Int == 32)
        #expect(json["linear_key_head_dim"] as? Int == 128 && json["linear_value_head_dim"] as? Int == 128 && json["linear_conv_kernel_dim"] as? Int == 4)
        #expect(json["full_attention_interval"] as? Int == 4 && json["num_experts"] as? Int == 512 && json["num_experts_per_tok"] as? Int == 10)
        #expect(json["moe_intermediate_size"] as? Int == 512 && json["shared_expert_intermediate_size"] as? Int == 512 && json["intermediate_size"] as? Int == 5120)
        #expect(json["partial_rotary_factor"] as? Double == 0.25 && json["rope_theta"] as? Double == 10_000_000.0)
        #expect(json["max_position_embeddings"] as? Int == 262_144 && json["vocab_size"] as? Int == 151_936)
        #expect(json["tie_word_embeddings"] as? Bool == false && json["norm_topk_prob"] as? Bool == true)

        let decodedSelf = try JSONDecoder().decode(GGUFQwen3NextLayout.Config.self, from: data)
        #expect(decodedSelf == config)
        _ = try JSONDecoder().decode(Qwen3NextConfiguration.self, from: data)
    }

    @Test("config reconstruction supports fallback vocab tokens, per-layer kv head arrays, recurrent_layers flags, tied embeddings, and optional defaults")
    func configReconstructionFallbacks() throws {
        var meta = Qwen3NextGGUFFixtures.coderNextMetadata(prefix: "qwen3_next")
        meta["qwen3_next.vocab_size"] = nil
        meta["tokenizer.ggml.tokens"] = .array([.string("a"), .string("b"), .string("c"), .string("d")])
        meta["qwen3_next.attention.key_length"] = nil
        meta["qwen3_next.rope.dimension_count"] = nil
        meta["qwen3_next.ssm.inner_size"] = nil
        meta["qwen3_next.full_attention_interval"] = nil
        meta["qwen3_next.block_count"] = .uint(8)
        meta["qwen3_next.attention.head_count_kv"] = .array([.uint(0), .uint(0), .uint(0), .uint(2), .uint(0), .uint(0), .uint(0), .uint(2)])
        meta["qwen3_next.leading_dense_block_count"] = .uint(2)
        meta["qwen3_next.moe_every_n_layers"] = .uint(2)

        let config = try GGUFQwen3NextLayout.config(from: meta, tensorNames: ["token_embd.weight", "output_norm.weight"])
        #expect(config.vocabSize == 4 && config.headDim == 128 && config.kvHeads == 2)
        #expect(config.fullAttentionInterval == 4 && config.partialRotaryFactor == 0.25)
        #expect(config.linearValueHeadDim == 128 && config.tieWordEmbeddings)
        #expect(config.mlpOnlyLayers == [0, 1] && config.decoderSparseStep == 2)

        var recurrentMeta = meta
        recurrentMeta["qwen3_next.attention.head_count_kv"] = .uint(2)
        recurrentMeta["qwen3_next.attention.recurrent_layers"] = .array([.bool(true), .bool(false), .bool(true), .bool(false), .bool(true), .bool(false), .bool(true), .bool(false)])
        let recurrentConfig = try GGUFQwen3NextLayout.config(from: recurrentMeta)
        #expect(recurrentConfig.fullAttentionInterval == 2)
    }

    @Test("config reconstruction rejects malformed or incompatible GGUF metadata with typed BasaltError.modelConfigurationInvalid")
    func configReconstructionErrors() {
        let base = Qwen3NextGGUFFixtures.coderNextMetadata()
        let mutations: [(inout [String: GGUFValue]) -> Void] = [
            { $0["general.architecture"] = .string("qwen35") },
            { $0["general.architecture"] = .int(7) },
            { $0["qwen3next.embedding_length"] = nil },
            { $0["qwen3next.block_count"] = .uint(0) },
            { $0["qwen3next.attention.head_count_kv"] = .uint(3) },
            { $0["qwen3next.attention.head_count_kv"] = .array([.uint(0), .uint(0)]) },
            { $0["qwen3next.attention.head_count_kv"] = .array([.uint(2), .uint(4)]) },
            { $0["qwen3next.attention.head_count_kv"] = .array([.int(-1)]) },
            { $0["qwen3next.attention.key_length"] = .uint(63) },
            { $0["qwen3next.attention.key_length"] = nil; $0["qwen3next.embedding_length"] = .uint(2049) },
            { $0["qwen3next.vocab_size"] = nil },
            { $0["qwen3next.ssm.time_step_rank"] = .uint(15) },
            { $0["qwen3next.ssm.inner_size"] = .uint(4097) },
            { $0["qwen3next.expert_used_count"] = .uint(600) },
            { $0["qwen3next.leading_dense_block_count"] = .int(-1) },
            { $0["qwen3next.rope.dimension_count"] = .uint(512) },
            { $0["qwen3next.rope.dimension_count"] = .uint(63) },
            { $0["qwen3next.rope.dimension_count"] = nil; $0["qwen3next.partial_rotary_factor"] = .float(1.5) },
            { $0["qwen3next.rope.freq_base"] = .float(.nan) },
            { $0["qwen3next.full_attention_interval"] = nil; $0["qwen3next.attention.recurrent_layers"] = .array(Array(repeating: .int(1), count: 48)) },
            { $0["qwen3next.block_count"] = .uint(2_000) },
            { $0["qwen3next.ssm.group_count"] = .uint(UInt64(Int.max)) },
            { $0["qwen3next.ssm.time_step_rank"] = .uint(10_000) },
            { $0["qwen3next.ssm.state_size"] = .uint(10_000) },
            { $0["qwen3next.expert_count"] = .uint(100_000) },
            { $0["qwen3next.leading_dense_block_count"] = .uint(64) },
        ]
        for mutate in mutations {
            var bad = base
            mutate(&bad)
            Self.expectInvalidConfig(bad)
        }
        let overflowing = GGUFQwen3NextLayout(keyHeads: Int.max / 2, valueHeads: Int.max / 2, keyHeadDim: 16, valueHeadDim: 16)
        #expect(overflowing.qkChannels == 0)
        #expect(overflowing.tiledToGrouped(16).isEmpty)
    }

    @Test("polar4RoPEEligibility confirms qwen3_next half-split partial RoPE plus affine tail matches PolarGeometry and rejects traditional or misaligned configs")
    func polar4Eligibility() throws {
        let config = try GGUFQwen3NextLayout.config(from: Qwen3NextGGUFFixtures.coderNextMetadata())
        let json = config.jsonObject()

        let fromConfig = GGUFQwen3NextLayout.polar4RoPEEligibility(config: config, affineGroupSize: 32)
        let fromJSON = GGUFQwen3NextLayout.polar4RoPEEligibility(config: json, affineGroupSize: 64)
        #expect(fromConfig.eligible && fromConfig.isHalfSplitRoPE && fromConfig.headDim == 256 && fromConfig.rotatedDims == 64 && fromConfig.affineTailDims == 192 && fromConfig.reason == nil)
        #expect(fromJSON == fromConfig)
        #expect(PolarGeometry.rotatedDims(config: json) == fromJSON.rotatedDims)

        let badGroup = GGUFQwen3NextLayout.polar4RoPEEligibility(config: config, affineGroupSize: 128)
        #expect(!badGroup.eligible && badGroup.isHalfSplitRoPE && badGroup.affineTailDims == 192 && badGroup.reason != nil)

        let wrappedText: [String: Any] = [
            "model_type": "qwen3_next",
            "hidden_size": 4096,
            "num_attention_heads": 16,
            "rope_parameters": ["partial_rotary_factor": 0.25] as [String: Any],
        ]
        let wrapped: [String: Any] = ["model_type": "qwen3_next_vl", "text_config": wrappedText]
        let wrappedCheck = GGUFQwen3NextLayout.polar4RoPEEligibility(config: wrapped, affineGroupSize: 32)
        #expect(wrappedCheck.eligible && wrappedCheck.headDim == 256 && wrappedCheck.rotatedDims == 64 && wrappedCheck.affineTailDims == 192)

        let traditionalDict: [String: Any] = ["model_type": "qwen3_next", "head_dim": 256, "partial_rotary_factor": 0.25, "rope_traditional": true]
        let nestedTraditionalDict: [String: Any] = ["model_type": "qwen3_next", "head_dim": 256, "rope_parameters": ["partial_rotary_factor": 0.25, "traditional": true] as [String: Any]]
        let nonQwenDict: [String: Any] = ["model_type": "gemma4_text", "head_dim": 256, "partial_rotary_factor": 0.25]
        let oddRotatedDict: [String: Any] = ["model_type": "qwen3_next", "head_dim": 20, "partial_rotary_factor": 0.25]
        let badFactorDict: [String: Any] = ["model_type": "qwen3_next", "head_dim": 256, "partial_rotary_factor": 0.0]

        let traditional = GGUFQwen3NextLayout.polar4RoPEEligibility(config: traditionalDict)
        let nestedTraditional = GGUFQwen3NextLayout.polar4RoPEEligibility(config: nestedTraditionalDict)
        let nonQwen = GGUFQwen3NextLayout.polar4RoPEEligibility(config: nonQwenDict)
        let oddRotated = GGUFQwen3NextLayout.polar4RoPEEligibility(config: oddRotatedDict)
        let badFactor = GGUFQwen3NextLayout.polar4RoPEEligibility(config: badFactorDict)

        #expect(!traditional.eligible && !traditional.isHalfSplitRoPE)
        #expect(!nestedTraditional.eligible && !nestedTraditional.isHalfSplitRoPE)
        #expect(!nonQwen.eligible && !nonQwen.isHalfSplitRoPE)
        #expect(!oddRotated.eligible && oddRotated.rotatedDims == 5)
        #expect(!badFactor.eligible && badFactor.reason != nil)
    }
}
