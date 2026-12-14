@testable import BasaltCore
@testable import BasaltInference
import Foundation
import Testing

private struct Wave19SynthSpec {
    let name: String
    let shape: [Int]
    let dtype: String

    init(_ name: String, _ shape: [Int], _ dtype: String = "BF16") {
        (self.name, self.shape, self.dtype) = (name, shape, dtype)
    }
}

private enum Wave19TopologyFixture {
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
        specs: [Wave19SynthSpec],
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
}

private enum Wave19CheckpointBuilder {
    static func gigachat35Omni(includeVisionAndAudio: Bool = true, modelType: String? = "gigachat3_5_omni") -> CheckpointTopology {
        var t = [
            Wave19SynthSpec("model.embed_tokens.weight", [1024, 128]),
            Wave19SynthSpec("model.norm.weight", [128]),
            Wave19SynthSpec("lm_head.weight", [1024, 128]),
        ]
        for i in 0 ..< 2 {
            t += gigachat35Layer(i, d: 128, kvLora: 64, qLora: 48, layerRootIndexer: i == 1)
        }
        if includeVisionAndAudio {
            t += internViTTower(d: 64, outDim: 128)
            t += audioTower(d: 64, outDim: 128)
        }
        let cfg: [String: TopologyConfigValue]? = modelType.map { ["model_type": .string($0), "num_attention_heads": .int(4)] }
        return Wave19TopologyFixture.build("gigachat35-omni", specs: t, configFields: cfg)
    }

    private static func gigachat35Layer(_ idx: Int, d: Int, kvLora: Int, qLora: Int, layerRootIndexer: Bool) -> [Wave19SynthSpec] {
        let idxPrefix = layerRootIndexer ? "model.layers.\(idx).indexer" : "model.layers.\(idx).self_attn.indexer"
        var out = [
            Wave19SynthSpec("model.layers.\(idx).input_layernorm.weight", [d]),
            Wave19SynthSpec("model.layers.\(idx).post_attention_layernorm.weight", [d]),
            Wave19SynthSpec("model.layers.\(idx).self_attn.q_a_proj.weight", [qLora, d]),
            Wave19SynthSpec("model.layers.\(idx).self_attn.q_a_layernorm.weight", [qLora]),
            Wave19SynthSpec("model.layers.\(idx).self_attn.q_b_proj.weight", [4 * 96, qLora]),
            Wave19SynthSpec("model.layers.\(idx).self_attn.kv_a_proj_with_mqa.weight", [kvLora + 32, d]),
            Wave19SynthSpec("model.layers.\(idx).self_attn.kv_a_layernorm.weight", [kvLora]),
            Wave19SynthSpec("model.layers.\(idx).self_attn.kv_b_proj.weight", [4 * 96, kvLora]),
            Wave19SynthSpec("model.layers.\(idx).self_attn.o_proj.weight", [d, 4 * 64]),
            Wave19SynthSpec("\(idxPrefix).wq_a.weight", [32, d]),
            Wave19SynthSpec("\(idxPrefix).wq_b.weight", [128, 32]),
            Wave19SynthSpec("\(idxPrefix).wk.weight", [32, d]),
            Wave19SynthSpec("\(idxPrefix).k_norm.weight", [32]),
            Wave19SynthSpec("\(idxPrefix).q_norm.weight", [32]),
            Wave19SynthSpec("\(idxPrefix).weights_proj.weight", [4, d]),
            Wave19SynthSpec("model.layers.\(idx).mlp.gate.weight", [8, d]),
            Wave19SynthSpec("model.layers.\(idx).mlp.gate.e_score_correction_bias", [8]),
            Wave19SynthSpec("model.layers.\(idx).mlp.shared_experts.gate_proj.weight", [64, d]),
            Wave19SynthSpec("model.layers.\(idx).mlp.shared_experts.up_proj.weight", [64, d]),
            Wave19SynthSpec("model.layers.\(idx).mlp.shared_experts.down_proj.weight", [d, 64]),
        ]
        for e in 0 ..< 8 {
            out += [
                Wave19SynthSpec("model.layers.\(idx).mlp.experts.\(e).gate_proj.weight", [64, d]),
                Wave19SynthSpec("model.layers.\(idx).mlp.experts.\(e).up_proj.weight", [64, d]),
                Wave19SynthSpec("model.layers.\(idx).mlp.experts.\(e).down_proj.weight", [d, 64]),
            ]
        }
        return out
    }

    private static func internViTTower(d: Int, outDim: Int) -> [Wave19SynthSpec] {
        var out = [
            Wave19SynthSpec("vision_model.embeddings.class_embedding", [1, 1, d]),
            Wave19SynthSpec("vision_model.embeddings.patch_embedding.weight", [d, 3, 14, 14]),
            Wave19SynthSpec("vision_model.embeddings.position_embedding", [1, 257, d]),
            Wave19SynthSpec("vision_model.embeddings.position_ids", [1, 257], "I64"),
            Wave19SynthSpec("vision_model.layernorm.weight", [d]),
            Wave19SynthSpec("mlp1.0.weight", [d * 4]),
            Wave19SynthSpec("mlp1.1.weight", [outDim, d * 4]),
            Wave19SynthSpec("mlp1.3.weight", [outDim, outDim]),
        ]
        for i in 0 ..< 2 {
            out += [
                Wave19SynthSpec("vision_model.encoder.layers.\(i).norm1.weight", [d]),
                Wave19SynthSpec("vision_model.encoder.layers.\(i).attn.qkv.weight", [d * 3, d]),
                Wave19SynthSpec("vision_model.encoder.layers.\(i).attn.q_norm.weight", [d]),
                Wave19SynthSpec("vision_model.encoder.layers.\(i).attn.k_norm.weight", [d]),
                Wave19SynthSpec("vision_model.encoder.layers.\(i).attn.proj.weight", [d, d]),
                Wave19SynthSpec("vision_model.encoder.layers.\(i).ls1", [d]),
                Wave19SynthSpec("vision_model.encoder.layers.\(i).norm2.weight", [d]),
                Wave19SynthSpec("vision_model.encoder.layers.\(i).mlp.fc1.weight", [d * 4, d]),
                Wave19SynthSpec("vision_model.encoder.layers.\(i).mlp.fc2.weight", [d, d * 4]),
                Wave19SynthSpec("vision_model.encoder.layers.\(i).ls2", [d]),
            ]
        }
        return out
    }

    private static func audioTower(d: Int, outDim: Int) -> [Wave19SynthSpec] {
        var out = [
            Wave19SynthSpec("audio_tower.pre_encode.conv.0.weight", [d, 1, 3, 3]),
            Wave19SynthSpec("audio_tower.pre_encode.out.weight", [d, d * 4]),
            Wave19SynthSpec("audio_tower.positional_embedding", [512, d]),
            Wave19SynthSpec("audio_tower.norm_out.weight", [d]),
            Wave19SynthSpec("audio_tower.audio_projector.linear_1.weight", [outDim, d]),
            Wave19SynthSpec("audio_tower.audio_projector.linear_2.weight", [outDim, outDim]),
        ]
        for i in 0 ..< 2 {
            out += [
                Wave19SynthSpec("audio_tower.layers.\(i).norm_self_att.weight", [d]),
                Wave19SynthSpec("audio_tower.layers.\(i).self_attn.q_proj.weight", [d, d]),
                Wave19SynthSpec("audio_tower.layers.\(i).self_attn.k_proj.weight", [d, d]),
                Wave19SynthSpec("audio_tower.layers.\(i).self_attn.v_proj.weight", [d, d]),
                Wave19SynthSpec("audio_tower.layers.\(i).self_attn.o_proj.weight", [d, d]),
                Wave19SynthSpec("audio_tower.layers.\(i).conv.pointwise_conv1.weight", [d * 2, d, 1]),
                Wave19SynthSpec("audio_tower.layers.\(i).conv.depthwise_conv.weight", [d, 1, 7]),
                Wave19SynthSpec("audio_tower.layers.\(i).conv.batch_norm.weight", [d]),
                Wave19SynthSpec("audio_tower.layers.\(i).conv.pointwise_conv2.weight", [d, d, 1]),
                Wave19SynthSpec("audio_tower.layers.\(i).feed_forward1.linear1.weight", [d * 4, d]),
                Wave19SynthSpec("audio_tower.layers.\(i).feed_forward1.linear2.weight", [d, d * 4]),
            ]
        }
        return out
    }

    static func deepseekV4(packed3D: Bool = false, modelType: String? = "deepseek_v4") -> CheckpointTopology {
        let d = 128
        var t = [
            Wave19SynthSpec("model.embed_tokens.weight", [1024, d]),
            Wave19SynthSpec("model.hc_expand.weight", [4 * d, d]),
            Wave19SynthSpec("model.hc_collapse.weight", [d, 4 * d]),
            Wave19SynthSpec("model.norm.weight", [d]),
            Wave19SynthSpec("lm_head.weight", [1024, d]),
        ]
        for i in 0 ..< 2 {
            t += deepseekV4Layer(i, d: d, packed3D: packed3D)
        }
        t += [
            Wave19SynthSpec("mtp.enorm.weight", [d]),
            Wave19SynthSpec("mtp.hnorm.weight", [d]),
            Wave19SynthSpec("mtp.eh_proj.weight", [d, 2 * d]),
            Wave19SynthSpec("mtp.layers.0.input_layernorm.weight", [d]),
            Wave19SynthSpec("mtp.layers.0.self_attn.q_proj.weight", [4 * 512, d]),
            Wave19SynthSpec("mtp.layers.0.self_attn.k_proj.weight", [512, d]),
            Wave19SynthSpec("mtp.layers.0.self_attn.v_proj.weight", [512, d]),
            Wave19SynthSpec("mtp.layers.0.self_attn.o_a_proj.weight", [32, 4 * 512]),
            Wave19SynthSpec("mtp.layers.0.self_attn.o_b_proj.weight", [d, 32]),
            Wave19SynthSpec("mtp.layers.0.hc_attn.alpha_pre", [4]),
            Wave19SynthSpec("mtp.layers.0.mlp.hash_router.weight", [8, d]),
            Wave19SynthSpec("mtp.layers.0.mlp.routed_experts.gate_up_proj.weight", [8, 128, d]),
            Wave19SynthSpec("mtp.layers.0.mlp.routed_experts.down_proj.weight", [8, d, 64]),
            Wave19SynthSpec("mtp.shared_head.norm.weight", [d]),
            Wave19SynthSpec("mtp.shared_head.head.weight", [1024, d]),
        ]
        let cfg: [String: TopologyConfigValue]? = modelType.map {
            ["model_type": .string($0), "num_experts_per_tok": .int(2)]
        }
        return Wave19TopologyFixture.build(modelType ?? "deepseek-v4-nocfg", specs: t, configFields: cfg)
    }

    private static func deepseekV4Layer(_ idx: Int, d: Int, packed3D: Bool) -> [Wave19SynthSpec] {
        var out = [
            Wave19SynthSpec("model.layers.\(idx).input_layernorm.weight", [d]),
            Wave19SynthSpec("model.layers.\(idx).post_attention_layernorm.weight", [d]),
            Wave19SynthSpec("model.layers.\(idx).self_attn.q_a_proj.weight", [48, d]),
            Wave19SynthSpec("model.layers.\(idx).self_attn.q_a_layernorm.weight", [48]),
            Wave19SynthSpec("model.layers.\(idx).self_attn.q_b_proj.weight", [4 * 512, 48]),
            Wave19SynthSpec("model.layers.\(idx).self_attn.k_proj.weight", [512, d]),
            Wave19SynthSpec("model.layers.\(idx).self_attn.v_proj.weight", [512, d]),
            Wave19SynthSpec("model.layers.\(idx).self_attn.o_a_proj.weight", [32, 4 * 512]),
            Wave19SynthSpec("model.layers.\(idx).self_attn.o_a_layernorm.weight", [32]),
            Wave19SynthSpec("model.layers.\(idx).self_attn.o_b_proj.weight", [d, 32]),
            Wave19SynthSpec("model.layers.\(idx).self_attn.indexer.wq_b.weight", [128, 48]),
            Wave19SynthSpec("model.layers.\(idx).self_attn.indexer.wk.weight", [32, d]),
            Wave19SynthSpec("model.layers.\(idx).self_attn.indexer.k_norm.weight", [32]),
            Wave19SynthSpec("model.layers.\(idx).self_attn.indexer.weights_proj.weight", [4, d]),
            Wave19SynthSpec("model.layers.\(idx).hc_attn.phi_weight", [4 * d, 24]),
            Wave19SynthSpec("model.layers.\(idx).hc_attn.alpha_pre", [1]),
            Wave19SynthSpec("model.layers.\(idx).hc_attn.alpha_post", [1]),
            Wave19SynthSpec("model.layers.\(idx).hc_attn.alpha_res", [1]),
            Wave19SynthSpec("model.layers.\(idx).hc_attn.h_res", [4, 4]),
            Wave19SynthSpec("model.layers.\(idx).hc_mlp.phi_weight", [4 * d, 24]),
            Wave19SynthSpec("model.layers.\(idx).hc_mlp.bias_res", [4, 4]),
            Wave19SynthSpec("model.layers.\(idx).mlp.hash_router.weight", [8, d]),
            Wave19SynthSpec("model.layers.\(idx).mlp.hash_router.buckets", [8], "I32"),
            Wave19SynthSpec("model.layers.\(idx).mlp.shared_experts.gate_proj.weight", [64, d]),
            Wave19SynthSpec("model.layers.\(idx).mlp.shared_experts.up_proj.weight", [64, d]),
            Wave19SynthSpec("model.layers.\(idx).mlp.shared_experts.down_proj.weight", [d, 64]),
        ]
        if packed3D {
            out += [
                Wave19SynthSpec("model.layers.\(idx).mlp.routed_experts.gate_up_proj.weight", [8, 128, d]),
                Wave19SynthSpec("model.layers.\(idx).mlp.routed_experts.down_proj.weight", [8, d, 64]),
            ]
        } else {
            for e in 0 ..< 8 {
                out += [
                    Wave19SynthSpec("model.layers.\(idx).mlp.routed_experts.\(e).gate_proj.weight", [64, d]),
                    Wave19SynthSpec("model.layers.\(idx).mlp.routed_experts.\(e).up_proj.weight", [64, d]),
                    Wave19SynthSpec("model.layers.\(idx).mlp.routed_experts.\(e).down_proj.weight", [d, 64]),
                ]
            }
        }
        return out
    }
}

@Suite("Wave 19 ArchitectureIntrospector, ModelCapabilities, and HFCoverageSnapshotCore (#895, #974)")
struct Wave19IntrospectorTests {
    @Test("GigaChat 3.5 Omni synthetic topology maps MLA, DSA indexer, InternViT vision, and audio tower with zero unmapped tensors")
    func gigachat35OmniTopologyMatchesCleanly() throws {
        let introspector = ArchitectureIntrospector()
        let spec = try introspector.validateFailClosed(Wave19CheckpointBuilder.gigachat35Omni())

        #expect(spec.unmappedTensors.isEmpty)
        #expect(spec.confidence == 1.0)
        #expect(spec.isComplete)
        #expect(spec.diagnostic == nil)
        #expect(spec.resolvedExecutionPath == .composedNative)
        #expect(spec.attention?.variant == .mla)
        #expect(spec.attention?.projectionLayout == .latentMLA)
        #expect(spec.attention?.mlaDims?.hasIndexer == true)
        #expect(spec.moe?.numExperts == 8)
        #expect(spec.moe?.routingKind == .sparsePlusShared)

        let vision = try #require(spec.multimodalTowers.first { $0.modality == .vision })
        #expect(vision.prefix == "vision_model")
        #expect(vision.layerCount == 2)
        #expect(vision.hiddenSize == 64)
        #expect(vision.hasProjector)
        #expect(vision.patchSize == 14)

        let audio = try #require(spec.multimodalTowers.first { $0.modality == .audio })
        #expect(audio.prefix == "audio_tower")
        #expect(audio.layerCount == 2)
        #expect(audio.hiddenSize == 64)
        #expect(audio.hasProjector)

        let hints = try #require(spec.wave19Hints)
        #expect(hints.family == .gigachat35Omni)
        #expect(hints.hasInternViTVisionTower)
        #expect(hints.hasAudioTower)
        #expect(hints.hasDSAIndexer)

        let roundTripped = try JSONDecoder().decode(InferredModelSpec.self, from: JSONEncoder().encode(spec))
        #expect(roundTripped == spec)
    }

    @Test("GigaChat 3.5 text-only MLA with layer-root DSA indexer resolves cleanly")
    func gigachat35TextOnlyResolvesIndexer() throws {
        let topology = Wave19CheckpointBuilder.gigachat35Omni(includeVisionAndAudio: false, modelType: "gigachat3_5")
        let spec = try ArchitectureIntrospector().validateFailClosed(topology)

        #expect(spec.unmappedTensors.isEmpty)
        #expect(spec.confidence == 1.0)
        #expect(spec.attention?.variant == .mla)
        #expect(spec.attention?.mlaDims?.hasIndexer == true)
        #expect(spec.multimodalTowers.isEmpty)
        #expect(spec.wave19Hints?.family == .gigachat35)
        #expect(spec.wave19Hints?.hasDSAIndexer == true)
    }

    @Test("DeepSeek-V4 synthetic topology maps MQA-512, o-LoRA, Sinkhorn HC, hash router, routed experts, DSA indexer, and MTP cleanly")
    func deepseekV4TopologyMatchesCleanly() throws {
        let spec = try ArchitectureIntrospector().validateFailClosed(Wave19CheckpointBuilder.deepseekV4(packed3D: false, modelType: "deepseek_v4"))

        #expect(spec.unmappedTensors.isEmpty)
        #expect(spec.confidence == 1.0)
        #expect(spec.isComplete)
        #expect(spec.diagnostic == nil)
        #expect(spec.resolvedExecutionPath == .composedNative)
        #expect(spec.attention?.variant == .mqa)
        #expect(spec.attention?.nKV == 1)
        #expect(spec.attention?.headDim == 512)
        #expect(spec.attention?.nHeads == 4)
        #expect(spec.moe?.numExperts == 8)
        #expect(spec.moe?.moeIntermediateSize == 64)
        #expect(spec.moe?.expertLayout == .indexedExperts)
        #expect(spec.moe?.routingKind == .sparsePlusShared)
        #expect(spec.embeddingsAndHead.hasHyperConnectionMixer)
        #expect(spec.layerSchedule.count == 2)
        #expect(spec.layerSchedule.allSatisfy { $0.hasHyperConnection && $0.isMoE && $0.attentionVariant == .mqa && $0.headDim == 512 })

        let mtp = try #require(spec.multimodalTowers.first { $0.modality == .speculativeDraftHead })
        #expect(mtp.speculativeDraft?.kind == .mtp)
        #expect(mtp.speculativeDraft?.hasDedicatedHead == true)

        let hints = try #require(spec.wave19Hints)
        #expect(hints.family == .deepseekV4)
        #expect(hints.hasMQA512)
        #expect(hints.hasOLoRA)
        #expect(hints.oLoraRank == 32)
        #expect(hints.hasSinkhornHyperConnections)
        #expect(hints.hasHashRouter)
        #expect(hints.hasRoutedExperts)
        #expect(hints.hasDSAIndexer)
        #expect(hints.hasMTPHead)
    }

    @Test("DeepSeek-V4.1 packed 3D routed_experts and config-free DeepSeek-V4 structural inference resolve cleanly")
    func deepseekV41AndConfigFreeInference() throws {
        let introspector = ArchitectureIntrospector()
        let v41 = try introspector.validateFailClosed(Wave19CheckpointBuilder.deepseekV4(packed3D: true, modelType: "deepseek_v41"))
        #expect(v41.unmappedTensors.isEmpty)
        #expect(v41.confidence == 1.0)
        #expect(v41.moe?.expertLayout == .packed3DExperts)
        #expect(v41.wave19Hints?.family == .deepseekV41)

        let configFree = try introspector.validateFailClosed(Wave19CheckpointBuilder.deepseekV4(packed3D: true, modelType: nil))
        #expect(configFree.unmappedTensors.isEmpty)
        #expect(configFree.confidence == 1.0)
        #expect(configFree.attention?.variant == .mqa)
        #expect(configFree.attention?.nKV == 1)
        #expect(configFree.attention?.headDim == 512)
        #expect(configFree.wave19Hints?.family == .deepseekV4)
    }

    @Test("Wave 19 fail-closed validation rejects unrecognized tensors inside layers, vision_model, and audio_tower")
    func wave19PreservesFailClosedBSL401() {
        let badTopology = Wave19TopologyFixture.build("wave19-bad", specs: [
            Wave19SynthSpec("model.embed_tokens.weight", [512, 128]),
            Wave19SynthSpec("model.norm.weight", [128]),
            Wave19SynthSpec("vision_model.unknown_vision_op.weight", [64, 64]),
            Wave19SynthSpec("audio_tower.unknown_audio_op.weight", [64, 64]),
            Wave19SynthSpec("model.layers.0.input_layernorm.weight", [128]),
            Wave19SynthSpec("model.layers.0.self_attn.q_proj.weight", [2048, 128]),
            Wave19SynthSpec("model.layers.0.self_attn.k_proj.weight", [512, 128]),
            Wave19SynthSpec("model.layers.0.self_attn.v_proj.weight", [512, 128]),
            Wave19SynthSpec("model.layers.0.self_attn.o_a_proj.weight", [32, 2048]),
            Wave19SynthSpec("model.layers.0.self_attn.o_b_proj.weight", [128, 32]),
            Wave19SynthSpec("model.layers.0.unknown_wave19_op.weight", [128, 128]),
        ], configFields: ["model_type": .string("deepseek_v4")])

        let spec = ArchitectureIntrospector().inspect(badTopology)
        #expect(spec.unmappedTensors == [
            "audio_tower.unknown_audio_op.weight",
            "model.layers.0.unknown_wave19_op.weight",
            "vision_model.unknown_vision_op.weight",
        ])
        #expect(spec.confidence < 1.0)
        #expect(spec.resolvedExecutionPath == .exoticIRFallbackRequired)
        #expect(spec.diagnostic?.code == ArchitectureDiagnostic.exoticIRCode)
        #expect(throws: BasaltError.self) {
            _ = try ArchitectureIntrospector().validateFailClosed(badTopology)
        }
    }

    @Test("ModelCapabilities and HFCoverageSnapshotCore register Wave 19 families and refuse unverified KV quantization")
    func wave19CapabilitiesAndHFCoverageRegistration() throws {
        let gigachatTypes = ["gigachat3_5_omni", "gigachat3_5", "gigachat-3.5-omni"]
        let deepseekTypes = ["deepseek_v4", "deepseek_v41", "deepseek-v4", "deepseek-v4.1"]

        for modelType in gigachatTypes {
            let caps = try #require(ModelCapabilities.of(modelType: modelType))
            #expect(caps.allows(.promptCacheReuse))
            #expect(caps.allows(.grammarJumpForward))
            #expect(!caps.allows(.kvQuantization))
            #expect(!caps.allows(.batchedDecode))
            #expect(!caps.allows(.mtp))
            #expect(throws: BasaltError.self) {
                try ModelCapabilities.refuseUnverifiedKVBits(.q4, modelType: modelType, path: modelType)
            }
        }

        for modelType in deepseekTypes {
            let caps = try #require(ModelCapabilities.of(modelType: modelType))
            #expect(caps.allows(.promptCacheReuse))
            #expect(caps.allows(.grammarJumpForward))
            #expect(caps.allows(.mtp))
            #expect(!caps.allows(.kvQuantization))
            #expect(throws: BasaltError.self) {
                try ModelCapabilities.refuseUnverifiedKVBits(.q4, modelType: modelType, path: modelType)
            }
        }

        let hfTypes = ["gigachat3_5_omni", "gigachat3_5", "deepseek_v4", "deepseek_v41"]
        for modelType in hfTypes {
            #expect(HFReadinessClassifier.knownGoTypes.contains(modelType))
            let entry = HFRepoSnapshotEntry(
                id: "org/\(modelType)",
                downloads: 1000,
                metadata: HFRepoMetadata(pipelineTag: "text-generation", modelType: modelType, tags: ["mlx", "safetensors"]),
                readiness: .blocked(reason: "pending")
            )
            #expect(HFReadinessClassifier.classify(entry: entry) == .go)
        }

        let capMap = ModelCapabilities.families.mapValues { Set($0.verified.map(\.rawValue)) }
        let audit = ModelCapabilitiesAuditCore.audit(implementedModelTypes: Set(hfTypes), capabilitiesByType: capMap)
        #expect(audit.passesAllInvariants)
    }
}
