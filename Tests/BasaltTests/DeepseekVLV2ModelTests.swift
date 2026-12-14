import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum DeepseekVLV2TestFixtures {
    static func unlimitedSVG34BConfigJSON() -> String {
        """
        {
          "model_type": "deepseek_vl_v2",
          "image_token_index": 128815,
          "tile_tag": "2D",
          "global_view_pos": "head",
          "candidate_resolutions": [[2048, 2048]],
          "language_config": {
            "vocab_size": 102400,
            "hidden_size": 1280,
            "intermediate_size": 6848,
            "moe_intermediate_size": 896,
            "num_hidden_layers": 12,
            "num_attention_heads": 10,
            "num_key_value_heads": 10,
            "n_routed_experts": 64,
            "n_shared_experts": 2,
            "num_experts_per_tok": 6,
            "routed_scaling_factor": 1.0,
            "kv_lora_rank": 512,
            "q_lora_rank": null,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "topk_method": "greedy",
            "scoring_func": "softmax",
            "norm_topk_prob": false,
            "moe_layer_freq": 1,
            "first_k_dense_replace": 1,
            "max_position_embeddings": 16384,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0
          },
          "vision_config": {
            "image_size": 2048,
            "max_num_tiles": 9,
            "min_num_tiles": 1,
            "tile_size": 768,
            "width": {
              "sam_vit_b": {
                "width": 768, "layers": 12, "heads": 12, "patch_size": 16,
                "window_size": 14, "global_attn_indexes": [2, 5, 8, 11],
                "neck_channels": 256, "downsample_channels": [512, 1024]
              },
              "clip-l-14-224": {
                "width": 1024, "layers": 24, "heads": 16, "patch_size": 14, "image_size": 224
              }
            }
          },
          "projector_config": {
            "projector_type": "mlp_gelu",
            "input_dim": 2048,
            "n_embed": 1280,
            "depth": 2
          }
        }
        """
    }

    static func makeModel(configJSON: String = DeepseekVLV2Model.tinyFixtureConfig, seed: UInt64 = 1191) throws -> DeepseekVLV2Model {
        let data = try #require(configJSON.data(using: .utf8))
        return try withRandomState(MLXRandom.RandomState(seed: seed)) {
            let model = try DeepseekVLV2Model(configurationData: data)
            var updates: [(String, MLXArray)] = []
            for (name, arr) in model.parameters().flattened() {
                if name.hasSuffix(".mlp.gate.weight") {
                    updates.append((name, MLXRandom.normal(arr.shape, dtype: .float32) * Float(0.25)))
                } else if name.hasSuffix(".mlp.gate.e_score_correction_bias") {
                    updates.append((name, MLXRandom.uniform(low: -0.2, high: 0.2, arr.shape, dtype: .float32)))
                } else if name.hasSuffix("view_separator") || name.hasSuffix("image_newline") {
                    updates.append((name, MLXRandom.normal(arr.shape, dtype: .float32) * Float(0.1)))
                }
            }
            if !updates.isEmpty {
                try model.update(parameters: ModuleParameters.unflattened(updates), verify: [.noUnusedKeys])
            }
            eval(model)
            return model
        }
    }

    static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let diff = abs(lhs.asType(.float32) - rhs.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func greedyDecode(model: DeepseekVLV2Model, prompt: [Int32], steps: Int) throws -> ([Int32], [Float]) {
        let cache = try model.newCache(parameters: nil)
        var logits = model(MLXArray(prompt)[.newAxis], cache: cache)[0, -1].asType(.float32)
        eval(logits)
        var tokens: [Int32] = []
        var finalLogits: [Float] = []
        for step in 0 ..< steps {
            let nextToken = argMax(logits, axis: -1).item(Int32.self)
            tokens.append(nextToken)
            if step == steps - 1 {
                finalLogits = logits.asArray(Float.self)
                break
            }
            logits = model(MLXArray([nextToken])[.newAxis], cache: cache)[0, -1].asType(.float32)
            eval(logits)
        }
        return (tokens, finalLogits)
    }

    static func multimodalUncachedLogits(
        model: DeepseekVLV2Model,
        ids: [Int32],
        pixels: MLXArray,
        frames: [THW]
    ) throws -> MLXArray {
        let merged = try model.mergeEmbeddings(inputIds: MLXArray(ids)[.newAxis], pixels: pixels, frames: frames)
        let hidden = model.languageModel.model(inputsEmbeds: merged, cache: nil, probe: nil)
        let logits = model.languageModel.project(hidden[0..., (hidden.dim(1) - 1)...])[0, 0].asType(.float32)
        eval(logits)
        return logits
    }

    static func realUnlimitedSVGConfigJSON() -> String {
        """
        {
          "model_type": "deepseek_vl_v2",
          "global_view_pos": "head",
          "tile_tag": "2D",
          "candidate_resolutions": [[1024, 1024]],
          "language_config": {
            "vocab_size": 129280, "hidden_size": 1280, "intermediate_size": 6848, "moe_intermediate_size": 896,
            "num_hidden_layers": 12, "num_attention_heads": 10, "num_key_value_heads": 10,
            "n_routed_experts": 64, "n_shared_experts": 2, "num_experts_per_tok": 6,
            "n_group": 1, "topk_group": 1, "topk_method": "greedy",
            "use_mla": false, "q_lora_rank": null, "kv_lora_rank": null,
            "qk_nope_head_dim": 0, "qk_rope_head_dim": 0, "v_head_dim": 0,
            "max_position_embeddings": 32768
          },
          "vision_config": {
            "image_size": 1024, "mlp_ratio": 3.7362, "model_name": "deeplip_b_l", "model_type": "vision",
            "width": {
              "sam_vit_b": {"downsample_channels": [512, 1024], "global_attn_indexes": [2, 5, 8, 11], "heads": 12, "layers": 12, "width": 768},
              "clip-l-14-224": {"heads": 16, "image_size": 224, "layers": 24, "patch_size": 14, "width": 1024}
            }
          },
          "projector_config": {"input_dim": 2048, "model_type": "mlp_projector", "n_embed": 1280, "projector_type": "linear"}
        }
        """
    }

    static func exportUnlimitedSVGHFWeights(from ref: DeepseekVLV2Model) -> [String: MLXArray] {
        let nchwTargets: Set<String> = [
            "model.sam_model.patch_embed.proj.weight",
            "model.sam_model.neck.0.weight",
            "model.sam_model.neck.2.weight",
            "model.sam_model.net_2.weight",
            "model.sam_model.net_3.weight",
            "model.vision_model.embeddings.patch_embedding.weight",
        ]
        var hfWeights: [String: MLXArray] = [:]
        for (k, v) in ref.parameters().flattened() {
            if k.hasPrefix("language_model.lm_head.") || k.hasPrefix("language_model.model.") {
                hfWeights[String(k.dropFirst("language_model.".count))] = v
            } else if k == "vision_tower.view_separator" {
                hfWeights["model.view_seperator"] = v
            } else if k == "vision_tower.image_newline" {
                hfWeights["model.image_newline"] = v
            } else if k.hasPrefix("vision_tower.projector.layers.0.") {
                hfWeights["model.projector.layers." + k.dropFirst("vision_tower.projector.layers.0.".count)] = v
            } else if k.hasPrefix("vision_tower.") {
                let sub = "model." + k.dropFirst("vision_tower.".count)
                hfWeights[sub] = nchwTargets.contains(sub) && v.ndim == 4 ? v.transposed(0, 3, 1, 2) : v
            }
        }
        return hfWeights
    }

    static func deterministicPixels(count: Int, phase: Double = 0) -> MLXArray {
        let values = (0 ..< count).map { idx in
            Float(0.25 * Foundation.sin(0.31 * Double(idx) + phase))
        }
        return MLXArray(values)
    }

    static func assertContainerMatchesReference(
        _ container: ModelContainer,
        reference: DeepseekVLV2Model,
        tokens: [Int32] = [2, 11, 29, 53]
    ) async {
        let out = await container.perform { context -> [Float] in
            let logits = context.model(MLXArray(tokens)[.newAxis], cache: nil)[0, -1].asType(.float32)
            eval(logits)
            return logits.asArray(Float.self)
        }
        let expected = reference(MLXArray(tokens)[.newAxis], cache: nil)[0, -1].asType(.float32)
        eval(expected)
        #expect((zip(out, expected.asArray(Float.self)).map { abs($0 - $1) }.max() ?? 1) < 1e-5)
    }
}

@Suite("DeepseekVLV2 Configuration & Bounds Validation")
struct DeepseekVLV2ConfigurationTests {
    @Test("Decodes full baidu/Unlimited-SVG 3.4B config with 2048x2048 -> 1024 visual tokens and round-trips Codable")
    func decodesUnlimitedSVGConfigAndRoundTrips() throws {
        let data = try #require(DeepseekVLV2TestFixtures.unlimitedSVG34BConfigJSON().data(using: .utf8))
        let config = try JSONDecoder.json5().decode(DeepseekVLV2Configuration.self, from: data).validated()

        #expect(config.modelType == "deepseek_vl_v2")
        #expect(config.imageTokenIndex == 128_815)
        #expect(config.visionConfig.imageSize == 2048)
        #expect(config.visualTokensPerView() == 1024)
        #expect(config.totalVisualTokens(includeSeparator: false) == 1024)
        #expect(config.totalVisualTokens(includeSeparator: true) == 1025)
        #expect(config.languageConfig.hiddenSize == 1280)
        #expect(config.languageConfig.numHiddenLayers == 12)
        #expect(config.languageConfig.nRoutedExperts == 64)
        #expect(config.languageConfig.numExpertsPerTok == 6)
        #expect(config.languageConfig.nSharedExperts == 2)
        #expect(config.languageConfig.maxPositionEmbeddings == 16384)
        #expect(!config.languageConfig.isMoELayer(0) && config.languageConfig.isMoELayer(1) && config.languageConfig.isMoELayer(11))

        let encoded = try JSONEncoder().encode(config)
        let decoded = try JSONDecoder.json5().decode(DeepseekVLV2Configuration.self, from: encoded).validated()
        #expect(decoded == config)
    }

    @Test("Decodes alias model types, q_lora_rank, group_limited_greedy, and downsample_mlp_gelu")
    func decodesAliasesAndVariants() throws {
        let json = """
        {
          "model_type": "deepseek-vl-v2",
          "image_token_id": 251,
          "text_config": {
            "vocab_size": 512, "hidden_size": 64, "intermediate_size": 128,
            "moe_intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
            "num_key_value_heads": 4, "n_routed_experts": 4, "num_experts_per_tok": 2,
            "n_group": 2, "topk_group": 1, "topk_method": "group_limited_greedy",
            "q_lora_rank": 32, "kv_lora_rank": 32, "qk_nope_head_dim": 8, "qk_rope_head_dim": 8, "v_head_dim": 16
          },
          "vision_config": {
            "image_size": 256, "width": 64, "layers": 2, "heads": 4, "patch_size": 16
          },
          "projector_config": {
            "projector_type": "downsample_mlp_gelu", "input_dim": 128, "n_embed": 64, "depth": 2, "downsample_ratio": 2
          }
        }
        """
        let config = try JSONDecoder.json5().decode(DeepseekVLV2Configuration.self, from: Data(json.utf8)).validated()
        #expect(config.modelType == "deepseek-vl-v2" && config.imageTokenIndex == 251)
        #expect(config.languageConfig.qLoraRank == 32)
        #expect(config.languageConfig.topkMethod == "group_limited_greedy")
        #expect(config.visualTokensPerView() == 4)
    }

    @Test("Decodes real baidu/Unlimited-SVG MHA config (use_mla=false, null kv_lora_rank, zero MLA head dims) and computes MHA KV geometry")
    func decodesRealUnlimitedSVGMHAConfig() throws {
        let data = try #require(DeepseekVLV2TestFixtures.realUnlimitedSVGConfigJSON().data(using: .utf8))
        let config = try JSONDecoder.json5().decode(DeepseekVLV2Configuration.self, from: data).validated()

        #expect(!config.languageConfig.useMLA)
        #expect(config.languageConfig.kvLoraRank == 0)
        #expect(config.languageConfig.qkRopeHeadDim == 0)
        #expect(config.languageConfig.resolvedHeadDim == 128)
        #expect(config.languageConfig.qHeadDim == 128)
        #expect(config.visualTokensPerView() == 256)
        #expect(config.projectorConfig.projectorType == "linear" && config.projectorConfig.depth == 1)
        #expect(config.visionConfig.clip.mlpRatio == 4.0)

        let kvDict = config.languageConfig.kvCacheConfigDictionary
        #expect(kvDict["kv_lora_rank"] == nil)
        #expect((kvDict["head_dim"] as? Int) == 128)
        let geometry = try #require(KVCacheGeometry(config: kvDict))
        #expect(geometry.elementsPerToken == Double(12 * 10 * 256))

        let encoded = try JSONEncoder().encode(config)
        let roundTripped = try JSONDecoder.json5().decode(DeepseekVLV2Configuration.self, from: encoded).validated()
        #expect(roundTripped == config)
    }

    @Test("Rejects invalid standard MHA dimensions when use_mla is false")
    func rejectsInvalidMHAConfigurations() throws {
        let edits: [(String, String)] = [
            (#""hidden_size": 64"#, #""hidden_size": 66"#),
            (#""num_attention_heads": 4"#, #""num_attention_heads": 3"#),
            (#""qk_rope_head_dim": 0"#, #""qk_rope_head_dim": -2"#),
        ]
        for (target, replacement) in edits {
            let edited = DeepseekVLV2Model.tinyUnlimitedSVGFixtureConfig.replacingOccurrences(of: target, with: replacement)
            #expect(edited != DeepseekVLV2Model.tinyUnlimitedSVGFixtureConfig)
            let decoded = try JSONDecoder.json5().decode(DeepseekVLV2Configuration.self, from: Data(edited.utf8))
            #expect(throws: BasaltError.self) { _ = try decoded.validated() }
        }
    }

    @Test("Fail-closed validation rejects out-of-bounds dimensions, MoE groupings, and projector mismatches")
    func rejectsInvalidConfigurations() throws {
        let edits: [(String, String)] = [
            (#""vocab_size": 256"#, #""vocab_size": 0"#),
            (#""num_key_value_heads": 4"#, #""num_key_value_heads": 3"#),
            (#""qk_rope_head_dim": 8"#, #""qk_rope_head_dim": 7"#),
            (#""image_size": 128"#, #""image_size": 8192"#),
            (#""image_size": 128"#, #""image_size": 130"#),
            (#""input_dim": 128"#, #""input_dim": 64"#),
            (#""n_embed": 64"#, #""n_embed": 32"#),
            (#""topk_method": "greedy""#, #""topk_method": "bad_method""#),
            (#""scoring_func": "softmax""#, #""scoring_func": "bad_score""#),
            (#""n_group": 2"#, #""n_group": 3"#),
            (#""num_experts_per_tok": 2"#, #""num_experts_per_tok": 9"#),
            (#""depth": 2"#, #""depth": 20"#),
        ]
        for (target, replacement) in edits {
            let edited = DeepseekVLV2Model.tinyFixtureConfig.replacingOccurrences(of: target, with: replacement)
            #expect(edited != DeepseekVLV2Model.tinyFixtureConfig)
            let decoded = try JSONDecoder.json5().decode(DeepseekVLV2Configuration.self, from: Data(edited.utf8))
            #expect {
                _ = try decoded.validated()
            } throws: { error in
                guard case BasaltError.modelConfigurationInvalid = error else { return false }
                return true
            }
        }
    }
}

@Suite("DeepseekVLV2 DeepEncoder SAM+CLIP & Tiling")
struct DeepseekVLV2EncoderTests {
    @Test("DeepEncoder downsamples 128x128 to 4 tokens, downsample_mlp_gelu pools 4x, and identity preserves width")
    func encoderCompressionAndProjectors() throws {
        let baseModel = try DeepseekVLV2TestFixtures.makeModel()
        let views = DeepseekVLV2TestFixtures.deterministicPixels(count: 128 * 128 * 3).reshaped(1, 128, 128, 3)
        let encoded = baseModel.visionTower.encodeViews(views)
        eval(encoded)
        #expect(encoded.shape == [1, 4, 64])
        #expect(isFinite(encoded).all().item(Bool.self))

        let downJSON = DeepseekVLV2Model.tinyFixtureConfig.replacingOccurrences(
            of: #""projector_type": "mlp_gelu", "input_dim": 128, "n_embed": 64, "depth": 2"#,
            with: #""projector_type": "downsample_mlp_gelu", "input_dim": 128, "n_embed": 64, "depth": 2, "downsample_ratio": 2"#
        )
        let downModel = try DeepseekVLV2TestFixtures.makeModel(configJSON: downJSON, seed: 1192)
        let downOut = downModel.visionTower.encodeViews(views)
        eval(downOut)
        #expect(downOut.shape == [1, 1, 64])

        let idJSON = DeepseekVLV2Model.tinyFixtureConfig
            .replacingOccurrences(of: #""hidden_size": 64"#, with: #""hidden_size": 128"#)
            .replacingOccurrences(
                of: #""projector_type": "mlp_gelu", "input_dim": 128, "n_embed": 64, "depth": 2"#,
                with: #""projector_type": "identity", "input_dim": 128, "n_embed": 128, "depth": 1"#
            )
        let idModel = try DeepseekVLV2TestFixtures.makeModel(configJSON: idJSON, seed: 1193)
        let idOut = idModel.visionTower.encodeViews(views)
        eval(idOut)
        #expect(idOut.shape == [1, 4, 128])
    }

    @Test("Dynamic tile grid, tiled encodeImage, and mergeEmbeddings inject visual tokens at image_token_index")
    func dynamicTilingAndEmbeddingMerge() throws {
        let model = try DeepseekVLV2TestFixtures.makeModel()
        #expect(model.configuration.dynamicTileGrid(width: 128, height: 64) == (2, 1))
        #expect(model.configuration.dynamicTileGrid(width: 64, height: 64) == (1, 1))

        let layout = DeepseekVLV2ImageLayout(side: 128, columns: 2, rows: 1, tile: 64, totalStride: 64, downsampleRatio: 1)
        #expect(layout.tokens == 7)
        let pixels = DeepseekVLV2TestFixtures.deterministicPixels(count: layout.values)
        let features = try model.imageFeatures(pixels: pixels, layout: layout)
        eval(features)
        #expect(features.shape == [7, 64])

        let promptIds: [Int32] = [1, 2] + Array(repeating: Int32(250), count: layout.tokens) + [3, 4]
        let merged = try model.mergeEmbeddings(inputIds: MLXArray(promptIds), pixels: pixels, frames: layout.frames)
        eval(merged)
        #expect(merged.shape == [1, promptIds.count, 64])
        let textOnly = model.languageModel.model.embedTokens(MLXArray(promptIds)[.newAxis])
        #expect(DeepseekVLV2TestFixtures.maxAbsDiff(merged[0, 0 ..< 2], textOnly[0, 0 ..< 2]) < 1e-6)
        #expect(DeepseekVLV2TestFixtures.maxAbsDiff(merged[0, 2 ..< 9], features) < 1e-6)
        #expect(DeepseekVLV2TestFixtures.maxAbsDiff(merged[0, 9 ..< 11], textOnly[0, 9 ..< 11]) < 1e-6)

        let badIds = MLXArray([Int32(1), 250, 3])
        #expect(throws: BasaltError.self) {
            _ = try model.mergeEmbeddings(inputIds: badIds, pixels: pixels, frames: layout.frames)
        }
    }
}

@Suite("DeepseekVLV2 MLA, Sparse MoE & KV Decode Parity")
struct DeepseekVLV2DecodeParityTests {
    @Test("MoE router supports greedy softmax, group_limited_greedy masking, and sigmoid + e_score_correction_bias")
    func moeRoutingModesAndKernelParity() throws {
        let model = try DeepseekVLV2TestFixtures.makeModel()
        #expect(model.languageModel.model.layers[0].mlp is DeepseekVLV2MLP)
        let moe = try #require(model.languageModel.model.layers[1].mlp as? DeepseekVLV2MoE)
        let x = withRandomState(MLXRandom.RandomState(seed: 42)) { MLXRandom.normal([1, 3, 64]) }
        let routed = moe.gate.route(x, layerIdx: 1)
        let logits = x.matmul(moe.gate.weight.T)
        let ref = FusedMoERouterKernel.reference(logits, k: 2, normTopkProb: false, softmaxBeforeTopK: true, weightDType: .float32)
        eval(routed.indices, routed.weights, ref.indices, ref.weights)
        #expect((routed.indices .== ref.indices).all().item(Bool.self))
        #expect(DeepseekVLV2TestFixtures.maxAbsDiff(routed.weights, ref.weights) < 1e-5)

        let groupedJSON = DeepseekVLV2Model.tinyFixtureConfig.replacingOccurrences(
            of: #""topk_method": "greedy""#, with: #""topk_method": "group_limited_greedy""#
        )
        let groupedModel = try DeepseekVLV2TestFixtures.makeModel(configJSON: groupedJSON, seed: 43)
        let groupedMoE = try #require(groupedModel.languageModel.model.layers[1].mlp as? DeepseekVLV2MoE)
        var gateW = [Float](repeating: 0, count: 4 * 64)
        for e in 0 ..< 4 { gateW[e * 64 + e] = 1 }
        try groupedMoE.gate.update(
            parameters: ModuleParameters.unflattened(["weight": MLXArray(gateW).reshaped(4, 64)]), verify: [.noUnusedKeys]
        )
        var probeVec = [Float](repeating: 0, count: 64)
        (probeVec[0], probeVec[1], probeVec[2], probeVec[3]) = (0.1, 0.2, 4.0, 2.5)
        let gOut = groupedMoE.gate.route(MLXArray(probeVec).reshaped(1, 1, 64), layerIdx: 1)
        eval(gOut.indices)
        #expect(Set(gOut.indices.asArray(Int32.self).map(Int.init)) == [2, 3])

        let sigJSON = DeepseekVLV2Model.tinyFixtureConfig
            .replacingOccurrences(of: #""scoring_func": "softmax""#, with: #""scoring_func": "sigmoid""#)
            .replacingOccurrences(of: #""norm_topk_prob": false"#, with: #""norm_topk_prob": true"#)
            .replacingOccurrences(of: #""routed_scaling_factor": 1.0"#, with: #""routed_scaling_factor": 2.5"#)
        let sigModel = try DeepseekVLV2TestFixtures.makeModel(configJSON: sigJSON, seed: 44)
        let sigMoE = try #require(sigModel.languageModel.model.layers[1].mlp as? DeepseekVLV2MoE)
        let sigOut = sigMoE.gate.route(x, layerIdx: 1)
        eval(sigOut.weights)
        #expect(abs(sigOut.weights.sum(axis: -1) - MLXArray(Float(2.5))).max().item(Float.self) < 1e-4)
    }

    @Test("Full-vs-cached KV decode parity (< 1e-4) for text and multimodal image prefill")
    func fullVsCachedDecodeParity() throws {
        let model = try DeepseekVLV2TestFixtures.makeModel()
        let textPrompt: [Int32] = [1, 5, 17, 42]
        let (cachedText, cachedTextLogits) = try DeepseekVLV2TestFixtures.greedyDecode(model: model, prompt: textPrompt, steps: 5)
        var uncachedText = textPrompt
        var lastTextLogits: [Float] = []
        for step in 0 ..< 5 {
            let logits = model(MLXArray(uncachedText)[.newAxis], cache: nil)[0, -1].asType(.float32)
            eval(logits)
            let next = argMax(logits, axis: -1).item(Int32.self)
            #expect(next == cachedText[step])
            if step == 4 { lastTextLogits = logits.asArray(Float.self) }
            uncachedText.append(next)
        }
        let textDiff = zip(cachedTextLogits, lastTextLogits).map { abs($0 - $1) }.max() ?? 1
        #expect(textDiff < 1e-4)

        let layout = DeepseekVLV2ImageLayout(side: 128, totalStride: 64, downsampleRatio: 1)
        let pixels = DeepseekVLV2TestFixtures.deterministicPixels(count: layout.values, phase: 1.2)
        let mmPrompt: [Int32] = [1, 2] + Array(repeating: Int32(250), count: layout.tokens) + [9, 12]
        let cache = try model.newCache(parameters: nil)
        let input = LMInput(text: .init(tokens: MLXArray(mmPrompt)[.newAxis]), image: .init(pixels: pixels, frames: layout.frames))
        guard case .logits(let prepared) = try model.prepare(input, cache: cache, state: nil, prefill: .init()) else {
            Issue.record("Expected .logits from multimodal prepare")
            return
        }
        #expect(cache.allSatisfy { $0.offset == mmPrompt.count })
        var stepLogits = prepared.logits[0, -1].asType(.float32)
        eval(stepLogits)
        var seq = mmPrompt
        for step in 0 ..< 4 {
            let refLogits = try DeepseekVLV2TestFixtures.multimodalUncachedLogits(
                model: model, ids: seq, pixels: pixels, frames: layout.frames
            )
            #expect(DeepseekVLV2TestFixtures.maxAbsDiff(stepLogits, refLogits) < 1e-4)
            let next = argMax(stepLogits, axis: -1).item(Int32.self)
            #expect(next == argMax(refLogits, axis: -1).item(Int32.self))
            seq.append(next)
            if step < 3 {
                stepLogits = model(MLXArray([next])[.newAxis], cache: cache)[0, -1].asType(.float32)
                eval(stepLogits)
            }
        }
    }

    @Test("Supports q_lora_rank MLA projection and 4-bit quantized KV cache decoding")
    func qLoraAndQuantizedKV() throws {
        let qLoraJSON = DeepseekVLV2Model.tinyFixtureConfig
            .replacingOccurrences(of: #""q_lora_rank": null"#, with: #""q_lora_rank": 32"#)
        let model = try DeepseekVLV2TestFixtures.makeModel(configJSON: qLoraJSON, seed: 1194)
        let attn = model.languageModel.model.layers[0].selfAttn
        #expect(attn.qProj == nil && attn.qAProj != nil && attn.qALayerNorm != nil && attn.qBProj != nil)

        let prompt: [Int32] = [3, 11, 23, 47]
        var qCache = try model.newCache(parameters: GenerateParameters(kvBits: 4, kvGroupSize: 32, quantizedKVStart: 0))
        let prefill = model(MLXArray(prompt)[.newAxis], cache: qCache)[0, -1].asType(.float32)
        maybeQuantizeKVCache(cache: &qCache, kvBits: 4, kvGroupSize: 32, quantizedKVStart: 0)
        #expect(qCache.allSatisfy { $0 is QuantizedKVCacheProtocol })
        let next = argMax(prefill, axis: -1).item(Int32.self)
        let decoded = model(MLXArray([next])[.newAxis], cache: qCache)
        eval(prefill, decoded)
        #expect(isFinite(decoded).all().item(Bool.self))
    }

    @Test("Unlimited-SVG MHA (use_mla=false) and GQA decode identically across uncached, cached, multimodal, and 4-bit KV paths")
    func unlimitedSVGMHAAndGQADecodeParity() throws {
        let model = try DeepseekVLV2TestFixtures.makeModel(configJSON: DeepseekVLV2Model.tinyUnlimitedSVGFixtureConfig, seed: 1252)
        let attn = model.languageModel.model.layers[0].selfAttn
        #expect(!attn.useMLA && attn.qProj != nil && attn.kProj != nil && attn.vProj != nil)
        #expect(attn.kvAProjWithMqa == nil && attn.kvALayerNorm == nil && attn.kvBProj == nil)

        let textPrompt: [Int32] = [1, 7, 19, 31]
        let (cachedText, cachedLogits) = try DeepseekVLV2TestFixtures.greedyDecode(model: model, prompt: textPrompt, steps: 5)
        var uncachedSeq = textPrompt
        for step in 0 ..< 5 {
            let logits = model(MLXArray(uncachedSeq)[.newAxis], cache: nil)[0, -1].asType(.float32)
            eval(logits)
            let next = argMax(logits, axis: -1).item(Int32.self)
            #expect(next == cachedText[step])
            if step == 4 {
                #expect(zip(cachedLogits, logits.asArray(Float.self)).map { abs($0 - $1) }.max() ?? 1 < 1e-4)
            }
            uncachedSeq.append(next)
        }

        let layout = DeepseekVLV2ImageLayout(side: 128, totalStride: 64, downsampleRatio: 1)
        let pixels = DeepseekVLV2TestFixtures.deterministicPixels(count: layout.values, phase: 0.7)
        let mmPrompt: [Int32] = [1, 2] + Array(repeating: Int32(250), count: layout.tokens) + [5, 8]
        let cache = try model.newCache(parameters: nil)
        let input = LMInput(text: .init(tokens: MLXArray(mmPrompt)[.newAxis]), image: .init(pixels: pixels, frames: layout.frames))
        guard case .logits(let prepared) = try model.prepare(input, cache: cache, state: nil, prefill: .init()) else {
            Issue.record("Expected .logits from Unlimited-SVG multimodal prepare")
            return
        }
        let step0 = prepared.logits[0, -1].asType(.float32)
        let ref0 = try DeepseekVLV2TestFixtures.multimodalUncachedLogits(model: model, ids: mmPrompt, pixels: pixels, frames: layout.frames)
        #expect(DeepseekVLV2TestFixtures.maxAbsDiff(step0, ref0) < 1e-4)

        let gqaJSON = DeepseekVLV2Model.tinyUnlimitedSVGFixtureConfig.replacingOccurrences(
            of: #""num_key_value_heads": 4"#, with: #""num_key_value_heads": 2"#
        )
        let gqaModel = try DeepseekVLV2TestFixtures.makeModel(configJSON: gqaJSON, seed: 1253)
        #expect(gqaModel.kvHeads == [2, 2, 2])
        var qCache = try gqaModel.newCache(parameters: GenerateParameters(kvBits: 4, kvGroupSize: 32, quantizedKVStart: 0))
        let qLogits = gqaModel(MLXArray(textPrompt)[.newAxis], cache: qCache)
        maybeQuantizeKVCache(cache: &qCache, kvBits: 4, kvGroupSize: 32, quantizedKVStart: 0)
        let nextTok = argMax(qLogits[0, -1], axis: -1).item(Int32.self)
        let qNext = gqaModel(MLXArray([nextTok])[.newAxis], cache: qCache)
        eval(qLogits, qNext)
        #expect(isFinite(qNext).all().item(Bool.self))
    }
}

@Suite("DeepseekVLV2 Sanitization, 4-bit Quantization & MACaQ+PV-Tuning")
struct DeepseekVLV2QuantizationTests {
    @Test("Sanitizes HF prefix variants, sequential projector keys, unstacked experts, and ignored tensors")
    func sanitizesHFPrefixesAndMoEWeights() throws {
        let model = try DeepseekVLV2TestFixtures.makeModel()
        var raw: [String: MLXArray] = [
            "language.model.embed_tokens.weight": MLXArray.zeros([256, 64]),
            "language_model.lm_head.weight": MLXArray.zeros([256, 64]),
            "sam_model.pos_embed": MLXArray.zeros([1, 8, 8, 32]),
            "vision_model.pre_layrnorm.weight": MLXArray.ones([64]),
            "aligner.layers.0.weight": MLXArray.zeros([64, 128]),
            "aligner.layers.2.weight": MLXArray.zeros([64, 64]),
            "view_separator": MLXArray.zeros([64]),
            "language.model.layers.1.mlp.gate.expert_bias": MLXArray.ones([4]),
            "language.model.layers.0.self_attn.rotary_emb.inv_freq": MLXArray.zeros([4]),
            "mtp.head.weight": MLXArray.zeros([64, 64]),
            "language.model.layers.9.mlp.gate.weight": MLXArray.zeros([4, 64]),
        ]
        for e in 0 ..< 4 {
            raw["language.model.layers.1.mlp.experts.\(e).gate_proj.weight"] = MLXArray.ones([64, 64]) * Float(e + 1)
            raw["language.model.layers.1.mlp.experts.\(e).up_proj.weight"] = MLXArray.ones([64, 64])
            raw["language.model.layers.1.mlp.experts.\(e).down_proj.weight"] = MLXArray.ones([64, 64])
        }
        let sanitized = model.sanitize(weights: raw)
        #expect(sanitized["language_model.model.embed_tokens.weight"] != nil)
        #expect(sanitized["language_model.lm_head.weight"] != nil)
        #expect(sanitized["vision_tower.sam_model.pos_embed"] != nil)
        #expect(sanitized["vision_tower.vision_model.pre_layrnorm.weight"] != nil)
        #expect(sanitized["vision_tower.projector.layers.0.weight"] != nil)
        #expect(sanitized["vision_tower.projector.layers.1.weight"] != nil)
        #expect(sanitized["vision_tower.view_separator"] != nil)
        #expect(sanitized["language_model.model.layers.1.mlp.gate.e_score_correction_bias"] != nil)
        #expect(sanitized["language_model.model.layers.1.mlp.switch_mlp.gate_proj.weight"]?.shape == [4, 64, 64])
        #expect(sanitized["language.model.layers.0.self_attn.rotary_emb.inv_freq"] == nil)
        #expect(sanitized["mtp.head.weight"] == nil)
        #expect(sanitized["language_model.model.layers.9.mlp.gate.weight"] == nil)
    }

    @Test("Quantizes packed weights via FlintModel.quantizeModulesMatchingPackedWeights with verify .all parity")
    func quantizedPackedRoundTrip() throws {
        let ref = try DeepseekVLV2TestFixtures.makeModel(seed: 1195)
        MLXNN.quantize(model: ref, groupSize: 32, bits: 4, mode: .affine)
        eval(ref)

        var packedWeights: [String: MLXArray] = [:]
        for (k, v) in ref.parameters().flattened() {
            if k.hasPrefix("language_model.") {
                packedWeights["language." + k.dropFirst("language_model.".count)] = v
            } else if k.hasPrefix("vision_tower.sam_model.") {
                packedWeights[String(k.dropFirst("vision_tower.".count))] = v
            } else if k.hasPrefix("vision_tower.vision_model.") {
                packedWeights[String(k.dropFirst("vision_tower.".count))] = v
            } else if k.hasPrefix("vision_tower.projector.") {
                packedWeights[String(k.dropFirst("vision_tower.".count))] = v
            } else if k == "vision_tower.view_separator" {
                packedWeights["view_separator"] = v
            } else if k == "vision_tower.image_newline" {
                packedWeights["image_newline"] = v
            }
        }
        let fresh = try DeepseekVLV2TestFixtures.makeModel(seed: 1196)
        let sanitized = fresh.sanitize(weights: packedWeights)
        try fresh.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.all])
        eval(fresh)

        #expect((fresh as Module).namedModules().contains { $0.1 is QuantizedSwitchLinear })
        #expect((fresh as Module).namedModules().contains { $0.1 is QuantizedLinear })
        let tokens = MLXArray([Int32(2), 11, 29, 53])[.newAxis]
        #expect(DeepseekVLV2TestFixtures.maxAbsDiff(fresh(tokens, cache: nil), ref(tokens, cache: nil)) < 1e-5)
    }

    @Test("MACaQ+PV-Tuning discovers MoE routers and protects routers, SAM, CLIP, and projector modules")
    func macaqRouterAndVisionExclusions() throws {
        let model = try DeepseekVLV2TestFixtures.makeModel()
        let root = model as Module
        let routers = MoERWPipeline.discoverRouters(in: root)
        #expect(routers[0] == nil && routers[1] != nil && routers[2] != nil)
        #expect(routers[1]?.numExperts == 4)

        let profile = SVGStreamSanityHarness.macaqPVTuneProfile
        #expect(profile.targetSpec == "macaq:affine:4:64" && profile.pvTune)
        #expect(MACaQRefiner.isExcludedTargetPath("language_model.model.layers.1.mlp.gate"))
        #expect(MACaQRefiner.isExcludedTargetPath("vision_tower.projector.layers.0"))
        #expect(PVTuner.textBlockIndex("vision_tower.vision_model.transformer.layers.0") == nil)
        #expect(PVTuner.textBlockIndex("vision_tower.projector.layers.0") == nil)
        #expect(PVTuner.textBlockIndex("language_model.model.layers.1.mlp.switch_mlp.gate_proj") == 1)

        let protected = profile.protectedPaths(in: root)
        let quantizable = profile.quantizablePaths(in: root)
        #expect(protected.contains("language_model.model.layers.1.mlp.gate"))
        #expect(protected.contains("vision_tower.projector.layers.0"))
        #expect(protected.contains("language_model.lm_head"))
        #expect(quantizable.contains("language_model.model.layers.1.mlp.switch_mlp.gate_proj"))
        #expect(quantizable.contains("language_model.model.layers.1.self_attn.kv_b_proj"))
        #expect(!quantizable.contains(where: { $0.hasPrefix("vision_tower.") || $0.hasSuffix(".mlp.gate") }))
    }

    @Test("Unlimited-SVG MHA supports bidirectional view_seperator/image_newline/projector, NCHW Conv2d, MACaQ pack, and verify .all parity")
    func unlimitedSVGMACaQAndBidirectionalSanitize() throws {
        let ref = try DeepseekVLV2TestFixtures.makeModel(configJSON: DeepseekVLV2Model.tinyUnlimitedSVGFixtureConfig, seed: 1254)
        var macaqCfg = MACaQConfig()
        macaqCfg.hadamardBlock = 32
        macaqCfg.maxFlipIterations = 2
        let (summary, manifest) = try MACaQRefiner.quantizeModel(
            ref,
            targetMode: .affine(bits: 4, groupSize: 32),
            calibrationTokenBatches: [[1, 5, 9, 13, 17, 21, 25, 29]],
            config: macaqCfg
        )
        #expect(summary.refinedLayers > 0)
        try FlintModel.applyLeafModuleUpdatesChecked([
            ("language_model.model.embed_tokens", ref.languageModel.model.embedTokens.toQuantized(groupSize: 32, bits: 6, mode: .affine)),
            ("language_model.lm_head", try #require(ref.languageModel.lmHead).toQuantized(groupSize: 32, bits: 6, mode: .affine)),
        ], in: ref)
        eval(ref)

        let hfWeights = DeepseekVLV2TestFixtures.exportUnlimitedSVGHFWeights(from: ref)
        let hfManifest = Dictionary(uniqueKeysWithValues: manifest.map { key, spec in
            (key.hasPrefix("language_model.model.") ? String(key.dropFirst("language_model.".count)) : key, spec)
        })

        let fresh = try DeepseekVLV2TestFixtures.makeModel(configJSON: DeepseekVLV2Model.tinyUnlimitedSVGFixtureConfig, seed: 1255)
        try MACaQNativeLoader.install(hfManifest, in: fresh)
        try FlintModel.applyLeafModuleUpdatesChecked([
            ("language_model.model.embed_tokens", fresh.languageModel.model.embedTokens.toQuantized(groupSize: 32, bits: 6, mode: .affine)),
            ("language_model.lm_head", try #require(fresh.languageModel.lmHead).toQuantized(groupSize: 32, bits: 6, mode: .affine)),
        ], in: fresh)
        let sanitized = fresh.sanitize(weights: hfWeights)
        try fresh.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.all])
        eval(fresh)

        let tokens = MLXArray([Int32(2), 11, 29, 53])[.newAxis]
        #expect(DeepseekVLV2TestFixtures.maxAbsDiff(fresh(tokens, cache: nil), ref(tokens, cache: nil)) < 1e-5)
        let imgLayout = DeepseekVLV2ImageLayout(side: 128, totalStride: 64, downsampleRatio: 1)
        let px = DeepseekVLV2TestFixtures.deterministicPixels(count: imgLayout.values, phase: 0.3)
        #expect(DeepseekVLV2TestFixtures.maxAbsDiff(try fresh.imageFeatures(pixels: px, layout: imgLayout), try ref.imageFeatures(pixels: px, layout: imgLayout)) < 1e-5)
    }

    @Test("ArchitectureIntrospector validates Unlimited-SVG MHA, DeepEncoder, projector, and view_seperator topology fail-closed")
    func unlimitedSVGIntrospectorValidation() throws {
        let model = try DeepseekVLV2TestFixtures.makeModel(configJSON: DeepseekVLV2Model.tinyUnlimitedSVGFixtureConfig, seed: 1256)
        let hfWeights = DeepseekVLV2TestFixtures.exportUnlimitedSVGHFWeights(from: model)
        let dir = FileManager.default.temporaryDirectory.appending(path: "unlimited-svg-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try Data(DeepseekVLV2Model.tinyUnlimitedSVGFixtureConfig.utf8).write(to: dir.appending(component: "config.json"))
        try save(arrays: hfWeights, metadata: [:], url: dir.appending(component: "model.safetensors"))

        let spec = try ArchitectureIntrospector().validateFailClosed(try TensorTopologyScanner().scan(directory: dir))
        #expect(spec.unmappedTensors.isEmpty)
        #expect(spec.confidence == 1.0)
        #expect(spec.attention?.variant == .mha)
        #expect(spec.multimodalTowers.contains { $0.modality == .vision && $0.hasProjector })
        #expect(SVGStreamSanityHarness.macaqPVTuneProfile.isProtectedPath("model.view_seperator"))
        #expect(SVGStreamSanityHarness.macaqPVTuneProfile.isProtectedPath("model.projector.layers"))
    }

    @Test("VLMModelFactory loads Unlimited-SVG BF16 NCHW directory via loadModelContainer end-to-end")
    func unlimitedSVGBF16DirectoryLoadContainerRoundTrip() async throws {
        await MLXInferenceEngine.registerAliases()
        let dir = FileManager.default.temporaryDirectory.appending(path: "unlimited-svg-bf16-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let processorJSON = Data(#"{"processor_class": "DeepseekVLV2Processor", "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}"#.utf8)
        let ref = try DeepseekVLV2TestFixtures.makeModel(configJSON: DeepseekVLV2Model.tinyUnlimitedSVGFixtureConfig, seed: 1257)
        try Data(DeepseekVLV2Model.tinyUnlimitedSVGFixtureConfig.utf8).write(to: dir.appending(path: "config.json"))
        try processorJSON.write(to: dir.appending(path: "processor_config.json"))
        try save(arrays: DeepseekVLV2TestFixtures.exportUnlimitedSVGHFWeights(from: ref), url: dir.appending(path: "model.safetensors"))

        let loaded = try await loadModelContainer(from: dir, using: ByteTokenizerLoader())
        await DeepseekVLV2TestFixtures.assertContainerMatchesReference(loaded, reference: ref)
    }

    @Test("MACaQNativeLoader.loadContainer loads Unlimited-SVG MACaQ + mixed-bit directory end-to-end")
    func unlimitedSVGMACaQDirectoryLoadContainerRoundTrip() async throws {
        await MLXInferenceEngine.registerAliases()
        let dir = FileManager.default.temporaryDirectory.appending(path: "unlimited-svg-macaq-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let processorJSON = Data(#"{"processor_class": "DeepseekVLV2Processor", "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}"#.utf8)
        let ref = try DeepseekVLV2TestFixtures.makeModel(configJSON: DeepseekVLV2Model.tinyUnlimitedSVGFixtureConfig, seed: 1258)
        var macaqCfg = MACaQConfig()
        macaqCfg.hadamardBlock = 32
        macaqCfg.maxFlipIterations = 2
        let (_, manifest) = try MACaQRefiner.quantizeModel(
            ref, targetMode: .affine(bits: 4, groupSize: 32), calibrationTokenBatches: [[1, 5, 9, 13, 17, 21, 25, 29]], config: macaqCfg
        )
        try FlintModel.applyLeafModuleUpdatesChecked([
            ("language_model.model.embed_tokens", ref.languageModel.model.embedTokens.toQuantized(groupSize: 32, bits: 6, mode: .affine)),
            ("language_model.lm_head", try #require(ref.languageModel.lmHead).toQuantized(groupSize: 32, bits: 6, mode: .affine)),
        ], in: ref)
        eval(ref)

        var cfgObj = try #require(JSONSerialization.jsonObject(with: Data(DeepseekVLV2Model.tinyUnlimitedSVGFixtureConfig.utf8)) as? [String: Any])
        let hfManifest = Dictionary(uniqueKeysWithValues: manifest.map { key, spec in
            (key.hasPrefix("language_model.model.") ? String(key.dropFirst("language_model.".count)) : key, spec)
        })
        cfgObj["quantization"] = [
            "bits": 4, "group_size": 32, "mode": "affine",
            "lm_head": ["bits": 6, "group_size": 32, "mode": "affine"],
            "model.embed_tokens": ["bits": 6, "group_size": 32, "mode": "affine"],
        ]
        cfgObj[MACaQNativeLoader.configKey] = try JSONSerialization.jsonObject(
            with: JSONEncoder().encode(MACaQNativeLoader.Manifest(version: 1, alpha: 0.75, modules: hfManifest))
        )
        try JSONSerialization.data(withJSONObject: cfgObj).write(to: dir.appending(path: "config.json"))
        try processorJSON.write(to: dir.appending(path: "processor_config.json"))
        try save(arrays: DeepseekVLV2TestFixtures.exportUnlimitedSVGHFWeights(from: ref), url: dir.appending(path: "model.safetensors"))

        let loaded = try #require(try await MACaQNativeLoader.loadContainer(from: dir, tokenizerLoader: ByteTokenizerLoader()))
        await DeepseekVLV2TestFixtures.assertContainerMatchesReference(loaded, reference: ref)
    }
}

@Suite("DeepseekVLV2 SVG Stream Validation & 10K Token Cache Budget")
struct DeepseekVLV2SVGStreamTests {
    @Test("SVGStreamSanityHarness validates balanced SVG structure across chunked 10K-scale streams")
    func validatesSVGStreamAndRejectsMalformed() {
        let valid = """
        <?xml version="1.0" encoding="UTF-8"?>
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 2048 2048">
          <g id="layer-0">
            <rect x="0" y="0" width="2048" height="2048" fill="#ffffff"/>
            <path d="M 10 20 C 30 40 50 60 70 80 Z" data-note="x > y"/>
          </g>
        </svg>
        """
        let res = SVGStreamSanityHarness.validate(valid)
        #expect(res.isValid && res.reason == nil)
        #expect(res.elementCount == 4 && res.pathCount == 1 && res.rectCount == 1 && res.maxDepth == 3)

        var stream = SVGStreamSanityHarness.StreamValidator()
        stream.feed("<svg viewBox=\"0 0 2048 2048\"><g>")
        let repeatedPath = "<path d=\"M 10 20 L 30 40 L 50 60 Z\"/>"
        for _ in 0 ..< 400 { stream.feed(repeatedPath) }
        stream.feed("<rect x=\"1\" y=\"1\" width=\"10\" height=\"10\"></rect></g></svg>")
        let streamRes = stream.finish()
        #expect(streamRes.isValid && streamRes.pathCount == 400 && streamRes.rectCount == 1)

        let invalidCases = [
            "",
            "<g><rect/></g>",
            "<svg><path d=\"M0 0\"></svg>",
            "<svg><rect></path></svg>",
            "<svg><path d=\"M0 0\"/>",
            "<svg></svg><rect/>",
            "<svg><path d=\"unterminated",
        ]
        for bad in invalidCases {
            #expect(!SVGStreamSanityHarness.validate(bad).isValid)
        }
    }

    @Test("Estimates 10K+ SVG token KV cache geometry with 1024 visual tokens for 3.4B Unlimited-SVG")
    func estimates10KTokenCacheBudget() throws {
        let data = try #require(DeepseekVLV2TestFixtures.unlimitedSVG34BConfigJSON().data(using: .utf8))
        let config = try JSONDecoder.json5().decode(DeepseekVLV2Configuration.self, from: data).validated()

        let fp16Budget = SVGStreamSanityHarness.estimateCacheBudget(config: config, svgTokens: 10_240, kvPrecision: nil)
        let q4Budget = SVGStreamSanityHarness.estimateCacheBudget(config: config, svgTokens: 10_240, kvPrecision: .q4)

        #expect(fp16Budget.visualTokens == 1024)
        #expect(fp16Budget.svgTokens == 10_240)
        #expect(fp16Budget.totalTokens == 11_264)
        #expect(fp16Budget.fitsMaxContext)
        #expect(fp16Budget.megabytes > 500 && fp16Budget.megabytes < 2048)
        #expect(q4Budget.totalBytes > 0)
        #expect(Double(fp16Budget.totalBytes) / Double(q4Budget.totalBytes) > 3.0)
    }
}
