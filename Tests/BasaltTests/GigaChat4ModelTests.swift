import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum GigaChat4Fixtures {
    static let tokens: [Int32] = [5, 19, 42, 7, 88, 13, 64, 21, 9, 31, 200, 3, 3, 150, 77, 12, 44, 101, 6, 250]

    static let full37BConfigJSON = """
        {"model_type": "gigachat4", "vocab_size": 131072, "hidden_size": 2560, "num_hidden_layers": 32,
         "intermediate_size": 10240, "num_attention_heads": 20, "num_key_value_heads": 20,
         "kv_lora_rank": 512, "q_lora_rank": 1536, "qk_nope_head_dim": 128, "qk_rope_head_dim": 64, "v_head_dim": 128,
         "linear_attention_type": "gated_delta", "linear_num_key_heads": 20, "linear_num_value_heads": 20,
         "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
         "full_attention_layers": [3, 7, 11, 15, 19, 23, 27, 31], "attention_gate": true,
         "n_routed_experts": 192, "num_experts_per_tok": 8, "n_shared_experts": 1, "moe_intermediate_size": 768,
         "first_k_dense_replace": 1, "scoring_func": "softmax", "norm_topk_prob": true,
         "max_position_embeddings": 1048576, "rms_norm_eps": 1e-6, "rope_theta": 1000000.0,
         "tie_word_embeddings": false,
         "dflash_config": {"num_draft_layers": 5, "block_size": 16, "target_layer_ids": [3, 15, 31]},
         "quantization": {"bits": 4, "group_size": 64, "mode": "affine"}}
        """

    static func makeModel(_ json: String = GigaChat4Model.tinyFixtureConfig, seed: UInt64 = 894) throws -> GigaChat4Model {
        try withRandomState(MLXRandom.RandomState(seed: seed)) {
            let model = try GigaChat4Model(configurationData: Data(json.utf8))
            var updates: [(String, MLXArray)] = []
            for (name, arr) in model.parameters().flattened() {
                if name.hasSuffix(".mlp.gate.weight") {
                    updates.append((name, MLXRandom.normal(arr.shape, dtype: .float32) * Float(0.25)))
                } else if name.hasSuffix(".mlp.gate.e_score_correction_bias") {
                    updates.append((name, MLXRandom.uniform(low: -0.25, high: 0.25, arr.shape, dtype: .float32)))
                }
            }
            if !updates.isEmpty {
                try model.update(parameters: ModuleParameters.unflattened(updates), verify: [.noUnusedKeys])
            }
            try model.prepare()
            eval(model)
            return model
        }
    }

    static func makeDeepseekV1HeadDim32(seed: UInt64 = 896) throws -> DeepseekV1Model {
        let json = TinyModel.Family.deepseekV1.config.replacingOccurrences(of: "\"head_dim\": 16", with: "\"head_dim\": 32")
        return try withRandomState(MLXRandom.RandomState(seed: seed)) {
            let cfg = try JSONDecoder.json5().decode(DeepseekV1Configuration.self, from: Data(json.utf8))
            let model = DeepseekV1Model(cfg)
            let gateWeights = model.parameters().flattened().compactMap { key, arr -> (String, MLXArray)? in
                key.hasSuffix(".gate.weight") ? (key, MLXRandom.normal(arr.shape, dtype: .float32) * Float(0.25)) : nil
            }
            if !gateWeights.isEmpty {
                try model.update(parameters: ModuleParameters.unflattened(gateWeights), verify: [.noUnusedKeys])
            }
            try model.prepare()
            eval(model)
            return model
        }
    }

    static func saveFixtureDirectory(config: String = GigaChat4Model.tinyFixtureConfig, model: GigaChat4Model) throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("gigachat4-fixture-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try Data(config.utf8).write(to: directory.appendingPathComponent("config.json"))
        try save(arrays: Dictionary(uniqueKeysWithValues: model.parameters().flattened()), url: directory.appendingPathComponent("model.safetensors"))
        return directory
    }

    static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let diff = abs(lhs.asType(.float32) - rhs.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func greedyDecode(_ model: any LanguageModel, prompt: [Int32], steps: Int) throws -> ([Int32], [Float]) {
        let cache = try model.newCache(parameters: nil)
        var logits = model(MLXArray(prompt)[.newAxis], cache: cache)[0, -1].asType(.float32)
        eval(logits)
        var outTokens: [Int32] = []
        var finalLogits: [Float] = []
        for step in 0 ..< steps {
            let next = argMax(logits, axis: -1).item(Int32.self)
            outTokens.append(next)
            if step == steps - 1 {
                finalLogits = logits.asArray(Float.self)
                break
            }
            logits = model(MLXArray([next])[.newAxis], cache: cache)[0, -1].asType(.float32)
            eval(logits)
        }
        return (outTokens, finalLogits)
    }

    static func cpuSoftmaxTopK(_ row: [Float], k: Int, norm: Bool) -> ([Int], [Float]) {
        let m = row.max() ?? 0
        let exps = row.map { exp(Double($0 - m)) }
        let sumExp = exps.reduce(0, +)
        let probs = exps.map { $0 / sumExp }
        let sorted = probs.enumerated().sorted { $0.element != $1.element ? $0.element > $1.element : $0.offset < $1.offset }
        let top = Array(sorted.prefix(k))
        let wSum = norm ? top.reduce(0.0) { $0 + $1.element } : 1.0
        return (top.map(\.offset), top.map { Float($0.element / max(wSum, 1e-20)) })
    }
}

@Suite("GigaChat4-37B-A4B (gigachat4) configuration, validation, and 24 GB footprint (#894)", .serialized)
struct GigaChat4ConfigurationTests {
    @Test("Decodes 37B-A4B config with MLA, hybrid layers, 192 experts, DFlash metadata, 1M context, and Codable round-trip")
    func decodes37BA4BAndRoundTrips() throws {
        let data = try #require(GigaChat4Fixtures.full37BConfigJSON.data(using: .utf8))
        let cfg = try JSONDecoder.json5().decode(GigaChat4Configuration.self, from: data).validated()
        #expect(cfg.modelType == "gigachat4" && cfg.numHiddenLayers == 32 && cfg.hiddenSize == 2560)
        #expect(cfg.kvLoraRank == 512 && cfg.qLoraRank == 1536 && cfg.qkHeadDim == 192)
        #expect(cfg.nRoutedExperts == 192 && cfg.numExpertsPerTok == 8 && cfg.nSharedExperts == 1)
        #expect(cfg.maxPositionEmbeddings == 1_048_576 && cfg.attentionGate)
        #expect(cfg.dflashConfig?.numDraftLayers == 5 && cfg.dflashConfig?.blockSize == 16)
        #expect(cfg.dflashConfig?.targetLayerIds == [3, 15, 31])
        #expect((0 ..< 32).filter { cfg.layerKind(at: $0) == .fullAttention } == [3, 7, 11, 15, 19, 23, 27, 31])
        #expect(!cfg.isMoELayer(0) && cfg.isMoELayer(1) && cfg.isMoELayer(31))
        let reencoded = try JSONEncoder().encode(cfg)
        let roundTripped = try JSONDecoder.json5().decode(GigaChat4Configuration.self, from: reencoded)
        #expect(roundTripped == cfg)
    }

    @Test("Decodes HF aliases and nested text_config wrapper, and rejects invalid configurations fail-closed")
    func aliasesAndValidationRejections() throws {
        let aliasJSON = """
            {"model_type": "gigachat-4",
             "dflash_config": {"num_hidden_layers": 3, "block_size": 8, "target_layer_ids": [1]},
             "quantization_config": {"bits": 4, "group_size": 32, "quant_method": "mlx"},
             "text_config": {
               "vocab_size": 512, "hidden_size": 128, "num_hidden_layers": 2, "intermediate_size": 256,
               "num_attention_heads": 4, "kv_lora_rank": 32, "q_lora_rank": null,
               "qk_nope_head_dim": 16, "qk_rope_head_dim": 16, "v_head_dim": 16,
               "dense_attention_layers": [1], "gated_attention": false,
               "num_experts": 8, "num_experts_per_token": 2, "num_shared_experts": 1, "moe_intermediate_size": 64,
               "router_score_function": "sigmoid", "moe_router_enable_expert_bias": true,
               "rope_parameters": {"rope_theta": 500000.0}
             }}
            """
        let cfg = try JSONDecoder.json5().decode(GigaChat4Configuration.self, from: Data(aliasJSON.utf8)).validated()
        #expect(cfg.modelType == "gigachat-4" && cfg.qLoraRank == nil && !cfg.attentionGate)
        #expect(cfg.layerKind(at: 0) == .linearAttention && cfg.layerKind(at: 1) == .fullAttention)
        #expect(cfg.usesExpertBias && cfg.ropeTheta == 500_000.0 && cfg.quantization?.groupSize == 32)
        #expect(cfg.dflashConfig?.numDraftLayers == 3)

        let mutations: [(inout GigaChat4Configuration) -> Void] = [
            { $0.modelType = "unknown" },
            { $0.hiddenSize = 0 },
            { $0.qkRopeHeadDim = 15 },
            { $0.qLoraRank = 0 },
            { $0.linearAttentionType = "unsupported_attn" },
            { $0.linearNumKeyHeads = 3; $0.linearNumValueHeads = 4 },
            { $0.fullAttentionLayers = [99] },
            { $0.layerTypes = ["linear_attention"] },
            { $0.numExpertsPerTok = 100 },
            { $0.nGroup = 3; $0.topkGroup = 1 },
            { $0.scoringFunc = "relu" },
            { $0.quantization = GigaChat4QuantizationConfig(bits: 7, groupSize: 64) },
            { $0.dflashConfig = GigaChat4DFlashConfig { $0.targetLayerIds = [55] } },
        ]
        for mutate in mutations {
            var bad = cfg
            mutate(&bad)
            #expect(throws: BasaltError.self) { _ = try bad.validated() }
        }
    }

    @Test("37B-A4B footprint requires expert streaming on 24 GB Mac while tiny fixture fits resident, and quantization protects routers/conv/head")
    func footprint24GBAndQuantizationProtection() throws {
        let full = try JSONDecoder.json5().decode(GigaChat4Configuration.self, from: Data(GigaChat4Fixtures.full37BConfigJSON.utf8)).validated()
        let fullPrint = full.footprint(contextTokens: 8192, workingSetBudget: ExpertArenaPlanner.cap24GB)
        #expect(!fullPrint.fits24GBResident && fullPrint.requiresExpertStreaming)
        #expect(fullPrint.residentBytes < ByteCount(4 << 30) && fullPrint.expertBytes > ByteCount(15 << 30))

        let tiny = try JSONDecoder.json5().decode(GigaChat4Configuration.self, from: Data(GigaChat4Model.tinyFixtureConfig.utf8)).validated()
        let tinyPrint = tiny.footprint(contextTokens: 512, workingSetBudget: ExpertArenaPlanner.cap24GB)
        #expect(tinyPrint.fits24GBResident && !tinyPrint.requiresExpertStreaming)

        #expect(GigaChat4Model.isProtectedFromQuantization("lm_head"))
        #expect(GigaChat4Model.isProtectedFromQuantization("model.embed_tokens"))
        #expect(GigaChat4Model.isProtectedFromQuantization("model.layers.0.linear_attn.conv1d"))
        #expect(GigaChat4Model.isProtectedFromQuantization("model.layers.1.mlp.gate"))
        #expect(GigaChat4Model.isProtectedFromQuantization("model.layers.3.self_attn.embed_q"))
        #expect(!GigaChat4Model.isProtectedFromQuantization("model.layers.0.linear_attn.in_proj_qkv"))
        #expect(!GigaChat4Model.isProtectedFromQuantization("model.layers.1.mlp.switch_mlp.gate_proj"))
        #expect(!GigaChat4Model.isProtectedFromQuantization("model.layers.3.self_attn.q_a_proj"))
    }
}

@Suite("GigaChat4-37B-A4B (gigachat4) hybrid MLA + linear parity, router determinism, sanitize, and streamed experts (#894)", .serialized)
struct GigaChat4ForwardAndParityTests {
    @Test("Tiny fixture builds hybrid caches (ArraysCache + KVCacheSimple), kvHeads, and variants (no q_lora_rank, no gate, sigmoid bias, tied)")
    func fixtureAnatomyAndOptionalVariants() throws {
        let model = try GigaChat4Fixtures.makeModel()
        #expect(model.loraLayers.count == 4 && model.kvHeads == [4, 4, 4, 1])
        let caches = try model.newCache(parameters: nil)
        #expect(caches.count == 4)
        #expect(caches[0] is ArraysCache && caches[1] is ArraysCache && caches[2] is ArraysCache && caches[3] is KVCacheSimple)
        let shapes = Dictionary(uniqueKeysWithValues: model.parameters().flattened().map { ($0.0, $0.1.shape) })
        #expect(shapes["model.layers.3.self_attn.q_a_proj.weight"] == [32, 64])
        #expect(shapes["model.layers.3.self_attn.g_proj.weight"] == [64, 64])
        #expect(shapes["model.layers.1.mlp.switch_mlp.gate_proj.weight"] == [8, 64, 64])
        #expect(shapes["model.layers.1.mlp.shared_experts.gate_proj.weight"] == [64, 64])

        let variants = [
            GigaChat4Model.tinyFixtureConfig.replacingOccurrences(of: "\"q_lora_rank\": 32", with: "\"q_lora_rank\": null"),
            GigaChat4Model.tinyFixtureConfig.replacingOccurrences(of: "\"attention_gate\": true", with: "\"attention_gate\": false"),
            GigaChat4Model.tinyFixtureConfig.replacingOccurrences(of: "\"tie_word_embeddings\": false", with: "\"tie_word_embeddings\": true"),
            GigaChat4Model.tinyFixtureConfig.replacingOccurrences(
                of: "\"scoring_func\": \"softmax\"",
                with: "\"scoring_func\": \"sigmoid\", \"n_group\": 2, \"topk_group\": 1, \"router_expert_bias\": true"
            ),
        ]
        let probe = Array(GigaChat4Fixtures.tokens.prefix(8))
        for json in variants {
            let variant = try GigaChat4Fixtures.makeModel(json, seed: 895)
            let full = variant(MLXArray(probe)[.newAxis], cache: nil).asType(.float32)
            let varCache = try variant.newCache(parameters: nil)
            let stepped = concatenated(probe.map { variant(MLXArray([$0])[.newAxis], cache: varCache).asType(.float32) }, axis: 1)
            #expect(GigaChat4Fixtures.maxAbsDiff(stepped, full) < 1e-4)
            #expect(argMax(stepped, axis: -1).asArray(Int32.self) == argMax(full, axis: -1).asArray(Int32.self))
        }
    }

    @Test("Hybrid MLA + linear cached decode and chunked prefill match single-shot forward within 1e-4 and preserve greedy tokens",
          arguments: [1, 4, 10])
    func hybridCachedDecodeMatchesFullForward(steps: Int) throws {
        let model = try GigaChat4Fixtures.makeModel()
        let full = model(MLXArray(GigaChat4Fixtures.tokens)[.newAxis], cache: nil).asType(.float32)
        let cache = try model.newCache(parameters: nil)
        let first = GigaChat4Fixtures.tokens.count - steps
        let cuts = [0] + Array(first ..< GigaChat4Fixtures.tokens.count) + [GigaChat4Fixtures.tokens.count]
        let chunks = zip(cuts, cuts.dropFirst()).compactMap { start, end -> MLXArray? in
            guard start < end else { return nil }
            return model(MLXArray(Array(GigaChat4Fixtures.tokens[start ..< end]))[.newAxis], cache: cache).asType(.float32)
        }
        let cached = concatenated(chunks, axis: 1)
        #expect(GigaChat4Fixtures.maxAbsDiff(cached, full) < 1e-4)
        #expect(argMax(cached, axis: -1).asArray(Int32.self) == argMax(full, axis: -1).asArray(Int32.self))

        let (decCached, logitsCached) = try GigaChat4Fixtures.greedyDecode(model, prompt: Array(GigaChat4Fixtures.tokens.prefix(6)), steps: 4)
        var seq = Array(GigaChat4Fixtures.tokens.prefix(6))
        var uncachedFinal: [Float] = []
        for step in 0 ..< 4 {
            let stepLogits = model(MLXArray(seq)[.newAxis], cache: nil)[0, -1].asType(.float32)
            eval(stepLogits)
            let next = argMax(stepLogits, axis: -1).item(Int32.self)
            #expect(next == decCached[step])
            if step == 3 { uncachedFinal = stepLogits.asArray(Float.self) }
            seq.append(next)
        }
        let decodeGap = zip(logitsCached, uncachedFinal).map { abs($0 - $1) }.max() ?? 1
        #expect(decodeGap < 1e-4)
    }

    @Test("Router softmax/sigmoid selection is deterministic and matches CPU reference indices and normalized weights")
    func routerDeterminismAndReferenceParity() throws {
        let cfg = try JSONDecoder.json5().decode(GigaChat4Configuration.self, from: Data(GigaChat4Model.tinyFixtureConfig.utf8))
        let routerCfg = GigaChat4Router.Config(cfg)
        let raw: [[Float]] = [[1.4, -0.3, 2.1, 0.5, 2.1, -1.2, 0.8, 0.1], [-2.0, 0.4, 0.9, 1.7, -0.1, 1.2, 0.3, -0.7]]
        let logits = MLXArray(raw.flatMap { $0 }, [1, 2, 8])
        let r1 = GigaChat4Router.route(logits: logits, expertBias: nil, config: routerCfg)
        let r2 = GigaChat4Router.route(logits: logits, expertBias: nil, config: routerCfg)
        eval(r1.indices, r1.weights, r2.indices, r2.weights)
        #expect(MLX.arrayEqual(r1.indices, r2.indices).item(Bool.self))
        let gotIdx = r1.indices.asArray(Int32.self).map(Int.init)
        let gotW = r1.weights.asArray(Float.self)
        for (i, row) in raw.enumerated() {
            let (expIdx, expW) = GigaChat4Fixtures.cpuSoftmaxTopK(row, k: 2, norm: true)
            #expect(Array(gotIdx[(i * 2) ..< ((i + 1) * 2)]) == expIdx)
            #expect((zip(gotW[(i * 2) ..< ((i + 1) * 2)], expW).map { abs($0 - $1) }.max() ?? 1) < 1e-5)
        }
    }

    @Test("Streamed experts from safetensors match resident model bit-for-bit across cache budgets and quantization",
          arguments: [false, true])
    func streamedExpertsMatchResident(quantized: Bool) async throws {
        await GigaChat4Model.registerAliases()
        let baseModel = try GigaChat4Fixtures.makeModel()
        let source = try GigaChat4Fixtures.saveFixtureDirectory(model: baseModel)
        let directory = quantized ? try await ExpertStreamingParityTests.quantized(source) : source
        defer {
            try? FileManager.default.removeItem(at: source)
            if directory != source { try? FileManager.default.removeItem(at: directory) }
        }
        let resident = try await ExpertStreamingParityTests.outputs(try await loadModelContainer(from: directory, using: ByteTokenizerLoader()))
        let full = try await ExpertStreamingParityTests.streamed(directory, cache: ByteCount(1 << 30))
        let total = try #require(await full.perform { ExpertStreamingLoader.store(in: $0.model)?.expertBytes })
        for budget in [ByteCount(1 << 30), total / 2, ByteCount(1)] {
            let container = budget == ByteCount(1 << 30) ? full : try await ExpertStreamingParityTests.streamed(directory, cache: budget)
            let streamed = try await ExpertStreamingParityTests.outputs(container)
            #expect(streamed.tokens == resident.tokens)
            #expect(zip(streamed.logits, resident.logits).map { abs($0 - $1) }.max() ?? 1 < 1e-5)
            let stats = try #require(await container.perform { ExpertStreamingLoader.store(in: $0.model)?.stats })
            #expect(stats.misses > 0)
            #expect(budget != ByteCount(1) || stats.hits == 0)
        }
        #expect(ModelFitAnalyzer.isStackedExpertKey("model.layers.1.mlp.switch_mlp.gate_proj.weight"))
        #expect(!ModelFitAnalyzer.isStackedExpertKey("model.layers.1.mlp.shared_experts.gate_proj.weight"))
    }

    @Test("Sanitize normalizes HF keys, conv1d, combined kv_b_proj, unmerged/transposed experts, and 4-bit quantized reload")
    func sanitizeAndQuantizedReloadParity() throws {
        let ref = try GigaChat4Fixtures.makeModel(seed: 898)
        let probe = MLXArray(Array(GigaChat4Fixtures.tokens.prefix(8)))[.newAxis]
        let expected = ref(probe, cache: nil)
        var hf: [String: MLXArray] = [:]
        for (key, value) in Dictionary(uniqueKeysWithValues: ref.parameters().flattened()) {
            if key.contains(".switch_mlp.") { continue }
            if key.hasSuffix(".conv1d.weight") {
                hf["language_model." + key.replacingOccurrences(of: ".linear_attn.", with: ".self_attn.")] = value.swappedAxes(1, 2)
            } else if key.hasPrefix("model.") {
                hf["language_model." + key] = value
            } else {
                hf[key] = value
            }
        }
        hf["model.layers.3.self_attn.rotary_emb.inv_freq"] = MLXArray.zeros([8])
        hf["dflash.layers.0.weight"] = MLXArray.zeros([8, 8])
        for layer in [1, 2, 3] {
            let p = "model.layers.\(layer).mlp"
            let raw = Dictionary(uniqueKeysWithValues: ref.parameters().flattened())
            for (hfName, mlxName) in [("w1", "gate_proj"), ("w3", "up_proj"), ("w2", "down_proj")] {
                let tensor = try #require(raw["\(p).switch_mlp.\(mlxName).weight"])
                for e in 0 ..< 8 { hf["language_model.\(p).experts.\(e).\(hfName).weight"] = tensor[e] }
            }
        }
        let restored = try GigaChat4Model(configurationData: Data(GigaChat4Model.tinyFixtureConfig.utf8))
        let sanitized = restored.sanitize(weights: hf)
        try restored.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.all])
        eval(restored)
        #expect(GigaChat4Fixtures.maxAbsDiff(restored(probe, cache: nil), expected) < 1e-5)

        let qRef = try GigaChat4Fixtures.makeModel(seed: 899)
        MLXNN.quantize(model: qRef, groupSize: 32, bits: 4, mode: .affine) { path, _ in
            !GigaChat4Model.isProtectedFromQuantization(path)
        }
        eval(qRef)
        let qLoaded = try GigaChat4Model(configurationData: Data(GigaChat4Model.tinyFixtureConfig.utf8))
        let qSanitized = qLoaded.sanitize(weights: Dictionary(uniqueKeysWithValues: qRef.parameters().flattened()))
        try qLoaded.update(parameters: ModuleParameters.unflattened(qSanitized), verify: [.all])
        eval(qLoaded)
        let modules = Dictionary(uniqueKeysWithValues: (qLoaded as Module).namedModules())
        #expect(modules["model.layers.1.mlp.switch_mlp.gate_proj"] is QuantizedSwitchLinear)
        #expect(modules["model.layers.3.self_attn.q_a_proj"] is QuantizedLinear)
        #expect(!(modules["lm_head"] is any Quantized))
        #expect(!(modules["model.layers.0.linear_attn.conv1d"] is any Quantized))
        #expect(GigaChat4Fixtures.maxAbsDiff(qLoaded(probe, cache: nil), qRef(probe, cache: nil)) < 1e-5)
    }
}

@Suite("DeepseekV1 (deepseek, GigaChat-20B-A3B) completion verification: prefix reuse, 4-bit/8-bit KV parity, and capabilities (#896)", .serialized)
struct DeepseekV1VerificationTests {
    @Test("Two-turn prefix reuse and diverging branch on MLXInferenceEngine match cold generation with zero leaked invariants")
    func twoTurnPrefixReuseAndBranchParity() async throws {
        let caps = try #require(ModelCapabilities.of(modelType: "deepseek"))
        let engine = MLXInferenceEngine(EngineConfiguration(promptCacheBytes: 1 << 30))
        await engine.record(.loadStarted(path: "tiny-deepseek"))
        await engine.attach(try TinyModel.container(.deepseekV1), facts: ModelFacts(capabilities: caps), epoch: engine.modelEpoch)
        let fresh = MLXInferenceEngine(EngineConfiguration(promptCacheBytes: 0))
        await fresh.record(.loadStarted(path: "cold-deepseek"))
        await fresh.attach(try TinyModel.container(.deepseekV1), facts: ModelFacts(capabilities: caps), epoch: fresh.modelEpoch)

        let turn1 = try await engine.generate(request: greedy(Conversation.firstTurn, key: "giga20b"))
        let turn2 = try await engine.generate(request: greedy(Conversation.afterToolCall, key: "giga20b"))
        let cold2 = try await fresh.generate(request: greedy(Conversation.afterToolCall, key: nil))
        let branch = try await engine.generate(request: greedy(Conversation.otherBranch, key: "giga20b"))
        let coldBranch = try await fresh.generate(request: greedy(Conversation.otherBranch, key: nil))

        #expect(turn1.cachedPromptTokens == 0)
        #expect(turn2.cachedPromptTokens == TinyModel.tokens(Conversation.firstTurn).count - 1)
        #expect(turn2.generatedText == cold2.generatedText)
        #expect(branch.cachedPromptTokens > 0)
        #expect(branch.generatedText == coldBranch.generatedText)
        #expect(await engine.checkInvariants(idle: true) == [])
    }

    @Test("4-bit and 8-bit KV quantization preserve finite decode, QuantizedKVCacheProtocol state, and engine parity",
          arguments: [4, 8])
    func quantizedKVParity(bits: Int) async throws {
        let model = try GigaChat4Fixtures.makeDeepseekV1HeadDim32()
        let prompt = Array(GigaChat4Fixtures.tokens.prefix(8))
        let fpCache = try model.newCache(parameters: nil)
        let fpLogits = model(MLXArray(prompt)[.newAxis], cache: fpCache)[0, -1].asType(.float32)

        var qCache = try model.newCache(parameters: GenerateParameters(kvBits: bits, kvGroupSize: 32, quantizedKVStart: 0))
        let prefillLogits = model(MLXArray(prompt)[.newAxis], cache: qCache)[0, -1].asType(.float32)
        maybeQuantizeKVCache(cache: &qCache, kvBits: bits, kvGroupSize: 32, quantizedKVStart: 0)
        #expect(qCache.count == 3 && qCache.allSatisfy { $0 is QuantizedKVCacheProtocol })
        let next = argMax(prefillLogits, axis: -1).item(Int32.self)
        let qStep = model(MLXArray([next])[.newAxis], cache: qCache)[0, -1].asType(.float32)
        let fpStep = model(MLXArray([next])[.newAxis], cache: fpCache)[0, -1].asType(.float32)
        eval(fpLogits, prefillLogits, qStep, fpStep)
        #expect(isFinite(qStep).all().item(Bool.self))
        #expect(GigaChat4Fixtures.maxAbsDiff(qStep, fpStep) < (bits == 8 ? 0.25 : 1.0))

        let caps = try #require(ModelCapabilities.of(modelType: "deepseek"))
        let container = ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: "tiny-deepseek-hd32"),
            model: model,
            processor: ByteInputProcessor(),
            tokenizer: ByteTokenizer()
        ))
        let engine = MLXInferenceEngine(EngineConfiguration(promptCacheBytes: 0, kvPrecision: bits == 4 ? .q4 : .q8, quantizedKVStart: 0))
        await engine.record(.loadStarted(path: "tiny-deepseek-qkv"))
        await engine.attach(container, facts: ModelFacts(capabilities: caps), epoch: engine.modelEpoch)
        let out = try await engine.generate(request: greedy(Conversation.firstTurn, key: nil, maxTokens: 6))
        #expect(out.completionTokens > 0)
        #expect(await engine.checkInvariants(idle: true) == [])
    }

    @Test("ModelCapabilities for deepseek enforce kvQuantization, promptCacheReuse, batchedDecode, no MTP, and PEFT+KV MoE refusal")
    func modelCapabilitiesInvariants() throws {
        let caps = try #require(ModelCapabilities.of(modelType: "deepseek"))
        for feature in [ModelCapabilities.Feature.kvQuantization, .promptCacheReuse, .batchedDecode, .speculativeLookup, .grammarJumpForward, .kvZones, .kvHeadSplit, .quest] {
            #expect(caps.allows(feature))
        }
        #expect(!caps.allows(.mtp))
        #expect(throws: Never.self) { try ModelCapabilities.refuseUnverifiedKVBits(.q4, modelType: "deepseek", path: "gigachat-20b") }
        #expect(!ModelCapabilities.supportsPEFTKVCoDesign(modelType: "deepseek"))
        let deepseek = try TinyModel.make(.deepseekV1)
        #expect(caps.resolving(for: deepseek).allows(.batchedDecode))
        #expect(BatchedTokenIterator.supportsBatchedDecode(deepseek))
        #expect(throws: BasaltError.self) {
            try ModelCapabilities.refuseUnsupportedPEFTKVCoDesign(
                PEFTKVCoDesignConfig(sharedALoRAKV: true),
                config: ["model_type": "deepseek", "n_routed_experts": 64],
                modelType: "deepseek",
                path: "gigachat-20b"
            )
        }
    }
}
