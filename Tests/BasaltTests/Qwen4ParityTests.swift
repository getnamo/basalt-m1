import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing

@Suite("Qwen4 Architecture & Parity", .serialized)
struct Qwen4ParityTests {
    @Test("Qwen4Configuration decodes flat text and nested multimodal configs and normalizes layer types and vision model type")
    func configurationDecodingAndNormalization() throws {
        let flatJSON = """
            {"model_type": "qwen4_text", "hidden_size": 64, "num_hidden_layers": 4, "intermediate_size": 128,
             "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32,
             "layer_types": ["linear_attention", "full_attention", "linear_attention", "full_attention"],
             "indexer_n_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 32,
             "indexer_budget": 8, "indexer_compress_ratio": 2}
            """
        let flat = try JSONDecoder.json5().decode(Qwen4Configuration.self, from: Data(flatJSON.utf8)).validated()
        #expect(flat.layerTypes == ["linear_attention", "indexed_attention", "linear_attention", "indexed_attention"])
        #expect(flat.rotaryDim == 8)

        let multiJSON = """
            {"model_type": "qwen4", "tie_word_embeddings": true,
             "text_config": {"hidden_size": 64, "num_hidden_layers": 2, "intermediate_size": 128,
              "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32,
              "layer_types": ["linear_attention", "full_attention"],
              "indexer_n_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 32,
              "indexer_budget": 8, "indexer_compress_ratio": 2},
             "vision_config": {"model_type": "qwen4", "depth": 2, "hidden_size": 32, "intermediate_size": 64,
              "num_heads": 4, "patch_size": 2, "temporal_patch_size": 2, "spatial_merge_size": 2,
              "num_position_embeddings": 16, "out_hidden_size": 64}}
            """
        let multi = try JSONDecoder.json5().decode(Qwen4Configuration.self, from: Data(multiJSON.utf8)).validated()
        #expect(multi.modelType == "qwen4")
        #expect(multi.tieWordEmbeddings)
        #expect(multi.visionConfig?.modelType == "qwen4_vision")
        #expect(multi.layerTypes == ["linear_attention", "indexed_attention"])
    }

    @Test("Qwen4Configuration rejects invalid layer types, hyper-connection counts, gates, and QSA invariants")
    func configurationValidationRejectsInvalidInputs() {
        let base: [String: String] = [
            "layerType": """
                {"hidden_size": 64, "num_hidden_layers": 2, "intermediate_size": 128, "num_attention_heads": 4,
                 "num_key_value_heads": 2, "head_dim": 32, "layer_types": ["linear_attention", "sliding_attention"]}
                """,
            "hcCount": """
                {"hidden_size": 64, "num_hidden_layers": 2, "intermediate_size": 128, "num_attention_heads": 4,
                 "num_key_value_heads": 2, "head_dim": 32, "hc_count": 1,
                 "layer_types": ["linear_attention", "linear_attention"]}
                """,
            "outputGate": """
                {"hidden_size": 64, "num_hidden_layers": 2, "intermediate_size": 128, "num_attention_heads": 4,
                 "num_key_value_heads": 2, "head_dim": 32, "output_gate_type": "relu",
                 "layer_types": ["linear_attention", "linear_attention"]}
                """,
            "kvHeads": """
                {"hidden_size": 64, "num_hidden_layers": 2, "intermediate_size": 128, "num_attention_heads": 4,
                 "num_key_value_heads": 2, "head_dim": 32, "indexer_kv_heads": 2,
                 "layer_types": ["linear_attention", "indexed_attention"]}
                """,
            "budgetDiv": """
                {"hidden_size": 64, "num_hidden_layers": 2, "intermediate_size": 128, "num_attention_heads": 4,
                 "num_key_value_heads": 2, "head_dim": 32, "indexer_budget": 10, "indexer_compress_ratio": 4,
                 "layer_types": ["linear_attention", "indexed_attention"]}
                """,
            "rotaryFit": """
                {"hidden_size": 64, "num_hidden_layers": 2, "intermediate_size": 128, "num_attention_heads": 4,
                 "num_key_value_heads": 2, "head_dim": 32, "indexer_head_dim": 4,
                 "rope_parameters": {"partial_rotary_factor": 0.5},
                 "layer_types": ["linear_attention", "indexed_attention"]}
                """,
            "intermediate": """
                {"hidden_size": 64, "num_hidden_layers": 2, "intermediate_size": 0, "num_attention_heads": 4,
                 "num_key_value_heads": 2, "head_dim": 32, "layer_types": ["linear_attention", "linear_attention"]}
                """,
        ]
        for (name, json) in base {
            let decoded = try? JSONDecoder.json5().decode(Qwen4Configuration.self, from: Data(json.utf8))
            #expect(decoded != nil, "Case \(name) should decode before failing validation")
            #expect(throws: BasaltError.self) {
                _ = try decoded?.validated()
            }
        }
    }

    @Test("Qwen4RMSNorm (zero-centered), Qwen4RMSNormGated, and Qwen4GatedResidual match FP32 reference formulas")
    func primitivesMatchReferenceMath() throws {
        let cfg = try JSONDecoder.json5().decode(Qwen4Configuration.self, from: Data(TinyModel.Family.qwen4.config.utf8)).validated()
        let norm = Qwen4RMSNorm(dimensions: 8, groupSize: 4, eps: 1e-6)
        norm.update(parameters: ModuleParameters.unflattened(["weight": MLXArray([Float](repeating: 0.25, count: 8))]))
        let x = MLXArray((0 ..< 16).map { Float($0) * 0.1 - 0.5 }).reshaped(1, 2, 8)
        let normOut = norm(x).asArray(Float.self)
        let gNormWeight: Float = 1.25
        for token in 0 ..< 2 {
            for group in 0 ..< 2 {
                let slice = (0 ..< 4).map { Float(token * 8 + group * 4 + $0) * 0.1 - 0.5 }
                let ms = slice.reduce(0) { $0 + $1 * $1 } / 4.0
                let inv = 1.0 / (ms + 1e-6).squareRoot()
                for c in 0 ..< 4 {
                    #expect(abs(normOut[token * 8 + group * 4 + c] - slice[c] * inv * gNormWeight) < 1e-5)
                }
            }
        }

        let gated = Qwen4RMSNormGated(dimensions: 4, eps: 1e-6, activation: "sigmoid")
        let gx = MLXArray([Float(1), -1, 0.5, -0.25]).reshaped(1, 1, 4)
        let gz = MLXArray([Float(0), 2, -2, 1]).reshaped(1, 1, 4)
        let gOut = gated(gx, gate: gz).asArray(Float.self)
        let ms = [Float(1), -1, 0.5, -0.25].reduce(0) { $0 + $1 * $1 } / 4.0
        let inv = 1.0 / (ms + 1e-6).squareRoot()
        let sig0 = 1.0 / (1.0 + exp(-Float(0)))
        #expect(abs(gOut[0] - (1.0 * inv * sig0)) < 1e-5)

        let res = Qwen4GatedResidual(cfg)
        let hyper = MLXRandom.normal([1, 3, cfg.hcCount * cfg.hiddenSize], dtype: .float32)
        let mixed = res.mix(hyper)
        #expect(mixed.mixed.shape == [1, 3, cfg.hiddenSize])
        let combined = Qwen4GatedResidual.combine(
            hyperInput: hyper,
            sublayerOutput: mixed.mixed,
            injectionWeights: mixed.injectionWeights!
        )
        let allFinite = combined.asArray(Float.self).allSatisfy(\.isFinite)
        #expect(combined.shape == hyper.shape && allFinite)
    }

    @Test("GatedDeltaNet Metal kernel matches ops fallback on TinyModel.qwen4 (#228)")
    func gatedDeltaKernelParity() throws {
        let model = try #require(try TinyModel.make(.qwen4) as? Qwen4Model)
        let tokens = MLXArray((0 ..< 12).map { Int32($0 % 200) }).reshaped(1, 12)
        let logitsKernel = model.forward(tokens, cache: nil, useKernel: true)
        let logitsOps = model.forward(tokens, cache: nil, useKernel: false)
        eval(logitsKernel, logitsOps)
        let maxDiff = abs(logitsKernel - logitsOps).max().item(Float.self)
        #expect(maxDiff < 1e-4)
        let topKernel = argMax(logitsKernel, axis: -1).asArray(Int32.self)
        let topOps = argMax(logitsOps, axis: -1).asArray(Int32.self)
        #expect(topKernel == topOps)
    }
}

@Suite("Qwen4 Integration & QSA Tests", .serialized)
struct Qwen4IntegrationTests {
    @Test("QSA prefill and token-by-token cached decode match across indexer_budget boundaries")
    func qsaBudgetAndCacheEquivalence() throws {
        let model = try #require(try TinyModel.make(.qwen4) as? Qwen4Model)
        let tokens = (0 ..< 16).map { ($0 * 7 + 3) % 200 }
        let full = model(MLXArray(tokens.map(Int32.init)).reshaped(1, -1), cache: nil)

        let caches = try model.newCache(parameters: nil)
        let prefillCount = 10
        _ = model(MLXArray(tokens[..<prefillCount].map(Int32.init)).reshaped(1, -1), cache: caches)
        var stepLogits = MLXArray.zeros([1])
        for pos in prefillCount ..< tokens.count {
            stepLogits = model(MLXArray([Int32(tokens[pos])]).reshaped(1, 1), cache: caches)
        }
        eval(full, stepLogits)
        let diff = abs(full[0..., (tokens.count - 1)..., 0...] - stepLogits).max().item(Float.self)
        #expect(diff < 1e-4)

        let qsaLayer = try #require(caches.last as? Qwen4QSACache)
        #expect(qsaLayer.offset == tokens.count)
        #expect(qsaLayer.compressedKeys?.dim(1) == tokens.count / model.configuration.indexerCompressRatio)
    }

    @Test("Qwen4QSACache copy and state/metaState round-trip preserve compressed indexer state")
    func qsaCacheRoundTrip() throws {
        let model = try #require(try TinyModel.make(.qwen4) as? Qwen4Model)
        let caches = try model.newCache(parameters: nil)
        let prefix = MLXArray((0 ..< 11).map { Int32($0 + 1) }).reshaped(1, 11)
        _ = model(prefix, cache: caches)
        let qsa = try #require(caches.last as? Qwen4QSACache)
        eval(qsa.innerState())

        let copied = try #require(qsa.copy() as? Qwen4QSACache)
        #expect(copied.offset == 11)
        #expect(copied.compressedKeys?.shape == qsa.compressedKeys?.shape)
        #expect(copied.tailKeys?.shape == qsa.tailKeys?.shape)

        let restored = Qwen4QSACache(compressRatio: qsa.compressRatio)
        restored.metaState = qsa.metaState
        restored.state = qsa.state
        #expect(restored.offset == 11)
        #expect(restored.compressedKeys?.shape == qsa.compressedKeys?.shape)
        #expect(restored.tailKeys?.shape == qsa.tailKeys?.shape)
    }

    @Test("Qwen4Checkpoint sanitization drops mtp, remaps multimodal text keys, and transposes conv weights")
    func checkpointSanitization() throws {
        let cfg = try JSONDecoder.json5().decode(Qwen4Configuration.self, from: Data(TinyModel.Family.qwen4.config.utf8)).validated()
        var cfgTied = cfg
        cfgTied.tieWordEmbeddings = true

        let weights: [String: MLXArray] = [
            "model.language_model.embed_tokens.weight": MLXArray.zeros([16, 64]),
            "model.language_model.layers.0.linear_attn.conv1d.weight": MLXArray.zeros([32, 1, 4]),
            "model.visual.patch_embed.proj.weight": MLXArray.zeros([8, 3, 2, 16, 16]),
            "mtp.layers.0.weight": MLXArray.zeros([8, 8]),
            "lm_head.weight": MLXArray.zeros([16, 64]),
        ]
        let textSanitized = Qwen4Checkpoint.sanitizeText(weights, config: cfgTied)
        #expect(textSanitized["model.embed_tokens.weight"] != nil)
        #expect(textSanitized["model.layers.0.linear_attn.conv1d.weight"]?.shape == [32, 4, 1])
        #expect(textSanitized["model.visual.patch_embed.proj.weight"] == nil)
        #expect(textSanitized["mtp.layers.0.weight"] == nil)
        #expect(textSanitized["lm_head.weight"] == nil)

        let vlSanitized = Qwen4Checkpoint.sanitizeMultimodal(weights, config: cfg)
        #expect(vlSanitized["model.visual.patch_embed.proj.weight"]?.shape == [8, 2, 16, 16, 3])
        #expect(vlSanitized["model.language_model.embed_tokens.weight"] != nil)
        #expect(vlSanitized["lm_head.weight"] != nil)
        #expect(vlSanitized["mtp.layers.0.weight"] == nil)
    }

    @Test("Qwen4VisionModel runs finite forward pass with axial RoPE and bilinear position interpolation")
    func visionForwardSmoke() throws {
        var vCfg = Qwen4VisionConfiguration()
        vCfg.depth = 2
        vCfg.hiddenSize = 32
        vCfg.intermediateSize = 64
        vCfg.numHeads = 4
        vCfg.inChannels = 3
        vCfg.patchSize = 2
        vCfg.spatialMergeSize = 2
        vCfg.temporalPatchSize = 2
        vCfg.outHiddenSize = 64
        vCfg.numPositionEmbeddings = 16
        let vision = Qwen4VisionModel(vCfg)
        let grid = [THW(1, 4, 4)]
        let patches = MLXRandom.normal([16, 3 * 2 * 2 * 2], dtype: .float32)
        let out = vision(patches, gridTHW: grid)
        eval(out.lastHiddenState, out.poolerOutput)
        #expect(out.lastHiddenState.shape == [16, 32])
        #expect(out.poolerOutput.shape == [4, 64])
        let poolerFinite = out.poolerOutput.asArray(Float.self).allSatisfy(\.isFinite)
        #expect(poolerFinite)
    }

    @Test("MemoryEvaluator dense Qwen4-27B fit analysis recommends resident packs without MoE/PLE assumptions")
    func denseFitRecommendations() {
        let rec24 = MemoryEvaluator.qwen4Recommendation(for: .gb24)
        let rec36 = MemoryEvaluator.qwen4Recommendation(for: .gb36)
        let rec64 = MemoryEvaluator.qwen4Recommendation(for: .gb64)
        let rec128 = MemoryEvaluator.qwen4Recommendation(for: .gb128)
        for rec in [rec24, rec36, rec64, rec128] {
            #expect(rec.mode == .resident)
            #expect(rec.estimatedExpertsGB == 0)
            #expect(!rec.ngramResident)
            #expect(!rec.primaryPack.isEmpty)
        }
        #expect(rec24.primaryPack.contains("3bit"))
        #expect(rec36.primaryPack.contains("4bit"))
        #expect(rec128.primaryPack.contains("bf16"))
    }

    @Test("UniversalModelConverter quantizes TinyModel.qwen4 to affine 4-bit and reloads cleanly (#546)")
    func universalConverterRoundTrip() async throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "qwen4-conv-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let src = root.appending(component: "src")
        let dst = root.appending(component: "affine4")
        try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)

        let model = try TinyModel.make(.qwen4)
        let flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try MLX.save(arrays: flat, url: src.appending(component: "model.safetensors"))
        try Data(TinyModel.Family.qwen4.config.utf8).write(to: src.appending(component: "config.json"))

        let req = ModelConversionRequest(source: src.path, outputId: "local/qwen4-affine4", target: .affine(bits: 4, groupSize: 64), stream: false)
        _ = try await UniversalModelConverter.convertToDirectory(request: req, sourceURL: src, outputURL: dst) { _ in }

        let converted = try ModelOptImporter.loadShards(in: dst)
        let cfgData = try Data(contentsOf: dst.appending(component: "config.json"))
        let base = try JSONDecoder.json5().decode(BaseConfiguration.self, from: cfgData)
        await MLXInferenceEngine.registerAliases()
        let reloaded = try await LLMTypeRegistry.shared.createModel(configuration: cfgData, modelType: base.modelType)
        let sanitized = reloaded.sanitize(weights: converted)
        if let q = base.perLayerQuantization {
            ModelDeepCheck.quantizeLikeLoader(reloaded, weights: sanitized, quantization: q)
        }
        try reloaded.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.all])
        let out = reloaded(MLXArray([Int32(1), 2, 3, 4]).reshaped(1, 4), cache: nil)
        eval(out)
        let outFinite = out.asArray(Float.self).allSatisfy(\.isFinite)
        #expect(out.shape == [1, 4, 256] && outFinite)
    }

    @Test("Env-gated PyTorch reference logits parity check (BASALT_QWEN4_PARITY_DIR)")
    func pythonReferenceParityIfPresent() throws {
        guard let dirPath = ProcessInfo.processInfo.environment["BASALT_QWEN4_PARITY_DIR"], !dirPath.isEmpty else {
            return
        }
        let dir = URL(fileURLWithPath: dirPath)
        let cfgData = try Data(contentsOf: dir.appending(component: "config.json"))
        let model = try Qwen4Model(configurationData: cfgData)
        let weights = try MLX.loadArrays(url: dir.appending(component: "weights.safetensors"))
        try model.update(parameters: ModuleParameters.unflattened(model.sanitize(weights: weights)), verify: [.all])
        let inputsData = try Data(contentsOf: dir.appending(component: "inputs.json"))
        let inputIDs = try JSONDecoder().decode([Int32].self, from: inputsData)
        let expected = try MLX.loadArrays(url: dir.appending(component: "expected_logits.safetensors"))["logits"]!
        let actual = model(MLXArray(inputIDs).reshaped(1, -1), cache: nil).asType(.float32)
        eval(actual, expected)
        let maxDiff = abs(actual - expected.asType(.float32)).max().item(Float.self)
        #expect(maxDiff <= 1e-4)
    }
}
