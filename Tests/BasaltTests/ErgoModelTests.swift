@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing

private enum ErgoTestFixtures {
    static let realErgoConfigJSON = """
        {
          "architectures": ["ErgoForCausalLM"],
          "attention_bias": false,
          "bos_token_id": 1,
          "eos_token_id": 2,
          "first_dense_intermediate_size": 32768,
          "global_attention_every_n_layers": 4,
          "head_dim": 128,
          "hidden_act": "relu2",
          "hidden_size": 8192,
          "intermediate_size": 4096,
          "local_attention_window": 512,
          "max_position_embeddings": 1048576,
          "model_type": "ergo",
          "moe_expert_output_rms_norm": true,
          "moe_intermediate_size": 4096,
          "moe_load_balance_strategy": "deepseek",
          "moe_routed_scaling_factor": 2.8284271247461903,
          "moe_routing_method": "sigmoid_topk",
          "num_attention_heads": 64,
          "num_dense_blocks": 1,
          "num_experts": 256,
          "num_experts_per_tok": 8,
          "num_hidden_layers": 64,
          "num_key_value_heads": 8,
          "pad_token_id": 0,
          "quantization_config": {"quant_method": "mxfp4"},
          "rms_norm_eps": 1e-12,
          "rope_theta": 1000000.0,
          "shared_intermediate_size": 8192,
          "tie_word_embeddings": false,
          "torch_dtype": "bfloat16",
          "vocab_size": 262144
        }
        """

    static func makeRawErgoWeights(from base: ErgoModel, packedMXFP4: Bool) -> [String: MLXArray] {
        if packedMXFP4 {
            let updates: [(String, Module)] = base.leafModules().flattened().compactMap { path, module in
                guard path.contains(".switch_mlp."), let sw = module as? SwitchLinear else { return nil }
                return (path, QuantizedSwitchLinear(sw, groupSize: 32, bits: 4, mode: .mxfp4))
            }
            FlintModel.applyLeafModuleUpdates(updates, in: base)
        }
        eval(base)
        var raw: [String: MLXArray] = [:]
        for (key, value) in base.parameters().flattened() {
            let mapped = rawKeyAndTransform(mlxKey: key, value: value)
            raw[mapped.0] = mapped.1
        }
        eval(Array(raw.values))
        return raw
    }

    static func rawKeyAndTransform(mlxKey: String, value: MLXArray) -> (String, MLXArray) {
        if mlxKey == "model.embed_tokens.weight" { return ("tok_embeddings.weight", value) }
        if mlxKey == "model.norm.weight" { return ("norm.weight", value) }
        if mlxKey == "lm_head.weight" { return ("output.weight", value) }
        var key = mlxKey.hasPrefix("model.") ? String(mlxKey.dropFirst("model.".count)) : mlxKey
        key = key
            .replacingOccurrences(of: ".input_layernorm.", with: ".attention_norm.")
            .replacingOccurrences(of: ".post_attention_layernorm.", with: ".post_attention_norm.")
            .replacingOccurrences(of: ".pre_feedforward_layernorm.", with: ".ffn_norm.")
            .replacingOccurrences(of: ".post_feedforward_layernorm.", with: ".post_ffn_norm.")
            .replacingOccurrences(of: ".attention_residual_gate.weight", with: ".post_attention_residual.scale")
            .replacingOccurrences(of: ".feedforward_residual_gate.weight", with: ".post_ffn_residual.scale")
            .replacingOccurrences(of: ".self_attn.qkv_proj.", with: ".attention.wqkv.")
            .replacingOccurrences(of: ".self_attn.o_proj.", with: ".attention.wo.")
            .replacingOccurrences(of: ".self_attn.q_norm.", with: ".attention.q_norm.")
            .replacingOccurrences(of: ".self_attn.k_norm.", with: ".attention.k_norm.")
            .replacingOccurrences(of: ".mlp.up_proj.", with: ".feed_forward.up.")
            .replacingOccurrences(of: ".mlp.down_proj.", with: ".feed_forward.down.")
            .replacingOccurrences(of: ".mlp.gate.e_score_correction_bias", with: ".feed_forward.router_bias")
            .replacingOccurrences(of: ".mlp.switch_mlp.post_expert_norm.weight", with: ".feed_forward.expert_output_norm.scale")
            .replacingOccurrences(of: ".mlp.shared_experts.norm.weight", with: ".feed_forward.shared_expert_output_norm.scale")
        if key.hasSuffix(".mlp.gate.linear.weight") {
            let mapped = key.replacingOccurrences(of: ".mlp.gate.linear.weight", with: ".feed_forward.gate_kernel")
            return (mapped, value.ndim == 2 ? value.transposed(1, 0) : value)
        }
        if key.hasSuffix(".mlp.shared_experts.up_proj.weight") {
            let mapped = key.replacingOccurrences(of: ".mlp.shared_experts.up_proj.weight", with: ".feed_forward.shared_up_proj")
            return (mapped, value.ndim == 2 ? value.transposed(1, 0) : value)
        }
        if key.hasSuffix(".mlp.shared_experts.down_proj.weight") {
            let mapped = key.replacingOccurrences(of: ".mlp.shared_experts.down_proj.weight", with: ".feed_forward.shared_down_proj")
            return (mapped, value.ndim == 2 ? value.transposed(1, 0) : value)
        }
        return mapRawSwitchEntry(key: key, value: value)
    }

    static func mapRawSwitchEntry(key: String, value: MLXArray) -> (String, MLXArray) {
        if key.hasSuffix(".mlp.switch_mlp.up_proj.scales") {
            return (key.replacingOccurrences(of: ".mlp.switch_mlp.up_proj.scales", with: ".feed_forward.up_proj_scale"), value)
        }
        if key.hasSuffix(".mlp.switch_mlp.down_proj.scales") {
            return (key.replacingOccurrences(of: ".mlp.switch_mlp.down_proj.scales", with: ".feed_forward.down_proj_scale"), value)
        }
        if key.hasSuffix(".mlp.switch_mlp.up_proj.weight") {
            let mapped = key.replacingOccurrences(of: ".mlp.switch_mlp.up_proj.weight", with: ".feed_forward.up_proj")
            return value.dtype == .uint32 ? (mapped, value.view(dtype: .uint8)) : (mapped, value.ndim == 3 ? value.transposed(0, 2, 1) : value)
        }
        if key.hasSuffix(".mlp.switch_mlp.down_proj.weight") {
            let mapped = key.replacingOccurrences(of: ".mlp.switch_mlp.down_proj.weight", with: ".feed_forward.down_proj")
            return value.dtype == .uint32 ? (mapped, value.view(dtype: .uint8)) : (mapped, value.ndim == 3 ? value.transposed(0, 2, 1) : value)
        }
        return (key, value)
    }
}

@Suite("Ergo 1.1T-A55B MXFP4 Model")
struct ErgoModelTests {
    @Test("Real Amazon-FMR/Ergo config.json decodes geometry and KVCacheGeometry")
    func realConfigDecodingAndKVCacheGeometry() throws {
        let data = Data(ErgoTestFixtures.realErgoConfigJSON.utf8)
        let config = try JSONDecoder.json5().decode(ErgoConfiguration.self, from: data).validated()
        #expect(config.hiddenSize == 8192)
        #expect(config.numHiddenLayers == 64)
        #expect(config.numAttentionHeads == 64)
        #expect(config.numKeyValueHeads == 8)
        #expect(config.headDim == 128)
        #expect(config.firstDenseIntermediateSize == 32_768)
        #expect(config.numDenseBlocks == 1)
        #expect(config.moeIntermediateSize == 4096)
        #expect(config.sharedIntermediateSize == 8192)
        #expect(config.numExperts == 256)
        #expect(config.numExpertsPerTok == 8)
        #expect(config.moeExpertOutputRMSNorm)
        #expect(abs(config.moeRoutedScalingFactor - Float(8.0).squareRoot()) < 1e-5)
        #expect(config.slidingWindow == 512)
        #expect(config.globalAttentionEveryNLayers == 4)
        #expect(config.quantizationConfig?.resolvedMode == "mxfp4")

        #expect(config.isDenseLayer(0))
        #expect(!config.isDenseLayer(1))
        #expect(config.isSlidingLayer(0))
        #expect(config.isSlidingLayer(1))
        #expect(config.isSlidingLayer(2))
        #expect(!config.isSlidingLayer(3))
        #expect(!config.isSlidingLayer(63))

        let jsonObj = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        let kv = try #require(KVCacheGeometry(config: jsonObj))
        #expect(kv.window == 512)
        #expect(kv.windowedElementsPerToken > 0)
        #expect(kv.elementsPerToken > 0)
    }

    @Test("Ergo footprint and MemoryEvaluator advise streaming and refuse 24 GB UMA")
    func memoryEvaluatorAnd24GBFitVerdict() async throws {
        let data = Data(ErgoTestFixtures.realErgoConfigJSON.utf8)
        let config = try JSONDecoder.json5().decode(ErgoConfiguration.self, from: data).validated()

        let footprint = config.footprint(contextTokens: 8192)
        #expect(footprint.requiresExpertStreaming)
        #expect(!footprint.fits24GBResident)
        #expect(!footprint.fitsWithStreaming)
        #expect(footprint.expertBytes > footprint.residentBytes)

        let footprint128 = config.footprint(contextTokens: 8192, workingSetBudget: ByteCount(116 * 1_073_741_824))
        #expect(footprint128.requiresExpertStreaming)
        #expect(footprint128.fitsWithStreaming)

        let rec24 = MemoryEvaluator.ergoRecommendation(for: .gb24)
        #expect(!rec24.fitsHost)
        #expect(rec24.requiresExpertStreaming)
        #expect(rec24.recommendedRepo == "Amazon-FMR/Ergo")

        let rec128 = MemoryEvaluator.ergoRecommendation(for: .gb128)
        #expect(rec128.fitsHost)
        #expect(rec128.requiresExpertStreaming)

        let ergoDef = try #require(ModelFitAnalyzer.ergoDefinition(for: "Amazon-FMR/Ergo"))
        let res24 = SystemProfiler.SystemResources(
            totalRAM: 24 * 1_073_741_824,
            availableRAM: 20 * 1_073_741_824,
            cpuCores: 10,
            gpuName: "Apple M4",
            gpuMemory: 24 * 1_073_741_824,
            diskSpace: 256 * 1_073_741_824,
            osVersion: "macOS 27",
            chipModel: "Apple M4"
        )
        let fitEval = await MemoryEvaluator().evaluate(definition: ergoDef, resources: res24)
        #expect(!fitEval.fitsInMemory)
        #expect(fitEval.fitLevel == .tooTight)
    }

    @Test("Registry, capabilities, HF coverage, source detection, and introspector recognize Ergo MXFP4")
    func metadataAndIntrospectorRegistration() async throws {
        await MLXInferenceEngine.registerAliases()
        #expect(await LLMTypeRegistry.shared.contains("ergo"))

        let caps = try #require(ModelCapabilities.of(modelType: "ergo"))
        #expect(caps.allows(.speculativeLookup))
        #expect(caps.allows(.batchedDecode))
        #expect(caps.allows(.promptCacheReuse))
        #expect(caps.allows(.kvQuantization))
        #expect(FeatureMatrixTests.Feature.quest.applies(to: .ergo))

        let entry = HFRepoSnapshotEntry(
            id: "Amazon-FMR/Ergo",
            metadata: HFRepoMetadata(pipelineTag: "text-generation", modelType: "ergo", tags: ["safetensors"])
        )
        #expect(HFReadinessClassifier.classify(entry: entry) == .go)

        let config = try JSONDecoder.json5().decode(ErgoConfiguration.self, from: Data(ErgoModel.tinyConfigJSON.utf8)).validated()
        let refModel = try #require(try TinyModel.make(.ergo) as? ErgoModel)
        let rawWeights = ErgoTestFixtures.makeRawErgoWeights(from: refModel, packedMXFP4: true)

        let dir = FileManager.default.temporaryDirectory.appending(path: "ergo-detect-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        var cfgObj = try #require(JSONSerialization.jsonObject(with: Data(ErgoModel.tinyConfigJSON.utf8)) as? [String: Any])
        cfgObj["quantization_config"] = ["quant_method": "mxfp4"]
        try JSONSerialization.data(withJSONObject: cfgObj).write(to: dir.appending(component: "config.json"))
        try save(arrays: rawWeights, metadata: [:], url: dir.appending(component: "model.safetensors"))

        #expect(try UniversalSourceReader.detect(at: dir).format == "mxfp4")

        let arch = try ArchitectureIntrospector().validateFailClosed(try TensorTopologyScanner().scan(directory: dir))
        #expect(arch.unmappedTensors.isEmpty)
        #expect(arch.confidence == 1.0)
        #expect(arch.attention?.variant == .gqa)
        #expect(arch.attention?.projectionLayout == .fusedQKV)
        #expect(arch.norms.hasQKNorm)
        #expect(arch.attention?.slidingWindow?.windowSize == 8)
        #expect(arch.moe?.expertLayout == .packed3DExperts)
        #expect(arch.quantization.primaryScheme == .mxfp4)
        #expect(arch.dimensions.numLayers == config.numHiddenLayers)
    }
}

@Suite("Ergo Forward, KV Cache, and Streaming Parity")
struct ErgoModelParityAndStreamingTests {
    @Test("Raw Ergo MXFP4 and BF16 sanitization match float reference and quantized switch outputs")
    func rawSanitizationAndForwardParity() throws {
        let ref = try #require(try TinyModel.make(.ergo) as? ErgoModel)
        let rawBF16 = ErgoTestFixtures.makeRawErgoWeights(from: ref, packedMXFP4: false)
        let config = ref.configuration

        let loadedBF16 = ErgoModel(config)
        let sanitizedBF16 = loadedBF16.sanitize(weights: rawBF16)
        try loadedBF16.update(parameters: ModuleParameters.unflattened(sanitizedBF16), verify: .all)
        eval(loadedBF16)

        let prompt = MLXArray([Int32(3), 17, 42, 9, 101, 55]).reshaped(1, 6)
        let refLogits = ref(prompt, cache: nil)
        let bf16Logits = loadedBF16(prompt, cache: nil)
        eval(refLogits, bf16Logits)
        #expect(abs(refLogits - bf16Logits).max().item(Float.self) < 1e-4)

        let quantizedRef = try #require(try TinyModel.make(.ergo) as? ErgoModel)
        let rawMXFP4 = ErgoTestFixtures.makeRawErgoWeights(from: quantizedRef, packedMXFP4: true)
        let loadedMXFP4 = ErgoModel(config)
        let sanitizedMXFP4 = loadedMXFP4.sanitize(weights: rawMXFP4)
        try loadedMXFP4.update(parameters: ModuleParameters.unflattened(sanitizedMXFP4), verify: .all)
        eval(loadedMXFP4)

        let qSwitch = try #require(loadedMXFP4.model.layers[1].mlp as? ErgoMoE)
        #expect(qSwitch.switchMLP.upProj is QuantizedSwitchLinear)
        #expect((qSwitch.switchMLP.upProj as? QuantizedSwitchLinear)?.mode == .mxfp4)

        let qRefLogits = quantizedRef(prompt, cache: nil)
        let qLoadedLogits = loadedMXFP4(prompt, cache: nil)
        eval(qRefLogits, qLoadedLogits)
        #expect(abs(qRefLogits - qLoadedLogits).max().item(Float.self) < 1e-4)
    }

    @Test("Ergo KV cache decode matches uncached forward pass across sliding and global layers")
    func kvCacheDecodeParity() throws {
        let model = try #require(try TinyModel.make(.ergo) as? ErgoModel)
        eval(model)
        let tokens: [Int32] = [1, 14, 29, 77, 103, 5, 64, 88, 12, 45, 91, 200]
        let fullIds = MLXArray(tokens).reshaped(1, tokens.count)
        let fullLogits = model(fullIds, cache: nil)[0..., -1, 0...]

        let cache = try model.newCache(parameters: nil)
        #expect(cache.count == model.configuration.numHiddenLayers)
        #expect(cache[0] is RotatingKVCache)
        #expect(cache[1] is KVCacheSimple)

        let prefill = MLXArray(Array(tokens.dropLast(3))).reshaped(1, tokens.count - 3)
        _ = model(prefill, cache: cache)
        var lastLogits = fullLogits
        for tok in tokens.suffix(3) {
            lastLogits = model(MLXArray([tok]).reshaped(1, 1), cache: cache)[0..., 0, 0...]
        }
        eval(fullLogits, lastLogits)
        #expect(abs(fullLogits - lastLogits).max().item(Float.self) < 1e-3)
    }

    @Test("Raw Amazon-FMR/Ergo MXFP4 checkpoint loads identically in resident RAM and --expert-streaming")
    func mxfp4ExpertStreamingParity() async throws {
        await MLXInferenceEngine.registerAliases()
        let dir = FileManager.default.temporaryDirectory.appending(path: "ergo-stream-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let base = try #require(try TinyModel.make(.ergo) as? ErgoModel)
        let rawWeights = ErgoTestFixtures.makeRawErgoWeights(from: base, packedMXFP4: true)
        try save(arrays: rawWeights, metadata: [:], url: dir.appending(component: "model.safetensors"))

        var cfgObj = try #require(JSONSerialization.jsonObject(with: Data(ErgoModel.tinyConfigJSON.utf8)) as? [String: Any])
        cfgObj["quantization_config"] = ["quant_method": "mxfp4"]
        try JSONSerialization.data(withJSONObject: cfgObj, options: [.sortedKeys]).write(to: dir.appending(component: "config.json"))
        #expect(ExpertStreamingLoader.canStream(dir))

        let loader = ByteTokenizerLoader()
        let resident = try await LLMModelFactory.shared.loadContainer(from: dir, using: loader)
        let streamedOpt = try await ExpertStreamingLoader.loadContainer(
            from: dir,
            streaming: ExpertStreaming(cacheBytes: ByteCount(256)),
            tokenizerLoader: loader
        )
        let streamed = try #require(streamedOpt)

        let prompt = [5, 19, 37, 82, 111, 14, 63, 28]
        let residentOut = try await resident.perform { try CacheBlendQualityTests.greedy(prompt, count: 6, model: $0.model) }
        let streamedOut = try await streamed.perform { try CacheBlendQualityTests.greedy(prompt, count: 6, model: $0.model) }
        let missesOpt = await streamed.perform { ExpertStreamingLoader.store(in: $0.model)?.stats.misses }
        let misses = try #require(missesOpt)
        #expect(residentOut == streamedOut)
        #expect(misses > 0)
    }
}
