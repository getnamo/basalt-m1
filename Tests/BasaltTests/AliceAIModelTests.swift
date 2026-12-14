import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("AliceAI-Foundation-80B-A3B (alice_ai) P1: config, architecture, cache layout, parity and sanitize (#982)", .serialized)
struct AliceAIModelTests {
    static let sequenceTokens: [Int32] = [5, 19, 42, 7, 88, 13, 64, 21, 9, 31, 200, 3, 3, 150, 77, 12, 44, 101, 6, 250]

    static let foundation80BConfigJSON = """
        {"model_type": "alice_ai", "vocab_size": 129024, "hidden_size": 2048, "num_hidden_layers": 48,
         "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
         "linear_num_key_heads": 32, "linear_num_value_heads": 32, "linear_key_head_dim": 128,
         "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4, "num_experts": 512,
         "num_experts_per_tok": 10, "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
         "block_attn_res_block_size": 4, "router_score_function": "sigmoid",
         "router_bias_correction": true, "kda_allow_negative_eigenvalues": false,
         "max_position_embeddings": 262144, "rope_theta": 1000000.0, "partial_rotary_factor": 0.25,
         "rms_norm_eps": 1e-6, "hidden_act": "silu", "tie_word_embeddings": false}
        """

    @Test("Foundation 80B config, aliases, KV geometry and validation rules match the AliceAI specification")
    func configDecodingAliasesAndValidation() throws {
        let full = try JSONDecoder.json5().decode(AliceAIConfiguration.self, from: Data(Self.foundation80BConfigJSON.utf8)).validated()
        #expect(full.modelType == "alice_ai" && full.rotaryDim == 64 && full.blockAttnResBlockSize == 4)
        #expect((0 ..< full.numHiddenLayers).filter { full.isFullAttentionLayer($0) } == [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47])
        #expect((0 ..< full.numHiddenLayers).filter { full.isLinearLayer($0) }.count == 36)

        let jsonWithTypes = try Self.foundationJSONWithLayerTypes(full)
        let geometry = try #require(KVCacheGeometry(config: jsonWithTypes))
        #expect(geometry.elementsPerToken == 12_288)
        #expect(geometry.fixedStateBytes == 78_151_680)

        let aliasJSON = """
            {"model_type": "alice-ai", "vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 4,
             "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
             "num_kda_heads": 2, "conv_kernel_size": 4, "n_routed_experts": 4, "num_experts_per_tok": 2,
             "moe_intermediate_size": 32, "n_layers_per_attn_res_block": 2}
            """
        let aliased = try JSONDecoder.json5().decode(AliceAIConfiguration.self, from: Data(aliasJSON.utf8)).validated()
        #expect(aliased.linearNumKeyHeads == 2 && aliased.linearNumValueHeads == 2)
        #expect(aliased.linearConvKernelDim == 4 && aliased.numExperts == 4 && aliased.blockAttnResBlockSize == 2)

        let badMutations: [(inout AliceAIConfiguration) -> Void] = [
            { $0.vocabSize = 0 },
            { $0.blockAttnResBlockSize = 0 },
            { $0.layerTypes = ["linear_attention"] },
            { $0.layerTypes = ["linear_attention", "linear_attention", "linear_attention", "unknown"] },
            { $0.numAttentionHeads = 5; $0.numKeyValueHeads = 2 },
            { $0.headDim = 16; $0.partialRotaryFactor = 0.1875 },
            { $0.linearNumKeyHeads = 3; $0.linearNumValueHeads = 4 },
            { $0.linearConvKernelDim = 1 },
            { $0.routerScoreFunction = "softmax" },
            { $0.numExpertsPerTok = 5 },
        ]
        for mutate in badMutations {
            var bad = aliased
            mutate(&bad)
            #expect(throws: BasaltError.self) { try bad.validateModelConfiguration() }
        }
    }

    @Test("Tiny alice_ai has 3 AliceAIKDACache + 1 KVCacheSimple, exact HF parameter keys and AnatomyScan report")
    func architectureAnatomyAndCacheLayout() throws {
        let model = try #require(try TinyModel.make(.aliceAI) as? AliceAIModel)
        #expect(model.loraLayers.count == 4 && model.kvHeads == [2, 2, 2, 2])
        let caches = try model.newCache(parameters: nil)
        #expect(caches.count == 4)
        #expect(caches.map { $0 is AliceAIKDACache } == [true, true, true, false])
        #expect(caches[3] is KVCacheSimple)

        let keys = Set(model.parameters().flattened().map(\.0))
        #expect(!keys.contains("model.layers.0.attn_res_proj.weight"))
        #expect(!keys.contains("model.layers.0.attn_res_norm_weight"))
        #expect(keys.contains("model.layers.0.mlp_res_proj.weight"))
        #expect(keys.contains("model.layers.1.attn_res_proj.weight"))
        #expect(keys.contains("model.layers.1.attn_res_norm_weight"))
        #expect(keys.contains("model.attnres_final.res_proj.weight"))
        #expect(keys.contains("model.attnres_final.res_norm_weight"))
        #expect(keys.contains("model.layers.0.linear_attn.a_log_bias"))
        #expect(keys.contains("model.layers.0.linear_attn.q_conv1d.weight"))
        #expect(keys.contains("model.layers.3.self_attn.q_norm.weight"))
        #expect(keys.contains("model.layers.0.mlp.experts.gate_up_proj.weight"))
        #expect(keys.contains("model.layers.0.mlp.shared_expert_gate.weight"))
        #expect(keys.contains("lm_head.weight"))

        _ = model(MLXArray(Self.sequenceTokens)[.newAxis], cache: caches)
        eval(caches.flatMap { $0.innerState() })
        for idx in 0 ..< 3 {
            let kdaCache = try #require(caches[idx] as? AliceAIKDACache)
            #expect(kdaCache[0]?.shape == [1, 3, 64] && kdaCache[1]?.shape == [1, 3, 64] && kdaCache[2]?.shape == [1, 3, 64])
            #expect(kdaCache[3]?.shape == [1, 2, 32, 32] && kdaCache[3]?.dtype == .float32)
        }
        let kvCache = try #require(caches[3] as? KVCacheSimple)
        #expect(kvCache.state.count == 2 && kvCache.state[0].shape == [1, 2, Self.sequenceTokens.count, 16])

        let scan = AnatomyScan(model: model, caches: try model.newCache(parameters: nil))
        let configJSON = try #require(try JSONSerialization.jsonObject(with: Data(TinyModel.Family.aliceAI.config.utf8)) as? [String: Any])
        let anatomy = scan.anatomy(config: configJSON)
        #expect(anatomy.hiddenSize == 64 && anatomy.layers.count == 4)
        #expect(anatomy.layers.map(\.kind) == ["linear attention", "linear attention", "linear attention", "full attention"])
        #expect(anatomy.layers.allSatisfy { $0.experts == 4 })
    }

    @Test("Full forward matches stepped and chunked cached decode with relativeGap < 1e-3 and exact argmax",
          arguments: [[1], [3], [7], [2, 5, 1, 4, 8]])
    func decodeParityAcrossCutPatterns(cuts: [Int]) throws {
        let model = try TinyModel.make(.aliceAI)
        let full = model(MLXArray(Self.sequenceTokens)[.newAxis], cache: nil).asType(.float32)
        let caches = try model.newCache(parameters: nil)
        var pieces: [MLXArray] = []
        var cursor = 0
        var cutIndex = 0
        while cursor < Self.sequenceTokens.count {
            let step = cuts[cutIndex % cuts.count]
            let end = min(Self.sequenceTokens.count, cursor + step)
            let slice = Array(Self.sequenceTokens[cursor ..< end])
            pieces.append(model(MLXArray(slice)[.newAxis], cache: caches).asType(.float32))
            cursor = end
            cutIndex += 1
        }
        let stepped = concatenated(pieces, axis: 1)
        let maxAbs = abs(stepped - full).max().item(Float.self)
        let denom = max(abs(full).max().item(Float.self), 1e-6)
        #expect(stepped.shape == [1, Self.sequenceTokens.count, 256])
        #expect(maxAbs / denom < 1e-3, "cuts \(cuts) relative gap \(maxAbs / denom)")
        #expect(maxAbs < 1e-4, "cuts \(cuts) abs gap \(maxAbs)")
        #expect(argMax(stepped, axis: -1).asArray(Int32.self) == argMax(full, axis: -1).asArray(Int32.self))
    }

    @Test("GPU KDA kernel matches stock MLX ops and optional variants decode identically full vs T=1")
    func kernelVsStockOpsAndArchitectureVariants() throws {
        let model = try #require(try TinyModel.make(.aliceAI) as? AliceAIModel)
        let tokens = MLXArray(Self.sequenceTokens)[.newAxis]
        let kernelLogits = model.forward(tokens, cache: nil, useKernel: true).asType(.float32)
        let stockLogits = model.forward(tokens, cache: nil, useKernel: false).asType(.float32)
        let kernelGap = abs(kernelLogits - stockLogits).max().item(Float.self)
        #expect(kernelGap < 1e-4, "kernel vs stock ops gap \(kernelGap)")
        #expect(argMax(kernelLogits, axis: -1).asArray(Int32.self) == argMax(stockLogits, axis: -1).asArray(Int32.self))

        let variants: [String] = [
            #""kda_allow_negative_eigenvalues": true, "tie_word_embeddings": true, "#,
            #""linear_num_key_heads": 2, "linear_num_value_heads": 4, "router_bias_correction": false, "#,
        ]
        let short = Array(Self.sequenceTokens.prefix(8))
        for extra in variants {
            let variant = try TinyModel.make(.aliceAI, adding: extra)
            let full = variant(MLXArray(short)[.newAxis], cache: nil).asType(.float32)
            let caches = try variant.newCache(parameters: nil)
            let stepped = concatenated(short.map { variant(MLXArray([$0]).reshaped(1, 1), cache: caches).asType(.float32) }, axis: 1)
            #expect(abs(stepped - full).max().item(Float.self) < 1e-4)
            #expect(argMax(stepped, axis: -1).asArray(Int32.self) == argMax(full, axis: -1).asArray(Int32.self))
        }
    }

    @Test("Block AttnRes projections materially affect logits and depth mixing matches CPU reference")
    func blockAttnResIsNonTrivialAndMatchesCPU() throws {
        let model = try #require(try TinyModel.make(.aliceAI) as? AliceAIModel)
        let input = MLXArray(Array(Self.sequenceTokens.prefix(8)))[.newAxis]
        let baseline = model(input, cache: nil).asType(.float32)
        let origParams = Dictionary(uniqueKeysWithValues: model.parameters().flattened())

        for key in ["model.layers.1.attn_res_proj.weight", "model.layers.0.mlp_res_proj.weight", "model.attnres_final.res_proj.weight"] {
            let original = try #require(origParams[key])
            let copy = original + MLXArray(Float(0), dtype: original.dtype)
            eval(copy)
            let perturbed = copy + MLXArray(Float(1.5), dtype: original.dtype)
            model.update(parameters: ModuleParameters.unflattened([(key, perturbed)]))
            let shifted = model(input, cache: nil).asType(.float32)
            #expect(abs(shifted - baseline).max().item(Float.self) > 1e-4, "\(key) had no effect")
            model.update(parameters: ModuleParameters.unflattened([(key, copy)]))
        }

        let s0 = MLXArray([Float](arrayLiteral: 0.5, -1.0, 0.25, 0.75), [1, 1, 4])
        let s1 = MLXArray([Float](arrayLiteral: -0.2, 0.8, 1.2, -0.4), [1, 1, 4])
        let partial = MLXArray([Float](arrayLiteral: 0.9, 0.1, -0.6, 0.3), [1, 1, 4])
        let proj = Linear(4, 1, bias: false)
        proj.update(parameters: ModuleParameters.unflattened([("weight", MLXArray([Float](arrayLiteral: 0.4, -0.7, 0.2, 0.9), [1, 4]))]))
        let normW = MLXArray([Float](arrayLiteral: 1.1, 0.9, 1.2, 0.8), [4])
        let got = AliceAIBlockAttnRes.mix(completed: [s0, s1], partial: partial, projection: proj, normWeight: normW, eps: 1e-6).asArray(Float.self)
        let expected = Self.cpuDepthMix(sources: [[0.5, -1.0, 0.25, 0.75], [-0.2, 0.8, 1.2, -0.4], [0.9, 0.1, -0.6, 0.3]],
                                        query: [0.4, -0.7, 0.2, 0.9], norm: [1.1, 0.9, 1.2, 0.8], eps: 1e-6)
        let maxErr = zip(got, expected).map { abs($0 - $1) }.max() ?? 0
        #expect(maxErr < 1e-5, "Block AttnRes CPU mismatch \(maxErr)")
    }
}

extension AliceAIModelTests {
    @Test("Sanitize handles unfused per-expert checkpoints matching SwitchGLU, switch_mlp, HF bare tensors and 4-bit packed weights")
    func sanitizeUnfusedExpertsAndPackedRoundTrip() throws {
        let source = try #require(try TinyModel.make(.aliceAI) as? AliceAIModel)
        let config = source.configuration
        let raw = Dictionary(uniqueKeysWithValues: source.parameters().flattened())
        let expectedLogits = source(MLXArray(Self.sequenceTokens)[.newAxis], cache: nil).asType(.float32)

        let unfused = try Self.makeUnfusedAndHFCheckpoint(raw, config: config)
        let restored = AliceAIModel(config)
        let sanitized = restored.sanitize(weights: unfused)
        try restored.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.all])
        eval(restored)
        let restoredLogits = restored(MLXArray(Self.sequenceTokens)[.newAxis], cache: nil).asType(.float32)
        #expect(abs(restoredLogits - expectedLogits).max().item(Float.self) < 1e-4)
        #expect(argMax(restoredLogits, axis: -1).asArray(Int32.self) == argMax(expectedLogits, axis: -1).asArray(Int32.self))

        let layer0GateUp = try #require(raw["model.layers.0.mlp.experts.gate_up_proj.weight"])
        let layer0Down = try #require(raw["model.layers.0.mlp.experts.down_proj.weight"])
        let splitGU = split(layer0GateUp, parts: 2, axis: 1)
        let switchGLU = SwitchGLU(inputDims: config.hiddenSize, hiddenDims: config.moeIntermediateSize, numExperts: config.numExperts, bias: false)
        try switchGLU.update(parameters: ModuleParameters.unflattened([
            ("gate_proj.weight", splitGU[0]), ("up_proj.weight", splitGU[1]), ("down_proj.weight", layer0Down),
        ]), verify: [.all])
        let probeX = withRandomState(MLXRandom.RandomState(seed: 42)) { MLXRandom.normal([1, 6, config.hiddenSize]) }
        let indices = MLXArray([Int32](arrayLiteral: 0, 2, 1, 3, 2, 0, 3, 1, 0, 1, 2, 3), [1, 6, 2])
        let fusedOut = source.model.layers[0].mlp.experts(probeX, indices: indices).asType(.float32)
        let gluOut = switchGLU(probeX, indices).asType(.float32)
        #expect(abs(fusedOut - gluOut).max().item(Float.self) < 1e-4)

        let packed = try Self.makePackedTinyModel()
        let packedLogits = packed(MLXArray(Self.sequenceTokens)[.newAxis], cache: nil).asType(.float32)
        let packedWeights = Dictionary(uniqueKeysWithValues: packed.parameters().flattened())
        let reloaded = AliceAIModel(config)
        let reloadedSanitized = reloaded.sanitize(weights: packedWeights)
        try reloaded.update(parameters: ModuleParameters.unflattened(reloadedSanitized), verify: [.all])
        eval(reloaded)
        let modules = Dictionary(uniqueKeysWithValues: reloaded.namedModules())
        #expect(modules["model.layers.0.mlp.experts.gate_up_proj"] is any Quantized)
        #expect(modules["model.layers.0.linear_attn.q_proj"] is any Quantized)
        #expect(!(modules["model.layers.0.mlp.gate"] is any Quantized))
        #expect(abs(reloaded(MLXArray(Self.sequenceTokens)[.newAxis], cache: nil).asType(.float32) - packedLogits).max().item(Float.self) == 0)
    }

    @Test("Registry, ModelCapabilities and 2-turn engine prompt cache reuse pass cleanly with zero invariant violations")
    func engineTwoTurnPromptCacheReuseAndCapabilities() async throws {
        await MLXInferenceEngine.registerAliases()
        for type in AliceAIModel.supportedModelTypes {
            #expect(await LLMTypeRegistry.shared.contains(type))
            #expect(!(await VLMTypeRegistry.shared.contains(type)))
            let caps = try #require(ModelCapabilities.of(modelType: type))
            #expect(caps.allows(.promptCacheReuse) && caps.allows(.grammarJumpForward))
            #expect(!caps.allows(.kvQuantization) && !caps.allows(.speculativeLookup) && !caps.allows(.batchedDecode))
        }
        #expect(throws: BasaltError.self) {
            try ModelCapabilities.refuseUnverifiedKVBits(.q4, modelType: "alice_ai", path: "alice")
        }

        let engine = MLXInferenceEngine(EngineConfiguration(promptCacheBytes: 1 << 30))
        await engine.attach(try TinyModel.container(.aliceAI), profile: AliceAIProfile())
        let first = try await engine.generate(request: greedy(Conversation.firstTurn, key: "alice"))
        let reused = try await engine.generate(request: greedy(Conversation.afterToolCall, key: "alice"))
        let fresh = try await engine.generate(request: greedy(Conversation.afterToolCall, key: nil))
        #expect(first.cachedPromptTokens == 0)
        #expect(reused.cachedPromptTokens == TinyModel.tokens(Conversation.firstTurn).count - 1)
        #expect(fresh.cachedPromptTokens == 0)
        #expect(reused.generatedText == fresh.generatedText)
        #expect(await engine.checkInvariants(idle: true) == [])
    }

    private static func foundationJSONWithLayerTypes(_ config: AliceAIConfiguration) throws -> [String: Any] {
        var dict = try #require(try JSONSerialization.jsonObject(with: Data(Self.foundation80BConfigJSON.utf8)) as? [String: Any])
        dict["layer_types"] = config.layerTypes
        return dict
    }

    private static func makeUnfusedAndHFCheckpoint(
        _ raw: [String: MLXArray],
        config: AliceAIConfiguration
    ) throws -> [String: MLXArray] {
        var out = raw
        func take(_ key: String) throws -> MLXArray {
            let value = out.removeValue(forKey: key)
            return try #require(value)
        }
        for key in Array(out.keys) where key.hasSuffix("_conv1d.weight") {
            let weight = try take(key)
            out[key] = weight.swappedAxes(1, 2)
        }
        let l0GateUp = try take("model.layers.0.mlp.experts.gate_up_proj.weight")
        let l0Down = try take("model.layers.0.mlp.experts.down_proj.weight")
        let halves = split(l0GateUp, parts: 2, axis: 1)
        for expert in 0 ..< config.numExperts {
            out["model.layers.0.mlp.experts.\(expert).gate_proj.weight"] = halves[0][expert]
            out["model.layers.0.mlp.experts.\(expert).up_proj.weight"] = halves[1][expert]
            out["model.layers.0.mlp.experts.\(expert).down_proj.weight"] = l0Down[expert]
        }
        let l1GateUp = try take("model.layers.1.mlp.experts.gate_up_proj.weight")
        let l1Down = try take("model.layers.1.mlp.experts.down_proj.weight")
        let l1Halves = split(l1GateUp, parts: 2, axis: 1)
        out["model.layers.1.mlp.switch_mlp.gate_proj.weight"] = l1Halves[0]
        out["model.layers.1.mlp.switch_mlp.up_proj.weight"] = l1Halves[1]
        out["model.layers.1.mlp.switch_mlp.down_proj.weight"] = l1Down
        out["model.layers.2.mlp.experts.gate_up_proj"] = try take("model.layers.2.mlp.experts.gate_up_proj.weight")
        out["model.layers.2.mlp.experts.down_proj"] = try take("model.layers.2.mlp.experts.down_proj.weight")
        out["mtp.fc.weight"] = MLXArray.zeros([64, 128])
        out["model.layers.4.mlp_res_proj.weight"] = MLXArray.zeros([1, 64])
        return out
    }

    private static func makePackedTinyModel() throws -> AliceAIModel {
        let source = try #require(try TinyModel.make(.aliceAI) as? AliceAIModel)
        quantize(model: source, groupSize: 32, bits: 4, mode: .affine) { path, module in
            guard !path.contains("_conv1d"), !path.contains("mlp.gate") else { return false }
            return module is Linear || module is Embedding || module is SwitchLinear
        }
        eval(source)
        return source
    }

    private static func cpuDepthMix(sources: [[Double]], query: [Double], norm: [Double], eps: Double) -> [Float] {
        let dims = query.count
        let scores: [Double] = sources.map { row in
            let rms = (row.reduce(0.0) { $0 + $1 * $1 } / Double(dims) + eps).squareRoot()
            return (0 ..< dims).reduce(0.0) { acc, i in acc + (row[i] / rms * norm[i]) * query[i] }
        }
        let maxScore = scores.max() ?? 0
        let exps = scores.map { exp($0 - maxScore) }
        let sumExp = exps.reduce(0.0, +)
        let weights = exps.map { $0 / sumExp }
        return (0 ..< dims).map { d in
            Float(zip(sources, weights).reduce(0.0) { $0 + $1.0[d] * $1.1 })
        }
    }
}

@Suite("AliceAI-Foundation-80B-A3B (alice_ai) P3: AliceAIProfile, CoT markers, stops and tool-call scanner (#982)")
struct AliceAIProfileTests {
    @Test("ModelProfileRegistry detects alice_ai and aliceai variants with trailing rstrip, CoT markers and stop strings")
    func profileRegistryAndProperties() throws {
        for modelType in ["alice_ai", "alice-ai", "aliceai", "AliceAI-Foundation-80B-A3B-Base"] {
            let profile = try #require(ModelProfileRegistry.profile(forModelType: modelType) as? AliceAIProfile)
            #expect(profile.name == "alice_ai")
            #expect(profile.stripsTrailingPromptWhitespace)
            #expect(profile.thinkingMarkers.open == ["[COT_START]"])
            #expect(profile.thinkingMarkers.close == ["[COT_END]"])
            #expect(profile.stopStrings == ["</s>", "\n\n user:"])
            #expect(profile.writesToolCallsAsText && profile.textToolCallStyle == .aliceAI)
            #expect(profile.defaultMaxTokens == 32_768 && profile.defaultMinP == nil)
        }

        let profile = AliceAIProfile()
        #expect(profile.templateContext(for: .modelDefault).isEmpty)
        #expect(profile.templateContext(for: .disabled)["enable_thinking"] as? Bool == false)
        #expect(profile.templateContext(for: .effort("high"))["enable_thinking"] as? Bool == true)
        #expect(profile.templateContext(for: .effort("none"))["enable_thinking"] as? Bool == false)
        #expect(MLXInferenceEngine.normalizedRawPrompt("prompt   \n\t ", stripTrailing: profile.stripsTrailingPromptWhitespace) == "prompt")
    }

    @Test("AliceAI reasoning protocol uses [COT_START]/[COT_END] with [TOOL_CALL_START] implicit close and splits across chunks")
    func reasoningProtocolAndThinkingSplitter() throws {
        let protocolConfig = try #require(MLXInferenceEngine.reasoningProtocol(for: AliceAIProfile()))
        #expect(protocolConfig.startDelimiter == "[COT_START]")
        #expect(protocolConfig.endDelimiter == "[COT_END]")
        #expect(protocolConfig.implicitEndDelimiters == ["[TOOL_CALL_START]"])
        #expect(protocolConfig.budgetTransition != nil)

        var splitter = ThinkingSplitter(startsThinking: false)
        let chunks = ["[COT_", "START]step 1\nstep 2[COT_", "END]\nFinal answer."]
        let segments = chunks.flatMap { splitter.feed($0) } + splitter.feed("", final: true)
        let (reasoning, answer) = segments.reduce(into: ("", "")) { acc, segment in
            switch segment {
            case .reasoning(let t): acc.0 += t
            case .answer(let t): acc.1 += t
            }
        }
        #expect(reasoning == "step 1\nstep 2")
        #expect(answer == "Final answer.")
    }

    @Test("StopStringMatcher and AliceAIToolCallScanner handle split chunk boundaries cleanly")
    func stopStringsAndToolCallScanner() throws {
        for stop in AliceAIProfile.defaultStopStrings {
            let full = "Answer body" + stop + "ignored tail"
            var matcher = try #require(StopStringMatcher(stops: AliceAIProfile.defaultStopStrings))
            var emitted = ""
            var stopped = false
            for scalar in full.unicodeScalars {
                let res = matcher.feed(String(scalar))
                emitted += res.text
                if res.stopped { stopped = true; break }
            }
            if !stopped { emitted += matcher.finish() }
            #expect(stopped && emitted == "Answer body")
        }

        let toolText = "Checking.\n[TOOL_CALL_START]search\n{\"q\":\"a}b\",\"n\":2}\n[TOOL_CALL_START]read\n{\"id\":7}"
        var scanner = AliceAIToolCallScanner()
        var scanned: [StreamChunk] = []
        for ch in toolText { scanned += scanner.feed(String(ch)) }
        scanned += scanner.finish()
        let calls = scanned.compactMap { chunk -> ToolCallOutput? in
            if case .toolCall(let call) = chunk { return call }
            return nil
        }
        #expect(calls.map(\.name) == ["search", "read"])
        #expect(calls.map(\.arguments) == [#"{"n":2,"q":"a}b"}"#, #"{"id":7}"#])
    }

    @Test("GenerationRelay applies AliceAIProfile CoT markers, [TOOL_CALL_START] scanner and stop strings")
    func generationRelayAppliesAliceAIProfile() throws {
        let profile = AliceAIProfile()
        let request = GenerationRequest(prompt: "p", tools: [ToolDefinition(name: "search")])
        var relay = GenerationRelay(GenerationRelay.Setup(
            request: request,
            textToolCallStyle: profile.textToolCallStyle,
            stopStrings: profile.stopStrings
        ))
        let script: [Generation] = [
            .chunk("[COT_START]plan[COT_END]"),
            .chunk("Calling.\n[TOOL_CALL_START]search\n{\"q\":\"alice\"}"),
            .chunk("\n\n us"),
            .chunk("er: next turn"),
        ]
        var chunks: [StreamChunk] = []
        var steps = 0
        for item in script {
            steps += 1
            let step = relay.step(item)
            chunks += step.chunks
            if step.stops { break }
        }
        chunks += relay.finish()
        let response = relay.response(
            generationTime: 1, timeToFirstToken: 0.2,
            memory: GenerationResponse.MemoryUsage(peakBytes: 0, activeBytes: 0, cacheBytes: 0),
            reasoningTokens: nil, forcedTokens: nil, modelModified: false
        )
        #expect(steps == 4 && response.finishReason == .stop)
        #expect(relay.reasoningText == "plan")
        let emittedCalls = chunks.compactMap { chunk -> ToolCallOutput? in
            if case .toolCall(let c) = chunk { return c }
            return nil
        }
        #expect(emittedCalls.count == 1 && emittedCalls[0].name == "search" && emittedCalls[0].arguments == #"{"q":"alice"}"#)
        let emittedText = chunks.compactMap { chunk -> String? in
            if case .text(let t) = chunk { return t }
            return nil
        }.joined()
        #expect(!emittedText.contains("user:"))
    }
}

@Suite("AliceAI-Foundation-80B-A3B (alice_ai) P2: bare HF BF16 conversion (Q4 + mixed Q2) and streamed-expert parity (#982)", .serialized)
struct AliceAIStreamingAndConversionTests {
    static func writeBareHFDirectory() throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("alice-ai-hf-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try Data(TinyModel.Family.aliceAIConfig.utf8).write(to: dir.appendingPathComponent("config.json"))
        let model = try TinyModel.make(.aliceAI)
        let flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        var hfWeights: [String: MLXArray] = [:]
        for (key, value) in flat {
            if key.hasSuffix(".mlp.experts.gate_up_proj.weight") || key.hasSuffix(".mlp.experts.down_proj.weight") {
                hfWeights[String(key.dropLast(".weight".count))] = value
            } else {
                hfWeights[key] = value
            }
        }
        try save(arrays: hfWeights, url: dir.appendingPathComponent("model.safetensors"))
        return dir
    }

    @Test("ModelFitAnalyzer recognizes both bare HF and quantized stacked experts while keeping shared experts and router resident")
    func expertKeysAndStackedSummary() throws {
        #expect(ModelFitAnalyzer.isStackedExpertKey("model.layers.0.mlp.experts.gate_up_proj"))
        #expect(ModelFitAnalyzer.isStackedExpertKey("model.layers.0.mlp.experts.down_proj"))
        #expect(ModelFitAnalyzer.isStackedExpertKey("model.layers.0.mlp.experts.gate_up_proj.weight"))
        #expect(ModelFitAnalyzer.isStackedExpertKey("model.layers.0.mlp.experts.down_proj.scales"))
        #expect(!ModelFitAnalyzer.isStackedExpertKey("model.layers.0.mlp.shared_expert.gate_proj.weight"))
        #expect(!ModelFitAnalyzer.isStackedExpertKey("model.layers.0.mlp.gate.weight"))

        let dir = try Self.writeBareHFDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        #expect(ExpertStreamingLoader.canStream(dir))
        let summary = try #require(ModelFitAnalyzer.stackedExperts(in: dir))
        #expect(summary.expertBytes > .zero && summary.residentWeights > .zero)
    }

    @Test("WeightConverter quantizes bare HF alice_ai 3D experts to Q4 and mixed Q2, and streamed experts match resident bitwise")
    func convertAndStreamBareHFAndQ4() async throws {
        await MLXInferenceEngine.registerAliceAIAliases()
        let hfDir = try Self.writeBareHFDirectory()
        let q4Dir = FileManager.default.temporaryDirectory.appendingPathComponent("alice-ai-q4-\(UUID().uuidString)")
        let q2Dir = FileManager.default.temporaryDirectory.appendingPathComponent("alice-ai-q2-\(UUID().uuidString)")
        defer {
            try? FileManager.default.removeItem(at: hfDir)
            try? FileManager.default.removeItem(at: q4Dir)
            try? FileManager.default.removeItem(at: q2Dir)
        }

        _ = try WeightConverter(precision: .affine(bits: 4, groupSize: 32)).run(source: hfDir, output: q4Dir)
        let q4Arrays = try loadArrays(url: q4Dir.appendingPathComponent("model.safetensors"))
        #expect(q4Arrays["model.layers.0.mlp.experts.gate_up_proj.weight"] != nil)
        #expect(q4Arrays["model.layers.0.mlp.experts.gate_up_proj.scales"] != nil)
        #expect(q4Arrays["model.layers.0.mlp.experts.down_proj.scales"] != nil)
        #expect(q4Arrays["model.layers.0.mlp.experts.gate_up_proj"] == nil)
        #expect(ExpertStreamingLoader.canStream(q4Dir))

        let mixed = MixedBits(low: 2, high: 4, groupSize: 32, budgetBytes: 400_000)
        _ = try WeightConverter(precision: .mixed(mixed)).run(source: hfDir, output: q2Dir)
        let q2Arrays = try loadArrays(url: q2Dir.appendingPathComponent("model.safetensors"))
        #expect(q2Arrays["model.layers.0.mlp.experts.gate_up_proj.scales"] != nil)
        #expect(q2Arrays["model.layers.0.mlp.experts.down_proj.scales"] != nil)
        #expect(ExpertStreamingLoader.canStream(q2Dir))

        for (directory, expectQuantized) in [(hfDir, false), (q4Dir, true)] {
            let resident = try await ExpertStreamingParityTests.outputs(
                try await loadModelContainer(from: directory, using: ByteTokenizerLoader())
            )
            let full = try await ExpertStreamingParityTests.streamed(directory, cache: ByteCount(1 << 30))
            let total = try #require(await full.perform { ExpertStreamingLoader.store(in: $0.model)?.expertBytes })
            let quantizedFlags = await full.perform { ExpertStreamingLoader.store(in: $0.model)?.layouts.map { $0.quantization != nil } }
            #expect(quantizedFlags == Array(repeating: expectQuantized, count: 8))
            for cache in [ByteCount(1 << 30), total / 2, ByteCount(1)] {
                let container = cache == ByteCount(1 << 30) ? full : try await ExpertStreamingParityTests.streamed(directory, cache: cache)
                let streamed = try await ExpertStreamingParityTests.outputs(container)
                #expect(streamed.tokens == resident.tokens)
                #expect(streamed.logits == resident.logits)
                let stats = try #require(await container.perform { ExpertStreamingLoader.store(in: $0.model)?.stats })
                #expect(stats.misses > 0)
                #expect(cache != ByteCount(1) || stats.hits == 0)
            }
        }
    }

    @Test("WeightConverter keeps bare stacked expert keys dense for non-AliceAI families (Gemma 4, Qwen3.5-MoE) (#982)")
    func nonAliceAIBareExpertsStayDense() throws {
        #expect(!WeightConverter.isLinearPath("model.language_model.layers.0.experts.gate_up_proj"))
        #expect(WeightConverter.isLinearPath("model.layers.0.mlp.experts.gate_up_proj", allowBareExperts: true))

        for (modelType, key) in [
            ("gemma4", "model.language_model.layers.0.experts.gate_up_proj"),
            ("qwen3_5_moe", "model.layers.0.mlp.experts.gate_up_proj"),
        ] {
            let src = FileManager.default.temporaryDirectory.appendingPathComponent("bare-\(modelType)-src-\(UUID().uuidString)")
            let dst = FileManager.default.temporaryDirectory.appendingPathComponent("bare-\(modelType)-dst-\(UUID().uuidString)")
            try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)
            defer {
                try? FileManager.default.removeItem(at: src)
                try? FileManager.default.removeItem(at: dst)
            }
            try Data("{\"model_type\": \"\(modelType)\"}".utf8).write(to: src.appendingPathComponent("config.json"))
            let expert = MLXArray.ones([4, 64, 32], dtype: .bfloat16)
            let linear = MLXArray.ones([32, 32], dtype: .bfloat16)
            try save(arrays: [key: expert, "model.layers.0.self_attn.q_proj.weight": linear], url: src.appendingPathComponent("model.safetensors"))
            _ = try WeightConverter(precision: .affine(bits: 4, groupSize: 32)).run(source: src, output: dst)
            let out = try loadArrays(url: dst.appendingPathComponent("model.safetensors"))
            #expect(out[key] != nil && out[key]?.dtype == .bfloat16)
            #expect(out[key + ".weight"] == nil && out[key + ".scales"] == nil)
            #expect(out["model.layers.0.self_attn.q_proj.scales"] != nil)
        }
    }
}
