import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private struct MiniCPM5TinySpec: Sendable {
    var modelType = "minicpm5_moe"
    var vocabSize = 128
    var hiddenSize = 32
    var intermediateSize = 64
    var moeIntermediateSize = 32
    var numHiddenLayers = 3
    var numAttentionHeads = 4
    var numKeyValueHeads = 2
    var headDim = 8
    var numExperts = 6
    var numExpertsPerTok = 2
    var numSharedExperts = 1
    var firstKDenseReplace = 1
    var routedScalingFactor: Float = 3.66
    var normTopkProb = true
    var nGroup = 1
    var topkGroup = 1
    var scoringFunc = "sigmoid"
    var useGatedAttention = true
    var useQKNorm = false
    var tieWordEmbeddings = false
    var scaleEmb: Float = 1.0
    var scaleDepth: Float? = nil
    var dimModelBase: Int? = nil
}

private enum MiniCPM5TestFixtures {
    static func real15BConfigJSON() -> String {
        """
        {
          "architectures": ["MiniCPM5MoeForCausalLM"],
          "model_type": "minicpm5_moe", "vocab_size": 130560, "hidden_size": 2048,
          "intermediate_size": 8192, "num_hidden_layers": 28, "num_attention_heads": 32,
          "num_key_value_heads": 2, "head_dim": 128, "moe_intermediate_size": 512,
          "n_routed_experts": 160, "num_experts_per_tok": 16, "n_shared_experts": 1,
          "first_k_dense_replace": 1, "routed_scaling_factor": 3.66, "norm_topk_prob": true,
          "n_group": 1, "topk_group": 1, "scoring_func": "sigmoid",
          "rope_theta": 5000000.0, "max_position_embeddings": 524288,
          "rms_norm_eps": 1e-6, "tie_word_embeddings": false, "use_gated_attention": true
        }
        """
    }

    static func configData(_ spec: MiniCPM5TinySpec = MiniCPM5TinySpec()) throws -> Data {
        var obj: [String: Any] = [
            "model_type": spec.modelType, "vocab_size": spec.vocabSize,
            "hidden_size": spec.hiddenSize, "intermediate_size": spec.intermediateSize,
            "moe_intermediate_size": spec.moeIntermediateSize, "num_hidden_layers": spec.numHiddenLayers,
            "num_attention_heads": spec.numAttentionHeads, "num_key_value_heads": spec.numKeyValueHeads,
            "head_dim": spec.headDim, "n_routed_experts": spec.numExperts,
            "num_experts_per_tok": spec.numExpertsPerTok, "n_shared_experts": spec.numSharedExperts,
            "first_k_dense_replace": spec.firstKDenseReplace, "routed_scaling_factor": spec.routedScalingFactor,
            "norm_topk_prob": spec.normTopkProb, "n_group": spec.nGroup, "topk_group": spec.topkGroup,
            "scoring_func": spec.scoringFunc, "use_gated_attention": spec.useGatedAttention,
            "use_qk_norm": spec.useQKNorm, "tie_word_embeddings": spec.tieWordEmbeddings,
            "rms_norm_eps": 1e-6, "rope_theta": 5000000.0, "max_position_embeddings": 4096,
            "scale_emb": spec.scaleEmb, "dim_model_base": spec.dimModelBase ?? spec.hiddenSize,
        ]
        if let scaleDepth = spec.scaleDepth { obj["scale_depth"] = scaleDepth }
        return try JSONSerialization.data(withJSONObject: obj)
    }

    static func decodeConfig(_ spec: MiniCPM5TinySpec = MiniCPM5TinySpec()) throws -> MiniCPM5Configuration {
        try JSONDecoder.json5().decode(MiniCPM5Configuration.self, from: try configData(spec)).validated()
    }

    static func makeModel(_ spec: MiniCPM5TinySpec = MiniCPM5TinySpec(), seed: UInt64 = 1185) throws -> MiniCPM5MoEModel {
        let data = try configData(spec)
        return try withRandomState(MLXRandom.RandomState(seed: seed)) {
            let model = try MiniCPM5MoEModel(configurationData: data)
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
            eval(model)
            return model
        }
    }

    static func copyParameters(from source: Module, to destination: Module) throws {
        let params = source.parameters().flattened().map { ($0.0, $0.1) }
        try destination.update(parameters: ModuleParameters.unflattened(params), verify: [.all])
        eval(destination)
    }

    static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let diff = abs(lhs.asType(.float32) - rhs.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func greedyDecode(model: MiniCPM5MoEModel, prompt: [Int32], steps: Int) throws -> ([Int32], [Float]) {
        let cache = try model.newCache(parameters: nil)
        var logits = model(MLXArray(prompt)[.newAxis], cache: cache)[0, -1].asType(.float32)
        eval(logits)
        var tokens: [Int32] = []
        var lastLogits: [Float] = []
        for step in 0 ..< steps {
            let nextToken = argMax(logits, axis: -1).item(Int32.self)
            tokens.append(nextToken)
            if step == steps - 1 {
                lastLogits = logits.asArray(Float.self)
                break
            }
            logits = model(MLXArray([nextToken])[.newAxis], cache: cache)[0, -1].asType(.float32)
            eval(logits)
        }
        return (tokens, lastLogits)
    }

    static func teacherBatch(model: any LanguageModel, tokens: [Int32], topK: Int = 32) -> PVTeacherBatch {
        let logits = model(LMInput.Text(tokens: MLXArray(tokens)[.newAxis]), cache: nil, state: nil)
            .logits[0].asType(.float32)
        let lse = logSumExp(logits, axis: -1, keepDims: true)
        let topIdx = argPartition(-logits, kth: topK - 1, axis: -1)[0..., 0 ..< topK]
        let topVal = takeAlong(logits, topIdx, axis: -1) - lse
        eval(topIdx, topVal)
        return PVTeacherBatch(
            tokens: tokens, topIDs: topIdx.asArray(Int32.self),
            topLogprobs: topVal.asArray(Float.self), seqLen: tokens.count, topK: topK
        )
    }
}

@Suite("MiniCPM5 Configuration & Validation")
struct MiniCPM5ConfigurationTests {
    @Test("Decodes real openbmb/MiniCPM5-15B-A2.5B config and sparse MoE layout")
    func decodesRealConfig() throws {
        let data = try #require(MiniCPM5TestFixtures.real15BConfigJSON().data(using: .utf8))
        let config = try JSONDecoder.json5().decode(MiniCPM5Configuration.self, from: data).validated()

        #expect(config.modelType == "minicpm5_moe")
        #expect(config.vocabSize == 130560)
        #expect(config.hiddenSize == 2048 && config.intermediateSize == 8192)
        #expect(config.numHiddenLayers == 28 && config.numAttentionHeads == 32)
        #expect(config.numKeyValueHeads == 2 && config.headDim == 128)
        #expect(config.useGatedAttention)
        #expect(config.numExperts == 160 && config.numExpertsPerTok == 16)
        #expect(config.moeIntermediateSize == 512 && config.numSharedExperts == 1)
        #expect(config.sharedExpertIntermediateSize == 512 && config.firstKDenseReplace == 1)
        #expect(abs(config.routedScalingFactor - 3.66) < 1e-5)
        #expect(config.normTopkProb && config.scoringFunc == "sigmoid" && config.hasSharedExpert)
        #expect(!config.isMoELayer(0) && config.isMoELayer(1) && config.isMoELayer(27))
        #expect(config.residualScale == 1.0 && config.logitScale == 1.0)
    }

    @Test("Supports Codable round-trip, aliases, nested text_config, muP scalars, and mlp_layer_types")
    func supportsAliasesMuPAndRoundTrip() throws {
        let json = """
        {
          "model_type": "minicpm5-moe", "vision_config": {},
          "text_config": {
            "model_type": "minicpm5", "vocab_size": 256, "hidden_size": 512,
            "intermediate_size": 1024, "num_hidden_layers": 4,
            "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 64,
            "n_routed_experts": 16, "num_experts_per_tok": 4, "moe_intermediate_size": 128,
            "mlp_layer_types": ["dense", "sparse", "dense", "sparse"],
            "rope_parameters": {"rope_theta": 1000000.0},
            "scale_emb": 6.0, "scale_depth": 1.4, "dim_model_base": 256
          }
        }
        """
        let data = try #require(json.data(using: .utf8))
        let config = try JSONDecoder.json5().decode(MiniCPM5Configuration.self, from: data).validated()
        #expect(config.modelType == "minicpm5" && config.ropeTheta == 1000000.0)
        #expect(!config.isMoELayer(0) && config.isMoELayer(1) && !config.isMoELayer(2) && config.isMoELayer(3))
        #expect(abs(config.scaleEmb - 6.0) < 1e-6)
        #expect(abs(config.residualScale - 0.7) < 1e-5)
        #expect(abs(config.logitScale - 0.5) < 1e-5)

        let encoded = try JSONEncoder().encode(config)
        let roundTripped = try JSONDecoder.json5().decode(MiniCPM5Configuration.self, from: encoded)
        #expect(roundTripped == config)
    }

    @Test("Rejects invalid head_dim, GQA ratio, MoE expert counts, grouping, and scoring_func")
    func rejectsInvalidConfigurations() throws {
        let cases: [(inout MiniCPM5TinySpec) -> Void] = [
            { $0.headDim = 15 },
            { $0.numKeyValueHeads = 3 },
            { $0.numExpertsPerTok = 8 },
            { $0.nGroup = 4 },
            { $0.scoringFunc = "invalid_gate" },
            { $0.scaleEmb = 0 },
        ]
        for mutate in cases {
            var spec = MiniCPM5TinySpec()
            mutate(&spec)
            let data = try MiniCPM5TestFixtures.configData(spec)
            let decoded = try JSONDecoder.json5().decode(MiniCPM5Configuration.self, from: data)
            #expect {
                _ = try decoded.validated()
            } throws: { error in
                guard case BasaltError.modelConfigurationInvalid = error else { return false }
                return true
            }
        }
    }
}

@Suite("MiniCPM5 Forward, Gated Attention, & KV Cache")
struct MiniCPM5ForwardTests {
    @Test("Gated GQA splits per-head query and sigmoid gate and QK-norm stays finite")
    func gatedGQASplitAndQKNorm() throws {
        var gatedSpec = MiniCPM5TinySpec()
        gatedSpec.numHiddenLayers = 1
        gatedSpec.firstKDenseReplace = 1
        let gated = try MiniCPM5TestFixtures.makeModel(gatedSpec, seed: 201)

        var ungatedSpec = gatedSpec
        ungatedSpec.useGatedAttention = false
        let ungated = try MiniCPM5TestFixtures.makeModel(ungatedSpec, seed: 201)

        let layerGated = gated.model.layers[0].selfAttn
        let layerUngated = ungated.model.layers[0].selfAttn
        #expect(layerGated.qProj.weight.shape == [2 * gatedSpec.numAttentionHeads * gatedSpec.headDim, gatedSpec.hiddenSize])
        #expect(layerUngated.qProj.weight.shape == [gatedSpec.numAttentionHeads * gatedSpec.headDim, gatedSpec.hiddenSize])

        let heads = gatedSpec.numAttentionHeads
        let hd = gatedSpec.headDim
        let qFull = layerGated.qProj.weight.reshaped(heads, 2 * hd, gatedSpec.hiddenSize)
        let qOnly = qFull[0..., ..<hd, 0...].reshaped(heads * hd, gatedSpec.hiddenSize)
        let qZeroGate = concatenated([qFull[0..., ..<hd, 0...], MLXArray.zeros([heads, hd, gatedSpec.hiddenSize])], axis: 1)
            .reshaped(heads * 2 * hd, gatedSpec.hiddenSize)

        let zeroGateModel = try MiniCPM5TestFixtures.makeModel(gatedSpec, seed: 201)
        try MiniCPM5TestFixtures.copyParameters(from: gated, to: zeroGateModel)
        try zeroGateModel.update(parameters: ModuleParameters.unflattened([("model.layers.0.self_attn.q_proj.weight", qZeroGate)]), verify: [.noUnusedKeys])
        try ungated.update(parameters: ModuleParameters.unflattened([
            ("model.layers.0.self_attn.q_proj.weight", qOnly),
            ("model.layers.0.self_attn.k_proj.weight", layerGated.kProj.weight),
            ("model.layers.0.self_attn.v_proj.weight", layerGated.vProj.weight),
            ("model.layers.0.self_attn.o_proj.weight", layerGated.oProj.weight),
        ]), verify: [.noUnusedKeys])

        let x = withRandomState(MLXRandom.RandomState(seed: 99)) { MLXRandom.normal([1, 4, gatedSpec.hiddenSize]) }
        let mask = createAttentionMask(h: x, cache: nil as KVCache?)
        let halfOut = zeroGateModel.model.layers[0].selfAttn(x, mask: mask, cache: nil)
        let expectedHalf = layerUngated(x, mask: mask, cache: nil) * Float(0.5)
        let actualGated = layerGated(x, mask: mask, cache: nil)
        #expect(MiniCPM5TestFixtures.maxAbsDiff(halfOut, expectedHalf) < 1e-5)
        #expect(MiniCPM5TestFixtures.maxAbsDiff(actualGated, expectedHalf) > 1e-4)

        var qkSpec = gatedSpec
        qkSpec.useQKNorm = true
        let qkModel = try MiniCPM5TestFixtures.makeModel(qkSpec, seed: 202)
        #expect(qkModel.model.layers[0].selfAttn.qNorm != nil && qkModel.model.layers[0].selfAttn.kNorm != nil)
        let qkOut = qkModel(MLXArray([Int32(1), 5, 9])[.newAxis], cache: nil)
        eval(qkOut)
        #expect(isFinite(qkOut).all().item(Bool.self))
    }

    @Test("Applies muP scale_emb, scale_depth residual scaling, and dim_model_base logit scaling")
    func muPScalingParity() throws {
        var spec = MiniCPM5TinySpec()
        spec.numHiddenLayers = 4
        spec.firstKDenseReplace = 2
        spec.scaleEmb = 2.0
        spec.scaleDepth = 1.4
        spec.dimModelBase = 16
        let model = try MiniCPM5TestFixtures.makeModel(spec, seed: 305)
        #expect(abs(model.configuration.residualScale - 0.7) < 1e-5)
        #expect(abs(model.configuration.logitScale - 0.5) < 1e-5)

        let tokens = MLXArray([Int32(3), 11, 27, 42])[.newAxis]
        let actual = model(tokens, cache: nil)
        var hidden = model.model.embedTokens(tokens) * Float(2.0)
        let mask = createAttentionMask(h: hidden, cache: nil as KVCache?)
        for layer in model.model.layers {
            let attn = layer.selfAttn(layer.inputLayerNorm(hidden), mask: mask, cache: nil)
            let h1 = hidden + attn * Float(0.7)
            let normed = layer.postAttentionLayerNorm(h1)
            let mlpOut = (layer.mlp as? UnaryLayer)?.callAsFunction(normed) ?? normed
            hidden = h1 + mlpOut * Float(0.7)
        }
        let expectedHead = model.lmHead!(model.model.norm(hidden) * Float(0.5))
        #expect(MiniCPM5TestFixtures.maxAbsDiff(actual, expectedHead) < 1e-5)
    }

    @Test("KV-cache decode matches uncached generation, preserves prefix causality, and supports quantized KV")
    func kvCacheDecodeCausalityAndQuantizedKV() throws {
        let prompt: [Int32] = [2, 7, 15, 31]
        let model = try MiniCPM5TestFixtures.makeModel(seed: 1185)
        let rebuilt = try MiniCPM5TestFixtures.makeModel(seed: 1185)

        let fullPrompt = model(MLXArray(prompt)[.newAxis], cache: nil)
        let rebuiltPrompt = rebuilt(MLXArray(prompt)[.newAxis], cache: nil)
        #expect(MiniCPM5TestFixtures.maxAbsDiff(fullPrompt, rebuiltPrompt) < 1e-6)

        let (cachedTokens, cachedFinalLogits) = try MiniCPM5TestFixtures.greedyDecode(model: model, prompt: prompt, steps: 4)
        var uncachedSeq = prompt
        var lastUncached: [Float] = []
        for step in 0 ..< 4 {
            let logits = model(MLXArray(uncachedSeq)[.newAxis], cache: nil)[0, -1].asType(.float32)
            eval(logits)
            let next = argMax(logits, axis: -1).item(Int32.self)
            #expect(next == cachedTokens[step])
            if step == 3 { lastUncached = logits.asArray(Float.self) }
            uncachedSeq.append(next)
        }
        let maxDecodeDiff = zip(cachedFinalLogits, lastUncached).map { abs($0 - $1) }.max() ?? 1
        #expect(maxDecodeDiff < 1e-4)

        let alteredPrompt = model(MLXArray([Int32(2), 7, 15, 79])[.newAxis], cache: nil)
        #expect(MiniCPM5TestFixtures.maxAbsDiff(fullPrompt[0..., ..<3, 0...], alteredPrompt[0..., ..<3, 0...]) < 1e-5)

        var qkvSpec = MiniCPM5TinySpec()
        qkvSpec.numAttentionHeads = 2
        qkvSpec.numKeyValueHeads = 1
        qkvSpec.headDim = 32
        let qkvModel = try MiniCPM5TestFixtures.makeModel(qkvSpec, seed: 404)
        var qCache = try qkvModel.newCache(parameters: GenerateParameters(kvBits: 4, kvGroupSize: 32, quantizedKVStart: 0))
        let qPrefill = qkvModel(MLXArray(prompt)[.newAxis], cache: qCache)[0, -1].asType(.float32)
        maybeQuantizeKVCache(cache: &qCache, kvBits: 4, kvGroupSize: 32, quantizedKVStart: 0)
        #expect(qCache.count == qkvSpec.numHiddenLayers && qCache.allSatisfy { $0 is QuantizedKVCacheProtocol })
        let qNext = argMax(qPrefill, axis: -1).item(Int32.self)
        let qStep = qkvModel(MLXArray([qNext])[.newAxis], cache: qCache)
        eval(qPrefill, qStep)
        #expect(isFinite(qStep).all().item(Bool.self))
    }
}

@Suite("MiniCPM5 Sparse MoE Routing")
struct MiniCPM5RouterTests {
    @Test("160-expert top-16 sigmoid + e_score_correction_bias and softmax parity", arguments: [DType.float32, .float16, .bfloat16])
    func routerKernelParity160x16(dtype: DType) {
        let (logits, bias) = withRandomState(MLXRandom.RandomState(seed: 16016)) {
            (
                MLXRandom.normal([2, 3, 160]).asType(dtype),
                MLXRandom.uniform(low: -1.5, high: 1.5, [160], dtype: .float32)
            )
        }
        let sigCfg = MiniCPM5Router.Config(
            topK: 16, nGroup: 1, topkGroup: 1, normTopkProb: true, routedScalingFactor: 3.66, scoringFunc: "sigmoid"
        )
        let routedSig = MiniCPM5Router.route(logits: logits, expertBias: bias, config: sigCfg)
        let refSig = MiniCPM5Router.reference(logits: logits, expertBias: bias, config: sigCfg)
        eval(routedSig.indices, routedSig.weights, refSig.indices, refSig.weights)

        let tol: Float = dtype == .float32 ? 1e-5 : 5e-3
        #expect(routedSig.indices.shape == [2, 3, 16])
        #expect(MiniCPM5TestFixtures.maxAbsDiff(routedSig.weights, refSig.weights) < tol)
        #expect(abs(routedSig.weights.sum(axis: -1) - MLXArray(Float(3.66))).max().item(Float.self) < tol)
        #expect((routedSig.indices .== refSig.indices).all().item(Bool.self))

        let smCfg = MiniCPM5Router.Config(
            topK: 16, nGroup: 1, topkGroup: 1, normTopkProb: true, routedScalingFactor: 2.5, scoringFunc: "softmax"
        )
        let routedSM = MiniCPM5Router.route(logits: logits, expertBias: nil, config: smCfg)
        let refSM = MiniCPM5Router.reference(logits: logits, expertBias: nil, config: smCfg)
        eval(routedSM.indices, routedSM.weights, refSM.indices, refSM.weights)
        #expect((routedSM.indices .== refSM.indices).all().item(Bool.self))
        #expect(MiniCPM5TestFixtures.maxAbsDiff(routedSM.weights, refSM.weights) < tol)
    }

    @Test("Grouped top-K routing, expertMask ablation, and sparse-vs-dense MoE block parity")
    func groupedRoutingMaskAndSparseBlockParity() throws {
        let (logits, bias) = withRandomState(MLXRandom.RandomState(seed: 8042)) {
            (
                MLXRandom.normal([2, 3, 8], dtype: .float32),
                MLXArray([Float(0.1), -0.3, 0.2, 50.0, -0.5, 0.4, 0.0, -0.2])
            )
        }
        let groupCfg = MiniCPM5Router.Config(
            topK: 2, nGroup: 4, topkGroup: 2, normTopkProb: true, routedScalingFactor: 3.66, scoringFunc: "sigmoid"
        )
        let grouped = MiniCPM5Router.route(logits: logits, expertBias: bias, config: groupCfg)
        let groupedRef = MiniCPM5Router.reference(logits: logits, expertBias: bias, config: groupCfg)
        eval(grouped.indices, grouped.weights, groupedRef.indices, groupedRef.weights)
        #expect((grouped.indices .== groupedRef.indices).all().item(Bool.self))
        #expect(MiniCPM5TestFixtures.maxAbsDiff(grouped.weights, groupedRef.weights) < 1e-5)

        let mask = MLXArray([Float(1), 1, 1, 0, 1, 1, 1, 1])
        let masked = MiniCPM5Router.route(logits: logits, expertBias: bias, config: groupCfg, expertMask: mask)
        eval(masked.indices)
        #expect(!masked.indices.asArray(Int32.self).contains(3))

        var spec = MiniCPM5TinySpec()
        spec.numHiddenLayers = 2
        spec.firstKDenseReplace = 1
        let model = try MiniCPM5TestFixtures.makeModel(spec, seed: 777)
        let moe = try #require(model.model.layers[1].mlp as? MiniCPM5SparseMoEBlock)
        let x = withRandomState(MLXRandom.RandomState(seed: 88)) { MLXRandom.normal([1, 3, spec.hiddenSize]) }
        let sparseOut = moe(x)

        let routed = moe.gate(x, layerIdx: 1)
        eval(routed.indices, routed.weights)
        let denseExpertOut = moe.switchMLP(x, routed.indices)
        var manual = (denseExpertOut.asType(.float32) * routed.weights.expandedDimensions(axis: -1)).sum(axis: -2)
        if let shared = moe.sharedExperts { manual = manual + shared(x).asType(.float32) }
        #expect(MiniCPM5TestFixtures.maxAbsDiff(sparseOut, manual) < 1e-5)
    }
}

@Suite("MiniCPM5 Checkpoint Sanitization & Quantized Loading")
struct MiniCPM5SanitizeTests {
    @Test("Sanitizes unstacked, fused 3D VL, q_gate_proj, shared_expert, ignored keys, and missing bias")
    func sanitizesCheckpointLayouts() throws {
        var spec = MiniCPM5TinySpec()
        spec.numHiddenLayers = 2
        spec.firstKDenseReplace = 1
        spec.numExperts = 4
        spec.tieWordEmbeddings = true
        let model = MiniCPM5MoEModel(try MiniCPM5TestFixtures.decodeConfig(spec))

        var unstacked: [String: MLXArray] = [
            "model.layers.1.mlp.gate.weight": MLXArray.zeros([4, 32]),
            "rotary_emb.inv_freq": MLXArray.zeros([4]),
        ]
        for e in 0 ..< 4 {
            unstacked["model.layers.1.mlp.experts.\(e).gate_proj.weight"] = MLXArray.ones([32, 32]) * Float(e + 1)
            unstacked["model.layers.1.mlp.experts.\(e).up_proj.weight"] = MLXArray.ones([32, 32])
            unstacked["model.layers.1.mlp.experts.\(e).down_proj.weight"] = MLXArray.ones([32, 32])
        }
        let mappedUnstacked = model.sanitize(weights: unstacked)
        #expect(mappedUnstacked["rotary_emb.inv_freq"] == nil)
        #expect(mappedUnstacked["model.layers.1.mlp.switch_mlp.gate_proj.weight"]?.shape == [4, 32, 32])
        #expect(mappedUnstacked["model.layers.1.mlp.experts.0.gate_proj.weight"] == nil)
        #expect(mappedUnstacked["model.layers.1.mlp.gate.e_score_correction_bias"]?.shape == [4])

        let fusedVL: [String: MLXArray] = [
            "language_model.model.layers.1.self_attn.q_gate_proj.weight": MLXArray.zeros([64, 32]),
            "language_model.model.layers.1.mlp.shared_expert.gate_proj.weight": MLXArray.ones([32, 32]),
            "language_model.model.layers.1.mlp.gate.expert_bias": MLXArray.ones([4]),
            "language_model.model.layers.1.mlp.experts.gate_up_proj": MLXArray.ones([4, 64, 32]),
            "language_model.model.layers.1.mlp.experts.down_proj": MLXArray.ones([4, 32, 32]),
            "language_model.lm_head.weight": MLXArray.zeros([128, 32]),
            "vision_tower.patch.weight": MLXArray.zeros([16]),
            "mtp.head.weight": MLXArray.zeros([16]),
            "model.layers.9.self_attn.o_proj.weight": MLXArray.zeros([32, 32]),
        ]
        let mappedFused = model.sanitize(weights: fusedVL)
        #expect(mappedFused["model.layers.1.self_attn.q_proj.weight"] != nil)
        #expect(mappedFused["model.layers.1.mlp.shared_experts.gate_proj.weight"] != nil)
        #expect(mappedFused["model.layers.1.mlp.gate.e_score_correction_bias"] != nil)
        #expect(mappedFused["model.layers.1.mlp.switch_mlp.gate_proj.weight"]?.shape == [4, 32, 32])
        #expect(mappedFused["model.layers.1.mlp.switch_mlp.up_proj.weight"]?.shape == [4, 32, 32])
        #expect(mappedFused["model.layers.1.mlp.switch_mlp.down_proj.weight"]?.shape == [4, 32, 32])
        #expect(mappedFused["lm_head.weight"] == nil && mappedFused["vision_tower.patch.weight"] == nil)
        #expect(mappedFused["mtp.head.weight"] == nil && mappedFused["model.layers.9.self_attn.o_proj.weight"] == nil)
    }

    @Test("Loads 4-bit quantized checkpoint cleanly with verify .all and matches quantized logits")
    func loadsQuantizedCheckpointStrict() throws {
        var spec = MiniCPM5TinySpec()
        spec.hiddenSize = 64
        spec.intermediateSize = 64
        spec.moeIntermediateSize = 64
        spec.numHiddenLayers = 2
        spec.firstKDenseReplace = 1
        spec.headDim = 16
        spec.numExperts = 4
        let qRef = try MiniCPM5TestFixtures.makeModel(spec, seed: 551)
        MLXNN.quantize(model: qRef, groupSize: 32, bits: 4, mode: .affine)
        eval(qRef)

        var rawVL: [String: MLXArray] = [:]
        for (k, v) in qRef.parameters().flattened() { rawVL["language_model." + k] = v }
        let fresh = try MiniCPM5MoEModel(configurationData: try MiniCPM5TestFixtures.configData(spec))
        let sanitized = fresh.sanitize(weights: rawVL)
        try fresh.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.all])
        eval(fresh)

        #expect((fresh as Module).namedModules().contains { $0.1 is QuantizedSwitchLinear })
        #expect((fresh as Module).namedModules().contains { $0.1 is QuantizedLinear })

        let input = MLXArray([Int32(3), 9, 27, 45])[.newAxis]
        #expect(MiniCPM5TestFixtures.maxAbsDiff(fresh(input, cache: nil), qRef(input, cache: nil)) < 1e-5)
    }
}

@Suite("MiniCPM5 MACaQ & PV-Tuning Compatibility")
struct MiniCPM5MACaQPVTests {
    @Test("Router discovery, exclusion rules, ActiveWeightEstimator, and MACaQNativeLoader.install work cleanly")
    func routerDiscoveryActiveBytesAndNativeInstall() throws {
        var spec = MiniCPM5TinySpec()
        spec.hiddenSize = 64
        spec.intermediateSize = 64
        spec.moeIntermediateSize = 64
        spec.numHiddenLayers = 2
        spec.firstKDenseReplace = 1
        spec.headDim = 16
        let model = try MiniCPM5TestFixtures.makeModel(spec, seed: 601)
        let root = model as Module

        let router = try #require(MoERWPipeline.discoverRouters(in: root)[1])
        #expect(router.numExperts == spec.numExperts && router.usesSigmoid)
        #expect(MACaQRefiner.isExcludedTargetPath("model.layers.1.mlp.gate"))
        #expect(!MACaQRefiner.isExcludedTargetPath("model.layers.1.mlp.switch_mlp.gate_proj"))

        let candidates = MoERWPipeline.collectCandidateTargets(root, blocks: [1])
        #expect(candidates.switches.count == 3)
        #expect(candidates.linears.contains { $0.path == "model.layers.1.self_attn.q_proj" })

        let sparseActive = ActiveWeightEstimator.activeBytes(model: root, expertsPerToken: 2)
        let fullActive = ActiveWeightEstimator.activeBytes(model: root, expertsPerToken: spec.numExperts)
        #expect(sparseActive > 0 && sparseActive < fullActive)

        let nativeSpec = MACaQLayerSpec(bits: 4, groupSize: 32, mode: .affine, hadamardBlock: 32)
        try MACaQNativeLoader.install([
            "model.layers.1.self_attn.q_proj": nativeSpec,
            "model.layers.1.mlp.switch_mlp.gate_proj": nativeSpec,
        ], in: root)
        MACaQSwitchLinear.runInScaleDType(root)
        #expect(root.namedModules().contains { $0.1 is MACaQQuantizedLinear })
        #expect(root.namedModules().contains { $0.1 is MACaQSwitchLinear })

        let out = model(MLXArray([Int32(1), 4, 9, 12])[.newAxis], cache: nil)
        eval(out)
        #expect(isFinite(out).all().item(Bool.self))
    }

    @Test("MACaQ quantization and PV-Tuning refine sparse MoE MiniCPM5 weights and reduce KL")
    func macaqAndPVTuningReduceKL() throws {
        var spec = MiniCPM5TinySpec()
        spec.hiddenSize = 64
        spec.intermediateSize = 64
        spec.moeIntermediateSize = 64
        spec.numHiddenLayers = 2
        spec.firstKDenseReplace = 1
        spec.headDim = 16
        let teacher = try MiniCPM5TestFixtures.makeModel(spec, seed: 801)
        let student = try MiniCPM5TestFixtures.makeModel(spec, seed: 802)
        try MiniCPM5TestFixtures.copyParameters(from: teacher, to: student)

        var cal: [[Int32]] = []
        var train: [PVTeacherBatch] = []
        for b in 0 ..< 6 {
            let toks = (0 ..< 20).map { Int32((b * 29 + $0 * 7 + 3) % spec.vocabSize) }
            cal.append(toks)
            train.append(MiniCPM5TestFixtures.teacherBatch(model: teacher, tokens: toks))
        }
        let val = [MiniCPM5TestFixtures.teacherBatch(model: teacher, tokens: (0 ..< 20).map { Int32(($0 * 11 + 17) % spec.vocabSize) })]

        var macCfg = MACaQConfig()
        macCfg.hadamardBlock = 32
        macCfg.maxFlipIterations = 2
        macCfg.minExpertTokens = 4
        _ = try MACaQRefiner.quantizeModel(
            student, targetMode: .affine(bits: 2, groupSize: 32), calibrationTokenBatches: cal, config: macCfg
        )
        let root = student as Module
        #expect(root.namedModules().contains { $0.1 is MACaQSwitchLinear })
        #expect(root.namedModules().contains { $0.1 is MACaQQuantizedLinear })
        #expect(PVTuner.collectTargets(root, blocks: [0, 1], maxSwitchExperts: 16).contains { $0.isSwitch })

        var pvCfg = PVTuneConfig()
        pvCfg.globalContinuousSteps = 6
        pvCfg.continuousStepsPerGroup = 3
        pvCfg.batchesPerDiscreteStep = 4
        pvCfg.continuousLR = 1e-3
        pvCfg.discreteFractions = [0.01, 0.002, 0.0005]
        pvCfg.groupSizeBlocks = 2

        let summary = try PVTuner.tune(student, train: train, val: val, config: pvCfg)
        #expect(summary.trainKLAfter < summary.trainKLBefore)
        #expect(summary.valKLAfter <= summary.valKLBefore)
        #expect(summary.totalUpdatedCodes > 0)
    }
}
