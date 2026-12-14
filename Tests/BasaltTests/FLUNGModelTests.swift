import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private final class StubFlowPredictor: FLUNGBlockFlowPredictor {
    let vocabularySize: Int
    let blockSize: Int
    private let stepTokens: [[Int]]
    private var callIndex = 0
    private(set) var committedBlocks: [[Int]] = []
    private(set) var recordedTimesteps: [Float] = []

    init(vocabularySize: Int = 64, blockSize: Int = 4, stepTokens: [[Int]]) {
        self.vocabularySize = vocabularySize
        self.blockSize = blockSize
        self.stepTokens = stepTokens
    }

    func newFlowCache() throws -> [any KVCache] {
        [KVCacheSimple()]
    }

    func prefillPrefix(tokens: MLXArray, cache: [any KVCache]) {
        let len = tokens.dim(1)
        let dummyK = MLXArray.zeros([1, 1, len, 4], dtype: .float32)
        let dummyV = MLXArray.zeros([1, 1, len, 4], dtype: .float32)
        _ = cache.first?.update(keys: dummyK, values: dummyV)
    }

    func commitBlock(tokens: MLXArray, cache: [any KVCache]) {
        let committed = tokens[0].asArray(Int32.self).map(Int.init)
        committedBlocks.append(committed)
        let dummyK = MLXArray.zeros([1, 1, committed.count, 4], dtype: .float32)
        let dummyV = MLXArray.zeros([1, 1, committed.count, 4], dtype: .float32)
        _ = cache.first?.update(keys: dummyK, values: dummyV)
    }

    func predictBlockLogits(probabilities: MLXArray, timestep: Float, cache _: [any KVCache]?) -> MLXArray {
        recordedTimesteps.append(timestep)
        let length = probabilities.dim(1)
        let target = stepTokens[min(callIndex, stepTokens.count - 1)]
        callIndex += 1
        var flat = [Float](repeating: -10.0, count: length * vocabularySize)
        for pos in 0 ..< length {
            let tok = target[pos % target.count]
            flat[pos * vocabularySize + tok] = 10.0
        }
        return MLXArray(flat, [1, length, vocabularySize])
    }
}

@Suite("FLUNG continuous block flow-matching LM, AdaLN timestep conditioning, and stable_stop (#1186)", .serialized)
struct FLUNGModelTests {
    struct DecoderVariant: Sendable {
        let method: FLUNGIntegrationMethod
        let space: FLUNGFlowSpace
    }

    static let allVariants: [DecoderVariant] = [
        DecoderVariant(method: .euler, space: .probability),
        DecoderVariant(method: .euler, space: .logit),
        DecoderVariant(method: .midpoint, space: .probability),
        DecoderVariant(method: .midpoint, space: .logit),
    ]

    static let tinyConfigJSON = """
        {"model_type": "flung", "vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 2,
         "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "intermediate_size": 128,
         "block_size": 4, "flow_steps": 8, "stable_stop": 4, "rms_norm_eps": 1e-5, "rope_theta": 10000.0,
         "tie_word_embeddings": false}
        """

    static let tinyUpstreamConfigJSON = """
        {"model_type": "flung", "vocab_size": 256, "d_model": 64, "depth": 2, "n_heads": 4,
         "mlp_ratio": 4, "mlp_type": "swiglu", "swiglu_mult": 2.6666666666666665,
         "linear_bias": false, "time_embed_dim": 64, "rope_theta": 10000.0,
         "rep_mode": "embedding", "embed_rep_dim": 64, "embed_scale": 1.2,
         "input_norm": "none", "self_conditioning": true, "flow_map": true,
         "tie_word_embeddings": false,
         "generation_defaults": {"steps": 6, "stable_stop": 4},
         "sampler_fixed": {"block_size": 4, "eos_token_id": 255}}
        """

    static func makeTinyModel(seed: UInt64 = 1186, json: String? = nil) throws -> FLUNGModel {
        let payload = Data((json ?? tinyConfigJSON).utf8)
        let model = try withRandomState(MLXRandom.RandomState(seed: seed)) {
            try FLUNGModel(configurationData: payload)
        }
        try model.prepare()
        eval(model)
        return model
    }

    @Test("FLUNGConfiguration decodes 128-token block/32-step/stable_stop=4 defaults, aliases, and rejects invalid shapes")
    func configurationDefaultsAliasesAndValidation() throws {
        let minimalJSON = """
            {"model_type": "flung", "vocab_size": 32000, "hidden_size": 4096,
             "num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 8,
             "intermediate_size": 14336}
            """
        let minimal = try JSONDecoder.json5().decode(FLUNGConfiguration.self, from: Data(minimalJSON.utf8)).validated()
        #expect(minimal.modelType == "flung")
        #expect(minimal.blockSize == 128)
        #expect(minimal.flowSteps == 32)
        #expect(minimal.stableStop == 4)
        #expect(minimal.headDim == 128)
        #expect(minimal.timeEmbedDim == 256)
        #expect(minimal.rmsNormEps == 1e-5)
        #expect(minimal.ropeTheta == 500_000.0)
        #expect(minimal.ropeTraditional)
        #expect(!minimal.tieWordEmbeddings)

        let aliasJSON = """
            {"model_type": "flung_8b", "vocab_size": 256, "d_model": 64, "n_layers": 2,
             "n_heads": 4, "n_kv_heads": 2, "mlp_hidden_size": 128, "flow_block_size": 16,
             "num_flow_steps": 12, "stable_stop_steps": 3, "t_embed_dim": 32,
             "norm_eps": 1e-6, "rope_base": 10000.0, "tie_embeddings": true, "eos_token_id": [2, 9]}
            """
        let aliased = try JSONDecoder.json5().decode(FLUNGConfiguration.self, from: Data(aliasJSON.utf8)).validated()
        #expect(aliased.blockSize == 16 && aliased.flowSteps == 12 && aliased.stableStop == 3)
        #expect(aliased.timeEmbedDim == 32 && aliased.tieWordEmbeddings && aliased.eosTokenId == 2)

        let invalidPayloads = [
            minimalJSON.replacingOccurrences(of: "\"vocab_size\": 32000", with: "\"vocab_size\": 0"),
            minimalJSON.replacingOccurrences(of: "\"num_attention_heads\": 32", with: "\"num_attention_heads\": 0"),
            minimalJSON.replacingOccurrences(of: "\"num_key_value_heads\": 8", with: "\"num_key_value_heads\": 0"),
            minimalJSON.replacingOccurrences(of: "\"num_key_value_heads\": 8", with: "\"num_key_value_heads\": 5"),
            minimalJSON.replacingOccurrences(of: "\"hidden_size\": 4096", with: "\"hidden_size\": 4096, \"head_dim\": 15"),
            minimalJSON.replacingOccurrences(of: "\"hidden_size\": 4096", with: "\"hidden_size\": 4096, \"block_size\": 0"),
            minimalJSON.replacingOccurrences(of: "\"hidden_size\": 4096", with: "\"hidden_size\": 4096, \"flow_steps\": 0"),
            minimalJSON.replacingOccurrences(of: "\"hidden_size\": 4096", with: "\"hidden_size\": 4096, \"stable_stop\": -1"),
            minimalJSON.replacingOccurrences(of: "\"hidden_size\": 4096", with: "\"hidden_size\": 4096, \"rms_norm_eps\": 0"),
            minimalJSON.replacingOccurrences(of: "\"hidden_size\": 4096", with: "\"hidden_size\": 4096, \"rope_theta\": -10"),
        ]
        for bad in invalidPayloads {
            #expect(throws: (any Error).self) {
                _ = try FLUNGModel(configurationData: Data(bad.utf8))
            }
        }
    }

    private static let upstreamFlung8BJSON = """
        {
          "architectures": ["FlungModel"],
          "attn_backend": "sdpa",
          "d_model": 3584,
          "depth": 34,
          "dropout": 0.0,
          "dtype": "bfloat16",
          "embed_init": "sphere",
          "embed_rep_dim": 3584,
          "embed_scale": 1.2,
          "eos_token_id": 151643,
          "flow_map": true,
          "generation_defaults": {
            "max_new_tokens": 2048,
            "seed": 1973,
            "stable_stop": 4,
            "steps": 64,
            "temperature": 0.3,
            "top_p": 0.9
          },
          "input_norm": "none",
          "linear_bias": false,
          "mlp_ratio": 4,
          "mlp_type": "swiglu",
          "model_type": "flung",
          "n_heads": 56,
          "onehot_scale": 1.0,
          "pad_token_id": 151643,
          "rep_mode": "embedding",
          "rope_theta": 10000.0,
          "sampler_fixed": {
            "block_size": 128,
            "eos_token_id": 151643,
            "eps_min": 0.001,
            "flow_residual_scale": 1.0,
            "noise": "fresh",
            "pad_token_id": 151643,
            "sde_gamma": 5.0,
            "self_cond_guidance": 1.0,
            "t_min": 0.01,
            "time_grid": "linear"
          },
          "self_conditioning": true,
          "swiglu_mult": 2.6666666666666665,
          "tie_word_embeddings": false,
          "time_embed_dim": 256,
          "torch_dtype": "bfloat16",
          "vocab_size": 151936,
          "zero_init_head": true
        }
        """

    @Test("FLUNGConfiguration decodes upstream black-forest-labs/flung-8b config.json including depth, swiglu_mult, generation_defaults, and KVCacheGeometry")
    func upstreamFlung8BConfiguration() throws {
        let data = Data(Self.upstreamFlung8BJSON.utf8)
        let cfg = try JSONDecoder.json5().decode(FLUNGConfiguration.self, from: data).validated()
        #expect(cfg.vocabSize == 151_936)
        #expect(cfg.hiddenSize == 3584)
        #expect(cfg.numHiddenLayers == 34)
        #expect(cfg.numAttentionHeads == 56)
        #expect(cfg.numKeyValueHeads == 56)
        #expect(cfg.headDim == 64)
        #expect(cfg.intermediateSize == 9600)
        #expect(cfg.blockSize == 128)
        #expect(cfg.flowSteps == 64)
        #expect(cfg.stableStop == 4)
        #expect(cfg.timeEmbedDim == 256)
        #expect(cfg.rmsNormEps == 1e-6)
        #expect(cfg.ropeTheta == 10_000.0)
        #expect(cfg.ropeTraditional)
        #expect(cfg.embedScale == 1.2)
        #expect(cfg.selfConditioning)
        #expect(cfg.flowMap)
        #expect(cfg.eosTokenId == 151_643)

        let rawJSON = try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        let kvGeo = try #require(KVCacheGeometry(config: rawJSON))
        #expect(kvGeo.elementsPerToken == Double(34 * 56 * 128))
    }

    @Test("Block-bidirectional attention mask is causal on prefix, bidirectional inside active blocks, and isolated from future blocks")
    func blockBidirectionalMaskAndCausalIsolation() throws {
        let mask = FLUNGModel.makeBlockBidirectionalMask(promptLength: 3, blockSize: 4, totalLength: 9)
        eval(mask)
        #expect(mask.shape == [9, 9])
        let expected: [[Bool]] = [
            [true,  false, false, false, false, false, false, false, false],
            [true,  true,  false, false, false, false, false, false, false],
            [true,  true,  true,  false, false, false, false, false, false],
            [true,  true,  true,  true,  true,  true,  true,  false, false],
            [true,  true,  true,  true,  true,  true,  true,  false, false],
            [true,  true,  true,  true,  true,  true,  true,  false, false],
            [true,  true,  true,  true,  true,  true,  true,  false, false],
            [true,  true,  true,  true,  true,  true,  true,  true,  true],
            [true,  true,  true,  true,  true,  true,  true,  true,  true],
        ]
        let flat = mask.asArray(Bool.self)
        for row in 0 ..< 9 {
            for col in 0 ..< 9 {
                #expect(flat[row * 9 + col] == expected[row][col])
            }
        }

        let model = try Self.makeTinyModel()
        let baseTokens: [Int32] = [5, 19, 42, 7, 88, 13, 64, 21, 9]
        var mutatedInBlock0 = baseTokens
        mutatedInBlock0[6] = 123
        var mutatedInBlock1 = baseTokens
        mutatedInBlock1[8] = 200

        let baseLogits = model.forwardFullSequence(tokens: MLXArray(baseTokens)[.newAxis], promptLength: 3, timestep: 0.0, blockSize: 4)
        let block0Logits = model.forwardFullSequence(tokens: MLXArray(mutatedInBlock0)[.newAxis], promptLength: 3, timestep: 0.0, blockSize: 4)
        let block1Logits = model.forwardFullSequence(tokens: MLXArray(mutatedInBlock1)[.newAxis], promptLength: 3, timestep: 0.0, blockSize: 4)
        eval(baseLogits, block0Logits, block1Logits)

        let firstOfBlock0Diff = abs(baseLogits[0, 3] - block0Logits[0, 3]).max().item(Float.self)
        #expect(firstOfBlock0Diff > 1e-4)

        let promptDiffFromBlock0 = abs(baseLogits[0, 0 ..< 3] - block0Logits[0, 0 ..< 3]).max().item(Float.self)
        #expect(promptDiffFromBlock0 == 0)

        let block0DiffFromBlock1 = abs(baseLogits[0, 0 ..< 7] - block1Logits[0, 0 ..< 7]).max().item(Float.self)
        #expect(block0DiffFromBlock1 == 0)
    }

    @Test("Prefix KV cache prefill plus committed block matches uncached block-bidirectional forward and varies with flow timestep t")
    func prefixCacheParityAndTimestepConditioning() throws {
        let model = try Self.makeTinyModel()
        let prompt: [Int32] = [5, 19, 42]
        let block0: [Int32] = [7, 88, 13, 64]
        let block1: [Int32] = [21, 9, 31, 77]
        let fullTokens = MLXArray(prompt + block0 + block1)[.newAxis]

        let reference = model.forwardFullSequence(tokens: fullTokens, promptLength: prompt.count, timestep: 0.0, blockSize: 4)
        let cache = try model.newFlowCache()
        model.prefillPrefix(tokens: MLXArray(prompt)[.newAxis], cache: cache)
        #expect(cache.first?.offset == prompt.count)
        model.commitBlock(tokens: MLXArray(block0)[.newAxis], cache: cache)
        #expect(cache.first?.offset == prompt.count + block0.count)

        let probs = Self.oneHot(tokens: block1, vocabSize: model.vocabularySize)
        let cachedZeroT = model.predictBlockLogits(probabilities: probs, timestep: 0.0, cache: cache)
        let cachedLowT = model.predictBlockLogits(probabilities: probs, timestep: 0.1, cache: cache)
        let cachedOneT = model.predictBlockLogits(probabilities: probs, timestep: 1.0, cache: cache)
        eval(reference, cachedZeroT, cachedLowT, cachedOneT)

        #expect(cache.first?.offset == prompt.count + block0.count)
        let block1Start = prompt.count + block0.count
        let parityGap = abs(cachedZeroT.asType(.float32) - reference[0..., block1Start..., 0...].asType(.float32)).max().item(Float.self)
        #expect(parityGap < 1e-4)
        let timestepGap = abs(cachedOneT.asType(.float32) - cachedLowT.asType(.float32)).max().item(Float.self)
        #expect(timestepGap > 1e-4)
    }

    static func oneHot(tokens: [Int32], vocabSize: Int) -> MLXArray {
        var flat = [Float](repeating: 0, count: tokens.count * vocabSize)
        for (idx, tok) in tokens.enumerated() {
            flat[idx * vocabSize + Int(tok)] = 1.0
        }
        return MLXArray(flat, [1, tokens.count, vocabSize])
    }
}

extension FLUNGModelTests {
    @Test("Flow-matching schedule is deterministic over [0, 1] and sums exactly to unit integration time")
    func flowScheduleDeterminism() {
        let first = FLUNGFlowStep.schedule(steps: 32)
        let second = FLUNGFlowStep.schedule(steps: 32)
        #expect(first == second)
        #expect(first.count == 32)
        #expect(first.first?.t == 0.0)
        #expect(first.last?.nextT == 1.0)
        for idx in 1 ..< first.count {
            #expect(first[idx].t == first[idx - 1].nextT)
            #expect(first[idx].dt > 0)
            #expect(first[idx].midpointT > first[idx].t && first[idx].midpointT < first[idx].nextT)
        }
        let sumDt = first.reduce(Float(0)) { $0 + $1.dt }
        #expect(abs(sumDt - 1.0) < 1e-6)
    }

    @Test("FLUNGFlowDecoder decodes deterministically across Euler/Midpoint and probability/logit spaces with prefix cache commits",
          arguments: allVariants)
    func decoderDeterminismAcrossMethodsAndSpaces(variant: DecoderVariant) throws {
        let model = try Self.makeTinyModel(seed: 1188)
        let cfg = FLUNGFlowDecoderConfig(
            blockSize: 4,
            flowSteps: 6,
            stableStop: 0,
            method: variant.method,
            space: variant.space
        )
        let prompt = [5, 19, 42, 7]
        let req = FLUNGFlowRequest(promptTokens: prompt, maxNewTokens: 10)
        let run1 = try FLUNGFlowDecoder.generate(predictor: model, request: req, config: cfg)
        let run2 = try FLUNGFlowDecoder.generate(predictor: model, request: req, config: cfg)

        #expect(run1 == run2)
        #expect(run1.generatedTokens.count == 10)
        #expect(run1.tokens == prompt + run1.generatedTokens)
        #expect(run1.blocks.map(\.tokens.count) == [4, 4, 2])
        #expect(run1.earlyStoppedBlocks == 0)

        var session = try FLUNGFlowSession(predictor: model, request: req, config: cfg)
        var streamed: [Int] = []
        while let block = session.nextBlock() {
            streamed.append(contentsOf: block.tokens)
        }
        #expect(streamed == run1.generatedTokens)
        #expect(session.currentCacheOffset == prompt.count + 8)
    }

    @Test("FLUNGStableStopTracker counts consecutive unchanged predictions and resets on any token change")
    func stableStopTrackerBehavior() {
        var tracker = FLUNGStableStopTracker(patience: 4)
        let obs1 = tracker.observe([1, 2, 3, 4])
        #expect(!obs1)
        #expect(tracker.consecutiveUnchanged == 0)
        let obs2 = tracker.observe([1, 2, 3, 4])
        let obs3 = tracker.observe([1, 2, 3, 4])
        let obs4 = tracker.observe([5, 2, 3, 4])
        #expect(!obs2)
        #expect(!obs3)
        #expect(!obs4)
        #expect(tracker.consecutiveUnchanged == 0)
        let obs5 = tracker.observe([5, 2, 3, 4])
        let obs6 = tracker.observe([5, 2, 3, 4])
        let obs7 = tracker.observe([5, 2, 3, 4])
        let obs8 = tracker.observe([5, 2, 3, 4])
        #expect(!obs5)
        #expect(!obs6)
        #expect(!obs7)
        #expect(obs8)
        #expect(tracker.consecutiveUnchanged == 4)

        var disabled = FLUNGStableStopTracker(patience: 0)
        for _ in 0 ..< 8 {
            let halted = disabled.observe([1, 2, 3, 4])
            #expect(!halted)
        }
    }

    @Test("stable_stop exits early after consecutive unchanged blocks and truncates cleanly at stop tokens")
    func stableStopEarlyExitAndStopTokens() throws {
        let predictions: [[Int]] = [
            [1, 2, 3, 4],
            [5, 6, 7, 8],
            [9, 10, 11, 12],
        ]
        let earlyStub = StubFlowPredictor(stepTokens: predictions)
        let earlyCfg = FLUNGFlowDecoderConfig(blockSize: 4, flowSteps: 16, stableStop: 4, method: .euler, space: .probability)
        let earlyRes = try FLUNGFlowDecoder.generate(
            predictor: earlyStub,
            request: FLUNGFlowRequest(promptTokens: [1, 2], maxNewTokens: 4),
            config: earlyCfg
        )
        #expect(earlyRes.generatedTokens == [9, 10, 11, 12])
        #expect(earlyRes.totalFlowSteps == 7)
        #expect(earlyRes.earlyStoppedBlocks == 1)
        #expect(earlyRes.blocks.first?.stoppedEarly == true)

        let fullStub = StubFlowPredictor(stepTokens: predictions)
        let fullCfg = FLUNGFlowDecoderConfig(blockSize: 4, flowSteps: 16, stableStop: 0, method: .euler, space: .probability)
        let fullRes = try FLUNGFlowDecoder.generate(
            predictor: fullStub,
            request: FLUNGFlowRequest(promptTokens: [1, 2], maxNewTokens: 4),
            config: fullCfg
        )
        #expect(fullRes.generatedTokens == [9, 10, 11, 12])
        #expect(fullRes.totalFlowSteps == 16)
        #expect(fullRes.earlyStoppedBlocks == 0)
        #expect(fullRes.blocks.first?.stoppedEarly == false)

        let stopStub = StubFlowPredictor(stepTokens: predictions)
        let stopRes = try FLUNGFlowDecoder.generate(
            predictor: stopStub,
            request: FLUNGFlowRequest(promptTokens: [1], maxNewTokens: 8, stopTokenIds: [11]),
            config: earlyCfg
        )
        #expect(stopRes.generatedTokens == [9, 10, 11])
        #expect(stopRes.blocks.count == 1)
        #expect(stopRes.blocks[0].hitStopToken)
        #expect(stopStub.committedBlocks.isEmpty)
    }
}

extension FLUNGModelTests {
    @Test("Upstream FLUNGModel supports flow_map, ref_time_embed, self_conditioning, embed_scale, and verifies all 287-layout parameters")
    func upstreamFlowMapAndSelfConditioning() throws {
        let model = try Self.makeTinyModel(seed: 1252, json: Self.tinyUpstreamConfigJSON)
        #expect(model.configuration.intermediateSize == 192)
        let flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        #expect(flat["embed_table.weight"]?.shape == [256, 64])
        #expect(flat["self_cond_proj.weight"]?.shape == [64, 128])
        #expect(flat["self_cond_proj.bias"]?.shape == [64])
        #expect(flat["time_embed.mlp.in_layer.weight"]?.shape == [64, 64])
        #expect(flat["time_embed.mlp.out_layer.weight"]?.shape == [64, 64])
        #expect(flat["ref_time_embed.mlp.in_layer.weight"]?.shape == [64, 64])
        #expect(flat["ref_time_embed.mlp.out_layer.weight"]?.shape == [64, 64])
        #expect(flat["output_head.proj.weight"]?.shape == [256, 64])
        #expect(flat["output_head.proj.bias"]?.shape == [256])
        #expect(flat["flow_velocity_head.weight"]?.shape == [64, 64])
        #expect(flat["flow_velocity_head.bias"]?.shape == [64])
        #expect(flat["blocks.0.attn.qkv.weight"]?.shape == [192, 64])
        #expect(flat["blocks.0.attn.proj.weight"]?.shape == [64, 64])
        #expect(flat["blocks.0.attn.norm.query_norm.scale"]?.shape == [16])
        #expect(flat["blocks.0.attn.norm.key_norm.scale"]?.shape == [16])
        #expect(flat["blocks.0.mlp.0.weight"]?.shape == [384, 64])
        #expect(flat["blocks.0.mlp.2.weight"]?.shape == [64, 192])
        #expect(flat["blocks.0.mod1.lin.weight"]?.shape == [192, 64])
        #expect(flat["blocks.0.mod2.lin.weight"]?.shape == [192, 64])

        let sanitized = model.sanitize(weights: flat)
        try model.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.all])

        let clean = model.cleanStateFromIds(MLXArray([Int32(3), 17, 42])[.newAxis])
        let norms = sqrt(sum(clean.asType(.float32) * clean.asType(.float32), axis: -1))
        eval(norms)
        for value in norms[0].asArray(Float.self) {
            #expect(abs(value - 1.2) < 1e-4)
        }

        let noRef = model.predictBlockFlow(states: clean, timestep: 0.5, tRef: nil, selfCond: nil, cache: nil)
        let withRef = model.predictBlockFlow(states: clean, timestep: 0.5, tRef: 0.25, selfCond: nil, cache: nil)
        let withSelfCond = model.predictBlockFlow(states: clean, timestep: 0.5, tRef: 0.25, selfCond: clean, cache: nil)
        let zeroTRefA = model.predictBlockFlow(states: clean, timestep: 0.0, tRef: nil, selfCond: clean, cache: nil)
        let zeroTRefB = model.predictBlockFlow(states: clean, timestep: 0.0, tRef: 0.25, selfCond: clean, cache: nil)
        eval(noRef.logits, withRef.logits, withSelfCond.logits, zeroTRefA.logits, zeroTRefB.logits)
        let flowResidual = try #require(withRef.flowResidual)
        eval(flowResidual)
        #expect(flowResidual.shape == [1, 3, 64])
        #expect(abs(withRef.logits - noRef.logits).max().item(Float.self) > 1e-4)
        #expect(abs(withSelfCond.logits - withRef.logits).max().item(Float.self) > 1e-4)
        #expect(abs(zeroTRefA.logits - zeroTRefB.logits).max().item(Float.self) == 0)
    }

    @Test("Weight sanitization preserves upstream keys, fuses split legacy QKV/MLP aliases, strips prefixes, drops rotary buffers and tied output_head")
    func weightSanitization() throws {
        let untied = try Self.makeTinyModel(seed: 1253, json: Self.tinyUpstreamConfigJSON)
        let q = MLXArray.ones([64, 64], dtype: .float32)
        let k = MLXArray.ones([64, 64], dtype: .float32) * 2
        let v = MLXArray.ones([64, 64], dtype: .float32) * 3
        let gate = MLXArray.ones([192, 64], dtype: .float32)
        let up = MLXArray.ones([192, 64], dtype: .float32) * 2
        let dummy = MLXArray.zeros([1], dtype: .float32)
        let rawWeights: [String: MLXArray] = [
            "language_model.transformer.wte.weight": dummy,
            "language_model.t_embed.linear_1.weight": dummy,
            "language_model.model.time_embed.mlp.2.bias": dummy,
            "language_model.blocks.0.attn_norm.weight": dummy,
            "language_model.blocks.0.attn.q_proj.weight": q,
            "language_model.blocks.0.attn.k_proj.weight": k,
            "language_model.blocks.0.attn.v_proj.weight": v,
            "language_model.blocks.0.attn.attn_out.weight": dummy,
            "language_model.blocks.0.attn.q_norm.scale": dummy,
            "language_model.blocks.0.attn.k_norm.scale": dummy,
            "language_model.blocks.0.ff_norm.weight": dummy,
            "language_model.blocks.0.mlp.gate_proj.weight": gate,
            "language_model.blocks.0.mlp.up_proj.weight": up,
            "language_model.blocks.0.mlp.ff_out.weight": dummy,
            "language_model.blocks.0.mod1.lin.weight": dummy,
            "language_model.blocks.99.attn.qkv.weight": dummy,
            "language_model.model.layers.0.self_attn.rotary_emb.inv_freq": dummy,
            "language_model.transformer.ln_f.weight": dummy,
            "language_model.model.lm_head.weight": dummy,
            "flung.flow_velocity_head.weight": dummy,
        ]
        let sanitized = untied.sanitize(weights: rawWeights)
        #expect(sanitized["embed_table.weight"] != nil)
        #expect(sanitized["time_embed.mlp.in_layer.weight"] != nil)
        #expect(sanitized["time_embed.mlp.out_layer.bias"] != nil)
        #expect(sanitized["blocks.0.attn.qkv.weight"]?.shape == [192, 64])
        #expect(sanitized["blocks.0.attn.proj.weight"] != nil)
        #expect(sanitized["blocks.0.attn.norm.query_norm.scale"] != nil)
        #expect(sanitized["blocks.0.attn.norm.key_norm.scale"] != nil)
        #expect(sanitized["blocks.0.mlp.0.weight"]?.shape == [384, 64])
        #expect(sanitized["blocks.0.mlp.2.weight"] != nil)
        #expect(sanitized["blocks.0.mod1.lin.weight"] != nil)
        #expect(sanitized["output_head.proj.weight"] != nil)
        #expect(sanitized["flow_velocity_head.weight"] != nil)
        #expect(sanitized["blocks.99.attn.qkv.weight"] == nil)
        #expect(sanitized["blocks.0.attn.rotary_emb.inv_freq"] == nil)
        #expect(sanitized["blocks.0.attn_norm.weight"] == nil)

        let tiedJSON = Self.tinyUpstreamConfigJSON.replacingOccurrences(of: "\"tie_word_embeddings\": false", with: "\"tie_word_embeddings\": true")
        let tied = try Self.makeTinyModel(json: tiedJSON)
        let tiedSanitized = tied.sanitize(weights: rawWeights)
        #expect(tiedSanitized["output_head.proj.weight"] == nil)
        #expect(tiedSanitized["embed_table.weight"] != nil)
    }

    @Test("FLUNGModel supports MACaQ 4-bit affine quantization, MACaQNativeLoader.install with 6-bit embed/output_head, and QuantizedEmbedding soft embeddings")
    func macaqAndQuantizedWeightCompatibility() throws {
        let model = try Self.makeTinyModel(seed: 1189)
        var macaqCfg = MACaQConfig()
        macaqCfg.hadamardBlock = 32
        macaqCfg.maxFlipIterations = 4
        let batches: [[Int32]] = [[1, 7, 15, 31, 63, 127, 42, 99]]
        let (summary, manifest) = try MACaQRefiner.quantizeModel(
            model,
            targetMode: .affine(bits: 4, groupSize: 32),
            calibrationTokenBatches: batches,
            config: macaqCfg
        )
        #expect(summary.refinedLayers == 12)
        #expect(model.namedModules().contains { $0.1 is MACaQQuantizedLinear })

        let fresh = try Self.makeTinyModel(seed: 1189)
        try MACaQNativeLoader.install(manifest, in: fresh)
        #expect(fresh.namedModules().contains { $0.1 is MACaQQuantizedLinear })

        let flowCfg = FLUNGFlowDecoderConfig(blockSize: 4, flowSteps: 6, stableStop: 4, method: .midpoint, space: .probability)
        let res1 = try FLUNGFlowDecoder.generate(model: model, promptTokens: [1, 7, 15, 31], maxNewTokens: 8, config: flowCfg)
        let res2 = try FLUNGFlowDecoder.generate(model: model, promptTokens: [1, 7, 15, 31], maxNewTokens: 8, config: flowCfg)
        #expect(res1.generatedTokens.count == 8)
        #expect(res1 == res2)

        let qSource = try Self.makeTinyModel(seed: 1190, json: Self.tinyUpstreamConfigJSON)
        quantize(model: qSource, groupSize: 32, bits: 4, mode: .affine)
        eval(qSource)
        let packed = Dictionary(uniqueKeysWithValues: qSource.parameters().flattened())
        let qTarget = try Self.makeTinyModel(seed: 1190, json: Self.tinyUpstreamConfigJSON)
        let sanitized = qTarget.sanitize(weights: packed)
        try qTarget.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.all])
        eval(qTarget)

        #expect(qTarget.embedTable is QuantizedEmbedding)
        #expect(qTarget.blocks[0].attn.qkv is QuantizedLinear)
        #expect(qTarget.blocks[0].mlp[0] is QuantizedLinear)
        #expect(qTarget.blocks[0].mlp[2] is QuantizedLinear)
        let srcOut = try FLUNGFlowDecoder.generate(model: qSource, promptTokens: [2, 4, 6], maxNewTokens: 6, config: flowCfg)
        let dstOut = try FLUNGFlowDecoder.generate(model: qTarget, promptTokens: [2, 4, 6], maxNewTokens: 6, config: flowCfg)
        #expect(srcOut.generatedTokens == dstOut.generatedTokens)
    }
}

@Suite("FLUNG Upstream Mixed-Bit Quantization (#1252)")
struct FLUNGUpstreamMixedBitTests {
    @Test("FLUNGModel installs mixed 4-bit MACaQ blocks plus 6-bit affine embed_table and output_head.proj matching goodmai/flung-8b-PV-MACaQ-4bit-Affine-MLX")
    func goodmaiMACaQMixedBitInstall() throws {
        let mixedJSON = """
            {"model_type": "flung", "vocab_size": 256, "d_model": 128, "depth": 2, "n_heads": 4,
             "mlp_type": "swiglu", "swiglu_mult": 2.5, "linear_bias": false,
             "time_embed_dim": 64, "rope_theta": 10000.0, "rep_mode": "embedding",
             "embed_rep_dim": 128, "embed_scale": 1.2, "input_norm": "none",
             "self_conditioning": true, "flow_map": true, "tie_word_embeddings": false,
             "quantization": {
               "bits": 4, "group_size": 64, "mode": "affine",
               "embed_table": {"bits": 6, "group_size": 64, "mode": "affine"},
               "output_head.proj": {"bits": 6, "group_size": 64, "mode": "affine"}
             }}
            """
        let data = Data(mixedJSON.utf8)
        let model = try withRandomState(MLXRandom.RandomState(seed: 1254)) {
            try FLUNGModel(configurationData: data)
        }
        let macaqSpec = MACaQLayerSpec(bits: 4, groupSize: 64, mode: .affine, hadamardBlock: 64)
        var modules: [String: MACaQLayerSpec] = [:]
        for layer in 0 ..< 2 {
            modules["blocks.\(layer).attn.qkv"] = macaqSpec
            modules["blocks.\(layer).attn.proj"] = macaqSpec
            modules["blocks.\(layer).mlp.0"] = macaqSpec
            modules["blocks.\(layer).mlp.2"] = macaqSpec
        }
        try MACaQNativeLoader.install(modules, in: model)
        let base = try JSONDecoder.json5().decode(BaseConfiguration.self, from: data)
        let perLayer = try #require(base.perLayerQuantization)
        try MACaQNativeLoader.installUntouchedQuantized(
            perLayer: perLayer,
            scaleKeys: ["embed_table.scales", "output_head.proj.scales"],
            in: model
        )
        eval(model)

        #expect((model.embedTable as? QuantizedEmbedding)?.bits == 6)
        #expect((model.outputHead?.proj as? QuantizedLinear)?.bits == 6)
        #expect((model.blocks[0].attn.qkv as? MACaQQuantizedLinear)?.bits == 4)
        #expect((model.blocks[0].mlp[0] as? MACaQQuantizedLinear)?.bits == 4)
        #expect((model.blocks[0].mlp[2] as? MACaQQuantizedLinear)?.bits == 4)
        #expect(type(of: model.blocks[0].mod1.lin) == Linear.self)

        let flowCfg = FLUNGFlowDecoderConfig(blockSize: 4, flowSteps: 4, stableStop: 4, method: .euler, space: .probability)
        let result = try FLUNGFlowDecoder.generate(model: model, promptTokens: [1, 5, 9], maxNewTokens: 4, config: flowCfg)
        #expect(result.generatedTokens.count == 4)
    }
}

@Suite("FLUNG Flow Token Iterator & ModelProbe Bypass (#1252)", .serialized)
struct FLUNGFlowIteratorTests {
    @Test("descentGrid linearly descends from 1.0 to tMin with minimum 2 steps")
    func descentGridSchedule() {
        let grid = FLUNGFlowTokenIterator.descentGrid(steps: 4, tMin: 0.01)
        #expect(grid.count == 5)
        #expect(abs(grid.first! - 1.0) < 1e-6)
        #expect(abs(grid.last! - 0.01) < 1e-6)
        for i in 0 ..< (grid.count - 1) {
            #expect(grid[i] > grid[i + 1])
        }
        #expect(FLUNGFlowTokenIterator.descentGrid(steps: 1, tMin: 0.1).count == 3)
    }

    @Test("topPMaskedProbabilities preserves nucleus mass and zeroes out tail")
    func topPNucleusMasking() {
        let logits = MLXArray([Float(4.0), Float(2.0), Float(-2.0), Float(-6.0)], [1, 1, 4])
        let masked = FLUNGFlowTokenIterator.topPMaskedProbabilities(logits, temperature: 1.0, topP: 0.9)
        let full = FLUNGFlowTokenIterator.topPMaskedProbabilities(logits, temperature: 1.0, topP: 1.0)
        eval(masked, full)
        let maskedArr = masked.asArray(Float.self)
        let fullArr = full.asArray(Float.self)
        #expect(abs(maskedArr.reduce(0, +) - 1.0) < 1e-4)
        #expect(abs(fullArr.reduce(0, +) - 1.0) < 1e-4)
        #expect(maskedArr[0] > 0.8)
        #expect(maskedArr[3] == 0.0)
        #expect(fullArr[3] > 0.0)
    }

    @Test("FLUNGFlowTokenIterator runs deterministic chunked prefill and flow sampling across block boundaries")
    func deterministicChunkedGeneration() throws {
        let model = try FLUNGModelTests.makeTinyModel(seed: 4242, json: FLUNGModelTests.tinyUpstreamConfigJSON)
        let prompt = MLXArray([Int32(1), Int32(5), Int32(9), Int32(11), Int32(13)], [1, 5])
        let input = LMInput(text: .init(tokens: prompt))
        let params = GenerateParameters(maxTokens: 6, temperature: 0.3, topP: 0.9)

        func collectTokens() throws -> ([Int], TimeInterval) {
            var iterator = try FLUNGFlowTokenIterator(
                model: model, input: input, parameters: params, stopTokenIds: [255])
            var tokens: [Int] = []
            while let token = iterator.next() {
                tokens.append(token)
            }
            return (tokens, iterator.promptPrefillTime)
        }

        let (first, prefillSeconds) = try collectTokens()
        let (second, _) = try collectTokens()
        #expect(!first.isEmpty)
        #expect(first.count <= 6)
        #expect(first == second)
        #expect(prefillSeconds >= 0)
        #expect(!first.contains(255))
    }

    @Test("FLUNGFlowTokenIterator stops cleanly when a generated token matches stopTokenIds")
    func stopTokenTruncatesBlock() throws {
        let model = try FLUNGModelTests.makeTinyModel(seed: 4242, json: FLUNGModelTests.tinyUpstreamConfigJSON)
        let prompt = MLXArray([Int32(1), Int32(5), Int32(9)], [1, 3])
        let input = LMInput(text: .init(tokens: prompt))
        var baseline = try FLUNGFlowTokenIterator(
            model: model, input: input, parameters: GenerateParameters(maxTokens: 4), stopTokenIds: [])
        var baselineTokens: [Int] = []
        while let tok = baseline.next() { baselineTokens.append(tok) }
        try #require(baselineTokens.count >= 2)

        var truncated = try FLUNGFlowTokenIterator(
            model: model, input: input, parameters: GenerateParameters(maxTokens: 4), stopTokenIds: [baselineTokens[1]])
        var truncatedTokens: [Int] = []
        while let tok = truncated.next() { truncatedTokens.append(tok) }
        #expect(truncatedTokens == [baselineTokens[0]])
        #expect(truncated.next() == nil)
    }

    @Test("ModelProbe bypasses teacher-forced AR check only when FLUNG flowMap is enabled")
    func modelProbeFlowMapBypass() throws {
        let flowModel = try FLUNGModelTests.makeTinyModel(seed: 101, json: FLUNGModelTests.tinyUpstreamConfigJSON)
        let arModel = try FLUNGModelTests.makeTinyModel(seed: 102, json: FLUNGModelTests.tinyConfigJSON)
        #expect(MLXInferenceEngine.skipsTeacherForcedProbe(flowModel))
        #expect(!MLXInferenceEngine.skipsTeacherForcedProbe(arModel))
    }
}
