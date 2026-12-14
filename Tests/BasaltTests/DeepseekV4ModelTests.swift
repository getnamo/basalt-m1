@testable import BasaltInference
import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing

private enum DeepseekV4TestHelpers {
    static func assertDoublyStochastic(
        _ matrix: [Float],
        size: Int,
        tolerance: Float = 1e-4
    ) {
        let dev = SinkhornHyperConnectionCore.rowAndColumnDeviations(matrix: matrix, size: size)
        #expect(dev.minEntry >= 0)
        #expect(dev.maxRowError <= tolerance)
        #expect(dev.maxColError <= tolerance)
    }

    static func referenceAttention(
        _ attn: DeepseekV4MQA512Attention,
        x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) throws -> MLXArray {
        let batch = x.dim(0)
        let length = x.dim(1)
        let qProjOut: MLXArray
        if let qA = attn.qAProj, let qNorm = attn.qALayerNorm, let qB = attn.qBProj {
            qProjOut = qB(qNorm(qA(x)))
        } else {
            let directQ = try #require(attn.qProj)
            qProjOut = directQ(x)
        }
        let q = applyRotaryPosition(
            attn.rope,
            to: qProjOut.reshaped(batch, length, attn.numHeads, attn.headDim).transposed(0, 2, 1, 3),
            offset: nil
        )
        let k = applyRotaryPosition(
            attn.rope,
            to: attn.kProj(x).reshaped(batch, length, attn.numKVHeads, attn.headDim).transposed(0, 2, 1, 3),
            offset: nil
        )
        let v = attn.vProj(x).reshaped(batch, length, attn.numKVHeads, attn.headDim).transposed(0, 2, 1, 3)
        let kExp = broadcast(k.expandedDimensions(axis: 2), to: [batch, 1, attn.numHeads, length, attn.headDim])
            .reshaped(batch, attn.numHeads, length, attn.headDim)
        let vExp = broadcast(v.expandedDimensions(axis: 2), to: [batch, 1, attn.numHeads, length, attn.headDim])
            .reshaped(batch, attn.numHeads, length, attn.headDim)
        var scores = matmul(q.asType(.float32), kExp.asType(.float32).swappedAxes(-1, -2)) * attn.scale
        if case .causal = mask, length > 1 {
            let qPos = MLXArray(Int32(0) ..< Int32(length)).reshaped(1, 1, length, 1)
            let kPos = MLXArray(Int32(0) ..< Int32(length)).reshaped(1, 1, 1, length)
            scores = MLX.where(kPos .<= qPos, scores, MLXArray(-Float.infinity))
        }
        let probs = softmax(scores, axis: -1, precise: true)
        let attended = matmul(probs, vExp.asType(.float32)).asType(q.dtype).transposed(0, 2, 1, 3)
        if let oA = attn.oAProj as? MultiLinear, let oB = attn.oBProj, let oRank = attn.oLoraRank {
            let groupIn = (attn.numHeads / attn.oGroups) * attn.headDim
            let perGroupOut = oRank / attn.oGroups
            let grouped = attended.reshaped(batch, length, attn.oGroups, groupIn).transposed(0, 2, 1, 3)
            let oWeight = (oA.weight.dim(1) == perGroupOut && oA.weight.dim(2) == groupIn)
                ? oA.weight.swappedAxes(-1, -2)
                : oA.weight
            let compressed = matmul(grouped, oWeight).transposed(0, 2, 1, 3).reshaped(batch, length, oRank)
            return oB(compressed)
        }
        let directO = try #require(attn.oProj)
        return directO(attended.reshaped(batch, length, -1))
    }

    static func makeTinyAttentionConfig(
        headDim: Int = 512,
        qLoraRank: Int? = 24,
        oLoraRank: Int? = 32,
        oGroups: Int = 2,
        slidingWindow: Int? = nil,
        indexTopK: Int? = nil
    ) -> DeepseekV4Configuration {
        DeepseekV4Configuration { cfg in
            cfg.hiddenSize = 64
            cfg.numHiddenLayers = 2
            cfg.intermediateSize = 128
            cfg.numAttentionHeads = 4
            cfg.numKeyValueHeads = 1
            cfg.headDim = headDim
            cfg.qLoraRank = qLoraRank
            cfg.oLoraRank = oLoraRank
            cfg.oGroups = oGroups
            cfg.slidingWindow = slidingWindow
            cfg.slidingWindowPattern = slidingWindow == nil ? 1 : 2
            cfg.indexTopK = indexTopK
            cfg.indexNHeads = 2
            cfg.indexHeadDim = 16
            cfg.nGroup = 2
            cfg.topkGroup = 1
            cfg.nRoutedExperts = 4
            cfg.numExpertsPerTok = 2
        }
    }

    static func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        let diff = abs(a.asType(.float32) - b.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func greedyTokens(_ logits: MLXArray) -> [Int32] {
        let ids = argMax(logits, axis: -1).asType(.int32).reshaped(-1)
        eval(ids)
        return ids.asArray(Int32.self)
    }
}

private final class DeepseekV4TestProbe: ForwardProbe {
    var layerResiduals: [Int: [Int]] = [:]
    var layerAttentionShapes: [Int: [Int]] = [:]
    var routerTopKShapes: [Int: [Int]] = [:]

    func residual(layer: Int, _ hidden: MLXArray) -> MLXArray {
        layerResiduals[layer] = hidden.shape
        return hidden
    }

    func wantsAttention(layer: Int) -> Bool { true }

    func attentionWeights(layer: Int, _ probs: MLXArray) {
        layerAttentionShapes[layer] = probs.shape
    }

    func routerTopK(layer: Int, indices: MLXArray, gates: MLXArray) {
        routerTopKShapes[layer] = indices.shape
    }

    func headMask(layer: Int) -> MLXArray? { nil }
    func routerLogits(layer: Int, _ logits: MLXArray) {}
    func expertMask(layer: Int) -> MLXArray? { nil }
}

@Suite("DeepseekV4 Configuration, Validation & Core (#974)", .serialized)
struct DeepseekV4ConfigAndCoreTests {
    @Test
    func defaultsAndTinyFixtureValidate() throws {
        let v4 = try DeepseekV4Configuration.defaults(modelType: "deepseek_v4").validated()
        let v41 = try DeepseekV4Configuration.defaults(modelType: "deepseek_v41").validated()
        #expect(!v4.isV41)
        #expect(v41.isV41)
        #expect(v4.numKeyValueHeads == 1)
        #expect(v4.headDim == 512)
        #expect(v4.qLoraRank == 1536)
        #expect(v4.oLoraRank == 1536)
        #expect(v4.oGroups == 8)
        #expect(v4.slidingWindow == 4096)
        #expect(v4.slidingWindowPattern == 4)
        #expect(v4.indexTopK == 2048)
        #expect(v4.indexNHeads == 64)
        #expect(v4.indexHeadDim == 128)
        #expect(v4.hcMult == 4)
        #expect(v4.hcSinkhornIters == 20)
        #expect(v4.numHashLayers == 0)
        #expect(v4.swigluLimit == nil)
        #expect(v4.expertDType == nil)
        #expect(v41.numHashLayers == 2)
        #expect(v41.swigluLimit == 7.0)
        #expect(v41.expertDType == "bfloat16")

        let tinyData = try #require(DeepseekV4Model.tinyConfigJSON.data(using: .utf8))
        let tiny = try JSONDecoder.json5().decode(DeepseekV4Configuration.self, from: tinyData).validated()
        #expect(tiny.vocabSize == 256)
        #expect(tiny.numHiddenLayers == 4)
        #expect(tiny.numKeyValueHeads == 1)
    }

    @Test
    func decodesWrapperAliasesAndPreservesNullableRoundTrip() throws {
        let raw = """
        {
          "architectures": ["DeepseekV4ForConditionalGeneration"],
          "text_config": {
            "model_type": "deepseek-v4.1",
            "vocab_size": 1024,
            "hidden_size": 128,
            "num_hidden_layers": 4,
            "intermediate_size": 256,
            "num_attention_heads": 8,
            "num_key_value_heads": 1,
            "head_dim": 64,
            "q_lora_rank": null,
            "o_lora_rank": null,
            "o_groups": 2,
            "sliding_window": null,
            "index_topk": null,
            "hc_mult": 4,
            "hc_sinkhorn_iters": 16,
            "num_hash_layers": 2,
            "swiglu_limit": null,
            "expert_dtype": "bf16",
            "n_routed_experts": 8,
            "num_experts_per_tok": 2,
            "n_group": null,
            "topk_group": null,
            "num_nextn_predict_layers": 2
          },
          "vision_config": {
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "image_size": 112,
            "patch_size": 14
          },
          "quantization_config": { "bits": 4, "group_size": 64, "quant_method": "affine" }
        }
        """
        let data = try #require(raw.data(using: .utf8))
        let decoded = try JSONDecoder.json5().decode(DeepseekV4Configuration.self, from: data).validated()
        #expect(decoded.isV41)
        #expect(decoded.qLoraRank == nil)
        #expect(decoded.oLoraRank == nil)
        #expect(decoded.slidingWindow == nil)
        #expect(decoded.indexTopK == nil)
        #expect(decoded.swigluLimit == nil)
        #expect(decoded.nGroup == nil)
        #expect(decoded.expertDType == "bf16")
        #expect(decoded.visionConfig?.imageSize == 112)
        #expect(decoded.quantization?.bits == 4)

        let reencoded = try JSONEncoder().encode(decoded)
        let roundTrip = try JSONDecoder().decode(DeepseekV4Configuration.self, from: reencoded).validated()
        #expect(roundTrip == decoded)
    }

    @Test
    func rejectsInvalidConfigParameters() {
        let mutators: [(inout DeepseekV4Configuration) -> Void] = [
            { $0.modelType = "unknown_v99" },
            { $0.numAttentionHeads = 4; $0.oGroups = 3 },
            { $0.oGroups = 4; $0.oLoraRank = 30 },
            { $0.headDim = 511 },
            { $0.indexTopK = 0 },
            { $0.hcEps = 0 },
            { $0.swigluLimit = -2.0 },
            { $0.expertDType = "int3" },
            { $0.nGroup = 2; $0.topkGroup = 3 },
        ]
        for mutate in mutators {
            var cfg = DeepseekV4TestHelpers.makeTinyAttentionConfig()
            mutate(&cfg)
            #expect(throws: BasaltError.self) {
                _ = try cfg.validated(path: "test.json")
            }
        }
    }

    @Test
    func layerSchedulesMatchPatternAndLayerTypes() {
        let patternCfg = DeepseekV4Configuration { cfg in
            cfg.numHiddenLayers = 6
            cfg.slidingWindow = 64
            cfg.slidingWindowPattern = 3
            cfg.firstKDenseReplace = 1
            cfg.numHashLayers = 3
        }
        let slidingFlags = (0 ..< 6).map { patternCfg.usesSlidingWindow(layer: $0) }
        #expect(slidingFlags == [true, true, false, true, true, false])
        #expect(!patternCfg.isMoELayer(0))
        #expect(patternCfg.isMoELayer(1) && patternCfg.isHashRoutedLayer(1))
        #expect(patternCfg.isHashRoutedLayer(2))
        #expect(patternCfg.isMoELayer(3) && !patternCfg.isHashRoutedLayer(3))

        let explicitCfg = DeepseekV4Configuration { cfg in
            cfg.numHiddenLayers = 3
            cfg.slidingWindow = 64
            cfg.layerTypes = ["full_attention", "sliding_attention", "full_attention"]
        }
        #expect(!explicitCfg.usesSlidingWindow(layer: 0))
        #expect(explicitCfg.usesSlidingWindow(layer: 1))
        #expect(!explicitCfg.usesSlidingWindow(layer: 2))
    }

    @Test
    func sinkhornCoreDoublyStochasticAndDeterministic() {
        let logits4: [Float] = [
            10, -4, 0.5, 2,
            -8, 5, 1.2, -3,
            0, 0, -6, 9,
            3, -2, 4, -5,
        ]
        let mildLogits4: [Float] = [
            1.2, -0.4, 0.2, 0.8,
            -0.5, 1.1, 0.3, -0.2,
            0.1, 0.0, -0.8, 1.4,
            0.6, -0.3, 0.9, -0.7,
        ]
        let mildA = SinkhornHyperConnectionCore.normalizeDoublyStochastic(logits: mildLogits4, size: 4, iterations: 20, eps: 1e-6)
        let mildB = SinkhornHyperConnectionCore.normalizeDoublyStochastic(logits: mildLogits4, size: 4, iterations: 20, eps: 1e-6)
        #expect(mildA == mildB)
        #expect(SinkhornHyperConnectionCore.isDoublyStochastic(mildA, size: 4, tolerance: 1e-4))
        DeepseekV4TestHelpers.assertDoublyStochastic(mildA, size: 4)

        let p4a = SinkhornHyperConnectionCore.normalizeDoublyStochastic(logits: logits4, size: 4, iterations: 200, eps: 1e-6)
        #expect(SinkhornHyperConnectionCore.isDoublyStochastic(p4a, size: 4, tolerance: 5e-3))
        DeepseekV4TestHelpers.assertDoublyStochastic(p4a, size: 4, tolerance: 5e-3)

        let logits8 = (0 ..< 64).map { Float($0 % 11) * 1.3 - 5.0 }
        let p8 = SinkhornHyperConnectionCore.normalizeDoublyStochastic(logits: logits8, size: 8, iterations: 200, eps: 1e-6)
        #expect(SinkhornHyperConnectionCore.isDoublyStochastic(p8, size: 8, tolerance: 5e-3))
        #expect(SinkhornHyperConnectionCore.normalizeDoublyStochastic(logits: [1, 2], size: 4).isEmpty)
    }

    @Test
    func hashRoutingBucketsAreDistinctAndDeterministic() {
        let singleA = SinkhornHyperConnectionCore.hashRouteExpertIndex(tokenID: 42, layerIdx: 0, expertCount: 16)
        let singleB = SinkhornHyperConnectionCore.hashRouteExpertIndex(tokenID: 42, layerIdx: 0, expertCount: 16)
        #expect(singleA == singleB)
        #expect((0 ..< 16).contains(singleA))

        let topA = SinkhornHyperConnectionCore.hashRouteExpertIndices(tokenID: 42, layerIdx: 1, expertCount: 16, topK: 4)
        let topB = SinkhornHyperConnectionCore.hashRouteExpertIndices(tokenID: 42, layerIdx: 1, expertCount: 16, topK: 4)
        #expect(topA == topB)
        #expect(topA.count == 4)
        #expect(Set(topA).count == 4)
        #expect(topA.allSatisfy { (0 ..< 16).contains($0) })

        let hidden = [Float](repeating: 0.25, count: 16)
        let hA = SinkhornHyperConnectionCore.hashRouteHiddenBuckets(hidden: hidden, layerIdx: 0, expertCount: 8, topK: 3)
        let hB = SinkhornHyperConnectionCore.hashRouteHiddenBuckets(hidden: hidden, layerIdx: 0, expertCount: 8, topK: 3)
        #expect(hA == hB)
        #expect(Set(hA).count == 3)
    }
}

@Suite("DeepseekV4 MQA-512, DSA Indexer & Hyper-Connections (#974)", .serialized)
struct DeepseekV4AttentionAndHCTests {
    @Test
    func sinkhornHyperConnectionConservesMarginalsAndMatchesPureMLX() {
        withRandomState(MLXRandom.RandomState(seed: 97401)) {
            let hc = DeepseekV4HyperConnection(hiddenSize: 32, hcMult: 4, sinkhornIters: 20, hcEps: 1e-6)
            _ = hc.update(parameters: ModuleParameters.unflattened([
                ("phi_weight", MLXRandom.normal([128, 24], dtype: .float32) * Float(0.25)),
                ("alpha_pre", MLXArray([Float(0.2)])),
                ("alpha_post", MLXArray([Float(0.2)])),
                ("alpha_res", MLXArray([Float(0.5)])),
            ]))
            let x = MLXRandom.normal([2, 5, 32], dtype: .float32)
            let streams = DeepseekV4HyperConnection.expandStreams(x, rate: 4)

            hc.forcePureMLX = false
            let metalGates = hc.computeGates(streams)
            let metalOut = hc(streams, computeDType: .float32) { branchIn in branchIn * Float(0.5) }
            hc.forcePureMLX = true
            let mlxGates = hc.computeGates(streams)
            eval(metalGates.hRes, metalOut, mlxGates.hRes)

            #expect(DeepseekV4TestHelpers.maxAbsDiff(metalGates.hRes, mlxGates.hRes) <= 1e-4)
            let flatRes = metalGates.hRes.asArray(Float.self)
            for idx in 0 ..< 10 {
                let slice = Array(flatRes[(idx * 16) ..< ((idx + 1) * 16)])
                DeepseekV4TestHelpers.assertDoublyStochastic(slice, size: 4, tolerance: 5e-3)
            }
            let collapsed = DeepseekV4HyperConnection.collapseStreams(metalOut)
            #expect(collapsed.shape == [2, 5, 32])
            #expect(all(isFinite(collapsed)).item(Bool.self))
        }
    }

    @Test
    func mqa512AttentionMatchesReferenceForLoraAndDenseModes() throws {
        try withRandomState(MLXRandom.RandomState(seed: 97402)) {
            let loraCfg = DeepseekV4TestHelpers.makeTinyAttentionConfig(
                headDim: 512, qLoraRank: 24, oLoraRank: 32, oGroups: 2, indexTopK: nil
            )
            let attn = DeepseekV4MQA512Attention(loraCfg, layerIdx: 0)
            let x = MLXRandom.normal([2, 6, 64], dtype: .float32)
            let cache = KVCacheSimple()
            let actual = attn(x, mask: .causal, cache: cache, probe: nil)
            let expected = try DeepseekV4TestHelpers.referenceAttention(attn, x: x, mask: .causal)
            eval(actual, expected)
            #expect(actual.shape == [2, 6, 64])
            #expect(DeepseekV4TestHelpers.maxAbsDiff(actual, expected) <= 1e-4)
            #expect(cache.state[0].dim(1) == 1)
            #expect(cache.state[0].dim(3) == 512)

            let directCfg = DeepseekV4TestHelpers.makeTinyAttentionConfig(
                headDim: 512, qLoraRank: nil, oLoraRank: nil, oGroups: 2, indexTopK: nil
            )
            let directAttn = DeepseekV4MQA512Attention(directCfg, layerIdx: 0)
            let directOut = directAttn(x, mask: .causal, cache: nil, probe: nil)
            let directRef = try DeepseekV4TestHelpers.referenceAttention(directAttn, x: x, mask: .causal)
            eval(directOut, directRef)
            #expect(DeepseekV4TestHelpers.maxAbsDiff(directOut, directRef) <= 1e-4)
        }
    }

    @Test
    func dsaSparseIndexerEnforcesTopKAndSlidingWindow() {
        withRandomState(MLXRandom.RandomState(seed: 97403)) {
            let indexer = DeepseekV4SparseIndexer(DeepseekV4SparseIndexer.Config(
                hiddenSize: 64, qInputDim: 24, keyInputDim: 512, indexHeads: 2, indexHeadDim: 16, topK: 3
            ))
            let x = MLXRandom.normal([1, 6, 64], dtype: .float32)
            let qIn = MLXRandom.normal([1, 6, 24], dtype: .float32)
            let keys = MLXRandom.normal([1, 1, 6, 512], dtype: .float32)
            let qPos = MLXArray(Int32(0) ..< Int32(6)).reshaped(1, 6, 1)
            let kPos = MLXArray(Int32(0) ..< Int32(6)).reshaped(1, 1, 6)
            let allowed = (kPos .<= qPos) .&& (kPos .> (qPos - Int32(3)))

            let metal = indexer.scoreAndSelectTopK(x: x, qInput: qIn, cachedKeys: keys, allowedMask: allowed, useMetal: true)
            let pure = indexer.scoreAndSelectTopK(x: x, qInput: qIn, cachedKeys: keys, allowedMask: allowed, useMetal: false)
            eval(metal.indices, metal.scores, pure.indices, pure.scores)
            let metalFinite = MLX.where(allowed, metal.scores, MLXArray(Float(0)))
            let pureFinite = MLX.where(allowed, pure.scores, MLXArray(Float(0)))
            #expect(DeepseekV4TestHelpers.maxAbsDiff(metalFinite, pureFinite) <= 1e-4)
            #expect(all(MLX.where(allowed, MLXArray(true), metal.scores .== MLXArray(-Float.infinity))).item(Bool.self))
            #expect(all(MLX.where(allowed, MLXArray(true), pure.scores .== MLXArray(-Float.infinity))).item(Bool.self))

            let idxHost = metal.indices.asArray(Int32.self)
            for row in 0 ..< 6 {
                let rowIndices = Array(idxHost[(row * 3) ..< ((row + 1) * 3)])
                let validCount = rowIndices.filter { $0 >= 0 }.count
                #expect(validCount == min(3, row + 1))
                for kIdx in rowIndices where kIdx >= 0 {
                    #expect(Int(kIdx) <= row && Int(kIdx) > row - 3)
                }
            }

            let denseCfg = DeepseekV4TestHelpers.makeTinyAttentionConfig(headDim: 32, slidingWindow: nil, indexTopK: nil)
            let sparseCfg = DeepseekV4TestHelpers.makeTinyAttentionConfig(headDim: 32, slidingWindow: nil, indexTopK: 8)
            let denseAttn = DeepseekV4MQA512Attention(denseCfg, layerIdx: 0)
            let sparseAttn = DeepseekV4MQA512Attention(sparseCfg, layerIdx: 0)
            _ = sparseAttn.update(parameters: denseAttn.parameters())
            let denseOut = denseAttn(x, mask: .causal, cache: nil)
            let sparseOut = sparseAttn(x, mask: .causal, cache: nil)
            eval(denseOut, sparseOut)
            #expect(DeepseekV4TestHelpers.maxAbsDiff(denseOut, sparseOut) <= 1e-4)
        }
    }

    @Test
    func slidingWindowRestrictsHistoryVisibility() {
        withRandomState(MLXRandom.RandomState(seed: 97404)) {
            let winCfg = DeepseekV4TestHelpers.makeTinyAttentionConfig(headDim: 32, slidingWindow: 3, indexTopK: 2)
            let fullCfg = DeepseekV4TestHelpers.makeTinyAttentionConfig(headDim: 32, slidingWindow: nil, indexTopK: 2)
            let winAttn = DeepseekV4MQA512Attention(winCfg, layerIdx: 0)
            let fullAttn = DeepseekV4MQA512Attention(fullCfg, layerIdx: 0)
            _ = fullAttn.update(parameters: winAttn.parameters())

            let baseX = MLXRandom.normal([1, 8, 64], dtype: .float32)
            let deltaPrefix = MLXRandom.normal([1, 2, 64], dtype: .float32) * Float(5.0)
            let perturbedX = concatenated([baseX[0..., 0 ..< 2, 0...] + deltaPrefix, baseX[0..., 2..., 0...]], axis: 1)

            let winA = winAttn(baseX, mask: .causal, cache: nil)
            let winB = winAttn(perturbedX, mask: .causal, cache: nil)
            let fullA = fullAttn(baseX, mask: .causal, cache: nil)
            let fullB = fullAttn(perturbedX, mask: .causal, cache: nil)
            eval(winA, winB, fullA, fullB)

            #expect(DeepseekV4TestHelpers.maxAbsDiff(winA[0..., 7 ..< 8, 0...], winB[0..., 7 ..< 8, 0...]) <= 1e-5)
            #expect(DeepseekV4TestHelpers.maxAbsDiff(fullA[0..., 7 ..< 8, 0...], fullB[0..., 7 ..< 8, 0...]) > 1e-4)
        }
    }
}

@Suite("DeepseekV4 Hash MoE, SwiGLU Limit, MTP & KV Parity (#974)", .serialized)
struct DeepseekV4MoEAndModelTests {
    @Test
    func swigluLimitClipsOutputsAndMoESupportsHashAndLearnedRouting() {
        withRandomState(MLXRandom.RandomState(seed: 97405)) {
            let raw = DeepseekV4Activation.swiglu(
                gate: MLXArray([Float(100), -100, 1.0]), up: MLXArray([Float(10), 10, 2.0]), limit: 7.0
            )
            eval(raw)
            let clipped = raw.asArray(Float.self)
            #expect(clipped.allSatisfy { $0 <= 7.0 && $0 >= -7.0 })

            let cfg = DeepseekV4Configuration { c in
                c.hiddenSize = 32
                c.numHiddenLayers = 3
                c.intermediateSize = 64
                c.moeIntermediateSize = 32
                c.nRoutedExperts = 6
                c.numExpertsPerTok = 2
                c.nSharedExperts = 1
                c.firstKDenseReplace = 0
                c.numHashLayers = 1
                c.nGroup = 2
                c.topkGroup = 1
                c.swigluLimit = 5.0
                c.routedScalingFactor = 2.0
                c.expertDType = "bfloat16"
            }
            let hashMoE = DeepseekV4SparseMoE(cfg, layerIdx: 0)
            let learnedMoE = DeepseekV4SparseMoE(cfg, layerIdx: 1)
            #expect(hashMoE.gate == nil)
            #expect(learnedMoE.gate != nil)

            let x = MLXRandom.normal([1, 3, 32], dtype: .float32)
            let idsA = MLXArray([Int32(3), 9, 15], [1, 3])
            let idsB = MLXArray([Int32(4), 10, 16], [1, 3])
            let outA1 = hashMoE(x, tokenIDs: idsA, probe: nil)
            let outA2 = hashMoE(x, tokenIDs: idsA, probe: nil)
            let outB = hashMoE(x, tokenIDs: idsB, probe: nil)
            let outHidden = hashMoE(x)
            let learnedOut = learnedMoE(x, tokenIDs: idsA, probe: nil)
            eval(outA1, outA2, outB, outHidden, learnedOut)

            #expect(DeepseekV4TestHelpers.maxAbsDiff(outA1, outA2) == 0)
            #expect(DeepseekV4TestHelpers.maxAbsDiff(outA1, outB) > 1e-4)
            #expect(all(isFinite(outHidden)).item(Bool.self))
            #expect(all(isFinite(learnedOut)).item(Bool.self))
        }
    }

    @Test
    func checkpointSanitizeMapsExpertsMTPAndDropsDisabledKeys() throws {
        let cfgWithMTP = DeepseekV4Configuration { c in
            c.hiddenSize = 32
            c.numHiddenLayers = 2
            c.firstKDenseReplace = 1
            c.numHashLayers = 0
            c.nRoutedExperts = 2
            c.numNextnPredictLayers = 1
        }
        let fusedGateUp = MLXArray.zeros([2, 16, 32], dtype: .float32)
        let fusedDown = MLXArray.zeros([2, 32, 8], dtype: .float32)
        let rawWeights: [String: MLXArray] = [
            "language_model.model.word_embeddings.weight": MLXArray.zeros([64, 32], dtype: .float32),
            "language_model.model.layers.1.mlp.experts.gate_up_proj.weight": fusedGateUp,
            "language_model.model.layers.1.mlp.experts.down_proj.weight": fusedDown,
            "language_model.model.layers.1.mlp.shared_expert.gate_proj.weight": MLXArray.zeros([8, 32], dtype: .float32),
            "language_model.model.layers.1.mlp.expert_bias": MLXArray.zeros([2], dtype: .float32),
            "mtp.pre_fc_norm_embedding.weight": MLXArray.ones([32], dtype: .float32),
            "model.layers.2.mlp.experts.0.w1.weight": MLXArray.zeros([8, 32], dtype: .float32),
            "model.layers.2.mlp.experts.1.w1.weight": MLXArray.zeros([8, 32], dtype: .float32),
            "vision_tower.encoder.weight": MLXArray.ones([4], dtype: .float32),
            "model.layers.0.self_attn.rotary_emb.inv_freq": MLXArray.ones([4], dtype: .float32),
        ]
        let mapped = DeepseekV4Checkpoint.sanitize(rawWeights, config: cfgWithMTP)
        #expect(mapped["model.embed_tokens.weight"] != nil)
        #expect(mapped["model.layers.1.mlp.switch_mlp.gate_proj.weight"]?.shape == [2, 8, 32])
        #expect(mapped["model.layers.1.mlp.switch_mlp.up_proj.weight"]?.shape == [2, 8, 32])
        #expect(mapped["model.layers.1.mlp.switch_mlp.down_proj.weight"]?.shape == [2, 32, 8])
        #expect(mapped["model.layers.1.mlp.shared_experts.gate_proj.weight"] != nil)
        #expect(mapped["model.layers.1.mlp.gate.e_score_correction_bias"] != nil)
        #expect(mapped["mtp.enorm.weight"] != nil)
        #expect(mapped["mtp.layers.0.mlp.switch_mlp.gate_proj.weight"]?.shape == [2, 8, 32])
        #expect(mapped["vision_tower.encoder.weight"] == nil)
        #expect(mapped["model.layers.0.self_attn.rotary_emb.inv_freq"] == nil)

        var noMTP = cfgWithMTP
        noMTP.numNextnPredictLayers = 0
        let droppedMTP = DeepseekV4Checkpoint.sanitize(rawWeights, config: noMTP)
        #expect(!droppedMTP.keys.contains { $0.hasPrefix("mtp.") })
    }

    @Test
    func tinyFixtureKVCacheGreedyParityMTPAndProbe() throws {
        let data = try #require(DeepseekV4Model.tinyConfigJSON.data(using: .utf8))
        let model = try withRandomState(MLXRandom.RandomState(seed: 97406)) {
            try DeepseekV4Model(configurationData: data)
        }
        #expect(model.kvHeads == [1, 1, 1, 1])
        #expect(model.mtp != nil)

        let prompt = MLXArray([Int32(1), 7, 19, 3, 42, 11, 88, 5, 17, 29], [1, 10])
        let fullResult = model.forwardHiddenAndLogits(prompt, cache: nil)
        let mtpLogits = try #require(model.forwardMTP(nextTokens: prompt, hiddenStates: fullResult.hidden))
        eval(fullResult.hidden, fullResult.logits, mtpLogits)
        #expect(mtpLogits.shape == [1, 10, model.vocabularySize])
        #expect(all(isFinite(mtpLogits)).item(Bool.self))

        let stepCache = try model.newCache(parameters: nil)
        #expect(stepCache.count == 4)
        #expect(stepCache[0] is RotatingKVCache)
        #expect(stepCache[1] is KVCacheSimple)
        var stepLogits: [MLXArray] = []
        for idx in 0 ..< 10 {
            stepLogits.append(model(prompt[0..., idx ..< (idx + 1)], cache: stepCache))
        }
        let stepped = concatenated(stepLogits, axis: 1)

        let chunkCache = try model.newCache(parameters: nil)
        let prefixOut = model(prompt[0..., 0 ..< 6], cache: chunkCache)
        var tailOut = [prefixOut]
        for idx in 6 ..< 10 {
            tailOut.append(model(prompt[0..., idx ..< (idx + 1)], cache: chunkCache))
        }
        let chunked = concatenated(tailOut, axis: 1)
        eval(stepped, chunked)

        let fullTokens = DeepseekV4TestHelpers.greedyTokens(fullResult.logits)
        let stepTokens = DeepseekV4TestHelpers.greedyTokens(stepped)
        let chunkTokens = DeepseekV4TestHelpers.greedyTokens(chunked)
        #expect(fullTokens == stepTokens)
        #expect(stepTokens == chunkTokens)
        #expect(DeepseekV4TestHelpers.maxAbsDiff(fullResult.logits[0..., 9 ..< 10, 0...], stepped[0..., 9 ..< 10, 0...]) <= 1e-3)
        #expect(DeepseekV4TestHelpers.maxAbsDiff(stepped, chunked) <= 1e-4)

        let probe = DeepseekV4TestProbe()
        let probed = model.forwardWithProbe(prompt[0..., 0 ..< 4], cache: nil, probe: probe)
        eval(probed)
        #expect(probe.layerResiduals[0] == [1, 4, 64])
        #expect(probe.layerAttentionShapes[1] == [1, 4, 4, 4])
        #expect(probe.routerTopKShapes[0] == [1, 4, 2])
        #expect(probe.routerTopKShapes[1] == [1, 4, 2])
    }

    @Test
    func registersAliasesOnLLMTypeRegistry() async throws {
        await DeepseekV4Model.registerAliases()
        let data = try #require(DeepseekV4Model.tinyConfigJSON.data(using: .utf8))
        for alias in DeepseekV4Model.supportedModelTypes {
            let created = try await LLMTypeRegistry.shared.createModel(configuration: data, modelType: alias)
            #expect(created is DeepseekV4Model)
        }
    }
}
