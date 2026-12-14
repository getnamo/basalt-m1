import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("PHOTON causality, single-level RecGen, and U-Net upcycling", .serialized)
struct PHOTONAuditTests {
    private func makeConfig(
        levels: Int,
        chunks: [Int],
        conds: [Int],
        mode: PHOTONDecodingMode = .hierGen,
        converterType: PHOTONConverterType = .conv1d
    ) -> PHOTONConfiguration {
        var cfg = PHOTONConfiguration(
            vocabSize: 32,
            levels: levels,
            chunkFactors: chunks,
            conditioningLengths: conds,
            decodingMode: mode,
            recursiveLossAlpha: 0.3
        )
        cfg.hiddenDim = 32
        cfg.intermediateDim = 64
        cfg.numLayers = 1
        cfg.numHeads = 4
        cfg.numKVHeads = 2
        cfg.headDim = 8
        cfg.converterType = converterType
        return cfg
    }

    private func makeModel(_ config: PHOTONConfiguration, seed: UInt64) -> PHOTONModel {
        withRandomState(MLXRandom.RandomState(seed: seed)) {
            let model = PHOTONModel(config)
            eval(model)
            return model
        }
    }

    private func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        eval(a, b)
        return abs(a - b).max().item(Float.self)
    }

    @Test("Maintains strict lower-triangular causality with zero blind spots at L=2 and L=3")
    func strictLowerTriangularCausalityWithoutBlindSpots() throws {
        let cases: [(Int, [Int], [Int], Int)] = [
            (2, [4, 4], [2, 2], 16),
            (3, [2, 2, 2], [2, 2, 2], 12),
        ]
        for (levels, chunks, conds, seqLen) in cases {
            let cfg = makeConfig(levels: levels, chunks: chunks, conds: conds)
            let model = makeModel(cfg, seed: UInt64(700 + levels))
            let baseIds = (0 ..< seqLen).map { Int32(($0 * 5 + 3) % cfg.vocabSize) }
            let baseTokens = MLXArray(baseIds).reshaped(1, seqLen)
            let baseStream = model.forward(baseTokens, cache: nil, mode: .hierGen)
            let baseEnc = PHOTONUpcycler.encodeAllLevels(model: model, tokens: baseTokens)
            let baseDec = PHOTONUpcycler.decodeAllLevelsForLoss(
                model: model, tokens: baseTokens, encoderStates: baseEnc, dtype: baseEnc[0].dtype
            )
            let baseTrain = model.projectLogits(baseDec.tokenHidden[0..., 1 ..< seqLen, 0...])
            #expect(maxAbsDiff(baseStream[0..., ..<(seqLen - 1), 0...], baseTrain) < 1e-4)

            for pos in [0, 3, 4, 7, seqLen - 2, seqLen - 1] {
                var perturbed = baseIds
                perturbed[pos] = (perturbed[pos] + 7) % Int32(cfg.vocabSize)
                let pertTokens = MLXArray(perturbed).reshaped(1, seqLen)
                let pertStream = model.forward(pertTokens, cache: nil, mode: .hierGen)
                if pos > 0 {
                    #expect(maxAbsDiff(baseStream[0..., ..<pos, 0...], pertStream[0..., ..<pos, 0...]) == 0)
                }
                #expect(maxAbsDiff(baseStream[0..., pos ..< (pos + 1), 0...], pertStream[0..., pos ..< (pos + 1), 0...]) > 1e-5)
            }
        }
    }

    @Test("Single-level RecGen matches HierGen across non-aligned prompts and chunk boundaries")
    func singleLevelRecGenParityAndNonAlignedDecode() throws {
        let cfg = makeConfig(levels: 1, chunks: [4], conds: [2], mode: .recGen)
        let model = makeModel(cfg, seed: 801)
        let fullIds = (0 ..< 13).map { Int32(($0 * 3 + 1) % cfg.vocabSize) }
        let fullTokens = MLXArray(fullIds).reshaped(1, 13)

        let hierCache = try model.newCache(parameters: nil)
        let hierLogits = model.forward(fullTokens, cache: hierCache, mode: .hierGen)

        let recCache = try model.newCache(parameters: nil)
        let recLogits = model.forward(fullTokens, cache: recCache, mode: .recGen)
        #expect(maxAbsDiff(hierLogits, recLogits) < 1e-4)

        let promptIds = Array(fullIds.prefix(5))
        let input = LMInput(tokens: MLXArray(promptIds))
        let iterRecCache = try model.newCache(parameters: nil)
        let iterHierCache = try model.newCache(parameters: nil)

        let recTokens = Array(try TokenIterator(
            input: input,
            model: model,
            cache: iterRecCache,
            processor: nil,
            sampler: ArgMaxSampler(),
            prefill: PrefillParameters(stepSize: 4),
            maxTokens: 8
        ))
        var hierCfg = cfg
        hierCfg.decodingMode = .hierGen
        let hierModel = makeModel(hierCfg, seed: 801)
        let hierTokens = Array(try TokenIterator(
            input: input,
            model: hierModel,
            cache: iterHierCache,
            processor: nil,
            sampler: ArgMaxSampler(),
            prefill: PrefillParameters(stepSize: 4),
            maxTokens: 8
        ))
        #expect(recTokens.count == 8)
        #expect(recTokens == hierTokens)
    }

    @Test("Upcycles donor layers in U-Net order and initializes non-zero start latents and zero bridge biases")
    func upcyclerUNetLayerOrderAndBridgeInitialization() throws {
        let cfg = makeConfig(levels: 2, chunks: [2, 2], conds: [2, 2], converterType: .conv1d)
        var donor: [String: MLXArray] = [
            "model.embed_tokens.weight": MLXRandom.normal([cfg.vocabSize, cfg.hiddenDim]) * 0.02,
            "model.norm.weight": MLXArray.ones([cfg.hiddenDim], dtype: .float32),
            "lm_head.weight": MLXRandom.normal([cfg.vocabSize, cfg.hiddenDim]) * 0.02,
        ]
        for layerIdx in 0 ..< 4 {
            let p = "model.layers.\(layerIdx)"
            let marker = MLXArray(Float(layerIdx + 1))
            donor["\(p).self_attn.q_proj.weight"] = MLXArray.full([cfg.numHeads * cfg.headDim, cfg.hiddenDim], values: marker)
            donor["\(p).self_attn.k_proj.weight"] = MLXArray.full([cfg.numKVHeads * cfg.headDim, cfg.hiddenDim], values: marker)
            donor["\(p).self_attn.v_proj.weight"] = MLXArray.full([cfg.numKVHeads * cfg.headDim, cfg.hiddenDim], values: marker)
            donor["\(p).self_attn.o_proj.weight"] = MLXArray.full([cfg.hiddenDim, cfg.numHeads * cfg.headDim], values: marker)
            donor["\(p).mlp.gate_proj.weight"] = MLXArray.full([cfg.intermediateDim, cfg.hiddenDim], values: marker)
            donor["\(p).mlp.up_proj.weight"] = MLXArray.full([cfg.intermediateDim, cfg.hiddenDim], values: marker)
            donor["\(p).mlp.down_proj.weight"] = MLXArray.full([cfg.hiddenDim, cfg.intermediateDim], values: marker)
            donor["\(p).input_layernorm.weight"] = MLXArray.full([cfg.hiddenDim], values: marker)
            donor["\(p).post_attention_layernorm.weight"] = MLXArray.full([cfg.hiddenDim], values: marker)
        }

        let photon = PHOTONModel(cfg)
        _ = try PHOTONUpcycler.upcycleWeights(from: donor, into: photon)
        let params = Dictionary(photon.parameters().flattened(), uniquingKeysWith: { _, latest in latest })

        #expect(params["levels.0.encoder.layers.0.self_attn.q_proj.weight"]?.mean().item(Float.self) == 1.0)
        #expect(params["levels.1.encoder.layers.0.self_attn.q_proj.weight"]?.mean().item(Float.self) == 2.0)
        #expect(params["levels.1.decoder.layers.0.self_attn.q_proj.weight"]?.mean().item(Float.self) == 3.0)
        #expect(params["levels.0.decoder.layers.0.self_attn.q_proj.weight"]?.mean().item(Float.self) == 4.0)

        for lvl in 0 ..< 2 {
            let startLatent = try #require(params["levels.\(lvl).start_latent"])
            #expect(abs(startLatent).max().item(Float.self) > 0)
            let convBias = try #require(params["levels.\(lvl).converter.conv.bias"])
            #expect(abs(convBias).max().item(Float.self) == 0)
        }
        let chunkerBias = try #require(params["levels.1.chunker.proj.bias"])
        #expect(abs(chunkerBias).max().item(Float.self) == 0)

        let linearCfg = makeConfig(levels: 2, chunks: [2, 2], conds: [2, 2], converterType: .linear)
        let linearPhoton = PHOTONModel(linearCfg)
        _ = try PHOTONUpcycler.upcycleWeights(from: donor, into: linearPhoton)
        let linearParams = Dictionary(linearPhoton.parameters().flattened(), uniquingKeysWith: { _, latest in latest })
        let linConv = try #require(linearParams["levels.0.converter.proj.weight"])
        let expected = MLX.tiled(MLXArray.eye(linearCfg.hiddenDim, dtype: .float32) / 2.0, repetitions: [2, 1])
        #expect(maxAbsDiff(linConv, expected) < 1e-6)
    }
}

@Suite("PHOTON sparse cache round-trip", .serialized)
struct PHOTONCacheRoundTripTests {
    @Test("PHOTONLevelCache state and metaState round-trip preserves sparse slots in both setter orders")
    func levelCacheSparseStateRoundTrip() throws {
        var cfg = PHOTONConfiguration(
            vocabSize: 32,
            levels: 2,
            chunkFactors: [2, 2],
            conditioningLengths: [2, 2],
            decodingMode: .recGen
        )
        cfg.hiddenDim = 32
        cfg.intermediateDim = 64
        cfg.numLayers = 1
        cfg.numHeads = 4
        cfg.numKVHeads = 2
        cfg.headDim = 8

        let model = withRandomState(MLXRandom.RandomState(seed: 713)) {
            let m = PHOTONModel(cfg)
            eval(m)
            return m
        }
        let seq = MLXArray((0 ..< 9).map { Int32(($0 * 5 + 2) % 32) }).reshaped(1, 9)
        let originalCaches = try model.newCache(parameters: nil)
        _ = model.forward(seq[0..., ..<5], cache: originalCaches, mode: .hierGen)
        model.releaseLowerEncoderCaches(in: originalCaches)

        var metaFirstCaches = try model.newCache(parameters: nil)
        var stateFirstCaches = try model.newCache(parameters: nil)
        for idx in 0 ..< cfg.levels {
            let src = originalCaches[idx]
            metaFirstCaches[idx].metaState = src.metaState
            metaFirstCaches[idx].state = src.state
            stateFirstCaches[idx].state = src.state
            stateFirstCaches[idx].metaState = src.metaState
        }

        let expectedTail = model.forward(seq[0..., 5 ..< 9], cache: originalCaches, mode: .recGen)
        let metaFirstTail = model.forward(seq[0..., 5 ..< 9], cache: metaFirstCaches, mode: .recGen)
        let stateFirstTail = model.forward(seq[0..., 5 ..< 9], cache: stateFirstCaches, mode: .recGen)
        eval(expectedTail, metaFirstTail, stateFirstTail)

        #expect(abs(expectedTail - metaFirstTail).max().item(Float.self) < 1e-4)
        #expect(abs(expectedTail - stateFirstTail).max().item(Float.self) < 1e-4)
        let restoredSnap = model.cacheFootprintSnapshot(in: stateFirstCaches)
        #expect(restoredSnap.lowerEncoderLevelsReleased == true)
        #expect(restoredSnap.encoderKVPositionsPerLevel[0] == 0)
    }
}
