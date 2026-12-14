import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

@Suite("AliceAI-Foundation-80B-A3B (alice_ai) P4: rewindable KDA cache and MTP speculative decode parity (#982)", .serialized)
struct AliceAIMTPTests {
    static let promptTokens: [Int32] = [5, 19, 42, 7, 88, 13, 64, 21]

    static func makeTinyTargetAndDrafter() throws -> (AliceAIModel, AliceAIMTPDraftModel) {
        let target = try #require(try TinyModel.make(.aliceAI) as? AliceAIModel)
        let drafter = withRandomState(MLXRandom.RandomState(seed: 9824)) {
            AliceAIMTPDraftModel(target.configuration)
        }
        eval(target.parameters(), drafter.parameters())
        return (target, drafter)
    }

    static func greedyPlain(_ model: AliceAIModel, prompt: [Int32], steps: Int) throws -> [Int] {
        let caches = try model.newCache(parameters: nil)
        var logits = model(MLXArray(prompt)[.newAxis], cache: caches)
        var out: [Int] = []
        for _ in 0 ..< steps {
            let next = argMax(logits[0, -1, 0...], axis: -1)
            eval(next)
            let token = Int(next.item(Int32.self))
            out.append(token)
            logits = model(MLXArray([Int32(token)])[.newAxis], cache: caches)
        }
        return out
    }

    @Test("AliceAIKDACache rewinds conv and KDA recurrent state bitwise after a rejected speculative block")
    func kdaCacheRewindParity() throws {
        let (model, _) = try Self.makeTinyTargetAndDrafter()
        let prefix = Array(Self.promptTokens.prefix(5))
        let accepted = Array(Self.promptTokens[5 ..< 7])
        let extra: [Int32] = [101, 102, 103]
        let probe: [Int32] = [200]

        let refCache = try model.newCache(parameters: nil)
        _ = model(MLXArray(prefix)[.newAxis], cache: refCache)
        _ = model(MLXArray(accepted)[.newAxis], cache: refCache)
        let refLogits = model(MLXArray(probe)[.newAxis], cache: refCache).asType(.float32)

        let specCache = try model.newCache(parameters: nil)
        _ = model(MLXArray(prefix)[.newAxis], cache: specCache)
        _ = model(MLXArray(accepted + extra)[.newAxis], cache: specCache)
        for layer in specCache {
            #expect(layer.trim(extra.count) == extra.count)
        }
        let specLogits = model(MLXArray(probe)[.newAxis], cache: specCache).asType(.float32)

        eval(refLogits, specLogits)
        #expect(refLogits.asArray(Float.self) == specLogits.asArray(Float.self))
        for idx in 0 ..< 3 {
            let refLayer = try #require(refCache[idx] as? AliceAIKDACache)
            let specLayer = try #require(specCache[idx] as? AliceAIKDACache)
            #expect(refLayer.offset == specLayer.offset)
            for slot in 0 ..< 4 {
                let r = try #require(refLayer[slot]).asType(.float32)
                let s = try #require(specLayer[slot]).asType(.float32)
                eval(r, s)
                #expect(r.asArray(Float.self) == s.asArray(Float.self))
            }
        }
    }

    @Test("MTPSidecar loads AliceAI in-shard bare HF and Q4 quantized MTP weights strictly")
    func sidecarLoadsBareHFAndQuantizedMTP() throws {
        let (target, drafter) = try Self.makeTinyTargetAndDrafter()
        let hfDir = FileManager.default.temporaryDirectory.appendingPathComponent("alice-mtp-hf-\(UUID().uuidString)")
        let q4Dir = FileManager.default.temporaryDirectory.appendingPathComponent("alice-mtp-q4-\(UUID().uuidString)")
        defer {
            try? FileManager.default.removeItem(at: hfDir)
            try? FileManager.default.removeItem(at: q4Dir)
        }
        try FileManager.default.createDirectory(at: hfDir, withIntermediateDirectories: true)
        try Data(TinyModel.Family.aliceAI.config.utf8).write(to: hfDir.appendingPathComponent("config.json"))

        var combined: [String: MLXArray] = Dictionary(uniqueKeysWithValues: target.parameters().flattened())
        for (key, value) in drafter.parameters().flattened() {
            if key.hasSuffix(".mlp.experts.gate_up_proj.weight") || key.hasSuffix(".mlp.experts.down_proj.weight") {
                combined[String(key.dropLast(".weight".count))] = value
            } else {
                combined[key] = value
            }
        }
        try save(arrays: combined, url: hfDir.appendingPathComponent("model.safetensors"))

        let loadedHF = try #require(try MTPSidecar.load(directory: hfDir, target: target))
        #expect(loadedHF is GreedyDraftingMTPDrafter)

        _ = try WeightConverter(precision: .affine(bits: 4, groupSize: 32)).run(source: hfDir, output: q4Dir)
        let loadedQ4 = try #require(try MTPSidecar.load(directory: q4Dir, target: target))
        #expect(loadedQ4 is GreedyDraftingMTPDrafter)
        #expect(ModelCapabilities.of(modelType: "alice_ai")?.allows(.mtp) == true)
    }

    @Test("MTPSpeculativeTokenIterator produces exact greedy token parity with plain AliceAIModel decode",
          arguments: [2, 4])
    func speculativeDecodeMatchesPlainGreedy(blockSize: Int) throws {
        let (target, drafter) = try Self.makeTinyTargetAndDrafter()
        let expected = try Self.greedyPlain(target, prompt: Self.promptTokens, steps: 16)
        let params = GenerateParameters(maxTokens: 16, temperature: 0)
        let input = LMInput(tokens: MLXArray(Self.promptTokens))
        var iterator = try MTPSpeculativeTokenIterator(
            input: input,
            mainModel: target,
            drafter: GreedyDraftingMTPDrafter(drafter),
            parameters: params,
            blockSize: blockSize
        )
        var actual: [Int] = []
        while let token = iterator.next() {
            actual.append(token)
        }
        #expect(actual == expected)
    }

    @Test("AliceAI engine reuses prompt cache and MTP prefix across turns and supports draft-expert pruning (#982)")
    func engineTwoTurnPromptCacheReuseWithMTPAndPruning() async throws {
        let (target, drafter) = try Self.makeTinyTargetAndDrafter()
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("alice-mtp-prune-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try Data(TinyModel.Family.aliceAI.config.utf8).write(to: dir.appendingPathComponent("config.json"))
        var mtpWeights: [String: MLXArray] = [:]
        for (key, value) in drafter.parameters().flattened() {
            if key.hasSuffix(".mlp.experts.gate_up_proj.weight") || key.hasSuffix(".mlp.experts.down_proj.weight") {
                mtpWeights[String(key.dropLast(".weight".count))] = value
            } else {
                mtpWeights[key] = value
            }
        }
        try save(arrays: mtpWeights, url: dir.appendingPathComponent("mtp.safetensors"))
        let pruned = try #require(try MTPSidecar.load(directory: dir, target: target, draftExperts: 1) as? GreedyDraftingMTPDrafter)
        let inner = try #require(pruned.inner as? AliceAIMTPDraftModel)
        #expect(inner.mtp.layers[0].mlp.gate.topK == 1)

        let aliceConfig = target.configuration
        func makeEngine() async throws -> MLXInferenceEngine {
            let engine = MLXInferenceEngine(EngineConfiguration(promptCacheBytes: 1 << 30, mtp: true))
            let container = try TinyModel.container(.aliceAI)
            await engine.attach(container, profile: AliceAIProfile())
            await engine.useMTPDrafter(in: container) { _ in
                withRandomState(MLXRandom.RandomState(seed: 9824)) {
                    GreedyDraftingMTPDrafter(AliceAIMTPDraftModel(aliceConfig))
                }
            }
            return engine
        }
        let warm = try await makeEngine()
        let first = try await warm.generate(request: greedy(Conversation.firstTurn, key: "alice-mtp", maxTokens: 16))
        let reused = try await warm.generate(request: greedy(Conversation.afterToolCall, key: "alice-mtp", maxTokens: 16))
        let cold = try await makeEngine().generate(request: greedy(Conversation.afterToolCall, key: nil, maxTokens: 16))
        #expect(first.cachedPromptTokens == 0)
        #expect(reused.cachedPromptTokens > 0)
        #expect((reused.draftTokens ?? 0) > 0)
        #expect(reused.generatedText == cold.generatedText)
        #expect(reused.acceptedDraftTokens == cold.acceptedDraftTokens)
    }
}

extension AliceAIMTPTests {
    @Test("Early rewindLastRound trims AliceAI KDA and attention caches cleanly, and 1-token / short prefill checkpoints persist")
    func earlyFinalizeGenerationAndCheckpointHistory() throws {
        let (target, drafter) = try Self.makeTinyTargetAndDrafter()
        #expect((target as any SpeculativeCacheRewindModel).maximumNativeTargetCacheRewind == AliceAIKDACache.maximumRewind)

        let shortCache = try target.newCache(parameters: nil)
        _ = target(MLXArray(Self.promptTokens)[.newAxis], cache: shortCache)
        #expect(shortCache.allSatisfy { $0.isTrimmable })
        #expect(trimPromptCache(shortCache, numTokens: 2) == 2)
        #expect(shortCache.allSatisfy { $0.offset == Self.promptTokens.count - 2 })

        let stepCache = try target.newCache(parameters: nil)
        let prefix = Array(Self.promptTokens.prefix(4))
        _ = target(MLXArray(prefix)[.newAxis], cache: stepCache)
        for token in Self.promptTokens.dropFirst(4) {
            _ = target(MLXArray([token])[.newAxis], cache: stepCache)
        }
        #expect(trimPromptCache(stepCache, numTokens: 3) == 3)
        #expect(stepCache.allSatisfy { $0.offset == 5 })

        let expected = try Self.greedyPlain(target, prompt: Self.promptTokens, steps: 10)
        let specCache = try target.newCache(parameters: nil)
        let storage = KVCacheStorage(specCache)
        _ = target(MLXArray(Self.promptTokens)[.newAxis], cache: specCache)
        storage.commitProcessedTokens(Self.promptTokens.count)
        let round = try #require(storage.beginRound(maximumPositions: 4))
        let verifyTokens = Array(expected.prefix(4)).map(Int32.init)
        _ = target(MLXArray(verifyTokens)[.newAxis], cache: round.caches)
        _ = storage.commit(round, retaining: 3)
        #expect(storage.rewindLastRound(2) == 2)
        #expect(storage.processedTokenCount == Self.promptTokens.count + 1)
        #expect(specCache.allSatisfy { $0.offset == Self.promptTokens.count + 1 })

        var nextToken = Int32(expected[1])
        var resumed: [Int] = []
        for _ in 0 ..< 4 {
            let logits = target(MLXArray([nextToken])[.newAxis], cache: specCache)
            let sampled = argMax(logits[0, -1, 0...], axis: -1)
            eval(sampled)
            let id = Int(sampled.item(Int32.self))
            resumed.append(id)
            nextToken = Int32(id)
        }
        #expect(resumed == Array(expected[2 ..< 6]))
        _ = drafter
    }

    @Test("PromptCacheDiskStore excludes AliceAIKDACache, Qwen4GDNCache and Qwen4QSACache from disk persistence")
    func promptCacheDiskStoreExcludesCustomRecurrentCaches() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("alice-disk-skip-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        var store = PromptCacheDiskStore(directory: dir, byteQuota: 1 << 24, retentionDays: 7)
        let customCaches: [PromptCache] = [
            PromptCache([AliceAIKDACache(), KVCacheSimple()]),
            PromptCache([Qwen4GDNCache(), KVCacheSimple()]),
            PromptCache([Qwen4QSACache()]),
        ]
        for (idx, cache) in customCaches.enumerated() {
            let stored = store.store(
                fingerprint: "fp-\(idx)", model: "test", namespace: "ns", tokens: [1, 2, 3], cache: cache)
            #expect(stored == nil)
        }
        #expect(store.storedFiles().isEmpty)
    }

    @Test("AliceAIMTPDraftModel.sanitize strips inv_freq, embed/lm_head and unused bias, and canonicalizes global_scale")
    func mtpSanitizeStripsStrayKeysAndPreservesGlobalScale() throws {
        var config = try JSONDecoder.json5().decode(AliceAIConfiguration.self, from: Data(TinyModel.Family.aliceAI.config.utf8))
        config.routerBiasCorrection = false
        let drafter = AliceAIMTPDraftModel(config)
        var raw = Dictionary(uniqueKeysWithValues: drafter.parameters().flattened())
        raw["mtp.layers.0.self_attn.rotary_emb.inv_freq"] = MLXArray.ones([4], dtype: .float32)
        raw["mtp.embed_tokens.weight"] = MLXArray.zeros([config.vocabSize, config.hiddenSize], dtype: .bfloat16)
        raw["mtp.lm_head.weight"] = MLXArray.zeros([config.vocabSize, config.hiddenSize], dtype: .bfloat16)
        raw["mtp.layers.0.mlp.gate.e_score_correction_bias"] = MLXArray.zeros([config.numExperts], dtype: .float32)
        raw["mtp.layers.0.mlp.switch_mlp.gate_proj.global_scale"] = MLXArray([Float](repeating: 1.5, count: config.numExperts))
        raw["mtp.layers.0.mlp.switch_mlp.up_proj.global_scale"] = MLXArray([Float](repeating: 2.0, count: config.numExperts))
        raw["mtp.layers.0.mlp.switch_mlp.down_proj.global_scale"] = MLXArray([Float](repeating: 1.25, count: config.numExperts))

        let sanitized = drafter.sanitize(weights: raw)
        #expect(sanitized["mtp.layers.0.self_attn.rotary_emb.inv_freq"] == nil)
        #expect(sanitized["mtp.embed_tokens.weight"] == nil)
        #expect(sanitized["mtp.lm_head.weight"] == nil)
        #expect(sanitized["mtp.layers.0.mlp.gate.e_score_correction_bias"] == nil)
        #expect(sanitized["mtp.layers.0.mlp.experts.gate_up_proj.global_scale"]?.shape == [config.numExperts])
        #expect(sanitized["mtp.layers.0.mlp.experts.down_proj.global_scale"]?.shape == [config.numExperts])
    }
}
