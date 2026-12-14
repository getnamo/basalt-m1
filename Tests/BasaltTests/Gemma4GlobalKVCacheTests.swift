import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

enum Gemma4KVVariant: String, CaseIterable, Sendable {
    case quest
    case kvarn
    case kvarnQJL
    case sagemx
    case moba
    case nsa
    case zonedK8V4

    func makeCaches(from base: [any KVCache]) -> [any KVCache] {
        switch self {
        case .quest: QuestKVCache.replacingFullAttention(base, topK: 16)
        case .kvarn: KVarNKVCache.replacingFullAttention(base, useQJL: false)
        case .kvarnQJL: KVarNKVCache.replacingFullAttention(base, useQJL: true)
        case .sagemx: SageMXKVCache.replacingFullAttention(base, mode: .sagemx)
        case .moba: SageMXKVCache.replacingFullAttention(base, mode: .moba(topBlocks: 16))
        case .nsa: SageMXKVCache.replacingFullAttention(base, mode: .nsa(topBlocks: 16, window: 64))
        case .zonedK8V4: ZonedKVCache.replacingFullAttention(base, zones: .standard, precision: .k8v4)
        }
    }

    func makeEngine(promptCacheBytes: Int) -> MLXInferenceEngine {
        let config = switch self {
        case .quest: EngineConfiguration(promptCacheBytes: promptCacheBytes, questTopK: 16)
        case .kvarn: EngineConfiguration(promptCacheBytes: promptCacheBytes, kvPrecision: .kvarn)
        case .kvarnQJL: EngineConfiguration(promptCacheBytes: promptCacheBytes, kvPrecision: .kvarnQJL)
        case .sagemx: EngineConfiguration(promptCacheBytes: promptCacheBytes, attentionBackend: .sagemx)
        case .moba: EngineConfiguration(promptCacheBytes: promptCacheBytes, attentionBackend: .moba, mobaTopK: 16)
        case .nsa: EngineConfiguration(promptCacheBytes: promptCacheBytes, attentionBackend: .nsa, mobaTopK: 16, nsaWindow: 64)
        case .zonedK8V4: EngineConfiguration(promptCacheBytes: promptCacheBytes, kvPrecision: .k8v4, kvZones: .standard)
        }
        return MLXInferenceEngine(config)
    }

    func probe(_ engine: MLXInferenceEngine) async {
        if self == .zonedK8V4 {
            await engine.probeKVZones()
        } else {
            await engine.probeQuest()
        }
    }

    func isActive(_ engine: MLXInferenceEngine) async -> Bool {
        self == .zonedK8V4 ? await engine.supportsKVZones : await engine.questApplies
    }

    func slidingLayersAreStock(_ caches: [any KVCache]) -> Bool {
        caches.enumerated().allSatisfy { index, cache in
            index.isMultiple(of: 2) ? (cache is RotatingKVCache) : !(cache is KVCacheSimple)
        }
    }
}

private func relativeMaxError(_ actual: MLXArray, _ reference: MLXArray) -> Float {
    let diff = abs(actual.asType(.float32) - reference.asType(.float32)).max()
    let denom = maximum(abs(reference.asType(.float32)).max(), Float(1e-12))
    let rel = diff / denom
    eval(rel)
    return rel.item(Float.self)
}

@Suite("Gemma 4 global-layer KV caches: Quest, KVarN, SageMX/MoBA/NSA and Zoned opt in when num_kv_shared_layers == 0 and refuse KV-shared packs (#1011)", .serialized)
struct Gemma4GlobalKVCacheTests {
    @Test("All four caches accept non-KV-shared Gemma 4 (d=64 and d=512) and refuse KV-shared Gemma 4",
          arguments: [
              (TinyModel.Family.gemma4KEqV, true),
              (.gemma4KEqV512, true),
              (.gemma4, false),
              (.gemma4Moe, false),
              (.gemma4Unified, false),
          ])
    func probesKeyOnSharedLayerCount(family: TinyModel.Family, expected: Bool) throws {
        let model = try TinyModel.make(family)
        #expect(try QuestKVCache.modelAttendsThroughCache(model) == expected)
        #expect(try KVarNKVCache.modelAttendsThroughCache(model, useQJL: false) == expected)
        #expect(try KVarNKVCache.modelAttendsThroughCache(model, useQJL: true) == expected)
        #expect(try SageMXKVCache.modelAttendsThroughCache(model, mode: .moba(topBlocks: 8)) == expected)
        #expect(try SageMXKVCache.modelAttendsThroughCache(model, mode: .nsa(topBlocks: 8, window: 64)) == expected)
        #expect(try SageMXKVCache.modelAttendsThroughCache(model, mode: .sagemx) == (expected && family != .gemma4KEqV512))
        #expect(try ZonedKVCache.modelAttendsThroughCache(model) == expected)
        let zonedProbe = try ZonedKVCache.probe(model, precision: .k8v4h)
        #expect(zonedProbe.attendsThroughCache == expected)
        #expect(zonedProbe.rotatesValues == expected)
        if [.gemma4, .gemma4Moe, .gemma4Unified].contains(family) {
            #expect(zonedProbe.readsThroughUpdate)
        }
    }

    @Test("At each cache's exact setting on .gemma4KEqV and .gemma4KEqV512, greedy ids match stock and logits stay within relative tolerance while sliding layers stay stock",
          arguments: [TinyModel.Family.gemma4KEqV, .gemma4KEqV512], Gemma4KVVariant.allCases)
    func exactSettingMatchesStock(family: TinyModel.Family, variant: Gemma4KVVariant) throws {
        let model = try TinyModel.make(family)
        let prompt = MLXArray((0 ..< 24).map { Int32(1 + $0 % 200) }).reshaped(1, -1)
        let stockCaches = try model.newCache(parameters: nil)
        let testedCaches = variant.makeCaches(from: try model.newCache(parameters: nil))
        #expect(variant.slidingLayersAreStock(testedCaches))

        var stockLogits = model(prompt, cache: stockCaches)[0, -1]
        var testedLogits = model(prompt, cache: testedCaches)[0, -1]
        eval(stockLogits, testedLogits)
        #expect(argMax(testedLogits).item(Int32.self) == argMax(stockLogits).item(Int32.self))
        #expect(relativeMaxError(testedLogits, stockLogits) <= 1e-3)

        for _ in 0 ..< 4 {
            let next = argMax(stockLogits).reshaped(1, 1)
            stockLogits = model(next, cache: stockCaches)[0, -1]
            testedLogits = model(next, cache: testedCaches)[0, -1]
            eval(stockLogits, testedLogits)
            #expect(argMax(testedLogits).item(Int32.self) == argMax(stockLogits).item(Int32.self))
            #expect(relativeMaxError(testedLogits, stockLogits) <= 1e-3)
        }
    }

    @Test("Two-chunk prefill with full-width .array mask matches stock on .gemma4KEqV across all four caches",
          arguments: Gemma4KVVariant.allCases)
    func twoChunkPrefillArrayMaskMatchesStock(variant: Gemma4KVVariant) throws {
        let model = try TinyModel.make(.gemma4KEqV)
        let chunkA = MLXArray((0 ..< 16).map { Int32(1 + $0 % 200) }).reshaped(1, -1)
        let chunkB = MLXArray((16 ..< 32).map { Int32(1 + $0 % 200) }).reshaped(1, -1)
        let stock = try model.newCache(parameters: nil)
        let tested = variant.makeCaches(from: try model.newCache(parameters: nil))
        _ = model(chunkA, cache: stock)
        _ = model(chunkA, cache: tested)
        let sLogits = model(chunkB, cache: stock)[0, -1]
        let tLogits = model(chunkB, cache: tested)[0, -1]
        eval(sLogits, tLogits)
        #expect(argMax(tLogits).item(Int32.self) == argMax(sLogits).item(Int32.self))
        #expect(relativeMaxError(tLogits, sLogits) <= 1e-3)
    }

    @Test("KV-shared .gemma4 keeps fp16 eviction parity and does not corrupt shared tail layers on chunked prefill")
    func kvSharedGemma4EvictAndReadThroughUpdateParity() throws {
        let model = try TinyModel.make(.gemma4)
        let chunkA = MLXArray((0 ..< 12).map { Int32(1 + $0 % 200) }).reshaped(1, -1)
        let chunkB = MLXArray((12 ..< 24).map { Int32(1 + $0 % 200) }).reshaped(1, -1)
        let stock = try model.newCache(parameters: nil)
        let evict = EvictingKVCache.replacingFullAttention(
            try model.newCache(parameters: nil),
            zones: KVZones.standard.evicting(0.5).keepingMiddleFullPrecision())
        let readThroughZoned = ZonedKVCache.replacingFullAttention(
            try model.newCache(parameters: nil), zones: .standard, precision: .k8v4, attendsThroughCache: false)
        _ = model(chunkA, cache: stock)
        _ = model(chunkA, cache: evict)
        _ = model(chunkA, cache: readThroughZoned)
        let sLogits = model(chunkB, cache: stock)[0, -1]
        let eLogits = model(chunkB, cache: evict)[0, -1]
        let zLogits = model(chunkB, cache: readThroughZoned)[0, -1]
        eval(sLogits, eLogits, zLogits)
        #expect(argMax(eLogits).item(Int32.self) == argMax(sLogits).item(Int32.self))
        #expect(relativeMaxError(eLogits, sLogits) <= 1e-3)
        #expect(argMax(zLogits).item(Int32.self) == argMax(sLogits).item(Int32.self))
        #expect(relativeMaxError(zLogits, sLogits) <= 1e-3)
        #expect(try ZonedKVCache.prefillsWithinWindow(
            model, zones: KVZones.standard.evicting(0.5), precision: .k8v4, prefill: GenerateParameters().prefill))
    }

    @Test("Prefix-reuse second turn on .gemma4KEqV matches plain greedy output for every cache",
          arguments: Gemma4KVVariant.allCases)
    func prefixReuseSecondTurnMatchesPlain(variant: Gemma4KVVariant) async throws {
        let bytes = 1 << 26
        let container = try TinyModel.container(.gemma4KEqV)
        let isKVarN = variant == .kvarn || variant == .kvarnQJL
        let turns = isKVarN
            ? [greedy("Hi", key: "gemma4-kv", maxTokens: 6), greedy("Hi there", key: "gemma4-kv", maxTokens: 6)]
            : [greedy(Conversation.firstTurn, key: "gemma4-kv", maxTokens: 12),
               greedy(Conversation.afterToolCall, key: "gemma4-kv", maxTokens: 12)]
        let plain = MLXInferenceEngine(EngineConfiguration(promptCacheBytes: bytes))
        await plain.attach(container)
        var expected: [GenerationResponse] = []
        for req in turns { expected.append(try await plain.generate(request: req)) }

        let engine = variant.makeEngine(promptCacheBytes: bytes)
        await engine.attach(container)
        await variant.probe(engine)
        #expect(await variant.isActive(engine))

        var actual: [GenerationResponse] = []
        for req in turns { actual.append(try await engine.generate(request: req)) }
        #expect(actual.map(\.generatedText) == expected.map(\.generatedText))
        if [.quest, .sagemx, .moba, .nsa].contains(variant) {
            #expect(actual[1].cachedPromptTokens > 0)
        }
        if isKVarN {
            let longReply = try await engine.generate(request: greedy(Conversation.afterToolCall, key: "gemma4-kv", maxTokens: 12))
            #expect(!longReply.generatedText.isEmpty)
        }
    }

    @Test("HeadSplitKVCache applies and matches stock on non-KV-shared Gemma 4 with 2 global KV heads (26B-A4B geometry)")
    func headSplitAppliesWithMultipleGlobalKVHeads() throws {
        let config = TinyModel.Family.gemma4KEqV.config.replacingOccurrences(
            of: "\"num_global_key_value_heads\": 1", with: "\"num_global_key_value_heads\": 2")
        let twoHead = Gemma4TextModel(try JSONDecoder().decode(Gemma4TextConfiguration.self, from: Data(config.utf8)))
        let prompt = MLXArray((0 ..< 24).map { Int32(1 + $0 % 200) }).reshaped(1, -1)
        let stock = try twoHead.newCache(parameters: nil)
        let mask = KVHeadMask(retrieval: [[0], [0], [0], [0]])
        let split = mask.replacingFullAttention(try twoHead.newCache(parameters: nil))
        let splitZoned = mask.replacingFullAttention(
            try twoHead.newCache(parameters: nil), zoning: HeadSplitKVCache.Zoning(zones: .standard, precision: .k8v4))
        let sLogits = twoHead(prompt, cache: stock)[0, -1]
        let hLogits = twoHead(prompt, cache: split)[0, -1]
        let hzLogits = twoHead(prompt, cache: splitZoned)[0, -1]
        eval(sLogits, hLogits, hzLogits)
        #expect(argMax(hLogits).item(Int32.self) == argMax(sLogits).item(Int32.self))
        #expect(relativeMaxError(hLogits, sLogits) <= 1e-3)
        #expect(argMax(hzLogits).item(Int32.self) == argMax(sLogits).item(Int32.self))
        #expect(relativeMaxError(hzLogits, sLogits) <= 1e-3)
    }

    @Test("ZonedKVCache prefix trim and second-turn continuation on .gemma4KEqV match stock before migration")
    func zonedPrefixTrimContinuationMatchesStock() throws {
        let model = try TinyModel.make(.gemma4KEqV)
        let shared = (0 ..< 16).map { Int32(1 + $0 % 200) }
        let suffixA = [Int32(21), 22, 23, 24]
        let suffixB = [Int32(31), 32, 33, 34]
        let stock = try model.newCache(parameters: nil)
        let zoned = ZonedKVCache.replacingFullAttention(try model.newCache(parameters: nil), zones: .standard, precision: .k8v4)
        _ = model(MLXArray(shared + suffixA).reshaped(1, -1), cache: stock)
        _ = model(MLXArray(shared + suffixA).reshaped(1, -1), cache: zoned)
        for cache in stock { _ = cache.trim(suffixA.count) }
        for cache in zoned { _ = cache.trim(suffixA.count) }
        let sLogits = model(MLXArray(suffixB).reshaped(1, -1), cache: stock)[0, -1]
        let zLogits = model(MLXArray(suffixB).reshaped(1, -1), cache: zoned)[0, -1]
        eval(sLogits, zLogits)
        #expect(argMax(zLogits).item(Int32.self) == argMax(sLogits).item(Int32.self))
        #expect(relativeMaxError(zLogits, sLogits) <= 1e-3)
    }
}

@Suite("Gemma 4 global_head_dim=512 kernel admission parity and cache engagement (#1011, #228)", .serialized)
struct Gemma4HeadDim512KernelParityTests {
    @Test("KVarNFlashDecodeMetal GPU matches CPU reference at d=512 with and without QJL")
    func kvarnFlashDecodeParityAtHeadDim512() {
        withRandomState(MLXRandom.RandomState(seed: 10111)) {
            let (heads, tokens, d) = (4, 64, 512)
            let q = MLXRandom.normal([heads, d]).asType(.float32)
            let k = MLXRandom.normal([tokens, d]).asType(.float32)
            let v = MLXRandom.normal([tokens, d]).asType(.float32)
            let jl = KVarNTileCodec.makeJLMatrix(dim: d)
            let scale = 1.0 / sqrt(Float(d))
            for useQJL in [false, true] {
                let kTile = KVarNTileCodec.encodeTile(k, useQJL: useQJL, jlMatrix: useQJL ? jl : nil)
                let vTile = KVarNTileCodec.encodeTile(v, useQJL: false)
                let inputs = KVarNFlashDecodeMetal.Inputs(
                    queries: q, keyTile: kTile, valueTile: vTile, jlMatrix: useQJL ? jl : nil, scale: scale)
                let (gpuOut, gpuLSE) = KVarNFlashDecodeMetal.flashDecodeWithLSE(inputs)
                let (cpuOut, cpuLSE) = KVarNFlashDecodeMetal.cpuFlashDecodeWithLSE(inputs)
                #expect(relativeMaxError(gpuOut, MLXArray(cpuOut, [heads, d])) <= 2e-2)
                #expect(relativeMaxError(gpuLSE, MLXArray(cpuLSE, [heads])) <= 2e-2)
            }
        }
    }

    @Test("SageMXAttentionMetal and BlockSparseRoutingMetal GPU match CPU/MLX references at d=512")
    func sageMXAndBlockSparseParityAtHeadDim512() {
        withRandomState(MLXRandom.RandomState(seed: 10112)) {
            let (heads, lQ, lK, d) = (2, 4, 128, 512)
            let q = MLXRandom.normal([heads, lQ, d]).asType(.float32)
            let k = MLXRandom.normal([heads, lK, d]).asType(.float32)
            let v = MLXRandom.normal([heads, lK, d]).asType(.float32)
            let scale = 1.0 / sqrt(Float(d))
            let opts = SageMXAttentionMetal.Options(scale: scale, causal: true)
            let sageGPU = SageMXAttentionMetal.attention(q: q, k: k, v: v, options: opts)
            let sageCPU = SageMXAttentionMetal.cpuAttention(
                q: q.asArray(Float.self), k: k.asArray(Float.self), v: v.asArray(Float.self),
                shape: SageMXAttentionMetal.Shape(heads: heads, lQ: lQ, lK: lK, d: d), options: opts)
            #expect(relativeMaxError(sageGPU, MLXArray(sageCPU, [heads, lQ, d])) <= 2e-2)

            let q4 = q.reshaped(1, heads, lQ, d)
            let k4 = k[0 ..< 1].reshaped(1, 1, lK, d)
            let v4 = v[0 ..< 1].reshaped(1, 1, lK, d)
            let sel = broadcast(MLXArray([Int32(0), Int32(1)]).reshaped(1, 1, 2), to: [heads, lQ, 2])
            let sparseOpts = BlockSparseRoutingMetal.SparseOptions(blockSize: 64, scale: scale, causal: true)
            let mobaGPU = BlockSparseRoutingMetal.sparseSelectedAttention(q: q4, k: k4, v: v4, selectedBlocks: sel, options: sparseOpts)
            let mobaCPU = Device.withDefaultDevice(.cpu) {
                BlockSparseRoutingMetal.sparseSelectedAttention(q: q4, k: k4, v: v4, selectedBlocks: sel, options: sparseOpts)
            }
            #expect(relativeMaxError(mobaGPU, mobaCPU) <= 1e-3)
        }
    }

    @Test("All four caches engage their compressed or sparse paths on .gemma4KEqV512 with finite logits")
    func cachesEngageAtHeadDim512() throws {
        let model = try TinyModel.make(.gemma4KEqV512)
        let step = MLXArray([Int32(7)]).reshaped(1, 1)
        let prompt70 = MLXArray((0 ..< 70).map { Int32(1 + $0 % 200) }).reshaped(1, -1)
        for useQJL in [false, true] {
            let caches = KVarNKVCache.replacingFullAttention(try model.newCache(parameters: nil), useQJL: useQJL)
            _ = model(prompt70, cache: caches)
            let logits = model(step, cache: caches)[0, -1]
            eval(logits)
            #expect(caches.compactMap { $0 as? KVarNKVCache }.allSatisfy { $0.compressedSteps >= 1 && !$0.materializedForCaller })
            #expect(!any(isNaN(logits)).item(Bool.self) && !any(isInf(logits)).item(Bool.self))
        }
        let prompt260 = MLXArray((0 ..< 260).map { Int32(1 + $0 % 200) }).reshaped(1, -1)
        for mode in [SageMXKVCache.Mode.moba(topBlocks: 1), .nsa(topBlocks: 1, window: 32)] {
            let caches = SageMXKVCache.replacingFullAttention(try model.newCache(parameters: nil), mode: mode)
            _ = model(prompt260, cache: caches)
            let logits = model(step, cache: caches)[0, -1]
            eval(logits)
            #expect(caches.compactMap { $0 as? SageMXKVCache }.allSatisfy { $0.kernelSteps >= 1 && !$0.materializedForCaller })
            #expect(!any(isNaN(logits)).item(Bool.self) && !any(isInf(logits)).item(Bool.self))
        }
        let sagemxCaches = SageMXKVCache.replacingFullAttention(try model.newCache(parameters: nil), mode: .sagemx)
        _ = model(prompt260, cache: sagemxCaches)
        let sagemxLogits = model(step, cache: sagemxCaches)[0, -1]
        eval(sagemxLogits)
        #expect(sagemxCaches.compactMap { $0 as? SageMXKVCache }.allSatisfy { $0.kernelSteps == 0 && !$0.materializedForCaller })
        #expect(!any(isNaN(sagemxLogits)).item(Bool.self) && !any(isInf(sagemxLogits)).item(Bool.self))
        let prompt520 = MLXArray((0 ..< 520).map { Int32(1 + $0 % 200) }).reshaped(1, -1)
        let questCaches = QuestKVCache.replacingFullAttention(try model.newCache(parameters: nil), topK: 1)
        _ = model(prompt520, cache: questCaches)
        let questLogits = model(step, cache: questCaches)[0, -1]
        eval(questLogits)
        #expect(questCaches.compactMap { $0 as? QuestKVCache }.allSatisfy { $0.sparseSteps >= 1 && !$0.materializedForCaller })
        #expect(!any(isNaN(questLogits)).item(Bool.self) && !any(isInf(questLogits)).item(Bool.self))

        let smallZones = KVZones(sinkTokens: 4, windowTokens: 16, migrationStep: 8)
        let zonedCaches = ZonedKVCache.replacingFullAttention(try model.newCache(parameters: nil), zones: smallZones, precision: .k8v4h)
        _ = model(prompt70, cache: zonedCaches)
        let zonedLogits = model(step, cache: zonedCaches)[0, -1]
        eval(zonedLogits)
        #expect(zonedCaches.compactMap { $0 as? ZonedKVCache }.allSatisfy { $0.quantizedCount > 0 && $0.rotatesValues && !$0.materializedForCaller })
        #expect(!any(isNaN(zonedLogits)).item(Bool.self) && !any(isInf(zonedLogits)).item(Bool.self))
    }

    @Test("Engine load probes refuse --kv-evict on Gemma 4 (global and KV-shared) and refuse dense --attention-backend sagemx at d=512 while keeping moba/nsa active (#1013)")
    func engineLoadProbesGuardEvictionAndWideSageMX() async throws {
        let globalContainer = try TinyModel.container(.gemma4KEqV512)
        let sharedContainer = try TinyModel.container(.gemma4)
        for (container, expectsZones) in [(globalContainer, true), (sharedContainer, false)] {
            let engine = MLXInferenceEngine(EngineConfiguration(kvPrecision: .k8v4, kvZones: KVZones.standard.evicting(0.5)))
            await engine.attach(container)
            await engine.probeKVZones()
            #expect(await engine.supportsKVZones == expectsZones)
            #expect(await !engine.supportsKVEviction)
            #expect(await !engine.evictsKVInFullPrecision)
        }
        let sagemxEngine = MLXInferenceEngine(EngineConfiguration(attentionBackend: .sagemx))
        await sagemxEngine.attach(globalContainer)
        await sagemxEngine.probeQuest()
        #expect(await !sagemxEngine.questApplies)
        for backend in [AttentionBackend.moba, .nsa] {
            let sparseEngine = MLXInferenceEngine(EngineConfiguration(attentionBackend: backend, mobaTopK: 8))
            await sparseEngine.attach(globalContainer)
            await sparseEngine.probeQuest()
            #expect(await sparseEngine.questApplies)
        }
    }
}
