import Foundation
import MLX
import MLXLMCommon
import MLXVLM
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("LFM3-VL: hybrid vision tower, spatial-merge projector and LFM3 hybrid cache in basalt (#971 P2)", .serialized)
struct LiquidLFM3VLTests {

    @Test("lfm3_vl checkpoints resolve to switching LiquidProfile, Qwen3 reasoning protocol, and recurrent ModelCapabilities", arguments: ["lfm3_vl", "LFM3_VL", "lfm3-vl"])
    func profileCapabilitiesAndReasoning(modelType: String) throws {
        let profile = try #require(ModelProfileRegistry.profile(forModelType: modelType) as? LiquidProfile)
        #expect(profile.switchesThinking)
        #expect(profile.name == "lfm3")
        #expect(profile.templateContext(for: .disabled)["enable_thinking"] as? Bool == false)

        let reasoning = try #require(MLXInferenceEngine.reasoningProtocol(for: profile))
        #expect(reasoning == QwenReasoningProtocol.qwen3)

        let capabilities = try #require(ModelCapabilities.of(modelType: modelType))
        #expect(capabilities.allows(.promptCacheReuse))
        #expect(capabilities.allows(.kvQuantization))
        #expect(capabilities.allows(.batchedDecode))
        #expect(!capabilities.allows(.cacheBlend))
        #expect(!capabilities.allows(.mtp))
    }

    @Test("Tiny LFM3VL builds a hybrid cache with conv state, full KV, and window-sized rotating KV")
    func cacheLayoutIsHybrid() throws {
        let model = try TinyModel.make(.lfm3VL)
        #expect(model is LFM3VL)
        let cache = try model.newCache(parameters: nil)
        #expect(cache.map { $0 is MambaCache } == [true, false, true, false, true, false])
        #expect(type(of: cache[1]) == KVCacheSimple.self)
        #expect(type(of: cache[5]) == KVCacheSimple.self)
        #expect((cache[3] as? RotatingKVCache)?.maxSize == TinyModel.slidingWindow)
        #expect(PromptCache(cache).isHybrid)
        #expect(!PromptCache(cache).isSharable)
    }

    @Test("Tiny LFM3VL multimodal prepare matches chunked prefill and next-token cached decode")
    func multimodalPrepareMatchesChunkedPrefill() throws {
        let model = try #require(try TinyModel.make(.lfm3VL) as? LFM3VL)
        let patchDim = 3 * 2 * 4 * 4
        let pixels = MLXRandom.normal([16, patchDim], key: MLXRandom.key(9712))
        let tokens: [Int32] = [1, 10, 238, 240, 240, 240, 240, 239, 12, 13, 14, 15, 16]
        let input = LMInput(
            text: .init(tokens: MLXArray(tokens)[.newAxis]),
            image: .init(pixels: pixels, frames: [THW(1, 4, 4)])
        )

        let fullCache = try model.newCache(parameters: nil)
        guard case .logits(let fullOut) = try model.prepare(
            input, cache: fullCache, state: nil, prefill: PrefillParameters(stepSize: 64)
        ) else {
            Issue.record("expected .logits from full prepare")
            return
        }

        let chunkCache = try model.newCache(parameters: nil)
        guard case .logits(let chunkOut) = try model.prepare(
            input, cache: chunkCache, state: nil, prefill: PrefillParameters(stepSize: 4)
        ) else {
            Issue.record("expected .logits from chunked prepare")
            return
        }

        #expect(allClose(chunkOut.logits[0, -1], fullOut.logits[0, -1], rtol: 1e-4, atol: 1e-4).item(Bool.self))

        let next = MLXArray([Int32(25)])[.newAxis]
        let stepFull = model(next, cache: fullCache)
        let stepChunk = model(next, cache: chunkCache)
        #expect(allClose(stepChunk, stepFull, rtol: 1e-4, atol: 1e-4).item(Bool.self))
    }

    @Test("On the engine, LFM3VL follow-up turns past the sliding window reuse the cached prompt and match a full prefill")
    func engineReusesPromptCachePastSlidingWindow() async throws {
        let engine = try await TinyModel.engine(.lfm3VL, promptCacheBytes: 1 << 30)
        let first = TinyModel.tokens(Conversation.firstTurn)
        let second = TinyModel.tokens(Conversation.afterToolCall)

        let turn1 = try await engine.generate(request: greedy(Conversation.firstTurn, key: "lfm3vl"))
        #expect(turn1.cachedPromptTokens == 0)

        let turn2 = try await engine.generate(request: greedy(Conversation.afterToolCall, key: "lfm3vl"))
        let full2 = try await engine.generate(request: greedy(Conversation.afterToolCall, key: nil))
        #expect(turn2.cachedPromptTokens == first.count - 1)
        #expect(turn2.generatedText == full2.generatedText)

        let turn3 = try await engine.generate(request: greedy(Conversation.afterToolCall, key: "lfm3vl"))
        #expect(turn3.cachedPromptTokens == second.count - 1)
        #expect(turn3.generatedText == full2.generatedText)
        #expect(await engine.checkInvariants(idle: true) == [])
    }
}
