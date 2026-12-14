import Foundation
import Testing
import MLX
import MLXLMCommon
import MLXLLM
@testable import BasaltCore
@testable import BasaltInference

@Suite("LFM3: conv state, full attention and sliding-window attention in one hybrid cache (#971)", .serialized)
struct LiquidLFM3Tests {

    @Test("lfm3 checkpoints get the Liquid profile with a thinking switch, lfm2 keeps the one without", arguments: ["lfm3", "LFM3", "lfm-3"])
    func registryPicksSwitchingLiquid(modelType: String) throws {
        let profile = try #require(ModelProfileRegistry.profile(forModelType: modelType) as? LiquidProfile)
        #expect(profile.switchesThinking)
        #expect(profile.name == "lfm3")
        let lfm2 = try #require(ModelProfileRegistry.profile(forModelType: "lfm2") as? LiquidProfile)
        #expect(!lfm2.switchesThinking)
        #expect(lfm2.name == "lfm2")
    }

    @Test("Disabled reasoning sets enable_thinking false on the LFM3 template; the model default and an effort keep the template's own default")
    func templateContextSwitchesThinking() {
        let profile = LiquidProfile(switchesThinking: true)
        #expect(profile.templateContext(for: .disabled)["enable_thinking"] as? Bool == false)
        #expect(profile.templateContext(for: .modelDefault).isEmpty)
        #expect(profile.templateContext(for: .effort("high")).isEmpty)
    }

    @Test("LFM3 reasoning is the hybrid Qwen 3 protocol: <think> opened by enable_thinking, ended early by a <tool_call>; LFM2.5 keeps its own")
    func reasoningProtocolFollowsTheTemplate() throws {
        let reasoning = try #require(MLXInferenceEngine.reasoningProtocol(for: LiquidProfile(switchesThinking: true)))
        #expect(reasoning == QwenReasoningProtocol.qwen3)
        #expect(reasoning.implicitEndDelimiters == ["<tool_call>"])
        #expect(MLXInferenceEngine.reasoningProtocol(for: LiquidProfile()) == MLXInferenceEngine.liquidReasoning)
    }

    @Test("The tiny LFM3 cache holds conv state, plain KV and window-sized rotating KV, and the prompt cache treats it as hybrid")
    func cacheIsHybrid() throws {
        let cache = try TinyModel.make(.lfm3).newCache(parameters: nil)
        #expect(cache.map { $0 is MambaCache } == [true, false, true, false, true, false])
        #expect(type(of: cache[1]) == KVCacheSimple.self)
        #expect(type(of: cache[5]) == KVCacheSimple.self)
        #expect((cache[3] as? RotatingKVCache)?.maxSize == TinyModel.slidingWindow)
        #expect(PromptCache(cache).isHybrid)
        #expect(!PromptCache(cache).isSharable)
    }

    @Test("A snapshot taken past the window, in chunks or one token at a time, restored and continued gives the logits of a full prefill",
          arguments: [16, 1])
    func restoredSnapshotMatchesFullPrefill(stepSize: Int) throws {
        let model = try TinyModel.make(.lfm3)
        let first = TinyModel.tokens(Conversation.firstTurn)
        let second = TinyModel.tokens(Conversation.afterToolCall)
        let boundary = first.count - 1
        #expect(boundary > 4 * TinyModel.slidingWindow)
        #expect(second.count - boundary > TinyModel.slidingWindow)

        let head = try HybridPrefixSnapshot.prefillHead(
            MLXArray(first.map(Int32.init)), into: PromptCache(try model.newCache(parameters: nil)),
            plan: CachedPrompt(boundary: boundary), model: model, prefill: PrefillParameters(stepSize: stepSize))
        var tree = PromptCacheTree(byteBudget: ByteCount(1 << 30))
        tree.checkedStore("ns", tokens: Array(first.prefix(boundary)), cache: try #require(head.kept))

        let expected = model(TinyHybrid.row(second), cache: try model.newCache(parameters: nil))[0..., boundary..., 0...]
        let lease = try tree.required("ns", for: second)
        #expect(lease.reusedTokens == boundary)
        let tail = model(TinyHybrid.row(Array(second[boundary...])), cache: lease.cache.layers)
        _ = consume lease
        #expect(tail.shape == expected.shape)
        #expect(allClose(tail, expected, rtol: 1e-4, atol: 5e-3).item(Bool.self))
        #expect(tree.checkInvariants(leases: 0) == [])
    }

    @Test("On the engine, follow-up turns longer than the window reuse the cached prompt and answer like a full prefill")
    func engineReusesPastTheWindow() async throws {
        let engine = try await TinyModel.engine(.lfm3, promptCacheBytes: 1 << 30)
        let first = TinyModel.tokens(Conversation.firstTurn)
        let second = TinyModel.tokens(Conversation.afterToolCall)
        let turn1 = try await engine.generate(request: greedy(Conversation.firstTurn, key: "ns"))
        #expect(turn1.cachedPromptTokens == 0)

        let turn2 = try await engine.generate(request: greedy(Conversation.afterToolCall, key: "ns"))
        let full2 = try await engine.generate(request: greedy(Conversation.afterToolCall, key: nil))
        #expect(turn2.cachedPromptTokens == first.count - 1)
        #expect(turn2.generatedText == full2.generatedText)

        let turn3 = try await engine.generate(request: greedy(Conversation.afterToolCall, key: "ns"))
        #expect(turn3.cachedPromptTokens == second.count - 1)
        #expect(turn3.generatedText == full2.generatedText)
        #expect(await engine.checkInvariants(idle: true) == [])
    }
}
