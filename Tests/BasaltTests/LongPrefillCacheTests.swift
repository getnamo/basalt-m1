import Foundation
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Before a long prefill the engine drops the unpinned prompt cache, keeps the leased prefix and restores the budget (#741 P1)")
struct LongPrefillCacheTests {
    let fixture = PromptCacheTreeTests()

    @Test("makeRoom evicts every unpinned entry, keeps the leased prefix, reports the bytes it dropped and leaves the budget as it was")
    func makeRoomKeepsTheLease() throws {
        var tree = PromptCacheTree(byteBudget: ByteCount(1 << 30))
        let chat = Array(0 ..< 10), tools = fixture.branch(7, 20)
        tree.checkedStore("chat", tokens: chat, cache: fixture.cache(chat))
        tree.checkedStore("tools", tokens: tools, cache: fixture.cache(tools))
        let held = try tree.required("chat", for: chat + [0])
        let dropped = tree.makeRoom(tree.byteBudget)
        #expect(dropped == ByteCount(20 * PromptCacheTreeTests.bytesPerToken))
        #expect(tree.storedPrefix(of: tools, in: "tools") == 0)
        #expect(tree.storedPrefix(of: chat, in: "chat") == 10)
        #expect(tree.byteBudget == ByteCount(1 << 30))
        #expect(tree.checkInvariants(leases: 1).isEmpty)
        _ = consume held
        tree.checkedStore("tools", tokens: tools, cache: fixture.cache(tools))
        #expect(tree.storedPrefix(of: tools, in: "tools") == 20)
    }

    @Test("Only a prefill of 8,192 new tokens or more clears the cache first")
    func threshold() {
        #expect(!MLXInferenceEngine.clearsBeforePrefill(newTokens: MemoryDirective.longContextTokens - 1))
        #expect(MLXInferenceEngine.clearsBeforePrefill(newTokens: MemoryDirective.longContextTokens))
    }

    @Test("A diverging prompt above the long-prefill threshold records its fork before clearing the cache so the next hybrid request reuses the prefix (#999)")
    func longDivergingPromptStillMaterializesForkSnapshot() async throws {
        let prefix = String(repeating: "The grass is green. The sky is blue. ", count: 230)
        try #require(TinyModel.tokens(prefix).count > MemoryDirective.longContextTokens)
        let engine = try await TinyModel.engine(.gemma4KEqV, promptCacheBytes: 1 << 30)
        _ = try await engine.generate(request: GenerationRequest(prompt: prefix + "Question 0?", maxTokens: 1, temperature: 0).withCacheKey("ns"))
        let second = try await engine.generate(request: GenerationRequest(prompt: prefix + "Question 1?", maxTokens: 1, temperature: 0).withCacheKey("ns"))
        let third = try await engine.generate(request: GenerationRequest(prompt: prefix + "Question 2?", maxTokens: 4, temperature: 0).withCacheKey("ns"))
        let uncached = try await engine.generate(request: GenerationRequest(prompt: prefix + "Question 2?", maxTokens: 4, temperature: 0))
        #expect(second.cachedPromptTokens == 0)
        #expect(third.cachedPromptTokens >= MemoryDirective.longContextTokens)
        #expect(third.generatedText == uncached.generatedText)
        #expect(await engine.checkInvariants(idle: true) == [])
    }
}
