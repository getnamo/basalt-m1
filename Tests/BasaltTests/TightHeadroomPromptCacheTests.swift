import Foundation
import MLX
import MLXLMCommon
import Synchronization
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Tight-headroom serve prompt-cache budget, recurrent snapshot retention caps, and proactive clamping before short requests (#1086)", .serialized)
struct TightHeadroomPromptCacheTests {
    let mib = ByteCount(1 << 20)
    let gib = ByteCount(1 << 30)

    @Test("Automatic serve budget subtracts gpuCacheLimit and decode scratch under wired working set or tight headroom while preserving automatic(workingSet:weights:)")
    func serveAutomaticBudgetClampsTightHeadroom() {
        let workingSet = mib * 18_186
        let weights = mib * 16_727
        let gpuCacheLimit = mib * 512

        #expect(PromptCacheBudget.automatic(workingSet: workingSet, weights: weights) == (workingSet - weights) / 2)

        let expectedServe = (workingSet - weights - gpuCacheLimit - HeadroomPolicy.decodeScratchReserve) / 2
        #expect(expectedServe == mib * 435 / 2)
        #expect(PromptCacheBudget.automatic(
            workingSet: workingSet, weights: weights, gpuCacheLimit: gpuCacheLimit, wiresWorkingSet: true) == expectedServe)
        #expect(PromptCacheBudget.automatic(
            workingSet: workingSet, weights: weights, gpuCacheLimit: gpuCacheLimit, wiresWorkingSet: false) == expectedServe)

        #expect(PromptCacheBudget.automatic(
            workingSet: workingSet, weights: mib * 17_200, gpuCacheLimit: gpuCacheLimit, wiresWorkingSet: true) == 0)

        let roomyWorkingSet = gib * 24
        let roomyWeights = gib * 5
        #expect(PromptCacheBudget.automatic(
            workingSet: roomyWorkingSet, weights: roomyWeights, gpuCacheLimit: gpuCacheLimit, wiresWorkingSet: false)
            == PromptCacheBudget.automatic(workingSet: roomyWorkingSet, weights: roomyWeights))
        #expect(PromptCacheBudget.automatic(
            workingSet: roomyWorkingSet, weights: roomyWeights, gpuCacheLimit: gpuCacheLimit, wiresWorkingSet: true)
            == (roomyWorkingSet - roomyWeights - gpuCacheLimit - HeadroomPolicy.decodeScratchReserve) / 2)
    }

    @Test("PromptCacheTree enforces snapshotByteBudget across namespaces and multi-turn anchors and evicts excess snapshots on rebudget")
    func treeCapsRecurrentSnapshotRetention() throws {
        let model = try TinyModel.make(.qwen35)
        let first = TinyModel.tokens(Conversation.firstTurn)
        let other = TinyModel.tokens(Conversation.otherUser)
        let snap1 = try TinyHybrid.snapshotted(model, first)
        let snap2 = try TinyHybrid.snapshotted(model, other)
        let recurrent = try #require(RecurrentSnapshot(of: snap1)).bytes
        let third = TinyModel.tokens("[System]: You are a coding agent. Tools: git.\n\n[User]: status")
        let snap3 = try TinyHybrid.snapshotted(model, third)

        var tree = PromptCacheTree(byteBudget: gib, anchorLimit: 8, snapshotByteBudget: recurrent * 2)
        tree.checkedStore("a", tokens: Array(first.dropLast()), cache: snap1)
        tree.checkedStore("b", tokens: Array(other.dropLast()), cache: snap2)
        #expect(tree.snapshotByteCount == recurrent * 2)

        tree.checkedStore("c", tokens: Array(third.dropLast()), cache: snap3)
        #expect(tree.snapshotByteCount <= recurrent * 2)
        #expect(tree.leaves().count == 2)
        #expect(tree.storedPrefix(of: first, in: "a") == 0)
        #expect(tree.storedPrefix(of: other, in: "b") == other.count - 1)
        #expect(tree.storedPrefix(of: third, in: "c") == third.count - 1)
        #expect(tree.checkInvariants(leases: 0) == [])

        tree.rebudget(gib, anchorLimit: 1, snapshotByteBudget: recurrent)
        #expect(tree.snapshotByteCount <= recurrent)
        #expect(tree.leaves().count == 1)
        #expect(tree.storedPrefix(of: third, in: "c") == third.count - 1)
        #expect(tree.checkInvariants(leases: 0) == [])

        #expect(PromptCacheBudget.snapshotByteBudget(promptCacheBudget: mib * 217, singleSnapshotBytes: mib * 48, constrained: true) == mib * 217 / 2)
        #expect(PromptCacheBudget.snapshotByteBudget(promptCacheBudget: mib * 80, singleSnapshotBytes: mib * 48, constrained: true) == mib * 48)
        #expect(PromptCacheBudget.snapshotByteBudget(promptCacheBudget: mib * 217, singleSnapshotBytes: mib * 48, constrained: false) == nil)
        #expect(PromptCacheBudget.anchorLimit(configured: 8, directive: .relaxed, headroom: mib * 1_400) == 1)
        #expect(PromptCacheBudget.anchorLimit(configured: 8, directive: .critical, headroom: mib * 2_000) == 0)
        #expect(PromptCacheBudget.anchorLimit(configured: 0, directive: .tight, headroom: mib * 1_400) == 0)
    }

    @Test("HeadroomPolicy downshifts directive below 1.5 GiB and 512 MiB, clamps explicit prompt-cache budgets to safe headroom, and applies restore hysteresis")
    func headroomPolicyTransitionsAndClamping() {
        func policy(
            activeMiB: Int64,
            promptCacheMiB: Int64 = 0,
            fullMiB: Int64 = 4_096,
            coordinator: MemoryDirective = .relaxed,
            current: MemoryDirective = .relaxed
        ) -> HeadroomPolicy {
            HeadroomPolicy(
                workingSet: mib * 18_186,
                activeMemory: mib * activeMiB,
                promptCacheBytes: mib * promptCacheMiB,
                fullPromptCacheBudget: mib * fullMiB,
                configuredGPUCacheLimit: Int((mib * 512).rawValue),
                configuredHybridAnchors: 8,
                wiresWorkingSet: true,
                coordinatorDirective: coordinator,
                currentDirective: current,
                observedSnapshotBytes: mib * 48)
        }

        let roomy = policy(activeMiB: 15_000)
        #expect(roomy.effectiveDirective == .relaxed)
        #expect(roomy.cacheLimitBytes == Int((mib * 512).rawValue))
        #expect(roomy.effectiveHybridAnchors == 8)

        let tight = policy(activeMiB: 16_936)
        #expect(tight.effectiveDirective == .tight)
        #expect(tight.cacheLimitBytes == Int((mib * 128).rawValue))
        #expect(tight.effectiveHybridAnchors == 1)
        let expectedSafeRoom = mib * (18_186 - 16_936 - 128 - 512)
        #expect(tight.promptCacheByteBudget == expectedSafeRoom)

        let hysteresisTight = policy(activeMiB: 16_550, current: .tight)
        #expect(hysteresisTight.headroom == mib * 1_636)
        #expect(hysteresisTight.effectiveDirective == .tight)

        let recovered = policy(activeMiB: 16_300, current: .tight)
        #expect(recovered.headroom == mib * 1_886)
        #expect(recovered.effectiveDirective == .relaxed)

        let critical = policy(activeMiB: 17_800, current: .tight)
        #expect(critical.effectiveDirective == .critical)
        #expect(critical.cacheLimitBytes == Int((mib * 64).rawValue))
        #expect(critical.promptCacheByteBudget == 0)
        #expect(critical.effectiveHybridAnchors == 0)
    }

    @Test("MLXInferenceEngine proactively clamps promptCacheBudget, Memory.cacheLimit, and MemoryDirective before short requests when headroom drops below 1.5 GiB")
    func engineProactivelyClampsBeforeShortRequests() async throws {
        let workingSet = mib * 18_186
        let simulatedActive = Mutex(mib * 14_000)
        let engine = MLXInferenceEngine(EngineConfiguration(
            gpuCacheLimit: Int((mib * 512).rawValue),
            promptCacheBytes: Int((mib * 1_024).rawValue),
            hybridAnchors: 8,
            wiresWorkingSet: true))
        await engine.setHeadroomProbe { (workingSet, simulatedActive.withLock { $0 }) }
        await engine.attach(try TinyModel.container(.qwen35))
        let initialDirective = await engine.appliedMemoryDirective
        #expect(initialDirective == .relaxed)

        let original = AgentTrace.messages(thinking: true)
        try #require(TinyModel.tokens(Conversation.firstTurn).count < MemoryDirective.longContextTokens)
        let warm = try await engine.generate(request: AgentTrace.request(original, key: "ns"))
        #expect(warm.cachedPromptTokens == 0)
        let anchorsBefore = await engine.readPromptCaches { $0.anchorUsage.count }
        #expect(anchorsBefore == 3)

        simulatedActive.withLock { $0 = mib * 16_936 }
        let shortPrompt = GenerationRequest(prompt: Conversation.firstTurn, maxTokens: 8, temperature: 0).withCacheKey("short")
        let coldReference = try await TinyModel.engine(.qwen35, promptCacheBytes: 0)
        let expected = try await coldReference.generate(request: GenerationRequest(prompt: Conversation.firstTurn, maxTokens: 8, temperature: 0))

        let tightReply = try await engine.generate(request: shortPrompt)
        #expect(tightReply.generatedText == expected.generatedText)
        let tightDirective = await engine.appliedMemoryDirective
        #expect(tightDirective == .tight)
        let tightLimits = await engine.apply(.relaxed)
        #expect(tightLimits?.cacheLimitBytes == Int((mib * 128).rawValue))
        #expect(tightLimits?.promptCacheBudgetBytes == Int((mib * 256).rawValue))
        #expect(await engine.readPromptCaches { $0.anchorLimit } == 1)
        #expect(await engine.readPromptCaches { $0.snapshotByteBudget } == mib * 128)
        let postRelaxDirective = await engine.appliedMemoryDirective
        #expect(postRelaxDirective == .tight)

        simulatedActive.withLock { $0 = mib * 17_800 }
        let criticalReply = try await engine.generate(request: shortPrompt)
        #expect(criticalReply.generatedText == expected.generatedText)
        let criticalDirective = await engine.appliedMemoryDirective
        #expect(criticalDirective == .critical)
        #expect(await engine.readPromptCaches { ($0.byteBudget, $0.byteCount) } == (0, 0))
    }
}
