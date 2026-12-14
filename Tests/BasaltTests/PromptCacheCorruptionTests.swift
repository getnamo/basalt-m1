import Foundation
import Testing
import MLX
import MLXLMCommon
@testable import BasaltCore
@testable import BasaltInference

enum PrefillCancelPoint: String, CaseIterable, Sendable {
    case first, middle, last

    func chunk(of count: Int) -> Int {
        switch self {
        case .first: 1
        case .middle: (count + 1) / 2
        case .last: count
        }
    }
}

enum PrefillCancelFixture {
    static let namespace = "needle"
    static let prompt = AgentTrace.text(5, 900)

    static var request: GenerationRequest {
        greedy(prompt, key: namespace, maxTokens: 8).with {
            $0.logprobs = true
            $0.topLogprobs = 4
        }
    }

    static func engine(_ family: TinyModel.Family) async throws -> MLXInferenceEngine {
        let engine = MLXInferenceEngine(EngineConfiguration(promptCacheBytes: 1 << 26))
        await engine.attach(try TinyModel.container(family))
        await engine.pace(with: PrefillPacer(directive: { .paced }, pause: { _ in }))
        return engine
    }

    static func storedTokens(_ engine: MLXInferenceEngine) async -> Int {
        await engine.readPromptCaches { $0.cachedTokenCount }
    }

    static func reference(_ family: TinyModel.Family) async throws -> (response: GenerationResponse, chunks: Int, stored: Int) {
        let fresh = try await Self.engine(family)
        let request = Self.request
        let chunks = PriorityAndPrefillCancellationTests.PrefillChunks()
        let response = try await MLXInferenceEngine.$prefillProgress.withValue({ processed, total in
            if processed < total { _ = chunks.record(processed, total) }
        }) {
            try await fresh.generate(request: request)
        }
        return (response, chunks.all.count, await storedTokens(fresh))
    }

    static func cancelled(_ engine: MLXInferenceEngine, atChunk chunk: Int) async -> AsyncStream<StreamChunk>? {
        let request = Self.request
        let chunks = PriorityAndPrefillCancellationTests.PrefillChunks()
        return await MLXInferenceEngine.$prefillProgress.withValue({ processed, total in
            guard processed < total, chunks.record(processed, total) == chunk else { return }
            withUnsafeCurrentTask { $0?.cancel() }
        }) {
            await Task { try? await engine.generateStream(request: request) }.value
        }
    }

    static func expectSameAnswer(
        _ got: GenerationResponse, _ expected: GenerationResponse, sourceLocation: SourceLocation = #_sourceLocation
    ) throws {
        #expect(got.generatedText == expected.generatedText, sourceLocation: sourceLocation)
        let seen = try #require(got.tokenTelemetry, sourceLocation: sourceLocation)
        let wanted = try #require(expected.tokenTelemetry, sourceLocation: sourceLocation)
        #expect(seen.map(\.tokenId) == wanted.map(\.tokenId), sourceLocation: sourceLocation)
        for (step, (a, b)) in zip(seen, wanted).enumerated() {
            #expect(abs(a.logprob - b.logprob) < 1e-3, "step \(step): logprob \(a.logprob) vs \(b.logprob)", sourceLocation: sourceLocation)
            #expect(a.topLogprobs.count == b.topLogprobs.count, sourceLocation: sourceLocation)
            #expect(zip(a.topLogprobs, b.topLogprobs).allSatisfy { abs($0.logprob - $1.logprob) < 1e-3 },
                    "step \(step): top logprobs differ", sourceLocation: sourceLocation)
        }
    }
}

@Suite("Cancelling a request at prefill chunk k leaves no half-written prefix in the prompt cache (#964)", .serialized)
struct PrefillCancelCacheTests {

    @Test("Cancelled after the first, middle or last prefill chunk, the tree holds nothing past the chunks that completed and the resent request answers like a fresh engine, on plain attention and on a recurrent hybrid",
          .timeLimit(.minutes(10)), arguments: [TinyModel.Family.qwen3Small, .qwen35], PrefillCancelPoint.allCases)
    func cancelMidPrefill(family: TinyModel.Family, point: PrefillCancelPoint) async throws {
        let reference = try await PrefillCancelFixture.reference(family)
        try #require(reference.chunks >= 3, "\(reference.chunks) prefill chunks; the test needs a first, a middle and a last")
        #expect(reference.stored > 0)
        let engine = try await PrefillCancelFixture.engine(family)
        let chunk = point.chunk(of: reference.chunks)
        let stream = await PrefillCancelFixture.cancelled(engine, atChunk: chunk)
        let launched = stream != nil
        if chunk < reference.chunks {
            #expect(!launched, "a cancel after chunk \(chunk) of \(reference.chunks) must stop the prefill")
        }
        if let stream { for await _ in stream {} }

        let stored = await PrefillCancelFixture.storedTokens(engine)
        #expect(stored == (launched ? reference.stored : 0), "\(stored) tokens stored after a cancel at chunk \(chunk) of \(reference.chunks)")
        #expect(await engine.checkInvariants(idle: true) == [])

        let resent = try await engine.generate(request: PrefillCancelFixture.request)
        try PrefillCancelFixture.expectSameAnswer(resent, reference.response)
        #expect(await PrefillCancelFixture.storedTokens(engine) == reference.stored)
        #expect(await engine.readPromptCaches { $0.retokenizedMismatches } == 0)
    }
}

struct MergingTokenizer: MLXLMCommon.Tokenizer {
    static let merged = 254

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        text.unicodeScalars.reduce(into: [Int]()) { ids, scalar in
            if scalar == "b", ids.last == 97 {
                ids[ids.count - 1] = Self.merged
            } else {
                ids.append(Int(scalar.value) % 250)
            }
        }
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        tokenIds.map { $0 == Self.merged ? "ab" : String(Character(UnicodeScalar(UInt8(truncatingIfNeeded: $0)))) }.joined()
    }

    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { decode(tokenIds: [id], skipSpecialTokens: false) }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        encode(text: messages.compactMap { $0["content"] as? String }.joined(), addSpecialTokens: false)
    }
}

struct MergingInputProcessor: UserInputProcessor {
    func prepare(input: UserInput) throws -> LMInput {
        let tokens = try MergingTokenizer().applyChatTemplate(
            messages: DefaultMessageGenerator().generate(from: input), tools: nil, additionalContext: nil)
        return LMInput(tokens: MLXArray(tokens.map(Int32.init)))
    }
}

@Suite("Prompts that leave a cached branch only by retokenizing the same text are counted (#964)", .serialized)
struct RetokenizedPrefixTests {

    @Test("Overlapping decoded text counts as the same, a different character or an empty side does not")
    func sameText() {
        #expect(PromptCacheTree.sameText("a", "ab mat"))
        #expect(PromptCacheTree.sameText("ab mat", "ab"))
        #expect(!PromptCacheTree.sameText("x", "ab mat"))
        #expect(!PromptCacheTree.sameText("", "ab"))
        #expect(!PromptCacheTree.sameText("e\u{301}", "ex"))
    }

    @Test("The stored continuation is the rest of the diverging node, or the newest child after a fully matched node, and nothing when the prompt only extends or stays inside a branch")
    func storedContinuation() throws {
        let fixture = PromptCacheTreeTests()
        var tree = PromptCacheTree(byteBudget: ByteCount(1 << 30))
        tree.store("ns", tokens: [1, 2, 3, 4, 5], cache: fixture.cache([1, 2, 3, 4, 5]))
        let inside = try #require(tree.storedContinuation(of: [1, 2, 9, 9], in: "ns"))
        #expect(inside.matched == 2)
        #expect(inside.stored == [3, 4, 5])
        #expect(tree.storedContinuation(of: [1, 9], in: "ns", limit: 2)?.stored == [2, 3])
        #expect(tree.storedContinuation(of: [1, 2, 3, 4, 5, 6], in: "ns") == nil)
        #expect(tree.storedContinuation(of: [1, 2, 3], in: "ns") == nil)
        #expect(tree.storedContinuation(of: [1, 2, 9], in: "other") == nil)
        tree.store("ns", tokens: [1, 2, 7, 7], cache: fixture.cache([1, 2, 7, 7]))
        let sibling = try #require(tree.storedContinuation(of: [1, 2, 8], in: "ns"))
        #expect(sibling.matched == 2)
        #expect(sibling.stored == [7, 7])
        #expect(tree.storedContinuation(of: [1, 2, 3, 4, 5, 9], in: "ns") == nil)
    }

    @Test("The counter reaches the telemetry delta once, adds up in CacheTelemetry and keeps a snapshot with only mismatches non-empty")
    func counterReachesTelemetry() throws {
        var tree = PromptCacheTree(byteBudget: ByteCount(1 << 30))
        _ = tree.takeTelemetryDelta()
        tree.recordRetokenizedMismatch()
        let firstDelta = tree.takeTelemetryDelta()
        let delta = try #require(firstDelta)
        #expect(delta.retokenizedPrefixMismatches == 1)
        let secondDelta = tree.takeTelemetryDelta()
        #expect(secondDelta == nil)
        #expect(tree.telemetry.retokenizedPrefixMismatches == 1)
        var total = CacheTelemetry()
        total.record(delta)
        total.record(CacheTelemetry().withRetokenizedPrefixMismatches(2))
        #expect(total.retokenizedPrefixMismatches == 3)
        #expect(!total.isEmpty)
        #expect(CacheTelemetry().isEmpty)
    }

    @Test("A resent prompt whose tokens leave the cached branch while both sides decode to the same text counts one mismatch, other divergences and extensions count none, and /api/v1/stats reports it")
    func retokenizedResendIsCounted() async throws {
        let engine = MLXInferenceEngine(EngineConfiguration(promptCacheBytes: 1 << 26))
        await engine.attach(ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: "tiny-merging"), model: try TinyModel.make(),
            processor: MergingInputProcessor(), tokenizer: MergingTokenizer())))
        let orchestrator = ModelOrchestratorActor(engine: engine, telemetry: TelemetryTracker())
        let head = "the cat sat on "
        #expect(MergingTokenizer().encode(text: head + "ab", addSpecialTokens: false).last == MergingTokenizer.merged)
        let turns: [(prompt: String, key: String?)] = [
            (head + "a", "ns"), (head + "ab mat", "ns"), (head + "x", "ns"), (head + "ab mat", nil), (head + "ab mat and more", "ns"),
        ]
        for turn in turns {
            _ = try await orchestrator.generate(request: greedy(turn.prompt, key: turn.key, maxTokens: 2))
        }
        #expect(await engine.readPromptCaches { $0.retokenizedMismatches } == 1)
        let snapshot = await orchestrator.telemetrySnapshot()
        #expect(snapshot.cache?.retokenizedPrefixMismatches == 1)
        let json = try #require(try JSONSerialization.jsonObject(with: JSONEncoder().encode(snapshot)) as? [String: Any])
        let cache = try #require(json["cache"] as? [String: Any])
        #expect(cache["retokenized_prefix_mismatches"] as? Int == 1)
    }
}

extension RetokenizedPrefixTests {
    @Test("Multi-sibling branches detect retokenization behind a newer sibling and split interiors do not false-positive")
    func multiSiblingAndSplitInterior() async throws {
        let engine = MLXInferenceEngine(EngineConfiguration(promptCacheBytes: 1 << 26))
        await engine.attach(ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: "tiny-merging"), model: try TinyModel.make(),
            processor: MergingInputProcessor(), tokenizer: MergingTokenizer())))
        let head = "the cat sat on "
        for (prompt, key) in [
            (head + "a", "ns"), (head + "x", "ns"), (head + "ab mat", "ns"),
            (head + "ax", "split"), (head + "ay", "split"), (head + "ab mat", "split"),
        ] {
            _ = try await engine.generate(request: greedy(prompt, key: key, maxTokens: 2))
        }
        #expect(await engine.readPromptCaches { $0.retokenizedMismatches } == 1)
        #expect(await engine.checkInvariants(idle: true) == [])
    }

    @Test("Orphaned retokenized branches evict whole before older healthy namespaces, revive on a live hit, and trim only their orphan suffix when unsplit")
    func orphanBranchesEvictBeforeHealthy() throws {
        let fixture = PromptCacheTreeTests()
        let bpt = PromptCacheTreeTests.bytesPerToken
        let alice = fixture.branch(1, 100)
        let shared = Array(10 ..< 50)
        let orphanTail = Array(200 ..< 260)
        let liveTail = Array(300 ..< 360)
        var tree = PromptCacheTree(byteBudget: ByteCount(200 * bpt))
        tree.checkedStore("alice", tokens: alice, cache: fixture.cache(alice))
        tree.checkedStore("bob", tokens: shared + orphanTail, cache: fixture.cache(shared + orphanTail))
        tree.recordRetokenizedMismatch(in: "bob", prefix: shared, orphanedTail: orphanTail)

        let prefixLease = try tree.required("bob", for: shared + liveTail)
        #expect(prefixLease.reusedTokens == 40)
        _ = consume prefixLease
        #expect(tree.roots["bob"]?.children[10]?.orphanOffset == 40)

        tree.checkedStore("bob", tokens: shared + liveTail, cache: fixture.cache(shared + liveTail))
        #expect(tree.storedPrefix(of: alice, in: "alice") == 100)
        #expect(tree.storedPrefix(of: shared + orphanTail, in: "bob") == 40)
        #expect(tree.storedPrefix(of: shared + liveTail, in: "bob") == 100)
        #expect(tree.roots["bob"]?.children[10]?.tokens == shared + liveTail)
        #expect(tree.leafCount == 2 && tree.evictions == 1 && tree.retokenizedMismatches == 1)
        #expect(tree.byteCount == ByteCount(200 * bpt))

        var unsplit = PromptCacheTree(byteBudget: ByteCount(150 * bpt))
        unsplit.checkedStore("bob", tokens: shared + orphanTail, cache: fixture.cache(shared + orphanTail))
        unsplit.recordRetokenizedMismatch(in: "bob", prefix: shared, orphanedTail: orphanTail)
        let revived = try unsplit.required("bob", for: shared + orphanTail + [999])
        #expect(revived.reusedTokens == 100)
        _ = consume revived
        #expect(unsplit.roots["bob"]?.children[10]?.orphanOffset == nil)

        unsplit.recordRetokenizedMismatch(in: "bob", prefix: shared, orphanedTail: orphanTail)
        unsplit.checkedStore("alice", tokens: alice, cache: fixture.cache(alice))
        #expect(unsplit.storedPrefix(of: shared + orphanTail, in: "bob") == 40)
        #expect(unsplit.roots["bob"]?.children[10]?.orphanOffset == nil)
        #expect(unsplit.storedPrefix(of: alice, in: "alice") == 100)
        #expect(unsplit.checkInvariants(leases: 0) == [])
    }

    @Test("Repeated retokenized orphans stay bounded by the leaf limit and never evict a healthy namespace or sibling")
    func leafLimitBoundsRepeatedOrphans() {
        let fixture = PromptCacheTreeTests()
        let alice = fixture.branch(1, 20)
        let shared = Array(10 ..< 30)
        let healthySibling = shared + [97, 120, 121]
        var tree = PromptCacheTree(byteBudget: ByteCount(1 << 30), leafLimit: 4)
        tree.checkedStore("alice", tokens: alice, cache: fixture.cache(alice))
        tree.checkedStore("bob", tokens: healthySibling, cache: fixture.cache(healthySibling))
        var previousTail = [97, 98, 99]
        tree.checkedStore("bob", tokens: shared + previousTail, cache: fixture.cache(shared + previousTail))
        for round in 0 ..< 16 {
            let nextTail = [500 + round, 600 + round]
            tree.recordRetokenizedMismatch(in: "bob", prefix: shared, orphanedTail: previousTail)
            tree.checkedStore("bob", tokens: shared + nextTail, cache: fixture.cache(shared + nextTail))
            #expect(tree.leafCount <= 4)
            #expect(tree.storedPrefix(of: alice, in: "alice") == 20)
            #expect(tree.storedPrefix(of: healthySibling, in: "bob") == healthySibling.count)
            previousTail = nextTail
        }
        #expect(tree.retokenizedMismatches == 16 && tree.evictions >= 14)
        #expect(tree.checkInvariants(leases: 0) == [])
    }
}

extension RetokenizedPrefixTests {
    @Test("Repeated retokenized rounds on the engine evict dead orphans under a tight budget while preserving an older healthy namespace")
    func repeatedRetokenizedRoundsEvictOrphansOnEngine() async throws {
        let tokenizer = MergingTokenizer()
        let alice = "completely independent session prefix that stays healthy"
        let prefix = "shared system prompt for the retokenizing agent "
        let aliceTokens = tokenizer.encode(text: alice, addSpecialTokens: false)
        let prefixTokens = tokenizer.encode(text: prefix, addSpecialTokens: false)
        let budget = (aliceTokens.count + prefixTokens.count + 18) * TinyModel.cacheBytesPerToken
        let engine = MLXInferenceEngine(EngineConfiguration(promptCacheBytes: budget))
        await engine.attach(ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: "tiny-merging-budget"), model: try TinyModel.make(),
            processor: MergingInputProcessor(), tokenizer: tokenizer)))

        _ = try await engine.generate(request: greedy(alice, key: "alice", maxTokens: 2))
        var base = prefix
        for round in 0 ..< 6 {
            _ = try await engine.generate(request: greedy(base + "a", key: "bob", maxTokens: 2))
            base += "ab\(round) "
            _ = try await engine.generate(request: greedy(base, key: "bob", maxTokens: 2))
        }
        let state = await engine.readPromptCaches { tree in
            (
                mismatches: tree.retokenizedMismatches,
                evictions: tree.evictions,
                bytes: tree.byteCount,
                leaves: tree.leafCount,
                alicePrefix: tree.storedPrefix(of: aliceTokens, in: "alice")
            )
        }
        #expect(state.mismatches == 6)
        #expect(state.evictions == 6)
        #expect(state.bytes == ByteCount(budget))
        #expect(state.leaves == 2)
        #expect(state.alicePrefix == aliceTokens.count)
        #expect(await engine.checkInvariants(idle: true) == [])
    }

    @Test("On a hybrid model, retokenization re-anchors a snapshot at the shared text boundary and evicts the dead orphan snapshot before an older healthy namespace")
    func hybridRetokenizationReanchorsAndEvictsOrphan() async throws {
        let tokenizer = MergingTokenizer()
        let alicePrompt = "completely separate conversation with its own prefix!"
        let head = "the quick brown fox jumps over the lazy dog near "
        let turn1Prompt = head + "a!"
        let turn2Prompt = head + "ab mat!"
        let turn3Prompt = head + "ac other!"
        let aliceTokens = tokenizer.encode(text: alicePrompt, addSpecialTokens: false)
        let headTokens = tokenizer.encode(text: head, addSpecialTokens: false)
        let turn1Tokens = tokenizer.encode(text: turn1Prompt, addSpecialTokens: false)
        let turn2Tokens = tokenizer.encode(text: turn2Prompt, addSpecialTokens: false)
        let sample = try TinyHybrid.snapshotted(try TinyModel.make(.qwen35), aliceTokens)
        let snapshotBytes = try #require(RecurrentSnapshot(of: sample)?.bytes)
        let exactThree = ByteCount((aliceTokens.count - 1 + turn2Tokens.count - 1) * TinyHybrid.attentionBytesPerToken) + snapshotBytes * 3
        let budget = exactThree + snapshotBytes / 2

        let engine = MLXInferenceEngine(EngineConfiguration(promptCacheBytes: Int(budget.rawValue)))
        await engine.attach(ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: "tiny-qwen35-merging"), model: try TinyModel.make(.qwen35),
            processor: MergingInputProcessor(), tokenizer: tokenizer)))

        _ = try await engine.generate(request: greedy(alicePrompt, key: "alice", maxTokens: 4))
        _ = try await engine.generate(request: greedy(turn1Prompt, key: "bob", maxTokens: 4))
        _ = try await engine.generate(request: greedy(turn2Prompt, key: "bob", maxTokens: 4))

        let afterTurn2 = await engine.readPromptCaches { tree in
            (
                mismatches: tree.retokenizedMismatches,
                evictions: tree.evictions,
                bytes: tree.byteCount,
                aliceStored: tree.storedPrefix(of: aliceTokens, in: "alice"),
                orphanStored: tree.storedPrefix(of: turn1Tokens, in: "bob"),
                liveStored: tree.storedPrefix(of: turn2Tokens, in: "bob")
            )
        }
        #expect(afterTurn2.mismatches == 1)
        #expect(afterTurn2.evictions == 1)
        #expect(afterTurn2.bytes <= budget)
        #expect(afterTurn2.aliceStored == aliceTokens.count - 1)
        #expect(afterTurn2.orphanStored == headTokens.count)
        #expect(afterTurn2.liveStored == turn2Tokens.count - 1)

        let turn3 = try await engine.generate(request: greedy(turn3Prompt, key: "bob", maxTokens: 8))
        let freshTurn3 = try await engine.generate(request: greedy(turn3Prompt, key: nil, maxTokens: 8))
        #expect(turn3.cachedPromptTokens == headTokens.count)
        #expect(turn3.generatedText == freshTurn3.generatedText)
        #expect(await engine.readPromptCaches { $0.retokenizedMismatches } == 1)
        #expect(await engine.checkInvariants(idle: true) == [])
    }
}

@Suite("Two sessions on two batch slots never read each other's K/V (#964)", .serialized)
struct ParallelSessionCacheTests {
    struct Session: Sendable {
        let key: String
        let turns: [String]
    }

    static let sessions = [
        Session(key: "alice", turns: [AgentTrace.text(1, 120), AgentTrace.text(1, 120) + AgentTrace.text(2, 60)]),
        Session(key: "bob", turns: [AgentTrace.text(3, 120), AgentTrace.text(3, 120) + AgentTrace.text(4, 60)]),
    ]

    static func request(_ session: Session, turn: Int) -> GenerationRequest {
        greedy(session.turns[turn], key: session.key, maxTokens: 16)
    }

    static func solo(_ session: Session, family: TinyModel.Family) async throws -> [String] {
        let engine = await BatchFixture.engine(try TinyModel.make(family), id: "tiny-\(family)", batchSlots: 1)
        var texts: [String] = []
        for turn in session.turns.indices {
            texts.append(try await engine.generate(request: request(session, turn: turn)).generatedText)
        }
        return texts
    }

    static func interleaved(_ orchestrator: ModelOrchestratorActor<MLXInferenceEngine>, turn: Int) async throws -> [GenerationResponse] {
        let (first, second) = (Self.request(Self.sessions[0], turn: turn), Self.request(Self.sessions[1], turn: turn))
        async let alice = orchestrator.generate(request: first)
        async let bob = orchestrator.generate(request: second)
        return try await [alice, bob]
    }

    @Test("Two namespaces interleaved over two turns on 2 batch slots with --max-concurrent 2 each get their solo answers and reuse only their own prefix, on plain attention and on a recurrent hybrid",
          .timeLimit(.minutes(10)), arguments: [TinyModel.Family.qwen3Small, .qwen35])
    func interleavedSessionsMatchSolo(family: TinyModel.Family) async throws {
        var expected: [[String]] = []
        for session in Self.sessions { expected.append(try await Self.solo(session, family: family)) }
        let engine = await BatchFixture.engine(try TinyModel.make(family), id: "tiny-\(family)", batchSlots: 2)
        let orchestrator = ModelOrchestratorActor(engine: engine, telemetry: TelemetryTracker(), gate: GenerationGate(maxConcurrent: 2))
        for turn in 0 ..< 2 {
            let replies = try await Self.interleaved(orchestrator, turn: turn)
            #expect(replies.map(\.generatedText) == expected.map { $0[turn] }, "turn \(turn + 1)")
            #expect(replies.allSatisfy { turn == 0 ? $0.cachedPromptTokens == 0 : $0.cachedPromptTokens > 0 }, "turn \(turn + 1)")
        }
        #expect(await engine.batchedRows >= 2)
        let alice = TinyModel.tokens(Self.sessions[0].turns[1])
        let bob = TinyModel.tokens(Self.sessions[1].turns[1])
        #expect(await engine.readPromptCaches { $0.storedPrefix(of: alice, in: "bob") } == 0)
        #expect(await engine.readPromptCaches { $0.storedPrefix(of: bob, in: "alice") } == 0)
        #expect(await engine.readPromptCaches { $0.storedPrefix(of: alice, in: "alice") } > 0)
        #expect(await engine.readPromptCaches { $0.storedPrefix(of: bob, in: "bob") } > 0)
        #expect(await engine.readPromptCaches { $0.retokenizedMismatches } == 0)
        #expect(await engine.checkInvariants(idle: true) == [])
        #expect(await orchestrator.gate.checkInvariants(idle: true) == [])
    }
}
