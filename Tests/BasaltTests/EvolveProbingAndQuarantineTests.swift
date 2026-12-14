import ArgumentParser
import Foundation
import Testing
import MLXLMCommon
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltHarness
@testable import BasaltCLI

private actor ProbeJudgeRecorder {
    private(set) var invocations: [[String]] = []
    private let winnerId: String

    init(winnerId: String) {
        self.winnerId = winnerId
    }

    func choose(_ candidates: [ProbeCandidate]) -> String {
        invocations.append(candidates.map(\.candidateId))
        return winnerId
    }
}

private struct StubProbeReranker: EmbeddingEngine {
    let scoresByNeedle: [(needle: String, score: Double)]

    var models: [EmbeddingModelInfo] { [] }

    func embed(_ inputs: [EmbeddingInput], dimensions: Int?, yieldingTo gate: GenerationGate?) async throws(BasaltError) -> Embeddings {
        Embeddings(vectors: [], promptTokens: 0)
    }

    func rerank(query: String, documents: [String], yieldingTo gate: GenerationGate?) async throws(BasaltError) -> [Double] {
        documents.map { doc in
            scoresByNeedle.first { doc.contains($0.needle) }?.score ?? 0.0
        }
    }
}

private struct StubProbeDecisions: DecisionEngine {
    let modelID = "stub-systemone"
    let scoresByNeedle: [(needle: String, score: Double)]

    func decide(_ request: SystemOneRequest) async throws(BasaltError) -> SystemOneResponse {
        var answer = SystemOneAnswer()
        answer.score = scoresByNeedle.first { request.state.contains($0.needle) }?.score ?? 0.0
        let usage = SystemOneUsage(prefixTokens: 4, candidateBranches: 4, prefixEvaluations: 1, branchForwardCalls: 4, suffixTokens: 2)
        return SystemOneResponse(model: modelID, answers: ["quality": answer], usage: usage, calibrated: false)
    }
}

@Suite("ProbeSelectionCore selector ensemble (#977)")
struct ProbeSelectionCoreTests {
    @Test("Hard filters reject empty, invalid schema, over-length, and repeated n-gram loops in deterministic order")
    func hardFiltersApplyInOrder() {
        let schema = #"{"type":"object","required":["summary"],"properties":{"summary":{"type":"string"}},"additionalProperties":false}"#
        let config = ProbeSelectionConfig(jsonSchema: schema, maxOutputChars: 120)

        let loopPhrase = "check the build now check the build now check the build now check the build now"
        let invalidAndLongAndLooping = "not json " + String(repeating: loopPhrase + " ", count: 3)
        let validButTooLongAndLooping = #"{"summary":""# + String(repeating: loopPhrase + " ", count: 3) + #""}"#
        let validLengthButLooping = #"{"summary":"check the build now check the build now check the build now check the build now"}"#
        let cleanSurvivor = #"{"summary":"All four package targets compile cleanly with zero warnings."}"#

        let candidates = [
            ProbeCandidate(candidateId: "empty_ws", deliverable: "   \n\t  ", rerankScore: 0.99, systemOneScore: 0.99),
            ProbeCandidate(candidateId: "bad_schema", deliverable: invalidAndLongAndLooping, rerankScore: 0.98, systemOneScore: 0.98),
            ProbeCandidate(candidateId: "missing_req", deliverable: #"{"other":"ok"}"#, rerankScore: 0.97, systemOneScore: 0.97),
            ProbeCandidate(candidateId: "over_cap", deliverable: validButTooLongAndLooping, rerankScore: 0.96, systemOneScore: 0.96),
            ProbeCandidate(candidateId: "looping", deliverable: validLengthButLooping, rerankScore: 0.95, systemOneScore: 0.95),
            ProbeCandidate(candidateId: "clean", deliverable: cleanSurvivor, rerankScore: 0.40, systemOneScore: 0.50),
        ]

        let outcome = ProbeSelectionCore.evaluate(candidates, config: config)
        #expect(outcome.rejected == [
            ProbeRejectedCandidate(candidateId: "empty_ws", reason: .emptyOutput),
            ProbeRejectedCandidate(candidateId: "bad_schema", reason: .invalidSchema),
            ProbeRejectedCandidate(candidateId: "missing_req", reason: .invalidSchema),
            ProbeRejectedCandidate(candidateId: "over_cap", reason: .exceedsLengthCap),
            ProbeRejectedCandidate(candidateId: "looping", reason: .repeatedNGramLoop),
        ])
        #expect(outcome.winnerId == "clean")
        #expect(outcome.finalists == ["clean"])
        #expect(!outcome.needsTieBreaker)
    }

    @Test("Weighted rerank and System One scores rank survivors; non-ties skip the tie-breaker judge")
    func weightedScoringRanksAndSkipsJudgeOnClearWinner() async throws {
        let config = ProbeSelectionConfig(rerankWeight: 0.7, scoreWeight: 0.3, tieEpsilon: 0.05)
        let candidates = [
            ProbeCandidate(candidateId: "a", deliverable: "First distinct answer covering targets.", rerankScore: 0.50, systemOneScore: 0.90),
            ProbeCandidate(candidateId: "b", deliverable: "Second distinct answer covering targets.", rerankScore: 0.90, systemOneScore: 0.70),
            ProbeCandidate(candidateId: "c", deliverable: "Third distinct answer covering targets.", rerankScore: 0.60, systemOneScore: nil),
        ]
        let judge = ProbeJudgeRecorder(winnerId: "a")
        let outcome = try await ProbeSelectionCore.select(candidates, config: config) { await judge.choose($0) }

        #expect(outcome.winnerId == "b")
        #expect(outcome.finalists == ["b"])
        #expect(!outcome.needsTieBreaker)
        #expect(outcome.ranked.map(\.candidateId) == ["b", "a", "c"])
        #expect(abs(outcome.ranked[0].score - 0.84) < 1e-9)
        #expect(abs(outcome.ranked[1].score - 0.62) < 1e-9)
        #expect(abs(outcome.ranked[2].score - 0.60) < 1e-9)
        #expect(await judge.invocations.isEmpty)
    }

    @Test("Survivors within tieEpsilon invoke the tie-breaker judge with only the tied finalists")
    func tiesWithinEpsilonInvokeJudgeOnlyForTiedFinalists() async throws {
        let config = ProbeSelectionConfig(rerankWeight: 0.5, scoreWeight: 0.5, tieEpsilon: 0.05)
        let candidates = [
            ProbeCandidate(candidateId: "high_a", deliverable: "Candidate alpha builds cleanly.", rerankScore: 0.84, systemOneScore: 0.80),
            ProbeCandidate(candidateId: "high_b", deliverable: "Candidate beta builds cleanly.", rerankScore: 0.80, systemOneScore: 0.78),
            ProbeCandidate(candidateId: "low_c", deliverable: "Candidate gamma misses details.", rerankScore: 0.40, systemOneScore: 0.50),
        ]
        let judge = ProbeJudgeRecorder(winnerId: "high_b")
        let outcome = try await ProbeSelectionCore.select(candidates, config: config) { await judge.choose($0) }

        #expect(outcome.needsTieBreaker)
        #expect(outcome.finalists == ["high_a", "high_b"])
        #expect(outcome.winnerId == "high_b")
        #expect(await judge.invocations == [["high_a", "high_b"]])
    }

    @Test("HarnessOptimizer ensemble mode skips LLM judge on a clear local-scorer winner and invokes judge on ties")
    func optimizerEnsembleModeSkipsOrUsesJudge() async throws {
        let engine = MockInferenceEngine()
        await engine.setResponder { HarnessScript().respond($0) }
        let orchestrator = ModelOrchestratorActor(engine: engine)
        try await orchestrator.loadModel(path: "mock-model")

        let clearSelector = HarnessSelectorOptions(
            mode: .ensemble,
            config: ProbeSelectionConfig(rerankWeight: 0.6, scoreWeight: 0.4, tieEpsilon: 0.05),
            reranker: StubProbeReranker(scoresByNeedle: [("dom answer", 0.95), ("inv answer", 0.40), ("Targets checked.", 0.20)]),
            decisions: StubProbeDecisions(scoresByNeedle: [("dom answer", 3.0), ("inv answer", 1.0)])
        )
        let clearResult = try await HarnessOptimizer(
            orchestrator: orchestrator, spec: .claude, library: nil, selector: clearSelector
        ).optimize(task: HarnessOptimizerTests.task, base: HarnessOptimizerTests.base, k: 1)

        #expect(clearResult.winningCandidateId == "dom_0")
        #expect(!clearResult.selection.judged)
        let clearJudgeCalls = await engine.getRequests().filter { $0.prompt.hasPrefix("Several anonymous deliverables") }
        #expect(clearJudgeCalls.isEmpty)

        let tieEngine = MockInferenceEngine()
        await tieEngine.setResponder { HarnessScript().respond($0) }
        let tieOrchestrator = ModelOrchestratorActor(engine: tieEngine)
        try await tieOrchestrator.loadModel(path: "mock-model")
        let tieSelector = HarnessSelectorOptions(
            mode: .ensemble,
            config: ProbeSelectionConfig(rerankWeight: 0.5, scoreWeight: 0.5, tieEpsilon: 0.05),
            reranker: StubProbeReranker(scoresByNeedle: [("dom answer", 0.80), ("inv answer", 0.79), ("Targets checked.", 0.10)]),
            decisions: StubProbeDecisions(scoresByNeedle: [("dom answer", 2.4), ("inv answer", 2.4), ("Targets checked.", 0.3)])
        )
        let tieResult = try await HarnessOptimizer(
            orchestrator: tieOrchestrator, spec: .claude, library: nil, selector: tieSelector
        ).optimize(task: HarnessOptimizerTests.task, base: HarnessOptimizerTests.base, k: 1)

        #expect(tieResult.winningCandidateId == "dom_0")
        #expect(tieResult.selection.judged)
        #expect(tieResult.selection.finalists == ["dom_0", "inv_0"])
    }
}

@Suite("HarnessExperienceLibrary lesson quarantine (#977)")
struct HarnessQuarantineTests {
    @Test("New entries start staged, stay hidden from default queries and index, and promote/demote idempotently")
    func quarantinePromoteAndDemoteLifecycle() async throws {
        let root = HarnessLibraryTests.tempRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let library = HarnessExperienceLibrary(rootDirectory: root)

        let staged = try await library.addKnowledge(
            topic: "Prefix pinning", content: "Keep shared system prompts warm.", domain: "swift", cue: "kv"
        )
        #expect(staged.status == .staged)
        #expect(try await library.query().isEmpty)
        #expect(try await library.query("shared", domain: "swift").isEmpty)
        #expect(!(try await library.index(domain: "swift")).contains("Prefix pinning"))

        let withStaged = try await library.query(includeStaged: true)
        #expect(withStaged == [staged])

        let promotedOnce = try await library.promote(id: staged.slug)
        let promotedTwice = try await library.promote(id: staged.slug)
        #expect(promotedOnce.status == .promoted)
        #expect(promotedTwice == promotedOnce)
        #expect(try await library.query() == [promotedOnce])
        #expect((try await library.index(domain: "swift")).contains("Prefix pinning"))

        let demotedOnce = try await library.demote(id: staged.slug)
        let demotedTwice = try await library.demote(id: staged.slug)
        #expect(demotedOnce.status == .staged)
        #expect(demotedTwice == demotedOnce)
        #expect(try await library.query().isEmpty)
        #expect(!(try await library.index(domain: "swift")).contains("Prefix pinning"))
        #expect(try await library.query(includeStaged: true) == [demotedOnce])

        await #expect(throws: HarnessLibraryError.notFound("entry 'missing-lesson' not found")) {
            try await library.promote(id: "missing-lesson")
        }
    }

    @Test("Legacy entries.json without a status field decodes as promoted and is visible to default queries")
    func legacyEntriesDecodeAsPromoted() async throws {
        let root = HarnessLibraryTests.tempRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let legacyJSON = """
        [
          {
            "attributions": [],
            "confidence": "high",
            "content": "Reuse the shared prefix across variants.",
            "createdAt": "2026-10-01T00:00:00Z",
            "cue": "prefix",
            "domain": "mlx",
            "slug": "legacy-prefix",
            "topic": "Legacy Prefix Lesson"
          }
        ]
        """
        try legacyJSON.write(to: root.appendingPathComponent("entries.json"), atomically: true, encoding: .utf8)

        let library = HarnessExperienceLibrary(rootDirectory: root)
        let queried = try await library.query(domain: "mlx")
        #expect(queried.count == 1)
        #expect(queried.first?.slug == "legacy-prefix")
        #expect(queried.first?.status == .promoted)
        #expect((try await library.index(domain: "mlx")).contains("Legacy Prefix Lesson"))
    }

    @Test("Qualified <domain>/<slug> disambiguates promote and demote across domains")
    func qualifiedDomainSlugDisambiguates() async throws {
        let root = HarnessLibraryTests.tempRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let library = HarnessExperienceLibrary(rootDirectory: root)

        _ = try await library.addKnowledge(topic: "Shared Slug", content: "first", domain: "swift")
        _ = try await library.addKnowledge(topic: "Shared Slug", content: "second", domain: "mlx")

        await #expect(throws: HarnessLibraryError.invalidArgument("ambiguous entry id 'shared-slug'; qualify as <domain>/<slug>")) {
            try await library.promote(id: "shared-slug")
        }
        let promoted = try await library.promote(id: "mlx/shared-slug")
        #expect(promoted.domain == "mlx" && promoted.status == .promoted)
        #expect(try await library.query(domain: "swift").isEmpty)
        #expect(try await library.query(domain: "mlx").count == 1)
    }

    @Test("CLI parses harness optimize --selector ensemble and harness library promote/demote/list")
    func cliParsingForSelectorAndLibrary() throws {
        let defaultOptimize = try HarnessOptimizeCommand.parse(["--model", "m", "--task", "t"])
        #expect(defaultOptimize.selector == "default")

        let ensembleOptimize = try HarnessOptimizeCommand.parse(["--model", "m", "--task", "t", "--selector", "ensemble"])
        #expect(ensembleOptimize.selector == "ensemble")

        #expect(throws: (any Error).self) {
            try HarnessOptimizeCommand.parse(["--model", "m", "--task", "t", "--selector", "invalid"])
        }

        let promote = try #require(
            try HarnessCommand.parseAsRoot(["library", "promote", "audit-repo", "--library", "/tmp/lib"]) as? HarnessLibraryPromoteCommand
        )
        #expect(promote.id == "audit-repo")
        #expect(promote.libraryOptions.library == "/tmp/lib")

        let demote = try #require(
            try HarnessCommand.parseAsRoot(["library", "demote", "swift/audit-repo"]) as? HarnessLibraryDemoteCommand
        )
        #expect(demote.id == "swift/audit-repo")
        #expect(demote.libraryOptions.library == nil)

        let list = try #require(
            try HarnessCommand.parseAsRoot(["library", "list", "--domain", "swift", "--include-staged"]) as? HarnessLibraryListCommand
        )
        #expect(list.domain == "swift")
        #expect(list.includeStaged)
    }
}

@Suite("Real-engine shared-KV probing on TinyModel (.qwen3) (#977)", .serialized)
struct SharedKVProbingRealEngineTests {
    @Test("Two probes sharing a cacheKey on TinyModel.make(.qwen3) reuse the prefix tokens on probe 2")
    func secondProbeReusesSharedPrefixOnTinyQwen3() async throws {
        let model = try TinyModel.make(.qwen3)
        let container = ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: "tiny-qwen3-probe"),
            model: model,
            processor: ByteInputProcessor(),
            tokenizer: ByteTokenizer()
        ))
        let engine = MLXInferenceEngine(EngineConfiguration.standard)
        await engine.attach(container)

        let prefix = "[System]: Shared harness instructions.\n[Skills]: audit, verify, check.\n[Document]: "
            + String(repeating: "module ", count: 24)
        let prefixTokens = ByteTokenizer().encode(text: prefix, addSpecialTokens: false).count
        let probe1 = prefix + "\n[Variant A]: audit target boundaries"
        let probe2 = prefix + "\n[Variant B]: verify concurrency rules"
        let sharedKey = "harness:evolve-shared-probe"

        var firstRequest = GenerationRequest(prompt: probe1, maxTokens: 8, temperature: 0)
        firstRequest.cacheKey = sharedKey
        var secondRequest = GenerationRequest(prompt: probe2, maxTokens: 8, temperature: 0)
        secondRequest.cacheKey = sharedKey
        var coldRequest = GenerationRequest(prompt: probe2, maxTokens: 8, temperature: 0)
        coldRequest.cacheKey = "harness:evolve-cold-probe"

        let first = try await engine.generate(request: firstRequest)
        let second = try await engine.generate(request: secondRequest)
        let cold = try await engine.generate(request: coldRequest)

        #expect(first.cachedPromptTokens == 0)
        #expect(second.cachedPromptTokens >= prefixTokens - 1)
        #expect(cold.cachedPromptTokens == 0)
        #expect(second.generatedText == cold.generatedText)
        #expect(await engine.checkInvariants(idle: true) == [])
    }
}
