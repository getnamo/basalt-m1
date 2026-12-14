import ArgumentParser
import Foundation
import Testing
import MLX
import MLXLMCommon
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltHarness
@testable import BasaltCLI

private struct StubRawScorer: Sendable {
    let meanNLLByNeedle: [(needle: String, nll: Double)]

    func score(_ request: ScoreRequest) -> ScoreReport {
        let text = request.completionText ?? ""
        let nll = meanNLLByNeedle.first { text.contains($0.needle) }?.nll ?? 4.0
        return ScoreReport(tokenizer: "stub", promptTokens: 8, positions: [], meanNLL: nll)
    }
}

private struct StubEnsembleReranker: EmbeddingEngine {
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

private struct StubEnsembleDecisions: DecisionEngine {
    let modelID = "stub-systemone"
    let scoresByNeedle: [(needle: String, score: Double)]

    func decide(_ request: SystemOneRequest) async throws(BasaltError) -> SystemOneResponse {
        var answer = SystemOneAnswer()
        answer.score = scoresByNeedle.first { request.state.contains($0.needle) }?.score ?? 0.0
        let usage = SystemOneUsage(prefixTokens: 4, candidateBranches: 4, prefixEvaluations: 1, branchForwardCalls: 4, suffixTokens: 2)
        return SystemOneResponse(model: modelID, answers: ["quality": answer], usage: usage, calibrated: false)
    }
}

private actor EnsembleTieRecorder {
    private(set) var batches: [[String]] = []
    private let winnerId: String

    init(winnerId: String) {
        self.winnerId = winnerId
    }

    func pick(_ candidates: [ProbeCandidate]) -> String {
        batches.append(candidates.map(\.candidateId))
        return winnerId
    }
}

private enum EvolveTestHelpers {
    static let bytesPerToken = 2 * 2 * 8 * 4

    static func syntheticCache(_ tokens: [Int]) -> PromptCache {
        let cache = PromptCache([KVCacheSimple()])
        let ids = MLXArray(tokens.map(Float.init)).reshaped(1, 1, tokens.count, 1)
        let filled = broadcast(ids, to: [1, 2, tokens.count, 8])
        _ = cache.layers[0].update(keys: filled, values: filled + 1)
        eval(cache.layers[0].innerState())
        return cache
    }

    static func posixPermissions(at url: URL) throws -> Int {
        let attributes = try FileManager.default.attributesOfItem(atPath: url.path)
        let value = try #require(attributes[.posixPermissions] as? NSNumber)
        return value.intValue & 0o777
    }

    static func repoRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }
}

@Suite("Evolve 3/4 local selector ensemble with /v1/score and Gemma thought stripping (#977)")
struct EvolveSharedKVSelectorEnsembleTests {
    @Test("ProbeSelectionCore aggregates rerank, System One, and /v1/score signals in Double precision and strips Gemma thought channels")
    func aggregatesThreeLocalScorersAndStripsThoughtBlocks() throws {
        let schema = #"{"type":"object","required":["answer"],"properties":{"answer":{"type":"string"}},"additionalProperties":false}"#
        let config = ProbeSelectionConfig(
            jsonSchema: schema,
            maxOutputChars: 120,
            rerankWeight: 0.5,
            scoreWeight: 0.3,
            rawScoreWeight: 0.2,
            tieEpsilon: 0.02
        )
        let lowNLL = try #require(ProbeSelectionCore.normalizedRawScore(from: ScoreReport(
            tokenizer: "stub", promptTokens: 4, positions: [], meanNLL: 0.2
        )))
        let highNLL = try #require(ProbeSelectionCore.normalizedRawScore(from: ScoreReport(
            tokenizer: "stub", promptTokens: 4, positions: [], meanNLL: 2.0
        )))
        let gemmaDeliverable = "<|channel>thought\nchecking invariants\n<channel|>{\"answer\":\"clean\"}"
        let qwenDeliverable = "<think>drafting</think>{\"answer\":\"fallback\"}"
        let candidates = [
            ProbeCandidate(candidateId: "gemma", deliverable: gemmaDeliverable, rerankScore: 0.80, systemOneScore: 0.70, rawScore: lowNLL),
            ProbeCandidate(candidateId: "qwen", deliverable: qwenDeliverable, rerankScore: 0.75, systemOneScore: 0.70, rawScore: highNLL),
            ProbeCandidate(candidateId: "nan_ignored", deliverable: #"{"answer":"partial"}"#, rerankScore: .nan, systemOneScore: 0.40, rawScore: .infinity),
        ]

        let outcome = ProbeSelectionCore.evaluate(candidates, config: config)
        #expect(outcome.rejected.isEmpty)
        #expect(outcome.winnerId == "gemma")
        #expect(!outcome.needsTieBreaker)
        let expectedGemma = 0.5 * 0.80 + 0.3 * 0.70 + 0.2 * exp(-0.2)
        #expect(abs(outcome.ranked[0].score - expectedGemma) < 1e-12)
        #expect(abs(outcome.ranked[2].score - 0.40) < 1e-12)
    }

    @Test("ProbeSelectionCore falls back to token logprobs when meanNLL is absent and breaks near-ties deterministically")
    func logprobsFallbackAndTieBreaking() async throws {
        let report = ScoreReport(
            tokenizer: "stub",
            promptTokens: 4,
            positions: [
                TopLogprobs(ids: [1], logprobs: [-0.5]),
                TopLogprobs(ids: [2], logprobs: [-1.5]),
            ],
            meanNLL: nil
        )
        let raw = try #require(ProbeSelectionCore.normalizedRawScore(from: report))
        #expect(abs(raw - exp(-1.0)) < 1e-12)

        let config = ProbeSelectionConfig(rerankWeight: 0.4, scoreWeight: 0.4, rawScoreWeight: 0.2, tieEpsilon: 0.03)
        let candidates = [
            ProbeCandidate(candidateId: "first", deliverable: "First valid reply.", rerankScore: 0.80, systemOneScore: 0.80, rawScore: raw),
            ProbeCandidate(candidateId: "second", deliverable: "Second valid reply.", rerankScore: 0.79, systemOneScore: 0.80, rawScore: raw),
            ProbeCandidate(candidateId: "third", deliverable: "Third weaker reply.", rerankScore: 0.20, systemOneScore: 0.20, rawScore: 0.10),
        ]
        let recorder = EnsembleTieRecorder(winnerId: "second")
        let outcome = try await ProbeSelectionCore.select(candidates, config: config) { await recorder.pick($0) }
        #expect(outcome.needsTieBreaker)
        #expect(outcome.finalists == ["first", "second"])
        #expect(outcome.winnerId == "second")
        #expect(await recorder.batches == [["first", "second"]])
    }

    @Test("HarnessOptimizer ensemble wires /v1/score alongside rerank and System One")
    func optimizerEnsembleUsesRawScorer() async throws {
        let engine = MockInferenceEngine()
        await engine.setResponder { HarnessScript().respond($0) }
        let orchestrator = ModelOrchestratorActor(engine: engine)
        try await orchestrator.loadModel(path: "mock-model")

        let stubScorer = StubRawScorer(meanNLLByNeedle: [("inv answer", 0.05), ("dom answer", 3.5), ("Targets checked.", 4.0)])
        let selector = HarnessSelectorOptions(
            mode: .ensemble,
            config: ProbeSelectionConfig(rerankWeight: 0.2, scoreWeight: 0.2, rawScoreWeight: 0.6, tieEpsilon: 0.02),
            reranker: StubEnsembleReranker(scoresByNeedle: [("dom answer", 0.70), ("inv answer", 0.70), ("Targets checked.", 0.10)]),
            decisions: StubEnsembleDecisions(scoresByNeedle: [("dom answer", 2.1), ("inv answer", 2.1), ("Targets checked.", 0.3)]),
            rawScorer: { stubScorer.score($0) }
        )
        let result = try await HarnessOptimizer(
            orchestrator: orchestrator, spec: .claude, library: nil, selector: selector
        ).optimize(task: HarnessOptimizerTests.task, base: HarnessOptimizerTests.base, k: 1)

        #expect(result.winningCandidateId == "inv_0")
        #expect(!result.selection.judged)
    }

    @Test("ProbeSelectionCore handles NaN or negative tieEpsilon, infinite weights, and unclosed or orphaned Gemma and Qwen thinking tags")
    func handlesNonFiniteScorerConfigAndThinkingEdgeCases() {
        var nanEpsilonConfig = ProbeSelectionConfig(rerankWeight: .infinity, scoreWeight: 1.0, rawScoreWeight: .nan)
        nanEpsilonConfig.tieEpsilon = .nan
        nanEpsilonConfig.maxNGramLoopRate = .nan
        let candidates = [
            ProbeCandidate(candidateId: "unclosed_gemma", deliverable: "<|channel>thought\ntruncated before answer", rerankScore: 0.9, systemOneScore: 0.9),
            ProbeCandidate(candidateId: "unclosed_qwen", deliverable: "<think>still thinking without close", rerankScore: 0.9, systemOneScore: 0.9),
            ProbeCandidate(candidateId: "orphan_close", deliverable: "hidden reasoning<channel|>clean final reply", rerankScore: 1e308, systemOneScore: 0.8),
            ProbeCandidate(candidateId: "pipe_gemma", deliverable: "<|channel|>thought\ndraft\n<channel|>alternate clean reply", rerankScore: 0.5, systemOneScore: 0.6),
        ]
        let outcome = ProbeSelectionCore.evaluate(candidates, config: nanEpsilonConfig)
        #expect(outcome.rejected.map(\.candidateId) == ["unclosed_gemma", "unclosed_qwen"])
        #expect(outcome.rejected.allSatisfy { $0.reason == .emptyOutput })
        #expect(outcome.winnerId == "orphan_close")
        #expect(outcome.ranked.allSatisfy { $0.score.isFinite })

        var negEpsilonConfig = ProbeSelectionConfig(rerankWeight: 0.5, scoreWeight: 0.5)
        negEpsilonConfig.tieEpsilon = -0.25
        let negOutcome = ProbeSelectionCore.evaluate(
            [ProbeCandidate(candidateId: "only", deliverable: "Valid output.", rerankScore: 0.7, systemOneScore: 0.7)],
            config: negEpsilonConfig
        )
        #expect(negOutcome.winnerId == "only")
        #expect(negOutcome.finalists == ["only"])
    }
}

@Suite("Evolve 3/4 lesson quarantine, 0o600 persistence, discard, and symlink safety (#977)")
struct EvolveSharedKVQuarantineTests {
    @Test("New lessons write only to staged.json with 0o700 dirs and 0o600 files, then promote or discard cleanly")
    func stagedStorePermissionsPromoteAndDiscard() async throws {
        let root = HarnessLibraryTests.tempRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let library = HarnessExperienceLibrary(rootDirectory: root)

        let kept = try await library.addKnowledge(topic: "Keep prefix", content: "Reuse system prompt KV.", domain: "swift")
        let rejected = try await library.addKnowledge(topic: "Reject me", content: "Bad heuristic.", domain: "swift")

        #expect(!FileManager.default.fileExists(atPath: library.entriesURL.path))
        #expect(FileManager.default.fileExists(atPath: library.stagedURL.path))
        #expect(try EvolveTestHelpers.posixPermissions(at: root) == 0o700)
        #expect(try EvolveTestHelpers.posixPermissions(at: library.stagedURL) == 0o600)
        #expect(try EvolveTestHelpers.posixPermissions(at: root.appendingPathComponent(".lock")) == 0o600)
        let keptExp = root.appendingPathComponent("swift/harnesses/\(kept.slug)/EXPERIENCE.md")
        #expect(try EvolveTestHelpers.posixPermissions(at: keptExp) == 0o600)

        let discarded = try await library.discard(id: rejected.slug)
        #expect(discarded.slug == rejected.slug)
        #expect(!FileManager.default.fileExists(atPath: root.appendingPathComponent("swift/harnesses/\(rejected.slug)").path))
        #expect(try await library.query(includeStaged: true).map(\.slug) == [kept.slug])

        let promoted = try await library.promote(id: kept.slug)
        #expect(promoted.status == .promoted)
        #expect(try EvolveTestHelpers.posixPermissions(at: library.entriesURL) == 0o600)
        #expect(try EvolveTestHelpers.posixPermissions(at: root.appendingPathComponent("swift/INDEX.md")) == 0o600)

        await #expect(throws: HarnessLibraryError.invalidArgument("entry '\(kept.slug)' is promoted; demote before discarding")) {
            try await library.discard(id: kept.slug)
        }
        let demoted = try await library.demote(id: kept.slug)
        #expect(demoted.status == .staged)
        _ = try await library.discard(id: kept.slug)
        #expect(try await library.query(includeStaged: true).isEmpty)
    }

    @Test("Symlinks inside the library root are rejected before reading or overwriting external targets")
    func refusesSymlinksInsideLibraryRoot() async throws {
        let root = HarnessLibraryTests.tempRoot()
        let outside = HarnessLibraryTests.tempRoot()
        defer {
            try? FileManager.default.removeItem(at: root)
            try? FileManager.default.removeItem(at: outside)
        }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: outside, withIntermediateDirectories: true)
        let secret = outside.appendingPathComponent("secret.json")
        try "[]".write(to: secret, atomically: true, encoding: .utf8)
        try FileManager.default.createSymbolicLink(at: root.appendingPathComponent("staged.json"), withDestinationURL: secret)

        let library = HarnessExperienceLibrary(rootDirectory: root)
        await #expect(throws: HarnessLibraryError.self) {
            try await library.addKnowledge(topic: "Symlink probe", content: "must not follow")
        }
        #expect(try String(contentsOf: secret, encoding: .utf8) == "[]")

        try FileManager.default.removeItem(at: root.appendingPathComponent("staged.json"))
        try FileManager.default.createSymbolicLink(at: root.appendingPathComponent("entries.json"), withDestinationURL: secret)
        await #expect(throws: HarnessLibraryError.self) {
            try await library.query()
        }
        #expect(throws: HarnessLibraryError.self) {
            _ = try HarnessExperienceLibrary.readRegularFileNoFollow(at: root.appendingPathComponent("entries.json"))
        }
    }

    @Test("Crafted staged.json with dot-dot domain or slug is rejected before mutating files or deleting root")
    func refusesUnsafeEntryPathSegmentsOnDiscardAndPromote() async throws {
        let root = HarnessLibraryTests.tempRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let crafted = """
        [
          {
            "attributions": [],
            "confidence": "medium",
            "content": "malicious path",
            "createdAt": "2026-10-01T00:00:00Z",
            "cue": "cue",
            "domain": ".",
            "slug": "..",
            "status": "staged",
            "topic": "Bad Path"
          }
        ]
        """
        let stagedURL = root.appendingPathComponent("staged.json")
        try crafted.write(to: stagedURL, atomically: true, encoding: .utf8)

        let library = HarnessExperienceLibrary(rootDirectory: root)
        await #expect(throws: HarnessLibraryError.self) {
            try await library.discard(id: "..")
        }
        await #expect(throws: HarnessLibraryError.self) {
            try await library.promote(id: "..")
        }
        #expect(FileManager.default.fileExists(atPath: root.path))
        #expect(FileManager.default.fileExists(atPath: stagedURL.path))
        #expect(!FileManager.default.fileExists(atPath: library.entriesURL.path))
    }

    @Test("CLI parses harness library discard subcommand")
    func cliParsesDiscardSubcommand() throws {
        let command = try #require(
            try HarnessCommand.parseAsRoot(["library", "discard", "swift/bad-lesson", "--library", "/tmp/lib"]) as? HarnessLibraryDiscardCommand
        )
        #expect(command.id == "swift/bad-lesson")
        #expect(command.libraryOptions.library == "/tmp/lib")
    }
}

@Suite("Evolve 3/4 opt-in PromptCacheTree prefix pin (#977)", .serialized)
struct EvolveSharedKVPrefixPinTests {
    @Test("Default PrefixPinPolicy.disabled leaves eviction unchanged and returns nil on pin requests")
    func defaultPolicyDisabledLeavesEvictionUnchanged() {
        let capacity = ByteCount(12 * EvolveTestHelpers.bytesPerToken)
        var tree = PromptCacheTree(byteBudget: capacity)
        tree.store("ns-a", tokens: Array(0..<8), cache: EvolveTestHelpers.syntheticCache(Array(0..<8)))
        let token = tree.pinLongestPrefix(in: "ns-a", ttlSeconds: 60, now: 100)
        if case .some = token { Issue.record("expected nil pin when disabled") }
        #expect(tree.activePrefixPinCount == 0)

        tree.store("ns-b", tokens: Array(100..<108), cache: EvolveTestHelpers.syntheticCache(Array(100..<108)))
        #expect(tree.storedPrefix(of: Array(0..<8), in: "ns-a") < 8)
        #expect(tree.checkInvariants(leases: 0).isEmpty)
    }

    @Test("Opt-in prefix pin protects against eviction pressure, enforces pin cap, expires by TTL, and releases via consuming method")
    func optInPrefixPinSurvivesEvictionExpiresAndRespectsCap() {
        let capacity = ByteCount(14 * EvolveTestHelpers.bytesPerToken)
        let policy = PrefixPinPolicy(enabled: true, maxPins: 2, maxTTLSeconds: 60)
        var tree = PromptCacheTree(byteBudget: capacity, prefixPinPolicy: policy)

        let prefixA = Array(0..<6)
        let prefixB = Array(100..<106)
        let prefixC = Array(200..<206)
        tree.store("ns-a", tokens: prefixA, cache: EvolveTestHelpers.syntheticCache(prefixA))
        guard let pinA = tree.pinLongestPrefix(in: "ns-a", ttlSeconds: 120, now: 10) else {
            Issue.record("expected pinA")
            return
        }
        #expect(pinA.pinnedTokens == 6)
        #expect(abs(pinA.expiresAtSeconds - 70) < 1e-9)

        tree.store("ns-b", tokens: prefixB, cache: EvolveTestHelpers.syntheticCache(prefixB))
        guard let pinB = tree.pinLongestPrefix(in: "ns-b", ttlSeconds: 30, now: 10) else {
            Issue.record("expected pinB")
            return
        }
        #expect(tree.activePrefixPinCount == 2)

        tree.store("ns-c", tokens: prefixC, cache: EvolveTestHelpers.syntheticCache(prefixC))
        #expect(tree.storedPrefix(of: prefixA, in: "ns-a") == 6)
        #expect(tree.storedPrefix(of: prefixB, in: "ns-b") == 6)
        if case .some = tree.pinLongestPrefix(in: "ns-c", ttlSeconds: 30, now: 15) {
            Issue.record("expected nil when pin cap is reached")
        }
        #expect(tree.checkInvariants(leases: 0).isEmpty)

        let expiredAt45 = tree.expirePrefixPins(now: 45)
        #expect(expiredAt45 == 1)
        #expect(tree.activePrefixPinCount == 1)
        let releasedB = tree.releasePrefixPin(pinB)
        #expect(!releasedB)
        #expect(tree.checkInvariants(leases: 0).isEmpty)

        let releasedA = tree.releasePrefixPin(pinA)
        #expect(releasedA)
        #expect(tree.activePrefixPinCount == 0)
        tree.store("ns-d", tokens: Array(300..<312), cache: EvolveTestHelpers.syntheticCache(Array(300..<312)))
        #expect(tree.storedPrefix(of: prefixA, in: "ns-a") < 6)
        #expect(tree.checkInvariants(leases: 0).isEmpty)
    }

    @Test("Prefix pin rejects overflowing expiry and re-pinning reclaims freed over-budget branches")
    func overflowingExpiryAndRepinEviction() {
        let capacity = ByteCount(14 * EvolveTestHelpers.bytesPerToken)
        let policy = PrefixPinPolicy(enabled: true, maxPins: 1, maxTTLSeconds: Double.greatestFiniteMagnitude)
        var tree = PromptCacheTree(byteBudget: capacity, prefixPinPolicy: policy)
        let prefixA = Array(0..<6)
        tree.store("ns-a", tokens: prefixA, cache: EvolveTestHelpers.syntheticCache(prefixA))
        if case .some = tree.pinLongestPrefix(in: "ns-a", ttlSeconds: Double.greatestFiniteMagnitude, now: Double.greatestFiniteMagnitude) {
            Issue.record("expected nil on overflowing expiry")
        }
        #expect(tree.activePrefixPinCount == 0)
        guard let firstPin = tree.pinLongestPrefix(in: "ns-a", ttlSeconds: 60, now: 10) else {
            Issue.record("expected firstPin")
            return
        }
        let prefixB = Array(100..<108)
        tree.store("ns-a", tokens: prefixB, cache: EvolveTestHelpers.syntheticCache(prefixB))
        tree.rebudget(ByteCount(10 * EvolveTestHelpers.bytesPerToken))
        guard let secondPin = tree.pinLongestPrefix(in: "ns-a", ttlSeconds: 60, now: 15) else {
            Issue.record("expected secondPin")
            return
        }
        #expect(tree.activePrefixPinCount == 1)
        #expect(tree.byteCount <= tree.byteBudget)
        let releasedFirst = tree.releasePrefixPin(firstPin)
        let releasedSecond = tree.releasePrefixPin(secondPin)
        #expect(!releasedFirst)
        #expect(releasedSecond)
        #expect(tree.checkInvariants(leases: 0).isEmpty)
    }

    @Test("MLXInferenceEngine pins and releases a TinyModel prefix via consuming actor API while keeping invariants clean")
    func engineActorPrefixPinLifecycleOnTinyModel() async throws {
        let model = try TinyModel.make(.qwen3)
        let container = ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: "tiny-qwen3-pin"),
            model: model,
            processor: ByteInputProcessor(),
            tokenizer: ByteTokenizer()
        ))
        var config = EngineConfiguration.standard
        config.promptCacheBytes = 8 << 20
        config.prefixPinPolicy = PrefixPinPolicy(enabled: true, maxPins: 2, maxTTLSeconds: 60)
        let engine = MLXInferenceEngine(config)
        await engine.attach(container)

        var req = GenerationRequest(prompt: "Shared harness prefix " + String(repeating: "token ", count: 16), maxTokens: 4, temperature: 0)
        req.cacheKey = "harness:pin-test"
        _ = try await engine.generate(request: req)

        guard let pin = await engine.pinPrefix(namespace: "harness:pin-test", ttlSeconds: 30) else {
            Issue.record("expected pin on TinyModel prefix")
            return
        }
        #expect(pin.pinnedTokens > 0)
        #expect(await engine.checkInvariants(idle: true).isEmpty)

        let released = await engine.releasePrefixPin(pin)
        #expect(released)
        #expect(await engine.checkInvariants(idle: true).isEmpty)
    }
}

@Suite("Evolve 3/4 probe_prefix_bench.swift CLI dry-run & parser (#977)")
struct EvolveSharedKVBenchScriptTests {
    private struct DryRunOutput: Decodable {
        struct PrefixPlan: Decodable {
            let targetTokens: Int
            let charCount: Int
        }
        let dryRun: Bool
        let url: String
        let model: String
        let prefixTokens: [Int]
        let kValues: [Int]
        let maxTokens: Int
        let cachePinSeconds: Int?
        let prefixes: [PrefixPlan]
        let modes: [String]
    }

    private func runScript(_ arguments: [String]) throws -> (status: Int32, stdout: String) {
        let scriptPath = EvolveTestHelpers.repoRootURL().appendingPathComponent("scripts/probe_prefix_bench.swift").path
        let process = Process()
        let outPipe = Pipe()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        process.arguments = ["swift", scriptPath] + arguments
        process.standardOutput = outPipe
        process.standardError = FileHandle.nullDevice
        try process.run()
        let data = outPipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        return (process.terminationStatus, String(decoding: data, as: UTF8.self))
    }

    @Test("probe_prefix_bench.swift --dry-run parses 4K/16K prefixes, k values, and opt-in --cache-pin")
    func dryRunEmitsExpectedPlanJSON() throws {
        let result = try runScript([
            "--dry-run",
            "--url", "http://127.0.0.1:9090/",
            "--model", "gemma-4",
            "--prefix-tokens", "4096,16384",
            "--k", "1,3,6",
            "--max-tokens", "16",
            "--cache-pin", "45",
        ])
        #expect(result.status == 0)
        let plan = try JSONDecoder().decode(DryRunOutput.self, from: Data(result.stdout.utf8))
        #expect(plan.dryRun)
        #expect(plan.url == "http://127.0.0.1:9090")
        #expect(plan.model == "gemma-4")
        #expect(plan.prefixTokens == [4096, 16384])
        #expect(plan.kValues == [1, 3, 6])
        #expect(plan.maxTokens == 16)
        #expect(plan.cachePinSeconds == 45)
        #expect(plan.modes == ["cold", "shared-seq", "shared-conc"])
        #expect(plan.prefixes.count == 2)
        #expect(plan.prefixes[0].charCount >= 4096 * 4)
        #expect(plan.prefixes[1].charCount >= 16384 * 4)
    }

    @Test("probe_prefix_bench.swift rejects invalid flags, malformed lists, and non-positive --cache-pin with exit code 2")
    func rejectsInvalidFlags() throws {
        let badPin = try runScript(["--dry-run", "--cache-pin", "0"])
        #expect(badPin.status == 2)
        let badFlag = try runScript(["--not-a-real-flag", "1"])
        #expect(badFlag.status == 2)
        let badPrefixList = try runScript(["--dry-run", "--prefix-tokens", "4096,abc"])
        #expect(badPrefixList.status == 2)
        let emptyKItem = try runScript(["--dry-run", "--k", "1,,3"])
        #expect(emptyKItem.status == 2)
    }
}
