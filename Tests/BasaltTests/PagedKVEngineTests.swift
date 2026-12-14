import ArgumentParser
import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference

@Suite("Engine with paged KV on: a request that reuses a cached prefix shares the prompt cache's blocks and answers what the stock engine answers (#999)", .serialized)
struct PagedKVEngineTests {
    static let longTurn = (0 ..< 8).map { "\($0): " + Conversation.firstTurn }.joined(separator: "\n")
    static let nextTurn = longTurn + "\n\n[Assistant called run_command]: {\"cmd\":\"ls\"}\n\n[Tool result]: Package.swift README.md"
    static let cacheBytes = 1 << 30

    static func engine(_ family: TinyModel.Family, _ configuration: EngineConfiguration) async throws -> MLXInferenceEngine {
        let engine = MLXInferenceEngine(configuration)
        await engine.attach(try TinyModel.container(family))
        return engine
    }

    @Test("The second turn leases the first turn's prefix as shared 256-token blocks, copies only the partial tail block per layer, and answers what the stock engine and a full prefill answer",
          arguments: [TinyModel.Family.qwen3, .gemma4, .qwen35])
    func secondTurnSharesThePrefix(family: TinyModel.Family) async throws {
        let paged = try await Self.engine(family, EngineConfiguration(promptCacheBytes: Self.cacheBytes, pagedKV: true))
        let stock = try await Self.engine(family, EngineConfiguration(promptCacheBytes: Self.cacheBytes))
        var replies: [[GenerationResponse]] = []
        for engine in [paged, stock] {
            let first = try await engine.generate(request: greedy(Self.longTurn, key: "ns"))
            let second = try await engine.generate(request: greedy(Self.nextTurn, key: "ns"))
            let full = try await engine.generate(request: greedy(Self.nextTurn, key: nil))
            replies.append([first, second, full])
        }
        let reused = TinyModel.tokens(Self.longTurn).count - 1
        let block = KVBlockTable.defaultBlockTokens
        #expect(reused > 2 * block)
        #expect(replies.map { $0[1].cachedPromptTokens } == [reused, reused])
        #expect(replies[0].map(\.generatedText) == replies[1].map(\.generatedText))
        #expect(replies[0][1].generatedText == replies[0][2].generatedText)
        #expect(!replies[0][1].generatedText.isEmpty)
        let usage = await paged.readPromptCaches { $0.pagedKV }
        let stockUsage = await stock.readPromptCaches { $0.pagedKV }
        #expect(usage.requests == 1)
        #expect(usage.sharedBlocks > 0 && usage.sharedBlocks % (reused / block) == 0)
        #expect(usage.sharedBytes > ByteCount.zero)
        #expect(usage.copiedBytes.rawValue * Int64(reused / block * block) == usage.sharedBytes.rawValue * Int64(reused % block))
        #expect(stockUsage == PagedKVUsage())
        #expect(await paged.checkInvariants(idle: true) == [])
    }

    @Test("Two requests that continue one cached prefix differently at the same time each answer like a full prefill and both lease the prefix as blocks")
    func concurrentContinuationsShareThePrefix() async throws {
        let engine = try await Self.engine(.qwen3, EngineConfiguration(promptCacheBytes: Self.cacheBytes, pagedKV: true))
        let reused = TinyModel.tokens(Self.longTurn).count - 1
        let prompts = [Self.nextTurn, Self.longTurn + "\n\n[User]: now explain the build instead"]
        _ = try await engine.generate(request: greedy(Self.longTurn, key: "ns"))
        async let a = engine.generate(request: greedy(prompts[0], key: "ns"))
        async let b = engine.generate(request: greedy(prompts[1], key: "ns"))
        let (first, second) = try await (a, b)
        let fullFirst = try await engine.generate(request: greedy(prompts[0], key: nil))
        let fullSecond = try await engine.generate(request: greedy(prompts[1], key: nil))
        #expect(first.generatedText == fullFirst.generatedText)
        #expect(second.generatedText == fullSecond.generatedText)
        #expect(first.cachedPromptTokens >= reused && second.cachedPromptTokens >= reused)
        let usage = await engine.readPromptCaches { $0.pagedKV }
        #expect(usage.requests == 2)
        #expect(usage.sharedBytes > ByteCount.zero)
        #expect(await engine.checkInvariants(idle: true) == [])
    }

    static func concurrentRound(
        _ family: TinyModel.Family, batchSlots: Int, pagedKV: Bool
    ) async throws -> (texts: [String], reused: [Int], batchedRows: Int, paged: PagedKVUsage) {
        let engine = try await Self.engine(family, EngineConfiguration(promptCacheBytes: Self.cacheBytes, batchSlots: batchSlots, pagedKV: pagedKV))
        let orchestrator = ModelOrchestratorActor(engine: engine, telemetry: TelemetryTracker(), gate: GenerationGate(maxConcurrent: 3))
        let warm = GenerationRequest(
            prompt: "", maxTokens: 1, temperature: 0,
            messages: [ChatMessageInput(role: .user, text: Self.longTurn)]
        ).withCacheKey("ns")
        _ = try await orchestrator.generate(request: warm)
        let rowsBefore = await engine.batchedRows
        let questions = ["explain the first part", "explain the build", "list the files"]
        let replies = try await withThrowingTaskGroup(of: (Int, GenerationResponse).self) { group in
            for (index, question) in questions.enumerated() {
                group.addTask {
                    let request = GenerationRequest(
                        prompt: "", maxTokens: 8, temperature: 0,
                        messages: [
                            ChatMessageInput(role: .user, text: Self.longTurn),
                            ChatMessageInput(role: .assistant, text: "Ready."),
                            ChatMessageInput(role: .user, text: question),
                        ]
                    ).withCacheKey("ns")
                    return (index, try await orchestrator.generate(request: request))
                }
            }
            var ordered: [Int: GenerationResponse] = [:]
            for try await (index, reply) in group { ordered[index] = reply }
            return questions.indices.compactMap { ordered[$0] }
        }
        let rows = await engine.batchedRows - rowsBefore
        let paged = await engine.readPromptCaches { $0.pagedKV }
        #expect(await engine.checkInvariants(idle: true) == [])
        return (replies.map(\.generatedText), replies.map(\.cachedPromptTokens), rows, paged)
    }

    @Test("Concurrent stock-batched, stock-solo and paged rounds all reuse the warmed multi-turn prefix on dense, sliding-window and recurrent models (#999)",
          arguments: [TinyModel.Family.qwen3, .gemma4, .gemma4KEqV, .qwen35])
    func concurrentStockAndPagedReuseTheSharedPrefix(family: TinyModel.Family) async throws {
        let expected = TinyModel.tokens(Self.longTurn).count - 1
        let batched = try await Self.concurrentRound(family, batchSlots: 3, pagedKV: false)
        let solo = try await Self.concurrentRound(family, batchSlots: 1, pagedKV: false)
        let paged = try await Self.concurrentRound(family, batchSlots: 3, pagedKV: true)
        #expect(batched.reused == [expected, expected, expected])
        #expect(solo.reused == [expected, expected, expected])
        #expect(paged.reused == [expected, expected, expected])
        #expect(batched.batchedRows == 3)
        #expect(paged.batchedRows == 3)
        #expect(paged.paged.requests == 3 && paged.paged.sharedBytes > ByteCount.zero)
        #expect(paged.texts == solo.texts)
        #expect(batched.texts == solo.texts)
        #expect(solo.texts.allSatisfy { !$0.isEmpty })
    }

    @Test("With an option the paged path does not cover, or with the flag off, the lease stays stock and no request is counted as paged")
    func conflictingOptionsStayStock() async throws {
        let paged = try await Self.engine(.qwen3, EngineConfiguration(promptCacheBytes: Self.cacheBytes, pagedKV: true))
        let lookup = try await Self.engine(.qwen3, EngineConfiguration(promptCacheBytes: Self.cacheBytes, speculativeLookup: true, pagedKV: true))
        let uncached = try await Self.engine(.qwen3, EngineConfiguration(promptCacheBytes: 0, pagedKV: true))
        let off = try await Self.engine(.qwen3, EngineConfiguration(promptCacheBytes: Self.cacheBytes))
        for engine in [paged, lookup, uncached, off] { await engine.probePagedKV() }
        #expect(await paged.pagedKVBlockTokens == KVBlockTable.defaultBlockTokens)
        #expect(await paged.pagedKVConflict == nil)
        #expect(await lookup.pagedKVBlockTokens == nil)
        #expect(await lookup.pagedKVConflict != nil)
        #expect(await uncached.pagedKVBlockTokens == nil)
        #expect(await off.pagedKVBlockTokens == nil)
        for engine in [lookup, off] {
            _ = try await engine.generate(request: greedy(Self.longTurn, key: "ns"))
            let second = try await engine.generate(request: greedy(Self.nextTurn, key: "ns"))
            let usage = await engine.readPromptCaches { $0.pagedKV }
            #expect(second.cachedPromptTokens > 0)
            #expect(usage == PagedKVUsage())
        }
    }
}

@Suite("--experimental-paged-kv on serve, in the config file and in compose (#999)")
struct PagedKVFlagTests {
    static let compose = ComposeExperimentalParsingTests.base + "\nexperimental:\n  paged_kv: true\n"

    @Test("The flag parses, is off by default and reaches the engine configuration")
    func flagParses() async throws {
        let plain = try ServeCommand.parse([])
        let command = try ServeCommand.parse(["--experimental-paged-kv"])
        #expect(!plain.experimental.pagedKV)
        #expect(command.experimental.pagedKV)
        let plainEngine = try plain.makeEngine()
        let engine = try command.makeEngine()
        let configured = await [plainEngine.configuration.pagedKV, engine.configuration.pagedKV]
        #expect(configured == [false, true])
    }

    @Test("The flag refuses the cache formats and decode paths the paged reference path does not cover", arguments: [
        ["--kv-bits", "4"], ["--kv-bits", "auto"], ["--kv-head-split", "0.5"], ["--quest-top-k", "8"], ["--attention-backend", "sagemx"],
        ["--experimental-kv-shared-row"], ["--experimental-kv-unrotated-key"], ["--mtp"], ["--speculative-lookup"], ["--cache-blend"],
        ["--prompt-cache-mb", "0"], ["--experimental-ring-attention", "3"],
    ])
    func flagRefusals(other: [String]) {
        #expect(throws: (any Error).self) { _ = try ServeCommand.parse(["--experimental-paged-kv"] + other) }
        #expect(throws: Never.self) { _ = try ServeCommand.parse(other) }
    }

    @Test("serve.experimental_paged_kv in basalt.yaml turns the flag on")
    func configFileKey() throws {
        let yaml = """
            version: 1
            defaults:
              serve:
                experimental_paged_kv: true
            """
        let tokens = try ServeConfigFile.tokens(yaml: yaml, file: "basalt.yaml", cli: [])
        #expect(tokens.contains("--experimental-paged-kv"))
    }

    @Test("experimental.paged_kv in a compose file lowers to the flag on compose up and on serve --compose, and changing it asks for a restart")
    func composeKey() throws {
        let spec = try ComposeFile.parse(Self.compose, file: "paged.yaml")
        let plain = try ComposeFile.parse(ComposeExperimentalParsingTests.base, file: "plain.yaml")
        #expect(spec.experimental.pagedKV && !plain.experimental.pagedKV)
        #expect(spec.serveArguments.contains("--experimental-paged-kv"))
        #expect(try ServeCommand.parse(spec.serveArguments).experimental.pagedKV)
        #expect(plain.experimentalRestartReason(to: spec)?.contains("experimental.paged_kv") == true)
        #expect(spec.experimentalRestartReason(to: spec) == nil)
        let folder = FileManager.default.temporaryDirectory.appending(path: "compose-paged-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let file = folder.appending(path: "desk.yaml")
        try Data(Self.compose.utf8).write(to: file)
        var direct = try ServeCommand.parse(["--compose", file.path])
        let prepared = try direct.prepareCompose()
        #expect(prepared?.experimental.pagedKV == true)
        #expect(direct.experimental.pagedKV)
    }
}
