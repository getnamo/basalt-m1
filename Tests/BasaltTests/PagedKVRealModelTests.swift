import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Paged KV on real weights: peak memory, bytes copied and aggregate decode speed for N concurrent requests that share a long prefix, with the stock cache batched and unbatched and with --experimental-paged-kv (#999 P0)", .serialized)
struct PagedKVRealModelTests {
    enum Variant: String, Sendable, CaseIterable {
        case stockBatched = "stock-batched"
        case stockSolo = "stock-solo"
        case paged
    }

    struct Round: Sendable {
        var variant: Variant
        var requests: Int
        var texts: [String]
        var reusedTokens: [Int]
        var completionTokens: Int
        var meanDecodeTokensPerSecond: Double
        var seconds: Double
        var peakBytes: Int
        var bytesPerToken: Double
        var batchedRows: Int
        var pagedRequests: Int
        var sharedBytes: Int64
        var copiedBytes: Int64

        var tokensPerSecond: Double { Double(completionTokens) / max(seconds, 1e-9) }
        var prefixBytes: Double { bytesPerToken * Double(reusedTokens.min() ?? 0) }

        var estimatedCopyBytes: Double {
            guard variant != .paged else { return Double(copiedBytes) }
            let leased = bytesPerToken * Double(reusedTokens.reduce(0, +))
            return batchedRows > 0 ? 2 * leased : leased
        }

        var line: String {
            String(
                format: "%@ n=%d reused_tokens=%@ completion_tokens=%d seconds=%.2f aggregate_tok_s=%.2f mean_decode_tok_s=%.2f peak_mb=%d kv_bytes_per_token=%.0f prefix_mb=%.1f batched_rows=%d paged_requests=%d shared_mb=%.1f copied_mb=%.1f copies_share_of_peak=%.4f",
                variant.rawValue, requests, "\(reusedTokens)", completionTokens, seconds, tokensPerSecond, meanDecodeTokensPerSecond,
                PagedKVRealModelTests.megabytes(peakBytes), bytesPerToken, prefixBytes / 1_048_576, batchedRows, pagedRequests,
                Double(sharedBytes) / 1_048_576, estimatedCopyBytes / 1_048_576, estimatedCopyBytes / Double(max(peakBytes, 1)))
        }
    }

    static let env = ProcessInfo.processInfo.environment
    static var modelPath: String? { env["BASALT_E2E"] == "1" ? env["BASALT_E2E_PAGED_KV_MODEL_PATH"] : nil }
    static var prefixTokens: Int { Int(env["BASALT_E2E_PAGED_KV_PREFIX_TOKENS"] ?? "") ?? 8_192 }
    static var maxTokens: Int { Int(env["BASALT_E2E_PAGED_KV_MAX_TOKENS"] ?? "") ?? 64 }
    static var requestCounts: [Int] {
        (env["BASALT_E2E_PAGED_KV_REQUESTS"] ?? "2,4,8").split(separator: ",").compactMap { Int($0) }.filter { $0 > 0 }
    }

    static let questions = [
        "What colour is the grass?", "What colour is the sky?", "What colour is the sun?", "Which sentence comes after the one about the sky?",
        "How many different sentences does the text repeat?", "Which sentence mentions going back?", "What is the first sentence of the text?",
        "Which sentence is the shortest?", "What does the text say about the sun?",
    ]

    static func megabytes(_ bytes: Int) -> Int { bytes / 1_048_576 }

    static var prefix: String {
        Array(repeating: LongPromptMemoryRealModelTests.filler, count: max(1, prefixTokens / 22)).joined(separator: "\n")
    }

    static func warmRequest() -> GenerationRequest {
        GenerationRequest(
            prompt: "", maxTokens: 1, temperature: 0,
            messages: [ChatMessageInput(role: .user, text: prefix)]
        ).withCacheKey("paged-kv")
    }

    static func request(_ index: Int) -> GenerationRequest {
        let question = "Question \(index): \(questions[index % questions.count]) Explain your answer in detail across four sentences, quoting the exact sentences from the passage."
        return GenerationRequest(
            prompt: "", maxTokens: maxTokens, temperature: 0,
            messages: [
                ChatMessageInput(role: .user, text: prefix),
                ChatMessageInput(role: .assistant, text: "Ready."),
                ChatMessageInput(role: .user, text: question),
            ]
        ).withCacheKey("paged-kv")
    }

    static func concurrently(_ orchestrator: ModelOrchestratorActor<MLXInferenceEngine>, count: Int) async throws -> [GenerationResponse] {
        try await withThrowingTaskGroup(of: (Int, GenerationResponse).self) { group in
            for index in 1 ... count {
                group.addTask {
                    let reply = try await orchestrator.generate(request: Self.request(index))
                    return (index, reply)
                }
            }
            var replies: [Int: GenerationResponse] = [:]
            for try await (index, reply) in group { replies[index] = reply }
            return (1 ... count).compactMap { replies[$0] }
        }
    }

    static func measured(_ count: Int, on engine: MLXInferenceEngine, variant: Variant, log: ModelRunLog) async throws -> Round {
        await engine.releaseCaches()
        let orchestrator = ModelOrchestratorActor(engine: engine, telemetry: TelemetryTracker(), gate: GenerationGate(maxConcurrent: count))
        let warm = try await log.step("\(variant.rawValue) n=\(count) warm") { try await orchestrator.generate(request: Self.warmRequest()) }
        let tree = await engine.readPromptCaches { (bytes: $0.byteCount.rawValue, tokens: $0.cachedTokenCount) }
        let before = await engine.readPromptCaches { $0.pagedKV }
        let rowsBefore = await engine.batchedRows
        Memory.peakMemory = 0
        let started = ContinuousClock.now
        let replies = try await log.step("\(variant.rawValue) n=\(count) concurrent") { try await Self.concurrently(orchestrator, count: count) }
        let seconds = (ContinuousClock.now - started).inSeconds
        let peak = Memory.peakMemory
        let after = await engine.readPromptCaches { $0.pagedKV }
        let result = Round(
            variant: variant, requests: count, texts: replies.map(\.generatedText), reusedTokens: replies.map(\.cachedPromptTokens),
            completionTokens: replies.reduce(0) { $0 + $1.completionTokens },
            meanDecodeTokensPerSecond: replies.reduce(0) { $0 + $1.tokensPerSecond } / Double(max(replies.count, 1)),
            seconds: seconds, peakBytes: peak, bytesPerToken: Double(tree.bytes) / Double(max(tree.tokens, 1)),
            batchedRows: await engine.batchedRows - rowsBefore, pagedRequests: after.requests - before.requests,
            sharedBytes: (after.sharedBytes - before.sharedBytes).rawValue, copiedBytes: (after.copiedBytes - before.copiedBytes).rawValue)
        log.record("warm", "\(variant.rawValue) n=\(count) prompt_tokens=\(warm.promptTokens) cached=\(warm.cachedPromptTokens) tree_mb=\(tree.bytes >> 20) tree_tokens=\(tree.tokens)")
        log.record("result", result.line + " active_mb=\(megabytes(Memory.activeMemory)) cache_mb=\(megabytes(Memory.cacheMemory))")
        return result
    }

    static func rounds(_ variant: Variant, path: String, log: ModelRunLog) async throws -> [Round] {
        let slots = variant == .stockSolo ? 1 : requestCounts.max() ?? 1
        let engine = MLXInferenceEngine(EngineConfiguration(batchSlots: slots, pagedKV: variant == .paged))
        try await log.step("\(variant.rawValue) load, batch slots \(slots)") { try await engine.load(modelPath: path) }
        log.record("loaded", "\(variant.rawValue) active_mb=\(megabytes(Memory.activeMemory)) cache_mb=\(megabytes(Memory.cacheMemory))")
        var rounds: [Round] = []
        for count in requestCounts {
            rounds.append(try await measured(count, on: engine, variant: variant, log: log))
        }
        await engine.unload()
        Memory.clearCache()
        return rounds
    }

    static func gate(_ batched: Round, _ solo: Round, _ paged: Round) -> String {
        let needed = 0.7 * Double(batched.requests - 1) * batched.prefixBytes
        let drop = Double(batched.peakBytes - paged.peakBytes)
        let speed = paged.tokensPerSecond / max(batched.tokensPerSecond, 1e-9)
        let identical = paged.texts == solo.texts
        let go = drop >= needed && speed >= 0.95 && identical && paged.texts == batched.texts
        return String(
            format: "n=%d stock_copies_share_of_peak=%.4f peak_drop_mb=%.1f needed_mb=%.1f tok_s_ratio=%.3f needed_ratio=0.95 identical_to_stock_solo=%@ identical_to_stock_batched=%@ verdict=%@",
            batched.requests, batched.estimatedCopyBytes / Double(max(batched.peakBytes, 1)), drop / 1_048_576, needed / 1_048_576, speed,
            "\(identical)", "\(paged.texts == batched.texts)", go ? "GO" : "NO-GO")
    }

    @Test("For each request count, N requests that share a long cached prefix run at once on the stock cache with batching, on the stock cache without it and with paged KV: the log holds the issue's gate table, and the paged answers equal the unbatched stock answers",
          .enabled(if: modelPath != nil, "set BASALT_E2E=1 and BASALT_E2E_PAGED_KV_MODEL_PATH"))
    func sharedPrefixRounds() async throws {
        let path = try #require(Self.modelPath)
        let log = try await ModelRunLog("paged-kv", modelPath: path)
        log.record("plan", "prefix_tokens=\(Self.prefixTokens) max_tokens=\(Self.maxTokens) requests=\(Self.requestCounts) block_tokens=\(KVBlockTable.defaultBlockTokens)")
        let batched = try await Self.rounds(.stockBatched, path: path, log: log)
        let solo = try await Self.rounds(.stockSolo, path: path, log: log)
        let paged = try await Self.rounds(.paged, path: path, log: log)
        try #require(batched.count == paged.count && solo.count == paged.count && !paged.isEmpty)
        for index in paged.indices {
            log.record("gate", Self.gate(batched[index], solo[index], paged[index]))
            #expect((batched[index].reusedTokens.min() ?? 0) > 0, "n=\(batched[index].requests): stock-batched did not reuse the warmed prefix")
            #expect((solo[index].reusedTokens.min() ?? 0) > 0, "n=\(solo[index].requests): stock-solo did not reuse the warmed prefix")
            #expect((paged[index].reusedTokens.min() ?? 0) > 0, "n=\(paged[index].requests): paged did not reuse the warmed prefix")
            #expect(batched[index].batchedRows == batched[index].requests, "n=\(batched[index].requests): stock-batched did not batch every request")
            #expect(paged[index].batchedRows == paged[index].requests, "n=\(paged[index].requests): paged did not batch every request")
            #expect(paged[index].pagedRequests == paged[index].requests, "n=\(paged[index].requests): not every request leased its prefix as blocks")
            #expect(paged[index].texts == solo[index].texts, "n=\(paged[index].requests): greedy answers differ between paged KV and the unbatched stock cache")
        }
    }
}
