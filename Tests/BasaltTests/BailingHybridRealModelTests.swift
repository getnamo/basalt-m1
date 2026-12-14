import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Ling-3.0-tiny (bailing_hybrid) on real weights: chunked prefill, cached decode and a restored prompt-cache snapshot equal the one-shot forward, and chat turns with thinking off and on and a GLM-4.7 tool call round trip work through the engine (#672 P3)", .serialized)
struct BailingHybridRealModelTests {
    static var env: [String: String] { ProcessInfo.processInfo.environment }

    static var modelPath: String? {
        guard env["BASALT_E2E"] == "1", let entry = env["BASALT_E2E_LING_MODEL"] else { return nil }
        return GoldenLogitsRealModelTests.path(entry)
    }

    static let text = """
        The lighthouse keeper climbed the spiral stairs every evening at dusk, counting the steps out of habit. \
        There were one hundred and twelve of them, worn smooth in the middle by a century of boots. At the top \
        he trimmed the wick, polished the brass and wrote the weather in a leather logbook: wind from the west, \
        a falling barometer, a fishing boat late returning to the harbour. In winter the storms came without \
        warning and the whole tower hummed like a struck bell. He kept a kettle on the small iron stove and a \
        shelf of books about navigation, tides and the stars, and on clear nights he would step onto the gallery \
        to find the Pole Star and check the old compass against it. Ships no longer needed his light the way they \
        once had, but he lit it anyway, because a promise made to the sea is not a promise one breaks lightly.
        """

    static let prefixLength = 160
    static let prefillPieces = [45, 32, 23]
    static let snapshotBoundary = 120

    static func row(_ tokens: [Int]) -> MLXArray { MLXArray(tokens.map(Int32.init))[.newAxis] }

    static func relativeGap(_ got: MLXArray, _ reference: MLXArray) -> Float {
        abs(got - reference).max().item(Float.self) / max(abs(reference).max().item(Float.self), 1e-12)
    }

    static func castToFloat32(_ model: BailingHybridModel) {
        model.update(parameters: model.parameters().mapValues { $0.dtype == .bfloat16 || $0.dtype == .float16 ? $0.asType(.float32) : $0 })
        eval(model)
    }

    static func chunkedLogits(_ model: BailingHybridModel, _ tokens: [Int]) throws -> MLXArray {
        let cache = try model.newCache(parameters: nil)
        var pieces: [MLXArray] = []
        var cursor = 0
        for size in prefillPieces {
            pieces.append(model(row(Array(tokens[cursor ..< cursor + size])), cache: cache)[0])
            cursor += size
        }
        for token in tokens[cursor...] {
            pieces.append(model(row([token]), cache: cache)[0])
        }
        return concatenated(pieces, axis: 0).asType(.float32)
    }

    static func restoredTail(_ model: BailingHybridModel, _ tokens: [Int]) throws -> MLXArray {
        let prefix = Array(tokens.prefix(snapshotBoundary + 1))
        let snapshot = try TinyHybrid.snapshotted(model, prefix)
        #expect(snapshot.isHybrid && snapshot.isSnapshot(of: snapshotBoundary))
        var tree = PromptCacheTree(byteBudget: ByteCount(1 << 30))
        tree.checkedStore("ling", tokens: Array(prefix.prefix(snapshotBoundary)), cache: snapshot)
        let lease = try tree.required("ling", for: tokens)
        let tail = model(row(Array(tokens[snapshotBoundary...])), cache: lease.cache.layers)[0].asType(.float32)
        eval(tail)
        _ = consume lease
        return tail
    }

    @Test("In float32 on the real pack, chunked prefill (45, 32, 23) then 60 one-token decode steps and a tail replayed from a stored hybrid snapshot at token 120 match the one-shot forward within 1e-3 of the largest logit, with identical argmax ids",
          .enabled(if: modelPath != nil, "set BASALT_E2E=1 and BASALT_E2E_LING_MODEL=<repo or path>"))
    func cacheParityOnRealWeights() async throws {
        let path = try #require(Self.modelPath)
        let log = try await ModelRunLog("ling3-cache-parity", modelPath: path)
        defer { log.releaseGPU() }
        await MLXInferenceEngine.registerAliases()
        let container = try await loadModelContainer(from: URL(fileURLWithPath: path), using: DefaultTokenizerLoader())
        let line = try await container.perform { context -> String in
            let model = try #require(context.model as? BailingHybridModel)
            Self.castToFloat32(model)
            let encoded = context.tokenizer.encode(text: Self.text)
            try #require(encoded.count >= Self.prefixLength)
            let tokens = Array(encoded.prefix(Self.prefixLength))
            let full = model(Self.row(tokens), cache: nil)[0].asType(.float32)
            let chunked = try Self.chunkedLogits(model, tokens)
            let tail = try Self.restoredTail(model, tokens)
            let fullTail = full[Self.snapshotBoundary...]
            let chunkGap = Self.relativeGap(chunked, full)
            let snapshotGap = Self.relativeGap(tail, fullTail)
            let fullIds = argMax(full, axis: -1).asArray(Int32.self)
            let chunkIds = argMax(chunked, axis: -1).asArray(Int32.self)
            let tailIds = argMax(tail, axis: -1).asArray(Int32.self)
            #expect(chunked.shape == full.shape)
            #expect(chunkGap < 1e-3, "chunked and decode relative gap \(chunkGap)")
            #expect(snapshotGap < 1e-3, "snapshot replay relative gap \(snapshotGap)")
            #expect(chunkIds == fullIds)
            #expect(tailIds == Array(fullIds[Self.snapshotBoundary...]))
            return String(
                format: "tokens %d, chunked+decode relative gap %.3e, argmax equal %d/%d, snapshot replay relative gap %.3e, argmax equal %d/%d",
                tokens.count, chunkGap, zip(chunkIds, fullIds).count(where: { $0 == $1 }), fullIds.count,
                snapshotGap, zip(tailIds, fullIds[Self.snapshotBoundary...]).count(where: { $0 == $1 }), tailIds.count)
        }
        log.record("result", line)
    }

    static func request(_ messages: [ChatMessageInput], maxTokens: Int, thinking: Bool, tools: [ToolDefinition]? = nil) -> GenerationRequest {
        var request = GenerationRequest(prompt: "", maxTokens: maxTokens, temperature: 0, topP: 1, tools: tools, messages: messages)
        request.enableThinking = thinking
        return request
    }

    static func describe(_ reply: GenerationResponse) -> String {
        String(
            format: "prompt %d, completion %d, ttft %.0f ms, decode %.2f tok/s, reasoning %d chars, calls %@, text %@",
            reply.promptTokens, reply.completionTokens, reply.timeToFirstToken * 1000, reply.tokensPerSecond,
            reply.reasoningText?.count ?? 0, (reply.toolCalls ?? []).map { "\($0.name)\($0.arguments)" }.description,
            reply.generatedText.debugDescription)
    }

    @Test("Through the engine: thinking off answers Paris with no reasoning, thinking on reasons inside <think> before answering, and a get_weather call parses from the GLM-4.7 form and its OBSERVATION result is used in the next answer",
          .enabled(if: modelPath != nil, "set BASALT_E2E=1 and BASALT_E2E_LING_MODEL=<repo or path>"))
    func chatThinkingAndToolRoundTrip() async throws {
        let path = try #require(Self.modelPath)
        let log = try await ModelRunLog("ling3-chat", modelPath: path)
        defer { log.releaseGPU() }
        let engine = MLXInferenceEngine(EngineConfiguration.standard)
        try await log.step("load") { try await engine.load(modelPath: path) }

        let ask = [ChatMessageInput(role: .user, text: "What is the capital of France? Answer with one word.")]
        let off = try await log.step("thinking-off") { try await engine.generate(request: Self.request(ask, maxTokens: 64, thinking: false)) }
        log.record("thinking-off", Self.describe(off))
        #expect(off.generatedText.contains("Paris"))
        #expect((off.reasoningText ?? "").isEmpty)

        let on = try await log.step("thinking-on") { try await engine.generate(request: Self.request(ask, maxTokens: 1024, thinking: true)) }
        log.record("thinking-on", Self.describe(on))
        #expect(!(on.reasoningText ?? "").isEmpty)
        #expect(((on.reasoningText ?? "") + on.generatedText).contains("Paris"))

        let weather = ToolDefinition(
            name: "get_weather",
            description: "Current weather for a city.",
            parametersJSON: #"{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}"#)
        let user = ChatMessageInput(role: .user, text: "What is the weather in Berlin right now? Use the tool.")
        let call = try await log.step("tool-call") {
            try await engine.generate(request: Self.request([user], maxTokens: 256, thinking: false, tools: [weather]))
        }
        log.record("tool-call", Self.describe(call))
        let first = try #require(call.toolCalls?.first)
        #expect(first.name == "get_weather" && first.arguments.contains("Berlin"))

        let history = [
            user,
            ChatMessageInput(role: .assistant, text: "", toolCalls: [first]),
            ChatMessageInput(role: .tool, text: #"{"city":"Berlin","temperature_c":17,"sky":"light rain"}"#, toolCallId: first.id, toolName: first.name),
        ]
        let answer = try await log.step("tool-result") {
            try await engine.generate(request: Self.request(history, maxTokens: 128, thinking: false, tools: [weather]))
        }
        log.record("tool-result", Self.describe(answer))
        #expect((answer.toolCalls ?? []).isEmpty)
        #expect(answer.generatedText.contains("17"))
        await engine.unloadCurrentModel()
    }
}
