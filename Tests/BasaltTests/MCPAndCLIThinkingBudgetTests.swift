import Foundation
import Testing
@testable import BasaltCore
@testable import BasaltServer
@testable import BasaltCLI

@Suite("MCP generate and CLI chat/review/compose entry points reserve thinking beside maxTokens (#921)")
struct MCPAndCLIThinkingBudgetTests {
    static let defaultReserve = GenerationRequest.defaultThinkingBudget + GenerationRequest.thinkingTransitionHeadroom

    private func makeMCPServer() async throws -> (server: MCPServer, engine: MockInferenceEngine, capturer: OutputCapturer) {
        let engine = MockInferenceEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine, telemetry: TelemetryTracker())
        try await orchestrator.loadModel(path: "test-model")
        let capturer = OutputCapturer()
        let server = MCPServer(orchestrator: orchestrator) { line in capturer.capture(line) }
        return (server, engine, capturer)
    }

    private func decodeObject(_ line: String) throws -> [String: Any] {
        let raw = try JSONSerialization.jsonObject(with: Data(line.utf8))
        return try #require(raw as? [String: Any])
    }

    private func resultPayload(_ capturer: OutputCapturer) throws -> [String: Any] {
        let line = try #require(capturer.lines.last)
        let envelope = try decodeObject(line)
        return try #require(envelope["result"] as? [String: Any])
    }

    @Test("MCP generate tools reserve thinking beside maxTokens and leave answerTokenLimit unset when maxTokens is omitted",
          arguments: ["basalt_generate", "gemma_generate"])
    func mcpGenerateReservesThinking(_ tool: String) async throws {
        let (server, engine, capturer) = try await makeMCPServer()
        await server.dispatch(#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"\#(tool)","arguments":{"prompt":"hi","maxTokens":64}}}"#)
        let sent = try #require(await engine.lastRequest)
        #expect(sent.answerTokenLimit == 64)
        #expect(sent.maxTokens == 64 + Self.defaultReserve)
        #expect(sent.thinkingBudget == nil)
        #expect(sent.effectiveThinkingBudget == GenerationRequest.defaultThinkingBudget)
        #expect(capturer.lines.count == 1)

        await server.dispatch(#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"\#(tool)","arguments":{"prompt":"hi"}}}"#)
        let unbounded = try #require(await engine.lastRequest)
        #expect(unbounded.answerTokenLimit == nil)
    }

    @Test("MCP generate accepts explicit thinkingBudget (including 0 and null) and advertises it in tools/list")
    func mcpExplicitThinkingBudgetAndSchema() async throws {
        let (server, engine, capturer) = try await makeMCPServer()
        await server.dispatch(#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"basalt_generate","arguments":{"prompt":"hi","maxTokens":64,"thinkingBudget":10}}}"#)
        let budgeted = try #require(await engine.lastRequest)
        #expect(budgeted.answerTokenLimit == 64)
        #expect(budgeted.thinkingBudget == 10)
        #expect(budgeted.maxTokens == 64 + 10 + GenerationRequest.thinkingTransitionHeadroom)
        #expect(budgeted.effectiveThinkingBudget == 10)

        await server.dispatch(#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"basalt_generate","arguments":{"prompt":"hi","maxTokens":64,"thinkingBudget":0}}}"#)
        let zero = try #require(await engine.lastRequest)
        #expect(zero.answerTokenLimit == 64)
        #expect(zero.thinkingBudget == 0)
        #expect(zero.maxTokens == 64 + GenerationRequest.thinkingTransitionHeadroom)
        #expect(zero.effectiveThinkingBudget == 0)

        await server.dispatch(#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"basalt_generate","arguments":{"prompt":"hi","maxTokens":64,"thinkingBudget":null}}}"#)
        let nullBudget = try #require(await engine.lastRequest)
        #expect(nullBudget.answerTokenLimit == 64)
        #expect(nullBudget.thinkingBudget == nil)
        #expect(nullBudget.maxTokens == 64 + Self.defaultReserve)

        await server.dispatch(#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"basalt_generate","arguments":{"prompt":"hi","thinkingBudget":100}}}"#)
        let withoutMaxTokens = try #require(await engine.lastRequest)
        #expect(withoutMaxTokens.answerTokenLimit == nil)
        #expect(withoutMaxTokens.thinkingBudget == 100)
        #expect(withoutMaxTokens.effectiveThinkingBudget == 100)

        await server.dispatch(#"{"jsonrpc":"2.0","id":5,"method":"tools/list","params":{}}"#)
        let listLine = try #require(capturer.lines.last)
        #expect(listLine.contains("\"thinkingBudget\""))
    }

    @Test("MCP generate rejects invalid thinkingBudget values with -32602 without calling the engine",
          arguments: ["-1", "131073", #""10""#, "true", "false", "1.5"])
    func mcpRejectsInvalidThinkingBudget(_ rawValue: String) async throws {
        let (server, engine, capturer) = try await makeMCPServer()
        await server.dispatch(#"{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"gemma_generate","arguments":{"prompt":"hi","maxTokens":64,"thinkingBudget":\#(rawValue)}}}"#)
        let line = try #require(capturer.lines.first)
        let envelope = try decodeObject(line)
        let error = try #require(envelope["error"] as? [String: Any])
        #expect(error["code"] as? Int == -32602)
        #expect(await engine.lastRequest == nil)
    }

    @Test("MCP ToolResult.generated reports reasoningTokens and sets reasoningTruncated in _meta only when the thinking budget ran out")
    func mcpGeneratedMetaReportsReasoningTruncation() async throws {
        let (server, engine, capturer) = try await makeMCPServer()
        let call = #"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"basalt_generate","arguments":{"prompt":"hi","maxTokens":64}}}"#

        await server.dispatch(call)
        let plainResult = try resultPayload(capturer)
        let plainMeta = try #require(plainResult["_meta"] as? [String: Any])
        #expect(plainMeta["reasoningTokens"] == nil)
        #expect(plainMeta["reasoningTruncated"] == nil)

        await engine.setMockReasoning("thinking it over")
        await server.dispatch(call)
        let naturalResult = try resultPayload(capturer)
        let naturalMeta = try #require(naturalResult["_meta"] as? [String: Any])
        #expect(naturalMeta["reasoningTokens"] as? Int == 3)
        #expect(naturalMeta["reasoningTruncated"] == nil)

        await engine.setMockReasoningTurn(ReasoningTurnRecord(thinkingTokens: 3, answerTokens: 7, hitTokenBudgetBeforeClose: true))
        await server.dispatch(call)
        let truncatedResult = try resultPayload(capturer)
        let content = try #require(truncatedResult["content"] as? [[String: Any]])
        #expect(content.first?["text"] as? String == "Mock response")
        let truncatedMeta = try #require(truncatedResult["_meta"] as? [String: Any])
        #expect(truncatedMeta["reasoningTokens"] as? Int == 3)
        #expect(truncatedMeta["reasoningTruncated"] as? Bool == true)
    }

    @Test("CLI ChatCommand and ChatHistoryDigest reserve thinking beside maxTokens and size the orchestrator cap to keep it")
    func cliChatReservesThinking() async throws {
        let direct = ChatCommand.request("hi", history: [], maxTokens: 64, sessionId: "s1")
        #expect(direct.answerTokenLimit == 64)
        #expect(direct.maxTokens == 64 + Self.defaultReserve)
        #expect(direct.effectiveThinkingBudget == GenerationRequest.defaultThinkingBudget)

        var digest = ChatHistoryDigest(turns: [
            ChatMessageInput(role: .user, text: "earlier question"),
            ChatMessageInput(role: .assistant, text: "earlier answer"),
        ])
        let fitted = await digest.fitted("follow up", maxTokens: 64, sessionId: "s1") { _ in 4096 }
        #expect(fitted.answerTokenLimit == 64)
        #expect(fitted.maxTokens == 64 + Self.defaultReserve)

        let folded = await digest.fitted("follow up", maxTokens: 64, sessionId: "s1") { _ in 0 }
        #expect(folded.answerTokenLimit == 64)
        #expect(folded.maxTokens == 64 + Self.defaultReserve)

        let engine = MockInferenceEngine()
        let orchestrator = ModelOrchestratorActor(
            engine: engine,
            maxTokens: ChatCommand.orchestratorMaxTokens(for: 64),
            telemetry: TelemetryTracker()
        )
        try await orchestrator.loadModel(path: "test-model")
        _ = try await orchestrator.generate(request: direct)
        let sent = try #require(await engine.lastRequest)
        #expect(sent.answerTokenLimit == 64)
        #expect(sent.maxTokens == 64 + Self.defaultReserve)
        #expect(sent.effectiveThinkingBudget == GenerationRequest.defaultThinkingBudget)
    }

    @Test("CLI ReviewCommand reserves thinking beside maxTokens even with enableThinking false")
    func cliReviewReservesThinking() async throws {
        let built = ReviewCommand.request(prompt: "diff", maxTokens: 64)
        #expect(built.enableThinking == false)
        #expect(built.answerTokenLimit == 64)
        #expect(built.maxTokens == 64 + Self.defaultReserve)
        #expect(built.effectiveThinkingBudget == GenerationRequest.defaultThinkingBudget)
        #expect(built.origin == RequestOrigin(source: "cli", endpoint: "review", stream: false))

        let engine = MockInferenceEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine, telemetry: TelemetryTracker())
        try await orchestrator.loadModel(path: "test-model")
        let reply = try await ReviewCommand.review(prompt: "diff", orchestrator: orchestrator, maxTokens: 64)
        #expect(reply == "Mock response")
        let sent = try #require(await engine.lastRequest)
        #expect(sent.enableThinking == false)
        #expect(sent.answerTokenLimit == 64)
        #expect(sent.maxTokens == 64 + Self.defaultReserve)
        #expect(sent.effectiveThinkingBudget == GenerationRequest.defaultThinkingBudget)
    }

    @Test("CLI ComposeHost image prompt upsamplers and candidate judge reserve thinking beside their short token limits")
    func cliComposeImageHelpersReserveThinking() async throws {
        let engine = MockInferenceEngine()
        await engine.setResponder { _ in "1" }
        let orchestrator = ModelOrchestratorActor(engine: engine, telemetry: TelemetryTracker())
        try await orchestrator.loadModel(path: "test-model")
        let target = LocalAnswer(orchestrator)

        let fluxUpsampler = ComposeHost.makePromptUpsampler(using: target, flux3SceneCaption: true)
        _ = try await fluxUpsampler("a basalt column")
        let fluxRequest = try #require(await engine.lastRequest)
        #expect(fluxRequest.answerTokenLimit == 240)
        #expect(fluxRequest.maxTokens == 240 + Self.defaultReserve)

        let standardUpsampler = ComposeHost.makePromptUpsampler(using: target, flux3SceneCaption: false)
        _ = try await standardUpsampler("a basalt column")
        let standardRequest = try #require(await engine.lastRequest)
        #expect(standardRequest.answerTokenLimit == 160)
        #expect(standardRequest.maxTokens == 160 + Self.defaultReserve)

        let judge = ComposeHost.makeCandidateJudge(using: target)
        let candidate = ImageCompletedArtifact(
            imageData: Data("png".utf8),
            format: .png,
            dimensions: ImageDimensions(width: 64, height: 64),
            model: "img"
        )
        let picked = try await judge("a basalt column", [candidate, candidate])
        #expect(picked == 1)
        let judgeRequest = try #require(await engine.lastRequest)
        #expect(judgeRequest.answerTokenLimit == 16)
        #expect(judgeRequest.maxTokens == 16 + Self.defaultReserve)
    }
}
