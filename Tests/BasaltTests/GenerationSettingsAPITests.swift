import Testing
import Foundation
import Hummingbird
import HummingbirdTesting
import NIOCore
import HTTPTypes
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

@Suite("Generation settings over the wire (#105)")
struct GenerationSettingsAPITests {

    func app(reasoning: String? = nil, maxTokens: Int = 65_536) async throws -> (Application<RouterResponder<BasicRequestContext>>, MockInferenceEngine) {
        let engine = MockInferenceEngine()
        await engine.setMockReasoning(reasoning)
        let orch = ModelOrchestratorActor(engine: engine, maxTokens: maxTokens, telemetry: TelemetryTracker())
        try await orch.loadModel(path: "mock")
        let server = RESTServer(orchestrator: orch, config: try ServerConfig(modelPath: "mock"))
        return (Application(router: server.makeRouter()), engine)
    }

    func post(_ app: Application<RouterResponder<BasicRequestContext>>, _ uri: String, _ json: String,
                      _ check: @escaping @Sendable (TestResponse) throws -> Void) async throws {
        try await app.test(.router) { client in
            try await client.execute(uri: uri, method: .post, headers: [.contentType: "application/json"],
                                     body: ByteBuffer(string: json)) { try check($0) }
        }
    }

    func object(_ response: TestResponse) throws -> [String: Any] {
        try #require(try JSONSerialization.jsonObject(with: Data(String(buffer: response.body).utf8)) as? [String: Any])
    }

    func dataFrames(_ response: TestResponse) -> [[String: Any]] {
        String(buffer: response.body).components(separatedBy: "\n\n").compactMap { frame in
            guard let line = frame.split(separator: "\n").first(where: { $0.hasPrefix("data: ") }) else { return nil }
            return try? JSONSerialization.jsonObject(with: Data(line.dropFirst(6).utf8)) as? [String: Any]
        }
    }

    @Test("Chat completions: top_k, presence_penalty, repetition_penalty and thinking_budget reach the engine; omitted temperature and top_p stay unset")
    func chatCompletionsMapsSettings() async throws {
        let (app, engine) = try await app()
        try await post(app, "/v1/chat/completions", #"""
            {"messages": [{"role": "user", "content": "hi"}], "top_k": 20, "presence_penalty": 1.5,
             "repetition_penalty": 1.05, "thinking_budget": 5000, "max_tokens": 8000}
            """#) { #expect($0.status == .ok) }
        let sent = try #require(await engine.lastRequest)
        #expect(sent.topK == 20)
        #expect(sent.presencePenalty == 1.5)
        #expect(sent.repetitionPenalty == 1.05)
        #expect(sent.thinkingBudget == 5000)
        #expect(sent.temperature == nil)
        #expect(sent.topP == nil)
    }

    @Test("Responses: the same settings reach the engine")
    func responsesMapsSettings() async throws {
        let (app, engine) = try await app()
        try await post(app, "/v1/responses", #"{"input": "hi", "top_k": 7, "presence_penalty": 0.5, "thinking_budget": 300}"#) {
            #expect($0.status == .ok)
        }
        let sent = try #require(await engine.lastRequest)
        #expect(sent.topK == 7)
        #expect(sent.presencePenalty == 0.5)
        #expect(sent.thinkingBudget == 300)
        #expect(sent.temperature == nil)
    }

    @Test("An out-of-range parameter is a 400 before a stream opens", arguments: [
        "/v1/chat/completions", "/v1/responses", "/v1/messages",
    ])
    func outOfRangeIsRejectedBeforeStreaming(_ uri: String) async throws {
        let (app, engine) = try await app()
        let body = uri == "/v1/messages"
            ? #"{"messages": [{"role": "user", "content": "hi"}], "max_tokens": 100, "top_k": -1, "stream": true}"#
            : #"{"messages": [{"role": "user", "content": "hi"}], "input": "hi", "presence_penalty": 3, "stream": true}"#
        try await post(app, uri, body) { #expect($0.status == .badRequest) }
        #expect(await engine.lastRequest == nil)
    }

    @Test("Anthropic: thinking.budget_tokens becomes the thinking budget only when thinking is enabled; top_k passes through")
    func anthropicThinkingBudget() async throws {
        let (app, engine) = try await app()
        try await post(app, "/v1/messages", #"""
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 6000, "top_k": 20,
             "thinking": {"type": "enabled", "budget_tokens": 4000}}
            """#) { #expect($0.status == .ok) }
        let enabled = try #require(await engine.lastRequest)
        #expect(enabled.thinkingBudget == 4000)
        #expect(enabled.topK == 20)
        #expect(enabled.temperature == nil)

        try await post(app, "/v1/messages", #"""
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 6000,
             "thinking": {"type": "disabled", "budget_tokens": 4000}}
            """#) { #expect($0.status == .ok) }
        #expect(await engine.lastRequest?.thinkingBudget == nil)
    }

    @Test("Anthropic: budget_tokens must be at least 1 and below max_tokens", arguments: [0, 6000, 7000])
    func anthropicBudgetMustBeBelowMaxTokens(_ budget: Int) async throws {
        let (app, engine) = try await app()
        try await post(app, "/v1/messages", #"""
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 6000, "stream": true,
             "thinking": {"type": "enabled", "budget_tokens": \#(budget)}}
            """#) { #expect($0.status == .badRequest) }
        #expect(await engine.lastRequest == nil)
    }

    @Test("Usage carries reasoning_tokens 0 when the model did not reason")
    func usageReportsZeroReasoningTokens() async throws {
        let (app, _) = try await app()
        let reasoning: @Sendable ([String: Any]?, String) -> Int? = { usage, key in
            (usage?[key] as? [String: Any])?["reasoning_tokens"] as? Int
        }
        try await post(app, "/v1/chat/completions", #"{"messages": [{"role": "user", "content": "hi"}]}"#) { res in
            let usage = try self.object(res)["usage"] as? [String: Any]
            #expect(reasoning(usage, "completion_tokens_details") == 0)
        }
        try await post(app, "/v1/chat/completions", #"""
            {"messages": [{"role": "user", "content": "hi"}], "stream": true, "stream_options": {"include_usage": true}}
            """#) { res in
            #expect(reasoning(self.dataFrames(res).compactMap { $0["usage"] as? [String: Any] }.last, "completion_tokens_details") == 0)
        }
        try await post(app, "/v1/responses", #"{"input": "hi"}"#) { res in
            let usage = try self.object(res)["usage"] as? [String: Any]
            #expect(reasoning(usage, "output_tokens_details") == 0)
        }
        try await post(app, "/v1/responses", #"{"input": "hi", "stream": true}"#) { res in
            let completed = self.dataFrames(res).last { $0["type"] as? String == "response.completed" }
            #expect(reasoning((completed?["response"] as? [String: Any])?["usage"] as? [String: Any], "output_tokens_details") == 0)
        }
    }

    @Test("Usage reports reasoning tokens: chat completion_tokens_details, the include_usage stream chunk, Responses output_tokens_details")
    func usageReportsReasoningTokens() async throws {
        let (app, _) = try await app(reasoning: "one two three")
        try await post(app, "/v1/chat/completions", #"{"messages": [{"role": "user", "content": "hi"}]}"#) { res in
            let usage = try #require(try self.object(res)["usage"] as? [String: Any])
            #expect((usage["completion_tokens_details"] as? [String: Any])?["reasoning_tokens"] as? Int == 3)
        }
        try await post(app, "/v1/chat/completions", #"""
            {"messages": [{"role": "user", "content": "hi"}], "stream": true, "stream_options": {"include_usage": true}}
            """#) { res in
            let usage = try #require(self.dataFrames(res).compactMap { $0["usage"] as? [String: Any] }.last)
            #expect((usage["completion_tokens_details"] as? [String: Any])?["reasoning_tokens"] as? Int == 3)
            #expect(usage["completion_tokens"] as? Int == 10)
        }
        try await post(app, "/v1/chat/completions", #"{"messages": [{"role": "user", "content": "hi"}], "stream": true}"#) { res in
            #expect(self.dataFrames(res).allSatisfy { $0["usage"] == nil })
        }
        try await post(app, "/v1/responses", #"{"input": "hi"}"#) { res in
            let usage = try #require(try self.object(res)["usage"] as? [String: Any])
            #expect((usage["output_tokens_details"] as? [String: Any])?["reasoning_tokens"] as? Int == 3)
        }
        try await post(app, "/v1/responses", #"{"input": "hi", "stream": true}"#) { res in
            let completed = try #require(self.dataFrames(res).last { $0["type"] as? String == "response.completed" })
            let usage = try #require((completed["response"] as? [String: Any])?["usage"] as? [String: Any])
            #expect((usage["output_tokens_details"] as? [String: Any])?["reasoning_tokens"] as? Int == 3)
        }
    }
    @Test("speculative_lookup reaches the engine from each chat endpoint; omitted, it stays unset so the server flag decides",
          arguments: ["/v1/chat/completions", "/v1/responses", "/v1/messages"])
    func speculativeLookupReachesTheEngine(_ uri: String) async throws {
        let (app, engine) = try await app()
        for (field, expected) in [(#", "speculative_lookup": true"#, true), (#", "speculative_lookup": false"#, false), ("", nil)] {
            try await post(app, uri, #"{"messages": [{"role": "user", "content": "hi"}], "input": "hi"\#(field)}"#) {
                #expect($0.status == .ok)
            }
            #expect(try #require(await engine.lastRequest).speculativeLookup == expected)
        }
    }

    @Test("The raw generate endpoint takes speculativeLookup like its other camelCase fields")
    func rawGenerateTakesSpeculativeLookup() async throws {
        let (app, engine) = try await app()
        try await post(app, "/v1/generate", #"{"prompt": "hi", "speculativeLookup": true}"#) { #expect($0.status == .ok) }
        #expect(await engine.lastRequest?.speculativeLookup == true)
    }

    @Test("DRY and XTC fields reach the engine from every chat endpoint",
          arguments: ["/v1/chat/completions", "/v1/responses", "/v1/messages"])
    func antiRepetitionReachesTheEngine(_ uri: String) async throws {
        let (app, engine) = try await app()
        try await post(app, uri, #"""
            {"messages": [{"role": "user", "content": "hi"}], "input": "hi", "dry_multiplier": 0.8, "dry_base": 1.5,
             "dry_allowed_length": 3, "dry_sequence_breakers": ["\n", ";"], "xtc_threshold": 0.2, "xtc_probability": 0.4}
            """#) { #expect($0.status == .ok) }
        let sent = try #require(await engine.lastRequest)
        #expect(sent.dryMultiplier == 0.8 && sent.dryBase == 1.5 && sent.dryAllowedLength == 3)
        #expect(sent.drySequenceBreakers == ["\n", ";"])
        #expect(sent.xtcThreshold == 0.2 && sent.xtcProbability == 0.4)
    }

    @Test("The raw generate endpoint takes the DRY and XTC fields in camelCase")
    func rawGenerateTakesAntiRepetition() async throws {
        let (app, engine) = try await app()
        try await post(app, "/v1/generate", #"{"prompt": "hi", "dryMultiplier": 0.8, "xtcProbability": 0.4}"#) {
            #expect($0.status == .ok)
        }
        #expect(await engine.lastRequest?.dryMultiplier == 0.8)
        #expect(await engine.lastRequest?.xtcProbability == 0.4)
    }

    @Test("An out-of-range DRY or XTC value is a 400 before a stream opens", arguments: [
        "/v1/chat/completions", "/v1/responses", "/v1/messages",
    ], [
        #""dry_multiplier": -1"#, #""dry_base": 0.5"#, #""dry_allowed_length": 0"#, #""dry_sequence_breakers": [""]"#,
        #""dry_sequence_breakers": "\n""#, #""xtc_threshold": 1.5"#, #""xtc_probability": -0.1"#,
    ])
    func outOfRangeAntiRepetitionIsRejected(_ uri: String, _ field: String) async throws {
        let (app, engine) = try await app()
        try await post(app, uri, #"""
            {"messages": [{"role": "user", "content": "hi"}], "input": "hi", "max_tokens": 100, "stream": true, \#(field)}
            """#) { #expect($0.status == .badRequest) }
        #expect(await engine.lastRequest == nil)
    }

    @Test("The raw generate endpoint rejects an out-of-range DRY or XTC value",
          arguments: [#""dryMultiplier": -1"#, #""xtcProbability": 2"#])
    func rawGenerateRejectsOutOfRangeAntiRepetition(_ field: String) async throws {
        let (app, engine) = try await app()
        try await post(app, "/v1/generate", #"{"prompt": "hi", \#(field)}"#) { #expect($0.status == .badRequest) }
        #expect(await engine.lastRequest == nil)
    }

    @Test("A speculative_lookup that is not a boolean is a 400 before a stream opens",
          arguments: ["/v1/chat/completions", "/v1/responses", "/v1/messages"])
    func nonBooleanSpeculativeLookupIsRejected(_ uri: String) async throws {
        let (app, engine) = try await app()
        try await post(app, uri, #"""
            {"messages": [{"role": "user", "content": "hi"}], "input": "hi", "speculative_lookup": "yes", "stream": true}
            """#) { #expect($0.status == .badRequest) }
        #expect(await engine.lastRequest == nil)
    }
}

@Suite("Chat completions reserve thinking beside the answer limit and report a truncated frame (#908)")
struct ThinkingAnswerBudgetRESTTests {
    let base = GenerationSettingsAPITests()

    @Test("Responses, Messages without a thinking block and the raw generate endpoints reserve thinking beside the answer limit; a Messages request with its own budget_tokens keeps Anthropic's total (#921)")
    func otherEndpointsReserveThinking() async throws {
        let (app, engine) = try await base.app()
        let reserve = GenerationRequest.defaultThinkingBudget + GenerationRequest.thinkingTransitionHeadroom
        let sent = { (uri: String, body: String) async throws -> GenerationRequest in
            try await base.post(app, uri, body) { #expect($0.status == .ok) }
            return try #require(await engine.lastRequest)
        }
        let responses = try await sent("/v1/responses", #"{"input": "hi", "max_output_tokens": 64}"#)
        #expect(responses.answerTokenLimit == 64 && responses.maxTokens == 64 + reserve)
        let budgeted = try await sent("/v1/responses", #"{"input": "hi", "max_output_tokens": 84, "thinking_budget": 10}"#)
        #expect(budgeted.answerTokenLimit == 84 && budgeted.maxTokens == 84 + 10 + GenerationRequest.thinkingTransitionHeadroom)

        let messages = try await sent("/v1/messages", #"{"model": "m", "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]}"#)
        #expect(messages.answerTokenLimit == 64 && messages.maxTokens == 64 + reserve)
        let anthropicBudget = try await sent("/v1/messages", #"{"model": "m", "max_tokens": 4096, "thinking": {"type": "enabled", "budget_tokens": 1024}, "messages": [{"role": "user", "content": "hi"}]}"#)
        #expect(anthropicBudget.answerTokenLimit == nil && anthropicBudget.maxTokens == 4096 && anthropicBudget.thinkingBudget == 1024)

        let raw = try await sent("/api/v1/generate", #"{"prompt": "hi", "maxTokens": 64}"#)
        #expect(raw.answerTokenLimit == 64 && raw.maxTokens == 64 + reserve)
    }

    @Test("Responses report reasoning_truncated in output_tokens_details only when the thinking budget ran out (#921)")
    func responsesReportTruncatedReasoning() async throws {
        let (app, engine) = try await base.app(reasoning: "thinking it over")
        let body = #"{"input": "hi", "max_output_tokens": 64}"#
        let details: @Sendable ([String: Any]) -> [String: Any]? = { ($0["usage"] as? [String: Any])?["output_tokens_details"] as? [String: Any] }
        try await base.post(app, "/v1/responses", body) { res in
            let plain = details(try base.object(res))
            #expect(plain?["reasoning_truncated"] == nil)
        }
        await engine.setMockReasoningTurn(ReasoningTurnRecord(thinkingTokens: 3, answerTokens: 7, hitTokenBudgetBeforeClose: true))
        try await base.post(app, "/v1/responses", body) { res in
            let usage = details(try base.object(res))
            #expect(usage?["reasoning_truncated"] as? Bool == true && usage?["reasoning_tokens"] as? Int == 3)
        }
    }

    @Test("Chat completions: max_tokens bounds the answer, the thinking budget and its transition are added to the engine's limit (#908)")
    func chatCompletionsReserveThinking() async throws {
        let (app, engine) = try await base.app()
        let sent = { (body: String) async throws -> GenerationRequest in
            try await base.post(app, "/v1/chat/completions", body) { #expect($0.status == .ok) }
            return try #require(await engine.lastRequest)
        }
        let plain = try await sent(#"{"messages": [{"role": "user", "content": "hi"}], "max_tokens": 64}"#)
        #expect(plain.answerTokenLimit == 64)
        #expect(plain.maxTokens == 64 + GenerationRequest.defaultThinkingBudget + GenerationRequest.thinkingTransitionHeadroom)
        #expect(plain.thinkingBudget == nil && plain.effectiveThinkingBudget == GenerationRequest.defaultThinkingBudget)

        let budgeted = try await sent(#"{"messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": 84, "thinking_budget": 10}"#)
        #expect(budgeted.answerTokenLimit == 84 && budgeted.maxTokens == 84 + 10 + 64 && budgeted.effectiveThinkingBudget == 10)

        let off = try await sent(#"{"messages": [{"role": "user", "content": "hi"}], "max_tokens": 64, "reasoning_effort": "none"}"#)
        #expect(off.answerTokenLimit == 64 && off.maxTokens == plain.maxTokens)
    }

    @Test("Chat completions report reasoning_truncated in completion_tokens_details only when the thinking budget ran out (#908)")
    func chatCompletionsReportTruncatedReasoning() async throws {
        let (app, engine) = try await base.app(reasoning: "thinking it over")
        let details: @Sendable ([String: Any]?) -> [String: Any]? = { $0?["completion_tokens_details"] as? [String: Any] }
        let body = #"{"messages": [{"role": "user", "content": "hi"}], "max_tokens": 64}"#
        let streamed = #"{"messages": [{"role": "user", "content": "hi"}], "max_tokens": 64, "stream": true, "stream_options": {"include_usage": true}}"#

        try await base.post(app, "/v1/chat/completions", body) { res in
            let usage = try base.object(res)["usage"] as? [String: Any]
            #expect(details(usage)?["reasoning_truncated"] == nil)
        }
        await engine.setMockReasoningTurn(ReasoningTurnRecord(thinkingTokens: 3, answerTokens: 7, hitTokenBudgetBeforeClose: true))
        try await base.post(app, "/v1/chat/completions", body) { res in
            let object = try base.object(res)
            let message = (object["choices"] as? [[String: Any]])?.first?["message"] as? [String: Any]
            #expect(message?["content"] as? String == "Mock response")
            let usage = details(object["usage"] as? [String: Any])
            #expect(usage?["reasoning_truncated"] as? Bool == true)
            #expect(usage?["reasoning_tokens"] as? Int == 3)
            #expect((object["usage"] as? [String: Any])?["completion_tokens"] as? Int == 10)
        }
        try await base.post(app, "/v1/chat/completions", streamed) { res in
            let usage = details(base.dataFrames(res).compactMap { $0["usage"] as? [String: Any] }.last)
            #expect(usage?["reasoning_truncated"] as? Bool == true)
        }
    }
}
