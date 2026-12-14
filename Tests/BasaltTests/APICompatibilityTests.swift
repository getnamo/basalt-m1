import Testing
import Foundation
import Hummingbird
import HummingbirdTesting
import NIOCore
import HTTPTypes
@testable import BasaltCore
@testable import BasaltServer
@testable import BasaltCLI

@Suite("API compatibility lessons from jesdga95/basalt: over-context max_tokens, unknown model names and side requests (#959)")
struct APICompatibilityTests {
    private typealias App = Application<RouterResponder<BasicRequestContext>>

    private static func app(_ orchestrator: ModelOrchestratorActor<MockInferenceEngine>) throws -> App {
        Application(router: RESTServer(orchestrator: orchestrator, config: try ServerConfig(modelPath: "org/mock-model")).makeRouter())
    }

    private static func mockServer(loaded: Bool, pinned: Bool = false) async throws -> (App, MockInferenceEngine) {
        let engine = MockInferenceEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine, maxTokens: 65_536, telemetry: TelemetryTracker())
        await orchestrator.setFreeMemoryProbe { 64 << 30 }
        await orchestrator.setPinsModel(pinned)
        if loaded { try await orchestrator.loadModel(path: "mock") }
        return (try app(orchestrator), engine)
    }

    private static func post(_ app: App, _ uri: String, _ body: String, headers: HTTPFields = [:]) async throws -> (HTTPResponse.Status, [String: Any]) {
        var jsonHeaders = headers
        jsonHeaders[.contentType] = "application/json"
        let fields = jsonHeaders
        let (status, text) = try await app.test(.router) { client in
            try await client.execute(uri: uri, method: .post, headers: fields, body: ByteBuffer(string: body)) { ($0.status, String(buffer: $0.body)) }
        }
        let json = try? JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any]
        return (status, json ?? [:])
    }

    private static func errorMessage(_ body: [String: Any]) -> String? {
        (body["error"] as? [String: Any])?["message"] as? String
    }

    @Test("A max_tokens past the 131 072 ceiling and the KV room is clamped to the room, not refused",
          arguments: ["/v1/chat/completions", "/v1/messages"])
    func overContextMaxTokensIsClamped(uri: String) async throws {
        let budget = 7 * MemoryCapTests.gib
        let (orchestrator, engine, dir) = try await MemoryCapTests.orchestrator(kvBudget: budget, promptTokens: 40_000)
        defer { try? FileManager.default.removeItem(at: dir) }
        let body = #"{"model": "local", "max_tokens": 1000000, "messages": [{"role": "user", "content": "long"}]}"#
        let (status, _) = try await Self.post(try Self.app(orchestrator), uri, body)
        #expect(status == .ok)
        let fitting = Int(budget / MemoryCapTests.bytesPerToken)
        #expect(await engine.getLastRequest()?.maxTokens == fitting - 40_000)
        #expect(await engine.getLastRequest()?.answerTokenLimit != nil)
    }

    @Test("A prompt that alone leaves no room is refused: /v1/messages with Anthropic's 400 wording, streamed or not",
          arguments: [false, true])
    func promptTooLongUsesAnthropicWording(stream: Bool) async throws {
        let (orchestrator, engine, dir) = try await MemoryCapTests.orchestrator(kvBudget: MemoryCapTests.gib, promptTokens: 40_000)
        defer { try? FileManager.default.removeItem(at: dir) }
        let body = #"{"max_tokens": 16, "stream": \#(stream), "messages": [{"role": "user", "content": "long"}]}"#
        let (status, envelope) = try await Self.post(try Self.app(orchestrator), "/v1/messages", body)
        let fitting = Int(MemoryCapTests.gib / MemoryCapTests.bytesPerToken)
        #expect(status == .badRequest)
        #expect((envelope["error"] as? [String: Any])?["type"] as? String == "invalid_request_error")
        #expect(Self.errorMessage(envelope) == "prompt is too long: 40001 tokens > \(fitting) maximum")
        #expect(await engine.getRequests().isEmpty)
    }

    @Test("On the OpenAI endpoint the same prompt keeps its 413 and basalt's own message", arguments: [false, true])
    func promptTooLongKeeps413OnOpenAI(stream: Bool) async throws {
        let (orchestrator, _, dir) = try await MemoryCapTests.orchestrator(kvBudget: MemoryCapTests.gib, promptTokens: 40_000)
        defer { try? FileManager.default.removeItem(at: dir) }
        let body = #"{"max_tokens": 16, "stream": \#(stream), "messages": [{"role": "user", "content": "long"}]}"#
        let (status, envelope) = try await Self.post(try Self.app(orchestrator), "/v1/chat/completions", body)
        #expect(status.code == 413)
        #expect(Self.errorMessage(envelope)?.hasPrefix("Context too long") == true)
    }

    @Test("With a model loaded, a request naming another model is served by the loaded one: no 404 and no switch",
          arguments: ["/v1/chat/completions", "/v1/messages"])
    func unknownModelServedByLoadedModel(uri: String) async throws {
        let (app, engine) = try await Self.mockServer(loaded: true)
        let body = #"{"model": "someone-else/unknown-model", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]}"#
        let (status, _) = try await Self.post(app, uri, body)
        #expect(status == .ok)
        #expect(await engine.loadCount == 1)
        #expect(await engine.getRequests().count == 1)
    }

    struct Unloaded: Sendable, CustomTestStringConvertible {
        let name: String
        let prompt: String
        let serviceHeader: Bool
        let pinned: Bool
        let switches: Bool

        var testDescription: String { name }
    }

    @Test("With no model loaded, only a plain unpinned request tries to load the named model (404 when not cached); side requests and --pin-model never do",
          arguments: [
            Unloaded(name: "plain request", prompt: "hi", serviceHeader: false, pinned: false, switches: true),
            Unloaded(name: "title prompt", prompt: "Generate a title for this conversation", serviceHeader: false, pinned: false, switches: false),
            Unloaded(name: "x-service-request header", prompt: "hi", serviceHeader: true, pinned: false, switches: false),
            Unloaded(name: "--pin-model", prompt: "hi", serviceHeader: false, pinned: true, switches: false),
          ])
    func unloadedServerSwitchRule(scenario: Unloaded) async throws {
        let (app, engine) = try await Self.mockServer(loaded: false, pinned: scenario.pinned)
        let model = "basalt-tests/not-cached-\(UUID().uuidString)"
        let body = #"{"model": "\#(model)", "max_tokens": 16, "messages": [{"role": "user", "content": "\#(scenario.prompt)"}]}"#
        let headers: HTTPFields = scenario.serviceHeader ? [HTTPField.Name("x-service-request")!: "true"] : [:]
        let (status, _) = try await Self.post(app, "/v1/chat/completions", body, headers: headers)
        if scenario.switches {
            #expect(status == .notFound)
            #expect(await engine.getLastRequest() == nil)
        } else {
            #expect(status.code == BasaltError.inferenceHardwareFailure(reason: "").httpStatus, "the mock engine refuses while unloaded")
            #expect(await engine.getLastRequest() != nil)
        }
        #expect(await engine.loadCount == 0)
    }

    @Test("--pin-model is off unless given")
    func pinModelFlag() throws {
        #expect(try ServeCommand.parse([]).pinModel == false)
        #expect(try ServeCommand.parse(["--pin-model"]).pinModel)
    }
}
