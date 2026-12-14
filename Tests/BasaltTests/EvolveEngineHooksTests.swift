import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import MLXLMCommon
import NIOCore
import Synchronization
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

@Suite("Evolve engine hooks: receipts, dry-run compose plan security, and per-request seed (#976)", .serialized, .timeLimit(.minutes(2)))
struct EvolveEngineHooksTests {
    static let gb: Int64 = 1_000_000_000

    static let routedYAML = """
        version: 2
        name: evolve-hooks
        models:
          chat:
            source: org/tiny-qwen3
          specialist:
            source: org/tiny-specialist
        pipeline:
          answer:
            routes:
              - when: { prompt_tokens: { over: 40 } }
                model: specialist
              - model: chat
        pipelines:
          review:
            answer:
              routes:
                - when: { prompt_tokens: { over: 40 } }
                  model: specialist
                - model: chat
        """

    static let planYAML = """
        version: 2
        name: plan-security
        models:
          chat:
            source: org/cached-chat
          coder:
            source: org/uncached-coder
            keep: on-demand
            idle_unload: 2m
        pipeline:
          answer:
            routes:
              - when: { prompt_tokens: { over: 4096 } }
                model: coder
              - model: chat
        """

    @Test("Rule paths populate in receipts across default and named pipelines while preserving legacy JSON compatibility")
    func rulePathsAndReceiptSerialization() async throws {
        let spec = try ComposeFile.parse(Self.routedYAML, file: "evolve-hooks.yaml")
        let (_, orchestrator, _) = try await Self.makeTinyServer()
        let server = try Self.routedServer(spec: spec, orchestrator: orchestrator)

        let defaultHit = try await Self.post(server, uri: "/v1/pipeline", body: ["text": String(repeating: "x", count: 200), "task": "go", "seed": 5])
        #expect(defaultHit.status == .ok)
        let defaultReceipt = try JSONDecoder().decode(PipelineResponse.self, from: defaultHit.data).receipt
        let defaultStage = try #require(defaultReceipt.stages.last)
        #expect(defaultStage.route == 0)
        #expect(defaultStage.rule == "pipeline.answer.routes[0]")

        let namedFallback = try await Self.post(server, uri: "/v1/pipelines/review", body: ["text": "ok", "task": "go", "seed": 5])
        #expect(namedFallback.status == .ok)
        let namedReceipt = try JSONDecoder().decode(PipelineResponse.self, from: namedFallback.data).receipt
        let namedStage = try #require(namedReceipt.stages.last)
        #expect(namedStage.route == 1)
        #expect(namedStage.rule == "pipelines.review.answer.routes[1]")

        let jsonObject = try #require(JSONSerialization.jsonObject(with: namedHitJSON(namedReceipt)) as? [String: Any])
        let stages = try #require(jsonObject["stages"] as? [[String: Any]])
        #expect(stages.last?["rule"] as? String == "pipelines.review.answer.routes[1]")
        #expect(stages.last?["route"] as? Int == 1)

        let withoutRule = PipelineStageReceipt(stage: .answer, model: "tiny-qwen3", ms: 4, tokens: 8)
        let encoded = try JSONEncoder().encode(withoutRule)
        let raw = try #require(JSONSerialization.jsonObject(with: encoded) as? [String: Any])
        #expect(raw["rule"] == nil)
        let decoded = try JSONDecoder().decode(PipelineStageReceipt.self, from: encoded)
        #expect(decoded.rule == nil)
    }

    @Test("Opt-in x-basalt-receipt header controls basalt_receipt emission without altering OpenAI JSON when omitted or disabled")
    func optInChatReceiptHeaderParity() async throws {
        let (_, _, server) = try await Self.makeTinyServer()
        let chatBody: [String: Any] = ["messages": [["role": "user", "content": "Hello"]], "max_tokens": 12, "temperature": 0.8, "seed": 17]

        let omitted = try await Self.post(server, uri: "/v1/chat/completions", body: chatBody)
        let disabled = try await Self.post(
            server, uri: "/v1/chat/completions", body: chatBody,
            extraHeaders: [HTTPField.Name("x-basalt-receipt")!: "0"]
        )
        #expect(omitted.status == .ok && disabled.status == .ok)
        let omittedObj = try #require(JSONSerialization.jsonObject(with: omitted.data) as? [String: Any])
        let disabledObj = try #require(JSONSerialization.jsonObject(with: disabled.data) as? [String: Any])
        #expect(omittedObj["basalt_receipt"] == nil && disabledObj["basalt_receipt"] == nil)
        #expect(Set(omittedObj.keys) == Set(disabledObj.keys))

        let enabled = try await Self.post(
            server, uri: "/v1/chat/completions", body: chatBody,
            extraHeaders: [HTTPField.Name("x-basalt-receipt")!: "1"]
        )
        #expect(enabled.status == .ok)
        let decoded = try JSONDecoder().decode(OpenAIController.ChatCompletionResponse.self, from: enabled.data)
        let receipt = try #require(decoded.basaltReceipt)
        #expect(receipt.system2Calls == 1 && receipt.stages.count == 1)
        #expect(receipt.stages.first?.stage == .answer)
        #expect(receipt.stages.first?.tokens == decoded.usage.totalTokens)

        var streamBody = chatBody
        streamBody["stream"] = true
        let disabledStream = try await Self.post(
            server, uri: "/v1/chat/completions", body: streamBody,
            extraHeaders: [HTTPField.Name("x-basalt-receipt")!: "0"]
        )
        #expect(disabledStream.status == .ok)
        #expect(!String(decoding: disabledStream.data, as: UTF8.self).contains("basalt_receipt"))

        let enabledStream = try await Self.post(
            server, uri: "/v1/chat/completions", body: streamBody,
            extraHeaders: [HTTPField.Name("X-Basalt-Receipt")!: " 1 "]
        )
        #expect(enabledStream.status == .ok)
        let chunks = try Self.parseSSEChunks(enabledStream.data)
        #expect(chunks.dropLast().allSatisfy { $0.basaltReceipt == nil })
        #expect(chunks.last?.basaltReceipt?.system2Calls == 1)
        #expect(chunks.last?.basaltReceipt?.stages.first?.model == "tiny-qwen3")

        let writer = SSEFastWriter(id: "chatcmpl-fixed", created: 1_700_000_000, model: "tiny-qwen3")
        #expect(writer.finish("stop", receipt: nil) == writer.finish("stop"))
    }

    @Test("POST /v1/compose/plan enforces admin virtual-key 403, oversized body 413, and zero apply mutations")
    func composePlanAuthAndSizeLimits() async throws {
        let applyCalls = CallCounter()
        let planCalls = CallCounter()
        let control = Self.makePlanControl(applyCalls: applyCalls, planCalls: planCalls)
        let authConfig = try ServerConfig(
            modelPath: "org/tiny-qwen3",
            apiKey: "master-secret-key",
            access: .init(virtualKeys: [VirtualKey(key: "vk-non-admin-key", id: "tenant-1")])
        )
        let (_, _, server) = try await Self.makeTinyServer(compose: control, config: authConfig)
        let validBody: [String: Any] = ["yaml": Self.planYAML, "budget_gb": 16.0, "assume_size_gb": ["org/uncached-coder": 4.0]]

        let unauth = try await Self.post(server, uri: "/v1/compose/plan", body: validBody)
        #expect(unauth.status == .unauthorized)

        let virtualDenied = try await Self.post(
            server, uri: "/v1/compose/plan", body: validBody,
            extraHeaders: [.authorization: "Bearer vk-non-admin-key"]
        )
        #expect(virtualDenied.status == .forbidden)
        #expect(planCalls.value == 0)

        let masterOK = try await Self.post(
            server, uri: "/v1/compose/plan", body: validBody,
            extraHeaders: [.authorization: "Bearer master-secret-key"]
        )
        #expect(masterOK.status == .ok)
        let decoded = try JSONDecoder().decode(ComposePlanResponse.self, from: masterOK.data)
        #expect(decoded.fits && decoded.unknownSizes.isEmpty && decoded.refusal == nil)

        let oversizedBody = ByteBuffer(bytes: try JSONSerialization.data(withJSONObject: [
            "yaml": String(repeating: "a", count: ComposeController.bodyLimit + 4096),
        ]))
        let tooLargeStatus = try await Self.postRaw(
            server, uri: "/v1/compose/plan", payload: oversizedBody,
            extraHeaders: [.authorization: "Bearer master-secret-key"]
        )
        #expect(tooLargeStatus == .contentTooLarge)
        #expect(JSONNestingLimitMiddleware<BasicRequestContext>.bodyLimit(for: "/v1/compose/plan") == ComposeController.bodyLimit)

        let badAssume = try await Self.post(
            server, uri: "/v1/compose/plan",
            body: ["yaml": Self.planYAML, "assume_size_gb": ["coder": 0.0]],
            extraHeaders: [.authorization: "Bearer master-secret-key"]
        )
        #expect(badAssume.status == .badRequest)
        #expect(applyCalls.value == 0)
    }

    @Test("Dry-run compose plan agrees with ComposeSpec.plan across bundled catalog profiles at 16 GB and 24 GB")
    func composePlanCatalogTierParity() throws {
        try Self.verifyCatalogDryRunParity(budgetGBs: [16.0, 24.0])
    }

    @Test("Per-request seed reproduces tokens at temperature 0.8, disables batching, and isolates concurrent tasks")
    func perRequestSeedDeterminismAndIsolation() async throws {
        var seeded = GenerationRequest(prompt: "seed-test", maxTokens: 16, temperature: 0.8)
        seeded.seed = 123
        let unseeded = GenerationRequest(prompt: "seed-test", maxTokens: 16, temperature: 0.8)
        #expect(!GenerationPlan.make(seeded, .init(), .init(promptTokens: 8)).batchable)
        #expect(GenerationPlan.make(unseeded, .init(), .init(promptTokens: 8)).batchable)

        let (engine, orchestrator, server) = try await Self.makeTinyServer(batchSlots: 4, maxTokens: 18)
        let first123 = try await Self.chatText(server, seed: 123)
        let second123 = try await Self.chatText(server, seed: 123)
        let first456 = try await Self.chatText(server, seed: 456)
        #expect(!first123.isEmpty && first123 == second123 && first123 != first456)

        let results = try await withThrowingTaskGroup(of: (UInt64, String).self) { group in
            for seed in [UInt64(123), 456, 123, 456] {
                group.addTask { (seed, try await Self.seededText(orchestrator, seed: seed)) }
            }
            var pairs: [(UInt64, String)] = []
            for try await pair in group { pairs.append(pair) }
            return pairs
        }
        let expected123 = try await Self.seededText(orchestrator, seed: 123)
        let expected456 = try await Self.seededText(orchestrator, seed: 456)
        #expect(expected123 != expected456)
        for (seed, text) in results {
            #expect(text == (seed == 123 ? expected123 : expected456))
        }
        #expect(await engine.batchedRows == 0)

        let negativeSeed = try await Self.post(server, uri: "/v1/chat/completions", body: [
            "messages": [["role": "user", "content": "hi"]], "seed": -1,
        ])
        #expect(negativeSeed.status == .ok)
    }
}

extension EvolveEngineHooksTests {
    final class CallCounter: Sendable {
        private let storage = Mutex<Int>(0)
        var value: Int { storage.withLock { $0 } }
        func increment() { storage.withLock { $0 += 1 } }
    }

    static func makePlanControl(applyCalls: CallCounter, planCalls: CallCounter) -> ComposeControl {
        let sizes = ComposeSpec.Sizes(
            bytes: { $0 == "org/cached-chat" ? 6 * Self.gb : nil },
            onNeuralEngine: { _ in false }
        )
        let admission = ComposeAdmission(sizes: sizes) { (16 * Self.gb, .desktop) }
        var control = ComposeControl(
            status: { ComposeStatus(name: "plan-security", pipelines: ["default"], models: [], spentToday: 0) },
            apply: { _ throws(BasaltError) in
                applyCalls.increment()
                return ComposeDiff()
            }
        )
        control.plan = { (request: ComposePlanRequest) throws(BasaltError) in
            planCalls.increment()
            return try await ComposeHost.plan(request, admission: admission)
        }
        return control
    }

    func namedHitJSON(_ receipt: PipelineReceipt) throws -> Data {
        try JSONEncoder().encode(receipt)
    }

    static func makeTinyServer(
        batchSlots: Int = 1,
        maxTokens: Int = 20,
        pipelines: PipelineRegistry? = nil,
        compose: ComposeControl? = nil,
        config: ServerConfig? = nil
    ) async throws -> (MLXInferenceEngine, ModelOrchestratorActor<MLXInferenceEngine>, RESTServer) {
        let model = try TinyModel.make(.qwen3)
        let engine = MLXInferenceEngine(EngineConfiguration(batchSlots: batchSlots))
        await engine.attach(
            ModelContainer(context: ModelContext(
                configuration: ModelConfiguration(id: "tiny-qwen3"),
                model: model,
                processor: ByteInputProcessor(),
                tokenizer: ByteTokenizer()
            )),
            modelDescription: "tiny-qwen3"
        )
        let orchestrator = ModelOrchestratorActor(
            engine: engine, maxTokens: maxTokens,
            telemetry: TelemetryTracker(), gate: GenerationGate(maxConcurrent: max(1, batchSlots))
        )
        await orchestrator.setModelId("tiny-qwen3")
        let serverConfig = try config ?? ServerConfig(modelPath: "org/tiny-qwen3")
        var server = RESTServer(orchestrator: orchestrator, config: serverConfig)
        if pipelines != nil || compose != nil { server = server.withPipelines(pipelines, compose: compose) }
        return (engine, orchestrator, server)
    }

    static func routedServer(spec: ComposeSpec, orchestrator: any ModelOrchestrating) throws -> RESTServer {
        let local = LocalAnswer(orchestrator)
        var systems: [String: PipelineSystem] = [:]
        for (name, view) in spec.views {
            var stages = PipelineStages()
            stages.answers = AnswerRouter(
                routes: view.routes,
                targets: ["chat": local, "specialist": local],
                fallback: local,
                pipelineName: name
            )
            systems[name] = PipelineSystem(decisions: nil, stages: stages)
        }
        return RESTServer(orchestrator: orchestrator, config: try ServerConfig(modelPath: "org/tiny-qwen3"))
            .withPipelines(PipelineRegistry(systems), compose: nil)
    }

    static func post(
        _ server: RESTServer,
        uri: String,
        body: [String: Any],
        extraHeaders: HTTPFields = [:]
    ) async throws -> (status: HTTPResponse.Status, data: Data) {
        var headers: HTTPFields = [.contentType: "application/json"]
        for field in extraHeaders { headers.append(field) }
        let requestHeaders = headers
        let payload = ByteBuffer(bytes: try JSONSerialization.data(withJSONObject: body))
        return try await Application(router: server.makeRouter()).test(.router) { client in
            try await client.execute(uri: uri, method: .post, headers: requestHeaders, body: payload) { response in
                (response.status, Data(buffer: response.body))
            }
        }
    }

    static func postRaw(
        _ server: RESTServer,
        uri: String,
        payload: ByteBuffer,
        extraHeaders: HTTPFields = [:]
    ) async throws -> HTTPResponse.Status {
        var headers: HTTPFields = [.contentType: "application/json"]
        for field in extraHeaders { headers.append(field) }
        let requestHeaders = headers
        return try await Application(router: server.makeRouter()).test(.router) { client in
            try await client.execute(uri: uri, method: .post, headers: requestHeaders, body: payload) { $0.status }
        }
    }

    static func verifyCatalogDryRunParity(budgetGBs: [Double]) throws {
        let fixedSizes = ComposeSpec.Sizes(bytes: { _ in 4 * Self.gb }, onNeuralEngine: { _ in false })
        for id in ComposeFile.bundled.keys.sorted().prefix(12) {
            let spec = try ComposeFile.load(id)
            for gb in budgetGBs {
                let budgetBytes = try ComposeSpec.bytes(fromGB: gb, field: "budget_gb")
                let (verdict, unknown) = spec.plan(fixedSizes, budgetBytes: budgetBytes, power: .desktop)
                let dryRun = try spec.dryRunPlan(sizes: fixedSizes, defaultBudgetBytes: 64 * Self.gb, power: .desktop, budgetGB: gb)
                #expect(dryRun.fits == (verdict.refusal == nil && unknown.isEmpty))
                #expect(dryRun.unknownSizes == unknown)
            }
        }
    }

    static func chatText(_ server: RESTServer, seed: UInt64) async throws -> String {
        let res = try await Self.post(server, uri: "/v1/chat/completions", body: [
            "messages": [["role": "user", "content": "Seed determinism prompt"]],
            "max_tokens": 18, "temperature": 0.8, "seed": seed,
        ])
        #expect(res.status == .ok)
        let decoded = try JSONDecoder().decode(OpenAIController.ChatCompletionResponse.self, from: res.data)
        return decoded.choices.first?.message.content?.textValue ?? ""
    }

    static func seededText(_ orchestrator: ModelOrchestratorActor<MLXInferenceEngine>, seed: UInt64) async throws -> String {
        var req = GenerationRequest(
            prompt: "Concurrent seed prompt", maxTokens: 18, temperature: 0.8,
            messages: [ChatMessageInput(role: .user, text: "Concurrent seed prompt")]
        )
        req.seed = seed
        return try await orchestrator.generate(request: req).generatedText
    }

    static func parseSSEChunks(_ data: Data) throws -> [OpenAIController.ChatCompletionChunk] {
        let text = String(decoding: data, as: UTF8.self)
        var chunks: [OpenAIController.ChatCompletionChunk] = []
        for line in text.split(separator: "\n") where line.hasPrefix("data: ") {
            let payload = String(line.dropFirst(6))
            if payload == "[DONE]" { continue }
            chunks.append(try JSONDecoder().decode(OpenAIController.ChatCompletionChunk.self, from: Data(payload.utf8)))
        }
        return chunks
    }
}
