import ArgumentParser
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

@Suite("Evolve engine hooks: route rule paths, opt-in chat receipts, dry-run compose plan, and per-request seed (#976)", .serialized, .timeLimit(.minutes(2)))
struct EvolveHooksTests {
    static let gb: Int64 = 1_000_000_000

    static let multiPipelineYAML = """
        version: 2
        name: evolve-test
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
          triage:
            answer:
              routes:
                - when: { prompt_tokens: { over: 40 } }
                  model: specialist
                - model: chat
        """

    static let planYAML = """
        version: 2
        name: plan-test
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

    @Test("Rule path matches YAML path across ComposeProfileCatalog templates and named pipelines, and decodes cleanly when absent")
    func rulePathMatchesCatalogAndPipelines() async throws {
        var routedTemplates = 0
        for id in ComposeFile.bundled.keys.sorted() {
            let spec = try ComposeFile.load(id)
            for (pipelineName, view) in spec.views where !view.routes.isEmpty {
                routedTemplates += 1
                for (index, route) in view.routes.enumerated() {
                    #expect(route.rule == ComposeSpec.routeRulePath(pipeline: pipelineName, index: index))
                }
            }
        }
        #expect(routedTemplates > 0)

        let spec = try ComposeFile.parse(Self.multiPipelineYAML, file: "evolve.yaml")
        let (_, orchestrator, _) = try await Self.makeTinyServer()
        let server = try Self.routedServer(spec: spec, orchestrator: orchestrator)

        let longDefault = try await Self.post(server, uri: "/v1/pipeline", body: ["text": String(repeating: "a", count: 200), "task": "go", "seed": 7])
        #expect(longDefault.status == .ok)
        let defaultStage = try #require(try JSONDecoder().decode(PipelineResponse.self, from: longDefault.data).receipt.stages.last)
        #expect(defaultStage.route == 0 && defaultStage.rule == "pipeline.answer.routes[0]")

        let longNamed = try await Self.post(server, uri: "/v1/pipelines/triage", body: ["text": String(repeating: "b", count: 200), "task": "go", "seed": 7])
        #expect(longNamed.status == .ok)
        let triageFirst = try #require(try JSONDecoder().decode(PipelineResponse.self, from: longNamed.data).receipt.stages.last)
        #expect(triageFirst.route == 0 && triageFirst.rule == "pipelines.triage.answer.routes[0]")

        let shortNamed = try await Self.post(server, uri: "/v1/pipelines/triage", body: ["text": "hi", "task": "go", "seed": 7])
        #expect(shortNamed.status == .ok)
        let triageSecond = try #require(try JSONDecoder().decode(PipelineResponse.self, from: shortNamed.data).receipt.stages.last)
        #expect(triageSecond.route == 1 && triageSecond.rule == "pipelines.triage.answer.routes[1]")

        let legacyJSON = #"{"stage":"answer","model":"tiny-qwen3","ms":5,"tokens":12,"escalated":false,"route":0}"#
        let legacy = try JSONDecoder().decode(PipelineStageReceipt.self, from: Data(legacyJSON.utf8))
        #expect(legacy.route == 0 && legacy.rule == nil)
    }

    @Test("/v1/chat/completions with x-basalt-receipt: 1 returns basalt_receipt matching /v1/pipeline in JSON and streaming; omitted without header")
    func chatCompletionsOptInReceipt() async throws {
        let (_, _, server) = try await Self.makeTinyServer()
        let pipelineRes = try await Self.post(server, uri: "/v1/pipeline", body: ["text": "Hello", "task": "Reply.", "seed": 11])
        #expect(pipelineRes.status == .ok)
        let pipelineReceipt = try JSONDecoder().decode(PipelineResponse.self, from: pipelineRes.data).receipt

        let chatBody: [String: Any] = ["messages": [["role": "user", "content": "Hello"]], "max_tokens": 12, "temperature": 0.8, "seed": 11]
        let plain = try await Self.post(server, uri: "/v1/chat/completions", body: chatBody)
        #expect(plain.status == .ok)
        let plainJSON = try #require(JSONSerialization.jsonObject(with: plain.data) as? [String: Any])
        #expect(plainJSON["basalt_receipt"] == nil)

        let withHeader = try await Self.post(
            server, uri: "/v1/chat/completions", body: chatBody,
            extraHeaders: [HTTPField.Name("X-Basalt-Receipt")!: "1"]
        )
        #expect(withHeader.status == .ok)
        let decoded = try JSONDecoder().decode(OpenAIController.ChatCompletionResponse.self, from: withHeader.data)
        let chatReceipt = try #require(decoded.basaltReceipt)
        #expect(chatReceipt.stages.count == pipelineReceipt.stages.count)
        #expect(chatReceipt.stages.first?.stage == pipelineReceipt.stages.first?.stage)
        #expect(chatReceipt.stages.first?.model == pipelineReceipt.stages.first?.model)
        #expect(chatReceipt.stages.first?.tokens == decoded.usage.totalTokens)
        #expect(chatReceipt.system2Calls == pipelineReceipt.system2Calls)
        #expect(chatReceipt.escalated == pipelineReceipt.escalated)
        #expect(chatReceipt.answeredBy == pipelineReceipt.answeredBy)

        try await Self.verifyStreamingReceipts(server, baseBody: chatBody, expectedModel: pipelineReceipt.stages.first?.model)
    }

    @Test("POST /v1/compose/plan is a zero-network dry run handling budget_gb, unknown_sizes, assume_size_gb, and CLI --budget-gb")
    func composePlanDryRunAndBudgetOverride() async throws {
        let lookedUp = Mutex<[String]>([])
        let sizes = ComposeSpec.Sizes(
            bytes: { source in
                lookedUp.withLock { $0.append(source) }
                return source == "org/cached-chat" ? 6 * Self.gb : nil
            },
            onNeuralEngine: { _ in false }
        )
        let admission = ComposeAdmission(sizes: sizes) { (16 * Self.gb, .desktop) }
        var control = ComposeControl(
            status: { ComposeStatus(name: "plan-test", pipelines: ["default"], models: [], spentToday: 0) },
            apply: { _ throws(BasaltError) in ComposeDiff() }
        )
        control.plan = { request throws(BasaltError) in try await ComposeHost.plan(request, admission: admission) }
        let (_, _, server) = try await Self.makeTinyServer(compose: control)

        let unknownPlan = try await Self.plan(server, body: ["yaml": Self.planYAML])
        #expect(!unknownPlan.fits && unknownPlan.unknownSizes == ["coder"] && unknownPlan.refusal != nil && !unknownPlan.verdict.isEmpty)

        let fitsPlan = try await Self.plan(server, body: ["yaml": Self.planYAML, "assume_size_gb": ["org/uncached-coder": 4.0]])
        #expect(fitsPlan.fits && fitsPlan.unknownSizes.isEmpty && fitsPlan.refusal == nil)

        let tightPlan = try await Self.plan(server, body: [
            "yaml": Self.planYAML, "budget_gb": 8.0, "assume_size_gb": ["org/uncached-coder": 4.0],
        ])
        #expect(!tightPlan.fits && tightPlan.unknownSizes.isEmpty && tightPlan.refusal?.contains("10.0 GB") == true)

        let namedPlan = try await Self.plan(server, body: [
            "yaml": Self.planYAML, "budget_gb": 32.0, "assume_size_gb": ["coder": 12.0],
        ])
        #expect(namedPlan.fits && namedPlan.unknownSizes.isEmpty && namedPlan.refusal == nil)

        let badBudget = try await Self.post(server, uri: "/v1/compose/plan", body: ["yaml": Self.planYAML, "budget_gb": -2.0])
        #expect(badBudget.status == .badRequest)
        #expect(lookedUp.withLock { !$0.isEmpty })
        #expect(JSONNestingLimitMiddleware<BasicRequestContext>.bodyLimit(for: "/v1/compose/plan") == ComposeController.bodyLimit)

        let cliPlan = try ComposeCommand.Plan.parse(["document-qa", "--budget-gb", "16"])
        #expect(cliPlan.budgetGB == 16)
        #expect(throws: (any Error).self) { _ = try ComposeCommand.Plan.parse(["document-qa", "--budget-gb", "0"]) }

        let latencyPayload = ByteBuffer(bytes: try JSONSerialization.data(withJSONObject: [
            "yaml": Self.planYAML, "budget_gb": 16.0, "assume_size_gb": ["org/uncached-coder": 4.0],
        ]))
        let okCount = try await Application(router: server.makeRouter()).test(.router) { client in
            var passed = 0
            for _ in 0 ..< 100 {
                let status = try await client.execute(uri: "/v1/compose/plan", method: .post, headers: [.contentType: "application/json"], body: latencyPayload) { $0.status }
                if status == .ok { passed += 1 }
            }
            return passed
        }
        #expect(okCount == 100)
    }

    @Test("Per-request seed reproduces tokens at temperature 0.8, separates different seeds, disables batching, and isolates concurrent requests")
    func perRequestSeedReproducibilityAndIsolation() async throws {
        var seededReq = GenerationRequest(prompt: "hello", maxTokens: 16, temperature: 0.8)
        seededReq.seed = 42
        let unseededReq = GenerationRequest(prompt: "hello", maxTokens: 16, temperature: 0.8)
        let settings = GenerationPlan.Settings()
        let facts = GenerationPlan.Facts(promptTokens: 8)
        #expect(!GenerationPlan.make(seededReq, settings, facts).batchable)
        #expect(GenerationPlan.make(unseededReq, settings, facts).batchable)

        let (engine, orchestrator, server) = try await Self.makeTinyServer(batchSlots: 4, maxTokens: 20)
        let seed42First = try await Self.chatText(server, seed: 42)
        let seed42Second = try await Self.chatText(server, seed: 42)
        let seed99 = try await Self.chatText(server, seed: 99)
        #expect(!seed42First.isEmpty && seed42First == seed42Second && seed42First != seed99)

        try await Self.verifyPipelineAndConcurrentSeeds(server: server, engine: engine, orchestrator: orchestrator)

        let negSeed = try await Self.post(server, uri: "/v1/chat/completions", body: ["messages": [["role": "user", "content": "hi"]], "seed": -1])
        #expect(negSeed.status == .ok)
        let badSeed = try await Self.post(server, uri: "/v1/chat/completions", body: ["messages": [["role": "user", "content": "hi"]], "seed": "not-a-number"])
        #expect(badSeed.status == .badRequest)
    }
}

extension EvolveHooksTests {
    static func makeTinyServer(
        batchSlots: Int = 1,
        maxTokens: Int = 20,
        pipelines: PipelineRegistry? = nil,
        compose: ComposeControl? = nil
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
        var server = RESTServer(orchestrator: orchestrator, config: try ServerConfig(modelPath: "org/tiny-qwen3"))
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

    static func plan(_ server: RESTServer, body: [String: Any]) async throws -> ComposePlanResponse {
        let res = try await Self.post(server, uri: "/v1/compose/plan", body: body)
        #expect(res.status == .ok)
        return try JSONDecoder().decode(ComposePlanResponse.self, from: res.data)
    }

    static func chatText(_ server: RESTServer, seed: UInt64) async throws -> String {
        let res = try await Self.post(server, uri: "/v1/chat/completions", body: [
            "messages": [["role": "user", "content": "Evolve seed test prompt"]],
            "max_tokens": 20, "temperature": 0.8, "seed": seed,
        ])
        #expect(res.status == .ok)
        let decoded = try JSONDecoder().decode(OpenAIController.ChatCompletionResponse.self, from: res.data)
        return decoded.choices.first?.message.content?.textValue ?? ""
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

    static func verifyStreamingReceipts(_ server: RESTServer, baseBody: [String: Any], expectedModel: String?) async throws {
        var streamBody = baseBody
        streamBody["stream"] = true
        let plainStream = try await Self.post(server, uri: "/v1/chat/completions", body: streamBody)
        #expect(plainStream.status == .ok)
        #expect(!String(decoding: plainStream.data, as: UTF8.self).contains("basalt_receipt"))

        let optInStream = try await Self.post(
            server, uri: "/v1/chat/completions", body: streamBody,
            extraHeaders: [HTTPField.Name("x-basalt-receipt")!: "1"]
        )
        #expect(optInStream.status == .ok)
        let chunks = try Self.parseSSEChunks(optInStream.data)
        #expect(chunks.dropLast().allSatisfy { $0.basaltReceipt == nil })
        let finalReceipt = try #require(chunks.last?.basaltReceipt)
        #expect(finalReceipt.stages.first?.stage == .answer && finalReceipt.stages.first?.model == expectedModel && finalReceipt.system2Calls == 1)

        streamBody["stream_options"] = ["include_usage": true]
        let usageStream = try await Self.post(
            server, uri: "/v1/chat/completions", body: streamBody,
            extraHeaders: [HTTPField.Name("x-basalt-receipt")!: "1"]
        )
        #expect(usageStream.status == .ok)
        let usageChunks = try Self.parseSSEChunks(usageStream.data)
        #expect(usageChunks.dropLast().allSatisfy { $0.basaltReceipt == nil })
        #expect(usageChunks.last?.usage != nil && usageChunks.last?.basaltReceipt?.system2Calls == 1)
    }

    static func verifyPipelineAndConcurrentSeeds(
        server: RESTServer,
        engine: MLXInferenceEngine,
        orchestrator: ModelOrchestratorActor<MLXInferenceEngine>
    ) async throws {
        let pipe42A = try await Self.post(server, uri: "/v1/pipeline", body: ["text": "Seed pipeline test", "task": "Continue.", "seed": 42])
        let pipe42B = try await Self.post(server, uri: "/v1/pipeline", body: ["text": "Seed pipeline test", "task": "Continue.", "seed": 42])
        let pipe99 = try await Self.post(server, uri: "/v1/pipeline", body: ["text": "Seed pipeline test", "task": "Continue.", "seed": 99])
        #expect(pipe42A.status == .ok && pipe42B.status == .ok && pipe99.status == .ok)
        let pipeText42A = try JSONDecoder().decode(PipelineResponse.self, from: pipe42A.data).system2?.text
        let pipeText42B = try JSONDecoder().decode(PipelineResponse.self, from: pipe42B.data).system2?.text
        let pipeText99 = try JSONDecoder().decode(PipelineResponse.self, from: pipe99.data).system2?.text
        #expect(pipeText42A != nil && pipeText42A == pipeText42B && pipeText42A != pipeText99)

        let solo42 = try await Self.seededText(orchestrator, seed: 42)
        let solo99 = try await Self.seededText(orchestrator, seed: 99)
        #expect(solo42 != solo99)
        let concurrent = try await withThrowingTaskGroup(of: (Int, UInt64, String).self) { group in
            for (idx, seed) in [(0, UInt64(42)), (1, UInt64(99)), (2, UInt64(42)), (3, UInt64(99))] {
                group.addTask { (idx, seed, try await Self.seededText(orchestrator, seed: seed)) }
            }
            var out: [(Int, UInt64, String)] = []
            for try await item in group { out.append(item) }
            return out
        }
        for (_, seed, text) in concurrent {
            #expect(text == (seed == 42 ? solo42 : solo99))
        }
        #expect(await engine.batchedRows == 0)
    }

    static func seededText(_ orchestrator: ModelOrchestratorActor<MLXInferenceEngine>, seed: UInt64) async throws -> String {
        var req = GenerationRequest(
            prompt: "Concurrent seed isolation test", maxTokens: 20, temperature: 0.8,
            messages: [ChatMessageInput(role: .user, text: "Concurrent seed isolation test")]
        )
        req.seed = seed
        return try await orchestrator.generate(request: req).generatedText
    }
}
