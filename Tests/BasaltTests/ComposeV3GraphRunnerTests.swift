import Testing
import Foundation
import Hummingbird
import HummingbirdTesting
import NIOCore
import MLXLMCommon
@testable import BasaltCore
@testable import BasaltCloud
@testable import BasaltCLI
@testable import BasaltHarness
@testable import BasaltInference
@testable import BasaltServer

private actor StepCounter {
    var count = 0
    func next() -> Int {
        count += 1
        return count
    }
    func current() -> Int { count }
}

@Suite("Compose v3 GraphRunner (P1-P2): TinyModel engine, 7 step types, parallel/GPU gate, HITL, memory, nested graphs, and v2 receipt equivalence (#898)", .serialized, .timeLimit(.minutes(2)))
struct ComposeV3GraphRunnerTests {
    static func tinyRuntime(family: TinyModel.Family = .qwen3Small) async throws -> (MLXInferenceEngine, ModelOrchestratorActor<MLXInferenceEngine>, ReadoutDecisionEngine) {
        let engine = MLXInferenceEngine(EngineConfiguration(promptCacheBytes: 0))
        await engine.attach(ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: "tiny-\(family.rawValue)"),
            model: try TinyModel.make(family),
            processor: ByteInputProcessor(),
            tokenizer: ASCIITokenizer()
        )))
        let orchestrator = ModelOrchestratorActor(engine: engine, maxTokens: 128, telemetry: TelemetryTracker())
        let decider = ReadoutDecisionEngine(engine: engine, modelID: "tiny-readout", readout: .uncalibrated)
        return (engine, orchestrator, decider)
    }

    @Test("P1 Gate: TinyModel real engine runs decide -> model graph end-to-end through /v1/pipeline")
    func tinyModelRealEngineGraph() async throws {
        let (_, chat, decider) = try await Self.tinyRuntime()
        var decideStep = GraphStepSpec(id: "route", type: .decide)
        decideStep.cascade = ["chat"]
        decideStep.inputs = ["state": .string("$input.text"), "questions": .string("$input.questions")]
        var answerStep = GraphStepSpec(id: "answer", type: .model)
        answerStep.needs = ["route"]
        answerStep.model = "chat"
        answerStep.maxTokens = 6
        answerStep.temperature = 0
        answerStep.inputs = ["prompt": .string("Decided: {{route}}\nInput: {{$input.text}}")]
        let graph = ComposeGraphSpec(budget: GraphBudgetSpec(maxModelCalls: 4), steps: [decideStep, answerStep], output: "answer")
        let runtime = GraphRuntimeSystem(name: "default", spec: graph, targets: ["chat": LocalAnswer(chat)], deciders: ["route": decider])
        let registry = PipelineRegistry(["default": PipelineSystem(decisions: decider, stages: PipelineStages(), graph: runtime)])
        let server = RESTServer(orchestrator: chat, config: try ServerConfig(modelPath: "tiny-qwen3")).withPipelines(registry, compose: nil)
        let body: [String: Any] = [
            "text": "The car is red.",
            "questions": ["color": ["type": "choice", "instructions": "Which color?", "criteria": ["red": "Red.", "blue": "Blue."]]],
        ]
        let payload = try JSONSerialization.data(withJSONObject: body)
        let response = try await Application(router: server.makeRouter()).test(.router) { client in
            try await client.execute(uri: "/v1/pipeline", method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(bytes: payload)) { res in
                #expect(res.status == .ok)
                return try JSONDecoder().decode(GraphRunResponse.self, from: Data(buffer: res.body))
            }
        }
        #expect(!response.cancelled)
        #expect(response.steps.map(\.id) == ["route", "answer"])
        #expect(response.steps.map(\.status) == [.ok, .ok])
        #expect(response.output?.text?.isEmpty == false)
    }

    @Test("P1: Cloud retries once; local failure skips retries and activates fallback; out: json parses fields")
    func retriesFallbacksAndJSON() async throws {
        let (_, chat) = try await PipelineAPITests.chat { "out:\($0.prompt)" }
        let attempts = StepCounter()
        struct FlakyCloud: AnswerTarget {
            let isCloud = true
            let attempts: StepCounter
            func answer(_ request: GenerationRequest) async throws(BasaltError) -> AnswerReply {
                let n = await attempts.next()
                if n == 1 { throw .rateLimitExceeded(retryAfter: "0") }
                return AnswerReply(text: #"{"summary":"ok","count":2}"#, model: "cloud-json", tokens: 5, cost: 0.01)
            }
        }
        struct BrokenLocal: AnswerTarget {
            func answer(_ request: GenerationRequest) async throws(BasaltError) -> AnswerReply {
                throw .modelInferenceError(details: "bad local")
            }
        }
        var s0 = GraphStepSpec(id: "cloud_step", type: .model)
        (s0.model, s0.out, s0.retry, s0.inputs) = ("cloud", .json, GraphRetrySpec(max: 1), ["prompt": .string("{{$input.text}}")])
        var s1 = GraphStepSpec(id: "bad_local", type: .model)
        (s1.model, s1.retry, s1.onError, s1.inputs) = ("bad", GraphRetrySpec(max: 2), .fallback("safe"), ["prompt": .string("{{$input.text}}")])
        var s2 = GraphStepSpec(id: "safe", type: .model)
        (s2.model, s2.inputs) = ("chat", ["prompt": .string("fallback answer")])
        var s3 = GraphStepSpec(id: "join", type: .model)
        (s3.needs, s3.model, s3.inputs) = (["cloud_step", "bad_local"], "chat", ["prompt": .string("{{cloud_step.summary}}-{{cloud_step.count}}-{{bad_local}}")])
        let runtime = GraphRuntimeSystem(
            spec: ComposeGraphSpec(steps: [s0, s1, s2, s3], output: "join"),
            targets: ["cloud": FlakyCloud(attempts: attempts), "bad": BrokenLocal(), "chat": LocalAnswer(chat)]
        )
        let response = try await GraphRunner(chat: chat, system: runtime).run(
            GraphInput(text: "hello"), origin: RequestOrigin(source: "test", endpoint: "/v1/graph", stream: false), sessionId: nil
        )
        #expect(response.steps.map(\.id) == ["cloud_step", "bad_local", "safe", "join"])
        #expect(response.steps[0].attempt == 2 && response.steps[0].status == .ok)
        #expect(response.steps[1].attempt == 1 && response.steps[1].status == .failed)
        #expect(response.steps[2].status == .ok && response.steps[3].status == .ok)
        #expect(response.output?.text == "out:ok-2-out:fallback answer")
    }

    @Test("P1: when branching skips unmatched steps, timeout triggers retry/timeout receipt, and fast steps finish")
    func whenTimeoutAndParallel() async throws {
        let (_, chat) = try await PipelineAPITests.chat { "reply:\($0.prompt)" }
        let slowStarted = AsyncStream.makeStream(of: Void.self)
        let releaseTimeout = AsyncStream.makeStream(of: Void.self)
        struct SlowTarget: AnswerTarget {
            let started: AsyncStream<Void>.Continuation
            func answer(_ request: GenerationRequest) async throws(BasaltError) -> AnswerReply {
                started.yield()
                let (neverStream, neverCont) = AsyncStream.makeStream(of: Void.self)
                return await withTaskCancellationHandler {
                    for await _ in neverStream {}
                    return AnswerReply(text: "late", model: "slow", tokens: 1)
                } onCancel: {
                    neverCont.finish()
                }
            }
        }
        var gated = GraphStepSpec(id: "guarded", type: .model)
        (gated.model, gated.when, gated.inputs) = ("chat", AnswerRoute.When(escalated: true), ["prompt": .string("skip")])
        var timed = GraphStepSpec(id: "timed", type: .model)
        (timed.model, timed.timeoutSeconds, timed.retry, timed.onError) = ("slow", 0.02, GraphRetrySpec(max: 1), .skip)
        var fast = GraphStepSpec(id: "fast", type: .model)
        (fast.model, fast.inputs) = ("chat", ["prompt": .string("ok")])
        let runtime = GraphRuntimeSystem(
            spec: ComposeGraphSpec(steps: [gated, timed, fast], output: "fast"),
            targets: ["chat": LocalAnswer(chat), "slow": SlowTarget(started: slowStarted.continuation)]
        )
        var services = GraphServices()
        services.sleep = { _ in
            for await _ in releaseTimeout.stream { break }
        }
        let driver = Task {
            for await _ in slowStarted.stream {
                releaseTimeout.continuation.yield()
                if Task.isCancelled { break }
            }
        }
        defer {
            driver.cancel()
            slowStarted.continuation.finish()
            releaseTimeout.continuation.finish()
        }
        let response = try await GraphRunner(chat: chat, system: runtime, services: services).run(
            GraphInput(text: "hi"), origin: RequestOrigin(source: "test", endpoint: "/v1/graph", stream: false), sessionId: nil
        )
        #expect(response.steps[0].status == .skipped)
        #expect(response.steps[1].status == .skipped && response.steps[1].attempt == 2)
        #expect(response.steps[2].status == .ok && response.output?.text == "reply:ok")
    }

    static func p2GraphSystem(chat: any ModelOrchestrating) -> (main: ComposeGraphSpec, child: ComposeGraphSpec) {
        var toolStep = GraphStepSpec(id: "hw", type: .tool)
        toolStep.tool = "status"
        var memStep = GraphStepSpec(id: "mem", type: .memory)
        (memStep.store, memStep.inputs) = ("semantic_cache", ["query": .string("topic")])
        var libStep = GraphStepSpec(id: "lib", type: .memory)
        (libStep.store, libStep.inputs) = ("harness_library", ["query": .string("use-graph"), "domain": .string("compose")])
        var approveStep = GraphStepSpec(id: "ok", type: .approve)
        approveStep.inputs = ["prompt": .string("Approve graph run")]
        var subStep = GraphStepSpec(id: "sub", type: .graph)
        (subStep.needs, subStep.graph, subStep.inputs) = (["hw", "mem", "lib", "ok"], "child", ["text": .string("{{hw.status}}|{{mem}}|{{lib}}")])
        var childStep = GraphStepSpec(id: "leaf", type: .model)
        (childStep.model, childStep.inputs) = ("chat", ["prompt": .string("{{$input.text}}")])
        return (
            ComposeGraphSpec(steps: [toolStep, memStep, libStep, approveStep, subStep], output: "sub"),
            ComposeGraphSpec(steps: [childStep], output: "leaf")
        )
    }
}

extension ComposeV3GraphRunnerTests {
    @Test("P2: tool (in-process MCP), memory (semantic_cache + harness_library), approve (HITL), and nested graph")
    func p2StepTypes() async throws {
        let (_, chat) = try await PipelineAPITests.chat { "final:\($0.prompt)" }
        let dir = FileManager.default.temporaryDirectory.appending(path: "graph-p2-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let cache = SemanticCacheActor()
        await cache.storeEntry(key: "topic", tenantId: "default", embedding: [1.0], response: "cached-fact", now: 100)
        let library = HarnessExperienceLibrary(rootDirectory: dir)
        _ = try await library.addKnowledge(topic: "rule", content: "use-graph", domain: "compose", cue: "graph", confidence: "high")
        let approvals = HITLApprovalActor()
        let mcp = MCPServer(orchestrator: chat, modelId: "tiny", library: library).withHITLApprovals(approvals)
        let services = GraphServices(
            toolExecutor: { name, args throws(BasaltError) in try await mcp.invokeInProcess(name, arguments: args) },
            semanticCache: cache, harnessLibrary: library, hitlApprovals: approvals
        )
        let (mainGraph, childGraph) = Self.p2GraphSystem(chat: chat)
        let runtime = GraphRuntimeSystem(
            name: "default", spec: mainGraph, allGraphs: ["default": mainGraph, "child": childGraph], targets: ["chat": LocalAnswer(chat)]
        )
        let runner = GraphRunner(chat: chat, system: runtime, services: services)
        let runTask = Task {
            try await runner.run(GraphInput(text: "go"), origin: RequestOrigin(source: "test", endpoint: "/v1/graph", stream: false), sessionId: nil)
        }
        while await approvals.pendingRequests().isEmpty { await Task.yield() }
        let pending = await approvals.pendingRequests()
        _ = try await approvals.decide(id: pending[0].id, approved: true, reviewer: "tester", reason: "ok", now: 101)
        let res = try await runTask.value
        #expect(res.steps.map(\.status) == [.ok, .ok, .ok, .ok, .ok])
        #expect(res.steps[4].nestedSteps?.map(\.id) == ["leaf"])
        let outText = try #require(res.output?.text)
        #expect(outText.contains("cached-fact") && outText.contains("use-graph"))
    }

    static let equivalenceYAML = """
        version: 2
        name: eq-desk
        models:
          chat:
            source: org/mock-chat
          cloud_ans:
            source: cloud:openrouter/anthropic/claude-haiku-5.5
            api_key_env: HOME
        pipeline:
          decide:
            cascade: [chat]
            abstain_below: 0.5
          answer:
            routes:
              - when: { decide: { color: blue } }
                model: cloud_ans
                fallback: chat
              - model: chat
        """

    static func expectEqualPipelineResponses(_ actual: PipelineResponse, _ expected: PipelineResponse) {
        #expect(actual.perceived == expected.perceived)
        #expect(actual.answers == expected.answers)
        #expect(actual.system2 == expected.system2)
        #expect(actual.receipt.answeredBy == expected.receipt.answeredBy)
        #expect(actual.receipt.escalated == expected.receipt.escalated)
        #expect(actual.receipt.system2Calls == expected.receipt.system2Calls)
        #expect(actual.receipt.stages.count == expected.receipt.stages.count)
        for (lhs, rhs) in zip(actual.receipt.stages, expected.receipt.stages) {
            #expect(lhs.stage == rhs.stage && lhs.model == rhs.model && lhs.tokens == rhs.tokens)
            #expect(lhs.confidence == rhs.confidence && lhs.escalated == rhs.escalated && lhs.question == rhs.question)
            #expect(lhs.route == rhs.route && lhs.rule == rhs.rule && lhs.cost == rhs.cost && lhs.skipped == rhs.skipped)
        }
    }

    @Test("P2 Equivalence Proof: lifted v2 pipeline produces identical perceived, answers, system2, and receipts as PipelineRunner")
    func liftedEquivalenceProof() async throws {
        let spec = try ComposeFile.parse(Self.equivalenceYAML, file: "eq.yaml")
        let (_, chat) = try await PipelineAPITests.chat { $0.prompt.contains("Options:") ? "right" : "final-answer" }
        let ocrEngine = MockInferenceEngine()
        await ocrEngine.setResponder { _ in "Receipt total 99" }
        let ocr = try await OCRAPITests.orchestrator("GLM-OCR", modelType: "glm_ocr", engine: ocrEngine)
        let decider = GatingDecisionEngine(flat: ["hard"])
        let targets: [String: any AnswerTarget] = ["chat": LocalAnswer(chat), "cloud_ans": StubAnswer(name: "cloud_ans", isCloud: true)]
        var stages = PipelineStages(ocr: ocr, abstainBelow: 0.5)
        stages.answers = AnswerRouter(routes: spec.routes, targets: targets, fallback: LocalAnswer(chat), pipelineName: "default")
        let pipelineRunner = PipelineRunner(chat: chat, decisions: decider, stages: stages)
        let lifted = ComposeGraphLifter.lift(spec)
        let graphRuntime = GraphRuntimeSystem(
            name: "default", spec: try #require(lifted["default"]), allGraphs: lifted,
            targets: targets, deciders: ["decide": decider], stages: stages
        )
        let questions = [
            "color": SystemOneQuestion(type: .choice, instructions: "Color?", criteria: .named(["red": "Red", "blue": "Blue"])),
            "hard": SystemOneQuestion(type: .choice, instructions: "Side?", criteria: .named(["left": "Left", "right": "Right"])),
        ]
        let req = try PipelineRequest(attachments: [], text: "The car is blue.", questions: questions, task: "Summarize.", pages: nil)
        let origin = RequestOrigin(source: "test", endpoint: "/v1/pipeline", stream: false)
        let expected = try await pipelineRunner.run(req, origin: origin, sessionId: nil)
        let graphResp = try await GraphRunner(chat: chat, system: graphRuntime).run(GraphInput(pipeline: req), origin: origin, sessionId: nil)
        Self.expectEqualPipelineResponses(try #require(graphResp.pipelineResponse), expected)
    }
}

extension ComposeV3GraphRunnerTests {
    @Test("P1: Parallel non-GPU steps execute concurrently and usd_max budget cancels remaining pending steps")
    func parallelNonGPUStepsAndBudgetCancellation() async throws {
        let (_, chat) = try await PipelineAPITests.chat()
        let entered = StepCounter()
        let bothEntered = AsyncStream.makeStream(of: Void.self)
        struct BarrierCloud: AnswerTarget {
            let isCloud = true
            let entered: StepCounter
            let cont: AsyncStream<Void>.Continuation
            let stream: AsyncStream<Void>
            func answer(_ request: GenerationRequest) async throws(BasaltError) -> AnswerReply {
                let count = await entered.next()
                if count >= 2 { cont.yield() } else { for await _ in stream { break } }
                return AnswerReply(text: "ok", model: "c", tokens: 4, cost: 0.03)
            }
        }
        var a = GraphStepSpec(id: "a", type: .model)
        (a.model, a.inputs) = ("c", ["prompt": .string("1")])
        var b = GraphStepSpec(id: "b", type: .model)
        (b.model, b.inputs) = ("c", ["prompt": .string("2")])
        var c = GraphStepSpec(id: "c", type: .model)
        (c.needs, c.model, c.inputs) = (["a", "b"], "chat", ["prompt": .string("{{a}}{{b}}")])
        let target = BarrierCloud(entered: entered, cont: bothEntered.continuation, stream: bothEntered.stream)
        let runtime = GraphRuntimeSystem(
            spec: ComposeGraphSpec(budget: GraphBudgetSpec(usdMax: 0.04), steps: [a, b, c], output: "c"),
            targets: ["c": target, "chat": LocalAnswer(chat)]
        )
        let resp = try await GraphRunner(chat: chat, system: runtime).run(
            GraphInput(text: "x"), origin: RequestOrigin(source: "test", endpoint: "/v1/graph", stream: false), sessionId: nil
        )
        bothEntered.continuation.finish()
        #expect(await entered.current() == 2)
        #expect(resp.cancelled && resp.error == "budget exceeded: usd_max")
        #expect(resp.steps[2].status == .cancelled)
    }

    @Test("P2: ComposeHost builds v3 graphs and serves /v1/graphs/{name} and rejected approval triggers fallback")
    func composeHostV3AndApprovalRejection() async throws {
        let yaml = """
            version: 3
            name: host-v3
            models:
              chat:
                source: org/mock-chat
            graphs:
              default:
                steps:
                  - { id: ok, type: approve, on_error: fb }
                  - { id: fb, type: model, model: chat, in: { prompt: "fallback-ok" } }
                  - { id: final, type: model, model: chat, needs: [ok], in: { prompt: "{{ok}}" } }
                output: final
              echo:
                steps:
                  - { id: ans, type: model, model: chat, in: { prompt: "echo:{{$input.text}}" } }
                output: ans
            """
        let spec = try ComposeFile.parse(yaml, file: "v3host.yaml")
        let (_, chat) = try await PipelineAPITests.chat { $0.prompt }
        let services = ComposeServices(
            resolve: { $0 }, load: { _, _, _, _ in nil }, decider: { _ in StubDecisionEngine() },
            decisions: { _, _, _, _, _ in nil }, key: { _ in "" }, cloudLimits: { _ in [:] }
        )
        let start = ComposeStart(chat: chat, decider: nil, decisions: nil, cloudGate: CloudGate(limits: [:], storage: nil), startup: PipelineStages(), besideDecode: true)
        let host = ComposeHost(services: services, spec: spec, start: start)
        try await host.start(defaultDecisions: nil)
        let approvals = HITLApprovalActor()
        var graphServices = GraphServices(hitlApprovals: approvals)
        graphServices.semanticCache = SemanticCacheActor()
        let server = RESTServer(orchestrator: chat, config: try ServerConfig(modelPath: "org/mock-model"))
            .withPipelines(await host.registry, compose: nil)
            .withGraphServices(graphServices)
        let body = try JSONSerialization.data(withJSONObject: ["text": "hello"])
        let echoResp = try await Application(router: server.makeRouter()).test(.router) { client in
            try await client.execute(uri: "/v1/graphs/echo", method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(bytes: body)) { res in
                #expect(res.status == .ok)
                return try JSONDecoder().decode(GraphRunResponse.self, from: Data(buffer: res.body))
            }
        }
        #expect(echoResp.graph == "echo" && echoResp.output?.text == "echo:hello")
        let rejectTask = Task {
            try await Application(router: server.makeRouter()).test(.router) { client in
                try await client.execute(uri: "/v1/pipeline", method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(bytes: body)) { res in
                    try JSONDecoder().decode(GraphRunResponse.self, from: Data(buffer: res.body))
                }
            }
        }
        while await approvals.pendingRequests().isEmpty { await Task.yield() }
        let req = await approvals.pendingRequests()[0]
        _ = try await approvals.decide(id: req.id, approved: false, reviewer: "sec", reason: "denied", now: 200)
        let rejected = try await rejectTask.value
        #expect(rejected.steps.map(\.status) == [.failed, .ok, .ok])
        #expect(rejected.output?.text == "fallback-ok")
    }
}

extension ComposeV3GraphRunnerTests {
    @Test("HITL cancellation on timeout and pre-cancelled task transitions store.pending and appends audit entry")
    func hitlCancelTransitionsPendingAndAudit() async throws {
        let actor = HITLApprovalActor(policy: HITLToolPolicy(defaultTimeoutSeconds: 300))
        _ = try await actor.enqueue(id: "pre", toolName: "status", argumentsSummary: "{}", now: 100)
        let started = AsyncStream<Void>.makeStream()
        let preTask = Task {
            for await _ in started.stream {}
            return await actor.awaitDecision(id: "pre")
        }
        preTask.cancel()
        started.continuation.finish()
        let preDecision = await preTask.value
        #expect(!preDecision.approved && preDecision.reason == "cancelled")
        #expect(await actor.pendingRequests().isEmpty)
        #expect(await actor.auditLog().last?.status == .cancelled)

        let (_, chat) = try await PipelineAPITests.chat()
        var approveStep = GraphStepSpec(id: "gate", type: .approve)
        approveStep.timeoutSeconds = 0.05
        let runtime = GraphRuntimeSystem(spec: ComposeGraphSpec(steps: [approveStep], output: "gate"))
        var services = GraphServices(hitlApprovals: actor)
        let timedOut = AsyncStream<Void>.makeStream()
        services.sleep = { _ in
            while await actor.pendingRequests().isEmpty { await Task.yield() }
            timedOut.continuation.yield()
        }
        let res = try await GraphRunner(chat: chat, system: runtime, services: services).run(
            GraphInput(text: "x"), origin: RequestOrigin(source: "test", endpoint: "/v1/graph", stream: false), sessionId: nil
        )
        timedOut.continuation.finish()
        #expect(res.steps[0].status == .timeout)
        while !(await actor.pendingRequests().isEmpty) { await Task.yield() }
        #expect(await actor.auditLog().contains { $0.status == .cancelled })
    }

    @Test("Failed model steps count toward modelCalls and subgraph inherits remaining parent budget")
    func failedModelCallsAndSubgraphBudget() async throws {
        let (_, chat) = try await PipelineAPITests.chat { "ok:\($0.prompt)" }
        struct FailingTarget: AnswerTarget {
            let isCloud = true
            func answer(_ request: GenerationRequest) async throws(BasaltError) -> AnswerReply {
                throw .rateLimitExceeded(retryAfter: "0")
            }
        }
        var failStep = GraphStepSpec(id: "m", type: .model)
        (failStep.model, failStep.onError) = ("bad", .fallback("fb"))
        var fbStep = GraphStepSpec(id: "fb", type: .model)
        (fbStep.model, fbStep.inputs) = ("chat", ["prompt": .string("fb")])
        let failRuntime = GraphRuntimeSystem(
            spec: ComposeGraphSpec(budget: GraphBudgetSpec(maxModelCalls: 1), steps: [failStep, fbStep], output: "m"),
            targets: ["bad": FailingTarget(), "chat": LocalAnswer(chat)]
        )
        let failResp = try await GraphRunner(chat: chat, system: failRuntime).run(
            GraphInput(text: "go"), origin: RequestOrigin(source: "test", endpoint: "/v1/graph", stream: false), sessionId: nil
        )
        #expect(failResp.cancelled && failResp.error == "budget exceeded: max_model_calls")
        #expect(failResp.steps[0].status == .failed && failResp.steps[0].modelCalls == 1)
        #expect(failResp.steps[1].status == .cancelled)

        var parentFirst = GraphStepSpec(id: "p", type: .model)
        (parentFirst.model, parentFirst.inputs) = ("chat", ["prompt": .string("1")])
        var subStep = GraphStepSpec(id: "sub", type: .graph)
        (subStep.needs, subStep.graph) = (["p"], "child")
        let parentSpec = ComposeGraphSpec(budget: GraphBudgetSpec(maxModelCalls: 2), steps: [parentFirst, subStep], output: "sub")
        var childA = GraphStepSpec(id: "c1", type: .model)
        (childA.model, childA.inputs) = ("chat", ["prompt": .string("a")])
        var childB = GraphStepSpec(id: "c2", type: .model)
        (childB.needs, childB.model, childB.inputs) = (["c1"], "chat", ["prompt": .string("b")])
        let childSpec = ComposeGraphSpec(steps: [childA, childB], output: "c2")
        let subRuntime = GraphRuntimeSystem(
            name: "default", spec: parentSpec, allGraphs: ["default": parentSpec, "child": childSpec], targets: ["chat": LocalAnswer(chat)]
        )
        let subResp = try await GraphRunner(chat: chat, system: subRuntime).run(
            GraphInput(text: "go"), origin: RequestOrigin(source: "test", endpoint: "/v1/graph", stream: false), sessionId: nil
        )
        #expect(subResp.steps[1].status == .failed)
        #expect(subResp.steps[1].error?.contains("max_model_calls") == true)
    }
}

extension ComposeV3GraphRunnerTests {
    @Test("MCPServer dispatches basalt_pipeline through GraphRunner when system.graph is set")
    func mcpDispatchesGraphPipeline() async throws {
        let (_, chat) = try await PipelineAPITests.chat { "mcp:\($0.prompt)" }
        var step = GraphStepSpec(id: "ans", type: .model)
        (step.model, step.inputs) = ("chat", ["prompt": .string("{{$input.text}}")])
        let graph = ComposeGraphSpec(steps: [step], output: "ans")
        let runtime = GraphRuntimeSystem(name: "default", spec: graph, targets: ["chat": LocalAnswer(chat)])
        let registry = PipelineRegistry(["default": PipelineSystem(decisions: nil, stages: PipelineStages(), graph: runtime)])
        let capturer = OutputCapturer()
        let mcp = MCPServer(orchestrator: chat, modelId: "tiny") { capturer.capture($0) }.withPipelines(registry)
        let req = #"{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"basalt_pipeline","arguments":{"text":"hi"}}}"#
        await mcp.dispatch(req)
        let line = try #require(capturer.lines.last)
        let reply = try #require(try JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any])
        let result = try #require(reply["result"] as? [String: Any])
        let content = try #require((result["content"] as? [[String: Any]])?.first?["text"] as? String)
        let decoded = try JSONDecoder().decode(GraphRunResponse.self, from: Data(content.utf8))
        #expect(decoded.graph == "default" && decoded.output?.text == "mcp:hi")
    }

    @Test("GraphRunner resolves step.audio and respects explicit in.state over empty perceive outputs")
    func audioPerceiveAndDecideState() async throws {
        let (_, chat) = try await PipelineAPITests.chat { "ans:\($0.prompt)" }
        let speechOrch = try await PipelinePerceiveAPITests.speechModel("spoken hi")
        var perceiveStep = GraphStepSpec(id: "hear", type: .perceive)
        perceiveStep.audio = ["asr"]
        var outModel = GraphStepSpec(id: "reply", type: .model)
        (outModel.needs, outModel.model, outModel.inputs) = (["hear"], "chat", ["prompt": .string("{{hear}}")])
        let audioRuntime = GraphRuntimeSystem(
            spec: ComposeGraphSpec(steps: [perceiveStep, outModel], output: "reply"),
            targets: ["asr": LocalAnswer(speechOrch), "chat": LocalAnswer(chat)]
        )
        let clip = try PipelineAttachment(kind: "audio", data: AudioFixture.sine(seconds: 0.1), format: "wav")
        let audioResp = try await GraphRunner(chat: chat, system: audioRuntime).run(
            GraphInput(attachments: [clip]), origin: RequestOrigin(source: "test", endpoint: "/v1/graph", stream: false), sessionId: nil
        )
        #expect(audioResp.output?.text == "ans:[transcript]\nspoken hi")

        let gating = GatingDecisionEngine()
        var emptyPerceive = GraphStepSpec(id: "read", type: .perceive)
        emptyPerceive.documents = ["apple-vision"]
        var decideStep = GraphStepSpec(id: "route", type: .decide)
        (decideStep.needs, decideStep.cascade, decideStep.inputs) = (["read"], ["chat"], ["state": .string("explicit:{{$input.text}}")])
        let q = ["color": SystemOneQuestion(type: .choice, instructions: "Color?", criteria: .named(["red": "Red", "blue": "Blue"]))]
        let emptyRuntime = GraphRuntimeSystem(
            spec: ComposeGraphSpec(steps: [emptyPerceive, decideStep], output: "route"),
            deciders: ["route": gating]
        )
        let emptyPerceiveResp = try await GraphRunner(chat: chat, system: emptyRuntime).run(
            GraphInput(text: "override", questions: q), origin: RequestOrigin(source: "test", endpoint: "/v1/graph", stream: false), sessionId: nil
        )
        #expect(emptyPerceiveResp.steps[1].status == .ok)
        #expect(gating.calls.requests.withLock { $0.first?.state } == "explicit:override")
    }

    @Test("GraphRunner checks engine.sharesPerceived and cancels on final step budget.max_seconds")
    func sharesPerceivedAndFinalDeadline() async throws {
        let (_, chat) = try await PipelineAPITests.chat()
        struct NoShareCloudDecider: DecisionEngine {
            let modelID = "cloud-noshare"
            let sharesPerceived = false
            let local = StubDecisionEngine()
            var onDevice: (any DecisionEngine)? { local }
            func decide(_ request: SystemOneRequest) async throws(BasaltError) -> SystemOneResponse {
                throw .invalidRequestStructure(details: "cloud must not receive perceived data")
            }
        }
        let ocrEngine = MockInferenceEngine()
        await ocrEngine.setResponder { _ in "Page 1 text" }
        let ocrOrch = try await OCRAPITests.orchestrator("GLM-OCR", modelType: "glm_ocr", engine: ocrEngine)
        var docPerceive = GraphStepSpec(id: "read", type: .perceive)
        docPerceive.documents = ["ocr"]
        var decideStep = GraphStepSpec(id: "route", type: .decide)
        (decideStep.needs, decideStep.cascade) = (["read"], ["cloud_dec", "chat"])
        let q = ["color": SystemOneQuestion(type: .choice, instructions: "Color?", criteria: .named(["red": "Red", "blue": "Blue"]))]
        var docRuntime = GraphRuntimeSystem(
            spec: ComposeGraphSpec(steps: [docPerceive, decideStep], output: "route"),
            targets: ["ocr": LocalAnswer(ocrOrch)],
            deciders: ["route": NoShareCloudDecider()]
        )
        docRuntime.shareMediaModels = ["cloud_dec"]
        let png = try PipelineAttachment(kind: "image", data: OCRFixture.png(width: 4, height: 4), format: "png")
        let docDecideResp = try await GraphRunner(chat: chat, system: docRuntime).run(
            GraphInput(attachments: [png], questions: q), origin: RequestOrigin(source: "test", endpoint: "/v1/graph", stream: false), sessionId: nil
        )
        #expect(docDecideResp.steps[1].model == "org/stub-jev")

        let slowEntered = AsyncStream.makeStream(of: Void.self)
        var finalStep = GraphStepSpec(id: "only", type: .model)
        (finalStep.model, finalStep.inputs) = ("slow", ["prompt": .string("hi")])
        let deadlineRuntime = GraphRuntimeSystem(
            spec: ComposeGraphSpec(budget: GraphBudgetSpec(maxSeconds: 30), steps: [finalStep], output: "only"),
            targets: ["slow": SlowCancelTarget(entered: slowEntered.continuation)]
        )
        var deadlineServices = GraphServices()
        deadlineServices.sleep = { _ in for await _ in slowEntered.stream { break } }
        let deadlineResp = try await GraphRunner(chat: chat, system: deadlineRuntime, services: deadlineServices).run(
            GraphInput(text: "x"), origin: RequestOrigin(source: "test", endpoint: "/v1/graph", stream: false), sessionId: nil
        )
        slowEntered.continuation.finish()
        #expect(deadlineResp.cancelled && deadlineResp.error == "budget exceeded: max_seconds")
    }

    @Test("ComposeHost rejects colliding pipeline and graph names at runtime")
    func composeHostRejectsPipelineGraphCollision() async throws {
        let (_, chat) = try await PipelineAPITests.chat()
        var spec = ComposeSpec(name: "collide", models: ["chat": .init(source: .local("org/chat"))], answer: "chat")
        spec.pipelines["side"] = PipelineSpec(answer: "chat")
        spec.graphs["side"] = ComposeGraphSpec(steps: [GraphStepSpec(id: "a", type: .model)], output: "a")
        let services = ComposeServices(
            resolve: { $0 }, load: { _, _, _, _ in nil }, decider: { _ in StubDecisionEngine() },
            decisions: { _, _, _, _, _ in nil }, key: { _ in "" }, cloudLimits: { _ in [:] }
        )
        let start = ComposeStart(chat: chat, decider: nil, decisions: nil, cloudGate: CloudGate(limits: [:], storage: nil), startup: PipelineStages(), besideDecode: true)
        let host = ComposeHost(services: services, spec: spec, start: start)
        do {
            _ = try await host.systems(for: spec, held: ["chat": .resident(chat)], defaultDecisions: nil)
            Issue.record("expected collision error")
        } catch {
            #expect(error.localizedDescription.contains("collides"))
        }
    }
}

private struct SlowCancelTarget: AnswerTarget {
    let entered: AsyncStream<Void>.Continuation
    func answer(_ request: GenerationRequest) async throws(BasaltError) -> AnswerReply {
        entered.yield()
        let (stream, cont) = AsyncStream.makeStream(of: Void.self)
        return await withTaskCancellationHandler {
            for await _ in stream {}
            return AnswerReply(text: "late", model: "slow", tokens: 1)
        } onCancel: { cont.finish() }
    }
}
