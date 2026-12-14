import Testing
import Foundation
@testable import BasaltCore
@testable import BasaltCLI

@Suite("Compose v3 schema validation, GraphPlan pure reducer, and compose config --lift (#898 P0)")
struct ComposeV3PlanAndValidationTests {
    static let validV3 = """
        version: 3
        name: research-desk
        models:
          chat:
            source: mlx-community/gemma-4-12B-it-qat-4bit
          jev:
            source: cloud:openrouter/~typesafe/jev-latest
            api_key_env: OPENROUTER_API_KEY
        graphs:
          default:
            budget: { max_model_calls: 8, max_tokens: 6000, max_seconds: 120, usd_max: 0.05 }
            steps:
              - { id: read, type: perceive, in: { files: $input.attachments }, out: text }
              - { id: route, type: decide, cascade: [jev, chat], escalate_below: 0.6, in: { state: $input.text } }
              - { id: facts, type: memory, store: semantic_cache, operation: lookup, in: { query: $input.text }, out: text }
              - { id: info, type: tool, tool: status, needs: [read], out: json, timeout: 30s, retry: { max: 1 }, on_error: skip }
              - { id: ok, type: approve, needs: [route], when: { decide: { kind: code } }, timeout: 5m }
              - { id: answer, type: model, model: chat, needs: [read, route, facts], in: { prompt: "{{read}}\\n{{facts}}\\n{{$input.text}}" }, out: text, max_tokens: 512 }
            output: answer
        """

    static func refusal(_ yaml: String) -> String {
        do {
            _ = try ComposeFile.parse(yaml, file: "v3.yaml")
            return ""
        } catch {
            return error.description
        }
    }

    @Test("Validates v3 research-desk graph cleanly")
    func validResearchDesk() throws {
        let spec = try ComposeFile.parse(Self.validV3, file: "v3.yaml")
        #expect(spec.version == 3)
        #expect(!spec.hasPipeline)
        #expect(spec.issues.isEmpty)
        let graph = try #require(spec.graphs["default"])
        #expect(graph.steps.count == 6)
        #expect(graph.output == "answer")
        #expect(graph.budget?.maxModelCalls == 8)
        #expect(graph.steps[3].timeoutSeconds == 30)
        #expect(graph.steps[3].retry?.max == 1)
        #expect(graph.steps[3].onError == .skip)
        #expect(graph.steps[4].timeoutSeconds == 300)
    }

    @Test("Parameterized validator catches v3 graph schema, dependency, template, fallback, step-type, and cycle faults", arguments: [
        ("version: 2\nname: t\nmodels:\n  chat: { source: a }\npipeline: { answer: chat }\ngraphs:\n  default:\n    steps:\n      - { id: a, type: model, model: chat }\n    output: a\n", "graphs: needs version: 3"),
        ("version: 3\nname: t\nmodels:\n  chat: { source: a }\n", "needs graphs"),
        ("version: 3\nname: t\nmodels:\n  chat: { source: a }\ngraphs:\n  side:\n    steps:\n      - { id: a, type: model, model: chat }\n    output: a\n", "needs a default graph"),
        ("version: 3\nname: t\nmodels:\n  chat: { source: a }\npipeline: { answer: chat }\ngraphs:\n  default:\n    steps:\n      - { id: a, type: model, model: chat }\n    output: a\n", "already defined by pipeline"),
        ("version: 3\nname: t\nmodels:\n  chat: { source: a }\ngraphs:\n  default:\n    steps:\n      - { id: $bad, type: model, model: chat }\n    output: $bad\n", "step id must use"),
        ("version: 3\nname: t\nmodels:\n  chat: { source: a }\ngraphs:\n  default:\n    steps:\n      - { id: a, type: model, model: chat }\n      - { id: a, type: model, model: chat }\n    output: a\n", "duplicate step id"),
        ("version: 3\nname: t\nmodels:\n  chat: { source: a }\ngraphs:\n  default:\n    steps:\n      - { id: a, type: model, model: chat, needs: [ghost] }\n    output: a\n", "not a step declared in this graph"),
        ("version: 3\nname: t\nmodels:\n  chat: { source: a }\ngraphs:\n  default:\n    steps:\n      - { id: a, type: model, model: chat, needs: [b] }\n      - { id: b, type: model, model: chat }\n    output: b\n", "must be an earlier step"),
        ("version: 3\nname: t\nmodels:\n  chat: { source: a }\ngraphs:\n  default:\n    steps:\n      - { id: a, type: model, model: chat }\n      - { id: b, type: model, model: chat, needs: [a, a] }\n    output: b\n", "duplicate dependency"),
        ("version: 3\nname: t\nmodels:\n  chat: { source: a }\ngraphs:\n  default:\n    steps:\n      - { id: a, type: model, model: chat, in: { prompt: \"{{missing}}\" } }\n    output: a\n", "unknown step"),
        ("version: 3\nname: t\nmodels:\n  chat: { source: a }\ngraphs:\n  default:\n    steps:\n      - { id: a, type: model, model: chat }\n      - { id: b, type: model, model: chat, in: { prompt: \"{{a}}\" } }\n    output: b\n", "must appear in needs"),
        ("version: 3\nname: t\nmodels:\n  chat: { source: a }\ngraphs:\n  default:\n    steps:\n      - { id: a, type: model, model: chat, in: { prompt: \"{{$input.bogus}}\" } }\n    output: a\n", "unknown input field"),
        ("version: 3\nname: t\nmodels:\n  chat: { source: a }\ngraphs:\n  default:\n    steps:\n      - { id: a, type: model, model: chat, on_error: a }\n    output: a\n", "cannot name itself"),
        ("version: 3\nname: t\nmodels:\n  chat: { source: a }\ngraphs:\n  default:\n    steps:\n      - { id: a, type: model, model: chat }\n      - { id: b, type: model, model: chat, on_error: a }\n    output: b\n", "must appear after"),
        ("version: 3\nname: t\nmodels:\n  chat: { source: a }\ngraphs:\n  default:\n    steps:\n      - { id: a, type: model, model: chat, on_error: b }\n      - { id: b, type: model, model: chat, needs: [a] }\n    output: b\n", "cannot depend on"),
        ("version: 3\nname: t\nmodels:\n  chat: { source: a }\ngraphs:\n  default:\n    steps:\n      - { id: a, type: perceive, out: json }\n    output: a\n", "not valid for step type"),
        ("version: 3\nname: t\nmodels:\n  chat: { source: a }\ngraphs:\n  default:\n    budget: { max_model_calls: 0 }\n    steps:\n      - { id: a, type: model, model: chat }\n    output: a\n", "must be positive"),
        ("version: 3\nname: t\nmodels:\n  chat: { source: a }\ngraphs:\n  default:\n    steps:\n      - { id: a, type: decide }\n    output: a\n", "needs a cascade"),
        ("version: 3\nname: t\nmodels:\n  chat: { source: a }\ngraphs:\n  default:\n    steps:\n      - { id: a, type: tool, tool: \"ext:tool\" }\n    output: a\n", "in-process basalt MCP tool name"),
        ("version: 3\nname: t\nmodels:\n  chat: { source: a }\ngraphs:\n  default:\n    steps:\n      - { id: a, type: memory, store: redis }\n    output: a\n", "must be one of semantic_cache, harness_library"),
        ("version: 3\nname: t\nmodels:\n  chat: { source: a }\ngraphs:\n  default:\n    steps:\n      - { id: a, type: graph, graph: b }\n    output: a\n  b:\n    steps:\n      - { id: x, type: graph, graph: default }\n    output: x\n", "graph call cycle"),
        ("version: 3\nname: t\nmodels:\n  chat: { source: a }\ngraphs:\n  default:\n    steps:\n      - { id: s, type: graph, graph: g2 }\n    output: s\n  g2:\n    steps:\n      - { id: s, type: graph, graph: g3 }\n    output: s\n  g3:\n    steps:\n      - { id: s, type: graph, graph: g4 }\n    output: s\n  g4:\n    steps:\n      - { id: s, type: graph, graph: g5 }\n    output: s\n  g5:\n    steps:\n      - { id: s, type: model, model: chat }\n    output: s\n", "exceeds maximum 4"),
        ("version: 3\nname: t\nmodels:\n  chat: { source: a }\ngraphs:\n  default:\n    steps:\n      - { id: a, type: model, model: chat }\n    output: missing\n", "is not a step declared"),
    ])
    func validatorFaults(_ yaml: String, _ expected: String) {
        let msg = Self.refusal(yaml)
        #expect(msg.contains(expected), "expected '\(expected)' in '\(msg)'")
    }

    @Test("GraphPlan computes topological levels and reduces retries, fallbacks, skips, and budgets deterministically")
    func graphPlanReducer() {
        var s0 = GraphStepSpec(id: "fetch", type: .tool)
        s0.retry = GraphRetrySpec(max: 1)
        s0.onError = .fallback("fb")
        var s1 = GraphStepSpec(id: "side", type: .memory)
        s1.store = "semantic_cache"
        let s2 = GraphStepSpec(id: "fb", type: .model)
        var s3 = GraphStepSpec(id: "answer", type: .model)
        s3.needs = ["fetch", "side"]
        let graph = ComposeGraphSpec(budget: GraphBudgetSpec(maxModelCalls: 2, maxTokens: 100), steps: [s0, s1, s2, s3], output: "answer")
        #expect(GraphPlan.levels(for: graph.steps) == [[0, 1, 2], [3]])

        var state = GraphPlan.State(graph: graph)
        #expect(state.readyStepIndices == [0, 1])

        state = GraphPlan.reduce(state, .start(index: 0, attempt: 1))
        state = GraphPlan.reduce(state, .start(index: 1, attempt: 1))
        state = GraphPlan.reduce(state, .succeed(index: 1, output: GraphStepOutput(text: "mem"), receipt: GraphStepReceipt(id: "side", index: 1, type: .memory, status: .ok)))
        state = GraphPlan.reduce(state, .fail(index: 0, status: .timeout, error: "timeout", receipt: GraphStepReceipt(id: "fetch", index: 0, type: .tool, status: .timeout), retryable: true))
        #expect(state.readyStepIndices == [0])
        #expect(state.attempts[0] == 2)

        state = GraphPlan.reduce(state, .start(index: 0, attempt: 2))
        state = GraphPlan.reduce(state, .fail(index: 0, status: .timeout, error: "timeout", receipt: GraphStepReceipt(id: "fetch", index: 0, type: .tool, status: .timeout), retryable: true))
        #expect(state.readyStepIndices == [2])

        state = GraphPlan.reduce(state, .start(index: 2, attempt: 1))
        state = GraphPlan.reduce(state, .succeed(index: 2, output: GraphStepOutput(text: "recovered"), receipt: GraphStepReceipt(id: "fb", index: 2, type: .model, status: .ok).withMetrics(tokens: 10, modelCalls: 1)))
        #expect(state.fallbackReplacements["fetch"] == "fb")
        #expect(state.readyStepIndices == [3])
        let resolved = GraphTemplate.resolveString("{{fetch}}+{{side}}", input: GraphInput(), outputs: state.outputs, replacements: state.fallbackReplacements)
        #expect(resolved == "recovered+mem")

        state = GraphPlan.reduce(state, .start(index: 3, attempt: 1))
        state = GraphPlan.reduce(state, .succeed(index: 3, output: GraphStepOutput(text: "done"), receipt: GraphStepReceipt(id: "answer", index: 3, type: .model, status: .ok).withMetrics(tokens: 20, modelCalls: 1)))
        #expect(state.isFinished)
        #expect(state.cancelledReason == nil)
    }

    @Test("GraphPlan skips unused fallbacks, skips dependents on failure, and enforces budget breaches")
    func skipsAndBudgets() {
        var s0 = GraphStepSpec(id: "a", type: .model)
        s0.retry = GraphRetrySpec(max: 2)
        s0.onError = .fallback("fb")
        let s1 = GraphStepSpec(id: "fb", type: .model)
        var s2 = GraphStepSpec(id: "b", type: .model)
        s2.needs = ["a"]
        let graph = ComposeGraphSpec(budget: GraphBudgetSpec(maxModelCalls: 1, maxTokens: 15), steps: [s0, s1, s2], output: "b")

        var okState = GraphPlan.State(graph: graph)
        okState = GraphPlan.reduce(okState, .start(index: 0, attempt: 1))
        okState = GraphPlan.reduce(okState, .succeed(index: 0, output: GraphStepOutput(text: "ok"), receipt: GraphStepReceipt(id: "a", index: 0, type: .model, status: .ok).withMetrics(tokens: 5, modelCalls: 1)))
        #expect(okState.phases[1].receipt?.status == .skipped)
        okState = GraphPlan.reduce(okState, .start(index: 2, attempt: 1))
        #expect(okState.cancelledReason == "budget exceeded: max_model_calls")
        #expect(okState.phases[2].receipt?.status == .cancelled)

        var failState = GraphPlan.State(graph: graph)
        failState = GraphPlan.reduce(failState, .start(index: 0, attempt: 1))
        failState = GraphPlan.reduce(failState, .fail(index: 0, status: .failed, error: "local crash", receipt: GraphStepReceipt(id: "a", index: 0, type: .model, status: .failed), retryable: false))
        #expect(failState.attempts[0] == 1)
        #expect(failState.readyStepIndices == [1])
    }

    @Test("compose config --lift converts v1/v2 pipelines into valid v3 graphs")
    func liftV2ToV3() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "lift-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let file = dir.appending(path: "desk.yaml")
        try Data(ComposeOperationsTests.with(ComposeOperationsTests.haiku, pipelines: ComposeOperationsTests.support).utf8).write(to: file)
        let original = try ComposeFile.load(file.path)
        let yaml = ComposeGraphLifter.liftYAML(original)
        let lifted = try ComposeFile.parse(yaml, file: "lifted.yaml")
        #expect(lifted.version == 3 && !lifted.hasPipeline)
        #expect(lifted.issues.isEmpty)
        #expect(lifted.graphNames == ["default", "support"])
        #expect(lifted.graphs["default"]?.steps.map(\.id) == ["perceive", "decide", "answer"])
        try await ComposeCommand.Config.parse(["-f", file.path, "--lift"]).run()
    }
}

extension ComposeV3PlanAndValidationTests {
    @Test("Validator rejects graphs.<name> colliding with pipelines.<name>")
    func graphPipelineNameCollision() {
        let yaml = """
            version: 3
            name: collision
            models:
              chat:
                source: org/chat
            pipeline:
              answer: chat
            pipelines:
              support:
                answer: chat
            graphs:
              support:
                steps:
                  - { id: a, type: model, model: chat }
                output: a
            """
        let msg = Self.refusal(yaml)
        #expect(msg.contains("already defined by pipelines"))
    }

    @Test("GraphPlan counts in-flight running model/decide steps against max_model_calls")
    func inFlightModelCallsRespectBudget() {
        var s0 = GraphStepSpec(id: "a", type: .model)
        s0.model = "chat"
        var s1 = GraphStepSpec(id: "b", type: .decide)
        s1.cascade = ["chat"]
        let graph = ComposeGraphSpec(budget: GraphBudgetSpec(maxModelCalls: 1), steps: [s0, s1], output: "b")
        var state = GraphPlan.State(graph: graph)
        state = GraphPlan.reduce(state, .start(index: 0, attempt: 1))
        #expect(state.inFlightModelCalls == 1)
        state = GraphPlan.reduce(state, .start(index: 1, attempt: 1))
        #expect(state.cancelledReason == "budget exceeded: max_model_calls")
        #expect(state.phases[1].receipt?.status == .cancelled)
    }

    @Test("GraphPlan supports transitive multi-hop fallback chains and shared fallbacks")
    func transitiveAndSharedFallbacks() {
        var a = GraphStepSpec(id: "a", type: .model)
        a.onError = .fallback("b")
        var b = GraphStepSpec(id: "b", type: .model)
        b.onError = .fallback("c")
        let c = GraphStepSpec(id: "c", type: .model)
        var d = GraphStepSpec(id: "d", type: .model)
        d.needs = ["a"]
        let chainGraph = ComposeGraphSpec(steps: [a, b, c, d], output: "d")
        var chain = GraphPlan.State(graph: chainGraph)
        chain = GraphPlan.reduce(chain, .start(index: 0, attempt: 1))
        chain = GraphPlan.reduce(chain, .fail(index: 0, status: .failed, error: "e1", receipt: GraphStepReceipt(id: "a", index: 0, type: .model, status: .failed), retryable: false))
        #expect(chain.readyStepIndices == [1])
        chain = GraphPlan.reduce(chain, .start(index: 1, attempt: 1))
        chain = GraphPlan.reduce(chain, .fail(index: 1, status: .failed, error: "e2", receipt: GraphStepReceipt(id: "b", index: 1, type: .model, status: .failed), retryable: false))
        #expect(chain.readyStepIndices == [2])
        chain = GraphPlan.reduce(chain, .start(index: 2, attempt: 1))
        chain = GraphPlan.reduce(chain, .succeed(index: 2, output: GraphStepOutput(text: "deep-ok"), receipt: GraphStepReceipt(id: "c", index: 2, type: .model, status: .ok)))
        #expect(chain.fallbackReplacements["a"] == "c")
        #expect(chain.readyStepIndices == [3])
        #expect(GraphTemplate.resolveString("{{a}}", input: GraphInput(), outputs: chain.outputs, replacements: chain.fallbackReplacements) == "deep-ok")

        var x = GraphStepSpec(id: "x", type: .model)
        x.onError = .fallback("fb")
        var y = GraphStepSpec(id: "y", type: .model)
        y.onError = .fallback("fb")
        let fb = GraphStepSpec(id: "fb", type: .model)
        var join = GraphStepSpec(id: "join", type: .model)
        join.needs = ["x", "y"]
        let sharedGraph = ComposeGraphSpec(steps: [x, y, fb, join], output: "join")
        var shared = GraphPlan.State(graph: sharedGraph)
        shared = GraphPlan.reduce(shared, .start(index: 0, attempt: 1))
        shared = GraphPlan.reduce(shared, .start(index: 1, attempt: 1))
        shared = GraphPlan.reduce(shared, .fail(index: 0, status: .failed, error: "ex", receipt: GraphStepReceipt(id: "x", index: 0, type: .model, status: .failed), retryable: false))
        shared = GraphPlan.reduce(shared, .start(index: 2, attempt: 1))
        shared = GraphPlan.reduce(shared, .succeed(index: 2, output: GraphStepOutput(text: "shared-fb"), receipt: GraphStepReceipt(id: "fb", index: 2, type: .model, status: .ok)))
        shared = GraphPlan.reduce(shared, .fail(index: 1, status: .failed, error: "ey", receipt: GraphStepReceipt(id: "y", index: 1, type: .model, status: .failed), retryable: false))
        #expect(shared.fallbackReplacements["y"] == "fb")
        #expect(shared.readyStepIndices == [3])
        #expect(GraphTemplate.resolveString("{{x}}+{{y}}", input: GraphInput(), outputs: shared.outputs, replacements: shared.fallbackReplacements) == "shared-fb+shared-fb")
    }
}

extension ComposeV3PlanAndValidationTests {
    static let richLiftYAML = """
        version: 3
        name: rich-lift
        models:
          chat:
            source: org/chat
        adapters:
          tone:
            base: chat
            method: lora
            rank: 8
            scale: 16
            corpus:
              source: "nemotron:math"
              max_rows: 128
        graphs:
          default:
            steps:
              - id: mem
                type: memory
                store: semantic_cache
                operation: store
                when: { modality: text }
                in: { key: k, value: v }
                out: text
                timeout: 15s
                retry: { max: 2 }
              - id: route
                type: decide
                cascade: [chat]
                epistemic:
                  enabled: true
                  support_threshold: 0.6
                  refutation_threshold: 0.7
                  tool_threshold: 0.5
                  on_no_evidence: abstain
                  on_conflict: escalate
                  abstain_message: "Not enough facts."
                in: { state: $input.text }
              - id: ans
                type: model
                needs: [mem, route]
                model: chat
                adapter: tone
                max_tokens: 256
                temperature: 0.25
                in: { prompt: "{{$input.text}}" }
            output: ans
        """

    @Test("ComposeGraphLifter emits adapters, abstain_message, when, timeout, retry, operation, max_tokens, and temperature")
    func lifterPreservesAllFields() throws {
        let original = try ComposeFile.parse(Self.richLiftYAML, file: "rich.yaml")
        let liftedYAML = ComposeGraphLifter.liftYAML(original)
        let reparsed = try ComposeFile.parse(liftedYAML, file: "lifted.yaml")
        #expect(reparsed.issues.isEmpty)
        #expect(reparsed.adapters["tone"]?.base == "chat")
        let graph = try #require(reparsed.graphs["default"])
        #expect(graph.steps[0].operation == "store")
        #expect(graph.steps[0].when == AnswerRoute.When(modality: .text))
        #expect(graph.steps[0].timeoutSeconds == 15)
        #expect(graph.steps[0].retry?.max == 2)
        #expect(graph.steps[1].epistemic?.abstainMessage == "Not enough facts.")
        #expect(graph.steps[2].adapter == "tone")
        #expect(graph.steps[2].maxTokens == 256)
        #expect(graph.steps[2].temperature == 0.25)
    }
}
