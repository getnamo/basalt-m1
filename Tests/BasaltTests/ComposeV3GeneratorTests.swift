import Testing
import Foundation
import Synchronization
import Hummingbird
import HummingbirdTesting
import HTTPTypes
import NIOCore
import MLXLMCommon
import MLXGuidedGeneration
@testable import BasaltCore
@testable import BasaltCloud
@testable import BasaltInference
@testable import BasaltServer
@testable import BasaltCLI

@Suite("Compose v3 P3 constrained text-to-graph generator, validator retry, CLI, and REST (#898)", .serialized, .timeLimit(.minutes(2)))
struct ComposeV3GeneratorTests {
    static func mockResponse(_ text: String) -> GenerationResponse {
        GenerationResponse(
            generatedText: text,
            promptTokens: 16,
            completionTokens: 24,
            tokensPerSecond: 50,
            generationTime: 0.4,
            timeToFirstToken: 0.05,
            memory: GenerationResponse.MemoryUsage(peakBytes: 0, activeBytes: 0, cacheBytes: 0),
            finishReason: .stop
        )
    }

    static let sampleComposeYAML = """
        version: 3
        name: desk
        models:
          chat:
            source: mlx-community/gemma-4-12B-it-qat-4bit
          jev:
            source: cloud:openrouter/openai/gpt-5-mini
            api_key_env: OPENROUTER_API_KEY
        graphs:
          default:
            steps:
              - { id: route, type: decide, cascade: [jev, chat], in: { state: "$input.text" } }
              - { id: seed, type: model, model: chat, needs: [route], in: { prompt: "{{$input.text}}" } }
            output: seed
        """

    static let validGraphJSON = #"""
        {
          "budget": { "max_model_calls": 6, "max_tokens": 4096, "max_seconds": 90, "usd_max": 0.05 },
          "steps": [
            { "id": "read", "type": "perceive", "documents": ["apple-vision"], "in": { "files": "$input.attachments" }, "out": "text" },
            { "id": "route", "type": "decide", "cascade": ["jev", "chat"], "escalate_below": 0.6, "in": { "state": "$input.text" }, "out": "decision" },
            { "id": "facts", "type": "memory", "store": "semantic_cache", "operation": "lookup", "in": { "query": "$input.text" }, "out": "text" },
            { "id": "info", "type": "tool", "needs": ["read"], "tool": "status", "out": "json", "timeout": 30, "retry": { "max": 1 }, "on_error": "skip" },
            { "id": "ok", "type": "approve", "needs": ["route"], "when": { "decide": { "kind": "code" } }, "timeout": 300 },
            { "id": "answer", "type": "model", "needs": ["read", "route", "facts"], "model": "chat", "in": { "prompt": "{{read}}\n{{facts}}\n{{$input.text}}" }, "out": "text", "max_tokens": 512, "temperature": 0.2 }
          ],
          "output": "answer"
        }
        """#

    @Test("Catalog builder and JSON Schema pass strict JSONSchemaGate and XGrammar compilation")
    func catalogPromptAndStrictXGrammarSchema() throws {
        let baseSpec = try ComposeFile.parse(Self.sampleComposeYAML, file: "desk.yaml")
        let catalog = ComposeGraphCapabilityCatalog.from(spec: baseSpec, tools: ["status", "basalt_ocr"])
        #expect(catalog.modelNames == ["chat", "jev"])
        #expect(catalog.documentPerceivers == ["apple-vision", "chat"])
        #expect(catalog.audioPerceivers == ["speech-analyzer", "chat"])
        #expect(catalog.tools == ["status", "basalt_ocr"])

        let schema = ComposeGraphSchemaBuilder.jsonSchema(for: catalog)
        let prepared = try JSONSchemaGate.prepare(schema, strict: true)
        #expect(prepared.relaxations.isEmpty)
        _ = try GrammarConstraint(tokenizer: SchemaCheck.bytes, jsonSchema: prepared.schema)
        #expect(try SchemaCheck.accepts(schema, Self.validGraphJSON, strict: true))
        #expect(try !SchemaCheck.accepts(schema, #"{"steps":[]}"#, strict: true))
        #expect(try !SchemaCheck.accepts(schema, #"{"steps":[{"id":"a","type":"bogus"}],"output":"a"}"#, strict: true))

        let prompt = ComposeGraphGeneratorCore.buildSystemPrompt(catalog: catalog, graphName: "default")
        #expect(prompt.contains("chat (local)"))
        #expect(prompt.contains("jev (cloud)"))
        #expect(prompt.contains("apple-vision"))
        #expect(prompt.contains("basalt_ocr"))
        #expect(prompt.contains("semantic_cache"))
        #expect(prompt.contains("needs may reference earlier step ids only"))
    }

    @Test("Valid generated JSON converts to ComposeGraphSpec and round-trips through ComposeFile.parse")
    func validGraphRoundTrips() throws {
        let baseSpec = try ComposeFile.parse(Self.sampleComposeYAML, file: "desk.yaml")
        let catalog = ComposeGraphCapabilityCatalog.from(spec: baseSpec, tools: ["status", "basalt_ocr"])
        let parsed = try ComposeGraphGeneratorCore.parseAndValidate(
            jsonText: Self.validGraphJSON,
            graphName: "default",
            catalog: catalog,
            baseSpec: baseSpec
        ).get()
        #expect(parsed.graph.steps.count == 6)
        #expect(parsed.graph.output == "answer")
        #expect(parsed.graph.budget?.maxModelCalls == 6)
        #expect(parsed.graph.steps[3].timeoutSeconds == 30)
        #expect(parsed.graph.steps[3].retry?.max == 1)
        #expect(parsed.graph.steps[3].onError == .skip)
        let reparsed = try ComposeFile.parse(parsed.yaml, file: "generated.yaml")
        #expect(reparsed.issues.isEmpty)
        #expect(reparsed.graphs["default"]?.steps.count == 6)
    }

    @Test("Validator rejects cyclic/backward needs, missing models, unknown tools, bad templates, bad budgets, and missing outputs", arguments: [
        (#"{"steps":[{"id":"a","type":"model","model":"chat","needs":["b"]},{"id":"b","type":"model","model":"chat"}],"output":"b"}"#, "must be an earlier step"),
        (#"{"steps":[{"id":"a","type":"model","model":"chat","needs":["a"]}],"output":"a"}"#, "must be an earlier step"),
        (#"{"steps":[{"id":"a","type":"model","model":"ghost"}],"output":"a"}"#, "not a model declared"),
        (#"{"steps":[{"id":"a","type":"tool","tool":"ext:bad"}],"output":"a"}"#, "in-process basalt MCP tool name"),
        (#"{"steps":[{"id":"a","type":"tool","tool":"unknown_tool"}],"output":"a"}"#, "not an available in-process MCP tool"),
        (#"{"steps":[{"id":"a","type":"model","model":"chat"},{"id":"b","type":"model","model":"chat","in":{"prompt":"{{a}}"}}],"output":"b"}"#, "must appear in needs"),
        (#"{"steps":[{"id":"a","type":"model","model":"chat","in":{"prompt":"{{$input.nope}}"}}],"output":"a"}"#, "unknown input field"),
        (#"{"budget":{"max_model_calls":0},"steps":[{"id":"a","type":"model","model":"chat"}],"output":"a"}"#, "must be positive"),
        (#"{"steps":[{"id":"a","type":"model","model":"chat"}],"output":"missing"}"#, "is not a step declared"),
        (#"{"steps":[{"id":"a","type":"model","model":"chat","on_error":"b"},{"id":"b","type":"model","model":"chat","needs":["a"]}],"output":"b"}"#, "cannot depend on"),
        (#"not-json"#, "failed to decode graph JSON"),
    ])
    func rejectsInvalidGraphs(_ json: String, _ expectedDiagnostic: String) throws {
        let baseSpec = try ComposeFile.parse(Self.sampleComposeYAML, file: "desk.yaml")
        let catalog = ComposeGraphCapabilityCatalog.from(spec: baseSpec, tools: ["status"])
        let result = ComposeGraphGeneratorCore.parseAndValidate(jsonText: json, graphName: "default", catalog: catalog, baseSpec: baseSpec)
        switch result {
        case .success:
            Issue.record("expected validation failure for \(json)")
        case .failure(let failure):
            #expect(failure.summary.contains(expectedDiagnostic), "expected '\(expectedDiagnostic)' in '\(failure.summary)'")
        }
    }

    @Test("ComposeGraphGenerator retries with validation diagnostics and accepts corrected graph")
    func retryWithValidationFeedback() async throws {
        let baseSpec = try ComposeFile.parse(Self.sampleComposeYAML, file: "desk.yaml")
        let catalog = ComposeGraphCapabilityCatalog.from(spec: baseSpec, tools: ["status"])
        let seenRequests = Mutex<[GenerationRequest]>([])
        let badJSON = #"{"steps":[{"id":"read","type":"perceive","documents":["apple-vision"],"in":{"files":"$input.attachments"}},{"id":"answer","type":"model","model":"chat","in":{"prompt":"{{read}}"}}],"output":"answer"}"#
        let fixedJSON = #"{"steps":[{"id":"read","type":"perceive","documents":["apple-vision"],"in":{"files":"$input.attachments"}},{"id":"answer","type":"model","model":"chat","needs":["read"],"in":{"prompt":"{{read}}\n{{$input.text}}"}}],"output":"answer"}"#

        let generator = ComposeGraphGenerator { request throws(BasaltError) in
            let attempt = seenRequests.withLock {
                $0.append(request)
                return $0.count
            }
            return Self.mockResponse(attempt == 1 ? badJSON : fixedJSON)
        }

        let outcome = try await generator.generate(
            ComposeGraphGeneratorCore.Request(
                prompt: "Read attachments and answer",
                maxAttempts: 3,
                seed: 7
            ),
            catalog: catalog,
            baseSpec: baseSpec
        )
        #expect(outcome.attempts == 2)
        #expect(outcome.diagnostics.count == 1)
        #expect(outcome.diagnostics[0].contains("must appear in needs"))

        let recorded = seenRequests.withLock { $0 }
        #expect(recorded.count == 2)
        if case .jsonSchema(_, let strict)? = recorded[0].responseFormat {
            #expect(strict)
        } else {
            Issue.record("expected .jsonSchema responseFormat")
        }
        #expect(recorded[0].enableThinking == false)
        #expect(recorded[0].seed == 7)
        #expect(recorded[1].prompt.contains("must appear in needs"))

        let reparsed = try ComposeFile.parse(outcome.yaml, file: "retry.yaml")
        #expect(reparsed.issues.isEmpty)
        #expect(reparsed.graphs["default"]?.steps.count == 2)
    }

    @Test("ComposeGraphGenerator fails cleanly when validation attempts are exhausted")
    func exhaustsRetries() async throws {
        let generator = ComposeGraphGenerator { _ throws(BasaltError) in
            Self.mockResponse(#"{"steps":[{"id":"a","type":"model","model":"missing"}],"output":"a"}"#)
        }
        do {
            _ = try await generator.generate(prompt: "Answer a question", maxAttempts: 2)
            Issue.record("expected ComposeGraphGenerator to throw after exhausting retries")
        } catch {
            guard case .invalidRequestStructure(let details) = error else {
                Issue.record("expected invalidRequestStructure, got \(error)")
                return
            }
            #expect(details.contains("2 attempt(s)"))
            #expect(details.contains("not a model declared"))
        }
    }
}

extension ComposeV3GeneratorTests {
    @Test("TinyModel engine compiles Compose v3 graph schema into XGrammar and generates constrained JSON")
    func tinyModelXGrammarGeneration() async throws {
        let engine = try await ConstrainedModel.engine()
        let catalog = ComposeGraphCapabilityCatalog.from(spec: nil, defaultModelId: "tiny-qwen3", tools: ["status"])
        let schema = ComposeGraphSchemaBuilder.jsonSchema(for: catalog)
        let prepared = try JSONSchemaGate.prepare(schema, strict: true)
        let vocabulary = try await engine.loadedGrammarVocabulary().get()
        _ = try GrammarConstraint(tokenizer: vocabulary.tokenizer, jsonSchema: prepared.schema)

        var req = GenerationRequest(prompt: "Build a one-step chat graph.", maxTokens: 48, temperature: 0)
        req.enableThinking = false
        req.responseFormat = .jsonSchema(schema, strict: true)
        let response = try await engine.generate(request: req)
        #expect(!response.generatedText.isEmpty)
        if response.finishReason == .stop {
            #expect(try SchemaCheck.accepts(schema, response.generatedText, strict: true))
        } else {
            #expect(response.generatedText.first == "{")
        }

        let generator = ComposeGraphGenerator(engine: engine)
        do {
            let outcome = try await generator.generate(
                ComposeGraphGeneratorCore.Request(prompt: "Answer with chat", maxAttempts: 1, maxTokens: 48, temperature: 0),
                catalog: catalog
            )
            #expect(!outcome.yaml.isEmpty)
        } catch {
            #expect("\(error)".contains("failed validation after 1 attempt(s)"))
        }
    }
}

extension ComposeV3GeneratorTests {

    @Test("CLI compose generate validates options, parses --file, and writes Compose v3 YAML to --out")
    func cliGenerateCommand() async throws {
        let parsed = try ComposeCommand.Generate.parse([
            "--prompt", "Summarize documents",
            "--file", "desk.yaml",
            "--out", "out.yaml",
            "--graph", "side-graph",
            "--max-attempts", "4",
        ])
        #expect(parsed.prompt == "Summarize documents")
        #expect(parsed.file == "desk.yaml")
        #expect(parsed.out == "out.yaml")
        #expect(parsed.graphName == "side-graph")
        #expect(parsed.maxAttempts == 4)

        #expect(throws: (any Error).self) { _ = try ComposeCommand.Generate.parse(["--prompt", "   "]) }
        #expect(throws: (any Error).self) { _ = try ComposeCommand.Generate.parse(["--prompt", "ok", "--max-attempts", "0"]) }
        #expect(throws: (any Error).self) { _ = try ComposeCommand.Generate.parse(["--prompt", "ok", "--max-attempts", "7"]) }
        #expect(throws: (any Error).self) { _ = try ComposeCommand.Generate.parse(["--prompt", "ok", "--max-tokens", "0"]) }
        #expect(throws: (any Error).self) { _ = try ComposeCommand.Generate.parse(["--prompt", "ok", "--temperature", "-0.1"]) }
        #expect(throws: (any Error).self) { _ = try ComposeCommand.Generate.parse(["--prompt", "ok", "--set", "broken"]) }

        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("compose-gen-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let inputFile = dir.appendingPathComponent("compose.yaml")
        let outputFile = dir.appendingPathComponent("generated.yaml")
        try Self.sampleComposeYAML.write(to: inputFile, atomically: true, encoding: .utf8)

        let generator = ComposeGraphGenerator { _ throws(BasaltError) in
            Self.mockResponse(Self.validGraphJSON)
        }
        let command = try ComposeCommand.Generate.parse([
            "--prompt", "Build research desk",
            "--file", inputFile.path,
            "--out", outputFile.path,
        ])
        let yaml = try await command.execute(generator: generator)
        try yaml.write(to: outputFile, atomically: true, encoding: .utf8)
        let written = try String(contentsOf: outputFile, encoding: .utf8)
        let reparsed = try ComposeFile.parse(written, file: outputFile.path)
        #expect(reparsed.issues.isEmpty)
        #expect(reparsed.graphs["default"]?.steps.count == 6)
    }

    @Test("REST POST /v1/compose/generate generates validated YAML, retries failures, checks auth, and aligns middleware limits")
    func restComposeGenerate() async throws {
        let engine = MockInferenceEngine()
        let count = Mutex(0)
        await engine.setResponder { request in
            let n = count.withLock {
                $0 += 1
                return $0
            }
            if case .jsonSchema = request.responseFormat {} else {
                return "not constrained"
            }
            if n == 1 {
                return #"{"steps":[{"id":"a","type":"model","model":"missing"}],"output":"a"}"#
            }
            return #"{"steps":[{"id":"a","type":"model","model":"chat","in":{"prompt":"{{$input.text}}"}}],"output":"a"}"#
        }
        let orchestrator = ModelOrchestratorActor(engine: engine)
        try await orchestrator.loadModel(path: "mock")

        var control = ComposeControl(
            status: { ComposeStatus(name: "desk", pipelines: ["default"], models: [], spentToday: 0) },
            apply: { _ throws(BasaltError) in ComposeDiff() }
        )
        control.parseSpec = { apply throws(BasaltError) in
            try ComposeHost.parse(apply)
        }
        let config = try ServerConfig(
            modelPath: "mock",
            apiKey: "admin-secret",
            access: .init(virtualKeys: [VirtualKey(key: "vk-secret", id: "vk1")])
        )
        let server = RESTServer(orchestrator: orchestrator, config: config)
            .withPipelines(nil, compose: control)

        let body = try JSONSerialization.data(withJSONObject: [
            "prompt": "Answer user question with chat",
            "yaml": Self.sampleComposeYAML,
            "max_attempts": 3,
        ])

        try await Application(router: server.makeRouter()).test(.router) { client in
            try await client.execute(
                uri: "/v1/compose/generate",
                method: .post,
                headers: [.contentType: "application/json", .authorization: "Bearer vk-secret"],
                body: ByteBuffer(bytes: body)
            ) { res in
                #expect(res.status == .forbidden)
            }

            try await client.execute(
                uri: "/v1/compose/generate",
                method: .post,
                headers: [.contentType: "application/json", .authorization: "Bearer admin-secret"],
                body: ByteBuffer(bytes: body)
            ) { res in
                #expect(res.status == .ok)
                let obj = try #require(try JSONSerialization.jsonObject(with: Data(buffer: res.body)) as? [String: Any])
                #expect(obj["graph_name"] as? String == "default")
                #expect(obj["attempts"] as? Int == 2)
                #expect(obj["steps_count"] as? Int == 1)
                #expect(obj["output"] as? String == "a")
                let yaml = try #require(obj["yaml"] as? String)
                let reparsed = try ComposeFile.parse(yaml, file: "rest.yaml")
                #expect(reparsed.issues.isEmpty)
            }

            let badPayload = try JSONSerialization.data(withJSONObject: ["prompt": "  "])
            try await client.execute(
                uri: "/v1/compose/generate",
                method: .post,
                headers: [.contentType: "application/json", .authorization: "Bearer admin-secret"],
                body: ByteBuffer(bytes: badPayload)
            ) { res in
                #expect(res.status == .badRequest)
            }
        }

        #expect(JSONNestingLimitMiddleware<BasicRequestContext>.bodyLimit(for: "/v1/compose/generate") == ComposeController.bodyLimit)
        #expect(JSONNestingLimitMiddleware<BasicRequestContext>.bodyLimit(for: "/api/v1/compose/generate") == ComposeController.bodyLimit)
    }
}

extension ComposeV3GeneratorTests {
    @Test("P0-1: ComposeSlot.control wires parseSpec and serves POST /v1/compose/generate with yaml")
    func composeSlotControlWiresParseSpec() async throws {
        let baseSpec = try ComposeFile.parse(Self.sampleComposeYAML, file: "desk.yaml")
        let slot = ComposeSlot(spec: baseSpec, cloudGate: CloudGate(limits: [:], storage: nil), key: { _ in "" })
        let parseSpec = try #require(slot.control.parseSpec)
        let parsed = try await parseSpec(ComposeApply(yaml: Self.sampleComposeYAML))
        #expect(parsed.name == "desk")
        #expect(parsed.graphs["default"] != nil)

        let engine = MockInferenceEngine()
        await engine.setResponder { _ in
            #"{"steps":[{"id":"a","type":"model","model":"chat","in":{"prompt":"{{$input.text}}"}}],"output":"a"}"#
        }
        let orchestrator = ModelOrchestratorActor(engine: engine)
        try await orchestrator.loadModel(path: "mock")
        let server = RESTServer(orchestrator: orchestrator, config: try ServerConfig(modelPath: "mock"))
            .withPipelines(nil, compose: slot.control)
        let payload = try JSONSerialization.data(withJSONObject: ["prompt": "Answer", "yaml": Self.sampleComposeYAML])
        try await Application(router: server.makeRouter()).test(.router) { client in
            try await client.execute(
                uri: "/v1/compose/generate",
                method: .post,
                headers: [.contentType: "application/json"],
                body: ByteBuffer(bytes: payload)
            ) { res in
                #expect(res.status == .ok)
            }
        }
    }

    @Test("P1-1: Empty tools blocks tool property in schema and validation; defaultInProcessTools excludes introspect")
    func emptyToolsAndIntrospectGating() throws {
        #expect(!ComposeGraphCapabilityCatalog.defaultInProcessTools.contains("introspect"))
        let baseSpec = try ComposeFile.parse(Self.sampleComposeYAML, file: "desk.yaml")
        let noToolsCatalog = ComposeGraphCapabilityCatalog.from(spec: baseSpec, tools: [])
        let schema = ComposeGraphSchemaBuilder.jsonSchema(for: noToolsCatalog)
        let prepared = try JSONSchemaGate.prepare(schema, strict: true)
        #expect(prepared.relaxations.isEmpty)
        let toolJSON = #"{"steps":[{"id":"t","type":"tool","tool":"status"}],"output":"t"}"#
        #expect(try !SchemaCheck.accepts(schema, toolJSON, strict: true))

        switch ComposeGraphGeneratorCore.parseAndValidate(jsonText: toolJSON, graphName: "default", catalog: noToolsCatalog, baseSpec: baseSpec) {
        case .success:
            Issue.record("expected empty tools catalog to reject tool step")
        case .failure(let failure):
            #expect(failure.summary.contains("not an available in-process MCP tool"))
        }
    }

    @Test("P1-2: Strict when/routes schemas, mapping key checks, stray cross-type rejection, and lifter escaping")
    func strictSchemasKeysStrayFieldsAndLifterEscaping() throws {
        let baseSpec = try ComposeFile.parse(Self.sampleComposeYAML, file: "desk.yaml")
        let catalog = ComposeGraphCapabilityCatalog.from(spec: baseSpec, tools: ["status"])
        let schema = ComposeGraphSchemaBuilder.jsonSchema(for: catalog)
        #expect(try !SchemaCheck.accepts(schema, #"{"steps":[{"id":"a","type":"model","model":"chat","when":{"bogus":true}}],"output":"a"}"#, strict: true))
        #expect(try !SchemaCheck.accepts(schema, #"{"steps":[{"id":"a","type":"model","routes":[{"model":"chat","bogus":1}]}],"output":"a"}"#, strict: true))
        #expect(try SchemaCheck.accepts(schema, #"{"steps":[{"id":"a","type":"model","routes":[{"when":{"modality":"text","prompt_tokens":{"over":100}},"model":"chat"},{"model":"chat"}]}],"output":"a"}"#, strict: true))

        let badCases: [(String, String)] = [
            (#"{"steps":[{"id":"a","type":"model","model":"chat","in":{"bad key":"x"}}],"output":"a"}"#, "input key"),
            (#"{"steps":[{"id":"a","type":"model","model":"chat","in":{"payload":{"bad: key":1}}}],"output":"a"}"#, "object key"),
            (#"{"steps":[{"id":"a","type":"model","model":"chat","when":{"decide":{"bad key":"ok"}}}],"output":"a"}"#, "decide key"),
            (#"{"steps":[{"id":"a","type":"model","model":"chat","tool":"status"}],"output":"a"}"#, "only valid on tool steps"),
            (#"{"steps":[{"id":"a","type":"tool","tool":"status","model":"chat"}],"output":"a"}"#, "only valid on model steps"),
            (#"{"steps":[{"id":"a","type":"approve","temperature":0.5}],"output":"a"}"#, "only valid on model steps"),
            (#"{"steps":[{"id":"a","type":"perceive","cascade":["chat"]}],"output":"a"}"#, "only valid on decide steps"),
        ]
        for (json, expected) in badCases {
            switch ComposeGraphGeneratorCore.parseAndValidate(jsonText: json, graphName: "default", catalog: catalog, baseSpec: baseSpec) {
            case .success:
                Issue.record("expected rejection for \(json)")
            case .failure(let failure):
                #expect(failure.summary.contains(expected), "expected '\(expected)' in '\(failure.summary)'")
            }
        }

        let escaped = ComposeGraphLifter.yamlScalar("a\rb\tc\u{07}d")
        #expect(escaped == #""a\rb\tc\x07d""#)
        #expect(ComposeGraphLifter.yamlKey("bad: key\n") == #""bad: key\n""#)
        #expect(ComposeGraphLifter.yamlKey("true") == #""true""#)
        #expect(ComposeGraphLifter.yamlKey("prompt") == "prompt")
    }
}

extension ComposeV3GeneratorTests {
    @Test("P1-3a: Full ComposeSpec.issues enforces cloudIssues, roleIssues, and adapter base binding")
    func fullSpecIssuesEnforced() throws {
        let cloudNoKeyCatalog = ComposeGraphCapabilityCatalog(
            models: [.init(name: "jev", source: "cloud:openrouter/openai/gpt-5-mini", isCloud: true)],
            tools: []
        )
        let useJevJSON = #"{"steps":[{"id":"a","type":"model","model":"jev"}],"output":"a"}"#
        if case .failure(let failure) = ComposeGraphGeneratorCore.parseAndValidate(jsonText: useJevJSON, catalog: cloudNoKeyCatalog, baseSpec: nil) {
            #expect(failure.summary.contains("api_key_env"))
        } else {
            Issue.record("expected cloudIssues rejection for missing api_key_env")
        }

        let geminiYAML = """
            version: 3
            name: gem-desk
            models:
              chat: { source: org/chat }
              gem: { source: cloud:gemini/gemini-2.5-flash, api_key_env: GEMINI_API_KEY }
            graphs:
              default:
                steps:
                  - { id: r, type: decide, cascade: [gem, chat] }
                  - { id: a, type: model, model: chat, needs: [r] }
                output: a
            """
        let gemSpec = try ComposeFile.parse(geminiYAML, file: "gem.yaml")
        let gemCatalog = ComposeGraphCapabilityCatalog.from(spec: gemSpec, tools: [])
        let badGeminiRole = #"{"steps":[{"id":"a","type":"model","model":"gem"}],"output":"a"}"#
        if case .failure(let failure) = ComposeGraphGeneratorCore.parseAndValidate(jsonText: badGeminiRole, catalog: gemCatalog, baseSpec: gemSpec) {
            #expect(failure.summary.contains("cloud:gemini"))
        } else {
            Issue.record("expected roleIssues rejection for cloud:gemini in model step")
        }

        let adapterYAML = """
            version: 3
            name: ad-desk
            models:
              chat: { source: org/chat }
              other: { source: org/other }
            adapters:
              tone:
                base: other
                method: lora
                corpus: { source: "nemotron:math" }
            graphs:
              default:
                steps:
                  - { id: a, type: model, model: chat }
                output: a
            """
        let adSpec = try ComposeFile.parse(adapterYAML, file: "ad.yaml")
        let adCatalog = ComposeGraphCapabilityCatalog.from(spec: adSpec, tools: [])
        let mismatchJSON = #"{"steps":[{"id":"a","type":"model","model":"chat","adapter":"tone"}],"output":"a"}"#
        if case .failure(let failure) = ComposeGraphGeneratorCore.parseAndValidate(jsonText: mismatchJSON, catalog: adCatalog, baseSpec: adSpec) {
            #expect(failure.summary.contains("belongs to base other, not chat"))
        } else {
            Issue.record("expected adapter base mismatch rejection")
        }
    }

    @Test("P1-3b: baseSpec == nil prunes unused models to models: {} and requires default graph")
    func baseNilPruningAndDefaultGraph() throws {
        let toolOnlyCatalog = ComposeGraphCapabilityCatalog.from(spec: nil, defaultModelId: "org/chat", tools: ["status"])
        let toolOnlyJSON = #"{"steps":[{"id":"t","type":"tool","tool":"status"}],"output":"t"}"#
        let parsed = try ComposeGraphGeneratorCore.parseAndValidate(jsonText: toolOnlyJSON, catalog: toolOnlyCatalog, baseSpec: nil).get()
        #expect(parsed.spec.models.isEmpty)
        #expect(parsed.yaml.contains("models: {}"))
        let reparsed = try ComposeFile.parse(parsed.yaml, file: "tool-only.yaml")
        #expect(reparsed.issues.isEmpty)

        if case .failure(let failure) = ComposeGraphGeneratorCore.parseAndValidate(jsonText: toolOnlyJSON, graphName: "side", catalog: toolOnlyCatalog, baseSpec: nil) {
            #expect(failure.summary.contains("default"))
        } else {
            Issue.record("expected non-default graph with baseSpec == nil to fail")
        }
    }

    @Test("P1-1, P1-2, P1-3, P1-5: REST validates model paths, tools, models keys, adapters, and default graph")
    func restValidationGates() async throws {
        let engine = MockInferenceEngine()
        await engine.setResponder { _ in #"{"steps":[{"id":"a","type":"model","model":"chat"}],"output":"a"}"# }
        let orchestrator = ModelOrchestratorActor(engine: engine)
        try await orchestrator.loadModel(path: "mock")
        let server = RESTServer(orchestrator: orchestrator, config: try ServerConfig(modelPath: "mock"))

        let badRequests: [([String: Any], String)] = [
            (["prompt": "hi", "model": "/etc/passwd"], ModelsController.pathRejected),
            (["prompt": "hi", "model": "~/local-model"], ModelsController.pathRejected),
            (["prompt": "hi", "model": "../escape"], ModelsController.pathRejected),
            (["prompt": "hi", "tools": ["introspect"]], "not an allowed in-process MCP tool"),
            (["prompt": "hi", "tools": ["ext:evil"]], "not an allowed in-process MCP tool"),
            (["prompt": "hi", "models": ["bad key": "org/m"]], "model name"),
            (["prompt": "hi", "adapters": ["BadName"]], "adapter name"),
            (["prompt": "hi", "adapters": ["tone"]], "adapters require yaml"),
            (["prompt": "hi", "graph_name": "side"], "graph_name must be 'default'"),
        ]

        let badPayloads: [(Data, String)] = try badRequests.map { payload, expected in
            (try JSONSerialization.data(withJSONObject: payload), expected)
        }

        try await Application(router: server.makeRouter()).test(.router) { client in
            for (data, expected) in badPayloads {
                try await client.execute(
                    uri: "/v1/compose/generate",
                    method: .post,
                    headers: [.contentType: "application/json"],
                    body: ByteBuffer(bytes: data)
                ) { res in
                    #expect(res.status == .badRequest)
                    let obj = try #require(try JSONSerialization.jsonObject(with: Data(buffer: res.body)) as? [String: Any])
                    let message = (obj["error"] as? [String: Any])?["message"] as? String ?? String(buffer: res.body)
                    #expect(message.contains(expected), "expected '\(expected)' in '\(message)'")
                }
            }
        }
    }
}

extension ComposeV3GeneratorTests {
    @Test("P1-4: CLI validates endpoint scheme/host, forwards variables/base, derives tools from mcp, avoids unrelated record fallback")
    func cliEndpointVariablesToolsAndRecordFallback() throws {
        for badEndpoint in ["file:///etc/passwd", "ftp://example.com", "http://", "localhost:8080"] {
            #expect(throws: (any Error).self) {
                _ = try ComposeCommand.Generate.parse(["--prompt", "ok", "--endpoint", badEndpoint])
            }
        }
        let validCmd = try ComposeCommand.Generate.parse([
            "--prompt", "ok",
            "--endpoint", "http://127.0.0.1:8080",
            "--set", "repo=org/model",
            "--profile", "fast",
        ])
        let ctx = ComposeContext.machine.overriding(assignments: validCmd.assignments, profiles: validCmd.profiles).with(base: "/tmp/desk/compose.yaml")
        let body = validCmd.remoteRequestBody(rawYAML: "version: 3", context: ctx)
        #expect((body["variables"] as? [String: String]) == ["repo": "org/model"])
        #expect(body["base"] as? String == "/tmp/desk")
        #expect((body["profiles"] as? [String]) == ["fast"])

        let mcpYAML = """
            version: 3
            name: mcp-test-unique-\(UUID().uuidString.prefix(8).lowercased())
            mcp:
              research_tools: true
              disable: [status]
            models:
              chat: { source: org/chat }
            graphs:
              default:
                steps:
                  - { id: a, type: model, model: chat }
                output: a
            """
        let mcpSpec = try ComposeFile.parse(mcpYAML, file: "mcp.yaml")
        let cmdNoEndpoint = try ComposeCommand.Generate.parse(["--prompt", "ok"])
        let derivedTools = cmdNoEndpoint.localTools(for: mcpSpec)
        #expect(!derivedTools.contains("status"))
        #expect(derivedTools.contains("introspect"))
        #expect(cmdNoEndpoint.resolveEndpointURL(baseSpec: mcpSpec) == nil)
    }

    @Test("P2-1: Request clamping, non-finite temperature, cancellation after generation, schema maxItems, empty name, and fallback output")
    func requestBoundsCancellationSchemaAndGraphChecks() async throws {
        let catalog = ComposeGraphCapabilityCatalog.from(spec: nil, defaultModelId: "org/chat", tools: ["status"])
        let schema = ComposeGraphSchemaBuilder.jsonSchema(for: catalog)
        #expect(schema.contains(#""maxItems":64"#))

        let badTempReq = ComposeGraphGeneratorCore.Request(prompt: "hi", temperature: .infinity)
        do {
            _ = try await ComposeGraphGeneratorCore.generate(request: badTempReq, catalog: catalog) { _ in Self.mockResponse("{}") }
            Issue.record("expected non-finite temperature rejection")
        } catch {
            #expect("\(error)".contains("temperature"))
        }

        let decodedJSON = Data(#"{"prompt":"hi","graphName":"default","maxAttempts":99,"maxTokens":1,"temperature":0}"#.utf8)
        let decodedReq = try JSONDecoder().decode(ComposeGraphGeneratorCore.Request.self, from: decodedJSON)
        let callCount = Mutex(0)
        do {
            _ = try await ComposeGraphGeneratorCore.generate(request: decodedReq, catalog: catalog) { _ in
                callCount.withLock { $0 += 1 }
                return Self.mockResponse("{}")
            }
            Issue.record("expected validation failure after clamped attempts")
        } catch {
            #expect(callCount.withLock { $0 } == 6)
        }

        let (enteredStream, enteredContinuation) = AsyncStream<Void>.makeStream()
        let (releaseStream, releaseContinuation) = AsyncStream<Void>.makeStream()
        let runner = Task<BasaltError?, Never> {
            do {
                _ = try await ComposeGraphGeneratorCore.generate(
                    request: ComposeGraphGeneratorCore.Request(prompt: "hi", maxAttempts: 2),
                    catalog: catalog
                ) { _ in
                    enteredContinuation.yield()
                    enteredContinuation.finish()
                    for await _ in releaseStream { break }
                    return Self.mockResponse(#"{"steps":[{"id":"a","type":"model","model":"chat"}],"output":"a"}"#)
                }
                return nil
            } catch let error as BasaltError {
                return error
            } catch {
                return nil
            }
        }
        for await _ in enteredStream { break }
        runner.cancel()
        releaseContinuation.yield()
        releaseContinuation.finish()
        let cancelError = await runner.value
        guard case .inferenceError("Cancelled")? = cancelError else {
            Issue.record("expected .cancelled, got \(String(describing: cancelError))")
            return
        }
    }

    @Test("P2-1b: Validator rejects empty graph name and fallback-only step as graph.output")
    func emptyGraphNameAndFallbackOutputRejected() {
        let spec = ComposeSpec(name: "t", models: ["chat": .init(source: .local("org/chat"))], answer: "chat")
        let s0 = GraphStepSpec(id: "a", type: .model)
        let emptyNameIssues = ComposeGraphValidator.validateGraph(name: "", graph: ComposeGraphSpec(steps: [s0], output: "a"), spec: spec)
        #expect(emptyNameIssues.contains { $0.message.contains("graph name") })

        var primary = GraphStepSpec(id: "a", type: .model)
        primary.model = "chat"
        primary.onError = .fallback("fb")
        var fb = GraphStepSpec(id: "fb", type: .model)
        fb.model = "chat"
        let fbOutIssues = ComposeGraphValidator.validateGraph(name: "default", graph: ComposeGraphSpec(steps: [primary, fb], output: "fb"), spec: spec)
        #expect(fbOutIssues.contains { $0.path == "graphs.default.output" && $0.message.contains("fallback-only") })
    }
}
