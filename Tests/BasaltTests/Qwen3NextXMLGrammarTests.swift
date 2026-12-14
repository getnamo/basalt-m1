import Foundation
import Testing
import MLXLMCommon
import MLXGuidedGeneration
@testable import BasaltCore
@testable import BasaltInference

@Suite("Qwen3-Coder-Next XML tool-call EBNF grammar for forced and required tool_choice (#642 P4)")
struct Qwen3NextXMLGrammarTests {
    static let pingTool = ToolDefinition(
        name: "Ping",
        description: "Check liveness.",
        parametersJSON: #"{"type": "object", "properties": {}, "required": []}"#)

    static let untypedTool = ToolDefinition(name: "Echo", description: "Echo arbitrary parameters.")

    static func accepts(_ ebnf: String, _ text: String) throws -> Bool {
        let grammar = try GrammarConstraint(tokenizer: SchemaCheck.bytes, grammar: ebnf)
        for byte in text.utf8 {
            guard (try? grammar.commitToken(Int32(byte))) != nil else { return false }
        }
        return try grammar.computeMask().mask.allows(256)
    }

    static func allowsOnlyEOS(_ ebnf: String, after text: String) throws -> Bool {
        let grammar = try GrammarConstraint(tokenizer: SchemaCheck.bytes, grammar: ebnf)
        for byte in text.utf8 {
            guard (try? grammar.commitToken(Int32(byte))) != nil else { return false }
        }
        let mask = try grammar.computeMask().mask
        return mask.allows(256) && !(0 ..< 256).contains { mask.allows($0) }
    }

    @Test("A forced tool with zero declared properties compiles to an exact empty-body XML call and rejects extra parameters or prose")
    func zeroParameterTool() throws {
        let ebnf = try #require(XMLToolGrammar.forTool(Self.pingTool))
        #expect(!ebnf.contains("xml_param_value"))
        #expect(!ebnf.contains("xml_any_param"))
        let valid = Qwen3NextTools.call("Ping", [])
        #expect(try Self.accepts(ebnf, valid))
        #expect(try Self.allowsOnlyEOS(ebnf, after: valid))
        #expect(try !Self.accepts(ebnf, Qwen3NextTools.call("Ping", [("host", "localhost")])))
        #expect(try !Self.accepts(ebnf, "pong"))
        #expect(try !Self.accepts(ebnf, Qwen3NextTools.call("Other", [])))

        let pingSpec = Qwen3NextTools.Tool(name: "Ping", description: "Check liveness.", parameters: [])
        #expect(Qwen3NextTools.parse([valid], tools: [pingSpec]) == Qwen3NextTools.Parsed(
            calls: [Qwen3NextTools.function("Ping", [:])]))
    }

    @Test("An untyped tool with nil parametersJSON accepts both an empty call and arbitrary parameter blocks while rejecting prose or another tool")
    func untypedToolAcceptsZeroOrMoreParameters() throws {
        let ebnf = try #require(XMLToolGrammar.forTool(Self.untypedTool))
        let empty = Qwen3NextTools.call("Echo", [])
        let populated = Qwen3NextTools.call("Echo", [("message", "hello"), ("count", "3")])
        #expect(try Self.accepts(ebnf, empty))
        #expect(try Self.accepts(ebnf, populated))
        #expect(try !Self.accepts(ebnf, "hello"))
        #expect(try !Self.accepts(ebnf, Qwen3NextTools.call("Ping", [])))
    }

    @Test("A forced Read tool accepts required-only and required-plus-optional calls, reaches an EOS-only mask, and rejects prose, wrong tools, missing required keys, bad integers, unknown keys and embedded </parameter> breakouts")
    func forcedReadToolValidation() throws {
        let ebnf = try #require(XMLToolGrammar.forTool(Qwen3NextTools.read.definition))
        let requiredOnly = Qwen3NextTools.call("Read", [("file_path", "README.md")])
        let withOffset = Qwen3NextTools.call("Read", [("file_path", "README.md"), ("offset", "42")])
        let withAll = Qwen3NextTools.call("Read", [("file_path", "README.md"), ("limit", "20"), ("offset", "42")])

        #expect(try Self.accepts(ebnf, requiredOnly))
        #expect(try Self.allowsOnlyEOS(ebnf, after: requiredOnly))
        #expect(try Self.accepts(ebnf, withOffset))
        #expect(try Self.accepts(ebnf, withAll))

        #expect(try !Self.accepts(ebnf, "Let me read README.md."))
        #expect(try !Self.accepts(ebnf, Qwen3NextTools.call("Bash", [("command", "ls")])))
        #expect(try !Self.accepts(ebnf, Qwen3NextTools.call("Read", [("offset", "42")])))
        #expect(try !Self.accepts(ebnf, Qwen3NextTools.call("Read", [("file_path", "README.md"), ("offset", "forty")])))
        #expect(try !Self.accepts(ebnf, Qwen3NextTools.call("Read", [("file_path", "README.md"), ("extra", "1")])))
        #expect(try !Self.accepts(ebnf, "<tool_call>\n<function=Read>\n<parameter=file_path>\nREADME.md</parameter>extra\n</parameter>\n</function>\n</tool_call>"))
        #expect(try !Self.accepts(ebnf, requiredOnly + "\nextra"))

        #expect(Qwen3NextTools.parse([requiredOnly]) == Qwen3NextTools.Parsed(
            calls: [Qwen3NextTools.function("Read", ["file_path": .string("README.md")])]))
        #expect(Qwen3NextTools.parse([withAll]) == Qwen3NextTools.Parsed(
            calls: [Qwen3NextTools.function("Read", ["file_path": .string("README.md"), "limit": .int(20), "offset": .int(42)])]))
    }

    @Test("A forced tool accepts multi-line code and literal </function>, <parameter=x> and </tool_call> markup inside string parameter values, and every accepted call round-trips through the xmlFunction parser")
    func multilineCodeAndLiteralMarkupRoundTrip() throws {
        let editEBNF = try #require(XMLToolGrammar.forTool(Qwen3NextTools.edit.definition))
        let editCall = Qwen3NextTools.call("Edit", [
            ("file_path", "Sources/App/Budget.swift"),
            ("new_string", Qwen3NextToolCallTests.code),
            ("old_string", "return total"),
            ("replace_all", "true"),
        ])
        #expect(try Self.accepts(editEBNF, editCall))
        #expect(try !Self.accepts(editEBNF, Qwen3NextTools.call("Edit", [
            ("file_path", "a.swift"), ("new_string", "b"), ("old_string", "a"), ("replace_all", "yes"),
        ])))
        #expect(Qwen3NextTools.parse([editCall]) == Qwen3NextTools.Parsed(calls: [Qwen3NextTools.function("Edit", [
            "file_path": .string("Sources/App/Budget.swift"),
            "old_string": .string("return total"),
            "new_string": .string(Qwen3NextToolCallTests.code),
            "replace_all": .bool(true),
        ])]))

        let bashEBNF = try #require(XMLToolGrammar.forTool(Qwen3NextTools.bash.definition))
        let markupCommands = [
            "echo '</function>' && cat notes.txt",
            "grep -n '<parameter=x>' Sources",
            "printf '%s' '</tool_call>'",
        ]
        for command in markupCommands {
            let payload = Qwen3NextTools.call("Bash", [("command", command)])
            #expect(try Self.accepts(bashEBNF, payload), "\(command)")
            #expect(Qwen3NextTools.parse([payload]) == Qwen3NextTools.Parsed(
                calls: [Qwen3NextTools.function("Bash", ["command": .string(command)])]))
        }
    }

    @Test("EBNF string literal escaping handles quotes, backslashes, newlines, tabs and control bytes, and reordered schema properties yield identical grammars")
    func escapingAndDeterministicOrdering() throws {
        #expect(XMLToolGrammar.escapeLiteral("a\"b\\c\nd\re\tf\0") == #"a\"b\\c\nd\re\tf\0"#)
        #expect(XMLToolGrammar.escapeLiteral("\u{0007}") == #"\u0007"#)

        let first = ToolDefinition(
            name: "Search",
            parametersJSON: #"{"type": "object", "properties": {"z": {"type": "number"}, "a": {"type": "string"}}, "required": ["z", "a"]}"#)
        let reordered = ToolDefinition(
            name: "Search",
            parametersJSON: #"{"required": ["a", "z"], "properties": {"a": {"type": "string"}, "z": {"type": "number"}}, "type": "object"}"#)
        let firstEBNF = try #require(XMLToolGrammar.forTool(first))
        #expect(firstEBNF == XMLToolGrammar.forTool(reordered))
        #expect(try Self.accepts(firstEBNF, Qwen3NextTools.call("Search", [("a", "query"), ("z", "-0.25")])))
        #expect(try Self.accepts(firstEBNF, Qwen3NextTools.call("Search", [("a", "query"), ("z", "1.5E+3")])))
        #expect(try !Self.accepts(firstEBNF, Qwen3NextTools.call("Search", [("a", "query"), ("z", "nan")])))

        let quoted = ToolDefinition(
            name: "Quote",
            parametersJSON: #"{"type": "object", "properties": {"label": {"type": "string", "enum": ["say \"hi\"", "a\\b", "line1\nline2"]}, "level": {"type": "integer", "enum": [1, 2]}}, "required": ["label"]}"#)
        let ebnf = try #require(XMLToolGrammar.forTool(quoted))
        #expect(try Self.accepts(ebnf, Qwen3NextTools.call("Quote", [("label", "say \"hi\""), ("level", "2")])))
        #expect(try Self.accepts(ebnf, Qwen3NextTools.call("Quote", [("label", "a\\b")])))
        #expect(try Self.accepts(ebnf, Qwen3NextTools.call("Quote", [("label", "line1\nline2")])))
        #expect(try !Self.accepts(ebnf, Qwen3NextTools.call("Quote", [("label", "other")])))
        #expect(try !Self.accepts(ebnf, Qwen3NextTools.call("Quote", [("label", "a\\b"), ("level", "3")])))
    }
}

extension Qwen3NextXMLGrammarTests {
    @Test("Schema edge cases: additionalProperties, required keys outside properties, responseFormat helpers and invalid schemas")
    func schemaEdgeCasesAndResponseFormat() throws {
        let extensible = ToolDefinition(
            name: "Run",
            parametersJSON: #"{"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"], "additionalProperties": true}"#)
        let extensibleEBNF = try #require(XMLToolGrammar.forTool(extensible))
        #expect(XMLToolGrammar.responseFormat(for: extensible) == .grammar(extensibleEBNF))
        #expect(try Self.accepts(extensibleEBNF, Qwen3NextTools.call("Run", [("cmd", "ls"), ("cwd", "/tmp")])))
        #expect(try !Self.accepts(extensibleEBNF, Qwen3NextTools.call("Run", [("cwd", "/tmp")])))

        let requiredOnly = ToolDefinition(
            name: "Notify",
            parametersJSON: #"{"type": "object", "required": ["target"], "additionalProperties": false}"#)
        let requiredEBNF = try #require(XMLToolGrammar.forTool(requiredOnly))
        #expect(try Self.accepts(requiredEBNF, Qwen3NextTools.call("Notify", [("target", "ops")])))
        #expect(try !Self.accepts(requiredEBNF, Qwen3NextTools.call("Notify", [])))

        #expect(XMLToolGrammar.forTool(ToolDefinition(name: "")) == nil)
        #expect(XMLToolGrammar.forTool(ToolDefinition(name: "Bad", parametersJSON: "not json")) == nil)
        #expect(XMLToolGrammar.forTool(ToolDefinition(name: "Bad", parametersJSON: #"{"type": "string"}"#)) == nil)
        #expect(XMLToolGrammar.forTool(ToolDefinition(name: "Bad", parametersJSON: #"{"$ref": "https://example.com/s.json"}"#)) == nil)
        #expect(XMLToolGrammar.forTool(ToolDefinition(name: "Bad", parametersJSON: #"{"type": "object", "required": [1]}"#)) == nil)
        #expect(XMLToolGrammar.forTool(ToolDefinition(name: "Bad", parametersJSON: #"{"type": "object", "additionalProperties": 42}"#)) == nil)
    }

    @Test("resolveConstraint routes only xmlFunction forced tools through XMLToolGrammar while leaving JSON models and response_format untouched")
    func constraintResolutionRouting() throws {
        let read = Qwen3NextTools.read.definition
        let forcedRequest = GenerationRequest(prompt: "p", tools: [read]).with {
            $0.toolChoice = ToolChoice(forcedTool: "Read")
        }
        let xmlResolved = XMLToolGrammar.resolveConstraint(for: forcedRequest, toolCallFormat: .xmlFunction)
        guard case .constrained(let xmlFormat, let xmlForced, let xmlRawJSON) = xmlResolved,
              case .grammar(let ebnf) = xmlFormat else {
            Issue.record("expected XML grammar resolution, got \(xmlResolved)")
            return
        }
        #expect(xmlForced == "Read")
        #expect(xmlRawJSON == nil)
        #expect(ebnf == XMLToolGrammar.forTool(read))

        let jsonResolved = XMLToolGrammar.resolveConstraint(for: forcedRequest, toolCallFormat: .json)
        #expect(jsonResolved == .constrained(
            format: .jsonSchema(try #require(read.parametersJSON)),
            forcedToolName: "Read",
            rawJSONToolName: "Read"))
        #expect(XMLToolGrammar.resolveConstraint(for: forcedRequest, toolCallFormat: nil) == jsonResolved)

        let brokenRequest = GenerationRequest(
            prompt: "p",
            tools: [ToolDefinition(name: "Bad", parametersJSON: #"{"$ref": "https://example.com/s.json"}"#)]
        ).with {
            $0.toolChoice = ToolChoice(forcedTool: "Bad")
        }
        guard case .unconstrainedForced(let brokenName, _) = XMLToolGrammar.resolveConstraint(for: brokenRequest, toolCallFormat: .xmlFunction) else {
            Issue.record("expected unconstrained fallback for unsupported XML schema")
            return
        }
        #expect(brokenName == "Bad")

        let responseFormatRequest = GenerationRequest(prompt: "p").with { $0.responseFormat = .jsonObject }
        #expect(XMLToolGrammar.resolveConstraint(for: responseFormatRequest, toolCallFormat: .xmlFunction)
            == .constrained(format: .jsonObject, forcedToolName: nil, rawJSONToolName: nil))
        #expect(XMLToolGrammar.resolveConstraint(for: GenerationRequest(prompt: "p"), toolCallFormat: .xmlFunction) == .none)
    }
}

@Suite("Qwen3-Coder-Next engine forced XML tool calls through outputConstraint and native xmlFunction parsing (#642 P4)", .serialized)
struct Qwen3NextXMLGrammarEngineTests {
    static let modeTool = ToolDefinition(
        name: "SetMode",
        description: "Select execution mode.",
        parametersJSON: #"{"type": "object", "properties": {"mode": {"type": "string", "enum": ["fast", "slow"]}, "verbose": {"type": "boolean"}}, "required": ["mode"]}"#)

    static func qwen3NextEngine() async throws -> MLXInferenceEngine {
        let engine = MLXInferenceEngine()
        await engine.attach(
            ModelContainer(context: ModelContext(
                configuration: ModelConfiguration(id: "tiny-qwen3-next"),
                model: try TinyModel.make(.qwen3Next),
                processor: JSONPieceInputProcessor(opensThinking: false),
                tokenizer: JSONPieceTokenizer())),
            profile: QwenInstructProfile())
        return engine
    }

    @Test("On a qwen3_next (xmlFunction) engine, outputConstraint builds an XML grammar with nil rawJSONToolName while a JSON model keeps rawJSONToolName set")
    func engineSelectsXMLGrammarOnlyForXMLFormat() async throws {
        let xmlEngine = try await Self.qwen3NextEngine()
        let jsonEngine = try await ConstrainedModel.engine()
        let request = ConstrainedModel.request(
            format: nil, maxTokens: 200, tools: [Self.modeTool], choice: ToolChoice(forcedTool: "SetMode"))

        let xmlConstraint = try #require(try await xmlEngine.outputConstraint(for: request))
        #expect(xmlConstraint.toolName == nil)
        #expect(xmlConstraint.session.poolKey.hasPrefix("grammar:"))

        let jsonConstraint = try #require(try await jsonEngine.outputConstraint(for: request))
        #expect(jsonConstraint.toolName == "SetMode")
        #expect(jsonConstraint.session.poolKey.hasPrefix("json_schema:"))
    }

    @Test("A forced tool on the tiny qwen3_next engine generates a valid XML call parsed natively into a typed ToolCallOutput with empty text, and a zero-parameter forced tool returns empty JSON arguments")
    func forcedXMLToolCallEndToEnd() async throws {
        let engine = try await Self.qwen3NextEngine()

        let result = try await engine.generate(request: ConstrainedModel.request(
            format: nil, maxTokens: 200, tools: [Self.modeTool], choice: ToolChoice(forcedTool: "SetMode")))
        let call = try #require(result.toolCalls?.first)
        #expect(result.toolCalls?.count == 1)
        #expect(call.name == "SetMode")
        #expect(result.generatedText.isEmpty)
        #expect(result.finishReason == .stop)
        let decoded = try JSONDecoder().decode([String: JSONValue].self, from: Data(call.arguments.utf8))
        #expect(decoded["mode"] == .string("fast") || decoded["mode"] == .string("slow"))
        if let verbose = decoded["verbose"] {
            #expect(verbose == .bool(true) || verbose == .bool(false))
        }

        let pingResult = try await engine.generate(request: ConstrainedModel.request(
            format: nil, maxTokens: 100, tools: [Qwen3NextXMLGrammarTests.pingTool], choice: ToolChoice(forcedTool: "Ping")))
        let pingCall = try #require(pingResult.toolCalls?.first)
        #expect(pingResult.toolCalls?.count == 1)
        #expect(pingCall.name == "Ping")
        #expect(pingCall.arguments == "{}")
        #expect(pingResult.generatedText.isEmpty)
        #expect(pingResult.finishReason == .stop)
    }

    @Test("A forced tool with an unsupported $ref schema on qwen3_next falls back to unconstrained generation instead of failing the request")
    func forcedXMLToolUnsupportedSchemaFallsBack() async throws {
        let engine = try await Self.qwen3NextEngine()
        let broken = ToolDefinition(name: "Broken", parametersJSON: #"{"$ref": "https://example.com/s.json"}"#)
        let request = ConstrainedModel.request(
            format: nil, maxTokens: 20, tools: [broken], choice: ToolChoice(forcedTool: "Broken"))
        let constraint = try await engine.outputConstraint(for: request)
        #expect(constraint == nil)
        let fallback = try await engine.generate(request: request)
        #expect(fallback.toolCalls == nil)
    }
}
