import Foundation
import Testing
import MLXLMCommon
import MLXGuidedGeneration
@testable import BasaltCore
@testable import BasaltInference

enum ToolCallEdgeCases {
    static let xmlFormats: [ToolCallFormat] = [.xmlFunction, .qwen35]

    static let repeatedScalars: [(type: String, text: String, value: JSONValue)] = [
        ("boolean", "false", .bool(false)),
        ("boolean", "true", .bool(true)),
        ("integer", "20", .int(20)),
        ("number", "0.5", .double(0.5)),
        ("object", #"{"depth": 2}"#, .object(["depth": .int(2)])),
        ("array", #"["read", "edit"]"#, .array([.string("read"), .string("edit")])),
    ]

    static let repeated = xmlFormats.flatMap { format in repeatedScalars.map { (format, $0.type, $0.text, $0.value) } }

    static let unit = "café e\u{301} 😀 👩‍💻 中文 עברית \\u00e9 \\n\ttab \"q\" </parameter> a\r\nb "
    static let long = String(repeating: unit, count: 32_768 / unit.utf8.count + 1)

    static let nullablePath = #"{"type":"object","properties":{"path":{"anyOf":[{"type":"string"},{"type":"null"}]}},"required":["path"]}"#

    static let anyValueFilters = #"{"type":"object","properties":{"filters":{"type":"array","items":{"type":"object","properties":{"key":{"type":"string"},"op":{"type":"string"},"value":true},"required":["key","op"]}},"extra":{}},"required":["filters"]}"#

    static func gemma(_ name: String, _ fields: [(String, String)]) -> String {
        "<|tool_call>call:\(name){" + fields.map { "\($0.0):\($0.1)" }.joined(separator: ",") + "}<tool_call|>"
    }

    static func quoted(_ text: String) -> String { #"<|"|>"# + text + #"<|"|>"# }

    static func utf8(_ value: JSONValue?) -> [UInt8]? {
        guard case .string(let text)? = value else { return nil }
        return Array(text.utf8)
    }

    static func reserialized(_ call: ToolCall.Function) throws -> (wire: [String: JSONValue], history: [String: JSONValue]) {
        let output = MLXInferenceEngine.toolCallOutput(ToolCall(function: call))
        let wire = try JSONDecoder().decode([String: JSONValue].self, from: Data(output.arguments.utf8))
        return (wire, MLXInferenceEngine.toolCall(output).function.arguments)
    }

    static func greedy(_ schema: String, preferring bias: String) throws -> String {
        let grammar = try GrammarConstraint(tokenizer: SchemaCheck.bytes, jsonSchema: try JSONSchemaGate.prepare(schema, strict: true).schema)
        let order = Array(bias.utf8) + Array(UInt8(0x21) ... UInt8(0x7E))
        var emitted: [UInt8] = []
        while emitted.count < 64 {
            let mask = try grammar.computeMask().mask
            if mask.allows(256) { break }
            guard let byte = order.first(where: { mask.allows(Int($0)) }) else { break }
            _ = try grammar.commitToken(Int32(byte))
            emitted.append(byte)
        }
        return String(decoding: emitted, as: UTF8.self)
    }
}

@Suite("Tool-call parsing edge cases that break agents: repeated parameters, closing tags in strings, anyOf null, any-value schemas, long and unicode arguments (#963)")
struct ToolCallEdgeCaseTests {
    @Test("A non-string parameter written twice, as Qwen3.8 does late in long sessions, keeps its schema type instead of becoming the merged text of both blocks (jesdga95/basalt#523)",
          arguments: ToolCallEdgeCases.repeated)
    func repeatedNonStringParameterKeepsItsType(format: ToolCallFormat, type: String, text: String, value: JSONValue) {
        let tool = Qwen3NextTools.Tool(name: "Edit", description: "Edit", parameters: Array(Qwen3NextTools.edit.parameters.prefix(3)) + [
            .init(name: "flag", type: type),
        ])
        let message = Qwen3NextTools.call("Edit", [("file_path", "a.v"), ("old_string", "x"), ("new_string", "y"), ("flag", text), ("flag", text)])
        let parsed = Qwen3NextTools.parse([message], tools: [tool], format: format)
        #expect(parsed == Qwen3NextTools.Parsed(calls: [Qwen3NextTools.function("Edit", [
            "file_path": .string("a.v"), "old_string": .string("x"), "new_string": .string("y"), "flag": value,
        ])]))
    }

    @Test("Thirty-one repeated replace_all blocks, whole or streamed in chunks of 1 and 7 characters, still give one boolean", arguments: ToolCallEdgeCases.xmlFormats)
    func manyRepeatsStayOneBoolean(format: ToolCallFormat) {
        let blocks = Array(repeating: ("replace_all", "false"), count: 31)
        let message = Qwen3NextTools.call("Edit", [("file_path", "a.v"), ("old_string", "x"), ("new_string", "y")] + blocks)
        let expected = Qwen3NextTools.Parsed(calls: [Qwen3NextTools.function("Edit", [
            "file_path": .string("a.v"), "old_string": .string("x"), "new_string": .string("y"), "replace_all": .bool(false),
        ])])
        #expect(Qwen3NextTools.parse([message], format: format) == expected)
        for size in [1, 7] {
            #expect(Qwen3NextTools.parse(Qwen3NextTools.pieces(message, size: size), format: format) == expected, "chunks of \(size)")
        }
    }

    @Test("A string parameter written twice with the same code keeps that code once, not both blocks joined by the closing and reopening tags", arguments: ToolCallEdgeCases.xmlFormats)
    func repeatedStringParameterIsNotMerged(format: ToolCallFormat) {
        let code = Qwen3NextToolCallTests.code
        let message = Qwen3NextTools.call("Edit", [("file_path", "a.v"), ("old_string", "x"), ("new_string", code), ("new_string", code)])
        #expect(Qwen3NextTools.parse([message], format: format) == Qwen3NextTools.Parsed(calls: [Qwen3NextTools.function("Edit", [
            "file_path": .string("a.v"), "old_string": .string("x"), "new_string": .string(code),
        ])]))
    }

    @Test("A Gemma 4 escaped string holding braces, commas, colons, quotes, XML tool markup or the call opener stays one value, and a repeated boolean stays a boolean",
          arguments: Qwen3NextToolCallTests.literalMarkup + ["a}b,c:d{e", #"say "hi", 'bye'"#, "<|tool_call>call:x{}"])
    func gemma4EscapedStringKeepsMarkup(command: String) {
        let message = ToolCallEdgeCases.gemma("Edit", [
            ("file_path", ToolCallEdgeCases.quoted("a.v")), ("old_string", ToolCallEdgeCases.quoted("x")),
            ("new_string", ToolCallEdgeCases.quoted(command)), ("replace_all", "false"), ("replace_all", "false"),
        ])
        #expect(Qwen3NextTools.parse([message], format: .gemma4) == Qwen3NextTools.Parsed(calls: [Qwen3NextTools.function("Edit", [
            "file_path": .string("a.v"), "old_string": .string("x"), "new_string": .string(command), "replace_all": .bool(false),
        ])]))
    }

    @Test("A required string-or-null union reaches XGrammar unchanged: it takes a string, a string starting with n, the word null in quotes and null, and refuses a missing key or a number")
    func nullableStringUnionIsExact() throws {
        let schema = ToolCallEdgeCases.nullablePath
        let prepared = try JSONSchemaGate.prepare(schema, strict: true)
        #expect(prepared.schema == schema)
        #expect(prepared.relaxations.isEmpty)
        for accepted in [#"{"path":"notes/x.txt"}"#, #"{"path":"null"}"#, #"{"path":null}"#] {
            #expect(try SchemaCheck.accepts(schema, accepted), "\(accepted)")
        }
        for refused in ["{}", #"{"path":1}"#, #"{"path":nul}"#] {
            #expect(try !SchemaCheck.accepts(schema, refused), "\(refused)")
        }
    }

    @Test("Greedy decoding biased toward n at the value of a required string-or-null still ends in a call the schema allows, and biased toward a quote ends in a string (jesdga95/basalt#41)")
    func greedyNullableStringIsValid() throws {
        let towardNull = try ToolCallEdgeCases.greedy(ToolCallEdgeCases.nullablePath, preferring: "n\"")
        let towardQuote = try ToolCallEdgeCases.greedy(ToolCallEdgeCases.nullablePath, preferring: "\"n")
        #expect(towardNull == #"{"path":null}"#)
        #expect(towardQuote == #"{"path":""}"#)
        for document in [towardNull, towardQuote] {
            let object = try #require(try JSONSerialization.jsonObject(with: Data(document.utf8)) as? [String: Any])
            let path = try #require(object["path"])
            #expect(path is String || path is NSNull, "\(document)")
        }
    }

    @Test("Raw text in a string-or-null parameter stays the exact text, so a path starting with n is not read as null and digits are not read as a number", arguments: ToolCallEdgeCases.xmlFormats)
    func nullableStringParameterKeepsRawText(format: ToolCallFormat) {
        let tool = ToolDefinition(name: "Write", description: "Write", parametersJSON: ToolCallEdgeCases.nullablePath)
        for raw in ["notes/x.txt", "123"] {
            let parsed = Qwen3NextTools.parse([Qwen3NextTools.call("Write", [("path", raw)])], definitions: [tool], format: format)
            #expect(parsed == Qwen3NextTools.Parsed(calls: [Qwen3NextTools.function("Write", ["path": .string(raw)])]), "\(raw)")
        }
    }
}

extension ToolCallEdgeCaseTests {
    @Test("A nested true schema and an empty {} schema pass the strict gate untouched and XGrammar takes any value there, while the required keys beside them are still enforced (jesdga95/basalt#276)")
    func anyValueSchemasInTheGrammar() throws {
        let schema = ToolCallEdgeCases.anyValueFilters
        let prepared = try JSONSchemaGate.prepare(schema, strict: true)
        #expect(prepared.schema == schema)
        #expect(prepared.relaxations.isEmpty)
        for accepted in [
            #"{"filters":[{"key":"a","op":"=","value":[1,{"x":null}]}],"extra":{"any":true}}"#,
            #"{"filters":[{"key":"a","op":"=","value":"s"}],"extra":3}"#,
            #"{"filters":[{"key":"a","op":"="}]}"#,
        ] {
            #expect(try SchemaCheck.accepts(schema, accepted), "\(accepted)")
        }
        #expect(try !SchemaCheck.accepts(schema, #"{"filters":[{"op":"="}]}"#))
    }

    @Test("Under strict validation a call whose parameters hold a nested true schema and an empty {} schema is accepted with the value as written, and a missing required key beside them is still rejected", arguments: ToolCallEdgeCases.xmlFormats)
    func anyValueSchemasInTheParser(format: ToolCallFormat) {
        let tool = ToolDefinition(name: "search_metadata", description: "Search", parametersJSON: ToolCallEdgeCases.anyValueFilters)
        let strict = ToolCallPolicy(validation: .strict)
        let filters = #"[{"key": "a", "op": "=", "value": ["x", {"y": true}]}]"#
        let call = Qwen3NextTools.call("search_metadata", [("filters", filters), ("extra", #"{"any": true}"#)])
        let parsed = Qwen3NextTools.parse([call], definitions: [tool], format: format, policy: strict)
        #expect(parsed == Qwen3NextTools.Parsed(calls: [Qwen3NextTools.function("search_metadata", [
            "filters": .array([.object(["key": .string("a"), "op": .string("="), "value": .array([.string("x"), .object(["y": .bool(true)])])])]),
            "extra": .string(#"{"any": true}"#),
        ])]))
        let missingKey = Qwen3NextTools.call("search_metadata", [("filters", #"[{"op": "="}]"#)])
        #expect(Qwen3NextTools.parse([missingKey], definitions: [tool], format: format, policy: strict).rejections == [.invalidArguments])
    }

    @Test("A string argument of at least 32 KiB with accents in both normal forms, emoji, a ZWJ sequence, CJK, Hebrew, literal backslash escapes, CRLF and a stray </parameter> survives parse, the wire JSON and the history re-render byte for byte",
          arguments: ToolCallEdgeCases.xmlFormats + [.gemma4])
    func longUnicodeStringRoundTrips(format: ToolCallFormat) throws {
        let payload = ToolCallEdgeCases.long
        #expect(payload.utf8.count >= 32_768 && payload.utf8.count < 60_000)
        let message = format == .gemma4
            ? ToolCallEdgeCases.gemma("Edit", [("file_path", ToolCallEdgeCases.quoted("a.v")), ("old_string", ToolCallEdgeCases.quoted("x")),
                                               ("new_string", ToolCallEdgeCases.quoted(payload))])
            : Qwen3NextTools.call("Edit", [("file_path", "a.v"), ("old_string", "x"), ("new_string", payload)])
        for chunks in [[message], Qwen3NextTools.pieces(message, size: 4096)] {
            let parsed = Qwen3NextTools.parse(chunks, format: format)
            let call = try #require(parsed.calls.first)
            #expect(parsed.calls.count == 1 && parsed.rejections.isEmpty && parsed.text.isEmpty)
            #expect(ToolCallEdgeCases.utf8(call.arguments["new_string"]) == Array(payload.utf8))
            let (wire, history) = try ToolCallEdgeCases.reserialized(call)
            #expect(ToolCallEdgeCases.utf8(wire["new_string"]) == Array(payload.utf8))
            #expect(ToolCallEdgeCases.utf8(history["new_string"]) == Array(payload.utf8))
        }
    }

    @Test("JSON unicode escapes, a surrogate pair, a combining mark and escaped quotes, backslash, slash and control characters decode to the exact scalars and survive the wire JSON and the history re-render byte for byte",
          arguments: [ToolCallFormat.json, .qwen35])
    func jsonEscapesRoundTrip(format: ToolCallFormat) throws {
        let escaped = #"caf\u00e9 \ud83d\ude00 e\u0301 \u4e2d \"q\" \\ \/ \n\t\u0007"#
        let expected = "café 😀 e\u{301} 中 \"q\" \\ / \n\t\u{7}"
        let message = #"<tool_call>{"name": "Edit", "arguments": {"file_path": "a.v", "old_string": "x", "new_string": "\#(escaped)"}}</tool_call>"#
        let parsed = Qwen3NextTools.parse([message], format: format)
        let call = try #require(parsed.calls.first)
        #expect(parsed.rejections.isEmpty)
        #expect(ToolCallEdgeCases.utf8(call.arguments["new_string"]) == Array(expected.utf8))
        let (wire, history) = try ToolCallEdgeCases.reserialized(call)
        #expect(ToolCallEdgeCases.utf8(wire["new_string"]) == Array(expected.utf8))
        #expect(ToolCallEdgeCases.utf8(history["new_string"]) == Array(expected.utf8))
    }

    @Test("ToolCallRepairer strips GigaChat function_call and message_sep markers when rebuilding a call")
    func repairsGigaChatProtocolMarkers() throws {
        let raw = "<|function_call|>\n{\"name\": \"Edit\", \"arguments\": {\"file_path\": \"a.swift\"}}\n<|message_sep|>"
        let repaired = try #require(ToolCallRepairer.repairToolCall(
            name: nil,
            callID: "call_gc_1",
            rawText: raw,
            truncated: false,
            declaredTools: ["Edit"]
        ))
        #expect(repaired.id == "call_gc_1")
        #expect(repaired.name == "Edit")
        #expect(repaired.arguments == #"{"file_path":"a.swift"}"#)
    }
}
