import Foundation
import BasaltCore

extension OpenAIController {
    enum MessageContent: Codable, Sendable {
        case text(String)
        case blocks([ContentBlock])

        struct ContentBlock: Codable, Sendable {
            let type: String?
            let text: String?
            var imageUrl: ImageURL? = nil
            var inputAudio: InputAudio? = nil

            var isImage: Bool { type?.contains("image") == true }
            var isAudio: Bool { type == "input_audio" }

            enum CodingKeys: String, CodingKey {
                case type, text
                case imageUrl = "image_url"
                case inputAudio = "input_audio"
            }
        }

        struct ImageURL: Codable, Sendable {
            let url: String?
            var detail: String? = nil

            init(url: String?, detail: String? = nil) {
                self.url = url
                self.detail = detail
            }

            enum CodingKeys: String, CodingKey {
                case url, detail
            }

            init(from decoder: Decoder) throws {
                if let url = try? decoder.singleValueContainer().decode(String.self) {
                    self.url = url
                } else {
                    let container = try? decoder.container(keyedBy: CodingKeys.self)
                    url = try? container?.decodeIfPresent(String.self, forKey: .url)
                    detail = try? container?.decodeIfPresent(String.self, forKey: .detail)
                }
            }
        }

        init(from decoder: Decoder) throws {
            let c = try decoder.singleValueContainer()
            if let str = try? c.decode(String.self) {
                self = .text(str)
            } else {
                self = .blocks((try? c.decode([ContentBlock].self)) ?? [])
            }
        }

        func encode(to encoder: Encoder) throws {
            var c = encoder.singleValueContainer()
            switch self {
            case .text(let s):   try c.encode(s)
            case .blocks(let b): try c.encode(b)
            }
        }

        var textValue: String { text(imagesAs: ToolTranscript.imageOmitted) }

        func text(imagesAs placeholder: String?, audiosAs slot: String? = nil) -> String {
            switch self {
            case .text(let s):   s
            case .blocks(let b): b.compactMap { block -> String? in
                if block.isImage { return placeholder }
                if block.isAudio { return slot }
                guard let slot, let text = block.text else { return block.text }
                return text.replacingOccurrences(of: slot, with: "")
            }.joined(separator: "\n")
            }
        }

        var imageDetails: [String?] {
            guard case .blocks(let blocks) = self else { return [] }
            return blocks.filter(\.isImage).map { $0.imageUrl?.detail }
        }

        func images() throws(BasaltError) -> [ImageInput] {
            guard case .blocks(let blocks) = self else { return [] }
            var images: [ImageInput] = []
            for block in blocks where block.isImage {
                guard let url = block.imageUrl?.url else {
                    throw .invalidRequestStructure(details: "an image content part needs an image_url")
                }
                images.append(try ImageInput(url: url))
            }
            return images
        }
    }

    struct ChatMessage: Codable, Sendable {
        let type: String?
        let role: String?
        let content: MessageContent?
        let name: String?
        let arguments: String?
        let input: String?
        let output: MessageContent?
        let toolCalls: [ChatToolCall]?
        var callId: String? = nil
        var toolCallId: String? = nil
        var reasoning: String? = nil

        enum CodingKeys: String, CodingKey {
            case type, role, content, name, arguments, input, output
            case toolCalls = "tool_calls"
            case callId = "call_id"
            case toolCallId = "tool_call_id"
            case reasoning
        }

        enum ReasoningContentKey: String, CodingKey {
            case reasoningContent = "reasoning_content"
        }

        func encode(to encoder: Encoder) throws {
            var c = encoder.container(keyedBy: CodingKeys.self)
            try c.encodeIfPresent(type, forKey: .type)
            try c.encodeIfPresent(role, forKey: .role)
            try c.encode(content, forKey: .content)
            try c.encodeIfPresent(reasoning, forKey: .reasoning)
            var compatible = encoder.container(keyedBy: ReasoningContentKey.self)
            try compatible.encodeIfPresent(reasoning, forKey: .reasoningContent)
            try c.encodeIfPresent(name, forKey: .name)
            try c.encodeIfPresent(arguments, forKey: .arguments)
            try c.encodeIfPresent(input, forKey: .input)
            try c.encodeIfPresent(output, forKey: .output)
            try c.encodeIfPresent(toolCalls, forKey: .toolCalls)
            try c.encodeIfPresent(callId, forKey: .callId)
            try c.encodeIfPresent(toolCallId, forKey: .toolCallId)
        }
    }

    struct ChatToolCall: Codable, Sendable {
        var id: String?
        var type: String? = "function"
        let function: Function

        struct Function: Codable, Sendable {
            let name: String
            let arguments: String?
        }

        init(id: String?, type: String? = "function", function: Function) {
            self.id = id
            self.type = type
            self.function = function
        }

        init(_ call: ToolCallOutput) {
            id = call.id
            function = Function(name: call.name, arguments: call.arguments)
        }
    }
}

extension OpenAIController {
    struct RequestedTools {
        var tools: [ToolDefinition]?
        var choice: ToolChoice?
    }

    struct UndeclaredForcedTool: Error {
        let name: String
        var message: String { "tool_choice names \(name), which is not in tools" }
    }

    static func requestedTools(in body: [String: Any]?) throws(UndeclaredForcedTool) -> RequestedTools {
        guard let body else { return RequestedTools() }
        let choice = body["tool_choice"] as? [String: Any]
        let forced = ((choice?["function"] as? [String: Any])?["name"] as? String) ?? (choice?["name"] as? String)
        let parallel = body["parallel_tool_calls"] as? Bool != false && choice?["disable_parallel_tool_use"] as? Bool != true
        let raw = ((body["tools"] as? [[String: Any]]) ?? []) + ((body["additional_tools"] as? [[String: Any]]) ?? [])
        let tools: [ToolDefinition] = raw.compactMap { entry in
            guard entry["type"] as? String == "function" || entry["input_schema"] != nil else { return nil }
            let spec = (entry["function"] as? [String: Any]) ?? entry
            guard let name = spec["name"] as? String, !name.isEmpty else { return nil }
            let parameters = (spec["parameters"] ?? spec["input_schema"])
                .flatMap { JSONSerialization.isValidJSONObject($0) ? $0 : nil }
                .flatMap { try? JSONSerialization.data(withJSONObject: $0, options: [.sortedKeys, .withoutEscapingSlashes]) }
                .flatMap { String(data: $0, encoding: .utf8) }
            return ToolDefinition(name: name, description: spec["description"] as? String, parametersJSON: parameters)
        }
        let offered = tools.isEmpty ? nil : tools
        if ((body["tool_choice"] as? String) ?? (choice?["type"] as? String)) == "none" {
            return RequestedTools(tools: offered, choice: ToolChoice(callsDisabled: true))
        }
        if let forced, !tools.contains(where: { $0.name == forced }) { throw UndeclaredForcedTool(name: forced) }
        return RequestedTools(tools: offered,
                              choice: forced == nil && parallel ? nil : ToolChoice(forcedTool: forced, parallel: parallel))
    }

    struct InvalidResponseFormat: Error {
        let message: String
    }

    static func responseFormat(in body: [String: Any]?, data: Data) throws(InvalidResponseFormat) -> ResponseFormat? {
        guard let body else { return nil }
        if let guided = try guidedFormat(body) { return guided }
        guard let format = (body["response_format"] as? [String: Any])
                ?? ((body["text"] as? [String: Any])?["format"] as? [String: Any]) else { return nil }
        switch format["type"] as? String {
        case "text":
            return nil
        case "json_object":
            return .jsonObject
        case "json_schema":
            return try jsonSchemaFormat(format, data: data)
        case "regex":
            return .regex(try Self.grammarText(format, key: "regex"))
        case "grammar":
            return .grammar(try Self.grammarText(format, key: "grammar"))
        case "structural_tag":
            guard let source = try? JSONSerialization.data(withJSONObject: format, options: .sortedKeys) else {
                throw InvalidResponseFormat(message: "response_format structural_tag is not a JSON object")
            }
            return .structuralTag(String(decoding: source, as: UTF8.self))
        case let type:
            throw InvalidResponseFormat(message:
                "response_format type \(type.map { "'\($0)' is not supported" } ?? "is missing"); expected text, json_object, json_schema, regex, grammar or structural_tag")
        }
    }

    static func jsonSchemaFormat(_ format: [String: Any], data: Data) throws(InvalidResponseFormat) -> ResponseFormat {
        let declaration = (format["json_schema"] as? [String: Any]) ?? format
        let ordered = OrderedJSON.parse(data, keeping: ["response_format", "text"])
        let orderedFormat = ordered?["response_format"] ?? ordered?["text"]?["format"]
        guard declaration["schema"] != nil, let text = (orderedFormat?["json_schema"] ?? orderedFormat)?["schema"]?.text else {
            throw InvalidResponseFormat(message: "response_format json_schema needs a schema")
        }
        let requested = ResponseFormat.jsonSchema(text, strict: declaration["strict"] as? Bool == true)
        let prepared: PreparedJSONSchema
        do {
            prepared = try requested.prepared()
        } catch {
            throw InvalidResponseFormat(message: "response_format: \(error.message)")
        }
        if !prepared.relaxations.isEmpty {
            BasaltLogger(module: "OpenAIController").info(
                "response_format without strict: \(prepared.relaxations.joined(separator: "; "))")
        }
        return requested
    }

    static func guidedFormat(_ body: [String: Any]) throws(InvalidResponseFormat) -> ResponseFormat? {
        let guided = [("guided_regex", ResponseFormat.regex), ("guided_grammar", ResponseFormat.grammar)].compactMap { key, make in
            (body[key] as? String).map { (key, make($0)) }
        }
        guard guided.count <= 1, guided.isEmpty || body["response_format"] == nil else {
            throw InvalidResponseFormat(message: "give one of response_format, guided_regex or guided_grammar")
        }
        return guided.first?.1
    }

    static func grammarText(_ format: [String: Any], key: String) throws(InvalidResponseFormat) -> String {
        guard let text = format[key] as? String, !text.isEmpty else {
            throw InvalidResponseFormat(message: "response_format \(key) needs a non-empty \"\(key)\" string")
        }
        return text
    }

    static func chatMessages(_ messages: [ChatMessage]) throws(BasaltError) -> [ChatMessageInput] {
        try AudioInput.checkCount(messages.reduce(0) { $0 + ($1.content?.audioPartCount ?? 0) })
        let toolNames = toolNames(in: messages)
        var audioSecondsLeft = AudioInput.maxSeconds
        var chat: [ChatMessageInput] = []
        for msg in messages {
            switch msg.type {
            case "function_call", "custom_tool_call":
                append(ToolCallOutput(id: msg.callId ?? "", name: msg.name ?? "tool", arguments: msg.arguments ?? msg.input ?? "{}"),
                       to: &chat)
            case "function_call_output", "custom_tool_call_output":
                chat.append(ChatMessageInput(role: .tool, text: try msg.output?.toolText() ?? "",
                                             toolCallId: msg.callId, toolName: msg.callId.flatMap { toolNames[$0] }))
            case "reasoning":
                continue
            default:
                if let input = try msg.chatInput(toolNames: toolNames, audioSecondsLeft: &audioSecondsLeft) { chat.append(input) }
            }
        }
        return chat
    }

    static func imageDetailBudget(_ messages: [ChatMessage], overridden: Bool) throws(BasaltError) -> Int? {
        var budgets: Set<Int?> = []
        for detail in messages.flatMap({ $0.content?.imageDetails ?? [] }).compactMap({ $0 }) {
            budgets.insert(try ImageTokenBudget.detail(detail))
        }
        guard !overridden else { return nil }
        guard budgets.count <= 1 else {
            throw .invalidRequestStructure(details: "every image of a request that sets image_url.detail needs the same value; send image_token_budget to set one budget for all")
        }
        return budgets.first ?? nil
    }

    static func toolNames(in messages: [ChatMessage]) -> [String: String] {
        var toolNames: [String: String] = [:]
        for msg in messages {
            if let id = msg.callId, let name = msg.name { toolNames[id] = name }
            for call in msg.toolCalls ?? [] { if let id = call.id { toolNames[id] = call.function.name } }
        }
        return toolNames
    }

    private static func append(_ call: ToolCallOutput, to chat: inout [ChatMessageInput]) {
        if let last = chat.last, last.role == .assistant {
            chat[chat.count - 1] = ChatMessageInput(
                role: .assistant, text: last.text, toolCalls: (last.toolCalls ?? []) + [call], images: last.images).withAudios(last.audios)
        } else {
            chat.append(ChatMessageInput(role: .assistant, text: "", toolCalls: [call]))
        }
    }
}

extension OpenAIController.ChatMessage {
    init(role: String, content: OpenAIController.MessageContent?, toolCalls: [OpenAIController.ChatToolCall]?, reasoning: String?) {
        self = Self(
            type: nil, role: role, content: content, name: nil, arguments: nil,
            input: nil, output: nil, toolCalls: toolCalls, reasoning: reasoning)
    }

    var chatRole: ChatMessageInput.Role {
        switch role {
        case "system", "developer": .system
        case "assistant":           .assistant
        case "tool":                .tool
        default:                    .user
        }
    }

    func chatInput(toolNames: [String: String], audioSecondsLeft: inout Double) throws(BasaltError) -> ChatMessageInput? {
        let role = chatRole
        if role == .tool {
            return ChatMessageInput(
                role: .tool, text: try content?.toolText() ?? "", toolCallId: toolCallId, toolName: toolCallId.flatMap { toolNames[$0] })
        }
        if role == .assistant, (content?.audioPartCount ?? 0) > 0 {
            throw .invalidRequestStructure(details: "an assistant message cannot carry input_audio; send the audio in a user message")
        }
        let text = content?.text(imagesAs: nil, audiosAs: (content?.audioPartCount ?? 0) > 0 ? AudioInput.slot : nil) ?? ""
        let images = try content?.images() ?? []
        let audios = try content?.audios(secondsLeft: &audioSecondsLeft) ?? []
        let calls = (toolCalls ?? []).map {
            ToolCallOutput(id: $0.id ?? "", name: $0.function.name, arguments: $0.function.arguments ?? "{}")
        }
        guard !text.isEmpty || !calls.isEmpty || !images.isEmpty || !audios.isEmpty else { return nil }
        return ChatMessageInput(role: role, text: text, toolCalls: calls.isEmpty ? nil : calls, images: images).withAudios(audios)
    }
}

extension OpenAIController.MessageContent {
    struct InputAudio: Codable, Sendable {
        let data: String?
        let format: String?

        init(data: String?, format: String?) {
            self.data = data
            self.format = format
        }

        enum CodingKeys: String, CodingKey {
            case data, format
        }

        init(from decoder: Decoder) throws {
            let container = try? decoder.container(keyedBy: CodingKeys.self)
            data = try? container?.decodeIfPresent(String.self, forKey: .data)
            format = try? container?.decodeIfPresent(String.self, forKey: .format)
        }
    }

    var audioPartCount: Int {
        guard case .blocks(let blocks) = self else { return 0 }
        return blocks.count(where: \.isAudio)
    }

    func toolText() throws(BasaltError) -> String {
        guard audioPartCount == 0 else {
            throw .invalidRequestStructure(details: "a tool result cannot carry input_audio; send the audio in a user message")
        }
        return textValue
    }

    func audios(secondsLeft: inout Double) throws(BasaltError) -> [AudioInput] {
        guard case .blocks(let blocks) = self else { return [] }
        var audios: [AudioInput] = []
        for block in blocks where block.isAudio {
            guard let data = block.inputAudio?.data, let format = block.inputAudio?.format else {
                throw .invalidRequestStructure(details: "an input_audio content part needs input_audio.data (base64) and input_audio.format (wav or mp3)")
            }
            let audio = try AudioInput(base64: data, format: format, secondsLeft: secondsLeft)
            secondsLeft -= audio.seconds
            audios.append(audio)
        }
        return audios
    }
}
