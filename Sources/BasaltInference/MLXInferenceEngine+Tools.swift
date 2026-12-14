import Foundation
import CoreImage
import ImageIO
import MLX
import MLXLMCommon
import Tokenizers
import Jinja
import BasaltCore

extension MLXInferenceEngine {
    public static func buildTemplateContext(
        request: GenerationRequest,
        defaultReasoningEffort: String? = nil,
        profile: (any ModelProfile)? = nil
    ) -> [String: any Sendable]? {
        let policy = reasoningPolicy(request: request, defaultReasoningEffort: defaultReasoningEffort)
        let context = (profile ?? GenericProfile()).templateContext(for: policy).merging(request.templateContext) { $1 }
        return context.isEmpty ? nil : context
    }

    static func validateVerificationPrecondition(
        request: GenerationRequest,
        turns: [ChatMessageInput]?
    ) throws(BasaltError) {
        guard request.templateVerification == true else { return }
        let messages = turns ?? request.messages ?? []
        let hasSystem = messages.contains {
            $0.role == .system && !$0.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        }
        guard hasSystem else {
            throw .invalidRequestStructure(details: "verification=true requires a non-empty system message")
        }
    }

    static func reasoningPolicy(request: GenerationRequest, defaultReasoningEffort: String?) -> ReasoningPolicy {
        request.enableThinking == false
            ? .disabled
            : ReasoningPolicy(rawValue: request.reasoningEffort ?? defaultReasoningEffort) ?? .modelDefault
    }
    static func chat(_ messages: [ChatMessageInput], lastText: String, images decoded: [String: CIImage] = [:]) -> [Chat.Message] {
        messages.enumerated().map { index, message in
            let text = index == messages.count - 1 ? lastText : message.text
            let images = message.images.compactMap { decoded[$0.digest] ?? CIImage(data: $0.data) }.map(UserInput.Image.ciImage)
            switch message.role {
            case .system:    return .system(text, images: images)
            case .user:      return .user(text, images: images)
            case .assistant: return .assistant(text, images: images, toolCalls: message.toolCalls?.map(toolCall))
            case .tool:      return .tool(text, id: message.toolCallId, name: message.toolName)
            }
        }
    }

    static func chatInput(
        _ messages: [ChatMessageInput], normalisation: String, tools: [ToolSpec]?, context: [String: any Sendable]?,
        images: [String: CIImage], imageTokenBudget: Int?
    ) -> (@Sendable (String) -> UserInput, String?, String) {
        let last = messages[messages.count - 1]
        return (
            {
                UserInput(
                    chat: Self.chat(messages, lastText: $0, images: images), processing: .init(maxSoftTokens: imageTokenBudget),
                    tools: tools, additionalContext: context)
            },
            HybridPrefixSnapshot.templateKey([tools ?? [], context ?? [:], last.role.rawValue, last.toolCalls != nil, normalisation]),
            last.text
        )
    }

    static func decodedImages(_ messages: [ChatMessageInput]) throws(BasaltError) -> [String: CIImage] {
        var decoded: [String: CIImage] = [:]
        for (index, message) in messages.enumerated() {
            for image in message.images where decoded[image.digest] == nil {
                guard hasImageHeader(image.data), let ciImage = CIImage(data: image.data) else {
                    throw .invalidRequestStructure(details: "the image in message \(index) cannot be decoded")
                }
                decoded[image.digest] = ciImage
            }
        }
        return decoded
    }

    static func hasImageHeader(_ data: Data) -> Bool {
        guard let source = CGImageSourceCreateWithData(data as CFData, nil),
              let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any] else { return false }
        return (properties[kCGImagePropertyPixelWidth] as? Int ?? 0) > 0 && (properties[kCGImagePropertyPixelHeight] as? Int ?? 0) > 0
    }

    static func templateFallbacks(_ turns: [ChatMessageInput]) -> [(String, [ChatMessageInput])] {
        [("leadingSystem", ChatMessageInput.leadingSystem(turns)), ("alternating", ChatMessageInput.alternating(turns))]
    }

    static func briefly(_ error: any Error, limit: Int = 300) -> String {
        let text = String(describing: error)
        return text.count > limit ? String(text.prefix(limit)) + "…" : text
    }

    static func isTemplateRefusal(_ error: any Error) -> Bool {
        if error is TemplateException { return true }
        if case JinjaError.runtime = error { return true }
        if case Tokenizers.TokenizerError.chatTemplate = error { return true }
        return false
    }

    static func toolCall(_ call: ToolCallOutput) -> ToolCall {
        let trimmed = call.arguments.trimmingCharacters(in: .whitespacesAndNewlines)
        let arguments: [String: JSONValue] = trimmed.isEmpty
            ? [:]
            : ((try? JSONDecoder().decode([String: JSONValue].self, from: Data(trimmed.utf8)))
                ?? ["input": .string(call.arguments)])
        return ToolCall(function: .init(name: call.name, arguments: withoutNullMembers(arguments)), id: call.id.isEmpty ? nil : call.id)
    }

    static func withoutNullMembers(_ object: [String: JSONValue]) -> [String: JSONValue] {
        object.compactMapValues(withoutNulls)
    }

    static func withoutNulls(_ value: JSONValue) -> JSONValue? {
        switch value {
        case .null: nil
        case .object(let inner): .object(withoutNullMembers(inner))
        case .array(let items): .array(items.compactMap(withoutNulls))
        default: value
        }
    }

    static func toolSpecs(_ tools: [ToolDefinition]?) -> [ToolSpec]? {
        guard let tools, !tools.isEmpty else { return nil }
        return tools.map { tool in
            var function: [String: any Sendable] = ["name": tool.name]
            if let description = tool.description { function["description"] = description }
            if let json = tool.parametersJSON,
               let schema = try? JSONSerialization.jsonObject(with: Data(json.utf8)) {
                function["parameters"] = sendable(schema)
            }
            return ["type": "function", "function": function]
        }
    }

    static func sendable(_ value: Any) -> any Sendable {
        switch value {
        case is NSNull:                 return Optional<String>.none as any Sendable
        case let dict as [String: Any]: return dict.mapValues { sendable($0) }
        case let array as [Any]:        return array.map { sendable($0) }
        case let number as NSNumber:
            if CFGetTypeID(number) == CFBooleanGetTypeID() { return number.boolValue }
            return number.doubleValue.rounded() == number.doubleValue ? number.intValue : number.doubleValue
        case let string as String:      return string
        default:                        return String(describing: value)
        }
    }

    static func resolveRejectedToolCall(
        reason: String, toolName: String?, callID: String?,
        rawText: String, truncated: Bool, declaredTools: Set<String>
    ) -> StreamChunk {
        if reason == "malformed_syntax",
           let call = ToolCallRepairer.repairToolCall(
               name: toolName, callID: callID, rawText: rawText, truncated: truncated, declaredTools: declaredTools) {
            return .toolCall(call)
        }
        let tool = toolName.map { " to \($0)" } ?? ""
        return .text("\n[tool call\(tool) rejected: \(reason)]")
    }

    static func toolCallOutput(_ call: ToolCall) -> ToolCallOutput {
        let arguments = (try? JSONEncoder().encode(call.function.arguments)).flatMap { String(data: $0, encoding: .utf8) } ?? "{}"
        let id = call.id.flatMap { $0.isEmpty ? nil : $0 } ?? "call_\(UUID().uuidString.prefix(24))"
        return ToolCallOutput(id: id, name: call.function.name, arguments: arguments)
    }
}
