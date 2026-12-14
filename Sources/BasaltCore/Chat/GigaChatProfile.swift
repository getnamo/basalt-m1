import Foundation

public struct GigaChatProfile: ModelProfile {
    public static let toolCallMarker = "<|function_call|>"

    public let name = "gigachat"

    public init() {}

    public func templateContext(for reasoning: ReasoningPolicy) -> [String: any Sendable] {
        switch reasoning {
        case .modelDefault:        return [:]
        case .disabled:            return ["enable_thinking": false]
        case .effort(let level):   return ["reasoning_effort": level]
        }
    }

    public var thinkingMarkers: ThinkingMarkers {
        ThinkingMarkers(open: ["<think>"], close: ["</think>"])
    }

    public var defaultMaxTokens: Int { 8192 }

    public var defaultMinP: Float? { nil }

    public var writesToolCallsAsText: Bool { false }

    public var textToolCallStyle: TextToolCallStyle { .gigaChat }
}

public struct GigaChatToolCallScanner: Sendable {
    static let marker = GigaChatProfile.toolCallMarker
    private var pending = ""
    private var awaitingPayload = false

    public init() {}

    public mutating func feed(_ text: String) -> [StreamChunk] {
        pending += text
        var chunks: [StreamChunk] = []
        while true {
            if awaitingPayload {
                let consumed = tryParsePayload(into: &chunks)
                if !consumed { return chunks }
                continue
            }
            if let hit = pending.range(of: Self.marker) {
                let prefix = String(pending[..<hit.lowerBound])
                if !prefix.isEmpty { chunks.append(.text(prefix)) }
                pending = String(pending[hit.upperBound...])
                awaitingPayload = true
                continue
            }
            let held = (1 ..< Self.marker.count).last { pending.hasSuffix(Self.marker.prefix($0)) } ?? 0
            let safe = String(pending.dropLast(held))
            if !safe.isEmpty { chunks.append(.text(safe)) }
            pending = String(pending.suffix(held))
            return chunks
        }
    }

    public mutating func discardPendingMarker() {
        if awaitingPayload {
            let trimmed = pending.drop(while: { $0.isWhitespace })
            pending = String(trimmed)
            awaitingPayload = false
        } else if pending == Self.marker || Self.marker.hasPrefix(pending) {
            pending = ""
        }
    }

    public mutating func finish() -> [StreamChunk] {
        var chunks: [StreamChunk] = []
        if awaitingPayload {
            _ = tryParsePayload(into: &chunks)
            let rest = String(pending.drop(while: { $0.isWhitespace }))
            pending = ""
            awaitingPayload = false
            if !rest.isEmpty { chunks.append(.text(rest)) }
            return chunks
        }
        let leftover = pending
        pending = ""
        return leftover.isEmpty ? chunks : chunks + [.text(leftover)]
    }

    private mutating func tryParsePayload(into chunks: inout [StreamChunk]) -> Bool {
        let trimmedStart = pending.firstIndex(where: { !$0.isWhitespace })
        guard let start = trimmedStart else {
            pending = ""
            return false
        }
        guard pending[start] == "{" else {
            awaitingPayload = false
            return true
        }
        guard let jsonEnd = AliceAIToolCallScanner.balancedJSONEnd(in: pending, from: start) else {
            return false
        }
        let body = String(pending[start ..< jsonEnd])
        pending = String(pending[jsonEnd...])
        awaitingPayload = false
        if let call = Self.decodeToolCall(body) {
            chunks.append(.toolCall(call))
        } else {
            chunks.append(.text(body))
        }
        return true
    }

    private static func decodeToolCall(_ body: String) -> ToolCallOutput? {
        guard let data = body.data(using: .utf8),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let name = object["name"] as? String, !name.isEmpty else {
            return nil
        }
        let rawArgs = object["arguments"] ?? object["parameters"]
        let argsString: String
        if let dict = rawArgs as? [String: Any],
           let encoded = try? JSONSerialization.data(withJSONObject: dict, options: [.sortedKeys, .withoutEscapingSlashes]),
           let text = String(data: encoded, encoding: .utf8) {
            argsString = text
        } else if let str = rawArgs as? String, !str.isEmpty {
            argsString = AliceAIToolCallScanner.normalizedArguments(str) ?? str
        } else {
            argsString = "{}"
        }
        return ToolCallOutput(id: "call_\(UUID().uuidString.prefix(24))", name: name, arguments: argsString)
    }
}
