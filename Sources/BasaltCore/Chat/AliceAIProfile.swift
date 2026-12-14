import Foundation

public enum TextToolCallStyle: Sendable, Equatable {
    case none
    case nemotron
    case aliceAI
    case gigaChat
    case drTulu
}

public struct AliceAIProfile: ModelProfile {
    public static let cotStartMarker = "[COT_START]"
    public static let cotEndMarker = "[COT_END]"
    public static let toolCallStartMarker = "[TOOL_CALL_START]"
    public static let defaultStopStrings = ["</s>", "\n\n user:"]

    public let name = "alice_ai"

    public init() {}

    public func templateContext(for reasoning: ReasoningPolicy) -> [String: any Sendable] {
        switch reasoning {
        case .modelDefault:
            return [:]
        case .disabled:
            return ["enable_thinking": false]
        case .effort(let level):
            return ["enable_thinking": level != "none"]
        }
    }

    public var thinkingMarkers: ThinkingMarkers {
        ThinkingMarkers(open: [Self.cotStartMarker], close: [Self.cotEndMarker])
    }

    public var defaultMaxTokens: Int { 32_768 }

    public var defaultMinP: Float? { nil }

    public var stripsTrailingPromptWhitespace: Bool { true }

    public var writesToolCallsAsText: Bool { true }

    public var textToolCallStyle: TextToolCallStyle { .aliceAI }

    public var stopStrings: [String] { Self.defaultStopStrings }
}

public struct AliceAIToolCallScanner: Sendable {
    static let marker = AliceAIProfile.toolCallStartMarker
    private var pending = ""

    public init() {}

    public mutating func feed(_ text: String) -> [StreamChunk] {
        pending += text
        var chunks: [StreamChunk] = []
        while let start = pending.range(of: Self.marker) {
            appendText(String(pending[..<start.lowerBound]), to: &chunks)
            guard let outcome = parseToolCall(from: start) else {
                pending = String(pending[start.lowerBound...])
                return chunks
            }
            chunks.append(outcome.chunk)
            pending = String(pending[outcome.nextIndex...])
        }
        let held = (1 ..< Self.marker.count).last { pending.hasSuffix(Self.marker.prefix($0)) } ?? 0
        appendText(String(pending.dropLast(held)), to: &chunks)
        pending = String(pending.suffix(held))
        return chunks
    }

    public mutating func finish() -> [StreamChunk] {
        defer { pending = "" }
        return pending.isEmpty ? [] : [.text(pending)]
    }

    private func parseToolCall(from start: Range<String.Index>) -> (chunk: StreamChunk, nextIndex: String.Index)? {
        guard let newline = pending[start.upperBound...].firstIndex(of: "\n") else { return nil }
        let name = pending[start.upperBound ..< newline].trimmingCharacters(in: .whitespacesAndNewlines)
        let afterNewline = pending.index(after: newline)
        guard !name.isEmpty else {
            return (.text(String(pending[start.lowerBound ..< afterNewline])), afterNewline)
        }
        let jsonStart = skipSpaces(from: afterNewline)
        guard jsonStart < pending.endIndex else { return nil }
        guard pending[jsonStart] == "{" else {
            return (.text(String(pending[start.lowerBound ..< jsonStart])), jsonStart)
        }
        guard let jsonEnd = Self.balancedJSONEnd(in: pending, from: jsonStart) else { return nil }
        let body = String(pending[jsonStart ..< jsonEnd])
        guard let arguments = Self.normalizedArguments(body) else {
            return (.text(String(pending[start.lowerBound ..< jsonEnd])), jsonEnd)
        }
        let call = ToolCallOutput(id: "call_\(UUID().uuidString.prefix(24))", name: name, arguments: arguments)
        return (.toolCall(call), jsonEnd)
    }

    private func skipSpaces(from index: String.Index) -> String.Index {
        var cursor = index
        while cursor < pending.endIndex, pending[cursor] == " " || pending[cursor] == "\t" {
            cursor = pending.index(after: cursor)
        }
        return cursor
    }

    private func appendText(_ text: String, to chunks: inout [StreamChunk]) {
        if !text.isEmpty { chunks.append(.text(text)) }
    }

    static func balancedJSONEnd(in text: String, from start: String.Index) -> String.Index? {
        var depth = 0
        var inString = false
        var escaped = false
        var cursor = start
        while cursor < text.endIndex {
            let ch = text[cursor]
            if inString {
                if escaped { escaped = false }
                else if ch == "\\" { escaped = true }
                else if ch == "\"" { inString = false }
            } else if ch == "\"" {
                inString = true
            } else if ch == "{" {
                depth += 1
            } else if ch == "}" {
                depth -= 1
                if depth == 0 { return text.index(after: cursor) }
            }
            cursor = text.index(after: cursor)
        }
        return nil
    }

    static func normalizedArguments(_ body: String) -> String? {
        guard let object = try? JSONSerialization.jsonObject(with: Data(body.utf8)) as? [String: Any],
              let data = try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys, .withoutEscapingSlashes])
        else { return nil }
        return String(data: data, encoding: .utf8)
    }
}

public enum TextToolCallScanner: Sendable {
    case nemotron(NemotronToolCallScanner)
    case aliceAI(AliceAIToolCallScanner)
    case gigaChat(GigaChatToolCallScanner)
    case drTulu(DRTuluToolCallScanner)

    public init?(style: TextToolCallStyle) {
        switch style {
        case .none: return nil
        case .nemotron: self = .nemotron(NemotronToolCallScanner())
        case .aliceAI: self = .aliceAI(AliceAIToolCallScanner())
        case .gigaChat: self = .gigaChat(GigaChatToolCallScanner())
        case .drTulu: self = .drTulu(DRTuluToolCallScanner())
        }
    }

    public mutating func discardPendingToolCallMarker() {
        guard case .gigaChat(var scanner) = self else { return }
        scanner.discardPendingMarker()
        self = .gigaChat(scanner)
    }

    public mutating func feed(_ text: String) -> [StreamChunk] {
        switch self {
        case .nemotron(var scanner):
            let chunks = scanner.feed(text)
            self = .nemotron(scanner)
            return chunks
        case .aliceAI(var scanner):
            let chunks = scanner.feed(text)
            self = .aliceAI(scanner)
            return chunks
        case .gigaChat(var scanner):
            let chunks = scanner.feed(text)
            self = .gigaChat(scanner)
            return chunks
        case .drTulu(var scanner):
            let chunks = scanner.feed(text)
            self = .drTulu(scanner)
            return chunks
        }
    }

    public mutating func finish() -> [StreamChunk] {
        switch self {
        case .nemotron(var scanner):
            let chunks = scanner.finish()
            self = .nemotron(scanner)
            return chunks
        case .aliceAI(var scanner):
            let chunks = scanner.finish()
            self = .aliceAI(scanner)
            return chunks
        case .gigaChat(var scanner):
            let chunks = scanner.finish()
            self = .gigaChat(scanner)
            return chunks
        case .drTulu(var scanner):
            let chunks = scanner.finish()
            self = .drTulu(scanner)
            return chunks
        }
    }
}

public struct StopStringMatcher: Sendable {
    private let stops: [String]
    private var pending = ""

    public init?(stops: [String]) {
        let valid = stops.filter { !$0.isEmpty }
        guard !valid.isEmpty else { return nil }
        self.stops = valid
    }

    public mutating func feed(_ text: String) -> (text: String, stopped: Bool) {
        pending += text
        if let hit = stops.compactMap({ pending.range(of: $0) }).min(by: { $0.lowerBound < $1.lowerBound }) {
            let before = String(pending[..<hit.lowerBound])
            pending = ""
            return (before, true)
        }
        let held = Self.holdbackCount(in: pending, stops: stops)
        let emitted = String(pending.dropLast(held))
        pending = String(pending.suffix(held))
        return (emitted, false)
    }

    public mutating func finish() -> String {
        defer { pending = "" }
        return pending
    }

    static func holdbackCount(in text: String, stops: [String]) -> Int {
        var best = 0
        for stop in stops {
            let limit = min(text.count, stop.count - 1)
            guard limit > best else { continue }
            for length in stride(from: limit, through: best + 1, by: -1) {
                if text.hasSuffix(stop.prefix(length)) {
                    best = length
                    break
                }
            }
        }
        return best
    }
}
