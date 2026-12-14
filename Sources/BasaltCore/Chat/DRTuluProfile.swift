import Foundation

public enum DRTuluXMLSegment: Sendable, Equatable {
    case reasoning(String)
    case toolCall(ToolCallOutput)
    case toolOutput(String)
    case answer(String)
    case text(String)
}

public struct DRTuluProfile: ModelProfile {
    public static let modelId = "allenai/DR-Tulu2-4B"
    public static let defaultMaxToolRounds = 150
    public static let defaultMaxTokens = 32_768
    public static let defaultContextWindow = 131_072
    public static let callToolOpenPrefix = "<call_tool"
    public static let callToolCloseTag = "</call_tool>"
    public static let toolOutputOpenTag = "<tool_output>"
    public static let toolOutputCloseTag = "</tool_output>"
    public static let answerOpenTag = "<answer>"
    public static let answerCloseTag = "</answer>"
    public static let defaultStopStrings = [toolOutputOpenTag]
    public static let recommendedSampling = SamplingDefaults(
        temperature: 1.0,
        topP: 0.95,
        topK: 20,
        repetitionPenalty: 1.0
    )

    public let name = "dr_tulu"

    public init() {}

    public func templateContext(for reasoning: ReasoningPolicy) -> [String: any Sendable] {
        QwenProfile().templateContext(for: reasoning)
    }

    public var thinkingMarkers: ThinkingMarkers {
        ThinkingMarkers(open: ["<think>"], close: ["</think>"])
    }

    public var defaultMaxTokens: Int { Self.defaultMaxTokens }

    public var defaultMinP: Float? { nil }

    public var writesToolCallsAsText: Bool { true }

    public var textToolCallStyle: TextToolCallStyle { .drTulu }

    public var stopStrings: [String] { Self.defaultStopStrings }
}

public enum DRTuluXMLParser: Sendable {
    enum CallToolOutcome {
        case notCallTool
        case needMore
        case complete(ToolCallOutput, String.Index)
        case malformed(String.Index)
    }

    private enum OpeningOutcome {
        case notCallTool
        case needMore
        case selfClosing(Substring, String.Index)
        case opened(Substring, String.Index)
    }

    public static func parseTranscript(_ text: String) -> [DRTuluXMLSegment] {
        var segments: [DRTuluXMLSegment] = []
        var cursor = text.startIndex
        while cursor < text.endIndex {
            guard let hit = earliestTranscriptTag(in: text, from: cursor) else {
                appendText(String(text[cursor...]), to: &segments)
                break
            }
            appendText(String(text[cursor ..< hit.range.lowerBound]), to: &segments)
            cursor = consumeTranscriptTag(hit.kind, at: hit.range, in: text, into: &segments)
        }
        return segments
    }

    static func parseCallTool(in text: String, from start: String.Index) -> CallToolOutcome {
        switch scanOpening(in: text, from: start) {
        case .notCallTool:
            return .notCallTool
        case .needMore:
            return .needMore
        case .selfClosing(let attrs, let next):
            return buildCall(attributes: attrs, body: nil, nextIndex: next)
        case .opened(let attrs, let bodyStart):
            guard let close = text.range(of: DRTuluProfile.callToolCloseTag, range: bodyStart ..< text.endIndex) else {
                return .needMore
            }
            return buildCall(
                attributes: attrs,
                body: String(text[bodyStart ..< close.lowerBound]),
                nextIndex: close.upperBound
            )
        }
    }

    private static func buildCall(attributes rawAttrs: Substring, body: String?, nextIndex: String.Index) -> CallToolOutcome {
        var parsed = parseAttributes(rawAttrs)
        guard let rawName = parsed.removeValue(forKey: "name")?.trimmingCharacters(in: .whitespacesAndNewlines),
              !rawName.isEmpty,
              let arguments = encodeArguments(attributes: parsed, body: body) else {
            return .malformed(nextIndex)
        }
        let call = ToolCallOutput(id: "call_\(UUID().uuidString.prefix(24))", name: rawName, arguments: arguments)
        return .complete(call, nextIndex)
    }

    private static func scanOpening(in text: String, from start: String.Index) -> OpeningOutcome {
        let prefix = DRTuluProfile.callToolOpenPrefix
        guard text[start...].hasPrefix(prefix) else { return .notCallTool }
        let afterPrefix = text.index(start, offsetBy: prefix.count)
        guard afterPrefix < text.endIndex else { return .needMore }
        let boundary = text[afterPrefix]
        guard boundary.isWhitespace || boundary == ">" || boundary == "/" else { return .notCallTool }
        var cursor = afterPrefix
        var quote: Character?
        while cursor < text.endIndex {
            let ch = text[cursor]
            if let q = quote {
                if ch == q { quote = nil }
            } else if ch == "\"" || ch == "'" {
                quote = ch
            } else if ch == ">" {
                let next = text.index(after: cursor)
                if cursor > afterPrefix, text[text.index(before: cursor)] == "/" {
                    return .selfClosing(text[afterPrefix ..< text.index(before: cursor)], next)
                }
                return .opened(text[afterPrefix ..< cursor], next)
            }
            cursor = text.index(after: cursor)
        }
        return .needMore
    }

    private static func parseAttributes(_ slice: Substring) -> [String: String] {
        var result: [String: String] = [:]
        var cursor = slice.startIndex
        while cursor < slice.endIndex {
            while cursor < slice.endIndex, slice[cursor].isWhitespace { cursor = slice.index(after: cursor) }
            let keyStart = cursor
            while cursor < slice.endIndex, !slice[cursor].isWhitespace, slice[cursor] != "=" {
                cursor = slice.index(after: cursor)
            }
            let key = String(slice[keyStart ..< cursor])
            while cursor < slice.endIndex, slice[cursor].isWhitespace { cursor = slice.index(after: cursor) }
            guard !key.isEmpty, cursor < slice.endIndex, slice[cursor] == "=" else {
                if cursor < slice.endIndex { cursor = slice.index(after: cursor) }
                continue
            }
            cursor = slice.index(after: cursor)
            while cursor < slice.endIndex, slice[cursor].isWhitespace { cursor = slice.index(after: cursor) }
            guard cursor < slice.endIndex else { break }
            let quote = slice[cursor]
            guard quote == "\"" || quote == "'" else { continue }
            cursor = slice.index(after: cursor)
            let valStart = cursor
            while cursor < slice.endIndex, slice[cursor] != quote { cursor = slice.index(after: cursor) }
            result[key] = decodeEntities(String(slice[valStart ..< cursor]))
            if cursor < slice.endIndex { cursor = slice.index(after: cursor) }
        }
        return result
    }

    private static func encodeArguments(attributes: [String: String], body: String?) -> String? {
        var object: [String: Any] = attributes
        let trimmedBody = body?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        if !trimmedBody.isEmpty {
            let unescaped = decodeEntities(trimmedBody)
            if unescaped.hasPrefix("{"),
               let json = try? JSONSerialization.jsonObject(with: Data(unescaped.utf8)) as? [String: Any] {
                for (key, value) in json { object[key] = value }
            } else {
                object["input"] = unescaped
            }
        }
        guard let data = try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys, .withoutEscapingSlashes]) else {
            return nil
        }
        return String(data: data, encoding: .utf8)
    }

    static func decodeEntities(_ text: String) -> String {
        guard text.contains("&") else { return text }
        return text
            .replacingOccurrences(of: "&quot;", with: "\"")
            .replacingOccurrences(of: "&apos;", with: "'")
            .replacingOccurrences(of: "&lt;", with: "<")
            .replacingOccurrences(of: "&gt;", with: ">")
            .replacingOccurrences(of: "&amp;", with: "&")
    }
}

extension DRTuluXMLParser {
    private enum TranscriptTag {
        case think, callTool, toolOutput, answer
    }

    private static let transcriptTags: [(TranscriptTag, String)] = [
        (.think, "<think>"),
        (.callTool, DRTuluProfile.callToolOpenPrefix),
        (.toolOutput, DRTuluProfile.toolOutputOpenTag),
        (.answer, DRTuluProfile.answerOpenTag),
    ]

    private static func earliestTranscriptTag(in text: String, from cursor: String.Index) -> (kind: TranscriptTag, range: Range<String.Index>)? {
        transcriptTags.compactMap { kind, tag in
            text.range(of: tag, range: cursor ..< text.endIndex).map { (kind, $0) }
        }.min { $0.range.lowerBound < $1.range.lowerBound }
    }

    private static func consumeTranscriptTag(
        _ kind: TranscriptTag, at range: Range<String.Index>, in text: String, into segments: inout [DRTuluXMLSegment]
    ) -> String.Index {
        switch kind {
        case .think:
            return consumeEnclosed(open: range, closeTag: "</think>", in: text, into: &segments) { .reasoning($0) }
        case .toolOutput:
            return consumeEnclosed(open: range, closeTag: DRTuluProfile.toolOutputCloseTag, in: text, into: &segments) { .toolOutput($0) }
        case .answer:
            return consumeEnclosed(open: range, closeTag: DRTuluProfile.answerCloseTag, in: text, into: &segments) { .answer($0) }
        case .callTool:
            switch parseCallTool(in: text, from: range.lowerBound) {
            case .complete(let call, let next):
                segments.append(.toolCall(call))
                return next
            case .malformed(let next):
                appendText(String(text[range.lowerBound ..< next]), to: &segments)
                return next
            case .notCallTool, .needMore:
                appendText(String(text[range]), to: &segments)
                return range.upperBound
            }
        }
    }

    private static func consumeEnclosed(
        open: Range<String.Index>, closeTag: String, in text: String,
        into segments: inout [DRTuluXMLSegment], wrap: (String) -> DRTuluXMLSegment
    ) -> String.Index {
        guard let close = text.range(of: closeTag, range: open.upperBound ..< text.endIndex) else {
            appendText(String(text[open.lowerBound...]), to: &segments)
            return text.endIndex
        }
        segments.append(wrap(String(text[open.upperBound ..< close.lowerBound])))
        return close.upperBound
    }

    private static func appendText(_ value: String, to segments: inout [DRTuluXMLSegment]) {
        if !value.isEmpty { segments.append(.text(value)) }
    }
}

public struct DRTuluToolCallScanner: Sendable {
    private enum Marker {
        case callTool, answerOpen, answerClose, toolOutputOpen
    }

    private static let holdbackMarkers = [
        DRTuluProfile.callToolOpenPrefix,
        DRTuluProfile.answerOpenTag,
        DRTuluProfile.answerCloseTag,
        DRTuluProfile.toolOutputOpenTag,
        DRTuluProfile.toolOutputCloseTag,
    ]

    private var pending = ""
    private var insideToolOutput = false

    public init() {}

    public mutating func feed(_ text: String) -> [StreamChunk] {
        pending += text
        var chunks: [StreamChunk] = []
        while !pending.isEmpty {
            if insideToolOutput {
                if let close = pending.range(of: DRTuluProfile.toolOutputCloseTag) {
                    pending = String(pending[close.upperBound...])
                    insideToolOutput = false
                    continue
                }
                let keep = min(pending.count, DRTuluProfile.toolOutputCloseTag.count - 1)
                pending = String(pending.suffix(keep))
                return chunks
            }
            guard let hit = earliestMarker(in: pending) else {
                let held = StopStringMatcher.holdbackCount(in: pending, stops: Self.holdbackMarkers)
                appendText(String(pending.dropLast(held)), to: &chunks)
                pending = String(pending.suffix(held))
                return chunks
            }
            appendText(String(pending[..<hit.range.lowerBound]), to: &chunks)
            if !consume(hit.kind, at: hit.range, into: &chunks) {
                return chunks
            }
        }
        return chunks
    }

    public mutating func finish() -> [StreamChunk] {
        defer {
            pending = ""
            insideToolOutput = false
        }
        guard !insideToolOutput, !pending.isEmpty else { return [] }
        if pending == DRTuluProfile.answerOpenTag || pending == DRTuluProfile.answerCloseTag {
            return []
        }
        return [.text(pending)]
    }

    private mutating func consume(_ kind: Marker, at range: Range<String.Index>, into chunks: inout [StreamChunk]) -> Bool {
        switch kind {
        case .answerOpen, .answerClose:
            pending = String(pending[range.upperBound...])
            return true
        case .toolOutputOpen:
            pending = String(pending[range.upperBound...])
            insideToolOutput = true
            return true
        case .callTool:
            switch DRTuluXMLParser.parseCallTool(in: pending, from: range.lowerBound) {
            case .needMore:
                pending = String(pending[range.lowerBound...])
                return false
            case .notCallTool:
                appendText(String(pending[range]), to: &chunks)
                pending = String(pending[range.upperBound...])
                return true
            case .complete(let call, let next):
                chunks.append(.toolCall(call))
                pending = String(pending[next...])
                return true
            case .malformed(let next):
                appendText(String(pending[range.lowerBound ..< next]), to: &chunks)
                pending = String(pending[next...])
                return true
            }
        }
    }

    private func earliestMarker(in text: String) -> (kind: Marker, range: Range<String.Index>)? {
        let candidates: [(Marker, String)] = [
            (.callTool, DRTuluProfile.callToolOpenPrefix),
            (.answerOpen, DRTuluProfile.answerOpenTag),
            (.answerClose, DRTuluProfile.answerCloseTag),
            (.toolOutputOpen, DRTuluProfile.toolOutputOpenTag),
        ]
        return candidates.compactMap { kind, tag in
            text.range(of: tag).map { (kind, $0) }
        }.min { $0.range.lowerBound < $1.range.lowerBound }
    }

    private func appendText(_ text: String, to chunks: inout [StreamChunk]) {
        if !text.isEmpty { chunks.append(.text(text)) }
    }
}
