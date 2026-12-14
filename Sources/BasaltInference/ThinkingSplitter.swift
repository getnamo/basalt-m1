import Foundation

struct ThinkingSplitter: Sendable {
    enum Segment: Equatable, Sendable {
        case reasoning(String)
        case answer(String)
    }

    private(set) var isThinking: Bool
    private let specialClosers: Set<String>
    private let reopens: Bool
    private var closed = false
    private var trimsAnswerStart = false
    private var dropsNewline = false
    private var buffer = ""
    private var chunkStarts: [Int] = []

    init(startsThinking: Bool, specialClosers: Set<String> = [], reopens: Bool = true) {
        isThinking = startsThinking
        self.specialClosers = specialClosers
        self.reopens = reopens
    }

    mutating func feed(_ text: String, final: Bool = false) -> [Segment] {
        if !text.isEmpty { chunkStarts.append(buffer.unicodeScalars.count) }
        buffer.append(text)
        dropLeadingNewline()
        var segments: [Segment] = []
        while !buffer.isEmpty {
            guard let boundary = nextMarker() else {
                let held = final ? 0 : MLXInferenceEngine.thinkingMarkerHoldback
                guard buffer.count > held else { break }
                let cut = buffer.index(buffer.endIndex, offsetBy: -held)
                append(String(buffer[..<cut]), to: &segments)
                consume(upTo: cut)
                break
            }
            let opensThinking = !isThinking && (reopens || !closed) && MLXInferenceEngine.thinkingOpeners.contains(String(buffer[boundary]))
            append(String(buffer[..<boundary.lowerBound]), to: &segments)
            consume(upTo: boundary.upperBound)
            dropsNewline = true
            dropLeadingNewline()
            if isThinking {
                trimsAnswerStart = true
                closed = true
            }
            isThinking = opensThinking
        }
        return segments
    }

    private mutating func dropLeadingNewline() {
        guard dropsNewline, let first = buffer.first else { return }
        dropsNewline = false
        if first == "\n" { consume(upTo: buffer.index(after: buffer.startIndex)) }
    }

    private mutating func consume(upTo end: String.Index) {
        let count = buffer.unicodeScalars.distance(from: buffer.startIndex, to: end)
        buffer.removeSubrange(..<end)
        chunkStarts = chunkStarts.compactMap { $0 >= count ? $0 - count : nil }
    }

    private func nextMarker() -> Range<String.Index>? {
        if isThinking { return firstCloser(MLXInferenceEngine.thinkingClosers) }
        return [MLXInferenceEngine.firstMarker(MLXInferenceEngine.thinkingOpeners, in: buffer),
                firstCloser(MLXInferenceEngine.strayThinkingClosers)]
            .compactMap { $0 }.min { $0.lowerBound < $1.lowerBound }
    }

    private func firstCloser(_ closers: [String]) -> Range<String.Index>? {
        let active = specialClosers.isEmpty ? closers : closers.filter { specialClosers.contains($0) }
        return active.compactMap { closer -> Range<String.Index>? in
            var from = buffer.startIndex
            while let found = buffer.range(of: closer, range: from..<buffer.endIndex) {
                if specialClosers.isEmpty || arrivedAsWholeChunk(found) { return found }
                from = buffer.index(after: found.lowerBound)
            }
            return nil
        }.min { $0.lowerBound < $1.lowerBound }
    }

    private func arrivedAsWholeChunk(_ range: Range<String.Index>) -> Bool {
        let scalars = buffer.unicodeScalars
        let lower = scalars.distance(from: scalars.startIndex, to: range.lowerBound)
        let upper = scalars.distance(from: scalars.startIndex, to: range.upperBound)
        let starts = chunkStarts.contains(lower)
        let ends = upper == scalars.count || chunkStarts.contains(upper)
        return starts && ends && !chunkStarts.contains { $0 > lower && $0 < upper }
    }

    private mutating func append(_ text: String, to segments: inout [Segment]) {
        guard !text.isEmpty else { return }
        guard !isThinking else { return segments.append(.reasoning(text)) }
        guard trimsAnswerStart else { return segments.append(.answer(text)) }
        let visible = String(text.drop(while: \.isNewline))
        guard !visible.isEmpty else { return }
        trimsAnswerStart = false
        segments.append(.answer(visible))
    }
}
