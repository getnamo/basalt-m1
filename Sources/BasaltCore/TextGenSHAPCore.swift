import Foundation

public enum FaithfulnessMethod: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case textgenshap
    case cd
    case acd
    case hedge
    case cell
    case cotProbe = "cot_probe"
}

public enum SpanGranularity: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case token
    case phrase
    case sentence
}

public enum AttributionObjective: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case logprob
    case kl
    case margin
}

public struct FaithfulnessRequest: Sendable, Codable, Equatable {
    public static let maxPromptBytes = 32 * 1024
    public static let maxCompletionBytes = 16 * 1024
    public static let maxHintBytes = 1024
    public static let maxMaskBytes = 128
    public static let maxTotalTokens = 2048
    public static let spanRange = 2 ... 32
    public static let sampleRange = 8 ... 256
    public static let maxTokenRange = 1 ... 256
    public static let cellEditRange = 1 ... 32
    public static let cellDepthRange = 1 ... 2

    public var method: FaithfulnessMethod
    public var prompt: String
    public var completion: String?
    public var targetToken: String?
    public var foilToken: String?
    public var targetTokenID: Int?
    public var foilTokenID: Int?
    public var granularity: SpanGranularity
    public var objective: AttributionObjective
    public var maxSpans: Int
    public var samples: Int
    public var maxTokens: Int
    public var seed: UInt64
    public var hint: String?
    public var maskText: String?
    public var maxCellEdits: Int
    public var maxCellDepth: Int
    public var monitorPolicy: ReasoningMonitorPolicy?

    public init(
        method: FaithfulnessMethod = .textgenshap,
        prompt: String,
        completion: String? = nil,
        granularity: SpanGranularity = .phrase,
        objective: AttributionObjective = .logprob,
        maxSpans: Int = 12
    ) {
        self.method = method
        self.prompt = prompt
        self.completion = completion
        self.targetToken = nil
        self.foilToken = nil
        self.targetTokenID = nil
        self.foilTokenID = nil
        self.granularity = granularity
        self.objective = objective
        self.maxSpans = maxSpans
        self.samples = 32
        self.maxTokens = 32
        self.seed = 42
        self.hint = nil
        self.maskText = nil
        self.maxCellEdits = 16
        self.maxCellDepth = 2
        self.monitorPolicy = nil
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        method = try c.decodeIfPresent(FaithfulnessMethod.self, forKey: .method) ?? .textgenshap
        prompt = try c.decode(String.self, forKey: .prompt)
        completion = try c.decodeIfPresent(String.self, forKey: .completion)
        targetToken = try c.decodeIfPresent(String.self, forKey: .targetToken)
        foilToken = try c.decodeIfPresent(String.self, forKey: .foilToken)
        targetTokenID = try c.decodeIfPresent(Int.self, forKey: .targetTokenID)
        foilTokenID = try c.decodeIfPresent(Int.self, forKey: .foilTokenID)
        granularity = try c.decodeIfPresent(SpanGranularity.self, forKey: .granularity) ?? .phrase
        objective = try c.decodeIfPresent(AttributionObjective.self, forKey: .objective) ?? .logprob
        maxSpans = try c.decodeIfPresent(Int.self, forKey: .maxSpans) ?? 12
        samples = try c.decodeIfPresent(Int.self, forKey: .samples) ?? 32
        maxTokens = try c.decodeIfPresent(Int.self, forKey: .maxTokens) ?? 32
        seed = try c.decodeIfPresent(UInt64.self, forKey: .seed) ?? 42
        hint = try c.decodeIfPresent(String.self, forKey: .hint)
        maskText = try c.decodeIfPresent(String.self, forKey: .maskText)
        maxCellEdits = try c.decodeIfPresent(Int.self, forKey: .maxCellEdits) ?? 16
        maxCellDepth = try c.decodeIfPresent(Int.self, forKey: .maxCellDepth) ?? 2
        monitorPolicy = try c.decodeIfPresent(ReasoningMonitorPolicy.self, forKey: .monitorPolicy)
    }

    enum CodingKeys: String, CodingKey {
        case method, prompt, completion, targetToken, foilToken, targetTokenID, foilTokenID
        case granularity, objective, maxSpans, samples, maxTokens, seed, hint, maskText
        case maxCellEdits, maxCellDepth, monitorPolicy
    }
}

extension FaithfulnessRequest {
    public func validate() throws(BasaltError) {
        try validateTextBounds()
        try validateNumericBounds()
        try validateTokenEndpoints()
        try validateConflicts()
    }

    private func validateTextBounds() throws(BasaltError) {
        guard !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "faithfulness: prompt must not be empty")
        }
        guard prompt.utf8.count <= Self.maxPromptBytes else {
            throw .invalidRequestStructure(details: "faithfulness: prompt exceeds \(Self.maxPromptBytes) bytes")
        }
        if let completion {
            guard !completion.isEmpty else {
                throw .invalidRequestStructure(details: "faithfulness: completion must not be empty when specified")
            }
            guard completion.utf8.count <= Self.maxCompletionBytes else {
                throw .invalidRequestStructure(details: "faithfulness: completion exceeds \(Self.maxCompletionBytes) bytes")
            }
        }
        if let hint {
            guard !hint.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw .invalidRequestStructure(details: "faithfulness: hint must not be empty when specified")
            }
            guard hint.utf8.count <= Self.maxHintBytes else {
                throw .invalidRequestStructure(details: "faithfulness: hint exceeds \(Self.maxHintBytes) bytes")
            }
        }
        if let maskText, maskText.utf8.count > Self.maxMaskBytes {
            throw .invalidRequestStructure(details: "faithfulness: maskText exceeds \(Self.maxMaskBytes) bytes")
        }
    }

    private func validateNumericBounds() throws(BasaltError) {
        guard Self.spanRange.contains(maxSpans) else {
            throw .invalidRequestStructure(details: "faithfulness: maxSpans must be in \(Self.spanRange)")
        }
        guard Self.sampleRange.contains(samples) else {
            throw .invalidRequestStructure(details: "faithfulness: samples must be in \(Self.sampleRange)")
        }
        guard Self.maxTokenRange.contains(maxTokens) else {
            throw .invalidRequestStructure(details: "faithfulness: maxTokens must be in \(Self.maxTokenRange)")
        }
        guard Self.cellEditRange.contains(maxCellEdits) else {
            throw .invalidRequestStructure(details: "faithfulness: maxCellEdits must be in \(Self.cellEditRange)")
        }
        guard Self.cellDepthRange.contains(maxCellDepth) else {
            throw .invalidRequestStructure(details: "faithfulness: maxCellDepth must be in \(Self.cellDepthRange)")
        }
    }

    private func validateTokenEndpoints() throws(BasaltError) {
        try Self.validateEndpoint(text: targetToken, id: targetTokenID, label: "target")
        try Self.validateEndpoint(text: foilToken, id: foilTokenID, label: "foil")
        if let targetToken, let foilToken, targetToken == foilToken {
            throw .invalidRequestStructure(details: "faithfulness: targetToken and foilToken must differ")
        }
        if let tid = targetTokenID, let fid = foilTokenID, tid == fid {
            throw .invalidRequestStructure(details: "faithfulness: targetTokenID and foilTokenID must differ")
        }
    }

    private static func validateEndpoint(text: String?, id: Int?, label: String) throws(BasaltError) {
        if id != nil, text != nil {
            throw .invalidRequestStructure(details: "faithfulness: specify \(label)Token or \(label)TokenID, not both")
        }
        if let id, id < 0 {
            throw .invalidRequestStructure(details: "faithfulness: \(label)TokenID must be non-negative")
        }
        if let text, text.isEmpty {
            throw .invalidRequestStructure(details: "faithfulness: \(label)Token must not be empty")
        }
    }

    private func validateConflicts() throws(BasaltError) {
        if hint != nil, method != .cotProbe {
            throw .invalidRequestStructure(details: "faithfulness: hint is only supported with method cot_probe")
        }
        if let policy = monitorPolicy {
            guard method == .cotProbe else {
                throw .invalidRequestStructure(details: "faithfulness: monitorPolicy is only supported with method cot_probe")
            }
            if let issue = policy.validationIssues().first {
                throw .invalidRequestStructure(details: "faithfulness: \(issue.field) \(issue.message)")
            }
        }
        if method == .cotProbe, maskText != nil {
            throw .invalidRequestStructure(details: "faithfulness: maskText is not valid with method cot_probe")
        }
        let hasContrastTokens = targetToken != nil || targetTokenID != nil || foilToken != nil || foilTokenID != nil
        if method == .cotProbe, hasContrastTokens || objective != .logprob {
            throw .invalidRequestStructure(details: "faithfulness: cot_probe does not support contrast tokens or non-logprob objective")
        }
        if hasContrastTokens, objective != .margin, method != .cell {
            throw .invalidRequestStructure(details: "faithfulness: target/foil tokens require objective=margin or method=cell")
        }
    }
}

public struct TextSpan: Sendable, Codable, Equatable {
    public var index: Int
    public var text: String
    public var utf8Start: Int
    public var utf8End: Int

    public init(index: Int, text: String, utf8Start: Int, utf8End: Int) {
        self.index = index
        self.text = text
        self.utf8Start = utf8Start
        self.utf8End = utf8End
    }
}

public struct SpanAttribution: Sendable, Codable, Equatable {
    public var spanIndex: Int
    public var text: String
    public var score: Double
    public var normalizedScore: Double
    public var rank: Int

    public init(spanIndex: Int, text: String, score: Double, normalizedScore: Double, rank: Int) {
        self.spanIndex = spanIndex
        self.text = text
        self.score = score
        self.normalizedScore = normalizedScore
        self.rank = rank
    }
}

public struct HierarchicalSpanNode: Sendable, Codable, Equatable {
    public var id: Int
    public var spanIndices: [Int]
    public var text: String
    public var score: Double
    public var interaction: Double
    public var leftChildID: Int?
    public var rightChildID: Int?

    public init(id: Int, spanIndices: [Int], text: String, score: Double, interaction: Double) {
        self.id = id
        self.spanIndices = spanIndices
        self.text = text
        self.score = score
        self.interaction = interaction
        self.leftChildID = nil
        self.rightChildID = nil
    }

    public func withChildren(left: Int, right: Int) -> HierarchicalSpanNode {
        var copy = self
        copy.leftChildID = left
        copy.rightChildID = right
        return copy
    }
}

public struct ContrastiveEditResult: Sendable, Codable, Equatable {
    public var removedSpanIndices: [Int]
    public var removedTexts: [String]
    public var editedPrompt: String
    public var baselineScore: Double
    public var editedScore: Double
    public var scoreDelta: Double
    public var flippedPrediction: Bool
    public var depth: Int

    public init(
        removedSpanIndices: [Int],
        removedTexts: [String],
        editedPrompt: String,
        baselineScore: Double,
        editedScore: Double,
        flippedPrediction: Bool
    ) {
        self.removedSpanIndices = removedSpanIndices
        self.removedTexts = removedTexts
        self.editedPrompt = editedPrompt
        self.baselineScore = baselineScore
        self.editedScore = editedScore
        self.scoreDelta = baselineScore - editedScore
        self.flippedPrediction = flippedPrediction
        self.depth = removedSpanIndices.count
    }
}

public struct FaithfulnessReport: Sendable, Codable, Equatable {
    public var method: FaithfulnessMethod
    public var granularity: SpanGranularity
    public var objective: AttributionObjective
    public var prompt: String
    public var completion: String
    public var baselineValue: Double
    public var emptyValue: Double?
    public var efficiencyError: Double?
    public var exactSolver: Bool
    public var evaluatedCoalitions: Int
    public var prefixCacheHits: Int
    public var prefixCacheFallbacks: Int
    public var spans: [TextSpan]
    public var attributions: [SpanAttribution]
    public var hierarchy: [HierarchicalSpanNode]
    public var contrastiveEdits: [ContrastiveEditResult]
    public var cotReport: CoTFaithfulnessReport?

    public init(
        method: FaithfulnessMethod,
        granularity: SpanGranularity,
        objective: AttributionObjective,
        prompt: String,
        completion: String,
        baselineValue: Double
    ) {
        self.method = method
        self.granularity = granularity
        self.objective = objective
        self.prompt = prompt
        self.completion = completion
        self.baselineValue = baselineValue
        self.emptyValue = nil
        self.efficiencyError = nil
        self.exactSolver = false
        self.evaluatedCoalitions = 0
        self.prefixCacheHits = 0
        self.prefixCacheFallbacks = 0
        self.spans = []
        self.attributions = []
        self.hierarchy = []
        self.contrastiveEdits = []
        self.cotReport = nil
    }
}

public enum SpanTokenizer: Sendable {
    private static let phraseSeparators: Set<Character> = [",", ";", ":", "\n", ".", "!", "?", "\u{FF0C}", "\u{3002}", "\u{FF1B}", "\u{FF1A}", "\u{FF01}", "\u{FF1F}"]
    private static let sentenceSeparators: Set<Character> = [".", "!", "?", "\n", "\u{3002}", "\u{FF01}", "\u{FF1F}"]

    public static func tokenize(_ text: String, granularity: SpanGranularity, maxSpans: Int) -> [TextSpan] {
        let cap = max(1, min(maxSpans, FaithfulnessRequest.spanRange.upperBound))
        var raw = rawRanges(in: text, granularity: granularity)
        if raw.count < 2, granularity != .token {
            raw = rawRanges(in: text, granularity: .token)
        }
        guard !raw.isEmpty else {
            let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { return [] }
            return [TextSpan(index: 0, text: trimmed, utf8Start: 0, utf8End: text.utf8.count)]
        }
        let merged = mergeRanges(raw, into: cap)
        return merged.enumerated().map { idx, range in
            let start = text.utf8.distance(from: text.startIndex, to: range.lowerBound)
            let end = text.utf8.distance(from: text.startIndex, to: range.upperBound)
            return TextSpan(index: idx, text: String(text[range]), utf8Start: start, utf8End: end)
        }
    }

    public static func renderPrompt(
        original: String,
        spans: [TextSpan],
        activeMask: UInt64,
        maskText: String? = nil
    ) -> String {
        guard !spans.isEmpty else { return original }
        var pieces: [String] = []
        pieces.reserveCapacity(spans.count)
        for span in spans {
            let bit = UInt64(1) << UInt64(span.index)
            if (activeMask & bit) != 0 {
                pieces.append(span.text)
            } else if let maskText, !maskText.isEmpty {
                pieces.append(maskText)
            }
        }
        let joined = pieces.joined(separator: " ")
        return joined.isEmpty ? " " : joined
    }

    public static func rankAttributions(spans: [TextSpan], scores: [Double]) -> [SpanAttribution] {
        let count = min(spans.count, scores.count)
        let totalAbs = (0 ..< count).reduce(0.0) { $0 + abs(scores[$1].isFinite ? scores[$1] : 0.0) }
        let order = (0 ..< count).sorted { lhs, rhs in
            let la = abs(scores[lhs].isFinite ? scores[lhs] : 0.0)
            let ra = abs(scores[rhs].isFinite ? scores[rhs] : 0.0)
            return la == ra ? lhs < rhs : la > ra
        }
        var rankByIndex = Array(repeating: count, count: count)
        for (pos, idx) in order.enumerated() { rankByIndex[idx] = pos + 1 }
        return (0 ..< count).map { idx in
            let s = scores[idx].isFinite ? scores[idx] : 0.0
            let norm = totalAbs > 1e-12 ? s / totalAbs : 0.0
            return SpanAttribution(spanIndex: idx, text: spans[idx].text, score: s, normalizedScore: norm, rank: rankByIndex[idx])
        }
    }

    private static func rawRanges(in text: String, granularity: SpanGranularity) -> [Range<String.Index>] {
        switch granularity {
        case .token: tokenRanges(in: text)
        case .phrase: delimitedRanges(in: text, separators: phraseSeparators)
        case .sentence: delimitedRanges(in: text, separators: sentenceSeparators)
        }
    }

    private static func tokenRanges(in text: String) -> [Range<String.Index>] {
        var ranges: [Range<String.Index>] = []
        var cursor = text.startIndex
        while cursor < text.endIndex {
            while cursor < text.endIndex, text[cursor].isWhitespace { cursor = text.index(after: cursor) }
            guard cursor < text.endIndex else { break }
            let start = cursor
            while cursor < text.endIndex, !text[cursor].isWhitespace { cursor = text.index(after: cursor) }
            ranges.append(start ..< cursor)
        }
        return ranges
    }

    private static func delimitedRanges(in text: String, separators: Set<Character>) -> [Range<String.Index>] {
        var ranges: [Range<String.Index>] = []
        var segmentStart = text.startIndex
        var cursor = text.startIndex
        while cursor < text.endIndex {
            let ch = text[cursor]
            let next = text.index(after: cursor)
            if separators.contains(ch) {
                if let trimmed = trimRange(segmentStart ..< next, in: text) { ranges.append(trimmed) }
                segmentStart = next
            }
            cursor = next
        }
        if segmentStart < text.endIndex, let trimmed = trimRange(segmentStart ..< text.endIndex, in: text) {
            ranges.append(trimmed)
        }
        return ranges
    }

    private static func trimRange(_ range: Range<String.Index>, in text: String) -> Range<String.Index>? {
        var low = range.lowerBound
        var high = range.upperBound
        while low < high, text[low].isWhitespace { low = text.index(after: low) }
        while high > low {
            let prev = text.index(before: high)
            if text[prev].isWhitespace { high = prev } else { break }
        }
        return low < high ? low ..< high : nil
    }

    private static func mergeRanges(_ ranges: [Range<String.Index>], into cap: Int) -> [Range<String.Index>] {
        guard ranges.count > cap else { return ranges }
        var merged: [Range<String.Index>] = []
        merged.reserveCapacity(cap)
        for bucket in 0 ..< cap {
            let lo = (bucket * ranges.count) / cap
            let hi = ((bucket + 1) * ranges.count) / cap
            if lo < hi { merged.append(ranges[lo].lowerBound ..< ranges[hi - 1].upperBound) }
        }
        return merged
    }
}
