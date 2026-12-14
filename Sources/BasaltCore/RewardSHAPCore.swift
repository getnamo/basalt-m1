import Foundation

public enum RewardSHAPGranularity: String, Sendable, Codable, Equatable, CaseIterable {
    case turn
    case sentence
    case span
}

public enum RewardSHAPEstimator: String, Sendable, Codable, Equatable, CaseIterable {
    case exact
    case pairedKernel = "paired_kernel"
    case oddSHAP = "odd_shap"
    case faithSHAP = "faith_shap"

    public var regressionMode: ShapleyEstimatorMode {
        switch self {
        case .exact: .exact
        case .pairedKernel: .pairedKernel
        case .oddSHAP: .oddSHAP
        case .faithSHAP: .faithSHAP
        }
    }

    public var maxFeatures: Int { regressionMode.maxFeatures }
    public var interactionOrder: Int { regressionMode.interactionOrder }
    public var requiresEvenSamples: Bool { regressionMode.requiresEvenSamples }
}

public enum RewardSHAPBaseline: String, Sendable, Codable, Equatable, CaseIterable {
    case pad
    case mask
    case neutral
}

public enum RewardSHAPSource: String, Sendable, Codable, Equatable, CaseIterable {
    case rewardHead = "reward_head"
    case sarmHead = "sarm_head"
    case implicitDPO = "implicit_dpo"

    public var requiresHeadPath: Bool { self == .rewardHead || self == .sarmHead }
}

public enum RewardSHAPSection: String, Sendable, Codable, Equatable, CaseIterable {
    case prompt
    case response
}

public struct RewardSHAPRequest: Sendable, Codable, Equatable {
    public static let maxPromptBytes = 32 * 1024
    public static let maxResponseBytes = 32 * 1024
    public static let maxSeqLenRange = 16 ... 4096
    public static let batchSizeRange = 1 ... 16
    public static let sampleRange = 4 ... 256
    public static let topKRange = 1 ... 128
    public static let maxTokenEvaluationBudget = 262_144

    public var prompt: String
    public var response: String
    public var source: RewardSHAPSource = .implicitDPO
    public var headPath: String?
    public var granularity: RewardSHAPGranularity = .sentence
    public var estimator: RewardSHAPEstimator = .pairedKernel
    public var baseline: RewardSHAPBaseline = .neutral
    public var samples: Int = 64
    public var seed: UInt64 = 42
    public var maxSeqLen: Int = 1024
    public var batchSize: Int = 4
    public var dpoBeta: Double = 0.1
    public var topK: Int = 10
    public var spans: [String]?

    public init(
        prompt: String,
        response: String,
        source: RewardSHAPSource = .implicitDPO,
        headPath: String? = nil,
        granularity: RewardSHAPGranularity = .sentence,
        estimator: RewardSHAPEstimator = .pairedKernel
    ) {
        self.prompt = prompt
        self.response = response
        self.source = source
        self.headPath = headPath
        self.granularity = granularity
        self.estimator = estimator
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        prompt = try c.decode(String.self, forKey: .prompt)
        response = try c.decode(String.self, forKey: .response)
        source = try c.decodeIfPresent(RewardSHAPSource.self, forKey: .source) ?? .implicitDPO
        headPath = try c.decodeIfPresent(String.self, forKey: .headPath)
        granularity = try c.decodeIfPresent(RewardSHAPGranularity.self, forKey: .granularity) ?? .sentence
        estimator = try c.decodeIfPresent(RewardSHAPEstimator.self, forKey: .estimator) ?? .pairedKernel
        baseline = try c.decodeIfPresent(RewardSHAPBaseline.self, forKey: .baseline) ?? .neutral
        samples = try c.decodeIfPresent(Int.self, forKey: .samples) ?? 64
        seed = try c.decodeIfPresent(UInt64.self, forKey: .seed) ?? 42
        maxSeqLen = try c.decodeIfPresent(Int.self, forKey: .maxSeqLen) ?? 1024
        batchSize = try c.decodeIfPresent(Int.self, forKey: .batchSize) ?? 4
        dpoBeta = try c.decodeIfPresent(Double.self, forKey: .dpoBeta) ?? 0.1
        topK = try c.decodeIfPresent(Int.self, forKey: .topK) ?? 10
        spans = try c.decodeIfPresent([String].self, forKey: .spans)
    }

    enum CodingKeys: String, CodingKey {
        case prompt, response, source, headPath, granularity, estimator, baseline
        case samples, seed, maxSeqLen, batchSize, dpoBeta, topK, spans
    }

    public func validate() throws(BasaltError) {
        try validateTexts()
        try validateNumericBounds()
        try validateSourceAndSpans()
    }

    public func validateFeatureCount(_ count: Int) throws(BasaltError) {
        guard count >= 1 else {
            throw .invalidRequestStructure(details: "reward_shap: segmentation produced zero active segments")
        }
        guard count <= estimator.maxFeatures else {
            throw .invalidRequestStructure(details: "reward_shap: segment count \(count) exceeds \(estimator.rawValue) limit of \(estimator.maxFeatures)")
        }
    }

    public func validateComputeBudget(plannedEvaluations: Int, tokenSeqLen: Int) throws(BasaltError) {
        guard plannedEvaluations > 0, tokenSeqLen > 0 else {
            throw .invalidRequestStructure(details: "reward_shap: plannedEvaluations and tokenSeqLen must be positive")
        }
        let (product, overflow) = plannedEvaluations.multipliedReportingOverflow(by: tokenSeqLen)
        guard !overflow, product <= Self.maxTokenEvaluationBudget else {
            throw .invalidRequestStructure(
                details: "reward_shap: planned evaluations (\(plannedEvaluations)) * token length (\(tokenSeqLen)) exceeds \(Self.maxTokenEvaluationBudget) budget"
            )
        }
    }

    private func validateTexts() throws(BasaltError) {
        guard !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "reward_shap: prompt must be non-empty")
        }
        guard !response.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "reward_shap: response must be non-empty")
        }
        guard prompt.utf8.count <= Self.maxPromptBytes else {
            throw .invalidRequestStructure(details: "reward_shap: prompt exceeds \(Self.maxPromptBytes) byte limit")
        }
        guard response.utf8.count <= Self.maxResponseBytes else {
            throw .invalidRequestStructure(details: "reward_shap: response exceeds \(Self.maxResponseBytes) byte limit")
        }
    }

    private func validateNumericBounds() throws(BasaltError) {
        guard Self.maxSeqLenRange.contains(maxSeqLen) else {
            throw .invalidRequestStructure(details: "reward_shap: maxSeqLen must be in \(Self.maxSeqLenRange.lowerBound)...\(Self.maxSeqLenRange.upperBound)")
        }
        guard Self.batchSizeRange.contains(batchSize) else {
            throw .invalidRequestStructure(details: "reward_shap: batchSize must be in \(Self.batchSizeRange.lowerBound)...\(Self.batchSizeRange.upperBound)")
        }
        guard Self.sampleRange.contains(samples) else {
            throw .invalidRequestStructure(details: "reward_shap: samples must be in \(Self.sampleRange.lowerBound)...\(Self.sampleRange.upperBound)")
        }
        if estimator.requiresEvenSamples && samples % 2 != 0 {
            throw .invalidRequestStructure(details: "reward_shap: \(estimator.rawValue) requires an even sample count")
        }
        guard dpoBeta.isFinite, dpoBeta > 0, dpoBeta <= 100.0 else {
            throw .invalidRequestStructure(details: "reward_shap: dpoBeta must be finite and in (0, 100]")
        }
        guard Self.topKRange.contains(topK) else {
            throw .invalidRequestStructure(details: "reward_shap: topK must be in \(Self.topKRange.lowerBound)...\(Self.topKRange.upperBound)")
        }
    }

    private func validateSourceAndSpans() throws(BasaltError) {
        let trimmedPath = headPath?.trimmingCharacters(in: .whitespacesAndNewlines)
        if source.requiresHeadPath {
            guard let trimmedPath, !trimmedPath.isEmpty else {
                throw .invalidRequestStructure(details: "reward_shap: source '\(source.rawValue)' requires headPath")
            }
        } else if let trimmedPath, !trimmedPath.isEmpty {
            throw .invalidRequestStructure(details: "reward_shap: source '\(source.rawValue)' forbids headPath")
        }
        if let spans {
            guard granularity == .span else {
                throw .invalidRequestStructure(details: "reward_shap: explicit spans are only allowed with granularity 'span'")
            }
            guard !spans.isEmpty else {
                throw .invalidRequestStructure(details: "reward_shap: spans must not be empty when provided")
            }
            guard spans.allSatisfy({ !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }) else {
                throw .invalidRequestStructure(details: "reward_shap: every custom span must be non-empty")
            }
            try validateFeatureCount(spans.count)
        }
    }
}

public struct RewardConceptContribution: Sendable, Codable, Equatable {
    public var featureIndex: Int
    public var activation: Double
    public var weight: Double
    public var contribution: Double
    public var label: String?

    public init(featureIndex: Int, activation: Double, weight: Double, contribution: Double, label: String? = nil) {
        self.featureIndex = featureIndex
        self.activation = activation
        self.weight = weight
        self.contribution = contribution
        self.label = label
    }
}

public struct RewardSHAPSegment: Sendable, Codable, Equatable {
    public var index: Int
    public var section: RewardSHAPSection
    public var label: String
    public var role: String?
    public var text: String
    public var tokenStart: Int
    public var tokenEnd: Int
    public var shapleyValue: Double
    public var rank: Int

    public init(index: Int, segment: DialogueSegment, tokenRange: Range<Int>, shapleyValue: Double, rank: Int) {
        self.index = index
        self.section = segment.section
        self.label = segment.label
        self.role = segment.role
        self.text = segment.text
        self.tokenStart = tokenRange.lowerBound
        self.tokenEnd = tokenRange.upperBound
        self.shapleyValue = shapleyValue
        self.rank = rank
    }
}

public struct RewardSHAPInteraction: Sendable, Codable, Equatable {
    public var firstIndex: Int
    public var secondIndex: Int
    public var firstLabel: String
    public var secondLabel: String
    public var interactionValue: Double

    public init(firstIndex: Int, secondIndex: Int, firstLabel: String, secondLabel: String, interactionValue: Double) {
        self.firstIndex = firstIndex
        self.secondIndex = secondIndex
        self.firstLabel = firstLabel
        self.secondLabel = secondLabel
        self.interactionValue = interactionValue
    }
}

public struct RewardSHAPReport: Sendable, Codable, Equatable {
    public var source: RewardSHAPSource
    public var granularity: RewardSHAPGranularity
    public var estimator: RewardSHAPEstimator
    public var baseline: RewardSHAPBaseline
    public var baselineReward: Double
    public var fullReward: Double
    public var totalAttribution: Double
    public var efficiencyError: Double
    public var rSquared: Double
    public var evaluatedCoalitions: Int
    public var tokenSequenceLength: Int
    public var segments: [RewardSHAPSegment]
    public var interactions: [RewardSHAPInteraction]
    public var topConcepts: [RewardConceptContribution]?

    public init(
        request: RewardSHAPRequest,
        solution: ShapleySolution,
        tokenSequenceLength: Int,
        segments: [RewardSHAPSegment],
        interactions: [RewardSHAPInteraction] = [],
        topConcepts: [RewardConceptContribution]? = nil
    ) {
        self.source = request.source
        self.granularity = request.granularity
        self.estimator = request.estimator
        self.baseline = request.baseline
        self.baselineReward = solution.baselineValue
        self.fullReward = solution.fullValue
        self.totalAttribution = solution.fullValue - solution.baselineValue
        self.efficiencyError = solution.efficiencyError
        self.rSquared = solution.rSquared
        self.evaluatedCoalitions = solution.coalitionCount
        self.tokenSequenceLength = tokenSequenceLength
        self.segments = segments
        self.interactions = interactions
        self.topConcepts = topConcepts
    }
}

public struct DialogueSegment: Sendable, Equatable {
    public let section: RewardSHAPSection
    public let label: String
    public let role: String?
    public let text: String

    public init(section: RewardSHAPSection, label: String, role: String?, text: String) {
        self.section = section
        self.label = label
        self.role = role
        self.text = text
    }
}

public struct DialoguePiece: Sendable, Equatable {
    public let section: RewardSHAPSection
    public let text: String
    public let segmentIndex: Int?

    public init(section: RewardSHAPSection, text: String, segmentIndex: Int?) {
        self.section = section
        self.text = text
        self.segmentIndex = segmentIndex
    }
}

public struct DialogueSegmentation: Sendable, Equatable {
    public let segments: [DialogueSegment]
    public let pieces: [DialoguePiece]

    public init(segments: [DialogueSegment], pieces: [DialoguePiece]) {
        self.segments = segments
        self.pieces = pieces
    }
}

public enum DialogueSegmenter {
    private static let rolePrefixes: [(prefix: String, role: String)] = [
        ("system:", "system"), ("developer:", "developer"), ("user:", "user"),
        ("human:", "user"), ("assistant:", "assistant"), ("ai:", "assistant"), ("tool:", "tool"),
    ]

    public static func segment(
        prompt: String, response: String, granularity: RewardSHAPGranularity, customSpans: [String]? = nil
    ) throws(BasaltError) -> [DialogueSegment] {
        try segmentWithContext(prompt: prompt, response: response, granularity: granularity, customSpans: customSpans).segments
    }

    public static func segmentWithContext(
        prompt: String, response: String, granularity: RewardSHAPGranularity, customSpans: [String]? = nil
    ) throws(BasaltError) -> DialogueSegmentation {
        switch granularity {
        case .turn:
            return partition(segmentTurns(prompt: prompt, response: response))
        case .sentence:
            return partition(segmentByDelimiters(prompt: prompt, response: response, kind: "s", terminators: [".", "!", "?", "。", "！", "？", "\n"]))
        case .span:
            if let customSpans { return try segmentCustomSpans(prompt: prompt, response: response, spans: customSpans) }
            return partition(segmentByDelimiters(prompt: prompt, response: response, kind: "span", terminators: [".", "!", "?", "。", "！", "？", ",", ";", "，", "；", "\n"]))
        }
    }

    static func matchRolePrefix(in slice: Substring) -> (role: String, contentStart: String.Index)? {
        var cursor = slice.startIndex
        while cursor < slice.endIndex, slice[cursor].isWhitespace { cursor = slice.index(after: cursor) }
        guard cursor < slice.endIndex else { return nil }
        let tail = slice[cursor ..< slice.endIndex]
        for entry in rolePrefixes {
            if let range = tail.range(of: entry.prefix, options: [.anchored, .caseInsensitive]) {
                return (entry.role, range.upperBound)
            }
        }
        return nil
    }

    private static func partition(_ segments: [DialogueSegment]) -> DialogueSegmentation {
        DialogueSegmentation(
            segments: segments,
            pieces: segments.enumerated().map { DialoguePiece(section: $1.section, text: $1.text, segmentIndex: $0) }
        )
    }
}

extension DialogueSegmenter {
    private static func segmentTurns(prompt: String, response: String) -> [DialogueSegment] {
        let all = parseTurns(in: prompt, section: .prompt, defaultRole: "user")
            + parseTurns(in: response, section: .response, defaultRole: "assistant")
        return all.enumerated().map { idx, seg in
            DialogueSegment(section: seg.section, label: "\(seg.role ?? seg.section.rawValue)#\(idx)", role: seg.role, text: seg.text)
        }
    }

    private static func parseTurns(in text: String, section: RewardSHAPSection, defaultRole: String) -> [DialogueSegment] {
        var turns: [DialogueSegment] = []
        var activeRole: String?
        var activeStart: String.Index?
        var activeEnd = text.startIndex
        for lineRange in splitLineRanges(text) {
            if let matched = matchRolePrefix(in: text[lineRange]) {
                appendTurn(text, start: activeStart, end: activeEnd, section: section, role: activeRole ?? defaultRole, into: &turns)
                activeRole = matched.role
                activeStart = lineRange.lowerBound
                activeEnd = lineRange.upperBound
            } else {
                if activeStart == nil { activeStart = lineRange.lowerBound }
                activeEnd = lineRange.upperBound
            }
        }
        appendTurn(text, start: activeStart, end: activeEnd, section: section, role: activeRole ?? defaultRole, into: &turns)
        if turns.count == 1 && activeRole == nil {
            let paragraphs = splitByBlankLines(text)
            if paragraphs.count > 1 {
                return paragraphs.map { DialogueSegment(section: section, label: "", role: defaultRole, text: $0) }
            }
        }
        return turns
    }

    private static func appendTurn(
        _ text: String, start: String.Index?, end: String.Index,
        section: RewardSHAPSection, role: String, into turns: inout [DialogueSegment]
    ) {
        guard let start, start < end else { return }
        let body = String(text[start ..< end])
        if !body.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            turns.append(DialogueSegment(section: section, label: "", role: role, text: body))
        }
    }

    private static func splitLineRanges(_ text: String) -> [Range<String.Index>] {
        var ranges: [Range<String.Index>] = []
        var start = text.startIndex
        var cursor = start
        while cursor < text.endIndex {
            let next = text.index(after: cursor)
            if text[cursor].isNewline {
                ranges.append(start ..< next)
                start = next
            }
            cursor = next
        }
        if start < text.endIndex { ranges.append(start ..< text.endIndex) }
        return ranges
    }

    private static func splitByBlankLines(_ text: String) -> [String] {
        var parts: [String] = []
        var start = text.startIndex
        var cursor = start
        while cursor < text.endIndex {
            if let sep = text.range(of: "\n\n", options: .anchored, range: cursor ..< text.endIndex) {
                let piece = String(text[start ..< sep.upperBound])
                if !piece.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { parts.append(piece) }
                start = sep.upperBound
                cursor = start
            } else {
                cursor = text.index(after: cursor)
            }
        }
        if start < text.endIndex {
            let tail = String(text[start ..< text.endIndex])
            if !tail.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { parts.append(tail) }
        }
        return parts
    }
}

extension DialogueSegmenter {
    private static func segmentByDelimiters(
        prompt: String, response: String, kind: String, terminators: Set<Character>
    ) -> [DialogueSegment] {
        let pParts = splitDelimiters(prompt, terminators: terminators)
        let rParts = splitDelimiters(response, terminators: terminators)
        return pParts.enumerated().map { DialogueSegment(section: .prompt, label: "prompt.\(kind)\($0)", role: "user", text: $1) }
            + rParts.enumerated().map { DialogueSegment(section: .response, label: "response.\(kind)\($0)", role: "assistant", text: $1) }
    }

    private static func segmentCustomSpans(prompt: String, response: String, spans: [String]) throws(BasaltError) -> DialogueSegmentation {
        var pCur = prompt.startIndex
        var rCur = response.startIndex
        var pPieces: [DialoguePiece] = []
        var rPieces: [DialoguePiece] = []
        var segments: [DialogueSegment] = []
        var enteredResponse = false
        for (idx, span) in spans.enumerated() {
            if !enteredResponse, let range = prompt.range(of: span, range: pCur ..< prompt.endIndex) {
                if pCur < range.lowerBound { pPieces.append(DialoguePiece(section: .prompt, text: String(prompt[pCur ..< range.lowerBound]), segmentIndex: nil)) }
                let text = String(prompt[range])
                pPieces.append(DialoguePiece(section: .prompt, text: text, segmentIndex: idx))
                segments.append(DialogueSegment(section: .prompt, label: "span#\(idx)", role: "user", text: text))
                pCur = range.upperBound
            } else if let range = response.range(of: span, range: rCur ..< response.endIndex) {
                enteredResponse = true
                if rCur < range.lowerBound { rPieces.append(DialoguePiece(section: .response, text: String(response[rCur ..< range.lowerBound]), segmentIndex: nil)) }
                let text = String(response[range])
                rPieces.append(DialoguePiece(section: .response, text: text, segmentIndex: idx))
                segments.append(DialogueSegment(section: .response, label: "span#\(idx)", role: "assistant", text: text))
                rCur = range.upperBound
            } else {
                throw .invalidRequestStructure(details: "reward_shap: custom span #\(idx) was not found in prompt or response in order")
            }
        }
        if pCur < prompt.endIndex { pPieces.append(DialoguePiece(section: .prompt, text: String(prompt[pCur ..< prompt.endIndex]), segmentIndex: nil)) }
        if rCur < response.endIndex { rPieces.append(DialoguePiece(section: .response, text: String(response[rCur ..< response.endIndex]), segmentIndex: nil)) }
        return DialogueSegmentation(segments: segments, pieces: pPieces + rPieces)
    }

    private static func splitDelimiters(_ text: String, terminators: Set<Character>) -> [String] {
        var segments: [String] = []
        var start = text.startIndex
        var cursor = start
        while cursor < text.endIndex {
            let ch = text[cursor]
            var next = text.index(after: cursor)
            if terminators.contains(ch) {
                while next < text.endIndex, text[next].isWhitespace && !text[next].isNewline { next = text.index(after: next) }
                let slice = String(text[start ..< next])
                if !slice.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { segments.append(slice) }
                start = next
            }
            cursor = next
        }
        if start < text.endIndex {
            let tail = String(text[start ..< text.endIndex])
            if !tail.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { segments.append(tail) }
        }
        return segments
    }
}
