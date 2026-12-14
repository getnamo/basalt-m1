import Foundation

public enum EditOp: Sendable, Codable, Equatable {
    case rank1Damp(module: String, vectorKey: String, alpha: Float)
    case rank1(module: String, outputKey: String, inputKey: String, scale: Float)
    case shift(tensor: String, start: Int, count: Int, valueKey: String)
    case shiftMatched(pattern: String, start: Int, count: Int, valueKey: String)
    case clip(tensor: String, factor: Float)
    case rows(tensor: String, rowIndices: [Int], valuesKey: String)

    private enum CodingKeys: String, CodingKey {
        case op
        case module
        case vectorKey = "vector_key"
        case alpha
        case outputKey = "output_key"
        case inputKey = "input_key"
        case scale
        case tensor
        case pattern
        case start
        case count
        case valueKey = "value_key"
        case factor
        case rowIndices = "row_indices"
        case valuesKey = "values_key"
    }

    private enum Kind: String, Codable {
        case rank1Damp = "rank1_damp"
        case rank1
        case shift
        case shiftMatched = "shift_matched"
        case clip
        case rows
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let kind = try container.decode(Kind.self, forKey: .op)
        switch kind {
        case .rank1Damp:
            self = .rank1Damp(
                module: try container.decode(String.self, forKey: .module),
                vectorKey: try container.decode(String.self, forKey: .vectorKey),
                alpha: try container.decode(Float.self, forKey: .alpha)
            )
        case .rank1:
            self = .rank1(
                module: try container.decode(String.self, forKey: .module),
                outputKey: try container.decode(String.self, forKey: .outputKey),
                inputKey: try container.decode(String.self, forKey: .inputKey),
                scale: try container.decode(Float.self, forKey: .scale)
            )
        case .shift:
            self = .shift(
                tensor: try container.decode(String.self, forKey: .tensor),
                start: try container.decode(Int.self, forKey: .start),
                count: try container.decode(Int.self, forKey: .count),
                valueKey: try container.decode(String.self, forKey: .valueKey)
            )
        case .shiftMatched:
            self = .shiftMatched(
                pattern: try container.decode(String.self, forKey: .pattern),
                start: try container.decode(Int.self, forKey: .start),
                count: try container.decode(Int.self, forKey: .count),
                valueKey: try container.decode(String.self, forKey: .valueKey)
            )
        case .clip:
            self = .clip(
                tensor: try container.decode(String.self, forKey: .tensor),
                factor: try container.decode(Float.self, forKey: .factor)
            )
        case .rows:
            self = .rows(
                tensor: try container.decode(String.self, forKey: .tensor),
                rowIndices: try container.decode([Int].self, forKey: .rowIndices),
                valuesKey: try container.decode(String.self, forKey: .valuesKey)
            )
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        switch self {
        case .rank1Damp(let module, let vectorKey, let alpha):
            try container.encode(Kind.rank1Damp, forKey: .op)
            try container.encode(module, forKey: .module)
            try container.encode(vectorKey, forKey: .vectorKey)
            try container.encode(alpha, forKey: .alpha)
        case .rank1(let module, let outputKey, let inputKey, let scale):
            try container.encode(Kind.rank1, forKey: .op)
            try container.encode(module, forKey: .module)
            try container.encode(outputKey, forKey: .outputKey)
            try container.encode(inputKey, forKey: .inputKey)
            try container.encode(scale, forKey: .scale)
        case .shift(let tensor, let start, let count, let valueKey):
            try container.encode(Kind.shift, forKey: .op)
            try container.encode(tensor, forKey: .tensor)
            try container.encode(start, forKey: .start)
            try container.encode(count, forKey: .count)
            try container.encode(valueKey, forKey: .valueKey)
        case .shiftMatched(let pattern, let start, let count, let valueKey):
            try container.encode(Kind.shiftMatched, forKey: .op)
            try container.encode(pattern, forKey: .pattern)
            try container.encode(start, forKey: .start)
            try container.encode(count, forKey: .count)
            try container.encode(valueKey, forKey: .valueKey)
        case .clip(let tensor, let factor):
            try container.encode(Kind.clip, forKey: .op)
            try container.encode(tensor, forKey: .tensor)
            try container.encode(factor, forKey: .factor)
        case .rows(let tensor, let rowIndices, let valuesKey):
            try container.encode(Kind.rows, forKey: .op)
            try container.encode(tensor, forKey: .tensor)
            try container.encode(rowIndices, forKey: .rowIndices)
            try container.encode(valuesKey, forKey: .valuesKey)
        }
    }

    public var targetName: String {
        switch self {
        case .rank1Damp(let module, _, _), .rank1(let module, _, _, _):
            module
        case .shift(let tensor, _, _, _), .clip(let tensor, _), .rows(let tensor, _, _):
            tensor
        case .shiftMatched(let pattern, _, _, _):
            pattern
        }
    }

    public var tensorKeys: [String] {
        switch self {
        case .rank1Damp(_, let vectorKey, _):
            [vectorKey]
        case .rank1(_, let outputKey, let inputKey, _):
            [outputKey, inputKey]
        case .shift(_, _, _, let valueKey), .shiftMatched(_, _, _, let valueKey):
            [valueKey]
        case .clip:
            []
        case .rows(_, _, let valuesKey):
            [valuesKey]
        }
    }
}

public enum EditApprovalStatus: String, Sendable, Codable, Equatable {
    case pending
    case approved
    case rejected
    case withdrawn
}

public struct PairedTestSummary: Sendable, Codable, Equatable {
    public var problemCount: Int
    public var baseAccuracy: Double
    public var editedAccuracy: Double
    public var delta: Double
    public var standardError: Double
    public var wrongToRight: Int
    public var rightToWrong: Int
    public var baseCutRate: Double?
    public var editedCutRate: Double?
    public var cutStandardError: Double?
    public var baseLoopRate: Double?
    public var editedLoopRate: Double?
    public var meanBaseTokens: Double?
    public var meanEditedTokens: Double?
    public var artifactPath: String?

    enum CodingKeys: String, CodingKey {
        case problemCount = "problem_count"
        case baseAccuracy = "base_accuracy"
        case editedAccuracy = "edited_accuracy"
        case delta
        case standardError = "standard_error"
        case wrongToRight = "wrong_to_right"
        case rightToWrong = "right_to_wrong"
        case baseCutRate = "base_cut_rate"
        case editedCutRate = "edited_cut_rate"
        case cutStandardError = "cut_standard_error"
        case baseLoopRate = "base_loop_rate"
        case editedLoopRate = "edited_loop_rate"
        case meanBaseTokens = "mean_base_tokens"
        case meanEditedTokens = "mean_edited_tokens"
        case artifactPath = "artifact_path"
    }

    public init(
        problemCount: Int,
        baseAccuracy: Double,
        editedAccuracy: Double,
        standardError: Double,
        wrongToRight: Int,
        rightToWrong: Int
    ) {
        self.problemCount = problemCount
        self.baseAccuracy = baseAccuracy
        self.editedAccuracy = editedAccuracy
        self.delta = editedAccuracy - baseAccuracy
        self.standardError = standardError
        self.wrongToRight = wrongToRight
        self.rightToWrong = rightToWrong
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.problemCount = try container.decode(Int.self, forKey: .problemCount)
        self.baseAccuracy = try container.decode(Double.self, forKey: .baseAccuracy)
        self.editedAccuracy = try container.decode(Double.self, forKey: .editedAccuracy)
        self.delta = try container.decodeIfPresent(Double.self, forKey: .delta) ?? (self.editedAccuracy - self.baseAccuracy)
        self.standardError = try container.decode(Double.self, forKey: .standardError)
        self.wrongToRight = try container.decode(Int.self, forKey: .wrongToRight)
        self.rightToWrong = try container.decode(Int.self, forKey: .rightToWrong)
        self.baseCutRate = try container.decodeIfPresent(Double.self, forKey: .baseCutRate)
        self.editedCutRate = try container.decodeIfPresent(Double.self, forKey: .editedCutRate)
        self.cutStandardError = try container.decodeIfPresent(Double.self, forKey: .cutStandardError)
        self.baseLoopRate = try container.decodeIfPresent(Double.self, forKey: .baseLoopRate)
        self.editedLoopRate = try container.decodeIfPresent(Double.self, forKey: .editedLoopRate)
        self.meanBaseTokens = try container.decodeIfPresent(Double.self, forKey: .meanBaseTokens)
        self.meanEditedTokens = try container.decodeIfPresent(Double.self, forKey: .meanEditedTokens)
        self.artifactPath = try container.decodeIfPresent(String.self, forKey: .artifactPath)
    }
}

public struct EditProgram: Sendable, Codable, Equatable {
    public static let currentFormatVersion = 1
    public static let defaultMaxOps = 64

    public var formatVersion: Int
    public var sessionId: String
    public var baseModelFingerprint: String
    public var approval: EditApprovalStatus
    public var pairedTest: PairedTestSummary?
    public var targetScope: EditTargetScope?
    public var maxAlpha: Float?
    public var ops: [EditOp]

    enum CodingKeys: String, CodingKey {
        case formatVersion = "format_version"
        case sessionId = "session_id"
        case baseModelFingerprint = "base_model_fingerprint"
        case approval
        case pairedTest = "paired_test"
        case targetScope = "target_scope"
        case maxAlpha = "max_alpha"
        case ops
    }

    public init(
        formatVersion: Int = Self.currentFormatVersion,
        sessionId: String = "",
        baseModelFingerprint: String = "",
        approval: EditApprovalStatus = .pending,
        pairedTest: PairedTestSummary? = nil,
        ops: [EditOp]
    ) {
        self.formatVersion = formatVersion
        self.sessionId = sessionId
        self.baseModelFingerprint = baseModelFingerprint
        self.approval = approval
        self.pairedTest = pairedTest
        self.targetScope = nil
        self.maxAlpha = nil
        self.ops = ops
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.formatVersion = try container.decodeIfPresent(Int.self, forKey: .formatVersion) ?? Self.currentFormatVersion
        self.sessionId = try container.decodeIfPresent(String.self, forKey: .sessionId) ?? ""
        self.baseModelFingerprint = try container.decodeIfPresent(String.self, forKey: .baseModelFingerprint) ?? ""
        self.approval = try container.decodeIfPresent(EditApprovalStatus.self, forKey: .approval) ?? .pending
        self.pairedTest = try container.decodeIfPresent(PairedTestSummary.self, forKey: .pairedTest)
        self.targetScope = try container.decodeIfPresent(EditTargetScope.self, forKey: .targetScope)
        self.maxAlpha = try container.decodeIfPresent(Float.self, forKey: .maxAlpha)
        self.ops = try container.decode([EditOp].self, forKey: .ops)
    }

    public func withPolicy(targetScope: EditTargetScope? = nil, maxAlpha: Float? = nil) -> EditProgram {
        var copy = self
        if let targetScope { copy.targetScope = targetScope }
        if let maxAlpha { copy.maxAlpha = maxAlpha }
        return copy
    }

    public var referencedTensorKeys: [String] {
        var seen = Set<String>()
        var ordered: [String] = []
        for op in ops {
            for key in op.tensorKeys where seen.insert(key).inserted {
                ordered.append(key)
            }
        }
        return ordered
    }
}

public struct EditOpMetrics: Sendable, Codable, Equatable {
    public var opIndex: Int
    public var target: String
    public var rmse: Float
    public var maxAbsError: Float
    public var relativeError: Float

    public init(
        opIndex: Int,
        target: String,
        rmse: Float = 0,
        maxAbsError: Float = 0,
        relativeError: Float = 0
    ) {
        self.opIndex = opIndex
        self.target = target
        self.rmse = rmse
        self.maxAbsError = maxAbsError
        self.relativeError = relativeError
    }
}

public struct QuantizationRoundTripMetrics: Sendable, Codable, Equatable {
    public let tensor: String
    public let format: String
    public let rmse: Float
    public let maxAbsError: Float
    public let relativeError: Float

    public init(
        tensor: String,
        format: String,
        rmse: Float,
        maxAbsError: Float,
        relativeError: Float
    ) {
        self.tensor = tensor
        self.format = format
        self.rmse = rmse
        self.maxAbsError = maxAbsError
        self.relativeError = relativeError
    }
}

extension EditEditorTurn {
    private static let localReasoningBlocks: [(String, String)] = [
        ("<think>", "</think>"),
        ("<thought>", "</thought>"),
        ("<|thought|>", "<|thought|>"),
        ("<|channel>thought", "<channel|>"),
        ("<|channel|>thought", "<|channel|>"),
        ("<start_of_thought>", "<end_of_thought>"),
    ]

    private static let localReasoningClosers: [String] = [
        "</think>", "</thought>", "<channel|>", "<|channel|>", "<end_of_thought>", "<|end_of_thought|>",
    ]

    private static let residualSpecialTokens: [String] = [
        "<|im_end|>", "<|im_start|>", "<|endoftext|>", "<turn|>", "<|turn|>",
        "<end_of_turn>", "<start_of_turn>", "<eos>", "</s>", "<|eot_id|>",
        "<|end|>", "<|channel>", "<channel|>", "<|channel|>",
    ]

    public static func sanitizeLocalEditorOutput(_ text: String) -> String {
        var result = stripLocalReasoningBlocks(text)
        result = stripThroughLastCloser(result)
        for token in residualSpecialTokens {
            result = result.replacingOccurrences(of: token, with: "")
        }
        return result.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    static func normalizeShorthandAction(
        _ actionDict: [String: Any],
        fallbackRationale: String? = nil
    ) -> [String: Any] {
        var normalized = actionDict
        for (key, value) in normalized where value is NSNull {
            normalized[key] = [String: Any]()
        }
        if let applyDict = normalized["applyEdit"] as? [String: Any], applyDict["_0"] == nil {
            normalized["applyEdit"] = ["_0": applyDict]
        }
        for key in ["submit", "withdraw"] {
            if let reason = normalized[key] as? String {
                normalized[key] = ["rationale": reason]
            } else if var dict = normalized[key] as? [String: Any], dict["rationale"] == nil {
                dict["rationale"] = fallbackRationale ?? key
                normalized[key] = dict
            }
        }
        return normalized
    }

    public static func parseLocalEditorTurn(from content: String) throws(SelfRewriteSessionError) -> EditEditorTurn {
        let sanitized = sanitizeLocalEditorOutput(content)
        guard !sanitized.isEmpty else {
            throw .invalidEditorTurn("empty editor output after stripping reasoning blocks (possible token-limit truncation)")
        }
        if let direct = try? EditEditorTurn.parseJSON(from: sanitized) {
            return direct
        }
        for candidate in extractCandidateObjectsScanningOpenBraces(from: sanitized).reversed() {
            if let recovered = try? EditEditorTurn.parseJSON(from: candidate) {
                return recovered
            }
        }
        let preview = String(sanitized.prefix(120)).replacingOccurrences(of: "\n", with: " ")
        throw .invalidEditorTurn("no valid EditEditorTurn JSON found after stripping reasoning (prefix: \(preview))")
    }

    private static func stripLocalReasoningBlocks(_ text: String) -> String {
        var result = text
        for (open, close) in localReasoningBlocks {
            while let start = result.range(of: open) {
                if let end = result.range(of: close, range: start.upperBound ..< result.endIndex) {
                    result.removeSubrange(start.lowerBound ..< end.upperBound)
                } else {
                    result.removeSubrange(start.lowerBound ..< result.endIndex)
                }
            }
        }
        return result
    }

    private static func stripThroughLastCloser(_ text: String) -> String {
        var latestCloseEnd: String.Index?
        for closer in localReasoningClosers {
            if let range = text.range(of: closer, options: .backwards) {
                if let current = latestCloseEnd {
                    if range.upperBound > current { latestCloseEnd = range.upperBound }
                } else {
                    latestCloseEnd = range.upperBound
                }
            }
        }
        guard let cutEnd = latestCloseEnd else { return text }
        return String(text[cutEnd...])
    }

    private static func extractCandidateObjectsScanningOpenBraces(from text: String) -> [String] {
        var candidates: [String] = []
        var idx = text.startIndex
        while idx < text.endIndex {
            if text[idx] == "{", let balanced = balancedJSONObject(in: text, startingAt: idx) {
                candidates.append(balanced)
            }
            idx = text.index(after: idx)
        }
        return candidates
    }

    private static func balancedJSONObject(in text: String, startingAt start: String.Index) -> String? {
        var depth = 0
        var inString = false
        var escaped = false
        var idx = start
        while idx < text.endIndex {
            let ch = text[idx]
            if escaped {
                escaped = false
            } else if inString {
                if ch == "\\" { escaped = true } else if ch == "\"" { inString = false }
            } else if ch == "\"" {
                inString = true
            } else if ch == "{" {
                depth += 1
            } else if ch == "}" {
                depth -= 1
                if depth == 0 {
                    return String(text[start ... idx])
                }
            }
            idx = text.index(after: idx)
        }
        return nil
    }
}
