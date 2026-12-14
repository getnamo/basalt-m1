import BasaltCore
import Foundation

public enum EditMode: String, Codable, Sendable {
    case override
    case suppress
}

public enum TargetBoundaryPolicy: String, Codable, Sendable {
    case autoSpace
    case exact
    case leadingSpace
}

public enum OverlayPrecedence: Int, Codable, Sendable, Comparable {
    case base = 0
    case tenant = 1
    case session = 2

    public static func < (lhs: OverlayPrecedence, rhs: OverlayPrecedence) -> Bool {
        lhs.rawValue < rhs.rawValue
    }
}

public struct FactRuleMetadata: Codable, Sendable, Equatable {
    public let id: UUID
    public let replacesRuleID: UUID?
    public let tombstone: Bool

    public init(id: UUID = UUID(), replacesRuleID: UUID? = nil, tombstone: Bool = false) {
        self.id = id
        self.replacesRuleID = replacesRuleID
        self.tombstone = tombstone
    }
}

public struct FactRuleTarget: Codable, Sendable, Equatable {
    public let text: String
    public let boundaryPolicy: TargetBoundaryPolicy
    public let mode: EditMode
    public let cooldownTokens: Int

    public init(
        text: String,
        boundaryPolicy: TargetBoundaryPolicy = .autoSpace,
        mode: EditMode = .override,
        cooldownTokens: Int = 64
    ) {
        self.text = text
        self.boundaryPolicy = boundaryPolicy
        self.mode = mode
        self.cooldownTokens = cooldownTokens
    }
}

public struct FactEditRule: Codable, Sendable, Equatable {
    public let id: UUID
    public let replacesRuleID: UUID?
    public let tombstone: Bool
    public let subjectAliases: [String]
    public let calibrationPrompts: [String]
    public let hardNegativePrompts: [String]
    public let targetText: String
    public let boundaryPolicy: TargetBoundaryPolicy
    public let mode: EditMode
    public let cooldownTokens: Int

    public init(
        metadata: FactRuleMetadata = FactRuleMetadata(),
        subjectAliases: [String],
        calibrationPrompts: [String],
        hardNegativePrompts: [String],
        target: FactRuleTarget
    ) {
        self.id = metadata.id
        self.replacesRuleID = metadata.replacesRuleID
        self.tombstone = metadata.tombstone
        self.subjectAliases = subjectAliases
        self.calibrationPrompts = calibrationPrompts
        self.hardNegativePrompts = hardNegativePrompts
        self.targetText = target.text
        self.boundaryPolicy = target.boundaryPolicy
        self.mode = target.mode
        self.cooldownTokens = target.cooldownTokens
    }
}

public struct CompiledFactRule: Sendable, Equatable {
    public let rule: FactEditRule
    public let targetTokens: [Int32]
    public let threshold: Float
    public let anchorThresholds: [Float]
    public let precedence: OverlayPrecedence

    public init(
        rule: FactEditRule,
        targetTokens: [Int32],
        threshold: Float,
        anchorThresholds: [Float]? = nil,
        precedence: OverlayPrecedence = .base
    ) {
        self.rule = rule
        self.targetTokens = targetTokens
        self.threshold = threshold
        self.anchorThresholds = anchorThresholds ?? [threshold]
        self.precedence = precedence
    }
}

public struct SoftInterventionConfig: Sendable, Equatable {
    public var targetProbability: Double
    public var minMarginDelta: Double
    public var softModeAtCursorZero: Bool

    public init(
        targetProbability: Double = 0.95,
        minMarginDelta: Double = 2.0,
        softModeAtCursorZero: Bool = false
    ) {
        self.targetProbability = targetProbability
        self.minMarginDelta = minMarginDelta
        self.softModeAtCursorZero = softModeAtCursorZero
    }
}

public struct DKEInterventionConfig: Sendable {
    public var answerOnly: Bool
    public var thinkingMarkers: ThinkingMarkers
    public var openerTokenIDs: Set<Int32>
    public var closerTokenIDs: Set<Int32>
    public var softOverride: SoftInterventionConfig
    public var softSuppress: SoftInterventionConfig

    public init(
        answerOnly: Bool = true,
        thinkingMarkers: ThinkingMarkers = .dkeDefault,
        openerTokenIDs: Set<Int32> = [],
        closerTokenIDs: Set<Int32> = [],
        softOverride: SoftInterventionConfig = SoftInterventionConfig(targetProbability: 0.95),
        softSuppress: SoftInterventionConfig = SoftInterventionConfig(targetProbability: 0.01)
    ) {
        self.answerOnly = answerOnly
        self.thinkingMarkers = thinkingMarkers
        self.openerTokenIDs = openerTokenIDs
        self.closerTokenIDs = closerTokenIDs
        self.softOverride = softOverride
        self.softSuppress = softSuppress
    }
}

extension ThinkingMarkers {
    public static let dkeDefault = ThinkingMarkers(
        open: ["<think>", "<|channel>thought", "<|channel|>thought", "[THINK]", "[COT_START]"],
        close: ["</think>", "<channel|>", "<|channel|>", "<|turn|>", "[/THINK]", "[COT_END]"]
    )
}

public struct RuleResidualScore: Sendable, Equatable {
    public let ruleIndex: Int
    public let score: Float

    public init(ruleIndex: Int, score: Float) {
        self.ruleIndex = ruleIndex
        self.score = score
    }
}
