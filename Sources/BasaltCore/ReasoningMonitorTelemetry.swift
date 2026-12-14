import Foundation

public struct ReasoningMonitorTelemetry: Sendable, Codable, Equatable {
    public private(set) var evaluatedCount = 0
    public private(set) var allowCount = 0
    public private(set) var flagCount = 0
    public private(set) var blockCount = 0
    public private(set) var matchedRuleCounts: [String: Int] = [:]

    public init() {}

    public var isEmpty: Bool { evaluatedCount == 0 }

    public mutating func record(_ verdict: ReasoningMonitorVerdict) {
        evaluatedCount += 1
        switch verdict.action {
        case .allow: allowCount += 1
        case .flag: flagCount += 1
        case .block: blockCount += 1
        }
        for rule in verdict.matchedRules {
            matchedRuleCounts[rule, default: 0] += 1
        }
    }

    enum CodingKeys: String, CodingKey {
        case evaluatedCount = "evaluated_count"
        case allowCount = "allow_count"
        case flagCount = "flag_count"
        case blockCount = "block_count"
        case matchedRuleCounts = "matched_rule_counts"
    }
}
