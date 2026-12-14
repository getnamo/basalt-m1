import Foundation

public struct RaonProfile: ModelProfile {
    public static let namedEfforts: Set<String> = ["none", "low", "medium", "high", "xhigh", "max"]

    public let name = "raon1"

    public init() {}

    public func templateContext(for reasoning: ReasoningPolicy) -> [String: any Sendable] {
        switch reasoning {
        case .modelDefault:
            return [:]
        case .disabled:
            return ["enable_thinking": false]
        case .effort(let level):
            let normalized = level.lowercased()
            if normalized == "none" {
                return ["enable_thinking": false]
            }
            guard Self.namedEfforts.contains(normalized) else { return [:] }
            return ["enable_thinking": true]
        }
    }

    public var thinkingMarkers: ThinkingMarkers {
        ThinkingMarkers(open: ["<think>"], close: ["</think>"])
    }

    public var defaultMaxTokens: Int { 16_384 }

    public var defaultMinP: Float? { nil }
}
