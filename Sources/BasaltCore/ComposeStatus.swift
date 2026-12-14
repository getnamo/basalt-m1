import Foundation

public enum ComposeModelState: String, Codable, Sendable, CaseIterable {
    case loading, ready, unloading, unloaded, decision, cloud, failed, refused
    case idleUnloaded = "idle-unloaded", noKey = "no-key", overBudget = "over-budget", rateLimited = "rate-limited"

    public init(_ phase: OnDemandCore.Phase) {
        switch phase {
        case .unloaded: self = .idleUnloaded
        case .loading: self = .loading
        case .loaded: self = .ready
        case .unloading: self = .unloading
        }
    }

    public var serves: Bool {
        [.ready, .decision, .cloud, .idleUnloaded, .overBudget, .rateLimited].contains(self)
    }
}

public struct ComposeModelStatus: Codable, Sendable, Equatable {
    public var name: String
    public var source: String
    public var keep: String
    public var state: ComposeModelState
    public var lastUsed: Date?
    public var idleUnload: Int?
    public var spentToday: Double?
    public var limit: Double?
    public var refusal: String?

    public init(name: String, source: String, keep: String, state: ComposeModelState) {
        (self.name, self.source, self.keep, self.state) = (name, source, keep, state)
    }

    enum CodingKeys: String, CodingKey {
        case name, source, keep, state, limit, refusal
        case lastUsed = "last_used", idleUnload = "idle_unload", spentToday = "spent_today"
    }
}

public struct ComposeStatus: Codable, Sendable, Equatable {
    public var name: String
    public var pipelines: [String]
    public var models: [ComposeModelStatus]
    public var spentToday: Double

    public init(name: String, pipelines: [String], models: [ComposeModelStatus], spentToday: Double) {
        (self.name, self.pipelines, self.models, self.spentToday) = (name, pipelines, models, spentToday)
    }

    public var waiting: [String] {
        models.filter { !$0.state.serves }.map { "\($0.name) (\($0.state.rawValue))" }
    }

    enum CodingKeys: String, CodingKey {
        case name, pipelines, models
        case spentToday = "spent_today"
    }
}
