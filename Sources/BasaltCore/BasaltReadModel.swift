import Foundation

public struct ModelFacts: Codable, Sendable, Equatable {
    public var id: String
    public var loaded: Bool
    public var ramMB: Int
    public var chip: String
    public var totalRAMGB: Int

    public init(id: String = "", loaded: Bool = false, ramMB: Int = 0, chip: String = "Apple Silicon", totalRAMGB: Int = 0) {
        (self.id, self.loaded, self.ramMB, self.chip, self.totalRAMGB) = (id, loaded, ramMB, chip, totalRAMGB)
    }

    enum CodingKeys: String, CodingKey {
        case id, loaded, chip
        case ramMB = "ram_mb"
        case totalRAMGB = "total_ram_gb"
    }
}

public struct ComposeGraphStepSummary: Codable, Sendable, Equatable {
    public var id: String
    public var type: String
    public var model: String?
    public var tool: String?
    public var out: String

    public init(id: String, type: String, model: String? = nil, tool: String? = nil, out: String) {
        (self.id, self.type, self.model, self.tool, self.out) = (id, type, model, tool, out)
    }

    public init(_ step: GraphStepSpec) {
        self.id = step.id
        self.type = step.type.rawValue
        self.model = Self.resolvedModel(for: step)
        self.tool = step.tool
        self.out = (step.out ?? GraphOutputKind.defaultKind(for: step.type))?.rawValue ?? GraphOutputKind.text.rawValue
    }

    private static func resolvedModel(for step: GraphStepSpec) -> String? {
        if let model = step.model, !model.isEmpty { return model }
        if let routed = step.routes.first?.model, !routed.isEmpty { return routed }
        if !step.cascade.isEmpty { return step.cascade.joined(separator: ",") }
        if let graph = step.graph, !graph.isEmpty { return graph }
        if let store = step.store, !store.isEmpty { return store }
        return nil
    }
}

public struct ComposeGraphEdge: Codable, Sendable, Equatable {
    public var from: String
    public var to: String

    public init(from: String, to: String) {
        (self.from, self.to) = (from, to)
    }
}

public struct ComposeGraphSummary: Codable, Sendable, Equatable {
    public var name: String
    public var steps: [ComposeGraphStepSummary]
    public var edges: [ComposeGraphEdge]
    public var output: String

    public init(name: String, steps: [ComposeGraphStepSummary], edges: [ComposeGraphEdge], output: String) {
        (self.name, self.steps, self.edges, self.output) = (name, steps, edges, output)
    }

    public init(name: String, spec: ComposeGraphSpec) {
        self.name = name
        self.steps = spec.steps.map(ComposeGraphStepSummary.init)
        self.edges = spec.steps.flatMap { step in
            step.needs.map { ComposeGraphEdge(from: $0, to: step.id) }
        }
        self.output = spec.output
    }
}

public struct ComposeRunStepReceipt: Codable, Sendable, Equatable {
    public var step: String
    public var status: String
    public var model: String?
    public var ms: Int
    public var tokens: Int
    public var cost: Double?
    public var attempt: Int
    public var error: String?

    public init(
        step: String, status: String, model: String? = nil, ms: Int = 0, tokens: Int = 0
    ) {
        (self.step, self.status, self.model, self.ms) = (step, status, model, ms)
        (self.tokens, self.cost, self.attempt, self.error) = (tokens, nil, 1, nil)
    }

    public init(_ receipt: GraphStepReceipt) {
        self.step = receipt.id
        self.status = receipt.status.rawValue
        self.model = receipt.model
        self.ms = receipt.ms
        self.tokens = receipt.tokens
        self.cost = receipt.cost
        self.attempt = receipt.attempt
        self.error = receipt.error
    }

    public init(_ stage: PipelineStageReceipt) {
        self.step = stage.stage.rawValue
        self.status = stage.skipped?.isEmpty == false ? "skipped" : "ok"
        self.model = stage.model.isEmpty ? nil : stage.model
        self.ms = stage.ms
        self.tokens = stage.tokens
        self.cost = stage.cost
        self.attempt = 1
        self.error = nil
    }
}

public struct ComposeRunReceipt: Codable, Sendable, Equatable {
    public var id: String
    public var graph: String
    public var startedAt: Date
    public var ms: Int
    public var status: String
    public var steps: [ComposeRunStepReceipt]

    public init(id: String, graph: String, startedAt: Date, ms: Int, status: String, steps: [ComposeRunStepReceipt]) {
        (self.id, self.graph, self.startedAt, self.ms, self.status, self.steps) = (id, graph, startedAt, ms, status, steps)
    }

    enum CodingKeys: String, CodingKey {
        case id, graph, ms, status, steps
        case startedAt = "started_at"
    }
}

public struct ComposeLedgerEntry: Codable, Sendable, Equatable {
    public var candidateId: String
    public var score: Double?
    public var admitted: Bool
    public var reasons: [String]

    public init(candidateId: String, score: Double? = nil, admitted: Bool, reasons: [String] = []) {
        (self.candidateId, self.score, self.admitted, self.reasons) = (candidateId, score, admitted, reasons)
    }

    enum CodingKeys: String, CodingKey {
        case score, admitted, reasons
        case candidateId = "candidate_id"
    }
}

public struct ComposeSearchRun: Codable, Sendable, Equatable {
    public var id: String
    public var graph: String
    public var status: String
    public var createdAt: String?
    public var entries: [ComposeLedgerEntry]

    public init(
        id: String,
        graph: String,
        status: String,
        entries: [ComposeLedgerEntry],
        createdAt: String? = nil
    ) {
        (self.id, self.graph, self.status, self.entries, self.createdAt) = (id, graph, status, entries, createdAt)
    }

    public init(_ run: SearchRun) {
        self.id = run.runId
        self.graph = run.targetName
        self.status = run.stopReason
        self.createdAt = run.createdAt
        self.entries = run.entries.map {
            ComposeLedgerEntry(
                candidateId: $0.candidateId,
                score: $0.evaluated ? $0.score : nil,
                admitted: $0.admitted,
                reasons: $0.reasons
            )
        }
    }

    enum CodingKeys: String, CodingKey {
        case id, graph, status, entries
        case createdAt = "created_at"
    }
}

public struct ComposeReadModel: Codable, Sendable, Equatable {
    public var name: String
    public var pipelines: [String]
    public var models: [ComposeModelStatus]
    public var spentToday: Double
    public var graphs: [ComposeGraphSummary]
    public var runs: [ComposeRunReceipt]
    public var searches: [ComposeSearchRun]
    public var pilotWave: PilotWaveSummary?

    public init(
        status: ComposeStatus,
        graphs: [ComposeGraphSummary] = [],
        runs: [ComposeRunReceipt] = [],
        searches: [ComposeSearchRun] = [],
        pilotWave: PilotWaveSummary? = nil
    ) {
        (self.name, self.pipelines, self.models, self.spentToday) = (status.name, status.pipelines, status.models, status.spentToday)
        (self.graphs, self.runs, self.searches, self.pilotWave) = (graphs, runs, searches, pilotWave)
    }

    public var status: ComposeStatus {
        ComposeStatus(name: name, pipelines: pipelines, models: models, spentToday: spentToday)
    }

    enum CodingKeys: String, CodingKey {
        case name, pipelines, models, graphs, runs, searches
        case spentToday = "spent_today"
        case pilotWave = "pilot_wave"
    }
}

public struct BasaltReadModel: Codable, Sendable, Equatable {
    public static let currentSchemaVersion = 1

    public var schemaVersion: Int
    public var telemetry: ServerTelemetrySnapshot
    public var model: ModelFacts
    public var compose: ComposeReadModel?

    public init(
        schemaVersion: Int = BasaltReadModel.currentSchemaVersion,
        telemetry: ServerTelemetrySnapshot = ServerTelemetrySnapshot(),
        model: ModelFacts = ModelFacts(),
        compose: ComposeReadModel? = nil
    ) {
        (self.schemaVersion, self.telemetry, self.model, self.compose) = (schemaVersion, telemetry, model, compose)
    }

    enum CodingKeys: String, CodingKey {
        case telemetry, model, compose
        case schemaVersion = "schema_version"
    }
}
