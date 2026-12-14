import Foundation

public enum ComposeGraphSchemaBuilder {
    public static func jsonSchema(for catalog: ComposeGraphCapabilityCatalog) -> String {
        orderedObject([
            ("$schema", jsonLiteral("https://json-schema.org/draft/2020-12/schema")),
            ("title", jsonLiteral("compose_v3_graph")),
            ("type", jsonLiteral("object")),
            ("additionalProperties", "false"),
            ("required", jsonLiteral(["steps", "output"])),
            ("properties", orderedObject([
                ("budget", budgetSchema()),
                ("steps", orderedObject([
                    ("type", jsonLiteral("array")),
                    ("minItems", "1"),
                    ("maxItems", "\(ComposeGraphGeneratorCore.maxStepsPerGraph)"),
                    ("items", stepSchema(for: catalog)),
                ])),
                ("output", orderedObject([
                    ("type", jsonLiteral("string")),
                    ("minLength", "1"),
                ])),
            ])),
        ])
    }

    private static func budgetSchema() -> String {
        orderedObject([
            ("type", jsonLiteral("object")),
            ("additionalProperties", "false"),
            ("properties", orderedObject([
                ("max_model_calls", jsonLiteral(["type": "integer", "minimum": 1])),
                ("max_tokens", jsonLiteral(["type": "integer", "minimum": 1])),
                ("max_seconds", jsonLiteral(["type": "number", "minimum": 0.001])),
                ("usd_max", jsonLiteral(["type": "number", "minimum": 0.0001])),
            ])),
        ])
    }

    private static func stepSchema(for catalog: ComposeGraphCapabilityCatalog) -> String {
        var pairs: [(String, String)] = [
            ("id", jsonLiteral(["type": "string", "minLength": 1])),
            ("type", jsonLiteral(["type": "string", "enum": GraphStepType.allCases.map(\.rawValue)])),
            ("needs", jsonLiteral(["type": "array", "items": ["type": "string"]])),
            ("when", whenSchema()),
            ("documents", jsonLiteral(["type": "array", "items": stringOrEnum(catalog.documentPerceivers)])),
            ("audio", jsonLiteral(["type": "array", "items": stringOrEnum(catalog.audioPerceivers)])),
            ("cascade", jsonLiteral(["type": "array", "items": stringOrEnum(catalog.modelNames)])),
            ("escalate_below", jsonLiteral(["type": "number", "minimum": 0, "maximum": 1])),
            ("abstain_below", jsonLiteral(["type": "number", "minimum": 0, "maximum": 1])),
            ("min_margin", jsonLiteral(["type": "number", "minimum": 0, "maximum": 1])),
            ("epistemic", epistemicSchema()),
            ("model", jsonLiteral(stringOrEnum(catalog.modelNames))),
            ("adapter", jsonLiteral(stringOrEnum(catalog.adapters))),
            ("routes", orderedObject([
                ("type", jsonLiteral("array")),
                ("items", routeSchema(for: catalog)),
            ])),
        ]
        if !catalog.tools.isEmpty {
            pairs.append(("tool", jsonLiteral(stringOrEnum(catalog.tools))))
        }
        pairs += [
            ("store", jsonLiteral(stringOrEnum(catalog.memoryStores))),
            ("operation", jsonLiteral(stringOrEnum(catalog.memoryOperations))),
            ("graph", jsonLiteral(stringOrEnum(catalog.subgraphs))),
            ("in", jsonLiteral(["type": "object"])),
            ("out", jsonLiteral(["type": "string", "enum": GraphOutputKind.allCases.map(\.rawValue)])),
            ("max_tokens", jsonLiteral(["type": "integer", "minimum": 1])),
            ("temperature", jsonLiteral(["type": "number", "minimum": 0, "maximum": 2])),
            ("timeout", jsonLiteral(["type": "number", "minimum": 0.001])),
            ("retry", orderedObject([
                ("type", jsonLiteral("object")),
                ("additionalProperties", "false"),
                ("required", jsonLiteral(["max"])),
                ("properties", orderedObject([
                    ("max", jsonLiteral(["type": "integer", "minimum": 0, "maximum": 10])),
                ])),
            ])),
            ("on_error", jsonLiteral(["type": "string"])),
        ]
        return orderedObject([
            ("type", jsonLiteral("object")),
            ("additionalProperties", "false"),
            ("required", jsonLiteral(["id", "type"])),
            ("properties", orderedObject(pairs)),
        ])
    }

    private static func whenSchema() -> String {
        orderedObject([
            ("type", jsonLiteral("object")),
            ("additionalProperties", "false"),
            ("properties", orderedObject([
                ("modality", jsonLiteral(["type": "string", "enum": AnswerRoute.Modality.allCases.map(\.rawValue)])),
                ("decide", orderedObject([
                    ("type", jsonLiteral("object")),
                    ("additionalProperties", jsonLiteral(["type": "string"])),
                ])),
                ("prompt_tokens", orderedObject([
                    ("type", jsonLiteral("object")),
                    ("additionalProperties", "false"),
                    ("required", jsonLiteral(["over"])),
                    ("properties", orderedObject([
                        ("over", jsonLiteral(["type": "integer", "minimum": 1])),
                    ])),
                ])),
                ("escalated", jsonLiteral(["type": "boolean"])),
                ("cost_left", jsonLiteral(["type": "boolean"])),
            ])),
        ])
    }

    private static func routeSchema(for catalog: ComposeGraphCapabilityCatalog) -> String {
        orderedObject([
            ("type", jsonLiteral("object")),
            ("additionalProperties", "false"),
            ("required", jsonLiteral(["model"])),
            ("properties", orderedObject([
                ("when", whenSchema()),
                ("model", jsonLiteral(stringOrEnum(catalog.modelNames))),
                ("adapter", jsonLiteral(stringOrEnum(catalog.adapters))),
                ("fallback", jsonLiteral(stringOrEnum(catalog.modelNames))),
            ])),
        ])
    }

    private static func epistemicSchema() -> String {
        orderedObject([
            ("type", jsonLiteral("object")),
            ("additionalProperties", "false"),
            ("properties", orderedObject([
                ("enabled", jsonLiteral(["type": "boolean"])),
                ("support_threshold", jsonLiteral(["type": "number", "minimum": 0, "maximum": 1])),
                ("refutation_threshold", jsonLiteral(["type": "number", "minimum": 0, "maximum": 1])),
                ("tool_threshold", jsonLiteral(["type": "number", "minimum": 0, "maximum": 1])),
                ("on_no_evidence", jsonLiteral(["type": "string", "enum": EpistemicGateSpec.NoEvidencePolicy.allCases.map(\.rawValue)])),
                ("on_conflict", jsonLiteral(["type": "string", "enum": EpistemicGateSpec.ConflictPolicy.allCases.map(\.rawValue)])),
                ("abstain_message", jsonLiteral(["type": "string"])),
            ])),
        ])
    }

    private static func stringOrEnum(_ values: [String]) -> [String: Any] {
        let unique = Array(Set(values)).sorted()
        guard !unique.isEmpty else { return ["type": "string"] }
        return ["type": "string", "enum": unique]
    }

    private static func orderedObject(_ pairs: [(String, String)]) -> String {
        let body = pairs.map { "\(jsonLiteral($0.0)):\($0.1)" }.joined(separator: ",")
        return "{\(body)}"
    }

    private static func jsonLiteral(_ value: Any) -> String {
        let data = (try? JSONSerialization.data(withJSONObject: value, options: [.fragmentsAllowed, .sortedKeys])) ?? Data()
        return String(decoding: data, as: UTF8.self)
    }
}

struct ComposeGraphWhenDraft: Decodable, Sendable {
    struct OverDraft: Decodable, Sendable {
        let over: Int
    }

    let modality: String?
    let decide: [String: String]?
    let promptTokens: OverDraft?
    let escalated: Bool?
    let costLeft: Bool?

    enum CodingKeys: String, CodingKey {
        case modality, decide, escalated
        case promptTokens = "prompt_tokens"
        case costLeft = "cost_left"
    }

    func asWhen() throws -> AnswerRoute.When {
        let parsedModality: AnswerRoute.Modality?
        if let modality {
            guard let resolved = AnswerRoute.Modality(rawValue: modality) else {
                throw DecodingError.dataCorrupted(.init(codingPath: [CodingKeys.modality], debugDescription: "Invalid modality '\(modality)'"))
            }
            parsedModality = resolved
        } else {
            parsedModality = nil
        }
        return AnswerRoute.When(
            modality: parsedModality,
            decide: decide ?? [:],
            promptTokensOver: promptTokens?.over,
            escalated: escalated,
            costLeft: costLeft
        )
    }
}

struct ComposeGraphRouteDraft: Decodable, Sendable {
    let when: ComposeGraphWhenDraft?
    let model: String
    let adapter: String?
    let fallback: String?
    let rule: String?

    func asRoute() throws -> AnswerRoute {
        AnswerRoute(when: try when?.asWhen() ?? AnswerRoute.When(), model: model, adapter: adapter, fallback: fallback, rule: rule)
    }
}

struct ComposeGraphEpistemicDraft: Decodable, Sendable {
    let enabled: Bool?
    let supportThreshold: Double?
    let refutationThreshold: Double?
    let toolThreshold: Double?
    let onNoEvidence: EpistemicGateSpec.NoEvidencePolicy?
    let onConflict: EpistemicGateSpec.ConflictPolicy?
    let abstainMessage: String?

    enum CodingKeys: String, CodingKey {
        case enabled
        case supportThreshold = "support_threshold"
        case refutationThreshold = "refutation_threshold"
        case toolThreshold = "tool_threshold"
        case onNoEvidence = "on_no_evidence"
        case onConflict = "on_conflict"
        case abstainMessage = "abstain_message"
    }

    var spec: EpistemicGateSpec {
        var gate = EpistemicGateSpec(
            enabled: enabled ?? true,
            supportThreshold: supportThreshold ?? 0.5,
            refutationThreshold: refutationThreshold ?? 0.5,
            toolThreshold: toolThreshold ?? 0.5,
            onNoEvidence: onNoEvidence ?? .abstain,
            onConflict: onConflict ?? .report
        )
        gate.abstainMessage = abstainMessage
        return gate
    }
}

struct ComposeGraphTimeoutDraft: Decodable, Sendable {
    let seconds: Double

    init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let numeric = try? container.decode(Double.self) {
            self.seconds = numeric
            return
        }
        let raw = try container.decode(String.self).trimmingCharacters(in: .whitespacesAndNewlines)
        guard let unit = raw.last, let magnitude = Double(raw.dropLast()) else {
            throw DecodingError.dataCorruptedError(in: container, debugDescription: "Invalid timeout '\(raw)'")
        }
        switch unit {
        case "s": self.seconds = magnitude
        case "m": self.seconds = magnitude * 60
        case "h": self.seconds = magnitude * 3600
        default:
            throw DecodingError.dataCorruptedError(in: container, debugDescription: "Unsupported timeout unit '\(unit)'")
        }
    }
}

struct ComposeGraphStepDraft: Decodable, Sendable {
    let id: String
    let type: GraphStepType
    let needs: [String]?
    let when: ComposeGraphWhenDraft?
    let inputs: [String: GraphValue]?
    let out: GraphOutputKind?
    let timeout: ComposeGraphTimeoutDraft?
    let retry: GraphRetrySpec?
    let onError: GraphOnError?
    let documents: [String]?
    let audio: [String]?
    let cascade: [String]?
    let escalateBelow: Double?
    let abstainBelow: Double?
    let minMargin: Double?
    let epistemic: ComposeGraphEpistemicDraft?
    let model: String?
    let adapter: String?
    let routes: [ComposeGraphRouteDraft]?
    let maxTokens: Int?
    let temperature: Double?
    let tool: String?
    let store: String?
    let operation: String?
    let graph: String?

    enum CodingKeys: String, CodingKey {
        case id, type, needs, when, out, timeout, retry, documents, audio, cascade, epistemic
        case model, adapter, routes, temperature, tool, store, operation, graph
        case inputs = "in"
        case onError = "on_error"
        case escalateBelow = "escalate_below"
        case abstainBelow = "abstain_below"
        case minMargin = "min_margin"
        case maxTokens = "max_tokens"
    }

    func asStepSpec() throws -> GraphStepSpec {
        var step = GraphStepSpec(id: id, type: type)
        step.needs = needs ?? []
        step.when = try when?.asWhen()
        step.inputs = inputs ?? [:]
        step.out = out
        step.timeoutSeconds = timeout?.seconds
        step.retry = retry
        step.onError = onError ?? .fail
        try applyStageFields(to: &step)
        return step
    }

    private func applyStageFields(to step: inout GraphStepSpec) throws {
        step.documents = documents ?? []
        step.audio = audio ?? []
        step.cascade = cascade ?? []
        step.escalateBelow = escalateBelow
        step.abstainBelow = abstainBelow
        step.minMargin = minMargin
        step.epistemic = epistemic?.spec
        step.model = model
        step.adapter = adapter
        step.routes = try routes?.map { try $0.asRoute() } ?? []
        step.maxTokens = maxTokens
        step.temperature = temperature
        step.tool = tool
        step.store = store
        step.operation = operation
        step.graph = graph
    }
}

struct ComposeGraphDraft: Decodable, Sendable {
    let budget: GraphBudgetSpec?
    let steps: [ComposeGraphStepDraft]
    let output: String

    func toSpec() throws -> ComposeGraphSpec {
        ComposeGraphSpec(budget: budget, steps: try steps.map { try $0.asStepSpec() }, output: output)
    }
}
