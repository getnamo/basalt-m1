import Foundation

public enum GraphStepType: String, Sendable, Codable, Equatable, CaseIterable {
    case perceive
    case decide
    case model
    case tool
    case memory
    case approve
    case graph
}

public enum GraphOutputKind: String, Sendable, Codable, Equatable, CaseIterable {
    case text
    case json
    case decision
    case approval

    public static func defaultKind(for type: GraphStepType) -> GraphOutputKind? {
        switch type {
        case .perceive, .model, .memory: .text
        case .decide: .decision
        case .tool: .json
        case .approve: .approval
        case .graph: nil
        }
    }
}

public enum GraphMemoryStore: String, Sendable, Codable, Equatable, CaseIterable {
    case semanticCache = "semantic_cache"
    case harnessLibrary = "harness_library"
}

public enum GraphMemoryOperation: String, Sendable, Codable, Equatable, CaseIterable {
    case lookup
    case store
}

public struct GraphBudgetSpec: Sendable, Codable, Equatable {
    public var maxModelCalls: Int?
    public var maxTokens: Int?
    public var maxSeconds: Double?
    public var usdMax: Double?

    public init(
        maxModelCalls: Int? = nil,
        maxTokens: Int? = nil,
        maxSeconds: Double? = nil,
        usdMax: Double? = nil
    ) {
        self.maxModelCalls = maxModelCalls
        self.maxTokens = maxTokens
        self.maxSeconds = maxSeconds
        self.usdMax = usdMax
    }

    enum CodingKeys: String, CodingKey {
        case maxModelCalls = "max_model_calls"
        case maxTokens = "max_tokens"
        case maxSeconds = "max_seconds"
        case usdMax = "usd_max"
    }
}

public struct GraphRetrySpec: Sendable, Codable, Equatable {
    public var max: Int

    public init(max: Int = 0) {
        self.max = max
    }
}

public enum GraphOnError: Sendable, Equatable, Codable {
    case fail
    case skip
    case fallback(String)

    public init(rawValue: String) {
        switch rawValue {
        case "fail": self = .fail
        case "skip": self = .skip
        default: self = .fallback(rawValue)
        }
    }

    public var rawValue: String {
        switch self {
        case .fail: "fail"
        case .skip: "skip"
        case .fallback(let step): step
        }
    }

    public var fallbackStep: String? {
        if case .fallback(let step) = self { return step }
        return nil
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        self.init(rawValue: try container.decode(String.self))
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(rawValue)
    }
}

public enum GraphValue: Sendable, Equatable, Codable {
    case null
    case bool(Bool)
    case int(Int)
    case double(Double)
    case string(String)
    case array([GraphValue])
    case object([String: GraphValue])

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if container.decodeNil() {
            self = .null
        } else if let b = try? container.decode(Bool.self) {
            self = .bool(b)
        } else if let i = try? container.decode(Int.self) {
            self = .int(i)
        } else if let d = try? container.decode(Double.self) {
            self = .double(d)
        } else if let s = try? container.decode(String.self) {
            self = .string(s)
        } else if let a = try? container.decode([GraphValue].self) {
            self = .array(a)
        } else if let o = try? container.decode([String: GraphValue].self) {
            self = .object(o)
        } else {
            throw DecodingError.dataCorruptedError(in: container, debugDescription: "Unsupported graph value")
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .null: try container.encodeNil()
        case .bool(let v): try container.encode(v)
        case .int(let v): try container.encode(v)
        case .double(let v): try container.encode(v)
        case .string(let v): try container.encode(v)
        case .array(let v): try container.encode(v)
        case .object(let v): try container.encode(v)
        }
    }

    public var stringValue: String? {
        if case .string(let s) = self { return s }
        return nil
    }

    public var asText: String {
        switch self {
        case .null: ""
        case .bool(let v): String(v)
        case .int(let v): String(v)
        case .double(let v): String(v)
        case .string(let v): v
        case .array, .object:
            (try? JSONEncoder.sortedGraphEncoder.encode(self)).map { String(decoding: $0, as: UTF8.self) } ?? ""
        }
    }

    public var jsonObject: Any {
        switch self {
        case .null: NSNull()
        case .bool(let v): v
        case .int(let v): v
        case .double(let v): v
        case .string(let v): v
        case .array(let items): items.map(\.jsonObject)
        case .object(let dict): dict.mapValues(\.jsonObject)
        }
    }

    public static func fromJSON(_ any: Any) -> GraphValue {
        switch any {
        case is NSNull: .null
        case let b as Bool: .bool(b)
        case let n as NSNumber:
            CFBooleanGetTypeID() == CFGetTypeID(n)
                ? .bool(n.boolValue)
                : (floor(n.doubleValue) == n.doubleValue && abs(n.doubleValue) <= Double(Int.max) ? .int(n.intValue) : .double(n.doubleValue))
        case let s as String: .string(s)
        case let arr as [Any]: .array(arr.map(fromJSON))
        case let dict as [String: Any]: .object(dict.mapValues(fromJSON))
        default: .string(String(describing: any))
        }
    }
}

private extension JSONEncoder {
    static var sortedGraphEncoder: JSONEncoder {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        return encoder
    }
}

public struct GraphStepSpec: Sendable, Equatable {
    public var id: String
    public var type: GraphStepType
    public var needs: [String] = []
    public var when: AnswerRoute.When?
    public var inputs: [String: GraphValue] = [:]
    public var out: GraphOutputKind?
    public var timeoutSeconds: Double?
    public var retry: GraphRetrySpec?
    public var onError: GraphOnError = .fail

    public var documents: [String] = []
    public var audio: [String] = []

    public var cascade: [String] = []
    public var escalateBelow: Double?
    public var abstainBelow: Double?
    public var minMargin: Double?
    public var epistemic: EpistemicGateSpec?

    public var model: String?
    public var adapter: String?
    public var routes: [AnswerRoute] = []
    public var maxTokens: Int?
    public var temperature: Double?

    public var tool: String?
    public var store: String?
    public var operation: String?
    public var graph: String?

    public init(id: String, type: GraphStepType) {
        self.id = id
        self.type = type
    }
}

public struct ComposeGraphSpec: Sendable, Equatable {
    public var budget: GraphBudgetSpec?
    public var steps: [GraphStepSpec]
    public var output: String

    public init(budget: GraphBudgetSpec? = nil, steps: [GraphStepSpec], output: String) {
        self.budget = budget
        self.steps = steps
        self.output = output
    }
}

extension ComposeSpec {
    public var graphNames: [String] { graphs.keys.sorted() }

    public var graphAnswerModels: Set<String> {
        var names: Set<String> = []
        for graph in graphs.values {
            for step in graph.steps where step.type == .model {
                if let m = step.model, models[m] != nil { names.insert(m) }
                for r in step.routes {
                    if models[r.model] != nil { names.insert(r.model) }
                    if let fb = r.fallback, models[fb] != nil { names.insert(fb) }
                }
            }
        }
        return names
    }

    public var graphDeciderModels: Set<String> {
        var names: Set<String> = []
        for graph in graphs.values {
            for step in graph.steps where step.type == .decide {
                for m in step.cascade where m != answer && models[m]?.isCloud == false { names.insert(m) }
            }
        }
        return names
    }

    public var graphOCRModels: Set<String> {
        var names: Set<String> = []
        for graph in graphs.values {
            for step in graph.steps where step.type == .perceive {
                for m in step.documents where models[m] != nil { names.insert(m) }
            }
        }
        return names
    }

    public var graphAudioModels: Set<String> {
        var names: Set<String> = []
        for graph in graphs.values {
            for step in graph.steps where step.type == .perceive {
                for m in step.audio where models[m] != nil { names.insert(m) }
            }
        }
        return names
    }

    public var graphReferencedModels: Set<String> {
        var names = graphAnswerModels.union(graphDeciderModels).union(graphOCRModels).union(graphAudioModels)
        for graph in graphs.values {
            for step in graph.steps where step.type == .decide {
                for m in step.cascade where models[m] != nil { names.insert(m) }
            }
        }
        return names
    }

    public var firstLocalGraphModel: String? {
        var orderedNames = graphs[Self.defaultPipeline] == nil ? [] : [Self.defaultPipeline]
        orderedNames += graphs.keys.sorted().filter { $0 != Self.defaultPipeline }
        for name in orderedNames {
            guard let graph = graphs[name] else { continue }
            for step in graph.steps where step.type == .model {
                if let m = step.model, models[m]?.isCloud == false { return m }
                for route in step.routes {
                    if models[route.model]?.isCloud == false { return route.model }
                    if let fb = route.fallback, models[fb]?.isCloud == false { return fb }
                }
            }
        }
        let excluded = graphDeciderModels
            .union(graphOCRModels)
            .union(graphAudioModels)
            .union(deciderModels)
            .union(speakerModels)
            .union(imageGeneratorModels)
            .union(imagineDecoderModels)
        return models.keys.sorted().first { models[$0]?.isCloud == false && !excluded.contains($0) }
    }

    public func usesOCRModel(_ name: String) -> Bool {
        views.contains(where: { $0.spec.ocr == name }) || graphOCRModels.contains(name)
    }

    public func usesSpeechModel(_ name: String) -> Bool {
        views.contains(where: { $0.spec.speech == name }) || graphAudioModels.contains(name)
    }
}
