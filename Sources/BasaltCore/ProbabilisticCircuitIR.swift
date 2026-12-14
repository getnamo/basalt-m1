import Foundation

public enum CircuitValidationLimits {
    public static let maxNodes = 4096
    public static let maxEdges = 32_768
    public static let maxDepth = 128
    public static let maxChildrenPerNode = 512
    public static let maxVariables = 256
    public static let maxCategoriesPerLeaf = 256
    public static let maxMonarchBlockDim = 64
    public static let maxPayloadBytes = 2 * 1024 * 1024
}

public struct CircuitNodeID: RawRepresentable, Hashable, Codable, Sendable, Comparable, CustomStringConvertible, ExpressibleByStringLiteral, CodingKeyRepresentable {
    public let rawValue: String

    public init(rawValue: String) { self.rawValue = rawValue }
    public init(_ rawValue: String) { self.rawValue = rawValue }
    public init(stringLiteral value: String) { self.rawValue = value }
    public var description: String { rawValue }
    public static func < (lhs: Self, rhs: Self) -> Bool { lhs.rawValue < rhs.rawValue }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.singleValueContainer()
        self.rawValue = try c.decode(String.self)
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.singleValueContainer()
        try c.encode(rawValue)
    }

    public var codingKey: any CodingKey { StringCodingKey(rawValue) }
    public init?<T: CodingKey>(codingKey: T) { self.rawValue = codingKey.stringValue }
}

public struct CircuitVariableID: RawRepresentable, Hashable, Codable, Sendable, Comparable, CustomStringConvertible, ExpressibleByStringLiteral, CodingKeyRepresentable {
    public let rawValue: String

    public init(rawValue: String) { self.rawValue = rawValue }
    public init(_ rawValue: String) { self.rawValue = rawValue }
    public init(stringLiteral value: String) { self.rawValue = value }
    public var description: String { rawValue }
    public static func < (lhs: Self, rhs: Self) -> Bool { lhs.rawValue < rhs.rawValue }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.singleValueContainer()
        self.rawValue = try c.decode(String.self)
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.singleValueContainer()
        try c.encode(rawValue)
    }

    public var codingKey: any CodingKey { StringCodingKey(rawValue) }
    public init?<T: CodingKey>(codingKey: T) { self.rawValue = codingKey.stringValue }
}

private struct StringCodingKey: CodingKey {
    var stringValue: String
    var intValue: Int? { nil }
    init(_ stringValue: String) { self.stringValue = stringValue }
    init?(stringValue: String) { self.stringValue = stringValue }
    init?(intValue: Int) { nil }
}

public enum CircuitValue: Sendable, Equatable, Hashable, Codable {
    case discrete(Int)
    case continuous(Double)

    private enum CodingKeys: String, CodingKey { case kind, value }

    public init(from decoder: any Decoder) throws {
        if let keyed = try? decoder.container(keyedBy: CodingKeys.self), keyed.contains(.kind) {
            let kind = try keyed.decode(String.self, forKey: .kind)
            switch kind {
            case "discrete": self = .discrete(try keyed.decode(Int.self, forKey: .value))
            case "continuous": self = .continuous(try keyed.decode(Double.self, forKey: .value))
            default:
                throw DecodingError.dataCorruptedError(forKey: .kind, in: keyed, debugDescription: "unknown CircuitValue kind '\(kind)'")
            }
            return
        }
        let single = try decoder.singleValueContainer()
        if let intVal = try? single.decode(Int.self) {
            self = .discrete(intVal)
        } else {
            self = .continuous(try single.decode(Double.self))
        }
    }

    public func encode(to encoder: any Encoder) throws {
        var keyed = encoder.container(keyedBy: CodingKeys.self)
        switch self {
        case .discrete(let v):
            try keyed.encode("discrete", forKey: .kind)
            try keyed.encode(v, forKey: .value)
        case .continuous(let v):
            try keyed.encode("continuous", forKey: .kind)
            try keyed.encode(v, forKey: .value)
        }
    }
}

public enum CircuitVariableDomain: Sendable, Equatable, Codable {
    case categorical(cardinality: Int)
    case geometric
    case continuous

    private enum CodingKeys: String, CodingKey { case kind, cardinality }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let kind = try c.decode(String.self, forKey: .kind)
        switch kind {
        case "categorical":
            self = .categorical(cardinality: try c.decode(Int.self, forKey: .cardinality))
        case "geometric":
            self = .geometric
        case "continuous":
            self = .continuous
        default:
            throw DecodingError.dataCorruptedError(forKey: .kind, in: c, debugDescription: "unknown domain kind '\(kind)'")
        }
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        switch self {
        case .categorical(let card):
            try c.encode("categorical", forKey: .kind)
            try c.encode(card, forKey: .cardinality)
        case .geometric:
            try c.encode("geometric", forKey: .kind)
        case .continuous:
            try c.encode("continuous", forKey: .kind)
        }
    }
}

public struct CircuitVariableSpec: Sendable, Equatable, Codable {
    public var id: CircuitVariableID
    public var domain: CircuitVariableDomain

    public init(id: CircuitVariableID, domain: CircuitVariableDomain) {
        self.id = id
        self.domain = domain
    }
}

public struct MonarchSumParameters: Sendable, Equatable, Codable {
    public var blockDim1: Int
    public var blockDim2: Int
    public var leftBlocks: [Double]
    public var rightBlocks: [Double]
    public var outputWeights: [Double]?

    public init(
        blockDim1: Int,
        blockDim2: Int,
        leftBlocks: [Double],
        rightBlocks: [Double],
        outputWeights: [Double]? = nil
    ) {
        self.blockDim1 = blockDim1
        self.blockDim2 = blockDim2
        self.leftBlocks = leftBlocks
        self.rightBlocks = rightBlocks
        self.outputWeights = outputWeights
    }

    public func expandedLogWeights() throws(BasaltError) -> [Double] {
        try expandedWeightsAndLogTotal().logWeights
    }

    func expandedWeightsAndLogTotal() throws(BasaltError) -> (logWeights: [Double], logTotalWeight: Double, resolvedOutputWeights: [Double]) {
        guard blockDim1 >= 1, blockDim1 <= CircuitValidationLimits.maxMonarchBlockDim,
              blockDim2 >= 1, blockDim2 <= CircuitValidationLimits.maxMonarchBlockDim else {
            throw .invalidRequestStructure(details: "circuit: monarch block dims must be in 1...\(CircuitValidationLimits.maxMonarchBlockDim)")
        }
        let childCount = blockDim1 * blockDim2
        guard childCount <= CircuitValidationLimits.maxChildrenPerNode else {
            throw .invalidRequestStructure(details: "circuit: monarch child count \(childCount) exceeds limit \(CircuitValidationLimits.maxChildrenPerNode)")
        }
        let expectedLeft = blockDim1 * blockDim2 * blockDim2
        let expectedRight = blockDim2 * blockDim1 * blockDim1
        guard leftBlocks.count == expectedLeft, rightBlocks.count == expectedRight else {
            throw .invalidRequestStructure(details: "circuit: monarch block sizes do not match (\(blockDim1), \(blockDim2))")
        }
        let alpha = outputWeights ?? [Double](repeating: 1.0 / Double(childCount), count: childCount)
        guard alpha.count == childCount else {
            throw .invalidRequestStructure(details: "circuit: monarch outputWeights count \(alpha.count) != \(childCount)")
        }
        try CircuitValidator.validateNonNegativeWeights(leftBlocks, label: "monarch leftBlocks")
        try CircuitValidator.validateNonNegativeWeights(rightBlocks, label: "monarch rightBlocks")
        try CircuitValidator.validateNonNegativeWeights(alpha, label: "monarch outputWeights")
        return try computeExpandedLogWeights(alpha: alpha, childCount: childCount)
    }

    private func computeExpandedLogWeights(
        alpha: [Double],
        childCount: Int
    ) throws(BasaltError) -> (logWeights: [Double], logTotalWeight: Double, resolvedOutputWeights: [Double]) {
        var collapsed = [Double](repeating: 0.0, count: blockDim1 * blockDim2)
        for m in 0..<blockDim1 {
            for k in 0..<blockDim2 {
                var acc = 0.0
                for r in 0..<blockDim2 {
                    acc += alpha[m * blockDim2 + r] * leftBlocks[(m * blockDim2 + r) * blockDim2 + k]
                }
                collapsed[m * blockDim2 + k] = acc
            }
        }
        var weights = [Double](repeating: 0.0, count: childCount)
        var total = 0.0
        for k in 0..<blockDim2 {
            for j in 0..<blockDim1 {
                var w = 0.0
                for m in 0..<blockDim1 {
                    w += collapsed[m * blockDim2 + k] * rightBlocks[(k * blockDim1 + m) * blockDim1 + j]
                }
                weights[k * blockDim1 + j] = w
                total += w
            }
        }
        guard total.isFinite, total > 0 else {
            throw .invalidRequestStructure(details: "circuit: monarch expanded weights must sum to a finite positive value")
        }
        let logTotal = log(total)
        let logWeights = weights.map { $0 > 0 ? (log($0) - logTotal) : -.infinity }
        return (logWeights, logTotal, alpha)
    }
}

public enum CircuitNodeKind: Sendable, Equatable, Codable {
    case categoricalLeaf(variable: CircuitVariableID, probabilities: [Double])
    case gaussianLeaf(variable: CircuitVariableID, mean: Double, variance: Double)
    case geometricLeaf(variable: CircuitVariableID, successProbability: Double)
    case product(children: [CircuitNodeID])
    case sum(children: [CircuitNodeID], weights: [Double])
    case monarchSum(children: [CircuitNodeID], params: MonarchSumParameters)

    public func expandedLogWeights() throws(BasaltError) -> [Double] {
        switch self {
        case .monarchSum(_, let params):
            return try params.expandedLogWeights()
        case .sum(_, let weights):
            let total = weights.reduce(0.0, +)
            guard total.isFinite, total > 0 else {
                throw .invalidRequestStructure(details: "circuit: sum weights must sum to a positive finite value")
            }
            let logTotal = log(total)
            return weights.map { $0 > 0 ? (log($0) - logTotal) : -.infinity }
        case .categoricalLeaf, .gaussianLeaf, .geometricLeaf, .product:
            throw .invalidRequestStructure(details: "circuit: expandedLogWeights only applies to sum or monarchSum nodes")
        }
    }

    var childIDs: [CircuitNodeID] {
        switch self {
        case .categoricalLeaf, .gaussianLeaf, .geometricLeaf: []
        case .product(let children), .sum(let children, _), .monarchSum(let children, _): children
        }
    }

    private enum CodingKeys: String, CodingKey {
        case kind, variable, probabilities, mean, variance, successProbability
        case children, weights, blockDim1, blockDim2, leftBlocks, rightBlocks, outputWeights
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let kind = try c.decode(String.self, forKey: .kind)
        switch kind {
        case "categorical_leaf":
            self = .categoricalLeaf(
                variable: try c.decode(CircuitVariableID.self, forKey: .variable),
                probabilities: try c.decode([Double].self, forKey: .probabilities)
            )
        case "gaussian_leaf":
            self = .gaussianLeaf(
                variable: try c.decode(CircuitVariableID.self, forKey: .variable),
                mean: try c.decode(Double.self, forKey: .mean),
                variance: try c.decode(Double.self, forKey: .variance)
            )
        case "geometric_leaf":
            self = .geometricLeaf(
                variable: try c.decode(CircuitVariableID.self, forKey: .variable),
                successProbability: try c.decode(Double.self, forKey: .successProbability)
            )
        case "product":
            self = .product(children: try c.decode([CircuitNodeID].self, forKey: .children))
        case "sum":
            self = .sum(
                children: try c.decode([CircuitNodeID].self, forKey: .children),
                weights: try c.decode([Double].self, forKey: .weights)
            )
        case "monarch_sum":
            let params = MonarchSumParameters(
                blockDim1: try c.decode(Int.self, forKey: .blockDim1),
                blockDim2: try c.decode(Int.self, forKey: .blockDim2),
                leftBlocks: try c.decode([Double].self, forKey: .leftBlocks),
                rightBlocks: try c.decode([Double].self, forKey: .rightBlocks),
                outputWeights: try c.decodeIfPresent([Double].self, forKey: .outputWeights)
            )
            self = .monarchSum(children: try c.decode([CircuitNodeID].self, forKey: .children), params: params)
        default:
            throw DecodingError.dataCorruptedError(forKey: .kind, in: c, debugDescription: "unknown node kind '\(kind)'")
        }
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        switch self {
        case .categoricalLeaf(let v, let probs):
            try c.encode("categorical_leaf", forKey: .kind)
            try c.encode(v, forKey: .variable)
            try c.encode(probs, forKey: .probabilities)
        case .gaussianLeaf(let v, let mean, let variance):
            try c.encode("gaussian_leaf", forKey: .kind)
            try c.encode(v, forKey: .variable)
            try c.encode(mean, forKey: .mean)
            try c.encode(variance, forKey: .variance)
        case .geometricLeaf(let v, let p):
            try c.encode("geometric_leaf", forKey: .kind)
            try c.encode(v, forKey: .variable)
            try c.encode(p, forKey: .successProbability)
        case .product(let children):
            try c.encode("product", forKey: .kind)
            try c.encode(children, forKey: .children)
        case .sum(let children, let weights):
            try c.encode("sum", forKey: .kind)
            try c.encode(children, forKey: .children)
            try c.encode(weights, forKey: .weights)
        case .monarchSum(let children, let params):
            try c.encode("monarch_sum", forKey: .kind)
            try c.encode(children, forKey: .children)
            try c.encode(params.blockDim1, forKey: .blockDim1)
            try c.encode(params.blockDim2, forKey: .blockDim2)
            try c.encode(params.leftBlocks, forKey: .leftBlocks)
            try c.encode(params.rightBlocks, forKey: .rightBlocks)
            try c.encodeIfPresent(params.outputWeights, forKey: .outputWeights)
        }
    }
}

public struct CircuitNodeSpec: Sendable, Equatable, Codable {
    public var id: CircuitNodeID
    public var kind: CircuitNodeKind

    public init(id: CircuitNodeID, kind: CircuitNodeKind) {
        self.id = id
        self.kind = kind
    }
}

public struct CausalCircuitOverlay: Sendable, Equatable, Codable {
    public var parents: [CircuitVariableID: [CircuitVariableID]]
    public var mechanismNodes: [CircuitVariableID: [CircuitNodeID]]

    public init(
        parents: [CircuitVariableID: [CircuitVariableID]] = [:],
        mechanismNodes: [CircuitVariableID: [CircuitNodeID]] = [:]
    ) {
        self.parents = parents
        self.mechanismNodes = mechanismNodes
    }
}

public struct ProbabilisticCircuitSpec: Sendable, Equatable, Codable {
    public var variables: [CircuitVariableSpec]
    public var nodes: [CircuitNodeSpec]
    public var root: CircuitNodeID
    public var causal: CausalCircuitOverlay?

    public init(
        variables: [CircuitVariableSpec],
        nodes: [CircuitNodeSpec],
        root: CircuitNodeID,
        causal: CausalCircuitOverlay? = nil
    ) {
        self.variables = variables
        self.nodes = nodes
        self.root = root
        self.causal = causal
    }

    public static func rejectDuplicateJSONKeys(in data: Data, prefix: String) throws(BasaltError) {
        guard data.count <= CircuitValidationLimits.maxPayloadBytes else {
            throw .invalidRequestStructure(details: "\(prefix): payload exceeds \(CircuitValidationLimits.maxPayloadBytes) bytes")
        }
        guard let root = OrderedJSON.parse(data) else {
            throw .invalidRequestStructure(details: "\(prefix): invalid or overly nested JSON")
        }
        var stack: [OrderedJSON] = [root]
        while let current = stack.popLast() {
            switch current {
            case .object(let members):
                var seen: Set<String> = []
                for member in members {
                    guard seen.insert(member.key).inserted else {
                        throw .invalidRequestStructure(details: "\(prefix): duplicate JSON key '\(member.key)'")
                    }
                    stack.append(member.value)
                }
            case .array(let items):
                for item in items { stack.append(item) }
            case .scalar:
                break
            }
        }
    }

    public static func decodeAndValidate(from data: Data) throws(BasaltError) -> ValidatedProbabilisticCircuit {
        try rejectDuplicateJSONKeys(in: data, prefix: "circuit")
        let spec: ProbabilisticCircuitSpec
        do {
            spec = try JSONDecoder().decode(ProbabilisticCircuitSpec.self, from: data)
        } catch {
            throw .invalidRequestStructure(details: "circuit: invalid JSON specification: \(error.localizedDescription)")
        }
        return try CircuitValidator.validate(spec)
    }
}

public struct ValidatedMonarchSum: Sendable, Equatable {
    public let children: [Int]
    public let blockDim1: Int
    public let blockDim2: Int
    public let leftBlocks: [Double]
    public let rightBlocks: [Double]
    public let outputWeights: [Double]
    public let logTotalWeight: Double
    public let expandedLogWeights: [Double]
}

public enum ValidatedCircuitNodeKind: Sendable, Equatable {
    case categoricalLeaf(variable: CircuitVariableID, logProbabilities: [Double])
    case gaussianLeaf(variable: CircuitVariableID, mean: Double, variance: Double)
    case geometricLeaf(variable: CircuitVariableID, successProbability: Double)
    case product(children: [Int])
    case sum(children: [Int], logWeights: [Double])
    case monarchSum(ValidatedMonarchSum)
}

public struct ValidatedCircuitNode: Sendable, Equatable {
    public let id: CircuitNodeID
    public let kind: ValidatedCircuitNodeKind
    public let scope: Set<CircuitVariableID>
    public let depth: Int
}

public struct ValidatedCausalOverlay: Sendable, Equatable {
    public let parents: [CircuitVariableID: [CircuitVariableID]]
    public let topologicalVariables: [CircuitVariableID]
    public let mechanismNodeIndices: [CircuitVariableID: Set<Int>]
}

public struct ValidatedProbabilisticCircuit: Sendable, Equatable {
    public let variables: [CircuitVariableSpec]
    public let variableDomains: [CircuitVariableID: CircuitVariableDomain]
    public let nodes: [ValidatedCircuitNode]
    public let rootIndex: Int
    public let nodeIndexByID: [CircuitNodeID: Int]
    public let maxDepth: Int
    public let edgeCount: Int
    public let causal: ValidatedCausalOverlay?
}
