import Foundation

public enum AdditiveKLLimits {
    public static let maxExactVariables = 12
    public static let maxExactStates = 4096
    public static let maxKLOrder = 3
    public static let maxEnergyFactors = 4096
    public static let maxIPFIterations = 500
    public static let defaultIPFTolerance = 1e-12
    public static let maxCandidateModes = 256
    public static let maxDistillPrompts = 64
}

public struct AdditiveVariableSpec: Sendable, Codable, Equatable {
    public var id: String
    public var cardinality: Int
    public var labels: [String]?

    public init(id: String, cardinality: Int, labels: [String]? = nil) {
        self.id = id
        self.cardinality = cardinality
        self.labels = labels
    }
}

public struct AdditiveEnergyFactor: Sendable, Codable, Equatable {
    public var scope: [Int]
    public var energies: [Double]

    public init(scope: [Int], energies: [Double]) {
        self.scope = scope
        self.energies = energies
    }
}

public struct AdditiveIPFOptions: Sendable, Codable, Equatable {
    public var maxIterations: Int
    public var tolerance: Double

    public init(
        maxIterations: Int = 200,
        tolerance: Double = AdditiveKLLimits.defaultIPFTolerance
    ) {
        self.maxIterations = maxIterations
        self.tolerance = tolerance
    }
}

public struct AdditiveKLModeLevel: Sendable, Codable, Equatable {
    public var order: Int
    public var klToTarget: Double
    public var incrementalGain: Double
    public var pythagoreanKL: Double
    public var pythagoreanResidual: Double
    public var ipfIterationsUsed: Int = 0
    public var maxMarginalError: Double = 0
    public var converged: Bool = true

    public init(
        order: Int,
        klToTarget: Double,
        incrementalGain: Double,
        pythagoreanKL: Double,
        pythagoreanResidual: Double
    ) {
        self.order = order
        self.klToTarget = klToTarget
        self.incrementalGain = incrementalGain
        self.pythagoreanKL = pythagoreanKL
        self.pythagoreanResidual = pythagoreanResidual
    }
}

public struct AdditiveKLModeCandidate: Sendable, Codable, Equatable {
    public var scope: [Int]
    public var variableIDs: [String]
    public var order: Int
    public var baseOrder: Int
    public var klGain: Double
    public var residualKL: Double
    public var mutualInformationScore: Double = 0

    public init(
        scope: [Int],
        variableIDs: [String],
        order: Int,
        baseOrder: Int,
        klGain: Double,
        residualKL: Double
    ) {
        self.scope = scope
        self.variableIDs = variableIDs
        self.order = order
        self.baseOrder = baseOrder
        self.klGain = klGain
        self.residualKL = residualKL
    }
}

public struct AdditiveKLDecompositionRequest: Sendable, Codable, Equatable {
    public var variables: [AdditiveVariableSpec]
    public var factors: [AdditiveEnergyFactor] = []
    public var targetProbabilities: [Double]?
    public var targetLogProbabilities: [Double]?
    public var maxOrder: Int = AdditiveKLLimits.maxKLOrder
    public var ipfIterations: Int = 200
    public var ipfTolerance: Double = AdditiveKLLimits.defaultIPFTolerance
    public var topCandidateCount: Int = 16

    public init(
        variables: [AdditiveVariableSpec],
        factors: [AdditiveEnergyFactor] = [],
        targetProbabilities: [Double]? = nil,
        targetLogProbabilities: [Double]? = nil,
        maxOrder: Int = AdditiveKLLimits.maxKLOrder
    ) {
        self.variables = variables
        self.factors = factors
        self.targetProbabilities = targetProbabilities
        self.targetLogProbabilities = targetLogProbabilities
        self.maxOrder = maxOrder
    }

    private enum CodingKeys: String, CodingKey {
        case variables, factors, targetProbabilities, targetLogProbabilities
        case maxOrder, ipfIterations, ipfTolerance, topCandidateCount
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.variables = try c.decode([AdditiveVariableSpec].self, forKey: .variables)
        self.factors = try c.decodeIfPresent([AdditiveEnergyFactor].self, forKey: .factors) ?? []
        self.targetProbabilities = try c.decodeIfPresent([Double].self, forKey: .targetProbabilities)
        self.targetLogProbabilities = try c.decodeIfPresent([Double].self, forKey: .targetLogProbabilities)
        self.maxOrder = try c.decodeIfPresent(Int.self, forKey: .maxOrder) ?? AdditiveKLLimits.maxKLOrder
        self.ipfIterations = try c.decodeIfPresent(Int.self, forKey: .ipfIterations) ?? 200
        self.ipfTolerance = try c.decodeIfPresent(Double.self, forKey: .ipfTolerance) ?? AdditiveKLLimits.defaultIPFTolerance
        self.topCandidateCount = try c.decodeIfPresent(Int.self, forKey: .topCandidateCount) ?? 16
    }

    var ipfOptions: AdditiveIPFOptions {
        AdditiveIPFOptions(maxIterations: ipfIterations, tolerance: ipfTolerance)
    }
}

public struct AdditiveKLDecompositionReport: Sendable, Codable, Equatable {
    public var variableIDs: [String]
    public var cardinalities: [Int]
    public var stateCount: Int
    public var logPartitionFunction: Double
    public var entropy: Double
    public var totalKLFromUniform: Double
    public var levels: [AdditiveKLModeLevel] = []
    public var telescopingSum: Double = 0
    public var telescopingResidual: Double = 0
    public var residualKL: Double = 0
    public var nextModeCandidates: [AdditiveKLModeCandidate] = []

    public init(
        variableIDs: [String],
        cardinalities: [Int],
        stateCount: Int,
        logPartitionFunction: Double,
        entropy: Double,
        totalKLFromUniform: Double
    ) {
        self.variableIDs = variableIDs
        self.cardinalities = cardinalities
        self.stateCount = stateCount
        self.logPartitionFunction = logPartitionFunction
        self.entropy = entropy
        self.totalKLFromUniform = totalKLFromUniform
    }
}

public struct AdditiveConceptProbe: Sendable, Codable, Equatable {
    public var id: String
    public var positiveTokens: [String]?
    public var negativeTokens: [String]?
    public var positiveTokenIDs: [Int]?
    public var negativeTokenIDs: [Int]?

    public init(
        id: String,
        positiveTokens: [String]? = nil,
        negativeTokens: [String]? = nil,
        positiveTokenIDs: [Int]? = nil,
        negativeTokenIDs: [Int]? = nil
    ) {
        self.id = id
        self.positiveTokens = positiveTokens
        self.negativeTokens = negativeTokens
        self.positiveTokenIDs = positiveTokenIDs
        self.negativeTokenIDs = negativeTokenIDs
    }
}

public struct AdditiveEBMDistillRequest: Sendable, Codable, Equatable {
    public var prompts: [String]
    public var concepts: [AdditiveConceptProbe]
    public var temperature: Double = 1.0
    public var maxOrder: Int = AdditiveKLLimits.maxKLOrder
    public var smoothing: Double = 1e-4
    public var ipfIterations: Int = 200
    public var ipfTolerance: Double = AdditiveKLLimits.defaultIPFTolerance

    public init(
        prompts: [String],
        concepts: [AdditiveConceptProbe],
        temperature: Double = 1.0,
        maxOrder: Int = AdditiveKLLimits.maxKLOrder,
        smoothing: Double = 1e-4
    ) {
        self.prompts = prompts
        self.concepts = concepts
        self.temperature = temperature
        self.maxOrder = maxOrder
        self.smoothing = smoothing
    }

    private enum CodingKeys: String, CodingKey {
        case prompts, concepts, temperature, maxOrder, smoothing, ipfIterations, ipfTolerance
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.prompts = try c.decode([String].self, forKey: .prompts)
        self.concepts = try c.decode([AdditiveConceptProbe].self, forKey: .concepts)
        self.temperature = try c.decodeIfPresent(Double.self, forKey: .temperature) ?? 1.0
        self.maxOrder = try c.decodeIfPresent(Int.self, forKey: .maxOrder) ?? AdditiveKLLimits.maxKLOrder
        self.smoothing = try c.decodeIfPresent(Double.self, forKey: .smoothing) ?? 1e-4
        self.ipfIterations = try c.decodeIfPresent(Int.self, forKey: .ipfIterations) ?? 200
        self.ipfTolerance = try c.decodeIfPresent(Double.self, forKey: .ipfTolerance) ?? AdditiveKLLimits.defaultIPFTolerance
    }

    public func validate() throws(BasaltError) {
        guard !prompts.isEmpty, prompts.count <= AdditiveKLLimits.maxDistillPrompts else {
            throw .invalidRequestStructure(details: "kl_decompose: prompts count must be in 1...\(AdditiveKLLimits.maxDistillPrompts)")
        }
        guard prompts.allSatisfy({ !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }) else {
            throw .invalidRequestStructure(details: "kl_decompose: prompts must be non-empty")
        }
        guard concepts.count >= 2, concepts.count <= AdditiveKLLimits.maxExactVariables else {
            throw .invalidRequestStructure(details: "kl_decompose: concepts count must be in 2...\(AdditiveKLLimits.maxExactVariables)")
        }
        var seen: Set<String> = []
        for concept in concepts {
            guard !concept.id.isEmpty, seen.insert(concept.id).inserted else {
                throw .invalidRequestStructure(details: "kl_decompose: concept IDs must be non-empty and unique")
            }
            let hasPos = !(concept.positiveTokens ?? []).isEmpty || !(concept.positiveTokenIDs ?? []).isEmpty
            guard hasPos else {
                throw .invalidRequestStructure(details: "kl_decompose: concept '\(concept.id)' requires positiveTokens or positiveTokenIDs")
            }
        }
        guard temperature.isFinite, temperature > 0, smoothing.isFinite, smoothing >= 0 else {
            throw .invalidRequestStructure(details: "kl_decompose: temperature must be > 0 and smoothing >= 0")
        }
        guard maxOrder >= 1, maxOrder <= AdditiveKLLimits.maxKLOrder,
              ipfIterations >= 1, ipfIterations <= AdditiveKLLimits.maxIPFIterations,
              ipfTolerance.isFinite, ipfTolerance > 0 else {
            throw .invalidRequestStructure(details: "kl_decompose: invalid order or IPF parameters")
        }
    }
}

public struct AdditiveEBMDistillReport: Sendable, Codable, Equatable {
    public var promptCount: Int
    public var conceptProbabilities: [[Double]]
    public var jointProbabilities: [Double]
    public var decomposition: AdditiveKLDecompositionReport

    public init(
        promptCount: Int,
        conceptProbabilities: [[Double]],
        jointProbabilities: [Double],
        decomposition: AdditiveKLDecompositionReport
    ) {
        self.promptCount = promptCount
        self.conceptProbabilities = conceptProbabilities
        self.jointProbabilities = jointProbabilities
        self.decomposition = decomposition
    }
}

public struct IPFProjectionResult: Sendable, Equatable {
    public var logQ: [Double]
    public var iterationsUsed: Int
    public var maxMarginalError: Double
    public var converged: Bool
}
