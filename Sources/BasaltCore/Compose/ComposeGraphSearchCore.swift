import Foundation

public enum SearchKind: String, Codable, Sendable, Equatable, CaseIterable {
    case composeGraph = "compose_graph"
    case harness
}

public enum GraphSearchTaskSplit: String, Codable, Sendable, Equatable, CaseIterable {
    case train
    case heldOut = "held_out"
}

public struct GraphSearchTask: Sendable, Equatable {
    public var id: String
    public var text: String?
    public var task: String?
    public var requiredTerms: [String] = []
    public var forbiddenTerms: [String] = []
    public var expectsJSON = false
    public var requiredJSONKeys: [String] = []
    public var expected: String?
    public var weight = 1.0
    public var split: GraphSearchTaskSplit = .train
    public var synthetic = false

    public init(
        id: String,
        text: String? = nil,
        task: String? = nil,
        requiredTerms: [String] = [],
        expected: String? = nil,
        split: GraphSearchTaskSplit = .train
    ) {
        self.id = id
        self.text = text
        self.task = task
        self.requiredTerms = requiredTerms
        self.expected = expected
        self.split = split
    }

    public func asGraphInput(seed: UInt64? = nil) -> GraphInput {
        GraphInput(text: text, task: task, seed: seed)
    }
}

extension GraphSearchTask: Codable {
    private enum FlexibleKey: String, CodingKey {
        case id, text, task, expected, weight, split, synthetic
        case requiredTerms, required_terms
        case forbiddenTerms, forbidden_terms
        case expectsJSON, expects_json
        case requiredJSONKeys, required_json_keys
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: FlexibleKey.self)
        id = try c.decode(String.self, forKey: .id)
        text = try c.decodeIfPresent(String.self, forKey: .text)
        task = try c.decodeIfPresent(String.self, forKey: .task)
        requiredTerms = try c.decodeIfPresent([String].self, forKey: .requiredTerms)
            ?? c.decodeIfPresent([String].self, forKey: .required_terms)
            ?? []
        forbiddenTerms = try c.decodeIfPresent([String].self, forKey: .forbiddenTerms)
            ?? c.decodeIfPresent([String].self, forKey: .forbidden_terms)
            ?? []
        expectsJSON = try c.decodeIfPresent(Bool.self, forKey: .expectsJSON)
            ?? c.decodeIfPresent(Bool.self, forKey: .expects_json)
            ?? false
        requiredJSONKeys = try c.decodeIfPresent([String].self, forKey: .requiredJSONKeys)
            ?? c.decodeIfPresent([String].self, forKey: .required_json_keys)
            ?? []
        expected = try c.decodeIfPresent(String.self, forKey: .expected)
        let decodedWeight = try c.decodeIfPresent(Double.self, forKey: .weight) ?? 1.0
        guard decodedWeight.isFinite && decodedWeight > 0 else {
            throw DecodingError.dataCorruptedError(forKey: .weight, in: c, debugDescription: "task weight must be finite and > 0")
        }
        weight = decodedWeight
        split = try c.decodeIfPresent(GraphSearchTaskSplit.self, forKey: .split) ?? .train
        synthetic = try c.decodeIfPresent(Bool.self, forKey: .synthetic) ?? false
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: FlexibleKey.self)
        try c.encode(id, forKey: .id)
        try c.encodeIfPresent(text, forKey: .text)
        try c.encodeIfPresent(task, forKey: .task)
        try c.encode(requiredTerms, forKey: .required_terms)
        try c.encode(forbiddenTerms, forKey: .forbidden_terms)
        try c.encode(expectsJSON, forKey: .expects_json)
        try c.encode(requiredJSONKeys, forKey: .required_json_keys)
        try c.encodeIfPresent(expected, forKey: .expected)
        try c.encode(weight, forKey: .weight)
        try c.encode(split, forKey: .split)
        try c.encode(synthetic, forKey: .synthetic)
    }
}

public struct GraphTaskEvaluation: Codable, Sendable, Equatable {
    public var taskId: String
    public var score: Double
    public var succeeded: Bool
    public var conforms: Bool
    public var tokens = 0
    public var ms = 0
    public var cost = 0.0
    public var modelCalls = 0
    public var failureReasons: [String] = []

    public init(taskId: String, score: Double, succeeded: Bool, conforms: Bool, failureReasons: [String] = []) {
        self.taskId = taskId
        self.score = score
        self.succeeded = succeeded
        self.conforms = conforms
        self.failureReasons = failureReasons
    }
}

public struct GraphMultiTaskScore: Codable, Sendable, Equatable {
    public var meanScore: Double
    public var passRate: Double
    public var totalTokens: Int
    public var totalMs: Int
    public var totalCost: Double
    public var totalModelCalls = 0
    public var taskEvaluations: [GraphTaskEvaluation] = []
    public var failureReasons: [String] = []

    public init(meanScore: Double, passRate: Double, totalTokens: Int = 0, totalMs: Int = 0, totalCost: Double = 0) {
        self.meanScore = meanScore
        self.passRate = passRate
        self.totalTokens = totalTokens
        self.totalMs = totalMs
        self.totalCost = totalCost
    }
}

public struct SearchLedgerEntry: Codable, Sendable, Equatable {
    public var candidateId: String
    public var parentId: String?
    public var generation = 0
    public var mutation: String
    public var signature = ""
    public var score: Double
    public var admitted: Bool
    public var evaluated = true
    public var isWinner = false
    public var reasons: [String] = []
    public var taskScores: [String: Double] = [:]
    public var tokens = 0
    public var cost = 0.0
    public var ms = 0

    public init(
        candidateId: String,
        mutation: String,
        score: Double,
        admitted: Bool,
        isWinner: Bool = false,
        reasons: [String] = []
    ) {
        self.candidateId = candidateId
        self.mutation = mutation
        self.score = score
        self.admitted = admitted
        self.isWinner = isWinner
        self.reasons = reasons
    }
}

public struct SearchRun: Codable, Sendable, Equatable {
    public var runId: String
    public var kind: SearchKind
    public var domain: String
    public var targetName: String
    public var createdAt: String
    public var winningCandidateId: String
    public var baselineScore = 0.0
    public var winningScore = 0.0
    public var winningGraphYAML: String?
    public var entries: [SearchLedgerEntry] = []
    public var rolloutsUsed = 0
    public var tokensUsed = 0
    public var costUsed = 0.0
    public var elapsedSeconds = 0.0
    public var stopReason = "completed"
    public var taskIds: [String] = []
    public var syntheticEval = false

    public init(
        runId: String,
        kind: SearchKind,
        domain: String,
        targetName: String,
        createdAt: String,
        winningCandidateId: String
    ) {
        self.runId = runId
        self.kind = kind
        self.domain = domain
        self.targetName = targetName
        self.createdAt = createdAt
        self.winningCandidateId = winningCandidateId
    }
}

public struct GraphSearchBudget: Sendable, Equatable {
    public var maxRollouts: Int
    public var maxTokens: Int
    public var maxSeconds: Double
    public var usdMax: Double
    public var maxGenerations: Int
    public var populationSize = 3
    public var candidatesPerGeneration = 4
    public var seed: UInt64
    public var scoreGainEpsilon = 1e-6

    public init(
        maxRollouts: Int = 24,
        maxTokens: Int = 20_000,
        maxSeconds: Double = 120,
        usdMax: Double = 0.50,
        maxGenerations: Int = 4,
        seed: UInt64 = 42
    ) {
        self.maxRollouts = maxRollouts
        self.maxTokens = maxTokens
        self.maxSeconds = maxSeconds
        self.usdMax = usdMax
        self.maxGenerations = maxGenerations
        self.seed = seed
    }

    public func validate() throws(BasaltError) -> GraphSearchBudget {
        guard maxRollouts >= 1 else {
            throw .invalidRequestStructure(details: "compose search: max_rollouts must be >= 1")
        }
        guard maxTokens >= 1 else {
            throw .invalidRequestStructure(details: "compose search: max_tokens must be >= 1")
        }
        guard maxSeconds.isFinite && maxSeconds > 0 else {
            throw .invalidRequestStructure(details: "compose search: max_seconds must be > 0")
        }
        guard usdMax.isFinite && usdMax >= 0 else {
            throw .invalidRequestStructure(details: "compose search: usd_max must be >= 0")
        }
        guard maxGenerations >= 1, populationSize >= 1, candidatesPerGeneration >= 1 else {
            throw .invalidRequestStructure(details: "compose search: generations, population_size, and candidates_per_generation must be >= 1")
        }
        guard scoreGainEpsilon.isFinite && scoreGainEpsilon >= 0 else {
            throw .invalidRequestStructure(details: "compose search: score_gain_epsilon must be >= 0")
        }
        return self
    }
}

extension GraphSearchBudget: Codable {
    private enum FlexibleKey: String, CodingKey {
        case seed
        case maxRollouts, max_rollouts
        case maxTokens, max_tokens
        case maxSeconds, max_seconds
        case usdMax, usd_max
        case maxGenerations, max_generations
        case populationSize, population_size
        case candidatesPerGeneration, candidates_per_generation
        case scoreGainEpsilon, score_gain_epsilon
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: FlexibleKey.self)
        let d = GraphSearchBudget()
        maxRollouts = try c.decodeIfPresent(Int.self, forKey: .maxRollouts) ?? c.decodeIfPresent(Int.self, forKey: .max_rollouts) ?? d.maxRollouts
        maxTokens = try c.decodeIfPresent(Int.self, forKey: .maxTokens) ?? c.decodeIfPresent(Int.self, forKey: .max_tokens) ?? d.maxTokens
        maxSeconds = try c.decodeIfPresent(Double.self, forKey: .maxSeconds) ?? c.decodeIfPresent(Double.self, forKey: .max_seconds) ?? d.maxSeconds
        usdMax = try c.decodeIfPresent(Double.self, forKey: .usdMax) ?? c.decodeIfPresent(Double.self, forKey: .usd_max) ?? d.usdMax
        maxGenerations = try c.decodeIfPresent(Int.self, forKey: .maxGenerations) ?? c.decodeIfPresent(Int.self, forKey: .max_generations) ?? d.maxGenerations
        populationSize = try c.decodeIfPresent(Int.self, forKey: .populationSize) ?? c.decodeIfPresent(Int.self, forKey: .population_size) ?? d.populationSize
        candidatesPerGeneration = try c.decodeIfPresent(Int.self, forKey: .candidatesPerGeneration) ?? c.decodeIfPresent(Int.self, forKey: .candidates_per_generation) ?? d.candidatesPerGeneration
        seed = try c.decodeIfPresent(UInt64.self, forKey: .seed) ?? d.seed
        scoreGainEpsilon = try c.decodeIfPresent(Double.self, forKey: .scoreGainEpsilon) ?? c.decodeIfPresent(Double.self, forKey: .score_gain_epsilon) ?? d.scoreGainEpsilon
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: FlexibleKey.self)
        try c.encode(maxRollouts, forKey: .max_rollouts)
        try c.encode(maxTokens, forKey: .max_tokens)
        try c.encode(maxSeconds, forKey: .max_seconds)
        try c.encode(usdMax, forKey: .usd_max)
        try c.encode(maxGenerations, forKey: .max_generations)
        try c.encode(populationSize, forKey: .population_size)
        try c.encode(candidatesPerGeneration, forKey: .candidates_per_generation)
        try c.encode(seed, forKey: .seed)
        try c.encode(scoreGainEpsilon, forKey: .score_gain_epsilon)
    }
}

public struct GraphSearchCandidate: Sendable, Equatable {
    public let id: String
    public let parentId: String?
    public let generation: Int
    public let mutation: String
    public let signature: String
    public let graph: ComposeGraphSpec

    public init(
        id: String,
        parentId: String?,
        generation: Int,
        mutation: String,
        signature: String,
        graph: ComposeGraphSpec
    ) {
        self.id = id
        self.parentId = parentId
        self.generation = generation
        self.mutation = mutation
        self.signature = signature
        self.graph = graph
    }
}

public struct GraphFrontierItem: Sendable, Equatable {
    public let candidate: GraphSearchCandidate
    public let score: GraphMultiTaskScore
}

public struct GraphSearchState: Sendable, Equatable {
    public let runId: String
    public let domain: String
    public let graphName: String
    public let baseSpec: ComposeSpec
    public let budget: GraphSearchBudget
    public let tasks: [GraphSearchTask]
    public let taskWeights: [String: Double]
    public var avoidedSignatures: Set<String> = []
    public internal(set) var frontier: [GraphFrontierItem] = []
    public internal(set) var entries: [SearchLedgerEntry] = []
    public internal(set) var seenSignatures: Set<String> = []
    public internal(set) var bestCandidateId = "baseline"
    public internal(set) var bestGraph: ComposeGraphSpec
    public internal(set) var bestScore: GraphMultiTaskScore?
    public internal(set) var baselineScore: GraphMultiTaskScore?
    public internal(set) var rolloutsUsed = 0
    public internal(set) var tokensUsed = 0
    public internal(set) var costUsed = 0.0
    public internal(set) var nextCandidateIndex = 1
    public internal(set) var stopReason = "completed"

    public init(
        runId: String,
        domain: String,
        graphName: String,
        baseSpec: ComposeSpec,
        budget: GraphSearchBudget,
        tasks: [GraphSearchTask]
    ) {
        let initialGraph = baseSpec.graphs[graphName] ?? ComposeGraphSpec(steps: [], output: "")
        self.runId = runId
        self.domain = domain
        self.graphName = graphName
        self.baseSpec = baseSpec
        self.bestGraph = initialGraph
        self.budget = budget
        self.tasks = tasks
        self.taskWeights = Dictionary(tasks.map { ($0.id, $0.weight) }) { first, _ in first }
        self.seenSignatures = [ComposeGraphMutator.signature(of: initialGraph)]
    }
}

extension ComposeSpec {
    public var searchRetainedModels: Set<String> {
        graphReferencedModels
            .union(benchmarkModels)
            .union(adapterBaseModels)
            .union(v22ReferencedModels)
    }
}
