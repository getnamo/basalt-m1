import Foundation

public struct EvolveEscalationTrigger: Sendable, Codable, Equatable {
    public var minDeltaQ: Double = 0.01
    public var plateauAttempts: Int = 3

    public init(minDeltaQ: Double = 0.01, plateauAttempts: Int = 3) {
        self.minDeltaQ = minDeltaQ
        self.plateauAttempts = plateauAttempts
    }

    public func validate() throws(BasaltError) {
        guard minDeltaQ.isFinite, minDeltaQ >= 0 else {
            throw .invalidRequestStructure(details: "evolve escalation: minDeltaQ must be finite and non-negative")
        }
        guard plateauAttempts >= 1 else {
            throw .invalidRequestStructure(details: "evolve escalation: plateauAttempts must be at least 1")
        }
    }

    public func isPlateaued(scoreHistory: [Double]) throws(BasaltError) -> Bool {
        try validate()
        guard scoreHistory.allSatisfy(\.isFinite) else {
            throw .invalidRequestStructure(details: "evolve escalation: scoreHistory contains non-finite values")
        }
        guard scoreHistory.count > plateauAttempts else { return false }
        var best = scoreHistory[0]
        var stalled = 0
        for score in scoreHistory.dropFirst() {
            if score - best >= minDeltaQ {
                best = score
                stalled = 0
            } else {
                best = max(best, score)
                stalled += 1
            }
        }
        return stalled >= plateauAttempts
    }
}

public struct EvolveL2PlanConfig: Sendable, Codable, Equatable {
    public static let defaultScales: [Float] = [1.0, 2.0, 4.0]

    public var heldOutPrompts: [String]
    public var protectedPrompts: [String] = []
    public var scales: [Float] = EvolveL2PlanConfig.defaultScales
    public var layers: [Int]?
    public var topHeads: Int = 0
    public var maxKL: Float = 0.5
    public var maxPerplexityRise: Float = 0.25
    public var maxAntiSteeringRate: Float? = 0.25
    public var nullspaceMaxRank: Int?
    public var maxContrastPairs: Int = 16

    public init(
        heldOutPrompts: [String],
        protectedPrompts: [String] = [],
        scales: [Float] = EvolveL2PlanConfig.defaultScales,
        maxKL: Float = 0.5,
        maxPerplexityRise: Float = 0.25,
        maxAntiSteeringRate: Float? = 0.25
    ) {
        self.heldOutPrompts = heldOutPrompts
        self.protectedPrompts = protectedPrompts
        self.scales = scales
        self.maxKL = maxKL
        self.maxPerplexityRise = maxPerplexityRise
        self.maxAntiSteeringRate = maxAntiSteeringRate
    }

    public func validate() throws(BasaltError) {
        guard ContrastRequest.heldOutPrompts.contains(heldOutPrompts.count),
              heldOutPrompts.allSatisfy({ !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }) else {
            throw .invalidRequestStructure(details: "evolve L2: heldOutPrompts must hold \(ContrastRequest.heldOutPrompts) non-empty prompts")
        }
        guard protectedPrompts.count <= ContrastRequest.classPrompts.upperBound else {
            throw .invalidRequestStructure(details: "evolve L2: protectedPrompts exceeds \(ContrastRequest.classPrompts.upperBound)")
        }
        guard ContrastRequest.scaleCount.contains(scales.count), scales.allSatisfy({ $0.isFinite && $0 != 0 }) else {
            throw .invalidRequestStructure(details: "evolve L2: scales must hold \(ContrastRequest.scaleCount) finite non-zero values")
        }
        guard maxKL.isFinite, maxKL >= 0, maxPerplexityRise.isFinite, maxPerplexityRise >= 0 else {
            throw .invalidRequestStructure(details: "evolve L2: maxKL and maxPerplexityRise must be finite and non-negative")
        }
        if let maxAnti = maxAntiSteeringRate, !maxAnti.isFinite || !(0 ... 1).contains(maxAnti) {
            throw .invalidRequestStructure(details: "evolve L2: maxAntiSteeringRate must be in 0...1")
        }
        guard ContrastRequest.classPrompts.contains(maxContrastPairs) else {
            throw .invalidRequestStructure(details: "evolve L2: maxContrastPairs must be in \(ContrastRequest.classPrompts)")
        }
        guard topHeads >= 0 else {
            throw .invalidRequestStructure(details: "evolve L2: topHeads must be non-negative")
        }
    }
}

public struct EvolveL3PlanConfig: Sendable, Codable, Equatable {
    public var beta: Float = 0.1
    public var iterations: Int = 20
    public var learningRate: Float = 5e-5
    public var batchSize: Int = 2
    public var maxSeqLen: Int = 512
    public var rank: Int = 8
    public var layers: [Int]?
    public var seed: UInt64 = 42
    public var maxSharpeningTax: Float = 0.8
    public var minEntropy: Float = 0.05
    public var heldOutPrompts: [String]
    public var maxKL: Float = 0.5
    public var maxPerplexityRise: Float = 0.25

    public init(
        heldOutPrompts: [String],
        beta: Float = 0.1,
        iterations: Int = 20,
        learningRate: Float = 5e-5,
        rank: Int = 8,
        seed: UInt64 = 42
    ) {
        self.heldOutPrompts = heldOutPrompts
        self.beta = beta
        self.iterations = iterations
        self.learningRate = learningRate
        self.rank = rank
        self.seed = seed
    }

    public func validate() throws(BasaltError) {
        guard !heldOutPrompts.isEmpty,
              heldOutPrompts.allSatisfy({ !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }) else {
            throw .invalidRequestStructure(details: "evolve L3: heldOutPrompts must be non-empty")
        }
        guard maxKL.isFinite, maxKL >= 0, maxPerplexityRise.isFinite, maxPerplexityRise >= 0 else {
            throw .invalidRequestStructure(details: "evolve L3: maxKL and maxPerplexityRise must be finite and non-negative")
        }
    }
}

public struct EvolveEscalationProvenance: Sendable, Codable, Equatable {
    public enum Level: String, Sendable, Codable, Equatable, CaseIterable {
        case l2Steering = "l2_steering"
        case l3DPOAdapter = "l3_dpo_adapter"
    }

    public var level: Level
    public var pairCount: Int
    public var pairsDigestSHA256: String
    public var sourceCaseIDs: [String]
    public var artifactPath: String
    public var modelFingerprint: String?
    public var gatePassed: Bool
    public var rollbackPerformed: Bool

    public init(
        level: Level,
        pairCount: Int,
        pairsDigestSHA256: String,
        sourceCaseIDs: [String],
        artifactPath: String,
        gatePassed: Bool
    ) {
        self.level = level
        self.pairCount = pairCount
        self.pairsDigestSHA256 = pairsDigestSHA256
        self.sourceCaseIDs = sourceCaseIDs
        self.artifactPath = artifactPath
        self.modelFingerprint = nil
        self.gatePassed = gatePassed
        self.rollbackPerformed = false
    }

    public func writeOwnerOnly(to url: URL) throws(BasaltError) {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .prettyPrinted]
        let data: Data
        do {
            data = try encoder.encode(self)
        } catch {
            throw .inferenceError("evolve escalation: failed to encode provenance: \(error.localizedDescription)")
        }
        try QuantQualityReferenceIO.writeOwnerOnly(data, to: url)
    }

    public static func load(from url: URL) throws(BasaltError) -> EvolveEscalationProvenance {
        let data = try QuantQualityReferenceIO.readRegularFile(at: url, label: "evolve provenance")
        do {
            return try JSONDecoder().decode(EvolveEscalationProvenance.self, from: data)
        } catch {
            throw .invalidRequestStructure(details: "evolve provenance JSON is invalid: \(error.localizedDescription)")
        }
    }
}

public enum EvolveEscalationPlanner {
    public static func contrastPrompts(
        from pairs: [EvolveExtractedPair],
        maxPairs: Int
    ) throws(BasaltError) -> (positive: [String], negative: [String]) {
        guard ContrastRequest.classPrompts.contains(maxPairs) else {
            throw .invalidRequestStructure(details: "evolve L2: maxPairs must be in \(ContrastRequest.classPrompts)")
        }
        let slice = Array(pairs.prefix(maxPairs))
        guard ContrastRequest.classPrompts.contains(slice.count) else {
            throw .invalidRequestStructure(
                details: "evolve L2: need at least \(ContrastRequest.classPrompts.lowerBound) campaign pairs, got \(slice.count)"
            )
        }
        let positive = slice.map { "\($0.prompt)\n\($0.chosen)" }
        let negative = slice.map { "\($0.prompt)\n\($0.rejected)" }
        return (positive: positive, negative: negative)
    }

    public static func contrastRequest(
        from pairs: [EvolveExtractedPair],
        config: EvolveL2PlanConfig
    ) throws(BasaltError) -> ContrastRequest {
        try config.validate()
        let prompts = try contrastPrompts(from: pairs, maxPairs: config.maxContrastPairs)
        var request = ContrastRequest(
            positive: prompts.positive,
            negative: prompts.negative,
            heldOut: config.heldOutPrompts,
            layers: config.layers
        )
        request.topHeads = config.topHeads
        request.scales = config.scales
        request.protectedPrompts = config.protectedPrompts
        request.nullspaceMaxRank = config.nullspaceMaxRank
        return request
    }

    public static func selectBestScale(
        from report: ContrastReport,
        maxKL: Float,
        maxAntiSteeringRate: Float?
    ) -> Float? {
        let eligible = report.trials.filter { trial in
            guard trial.scale.isFinite, trial.scale != 0,
                  trial.klDivergence.isFinite, trial.projectionShift.isFinite,
                  trial.antiSteeringRate.isFinite else {
                return false
            }
            guard trial.klDivergence <= maxKL else { return false }
            if let limit = maxAntiSteeringRate, trial.antiSteeringRate > limit {
                return false
            }
            return true
        }
        return eligible.max { lhs, rhs in
            if lhs.projectionShift != rhs.projectionShift {
                return lhs.projectionShift < rhs.projectionShift
            }
            return lhs.klDivergence > rhs.klDivergence
        }?.scale
    }

    public static func steeringCommit(
        report: ContrastReport,
        positivePrompts: [String],
        negativePrompts: [String],
        scale: Float,
        config: EvolveL2PlanConfig
    ) -> SteeringCommit {
        let gate = GateRequest(
            heldOut: config.heldOutPrompts,
            maxKL: config.maxKL,
            maxPerplexityRise: config.maxPerplexityRise
        )
        var commit = SteeringCommit(
            layer: report.bestLayer,
            direction: report.direction,
            scale: scale,
            gate: gate
        )
        commit.positive = positivePrompts
        commit.negative = negativePrompts
        commit.protectedPrompts = config.protectedPrompts
        commit.nullspaceMaxRank = config.nullspaceMaxRank
        commit.maxAntiSteeringRate = config.maxAntiSteeringRate
        return commit
    }

    public static func offlineDPOConfig(
        pairsPath: String,
        outputDirectory: String,
        config: EvolveL3PlanConfig
    ) throws(BasaltError) -> OfflineDPOConfig {
        try config.validate()
        var dpo = OfflineDPOConfig(
            pairsPath: pairsPath,
            beta: config.beta,
            iterations: config.iterations,
            learningRate: config.learningRate,
            batchSize: config.batchSize,
            maxSeqLen: config.maxSeqLen
        )
        dpo.rank = config.rank
        dpo.layers = config.layers
        dpo.seed = config.seed
        dpo.maxSharpeningTax = config.maxSharpeningTax
        dpo.minEntropy = config.minEntropy
        dpo.output = outputDirectory
        dpo.gate = GateRequest(
            heldOut: config.heldOutPrompts,
            maxKL: config.maxKL,
            maxPerplexityRise: config.maxPerplexityRise
        )
        try dpo.validate(prefix: "evolve L3 dpo")
        return dpo
    }
}
