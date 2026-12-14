import Foundation

public struct RewardHeadConfig: Sendable, Equatable, Codable {
    public var pairsPath: String
    public var hiddenDim: Int?
    public var iterations: Int = 50
    public var learningRate: Float = 1e-3
    public var batchSize: Int = 4
    public var maxSeqLen: Int = 1024
    public var weightDecay: Float = 0.01
    public var maxGradNorm: Float = 1.0
    public var seed: UInt64 = 42
    public var output: String?

    public init(
        pairsPath: String,
        hiddenDim: Int? = nil,
        iterations: Int = 50,
        learningRate: Float = 1e-3,
        batchSize: Int = 4,
        maxSeqLen: Int = 1024
    ) {
        self.pairsPath = pairsPath
        self.hiddenDim = hiddenDim
        self.iterations = iterations
        self.learningRate = learningRate
        self.batchSize = batchSize
        self.maxSeqLen = maxSeqLen
    }

    public func validate(prefix: String = "rm") throws(BasaltError) {
        guard !pairsPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "\(prefix): pairsPath cannot be empty")
        }
        if let hiddenDim {
            try ConfigBounds.requireInt(hiddenDim, in: 1 ... 16_384, name: "hiddenDim", prefix: prefix)
        }
        try ConfigBounds.requireInt(iterations, in: 1 ... 10_000, name: "iterations", prefix: prefix)
        try ConfigBounds.requirePositive(learningRate, max: 1, name: "learningRate", prefix: prefix)
        try ConfigBounds.requireInt(batchSize, in: 1 ... 64, name: "batchSize", prefix: prefix)
        try ConfigBounds.requireInt(maxSeqLen, in: 16 ... 32_768, name: "maxSeqLen", prefix: prefix)
        try ConfigBounds.requireNonNegative(weightDecay, max: Float.greatestFiniteMagnitude, name: "weightDecay", prefix: prefix)
        try ConfigBounds.requirePositive(maxGradNorm, max: Float.greatestFiniteMagnitude, name: "maxGradNorm", prefix: prefix)
    }
}

public struct RewardHeadReport: Sendable, Equatable, Codable {
    public var losses: [Float] = []
    public var accuracyBefore: Float = 0
    public var accuracyAfter: Float = 0
    public var meanMarginBefore: Float = 0
    public var meanMarginAfter: Float = 0
    public var outputPath: String = ""

    public init(outputPath: String = "") {
        self.outputPath = outputPath
    }
}

public struct PPOConfig: Sendable, Equatable, Codable {
    public var promptsPath: String?
    public var rewardPairsPath: String?
    public var rewardHeadPath: String?
    public var rewardHiddenDim: Int?
    public var rewardIterations: Int = 50
    public var rewardLearningRate: Float = 1e-3
    public var ptxDatasetPath: String?
    public var ptxWeight: Float = 0.0
    public var betaKL: Float = 0.04
    public var clipEpsilon: Float = 0.2
    public var valueClipEpsilon: Float?
    public var valueLossCoeff: Float = 0.5
    public var gaeGamma: Float = 1.0
    public var gaeLambda: Float = 0.95
    public var rolloutsPerRound: Int = 4
    public var rounds: Int = 8
    public var ppoEpochs: Int = 2
    public var maxTokens: Int = 64
    public var maxSeqLen: Int = 1024
    public var temperature: Float = 0.7
    public var rank: Int = 16
    public var layers: [Int]?
    public var method: AdapterMethod?
    public var optimizer: TrainingOptimizerKind = .adamw
    public var optimizerOptions: TrainingOptimizerOptions?
    public var learningRate: Float = 5e-5
    public var valueLearningRate: Float = 1e-3
    public var maxGradNorm: Float = 1.0
    public var weightDecay: Float = 0.01
    public var tasks: TrainingTasks = .arithmetic(count: 8, seed: 42)
    public var gate: GateRequest?
    public var applyOverlay: Bool = false
    public var output: String?
    public var seed: UInt64 = 42

    public var effectiveMethod: AdapterMethod { method ?? .lora(rank: rank) }
    public var effectiveOptimizerOptions: TrainingOptimizerOptions {
        var resolved = optimizerOptions ?? TrainingOptimizerOptions(kind: optimizer, weightDecay: weightDecay)
        resolved.kind = optimizer
        resolved.weightDecay = weightDecay
        return resolved
    }

    public init(
        rewardPairsPath: String? = nil,
        rewardHeadPath: String? = nil,
        betaKL: Float = 0.04,
        rounds: Int = 8,
        learningRate: Float = 5e-5,
        seed: UInt64 = 42
    ) {
        self.rewardPairsPath = rewardPairsPath
        self.rewardHeadPath = rewardHeadPath
        self.betaKL = betaKL
        self.rounds = rounds
        self.learningRate = learningRate
        self.seed = seed
    }

    public func validate(prefix: String = "ppo") throws(BasaltError) {
        let hasPairs = !(rewardPairsPath?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true)
        let hasHead = !(rewardHeadPath?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true)
        guard hasPairs || hasHead else {
            throw .invalidRequestStructure(details: "\(prefix): provide either rewardPairsPath or rewardHeadPath")
        }
        guard !(hasPairs && hasHead) else {
            throw .invalidRequestStructure(details: "\(prefix): provide either rewardPairsPath or rewardHeadPath, not both")
        }
        try validateHyperparameters(prefix: prefix)
        try effectiveMethod.validate(prefix: prefix)
        try effectiveOptimizerOptions.validateAdapterCompatible(prefix: prefix)
    }

    private func validateHyperparameters(prefix: String) throws(BasaltError) {
        if let rewardHiddenDim {
            try ConfigBounds.requireInt(rewardHiddenDim, in: 1 ... 16_384, name: "rewardHiddenDim", prefix: prefix)
        }
        try ConfigBounds.requireInt(rewardIterations, in: 1 ... 10_000, name: "rewardIterations", prefix: prefix)
        try ConfigBounds.requirePositive(rewardLearningRate, max: 1, name: "rewardLearningRate", prefix: prefix)
        try ConfigBounds.requireNonNegative(ptxWeight, max: 100, name: "ptxWeight", prefix: prefix)
        if ptxWeight > 0 {
            let hasPtx = !(ptxDatasetPath?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true)
            guard hasPtx else {
                throw .invalidRequestStructure(details: "\(prefix): ptxWeight > 0 requires ptxDatasetPath")
            }
        }
        try ConfigBounds.requireNonNegative(betaKL, max: 100, name: "betaKL", prefix: prefix)
        try ConfigBounds.requireOpenUnit(clipEpsilon, name: "clipEpsilon", prefix: prefix)
        if let valueClipEpsilon {
            try ConfigBounds.requireOpenUnit(valueClipEpsilon, name: "valueClipEpsilon", prefix: prefix)
        }
        try ConfigBounds.requireNonNegative(valueLossCoeff, max: 100, name: "valueLossCoeff", prefix: prefix)
        try ConfigBounds.requirePositive(gaeGamma, max: 1, name: "gaeGamma", prefix: prefix)
        try ConfigBounds.requireNonNegative(gaeLambda, max: 1, name: "gaeLambda", prefix: prefix)
        try ConfigBounds.requireInt(rolloutsPerRound, in: 1 ... 64, name: "rolloutsPerRound", prefix: prefix)
        try ConfigBounds.requireInt(rounds, in: 1 ... 10_000, name: "rounds", prefix: prefix)
        try ConfigBounds.requireInt(ppoEpochs, in: 1 ... 16, name: "ppoEpochs", prefix: prefix)
        try ConfigBounds.requireInt(maxTokens, in: 1 ... 4096, name: "maxTokens", prefix: prefix)
        try ConfigBounds.requireInt(maxSeqLen, in: 16 ... 32_768, name: "maxSeqLen", prefix: prefix)
        try ConfigBounds.requirePositive(temperature, max: 2, name: "temperature", prefix: prefix)
        try ConfigBounds.requirePositive(learningRate, max: 1, name: "learningRate", prefix: prefix)
        try ConfigBounds.requirePositive(valueLearningRate, max: 1, name: "valueLearningRate", prefix: prefix)
        try ConfigBounds.requirePositive(maxGradNorm, max: Float.greatestFiniteMagnitude, name: "maxGradNorm", prefix: prefix)
        try ConfigBounds.requireNonNegative(weightDecay, max: Float.greatestFiniteMagnitude, name: "weightDecay", prefix: prefix)
    }
}

public struct PPOReport: Sendable, Equatable, Codable {
    public var losses: [Float] = []
    public var policyLosses: [Float] = []
    public var valueLosses: [Float] = []
    public var ptxLosses: [Float] = []
    public var meanRewards: [Float] = []
    public var meanKL: Float = 0
    public var rewardAccuracyBefore: Float?
    public var rewardAccuracyAfter: Float?
    public var gatePassed: Bool?
    public var outputPath: String = ""

    public init(outputPath: String = "") {
        self.outputPath = outputPath
    }
}

public enum PPOMath {
    public static func bradleyTerryLoss(chosenScore: Float, rejectedScore: Float) -> Float {
        DPOMath.negLogSigmoid(chosenScore - rejectedScore)
    }

    public static func clampedSchulmanKL(logPolicy: Float, logReference: Float) -> Float {
        let diff = Double(logReference - logPolicy)
        guard diff.isFinite else { return 0 }
        let clamped = min(20.0, max(-20.0, diff))
        if abs(clamped) < 1e-5 {
            return Float(max(0.0, 0.5 * clamped * clamped + (clamped * clamped * clamped) / 6.0))
        }
        return Float(max(0.0, Foundation.exp(clamped) - clamped - 1.0))
    }

    public static func shapedTokenRewards(
        reward: Float,
        logPolicies: [Float],
        logReferences: [Float],
        betaKL: Float
    ) -> (rewards: [Float], kls: [Float]) {
        let count = min(logPolicies.count, logReferences.count)
        guard count > 0 else { return ([], []) }
        var rewards: [Float] = []
        var kls: [Float] = []
        rewards.reserveCapacity(count)
        kls.reserveCapacity(count)
        for index in 0 ..< count {
            let kl = clampedSchulmanKL(logPolicy: logPolicies[index], logReference: logReferences[index])
            let terminal = index == count - 1 ? reward : 0
            rewards.append(-betaKL * kl + terminal)
            kls.append(kl)
        }
        return (rewards, kls)
    }

    public static func computeGAE(
        rewards: [Float],
        values: [Float],
        gamma: Float,
        lambda: Float
    ) -> (advantages: [Float], returns: [Float]) {
        let count = min(rewards.count, values.count)
        guard count > 0 else { return ([], []) }
        var advantages = Array(repeating: Float(0), count: count)
        var returns = Array(repeating: Float(0), count: count)
        var gae: Float = 0
        for index in stride(from: count - 1, through: 0, by: -1) {
            let nextValue = index + 1 < count ? values[index + 1] : 0
            let delta = rewards[index] + gamma * nextValue - values[index]
            gae = delta + gamma * lambda * gae
            advantages[index] = gae
            returns[index] = gae + values[index]
        }
        return (advantages, returns)
    }

    public static func whiten(_ values: [Float], eps: Float = 1e-6) -> [Float] {
        guard !values.isEmpty else { return [] }
        guard values.count >= 2, values.allSatisfy(\.isFinite) else {
            return Array(repeating: Float(0), count: values.count)
        }
        let count = Float(values.count)
        let mean = values.reduce(Float(0), +) / count
        let variance = values.reduce(Float(0)) { acc, value in
            let diff = value - mean
            return acc + diff * diff
        } / count
        let std = variance.isFinite && variance >= 0 ? variance.squareRoot() : 0
        let denom = std + max(eps, 1e-12)
        return values.map { ($0 - mean) / denom }
    }

    public static func valueLoss(
        predicted: [Float],
        returns: [Float],
        oldValues: [Float]? = nil,
        clipRange: Float? = nil
    ) -> Float {
        let count = min(predicted.count, returns.count)
        guard count > 0 else { return 0 }
        var sum: Float = 0
        for index in 0 ..< count {
            let diff = predicted[index] - returns[index]
            let unclipped = diff * diff
            if let oldValues, let clipRange, index < oldValues.count {
                let clippedPred = min(oldValues[index] + clipRange, max(oldValues[index] - clipRange, predicted[index]))
                let clippedDiff = clippedPred - returns[index]
                sum += max(unclipped, clippedDiff * clippedDiff)
            } else {
                sum += unclipped
            }
        }
        return 0.5 * sum / Float(count)
    }

    public static func validatedSchulmanKL(logPolicy: Float, logReference: Float) throws(BasaltError) -> Float {
        guard logPolicy.isFinite, logReference.isFinite else {
            throw .inferenceError("ppo: non-finite log probability in KL calculation")
        }
        let diff = Double(logReference) - Double(logPolicy)
        let clamped = min(20.0, max(-20.0, diff))
        if abs(clamped) < 1e-5 {
            return Float(max(0.0, 0.5 * clamped * clamped + (clamped * clamped * clamped) / 6.0))
        }
        return Float(max(0.0, Foundation.exp(clamped) - clamped - 1.0))
    }

    public static func validatedShapedTokenRewards(
        reward: Float,
        logPolicies: [Float],
        logReferences: [Float],
        betaKL: Float
    ) throws(BasaltError) -> (rewards: [Float], kls: [Float]) {
        guard reward.isFinite, betaKL.isFinite else {
            throw .inferenceError("ppo: non-finite reward or betaKL in reward shaping")
        }
        guard logPolicies.count == logReferences.count else {
            throw .inferenceError("ppo: policy and reference log-prob sequence lengths differ")
        }
        let count = logPolicies.count
        guard count > 0 else { return ([], []) }
        var rewards: [Float] = []
        var kls: [Float] = []
        rewards.reserveCapacity(count)
        kls.reserveCapacity(count)
        for index in 0 ..< count {
            let kl = try validatedSchulmanKL(logPolicy: logPolicies[index], logReference: logReferences[index])
            let terminal = index == count - 1 ? reward : 0
            let shaped = -betaKL * kl + terminal
            guard shaped.isFinite else {
                throw .inferenceError("ppo: shaped token reward became non-finite")
            }
            rewards.append(shaped)
            kls.append(kl)
        }
        return (rewards, kls)
    }

    public static func validatedComputeGAE(
        rewards: [Float],
        values: [Float],
        gamma: Float,
        lambda: Float
    ) throws(BasaltError) -> (advantages: [Float], returns: [Float]) {
        guard gamma.isFinite, lambda.isFinite else {
            throw .inferenceError("ppo: non-finite discount parameters in GAE")
        }
        guard rewards.count == values.count else {
            throw .inferenceError("ppo: reward and value sequence lengths differ in GAE")
        }
        guard rewards.allSatisfy(\.isFinite), values.allSatisfy(\.isFinite) else {
            throw .inferenceError("ppo: non-finite reward or value estimate in GAE")
        }
        let count = rewards.count
        guard count > 0 else { return ([], []) }
        var advantages = Array(repeating: Float(0), count: count)
        var returns = Array(repeating: Float(0), count: count)
        var gae: Float = 0
        for index in stride(from: count - 1, through: 0, by: -1) {
            let nextValue = index + 1 < count ? values[index + 1] : 0
            let delta = rewards[index] + gamma * nextValue - values[index]
            gae = delta + gamma * lambda * gae
            let ret = gae + values[index]
            guard gae.isFinite, ret.isFinite else {
                throw .inferenceError("ppo: GAE advantage or return overflowed to non-finite")
            }
            advantages[index] = gae
            returns[index] = ret
        }
        return (advantages, returns)
    }

    public static func validatedWhiten(_ values: [Float], eps: Float = 1e-6) throws(BasaltError) -> [Float] {
        guard values.allSatisfy(\.isFinite) else {
            throw .inferenceError("ppo: non-finite advantage in whitening")
        }
        guard !values.isEmpty else { return [] }
        guard values.count >= 2 else {
            return Array(repeating: Float(0), count: values.count)
        }
        let count = Double(values.count)
        let mean = values.reduce(0.0) { $0 + Double($1) } / count
        let variance = values.reduce(0.0) { acc, value in
            let diff = Double(value) - mean
            return acc + diff * diff
        } / count
        guard mean.isFinite, variance.isFinite, variance >= 0 else {
            throw .inferenceError("ppo: advantage whitening variance became non-finite")
        }
        let denom = variance.squareRoot() + Double(max(eps, 1e-12))
        return values.map { Float((Double($0) - mean) / denom) }
    }
}
