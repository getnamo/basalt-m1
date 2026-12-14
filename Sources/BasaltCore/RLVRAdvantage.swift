import Foundation

public enum GRPOAdvantageEstimator: String, Sendable, Equatable, Codable, CaseIterable {
    case grpo
    case rloo
    case gdpo
}

public struct RLVRRewardChannel: Sendable, Equatable, Codable {
    public var name: String
    public var value: Float
    public var weight: Float

    public init(name: String, value: Float, weight: Float = 1.0) {
        self.name = name
        self.value = value
        self.weight = weight
    }
}

public struct RLVRScore: Sendable, Equatable, Codable {
    public var scalar: Float
    public var channels: [RLVRRewardChannel]
    public var passed: Bool

    public init(scalar: Float, channels: [RLVRRewardChannel] = [], passed: Bool? = nil) {
        self.scalar = scalar
        self.channels = channels
        self.passed = passed ?? (scalar > 0)
    }
}

public enum RLVRAdvantageMath {
    public static func rloo(rewards: [Float], eps: Float = 1e-6) -> [Float] {
        guard rewards.count >= 2, rewards.allSatisfy(\.isFinite) else {
            return Array(repeating: Float(0), count: rewards.count)
        }
        guard let minVal = rewards.min(), let maxVal = rewards.max(),
              Double(maxVal) - Double(minVal) >= Double(max(eps, 1e-12)) else {
            return Array(repeating: Float(0), count: rewards.count)
        }
        let g = Double(rewards.count)
        let mean = rewards.reduce(0.0) { $0 + Double($1) } / g
        let scale = g / (g - 1.0)
        return rewards.map { Float(scale * (Double($0) - mean)) }
    }

    public static func gdpo(channelMatrix: [[Float]], weights: [Float], eps: Float = 1e-6) -> [Float] {
        guard !channelMatrix.isEmpty,
              let groupSize = channelMatrix.first?.count,
              groupSize >= 2,
              channelMatrix.count == weights.count,
              channelMatrix.allSatisfy({ $0.count == groupSize }),
              weights.allSatisfy({ $0.isFinite && $0 >= 0 }) else {
            return Array(repeating: Float(0), count: channelMatrix.first?.count ?? 0)
        }
        var combined = Array(repeating: 0.0, count: groupSize)
        for (channelIndex, weight) in weights.enumerated() where weight > 0 {
            let normalized = GRPOAdvantage.normalize(rewards: channelMatrix[channelIndex], eps: eps)
            for rolloutIndex in 0 ..< groupSize {
                combined[rolloutIndex] += Double(weight) * Double(normalized[rolloutIndex])
            }
        }
        return normalizeDouble(combined, eps: eps)
    }

    private static func normalizeDouble(_ values: [Double], eps: Float) -> [Float] {
        guard !values.isEmpty, values.allSatisfy(\.isFinite) else {
            return Array(repeating: Float(0), count: values.count)
        }
        let count = Double(values.count)
        let mean = values.reduce(0.0, +) / count
        let variance = values.reduce(0.0) { acc, value in
            let diff = value - mean
            return acc + diff * diff
        } / count
        let std = variance.squareRoot()
        let floor = Double(max(eps, 1e-12))
        guard std.isFinite, std >= floor else {
            return Array(repeating: Float(0), count: values.count)
        }
        return values.map { Float(($0 - mean) / std) }
    }

    public static func compute(
        estimator: GRPOAdvantageEstimator,
        scores: [RLVRScore],
        lengths: [Int],
        overlongMax: Int,
        overlongCache: Int,
        eps: Float = 1e-6
    ) -> (advantages: [Float], effectiveRewards: [Float]) {
        guard !scores.isEmpty else { return ([], []) }
        let penalties = overlongPenalties(count: scores.count, lengths: lengths, maxLength: overlongMax, cacheLength: overlongCache)
        let effectiveRewards = zip(scores, penalties).map { $0.scalar + $1 }
        switch estimator {
        case .grpo:
            return (GRPOAdvantage.normalize(rewards: effectiveRewards, eps: eps), effectiveRewards)
        case .rloo:
            return (rloo(rewards: effectiveRewards, eps: eps), effectiveRewards)
        case .gdpo:
            let built = resolveGDPOChannels(scores: scores, penalties: penalties, includeLength: overlongCache > 0 && overlongMax > 0)
            return (gdpo(channelMatrix: built.matrix, weights: built.weights, eps: eps), effectiveRewards)
        }
    }

    private static func overlongPenalties(count: Int, lengths: [Int], maxLength: Int, cacheLength: Int) -> [Float] {
        guard cacheLength > 0, maxLength > 0, lengths.count == count else {
            return Array(repeating: Float(0), count: count)
        }
        return lengths.map { GRPOAdvantage.overlongPenalty(length: $0, maxLength: maxLength, cacheLength: cacheLength) }
    }

    package static func resolveGDPOChannels(
        scores: [RLVRScore],
        penalties: [Float],
        includeLength: Bool
    ) -> (names: [String], matrix: [[Float]], weights: [Float]) {
        var names: [String] = []
        var indexByName: [String: Int] = [:]
        var weights: [Float] = []
        let resolved: [[RLVRRewardChannel]] = scores.map { score in
            score.channels.isEmpty ? [RLVRRewardChannel(name: "correctness", value: score.scalar, weight: 1.0)] : score.channels
        }
        for list in resolved {
            for channel in list {
                if let idx = indexByName[channel.name] {
                    if weights[idx] <= 0 && channel.weight > 0 { weights[idx] = channel.weight }
                } else {
                    indexByName[channel.name] = names.count
                    names.append(channel.name)
                    weights.append(max(Float(0), channel.weight))
                }
            }
        }
        var matrix = Array(repeating: Array(repeating: Float(0), count: scores.count), count: names.count)
        for (rolloutIdx, list) in resolved.enumerated() {
            for channel in list {
                if let chIdx = indexByName[channel.name] {
                    matrix[chIdx][rolloutIdx] = channel.value
                }
            }
        }
        if includeLength {
            let lengthName = indexByName["length"] == nil ? "length" : "__dapo_length"
            names.append(lengthName)
            matrix.append(penalties)
            weights.append(1.0)
        }
        return (names, matrix, weights)
    }
}

public struct DynamicPromptPool: Sendable, Equatable {
    public struct Draw: Sendable, Equatable {
        public let round: Int
        public let taskIndex: Int
        public let attempt: Int

        public init(round: Int, taskIndex: Int, attempt: Int) {
            self.round = round
            self.taskIndex = taskIndex
            self.attempt = attempt
        }
    }

    public struct Options: Sendable, Equatable {
        public var targetActiveGroupsPerRound: Int?
        public var maxDynamicResampleAttempts: Int
        public var samePromptRetries: Int
        public var dynamicSampling: Bool
        public var seed: UInt64

        public init(
            targetActiveGroupsPerRound: Int? = nil,
            maxDynamicResampleAttempts: Int = 3,
            samePromptRetries: Int = 1,
            dynamicSampling: Bool = false,
            seed: UInt64 = 42
        ) {
            self.targetActiveGroupsPerRound = targetActiveGroupsPerRound
            self.maxDynamicResampleAttempts = maxDynamicResampleAttempts
            self.samePromptRetries = samePromptRetries
            self.dynamicSampling = dynamicSampling
            self.seed = seed
        }
    }

    public let taskCount: Int
    public let rounds: Int
    public let targetActiveGroupsPerRound: Int
    public let maxPromptDrawsPerRound: Int
    public let maxDynamicResampleAttempts: Int
    public let samePromptRetries: Int
    public let dynamicSampling: Bool
    public let seed: UInt64

    public private(set) var currentRound = 0
    public private(set) var activeInRound = 0
    public private(set) var drawsInRound = 0
    public private(set) var sameAttempt = 0
    public private(set) var skippedGroups = 0
    public private(set) var dynamicResamples = 0
    public private(set) var isFinished = false

    private var shuffledOrder: [Int] = []
    private var cursor = 0
    private var poolEpoch = 0
    private var currentTaskIndex = 0
    private var evaluatedIndices: Set<Int> = []

    public var uniquePromptsEvaluated: Int { evaluatedIndices.count }

    public init(taskCount: Int, rounds: Int, options: Options = Options()) {
        self.taskCount = max(0, taskCount)
        self.rounds = max(0, rounds)
        let target = max(1, options.targetActiveGroupsPerRound ?? max(1, taskCount))
        self.targetActiveGroupsPerRound = self.taskCount > 0 ? target : 0
        self.dynamicSampling = options.dynamicSampling
        self.maxDynamicResampleAttempts = options.dynamicSampling ? max(0, options.maxDynamicResampleAttempts) : 0
        self.samePromptRetries = (options.dynamicSampling && self.maxDynamicResampleAttempts > 0) ? max(0, options.samePromptRetries) : 0
        if options.dynamicSampling {
            let maxExtra = target > 0 ? max(0, (Int.max - target) / target) : 0
            self.maxPromptDrawsPerRound = target + target * min(self.maxDynamicResampleAttempts, maxExtra)
        } else {
            self.maxPromptDrawsPerRound = max(0, taskCount)
        }
        self.seed = options.seed
        self.isFinished = self.taskCount == 0 || self.rounds == 0
        if !self.isFinished {
            refillOrder()
            currentTaskIndex = shuffledOrder[0]
        }
    }

    public mutating func nextDraw() -> Draw? {
        guard !isFinished else { return nil }
        let draw = Draw(round: currentRound, taskIndex: currentTaskIndex, attempt: sameAttempt)
        evaluatedIndices.insert(draw.taskIndex)
        return draw
    }

    public mutating func recordOutcome(draw: Draw, hadVariance: Bool) {
        guard !isFinished, draw.round == currentRound else { return }
        drawsInRound += 1
        if hadVariance {
            activeInRound += 1
            sameAttempt = 0
            advanceCursor()
            finishRoundIfNeeded()
            return
        }
        if dynamicSampling {
            let canRetrySame = sameAttempt < samePromptRetries && drawsInRound < maxPromptDrawsPerRound
            if canRetrySame {
                sameAttempt += 1
                dynamicResamples += 1
                return
            }
            skippedGroups += 1
            sameAttempt = 0
            if drawsInRound < maxPromptDrawsPerRound && maxDynamicResampleAttempts > 0 {
                dynamicResamples += 1
            }
            advanceCursor()
            finishRoundIfNeeded()
            return
        }
        skippedGroups += 1
        sameAttempt = 0
        advanceCursor()
        finishRoundIfNeeded()
    }

    private mutating func finishRoundIfNeeded() {
        let roundComplete = dynamicSampling
            ? (activeInRound >= targetActiveGroupsPerRound || drawsInRound >= maxPromptDrawsPerRound)
            : (drawsInRound >= maxPromptDrawsPerRound)
        guard roundComplete else { return }
        currentRound += 1
        activeInRound = 0
        drawsInRound = 0
        sameAttempt = 0
        if currentRound >= rounds {
            isFinished = true
            return
        }
        if !dynamicSampling {
            cursor = 0
            currentTaskIndex = 0
        }
    }

    private mutating func advanceCursor() {
        cursor += 1
        if cursor >= shuffledOrder.count {
            poolEpoch += 1
            refillOrder()
        }
        currentTaskIndex = shuffledOrder[cursor]
    }

    private mutating func refillOrder() {
        var indices = Array(0 ..< taskCount)
        if dynamicSampling && taskCount > 1 {
            var rng = SplitMix64(seed: seed ^ (UInt64(bitPattern: Int64(poolEpoch)) &* 0x9E37_79B9_7F4A_7C15))
            indices.shuffle(using: &rng)
        }
        shuffledOrder = indices
        cursor = 0
    }
}
