import Foundation

public struct SARMFeatureOverride: Sendable, Equatable, Codable {
    public var index: Int
    public var value: Float

    public init(index: Int, value: Float) {
        self.index = index
        self.value = value
    }
}

public struct SARMFeatureContribution: Sendable, Equatable, Codable {
    public var featureIndex: Int
    public var activation: Float
    public var weight: Float
    public var contribution: Double

    public init(featureIndex: Int, activation: Float, weight: Float, contribution: Double) {
        self.featureIndex = featureIndex
        self.activation = activation
        self.weight = weight
        self.contribution = contribution
    }
}

public struct SARMFeatureAttribution: Sendable, Equatable, Codable {
    public var reward: Double
    public var bias: Double
    public var reconstructedReward: Double
    public var conservationError: Double
    public var activeFeatureCount: Int
    public var saeDim: Int
    public var sparsityRatio: Double
    public var topFeatures: [SARMFeatureContribution]

    public init(
        reward: Double,
        bias: Double,
        reconstructedReward: Double,
        activeFeatureCount: Int,
        saeDim: Int,
        topFeatures: [SARMFeatureContribution]
    ) {
        self.reward = reward
        self.bias = bias
        self.reconstructedReward = reconstructedReward
        self.conservationError = Swift.abs(reconstructedReward - reward)
        self.activeFeatureCount = activeFeatureCount
        self.saeDim = saeDim
        self.sparsityRatio = 1.0 - Double(activeFeatureCount) / Double(max(1, saeDim))
        self.topFeatures = topFeatures
    }
}

public enum SARMAttributionMath {
    public static func attribute(
        activations: [Float],
        weights: [Float],
        bias: Float,
        observedReward: Float? = nil,
        topK: Int = 16
    ) throws(BasaltError) -> SARMFeatureAttribution {
        guard !activations.isEmpty, activations.count == weights.count else {
            throw .invalidRequestStructure(details: "sarm: activations and weights must be non-empty and equal length")
        }
        guard bias.isFinite, topK >= 0 else {
            throw .invalidRequestStructure(details: "sarm: bias must be finite and topK must be non-negative")
        }
        if let observedReward, !observedReward.isFinite {
            throw .inferenceError("sarm: observed reward is non-finite")
        }
        var sum = 0.0
        var activeCount = 0
        var entries: [SARMFeatureContribution] = []
        for idx in 0 ..< activations.count {
            let z = activations[idx]
            let w = weights[idx]
            guard z.isFinite, w.isFinite else {
                throw .inferenceError("sarm: non-finite activation or weight at feature \(idx)")
            }
            let contrib = Double(w) * Double(z)
            guard contrib.isFinite else {
                throw .inferenceError("sarm: non-finite contribution at feature \(idx)")
            }
            sum += contrib
            if z != 0 {
                activeCount += 1
                entries.append(SARMFeatureContribution(featureIndex: idx, activation: z, weight: w, contribution: contrib))
            }
        }
        let reconstructed = sum + Double(bias)
        let reward = observedReward.map(Double.init) ?? reconstructed
        guard reconstructed.isFinite, reward.isFinite else {
            throw .inferenceError("sarm: reconstructed reward is non-finite")
        }
        entries.sort(by: rankFeatureContributions)
        let top = Array(entries.prefix(topK))
        return SARMFeatureAttribution(
            reward: reward,
            bias: Double(bias),
            reconstructedReward: reconstructed,
            activeFeatureCount: activeCount,
            saeDim: activations.count,
            topFeatures: top
        )
    }

    public static func l0Norm(_ activations: [Float], threshold: Float = 0) -> Int {
        guard threshold.isFinite, threshold >= 0 else { return 0 }
        var count = 0
        for value in activations where value.isFinite && Swift.abs(value) > threshold {
            count += 1
        }
        return count
    }

    public static func deadFeatureMetrics(
        activationCounts: [Int],
        totalSamples: Int
    ) -> (deadCount: Int, deadFraction: Double) {
        guard totalSamples > 0, !activationCounts.isEmpty else {
            return (0, 0.0)
        }
        let deadCount = activationCounts.count { $0 <= 0 }
        return (deadCount, Double(deadCount) / Double(activationCounts.count))
    }

    public static func meanL0(activeCounts: [Int]) -> Double {
        guard !activeCounts.isEmpty else { return 0.0 }
        return Double(activeCounts.reduce(0, +)) / Double(activeCounts.count)
    }

    private static func rankFeatureContributions(
        _ lhs: SARMFeatureContribution,
        _ rhs: SARMFeatureContribution
    ) -> Bool {
        let la = Swift.abs(lhs.contribution)
        let ra = Swift.abs(rhs.contribution)
        if la != ra { return la > ra }
        if lhs.contribution != rhs.contribution { return lhs.contribution > rhs.contribution }
        return lhs.featureIndex < rhs.featureIndex
    }
}
