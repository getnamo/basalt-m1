import Foundation

public struct KernelSHAPIQConfig: Sendable, Equatable, Codable {
    public var maxOrder: Int
    public var index: InteractionIndexKind
    public var budget: Int
    public var paired: Bool
    public var seed: UInt64

    public init(
        maxOrder: Int = 2,
        index: InteractionIndexKind = .kSII,
        budget: Int = 128,
        paired: Bool = true,
        seed: UInt64 = 42
    ) {
        self.maxOrder = maxOrder
        self.index = index
        self.budget = budget
        self.paired = paired
        self.seed = seed
    }

    public func validate(featureCount: Int) throws(BasaltError) {
        guard (1 ... ExplainabilityLimits.maxFeatures).contains(featureCount) else {
            throw .invalidRequestStructure(details: "featureCount must be in 1...\(ExplainabilityLimits.maxFeatures)")
        }
        guard (1 ... ExplainabilityLimits.maxOrder).contains(maxOrder) else {
            throw .invalidRequestStructure(details: "KernelSHAP-IQ maxOrder must be in 1...\(ExplainabilityLimits.maxOrder)")
        }
        guard (ExplainabilityLimits.minBudget ... ExplainabilityLimits.maxBudget).contains(budget) else {
            throw .invalidRequestStructure(details: "KernelSHAP-IQ budget must be in \(ExplainabilityLimits.minBudget)...\(ExplainabilityLimits.maxBudget)")
        }
        switch index {
        case .shapley, .sii, .kSII, .faithSHAP:
            break
        case .banzhaf:
            throw .invalidRequestStructure(details: "KernelSHAP-IQ requires a Shapley-family index (shapley, sii, k_sii, faith_shap)")
        }
        _ = try InteractionFrontier.full(order: min(maxOrder, featureCount)).subsets(featureCount: featureCount)
    }
}

public enum KernelSHAPIQ1197Solver: Sendable {
    public static func plan(featureCount d: Int, config: KernelSHAPIQConfig) throws(BasaltError) -> CoalitionSamplingPlan {
        try config.validate(featureCount: d)
        if d <= ExplainabilityLimits.exactEnumerationMaxFeatures, (1 << d) <= config.budget {
            return try CoalitionSampler.sample(
                featureCount: d, budget: config.budget, kernel: .shapley, paired: config.paired, seed: config.seed
            )
        }
        return borderFirstSamplingPlan(featureCount: d, config: config)
    }

    public static func explain(
        game: some SyncCoalitionGame,
        config: KernelSHAPIQConfig
    ) throws(BasaltError) -> InteractionExplanation {
        let samplingPlan = try plan(featureCount: game.featureCount, config: config)
        let values = try game.evaluate(samplingPlan.coalitions)
        let observations = zip(samplingPlan.coalitions, zip(values, samplingPlan.weights)).map { mask, pair in
            CoalitionObservation(mask: mask, value: pair.0, weight: pair.1)
        }
        return try solve(
            featureCount: game.featureCount,
            observations: observations,
            config: config,
            isExact: samplingPlan.isExact
        )
    }

    public static func solve(
        featureCount: Int,
        observations: [CoalitionObservation],
        config: KernelSHAPIQConfig,
        isExact: Bool = false
    ) throws(BasaltError) -> InteractionExplanation {
        try config.validate(featureCount: featureCount)
        let polyConfig = PolySHAPConfig(
            frontier: .full(order: min(config.maxOrder, featureCount)),
            kernel: .shapley,
            index: config.index,
            budget: max(config.budget, observations.count),
            paired: config.paired,
            seed: config.seed
        )
        let weighted = observations.map { obs in
            if obs.mask.isEmpty || obs.mask.isFull {
                return CoalitionObservation(mask: obs.mask, value: obs.value, weight: 0.0)
            }
            let w = obs.weight > 0.0
                ? obs.weight
                : LogCombinatorics.shapleyKernelWeight(featureCount: featureCount, size: obs.mask.count)
            return CoalitionObservation(mask: obs.mask, value: obs.value, weight: w)
        }
        return try PolySHAPCore.solve(
            featureCount: featureCount,
            observations: weighted,
            config: polyConfig,
            isExact: isExact
        )
    }
}

extension KernelSHAPIQ1197Solver {
    private static func borderFirstSamplingPlan(featureCount d: Int, config: KernelSHAPIQConfig) -> CoalitionSamplingPlan {
        let empty = CoalitionMask.empty(featureCount: d)
        let full = CoalitionMask.full(featureCount: d)
        var coalitions = [empty, full]
        var weights = [0.0, 0.0]
        var seen: [CoalitionMask: Int] = [empty: 0, full: 1]
        if d >= 2 {
            appendBorderOrderOne(featureCount: d, budget: config.budget, coalitions: &coalitions, weights: &weights, seen: &seen)
        }
        if coalitions.count < config.budget, d >= 2 {
            appendShapleyInterior(
                featureCount: d, config: config, coalitions: &coalitions, weights: &weights, seen: &seen
            )
        }
        return CoalitionSamplingPlan(
            featureCount: d, coalitions: coalitions, weights: weights, isExact: false, paired: config.paired
        )
    }

    private static func appendBorderOrderOne(
        featureCount d: Int,
        budget: Int,
        coalitions: inout [CoalitionMask],
        weights: inout [Double],
        seen: inout [CoalitionMask: Int]
    ) {
        let w1 = LogCombinatorics.shapleyKernelWeight(featureCount: d, size: 1)
        for idx in 0 ..< d {
            guard coalitions.count + 2 <= budget else { break }
            var singleton = CoalitionMask.empty(featureCount: d)
            singleton.insert(idx)
            let complement = singleton.complement()
            record(singleton, weight: w1, into: &coalitions, weights: &weights, seen: &seen)
            record(complement, weight: w1, into: &coalitions, weights: &weights, seen: &seen)
        }
    }

    private static func appendShapleyInterior(
        featureCount d: Int,
        config: KernelSHAPIQConfig,
        coalitions: inout [CoalitionMask],
        weights: inout [Double],
        seen: inout [CoalitionMask: Int]
    ) {
        let remaining = config.budget - coalitions.count
        guard remaining >= 2 else { return }
        if let extraPlan = try? CoalitionSampler.sample(
            featureCount: d, budget: max(2, remaining + 2), kernel: .shapley, paired: config.paired, seed: config.seed
        ) {
            for (mask, weight) in zip(extraPlan.coalitions, extraPlan.weights) where !mask.isEmpty && !mask.isFull {
                guard coalitions.count < config.budget || seen[mask] != nil else { break }
                let resolvedWeight = weight > 0.0
                    ? weight
                    : LogCombinatorics.shapleyKernelWeight(featureCount: d, size: mask.count)
                record(mask, weight: resolvedWeight, into: &coalitions, weights: &weights, seen: &seen)
            }
        }
    }

    private static func record(
        _ mask: CoalitionMask,
        weight: Double,
        into coalitions: inout [CoalitionMask],
        weights: inout [Double],
        seen: inout [CoalitionMask: Int]
    ) {
        if let idx = seen[mask] {
            weights[idx] += weight
        } else {
            seen[mask] = coalitions.count
            coalitions.append(mask)
            weights.append(weight)
        }
    }
}
