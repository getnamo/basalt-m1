import Foundation

public struct OddSHAPConfig: Sendable, Equatable, Codable {
    public var maxOrder: Int
    public var budget: Int
    public var seed: UInt64

    public init(maxOrder: Int = 1, budget: Int = 128, seed: UInt64 = 42) {
        self.maxOrder = maxOrder
        self.budget = budget
        self.seed = seed
    }

    public func validate(featureCount: Int) throws(BasaltError) {
        guard (1 ... ExplainabilityLimits.maxFeatures).contains(featureCount) else {
            throw .invalidRequestStructure(details: "featureCount must be in 1...\(ExplainabilityLimits.maxFeatures)")
        }
        guard maxOrder == 1 || maxOrder == 3 else {
            throw .invalidRequestStructure(details: "OddSHAP maxOrder must be 1 or 3, got \(maxOrder)")
        }
        guard (ExplainabilityLimits.minBudget ... ExplainabilityLimits.maxBudget).contains(budget) else {
            throw .invalidRequestStructure(details: "OddSHAP budget must be in \(ExplainabilityLimits.minBudget)...\(ExplainabilityLimits.maxBudget)")
        }
        _ = try InteractionFrontier.odd(maxOrder: maxOrder).subsets(featureCount: featureCount)
    }
}

public enum OddSHAPCore: Sendable {
    public struct EvenOddPair: Sendable, Equatable {
        public var mask: CoalitionMask
        public var evenValue: Double
        public var oddValue: Double
        public var weight: Double

        public init(mask: CoalitionMask, evenValue: Double, oddValue: Double, weight: Double) {
            self.mask = mask
            self.evenValue = evenValue
            self.oddValue = oddValue
            self.weight = weight
        }
    }

    public struct Decomposition: Sendable, Equatable {
        public var baselineValue: Double
        public var grandCoalitionValue: Double
        public var pairs: [EvenOddPair]
    }

    public static func plan(featureCount: Int, config: OddSHAPConfig) throws(BasaltError) -> CoalitionSamplingPlan {
        try config.validate(featureCount: featureCount)
        return try CoalitionSampler.sample(
            featureCount: featureCount,
            budget: config.budget,
            kernel: .shapley,
            paired: true,
            seed: config.seed
        )
    }

    public static func decomposeEvenOdd(
        featureCount: Int,
        observations: [CoalitionObservation]
    ) throws(BasaltError) -> Decomposition {
        guard !observations.isEmpty, observations.count <= ExplainabilityLimits.maxObservations else {
            throw .invalidRequestStructure(details: "OddSHAP observations count must be in 1...\(ExplainabilityLimits.maxObservations)")
        }
        var lookup: [CoalitionMask: CoalitionObservation] = [:]
        lookup.reserveCapacity(observations.count)
        for obs in observations {
            guard obs.mask.featureCount == featureCount else {
                throw .invalidRequestStructure(details: "OddSHAP observation featureCount mismatch")
            }
            guard obs.value.isFinite, obs.weight.isFinite, obs.weight >= 0.0 else {
                throw .invalidRequestStructure(details: "OddSHAP observation contains non-finite value or invalid weight")
            }
            lookup[obs.mask] = obs
        }
        let emptyMask = CoalitionMask.empty(featureCount: featureCount)
        let fullMask = CoalitionMask.full(featureCount: featureCount)
        guard let emptyObs = lookup[emptyMask], let fullObs = lookup[fullMask] else {
            throw .invalidRequestStructure(details: "OddSHAP requires both empty and grand coalition observations")
        }
        var pairs: [EvenOddPair] = []
        var visited: Set<CoalitionMask> = [emptyMask, fullMask]
        for obs in observations {
            let mask = obs.mask
            if visited.contains(mask) { continue }
            let comp = mask.complement()
            guard let compObs = lookup[comp] else {
                throw .invalidRequestStructure(details: "OddSHAP requires paired complementary coalitions (missing complement)")
            }
            visited.insert(mask)
            visited.insert(comp)
            let canonical = mask < comp ? mask : comp
            let first = canonical == mask ? obs : compObs
            let second = canonical == mask ? compObs : obs
            let evenVal = 0.5 * (first.value + second.value)
            let oddVal = 0.5 * (first.value - second.value)
            let avgWeight = 0.5 * (first.weight + second.weight)
            let weight = avgWeight > 0.0
                ? avgWeight
                : LogCombinatorics.shapleyKernelWeight(featureCount: featureCount, size: canonical.count)
            pairs.append(EvenOddPair(mask: canonical, evenValue: evenVal, oddValue: oddVal, weight: weight))
        }
        return Decomposition(baselineValue: emptyObs.value, grandCoalitionValue: fullObs.value, pairs: pairs)
    }

    public static func solve(
        featureCount: Int,
        observations: [CoalitionObservation],
        config: OddSHAPConfig,
        isExact: Bool = false
    ) throws(BasaltError) -> InteractionExplanation {
        try config.validate(featureCount: featureCount)
        let decomp = try decomposeEvenOdd(featureCount: featureCount, observations: observations)
        let subsets = try InteractionFrontier.odd(maxOrder: config.maxOrder).subsets(featureCount: featureCount)
        let halfDelta = 0.5 * (decomp.grandCoalitionValue - decomp.baselineValue)
        var design: [[Double]] = []
        var targets: [Double] = []
        var weights: [Double] = []
        design.reserveCapacity(decomp.pairs.count)
        targets.reserveCapacity(decomp.pairs.count)
        weights.reserveCapacity(decomp.pairs.count)
        for pair in decomp.pairs where pair.weight > 0.0 {
            var row = Array(repeating: 0.0, count: subsets.count)
            for (j, subset) in subsets.enumerated() {
                row[j] = pair.mask.walshParity(for: subset)
            }
            design.append(row)
            targets.append(pair.oddValue)
            weights.append(pair.weight)
        }
        let constraint = ConstrainedWLSSolver.EqualityConstraint(
            vector: Array(repeating: 1.0, count: subsets.count),
            rhs: halfDelta
        )
        let solution = try ConstrainedWLSSolver.solve(design: design, targets: targets, weights: weights, constraint: constraint)
        let entries = fourierToShapley(featureCount: featureCount, subsets: subsets, coefficients: solution.coefficients)
        let totalDelta = decomp.grandCoalitionValue - decomp.baselineValue
        let effErr = abs(entries.reduce(0.0) { $0 + $1.value } - totalDelta)
        return InteractionExplanation(
            featureCount: featureCount,
            baselineValue: decomp.baselineValue,
            grandCoalitionValue: decomp.grandCoalitionValue,
            index: .shapley,
            maxOrder: 1,
            entries: entries
        ).withDiagnostics(
            efficiencyError: effErr,
            evaluationsUsed: observations.count,
            isExact: isExact,
            conditionNumberEstimate: solution.conditionNumberEstimate,
            ridgeApplied: solution.ridgeApplied
        )
    }

    public static func fourierToShapley(
        featureCount: Int,
        subsets: [InteractionSubset],
        coefficients: [Double]
    ) -> [InteractionEntry] {
        var phi = Array(repeating: 0.0, count: featureCount)
        for (subset, coeff) in zip(subsets, coefficients) {
            let share = (2.0 * coeff) / Double(subset.order)
            for idx in subset.indices where idx < featureCount {
                phi[idx] += share
            }
        }
        return (0 ..< featureCount).map {
            InteractionEntry(subset: InteractionSubset(validatedSortedUnique: [$0]), value: phi[$0])
        }
    }

    public static func explain(
        game: some SyncCoalitionGame,
        config: OddSHAPConfig
    ) throws(BasaltError) -> InteractionExplanation {
        let samplingPlan = try plan(featureCount: game.featureCount, config: config)
        let values = try game.evaluate(samplingPlan.coalitions)
        let observations = zip(samplingPlan.coalitions, zip(values, samplingPlan.weights)).map { mask, pair in
            CoalitionObservation(mask: mask, value: pair.0, weight: pair.1)
        }
        return try solve(featureCount: game.featureCount, observations: observations, config: config, isExact: samplingPlan.isExact)
    }

    public static func explain(
        game: some CoalitionGame,
        config: OddSHAPConfig
    ) async throws(BasaltError) -> InteractionExplanation {
        let samplingPlan = try plan(featureCount: game.featureCount, config: config)
        let values = try await game.evaluate(samplingPlan.coalitions)
        guard values.count == samplingPlan.coalitions.count else {
            throw .inferenceError("coalition game returned \(values.count) values for \(samplingPlan.coalitions.count) coalitions")
        }
        let observations = zip(samplingPlan.coalitions, zip(values, samplingPlan.weights)).map { mask, pair in
            CoalitionObservation(mask: mask, value: pair.0, weight: pair.1)
        }
        return try solve(featureCount: game.featureCount, observations: observations, config: config, isExact: samplingPlan.isExact)
    }
}
