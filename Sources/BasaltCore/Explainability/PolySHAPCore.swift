import Foundation

public struct PolySHAPConfig: Sendable, Equatable, Codable {
    public var frontier: InteractionFrontier
    public var kernel: CoalitionKernel
    public var index: InteractionIndexKind
    public var budget: Int
    public var paired: Bool
    public var seed: UInt64

    public init(
        frontier: InteractionFrontier = .full(order: 2),
        kernel: CoalitionKernel = .shapley,
        index: InteractionIndexKind = .faithSHAP,
        budget: Int = 128,
        paired: Bool = true,
        seed: UInt64 = 42
    ) {
        self.frontier = frontier
        self.kernel = kernel
        self.index = index
        self.budget = budget
        self.paired = paired
        self.seed = seed
    }

    public func validate(featureCount: Int) throws(BasaltError) {
        try kernel.validate()
        guard (ExplainabilityLimits.minBudget ... ExplainabilityLimits.maxBudget).contains(budget) else {
            throw .invalidRequestStructure(details: "PolySHAP budget must be in \(ExplainabilityLimits.minBudget)...\(ExplainabilityLimits.maxBudget)")
        }
        _ = try frontier.subsets(featureCount: featureCount)
        switch (kernel, index) {
        case (.banzhaf, .banzhaf):
            return
        case (.shapley, .shapley), (.shapley, .sii), (.shapley, .kSII), (.shapley, .faithSHAP):
            return
        default:
            throw .invalidRequestStructure(details: "PolySHAP kernel \(kernel) is incompatible with index \(index.rawValue)")
        }
    }
}

public enum PolySHAPCore: Sendable {
    public static func plan(featureCount: Int, config: PolySHAPConfig) throws(BasaltError) -> CoalitionSamplingPlan {
        try config.validate(featureCount: featureCount)
        return try CoalitionSampler.sample(
            featureCount: featureCount,
            budget: config.budget,
            kernel: config.kernel,
            paired: config.paired,
            seed: config.seed
        )
    }

    public static func explain(
        game: some SyncCoalitionGame,
        config: PolySHAPConfig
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

    public static func explain(
        game: some CoalitionGame,
        config: PolySHAPConfig
    ) async throws(BasaltError) -> InteractionExplanation {
        let samplingPlan = try plan(featureCount: game.featureCount, config: config)
        let values = try await game.evaluate(samplingPlan.coalitions)
        guard values.count == samplingPlan.coalitions.count else {
            throw .inferenceError("coalition game returned \(values.count) values for \(samplingPlan.coalitions.count) coalitions")
        }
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
        config: PolySHAPConfig,
        isExact: Bool = false
    ) throws(BasaltError) -> InteractionExplanation {
        try solveWithIntercept(
            featureCount: featureCount, observations: observations, config: config, isExact: isExact
        ).explanation
    }

    static func solveWithIntercept(
        featureCount: Int,
        observations: [CoalitionObservation],
        config: PolySHAPConfig,
        isExact: Bool = false
    ) throws(BasaltError) -> (intercept: Double, explanation: InteractionExplanation) {
        try config.validate(featureCount: featureCount)
        try validateObservations(observations, featureCount: featureCount)
        let subsets = try config.frontier.subsets(featureCount: featureCount)
        let boundary = try extractBoundary(from: observations, featureCount: featureCount, kernel: config.kernel)
        switch config.kernel {
        case .banzhaf(let p):
            return try solveBanzhafWithIntercept(
                featureCount: featureCount, observations: observations, subsets: subsets,
                boundary: boundary, p: p, isExact: isExact
            )
        case .shapley:
            let fullExact = isExact || isCompletePowerSet(observations, featureCount: featureCount)
            let explanation: InteractionExplanation
            if fullExact, config.index == .sii || config.index == .kSII {
                explanation = try solveExactSIIOrKSII(
                    featureCount: featureCount, observations: observations, subsets: subsets,
                    boundary: boundary, config: config
                )
            } else {
                explanation = try solveShapleyWLS(
                    featureCount: featureCount, observations: observations, subsets: subsets,
                    boundary: boundary, config: config, isExact: fullExact
                )
            }
            return (intercept: boundary.empty, explanation: explanation)
        }
    }

    public static func mobiusToShapley(
        featureCount: Int,
        subsets: [InteractionSubset],
        coefficients: [Double]
    ) -> [InteractionEntry] {
        var phi = Array(repeating: 0.0, count: featureCount)
        for (subset, coeff) in zip(subsets, coefficients) {
            let share = coeff / Double(subset.order)
            for idx in subset.indices where idx < featureCount {
                phi[idx] += share
            }
        }
        return (0 ..< featureCount).map {
            InteractionEntry(subset: InteractionSubset(validatedSortedUnique: [$0]), value: phi[$0])
        }
    }

    public static func mobiusToSII(
        subsets: [InteractionSubset],
        coefficients: [Double]
    ) -> [InteractionEntry] {
        var out: [InteractionEntry] = []
        out.reserveCapacity(subsets.count)
        for target in subsets {
            var sum = 0.0
            for (sup, coeff) in zip(subsets, coefficients) where target.isSubset(of: sup) {
                sum += coeff / Double(sup.order - target.order + 1)
            }
            out.append(InteractionEntry(subset: target, value: sum))
        }
        return out
    }

    public static func siiToKSII(
        sii: [InteractionSubset: Double],
        subsets: [InteractionSubset],
        maxOrder: Int
    ) -> [InteractionEntry] {
        var acc: [InteractionSubset: Double] = [:]
        acc.reserveCapacity(subsets.count)
        for (sup, val) in sii where sup.order <= maxOrder {
            for sub in nonEmptySubsets(of: sup) {
                let delta = sup.order - sub.order
                acc[sub, default: 0.0] += LogCombinatorics.bernoulliNumber(delta) * val
            }
        }
        return subsets.map { InteractionEntry(subset: $0, value: acc[$0] ?? 0.0) }
    }

    public static func predictMonomial(
        mask: CoalitionMask,
        baseline: Double,
        subsets: [InteractionSubset],
        coefficients: [Double]
    ) -> Double {
        var total = baseline
        for (subset, coeff) in zip(subsets, coefficients) where mask.isSuperset(of: subset) {
            total += coeff
        }
        return total
    }

    static func nonEmptySubsets(of subset: InteractionSubset) -> [InteractionSubset] {
        let count = subset.indices.count
        let limit = 1 << count
        var out: [InteractionSubset] = []
        out.reserveCapacity(limit - 1)
        for bits in 1 ..< limit {
            var indices: [Int] = []
            indices.reserveCapacity(bits.nonzeroBitCount)
            for pos in 0 ..< count where (bits & (1 << pos)) != 0 {
                indices.append(subset.indices[pos])
            }
            out.append(InteractionSubset(validatedSortedUnique: indices))
        }
        return out
    }
}

extension PolySHAPCore {
    struct BoundaryValues {
        let empty: Double
        let full: Double
    }

    static func validateObservations(
        _ observations: [CoalitionObservation],
        featureCount: Int
    ) throws(BasaltError) {
        guard !observations.isEmpty, observations.count <= ExplainabilityLimits.maxObservations else {
            throw .invalidRequestStructure(details: "observations count must be in 1...\(ExplainabilityLimits.maxObservations)")
        }
        for obs in observations {
            guard obs.mask.featureCount == featureCount else {
                throw .invalidRequestStructure(details: "observation mask featureCount does not match \(featureCount)")
            }
            guard obs.value.isFinite, obs.weight.isFinite, obs.weight >= 0.0 else {
                throw .invalidRequestStructure(details: "observation contains non-finite value or invalid weight")
            }
        }
    }

    private static func extractBoundary(
        from observations: [CoalitionObservation],
        featureCount: Int,
        kernel: CoalitionKernel
    ) throws(BasaltError) -> BoundaryValues {
        let emptyMask = CoalitionMask.empty(featureCount: featureCount)
        let fullMask = CoalitionMask.full(featureCount: featureCount)
        let emptyVal = observations.first { $0.mask == emptyMask }?.value
        let fullVal = observations.first { $0.mask == fullMask }?.value
        if case .shapley = kernel {
            guard let emptyVal, let fullVal else {
                throw .invalidRequestStructure(details: "Shapley kernel requires both empty and grand coalition observations")
            }
            return BoundaryValues(empty: emptyVal, full: fullVal)
        }
        return BoundaryValues(empty: emptyVal ?? 0.0, full: fullVal ?? 0.0)
    }

    private static func isCompletePowerSet(_ observations: [CoalitionObservation], featureCount: Int) -> Bool {
        guard featureCount <= ExplainabilityLimits.exactEnumerationMaxFeatures else { return false }
        let expected = 1 << featureCount
        guard observations.count >= expected else { return false }
        var seen: Set<CoalitionMask> = []
        seen.reserveCapacity(expected)
        for obs in observations { seen.insert(obs.mask) }
        return seen.count == expected
    }

    static func solveBanzhafWithIntercept(
        featureCount: Int,
        observations: [CoalitionObservation],
        subsets: [InteractionSubset],
        boundary: BoundaryValues,
        p: Double,
        isExact: Bool
    ) throws(BasaltError) -> (intercept: Double, explanation: InteractionExplanation) {
        let colCount = subsets.count + 1
        var design: [[Double]] = []
        var targets: [Double] = []
        var weights: [Double] = []
        design.reserveCapacity(observations.count)
        targets.reserveCapacity(observations.count)
        weights.reserveCapacity(observations.count)
        for obs in observations where obs.weight > 0.0 {
            var row = Array(repeating: 0.0, count: colCount)
            row[0] = 1.0
            for (j, subset) in subsets.enumerated() {
                var prod = 1.0
                for idx in subset.indices {
                    prod *= obs.mask.contains(idx) ? (1.0 - p) : -p
                }
                row[j + 1] = prod
            }
            design.append(row)
            targets.append(obs.value)
            weights.append(obs.weight)
        }
        let solution = try ConstrainedWLSSolver.solve(design: design, targets: targets, weights: weights, constraint: nil)
        let entries = subsets.enumerated().map { idx, subset in
            InteractionEntry(subset: subset, value: solution.coefficients[idx + 1])
        }
        let explanation = InteractionExplanation(
            featureCount: featureCount,
            baselineValue: boundary.empty,
            grandCoalitionValue: boundary.full,
            index: .banzhaf,
            maxOrder: subsets.map(\.order).max() ?? 1,
            entries: entries
        ).withDiagnostics(
            efficiencyError: 0.0,
            evaluationsUsed: observations.count,
            isExact: isExact,
            conditionNumberEstimate: solution.conditionNumberEstimate,
            ridgeApplied: solution.ridgeApplied
        )
        return (intercept: solution.coefficients[0], explanation: explanation)
    }
}

extension PolySHAPCore {
    private static func solveShapleyWLS(
        featureCount: Int,
        observations: [CoalitionObservation],
        subsets: [InteractionSubset],
        boundary: BoundaryValues,
        config: PolySHAPConfig,
        isExact: Bool
    ) throws(BasaltError) -> InteractionExplanation {
        var design: [[Double]] = []
        var targets: [Double] = []
        var weights: [Double] = []
        for obs in observations where !obs.mask.isEmpty && !obs.mask.isFull {
            let weight = obs.weight > 0.0
                ? obs.weight
                : LogCombinatorics.shapleyKernelWeight(featureCount: featureCount, size: obs.mask.count)
            guard weight > 0.0 else { continue }
            var row = Array(repeating: 0.0, count: subsets.count)
            for (j, subset) in subsets.enumerated() where obs.mask.isSuperset(of: subset) {
                row[j] = 1.0
            }
            design.append(row)
            targets.append(obs.value - boundary.empty)
            weights.append(weight)
        }
        let totalDelta = boundary.full - boundary.empty
        let constraint = ConstrainedWLSSolver.EqualityConstraint(
            vector: Array(repeating: 1.0, count: subsets.count),
            rhs: totalDelta
        )
        let solution = try ConstrainedWLSSolver.solve(design: design, targets: targets, weights: weights, constraint: constraint)
        let entries = convertCoefficients(
            solution.coefficients, subsets: subsets, featureCount: featureCount,
            index: config.index, maxOrder: config.frontier.maxOrder
        )
        let reportedOrder = config.index == .shapley ? 1 : (subsets.map(\.order).max() ?? 1)
        let effErr = config.index == .sii ? 0.0 : abs(entries.reduce(0.0) { $0 + $1.value } - totalDelta)
        return InteractionExplanation(
            featureCount: featureCount,
            baselineValue: boundary.empty,
            grandCoalitionValue: boundary.full,
            index: config.index,
            maxOrder: reportedOrder,
            entries: entries
        ).withDiagnostics(
            efficiencyError: effErr,
            evaluationsUsed: observations.count,
            isExact: isExact,
            conditionNumberEstimate: solution.conditionNumberEstimate,
            ridgeApplied: solution.ridgeApplied
        )
    }

    private static func convertCoefficients(
        _ coeffs: [Double],
        subsets: [InteractionSubset],
        featureCount: Int,
        index: InteractionIndexKind,
        maxOrder: Int
    ) -> [InteractionEntry] {
        switch index {
        case .faithSHAP, .banzhaf:
            return zip(subsets, coeffs).map { InteractionEntry(subset: $0, value: $1) }
        case .shapley:
            return mobiusToShapley(featureCount: featureCount, subsets: subsets, coefficients: coeffs)
        case .sii:
            return mobiusToSII(subsets: subsets, coefficients: coeffs)
        case .kSII:
            let siiEntries = mobiusToSII(subsets: subsets, coefficients: coeffs)
            let siiMap = Dictionary(siiEntries.map { ($0.subset, $0.value) }, uniquingKeysWith: { _, latest in latest })
            return siiToKSII(sii: siiMap, subsets: subsets, maxOrder: maxOrder)
        }
    }

    private static func solveExactSIIOrKSII(
        featureCount d: Int,
        observations: [CoalitionObservation],
        subsets: [InteractionSubset],
        boundary: BoundaryValues,
        config: PolySHAPConfig
    ) throws(BasaltError) -> InteractionExplanation {
        var table: [CoalitionMask: Double] = [:]
        table.reserveCapacity(1 << d)
        for obs in observations { table[obs.mask] = obs.value }
        let maxOrder = subsets.map(\.order).max() ?? 1
        let siiTargets: [InteractionSubset] = config.index == .kSII
            ? try InteractionFrontier.full(order: maxOrder).subsets(featureCount: d)
            : subsets
        var siiMap: [InteractionSubset: Double] = [:]
        siiMap.reserveCapacity(siiTargets.count)
        for subset in siiTargets {
            let s = subset.order
            var sum = 0.0
            for (mask, val) in table {
                let hits = mask.intersectionCount(with: subset)
                let outside = mask.count - hits
                let sign = ((s - hits) & 1) == 0 ? 1.0 : -1.0
                let logDenom = Foundation.log(Double(d - s + 1)) + LogCombinatorics.logBinomial(d - s, outside)
                sum += sign * Foundation.exp(-logDenom) * val
            }
            siiMap[subset] = sum
        }
        let entries: [InteractionEntry] = config.index == .kSII
            ? siiToKSII(sii: siiMap, subsets: subsets, maxOrder: maxOrder)
            : subsets.map { InteractionEntry(subset: $0, value: siiMap[$0] ?? 0.0) }
        let effErr = config.index == .kSII
            ? abs(entries.reduce(0.0) { $0 + $1.value } - (boundary.full - boundary.empty))
            : 0.0
        return InteractionExplanation(
            featureCount: d,
            baselineValue: boundary.empty,
            grandCoalitionValue: boundary.full,
            index: config.index,
            maxOrder: maxOrder,
            entries: entries
        ).withDiagnostics(
            efficiencyError: effErr,
            evaluationsUsed: table.count,
            isExact: true,
            conditionNumberEstimate: 1.0,
            ridgeApplied: 0.0
        )
    }
}
