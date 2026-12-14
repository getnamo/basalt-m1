import Foundation

public struct ReplaySamplingPolicy: Sendable, Codable, Equatable {
    public var solvedThreshold: Double
    public var solvedBucketReplayFloor: Double
    public var daggerBlendFraction: Double
    public var dropThreshold: Double
    public var warmStartAnchorFloorFraction: Double
    public var warmStartBoostMultiplier: Double

    public init(
        solvedThreshold: Double = 0.95,
        solvedBucketReplayFloor: Double = 0.10,
        daggerBlendFraction: Double = 0.50,
        dropThreshold: Double = 0.01,
        warmStartAnchorFloorFraction: Double = 0.60,
        warmStartBoostMultiplier: Double = 2.5
    ) {
        self.solvedThreshold = min(1.0, max(0.0, solvedThreshold))
        self.solvedBucketReplayFloor = min(1.0, max(0.0, solvedBucketReplayFloor))
        self.daggerBlendFraction = min(1.0, max(0.0, daggerBlendFraction))
        self.dropThreshold = max(0.0, dropThreshold)
        self.warmStartAnchorFloorFraction = min(1.0, max(0.0, warmStartAnchorFloorFraction))
        self.warmStartBoostMultiplier = max(1.0, warmStartBoostMultiplier)
    }

    public func samplingWeights(
        solveRates: [Double],
        baselineSolveRates: [Double]? = nil,
        baseWeights: [Double]? = nil
    ) -> [Double] {
        guard !solveRates.isEmpty else { return [] }
        let baseDist = normalizedDistribution(baseWeights, count: solveRates.count)
        let dynamicRaw = dynamicQuotaRaw(solveRates: solveRates, baselineSolveRates: baselineSolveRates)
        let dynamicDist = normalizedDistribution(dynamicRaw, count: solveRates.count)
        let blend = daggerBlendFraction
        let blended = zip(baseDist, dynamicDist).map { (1.0 - blend) * $0 + blend * $1 }
        return applySolvedReplayFloor(weights: blended, solveRates: solveRates)
    }

    public func daggerQuotas(
        totalSamples: Int,
        solveRates: [Double],
        baselineSolveRates: [Double],
        baseQuotas: [Double]? = nil
    ) -> [Int] {
        let count = max(0, totalSamples)
        guard count > 0, !solveRates.isEmpty else {
            return [Int](repeating: 0, count: solveRates.count)
        }
        let weights = samplingWeights(
            solveRates: solveRates,
            baselineSolveRates: baselineSolveRates,
            baseWeights: baseQuotas
        )
        let exact = weights.map { $0 * Double(count) }
        var floors = exact.map { Int(floor($0)) }
        var remainder = count - floors.reduce(0, +)
        let order = exact.indices.sorted { (exact[$0] - Double(floors[$0])) > (exact[$1] - Double(floors[$1])) }
        for idx in order where remainder > 0 {
            floors[idx] += 1
            remainder -= 1
        }
        return floors
    }

    public func anchorWeight(
        baseWeight: Double,
        solveRate: Double,
        baselineSolveRate: Double? = nil,
        isWarmStart: Bool = true
    ) -> Double {
        let base = max(0.0, baseWeight)
        guard isWarmStart else { return base }
        let clampedRate = min(1.0, max(0.0, solveRate))
        let isSolved = clampedRate >= solvedThreshold
        let isDropping = baselineSolveRate.map { ($0 - clampedRate) >= dropThreshold } ?? false
        if isSolved || isDropping {
            return base * warmStartBoostMultiplier
        }
        return max(warmStartAnchorFloorFraction * base, base * clampedRate)
    }

    public func warmStartAnchorWeights(
        baseWeights: [Double],
        solveRates: [Double],
        baselineSolveRates: [Double]? = nil,
        isWarmStart: Bool = true
    ) -> [Double] {
        guard baseWeights.count == solveRates.count else { return [] }
        return baseWeights.indices.map { idx in
            let baseline = baselineSolveRates.flatMap { idx < $0.count ? $0[idx] : nil }
            return anchorWeight(
                baseWeight: baseWeights[idx],
                solveRate: solveRates[idx],
                baselineSolveRate: baseline,
                isWarmStart: isWarmStart
            )
        }
    }

    private func dynamicQuotaRaw(solveRates: [Double], baselineSolveRates: [Double]?) -> [Double] {
        if let baseline = baselineSolveRates, baseline.count == solveRates.count {
            let drops = zip(baseline, solveRates).map { max(0.0, $0 - $1) }
            if drops.reduce(0.0, +) > 0.0 {
                return drops
            }
        }
        return solveRates.map { max(1e-3, 1.0 - min(1.0, max(0.0, $0))) }
    }

    private func normalizedDistribution(_ raw: [Double]?, count: Int) -> [Double] {
        guard count > 0 else { return [] }
        if let raw, raw.count == count {
            let sanitized = raw.map { ($0.isFinite && $0 > 0) ? $0 : 0.0 }
            let total = sanitized.reduce(0.0, +)
            if total > 0 {
                return sanitized.map { $0 / total }
            }
        }
        return [Double](repeating: 1.0 / Double(count), count: count)
    }

    private func applySolvedReplayFloor(weights: [Double], solveRates: [Double]) -> [Double] {
        let solved = solveRates.indices.filter { solveRates[$0] >= solvedThreshold }
        guard !solved.isEmpty else { return normalizedDistribution(weights, count: weights.count) }
        let unsolved = solveRates.indices.filter { solveRates[$0] < solvedThreshold }
        let maxMass = unsolved.isEmpty ? 1.0 : 0.95
        let floorPerSolved = min(solvedBucketReplayFloor, maxMass / Double(solved.count))
        var result = weights
        for idx in solved {
            result[idx] = max(result[idx], floorPerSolved)
        }
        let solvedMass = solved.reduce(0.0) { $0 + result[$1] }
        if unsolved.isEmpty || solvedMass >= 1.0 {
            return normalizedDistribution(result, count: result.count)
        }
        let unsolvedMass = unsolved.reduce(0.0) { $0 + result[$1] }
        let targetUnsolved = max(0.0, 1.0 - solvedMass)
        if unsolvedMass > 0 {
            let scale = targetUnsolved / unsolvedMass
            for idx in unsolved { result[idx] *= scale }
        } else {
            let even = targetUnsolved / Double(unsolved.count)
            for idx in unsolved { result[idx] = even }
        }
        return result
    }
}
