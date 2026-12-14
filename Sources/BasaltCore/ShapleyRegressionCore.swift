import Foundation

public enum ShapleyEstimatorMode: String, Sendable, Codable, Equatable, CaseIterable {
    case exact
    case pairedKernel = "paired_kernel"
    case oddSHAP = "odd_shap"
    case faithSHAP = "faith_shap"

    public var interactionOrder: Int { self == .faithSHAP ? 2 : 1 }
    public var requiresEvenSamples: Bool { self == .pairedKernel || self == .oddSHAP }

    public var maxFeatures: Int {
        switch self {
        case .exact: 10
        case .pairedKernel, .oddSHAP: 32
        case .faithSHAP: 16
        }
    }
}

public struct ShapleyCoalition: Sendable, Equatable, Hashable {
    public let mask: UInt64
    public let cardinality: Int

    public init(mask: UInt64) {
        self.mask = mask
        self.cardinality = mask.nonzeroBitCount
    }

    public func contains(_ index: Int) -> Bool {
        index >= 0 && index < 64 && (mask & (UInt64(1) << UInt64(index))) != 0
    }

    public func complement(featureCount: Int) -> ShapleyCoalition {
        ShapleyCoalition(mask: ShapleyRegressionCore.fullMask(featureCount: featureCount) ^ mask)
    }
}

public struct ShapleyWeightedSample: Sendable, Equatable {
    public let mask: UInt64
    public let weight: Double

    public init(mask: UInt64, weight: Double) {
        self.mask = mask
        self.weight = weight
    }
}

public struct ShapleyPairedSample: Sendable, Equatable {
    public let mask: UInt64
    public let complement: UInt64
    public let weight: Double

    public init(mask: UInt64, complement: UInt64, weight: Double) {
        self.mask = mask
        self.complement = complement
        self.weight = weight
    }
}

public struct ShapleySamplingPlan: Sendable, Equatable {
    public let featureCount: Int
    public let estimator: ShapleyEstimatorMode
    public let uniqueCoalitions: [ShapleyCoalition]
    public let weightedSamples: [ShapleyWeightedSample]
    public let pairedMasks: [ShapleyPairedSample]
    public let isExhaustive: Bool

    public var evaluationCount: Int { uniqueCoalitions.count }
}

public struct ShapleyPairwiseInteraction: Sendable, Codable, Equatable {
    public let first: Int
    public let second: Int
    public let value: Double

    public init(first: Int, second: Int, value: Double) {
        self.first = first
        self.second = second
        self.value = value
    }
}

public struct ShapleySolution: Sendable, Codable, Equatable {
    public var estimator: ShapleyEstimatorMode
    public var baselineValue: Double
    public var fullValue: Double
    public var mainEffects: [Double]
    public var pairwiseInteractions: [ShapleyPairwiseInteraction]
    public var efficiencyError: Double
    public var rSquared: Double
    public var coalitionCount: Int
    public var topFeatureOrder: [Int]

    public init(
        estimator: ShapleyEstimatorMode,
        baselineValue: Double,
        fullValue: Double,
        mainEffects: [Double],
        pairwiseInteractions: [ShapleyPairwiseInteraction] = []
    ) {
        self.estimator = estimator
        self.baselineValue = baselineValue
        self.fullValue = fullValue
        self.mainEffects = mainEffects
        self.pairwiseInteractions = pairwiseInteractions
        self.efficiencyError = 0
        self.rSquared = 1
        self.coalitionCount = 0
        self.topFeatureOrder = ShapleyRegressionCore.rankFeatures(mainEffects)
    }

    public func withDiagnostics(
        efficiencyError: Double,
        rSquared: Double,
        coalitionCount: Int
    ) -> ShapleySolution {
        var copy = self
        copy.efficiencyError = efficiencyError
        copy.rSquared = rSquared
        copy.coalitionCount = coalitionCount
        return copy
    }
}

public enum ShapleyRegressionCore {
    public static let sampleCountRange = 4 ... 256

    public static func fullMask(featureCount: Int) -> UInt64 {
        guard featureCount > 0 else { return 0 }
        return featureCount >= 64 ? UInt64.max : (UInt64(1) << UInt64(featureCount)) - 1
    }

    public static func logBinomial(_ n: Int, _ k: Int) -> Double {
        guard k >= 0, k <= n else { return -.infinity }
        return lgamma(Double(n + 1)) - lgamma(Double(k + 1)) - lgamma(Double(n - k + 1))
    }

    public static func logShapleyKernelWeight(featureCount d: Int, cardinality s: Int) -> Double {
        guard d >= 2, s >= 1, s < d else { return -.infinity }
        return log(Double(d - 1)) - logBinomial(d, s) - log(Double(s)) - log(Double(d - s))
    }

    public static func shapleyKernelWeight(featureCount d: Int, cardinality s: Int) -> Double {
        exp(logShapleyKernelWeight(featureCount: d, cardinality: s))
    }

    public static func rankFeatures(_ values: [Double]) -> [Int] {
        Array(0 ..< values.count).sorted { a, b in
            let absA = abs(values[a])
            let absB = abs(values[b])
            if absA != absB { return absA > absB }
            if values[a] != values[b] { return values[a] > values[b] }
            return a < b
        }
    }

    public static func rankInteractions(_ items: [ShapleyPairwiseInteraction]) -> [ShapleyPairwiseInteraction] {
        items.sorted { a, b in
            let absA = abs(a.value)
            let absB = abs(b.value)
            if absA != absB { return absA > absB }
            if a.value != b.value { return a.value > b.value }
            if a.first != b.first { return a.first < b.first }
            return a.second < b.second
        }
    }

    public static func buildPlan(
        featureCount d: Int,
        estimator: ShapleyEstimatorMode,
        samples: Int,
        seed: UInt64
    ) throws(BasaltError) -> ShapleySamplingPlan {
        guard d >= 1, d <= estimator.maxFeatures else {
            throw .invalidRequestStructure(details: "shapley: featureCount \(d) outside 1...\(estimator.maxFeatures) for \(estimator.rawValue)")
        }
        if d == 1 {
            return ShapleySamplingPlan(
                featureCount: 1, estimator: estimator,
                uniqueCoalitions: [ShapleyCoalition(mask: 0), ShapleyCoalition(mask: 1)],
                weightedSamples: [], pairedMasks: [], isExhaustive: true
            )
        }
        if estimator != .exact {
            guard sampleCountRange.contains(samples) else {
                throw .invalidRequestStructure(details: "shapley: samples \(samples) outside \(sampleCountRange.lowerBound)...\(sampleCountRange.upperBound)")
            }
            if estimator.requiresEvenSamples && samples % 2 != 0 {
                throw .invalidRequestStructure(details: "shapley: \(estimator.rawValue) requires an even sample count")
            }
        }
        let interiorTotal = d <= 10 ? (1 << d) - 2 : Int.max
        if estimator == .exact || interiorTotal <= samples {
            return buildExhaustivePlan(featureCount: d, estimator: estimator)
        }
        return buildSampledPlan(featureCount: d, estimator: estimator, samples: samples, seed: seed)
    }

    public static func solve(
        plan: ShapleySamplingPlan,
        valuesByMask: [UInt64: Double]
    ) throws(BasaltError) -> ShapleySolution {
        let d = plan.featureCount
        let vEmpty = try finiteValue(for: 0, in: valuesByMask)
        let vFull = try finiteValue(for: fullMask(featureCount: d), in: valuesByMask)
        for coalition in plan.uniqueCoalitions { _ = try finiteValue(for: coalition.mask, in: valuesByMask) }
        if d == 1 {
            return ShapleySolution(
                estimator: plan.estimator, baselineValue: vEmpty, fullValue: vFull, mainEffects: [vFull - vEmpty]
            ).withDiagnostics(efficiencyError: 0, rSquared: 1, coalitionCount: plan.evaluationCount)
        }
        switch plan.estimator {
        case .exact: return try solveExact(plan: plan, vEmpty: vEmpty, vFull: vFull, values: valuesByMask)
        case .pairedKernel: return try solvePairedKernel(plan: plan, vEmpty: vEmpty, vFull: vFull, values: valuesByMask)
        case .oddSHAP: return try solveOddSHAP(plan: plan, vEmpty: vEmpty, vFull: vFull, values: valuesByMask)
        case .faithSHAP: return try solveFaithSHAP2(plan: plan, vEmpty: vEmpty, vFull: vFull, values: valuesByMask)
        }
    }
}

extension ShapleyRegressionCore {
    private static func buildExhaustivePlan(featureCount d: Int, estimator: ShapleyEstimatorMode) -> ShapleySamplingPlan {
        let full = fullMask(featureCount: d)
        let total = 1 << d
        var unique = [ShapleyCoalition(mask: 0), ShapleyCoalition(mask: full)]
        var samples: [ShapleyWeightedSample] = []
        var pairs: [ShapleyPairedSample] = []
        unique.reserveCapacity(total)
        samples.reserveCapacity(max(0, total - 2))
        for raw in 1 ..< (total - 1) {
            let mask = UInt64(raw)
            let coalition = ShapleyCoalition(mask: mask)
            unique.append(coalition)
            let weight = shapleyKernelWeight(featureCount: d, cardinality: coalition.cardinality)
            samples.append(ShapleyWeightedSample(mask: mask, weight: weight))
            let comp = full ^ mask
            if mask < comp { pairs.append(ShapleyPairedSample(mask: mask, complement: comp, weight: weight)) }
        }
        return ShapleySamplingPlan(
            featureCount: d, estimator: estimator, uniqueCoalitions: unique,
            weightedSamples: samples, pairedMasks: pairs, isExhaustive: true
        )
    }

    private static func buildSampledPlan(
        featureCount d: Int, estimator: ShapleyEstimatorMode, samples: Int, seed: UInt64
    ) -> ShapleySamplingPlan {
        let full = fullMask(featureCount: d)
        var rng = SplitMix64(seed: seed)
        let cdf = cardinalityCDF(featureCount: d)
        var seen: Set<UInt64> = [0, full]
        var unique = [ShapleyCoalition(mask: 0), ShapleyCoalition(mask: full)]
        var sampleWeights: [UInt64: Double] = [:]
        var pairWeights: [UInt64: (complement: UInt64, weight: Double)] = [:]
        for _ in 0 ..< (samples / 2) {
            let mask = sampleMask(featureCount: d, cardinality: sampleCardinality(cdf: cdf, rng: &rng), rng: &rng)
            let comp = full ^ mask
            if seen.insert(mask).inserted { unique.append(ShapleyCoalition(mask: mask)) }
            if seen.insert(comp).inserted { unique.append(ShapleyCoalition(mask: comp)) }
            sampleWeights[mask, default: 0] += 1.0
            sampleWeights[comp, default: 0] += 1.0
            let key = min(mask, comp)
            pairWeights[key] = (complement: max(mask, comp), weight: (pairWeights[key]?.weight ?? 0) + 1.0)
        }
        if samples % 2 == 1 {
            let mask = sampleMask(featureCount: d, cardinality: sampleCardinality(cdf: cdf, rng: &rng), rng: &rng)
            if seen.insert(mask).inserted { unique.append(ShapleyCoalition(mask: mask)) }
            sampleWeights[mask, default: 0] += 1.0
        }
        let weighted = sampleWeights.keys.sorted().map { ShapleyWeightedSample(mask: $0, weight: sampleWeights[$0] ?? 1.0) }
        let pairs = pairWeights.keys.sorted().compactMap { key in
            pairWeights[key].map { ShapleyPairedSample(mask: key, complement: $0.complement, weight: $0.weight) }
        }
        return ShapleySamplingPlan(
            featureCount: d, estimator: estimator, uniqueCoalitions: unique,
            weightedSamples: weighted, pairedMasks: pairs, isExhaustive: false
        )
    }

    private static func cardinalityCDF(featureCount d: Int) -> [Double] {
        var total = 0.0
        let raw = (1 ..< d).map { s -> Double in
            total += Double(d - 1) / Double(s * (d - s))
            return total
        }
        return raw.map { $0 / max(total, 1e-30) }
    }

    private static func sampleCardinality(cdf: [Double], rng: inout SplitMix64) -> Int {
        let u = Double(rng.next() >> 11) * (1.0 / Double(UInt64(1) << 53))
        for (idx, threshold) in cdf.enumerated() where u <= threshold { return idx + 1 }
        return cdf.count
    }

    private static func sampleMask(featureCount d: Int, cardinality s: Int, rng: inout SplitMix64) -> UInt64 {
        var indices = Array(0 ..< d)
        var mask: UInt64 = 0
        for i in 0 ..< s {
            let j = i + Int(rng.next() % UInt64(d - i))
            indices.swapAt(i, j)
            mask |= UInt64(1) << UInt64(indices[i])
        }
        return mask
    }

    private static func finiteValue(for mask: UInt64, in map: [UInt64: Double]) throws(BasaltError) -> Double {
        guard let value = map[mask] else {
            throw .invalidRequestStructure(details: "shapley: missing coalition value for mask \(mask)")
        }
        guard value.isFinite else {
            throw .inferenceError("shapley: non-finite coalition value for mask \(mask)")
        }
        return value
    }
}

extension ShapleyRegressionCore {
    private static func solveExact(
        plan: ShapleySamplingPlan, vEmpty: Double, vFull: Double, values: [UInt64: Double]
    ) throws(BasaltError) -> ShapleySolution {
        let d = plan.featureCount
        let coeffs = (0 ..< d).map { s in exp(lgamma(Double(s + 1)) + lgamma(Double(d - s)) - lgamma(Double(d + 1))) }
        var phi = Array(repeating: 0.0, count: d)
        for raw in 0 ..< ((1 << d) - 1) {
            let mask = UInt64(raw)
            let vS = try finiteValue(for: mask, in: values)
            let coeff = coeffs[mask.nonzeroBitCount]
            for i in 0 ..< d {
                let bit = UInt64(1) << UInt64(i)
                if (mask & bit) == 0 {
                    phi[i] += coeff * (try finiteValue(for: mask | bit, in: values) - vS)
                }
            }
        }
        return try buildFirstOrderSolution(plan: plan, vEmpty: vEmpty, vFull: vFull, phi: phi, values: values)
    }

    private static func solvePairedKernel(
        plan: ShapleySamplingPlan, vEmpty: Double, vFull: Double, values: [UInt64: Double]
    ) throws(BasaltError) -> ShapleySolution {
        let d = plan.featureCount
        let obs = makePolyObservations(plan: plan, vEmpty: vEmpty, vFull: vFull, values: values)
        let explanation = try PolySHAPCore.solve(
            featureCount: d,
            observations: obs,
            config: PolySHAPConfig(frontier: .full(order: 1), kernel: .shapley, index: .shapley),
            isExact: plan.isExhaustive
        )
        var phi = Array(repeating: 0.0, count: d)
        for entry in explanation.entries where entry.subset.order == 1 {
            phi[entry.subset.indices[0]] = entry.value
        }
        return try buildFirstOrderSolution(plan: plan, vEmpty: vEmpty, vFull: vFull, phi: phi, values: values)
    }

    private static func solveOddSHAP(
        plan: ShapleySamplingPlan, vEmpty: Double, vFull: Double, values: [UInt64: Double]
    ) throws(BasaltError) -> ShapleySolution {
        let d = plan.featureCount
        var oddObs: [CoalitionObservation] = [
            CoalitionObservation(mask: .empty(featureCount: d), value: vEmpty, weight: 1.0),
            CoalitionObservation(mask: .full(featureCount: d), value: vFull, weight: 1.0),
        ]
        oddObs.reserveCapacity(plan.pairedMasks.count * 2 + 2)
        for pair in plan.pairedMasks {
            oddObs.append(CoalitionObservation(
                mask: .fromBitmask(pair.mask, featureCount: d),
                value: values[pair.mask] ?? vEmpty,
                weight: pair.weight
            ))
            oddObs.append(CoalitionObservation(
                mask: .fromBitmask(pair.complement, featureCount: d),
                value: values[pair.complement] ?? vEmpty,
                weight: pair.weight
            ))
        }
        let explanation = try OddSHAPCore.solve(
            featureCount: d,
            observations: oddObs,
            config: OddSHAPConfig(maxOrder: 1),
            isExact: plan.isExhaustive
        )
        var phi = Array(repeating: 0.0, count: d)
        for entry in explanation.entries where entry.subset.order == 1 {
            phi[entry.subset.indices[0]] = entry.value
        }
        guard phi.allSatisfy(\.isFinite) else { throw .inferenceError("shapley: non-finite OddSHAP solution") }
        let rows = plan.pairedMasks.map { pair -> (Double, Double, Double) in
            let y = (values[pair.mask] ?? 0) - (values[pair.complement] ?? 0)
            let pred = (0 ..< d).reduce(0.0) { acc, i in
                acc + ((pair.mask & (UInt64(1) << UInt64(i))) != 0 ? phi[i] : -phi[i])
            }
            return (y, pred, pair.weight)
        }
        return ShapleySolution(
            estimator: .oddSHAP, baselineValue: vEmpty, fullValue: vFull, mainEffects: phi
        ).withDiagnostics(
            efficiencyError: explanation.efficiencyError, rSquared: weightedR2(rows), coalitionCount: plan.evaluationCount
        )
    }

    private static func solveFaithSHAP2(
        plan: ShapleySamplingPlan, vEmpty: Double, vFull: Double, values: [UInt64: Double]
    ) throws(BasaltError) -> ShapleySolution {
        let d = plan.featureCount
        let obs = makePolyObservations(plan: plan, vEmpty: vEmpty, vFull: vFull, values: values)
        let explanation = try PolySHAPCore.solve(
            featureCount: d,
            observations: obs,
            config: PolySHAPConfig(frontier: .full(order: 2), kernel: .shapley, index: .faithSHAP),
            isExact: plan.isExhaustive
        )
        var phi = Array(repeating: 0.0, count: d)
        var pairs: [ShapleyPairwiseInteraction] = []
        var pairValues: [(first: Int, second: Int, val: Double)] = []
        for entry in explanation.entries {
            if entry.subset.order == 1 {
                phi[entry.subset.indices[0]] = entry.value
            } else if entry.subset.order == 2 {
                let first = entry.subset.indices[0]
                let second = entry.subset.indices[1]
                pairs.append(ShapleyPairwiseInteraction(first: first, second: second, value: entry.value))
                pairValues.append((first, second, entry.value))
            }
        }
        guard phi.allSatisfy(\.isFinite), pairs.allSatisfy(\.value.isFinite) else {
            throw .inferenceError("shapley: non-finite Faith-SHAP solution")
        }
        let rows = plan.weightedSamples.map { sample -> (Double, Double, Double) in
            var pred = (0 ..< d).reduce(0.0) { acc, i in
                (sample.mask & (UInt64(1) << UInt64(i))) != 0 ? acc + phi[i] : acc
            }
            for item in pairValues {
                let bits = (UInt64(1) << UInt64(item.first)) | (UInt64(1) << UInt64(item.second))
                if (sample.mask & bits) == bits { pred += item.val }
            }
            return ((values[sample.mask] ?? 0) - vEmpty, pred, sample.weight)
        }
        return ShapleySolution(
            estimator: .faithSHAP, baselineValue: vEmpty, fullValue: vFull, mainEffects: phi,
            pairwiseInteractions: rankInteractions(pairs)
        ).withDiagnostics(
            efficiencyError: explanation.efficiencyError, rSquared: weightedR2(rows), coalitionCount: plan.evaluationCount
        )
    }

    private static func makePolyObservations(
        plan: ShapleySamplingPlan, vEmpty: Double, vFull: Double, values: [UInt64: Double]
    ) -> [CoalitionObservation] {
        let d = plan.featureCount
        var obs: [CoalitionObservation] = [
            CoalitionObservation(mask: .empty(featureCount: d), value: vEmpty, weight: 1.0),
            CoalitionObservation(mask: .full(featureCount: d), value: vFull, weight: 1.0),
        ]
        obs.reserveCapacity(plan.weightedSamples.count + 2)
        for sample in plan.weightedSamples {
            obs.append(CoalitionObservation(
                mask: .fromBitmask(sample.mask, featureCount: d),
                value: values[sample.mask] ?? vEmpty,
                weight: sample.weight
            ))
        }
        return obs
    }
}

extension ShapleyRegressionCore {
    private static func buildFirstOrderSolution(
        plan: ShapleySamplingPlan, vEmpty: Double, vFull: Double, phi: [Double], values: [UInt64: Double]
    ) throws(BasaltError) -> ShapleySolution {
        guard phi.allSatisfy(\.isFinite) else { throw .inferenceError("shapley: non-finite attributions") }
        let d = phi.count
        let rows = plan.weightedSamples.map { sample -> (Double, Double, Double) in
            let pred = (0 ..< d).reduce(0.0) { acc, i in
                (sample.mask & (UInt64(1) << UInt64(i))) != 0 ? acc + phi[i] : acc
            }
            return ((values[sample.mask] ?? 0) - vEmpty, pred, sample.weight)
        }
        return ShapleySolution(
            estimator: plan.estimator, baselineValue: vEmpty, fullValue: vFull, mainEffects: phi
        ).withDiagnostics(
            efficiencyError: abs(phi.reduce(0, +) - (vFull - vEmpty)), rSquared: weightedR2(rows), coalitionCount: plan.evaluationCount
        )
    }

    private static func weightedR2(_ rows: [(y: Double, pred: Double, w: Double)]) -> Double {
        let totalW = rows.reduce(0.0) { $0 + $1.w }
        guard totalW > 0 else { return 1.0 }
        let meanY = rows.reduce(0.0) { $0 + $1.w * $1.y } / totalW
        var ssTot = 0.0
        var ssRes = 0.0
        for row in rows {
            ssTot += row.w * (row.y - meanY) * (row.y - meanY)
            ssRes += row.w * (row.y - row.pred) * (row.y - row.pred)
        }
        if ssTot <= 1e-15 { return ssRes <= 1e-15 ? 1.0 : 0.0 }
        let r2 = 1.0 - (ssRes / ssTot)
        return r2.isFinite ? r2 : 0.0
    }
}
