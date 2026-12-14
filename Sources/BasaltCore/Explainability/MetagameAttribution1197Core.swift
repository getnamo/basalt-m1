import Foundation

public protocol CoalitionFirstOrderExplainer: Sendable {
    var featureCount: Int { get }
    func attribute(coalition: CoalitionMask) throws(BasaltError) -> [Double]
}

public struct ShapleyClosureExplainer1197<Game: SyncCoalitionGame>: CoalitionFirstOrderExplainer, Sendable {
    public let game: Game
    public let budget: Int
    public let seed: UInt64

    public var featureCount: Int { game.featureCount }

    public init(game: Game, budget: Int = 128, seed: UInt64 = 42) {
        self.game = game
        self.budget = budget
        self.seed = seed
    }

    public func attribute(coalition: CoalitionMask) throws(BasaltError) -> [Double] {
        let d = game.featureCount
        let active = coalition.activeIndices
        if active.isEmpty { return Array(repeating: 0.0, count: d) }
        if active.count == 1 {
            let emptyVal = try game.evaluate(CoalitionMask.empty(featureCount: d))
            let singleVal = try game.evaluate(coalition)
            var out = Array(repeating: 0.0, count: d)
            out[active[0]] = singleVal - emptyVal
            return out
        }
        let restricted = RestrictedCoalitionGame1197(game: game, activeIndices: active)
        let config = PolySHAPConfig(
            frontier: .full(order: 1), kernel: .shapley, index: .shapley,
            budget: budget, paired: true, seed: seed
        )
        let exp = try PolySHAPCore.explain(game: restricted, config: config)
        var out = Array(repeating: 0.0, count: d)
        for entry in exp.entries {
            if let localIdx = entry.subset.indices.first, localIdx < active.count {
                out[active[localIdx]] = entry.value
            }
        }
        return out
    }
}

private struct RestrictedCoalitionGame1197<Game: SyncCoalitionGame>: SyncCoalitionGame {
    let game: Game
    let activeIndices: [Int]
    var featureCount: Int { activeIndices.count }

    func evaluate(_ coalition: CoalitionMask) throws(BasaltError) -> Double {
        var lifted = CoalitionMask.empty(featureCount: game.featureCount)
        for localIdx in coalition.activeIndices where localIdx < activeIndices.count {
            lifted.insert(activeIndices[localIdx])
        }
        return try game.evaluate(lifted)
    }
}

public enum Metagame1197Solver: Sendable {
    public static func decompose(
        explainer: some CoalitionFirstOrderExplainer,
        budget: Int = 256,
        seed: UInt64 = 42,
        featureLabels: [String]? = nil
    ) throws(BasaltError) -> MetagameSummary {
        let d = explainer.featureCount
        guard (1 ... ExplainabilityLimits.maxFeatures).contains(d) else {
            throw .invalidRequestStructure(details: "Metagame featureCount must be in 1...\(ExplainabilityLimits.maxFeatures)")
        }
        guard (ExplainabilityLimits.minBudget ... ExplainabilityLimits.maxBudget).contains(budget) else {
            throw .invalidRequestStructure(details: "Metagame budget must be in \(ExplainabilityLimits.minBudget)...\(ExplainabilityLimits.maxBudget)")
        }
        let labels = featureLabels ?? (0 ..< d).map { "f\($0)" }
        let grandPhi = try explainer.attribute(coalition: CoalitionMask.full(featureCount: d))
        guard grandPhi.count == d, grandPhi.allSatisfy(\.isFinite) else {
            throw .inferenceError("Metagame base explainer returned invalid attribution vector")
        }
        if d == 1 {
            let entry = DirectedMetaInteraction(source: 0, target: 0, value: grandPhi[0], label: "\(labels[0]) -> \(labels[0])")
            return MetagameSummary(
                directedMatrix: [[grandPhi[0]]],
                firstOrderValues: grandPhi,
                maxHierarchicalEfficiencyError: 0.0,
                totalEfficiencyError: 0.0,
                topDirectedInteractions: [entry],
                comparisons: []
            )
        }
        let samples = try evaluateCoalitionAttributions(explainer: explainer, featureCount: d, budget: budget, seed: seed, grandPhi: grandPhi)
        let matrix = try solveDirectedMatrix(featureCount: d, samples: samples, grandPhi: grandPhi)
        return buildSummary(matrix: matrix, firstOrder: grandPhi, labels: labels)
    }

    private static func evaluateCoalitionAttributions(
        explainer: some CoalitionFirstOrderExplainer,
        featureCount d: Int,
        budget: Int,
        seed: UInt64,
        grandPhi: [Double]
    ) throws(BasaltError) -> [CoalitionMask: [Double]] {
        let fullMask = CoalitionMask.full(featureCount: d)
        var table: [CoalitionMask: [Double]] = [fullMask: grandPhi]
        if d <= 10, (1 << d) <= budget {
            for bits in 1 ..< ((1 << d) - 1) {
                let mask = CoalitionMask.fromBitmask(UInt64(bits), featureCount: d)
                table[mask] = try explainer.attribute(coalition: mask)
            }
            return table
        }
        for i in 0 ..< d {
            var singleton = CoalitionMask.empty(featureCount: d)
            singleton.insert(i)
            table[singleton] = try explainer.attribute(coalition: singleton)
        }
        let remaining = max(2, budget - d - 1)
        let plan = try CoalitionSampler.sample(featureCount: d, budget: remaining, kernel: .shapley, paired: true, seed: seed)
        for mask in plan.coalitions where !mask.isEmpty && table[mask] == nil {
            table[mask] = try explainer.attribute(coalition: mask)
        }
        return table
    }

    private static func solveDirectedMatrix(
        featureCount d: Int,
        samples: [CoalitionMask: [Double]],
        grandPhi: [Double]
    ) throws(BasaltError) -> [[Double]] {
        var matrix = Array(repeating: Array(repeating: 0.0, count: d), count: d)
        for target in 0 ..< d {
            var singleton = CoalitionMask.empty(featureCount: d)
            singleton.insert(target)
            let selfVal = samples[singleton]?[target] ?? 0.0
            matrix[target][target] = selfVal
            let others = (0 ..< d).filter { $0 != target }
            let subObservations = buildTargetObservations(target: target, others: others, samples: samples)
            let subConfig = PolySHAPConfig(
                frontier: .full(order: 1), kernel: .shapley, index: .shapley,
                budget: max(ExplainabilityLimits.minBudget, subObservations.count), paired: true, seed: 42
            )
            let subExplanation = try PolySHAPCore.solve(
                featureCount: others.count,
                observations: subObservations,
                config: subConfig,
                isExact: subObservations.count == (1 << others.count)
            )
            for (localIdx, source) in others.enumerated() {
                matrix[target][source] = subExplanation.entries[localIdx].value
            }
        }
        return matrix
    }

    private static func buildTargetObservations(
        target: Int,
        others: [Int],
        samples: [CoalitionMask: [Double]]
    ) -> [CoalitionObservation] {
        let subCount = others.count
        var out: [CoalitionObservation] = []
        for (mask, phi) in samples where mask.contains(target) {
            var subMask = CoalitionMask.empty(featureCount: subCount)
            for (localIdx, origIdx) in others.enumerated() where mask.contains(origIdx) {
                subMask.insert(localIdx)
            }
            let w = (subMask.isEmpty || subMask.isFull)
                ? 0.0
                : LogCombinatorics.shapleyKernelWeight(featureCount: subCount, size: subMask.count)
            out.append(CoalitionObservation(mask: subMask, value: phi[target], weight: w))
        }
        return out
    }

    private static func buildSummary(
        matrix: [[Double]],
        firstOrder: [Double],
        labels: [String]
    ) -> MetagameSummary {
        let d = firstOrder.count
        var maxRowErr = 0.0
        var totalMatrixSum = 0.0
        var directed: [DirectedMetaInteraction] = []
        directed.reserveCapacity(d * d)
        for i in 0 ..< d {
            let rowSum = matrix[i].reduce(0.0, +)
            maxRowErr = max(maxRowErr, abs(rowSum - firstOrder[i]))
            totalMatrixSum += rowSum
            for j in 0 ..< d {
                let text = "\(labels[j]) -> \(labels[i])"
                directed.append(DirectedMetaInteraction(source: j, target: i, value: matrix[i][j], label: text))
            }
        }
        let sorted = directed.sorted { abs($0.value) > abs($1.value) }
        return MetagameSummary(
            directedMatrix: matrix,
            firstOrderValues: firstOrder,
            maxHierarchicalEfficiencyError: maxRowErr,
            totalEfficiencyError: abs(totalMatrixSum - firstOrder.reduce(0.0, +)),
            topDirectedInteractions: sorted,
            comparisons: []
        )
    }
}

public struct NamedAttributionVector1197: Sendable, Equatable, Codable {
    public var name: String
    public var values: [Double]
    public var baselineValue: Double
    public var grandCoalitionValue: Double

    public init(name: String, values: [Double], baselineValue: Double = 0.0, grandCoalitionValue: Double = 0.0) {
        self.name = name
        self.values = values
        self.baselineValue = baselineValue
        self.grandCoalitionValue = grandCoalitionValue
    }
}

public struct ExplainerPairComparison: Sendable, Equatable, Codable {
    public var left: String
    public var right: String
    public var spearmanRankCorrelation: Double
    public var pearsonCorrelation: Double
    public var signAgreement: Double
    public var topKOverlap: Double
    public var l2Distance: Double = 0.0
    public var leftEfficiencyResidual: Double = 0.0
    public var rightEfficiencyResidual: Double = 0.0

    public init(
        left: String,
        right: String,
        spearmanRankCorrelation: Double,
        pearsonCorrelation: Double,
        signAgreement: Double,
        topKOverlap: Double
    ) {
        self.left = left
        self.right = right
        self.spearmanRankCorrelation = spearmanRankCorrelation
        self.pearsonCorrelation = pearsonCorrelation
        self.signAgreement = signAgreement
        self.topKOverlap = topKOverlap
    }

    public func withResiduals(
        l2Distance: Double,
        leftEfficiencyResidual: Double,
        rightEfficiencyResidual: Double
    ) -> ExplainerPairComparison {
        var copy = self
        copy.l2Distance = l2Distance
        copy.leftEfficiencyResidual = leftEfficiencyResidual
        copy.rightEfficiencyResidual = rightEfficiencyResidual
        return copy
    }
}

public enum MetagameComparison1197Core: Sendable {
    public static func compareAll(
        _ attributions: [NamedAttributionVector1197],
        topK: Int = 5
    ) throws(BasaltError) -> [ExplainerPairComparison] {
        guard attributions.count >= 2 else { return [] }
        let d = attributions[0].values.count
        guard d >= 1 else {
            throw .invalidRequestStructure(details: "MetagameComparison requires non-empty attribution vectors")
        }
        for vec in attributions {
            guard vec.values.count == d, vec.values.allSatisfy(\.isFinite) else {
                throw .invalidRequestStructure(details: "MetagameComparison vectors must have matching finite lengths")
            }
        }
        var out: [ExplainerPairComparison] = []
        for i in 0 ..< attributions.count {
            for j in (i + 1) ..< attributions.count {
                let a = attributions[i]
                let b = attributions[j]
                let leftErr = abs(a.values.reduce(0.0, +) - (a.grandCoalitionValue - a.baselineValue))
                let rightErr = abs(b.values.reduce(0.0, +) - (b.grandCoalitionValue - b.baselineValue))
                out.append(ExplainerPairComparison(
                    left: a.name,
                    right: b.name,
                    spearmanRankCorrelation: spearman(a.values, b.values),
                    pearsonCorrelation: pearson(a.values, b.values),
                    signAgreement: signAgreement(a.values, b.values),
                    topKOverlap: topKOverlap(a.values, b.values, k: topK)
                ).withResiduals(
                    l2Distance: l2Distance(a.values, b.values),
                    leftEfficiencyResidual: leftErr,
                    rightEfficiencyResidual: rightErr
                ))
            }
        }
        return out
    }

    public static func spearman(_ a: [Double], _ b: [Double]) -> Double {
        pearson(averageRanks(a), averageRanks(b))
    }

    public static func pearson(_ a: [Double], _ b: [Double]) -> Double {
        guard a.count == b.count, !a.isEmpty else { return 0.0 }
        let n = Double(a.count)
        let meanA = a.reduce(0.0, +) / n
        let meanB = b.reduce(0.0, +) / n
        var num = 0.0
        var varA = 0.0
        var varB = 0.0
        for (x, y) in zip(a, b) {
            let dx = x - meanA
            let dy = y - meanB
            num += dx * dy
            varA += dx * dx
            varB += dy * dy
        }
        if varA <= 1e-18, varB <= 1e-18 {
            return zip(a, b).allSatisfy { abs($0 - $1) <= 1e-12 } ? 1.0 : 0.0
        }
        guard varA > 1e-18, varB > 1e-18 else { return 0.0 }
        return max(-1.0, min(1.0, num / Foundation.sqrt(varA * varB)))
    }

    public static func signAgreement(_ a: [Double], _ b: [Double]) -> Double {
        guard a.count == b.count, !a.isEmpty else { return 0.0 }
        var matches = 0
        for (x, y) in zip(a, b) {
            if (abs(x) <= 1e-12 && abs(y) <= 1e-12) || (x * y > 0.0) {
                matches += 1
            }
        }
        return Double(matches) / Double(a.count)
    }

    public static func topKOverlap(_ a: [Double], _ b: [Double], k: Int) -> Double {
        guard a.count == b.count, !a.isEmpty else { return 0.0 }
        let effK = max(1, min(k, a.count))
        let topA = Set(a.indices.sorted { abs(a[$0]) > abs(a[$1]) }.prefix(effK))
        let topB = Set(b.indices.sorted { abs(b[$0]) > abs(b[$1]) }.prefix(effK))
        return Double(topA.intersection(topB).count) / Double(effK)
    }

    public static func l2Distance(_ a: [Double], _ b: [Double]) -> Double {
        guard a.count == b.count else { return .infinity }
        return Foundation.sqrt(zip(a, b).reduce(0.0) { $0 + ($1.0 - $1.1) * ($1.0 - $1.1) })
    }

    private static func averageRanks(_ values: [Double]) -> [Double] {
        let sorted = values.indices.sorted { values[$0] < values[$1] }
        var ranks = Array(repeating: 0.0, count: values.count)
        var pos = 0
        while pos < sorted.count {
            var end = pos + 1
            while end < sorted.count, abs(values[sorted[end]] - values[sorted[pos]]) <= 1e-12 {
                end += 1
            }
            let avgRank = Double(pos + 1 + end) * 0.5
            for k in pos ..< end {
                ranks[sorted[k]] = avgRank
            }
            pos = end
        }
        return ranks
    }
}
