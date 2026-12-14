import Foundation

public struct Indices1196Config: Sendable, Equatable {
    public var index: ExtendedIndexKind
    public var maxOrder: Int
    public var banzhafP: Double
    public var archipelagoThreshold: Double
    public var isExact: Bool

    public init(
        index: ExtendedIndexKind,
        maxOrder: Int = 2,
        banzhafP: Double = 0.5,
        archipelagoThreshold: Double = 1e-4,
        isExact: Bool = false
    ) {
        self.index = index
        self.maxOrder = maxOrder
        self.banzhafP = banzhafP
        self.archipelagoThreshold = archipelagoThreshold
        self.isExact = isExact
    }
}

public enum HigherOrderIndices1196Solver: Sendable {
    public static func mobiusTransform(
        featureCount d: Int,
        observations: [CoalitionObservation]
    ) throws(BasaltError) -> (baseline: Double, grand: Double, dividends: [InteractionSubset: Double]) {
        guard (1 ... 14).contains(d) else {
            throw .invalidRequestStructure(details: "exact Mobius transform requires featureCount in 1...14")
        }
        let total = 1 << d
        var f = Array(repeating: Double.nan, count: total)
        for obs in observations where obs.mask.featureCount == d {
            var bits = 0
            for idx in obs.mask.activeIndices { bits |= (1 << idx) }
            f[bits] = obs.value
        }
        guard f.allSatisfy(\.isFinite) else {
            throw .invalidRequestStructure(details: "Mobius transform requires all \(total) coalition observations")
        }
        let grand = f[total - 1]
        for i in 0 ..< d {
            for mask in 0 ..< total where (mask & (1 << i)) != 0 {
                f[mask] -= f[mask ^ (1 << i)]
            }
        }
        var dividends: [InteractionSubset: Double] = [:]
        dividends.reserveCapacity(total - 1)
        for bits in 1 ..< total {
            var indices: [Int] = []
            for j in 0 ..< d where (bits & (1 << j)) != 0 { indices.append(j) }
            dividends[InteractionSubset(validatedSortedUnique: indices)] = f[bits]
        }
        return (baseline: f[0], grand: grand, dividends: dividends)
    }

    public static func dividedDifference(
        subset: InteractionSubset,
        at base: CoalitionMask,
        table: [CoalitionMask: Double]
    ) -> Double {
        let s = subset.order
        var sum = 0.0
        for bits in 0 ..< (1 << s) {
            var mask = base
            for pos in 0 ..< s where (bits & (1 << pos)) != 0 { mask.insert(subset.indices[pos]) }
            let sign = ((s - bits.nonzeroBitCount) & 1) == 0 ? 1.0 : -1.0
            sum += sign * (table[mask] ?? 0.0)
        }
        return sum
    }

    public static func solve(
        featureCount d: Int,
        observations: [CoalitionObservation],
        config: Indices1196Config
    ) throws(BasaltError) -> (explanation: InteractionExplanation, mobius: [InteractionEntry], archipelago: ArchipelagoReport?) {
        if isCompletePowerSet(observations, featureCount: d) {
            return try solveExactFromMobius(featureCount: d, observations: observations, config: config)
        }
        return try solveApproximate(featureCount: d, observations: observations, config: config)
    }

    public static func archipelago(
        featureCount d: Int,
        observations: [CoalitionObservation],
        threshold: Double
    ) throws(BasaltError) -> ArchipelagoReport {
        var table: [CoalitionMask: Double] = [:]
        for obs in observations where obs.mask.featureCount == d { table[obs.mask] = obs.value }
        let empty = CoalitionMask.empty(featureCount: d)
        let full = CoalitionMask.full(featureCount: d)
        guard let vEmpty = table[empty], let vFull = table[full] else {
            throw .invalidRequestStructure(details: "Archipelago requires empty and full coalition observations")
        }
        var adj = Array(repeating: Array(repeating: false, count: d), count: d)
        var scores: [ScreenedPairScore] = []
        for i in 0 ..< d {
            for j in (i + 1) ..< d {
                let s = pairArchScore(i: i, j: j, empty: empty, full: full, table: table)
                scores.append(ScreenedPairScore(first: i, second: j, score: s))
                if s > threshold { adj[i][j] = true; adj[j][i] = true }
            }
        }
        scores.sort { $0.score > $1.score }
        let islands = connectedComponents(featureCount: d, adj: adj)
        var entries: [InteractionEntry] = []
        var sum = 0.0
        for island in islands {
            let mask = CoalitionMask(featureCount: d, indices: island)
            let val = (table[mask] ?? vEmpty) - vEmpty
            sum += val
            entries.append(InteractionEntry(subset: InteractionSubset(validatedSortedUnique: island), value: val))
        }
        return ArchipelagoReport(pairwiseScores: scores, islands: islands, islandAttributions: entries, efficiencyError: abs(sum - (vFull - vEmpty)))
    }
}

extension HigherOrderIndices1196Solver {
    private static func isCompletePowerSet(_ observations: [CoalitionObservation], featureCount d: Int) -> Bool {
        guard d <= 14 else { return false }
        let expected = 1 << d
        guard observations.count >= expected else { return false }
        var seen: Set<CoalitionMask> = []
        for obs in observations where obs.mask.featureCount == d { seen.insert(obs.mask) }
        return seen.count == expected
    }

    private static func pairArchScore(
        i: Int,
        j: Int,
        empty: CoalitionMask,
        full: CoalitionMask,
        table: [CoalitionMask: Double]
    ) -> Double {
        var mIJ = empty; mIJ.insert(i); mIJ.insert(j)
        var mI = empty; mI.insert(i)
        var mJ = empty; mJ.insert(j)
        let d0 = (table[mIJ] ?? 0.0) - (table[mI] ?? 0.0) - (table[mJ] ?? 0.0) + (table[empty] ?? 0.0)
        var cIJ = full; cIJ.remove(i); cIJ.remove(j)
        var cI = full; cI.remove(i)
        var cJ = full; cJ.remove(j)
        let d1 = (table[full] ?? 0.0) - (table[cI] ?? 0.0) - (table[cJ] ?? 0.0) + (table[cIJ] ?? 0.0)
        return Foundation.sqrt(0.5 * (d0 * d0 + d1 * d1))
    }

    private static func connectedComponents(featureCount d: Int, adj: [[Bool]]) -> [[Int]] {
        var visited = Array(repeating: false, count: d)
        var islands: [[Int]] = []
        for start in 0 ..< d where !visited[start] {
            var comp: [Int] = []
            var queue = [start]
            visited[start] = true
            while let cur = queue.popLast() {
                comp.append(cur)
                for nxt in 0 ..< d where adj[cur][nxt] && !visited[nxt] {
                    visited[nxt] = true
                    queue.append(nxt)
                }
            }
            islands.append(comp.sorted())
        }
        return islands
    }

    private static func solveExactFromMobius(
        featureCount d: Int,
        observations: [CoalitionObservation],
        config: Indices1196Config
    ) throws(BasaltError) -> (explanation: InteractionExplanation, mobius: [InteractionEntry], archipelago: ArchipelagoReport?) {
        let m = try mobiusTransform(featureCount: d, observations: observations)
        let mobiusEntries = m.dividends.keys.sorted().map { InteractionEntry(subset: $0, value: m.dividends[$0] ?? 0.0) }
        if config.index == .archipelago {
            let arch = try archipelago(featureCount: d, observations: observations, threshold: config.archipelagoThreshold)
            let exp = InteractionExplanation(
                featureCount: d, baselineValue: m.baseline, grandCoalitionValue: m.grand,
                index: .faithSHAP, maxOrder: d, entries: arch.islandAttributions
            ).withDiagnostics(efficiencyError: arch.efficiencyError, evaluationsUsed: 1 << d, isExact: true)
            return (exp, mobiusEntries, arch)
        }
        if config.index == .faithBanzhaf {
            let exp = try solveFaithBanzhafWLS(featureCount: d, observations: observations, maxOrder: config.maxOrder, p: config.banzhafP, isExact: true)
            return (exp, mobiusEntries, nil)
        }
        let targetOrder = (config.index == .shapley || config.index == .kernelSHAP || config.index == .banzhaf) ? 1 : min(config.maxOrder, d)
        let subsets = try InteractionFrontier.full(order: targetOrder).subsets(featureCount: d)
        let entries = convertMobius(m.dividends, subsets: subsets, featureCount: d, config: config, maxOrder: targetOrder)
        let isEff = config.index == .shapley || config.index == .kernelSHAP || config.index == .stii || config.index == .kSII || config.index == .faithSHAP
        let effErr = isEff ? abs(entries.reduce(0.0) { $0 + $1.value } - (m.grand - m.baseline)) : 0.0
        let exp = InteractionExplanation(
            featureCount: d, baselineValue: m.baseline, grandCoalitionValue: m.grand,
            index: mapKind(config.index), maxOrder: targetOrder, entries: entries
        ).withDiagnostics(efficiencyError: effErr, evaluationsUsed: 1 << d, isExact: true)
        return (exp, mobiusEntries, nil)
    }

    private static func convertMobius(
        _ dividends: [InteractionSubset: Double],
        subsets: [InteractionSubset],
        featureCount d: Int,
        config: Indices1196Config,
        maxOrder k: Int
    ) -> [InteractionEntry] {
        let allSubsets = dividends.keys.sorted()
        let allCoeffs = allSubsets.map { dividends[$0] ?? 0.0 }
        switch config.index {
        case .shapley, .kernelSHAP, .treeSHAP:
            return PolySHAPCore.mobiusToShapley(featureCount: d, subsets: allSubsets, coefficients: allCoeffs)
        case .sii:
            return subsets.map { target in
                let val = dividends.reduce(0.0) { $0 + (target.isSubset(of: $1.key) ? $1.value / Double($1.key.order - target.order + 1) : 0.0) }
                return InteractionEntry(subset: target, value: val)
            }
        case .kSII:
            let siiMap = Dictionary(uniqueKeysWithValues: subsets.map { target in
                (target, dividends.reduce(0.0) { $0 + (target.isSubset(of: $1.key) ? $1.value / Double($1.key.order - target.order + 1) : 0.0) })
            })
            return PolySHAPCore.siiToKSII(sii: siiMap, subsets: subsets, maxOrder: k)
        case .stii:
            return subsets.map { target in
                if target.order < k { return InteractionEntry(subset: target, value: dividends[target] ?? 0.0) }
                let val = dividends.reduce(0.0) { $0 + (target.isSubset(of: $1.key) ? $1.value / LogCombinatorics.binomial($1.key.order, k) : 0.0) }
                return InteractionEntry(subset: target, value: val)
            }
        case .faithSHAP:
            return subsets.map { target in
                let val = dividends.reduce(0.0) {
                    $0 + (target.isSubset(of: $1.key) ? LogCombinatorics.faithSHAPUnanimityWeight(unanimitySize: $1.key.order, subsetSize: target.order, maxOrder: k) * $1.value : 0.0)
                }
                return InteractionEntry(subset: target, value: val)
            }
        case .banzhaf, .bii:
            return subsets.map { target in
                let val = dividends.reduce(0.0) {
                    $0 + (target.isSubset(of: $1.key) ? Foundation.pow(config.banzhafP, Double($1.key.order - target.order)) * $1.value : 0.0)
                }
                return InteractionEntry(subset: target, value: val)
            }
        case .faithBanzhaf, .archipelago:
            return []
        }
    }
}

extension HigherOrderIndices1196Solver {
    private static func solveFaithBanzhafWLS(
        featureCount d: Int,
        observations: [CoalitionObservation],
        maxOrder k: Int,
        p: Double,
        isExact: Bool
    ) throws(BasaltError) -> InteractionExplanation {
        let subsets = try InteractionFrontier.full(order: min(k, d)).subsets(featureCount: d)
        var design: [[Double]] = []
        var targets: [Double] = []
        var weights: [Double] = []
        for obs in observations where obs.mask.featureCount == d {
            var row = Array(repeating: 0.0, count: subsets.count + 1)
            row[0] = 1.0
            for (j, subset) in subsets.enumerated() where obs.mask.isSuperset(of: subset) { row[j + 1] = 1.0 }
            let w = obs.weight > 0.0 ? obs.weight : Foundation.pow(p, Double(obs.mask.count)) * Foundation.pow(1.0 - p, Double(d - obs.mask.count))
            design.append(row)
            targets.append(obs.value)
            weights.append(w)
        }
        let sol = try ConstrainedWLSSolver.solve(design: design, targets: targets, weights: weights, constraint: nil)
        let entries = subsets.enumerated().map { InteractionEntry(subset: $1, value: sol.coefficients[$0 + 1]) }
        let emptyVal = observations.first { $0.mask.isEmpty }?.value ?? sol.coefficients[0]
        let fullVal = observations.first { $0.mask.isFull }?.value ?? (emptyVal + entries.reduce(0.0) { $0 + $1.value })
        return InteractionExplanation(
            featureCount: d, baselineValue: emptyVal, grandCoalitionValue: fullVal,
            index: .banzhaf, maxOrder: k, entries: entries
        ).withDiagnostics(efficiencyError: 0.0, evaluationsUsed: observations.count, isExact: isExact, conditionNumberEstimate: sol.conditionNumberEstimate, ridgeApplied: sol.ridgeApplied)
    }

    private static func solveApproximate(
        featureCount d: Int,
        observations: [CoalitionObservation],
        config: Indices1196Config
    ) throws(BasaltError) -> (explanation: InteractionExplanation, mobius: [InteractionEntry], archipelago: ArchipelagoReport?) {
        if config.index == .archipelago {
            let arch = try archipelago(featureCount: d, observations: observations, threshold: config.archipelagoThreshold)
            let emptyVal = observations.first { $0.mask.isEmpty }?.value ?? 0.0
            let fullVal = observations.first { $0.mask.isFull }?.value ?? 0.0
            let exp = InteractionExplanation(
                featureCount: d, baselineValue: emptyVal, grandCoalitionValue: fullVal,
                index: .faithSHAP, maxOrder: d, entries: arch.islandAttributions
            ).withDiagnostics(efficiencyError: arch.efficiencyError, evaluationsUsed: observations.count, isExact: false)
            return (exp, [], arch)
        }
        if config.index == .faithBanzhaf {
            return (try solveFaithBanzhafWLS(featureCount: d, observations: observations, maxOrder: config.maxOrder, p: config.banzhafP, isExact: false), [], nil)
        }
        let targetOrder = (config.index == .shapley || config.index == .kernelSHAP || config.index == .banzhaf) ? 1 : min(config.maxOrder, d)
        let polyIndex: InteractionIndexKind = config.index == .stii ? .faithSHAP : mapKind(config.index)
        let kernel: CoalitionKernel = (config.index == .banzhaf || config.index == .bii) ? .banzhaf(p: config.banzhafP) : .shapley
        let polyCfg = PolySHAPConfig(frontier: .full(order: targetOrder), kernel: kernel, index: polyIndex, budget: max(ExplainabilityLimits.minBudget, observations.count))
        var exp = try PolySHAPCore.solve(featureCount: d, observations: observations, config: polyCfg, isExact: config.isExact)
        if config.index == .stii {
            let dividends = Dictionary(uniqueKeysWithValues: exp.entries.map { ($0.subset, $0.value) })
            let subsets = exp.entries.map(\.subset)
            exp.entries = subsets.map { target in
                if target.order < targetOrder { return InteractionEntry(subset: target, value: dividends[target] ?? 0.0) }
                let val = dividends.reduce(0.0) { $0 + (target.isSubset(of: $1.key) ? $1.value / LogCombinatorics.binomial($1.key.order, targetOrder) : 0.0) }
                return InteractionEntry(subset: target, value: val)
            }
        }
        return (exp, [], nil)
    }

    private static func mapKind(_ index: ExtendedIndexKind) -> InteractionIndexKind {
        switch index {
        case .shapley, .kernelSHAP, .treeSHAP: .shapley
        case .sii: .sii
        case .kSII: .kSII
        case .stii, .faithSHAP, .archipelago: .faithSHAP
        case .banzhaf, .bii, .faithBanzhaf: .banzhaf
        }
    }
}

public enum ScreeningAndIndices1196Runner: Sendable {
    public static func run(_ request: ScreeningAndIndices1196Request) throws(BasaltError) -> ScreeningAndIndices1196Report {
        try request.validate()
        if let method = request.screeningMethod {
            let dataset = try resolveDataset(from: request)
            let pairs = try InteractionScreening1196Solver.screen(
                dataset: dataset, method: method, hierarchy: request.hierarchy,
                ensemble: request.treeEnsemble, seed: request.seed
            )
            let d = dataset.featureCount
            let labels = dataset.featureLabels ?? (0 ..< d).map { "f\($0)" }
            var report = ScreeningAndIndices1196Report(
                index: request.index, removalSemantics: request.semantics, screeningMethod: method,
                featureCount: d, featureLabels: labels
            )
            report.screenedPairs = Array(pairs.prefix(request.topK))
            return report
        }
        if request.index == .treeSHAP {
            return try runTreeSHAP(request)
        }
        if let game = request.game {
            let index = request.index ?? .faithSHAP
            let cfg = Indices1196Config(index: index, maxOrder: request.maxOrder, banzhafP: request.banzhafP, archipelagoThreshold: request.archipelagoThreshold)
            let solved = try HigherOrderIndices1196Solver.solve(featureCount: game.featureCount, observations: game.observations, config: cfg)
            let labels = game.featureLabels ?? (0 ..< game.featureCount).map { "f\($0)" }
            return buildReport(
                header: ReportHeader1196(index: index, semantics: request.semantics, labels: labels),
                solved: ReportSolved1196(explanation: solved.explanation, mobius: solved.mobius, archipelago: solved.archipelago),
                topK: request.topK
            )
        }
        return try runTabularPredictor(request)
    }

    private static func resolveDataset(from request: ScreeningAndIndices1196Request) throws(BasaltError) -> TabularDataset {
        if let ds = request.dataset { return ds }
        if let bg = request.background, !bg.isEmpty {
            return TabularDataset(samples: bg, targets: Array(repeating: 0.0, count: bg.count))
        }
        throw .invalidRequestStructure(details: "screening requires dataset (or background for h_statistic)")
    }

    private static func runTreeSHAP(_ request: ScreeningAndIndices1196Request) throws(BasaltError) -> ScreeningAndIndices1196Report {
        let ensemble: ContinuousTreeEnsemble
        if let trees = request.treeEnsemble {
            ensemble = trees
        } else if case .trees(let trees)? = request.predictor {
            ensemble = trees
        } else {
            throw .invalidRequestStructure(details: "tree_shap requires treeEnsemble or predictor.trees")
        }
        guard let sample = request.sample else {
            throw .invalidRequestStructure(details: "tree_shap requires sample")
        }
        let d = ensemble.featureCount
        let labels = (0 ..< d).map { "f\($0)" }
        let bg = request.background ?? request.baseline.map { [$0] } ?? []
        let phi: [Double]
        let baseVal: Double
        if request.treeMode == .interventional {
            phi = try TreeSHAP1196Solver.solveInterventional(ensemble: ensemble, sample: sample, background: bg)
            baseVal = bg.reduce(0.0) { $0 + ensemble.predict($1) } / Double(max(1, bg.count))
        } else {
            phi = try TreeSHAP1196Solver.solvePathDependent(ensemble: ensemble, sample: sample)
            baseVal = ensemble.predictCoverWeighted(CoalitionMask.empty(featureCount: d), sample: sample)
        }
        let grandVal = ensemble.predict(sample)
        let entries = phi.enumerated().map { InteractionEntry(subset: InteractionSubset(validatedSortedUnique: [$0]), value: $1, label: labels[$0]) }
        var report = ScreeningAndIndices1196Report(
            index: .treeSHAP, removalSemantics: request.semantics, screeningMethod: nil,
            featureCount: d, featureLabels: labels
        )
        report.baselineValue = baseVal
        report.grandCoalitionValue = grandVal
        report.efficiencyError = abs(phi.reduce(0.0, +) - (grandVal - baseVal))
        report.evaluationsUsed = max(1, bg.count)
        report.isExact = true
        report.entries = entries
        return report
    }

    private static func runTabularPredictor(_ request: ScreeningAndIndices1196Request) throws(BasaltError) -> ScreeningAndIndices1196Report {
        let predictor = request.predictor ?? request.treeEnsemble.map(TabularPredictor.trees)
        guard let predictor, let sample = request.sample else {
            throw .invalidRequestStructure(details: "tabular attribution requires predictor/treeEnsemble and sample")
        }
        let bg = request.background ?? request.baseline.map { [$0] } ?? [Array(repeating: 0.0, count: sample.count)]
        let opts = TabularRemovalOptions(semantics: request.semantics, conditionalSamples: request.conditionalSamples, seed: request.seed)
        let game = try TabularRemovalGame(predictor: predictor, targetSample: sample, baseline: request.baseline, background: bg, options: opts)
        let index = request.index ?? .faithSHAP
        let kernel: CoalitionKernel = (index == .banzhaf || index == .bii || index == .faithBanzhaf) ? .banzhaf(p: request.banzhafP) : .shapley
        let plan = try CoalitionSampler.sample(featureCount: game.featureCount, budget: request.budget, kernel: kernel, paired: request.paired, seed: request.seed)
        let values = try (game as any SyncCoalitionGame).evaluate(plan.coalitions)
        let obs = zip(plan.coalitions, zip(values, plan.weights)).map { CoalitionObservation(mask: $0, value: $1.0, weight: $1.1) }
        let cfg = Indices1196Config(index: index, maxOrder: request.maxOrder, banzhafP: request.banzhafP, archipelagoThreshold: request.archipelagoThreshold, isExact: plan.isExact)
        let solved = try HigherOrderIndices1196Solver.solve(featureCount: game.featureCount, observations: obs, config: cfg)
        let labels = (0 ..< game.featureCount).map { "f\($0)" }
        return buildReport(
            header: ReportHeader1196(index: index, semantics: request.semantics, labels: labels),
            solved: ReportSolved1196(explanation: solved.explanation, mobius: solved.mobius, archipelago: solved.archipelago),
            topK: request.topK
        )
    }

    private struct ReportHeader1196 {
        let index: ExtendedIndexKind
        let semantics: RemovalSemantics
        let labels: [String]
    }

    private struct ReportSolved1196 {
        let explanation: InteractionExplanation
        let mobius: [InteractionEntry]
        let archipelago: ArchipelagoReport?
    }

    private static func buildReport(
        header: ReportHeader1196,
        solved: ReportSolved1196,
        topK: Int
    ) -> ScreeningAndIndices1196Report {
        var report = ScreeningAndIndices1196Report(
            index: header.index, removalSemantics: header.semantics, screeningMethod: nil,
            featureCount: solved.explanation.featureCount, featureLabels: header.labels
        )
        report.populateSolved(
            explanation: solved.explanation, mobiusDividends: solved.mobius,
            archipelago: solved.archipelago, topK: topK
        )
        return report
    }
}
