import Foundation

public enum InteractionScreening1196Solver: Sendable {
    public static func screen(
        dataset: TabularDataset,
        method: ScreeningMethod,
        hierarchy: HierarchyConstraint = .strong,
        ensemble: ContinuousTreeEnsemble? = nil,
        seed: UInt64 = 42
    ) throws(BasaltError) -> [ScreenedPairScore] {
        try dataset.validate()
        guard dataset.featureCount >= 2 else { return [] }
        switch method {
        case .hStatistic: return try hStatistic(dataset: dataset, ensemble: ensemble, seed: seed)
        case .ruleFit: return ruleFit(dataset: dataset, seed: seed)
        case .additiveGroves: return additiveGroves(dataset: dataset, seed: seed)
        case .hierLASSO: return hierLASSO(dataset: dataset, hierarchy: hierarchy)
        case .ifor: return ifor(dataset: dataset, seed: seed)
        case .siri: return siri(dataset: dataset)
        }
    }

    public static func hStatistic(
        dataset: TabularDataset,
        ensemble: ContinuousTreeEnsemble? = nil,
        seed: UInt64 = 42
    ) throws(BasaltError) -> [ScreenedPairScore] {
        try dataset.validate()
        let d = dataset.featureCount
        let labels = dataset.featureLabels ?? (0 ..< d).map { "f\($0)" }
        let model: ContinuousTreeEnsemble
        if let ensemble {
            try ensemble.validate()
            model = ensemble
        } else {
            model = CARTRegressionBuilder.fit(dataset: dataset, options: CARTFitOptions(treeCount: 24, maxDepth: 3, learningRate: 0.15, seed: seed)).ensemble
        }
        let rows = Array(dataset.samples.prefix(48))
        let pd1 = (0 ..< d).map { f in centeredPD1(model: model, rows: rows, feature: f) }
        var out: [ScreenedPairScore] = []
        for i in 0 ..< d {
            for j in (i + 1) ..< d {
                let pd2 = centeredPD2(model: model, rows: rows, first: i, second: j)
                var num = 0.0
                var den = 0.0
                for r in 0 ..< rows.count {
                    let diff = pd2[r] - pd1[i][r] - pd1[j][r]
                    num += diff * diff
                    den += pd2[r] * pd2[r]
                }
                let h = den > 1e-12 ? Foundation.sqrt(max(0.0, num / den)) : 0.0
                out.append(ScreenedPairScore(first: i, second: j, score: h, labels: [labels[i], labels[j]]))
            }
        }
        return out.sorted { $0.score > $1.score }
    }

    public static func ruleFit(dataset: TabularDataset, seed: UInt64 = 42) -> [ScreenedPairScore] {
        let d = dataset.featureCount
        let n = dataset.samples.count
        let labels = dataset.featureLabels ?? (0 ..< d).map { "f\($0)" }
        let fit = CARTRegressionBuilder.fit(dataset: dataset, options: CARTFitOptions(treeCount: 24, maxDepth: 3, learningRate: 0.15, seed: seed))
        var columns: [[Double]] = (0 ..< d).map { j in standardize(dataset.samples.map { $0[j] }) }
        var ruleFeatures: [[Int]] = []
        var seenKeys: Set<String> = []
        for path in fit.paths where path.features.count >= 2 {
            let distinct = Array(Set(path.features)).sorted()
            guard distinct.count >= 2 else { continue }
            let key = zip(path.features, zip(path.thresholds, path.goLeft)).map { "\($0):\($1.0):\($1.1)" }.joined(separator: ",")
            guard seenKeys.insert(key).inserted else { continue }
            let col = dataset.samples.map { row -> Double in
                for k in 0 ..< path.features.count {
                    let v = row[path.features[k]]
                    let t = path.thresholds[k]
                    if path.goLeft[k] ? (v > t) : (v <= t) { return 0.0 }
                }
                return 1.0
            }
            let support = col.reduce(0.0, +)
            guard support >= 1.0, support <= Double(n - 1) else { continue }
            columns.append(standardize(col))
            ruleFeatures.append(distinct)
        }
        let yCentered = center(dataset.targets)
        let weights = coordinateLASSO(columns: columns, target: yCentered, lambdaFraction: 0.04, passes: 30)
        var pairScores: [Int: Double] = [:]
        for (idx, feats) in ruleFeatures.enumerated() {
            let w = abs(weights[d + idx])
            guard w > 0.0 else { continue }
            let share = w / Double(feats.count * (feats.count - 1) / 2)
            for a in 0 ..< feats.count {
                for b in (a + 1) ..< feats.count {
                    pairScores[feats[a] * d + feats[b], default: 0.0] += share
                }
            }
        }
        return rankedPairs(d: d, labels: labels, scoreForPair: { pairScores[$0 * d + $1] ?? 0.0 })
    }

    public static func additiveGroves(dataset: TabularDataset, seed: UInt64 = 42) -> [ScreenedPairScore] {
        let d = dataset.featureCount
        let labels = dataset.featureLabels ?? (0 ..< d).map { "f\($0)" }
        let fullFit = CARTRegressionBuilder.fit(dataset: dataset, options: CARTFitOptions(treeCount: 20, maxDepth: 3, learningRate: 0.15, seed: seed))
        let mseFull = mse(ensemble: fullFit.ensemble, dataset: dataset)
        let varY = max(1e-12, variance(dataset.targets))
        return rankedPairs(d: d, labels: labels) { i, j in
            let restricted = CARTRegressionBuilder.fit(
                dataset: dataset,
                options: CARTFitOptions(treeCount: 20, maxDepth: 3, learningRate: 0.15, forbiddenPair: (i, j), seed: seed)
            )
            let mseRestr = mse(ensemble: restricted.ensemble, dataset: dataset)
            return max(0.0, mseRestr - mseFull) / varY
        }
    }
}

extension InteractionScreening1196Solver {
    public static func hierLASSO(dataset: TabularDataset, hierarchy: HierarchyConstraint = .strong) -> [ScreenedPairScore] {
        let d = dataset.featureCount
        let n = dataset.samples.count
        let labels = dataset.featureLabels ?? (0 ..< d).map { "f\($0)" }
        let xStd = (0 ..< d).map { j in standardize(dataset.samples.map { $0[j] }) }
        var pairs: [(Int, Int)] = []
        var zCols: [[Double]] = []
        for i in 0 ..< d {
            for j in (i + 1) ..< d {
                pairs.append((i, j))
                zCols.append(standardize((0 ..< n).map { xStd[i][$0] * xStd[j][$0] }))
            }
        }
        let y = center(dataset.targets)
        let (_, theta) = solveHierProximal(xCols: xStd, zCols: zCols, pairs: pairs, y: y, hierarchy: hierarchy)
        var out = pairs.enumerated().map { idx, pair in
            ScreenedPairScore(first: pair.0, second: pair.1, score: abs(theta[idx]), labels: [labels[pair.0], labels[pair.1]])
        }
        out.sort { $0.score > $1.score }
        return out
    }

    public static func ifor(dataset: TabularDataset, seed: UInt64 = 42) -> [ScreenedPairScore] {
        let d = dataset.featureCount
        let n = Double(dataset.samples.count)
        let labels = dataset.featureLabels ?? (0 ..< d).map { "f\($0)" }
        let mtry = max(1, Int(Foundation.sqrt(Double(d))))
        let iter1 = CARTRegressionBuilder.fit(
            dataset: dataset,
            options: CARTFitOptions(treeCount: 24, maxDepth: 4, mtry: mtry, useBoosting: false, seed: seed)
        )
        let maxImp = max(1e-12, iter1.featureImportances.max() ?? 1.0)
        let weights = iter1.featureImportances.map { ($0 / maxImp) + 0.05 }
        let iter2 = CARTRegressionBuilder.fit(
            dataset: dataset,
            options: CARTFitOptions(treeCount: 24, maxDepth: 4, mtry: mtry, featureWeights: weights, useBoosting: false, seed: seed &+ 1)
        )
        var scores: [Int: Double] = [:]
        for path in iter2.paths where path.features.count >= 2 {
            let uniq = Array(Set(path.features)).sorted()
            guard uniq.count >= 2 else { continue }
            let w = (Double(path.leafCount) / max(1.0, n)) * max(1e-6, path.gainSum)
            for a in 0 ..< uniq.count {
                for b in (a + 1) ..< uniq.count {
                    scores[uniq[a] * d + uniq[b], default: 0.0] += w
                }
            }
        }
        return rankedPairs(d: d, labels: labels, scoreForPair: { scores[$0 * d + $1] ?? 0.0 })
    }

    public static func siri(dataset: TabularDataset) -> [ScreenedPairScore] {
        let d = dataset.featureCount
        let n = dataset.samples.count
        let labels = dataset.featureLabels ?? (0 ..< d).map { "f\($0)" }
        let sorted = (0 ..< n).sorted { dataset.targets[$0] < dataset.targets[$1] }
        let sliceCount = min(6, max(2, n / 8))
        let slices = partitionSlices(sorted: sorted, sliceCount: sliceCount)
        return rankedPairs(d: d, labels: labels) { i, j in
            let globalCorr = pearsonCorr(samples: dataset.samples, indices: sorted, first: i, second: j)
            var stat = 0.0
            for slice in slices where slice.count >= 3 {
                let sliceCorr = pearsonCorr(samples: dataset.samples, indices: slice, first: i, second: j)
                let delta = sliceCorr - globalCorr
                stat += (Double(slice.count) / Double(n)) * delta * delta
            }
            return stat
        }
    }

    private static func centeredPD1(model: ContinuousTreeEnsemble, rows: [[Double]], feature: Int) -> [Double] {
        let raw = rows.map { r -> Double in
            var total = 0.0
            for b in rows {
                var x = b
                x[feature] = r[feature]
                total += model.predict(x)
            }
            return total / Double(rows.count)
        }
        return center(raw)
    }

    private static func centeredPD2(model: ContinuousTreeEnsemble, rows: [[Double]], first: Int, second: Int) -> [Double] {
        let raw = rows.map { r -> Double in
            var total = 0.0
            for b in rows {
                var x = b
                x[first] = r[first]
                x[second] = r[second]
                total += model.predict(x)
            }
            return total / Double(rows.count)
        }
        return center(raw)
    }
}

extension InteractionScreening1196Solver {
    private static func solveHierProximal(
        xCols: [[Double]],
        zCols: [[Double]],
        pairs: [(Int, Int)],
        y: [Double],
        hierarchy: HierarchyConstraint
    ) -> ([Double], [Double]) {
        let d = xCols.count
        let p = zCols.count
        let n = Double(y.count)
        var beta = Array(repeating: 0.0, count: d)
        var theta = Array(repeating: 0.0, count: p)
        let step = 0.15
        let yScale = max(1.0, Foundation.sqrt(variance(y)))
        let lamBeta = step * 0.05 * yScale
        let lamTheta = step * 0.14 * yScale
        for _ in 0 ..< 80 {
            var res = y
            for r in 0 ..< y.count {
                var pred = 0.0
                for j in 0 ..< d { pred += xCols[j][r] * beta[j] }
                for k in 0 ..< p { pred += zCols[k][r] * theta[k] }
                res[r] -= pred
            }
            for j in 0 ..< d {
                let g = zip(xCols[j], res).reduce(0.0) { $0 + $1.0 * $1.1 } / n
                beta[j] = softThreshold(beta[j] + step * g, lam: lamBeta)
            }
            for k in 0 ..< p {
                let g = zip(zCols[k], res).reduce(0.0) { $0 + $1.0 * $1.1 } / n
                theta[k] = softThreshold(theta[k] + step * g, lam: lamTheta)
            }
            projectHierarchy(beta: &beta, theta: &theta, pairs: pairs, hierarchy: hierarchy)
        }
        return (beta, theta)
    }

    private static func projectHierarchy(beta: inout [Double], theta: inout [Double], pairs: [(Int, Int)], hierarchy: HierarchyConstraint) {
        guard hierarchy != .none else { return }
        for (k, pair) in pairs.enumerated() {
            let t = abs(theta[k])
            let a = abs(beta[pair.0])
            let b = abs(beta[pair.1])
            if hierarchy == .strong, t > min(a, b) {
                projectStrongPair(k: k, first: pair.0, second: pair.1, beta: &beta, theta: &theta)
            } else if hierarchy == .weak, t > max(a, b) {
                let m = 0.5 * (t + max(a, b))
                setMagnitude(&theta[k], to: m)
                if a >= b { setMagnitude(&beta[pair.0], to: m) } else { setMagnitude(&beta[pair.1], to: m) }
            }
        }
    }

    private static func projectStrongPair(
        k: Int, first: Int, second: Int, beta: inout [Double], theta: inout [Double]
    ) {
        let (t, a, b) = (abs(theta[k]), abs(beta[first]), abs(beta[second]))
        let lo = min(a, b)
        guard lo > 0.0 else { theta[k] = 0.0; return }
        let m2 = 0.5 * (t + lo)
        if m2 <= max(a, b) {
            setMagnitude(&theta[k], to: m2)
            if a <= b { setMagnitude(&beta[first], to: m2) } else { setMagnitude(&beta[second], to: m2) }
        } else {
            let m3 = (t + a + b) / 3.0
            setMagnitude(&theta[k], to: m3)
            setMagnitude(&beta[first], to: m3)
            setMagnitude(&beta[second], to: m3)
        }
    }

    private static func setMagnitude(_ value: inout Double, to magnitude: Double) {
        value = (value >= 0.0 ? 1.0 : -1.0) * magnitude
    }
}

extension InteractionScreening1196Solver {
    private static func coordinateLASSO(columns: [[Double]], target: [Double], lambdaFraction: Double, passes: Int) -> [Double] {
        let m = columns.count
        let n = target.count
        var weights = Array(repeating: 0.0, count: m)
        var res = target
        let maxCorr = columns.map { abs(zip($0, target).reduce(0.0) { $0 + $1.0 * $1.1 }) / Double(n) }.max() ?? 0.0
        let lam = lambdaFraction * maxCorr
        let colNorms = columns.map { col in col.reduce(0.0) { $0 + $1 * $1 } / Double(n) }
        for _ in 0 ..< passes {
            for j in 0 ..< m where colNorms[j] > 1e-12 {
                let old = weights[j]
                let rho = zip(columns[j], res).reduce(0.0) { $0 + $1.0 * $1.1 } / Double(n) + old * colNorms[j]
                let updated = softThreshold(rho, lam: lam) / colNorms[j]
                let delta = updated - old
                if delta != 0.0 {
                    for r in 0 ..< n { res[r] -= delta * columns[j][r] }
                    weights[j] = updated
                }
            }
        }
        return weights
    }

    private static func softThreshold(_ z: Double, lam: Double) -> Double {
        if z > lam { return z - lam }
        if z < -lam { return z + lam }
        return 0.0
    }

    private static func center(_ values: [Double]) -> [Double] {
        let m = values.reduce(0.0, +) / Double(max(1, values.count))
        return values.map { $0 - m }
    }

    private static func standardize(_ values: [Double]) -> [Double] {
        let c = center(values)
        let s = Foundation.sqrt(max(1e-12, c.reduce(0.0) { $0 + $1 * $1 } / Double(max(1, c.count))))
        return c.map { $0 / s }
    }

    private static func variance(_ values: [Double]) -> Double {
        let c = center(values)
        return c.reduce(0.0) { $0 + $1 * $1 } / Double(max(1, c.count))
    }

    private static func mse(ensemble: ContinuousTreeEnsemble, dataset: TabularDataset) -> Double {
        let total = zip(dataset.samples, dataset.targets).reduce(0.0) { acc, pair in
            let err = ensemble.predict(pair.0) - pair.1
            return acc + err * err
        }
        return total / Double(max(1, dataset.samples.count))
    }

    private static func pearsonCorr(samples: [[Double]], indices: [Int], first: Int, second: Int) -> Double {
        let n = Double(indices.count)
        let mx = indices.reduce(0.0) { $0 + samples[$1][first] } / n
        let my = indices.reduce(0.0) { $0 + samples[$1][second] } / n
        var num = 0.0
        var vx = 0.0
        var vy = 0.0
        for idx in indices {
            let dx = samples[idx][first] - mx
            let dy = samples[idx][second] - my
            num += dx * dy
            vx += dx * dx
            vy += dy * dy
        }
        let den = Foundation.sqrt(vx * vy)
        return den > 1e-12 ? num / den : 0.0
    }

    private static func partitionSlices(sorted: [Int], sliceCount: Int) -> [[Int]] {
        var slices: [[Int]] = []
        let n = sorted.count
        for h in 0 ..< sliceCount {
            let start = (h * n) / sliceCount
            let end = ((h + 1) * n) / sliceCount
            slices.append(Array(sorted[start ..< end]))
        }
        return slices
    }

    private static func rankedPairs(d: Int, labels: [String], scoreForPair: (Int, Int) -> Double) -> [ScreenedPairScore] {
        var out: [ScreenedPairScore] = []
        for i in 0 ..< d {
            for j in (i + 1) ..< d {
                out.append(ScreenedPairScore(first: i, second: j, score: scoreForPair(i, j), labels: [labels[i], labels[j]]))
            }
        }
        return out.sorted { $0.score > $1.score }
    }
}
