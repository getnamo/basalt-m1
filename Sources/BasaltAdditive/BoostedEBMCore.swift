import BasaltCore
import Foundation

enum BoostedEBMCore: Sendable {
    struct BinnedFeature: Sendable { let edges: [Double]; let binCount: Int; let indices: [Int] }
    struct QuadrantSplit: Sendable { let cutRow: Int; let cutCol: Int; let score: Double; let leafValues: [Double] }
    struct FastCandidate: Sendable { let first: Int; let second: Int; let score: Double; let upperBound: Double }

    struct PrefixGrid: Sendable {
        let prefR: [Double]; let prefW: [Double]; let stride: Int; let rows: Int; let cols: Int; let baseline: Double
    }

    struct Boost1DState: Sendable {
        var preds: [Double]; var intercept: Double; var mainScores: [[Double]]
    }

    static func fit(_ request: AdditiveFitRequest1203) throws(BasaltError) -> AdditiveReport1203 {
        let samples = request.dataset.samples
        let targets = request.dataset.targets
        let d = samples[0].count
        let binned = (0 ..< d).map { j in buildBins(values: samples.map { $0[j] }, maxBins: request.config.maxBins) }
        let startMean = AdditiveMath1203.mean(targets)
        var state = Boost1DState(
            preds: Array(repeating: startMean, count: samples.count),
            intercept: startMean,
            mainScores: binned.map { Array(repeating: 0.0, count: $0.binCount) }
        )
        boost1D(binned: binned, targets: targets, config: request.config, state: &state)
        let residuals = zip(targets, state.preds).map(-)
        let keepCount = max(1, min(request.config.maxInteractions, d * max(0, d - 1) / 2))
        let fastRanked = d >= 2 ? detectFASTPairs(binned: binned, residuals: residuals, keepCount: keepCount) : []
        var pairTables: [BoostedPairTable1203] = []
        if request.method == .ga2m && request.config.maxInteractions > 0 {
            let selected = Array(fastRanked.filter { $0.score > 1e-12 }.prefix(request.config.maxInteractions))
            pairTables = boost2DPairs(selected: selected, binned: binned, targets: targets, config: request.config, state: &state)
        }
        return try buildReport(request: request, binned: binned, state: state, pairTables: pairTables, fastRanked: fastRanked)
    }

    static func predict(model: AdditiveFittedModel1203, samples: [[Double]]) throws(BasaltError) -> [AdditivePrediction1203] {
        guard case .boosted(let mains, let pairs) = model.representation else {
            throw .invalidRequestStructure(details: "additive: non-boosted representation passed to BoostedEBMCore")
        }
        return samples.map { row in
            var yHat = model.intercept
            for table in mains {
                let b = binIndex(for: row[table.featureIndex], edges: table.edges)
                yHat += table.scores[min(b, max(0, table.scores.count - 1))]
            }
            for pair in pairs {
                let b1 = binIndex(for: row[pair.firstFeature], edges: pair.edgesFirst)
                let b2 = binIndex(for: row[pair.secondFeature], edges: pair.edgesSecond)
                let idx = min(b1 * (pair.edgesSecond.count + 1) + b2, max(0, pair.scores.count - 1))
                yHat += pair.scores[idx]
            }
            return AdditivePrediction1203(mean: yHat)
        }
    }

    static func binIndex(for value: Double, edges: [Double]) -> Int {
        var (lo, hi) = (0, edges.count)
        while lo < hi {
            let mid = (lo + hi) / 2
            if value <= edges[mid] { hi = mid } else { lo = mid + 1 }
        }
        return lo
    }

    static func buildBins(values: [Double], maxBins: Int) -> BinnedFeature {
        let sorted = values.sorted()
        let maxVal = sorted.last ?? 0.0
        var edges: [Double] = []
        let targetBins = max(2, min(maxBins, sorted.count))
        for b in 1 ..< targetBins {
            let cand = sorted[(b * (sorted.count - 1)) / targetBins]
            if (edges.last.map { cand > $0 + 1e-12 } ?? true) && cand < maxVal - 1e-12 { edges.append(cand) }
        }
        return BinnedFeature(edges: edges, binCount: edges.count + 1, indices: values.map { binIndex(for: $0, edges: edges) })
    }
}

extension BoostedEBMCore {
    private static func boost1D(binned: [BinnedFeature], targets: [Double], config: AdditiveConfig1203, state: inout Boost1DState) {
        let (n, d) = (targets.count, binned.count)
        let minLeaf = max(1, min(3, n / 12))
        for _ in 0 ..< config.boostingRounds {
            for j in 0 ..< d where binned[j].binCount >= 2 {
                let feat = binned[j]
                var sums = Array(repeating: 0.0, count: feat.binCount)
                var counts = Array(repeating: 0, count: feat.binCount)
                for i in 0 ..< n {
                    let b = feat.indices[i]
                    sums[b] += targets[i] - state.preds[i]
                    counts[b] += 1
                }
                let rawDelta = fitDepth2Tree1D(sums: sums, counts: counts, minLeaf: minLeaf)
                let stepMean = (0 ..< feat.binCount).reduce(0.0) { $0 + Double(counts[$1]) * rawDelta[$1] * config.learningRate } / Double(n)
                state.intercept += stepMean
                for b in 0 ..< feat.binCount { state.mainScores[j][b] += rawDelta[b] * config.learningRate - stepMean }
                for i in 0 ..< n { state.preds[i] += rawDelta[feat.indices[i]] * config.learningRate - stepMean }
            }
        }
    }

    private static func fitDepth2Tree1D(sums: [Double], counts: [Int], minLeaf: Int) -> [Double] {
        let bCount = sums.count
        var out = Array(repeating: 0.0, count: bCount)
        guard let rootCut = bestSplit1D(sums: sums, counts: counts, range: 0 ..< bCount, minLeaf: minLeaf) else {
            fillLeaf(&out, sums: sums, counts: counts, range: 0 ..< bCount)
            return out
        }
        for seg in [0 ..< rootCut, rootCut ..< bCount] {
            if let subCut = bestSplit1D(sums: sums, counts: counts, range: seg, minLeaf: minLeaf) {
                fillLeaf(&out, sums: sums, counts: counts, range: seg.lowerBound ..< subCut)
                fillLeaf(&out, sums: sums, counts: counts, range: subCut ..< seg.upperBound)
            } else {
                fillLeaf(&out, sums: sums, counts: counts, range: seg)
            }
        }
        return out
    }

    private static func bestSplit1D(sums: [Double], counts: [Int], range: Range<Int>, minLeaf: Int) -> Int? {
        guard range.count >= 2 else { return nil }
        let totalS = range.reduce(0.0) { $0 + sums[$1] }
        let totalW = range.reduce(0) { $0 + counts[$1] }
        guard totalW >= 2 * minLeaf else { return nil }
        let base = (totalS * totalS) / (Double(totalW) + 1.0)
        var (bestGain, bestCut) = (1e-12, Optional<Int>.none)
        var (leftS, leftW) = (0.0, 0)
        for cut in (range.lowerBound + 1) ..< range.upperBound {
            leftS += sums[cut - 1]; leftW += counts[cut - 1]
            let rightW = totalW - leftW
            guard leftW >= minLeaf, rightW >= minLeaf else { continue }
            let rightS = totalS - leftS
            let gain = (leftS * leftS) / (Double(leftW) + 1.0) + (rightS * rightS) / (Double(rightW) + 1.0) - base
            if gain > bestGain { bestGain = gain; bestCut = cut }
        }
        return bestCut
    }

    private static func fillLeaf(_ out: inout [Double], sums: [Double], counts: [Int], range: Range<Int>) {
        let s = range.reduce(0.0) { $0 + sums[$1] }
        let w = range.reduce(0) { $0 + counts[$1] }
        let val = w > 0 ? s / (Double(w) + 1.0) : 0.0
        for b in range { out[b] = val }
    }
}

extension BoostedEBMCore {
    static func detectFASTPairs(binned: [BinnedFeature], residuals: [Double], keepCount: Int) -> [FastCandidate] {
        let d = binned.count
        let totalR = residuals.reduce(0.0, +)
        let baseline = (totalR * totalR) / (Double(residuals.count) + 1.0)
        var upperBounds: [(i: Int, j: Int, ub: Double, sumH: [Double], cntH: [Double])] = []
        for i in 0 ..< d where binned[i].binCount >= 2 {
            for j in (i + 1) ..< d where binned[j].binCount >= 2 {
                let (sumH, cntH) = histogram2D(first: binned[i], second: binned[j], residuals: residuals)
                var ub = -baseline
                for idx in 0 ..< sumH.count where cntH[idx] > 0.0 { ub += (sumH[idx] * sumH[idx]) / (cntH[idx] + 1.0) }
                upperBounds.append((i, j, ub, sumH, cntH))
            }
        }
        upperBounds.sort { $0.ub > $1.ub }
        var ranked: [FastCandidate] = []
        for item in upperBounds {
            if ranked.count >= keepCount && item.ub <= ranked[keepCount - 1].score { break }
            let split = bestQuadrantSplit(sumH: item.sumH, cntH: item.cntH, rows: binned[item.i].binCount, cols: binned[item.j].binCount, baseline: baseline)
            ranked.append(FastCandidate(first: item.i, second: item.j, score: split.score, upperBound: item.ub))
            ranked.sort { $0.score != $1.score ? $0.score > $1.score : ($0.first, $0.second) < ($1.first, $1.second) }
        }
        return ranked
    }

    private static func histogram2D(first: BinnedFeature, second: BinnedFeature, residuals: [Double]) -> ([Double], [Double]) {
        let cols = second.binCount
        var sumH = Array(repeating: 0.0, count: first.binCount * cols)
        var cntH = Array(repeating: 0.0, count: first.binCount * cols)
        for idx in 0 ..< residuals.count {
            let cell = first.indices[idx] * cols + second.indices[idx]
            sumH[cell] += residuals[idx]; cntH[cell] += 1.0
        }
        return (sumH, cntH)
    }

    private static func bestQuadrantSplit(sumH: [Double], cntH: [Double], rows rCount: Int, cols cCount: Int, baseline: Double) -> QuadrantSplit {
        let stride = cCount + 1
        var prefR = Array(repeating: 0.0, count: (rCount + 1) * stride)
        var prefW = Array(repeating: 0.0, count: (rCount + 1) * stride)
        for u in 0 ..< rCount {
            for v in 0 ..< cCount {
                let dst = (u + 1) * stride + (v + 1)
                prefR[dst] = sumH[u * cCount + v] + prefR[u * stride + (v + 1)] + prefR[(u + 1) * stride + v] - prefR[u * stride + v]
                prefW[dst] = cntH[u * cCount + v] + prefW[u * stride + (v + 1)] + prefW[(u + 1) * stride + v] - prefW[u * stride + v]
            }
        }
        let grid = PrefixGrid(prefR: prefR, prefW: prefW, stride: stride, rows: rCount, cols: cCount, baseline: baseline)
        var best = QuadrantSplit(cutRow: 1, cutCol: 1, score: 0.0, leafValues: [0, 0, 0, 0])
        for cr in 1 ..< rCount {
            for cc in 1 ..< cCount {
                let eval = evaluateQuadrants(grid: grid, cutRow: cr, cutCol: cc)
                if eval.score > best.score { best = eval }
            }
        }
        return best
    }

    private static func evaluateQuadrants(grid: PrefixGrid, cutRow cr: Int, cutCol cc: Int) -> QuadrantSplit {
        let ranges = [(0, cr, 0, cc), (0, cr, cc, grid.cols), (cr, grid.rows, 0, cc), (cr, grid.rows, cc, grid.cols)]
        var (energy, nonEmpty) = (0.0, 0)
        var leaves = [0.0, 0.0, 0.0, 0.0]
        for (qIdx, q) in ranges.enumerated() {
            let r = boxSum(grid.prefR, stride: grid.stride, r0: q.0, r1: q.1, c0: q.2, c1: q.3)
            let w = boxSum(grid.prefW, stride: grid.stride, r0: q.0, r1: q.1, c0: q.2, c1: q.3)
            if w > 0.0 { nonEmpty += 1; energy += (r * r) / (w + 1.0); leaves[qIdx] = r / (w + 2.0) }
        }
        return QuadrantSplit(cutRow: cr, cutCol: cc, score: nonEmpty >= 2 ? max(0.0, energy - grid.baseline) : 0.0, leafValues: leaves)
    }

    private static func boxSum(_ pref: [Double], stride: Int, r0: Int, r1: Int, c0: Int, c1: Int) -> Double {
        pref[r1 * stride + c1] - pref[r0 * stride + c1] - pref[r1 * stride + c0] + pref[r0 * stride + c0]
    }
}

extension BoostedEBMCore {
    private static func boost2DPairs(
        selected: [FastCandidate], binned: [BinnedFeature], targets: [Double],
        config: AdditiveConfig1203, state: inout Boost1DState
    ) -> [BoostedPairTable1203] {
        guard !selected.isEmpty else { return [] }
        let n = targets.count
        var scoreTables = selected.map { Array(repeating: 0.0, count: binned[$0.first].binCount * binned[$0.second].binCount) }
        for _ in 0 ..< max(12, config.boostingRounds / 2) {
            for (pIdx, cand) in selected.enumerated() {
                let (b1, b2) = (binned[cand.first], binned[cand.second])
                let residuals = zip(targets, state.preds).map(-)
                let totR = residuals.reduce(0.0, +)
                let (sumH, cntH) = histogram2D(first: b1, second: b2, residuals: residuals)
                let split = bestQuadrantSplit(sumH: sumH, cntH: cntH, rows: b1.binCount, cols: b2.binCount, baseline: (totR * totR) / (Double(n) + 1.0))
                state.intercept += applyPairQuadrantUpdate(table: &scoreTables[pIdx], split: split, b1: b1, b2: b2, lr: config.learningRate, preds: &state.preds)
            }
        }
        return purifyAndPackagePairs(selected: selected, scoreTables: scoreTables, binned: binned, state: &state, n: n)
    }

    private static func applyPairQuadrantUpdate(
        table: inout [Double], split: QuadrantSplit, b1: BinnedFeature, b2: BinnedFeature, lr: Double, preds: inout [Double]
    ) -> Double {
        let cols = b2.binCount
        let n = preds.count
        let stepVals = (0 ..< n).map { i in lr * split.leafValues[(b1.indices[i] < split.cutRow ? 0 : 2) + (b2.indices[i] < split.cutCol ? 0 : 1)] }
        let stepMean = AdditiveMath1203.mean(stepVals)
        for u in 0 ..< b1.binCount {
            for v in 0 ..< cols {
                table[u * cols + v] += lr * split.leafValues[(u < split.cutRow ? 0 : 2) + (v < split.cutCol ? 0 : 1)] - stepMean
            }
        }
        for i in 0 ..< n { preds[i] += stepVals[i] - stepMean }
        return stepMean
    }

    private static func purifyAndPackagePairs(
        selected: [FastCandidate], scoreTables: [[Double]], binned: [BinnedFeature], state: inout Boost1DState, n: Int
    ) -> [BoostedPairTable1203] {
        var tables: [BoostedPairTable1203] = []
        for (pIdx, cand) in selected.enumerated() {
            let (b1, b2) = (binned[cand.first], binned[cand.second])
            let cols = b2.binCount
            var grid = scoreTables[pIdx]
            let rowCnt = (0 ..< b1.binCount).map { u in b1.indices.filter { $0 == u }.count }
            for u in 0 ..< b1.binCount where rowCnt[u] > 0 {
                let rMean = (0 ..< n).reduce(0.0) { $0 + (b1.indices[$1] == u ? grid[u * cols + b2.indices[$1]] : 0.0) } / Double(rowCnt[u])
                state.mainScores[cand.first][u] += rMean
                for v in 0 ..< cols { grid[u * cols + v] -= rMean }
            }
            let vals = (0 ..< n).map { grid[b1.indices[$0] * cols + b2.indices[$0]] }
            let mu = AdditiveMath1203.mean(vals)
            state.intercept += mu
            for idx in 0 ..< grid.count { grid[idx] -= mu }
            tables.append(BoostedPairTable1203(BoostedPairTable1203.Raw(
                firstFeature: cand.first, secondFeature: cand.second, edgesFirst: b1.edges, edgesSecond: b2.edges,
                scores: grid, fastScore: cand.score, variance: AdditiveMath1203.variance(vals, mean: mu)
            )))
        }
        return tables
    }

    private static func buildReport(
        request: AdditiveFitRequest1203, binned: [BinnedFeature], state: Boost1DState,
        pairTables: [BoostedPairTable1203], fastRanked: [FastCandidate]
    ) throws(BasaltError) -> AdditiveReport1203 {
        let samples = request.dataset.samples
        let names = request.dataset.resolvedFeatureNames()
        let (mins, maxs) = AdditiveMath1203.columnRanges(samples)
        let mainTables: [BoostedMainTable1203] = binned.enumerated().map { j, bf in
            let vals = bf.indices.map { state.mainScores[j][$0] }
            return BoostedMainTable1203(featureIndex: j, edges: bf.edges, scores: state.mainScores[j], variance: AdditiveMath1203.variance(vals, mean: AdditiveMath1203.mean(vals)))
        }
        let totalCompVar = max(1e-12, mainTables.reduce(0.0) { $0 + $1.variance } + pairTables.reduce(0.0) { $0 + $1.variance })
        let summaries = mainTables.enumerated().map { j, table in
            let grid = AdditiveMath1203.featureGrid(min: mins[j], max: maxs[j])
            return AdditiveFeatureSummary1203(AdditiveFeatureSummary1203.Raw(
                featureIndex: j, featureName: names[j], importance: Foundation.sqrt(table.variance),
                varianceShare: table.variance / totalCompVar, selected: table.variance > 1e-12,
                sampleGrid: grid, shapeValues: grid.map { table.scores[binIndex(for: $0, edges: table.edges)] }, stdValues: nil
            ))
        }
        let pairVarMap = Dictionary(uniqueKeysWithValues: pairTables.map { ("\($0.firstFeature):\($0.secondFeature)", $0.variance) })
        let interactions = fastRanked.prefix(max(1, request.config.maxInteractions)).enumerated().map { rankIdx, cand in
            AdditiveInteractionSummary1203(
                firstFeature: cand.first, secondFeature: cand.second, featureNames: [names[cand.first], names[cand.second]],
                score: cand.score, varianceShare: (pairVarMap["\(cand.first):\(cand.second)"] ?? 0.0) / totalCompVar, rank: rankIdx + 1
            )
        }
        let metrics = AdditiveMath1203.computeTrainMetrics(targets: request.dataset.targets, predictions: state.preds)
        var diagRaw = AdditiveDiagnostics1203.Raw(trainMSE: metrics.mse, trainR2: metrics.r2, activeFeatureCount: summaries.filter(\.selected).count)
        diagRaw.iterationsUsed = request.config.boostingRounds
        let model = AdditiveFittedModel1203(AdditiveFittedModel1203.Raw(
            method: request.method, featureNames: names, featureMins: mins, featureMaxs: maxs,
            intercept: state.intercept, zScore: request.config.zScore,
            representation: .boosted(mains: mainTables, pairs: pairTables),
            featureSummaries: summaries, interactions: interactions, diagnostics: AdditiveDiagnostics1203(diagRaw)
        ))
        let preds: [AdditivePrediction1203]
        if let querySamples = request.querySamples {
            preds = try predict(model: model, samples: querySamples)
        } else {
            preds = state.preds.map { AdditivePrediction1203(mean: $0) }
        }
        return AdditiveReport1203(action: .fit, sampleCount: samples.count, predictions: preds, model: model)
    }
}
