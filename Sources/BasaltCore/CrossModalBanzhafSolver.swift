import Foundation

public struct CrossModalCoalition: Sendable, Hashable, Codable {
    public let imageMask: UInt64
    public let textMask: UInt64

    public init(imageMask: UInt64, textMask: UInt64) {
        self.imageMask = imageMask
        self.textMask = textMask
    }

    public func containsImage(_ index: Int) -> Bool {
        (imageMask & (UInt64(1) << index)) != 0
    }

    public func containsText(_ index: Int) -> Bool {
        (textMask & (UInt64(1) << index)) != 0
    }
}

public struct CrossModalAnchors: Sendable, Equatable {
    public let empty: Double
    public let full: Double

    public init(empty: Double, full: Double) {
        self.empty = empty
        self.full = full
    }
}

public struct CrossModalCoalitionDataset: Sendable, Equatable {
    public let imagePlayerCount: Int
    public let textPlayerCount: Int
    public let maskProb: Double
    public let coalitions: [CrossModalCoalition]
    public let values: [Double]
    public let emptyValue: Double
    public let fullValue: Double

    public var totalPlayers: Int { imagePlayerCount + textPlayerCount }

    public init(
        imagePlayerCount: Int,
        textPlayerCount: Int,
        maskProb: Double,
        coalitions: [CrossModalCoalition],
        values: [Double],
        anchors: CrossModalAnchors
    ) {
        self.imagePlayerCount = imagePlayerCount
        self.textPlayerCount = textPlayerCount
        self.maskProb = maskProb
        self.coalitions = coalitions
        self.values = values
        self.emptyValue = anchors.empty
        self.fullValue = anchors.full
    }

    public func validateFinite() throws(BasaltError) {
        guard imagePlayerCount > 0, textPlayerCount > 0,
              totalPlayers <= CrossModalAttributionLimits.maxPlayersSigLIP else {
            throw .invalidRequestStructure(details: "vlm_attribution: invalid coalition player dimensions \(imagePlayerCount)+\(textPlayerCount)")
        }
        guard coalitions.count == values.count, !values.isEmpty else {
            throw .invalidRequestStructure(details: "vlm_attribution: coalition count (\(coalitions.count)) must match non-empty values count (\(values.count))")
        }
        guard maskProb.isFinite, CrossModalAttributionLimits.maskProbRange.contains(maskProb) else {
            throw .invalidRequestStructure(details: "vlm_attribution: maskProb \(maskProb) must be finite in 0.05...0.95")
        }
        guard emptyValue.isFinite, fullValue.isFinite, values.allSatisfy(\.isFinite) else {
            throw .nonFiniteLogits
        }
    }
}

public struct CrossModalProxyEstimate: Sendable, Equatable {
    public let imageScores: [Double]
    public let textScores: [Double]
    public let crossModalMatrix: [[Double]]
    public let surrogateR2: Double?
    public let msrResidualApplied: Bool

    public init(
        imageScores: [Double],
        textScores: [Double],
        crossModalMatrix: [[Double]],
        surrogateR2: Double? = nil,
        msrResidualApplied: Bool = false
    ) {
        self.imageScores = imageScores
        self.textScores = textScores
        self.crossModalMatrix = crossModalMatrix
        self.surrogateR2 = surrogateR2
        self.msrResidualApplied = msrResidualApplied
    }
}

public protocol CrossModalProxySurrogate: Sendable {
    func estimate(from dataset: CrossModalCoalitionDataset) throws(BasaltError) -> CrossModalProxyEstimate
}

public struct CrossModalRidgeProxySurrogate: CrossModalProxySurrogate {
    public let mainRidge: Double
    public let interactionRidge: Double
    public let applyMSRResidual: Bool

    public init(mainRidge: Double = 1e-4, interactionRidge: Double = 1e-3, applyMSRResidual: Bool = true) {
        self.mainRidge = mainRidge
        self.interactionRidge = interactionRidge
        self.applyMSRResidual = applyMSRResidual
    }

    public func estimate(from dataset: CrossModalCoalitionDataset) throws(BasaltError) -> CrossModalProxyEstimate {
        try dataset.validateFinite()
        let main = try fitMainEffects(dataset: dataset)
        let stage1Residuals = Self.computeMainResiduals(dataset: dataset, intercept: main.intercept, weights: main.weights)
        let gamma = fitCrossInteractions(dataset: dataset, residuals: stage1Residuals)
        let finalResiduals = Self.computeFullResiduals(dataset: dataset, stage1Residuals: stage1Residuals, gamma: gamma)
        let r2 = Self.computeR2(values: dataset.values, residuals: finalResiduals)
        var imageScores = Array(main.weights[0 ..< dataset.imagePlayerCount])
        var textScores = Array(main.weights[dataset.imagePlayerCount ..< dataset.totalPlayers])
        var matrix = gamma
        if applyMSRResidual {
            let residualDataset = CrossModalCoalitionDataset(
                imagePlayerCount: dataset.imagePlayerCount,
                textPlayerCount: dataset.textPlayerCount,
                maskProb: dataset.maskProb,
                coalitions: dataset.coalitions,
                values: finalResiduals,
                anchors: CrossModalAnchors(empty: 0.0, full: 0.0)
            )
            let correction = try CrossModalBanzhafSolver.solveMSR(dataset: residualDataset)
            for i in 0 ..< imageScores.count { imageScores[i] += correction.imageScores[i] }
            for j in 0 ..< textScores.count { textScores[j] += correction.textScores[j] }
            for i in 0 ..< matrix.count {
                for j in 0 ..< matrix[i].count { matrix[i][j] += correction.crossModalMatrix[i][j] }
            }
        }
        guard r2.isFinite, imageScores.allSatisfy(\.isFinite), textScores.allSatisfy(\.isFinite),
              matrix.allSatisfy({ $0.allSatisfy(\.isFinite) }) else {
            throw .nonFiniteLogits
        }
        return CrossModalProxyEstimate(
            imageScores: imageScores,
            textScores: textScores,
            crossModalMatrix: matrix,
            surrogateR2: r2,
            msrResidualApplied: applyMSRResidual
        )
    }

    private func fitMainEffects(dataset: CrossModalCoalitionDataset) throws(BasaltError) -> (intercept: Double, weights: [Double]) {
        let d = dataset.totalPlayers
        let dim = d + 1
        let nImg = dataset.imagePlayerCount
        let p = dataset.maskProb
        var ata = [Double](repeating: 0, count: dim * dim)
        var atb = [Double](repeating: 0, count: dim)
        var row = [Double](repeating: 0, count: dim)
        row[0] = 1.0
        for m in 0 ..< dataset.coalitions.count {
            let c = dataset.coalitions[m]
            let y = dataset.values[m]
            for i in 0 ..< nImg { row[1 + i] = (c.containsImage(i) ? 1.0 : 0.0) - p }
            for j in 0 ..< dataset.textPlayerCount { row[1 + nImg + j] = (c.containsText(j) ? 1.0 : 0.0) - p }
            for r in 0 ..< dim {
                let vr = row[r]
                atb[r] += vr * y
                let base = r * dim
                for col in r ..< dim { ata[base + col] += vr * row[col] }
            }
        }
        for r in 0 ..< dim {
            for col in 0 ..< r { ata[r * dim + col] = ata[col * dim + r] }
            if r > 0 { ata[r * dim + r] += max(mainRidge, 1e-12) }
        }
        let solved = try Self.solveLinearSystem(matrix: ata, rhs: atb, dim: dim)
        return (solved[0], Array(solved.dropFirst()))
    }

    private func fitCrossInteractions(dataset: CrossModalCoalitionDataset, residuals: [Double]) -> [[Double]] {
        let nImg = dataset.imagePlayerCount
        let nTxt = dataset.textPlayerCount
        let p = dataset.maskProb
        let ridge = max(interactionRidge, 1e-12)
        var num = [[Double]](repeating: [Double](repeating: 0, count: nTxt), count: nImg)
        var den = [[Double]](repeating: [Double](repeating: ridge, count: nTxt), count: nImg)
        for m in 0 ..< dataset.coalitions.count {
            let c = dataset.coalitions[m]
            let r = residuals[m]
            for i in 0 ..< nImg {
                let zi = (c.containsImage(i) ? 1.0 : 0.0) - p
                for j in 0 ..< nTxt {
                    let prod = zi * ((c.containsText(j) ? 1.0 : 0.0) - p)
                    num[i][j] += prod * r
                    den[i][j] += prod * prod
                }
            }
        }
        return (0 ..< nImg).map { i in (0 ..< nTxt).map { j in num[i][j] / den[i][j] } }
    }

    private static func computeMainResiduals(
        dataset: CrossModalCoalitionDataset,
        intercept: Double,
        weights: [Double]
    ) -> [Double] {
        let nImg = dataset.imagePlayerCount
        let p = dataset.maskProb
        return dataset.coalitions.indices.map { m in
            let c = dataset.coalitions[m]
            var pred = intercept
            for i in 0 ..< nImg { pred += weights[i] * ((c.containsImage(i) ? 1.0 : 0.0) - p) }
            for j in 0 ..< dataset.textPlayerCount { pred += weights[nImg + j] * ((c.containsText(j) ? 1.0 : 0.0) - p) }
            return dataset.values[m] - pred
        }
    }

    private static func computeFullResiduals(
        dataset: CrossModalCoalitionDataset,
        stage1Residuals: [Double],
        gamma: [[Double]]
    ) -> [Double] {
        let nImg = dataset.imagePlayerCount
        let nTxt = dataset.textPlayerCount
        let p = dataset.maskProb
        return dataset.coalitions.indices.map { m in
            let c = dataset.coalitions[m]
            var interaction = 0.0
            for i in 0 ..< nImg {
                let zi = (c.containsImage(i) ? 1.0 : 0.0) - p
                for j in 0 ..< nTxt {
                    interaction += gamma[i][j] * zi * ((c.containsText(j) ? 1.0 : 0.0) - p)
                }
            }
            return stage1Residuals[m] - interaction
        }
    }

    fileprivate static func computeR2(values: [Double], residuals: [Double]) -> Double {
        let mean = values.reduce(0.0, +) / Double(values.count)
        let ssTot = values.reduce(0.0) { acc, v in let d = v - mean; return acc + d * d }
        let ssRes = residuals.reduce(0.0) { acc, r in acc + r * r }
        guard ssTot > 1e-18 else { return ssRes <= 1e-18 ? 1.0 : 0.0 }
        return 1.0 - (ssRes / ssTot)
    }

    private static func solveLinearSystem(matrix: [Double], rhs: [Double], dim: Int) throws(BasaltError) -> [Double] {
        var a = matrix
        var b = rhs
        for col in 0 ..< dim {
            var pivotRow = col
            var pivotVal = abs(a[col * dim + col])
            for r in (col + 1) ..< dim {
                let candidate = abs(a[r * dim + col])
                if candidate > pivotVal { pivotVal = candidate; pivotRow = r }
            }
            guard pivotVal > 1e-15 else {
                throw .invalidRequestStructure(details: "vlm_attribution: singular proxy regression system")
            }
            if pivotRow != col {
                for k in col ..< dim { a.swapAt(col * dim + k, pivotRow * dim + k) }
                b.swapAt(col, pivotRow)
            }
            let diag = a[col * dim + col]
            for r in (col + 1) ..< dim {
                let factor = a[r * dim + col] / diag
                for k in col ..< dim { a[r * dim + k] -= factor * a[col * dim + k] }
                b[r] -= factor * b[col]
            }
        }
        var x = [Double](repeating: 0, count: dim)
        for r in stride(from: dim - 1, through: 0, by: -1) {
            var sum = b[r]
            for k in (r + 1) ..< dim { sum -= a[r * dim + k] * x[k] }
            x[r] = sum / a[r * dim + r]
        }
        guard x.allSatisfy(\.isFinite) else { throw .nonFiniteLogits }
        return x
    }
}

public struct CrossModalProxySHAPSurrogate: CrossModalProxySurrogate {
    public let treeCount: Int
    public let maxDepth: Int
    public let applyMSRResidual: Bool
    public var msrPolicy: MSRPolicy { applyMSRResidual ? .auto : .disabled }

    public init(treeCount: Int = 48, maxDepth: Int = 6, applyMSRResidual: Bool = true) {
        self.treeCount = treeCount
        self.maxDepth = maxDepth
        self.applyMSRResidual = applyMSRResidual
    }

    public func estimate(from dataset: CrossModalCoalitionDataset) throws(BasaltError) -> CrossModalProxyEstimate {
        try dataset.validateFinite()
        let (nImg, nTxt, total) = (dataset.imagePlayerCount, dataset.textPlayerCount, dataset.totalPlayers)
        let frontier = InteractionFrontier.bipartite(left: Array(0 ..< nImg), right: Array(nImg ..< total), includeMainEffects: true)
        let config = ProxySHAPConfig(
            frontier: frontier, kernel: .banzhaf(p: dataset.maskProb), index: .banzhaf,
            budget: max(ExplainabilityLimits.minBudget, dataset.coalitions.count)
        ).withTreeOptions(treeCount: treeCount, maxDepth: maxDepth, msrPolicy: msrPolicy)
        try config.validate(featureCount: total)
        let observations = zip(dataset.coalitions, dataset.values).map { coalition, value in
            var mask = CoalitionMask(featureCount: total)
            for i in 0 ..< nImg where coalition.containsImage(i) { mask.insert(i) }
            for j in 0 ..< nTxt where coalition.containsText(j) { mask.insert(nImg + j) }
            return CoalitionObservation(mask: mask, value: value, weight: 1.0)
        }
        let ensemble = try CARTProxyTrainer.train(featureCount: total, observations: observations, config: config)
        let residuals = zip(observations, dataset.values).map { $1 - ensemble.predict($0.mask) }
        let r2 = CrossModalRidgeProxySurrogate.computeR2(values: dataset.values, residuals: residuals)
        var proxyExplanation = try InterventionalTreeExtractor.extract(
            ensemble: ensemble, frontier: config.frontier, index: config.index, kernel: config.kernel)
        proxyExplanation.evaluationsUsed = observations.count
        proxyExplanation.isExact = false
        let msrContext = MSRContext(
            featureCount: total, frontier: config.frontier, index: config.index, kernel: config.kernel, policy: config.msrPolicy)
        let explanation = try MSRVerifier.evaluateAndRefine(
            proxy: ensemble, proxyExplanation: proxyExplanation, observations: observations, context: msrContext)
        return try Self.assembleEstimate(
            explanation: explanation, nImg: nImg, nTxt: nTxt, r2: r2)
    }

    private static func assembleEstimate(
        explanation: InteractionExplanation, nImg: Int, nTxt: Int, r2: Double
    ) throws(BasaltError) -> CrossModalProxyEstimate {
        var imageScores = Array(repeating: 0.0, count: nImg)
        var textScores = Array(repeating: 0.0, count: nTxt)
        var matrix = [[Double]](repeating: [Double](repeating: 0.0, count: nTxt), count: nImg)
        for entry in explanation.entries {
            if entry.subset.order == 1 {
                let idx = entry.subset.indices[0]
                if idx < nImg { imageScores[idx] = entry.value } else { textScores[idx - nImg] = entry.value }
            } else if entry.subset.order == 2 {
                let (a, b) = (entry.subset.indices[0], entry.subset.indices[1])
                if a < nImg, b >= nImg { matrix[a][b - nImg] = entry.value }
            }
        }
        guard r2.isFinite, imageScores.allSatisfy(\.isFinite), textScores.allSatisfy(\.isFinite),
              matrix.allSatisfy({ $0.allSatisfy(\.isFinite) }) else { throw .nonFiniteLogits }
        return CrossModalProxyEstimate(
            imageScores: imageScores, textScores: textScores, crossModalMatrix: matrix,
            surrogateR2: r2, msrResidualApplied: explanation.msrReport?.applied ?? false)
    }
}

public enum CrossModalBanzhafSolver {
    public static func solve(
        dataset: CrossModalCoalitionDataset,
        method: CrossModalAttributionMethod,
        exact: Bool,
        surrogate: (any CrossModalProxySurrogate)? = nil
    ) throws(BasaltError) -> CrossModalProxyEstimate {
        try dataset.validateFinite()
        if exact { return try solveExact(dataset: dataset) }
        switch method {
        case .fixlip:
            return try solveMSR(dataset: dataset)
        case .proxyshap:
            let model = surrogate ?? CrossModalProxySHAPSurrogate()
            return try model.estimate(from: dataset)
        }
    }

    public static func solveExact(dataset: CrossModalCoalitionDataset) throws(BasaltError) -> CrossModalProxyEstimate {
        try dataset.validateFinite()
        let nImg = dataset.imagePlayerCount
        let nTxt = dataset.textPlayerCount
        let d = nImg + nTxt
        guard d <= CrossModalAttributionLimits.maxExactPlayers else {
            throw .invalidRequestStructure(details: "vlm_attribution: exact solver requires total players <= \(CrossModalAttributionLimits.maxExactPlayers), got \(d)")
        }
        let total = 1 << d
        guard dataset.values.count == total else {
            throw .invalidRequestStructure(details: "vlm_attribution: exact solver requires \(total) coalition values, got \(dataset.values.count)")
        }
        let p = dataset.maskProb
        let q = 1.0 - p
        let pPow = (0 ... d).map { pow(p, Double($0)) }
        let qPow = (0 ... d).map { pow(q, Double($0)) }
        let v = try exactLookupTable(dataset: dataset, total: total)
        var phi = [Double](repeating: 0, count: d)
        for i in 0 ..< d {
            let bit = 1 << i
            var sum = 0.0
            for mask in 0 ..< total where (mask & bit) == 0 {
                let k = mask.nonzeroBitCount
                sum += pPow[k] * qPow[d - 1 - k] * (v[mask | bit] - v[mask])
            }
            phi[i] = sum
        }
        var matrix = [[Double]](repeating: [Double](repeating: 0, count: nTxt), count: nImg)
        for i in 0 ..< nImg {
            let bitI = 1 << i
            for j in 0 ..< nTxt {
                let bitJ = 1 << (nImg + j)
                let both = bitI | bitJ
                var sum = 0.0
                for mask in 0 ..< total where (mask & both) == 0 {
                    let k = mask.nonzeroBitCount
                    let delta = v[mask | both] - v[mask | bitI] - v[mask | bitJ] + v[mask]
                    sum += pPow[k] * qPow[d - 2 - k] * delta
                }
                matrix[i][j] = sum
            }
        }
        return CrossModalProxyEstimate(
            imageScores: Array(phi[0 ..< nImg]), textScores: Array(phi[nImg ..< d]),
            crossModalMatrix: matrix, surrogateR2: nil, msrResidualApplied: false)
    }

    private static func exactLookupTable(dataset: CrossModalCoalitionDataset, total: Int) throws(BasaltError) -> [Double] {
        let nImg = dataset.imagePlayerCount
        let validImgMask = CrossModalCoalitionSampler.fullMask(count: nImg)
        let validTxtMask = CrossModalCoalitionSampler.fullMask(count: dataset.textPlayerCount)
        var table = [Double?](repeating: nil, count: total)
        for (coalition, value) in zip(dataset.coalitions, dataset.values) {
            guard (coalition.imageMask & ~validImgMask) == 0,
                  (coalition.textMask & ~validTxtMask) == 0 else {
                throw .invalidRequestStructure(details: "vlm_attribution: exact solver coalition bitmask out of range")
            }
            let idx = Int(coalition.imageMask | (coalition.textMask << nImg))
            guard table[idx] == nil else {
                throw .invalidRequestStructure(details: "vlm_attribution: exact solver received duplicate coalition mask \(idx)")
            }
            table[idx] = value
        }
        return try table.map { entry throws(BasaltError) in
            guard let entry else {
                throw .invalidRequestStructure(details: "vlm_attribution: exact solver is missing coalition entry")
            }
            return entry
        }
    }

    public static func solveMSR(dataset: CrossModalCoalitionDataset) throws(BasaltError) -> CrossModalProxyEstimate {
        try dataset.validateFinite()
        let nImg = dataset.imagePlayerCount
        let nTxt = dataset.textPlayerCount
        let imageScores = (0 ..< nImg).map { i in
            msrFirstOrder(dataset: dataset) { $0.containsImage(i) }
        }
        let textScores = (0 ..< nTxt).map { j in
            msrFirstOrder(dataset: dataset) { $0.containsText(j) }
        }
        var matrix = [[Double]](repeating: [Double](repeating: 0, count: nTxt), count: nImg)
        for i in 0 ..< nImg {
            for j in 0 ..< nTxt {
                matrix[i][j] = msrSecondOrder(dataset: dataset, img: i, txt: j)
            }
        }
        return CrossModalProxyEstimate(
            imageScores: imageScores, textScores: textScores,
            crossModalMatrix: matrix, surrogateR2: nil, msrResidualApplied: false)
    }

    private static func msrFirstOrder(
        dataset: CrossModalCoalitionDataset,
        present: (CrossModalCoalition) -> Bool
    ) -> Double {
        var s1 = 0.0
        var c1 = 0
        var s0 = 0.0
        var c0 = 0
        for m in 0 ..< dataset.coalitions.count {
            let v = dataset.values[m]
            if present(dataset.coalitions[m]) { s1 += v; c1 += 1 } else { s0 += v; c0 += 1 }
        }
        guard c1 > 0, c0 > 0 else { return 0.0 }
        return (s1 / Double(c1)) - (s0 / Double(c0))
    }

    private static func msrSecondOrder(dataset: CrossModalCoalitionDataset, img: Int, txt: Int) -> Double {
        var s11 = 0.0, s10 = 0.0, s01 = 0.0, s00 = 0.0
        var c11 = 0, c10 = 0, c01 = 0, c00 = 0
        for m in 0 ..< dataset.coalitions.count {
            let c = dataset.coalitions[m]
            let v = dataset.values[m]
            switch (c.containsImage(img), c.containsText(txt)) {
            case (true, true): s11 += v; c11 += 1
            case (true, false): s10 += v; c10 += 1
            case (false, true): s01 += v; c01 += 1
            case (false, false): s00 += v; c00 += 1
            }
        }
        guard c11 > 0, c10 > 0, c01 > 0, c00 > 0 else { return 0.0 }
        return (s11 / Double(c11)) - (s10 / Double(c10)) - (s01 / Double(c01)) + (s00 / Double(c00))
    }
}

public extension CrossModalBanzhafSolver {
    static func normalizedHeatmap(imageScores: [Double], gridRows: Int, gridCols: Int) -> [[Double]] {
        guard gridRows > 0, gridCols > 0, imageScores.count == gridRows * gridCols else { return [] }
        let minVal = imageScores.min() ?? 0.0
        let maxVal = imageScores.max() ?? 0.0
        let span = maxVal - minVal
        return (0 ..< gridRows).map { row in
            (0 ..< gridCols).map { col in
                let raw = imageScores[row * gridCols + col]
                return span > 0 ? (raw - minVal) / span : 0.0
            }
        }
    }

    static func rankedInteractions(
        matrix: [[Double]],
        spans: [CrossModalTextSpan],
        gridCols: Int,
        limit: Int
    ) -> [CrossModalPairInteraction] {
        var pairs: [CrossModalPairInteraction] = []
        pairs.reserveCapacity(matrix.count * spans.count)
        for (patchIndex, row) in matrix.enumerated() {
            let patchRow = gridCols > 0 ? patchIndex / gridCols : 0
            let patchCol = gridCols > 0 ? patchIndex % gridCols : patchIndex
            for (spanIndex, score) in row.enumerated() where spanIndex < spans.count {
                pairs.append(CrossModalPairInteraction(
                    patchIndex: patchIndex,
                    patchRow: patchRow,
                    patchCol: patchCol,
                    textSpanIndex: spanIndex,
                    textSpan: spans[spanIndex].text,
                    score: score
                ))
            }
        }
        pairs.sort { lhs, rhs in
            let la = abs(lhs.score)
            let ra = abs(rhs.score)
            if la != ra { return la > ra }
            if lhs.score != rhs.score { return lhs.score > rhs.score }
            if lhs.patchIndex != rhs.patchIndex { return lhs.patchIndex < rhs.patchIndex }
            return lhs.textSpanIndex < rhs.textSpanIndex
        }
        return Array(pairs.prefix(max(0, limit)))
    }

    static func curveSchedule(
        imageScores: [Double],
        curveSteps: Int
    ) -> (deletion: [(fraction: Double, masked: Int, mask: UInt64)], insertion: [(fraction: Double, masked: Int, mask: UInt64)]) {
        let count = imageScores.count
        guard curveSteps > 0, count > 0 else { return ([], []) }
        let ordered = (0 ..< count).sorted { lhs, rhs in
            if imageScores[lhs] != imageScores[rhs] { return imageScores[lhs] > imageScores[rhs] }
            return lhs < rhs
        }
        let steps = min(curveSteps, count)
        let full = CrossModalCoalitionSampler.fullMask(count: count)
        var deletion: [(Double, Int, UInt64)] = []
        var insertion: [(Double, Int, UInt64)] = []
        deletion.reserveCapacity(steps + 1)
        insertion.reserveCapacity(steps + 1)
        for step in 0 ... steps {
            let fraction = Double(step) / Double(steps)
            let k = min(count, max(0, Int((Double(count) * fraction).rounded())))
            var delMask = full
            var insMask: UInt64 = 0
            for idx in 0 ..< k {
                let bit = UInt64(1) << ordered[idx]
                delMask &= ~bit
                insMask |= bit
            }
            deletion.append((fraction, k, delMask))
            insertion.append((fraction, count - k, insMask))
        }
        return (deletion, insertion)
    }

    static func trapezoidalAUC(_ points: [CrossModalCurvePoint]) throws(BasaltError) -> Double? {
        guard points.count >= 2 else { return nil }
        for point in points {
            guard point.fraction.isFinite, point.score.isFinite else { throw .nonFiniteLogits }
        }
        var area = 0.0
        for index in 0 ..< (points.count - 1) {
            let dx = points[index + 1].fraction - points[index].fraction
            area += 0.5 * dx * (points[index].score + points[index + 1].score)
        }
        guard area.isFinite else { throw .nonFiniteLogits }
        return area
    }
}
