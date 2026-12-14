import Foundation

public enum FANOVALimits1198: Sendable {
    public static let maxFeatures = 32
    public static let maxGridVariables = 10
    public static let maxGridStates = 4096
    public static let maxSamples = 8192
    public static let maxBins = 16
    public static let maxIterations = 256
    public static let maxPayloadBytes = 2 * 1024 * 1024
}

public enum FANOVAMethod: String, Sendable, Equatable, Hashable, Codable, CaseIterable {
    case sobolHoeffding = "sobol_hoeffding"
    case cFANOVA = "c_fanova"
    case stoneHooker = "stone_hooker"
    case amariANOVA = "amari_anova"
    case dip = "dip"
    case pureGAM = "pure_gam"
    case patternGAM = "pattern_gam"
    case rashomon = "rashomon"

    public init?(cliOrAPI raw: String) {
        let norm = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased().replacingOccurrences(of: "-", with: "_")
        switch norm {
        case "sobol_hoeffding", "sobol": self = .sobolHoeffding
        case "c_fanova", "cfanova": self = .cFANOVA
        case "stone_hooker", "hooker": self = .stoneHooker
        case "amari_anova", "amari": self = .amariANOVA
        case "dip": self = .dip
        case "pure_gam", "puregam": self = .pureGAM
        case "pattern_gam", "patterngam": self = .patternGAM
        case "rashomon": self = .rashomon
        default: return nil
        }
    }
}

public struct FANOVAPairTable: Sendable, Equatable, Codable {
    public var i: Int; public var j: Int; public var values: [Double]
    public init(i: Int, j: Int, values: [Double]) { self.i = i; self.j = j; self.values = values }
}

public struct FANOVAGridSpec: Sendable, Equatable, Codable {
    public var variableIDs: [String]
    public var cardinalities: [Int]
    public var values: [Double]
    public var probabilities: [Double]?
    public var intercept: Double
    public var mainEffects: [[Double]]?
    public var pairEffects: [FANOVAPairTable]?

    public init(variableIDs: [String], cardinalities: [Int], values: [Double] = [], probabilities: [Double]? = nil, intercept: Double = 0.0) {
        self.variableIDs = variableIDs; self.cardinalities = cardinalities; self.values = values
        self.probabilities = probabilities; self.intercept = intercept
    }
}

public struct FANOVAComponentSummary: Sendable, Equatable, Codable {
    public var scope: [Int]; public var variableIDs: [String]; public var order: Int
    public var variance: Double; public var fractionOfTotal: Double; public var conditionalVariance: Double?

    public init(scope: [Int], variableIDs: [String], order: Int, variance: Double, fractionOfTotal: Double) {
        self.scope = scope; self.variableIDs = variableIDs; self.order = order; self.variance = variance; self.fractionOfTotal = fractionOfTotal
    }
}

public struct FANOVASobolIndex: Sendable, Equatable, Codable {
    public var featureIndex: Int; public var variableID: String; public var firstOrder: Double
    public var totalOrder: Double; public var interactionShare: Double; public var conditionalShare: Double?

    public init(featureIndex: Int, variableID: String, firstOrder: Double, totalOrder: Double, interactionShare: Double) {
        self.featureIndex = featureIndex; self.variableID = variableID; self.firstOrder = firstOrder
        self.totalOrder = totalOrder; self.interactionShare = interactionShare
    }
}

public struct AmariANOVAReport: Sendable, Equatable, Codable {
    public var entropy: Double; public var totalKLFromUniform: Double; public var orderKLs: [Double]
    public var incrementalKLs: [Double]; public var pythagoreanResiduals: [Double]; public var eFlatNorms: [Double]
    public var topInteractions: [FANOVAComponentSummary] = []

    public init(entropy: Double, totalKLFromUniform: Double, orderKLs: [Double], incrementalKLs: [Double], pythagoreanResiduals: [Double]) {
        self.entropy = entropy; self.totalKLFromUniform = totalKLFromUniform; self.orderKLs = orderKLs
        self.incrementalKLs = incrementalKLs; self.pythagoreanResiduals = pythagoreanResiduals
        self.eFlatNorms = incrementalKLs.map { Foundation.sqrt(max(0.0, 2.0 * $0)) }
    }
}

public struct FANOVAReport: Sendable, Equatable, Codable {
    public var method: FANOVAMethod; public var variableIDs: [String]; public var intercept: Double
    public var totalVariance: Double; public var explainedVariance: Double; public var varianceSumResidual: Double
    public var maxOrthogonalityViolation: Double = 0.0; public var predictionPreservationError: Double = 0.0
    public var iterationsUsed: Int = 1; public var converged: Bool = true
    public var sobolIndices: [FANOVASobolIndex] = []; public var components: [FANOVAComponentSummary] = []
    public var amari: AmariANOVAReport? = nil; public var suppressor: SuppressorReport? = nil; public var rashomon: RashomonReport1198? = nil

    public init(method: FANOVAMethod, variableIDs: [String], intercept: Double, totalVariance: Double, explainedVariance: Double) {
        self.method = method; self.variableIDs = variableIDs; self.intercept = intercept
        self.totalVariance = totalVariance; self.explainedVariance = explainedVariance
        self.varianceSumResidual = abs(totalVariance - explainedVariance)
    }
}

public enum GeneralizedFANOVA1198Core: Sendable {
    public static func decodeAndAnalyze(from data: Data) throws(BasaltError) -> FANOVAReport {
        try ProbabilisticCircuitSpec.rejectDuplicateJSONKeys(in: data, prefix: "fanova")
        let request: FANOVADispatchRequest
        do { request = try JSONDecoder().decode(FANOVADispatchRequest.self, from: data) }
        catch { throw .invalidRequestStructure(details: "fanova: invalid JSON request: \(error.localizedDescription)") }
        return try analyze(request)
    }

    public static func analyze(_ request: FANOVADispatchRequest) throws(BasaltError) -> FANOVAReport {
        try request.validate()
        switch request.method {
        case .sobolHoeffding: return try sobolHoeffding(grid: try resolveGrid(request), maxOrder: request.maxOrder)
        case .cFANOVA: return try cFANOVA(grid: try resolveGrid(request), maxOrder: request.maxOrder)
        case .stoneHooker: return try stoneHooker(grid: try resolveGrid(request), maxIterations: request.maxIterations, tolerance: request.tolerance)
        case .amariANOVA: return try amariANOVA(grid: try resolveGrid(request), maxOrder: request.maxOrder, maxIterations: request.maxIterations, tolerance: request.tolerance)
        case .dip: return try runDIP(dataset: try resolveDataset(request), ridge: request.ridge)
        case .pureGAM, .patternGAM: return runSuppressorGAM(request, dataset: try resolveDataset(request))
        case .rashomon: return try runRashomonDispatch(request, dataset: try resolveDataset(request))
        }
    }

    public static func sobolHoeffding(grid: FANOVAGridSpec, maxOrder: Int = 2) throws(BasaltError) -> FANOVAReport { try FANOVASobolEngine.run(grid: grid, maxOrder: maxOrder, correlated: false) }
    public static func cFANOVA(grid: FANOVAGridSpec, maxOrder: Int = 2) throws(BasaltError) -> FANOVAReport { try FANOVASobolEngine.run(grid: grid, maxOrder: maxOrder, correlated: true) }
    public static func stoneHooker(grid: FANOVAGridSpec, maxIterations: Int = 128, tolerance: Double = 1e-12) throws(BasaltError) -> FANOVAReport { try FANOVAHookerEngine.run(grid: grid, maxIterations: maxIterations, tolerance: tolerance) }
    public static func amariANOVA(grid: FANOVAGridSpec, maxOrder: Int = 3, maxIterations: Int = 200, tolerance: Double = 1e-12) throws(BasaltError) -> FANOVAReport { try FANOVAAmariEngine.run(grid: grid, maxOrder: maxOrder, maxIterations: maxIterations, tolerance: tolerance) }
    public static func runDIP(dataset: FANOVATabularDataset, ridge: Double = 1e-6) throws(BasaltError) -> FANOVAReport { try FANOVASuppressorBridge.runDIP(dataset: dataset, ridge: ridge) }

    private static func resolveGrid(_ request: FANOVADispatchRequest) throws(BasaltError) -> FANOVAGridSpec {
        if let grid = request.grid { return grid }
        return try FANOVAInputValidator.discretizeDataset(try resolveDataset(request))
    }

    private static func resolveDataset(_ request: FANOVADispatchRequest) throws(BasaltError) -> FANOVATabularDataset {
        if let dataset = request.dataset { return dataset }
        guard let grid = request.grid else { throw .invalidRequestStructure(details: "fanova: dataset or grid required") }
        return try FANOVAInputValidator.gridToDataset(grid)
    }

    private static func runSuppressorGAM(_ request: FANOVADispatchRequest, dataset: FANOVATabularDataset) -> FANOVAReport {
        FANOVASuppressorBridge.runPureOrPattern(dataset: dataset, method: request.method, ridge: request.ridge, suppressorThreshold: request.suppressorThreshold, clusterThreshold: request.clusterCorrelationThreshold)
    }

    private static func runRashomonDispatch(_ request: FANOVADispatchRequest, dataset: FANOVATabularDataset) throws(BasaltError) -> FANOVAReport {
        let opts = RashomonOptions1198(ridge: max(request.ridge, 1e-6), epsilon: request.rashomonEpsilon, relativeEpsilon: request.rashomonRelative, representativeCount: request.representativeCount, seed: request.seed)
        let rashomon = try Rashomon1198Core.analyze(RashomonRequest1198(samples: dataset.samples, targets: dataset.targets, featureNames: dataset.featureNames, options: opts))
        var report = FANOVASuppressorBridge.runPureOrPattern(dataset: dataset, method: .rashomon, ridge: request.ridge, suppressorThreshold: request.suppressorThreshold, clusterThreshold: request.clusterCorrelationThreshold)
        report.rashomon = rashomon; return report
    }
}

enum FANOVAInputValidator {
    struct ValidatedGrid {
        let ids: [String]; let cards: [Int]; let strides: [Int]; let stateCount: Int; let probs: [Double]; let values: [Double]
    }

    static func validateDataset(_ dataset: FANOVATabularDataset) throws(BasaltError) {
        guard !dataset.samples.isEmpty, dataset.samples.count <= FANOVALimits1198.maxSamples, dataset.samples.count == dataset.targets.count else {
            throw .invalidRequestStructure(details: "fanova: invalid dataset sample/target counts")
        }
        let d = dataset.samples[0].count
        guard (1 ... FANOVALimits1198.maxFeatures).contains(d) else { throw .invalidRequestStructure(details: "fanova: feature count out of range") }
        if let names = dataset.featureNames, names.count != d { throw .invalidRequestStructure(details: "fanova: featureNames count mismatch") }
        for row in dataset.samples { guard row.count == d, row.allSatisfy(\.isFinite) else { throw .invalidRequestStructure(details: "fanova: invalid dataset row") } }
        guard dataset.targets.allSatisfy(\.isFinite), (2 ... FANOVALimits1198.maxBins).contains(dataset.binCount) else {
            throw .invalidRequestStructure(details: "fanova: invalid dataset targets or binCount")
        }
        if let w = dataset.weights {
            guard w.count == dataset.samples.count, w.allSatisfy({ $0.isFinite && $0 >= 0 }), w.reduce(0, +) > 0 else {
                throw .invalidRequestStructure(details: "fanova: invalid dataset weights")
            }
        }
    }

    static func validateGrid(_ grid: FANOVAGridSpec) throws(BasaltError) -> ValidatedGrid {
        let d = grid.variableIDs.count
        guard (1 ... FANOVALimits1198.maxGridVariables).contains(d), grid.cardinalities.count == d else {
            throw .invalidRequestStructure(details: "fanova: grid variables/cardinalities mismatch")
        }
        var total = 1
        for k in grid.cardinalities {
            guard (2 ... FANOVALimits1198.maxBins).contains(k), total <= FANOVALimits1198.maxGridStates / k else {
                throw .invalidRequestStructure(details: "fanova: grid state space exceeds \(FANOVALimits1198.maxGridStates)")
            }
            total *= k
        }
        let strides = computeStrides(grid.cardinalities)
        let probs = try normalizeProbs(grid.probabilities, count: total)
        return ValidatedGrid(ids: grid.variableIDs, cards: grid.cardinalities, strides: strides, stateCount: total, probs: probs, values: try resolveGridValues(grid, total: total, strides: strides))
    }

    static func computeStrides(_ cards: [Int]) -> [Int] {
        var strides = Array(repeating: 1, count: cards.count)
        for j in stride(from: cards.count - 2, through: 0, by: -1) { strides[j] = strides[j + 1] * cards[j + 1] }
        return strides
    }

    private static func normalizeProbs(_ raw: [Double]?, count: Int) throws(BasaltError) -> [Double] {
        guard let raw else { return Array(repeating: 1.0 / Double(count), count: count) }
        guard raw.count == count, raw.allSatisfy({ $0.isFinite && $0 >= 0 }), raw.reduce(0, +) > 0 else {
            throw .invalidRequestStructure(details: "fanova: invalid grid probabilities")
        }
        let sum = raw.reduce(0, +); return raw.map { $0 / sum }
    }

    private static func resolveGridValues(_ grid: FANOVAGridSpec, total: Int, strides: [Int]) throws(BasaltError) -> [Double] {
        if !grid.values.isEmpty {
            guard grid.values.count == total, grid.values.allSatisfy(\.isFinite) else { throw .invalidRequestStructure(details: "fanova: grid.values invalid") }
            return grid.values
        }
        guard grid.mainEffects != nil || grid.pairEffects != nil else { throw .invalidRequestStructure(details: "fanova: grid values or effects required") }
        var out = Array(repeating: grid.intercept, count: total)
        let coords = (0 ..< total).map { stateCoords($0, cards: grid.cardinalities, strides: strides) }
        if let mains = grid.mainEffects {
            guard mains.count == grid.cardinalities.count else { throw .invalidRequestStructure(details: "fanova: mainEffects mismatch") }
            for j in mains.indices {
                guard mains[j].count == grid.cardinalities[j], mains[j].allSatisfy(\.isFinite) else { throw .invalidRequestStructure(details: "fanova: mainEffects[\(j)] invalid") }
                for s in 0 ..< total { out[s] += mains[j][coords[s][j]] }
            }
        }
        for p in grid.pairEffects ?? [] {
            guard p.i >= 0, p.j > p.i, p.j < grid.cardinalities.count, p.values.count == grid.cardinalities[p.i] * grid.cardinalities[p.j], p.values.allSatisfy(\.isFinite) else {
                throw .invalidRequestStructure(details: "fanova: invalid pairEffect table")
            }
            let kj = grid.cardinalities[p.j]; for s in 0 ..< total { out[s] += p.values[coords[s][p.i] * kj + coords[s][p.j]] }
        }
        return out
    }

    static func stateCoords(_ state: Int, cards: [Int], strides: [Int]) -> [Int] {
        var rem = state; return (0 ..< cards.count).map { j in let c = rem / strides[j]; rem %= strides[j]; return c }
    }

    static func discretizeDataset(_ dataset: FANOVATabularDataset) throws(BasaltError) -> FANOVAGridSpec {
        let d = dataset.samples[0].count
        guard d <= FANOVALimits1198.maxGridVariables else { throw .invalidRequestStructure(details: "fanova: <= \(FANOVALimits1198.maxGridVariables) features for grid") }
        var cards = Array(repeating: dataset.binCount, count: d)
        while cards.reduce(1, *) > FANOVALimits1198.maxGridStates, let idx = cards.indices.first(where: { cards[$0] > 2 }) { cards[idx] -= 1 }
        let total = cards.reduce(1, *); let strides = computeStrides(cards)
        let edges = (0 ..< d).map { j -> [Double] in let s = dataset.samples.map { $0[j] }.sorted(); return (1 ..< cards[j]).map { s[($0 * s.count) / cards[j]] } }
        var wSum = Array(repeating: 0.0, count: total); var vSum = Array(repeating: 0.0, count: total)
        for i in dataset.samples.indices {
            let w = dataset.weights?[i] ?? 1.0
            let state = (0 ..< d).reduce(0) { acc, j in acc + (edges[j].firstIndex(where: { dataset.samples[i][j] <= $0 }) ?? (cards[j] - 1)) * strides[j] }
            wSum[state] += w; vSum[state] += w * dataset.targets[i]
        }
        let totalW = max(1e-15, wSum.reduce(0, +)); let meanY = vSum.reduce(0, +) / totalW
        return FANOVAGridSpec(
            variableIDs: dataset.featureNames ?? (0 ..< d).map { "x\($0)" }, cardinalities: cards,
            values: (0 ..< total).map { wSum[$0] > 0 ? vSum[$0] / wSum[$0] : meanY }, probabilities: wSum.map { $0 / totalW }
        )
    }

    static func gridToDataset(_ grid: FANOVAGridSpec) throws(BasaltError) -> FANOVATabularDataset {
        let g = try validateGrid(grid); var rows: [[Double]] = []; var targets: [Double] = []; var weights: [Double] = []
        for s in 0 ..< g.stateCount where g.probs[s] > 0 {
            rows.append(stateCoords(s, cards: g.cards, strides: g.strides).map(Double.init)); targets.append(g.values[s]); weights.append(g.probs[s])
        }
        return FANOVATabularDataset(samples: rows, targets: targets, featureNames: g.ids, weights: weights)
    }
}

private enum FANOVASobolEngine {
    static func run(grid: FANOVAGridSpec, maxOrder: Int, correlated: Bool) throws(BasaltError) -> FANOVAReport {
        let g = try FANOVAInputValidator.validateGrid(grid)
        let probs = correlated ? g.probs : productMeasure(g)
        let mean = zip(probs, g.values).reduce(0.0) { $0 + $1.0 * $1.1 }
        let totalVar = zip(probs, g.values).reduce(0.0) { $0 + $1.0 * ($1.1 - mean) * ($1.1 - mean) }
        let order = min(maxOrder, g.cards.count)
        return correlated
            ? buildCorrelatedReport(g: g, probs: probs, mean: mean, totalVar: totalVar, maxOrder: order)
            : buildProductSobolReport(g: g, probs: probs, mean: mean, totalVar: totalVar, maxOrder: order)
    }

    private static func productMeasure(_ g: FANOVAInputValidator.ValidatedGrid) -> [Double] {
        let d = g.cards.count
        var marg = (0 ..< d).map { Array(repeating: 0.0, count: g.cards[$0]) }
        for s in 0 ..< g.stateCount {
            let c = FANOVAInputValidator.stateCoords(s, cards: g.cards, strides: g.strides)
            for j in 0 ..< d { marg[j][c[j]] += g.probs[s] }
        }
        return (0 ..< g.stateCount).map { s in
            let c = FANOVAInputValidator.stateCoords(s, cards: g.cards, strides: g.strides)
            return (0 ..< d).reduce(1.0) { $0 * marg[$1][c[$1]] }
        }
    }

    private static func conditionalExpectations(mask: Int, g: FANOVAInputValidator.ValidatedGrid, probs: [Double]) -> [Double] {
        var bW: [Int: Double] = [:]; var bV: [Int: Double] = [:]; var keys = Array(repeating: 0, count: g.stateCount)
        for s in 0 ..< g.stateCount where probs[s] > 0 {
            let c = FANOVAInputValidator.stateCoords(s, cards: g.cards, strides: g.strides)
            var key = 0; for j in 0 ..< g.cards.count where (mask & (1 << j)) != 0 { key = key * g.cards[j] + c[j] }
            keys[s] = key; bW[key, default: 0] += probs[s]; bV[key, default: 0] += probs[s] * g.values[s]
        }
        return (0 ..< g.stateCount).map { s in let w = bW[keys[s]] ?? 0; return w > 0 ? (bV[keys[s]] ?? 0) / w : 0 }
    }

    private static func buildProductSobolReport(
        g: FANOVAInputValidator.ValidatedGrid, probs: [Double], mean: Double, totalVar: Double, maxOrder: Int
    ) -> FANOVAReport {
        let d = g.cards.count; let subsetCount = 1 << d
        let condMeans = [Array(repeating: mean, count: g.stateCount)] + (1 ..< subsetCount).map { conditionalExpectations(mask: $0, g: g, probs: probs) }
        var pure = Array(repeating: Array(repeating: 0.0, count: g.stateCount), count: subsetCount); pure[0] = condMeans[0]
        var subsetVars = Array(repeating: 0.0, count: subsetCount)
        for mask in 1 ..< subsetCount {
            for s in 0 ..< g.stateCount {
                var val = 0.0; var sub = mask
                while true {
                    val += ((mask.nonzeroBitCount - sub.nonzeroBitCount) & 1 == 0 ? 1.0 : -1.0) * condMeans[sub][s]
                    if sub == 0 { break }; sub = (sub - 1) & mask
                }
                pure[mask][s] = val; subsetVars[mask] += probs[s] * val * val
            }
        }
        let denom = totalVar > 1e-15 ? totalVar : 1.0
        let comps = (1 ..< subsetCount).filter { $0.nonzeroBitCount <= maxOrder }.map { mask -> FANOVAComponentSummary in
            let scope = (0 ..< d).filter { (mask & (1 << $0)) != 0 }
            return FANOVAComponentSummary(scope: scope, variableIDs: scope.map { g.ids[$0] }, order: scope.count, variance: subsetVars[mask], fractionOfTotal: subsetVars[mask] / denom)
        }.sorted { $0.order != $1.order ? $0.order < $1.order : $0.variance > $1.variance }
        var report = FANOVAReport(method: .sobolHoeffding, variableIDs: g.ids, intercept: mean, totalVariance: totalVar, explainedVariance: comps.reduce(0) { $0 + $1.variance })
        report.varianceSumResidual = abs(totalVar - subsetVars.dropFirst().reduce(0, +))
        report.maxOrthogonalityViolation = computeProductOrthogonality(g: g, probs: probs, pure: pure, maxOrder: maxOrder)
        report.predictionPreservationError = (0 ..< g.stateCount).filter { probs[$0] > 0 }.map { s in abs(g.values[s] - pure.reduce(0) { $0 + $1[s] }) }.max() ?? 0
        report.sobolIndices = (0 ..< d).map { j in
            let s1 = subsetVars[1 << j] / denom
            let sT = (1 ..< subsetCount).reduce(0.0) { ($1 & (1 << j)) != 0 ? $0 + subsetVars[$1] : $0 } / denom
            return FANOVASobolIndex(featureIndex: j, variableID: g.ids[j], firstOrder: s1, totalOrder: sT, interactionShare: max(0, sT - s1))
        }
        report.components = comps
        return report
    }

    private static func computeProductOrthogonality(g: FANOVAInputValidator.ValidatedGrid, probs: [Double], pure: [[Double]], maxOrder: Int) -> Double {
        let d = g.cards.count; var maxV = 0.0
        for mask in 1 ..< (1 << d) where mask.nonzeroBitCount <= maxOrder {
            for j in 0 ..< d where (mask & (1 << j)) != 0 {
                let sub = mask ^ (1 << j); var wS: [Int: Double] = [:]; var vS: [Int: Double] = [:]
                for s in 0 ..< g.stateCount where probs[s] > 0 {
                    let c = FANOVAInputValidator.stateCoords(s, cards: g.cards, strides: g.strides)
                    var key = 0; for k in 0 ..< d where (sub & (1 << k)) != 0 { key = key * g.cards[k] + c[k] }
                    wS[key, default: 0] += probs[s]; vS[key, default: 0] += probs[s] * pure[mask][s]
                }
                for (k, w) in wS where w > 1e-15 { maxV = max(maxV, abs((vS[k] ?? 0) / w)) }
            }
        }
        return maxV
    }

    private static func buildCorrelatedReport(
        g: FANOVAInputValidator.ValidatedGrid, probs: [Double], mean: Double, totalVar: Double, maxOrder: Int
    ) -> FANOVAReport {
        let d = g.cards.count; let denom = totalVar > 1e-15 ? totalVar : 1.0; let allMask = (1 << d) - 1
        let comps: [FANOVAComponentSummary] = (1 ..< (1 << d)).filter { $0.nonzeroBitCount <= maxOrder }.map { mask in
            let cond = conditionalExpectations(mask: mask, g: g, probs: probs)
            let v = zip(probs, cond).reduce(0.0) { $0 + $1.0 * ($1.1 - mean) * ($1.1 - mean) }
            let scope = (0 ..< d).filter { (mask & (1 << $0)) != 0 }
            var c = FANOVAComponentSummary(scope: scope, variableIDs: scope.map { g.ids[$0] }, order: scope.count, variance: v, fractionOfTotal: v / denom)
            c.conditionalVariance = v; return c
        }.sorted { $0.order != $1.order ? $0.order < $1.order : $0.variance > $1.variance }
        let sobol = (0 ..< d).map { j -> FANOVASobolIndex in
            let s1 = (comps.first { $0.scope == [j] }?.variance ?? 0) / denom
            let minusJ = conditionalExpectations(mask: allMask ^ (1 << j), g: g, probs: probs)
            let sT = max(0, (totalVar - zip(probs, minusJ).reduce(0.0) { $0 + $1.0 * ($1.1 - mean) * ($1.1 - mean) }) / denom)
            var idx = FANOVASobolIndex(featureIndex: j, variableID: g.ids[j], firstOrder: s1, totalOrder: sT, interactionShare: max(0, sT - s1))
            idx.conditionalShare = s1; return idx
        }
        var report = FANOVAReport(method: .cFANOVA, variableIDs: g.ids, intercept: mean, totalVariance: totalVar, explainedVariance: min(totalVar, sobol.reduce(0) { $0 + $1.firstOrder * totalVar }))
        report.sobolIndices = sobol; report.components = comps
        return report
    }
}

private enum FANOVAHookerEngine {
    struct ReportContext {
        let g: FANOVAInputValidator.ValidatedGrid; let coords: [[Int]]; let f0: Double; let mains: [[Double]]
        let pairs: [FANOVAPairTable]; let totalVar: Double; let maxViol: Double; let presErr: Double; let iters: Int; let converged: Bool
    }

    static func run(grid: FANOVAGridSpec, maxIterations: Int, tolerance: Double) throws(BasaltError) -> FANOVAReport {
        let g = try FANOVAInputValidator.validateGrid(grid)
        let coords = (0 ..< g.stateCount).map { FANOVAInputValidator.stateCoords($0, cards: g.cards, strides: g.strides) }
        var (f0, mains, pairs) = try initializeComponents(grid: grid, g: g, coords: coords)
        let before = evaluateModel(f0: f0, mains: mains, pairs: pairs, coords: coords, cards: g.cards)
        var iters = 0; var maxViol = Double.infinity
        for step in 1 ... maxIterations {
            iters = step; sweepPairs(g: g, coords: coords, mains: &mains, pairs: &pairs); centerMains(g: g, coords: coords, f0: &f0, mains: &mains)
            maxViol = maxViolation(g: g, coords: coords, mains: mains, pairs: pairs); if maxViol <= tolerance { break }
        }
        let after = evaluateModel(f0: f0, mains: mains, pairs: pairs, coords: coords, cards: g.cards)
        let presErr = (0 ..< g.stateCount).filter { g.probs[$0] > 0 }.map { abs(before[$0] - after[$0]) }.max() ?? 0
        let totalVar = zip(g.probs, after).reduce(0.0) { $0 + $1.0 * ($1.1 - f0) * ($1.1 - f0) }
        return buildReport(ReportContext(g: g, coords: coords, f0: f0, mains: mains, pairs: pairs, totalVar: totalVar, maxViol: maxViol, presErr: presErr, iters: iters, converged: maxViol <= tolerance))
    }

    private static func initializeComponents(grid: FANOVAGridSpec, g: FANOVAInputValidator.ValidatedGrid, coords: [[Int]]) throws(BasaltError) -> (Double, [[Double]], [FANOVAPairTable]) {
        let d = g.cards.count
        let defaultPairs: [FANOVAPairTable] = (0 ..< d).flatMap { i in ((i + 1) ..< d).map { j in FANOVAPairTable(i: i, j: j, values: Array(repeating: 0, count: g.cards[i] * g.cards[j])) } }
        if grid.mainEffects != nil || grid.pairEffects != nil {
            return (grid.intercept, grid.mainEffects ?? (0 ..< d).map { Array(repeating: 0, count: g.cards[$0]) }, grid.pairEffects ?? defaultPairs)
        }
        var mainOff: [Int] = []; var cur = 1; for k in g.cards { mainOff.append(cur); cur += k }
        var pairOff: [Int] = []; for p in defaultPairs { pairOff.append(cur); cur += p.values.count }
        var design: [[Double]] = []; var w: [Double] = []; var y: [Double] = []
        for s in 0 ..< g.stateCount where g.probs[s] > 0 {
            var row = Array(repeating: 0.0, count: cur); row[0] = 1.0
            for j in 0 ..< d { row[mainOff[j] + coords[s][j]] = 1.0 }
            for (idx, p) in defaultPairs.enumerated() { row[pairOff[idx] + coords[s][p.i] * g.cards[p.j] + coords[s][p.j]] = 1.0 }
            design.append(row); w.append(g.probs[s]); y.append(g.values[s])
        }
        let coef = try ConstrainedWLSSolver.solve(design: design, targets: y, weights: w).coefficients
        let mains = (0 ..< d).map { j in (0 ..< g.cards[j]).map { coef[mainOff[j] + $0] } }
        var pairs = defaultPairs
        for idx in pairs.indices { pairs[idx].values = (0 ..< pairs[idx].values.count).map { coef[pairOff[idx] + $0] } }
        return (coef[0], mains, pairs)
    }

    private static func sweepPairs(g: FANOVAInputValidator.ValidatedGrid, coords: [[Int]], mains: inout [[Double]], pairs: inout [FANOVAPairTable]) {
        for idx in pairs.indices {
            let i = pairs[idx].i; let j = pairs[idx].j; let ki = g.cards[i]; let kj = g.cards[j]
            var joint = Array(repeating: 0.0, count: ki * kj)
            for s in 0 ..< g.stateCount { joint[coords[s][i] * kj + coords[s][j]] += g.probs[s] }
            for a in 0 ..< ki {
                let w = (0 ..< kj).reduce(0.0) { $0 + joint[a * kj + $1] }
                if w > 1e-15 {
                    let mu = (0 ..< kj).reduce(0.0) { $0 + joint[a * kj + $1] * pairs[idx].values[a * kj + $1] } / w
                    mains[i][a] += mu; for b in 0 ..< kj { pairs[idx].values[a * kj + b] -= mu }
                }
            }
            for b in 0 ..< kj {
                let w = (0 ..< ki).reduce(0.0) { $0 + joint[$1 * kj + b] }
                if w > 1e-15 {
                    let nu = (0 ..< ki).reduce(0.0) { $0 + joint[$1 * kj + b] * pairs[idx].values[$1 * kj + b] } / w
                    mains[j][b] += nu; for a in 0 ..< ki { pairs[idx].values[a * kj + b] -= nu }
                }
            }
        }
    }

    private static func centerMains(g: FANOVAInputValidator.ValidatedGrid, coords: [[Int]], f0: inout Double, mains: inout [[Double]]) {
        for j in 0 ..< g.cards.count {
            var marg = Array(repeating: 0.0, count: g.cards[j]); for s in 0 ..< g.stateCount { marg[coords[s][j]] += g.probs[s] }
            let mean = zip(marg, mains[j]).reduce(0.0) { $0 + $1.0 * $1.1 }
            f0 += mean; for a in 0 ..< g.cards[j] { mains[j][a] -= mean }
        }
    }

    private static func maxViolation(g: FANOVAInputValidator.ValidatedGrid, coords: [[Int]], mains: [[Double]], pairs: [FANOVAPairTable]) -> Double {
        var maxV = (0 ..< g.cards.count).map { j in abs((0 ..< g.stateCount).reduce(0.0) { $0 + g.probs[$1] * mains[j][coords[$1][j]] }) }.max() ?? 0
        for p in pairs {
            let ki = g.cards[p.i]; let kj = g.cards[p.j]; var joint = Array(repeating: 0.0, count: ki * kj)
            for s in 0 ..< g.stateCount { joint[coords[s][p.i] * kj + coords[s][p.j]] += g.probs[s] }
            for a in 0 ..< ki { let w = (0 ..< kj).reduce(0.0) { $0 + joint[a * kj + $1] }; if w > 1e-15 { maxV = max(maxV, abs((0 ..< kj).reduce(0.0) { $0 + joint[a * kj + $1] * p.values[a * kj + $1] } / w)) } }
            for b in 0 ..< kj { let w = (0 ..< ki).reduce(0.0) { $0 + joint[$1 * kj + b] }; if w > 1e-15 { maxV = max(maxV, abs((0 ..< ki).reduce(0.0) { $0 + joint[$1 * kj + b] * p.values[$1 * kj + b] } / w)) } }
        }
        return maxV
    }

    private static func evaluateModel(f0: Double, mains: [[Double]], pairs: [FANOVAPairTable], coords: [[Int]], cards: [Int]) -> [Double] {
        coords.map { c in f0 + mains.indices.reduce(0.0) { $0 + mains[$1][c[$1]] } + pairs.reduce(0.0) { $0 + $1.values[c[$1.i] * cards[$1.j] + c[$1.j]] } }
    }

    private static func buildReport(_ ctx: ReportContext) -> FANOVAReport {
        let g = ctx.g; let denom = ctx.totalVar > 1e-15 ? ctx.totalVar : 1.0; var comps: [FANOVAComponentSummary] = []
        let mainVars = (0 ..< g.cards.count).map { j -> Double in
            let v = (0 ..< g.stateCount).reduce(0.0) { $0 + g.probs[$1] * ctx.mains[j][ctx.coords[$1][j]] * ctx.mains[j][ctx.coords[$1][j]] }
            comps.append(FANOVAComponentSummary(scope: [j], variableIDs: [g.ids[j]], order: 1, variance: v, fractionOfTotal: v / denom)); return v
        }
        var pairVars = Array(repeating: 0.0, count: g.cards.count)
        for p in ctx.pairs {
            let kj = g.cards[p.j]
            let v = (0 ..< g.stateCount).reduce(0.0) { let x = p.values[ctx.coords[$1][p.i] * kj + ctx.coords[$1][p.j]]; return $0 + g.probs[$1] * x * x }
            pairVars[p.i] += v; pairVars[p.j] += v
            comps.append(FANOVAComponentSummary(scope: [p.i, p.j], variableIDs: [g.ids[p.i], g.ids[p.j]], order: 2, variance: v, fractionOfTotal: v / denom))
        }
        var report = FANOVAReport(method: .stoneHooker, variableIDs: g.ids, intercept: ctx.f0, totalVariance: ctx.totalVar, explainedVariance: comps.reduce(0) { $0 + $1.variance })
        report.maxOrthogonalityViolation = ctx.maxViol; report.predictionPreservationError = ctx.presErr
        report.iterationsUsed = ctx.iters; report.converged = ctx.converged; report.components = comps
        report.sobolIndices = (0 ..< g.cards.count).map { j in
            FANOVASobolIndex(featureIndex: j, variableID: g.ids[j], firstOrder: mainVars[j] / denom, totalOrder: (mainVars[j] + pairVars[j]) / denom, interactionShare: pairVars[j] / denom)
        }
        return report
    }
}

private enum FANOVAAmariEngine {
    static func run(grid: FANOVAGridSpec, maxOrder: Int, maxIterations: Int, tolerance: Double) throws(BasaltError) -> FANOVAReport {
        let g = try FANOVAInputValidator.validateGrid(grid)
        let vars = zip(g.ids, g.cards).map { AdditiveVariableSpec(id: $0.0, cardinality: $0.1) }
        var klReq = AdditiveKLDecompositionRequest(variables: vars, targetProbabilities: g.probs, maxOrder: min(maxOrder, g.cards.count))
        klReq.ipfIterations = maxIterations; klReq.ipfTolerance = tolerance
        let kl = try AdditiveEnergyKLCore.decompose(klReq)
        let totalKL = max(1e-15, kl.totalKLFromUniform)
        let comps = kl.nextModeCandidates.map { FANOVAComponentSummary(scope: $0.scope, variableIDs: $0.variableIDs, order: $0.order, variance: $0.klGain, fractionOfTotal: $0.klGain / totalKL) }
        var amari = AmariANOVAReport(
            entropy: kl.entropy, totalKLFromUniform: kl.totalKLFromUniform, orderKLs: kl.levels.map(\.klToTarget),
            incrementalKLs: kl.levels.map(\.incrementalGain), pythagoreanResiduals: kl.levels.map(\.pythagoreanResidual)
        )
        amari.topInteractions = comps
        var report = FANOVAReport(method: .amariANOVA, variableIDs: g.ids, intercept: -kl.logPartitionFunction, totalVariance: kl.totalKLFromUniform, explainedVariance: kl.totalKLFromUniform - kl.residualKL)
        report.varianceSumResidual = kl.telescopingResidual; report.maxOrthogonalityViolation = kl.levels.map(\.pythagoreanResidual).max() ?? 0
        report.converged = kl.levels.allSatisfy(\.converged); report.iterationsUsed = kl.levels.map(\.ipfIterationsUsed).max() ?? 0
        report.components = comps; report.amari = amari
        return report
    }
}

private enum FANOVASuppressorBridge {
    static func runDIP(dataset: FANOVATabularDataset, ridge: Double) throws(BasaltError) -> FANOVAReport {
        let std = SuppressorGAM1198Core.standardize(samples: dataset.samples, targets: dataset.targets)
        let d = std.xMean.count; let names = dataset.featureNames ?? (0 ..< d).map { "x\($0)" }
        let eigen = SymmetricMatrixOps1198.jacobiEigen(symmetric: std.corr, dim: d)
        let whiten = eigen.inverseSqrtMatrix(floor: max(1e-6, ridge))
        let zRows = std.xStd.map { SymmetricMatrixOps1198.multiplySquare(whiten, vector: $0, dim: d) }
        let gamma = (0 ..< d).map { j in zRows.indices.reduce(0.0) { $0 + zRows[$1][j] * std.yc[$1] } / Double(zRows.count) }
        let wDip = SymmetricMatrixOps1198.multiplySquare(whiten, vector: gamma, dim: d).enumerated().map { $0.element / std.xScale[$0.offset] }
        let wNaive = SuppressorGAM1198Core.solveRidgeWeights(std: std, ridge: max(ridge, 0.05))
        let zVars = gamma.map { $0 * $0 }; let denom = std.yVar > 1e-15 ? std.yVar : 1.0; let inv = eigen.inverseMatrix(floor: 1e-8)
        var sup = SuppressorReport(naiveWeights: wNaive, purifiedWeights: wDip, vifScores: (0 ..< d).map { inv[$0 * d + $0] }, uniqueR2Scores: zVars.map { $0 / denom }, suppressorIndices: [])
        sup.naiveVariances = (0 ..< d).map { pow(wNaive[$0] * std.xScale[$0], 2) }; sup.purifiedVariances = zVars
        let bDip = std.yMean - zip(std.xMean, wDip).reduce(0) { $0 + $1.0 * $1.1 }
        var report = FANOVAReport(method: .dip, variableIDs: names, intercept: bDip, totalVariance: std.yVar, explainedVariance: min(std.yVar, zVars.reduce(0, +)))
        attachLinearSummaries(&report, variances: zVars, suppressor: sup)
        return report
    }

    static func runPureOrPattern(
        dataset: FANOVATabularDataset, method: FANOVAMethod, ridge: Double, suppressorThreshold: Double, clusterThreshold: Double
    ) -> FANOVAReport {
        let out = SuppressorGAM1198Core.runSuppressorReport(
            samples: dataset.samples, targets: dataset.targets, ridge: ridge,
            suppressorThreshold: suppressorThreshold, clusterThreshold: clusterThreshold
        )
        let names = dataset.featureNames ?? (0 ..< out.std.xMean.count).map { "x\($0)" }
        var report = FANOVAReport(method: method, variableIDs: names, intercept: out.intercept, totalVariance: out.std.yVar, explainedVariance: max(0, out.std.yVar - out.report.purifiedMSE))
        attachLinearSummaries(&report, variances: out.report.purifiedVariances, suppressor: out.report)
        return report
    }

    private static func attachLinearSummaries(_ report: inout FANOVAReport, variances: [Double], suppressor: SuppressorReport) {
        let denom = report.totalVariance > 1e-15 ? report.totalVariance : 1.0
        report.sobolIndices = report.variableIDs.indices.map {
            FANOVASobolIndex(featureIndex: $0, variableID: report.variableIDs[$0], firstOrder: variances[$0] / denom, totalOrder: variances[$0] / denom, interactionShare: 0)
        }
        report.components = report.variableIDs.indices.map {
            FANOVAComponentSummary(scope: [$0], variableIDs: [report.variableIDs[$0]], order: 1, variance: variances[$0], fractionOfTotal: variances[$0] / denom)
        }
        report.suppressor = suppressor
    }
}
