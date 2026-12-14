import BasaltCore
import Foundation
import MLX
import MLXNN
import MLXOptimizers

public final class ORSFModule: Module {
    @ParameterInfo(key: "jumps") public var jumps: MLXArray
    @ParameterInfo(key: "bias") public var bias: MLXArray
    public let stumpCount: Int

    public init(stumpCount: Int) {
        self.stumpCount = stumpCount
        _jumps.wrappedValue = MLXArray.zeros([Swift.max(1, stumpCount)], dtype: .float32)
        _bias.wrappedValue = MLXArray.zeros([1], dtype: .float32)
        super.init()
    }

    public func callAsFunction(_ indicators: MLXArray) -> MLXArray {
        stumpCount == 0 ? MLX.broadcast(bias, to: [indicators.dim(0)]) : (bias + MLX.matmul(indicators.asType(.float32), jumps))
    }
}

public final class ANOVATPNNModule: Module {
    @ParameterInfo(key: "w1") public var w1: MLXArray
    @ParameterInfo(key: "b1") public var b1: MLXArray
    @ParameterInfo(key: "w_main") public var wMain: MLXArray
    @ParameterInfo(key: "w_pair") public var wPair: MLXArray
    @ParameterInfo(key: "bias") public var bias: MLXArray
    public let featureCount: Int
    public let basisCount: Int
    public let pairs: [(Int, Int)]

    public init(featureCount: Int, basisCount: Int = 8, pairs: [(Int, Int)]) {
        self.featureCount = featureCount
        self.basisCount = basisCount
        self.pairs = pairs
        let k = Swift.max(1, pairs.count)
        let scale = Float(0.1 / Foundation.sqrt(Double(basisCount)))
        _w1.wrappedValue = MLXRandom.normal([featureCount, basisCount], dtype: .float32) * Float(0.6)
        _b1.wrappedValue = MLXRandom.uniform(low: Float(-1.2), high: Float(1.2), [featureCount, basisCount], dtype: .float32)
        _wMain.wrappedValue = MLXRandom.normal([featureCount, basisCount], dtype: .float32) * scale
        _wPair.wrappedValue = MLXRandom.normal([k, basisCount, basisCount], dtype: .float32) * scale
        _bias.wrappedValue = MLXArray.zeros([1], dtype: .float32)
        super.init()
    }

    public func basisFunctions(_ x: MLXArray) -> MLXArray {
        tanh(MLX.expandedDimensions(x.asType(.float32), axis: -1) * w1 + b1)
    }

    public func forwardMainShapes(_ x: MLXArray) -> MLXArray { MLX.sum(basisFunctions(x) * wMain, axis: -1) }

    public func forwardPairShapes(_ x: MLXArray) -> MLXArray {
        if pairs.isEmpty { return MLXArray.zeros([x.dim(0), 0], dtype: .float32) }
        let phi = basisFunctions(x)
        let phiL = phi.take(MLXArray(pairs.map { Int32($0.0) }), axis: 1)
        let phiR = phi.take(MLXArray(pairs.map { Int32($0.1) }), axis: 1)
        let mixed = MLX.sum(MLX.expandedDimensions(phiL, axis: -1) * wPair, axis: 2)
        return MLX.sum(mixed * phiR, axis: -1)
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let pairSum = pairs.isEmpty ? MLXArray.zeros([x.dim(0)], dtype: .float32) : MLX.sum(forwardPairShapes(x), axis: -1)
        return bias + MLX.sum(forwardMainShapes(x), axis: -1) + pairSum
    }
}

public final class FlagGAMModule: Module {
    @ModuleInfo(key: "base_net") public var baseNet: NAMModule
    @ModuleInfo(key: "branch_nets") public var branchNets: [NAMModule]
    @ParameterInfo(key: "gate_weights") public var gateWeights: MLXArray
    public let branchCount: Int

    public init(featureCount: Int, hiddenWidth: Int, branchCount: Int) {
        self.branchCount = branchCount
        _baseNet.wrappedValue = NAMModule(featureCount: featureCount, hiddenWidth: hiddenWidth)
        _branchNets.wrappedValue = (0 ..< branchCount).map { _ in NAMModule(featureCount: featureCount, hiddenWidth: hiddenWidth) }
        _gateWeights.wrappedValue = MLXArray.ones([Swift.max(1, branchCount)], dtype: .float32)
        super.init()
    }

    public func forwardWithFlags(_ x: MLXArray, flags: MLXArray) -> MLXArray {
        var total = baseNet(x)
        for r in 0 ..< branchCount { total = total + branchNets[r](x) * flags[0..., r] * gateWeights[r] }
        return total
    }
}

package enum PurifiedAndRegionalRunner: Sendable {
    package static func run(method: NeuralGAMMethod, ctx: PreparedTabularData) throws(BasaltError) -> MethodFitResult {
        switch method {
        case .orsf: return try ORSFEngine.run(ctx)
        case .anovaTPNN: return try ANOVATPNNEngine.run(ctx)
        case .ram: return try RegionalGAMEngine.runRAM(ctx)
        case .calm: return try RegionalGAMEngine.runConditional(ctx, maxDepth: 1)
        case .conditionalGAMTree: return try RegionalGAMEngine.runConditional(ctx, maxDepth: Swift.min(2, ctx.config.treeDepth))
        case .flagGAM: return try RegionalGAMEngine.runFlagGAM(ctx)
        default: return try ORSFEngine.run(ctx)
        }
    }
}

private enum ORSFEngine {
    static func run(_ ctx: PreparedTabularData) throws(BasaltError) -> MethodFitResult {
        let m = Swift.max(2, Swift.min(ctx.config.binCount, 12))
        var thresholds = initThresholds(rows: ctx.rawX, bins: m)
        var phi = buildIndicators(rows: ctx.rawX, thresholds: thresholds)
        var model = ORSFModule(stumpCount: thresholds.reduce(0) { $0 + $1.count })
        let pen = Float(ctx.config.sparsityPenalty)
        var losses: [Double] = [], passCfg = ctx.config
        passCfg.epochs = Swift.max(15, ctx.config.epochs / 2)
        for pass in 0 ..< 2 {
            let stepLosses = try AdditiveMLXCoreHelper.trainLoop(model, arrays: [phi, ctx.yCentered], config: passCfg) { mod, arrs in
                AdditiveMLXCoreHelper.mse(mod(arrs[0]), arrs[1]) + pen * MLX.sum(MLX.sqrt(MLX.square(mod.jumps) + Float(1e-6)))
            }
            losses.append(contentsOf: stepLosses)
            if pass == 0 {
                refineThresholds(ctx: ctx, thresholds: &thresholds, jumps: model.jumps.asArray(Float.self).map(Double.init), bias: Double(model.bias.item(Float.self)))
                phi = buildIndicators(rows: ctx.rawX, thresholds: thresholds)
                model = ORSFModule(stumpCount: thresholds.reduce(0) { $0 + $1.count })
            }
        }
        return finalizeORSF(model: model, thresholds: thresholds, phiTrain: phi, losses: losses, ctx: ctx)
    }

    private static func initThresholds(rows: [[Double]], bins m: Int) -> [[Double]] {
        (0 ..< rows[0].count).map { j in
            let s = rows.map { $0[j] }.sorted()
            var cuts: [Double] = []
            for k in 1 ..< m {
                let v = s[(k * (s.count - 1)) / m]
                if cuts.last.map({ v > $0 + 1e-9 }) ?? true { cuts.append(v) }
            }
            return cuts.isEmpty ? [s[s.count / 2]] : cuts
        }
    }

    private static func buildIndicators(rows: [[Double]], thresholds: [[Double]]) -> MLXArray {
        let total = thresholds.reduce(0) { $0 + $1.count }
        var flat: [Float] = []
        flat.reserveCapacity(rows.count * total)
        for row in rows { for j in thresholds.indices { for cut in thresholds[j] { flat.append(row[j] > cut ? 1.0 : 0.0) } } }
        return MLXArray(flat).reshaped([rows.count, total])
    }

    private static func refineThresholds(ctx: PreparedTabularData, thresholds: inout [[Double]], jumps: [Double], bias: Double) {
        var offset = 0
        for j in 0 ..< ctx.d {
            let s = ctx.rawX.map { $0[j] }.sorted()
            for k in thresholds[j].indices where Swift.abs(jumps[offset + k]) >= 1e-4 {
                let w = jumps[offset + k]
                let lo = k > 0 ? thresholds[j][k - 1] : s[0], hi = (k + 1 < thresholds[j].count) ? thresholds[j][k + 1] : s[s.count - 1]
                var best = thresholds[j][k], bestErr = Double.infinity
                for step in 1 ... 5 {
                    let cand = lo + (hi - lo) * Double(step) / 6.0
                    let err = (0 ..< ctx.n).reduce(0.0) { let d = (ctx.rawY[$1] - ctx.yMean) - (bias + w * (ctx.rawX[$1][j] > cand ? 1.0 : 0.0)); return $0 + d * d }
                    if err < bestErr { bestErr = err; best = cand }
                }
                thresholds[j][k] = best
            }
            offset += thresholds[j].count
        }
    }

    private static func finalizeORSF(
        model: ORSFModule, thresholds: [[Double]], phiTrain: MLXArray, losses: [Double], ctx: PreparedTabularData
    ) -> MethodFitResult {
        let phiQuery = buildIndicators(rows: ctx.rawQueryX, thresholds: thresholds)
        let trPred = model(phiTrain), qPred = model(phiQuery)
        eval(trPred, qPred, model.jumps, model.bias)
        let jumps = model.jumps.asArray(Float.self).map { Swift.abs($0) > 1e-3 ? Double($0) : 0.0 }
        var offsets = Array(repeating: 0, count: thresholds.count), acc = 0
        for j in thresholds.indices { offsets[j] = acc; acc += thresholds[j].count }
        func shapes(_ rows: [[Double]]) -> [[Double]] {
            rows.map { row in thresholds.indices.map { j in thresholds[j].indices.reduce(0.0) { $0 + (row[j] > thresholds[j][$1] ? jumps[offsets[j] + $1] : 0.0) } } }
        }
        let curves: [(centers: [Double], values: [Double])] = thresholds.indices.map { j in
            let col = ctx.rawX.map { $0[j] }, lo = col.min() ?? 0.0, hi = col.max() ?? 1.0
            var cs = [0.5 * (lo + thresholds[j][0])], vs = [0.0], run = 0.0
            for k in thresholds[j].indices {
                run += jumps[offsets[j] + k]
                cs.append(0.5 * (thresholds[j][k] + (k + 1 < thresholds[j].count ? thresholds[j][k + 1] : hi)))
                vs.append(run)
            }
            return (cs, vs)
        }
        return MethodFitResult(
            trainPreds: trPred.asArray(Float.self).map { Double($0) + ctx.yMean },
            queryPreds: qPred.asArray(Float.self).map { Double($0) + ctx.yMean },
            mainShapes: shapes(ctx.rawX), queryMainShapes: shapes(ctx.rawQueryX),
            intercept: ctx.yMean + Double(model.bias.item(Float.self)), lossHistory: losses,
            activeStumpCount: jumps.filter { $0 != 0.0 }.count, customBinShapes: curves
        )
    }
}

private enum ANOVATPNNEngine {
    struct GridState {
        let features: [Int], cards: [Int], strides: [Int], edges: [[Double]]
        let centersRaw: [[Double]], centersStd: [[Double]], probs: [Double], totalStates: Int
        var f0: Double = 0.0, mains: [[Double]] = [], pairs: [FANOVAPairTable] = []
    }

    static func run(_ ctx: PreparedTabularData) throws(BasaltError) -> MethodFitResult {
        let cfg = ctx.config
        let pairs = AdditiveMLXCoreHelper.candidatePairs(featureCount: ctx.d, limit: cfg.maxInteractions)
        let model = withRandomState(MLXRandom.RandomState(seed: cfg.seed)) {
            ANOVATPNNModule(featureCount: ctx.d, basisCount: Swift.min(cfg.basisCount, 12), pairs: pairs)
        }
        let pen = Float(cfg.sparsityPenalty)
        let losses = try AdditiveMLXCoreHelper.trainLoop(model, arrays: [ctx.xStdArray, ctx.yCentered], config: cfg) { mod, arrs in
            AdditiveMLXCoreHelper.mse(mod(arrs[0]), arrs[1]) + pen * MLX.mean(MLX.square(MLX.mean(mod.forwardMainShapes(arrs[0]), axis: 0)))
        }
        var state = buildGridState(ctx: ctx)
        evaluateModelOnGrid(model: model, state: &state, pairs: pairs)
        var spec = FANOVAGridSpec(variableIDs: state.features.map { ctx.featureNames[$0] }, cardinalities: state.cards, probabilities: state.probs, intercept: state.f0)
        spec.mainEffects = state.mains
        spec.pairEffects = state.pairs
        let hooker = try GeneralizedFANOVA1198Core.stoneHooker(grid: spec, maxIterations: cfg.purifyIterations, tolerance: cfg.purifyTolerance)
        purifyTables(&state, maxIter: cfg.purifyIterations)
        return assembleReport(ctx: ctx, state: state, hooker: hooker, losses: losses)
    }

    private static func buildGridState(ctx: PreparedTabularData) -> GridState {
        let dGrid = Swift.min(ctx.d, FANOVALimits1198.maxGridVariables), features = Array(0 ..< dGrid)
        var cards = Array(repeating: Swift.min(Swift.max(2, ctx.config.binCount), 6), count: dGrid)
        while cards.reduce(1, *) > FANOVALimits1198.maxGridStates, let idx = cards.indices.first(where: { cards[$0] > 2 }) { cards[idx] -= 1 }
        let total = cards.reduce(1, *)
        var strides = Array(repeating: 1, count: dGrid)
        for j in stride(from: dGrid - 2, through: 0, by: -1) { strides[j] = strides[j + 1] * cards[j + 1] }
        var edges: [[Double]] = [], cRaw: [[Double]] = [], cStd: [[Double]] = []
        for idx in 0 ..< dGrid {
            let j = features[idx], k = cards[idx], s = ctx.rawX.map { $0[j] }.sorted()
            edges.append((1 ..< k).map { s[($0 * (s.count - 1)) / k] })
            let raw = (0 ..< k).map { b in s[((b * (s.count - 1)) / k + ((b + 1) * (s.count - 1)) / k) / 2] }
            cRaw.append(raw); cStd.append(raw.map { ($0 - ctx.xMean[j]) / ctx.xStd[j] })
        }
        var probs = Array(repeating: 0.0, count: total)
        for row in ctx.rawX {
            var st = 0
            for idx in 0 ..< dGrid { st += (edges[idx].firstIndex(where: { row[features[idx]] <= $0 }) ?? (cards[idx] - 1)) * strides[idx] }
            probs[st] += 1.0 / Double(ctx.n)
        }
        return GridState(features: features, cards: cards, strides: strides, edges: edges, centersRaw: cRaw, centersStd: cStd, probs: probs, totalStates: total)
    }
}

extension ANOVATPNNEngine {
    private static func evaluateModelOnGrid(model: ANOVATPNNModule, state: inout GridState, pairs: [(Int, Int)]) {
        eval(model.bias)
        state.f0 = Double(model.bias.item(Float.self))
        let dGrid = state.features.count
        for idx in 0 ..< dGrid {
            let j = state.features[idx], k = state.cards[idx]
            var flat = Array(repeating: Float(0), count: k * model.featureCount)
            for b in 0 ..< k { flat[b * model.featureCount + j] = Float(state.centersStd[idx][b]) }
            let out = model.forwardMainShapes(MLXArray(flat).reshaped([k, model.featureCount]))
            eval(out)
            state.mains.append((0 ..< k).map { Double(out[$0, j].item(Float.self)) })
        }
        for pIdx in pairs.indices {
            let (fi, fj) = pairs[pIdx]
            guard fi < dGrid, fj < dGrid else { continue }
            let ki = state.cards[fi], kj = state.cards[fj]
            var flat = Array(repeating: Float(0), count: ki * kj * model.featureCount)
            for a in 0 ..< ki {
                for b in 0 ..< kj {
                    let base = (a * kj + b) * model.featureCount
                    flat[base + fi] = Float(state.centersStd[fi][a]); flat[base + fj] = Float(state.centersStd[fj][b])
                }
            }
            let out = model.forwardPairShapes(MLXArray(flat).reshaped([ki * kj, model.featureCount]))
            eval(out)
            state.pairs.append(FANOVAPairTable(i: fi, j: fj, values: (0 ..< (ki * kj)).map { Double(out[$0, pIdx].item(Float.self)) }))
        }
    }

    private static func purifyTables(_ state: inout GridState, maxIter: Int) {
        let d = state.cards.count
        let coords = (0 ..< state.totalStates).map { st -> [Int] in
            var rem = st; return (0 ..< d).map { j in let c = rem / state.strides[j]; rem %= state.strides[j]; return c }
        }
        for _ in 0 ..< Swift.min(maxIter, 64) {
            for idx in state.pairs.indices { sweepPair(idx: idx, coords: coords, state: &state) }
            for j in 0 ..< d {
                var marg = Array(repeating: 0.0, count: state.cards[j])
                for s in 0 ..< state.totalStates { marg[coords[s][j]] += state.probs[s] }
                let mean = zip(marg, state.mains[j]).reduce(0.0) { $0 + $1.0 * $1.1 }
                state.f0 += mean
                for a in 0 ..< state.cards[j] { state.mains[j][a] -= mean }
            }
        }
    }

    private static func sweepPair(idx: Int, coords: [[Int]], state: inout GridState) {
        let i = state.pairs[idx].i, j = state.pairs[idx].j, ki = state.cards[i], kj = state.cards[j]
        var joint = Array(repeating: 0.0, count: ki * kj)
        for s in 0 ..< state.totalStates { joint[coords[s][i] * kj + coords[s][j]] += state.probs[s] }
        for a in 0 ..< ki {
            let w = (0 ..< kj).reduce(0.0) { $0 + joint[a * kj + $1] }
            guard w > 1e-12 else { continue }
            let mu = (0 ..< kj).reduce(0.0) { $0 + joint[a * kj + $1] * state.pairs[idx].values[a * kj + $1] } / w
            state.mains[i][a] += mu
            for b in 0 ..< kj { state.pairs[idx].values[a * kj + b] -= mu }
        }
        for b in 0 ..< kj {
            let w = (0 ..< ki).reduce(0.0) { $0 + joint[$1 * kj + b] }
            guard w > 1e-12 else { continue }
            let nu = (0 ..< ki).reduce(0.0) { $0 + joint[$1 * kj + b] * state.pairs[idx].values[$1 * kj + b] } / w
            state.mains[j][b] += nu
            for a in 0 ..< ki { state.pairs[idx].values[a * kj + b] -= nu }
        }
    }

    private static func assembleReport(ctx: PreparedTabularData, state: GridState, hooker: FANOVAReport, losses: [Double]) -> MethodFitResult {
        let (trPreds, trShapes) = evalInterpolated(rows: ctx.rawX, state: state, yMean: ctx.yMean, dTotal: ctx.d)
        let (qPreds, qShapes) = evalInterpolated(rows: ctx.rawQueryX, state: state, yMean: ctx.yMean, dTotal: ctx.d)
        let inters = state.pairs.map { p -> NeuralGAMInteractionSummary in
            let ki = state.cards[p.i], kj = state.cards[p.j]
            let rms = Foundation.sqrt(p.values.reduce(0.0) { $0 + $1 * $1 } / Double(Swift.max(1, ki * kj)))
            let qi = state.edges[p.i].firstIndex(where: { ctx.rawQueryX[ctx.targetIndex][p.i] <= $0 }) ?? (ki - 1)
            let qj = state.edges[p.j].firstIndex(where: { ctx.rawQueryX[ctx.targetIndex][p.j] <= $0 }) ?? (kj - 1)
            return NeuralGAMInteractionSummary(scope: [p.i, p.j], featureNames: [ctx.featureNames[p.i], ctx.featureNames[p.j]], order: 2, strength: rms, targetContribution: p.values[qi * kj + qj])
        }
        return MethodFitResult(
            trainPreds: trPreds, queryPreds: qPreds, mainShapes: trShapes, queryMainShapes: qShapes,
            intercept: ctx.yMean + state.f0, lossHistory: losses, interactions: inters,
            purification: NeuralGAMPurificationMetrics(maxOrthogonalityViolation: hooker.maxOrthogonalityViolation, predictionPreservationError: hooker.predictionPreservationError, iterationsUsed: hooker.iterationsUsed, converged: hooker.converged)
        )
    }

    private static func evalInterpolated(rows: [[Double]], state: GridState, yMean: Double, dTotal: Int) -> ([Double], [[Double]]) {
        var preds: [Double] = [], shapes: [[Double]] = []
        for row in rows {
            var sRow = Array(repeating: 0.0, count: dTotal), pred = yMean + state.f0
            for idx in state.features.indices {
                let f = state.features[idx], (a, b, t) = bracket(row[f], centers: state.centersRaw[idx])
                let v = (1.0 - t) * state.mains[idx][a] + t * state.mains[idx][b]
                sRow[f] = v; pred += v
            }
            for p in state.pairs {
                let kj = state.cards[p.j], (ia, ib, ti) = bracket(row[state.features[p.i]], centers: state.centersRaw[p.i]), (ja, jb, tj) = bracket(row[state.features[p.j]], centers: state.centersRaw[p.j])
                let lo = (1.0 - tj) * p.values[ia * kj + ja] + tj * p.values[ia * kj + jb], hi = (1.0 - tj) * p.values[ib * kj + ja] + tj * p.values[ib * kj + jb]
                pred += (1.0 - ti) * lo + ti * hi
            }
            preds.append(pred); shapes.append(sRow)
        }
        return (preds, shapes)
    }

    private static func bracket(_ x: Double, centers: [Double]) -> (Int, Int, Double) {
        let last = centers.count - 1
        if last <= 0 || x <= centers[0] { return (0, 0, 0.0) }
        if x >= centers[last] { return (last, last, 0.0) }
        for b in 0 ..< last where x <= centers[b + 1] { return (b, b + 1, (x - centers[b]) / Swift.max(1e-12, centers[b + 1] - centers[b])) }
        return (last, last, 0.0)
    }
}

private enum RegionalGAMEngine {
    struct ThresholdSplit {
        let feature: Int, threshold: Double, leftIndices: [Int], rightIndices: [Int], gain: Double
    }
    struct RegimeSpec {
        let index: Int, gateFeature: Int, threshold: Double, direction: String
    }

    static func runRAM(_ ctx: PreparedTabularData) throws(BasaltError) -> MethodFitResult {
        let k = Swift.max(2, Swift.min(ctx.config.regimeCount, ctx.n / 6))
        let (assign, centroids) = AdditiveMLXCoreHelper.kMeansAssign(rows: ctx.xStdRows, k: k, seed: ctx.config.seed)
        let qAssign = AdditiveMLXCoreHelper.assignToNearest(rows: ctx.qStdRows, centroids: centroids)
        let specs = (0 ..< k).map { RegimeSpec(index: $0, gateFeature: 0, threshold: 0.0, direction: "cluster_\($0)") }
        return try fitRegimeNAMs(ctx: ctx, trainAssign: assign, queryAssign: qAssign, specs: specs)
    }

    static func runConditional(_ ctx: PreparedTabularData, maxDepth: Int) throws(BasaltError) -> MethodFitResult {
        let base = try fitBaseResidual(ctx: ctx)
        let residual = (0 ..< ctx.n).map { i in (ctx.rawY[i] - ctx.yMean) - base.preds[i] }
        let minLeaf = Swift.max(6, ctx.n / 8)
        guard let root = findBestSplit(indices: Array(0 ..< ctx.n), residual: residual, ctx: ctx, minLeaf: minLeaf) else {
            return base.result
        }
        var groups: [([Int], RegimeSpec)] = [
            (root.leftIndices, RegimeSpec(index: 0, gateFeature: root.feature, threshold: root.threshold, direction: "<")),
            (root.rightIndices, RegimeSpec(index: 1, gateFeature: root.feature, threshold: root.threshold, direction: ">=")),
        ]
        if maxDepth >= 2, let sec = findBestSplit(indices: root.rightIndices, residual: residual, ctx: ctx, minLeaf: minLeaf), sec.gain > 0.05 * root.gain {
            groups.removeLast()
            groups.append((sec.leftIndices, RegimeSpec(index: 1, gateFeature: sec.feature, threshold: sec.threshold, direction: "<")))
            groups.append((sec.rightIndices, RegimeSpec(index: 2, gateFeature: sec.feature, threshold: sec.threshold, direction: ">=")))
        }
        var assign = Array(repeating: 0, count: ctx.n)
        for (rIdx, g) in groups.enumerated() { for idx in g.0 { assign[idx] = rIdx } }
        let qAssign = (0 ..< ctx.qCount).map { q in
            if ctx.rawQueryX[q][root.feature] < root.threshold { return 0 }
            return groups.count == 3 && ctx.rawQueryX[q][groups[1].1.gateFeature] < groups[1].1.threshold ? 1 : (groups.count - 1)
        }
        var res = try fitRegimeNAMs(ctx: ctx, trainAssign: assign, queryAssign: qAssign, specs: groups.map(\.1))
        if ctx.d >= 2 {
            let targetFeat = dominantSlopeFeature(res.regimes, excluding: root.feature)
            res.interactions = [NeuralGAMInteractionSummary(
                scope: [root.feature, targetFeat], featureNames: [ctx.featureNames[root.feature], ctx.featureNames[targetFeat]],
                order: 2, strength: Foundation.sqrt(Swift.max(0.0, root.gain)), targetContribution: 0.0
            )]
        }
        return res
    }

    static func runFlagGAM(_ ctx: PreparedTabularData) throws(BasaltError) -> MethodFitResult {
        let base = try fitBaseResidual(ctx: ctx)
        let residual = (0 ..< ctx.n).map { i in (ctx.rawY[i] - ctx.yMean) - base.preds[i] }
        guard let split = findBestSplit(indices: Array(0 ..< ctx.n), residual: residual, ctx: ctx, minLeaf: Swift.max(5, ctx.n / 10)) else {
            return base.result
        }
        let flags: [(feature: Int, threshold: Double, dir: String)] = [(split.feature, split.threshold, "<"), (split.feature, split.threshold, ">=")]
        let trFlags = buildFlagTensor(rows: ctx.rawX, flags: flags), qFlags = buildFlagTensor(rows: ctx.rawQueryX, flags: flags)
        let model = withRandomState(MLXRandom.RandomState(seed: ctx.config.seed)) {
            FlagGAMModule(featureCount: ctx.d, hiddenWidth: ctx.config.hiddenWidth, branchCount: flags.count)
        }
        let pen = Float(ctx.config.sparsityPenalty)
        let losses = try AdditiveMLXCoreHelper.trainLoop(model, arrays: [ctx.xStdArray, ctx.yCentered, trFlags], config: ctx.config) { mod, arrs in
            AdditiveMLXCoreHelper.mse(mod.forwardWithFlags(arrs[0], flags: arrs[2]), arrs[1]) + pen * MLX.mean(MLX.abs(mod.gateWeights))
        }
        eval(model.gateWeights)
        var res = AdditiveMLXCoreHelper.assembleFitResult(
            ctx: ctx, trainPred: model.forwardWithFlags(ctx.xStdArray, flags: trFlags), queryPred: model.forwardWithFlags(ctx.qStdArray, flags: qFlags),
            trainMain: model.baseNet.forwardShapes(ctx.xStdArray), queryMain: model.baseNet.forwardShapes(ctx.qStdArray), losses: losses
        )
        res.regimes = buildFlagRegimes(model: model, flags: flags, ctx: ctx)
        return res
    }
}

extension RegionalGAMEngine {
    private static func buildFlagTensor(rows: [[Double]], flags: [(feature: Int, threshold: Double, dir: String)]) -> MLXArray {
        var flat: [Float] = []
        flat.reserveCapacity(rows.count * flags.count)
        for row in rows {
            for f in flags { flat.append((f.dir == "<" ? row[f.feature] < f.threshold : row[f.feature] >= f.threshold) ? 1.0 : 0.0) }
        }
        return MLXArray(flat).reshaped([rows.count, flags.count])
    }

    private static func buildFlagRegimes(
        model: FlagGAMModule, flags: [(feature: Int, threshold: Double, dir: String)], ctx: PreparedTabularData
    ) -> [NeuralGAMRegimeSummary] {
        let gates = model.gateWeights.asArray(Float.self).map(Double.init)
        return flags.indices.map { r in
            let f = flags[r]
            let idxList = (0 ..< ctx.n).filter { f.dir == "<" ? ctx.rawX[$0][f.feature] < f.threshold : ctx.rawX[$0][f.feature] >= f.threshold }
            let netOut = model.baseNet.forwardShapes(ctx.xStdArray) + model.branchNets[r].forwardShapes(ctx.xStdArray) * Float(gates[r])
            eval(netOut)
            let mat = AdditiveMLXCoreHelper.extractMatrix(netOut, rows: ctx.n, cols: ctx.d)
            var sum = NeuralGAMRegimeSummary(
                regimeIndex: r, gateFeatureIndex: f.feature, gateFeatureName: ctx.featureNames[f.feature],
                threshold: f.threshold, sampleCount: idxList.count, weight: gates[r]
            )
            sum.featureSlopes = estimateSlopes(rows: idxList.map { ctx.xStdRows[$0] }, shapes: idxList.map { mat[$0] }, d: ctx.d, xStd: ctx.xStd)
            sum.flagDirection = f.dir
            return sum
        }
    }

    private static func fitBaseResidual(ctx: PreparedTabularData) throws(BasaltError) -> (preds: [Double], result: MethodFitResult) {
        let model = withRandomState(MLXRandom.RandomState(seed: ctx.config.seed)) { NAMModule(featureCount: ctx.d, hiddenWidth: ctx.config.hiddenWidth) }
        let losses = try AdditiveMLXCoreHelper.trainLoop(model, arrays: [ctx.xStdArray, ctx.yCentered], config: ctx.config) { mod, arrs in
            AdditiveMLXCoreHelper.mse(mod(arrs[0]), arrs[1])
        }
        let res = AdditiveMLXCoreHelper.assembleFitResult(
            ctx: ctx, trainPred: model(ctx.xStdArray), queryPred: model(ctx.qStdArray),
            trainMain: model.forwardShapes(ctx.xStdArray), queryMain: model.forwardShapes(ctx.qStdArray), losses: losses
        )
        return (res.trainPreds.map { $0 - ctx.yMean }, res)
    }

    private static func fitRegimeNAMs(
        ctx: PreparedTabularData, trainAssign: [Int], queryAssign: [Int], specs: [RegimeSpec]
    ) throws(BasaltError) -> MethodFitResult {
        var trPred = Array(repeating: ctx.yMean, count: ctx.n), qPred = Array(repeating: ctx.yMean, count: ctx.qCount)
        var trShapes = Array(repeating: Array(repeating: 0.0, count: ctx.d), count: ctx.n)
        var qShapes = Array(repeating: Array(repeating: 0.0, count: ctx.d), count: ctx.qCount)
        var allLosses: [Double] = [], regimes: [NeuralGAMRegimeSummary] = []
        for spec in specs {
            let subIdx = (0 ..< ctx.n).filter { trainAssign[$0] == spec.index }
            guard !subIdx.isEmpty else { continue }
            let subX = MLXArray(subIdx.flatMap { ctx.xStdRows[$0].map(Float.init) }).reshaped([subIdx.count, ctx.d])
            let subY = MLXArray(subIdx.map { Float(ctx.rawY[$0] - ctx.yMean) })
            let mod = withRandomState(MLXRandom.RandomState(seed: ctx.config.seed ^ UInt64(spec.index + 1))) {
                NAMModule(featureCount: ctx.d, hiddenWidth: ctx.config.hiddenWidth)
            }
            allLosses = try AdditiveMLXCoreHelper.trainLoop(mod, arrays: [subX, subY], config: ctx.config) { m, a in AdditiveMLXCoreHelper.mse(m(a[0]), a[1]) }
            let (pArr, sMat) = evalSlice(mod: mod, xArr: subX, rows: subIdx.count, d: ctx.d)
            for (k, orig) in subIdx.enumerated() { trPred[orig] = pArr[k] + ctx.yMean; trShapes[orig] = sMat[k] }
            let qSubIdx = (0 ..< ctx.qCount).filter { queryAssign[$0] == spec.index }
            if !qSubIdx.isEmpty {
                let qSubX = MLXArray(qSubIdx.flatMap { ctx.qStdRows[$0].map(Float.init) }).reshaped([qSubIdx.count, ctx.d])
                let (qpArr, qsMat) = evalSlice(mod: mod, xArr: qSubX, rows: qSubIdx.count, d: ctx.d)
                for (k, orig) in qSubIdx.enumerated() { qPred[orig] = qpArr[k] + ctx.yMean; qShapes[orig] = qsMat[k] }
            }
            var summary = NeuralGAMRegimeSummary(regimeIndex: spec.index, gateFeatureIndex: spec.gateFeature, gateFeatureName: ctx.featureNames[spec.gateFeature], threshold: spec.threshold, sampleCount: subIdx.count, weight: Double(subIdx.count) / Double(ctx.n))
            summary.featureSlopes = estimateSlopes(rows: subIdx.map { ctx.xStdRows[$0] }, shapes: sMat, d: ctx.d, xStd: ctx.xStd)
            summary.flagDirection = spec.direction
            regimes.append(summary)
        }
        return MethodFitResult(trainPreds: trPred, queryPreds: qPred, mainShapes: trShapes, queryMainShapes: qShapes, intercept: ctx.yMean, lossHistory: allLosses, regimes: regimes)
    }

    private static func evalSlice(mod: NAMModule, xArr: MLXArray, rows: Int, d: Int) -> ([Double], [[Double]]) {
        let p = mod(xArr), s = mod.forwardShapes(xArr)
        eval(p, s)
        return (p.asArray(Float.self).map(Double.init), AdditiveMLXCoreHelper.extractMatrix(s, rows: rows, cols: d))
    }
}

extension RegionalGAMEngine {
    private static func findBestSplit(indices: [Int], residual: [Double], ctx: PreparedTabularData, minLeaf: Int) -> ThresholdSplit? {
        guard indices.count >= minLeaf * 2 else { return nil }
        let parentSSE = branchAdditiveSSE(indices, residual: residual, xRows: ctx.xStdRows)
        var best: ThresholdSplit?
        for f in 0 ..< ctx.d {
            let cuts = candidateMidpoints(indices: indices, feature: f, rawX: ctx.rawX)
            for cut in cuts {
                let left = indices.filter { ctx.rawX[$0][f] < cut }, right = indices.filter { ctx.rawX[$0][f] >= cut }
                guard left.count >= minLeaf, right.count >= minLeaf else { continue }
                let gain = parentSSE - branchAdditiveSSE(left, residual: residual, xRows: ctx.xStdRows) - branchAdditiveSSE(right, residual: residual, xRows: ctx.xStdRows)
                if gain > Swift.max(best?.gain ?? 1e-6, 0.05 * parentSSE) {
                    best = ThresholdSplit(feature: f, threshold: cut, leftIndices: left, rightIndices: right, gain: gain)
                }
            }
        }
        return best
    }

    private static func candidateMidpoints(indices: [Int], feature f: Int, rawX: [[Double]]) -> [Double] {
        var unique: [Double] = []
        for val in indices.map({ rawX[$0][f] }).sorted() {
            if unique.last.map({ val > $0 + 1e-9 }) ?? true { unique.append(val) }
        }
        guard unique.count >= 2 else { return [] }
        let mids = (0 ..< (unique.count - 1)).map { 0.5 * (unique[$0] + unique[$0 + 1]) }
        if mids.count <= 15 { return mids }
        return (0 ..< 15).map { mids[($0 * (mids.count - 1)) / 14] }
    }

    private static func branchAdditiveSSE(_ idx: [Int], residual: [Double], xRows: [[Double]]) -> Double {
        let m = Double(idx.count), d = xRows[0].count, yMean = idx.reduce(0.0) { $0 + residual[$1] } / m
        let xMeans = (0 ..< d).map { j in idx.reduce(0.0) { $0 + xRows[$1][j] } / m }
        var cur = idx.map { residual[$0] - yMean }
        for _ in 0 ..< 2 {
            for j in 0 ..< d {
                var num = 0.0, den = 0.0
                for (pos, i) in idx.enumerated() { let dx = xRows[i][j] - xMeans[j]; num += dx * cur[pos]; den += dx * dx }
                let delta = den > 1e-9 ? num / (den + 1e-6) : 0.0
                for (pos, i) in idx.enumerated() { cur[pos] -= delta * (xRows[i][j] - xMeans[j]) }
            }
        }
        return cur.reduce(0.0) { $0 + $1 * $1 }
    }

    private static func estimateSlopes(rows: [[Double]], shapes: [[Double]], d: Int, xStd: [Double]) -> [Double] {
        guard rows.count >= 2 else { return Array(repeating: 0.0, count: d) }
        let m = Double(rows.count)
        return (0 ..< d).map { j in
            let xm = rows.reduce(0.0) { $0 + $1[j] } / m, sm = shapes.reduce(0.0) { $0 + $1[j] } / m
            var num = 0.0, den = 0.0
            for i in rows.indices { let dx = rows[i][j] - xm; num += dx * (shapes[i][j] - sm); den += dx * dx }
            return den > 1e-9 ? (num / den) / xStd[j] : 0.0
        }
    }

    private static func dominantSlopeFeature(_ regimes: [NeuralGAMRegimeSummary], excluding: Int) -> Int {
        guard regimes.count >= 2, regimes[0].featureSlopes.count > 1 else { return 0 }
        var bestIdx = (excluding == 0 ? 1 : 0), bestDiff = -1.0
        for j in regimes[0].featureSlopes.indices where j != excluding {
            let diff = Swift.abs(regimes[0].featureSlopes[j] - regimes[1].featureSlopes[j])
            if diff > bestDiff { bestDiff = diff; bestIdx = j }
        }
        return bestIdx
    }
}
