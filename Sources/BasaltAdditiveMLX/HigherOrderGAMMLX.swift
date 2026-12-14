import BasaltCore
import Foundation
import MLX
import MLXNN
import MLXOptimizers

public final class DenseTeacherModule: Module {
    @ModuleInfo(key: "fc1") public var fc1: Linear
    @ModuleInfo(key: "fc2") public var fc2: Linear
    @ModuleInfo(key: "fc3") public var fc3: Linear

    public init(featureCount: Int, hiddenWidth: Int) {
        _fc1.wrappedValue = Linear(featureCount, hiddenWidth)
        _fc2.wrappedValue = Linear(hiddenWidth, hiddenWidth)
        _fc3.wrappedValue = Linear(hiddenWidth, 1)
        super.init()
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h = silu(fc2(silu(fc1(x.asType(.float32)))))
        return fc3(h).squeezed(axis: -1)
    }
}

public final class SIANModule: Module {
    @ModuleInfo(key: "main_net") public var mainNet: NAMModule
    @ModuleInfo(key: "sub_fc1") public var subFc1: [Linear]
    @ModuleInfo(key: "sub_fc2") public var subFc2: [Linear]
    public let subsets: [[Int]]

    public init(featureCount: Int, hiddenWidth: Int, subsets: [[Int]]) {
        self.subsets = subsets
        _mainNet.wrappedValue = NAMModule(featureCount: featureCount, hiddenWidth: hiddenWidth)
        _subFc1.wrappedValue = subsets.map { Linear($0.count, hiddenWidth) }
        _subFc2.wrappedValue = subsets.map { _ in Linear(hiddenWidth, 1) }
        super.init()
    }

    public func forwardSubsetOutputs(_ x: MLXArray) -> [MLXArray] {
        let x32 = x.asType(.float32)
        return subsets.indices.map { idx in
            let cols = MLXArray(subsets[idx].map(Int32.init))
            let subX = x32.take(cols, axis: 1)
            return subFc2[idx](silu(subFc1[idx](subX))).squeezed(axis: -1)
        }
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        var total = mainNet(x)
        for subOut in forwardSubsetOutputs(x) { total = total + subOut }
        return total
    }
}

public final class GSLAMINModule: Module {
    @ParameterInfo(key: "w_main") public var wMain: MLXArray
    @ParameterInfo(key: "slope") public var slope: MLXArray
    @ParameterInfo(key: "u_proj") public var uProj: MLXArray
    @ParameterInfo(key: "pair_gates") public var pairGates: MLXArray
    @ParameterInfo(key: "bias") public var bias: MLXArray

    public let featureCount: Int
    public let knotCount: Int
    public let rank: Int
    public let pairs: [(Int, Int)]

    public init(featureCount: Int, knotCount: Int, rank: Int = 4, pairs: [(Int, Int)]) {
        self.featureCount = featureCount
        self.knotCount = knotCount
        self.rank = rank
        self.pairs = pairs
        let k = Swift.max(1, pairs.count)
        let scale = Float(0.1 / Foundation.sqrt(Double(knotCount)))
        _wMain.wrappedValue = MLXRandom.normal([featureCount, knotCount], dtype: .float32) * scale
        _slope.wrappedValue = MLXArray.zeros([featureCount], dtype: .float32)
        _uProj.wrappedValue = MLXRandom.normal([featureCount, knotCount, rank], dtype: .float32) * scale
        _pairGates.wrappedValue = MLXRandom.normal([k, rank], dtype: .float32) * Float(0.05)
        _bias.wrappedValue = MLXArray.zeros([1], dtype: .float32)
        super.init()
    }

    public func splineBasis(_ x: MLXArray, knots: MLXArray) -> MLXArray {
        relu(MLX.expandedDimensions(x.asType(.float32), axis: -1) - knots)
    }

    public func forwardMainShapes(_ x: MLXArray, knots: MLXArray) -> MLXArray {
        let basis = splineBasis(x, knots: knots)
        return MLX.sum(basis * wMain, axis: -1) + x.asType(.float32) * slope
    }

    public func forwardPairShapes(_ x: MLXArray, knots: MLXArray) -> MLXArray {
        let n = x.dim(0)
        if pairs.isEmpty { return MLXArray.zeros([n, 0], dtype: .float32) }
        let basis = splineBasis(x, knots: knots)
        let proj = MLX.sum(MLX.expandedDimensions(basis, axis: -1) * uProj, axis: 2)
        let prod = MLX.stacked(pairs.map { i, j in proj[0..., i, 0...] * proj[0..., j, 0...] }, axis: 1)
        return MLX.sum(prod * pairGates, axis: -1)
    }

    public func callAsFunction(_ x: MLXArray, knots: MLXArray) -> MLXArray {
        let mains = MLX.sum(forwardMainShapes(x, knots: knots), axis: -1)
        let pairSum = pairs.isEmpty ? MLXArray.zeros([x.dim(0)], dtype: .float32) : MLX.sum(forwardPairShapes(x, knots: knots), axis: -1)
        return bias + mains + pairSum
    }
}

public final class AHOFMModule: Module {
    @ModuleInfo(key: "main_net") public var mainNet: NAMModule
    @ParameterInfo(key: "emb_w") public var embW: MLXArray
    @ParameterInfo(key: "emb_scale") public var embScale: MLXArray
    @ParameterInfo(key: "emb_shift") public var embShift: MLXArray
    @ParameterInfo(key: "order_heads") public var orderHeads: MLXArray

    public let featureCount: Int
    public let rank: Int
    public let maxOrder: Int

    public init(featureCount: Int, hiddenWidth: Int, rank: Int = 8, maxOrder: Int = 3) {
        self.featureCount = featureCount
        self.rank = rank
        self.maxOrder = Swift.max(1, Swift.min(maxOrder, featureCount))
        let orderRows = Swift.max(1, self.maxOrder - 1)
        let scale = Float(0.1 / Foundation.sqrt(Double(rank)))
        _mainNet.wrappedValue = NAMModule(featureCount: featureCount, hiddenWidth: hiddenWidth)
        _embW.wrappedValue = MLXRandom.normal([featureCount, rank], dtype: .float32) * scale
        _embScale.wrappedValue = MLXArray.ones([featureCount], dtype: .float32)
        _embShift.wrappedValue = MLXArray.zeros([featureCount], dtype: .float32)
        _orderHeads.wrappedValue = MLXRandom.normal([orderRows, rank], dtype: .float32) * scale
        super.init()
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        var total = mainNet(x)
        if maxOrder < 2 { return total }
        let xScaled = x.asType(.float32) * embScale + embShift
        let z = MLX.expandedDimensions(xScaled, axis: -1) * embW
        let n = x.dim(0)
        var dp = Array(repeating: MLXArray.zeros([n, rank], dtype: .float32), count: maxOrder + 1)
        dp[0] = MLXArray.ones([n, rank], dtype: .float32)
        for j in 0 ..< featureCount {
            let zj = z[0..., j, 0...]
            let top = Swift.min(maxOrder, j + 1)
            for m in stride(from: top, through: 1, by: -1) {
                dp[m] = dp[m] + zj * dp[m - 1]
            }
        }
        for m in 2 ... maxOrder {
            total = total + MLX.sum(dp[m] * orderHeads[m - 2], axis: -1)
        }
        return total
    }
}

public final class OptFeatureModule: Module {
    @ModuleInfo(key: "main_net") public var mainNet: NAMModule
    @ParameterInfo(key: "val_emb") public var valEmb: MLXArray
    @ParameterInfo(key: "field_gates") public var fieldGates: MLXArray

    public let featureCount: Int
    public let binCount: Int
    public let rank: Int
    public let pairs: [(Int, Int)]

    public init(featureCount: Int, binCount: Int, hiddenWidth: Int, rank: Int = 6, pairs: [(Int, Int)]) {
        self.featureCount = featureCount
        self.binCount = binCount
        self.rank = rank
        self.pairs = pairs
        let k = Swift.max(1, pairs.count)
        let scale = Float(0.1 / Foundation.sqrt(Double(rank)))
        _mainNet.wrappedValue = NAMModule(featureCount: featureCount, hiddenWidth: hiddenWidth)
        _valEmb.wrappedValue = MLXRandom.normal([featureCount * binCount, rank], dtype: .float32) * scale
        _fieldGates.wrappedValue = MLXArray.zeros([k], dtype: .float32)
        super.init()
    }

    public func forwardPairInteractions(binOffsets: MLXArray) -> MLXArray {
        let n = binOffsets.dim(0)
        if pairs.isEmpty { return MLXArray.zeros([n, 0], dtype: .float32) }
        let gathered = valEmb.take(binOffsets.reshaped([-1]), axis: 0).reshaped([n, featureCount, rank])
        let leftIdx = MLXArray(pairs.map { Int32($0.0) })
        let rightIdx = MLXArray(pairs.map { Int32($0.1) })
        let dot = MLX.sum(gathered.take(leftIdx, axis: 1) * gathered.take(rightIdx, axis: 1), axis: -1)
        return dot * sigmoid(fieldGates).reshaped([1, pairs.count])
    }

    public func callAsFunction(_ x: MLXArray, binOffsets: MLXArray) -> MLXArray {
        let base = mainNet(x)
        if pairs.isEmpty { return base }
        return base + MLX.sum(forwardPairInteractions(binOffsets: binOffsets), axis: -1)
    }
}

public final class SALSAModule: Module {
    @ParameterInfo(key: "w_main") public var wMain: MLXArray
    @ParameterInfo(key: "w_inter") public var wInter: MLXArray
    @ParameterInfo(key: "order_weights") public var orderWeights: MLXArray
    @ParameterInfo(key: "bias") public var bias: MLXArray

    public let featureCount: Int
    public let basisCount: Int
    public let maxOrder: Int

    public init(featureCount: Int, basisCount: Int, maxOrder: Int) {
        self.featureCount = featureCount
        self.basisCount = basisCount
        self.maxOrder = Swift.max(1, Swift.min(maxOrder, featureCount))
        let scale = Float(0.1 / Foundation.sqrt(Double(basisCount)))
        _wMain.wrappedValue = MLXRandom.normal([featureCount, basisCount], dtype: .float32) * scale
        _wInter.wrappedValue = MLXRandom.normal([featureCount, basisCount], dtype: .float32) * scale
        _orderWeights.wrappedValue = MLXArray.ones([Swift.max(1, self.maxOrder)], dtype: .float32) * Float(0.2)
        _bias.wrappedValue = MLXArray.zeros([1], dtype: .float32)
        super.init()
    }

    public func rffBasis(_ x: MLXArray, omega: MLXArray, phase: MLXArray) -> MLXArray {
        let scale = Float(Foundation.sqrt(2.0 / Double(basisCount)))
        return scale * MLX.cos(MLX.expandedDimensions(x.asType(.float32), axis: -1) * omega + phase)
    }

    public func forwardMainShapes(_ phi: MLXArray) -> MLXArray {
        MLX.sum(phi * wMain, axis: -1)
    }

    public func callAsFunction(_ x: MLXArray, omega: MLXArray, phase: MLXArray) -> MLXArray {
        let phi = rffBasis(x, omega: omega, phase: phase)
        var total = bias + MLX.sum(forwardMainShapes(phi), axis: -1) * orderWeights[0]
        if maxOrder < 2 { return total }
        let u = MLX.sum(phi * wInter, axis: -1)
        let p1 = MLX.sum(u, axis: -1)
        let p2 = MLX.sum(MLX.square(u), axis: -1)
        let e2 = Float(0.5) * (MLX.square(p1) - p2)
        total = total + e2 * orderWeights[1]
        if maxOrder >= 3 {
            let p3 = MLX.sum(u * u * u, axis: -1)
            let e3 = (p1 * p1 * p1 - Float(3.0) * p1 * p2 + Float(2.0) * p3) / Float(6.0)
            total = total + e3 * orderWeights[2]
        }
        return total
    }
}

public final class NITModule: Module {
    @ModuleInfo(key: "main_net") public var mainNet: NAMModule
    @ParameterInfo(key: "membership") public var membership: MLXArray
    @ParameterInfo(key: "block_w1") public var blockW1: MLXArray
    @ParameterInfo(key: "block_b1") public var blockB1: MLXArray
    @ParameterInfo(key: "block_w2") public var blockW2: MLXArray

    public let featureCount: Int
    public let blockCount: Int

    public init(featureCount: Int, hiddenWidth: Int, blockCount: Int) {
        self.featureCount = featureCount
        self.blockCount = blockCount
        let scale = Float(0.1 / Foundation.sqrt(Double(hiddenWidth)))
        _mainNet.wrappedValue = NAMModule(featureCount: featureCount, hiddenWidth: hiddenWidth)
        _membership.wrappedValue = MLXRandom.normal([blockCount, featureCount], dtype: .float32) * Float(0.3)
        _blockW1.wrappedValue = MLXRandom.normal([blockCount, featureCount, hiddenWidth], dtype: .float32) * scale
        _blockB1.wrappedValue = MLXArray.zeros([blockCount, hiddenWidth], dtype: .float32)
        _blockW2.wrappedValue = MLXRandom.normal([blockCount, hiddenWidth], dtype: .float32) * scale
        super.init()
    }

    public func featureMask() -> MLXArray { tanh(membership) }

    public func forwardBlockOutputs(_ x: MLXArray) -> MLXArray {
        let xExp = MLX.expandedDimensions(x.asType(.float32), axis: 1)
        let gated = xExp * featureMask()
        let hidden = silu(MLX.sum(MLX.expandedDimensions(gated, axis: -1) * blockW1, axis: 2) + blockB1)
        return MLX.sum(hidden * blockW2, axis: -1)
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        mainNet(x) + MLX.sum(forwardBlockOutputs(x), axis: -1)
    }
}

package enum HigherOrderGAMRunner: Sendable {
    package static func run(method: NeuralGAMMethod, ctx: PreparedTabularData) throws(BasaltError) -> MethodFitResult {
        switch method {
        case .sian: return try runSIAN(ctx)
        case .gSlamin: return try runGSLAMIN(ctx)
        case .ahofm: return try runAHOFM(ctx)
        case .optFeature: return try runOptFeature(ctx)
        case .salsa: return try runSALSA(ctx)
        case .nit: return try runNIT(ctx)
        default: return try runSIAN(ctx)
        }
    }

    private static func runSIAN(_ ctx: PreparedTabularData) throws(BasaltError) -> MethodFitResult {
        let cfg = ctx.config
        let teacher = withRandomState(MLXRandom.RandomState(seed: cfg.seed)) {
            DenseTeacherModule(featureCount: ctx.d, hiddenWidth: Swift.max(16, cfg.hiddenWidth * 2))
        }
        var tCfg = cfg
        tCfg.epochs = Swift.max(20, cfg.epochs / 2)
        _ = try AdditiveMLXCoreHelper.trainLoop(teacher, arrays: [ctx.xStdArray, ctx.yCentered], config: tCfg) { mod, arrs in
            AdditiveMLXCoreHelper.mse(mod(arrs[0]), arrs[1])
        }
        let subsets = screenSecantSubsets(teacher: teacher, ctx: ctx)
        let sian = withRandomState(MLXRandom.RandomState(seed: cfg.seed ^ 0x51A4)) {
            SIANModule(featureCount: ctx.d, hiddenWidth: cfg.hiddenWidth, subsets: subsets)
        }
        let pen = Float(cfg.sparsityPenalty)
        let losses = try AdditiveMLXCoreHelper.trainLoop(sian, arrays: [ctx.xStdArray, ctx.yCentered], config: cfg) { mod, arrs in
            AdditiveMLXCoreHelper.mse(mod(arrs[0]), arrs[1]) + pen * MLX.mean(MLX.abs(mod.mainNet.w2))
        }
        return evaluateSIAN(sian, subsets: subsets, losses: losses, ctx: ctx)
    }

    private static func screenSecantSubsets(teacher: DenseTeacherModule, ctx: PreparedTabularData) -> [[Int]] {
        let d = ctx.d
        guard d >= 2, ctx.config.maxOrder >= 2 else { return [] }
        let h = Float(0.25)
        let f0 = teacher(ctx.xStdArray)
        var fPlus: [MLXArray] = []
        fPlus.reserveCapacity(d)
        for i in 0 ..< d {
            var e = Array(repeating: Float(0), count: d)
            e[i] = h
            fPlus.append(teacher(ctx.xStdArray + MLXArray(e).reshaped([1, d])))
        }
        eval(f0)
        for arr in fPlus { eval(arr) }
        var pairScores: [(scope: [Int], score: Double)] = []
        for i in 0 ..< d {
            for j in (i + 1) ..< d {
                var e = Array(repeating: Float(0), count: d)
                e[i] = h
                e[j] = h
                let fBoth = teacher(ctx.xStdArray + MLXArray(e).reshaped([1, d]))
                let secant = (fBoth - fPlus[i] - fPlus[j] + f0) / (h * h)
                let scoreArr = MLX.sqrt(MLX.mean(MLX.square(secant)))
                eval(scoreArr)
                pairScores.append(([i, j], Double(scoreArr.item(Float.self))))
            }
        }
        pairScores.sort { $0.score != $1.score ? $0.score > $1.score : $0.scope.lexicographicallyPrecedes($1.scope) }
        return pairScores.prefix(ctx.config.maxInteractions).map(\.scope)
    }

    private static func evaluateSIAN(_ mod: SIANModule, subsets: [[Int]], losses: [Double], ctx: PreparedTabularData) -> MethodFitResult {
        let subOuts = mod.forwardSubsetOutputs(ctx.xStdArray)
        let qSubOuts = mod.forwardSubsetOutputs(ctx.qStdArray)
        for s in subOuts { eval(s) }
        for s in qSubOuts { eval(s) }
        var interactions: [NeuralGAMInteractionSummary] = []
        for idx in subsets.indices {
            let vals = subOuts[idx].asArray(Float.self).map(Double.init)
            let qVals = qSubOuts[idx].asArray(Float.self).map(Double.init)
            let strength = Foundation.sqrt(vals.reduce(0.0) { $0 + $1 * $1 } / Double(ctx.n))
            interactions.append(NeuralGAMInteractionSummary(
                scope: subsets[idx], featureNames: subsets[idx].map { ctx.featureNames[$0] },
                order: subsets[idx].count, strength: strength, targetContribution: qVals[ctx.targetIndex]
            ))
        }
        var res = AdditiveMLXCoreHelper.assembleFitResult(
            ctx: ctx, trainPred: mod(ctx.xStdArray), queryPred: mod(ctx.qStdArray),
            trainMain: mod.mainNet.forwardShapes(ctx.xStdArray), queryMain: mod.mainNet.forwardShapes(ctx.qStdArray),
            losses: losses
        )
        res.interactions = interactions
        return res
    }
}

extension HigherOrderGAMRunner {
    private static func buildKnots(_ ctx: PreparedTabularData, knotCount: Int) -> MLXArray {
        var flat: [Float] = []
        flat.reserveCapacity(ctx.d * knotCount)
        for j in 0 ..< ctx.d {
            let col = ctx.xStdRows.map { $0[j] }.sorted()
            for k in 0 ..< knotCount {
                flat.append(Float(col[((k + 1) * (col.count - 1)) / (knotCount + 1)]))
            }
        }
        return MLXArray(flat).reshaped([1, ctx.d, knotCount])
    }

    private static func runGSLAMIN(_ ctx: PreparedTabularData) throws(BasaltError) -> MethodFitResult {
        let cfg = ctx.config
        let kKnots = Swift.max(3, Swift.min(cfg.binCount, 12))
        let knots = buildKnots(ctx, knotCount: kKnots)
        let pairs = AdditiveMLXCoreHelper.candidatePairs(featureCount: ctx.d, limit: cfg.maxInteractions)
        var gCfg = cfg
        gCfg.learningRate = Swift.min(cfg.learningRate, 0.03)
        let model = withRandomState(MLXRandom.RandomState(seed: cfg.seed)) {
            let m = GSLAMINModule(featureCount: ctx.d, knotCount: kKnots, pairs: pairs)
            eval(m)
            return m
        }
        let pen = Float(cfg.sparsityPenalty)
        let losses = try AdditiveMLXCoreHelper.trainLoop(model, arrays: [ctx.xStdArray, ctx.yCentered, knots], config: gCfg) { mod, arrs in
            let pred = mod(arrs[0], knots: arrs[2])
            let groupMain = MLX.sum(MLX.sqrt(MLX.sum(MLX.square(mod.wMain), axis: -1) + Float(1e-8)))
            let groupPair = MLX.sum(MLX.sqrt(MLX.sum(MLX.square(mod.pairGates), axis: -1) + Float(1e-8)))
            return AdditiveMLXCoreHelper.mse(pred, arrs[1]) + pen * (groupMain + groupPair)
        }
        let trainPairs = model.forwardPairShapes(ctx.xStdArray, knots: knots)
        let queryPairs = model.forwardPairShapes(ctx.qStdArray, knots: knots)
        eval(trainPairs, queryPairs)
        var res = AdditiveMLXCoreHelper.assembleFitResult(
            ctx: ctx, trainPred: model(ctx.xStdArray, knots: knots), queryPred: model(ctx.qStdArray, knots: knots),
            trainMain: model.forwardMainShapes(ctx.xStdArray, knots: knots),
            queryMain: model.forwardMainShapes(ctx.qStdArray, knots: knots), losses: losses
        )
        res.interactions = AdditiveMLXCoreHelper.extractPairSummaries(pairs: pairs, trainPairs: trainPairs, queryPairs: queryPairs, ctx: ctx)
        return res
    }

    private static func runAHOFM(_ ctx: PreparedTabularData) throws(BasaltError) -> MethodFitResult {
        let cfg = ctx.config
        let model = withRandomState(MLXRandom.RandomState(seed: cfg.seed)) {
            AHOFMModule(featureCount: ctx.d, hiddenWidth: cfg.hiddenWidth, maxOrder: cfg.maxOrder)
        }
        let pen = Float(cfg.sparsityPenalty)
        let losses = try AdditiveMLXCoreHelper.trainLoop(model, arrays: [ctx.xStdArray, ctx.yCentered], config: cfg) { mod, arrs in
            AdditiveMLXCoreHelper.mse(mod(arrs[0]), arrs[1]) + pen * MLX.mean(MLX.abs(mod.embW))
        }
        eval(model.embW, model.embScale, model.orderHeads)
        let pairs = AdditiveMLXCoreHelper.candidatePairs(featureCount: ctx.d, limit: cfg.maxInteractions)
        var res = AdditiveMLXCoreHelper.assembleFitResult(
            ctx: ctx, trainPred: model(ctx.xStdArray), queryPred: model(ctx.qStdArray),
            trainMain: model.mainNet.forwardShapes(ctx.xStdArray), queryMain: model.mainNet.forwardShapes(ctx.qStdArray),
            losses: losses
        )
        res.interactions = ahoInteractions(model: model, pairs: pairs, ctx: ctx)
        return res
    }

    private static func ahoInteractions(model: AHOFMModule, pairs: [(Int, Int)], ctx: PreparedTabularData) -> [NeuralGAMInteractionSummary] {
        guard model.maxOrder >= 2, !pairs.isEmpty else { return [] }
        let emb = model.embW.asArray(Float.self).map(Double.init)
        let sc = model.embScale.asArray(Float.self).map(Double.init)
        let head = model.orderHeads[0].asArray(Float.self).map(Double.init)
        let r = model.rank
        var out: [NeuralGAMInteractionSummary] = []
        for (i, j) in pairs {
            var w = 0.0
            for k in 0 ..< r { w += head[k] * emb[i * r + k] * emb[j * r + k] }
            let contrib = w * sc[i] * sc[j] * ctx.qStdRows[ctx.targetIndex][i] * ctx.qStdRows[ctx.targetIndex][j]
            out.append(NeuralGAMInteractionSummary(
                scope: [i, j], featureNames: [ctx.featureNames[i], ctx.featureNames[j]],
                order: 2, strength: Swift.abs(w * sc[i] * sc[j]), targetContribution: contrib
            ))
        }
        return out.sorted { $0.strength > $1.strength }
    }
}

extension HigherOrderGAMRunner {
    private static func computeBinOffsets(rows: [[Double]], edges: [[Double]], binCount: Int) -> MLXArray {
        let d = edges.count
        var flat: [Int32] = []
        flat.reserveCapacity(rows.count * d)
        for row in rows {
            for j in 0 ..< d {
                let b = edges[j].firstIndex(where: { row[j] <= $0 }) ?? (binCount - 1)
                flat.append(Int32(j * binCount + b))
            }
        }
        return MLXArray(flat).reshaped([rows.count, d])
    }

    private static func runOptFeature(_ ctx: PreparedTabularData) throws(BasaltError) -> MethodFitResult {
        let cfg = ctx.config
        let bCount = Swift.max(3, Swift.min(cfg.binCount, Swift.max(4, ctx.n / 8)))
        let edges: [[Double]] = (0 ..< ctx.d).map { j in
            let s = ctx.xStdRows.map { $0[j] }.sorted()
            return (1 ..< bCount).map { s[($0 * (s.count - 1)) / bCount] }
        }
        let trainOff = computeBinOffsets(rows: ctx.xStdRows, edges: edges, binCount: bCount)
        let queryOff = computeBinOffsets(rows: ctx.qStdRows, edges: edges, binCount: bCount)
        let pairs = AdditiveMLXCoreHelper.candidatePairs(featureCount: ctx.d, limit: cfg.maxInteractions)
        let model = withRandomState(MLXRandom.RandomState(seed: cfg.seed)) {
            OptFeatureModule(featureCount: ctx.d, binCount: bCount, hiddenWidth: cfg.hiddenWidth, pairs: pairs)
        }
        let pen = Float(cfg.sparsityPenalty)
        let losses = try AdditiveMLXCoreHelper.trainLoop(model, arrays: [ctx.xStdArray, ctx.yCentered, trainOff], config: cfg) { mod, arrs in
            AdditiveMLXCoreHelper.mse(mod(arrs[0], binOffsets: arrs[2]), arrs[1]) + pen * MLX.mean(sigmoid(mod.fieldGates))
        }
        let trainPairs = model.forwardPairInteractions(binOffsets: trainOff)
        let queryPairs = model.forwardPairInteractions(binOffsets: queryOff)
        eval(trainPairs, queryPairs)
        var res = AdditiveMLXCoreHelper.assembleFitResult(
            ctx: ctx, trainPred: model(ctx.xStdArray, binOffsets: trainOff), queryPred: model(ctx.qStdArray, binOffsets: queryOff),
            trainMain: model.mainNet.forwardShapes(ctx.xStdArray), queryMain: model.mainNet.forwardShapes(ctx.qStdArray),
            losses: losses
        )
        res.interactions = AdditiveMLXCoreHelper.extractPairSummaries(pairs: pairs, trainPairs: trainPairs, queryPairs: queryPairs, ctx: ctx)
        return res
    }

    private static func runSALSA(_ ctx: PreparedTabularData) throws(BasaltError) -> MethodFitResult {
        let cfg = ctx.config
        let bCount = Swift.max(4, cfg.basisCount)
        let (omega, phase) = withRandomState(MLXRandom.RandomState(seed: cfg.seed ^ 0x5A15)) {
            (
                MLXRandom.normal([ctx.d, bCount], dtype: .float32) * Float(0.75),
                MLXRandom.uniform(low: Float(0), high: Float(2.0 * Double.pi), [ctx.d, bCount], dtype: .float32)
            )
        }
        let model = withRandomState(MLXRandom.RandomState(seed: cfg.seed)) {
            SALSAModule(featureCount: ctx.d, basisCount: bCount, maxOrder: cfg.maxOrder)
        }
        let losses = try AdditiveMLXCoreHelper.trainLoop(model, arrays: [ctx.xStdArray, ctx.yCentered, omega, phase], config: cfg) { mod, arrs in
            AdditiveMLXCoreHelper.mse(mod(arrs[0], omega: arrs[2], phase: arrs[3]), arrs[1])
        }
        let trMain = model.forwardMainShapes(model.rffBasis(ctx.xStdArray, omega: omega, phase: phase)) * model.orderWeights[0]
        let qMain = model.forwardMainShapes(model.rffBasis(ctx.qStdArray, omega: omega, phase: phase)) * model.orderWeights[0]
        return AdditiveMLXCoreHelper.assembleFitResult(
            ctx: ctx, trainPred: model(ctx.xStdArray, omega: omega, phase: phase),
            queryPred: model(ctx.qStdArray, omega: omega, phase: phase), trainMain: trMain, queryMain: qMain, losses: losses
        )
    }

    private static func runNIT(_ ctx: PreparedTabularData) throws(BasaltError) -> MethodFitResult {
        let cfg = ctx.config
        let blocks = Swift.max(2, cfg.maxInteractions)
        let model = withRandomState(MLXRandom.RandomState(seed: cfg.seed)) {
            NITModule(featureCount: ctx.d, hiddenWidth: cfg.hiddenWidth, blockCount: blocks)
        }
        let pen = Float(cfg.sparsityPenalty)
        let maxOrd = Float(cfg.maxOrder)
        let losses = try AdditiveMLXCoreHelper.trainLoop(model, arrays: [ctx.xStdArray, ctx.yCentered], config: cfg) { mod, arrs in
            let mask = mod.featureMask()
            let orderExcess = MLX.mean(relu(MLX.sum(MLX.abs(mask), axis: -1) - maxOrd))
            return AdditiveMLXCoreHelper.mse(mod(arrs[0]), arrs[1]) + pen * (MLX.mean(MLX.abs(mask)) + orderExcess)
        }
        let masks = model.featureMask()
        let bOut = model.forwardBlockOutputs(ctx.xStdArray)
        let qbOut = model.forwardBlockOutputs(ctx.qStdArray)
        eval(masks, bOut, qbOut)
        var res = AdditiveMLXCoreHelper.assembleFitResult(
            ctx: ctx, trainPred: model(ctx.xStdArray), queryPred: model(ctx.qStdArray),
            trainMain: model.mainNet.forwardShapes(ctx.xStdArray), queryMain: model.mainNet.forwardShapes(ctx.qStdArray),
            losses: losses
        )
        res.interactions = extractNITInteractions(masks: masks, bOut: bOut, qbOut: qbOut, ctx: ctx)
        return res
    }

    private static func extractNITInteractions(masks: MLXArray, bOut: MLXArray, qbOut: MLXArray, ctx: PreparedTabularData) -> [NeuralGAMInteractionSummary] {
        let blocks = masks.dim(0)
        let mMat = AdditiveMLXCoreHelper.extractMatrix(masks, rows: blocks, cols: ctx.d)
        let tr = AdditiveMLXCoreHelper.extractMatrix(bOut, rows: ctx.n, cols: blocks)
        let qr = AdditiveMLXCoreHelper.extractMatrix(qbOut, rows: ctx.qCount, cols: blocks)
        var out: [NeuralGAMInteractionSummary] = []
        for b in 0 ..< blocks {
            let scope = (0 ..< ctx.d).filter { Swift.abs(mMat[b][$0]) > 0.05 }
            guard scope.count >= 2 else { continue }
            let strength = Foundation.sqrt((0 ..< ctx.n).reduce(0.0) { $0 + tr[$1][b] * tr[$1][b] } / Double(ctx.n))
            out.append(NeuralGAMInteractionSummary(
                scope: scope, featureNames: scope.map { ctx.featureNames[$0] },
                order: scope.count, strength: strength, targetContribution: qr[ctx.targetIndex][b]
            ))
        }
        return out.sorted { $0.strength > $1.strength }
    }
}
