import BasaltCore
import Foundation
import MLX
import MLXNN
import MLXOptimizers

package struct PreparedTabularData {
    let n: Int
    let qCount: Int
    let d: Int
    let xMean: [Double]
    let xStd: [Double]
    let yMean: Double
    let yVar: Double
    let rawX: [[Double]]
    let rawQueryX: [[Double]]
    let rawY: [Double]
    let xStdRows: [[Double]]
    let qStdRows: [[Double]]
    let xStdArray: MLXArray
    let qStdArray: MLXArray
    let yCentered: MLXArray
    let featureNames: [String]
    let targetIndex: Int
    let config: NeuralGAMTrainConfig
}

package struct MethodFitResult {
    let trainPreds: [Double]
    let queryPreds: [Double]
    let mainShapes: [[Double]]
    let queryMainShapes: [[Double]]
    let intercept: Double
    let lossHistory: [Double]
    var interactions: [NeuralGAMInteractionSummary] = []
    var regimes: [NeuralGAMRegimeSummary] = []
    var purification: NeuralGAMPurificationMetrics?
    var basisSharingRatio: Double?
    var activeStumpCount: Int?
    var customBinShapes: [(centers: [Double], values: [Double])]?
}

package enum AdditiveMLXCoreHelper: Sendable {
    package static func prepare(_ request: NeuralGAMRequest) -> PreparedTabularData {
        let rawX = request.dataset.features
        let rawY = request.dataset.targets
        let rawQ = request.dataset.queryFeatures ?? rawX
        let n = rawX.count
        let d = rawX[0].count
        let nf = Double(n)
        var xMean = Array(repeating: 0.0, count: d)
        var yMean = 0.0
        for i in 0 ..< n {
            yMean += rawY[i]
            for j in 0 ..< d { xMean[j] += rawX[i][j] }
        }
        yMean /= nf
        for j in 0 ..< d { xMean[j] /= nf }
        var xSq = Array(repeating: 0.0, count: d)
        var ySq = 0.0
        for i in 0 ..< n {
            let dy = rawY[i] - yMean
            ySq += dy * dy
            for j in 0 ..< d {
                let dx = rawX[i][j] - xMean[j]
                xSq[j] += dx * dx
            }
        }
        let xStd = xSq.map { Swift.max(Foundation.sqrt($0 / nf), 1e-6) }
        let xStdRows = standardizeRows(rawX, mean: xMean, std: xStd)
        let qStdRows = standardizeRows(rawQ, mean: xMean, std: xStd)
        let xFlat = xStdRows.flatMap { $0.map(Float.init) }
        let qFlat = qStdRows.flatMap { $0.map(Float.init) }
        let yFlat = rawY.map { Float($0 - yMean) }
        return PreparedTabularData(
            n: n, qCount: rawQ.count, d: d,
            xMean: xMean, xStd: xStd, yMean: yMean, yVar: ySq / nf,
            rawX: rawX, rawQueryX: rawQ, rawY: rawY,
            xStdRows: xStdRows, qStdRows: qStdRows,
            xStdArray: MLXArray(xFlat).reshaped([n, d]),
            qStdArray: MLXArray(qFlat).reshaped([rawQ.count, d]),
            yCentered: MLXArray(yFlat),
            featureNames: request.dataset.resolvedFeatureNames(),
            targetIndex: request.targetIndex,
            config: request.config
        )
    }

    private static func standardizeRows(_ rows: [[Double]], mean: [Double], std: [Double]) -> [[Double]] {
        let d = mean.count
        return rows.map { row in
            (0 ..< d).map { (row[$0] - mean[$0]) / std[$0] }
        }
    }

    package static func trainLoop<M: Module>(
        _ model: M,
        arrays: [MLXArray],
        config: NeuralGAMTrainConfig,
        lossFn: @escaping (M, [MLXArray]) -> MLXArray
    ) throws(BasaltError) -> [Double] {
        eval(model)
        let optimizer = AdamW(learningRate: Float(config.learningRate), weightDecay: Float(config.l2Penalty))
        let stepFn = valueAndGrad(model: model) { mod, arrs in
            [lossFn(mod, arrs)]
        }
        var losses: [Double] = []
        losses.reserveCapacity(config.epochs)
        for step in 0 ..< config.epochs {
            if Task.isCancelled { throw .cancelled }
            let (vals, grads) = stepFn(model, arrays)
            let (clipped, _) = clipGradNorm(gradients: grads, maxNorm: Float(5.0))
            optimizer.update(model: model, gradients: clipped)
            eval(model, optimizer, vals)
            let scalar = Double(vals[0].item(Float.self))
            guard scalar.isFinite else {
                throw .inferenceError("MLX additive training produced non-finite loss at step \(step)")
            }
            losses.append(scalar)
        }
        return losses
    }

    package static func entmax15(_ logits: MLXArray, axis: Int = -1) -> MLXArray {
        let z = logits.asType(.float32) * Float(0.5)
        let ax = axis < 0 ? z.ndim + axis : axis
        let dim = z.dim(ax)
        if dim <= 1 { return MLXArray.ones(z.shape, dtype: .float32) }
        let zMax = z.max(axis: ax, keepDims: true)
        var lo = zMax - Float(1.0)
        var hi = zMax - Float(1.0 / Foundation.sqrt(Double(dim)))
        for _ in 0 ..< 16 {
            let mid = (lo + hi) * Float(0.5)
            let active = MLX.maximum(z - mid, MLXArray(Float(0)))
            let pSum = MLX.sum(MLX.square(active), axis: ax, keepDims: true)
            lo = MLX.which(pSum .>= MLXArray(Float(1.0)), mid, lo)
            hi = MLX.which(pSum .< MLXArray(Float(1.0)), mid, hi)
        }
        let tau = MLX.stopGradient((lo + hi) * Float(0.5))
        let raw = MLX.square(MLX.maximum(z - tau, MLXArray(Float(0))))
        return raw / MLX.maximum(MLX.sum(raw, axis: ax, keepDims: true), MLXArray(Float(1e-8)))
    }

    package static func entmoid15(_ x: MLXArray) -> MLXArray {
        let f = x.asType(.float32)
        let a = MLX.clip(f * Float(0.25), min: Float(-0.5), max: Float(0.5))
        let hard = Float(0.5) + Float(2.0) * a * MLX.sqrt(MLX.maximum(Float(0.5) - MLX.square(a), MLXArray(Float(1e-6))))
        return Float(0.9) * hard + Float(0.1) * MLX.sigmoid(f)
    }

    package static func extractMatrix(_ array: MLXArray, rows: Int, cols: Int) -> [[Double]] {
        let flat = array.asArray(Float.self).map(Double.init)
        return (0 ..< rows).map { r in
            Array(flat[(r * cols) ..< ((r + 1) * cols)])
        }
    }

    package static func candidatePairs(featureCount d: Int, limit: Int) -> [(Int, Int)] {
        var pairs: [(Int, Int)] = []
        for i in 0 ..< d {
            for j in (i + 1) ..< d {
                pairs.append((i, j))
                if pairs.count >= limit { return pairs }
            }
        }
        return pairs
    }

    package static func rankPairsByResidual(xRows: [[Double]], residual: [Double], activeFeatures: [Int], limit: Int) -> [(Int, Int)] {
        let n = xRows.count
        var scored: [(pair: (Int, Int), score: Double)] = []
        for a in 0 ..< activeFeatures.count {
            for b in (a + 1) ..< activeFeatures.count {
                let i = activeFeatures[a]
                let j = activeFeatures[b]
                var crossMean = 0.0
                for r in 0 ..< n { crossMean += xRows[r][i] * xRows[r][j] }
                crossMean /= Double(n)
                var num = 0.0
                var den = 0.0
                for r in 0 ..< n {
                    let prod = xRows[r][i] * xRows[r][j] - crossMean
                    num += prod * residual[r]
                    den += prod * prod
                }
                let corr = den > 1e-12 ? (num * num) / den : 0.0
                scored.append(((i, j), corr))
            }
        }
        scored.sort { $0.score != $1.score ? $0.score > $1.score : ($0.pair.0, $0.pair.1) < ($1.pair.0, $1.pair.1) }
        return scored.prefix(limit).map(\.pair)
    }
}

public final class NAMModule: Module {
    @ParameterInfo(key: "w0") public var w0: MLXArray
    @ParameterInfo(key: "w1") public var w1: MLXArray
    @ParameterInfo(key: "b1") public var b1: MLXArray
    @ParameterInfo(key: "w2") public var w2: MLXArray
    @ParameterInfo(key: "b2") public var b2: MLXArray
    @ParameterInfo(key: "bias") public var bias: MLXArray

    public let featureCount: Int
    public let hiddenWidth: Int
    public let useExU: Bool

    public init(featureCount: Int, hiddenWidth: Int = 16, useExU: Bool = false) {
        self.featureCount = featureCount
        self.hiddenWidth = hiddenWidth
        self.useExU = useExU
        let scale = Float(0.1 / Foundation.sqrt(Double(hiddenWidth)))
        _w0.wrappedValue = MLXArray.zeros([featureCount], dtype: .float32)
        _w1.wrappedValue = MLXRandom.normal([featureCount, hiddenWidth], dtype: .float32) * scale
        _b1.wrappedValue = MLXRandom.normal([featureCount, hiddenWidth], dtype: .float32) * Float(0.5)
        _w2.wrappedValue = MLXRandom.normal([featureCount, hiddenWidth], dtype: .float32) * scale
        _b2.wrappedValue = MLXArray.zeros([featureCount], dtype: .float32)
        _bias.wrappedValue = MLXArray.zeros([1], dtype: .float32)
        super.init()
    }

    public func forwardShapes(_ x: MLXArray) -> MLXArray {
        let x32 = x.asType(.float32)
        let xExp = MLX.expandedDimensions(x32, axis: -1)
        let hidden: MLXArray
        if useExU {
            let exuScale = MLX.exp(MLX.clip(w1, min: Float(-4.0), max: Float(4.0)))
            hidden = MLX.clip((xExp - b1) * exuScale, min: Float(0.0), max: Float(1.0))
        } else {
            hidden = silu(xExp * w1 + b1)
        }
        return x32 * w0 + MLX.sum(hidden * w2, axis: -1) + b2
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        bias + MLX.sum(forwardShapes(x), axis: -1)
    }
}

public final class GAMINetModule: Module {
    @ModuleInfo(key: "main_net") public var mainNet: NAMModule
    @ParameterInfo(key: "pw0") public var pw0: MLXArray
    @ParameterInfo(key: "pw1") public var pw1: MLXArray
    @ParameterInfo(key: "pb1") public var pb1: MLXArray
    @ParameterInfo(key: "pw2") public var pw2: MLXArray
    @ParameterInfo(key: "pb2") public var pb2: MLXArray

    public let featureCount: Int
    public let pairs: [(Int, Int)]
    public let activeMainMask: [Float]
    public let activePairMask: [Float]

    public init(
        featureCount: Int,
        hiddenWidth: Int,
        pairs: [(Int, Int)],
        activeMainMask: [Float],
        activePairMask: [Float]
    ) {
        self.featureCount = featureCount
        self.pairs = pairs
        self.activeMainMask = activeMainMask
        self.activePairMask = activePairMask
        let k = Swift.max(1, pairs.count)
        let scale = Float(0.1 / Foundation.sqrt(Double(hiddenWidth)))
        _mainNet.wrappedValue = NAMModule(featureCount: featureCount, hiddenWidth: hiddenWidth)
        _pw0.wrappedValue = MLXArray.zeros([k, 2], dtype: .float32)
        _pw1.wrappedValue = MLXRandom.normal([k, 2, hiddenWidth], dtype: .float32) * scale
        _pb1.wrappedValue = MLXArray.zeros([k, hiddenWidth], dtype: .float32)
        _pw2.wrappedValue = MLXRandom.normal([k, hiddenWidth], dtype: .float32) * scale
        _pb2.wrappedValue = MLXArray.zeros([k], dtype: .float32)
        super.init()
    }

    public func forwardMainShapes(_ x: MLXArray) -> MLXArray {
        let mask = MLXArray(activeMainMask).reshaped([1, featureCount])
        return mainNet.forwardShapes(x) * mask
    }

    public func forwardPairShapes(_ x: MLXArray) -> MLXArray {
        let n = x.dim(0)
        if pairs.isEmpty { return MLXArray.zeros([n, 0], dtype: .float32) }
        let x32 = x.asType(.float32)
        let leftIdx = MLXArray(pairs.map { Int32($0.0) })
        let rightIdx = MLXArray(pairs.map { Int32($0.1) })
        let xLeft = x32.take(leftIdx, axis: 1)
        let xRight = x32.take(rightIdx, axis: 1)
        let pairIn = MLX.stacked([xLeft, xRight], axis: -1)
        let hidden = silu(MLX.sum(MLX.expandedDimensions(pairIn, axis: -1) * pw1, axis: 2) + pb1)
        let linear = MLX.sum(pairIn * pw0, axis: -1)
        let mask = MLXArray(activePairMask).reshaped([1, pairs.count])
        return (linear + MLX.sum(hidden * pw2, axis: -1) + pb2) * mask
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let mains = MLX.sum(forwardMainShapes(x), axis: -1)
        let pairSum = pairs.isEmpty ? MLXArray.zeros([x.dim(0)], dtype: .float32) : MLX.sum(forwardPairShapes(x), axis: -1)
        return mainNet.bias + mains + pairSum
    }
}

public final class NODEGA2MModule: Module {
    @ParameterInfo(key: "feature_logits") public var featureLogits: MLXArray
    @ParameterInfo(key: "thresholds") public var thresholds: MLXArray
    @ParameterInfo(key: "log_scales") public var logScales: MLXArray
    @ParameterInfo(key: "leaf_responses") public var leafResponses: MLXArray
    @ParameterInfo(key: "bias") public var bias: MLXArray

    public let treeCount: Int
    public let treeDepth: Int
    public let featureCount: Int

    public init(treeCount: Int, treeDepth: Int = 2, featureCount: Int) {
        let clampedDepth = Swift.max(1, Swift.min(2, treeDepth))
        self.treeCount = treeCount
        self.treeDepth = clampedDepth
        self.featureCount = featureCount
        let leafCount = clampedDepth == 1 ? 2 : 4
        let (logitsArr, threshArr) = Self.initialPriors(treeCount: treeCount, depth: clampedDepth, featureCount: featureCount)
        _featureLogits.wrappedValue = logitsArr + MLXRandom.normal([treeCount, clampedDepth, featureCount], dtype: .float32) * Float(0.15)
        _thresholds.wrappedValue = threshArr + MLXRandom.normal([treeCount, clampedDepth], dtype: .float32) * Float(0.15)
        _logScales.wrappedValue = MLXArray.zeros([treeCount, clampedDepth], dtype: .float32)
        _leafResponses.wrappedValue = MLXRandom.normal([treeCount, leafCount], dtype: .float32) * Float(0.1)
        _bias.wrappedValue = MLXArray.zeros([1], dtype: .float32)
        super.init()
    }

    private static func initialPriors(treeCount: Int, depth: Int, featureCount: Int) -> (MLXArray, MLXArray) {
        let pairList = AdditiveMLXCoreHelper.candidatePairs(featureCount: featureCount, limit: Swift.max(treeCount, featureCount * featureCount))
        var logits = Array(repeating: Float(0), count: treeCount * depth * featureCount)
        var thresh = Array(repeating: Float(0), count: treeCount * depth)
        for t in 0 ..< treeCount {
            let mainFeat = t % featureCount
            let f0 = (t < treeCount / 3 || pairList.isEmpty) ? mainFeat : pairList[t % pairList.count].0
            let f1 = (t < treeCount / 3 || pairList.isEmpty) ? mainFeat : pairList[t % pairList.count].1
            logits[(t * depth) * featureCount + f0] = 1.2
            if depth > 1 { logits[(t * depth + 1) * featureCount + f1] = 1.2 }
            for dIdx in 0 ..< depth {
                thresh[t * depth + dIdx] = -1.2 + 2.4 * Float((t * 11 + dIdx * 7) % 13) / Float(12)
            }
        }
        return (MLXArray(logits).reshaped([treeCount, depth, featureCount]), MLXArray(thresh).reshaped([treeCount, depth]))
    }

    public func featureSelectionWeights() -> MLXArray {
        AdditiveMLXCoreHelper.entmax15(featureLogits, axis: -1)
    }

    public func featureSparsityLoss() -> MLXArray {
        let p = featureSelectionWeights()
        return MLX.mean(MLX.sum(p * (Float(1.0) - p), axis: -1))
    }

    public func forwardTreeOutputs(_ x: MLXArray) -> MLXArray {
        let x32 = x.asType(.float32)
        let probs = featureSelectionWeights().reshaped([treeCount * treeDepth, featureCount])
        let selected = MLX.matmul(x32, probs.T).reshaped([x32.dim(0), treeCount, treeDepth])
        let scales = MLX.exp(MLX.clip(logScales, min: Float(-1.0), max: Float(1.0)))
        let boundedThresh = Float(2.5) * MLX.tanh(thresholds * Float(0.5))
        let c = AdditiveMLXCoreHelper.entmoid15((selected - boundedThresh) * scales)
        let c0 = c[0..., 0..., 0]
        let leaves: MLXArray
        if treeDepth == 1 {
            leaves = MLX.stacked([Float(1.0) - c0, c0], axis: -1)
        } else {
            let c1 = c[0..., 0..., 1]
            leaves = MLX.stacked([
                (Float(1.0) - c0) * (Float(1.0) - c1),
                (Float(1.0) - c0) * c1,
                c0 * (Float(1.0) - c1),
                c0 * c1,
            ], axis: -1)
        }
        return MLX.sum(leaves * leafResponses, axis: -1)
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        bias + MLX.sum(forwardTreeOutputs(x), axis: -1)
    }
}

public final class NBMModule: Module {
    @ModuleInfo(key: "basis_fc1") public var basisFc1: Linear
    @ModuleInfo(key: "basis_fc2") public var basisFc2: Linear
    @ParameterInfo(key: "coeff") public var coeff: MLXArray
    @ParameterInfo(key: "linear_skip") public var linearSkip: MLXArray
    @ModuleInfo(key: "pair_fc1") public var pairFc1: Linear
    @ModuleInfo(key: "pair_fc2") public var pairFc2: Linear
    @ParameterInfo(key: "pair_coeff") public var pairCoeff: MLXArray
    @ParameterInfo(key: "bias") public var bias: MLXArray

    public let featureCount: Int
    public let basisCount: Int
    public let hiddenWidth: Int
    public let pairs: [(Int, Int)]

    public init(featureCount: Int, basisCount: Int = 12, hiddenWidth: Int = 16, pairs: [(Int, Int)] = []) {
        self.featureCount = featureCount
        self.basisCount = basisCount
        self.hiddenWidth = hiddenWidth
        self.pairs = pairs
        let k = Swift.max(1, pairs.count)
        let scale = Float(0.1 / Foundation.sqrt(Double(basisCount)))
        _basisFc1.wrappedValue = Linear(1, hiddenWidth)
        _basisFc2.wrappedValue = Linear(hiddenWidth, basisCount)
        _coeff.wrappedValue = MLXRandom.normal([featureCount, basisCount], dtype: .float32) * scale
        _linearSkip.wrappedValue = MLXArray.zeros([featureCount], dtype: .float32)
        _pairFc1.wrappedValue = Linear(2, hiddenWidth)
        _pairFc2.wrappedValue = Linear(hiddenWidth, basisCount)
        _pairCoeff.wrappedValue = MLXRandom.normal([k, basisCount], dtype: .float32) * scale
        _bias.wrappedValue = MLXArray.zeros([1], dtype: .float32)
        super.init()
    }

    public func basisActivations(_ scalarColumn: MLXArray) -> MLXArray {
        basisFc2(silu(basisFc1(scalarColumn.asType(.float32))))
    }

    public func forwardMainShapes(_ x: MLXArray) -> MLXArray {
        let x32 = x.asType(.float32)
        let n = x32.dim(0)
        let flatBasis = basisActivations(x32.reshaped([n * featureCount, 1])).reshaped([n, featureCount, basisCount])
        return MLX.sum(flatBasis * coeff, axis: -1) + x32 * linearSkip
    }

    public func forwardPairShapes(_ x: MLXArray) -> MLXArray {
        let n = x.dim(0)
        if pairs.isEmpty { return MLXArray.zeros([n, 0], dtype: .float32) }
        let x32 = x.asType(.float32)
        let leftIdx = MLXArray(pairs.map { Int32($0.0) })
        let rightIdx = MLXArray(pairs.map { Int32($0.1) })
        let pairIn = MLX.stacked([x32.take(leftIdx, axis: 1), x32.take(rightIdx, axis: 1)], axis: -1)
        let basis = pairFc2(silu(pairFc1(pairIn.reshaped([n * pairs.count, 2])))).reshaped([n, pairs.count, basisCount])
        return MLX.sum(basis * pairCoeff, axis: -1)
    }

    public func parameterSharingRatio() -> Double {
        let sharedBasisParams = (hiddenWidth * 2) + (hiddenWidth * basisCount + basisCount)
        let unsharedParams = featureCount * sharedBasisParams
        let actualParams = sharedBasisParams + featureCount * (basisCount + 1)
        return Double(Swift.max(0, unsharedParams - actualParams)) / Double(Swift.max(1, unsharedParams))
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let mains = MLX.sum(forwardMainShapes(x), axis: -1)
        let pairSum = pairs.isEmpty ? MLXArray.zeros([x.dim(0)], dtype: .float32) : MLX.sum(forwardPairShapes(x), axis: -1)
        return bias + mains + pairSum
    }
}

public final class HONAMModule: Module {
    @ModuleInfo(key: "main_net") public var mainNet: NAMModule
    @ParameterInfo(key: "u_w1") public var uW1: MLXArray
    @ParameterInfo(key: "u_b1") public var uB1: MLXArray
    @ParameterInfo(key: "u_w2") public var uW2: MLXArray
    @ParameterInfo(key: "head2") public var head2: MLXArray
    @ParameterInfo(key: "head3") public var head3: MLXArray
    @ParameterInfo(key: "head4") public var head4: MLXArray

    public let featureCount: Int
    public let rank: Int
    public let maxOrder: Int

    public init(featureCount: Int, hiddenWidth: Int = 16, rank: Int = 8, maxOrder: Int = 3) {
        self.featureCount = featureCount
        self.rank = rank
        self.maxOrder = Swift.min(maxOrder, Swift.max(1, featureCount))
        let scale = Float(0.1 / Foundation.sqrt(Double(rank)))
        _mainNet.wrappedValue = NAMModule(featureCount: featureCount, hiddenWidth: hiddenWidth)
        _uW1.wrappedValue = MLXRandom.normal([featureCount, rank], dtype: .float32) * scale
        _uB1.wrappedValue = MLXArray.zeros([featureCount, rank], dtype: .float32)
        _uW2.wrappedValue = MLXRandom.normal([featureCount, rank], dtype: .float32) * scale
        _head2.wrappedValue = MLXRandom.normal([rank], dtype: .float32) * scale
        _head3.wrappedValue = MLXRandom.normal([rank], dtype: .float32) * scale
        _head4.wrappedValue = MLXRandom.normal([rank], dtype: .float32) * scale
        super.init()
    }

    public func factorEmbeddings(_ x: MLXArray) -> MLXArray {
        let xExp = MLX.expandedDimensions(x.asType(.float32), axis: -1)
        return tanh(xExp * uW1 + uB1) * uW2
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        var total = mainNet(x)
        if maxOrder < 2 { return total }
        let u = factorEmbeddings(x)
        let p1 = MLX.sum(u, axis: 1)
        let p2 = MLX.sum(MLX.square(u), axis: 1)
        let e2 = Float(0.5) * (MLX.square(p1) - p2)
        total = total + MLX.sum(e2 * head2, axis: -1)
        if maxOrder >= 3 {
            let p3 = MLX.sum(u * u * u, axis: 1)
            let e3 = (p1 * p1 * p1 - Float(3.0) * p1 * p2 + Float(2.0) * p3) / Float(6.0)
            total = total + MLX.sum(e3 * head3, axis: -1)
        }
        if maxOrder >= 4 {
            let p3 = MLX.sum(u * u * u, axis: 1)
            let p4 = MLX.sum(MLX.square(MLX.square(u)), axis: 1)
            let e4 = (p1 * p1 * p1 * p1 - Float(6.0) * p1 * p1 * p2 + Float(3.0) * p2 * p2 + Float(8.0) * p1 * p3 - Float(6.0) * p4) / Float(24.0)
            total = total + MLX.sum(e4 * head4, axis: -1)
        }
        return total
    }
}

public final class ScalPolAMModule: Module {
    @ParameterInfo(key: "s_scale") public var sScale: MLXArray
    @ParameterInfo(key: "s_shift") public var sShift: MLXArray
    @ParameterInfo(key: "poly_coeff") public var polyCoeff: MLXArray
    @ParameterInfo(key: "u_proj") public var uProj: MLXArray
    @ParameterInfo(key: "head2") public var head2: MLXArray
    @ParameterInfo(key: "head3") public var head3: MLXArray
    @ParameterInfo(key: "bias") public var bias: MLXArray

    public let featureCount: Int
    public let rank: Int
    public let maxOrder: Int

    public init(featureCount: Int, rank: Int = 8, maxOrder: Int = 2) {
        self.featureCount = featureCount
        self.rank = rank
        self.maxOrder = Swift.min(maxOrder, Swift.max(1, featureCount))
        let scale = Float(0.1 / Foundation.sqrt(Double(rank)))
        _sScale.wrappedValue = MLXArray.ones([featureCount], dtype: .float32) * Float(0.5)
        _sShift.wrappedValue = MLXArray.zeros([featureCount], dtype: .float32)
        _polyCoeff.wrappedValue = MLXRandom.normal([featureCount, 4], dtype: .float32) * Float(0.1)
        _uProj.wrappedValue = MLXRandom.normal([featureCount, rank], dtype: .float32) * scale
        _head2.wrappedValue = MLXRandom.normal([rank], dtype: .float32) * scale
        _head3.wrappedValue = MLXRandom.normal([rank], dtype: .float32) * scale
        _bias.wrappedValue = MLXArray.zeros([1], dtype: .float32)
        super.init()
    }

    public func forwardMainShapes(_ x: MLXArray) -> MLXArray {
        let s = tanh(x.asType(.float32) * sScale + sShift)
        let s2 = s * s
        let t1 = s
        let t2 = Float(2.0) * s2 - Float(1.0)
        let t3 = Float(4.0) * s2 * s - Float(3.0) * s
        let t4 = Float(8.0) * s2 * s2 - Float(8.0) * s2 + Float(1.0)
        let basis = MLX.stacked([t1, t2, t3, t4], axis: -1)
        return MLX.sum(basis * polyCoeff, axis: -1)
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        var total = bias + MLX.sum(forwardMainShapes(x), axis: -1)
        if maxOrder < 2 { return total }
        let s = tanh(x.asType(.float32) * sScale + sShift)
        let u = MLX.expandedDimensions(s, axis: -1) * uProj
        let p1 = MLX.sum(u, axis: 1)
        let p2 = MLX.sum(MLX.square(u), axis: 1)
        let e2 = Float(0.5) * (MLX.square(p1) - p2)
        total = total + MLX.sum(e2 * head2, axis: -1)
        if maxOrder >= 3 {
            let p3 = MLX.sum(u * u * u, axis: 1)
            let e3 = (p1 * p1 * p1 - Float(3.0) * p1 * p2 + Float(2.0) * p3) / Float(6.0)
            total = total + MLX.sum(e3 * head3, axis: -1)
        }
        return total
    }
}
