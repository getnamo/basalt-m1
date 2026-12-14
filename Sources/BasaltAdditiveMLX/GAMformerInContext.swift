import BasaltCore
import Foundation
import MLX
import MLXNN
import MLXOptimizers

public struct GAMformerOutput: Sendable, Equatable {
    public let trainPreds: [Double]
    public let queryPreds: [Double]
    public let mainShapes: [[Double]]
    public let queryMainShapes: [[Double]]
    public let binCenters: [[Double]]
    public let binValues: [[Double]]
    public let intercept: Double
}

public final class DualAttentionBlock: Module {
    @ModuleInfo(key: "feature_norm") public var featureNorm: LayerNorm
    @ModuleInfo(key: "sample_norm") public var sampleNorm: LayerNorm
    @ModuleInfo(key: "q_proj") public var qProj: Linear
    @ModuleInfo(key: "k_proj") public var kProj: Linear
    @ModuleInfo(key: "v_proj") public var vProj: Linear
    @ModuleInfo(key: "o_proj") public var oProj: Linear
    @ModuleInfo(key: "ffn_in") public var ffnIn: Linear
    @ModuleInfo(key: "ffn_out") public var ffnOut: Linear
    @ParameterInfo(key: "residual_gate") public var residualGate: MLXArray

    public let heads: Int
    public let headDim: Int
    public let scale: Float

    public init(dModel: Int = 32, heads: Int = 4) {
        self.heads = heads
        self.headDim = Swift.max(1, dModel / heads)
        self.scale = Float(1.0 / Foundation.sqrt(Double(self.headDim)))
        _featureNorm.wrappedValue = LayerNorm(dimensions: dModel)
        _sampleNorm.wrappedValue = LayerNorm(dimensions: dModel)
        _qProj.wrappedValue = Linear(dModel, dModel, bias: false)
        _kProj.wrappedValue = Linear(dModel, dModel, bias: false)
        _vProj.wrappedValue = Linear(dModel, dModel, bias: false)
        _oProj.wrappedValue = Linear(dModel, dModel, bias: false)
        _ffnIn.wrappedValue = Linear(dModel, dModel * 2)
        _ffnOut.wrappedValue = Linear(dModel * 2, dModel)
        _residualGate.wrappedValue = MLXArray.zeros([1], dtype: .float32)
        super.init()
    }

    private func multiHeadSelfAttend(_ x: MLXArray) -> MLXArray {
        let b = x.dim(0), l = x.dim(1)
        let q = qProj(x).reshaped([b, l, heads, headDim]).transposed(0, 2, 1, 3)
        let k = kProj(x).reshaped([b, l, heads, headDim]).transposed(0, 2, 1, 3)
        let v = vProj(x).reshaped([b, l, heads, headDim]).transposed(0, 2, 1, 3)
        let scores = (q * scale).matmul(k.transposed(0, 1, 3, 2))
        let weights = MLX.softmax(scores.asType(.float32), axis: -1)
        let ctx = MLX.matmul(weights, v).transposed(0, 2, 1, 3).reshaped([b, l, heads * headDim])
        return oProj(ctx)
    }

    public func callAsFunction(_ h: MLXArray) -> MLXArray {
        let hFeat = h + multiHeadSelfAttend(featureNorm(h))
        let hT = sampleNorm(hFeat).transposed(1, 0, 2)
        let hSamp = hFeat + multiHeadSelfAttend(hT).transposed(1, 0, 2)
        return hSamp + ffnOut(gelu(ffnIn(hSamp))) * residualGate
    }
}

public final class GAMformerModule: Module {
    @ModuleInfo(key: "blocks") public var blocks: [DualAttentionBlock]
    @ModuleInfo(key: "in_proj") public var inProj: Linear
    @ModuleInfo(key: "out_proj") public var outProj: Linear

    public let dModel: Int
    public let layerCount: Int

    public init(dModel: Int = 32, heads: Int = 4, layerCount: Int = 6) {
        self.dModel = dModel
        self.layerCount = layerCount
        _blocks.wrappedValue = (0 ..< layerCount).map { _ in DualAttentionBlock(dModel: dModel, heads: heads) }
        _inProj.wrappedValue = Linear(3, dModel)
        _outProj.wrappedValue = Linear(dModel, 1)
        super.init()
    }

    public func refineBinnedShapes(binCoords: MLXArray, binShapes: MLXArray, bandwidth: MLXArray) -> MLXArray {
        let tokens = MLX.stacked([binCoords, binShapes, bandwidth], axis: -1).transposed(1, 0, 2)
        var h = inProj(tokens)
        for block in blocks { h = block(h) }
        let delta = outProj(h).squeezed(axis: -1).transposed(1, 0)
        return binShapes + delta * blocks[0].residualGate
    }

    public func predictInContext(
        contextX: MLXArray,
        contextY: MLXArray,
        queryX: MLXArray,
        binCount: Int = 12
    ) -> GAMformerOutput {
        train(false)
        let nCtx = contextX.dim(0), qCount = queryX.dim(0), d = contextX.dim(1)
        let stats = GAMformerMath.computeContextStats(contextX: contextX, contextY: contextY, queryX: queryX, binCount: binCount)
        let bw = Float(Swift.max(0.28, 1.06 * Foundation.pow(Double(nCtx), -0.2)))
        let evalCoords = MLX.concatenated([stats.ctxStdT, stats.binStd, stats.qStdT], axis: 1)
        let kernel = GAMformerMath.kernelOperator(evalCoords: evalCoords, ctxCoords: stats.ctxStdT, bandwidth: bw)
        let shapes = GAMformerMath.backfitInContext(
            kernel: kernel, ctxCoords: stats.ctxStdT, evalCoords: evalCoords,
            yCentered: stats.yCentered, layers: Swift.max(layerCount, 6)
        )
        let ctxShapes = shapes[0..., 0 ..< nCtx]
        let binEnd = nCtx + binCount
        let rawBinShapes = shapes[0..., nCtx ..< binEnd]
        let bwGrid = MLXArray.ones([d, binCount], dtype: .float32) * bw
        let refinedBins = refineBinnedShapes(binCoords: stats.binStd, binShapes: rawBinShapes, bandwidth: bwGrid)
        let qShapes = shapes[0..., binEnd ..< (binEnd + qCount)]
        let trPred = stats.yMean + MLX.sum(ctxShapes, axis: 0)
        let qPred = stats.yMean + MLX.sum(qShapes, axis: 0)
        eval(trPred, qPred, ctxShapes, qShapes, refinedBins)
        return GAMformerOutput(
            trainPreds: trPred.asArray(Float.self).map(Double.init),
            queryPreds: qPred.asArray(Float.self).map(Double.init),
            mainShapes: AdditiveMLXCoreHelper.extractMatrix(ctxShapes.T, rows: nCtx, cols: d),
            queryMainShapes: AdditiveMLXCoreHelper.extractMatrix(qShapes.T, rows: qCount, cols: d),
            binCenters: stats.binRaw,
            binValues: AdditiveMLXCoreHelper.extractMatrix(refinedBins, rows: d, cols: binCount),
            intercept: Double(stats.yMean.item(Float.self))
        )
    }

    public func pretrainOnSyntheticTables(episodes: Int = 8, stepsPerEpisode: Int = 4, seed: UInt64 = 42) throws(BasaltError) {
        eval(self)
        let optimizer = AdamW(learningRate: Float(1e-3), weightDecay: Float(1e-4))
        let stepFn = valueAndGrad(model: self) { mod, arrs in
            let pred = mod.refineBinnedShapes(binCoords: arrs[0], binShapes: arrs[1], bandwidth: arrs[2])
            return [MLX.mean(MLX.square(pred - arrs[3]))]
        }
        var rng = SplitMix64(seed: seed)
        for ep in 0 ..< episodes {
            let (coords, noisyShapes, targetShapes, bwArr) = GAMformerMath.syntheticEpisode(rng: &rng, d: 4, bins: 12)
            for _ in 0 ..< stepsPerEpisode {
                if Task.isCancelled { throw .cancelled }
                let (vals, grads) = stepFn(self, [coords, noisyShapes, bwArr, targetShapes])
                optimizer.update(model: self, gradients: grads)
                eval(self, optimizer, vals)
                guard Double(vals[0].item(Float.self)).isFinite else {
                    throw .inferenceError("GAMformer synthetic pretraining produced non-finite loss at episode \(ep)")
                }
            }
        }
        train(false)
    }
}

private enum GAMformerMath {
    struct ContextStats {
        let ctxStdT: MLXArray
        let qStdT: MLXArray
        let binStd: MLXArray
        let binRaw: [[Double]]
        let yCentered: MLXArray
        let yMean: MLXArray
    }

    struct KernelOperator {
        let weights: MLXArray
        let xMeanW: MLXArray
        let xVarW: MLXArray
        let dx: MLXArray
    }

    static func computeContextStats(contextX: MLXArray, contextY: MLXArray, queryX: MLXArray, binCount: Int) -> ContextStats {
        let n = contextX.dim(0), d = contextX.dim(1)
        let x32 = contextX.asType(.float32), q32 = queryX.asType(.float32), y32 = contextY.asType(.float32)
        let xMean = MLX.mean(x32, axis: 0, keepDims: true)
        let xStd = MLX.maximum(MLX.sqrt(MLX.mean(MLX.square(x32 - xMean), axis: 0, keepDims: true)), MLXArray(Float(1e-6)))
        let ctxStd = (x32 - xMean) / xStd
        let qStd = (q32 - xMean) / xStd
        let yMean = MLX.mean(y32)
        eval(xMean, xStd, ctxStd)
        let xMeans = xMean.asArray(Float.self).map(Double.init)
        let xStds = xStd.asArray(Float.self).map(Double.init)
        let rawCols = AdditiveMLXCoreHelper.extractMatrix(x32, rows: n, cols: d)
        var binRaw: [[Double]] = [], binStdFlat: [Float] = []
        for j in 0 ..< d {
            let sorted = rawCols.map { $0[j] }.sorted()
            let centers = (0 ..< binCount).map { b in
                let lo = (b * (sorted.count - 1)) / binCount
                let hi = ((b + 1) * (sorted.count - 1)) / binCount
                return sorted[(lo + hi) / 2]
            }
            binRaw.append(centers)
            for c in centers { binStdFlat.append(Float((c - xMeans[j]) / xStds[j])) }
        }
        return ContextStats(
            ctxStdT: ctxStd.T, qStdT: qStd.T,
            binStd: MLXArray(binStdFlat).reshaped([d, binCount]),
            binRaw: binRaw, yCentered: y32 - yMean, yMean: yMean
        )
    }

    static func kernelOperator(evalCoords: MLXArray, ctxCoords: MLXArray, bandwidth: Float) -> KernelOperator {
        let diff = MLX.expandedDimensions(evalCoords, axis: -1) - MLX.expandedDimensions(ctxCoords, axis: 1)
        let logits = Float(-0.5) * MLX.square(diff / bandwidth)
        let weights = MLX.softmax(logits, axis: -1)
        let xMeanW = MLX.matmul(weights, MLX.expandedDimensions(ctxCoords, axis: -1)).squeezed(axis: -1)
        let xSqW = MLX.matmul(weights, MLX.expandedDimensions(MLX.square(ctxCoords), axis: -1)).squeezed(axis: -1)
        let xVarW = MLX.maximum(xSqW - MLX.square(xMeanW), MLXArray(Float(1e-3)))
        return KernelOperator(weights: weights, xMeanW: xMeanW, xVarW: xVarW, dx: evalCoords - xMeanW)
    }

    static func backfitInContext(
        kernel: KernelOperator, ctxCoords: MLXArray, evalCoords: MLXArray, yCentered: MLXArray, layers: Int
    ) -> MLXArray {
        let d = ctxCoords.dim(0), nCtx = ctxCoords.dim(1), mEval = evalCoords.dim(1)
        var shapes = MLXArray.zeros([d, mEval], dtype: .float32)
        let alpha = Float(Swift.min(0.65, 1.4 / Double(Swift.max(2, d))))
        let yRow = MLX.expandedDimensions(yCentered, axis: 0)
        for _ in 0 ..< layers {
            let ctxShapes = shapes[0..., 0 ..< nCtx]
            let otherSum = MLX.sum(ctxShapes, axis: 0, keepDims: true) - ctxShapes
            let resid = yRow - otherSum
            let s0 = MLX.matmul(kernel.weights, MLX.expandedDimensions(resid, axis: -1)).squeezed(axis: -1)
            let sx = MLX.matmul(kernel.weights, MLX.expandedDimensions(ctxCoords * resid, axis: -1)).squeezed(axis: -1)
            let slope = (sx - kernel.xMeanW * s0) / kernel.xVarW
            let est = s0 + slope * kernel.dx
            let centeredEst = est - MLX.mean(est[0..., 0 ..< nCtx], axis: -1, keepDims: true)
            shapes = Float(1.0 - alpha) * shapes + alpha * centeredEst
        }
        return shapes
    }

    static func syntheticEpisode(rng: inout SplitMix64, d: Int, bins: Int) -> (MLXArray, MLXArray, MLXArray, MLXArray) {
        var cFlat: [Float] = [], targetFlat: [Float] = [], noisyFlat: [Float] = []
        for _ in 0 ..< d {
            let amp = Float(Double.random(in: -1.5 ... 1.5, using: &rng))
            let freq = Float(Double.random(in: 0.6 ... 1.8, using: &rng))
            for b in 0 ..< bins {
                let x = -1.8 + 3.6 * Float(b) / Float(Swift.max(1, bins - 1))
                let y = amp * Foundation.sin(freq * x)
                let noise = Float(Double.random(in: -0.05 ... 0.05, using: &rng))
                cFlat.append(x); targetFlat.append(y); noisyFlat.append(y + noise)
            }
        }
        let bw = MLXArray.ones([d, bins], dtype: .float32) * Float(0.45)
        return (
            MLXArray(cFlat).reshaped([d, bins]),
            MLXArray(noisyFlat).reshaped([d, bins]),
            MLXArray(targetFlat).reshaped([d, bins]),
            bw
        )
    }
}

package enum GAMformerRunner: Sendable {
    package static func run(_ ctx: PreparedTabularData) -> MethodFitResult {
        let model = withRandomState(MLXRandom.RandomState(seed: ctx.config.seed)) {
            GAMformerModule(dModel: 32, heads: 4, layerCount: 6)
        }
        let rawXArr = MLXArray(ctx.rawX.flatMap { $0.map(Float.init) }).reshaped([ctx.n, ctx.d])
        let rawYArr = MLXArray(ctx.rawY.map(Float.init))
        let rawQArr = MLXArray(ctx.rawQueryX.flatMap { $0.map(Float.init) }).reshaped([ctx.qCount, ctx.d])
        let output = model.predictInContext(
            contextX: rawXArr, contextY: rawYArr, queryX: rawQArr, binCount: Swift.max(4, ctx.config.binCount)
        )
        let customBins = output.binCenters.indices.map { j in
            (centers: output.binCenters[j], values: output.binValues[j])
        }
        return MethodFitResult(
            trainPreds: output.trainPreds, queryPreds: output.queryPreds,
            mainShapes: output.mainShapes, queryMainShapes: output.queryMainShapes,
            intercept: output.intercept, lossHistory: [], customBinShapes: customBins
        )
    }
}
