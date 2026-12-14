import BasaltCore
import Foundation
import MLX
import MLXNN
import MLXOptimizers

extension AdditiveMLXCoreHelper {
    package static func mse(_ pred: MLXArray, _ target: MLXArray) -> MLXArray {
        MLX.mean(MLX.square(pred - target))
    }

    package static func assembleFitResult(
        ctx: PreparedTabularData,
        trainPred: MLXArray,
        queryPred: MLXArray,
        trainMain: MLXArray,
        queryMain: MLXArray,
        losses: [Double]
    ) -> MethodFitResult {
        eval(trainPred, queryPred, trainMain, queryMain)
        return MethodFitResult(
            trainPreds: trainPred.asArray(Float.self).map { Double($0) + ctx.yMean },
            queryPreds: queryPred.asArray(Float.self).map { Double($0) + ctx.yMean },
            mainShapes: extractMatrix(trainMain, rows: ctx.n, cols: ctx.d),
            queryMainShapes: extractMatrix(queryMain, rows: ctx.qCount, cols: ctx.d),
            intercept: ctx.yMean,
            lossHistory: losses
        )
    }

    package static func extractPairSummaries(
        pairs: [(Int, Int)],
        trainPairs: MLXArray,
        queryPairs: MLXArray,
        ctx: PreparedTabularData
    ) -> [NeuralGAMInteractionSummary] {
        guard !pairs.isEmpty else { return [] }
        let tr = extractMatrix(trainPairs, rows: ctx.n, cols: pairs.count)
        let qr = extractMatrix(queryPairs, rows: ctx.qCount, cols: pairs.count)
        var out: [NeuralGAMInteractionSummary] = []
        for idx in pairs.indices {
            let (i, j) = pairs[idx]
            let strength = Foundation.sqrt((0 ..< ctx.n).reduce(0.0) { $0 + tr[$1][idx] * tr[$1][idx] } / Double(ctx.n))
            out.append(NeuralGAMInteractionSummary(
                scope: [i, j],
                featureNames: [ctx.featureNames[i], ctx.featureNames[j]],
                order: 2,
                strength: strength,
                targetContribution: qr[ctx.targetIndex][idx]
            ))
        }
        return out.sorted { $0.strength > $1.strength }
    }

    package static func buildFinalReport(method: NeuralGAMMethod, ctx: PreparedTabularData, fit: MethodFitResult) -> NeuralGAMReport {
        let sse = zip(ctx.rawY, fit.trainPreds).reduce(0.0) { $0 + ($1.0 - $1.1) * ($1.0 - $1.1) }
        let mseVal = sse / Double(ctx.n)
        let r2 = ctx.yVar > 1e-12 ? (1.0 - mseVal / ctx.yVar) : (mseVal < 1e-12 ? 1.0 : 0.0)
        var colVars = Array(repeating: 0.0, count: ctx.d)
        var colMeans = Array(repeating: 0.0, count: ctx.d)
        for j in 0 ..< ctx.d {
            let meanF = (0 ..< ctx.n).reduce(0.0) { $0 + fit.mainShapes[$1][j] } / Double(ctx.n)
            colMeans[j] = meanF
            colVars[j] = (0 ..< ctx.n).reduce(0.0) { $0 + (fit.mainShapes[$1][j] - meanF) * (fit.mainShapes[$1][j] - meanF) } / Double(ctx.n)
        }
        let varDenom = Swift.max(1e-12, colVars.reduce(0.0, +))
        let binCount = Swift.max(2, Swift.min(ctx.config.binCount, ctx.n))
        var shapes: [NeuralGAMShapeSummary] = []
        for j in 0 ..< ctx.d {
            let meanAbs = (0 ..< ctx.n).reduce(0.0) { $0 + Swift.abs(fit.mainShapes[$1][j] - colMeans[j]) } / Double(ctx.n)
            var item = NeuralGAMShapeSummary(
                featureIndex: j,
                featureName: ctx.featureNames[j],
                targetContribution: fit.queryMainShapes[ctx.targetIndex][j] - colMeans[j],
                meanAbsEffect: meanAbs,
                varianceShare: colVars[j] / varDenom,
                active: meanAbs > 1e-4
            )
            if let custom = fit.customBinShapes, j < custom.count {
                item.binCenters = custom[j].centers
                item.binValues = custom[j].values
            } else {
                let binned = binShapeCurve(rawX: ctx.rawX, shapes: fit.mainShapes, feature: j, bins: binCount)
                item.binCenters = binned.centers
                item.binValues = binned.values
            }
            shapes.append(item)
        }
        var report = NeuralGAMReport(
            method: method, sampleCount: ctx.n, queryCount: ctx.qCount,
            featureCount: ctx.d, featureNames: ctx.featureNames
        )
        report.intercept = fit.intercept
        report.predictions = fit.trainPreds
        report.queryPredictions = fit.queryPreds
        report.trainMSE = mseVal
        report.rSquared = r2
        report.lossHistory = fit.lossHistory
        report.shapeFunctions = shapes
        report.interactions = fit.interactions
        report.regimes = fit.regimes
        report.purification = fit.purification
        report.basisSharingRatio = fit.basisSharingRatio
        report.activeStumpCount = fit.activeStumpCount
        return report
    }

    private static func binShapeCurve(rawX: [[Double]], shapes: [[Double]], feature j: Int, bins k: Int) -> (centers: [Double], values: [Double]) {
        let sortedIdx = rawX.indices.sorted { rawX[$0][j] < rawX[$1][j] }
        var centers: [Double] = [], values: [Double] = []
        for b in 0 ..< k {
            let lo = (b * sortedIdx.count) / k
            let hi = Swift.max(lo + 1, ((b + 1) * sortedIdx.count) / k)
            let slice = sortedIdx[lo ..< Swift.min(hi, sortedIdx.count)]
            centers.append(slice.reduce(0.0) { $0 + rawX[$1][j] } / Double(slice.count))
            values.append(slice.reduce(0.0) { $0 + shapes[$1][j] } / Double(slice.count))
        }
        return (centers, values)
    }

    package static func kMeansAssign(rows: [[Double]], k: Int, seed: UInt64) -> ([Int], [[Double]]) {
        var rng = SplitMix64(seed: seed), picked: [Int] = []
        while picked.count < k {
            let cand = Int(rng.next() % UInt64(rows.count))
            if !picked.contains(cand) || picked.count >= rows.count { picked.append(cand) }
        }
        var centers = picked.map { rows[$0] }, assign = Array(repeating: 0, count: rows.count)
        for _ in 0 ..< 8 {
            assign = assignToNearest(rows: rows, centroids: centers)
            var sums = Array(repeating: Array(repeating: 0.0, count: rows[0].count), count: k), counts = Array(repeating: 0, count: k)
            for (i, c) in assign.enumerated() { counts[c] += 1; for j in rows[i].indices { sums[c][j] += rows[i][j] } }
            for c in 0 ..< k where counts[c] > 0 { centers[c] = sums[c].map { $0 / Double(counts[c]) } }
        }
        return (assign, centers)
    }

    package static func assignToNearest(rows: [[Double]], centroids: [[Double]]) -> [Int] {
        rows.map { row in
            var bestC = 0, bestD = Double.infinity
            for (c, center) in centroids.enumerated() {
                let d = zip(row, center).reduce(0.0) { $0 + ($1.0 - $1.1) * ($1.0 - $1.1) }
                if d < bestD { bestD = d; bestC = c }
            }
            return bestC
        }
    }
}

private enum NeuralFamilyRunner: Sendable {
    static func run(method: NeuralGAMMethod, ctx: PreparedTabularData) throws(BasaltError) -> MethodFitResult {
        switch method {
        case .nam: return try runNAM(ctx)
        case .gamiNet: return try runGAMINet(ctx)
        case .nodeGA2M: return try runNODEGA2M(ctx)
        case .nbm: return try runNBM(ctx)
        case .honam: return try runHONAM(ctx)
        case .scalpolAM: return try runScalPolAM(ctx)
        default: return try runNAM(ctx)
        }
    }

    private static func runNAM(_ ctx: PreparedTabularData) throws(BasaltError) -> MethodFitResult {
        let cfg = ctx.config
        let model = withRandomState(MLXRandom.RandomState(seed: cfg.seed)) {
            NAMModule(featureCount: ctx.d, hiddenWidth: cfg.hiddenWidth, useExU: cfg.useExU)
        }
        let pen = Float(cfg.sparsityPenalty)
        let losses = try AdditiveMLXCoreHelper.trainLoop(model, arrays: [ctx.xStdArray, ctx.yCentered], config: cfg) { mod, arrs in
            AdditiveMLXCoreHelper.mse(mod(arrs[0]), arrs[1]) + pen * MLX.mean(MLX.abs(mod.w2))
        }
        return AdditiveMLXCoreHelper.assembleFitResult(
            ctx: ctx, trainPred: model(ctx.xStdArray), queryPred: model(ctx.qStdArray),
            trainMain: model.forwardShapes(ctx.xStdArray), queryMain: model.forwardShapes(ctx.qStdArray),
            losses: losses
        )
    }

    private static func runGAMINet(_ ctx: PreparedTabularData) throws(BasaltError) -> MethodFitResult {
        let cfg = ctx.config
        var stage1Cfg = cfg
        stage1Cfg.epochs = Swift.max(15, cfg.epochs / 2)
        let stage1 = withRandomState(MLXRandom.RandomState(seed: cfg.seed)) {
            NAMModule(featureCount: ctx.d, hiddenWidth: cfg.hiddenWidth)
        }
        _ = try AdditiveMLXCoreHelper.trainLoop(stage1, arrays: [ctx.xStdArray, ctx.yCentered], config: stage1Cfg) { mod, arrs in
            AdditiveMLXCoreHelper.mse(mod(arrs[0]), arrs[1]) + Float(cfg.sparsityPenalty) * MLX.mean(MLX.abs(mod.w2))
        }
        let s1Shapes = stage1.forwardShapes(ctx.xStdArray), s1Pred = stage1(ctx.xStdArray)
        eval(s1Shapes, s1Pred)
        let activeMain = selectActiveMainFeatures(shapes: s1Shapes, n: ctx.n, d: ctx.d, threshold: cfg.heredityThreshold)
        let residual = zip(ctx.rawY, s1Pred.asArray(Float.self)).map { ($0 - ctx.yMean) - Double($1) }
        let pairs = AdditiveMLXCoreHelper.rankPairsByResidual(
            xRows: ctx.xStdRows, residual: residual, activeFeatures: activeMain.indices, limit: cfg.maxInteractions
        )
        let gami = withRandomState(MLXRandom.RandomState(seed: cfg.seed ^ 0x6A31)) {
            GAMINetModule(
                featureCount: ctx.d, hiddenWidth: cfg.hiddenWidth, pairs: pairs,
                activeMainMask: activeMain.mask, activePairMask: Array(repeating: Float(1.0), count: pairs.count)
            )
        }
        let losses = try AdditiveMLXCoreHelper.trainLoop(gami, arrays: [ctx.xStdArray, ctx.yCentered], config: cfg) { mod, arrs in
            AdditiveMLXCoreHelper.mse(mod(arrs[0]), arrs[1]) + Float(cfg.sparsityPenalty) * MLX.mean(MLX.abs(mod.pw2))
        }
        let trPairs = gami.forwardPairShapes(ctx.xStdArray), qPairs = gami.forwardPairShapes(ctx.qStdArray)
        eval(trPairs, qPairs)
        var res = AdditiveMLXCoreHelper.assembleFitResult(
            ctx: ctx, trainPred: gami(ctx.xStdArray), queryPred: gami(ctx.qStdArray),
            trainMain: gami.forwardMainShapes(ctx.xStdArray), queryMain: gami.forwardMainShapes(ctx.qStdArray),
            losses: losses
        )
        res.interactions = AdditiveMLXCoreHelper.extractPairSummaries(pairs: pairs, trainPairs: trPairs, queryPairs: qPairs, ctx: ctx)
            .filter { $0.strength >= cfg.heredityThreshold * 0.5 }
        return res
    }

    private static func selectActiveMainFeatures(shapes: MLXArray, n: Int, d: Int, threshold: Double) -> (indices: [Int], mask: [Float]) {
        let mat = AdditiveMLXCoreHelper.extractMatrix(shapes, rows: n, cols: d)
        let rms = (0 ..< d).map { j in Foundation.sqrt((0 ..< n).reduce(0.0) { $0 + mat[$1][j] * mat[$1][j] } / Double(n)) }
        let peak = rms.max() ?? 0.0
        let cutoff = Swift.min(threshold, peak * 0.1)
        var indices = (0 ..< d).filter { rms[$0] >= cutoff }
        if indices.isEmpty { indices = Array(0 ..< d) }
        let mask = (0 ..< d).map { indices.contains($0) ? Float(1.0) : Float(0.0) }
        return (indices, mask)
    }
}

extension NeuralFamilyRunner {
    private static func runNODEGA2M(_ ctx: PreparedTabularData) throws(BasaltError) -> MethodFitResult {
        let cfg = ctx.config
        let model = withRandomState(MLXRandom.RandomState(seed: cfg.seed)) {
            NODEGA2MModule(treeCount: cfg.treeCount, treeDepth: Swift.min(2, cfg.treeDepth), featureCount: ctx.d)
        }
        let pen = Float(cfg.sparsityPenalty)
        let losses = try AdditiveMLXCoreHelper.trainLoop(model, arrays: [ctx.xStdArray, ctx.yCentered], config: cfg) { mod, arrs in
            AdditiveMLXCoreHelper.mse(mod(arrs[0]), arrs[1]) + pen * mod.featureSparsityLoss()
        }
        let weights = model.featureSelectionWeights()
        let treeOut = model.forwardTreeOutputs(ctx.xStdArray)
        let qTreeOut = model.forwardTreeOutputs(ctx.qStdArray)
        let trPred = model(ctx.xStdArray), qPred = model(ctx.qStdArray)
        eval(weights, treeOut, qTreeOut, trPred, qPred)
        let (trMain, qMain, inters) = decomposeNODETrees(weights: weights, treeOut: treeOut, qTreeOut: qTreeOut, ctx: ctx)
        return MethodFitResult(
            trainPreds: trPred.asArray(Float.self).map { Double($0) + ctx.yMean },
            queryPreds: qPred.asArray(Float.self).map { Double($0) + ctx.yMean },
            mainShapes: trMain, queryMainShapes: qMain,
            intercept: ctx.yMean, lossHistory: losses, interactions: inters
        )
    }

    private static func decomposeNODETrees(
        weights: MLXArray, treeOut: MLXArray, qTreeOut: MLXArray, ctx: PreparedTabularData
    ) -> ([[Double]], [[Double]], [NeuralGAMInteractionSummary]) {
        let trees = weights.dim(0), depth = weights.dim(1)
        let wFlat = weights.asArray(Float.self).map(Double.init)
        let trMat = AdditiveMLXCoreHelper.extractMatrix(treeOut, rows: ctx.n, cols: trees)
        let qMat = AdditiveMLXCoreHelper.extractMatrix(qTreeOut, rows: ctx.qCount, cols: trees)
        var trMain = Array(repeating: Array(repeating: 0.0, count: ctx.d), count: ctx.n)
        var qMain = Array(repeating: Array(repeating: 0.0, count: ctx.d), count: ctx.qCount)
        var inters: [NeuralGAMInteractionSummary] = []
        for t in 0 ..< trees {
            let f0 = topFeature(wFlat: wFlat, offset: t * depth * ctx.d, d: ctx.d)
            let f1 = depth > 1 ? topFeature(wFlat: wFlat, offset: (t * depth + 1) * ctx.d, d: ctx.d) : f0
            if f0 == f1 {
                for i in 0 ..< ctx.n { trMain[i][f0] += trMat[i][t] }
                for i in 0 ..< ctx.qCount { qMain[i][f0] += qMat[i][t] }
            } else {
                let scope = [Swift.min(f0, f1), Swift.max(f0, f1)]
                let strength = Foundation.sqrt((0 ..< ctx.n).reduce(0.0) { $0 + trMat[$1][t] * trMat[$1][t] } / Double(ctx.n))
                inters.append(NeuralGAMInteractionSummary(
                    scope: scope, featureNames: scope.map { ctx.featureNames[$0] },
                    order: 2, strength: strength, targetContribution: qMat[ctx.targetIndex][t]
                ))
            }
        }
        return (trMain, qMain, inters.sorted { $0.strength > $1.strength })
    }

    private static func topFeature(wFlat: [Double], offset: Int, d: Int) -> Int {
        var best = 0, bestVal = -1.0
        for j in 0 ..< d where wFlat[offset + j] > bestVal { bestVal = wFlat[offset + j]; best = j }
        return best
    }

    private static func runNBM(_ ctx: PreparedTabularData) throws(BasaltError) -> MethodFitResult {
        let cfg = ctx.config
        let pairs = cfg.maxOrder >= 2 ? AdditiveMLXCoreHelper.candidatePairs(featureCount: ctx.d, limit: cfg.maxInteractions) : []
        let model = withRandomState(MLXRandom.RandomState(seed: cfg.seed)) {
            NBMModule(featureCount: ctx.d, basisCount: cfg.basisCount, hiddenWidth: cfg.hiddenWidth, pairs: pairs)
        }
        let losses = try AdditiveMLXCoreHelper.trainLoop(model, arrays: [ctx.xStdArray, ctx.yCentered], config: cfg) { mod, arrs in
            AdditiveMLXCoreHelper.mse(mod(arrs[0]), arrs[1]) + Float(cfg.sparsityPenalty) * MLX.mean(MLX.abs(mod.coeff))
        }
        let trPairs = model.forwardPairShapes(ctx.xStdArray), qPairs = model.forwardPairShapes(ctx.qStdArray)
        eval(trPairs, qPairs)
        var res = AdditiveMLXCoreHelper.assembleFitResult(
            ctx: ctx, trainPred: model(ctx.xStdArray), queryPred: model(ctx.qStdArray),
            trainMain: model.forwardMainShapes(ctx.xStdArray), queryMain: model.forwardMainShapes(ctx.qStdArray),
            losses: losses
        )
        res.basisSharingRatio = model.parameterSharingRatio()
        res.interactions = AdditiveMLXCoreHelper.extractPairSummaries(pairs: pairs, trainPairs: trPairs, queryPairs: qPairs, ctx: ctx)
        return res
    }

    private static func runHONAM(_ ctx: PreparedTabularData) throws(BasaltError) -> MethodFitResult {
        let cfg = ctx.config
        let model = withRandomState(MLXRandom.RandomState(seed: cfg.seed)) {
            HONAMModule(featureCount: ctx.d, hiddenWidth: cfg.hiddenWidth, maxOrder: cfg.maxOrder)
        }
        let losses = try AdditiveMLXCoreHelper.trainLoop(model, arrays: [ctx.xStdArray, ctx.yCentered], config: cfg) { mod, arrs in
            AdditiveMLXCoreHelper.mse(mod(arrs[0]), arrs[1]) + Float(cfg.sparsityPenalty) * MLX.mean(MLX.abs(mod.uW2))
        }
        return AdditiveMLXCoreHelper.assembleFitResult(
            ctx: ctx, trainPred: model(ctx.xStdArray), queryPred: model(ctx.qStdArray),
            trainMain: model.mainNet.forwardShapes(ctx.xStdArray), queryMain: model.mainNet.forwardShapes(ctx.qStdArray),
            losses: losses
        )
    }

    private static func runScalPolAM(_ ctx: PreparedTabularData) throws(BasaltError) -> MethodFitResult {
        let cfg = ctx.config
        let model = withRandomState(MLXRandom.RandomState(seed: cfg.seed)) {
            ScalPolAMModule(featureCount: ctx.d, maxOrder: cfg.maxOrder)
        }
        let losses = try AdditiveMLXCoreHelper.trainLoop(model, arrays: [ctx.xStdArray, ctx.yCentered], config: cfg) { mod, arrs in
            AdditiveMLXCoreHelper.mse(mod(arrs[0]), arrs[1]) + Float(cfg.sparsityPenalty) * MLX.mean(MLX.abs(mod.polyCoeff))
        }
        return AdditiveMLXCoreHelper.assembleFitResult(
            ctx: ctx, trainPred: model(ctx.xStdArray), queryPred: model(ctx.qStdArray),
            trainMain: model.forwardMainShapes(ctx.xStdArray), queryMain: model.forwardMainShapes(ctx.qStdArray),
            losses: losses
        )
    }
}

public enum AdditiveMLXRunner: Sendable {
    public static func run(_ request: NeuralGAMRequest) throws(BasaltError) -> NeuralGAMReport {
        try request.validate()
        let ctx = AdditiveMLXCoreHelper.prepare(request)
        let fit: MethodFitResult
        switch request.method.family {
        case .neural:
            fit = try NeuralFamilyRunner.run(method: request.method, ctx: ctx)
        case .higherOrder:
            fit = try HigherOrderGAMRunner.run(method: request.method, ctx: ctx)
        case .purifiedAndRegional:
            fit = try PurifiedAndRegionalRunner.run(method: request.method, ctx: ctx)
        case .foundation:
            fit = GAMformerRunner.run(ctx)
        }
        return AdditiveMLXCoreHelper.buildFinalReport(method: request.method, ctx: ctx, fit: fit)
    }

    public static func decodeAndRun(from data: Data) throws(BasaltError) -> NeuralGAMReport {
        let req = try NeuralGAMRequest.decodeAndValidate(from: data)
        return try run(req)
    }
}

public enum AdditiveMLXFormatter: Sendable {
    public static func format(_ report: NeuralGAMReport) -> String {
        var lines: [String] = [
            String(
                format: "Additive MLX [%@] samples=%d query=%d features=%d mse=%.6f r2=%.4f",
                report.method.rawValue, report.sampleCount, report.queryCount,
                report.featureCount, report.trainMSE, report.rSquared
            )
        ]
        if let pur = report.purification {
            lines.append(String(
                format: "  purification converged=%@ ortho_viol=%.2e pres_err=%.2e iters=%d",
                pur.converged ? "true" : "false", pur.maxOrthogonalityViolation,
                pur.predictionPreservationError, pur.iterationsUsed
            ))
        }
        if let ratio = report.basisSharingRatio {
            lines.append(String(format: "  basis_sharing_ratio=%.4f", ratio))
        }
        if let stumps = report.activeStumpCount {
            lines.append("  active_stumps=\(stumps)")
        }
        appendShapes(report.shapeFunctions, to: &lines)
        appendInteractions(report.interactions, to: &lines)
        appendRegimes(report.regimes, to: &lines)
        return lines.joined(separator: "\n")
    }

    public static func json(_ report: NeuralGAMReport, pretty: Bool = true) throws(BasaltError) -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = pretty ? [.prettyPrinted, .sortedKeys] : [.sortedKeys]
        do {
            let data = try encoder.encode(report)
            return String(decoding: data, as: UTF8.self)
        } catch {
            throw .inferenceError("Failed to encode NeuralGAMReport: \(error.localizedDescription)")
        }
    }

    private static func appendShapes(_ shapes: [NeuralGAMShapeSummary], to lines: inout [String]) {
        guard !shapes.isEmpty else { return }
        lines.append("  feature |    contrib |   mean_abs | var_share")
        for item in shapes {
            lines.append(String(
                format: "  %-7@ | %10.4f | %10.4f | %9.4f",
                item.featureName, item.targetContribution, item.meanAbsEffect, item.varianceShare
            ))
        }
    }

    private static func appendInteractions(_ inters: [NeuralGAMInteractionSummary], to lines: inout [String]) {
        for inter in inters.prefix(6) {
            lines.append(String(
                format: "  interaction %@ strength=%.4f contrib=%.4f",
                inter.featureNames.joined(separator: " x "), inter.strength, inter.targetContribution
            ))
        }
    }

    private static func appendRegimes(_ regimes: [NeuralGAMRegimeSummary], to lines: inout [String]) {
        for reg in regimes {
            let dir = reg.flagDirection ?? "="
            lines.append(String(
                format: "  regime[%d] %@ %@ %.4f (n=%d, w=%.3f)",
                reg.regimeIndex, reg.gateFeatureName, dir, reg.threshold, reg.sampleCount, reg.weight
            ))
        }
    }
}
