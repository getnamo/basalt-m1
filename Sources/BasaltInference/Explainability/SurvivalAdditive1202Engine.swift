import BasaltCore
import Foundation
import MLX
import MLXNN
import MLXOptimizers

public final class CoxNAMModule1202: Module {
    @ParameterInfo(key: "w0") public var w0: MLXArray
    @ParameterInfo(key: "w1") public var w1: MLXArray
    @ParameterInfo(key: "b1") public var b1: MLXArray
    @ParameterInfo(key: "w2") public var w2: MLXArray
    @ParameterInfo(key: "b2") public var b2: MLXArray

    public let featureCount: Int
    public let hiddenWidth: Int

    public init(featureCount: Int, hiddenWidth: Int = 16) {
        self.featureCount = featureCount
        self.hiddenWidth = hiddenWidth
        let scale = Float(0.1 / Foundation.sqrt(Double(hiddenWidth)))
        _w0.wrappedValue = MLXArray.zeros([featureCount], dtype: .float32)
        _w1.wrappedValue = MLXRandom.normal([featureCount, hiddenWidth], dtype: .float32) * scale
        _b1.wrappedValue = MLXArray.zeros([featureCount, hiddenWidth], dtype: .float32)
        _w2.wrappedValue = MLXRandom.normal([featureCount, hiddenWidth], dtype: .float32) * scale
        _b2.wrappedValue = MLXArray.zeros([featureCount], dtype: .float32)
        super.init()
    }

    public func forwardShapes(_ x: MLXArray) -> MLXArray {
        let x32 = x.asType(.float32)
        let hidden = silu(expandedDimensions(x32, axis: -1) * w1 + b1)
        return x32 * w0 + sum(hidden * w2, axis: -1) + b2
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        sum(forwardShapes(x), axis: -1)
    }
}

public final class SurvNAMModule1202: Module {
    @ParameterInfo(key: "w0") public var w0: MLXArray
    @ParameterInfo(key: "w1") public var w1: MLXArray
    @ParameterInfo(key: "b1") public var b1: MLXArray
    @ParameterInfo(key: "w2") public var w2: MLXArray
    @ParameterInfo(key: "b2") public var b2: MLXArray
    @ParameterInfo(key: "time_slope") public var timeSlope: MLXArray

    public let featureCount: Int
    public let hiddenWidth: Int

    public init(featureCount: Int, hiddenWidth: Int = 16) {
        self.featureCount = featureCount
        self.hiddenWidth = hiddenWidth
        let scale = Float(0.1 / Foundation.sqrt(Double(hiddenWidth)))
        _w0.wrappedValue = MLXArray.zeros([featureCount], dtype: .float32)
        _w1.wrappedValue = MLXRandom.normal([featureCount, hiddenWidth], dtype: .float32) * scale
        _b1.wrappedValue = MLXArray.zeros([featureCount, hiddenWidth], dtype: .float32)
        _w2.wrappedValue = MLXRandom.normal([featureCount, hiddenWidth], dtype: .float32) * scale
        _b2.wrappedValue = MLXArray.zeros([featureCount], dtype: .float32)
        _timeSlope.wrappedValue = MLXArray.zeros([featureCount], dtype: .float32)
        super.init()
    }

    public func forwardShapes(_ x: MLXArray, normalizedTime: Float = 0.5) -> MLXArray {
        let x32 = x.asType(.float32)
        let hidden = silu(expandedDimensions(x32, axis: -1) * w1 + b1)
        return x32 * (w0 + MLXArray(normalizedTime) * timeSlope) + sum(hidden * w2, axis: -1) + b2
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        sum(forwardShapes(x), axis: -1)
    }
}

public final class NATMModule1202: Module {
    @ParameterInfo(key: "w0") public var w0: MLXArray
    @ParameterInfo(key: "w1") public var w1: MLXArray
    @ParameterInfo(key: "b1") public var b1: MLXArray
    @ParameterInfo(key: "w2") public var w2: MLXArray
    @ParameterInfo(key: "b2") public var b2: MLXArray
    @ParameterInfo(key: "bias") public var bias: MLXArray

    public let stepCount: Int
    public let featureCount: Int
    public let hiddenWidth: Int

    public init(stepCount: Int, featureCount: Int, hiddenWidth: Int = 16) {
        self.stepCount = stepCount
        self.featureCount = featureCount
        self.hiddenWidth = hiddenWidth
        let scale = Float(0.1 / Foundation.sqrt(Double(hiddenWidth)))
        _w0.wrappedValue = MLXArray.zeros([stepCount, featureCount], dtype: .float32)
        _w1.wrappedValue = MLXRandom.normal([stepCount, featureCount, hiddenWidth], dtype: .float32) * scale
        _b1.wrappedValue = MLXArray.zeros([stepCount, featureCount, hiddenWidth], dtype: .float32)
        _w2.wrappedValue = MLXRandom.normal([stepCount, featureCount, hiddenWidth], dtype: .float32) * scale
        _b2.wrappedValue = MLXArray.zeros([stepCount, featureCount], dtype: .float32)
        _bias.wrappedValue = MLXArray.zeros([1], dtype: .float32)
        super.init()
    }

    public func forwardContributions(_ x: MLXArray) -> MLXArray {
        let x32 = x.asType(.float32)
        let hidden = silu(expandedDimensions(x32, axis: -1) * w1 + b1)
        return x32 * w0 + sum(hidden * w2, axis: -1) + b2
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        bias + sum(forwardContributions(x), axes: [1, 2])
    }
}

public final class GATSMModule1202: Module {
    @ParameterInfo(key: "w0") public var w0: MLXArray
    @ParameterInfo(key: "w1") public var w1: MLXArray
    @ParameterInfo(key: "b1") public var b1: MLXArray
    @ParameterInfo(key: "w2") public var w2: MLXArray
    @ParameterInfo(key: "b2") public var b2: MLXArray
    @ParameterInfo(key: "gw") public var gw: MLXArray
    @ParameterInfo(key: "gb") public var gb: MLXArray
    @ParameterInfo(key: "bias") public var bias: MLXArray

    public let stepCount: Int
    public let featureCount: Int
    public let hiddenWidth: Int

    public init(stepCount: Int, featureCount: Int, hiddenWidth: Int = 16) {
        self.stepCount = stepCount
        self.featureCount = featureCount
        self.hiddenWidth = hiddenWidth
        let scale = Float(0.1 / Foundation.sqrt(Double(hiddenWidth)))
        _w0.wrappedValue = MLXArray.zeros([stepCount, featureCount], dtype: .float32)
        _w1.wrappedValue = MLXRandom.normal([stepCount, featureCount, hiddenWidth], dtype: .float32) * scale
        _b1.wrappedValue = MLXArray.zeros([stepCount, featureCount, hiddenWidth], dtype: .float32)
        _w2.wrappedValue = MLXRandom.normal([stepCount, featureCount, hiddenWidth], dtype: .float32) * scale
        _b2.wrappedValue = MLXArray.zeros([stepCount, featureCount], dtype: .float32)
        _gw.wrappedValue = MLXArray.zeros([stepCount, featureCount], dtype: .float32)
        _gb.wrappedValue = MLXArray.zeros([stepCount, featureCount], dtype: .float32)
        _bias.wrappedValue = MLXArray.zeros([1], dtype: .float32)
        super.init()
    }

    public func forwardDecomposition(_ x: MLXArray) -> (contributions: MLXArray, gates: MLXArray) {
        let x32 = x.asType(.float32)
        let hidden = silu(expandedDimensions(x32, axis: -1) * w1 + b1)
        let shapes = x32 * w0 + sum(hidden * w2, axis: -1) + b2
        let gates = sigmoid(x32 * gw + gb)
        return (gates * shapes, gates)
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (contributions, _) = forwardDecomposition(x)
        return bias + sum(contributions, axes: [1, 2])
    }
}

public enum SurvivalAdditive1202Engine: Sendable {
    public static func run(_ request: SurvivalExplainRequest1202) throws(BasaltError) -> SurvivalExplainReport1202 {
        try request.validate()
        let p = request.records[0].sequence?[0].count ?? request.records[0].features.count
        let labels = request.resolvedFeatureLabels(count: p)
        switch request.method {
        case .coxnam, .survnam:
            return try runSurvivalNAM(request, labels: labels).report
        case .natm, .gatsm:
            return try runTemporalNAM(request, labels: labels)
        case .ordshap:
            return try SurvivalAdditive1202CoreRunner.run(request)
        case .survfd, .survshapIQ:
            return try runSurvivalInteractions(request, labels: labels)
        }
    }
}

private struct SurvivalFitContext1202 {
    let request: SurvivalExplainRequest1202
    let labels: [String]
    let xArr: MLXArray
    let riskMat: MLXArray
    let eventVec: MLXArray
    let times: [Double]
    let events: [Int]
}

private struct TrainedSurvivalFit1202 {
    let report: SurvivalExplainReport1202
    let targetShapes: [Double]
    let meanShapes: [Double]
    let etas: [Double]
}

extension SurvivalAdditive1202Engine {
    private static func makeSurvivalContext(
        _ request: SurvivalExplainRequest1202,
        labels: [String]
    ) -> SurvivalFitContext1202 {
        let n = request.records.count
        let p = labels.count
        var means = Array(repeating: 0.0, count: p)
        for rec in request.records {
            for j in 0 ..< p { means[j] += rec.features[j] }
        }
        for j in 0 ..< p { means[j] /= Double(n) }
        let vars = (0 ..< p).map { j in
            request.records.reduce(0.0) { $0 + ($1.features[j] - means[j]) * ($1.features[j] - means[j]) }
        }
        let stds = vars.map { max(Foundation.sqrt($0 / Double(n)), 1e-6) }
        let flat: [Float] = request.records.flatMap { rec in
            (0 ..< p).map { Float((rec.features[$0] - means[$0]) / stds[$0]) }
        }
        let times = request.records.map { $0.time ?? 0.0 }
        let events = request.records.map { $0.event ?? 0 }
        var rFlat = Array(repeating: Float(0), count: n * n)
        for i in 0 ..< n {
            for j in 0 ..< n where times[j] >= times[i] { rFlat[i * n + j] = 1.0 }
        }
        return SurvivalFitContext1202(
            request: request, labels: labels,
            xArr: MLXArray(flat).reshaped([n, p]),
            riskMat: MLXArray(rFlat).reshaped([n, n]),
            eventVec: MLXArray(events.map(Float.init)),
            times: times, events: events
        )
    }

    private static func mlxCoxNLL(eta: MLXArray, riskMatrix: MLXArray, eventMask: MLXArray) -> MLXArray {
        let etaRow = expandedDimensions(eta, axis: 0)
        let maskedEta = MLX.where(riskMatrix .> MLXArray(Float(0.5)), etaRow, MLXArray(Float(-1e30)))
        let logRisk = MLX.logSumExp(maskedEta, axis: -1)
        let denom = maximum(sum(eventMask), MLXArray(Float(1)))
        return -sum(eventMask * (eta - logRisk)) / denom
    }

    private static func runSurvivalNAM(
        _ request: SurvivalExplainRequest1202,
        labels: [String]
    ) throws(BasaltError) -> TrainedSurvivalFit1202 {
        let ctx = makeSurvivalContext(request, labels: labels)
        let cfg = request.trainConfig
        let p = labels.count
        if request.method == .survnam {
            let model = withRandomState(MLXRandom.RandomState(seed: cfg.seed)) {
                SurvNAMModule1202(featureCount: p, hiddenWidth: cfg.hiddenWidth)
            }
            let losses = try trainSurvivalModule(model, ctx: ctx, cfg: cfg) { mod, x in mod(x) }
            let shapeArr = model.forwardShapes(ctx.xArr)
            let zeroShapes = model.forwardShapes(MLXArray.zeros([1, p], dtype: .float32))
            eval(shapeArr, zeroShapes)
            return try finalizeSurvivalFit(ctx: ctx, shapeArr: shapeArr, zeroShapes: zeroShapes, losses: losses)
        }
        let model = withRandomState(MLXRandom.RandomState(seed: cfg.seed)) {
            CoxNAMModule1202(featureCount: p, hiddenWidth: cfg.hiddenWidth)
        }
        let losses = try trainSurvivalModule(model, ctx: ctx, cfg: cfg) { mod, x in mod(x) }
        let shapeArr = model.forwardShapes(ctx.xArr)
        let zeroShapes = model.forwardShapes(MLXArray.zeros([1, p], dtype: .float32))
        eval(shapeArr, zeroShapes)
        return try finalizeSurvivalFit(ctx: ctx, shapeArr: shapeArr, zeroShapes: zeroShapes, losses: losses)
    }

    private static func trainSurvivalModule<M: Module>(
        _ model: M,
        ctx: SurvivalFitContext1202,
        cfg: SurvivalTrainConfig1202,
        forward: @escaping (M, MLXArray) -> MLXArray
    ) throws(BasaltError) -> [Double] {
        eval(model)
        let optimizer = AdamW(learningRate: Float(cfg.learningRate), weightDecay: Float(cfg.l2Penalty))
        let stepFn = valueAndGrad(model: model) { mod, arrays in
            [mlxCoxNLL(eta: forward(mod, arrays[0]), riskMatrix: arrays[1], eventMask: arrays[2])]
        }
        var losses: [Double] = []
        losses.reserveCapacity(cfg.epochs)
        for step in 0 ..< cfg.epochs {
            if Task.isCancelled { throw .cancelled }
            let (vals, grads) = stepFn(model, [ctx.xArr, ctx.riskMat, ctx.eventVec])
            let (clipped, _) = clipGradNorm(gradients: grads, maxNorm: Float(5.0))
            optimizer.update(model: model, gradients: clipped)
            eval(model, optimizer, vals)
            let scalar = Double(vals[0].item(Float.self))
            guard scalar.isFinite else {
                throw .inferenceError("\(ctx.request.method.rawValue) loss became non-finite at epoch \(step)")
            }
            losses.append(scalar)
        }
        return losses
    }

    private static func finalizeSurvivalFit(
        ctx: SurvivalFitContext1202,
        shapeArr: MLXArray,
        zeroShapes: MLXArray,
        losses: [Double]
    ) throws(BasaltError) -> TrainedSurvivalFit1202 {
        let shapeMatrix = shapeArr.asArray(Float.self).map(Double.init)
        let meanShapes = zeroShapes.asArray(Float.self).map(Double.init)
        let n = ctx.times.count
        let p = ctx.labels.count
        var etas = Array(repeating: 0.0, count: n)
        for i in 0 ..< n {
            var acc = 0.0
            for j in 0 ..< p { acc += shapeMatrix[i * p + j] }
            etas[i] = acc
        }
        let cox = try CoxSurvivalMath1202.partialLogLikelihood(
            times: ctx.times.span, events: ctx.events.span, eta: etas.span
        )
        let breslow = try BreslowBaseline1202(times: ctx.times.span, events: ctx.events.span, eta: etas.span)
        let grid = ctx.request.timeGrid ?? breslow.eventTimes
        let targetIdx = ctx.request.targetIndex
        let targetEta = etas[targetIdx]
        var targetShapes = Array(repeating: 0.0, count: p)
        var shapes: [AdditiveShapeSummary1202] = []
        for j in 0 ..< p {
            targetShapes[j] = shapeMatrix[targetIdx * p + j]
            let meanF = (0 ..< n).reduce(0.0) { $0 + shapeMatrix[$1 * p + j] } / Double(n)
            let meanAbs = (0 ..< n).reduce(0.0) { $0 + abs(shapeMatrix[$1 * p + j] - meanF) } / Double(n)
            shapes.append(AdditiveShapeSummary1202(
                featureIndex: j, featureLabel: ctx.labels[j],
                contribution: targetShapes[j] - meanF,
                meanAbsContribution: meanAbs
            ))
        }
        var report = SurvivalExplainReport1202(
            method: ctx.request.method, recordCount: n, featureCount: p, featureLabels: ctx.labels
        )
        report.cIndex = CoxSurvivalMath1202.harrellCIndex(
            times: ctx.times.span, events: ctx.events.span, riskScores: etas.span
        )
        report.partialLogLikelihood = cox.logLikelihood
        report.lossHistory = losses
        report.predictedScore = targetEta
        report.survivalCurve = breslow.survivalCurve(times: grid.span, eta: targetEta)
        report.additiveShapes = shapes
        return TrainedSurvivalFit1202(report: report, targetShapes: targetShapes, meanShapes: meanShapes, etas: etas)
    }
}

extension SurvivalAdditive1202Engine {
    private static func runSurvivalInteractions(
        _ request: SurvivalExplainRequest1202,
        labels: [String]
    ) throws(BasaltError) -> SurvivalExplainReport1202 {
        var fitReq = request
        fitReq.method = .survnam
        let fit = try runSurvivalNAM(fitReq, labels: labels)
        let times = request.records.map { $0.time ?? 0.0 }
        let events = request.records.map { $0.event ?? 0 }
        let breslow = try BreslowBaseline1202(times: times.span, events: events.span, eta: fit.etas.span)
        let grid = request.timeGrid ?? Array(breslow.eventTimes.prefix(min(8, breslow.eventTimes.count)))
        let p = labels.count
        let targetShapes = fit.targetShapes
        let meanShapes = fit.meanShapes
        let game = ClosureSurvivalGame1202(featureCount: p, times: grid) { mask in
            let eta = (0 ..< p).reduce(0.0) { $0 + (mask.contains($1) ? targetShapes[$1] : meanShapes[$1]) }
            return grid.map { breslow.survivalProbability(at: $0, eta: eta) }
        }
        let horizons = try SurvSHAPIQSolver1202.explain(
            game: game, order: request.order, index: request.index, budget: request.budget, seed: request.seed
        )
        var report = fit.report
        report.method = request.method
        report.survSHAPIQ = horizons
        report.survFD = try SurvFDSolver1202.decompose(featureLabels: labels, horizons: horizons)
        return report
    }
}

extension SurvivalAdditive1202Engine {
    private static func runTemporalNAM(
        _ request: SurvivalExplainRequest1202,
        labels: [String]
    ) throws(BasaltError) -> SurvivalExplainReport1202 {
        let sequences = request.records.map { $0.sequence ?? [$0.features] }
        let n = sequences.count
        let steps = sequences[0].count
        let p = labels.count
        let xArr = MLXArray(sequences.flatMap { $0.flatMap { $0.map(Float.init) } }).reshaped([n, steps, p])
        let yArr = MLXArray(request.records.map { Float($0.target ?? ($0.time ?? 0.0)) })
        let cfg = request.trainConfig
        let targetX = xArr[request.targetIndex ..< (request.targetIndex + 1)]
        if request.method == .gatsm {
            let model = withRandomState(MLXRandom.RandomState(seed: cfg.seed)) {
                GATSMModule1202(stepCount: steps, featureCount: p, hiddenWidth: cfg.hiddenWidth)
            }
            let losses = try trainTemporalModule(model, xArr: xArr, yArr: yArr, cfg: cfg) { mod, x in mod(x) }
            let pred = model(targetX)
            let (contrib, gates) = model.forwardDecomposition(targetX)
            eval(pred, contrib, gates)
            return buildTemporalReport(
                TemporalEvalOutput1202(
                    method: .gatsm, steps: steps, labels: labels,
                    predicted: Double(pred[0].item(Float.self)),
                    contribVals: contrib.asArray(Float.self).map(Double.init),
                    gateVals: gates.asArray(Float.self).map(Double.init),
                    losses: losses, recordCount: n
                )
            )
        }
        let model = withRandomState(MLXRandom.RandomState(seed: cfg.seed)) {
            NATMModule1202(stepCount: steps, featureCount: p, hiddenWidth: cfg.hiddenWidth)
        }
        let losses = try trainTemporalModule(model, xArr: xArr, yArr: yArr, cfg: cfg) { mod, x in mod(x) }
        let pred = model(targetX)
        let contrib = model.forwardContributions(targetX)
        eval(pred, contrib)
        return buildTemporalReport(
            TemporalEvalOutput1202(
                method: .natm, steps: steps, labels: labels,
                predicted: Double(pred[0].item(Float.self)),
                contribVals: contrib.asArray(Float.self).map(Double.init),
                gateVals: nil, losses: losses, recordCount: n
            )
        )
    }

    private struct TemporalEvalOutput1202 {
        let method: SurvivalExplainMethod1202
        let steps: Int
        let labels: [String]
        let predicted: Double
        let contribVals: [Double]
        let gateVals: [Double]?
        let losses: [Double]
        let recordCount: Int
    }

    private static func trainTemporalModule<M: Module>(
        _ model: M,
        xArr: MLXArray,
        yArr: MLXArray,
        cfg: SurvivalTrainConfig1202,
        forward: @escaping (M, MLXArray) -> MLXArray
    ) throws(BasaltError) -> [Double] {
        eval(model)
        let optimizer = AdamW(learningRate: Float(cfg.learningRate), weightDecay: Float(cfg.l2Penalty))
        let stepFn = valueAndGrad(model: model) { mod, arrays in
            [mean(square(forward(mod, arrays[0]) - arrays[1]))]
        }
        var losses: [Double] = []
        losses.reserveCapacity(cfg.epochs)
        for step in 0 ..< cfg.epochs {
            if Task.isCancelled { throw .cancelled }
            let (vals, grads) = stepFn(model, [xArr, yArr])
            optimizer.update(model: model, gradients: grads)
            eval(model, optimizer, vals)
            let scalar = Double(vals[0].item(Float.self))
            guard scalar.isFinite else {
                throw .inferenceError("temporal NAM loss became non-finite at epoch \(step)")
            }
            losses.append(scalar)
        }
        return losses
    }

    private static func buildTemporalReport(_ out: TemporalEvalOutput1202) -> SurvivalExplainReport1202 {
        let p = out.labels.count
        var shapes: [AdditiveShapeSummary1202] = []
        for j in 0 ..< p {
            let lagVals = (0 ..< out.steps).map { out.contribVals[$0 * p + j] }
            let total = lagVals.reduce(0.0, +)
            let meanGate = out.gateVals.map { gv in
                (0 ..< out.steps).reduce(0.0) { $0 + gv[$1 * p + j] } / Double(out.steps)
            }
            shapes.append(AdditiveShapeSummary1202(
                featureIndex: j, featureLabel: out.labels[j],
                contribution: total, meanAbsContribution: abs(total),
                gateWeight: meanGate, lagContributions: lagVals
            ))
        }
        var report = SurvivalExplainReport1202(
            method: out.method, recordCount: out.recordCount, featureCount: p, featureLabels: out.labels
        )
        report.predictedScore = out.predicted
        report.lossHistory = out.losses
        report.additiveShapes = shapes
        return report
    }
}

extension MLXInferenceEngine {
    public func explainSurvival(_ request: SurvivalExplainRequest1202) async throws(BasaltError) -> SurvivalExplainReport1202 {
        try SurvivalAdditive1202Engine.run(request)
    }
}
