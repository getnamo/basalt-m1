import BasaltCore
import Foundation

public enum Additive1203Runner: Sendable {
    public static func defaultEncoder(pretty: Bool = false) -> JSONEncoder {
        let encoder = JSONEncoder()
        encoder.outputFormatting = pretty ? [.prettyPrinted, .sortedKeys] : [.sortedKeys]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(
            positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan"
        )
        return encoder
    }

    public static func decodeAndRun(from data: Data) throws(BasaltError) -> AdditiveReport1203 {
        try run(try decodeRequest(from: data))
    }

    public static func decodeAndFit(from data: Data) throws(BasaltError) -> AdditiveReport1203 {
        let request = try decodeRequest(from: data)
        guard let dataset = request.dataset else {
            throw .invalidRequestStructure(details: "additive: fit requires dataset")
        }
        return try fit(AdditiveFitRequest1203(method: request.method, dataset: dataset, config: request.config, querySamples: request.querySamples))
    }

    public static func decodeAndPredict(from data: Data) throws(BasaltError) -> AdditiveReport1203 {
        let request = try decodeRequest(from: data)
        guard let model = request.fittedModel else {
            throw .invalidRequestStructure(details: "additive: predict requires fittedModel")
        }
        guard let queries = request.querySamples, !queries.isEmpty else {
            throw .invalidRequestStructure(details: "additive: predict requires non-empty querySamples")
        }
        return try predict(model: model, samples: queries, zScore: request.config.zScore)
    }

    public static func decodeAndInspect(from data: Data) throws(BasaltError) -> AdditiveReport1203 {
        let request = try decodeRequest(from: data)
        guard let model = request.fittedModel else {
            throw .invalidRequestStructure(details: "additive: inspect requires fittedModel")
        }
        return try inspect(model: model)
    }

    public static func run(_ request: AdditiveDispatchRequest1203) throws(BasaltError) -> AdditiveReport1203 {
        switch request.action {
        case .fit:
            guard let dataset = request.dataset else {
                throw .invalidRequestStructure(details: "additive: fit requires dataset")
            }
            return try fit(AdditiveFitRequest1203(method: request.method, dataset: dataset, config: request.config, querySamples: request.querySamples))
        case .predict:
            guard let model = request.fittedModel else {
                throw .invalidRequestStructure(details: "additive: predict requires fittedModel")
            }
            guard let queries = request.querySamples, !queries.isEmpty else {
                throw .invalidRequestStructure(details: "additive: predict requires non-empty querySamples")
            }
            return try predict(model: model, samples: queries, zScore: request.config.zScore)
        case .inspect:
            guard let model = request.fittedModel else {
                throw .invalidRequestStructure(details: "additive: inspect requires fittedModel")
            }
            return try inspect(model: model)
        }
    }

    public static func fit(
        method: AdditiveMethod1203, dataset: AdditiveDataset1203,
        config: AdditiveConfig1203 = AdditiveConfig1203(), querySamples: [[Double]]? = nil
    ) throws(BasaltError) -> AdditiveReport1203 {
        try fit(AdditiveFitRequest1203(method: method, dataset: dataset, config: config, querySamples: querySamples))
    }

    public static func fit(_ request: AdditiveFitRequest1203) throws(BasaltError) -> AdditiveReport1203 {
        try AdditiveInputValidator1203.validateDataset(request.dataset)
        try AdditiveInputValidator1203.validateConfig(request.config)
        if let queries = request.querySamples {
            try AdditiveInputValidator1203.validateQuerySamples(queries, featureCount: request.dataset.samples[0].count)
        }
        switch request.method.family {
        case .splineSparse: return try SplineGAMCore.fit(request)
        case .boosted: return try BoostedEBMCore.fit(request)
        case .distributional: return try DistributionalGAMCore.fit(request)
        }
    }

    public static func predict(
        model: AdditiveFittedModel1203, samples: [[Double]], zScore: Double? = nil
    ) throws(BasaltError) -> AdditiveReport1203 {
        try AdditiveInputValidator1203.validateFittedModel(model)
        try AdditiveInputValidator1203.validateQuerySamples(samples, featureCount: model.featureNames.count)
        let resolvedZ = zScore ?? model.zScore
        guard resolvedZ.isFinite, resolvedZ > 0.0 else {
            throw .invalidRequestStructure(details: "additive: zScore must be finite and positive")
        }
        let predictions: [AdditivePrediction1203]
        switch model.method.family {
        case .splineSparse: predictions = try SplineGAMCore.predict(model: model, samples: samples)
        case .boosted: predictions = try BoostedEBMCore.predict(model: model, samples: samples)
        case .distributional: predictions = try DistributionalGAMCore.predict(model: model, samples: samples, zScore: resolvedZ)
        }
        return AdditiveReport1203(action: .predict, sampleCount: samples.count, predictions: predictions, model: model, includeModel: false)
    }

    public static func inspect(model: AdditiveFittedModel1203) throws(BasaltError) -> AdditiveReport1203 {
        try AdditiveInputValidator1203.validateFittedModel(model)
        return AdditiveReport1203(action: .inspect, sampleCount: 0, predictions: [], model: model, includeModel: false)
    }

    private static func decodeRequest(from data: Data) throws(BasaltError) -> AdditiveDispatchRequest1203 {
        guard data.count <= AdditiveLimits1203.maxPayloadBytes else {
            throw .invalidRequestStructure(details: "additive: payload exceeds \(AdditiveLimits1203.maxPayloadBytes) bytes")
        }
        try ProbabilisticCircuitSpec.rejectDuplicateJSONKeys(in: data, prefix: "additive")
        do {
            return try JSONDecoder().decode(AdditiveDispatchRequest1203.self, from: data)
        } catch {
            throw .invalidRequestStructure(details: "additive: invalid JSON request: \(error.localizedDescription)")
        }
    }
}

enum AdditiveInputValidator1203: Sendable {
    static func validateDataset(_ dataset: AdditiveDataset1203) throws(BasaltError) {
        guard !dataset.samples.isEmpty, dataset.samples.count <= AdditiveLimits1203.maxSamples else {
            throw .invalidRequestStructure(details: "additive: sample count must be in 1...\(AdditiveLimits1203.maxSamples)")
        }
        guard dataset.samples.count == dataset.targets.count else {
            throw .invalidRequestStructure(details: "additive: samples count must equal targets count")
        }
        let d = dataset.samples[0].count
        guard (1 ... AdditiveLimits1203.maxFeatures).contains(d) else {
            throw .invalidRequestStructure(details: "additive: feature count must be in 1...\(AdditiveLimits1203.maxFeatures)")
        }
        if let names = dataset.featureNames {
            guard names.count == d else {
                throw .invalidRequestStructure(details: "additive: featureNames count must match feature count")
            }
            for name in names where name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                throw .invalidRequestStructure(details: "additive: featureNames cannot contain blank strings")
            }
        }
        for (idx, row) in dataset.samples.enumerated() {
            guard row.count == d, row.allSatisfy({ $0.isFinite }) else {
                throw .invalidRequestStructure(details: "additive: sample row \(idx) is ragged or non-finite")
            }
        }
        guard dataset.targets.allSatisfy({ $0.isFinite }) else {
            throw .invalidRequestStructure(details: "additive: targets must be finite")
        }
    }

    static func validateConfig(_ config: AdditiveConfig1203) throws(BasaltError) {
        guard (1 ... 3).contains(config.splineDegree),
              (4 ... AdditiveLimits1203.maxBasisKnots).contains(config.knotCount),
              (1 ... AdditiveLimits1203.maxIterations).contains(config.maxIterations),
              (2 ... AdditiveLimits1203.maxBins).contains(config.maxBins),
              (1 ... AdditiveLimits1203.maxBoostingRounds).contains(config.boostingRounds),
              (0 ... AdditiveLimits1203.maxInteractions).contains(config.maxInteractions),
              (2 ... AdditiveLimits1203.maxHiddenWidth).contains(config.hiddenWidth) else {
            throw .invalidRequestStructure(details: "additive: integer hyperparameter out of valid bounds")
        }
        if let lambda = config.lambda {
            guard lambda.isFinite, lambda >= 0.0 else {
                throw .invalidRequestStructure(details: "additive: lambda must be finite and >= 0")
            }
        }
        guard config.sparsityLambda.isFinite, config.sparsityLambda >= 0.0,
              config.learningRate.isFinite, config.learningRate > 0.0, config.learningRate <= 2.0,
              config.lengthscale.isFinite, config.lengthscale > 0.0,
              config.noiseVariance.isFinite, config.noiseVariance > 0.0,
              config.priorPrecision.isFinite, config.priorPrecision > 0.0,
              config.zScore.isFinite, config.zScore > 0.0 else {
            throw .invalidRequestStructure(details: "additive: numeric hyperparameter is invalid or non-finite")
        }
    }

    static func validateQuerySamples(_ queries: [[Double]], featureCount d: Int) throws(BasaltError) {
        guard !queries.isEmpty, queries.count <= AdditiveLimits1203.maxSamples else {
            throw .invalidRequestStructure(details: "additive: querySamples count must be in 1...\(AdditiveLimits1203.maxSamples)")
        }
        for (idx, row) in queries.enumerated() {
            guard row.count == d, row.allSatisfy({ $0.isFinite }) else {
                throw .invalidRequestStructure(details: "additive: query row \(idx) has wrong width or non-finite value")
            }
        }
    }

    static func validateFittedModel(_ model: AdditiveFittedModel1203) throws(BasaltError) {
        let d = model.featureNames.count
        guard (1 ... AdditiveLimits1203.maxFeatures).contains(d),
              model.featureMins.count == d, model.featureMaxs.count == d,
              model.featureMins.allSatisfy({ $0.isFinite }), model.featureMaxs.allSatisfy({ $0.isFinite }),
              model.intercept.isFinite, model.zScore.isFinite, model.zScore > 0.0 else {
            throw .invalidRequestStructure(details: "additive: fittedModel metadata is malformed")
        }
        try validateRepresentation(model.representation, method: model.method, featureCount: d)
    }

    private static func validateRepresentation(_ rep: AdditiveModelRepresentation1203, method: AdditiveMethod1203, featureCount d: Int) throws(BasaltError) {
        switch rep {
        case .spline(let comps):
            guard method == .spline || method == .spam || method == .hdam, comps.count == d else {
                throw .invalidRequestStructure(details: "additive: splineComponents mismatch")
            }
        case .kernel(let comps):
            guard method == .cosso, comps.count == d else {
                throw .invalidRequestStructure(details: "additive: kernelComponents mismatch")
            }
        case .boosted(let mains, let pairs):
            guard method == .ebm || method == .ga2m, mains.count == d else {
                throw .invalidRequestStructure(details: "additive: boostedMains mismatch")
            }
            for pair in pairs where pair.firstFeature < 0 || pair.secondFeature <= pair.firstFeature || pair.secondFeature >= d {
                throw .invalidRequestStructure(details: "additive: boostedPairs index out of bounds")
            }
        case .gp, .gamboostLSS, .nam:
            try validateDistributionalRep(rep, method: method, featureCount: d)
        }
    }

    private static func validateDistributionalRep(_ rep: AdditiveModelRepresentation1203, method: AdditiveMethod1203, featureCount d: Int) throws(BasaltError) {
        switch (method, rep) {
        case (.oak, .gp(let gp)), (.additiveGP, .gp(let gp)), (.skimFA, .gp(let gp)):
            guard !gp.inducingX.isEmpty, gp.means.count == d, gp.scales.count == d, gp.featureStates.count == d,
                  gp.alpha.count == gp.inducingX.count, gp.choleskyL.count == gp.inducingX.count * gp.inducingX.count else {
                throw .invalidRequestStructure(details: "additive: gpModel is malformed")
            }
        case (.gamboostLSS, .gamboostLSS(let mu, let sig, let logSigInt)):
            guard mu.count == d, sig.count == d, logSigInt.isFinite else {
                throw .invalidRequestStructure(details: "additive: gamboostLSS components are malformed")
            }
        case (.namLSS, .nam(let nam)), (.laNAM, .nam(let nam)):
            guard nam.means.count == d, nam.scales.count == d, nam.featureNets.count == d else {
                throw .invalidRequestStructure(details: "additive: namModel is malformed")
            }
        default:
            throw .invalidRequestStructure(details: "additive: representation does not match method \(method.rawValue)")
        }
    }
}

enum AdditiveMath1203: Sendable {
    struct StandardizedColumns: Sendable {
        let z: [[Double]]; let means: [Double]; let scales: [Double]; let mins: [Double]; let maxs: [Double]
    }

    static func mean(_ values: [Double]) -> Double {
        guard !values.isEmpty else { return 0.0 }
        return values.reduce(0.0, +) / Double(values.count)
    }

    static func variance(_ values: [Double], mean mu: Double) -> Double {
        guard !values.isEmpty else { return 0.0 }
        return values.reduce(0.0) { $0 + ($1 - mu) * ($1 - mu) } / Double(values.count)
    }

    static func dot(_ a: [Double], _ b: [Double]) -> Double {
        var acc = 0.0
        for i in 0 ..< min(a.count, b.count) { acc += a[i] * b[i] }
        return acc
    }

    static func columnRanges(_ samples: [[Double]]) -> (mins: [Double], maxs: [Double]) {
        let d = samples[0].count
        var mins = Array(repeating: Double.infinity, count: d)
        var maxs = Array(repeating: -Double.infinity, count: d)
        for row in samples {
            for j in 0 ..< d { mins[j] = min(mins[j], row[j]); maxs[j] = max(maxs[j], row[j]) }
        }
        return (mins, maxs)
    }

    static func standardize(_ samples: [[Double]]) -> StandardizedColumns {
        let (n, d) = (samples.count, samples[0].count)
        let (mins, maxs) = columnRanges(samples)
        var means = Array(repeating: 0.0, count: d)
        for row in samples { for j in 0 ..< d { means[j] += row[j] / Double(n) } }
        var scales = Array(repeating: 0.0, count: d)
        for row in samples {
            for j in 0 ..< d { let diff = row[j] - means[j]; scales[j] += diff * diff }
        }
        for j in 0 ..< d {
            let sd = Foundation.sqrt(scales[j] / Double(n))
            scales[j] = sd > 1e-9 ? sd : 1.0
        }
        let z = samples.map { row in (0 ..< d).map { (row[$0] - means[$0]) / scales[$0] } }
        return StandardizedColumns(z: z, means: means, scales: scales, mins: mins, maxs: maxs)
    }

    static func featureGrid(min lo: Double, max hi: Double, points: Int = 11) -> [Double] {
        let span = hi - lo
        if span <= 1e-12 {
            return (0 ..< points).map { lo - 0.5 + Double($0) / Double(max(1, points - 1)) }
        }
        return (0 ..< points).map { lo + span * Double($0) / Double(max(1, points - 1)) }
    }

    static func choleskyFactorize(_ matrix: [Double], dim n: Int, ridge: Double = 0.0) -> [Double]? {
        var l = Array(repeating: 0.0, count: n * n)
        for i in 0 ..< n {
            for j in 0 ... i {
                var sum = matrix[i * n + j] + (i == j ? ridge : 0.0)
                for k in 0 ..< j { sum -= l[i * n + k] * l[j * n + k] }
                if i == j {
                    guard sum > 0.0, sum.isFinite else { return nil }
                    l[i * n + i] = Foundation.sqrt(sum)
                } else {
                    l[i * n + j] = sum / l[j * n + j]
                }
            }
        }
        return l
    }

    static func choleskySolveLower(lower l: [Double], dim n: Int, rhs b: [Double]) -> [Double] {
        var y = Array(repeating: 0.0, count: n)
        for i in 0 ..< n {
            var sum = b[i]
            for k in 0 ..< i { sum -= l[i * n + k] * y[k] }
            y[i] = sum / l[i * n + i]
        }
        return y
    }

    static func choleskySolve(lower l: [Double], dim n: Int, rhs b: [Double]) -> [Double] {
        let y = choleskySolveLower(lower: l, dim: n, rhs: b)
        var x = Array(repeating: 0.0, count: n)
        for i in stride(from: n - 1, through: 0, by: -1) {
            var sum = y[i]
            for k in (i + 1) ..< n { sum -= l[k * n + i] * x[k] }
            x[i] = sum / l[i * n + i]
        }
        return x
    }

    static func choleskyInverse(lower l: [Double], dim n: Int) -> [Double] {
        var inv = Array(repeating: 0.0, count: n * n)
        for col in 0 ..< n {
            var e = Array(repeating: 0.0, count: n)
            e[col] = 1.0
            let x = choleskySolve(lower: l, dim: n, rhs: e)
            for row in 0 ..< n { inv[row * n + col] = x[row] }
        }
        return inv
    }

    static func solveSPD(matrix: [Double], dim: Int, rhs: [Double], initialRidge: Double = 1e-8) throws(BasaltError) -> (solution: [Double], lower: [Double], ridge: Double) {
        for mult in [1.0, 1e2, 1e4, 1e6, 1e8] {
            let r = max(1e-12, initialRidge) * mult
            if let l = choleskyFactorize(matrix, dim: dim, ridge: r) {
                let sol = choleskySolve(lower: l, dim: dim, rhs: rhs)
                if sol.allSatisfy({ $0.isFinite }) { return (sol, l, r) }
            }
        }
        throw .inferenceError("additive: SPD linear solve failed due to singular matrix")
    }

    static func computeTrainMetrics(targets: [Double], predictions: [Double]) -> (mse: Double, r2: Double) {
        let yVar = variance(targets, mean: mean(targets))
        var sse = 0.0
        for i in 0 ..< targets.count { let err = targets[i] - predictions[i]; sse += err * err }
        let mse = sse / Double(max(1, targets.count))
        let r2 = yVar > 1e-15 ? max(-10.0, 1.0 - mse / yVar) : (mse <= 1e-12 ? 1.0 : 0.0)
        return (mse, r2)
    }

    static func gaussianNLL(targets: [Double], predictions: [AdditivePrediction1203]) -> Double {
        var total = 0.0
        for i in 0 ..< targets.count {
            let sd = max(1e-6, predictions[i].stdDev ?? 1.0)
            let z = (targets[i] - predictions[i].mean) / sd
            total += 0.5 * Foundation.log(2.0 * Double.pi * sd * sd) + 0.5 * z * z
        }
        return total / Double(max(1, targets.count))
    }

    static func empiricalCoverage(targets: [Double], predictions: [AdditivePrediction1203]) -> Double? {
        var covered = 0
        var count = 0
        for i in 0 ..< min(targets.count, predictions.count) {
            if let lo = predictions[i].lowerBound, let hi = predictions[i].upperBound {
                count += 1
                if targets[i] >= lo && targets[i] <= hi { covered += 1 }
            }
        }
        return count > 0 ? Double(covered) / Double(count) : nil
    }
}

enum AdditiveReportBuilder1203: Sendable {
    struct ScalarFitMeta: Sendable {
        let intercept: Double
        let activeFlags: [Bool]
        let representation: AdditiveModelRepresentation1203
        let stats: AdditiveDiagnostics1203
    }

    static func buildScalarAdditiveReport(
        request: AdditiveFitRequest1203, meta: ScalarFitMeta, evalFeature: (Int, Double) -> Double
    ) -> AdditiveReport1203 {
        let samples = request.dataset.samples
        let names = request.dataset.resolvedFeatureNames()
        let (mins, maxs) = AdditiveMath1203.columnRanges(samples)
        let vars: [Double] = (0 ..< names.count).map { j in
            let vals = samples.map { evalFeature(j, $0[j]) }
            return AdditiveMath1203.variance(vals, mean: AdditiveMath1203.mean(vals))
        }
        let totalVar = max(1e-12, vars.reduce(0.0, +))
        let summaries = (0 ..< names.count).map { j -> AdditiveFeatureSummary1203 in
            let grid = AdditiveMath1203.featureGrid(min: mins[j], max: maxs[j])
            return AdditiveFeatureSummary1203(AdditiveFeatureSummary1203.Raw(
                featureIndex: j, featureName: names[j], importance: Foundation.sqrt(vars[j]),
                varianceShare: vars[j] / totalVar, selected: meta.activeFlags[j],
                sampleGrid: grid, shapeValues: grid.map { evalFeature(j, $0) }, stdValues: nil
            ))
        }
        let trainPreds = samples.map { row in meta.intercept + (0 ..< names.count).reduce(0.0) { $0 + evalFeature($1, row[$1]) } }
        let metrics = AdditiveMath1203.computeTrainMetrics(targets: request.dataset.targets, predictions: trainPreds)
        var diagRaw = AdditiveDiagnostics1203.Raw(trainMSE: metrics.mse, trainR2: metrics.r2, activeFeatureCount: meta.activeFlags.filter { $0 }.count)
        diagRaw.selectedLambda = meta.stats.selectedLambda; diagRaw.gcvScore = meta.stats.gcvScore
        diagRaw.remlScore = meta.stats.remlScore; diagRaw.effectiveDegreesOfFreedom = meta.stats.effectiveDegreesOfFreedom
        diagRaw.iterationsUsed = meta.stats.iterationsUsed
        let model = AdditiveFittedModel1203(AdditiveFittedModel1203.Raw(
            method: request.method, featureNames: names, featureMins: mins, featureMaxs: maxs,
            intercept: meta.intercept, zScore: request.config.zScore, representation: meta.representation,
            featureSummaries: summaries, interactions: [], diagnostics: AdditiveDiagnostics1203(diagRaw)
        ))
        let preds = (request.querySamples ?? samples).map { row in
            AdditivePrediction1203(mean: meta.intercept + (0 ..< names.count).reduce(0.0) { $0 + evalFeature($1, row[$1]) })
        }
        return AdditiveReport1203(action: .fit, sampleCount: samples.count, predictions: preds, model: model)
    }

    static func buildDistributionalReport(
        request: AdditiveFitRequest1203, model: AdditiveFittedModel1203,
        trainPreds: [Double], trainOutputs: [AdditivePrediction1203], orthoErr: Double? = nil, iterations: Int
    ) throws(BasaltError) -> AdditiveReport1203 {
        let metrics = AdditiveMath1203.computeTrainMetrics(targets: request.dataset.targets, predictions: trainPreds)
        var diagRaw = AdditiveDiagnostics1203.Raw(trainMSE: metrics.mse, trainR2: metrics.r2, activeFeatureCount: model.featureSummaries.filter(\.selected).count)
        diagRaw.selectedLambda = model.diagnostics.selectedLambda; diagRaw.maxKernelOrthogonalityError = orthoErr
        diagRaw.nll = AdditiveMath1203.gaussianNLL(targets: request.dataset.targets, predictions: trainOutputs)
        diagRaw.empiricalCoverage = AdditiveMath1203.empiricalCoverage(targets: request.dataset.targets, predictions: trainOutputs)
        diagRaw.iterationsUsed = iterations
        let finalModel = AdditiveFittedModel1203(AdditiveFittedModel1203.Raw(
            method: model.method, featureNames: model.featureNames, featureMins: model.featureMins, featureMaxs: model.featureMaxs,
            intercept: model.intercept, zScore: model.zScore, representation: model.representation,
            featureSummaries: model.featureSummaries, interactions: model.interactions, diagnostics: AdditiveDiagnostics1203(diagRaw)
        ))
        let preds: [AdditivePrediction1203]
        if let querySamples = request.querySamples {
            preds = try DistributionalGAMCore.predict(model: finalModel, samples: querySamples, zScore: request.config.zScore)
        } else {
            preds = trainOutputs
        }
        return AdditiveReport1203(action: .fit, sampleCount: request.dataset.samples.count, predictions: preds, model: finalModel)
    }
}
