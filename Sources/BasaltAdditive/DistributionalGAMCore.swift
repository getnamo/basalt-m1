import BasaltCore
import Foundation

public enum DistributionalGAMCore: Sendable {
    public static func oakKernelComponentValue(trainingColumn: [Double], lengthscale: Double, x: Double, y: Double) -> Double {
        let m = trainingColumn.count
        guard m > 0, lengthscale > 0.0 else { return 0.0 }
        let mu = AdditiveMath1203.mean(trainingColumn)
        let sd = max(1e-9, Foundation.sqrt(AdditiveMath1203.variance(trainingColumn, mean: mu)))
        let zCol = trainingColumn.map { ($0 - mu) / sd }
        let (zx, zy) = ((x - mu) / sd, (y - mu) / sd)
        var (mx, my, total) = (0.0, 0.0, 0.0)
        for a in zCol {
            mx += rbf1D(zx, a, lengthscale: lengthscale)
            my += rbf1D(zy, a, lengthscale: lengthscale)
            for b in zCol { total += rbf1D(a, b, lengthscale: lengthscale) }
        }
        return rbf1D(zx, zy, lengthscale: lengthscale) - ((mx / Double(m)) * (my / Double(m))) / max(1e-12, total / Double(m * m))
    }

    static func fit(_ request: AdditiveFitRequest1203) throws(BasaltError) -> AdditiveReport1203 {
        switch request.method {
        case .oak, .additiveGP, .skimFA: return try fitGPModel(request)
        case .gamboostLSS: return try DistributionalLSSCore.fit(request)
        case .namLSS, .laNAM: return try NeuralAdditiveUncertaintyCore.fit(request)
        default: throw .invalidRequestStructure(details: "additive: unsupported distributional method \(request.method.rawValue)")
        }
    }

    static func predict(model: AdditiveFittedModel1203, samples: [[Double]], zScore: Double) throws(BasaltError) -> [AdditivePrediction1203] {
        switch (model.method, model.representation) {
        case (.oak, .gp(let gp)), (.additiveGP, .gp(let gp)), (.skimFA, .gp(let gp)):
            return predictGP(gp: gp, samples: samples, zScore: zScore)
        case (.gamboostLSS, .gamboostLSS(let mu, let sig, let logSigInt)):
            return DistributionalLSSCore.predict(intercept: model.intercept, muComps: mu, logSigComps: sig, logSigInt: logSigInt, samples: samples, zScore: zScore)
        case (.namLSS, .nam(let nam)):
            return NeuralAdditiveUncertaintyCore.predict(nam: nam, samples: samples, zScore: zScore, isLaplace: false)
        case (.laNAM, .nam(let nam)):
            return NeuralAdditiveUncertaintyCore.predict(nam: nam, samples: samples, zScore: zScore, isLaplace: true)
        default:
            throw .invalidRequestStructure(details: "additive: incompatible model representation for \(model.method.rawValue)")
        }
    }

    static func rbf1D(_ a: Double, _ b: Double, lengthscale ell: Double) -> Double {
        let diff = (a - b) / max(1e-6, ell)
        return Foundation.exp(-0.5 * diff * diff)
    }
}

extension DistributionalGAMCore {
    struct GPSetup: Sendable {
        let grams: [[Double]]; let colMeans: [[Double]]; let meanNorms: [Double]; let weights: [Double]; let sigVar: Double; let ell: Double
    }

    private static func fitGPModel(_ request: AdditiveFitRequest1203) throws(BasaltError) -> AdditiveReport1203 {
        let samples = request.dataset.samples
        let targets = request.dataset.targets
        let std = AdditiveMath1203.standardize(samples)
        let subIdx = samples.count > AdditiveLimits1203.maxGPSamples
            ? (0 ..< AdditiveLimits1203.maxGPSamples).map { ($0 * (samples.count - 1)) / (AdditiveLimits1203.maxGPSamples - 1) }
            : Array(0 ..< samples.count)
        let inducing = subIdx.map { std.z[$0] }
        let subY = subIdx.map { targets[$0] }
        let yMean = AdditiveMath1203.mean(subY)
        let yc = subY.map { $0 - yMean }
        let yVar = max(1e-6, AdditiveMath1203.variance(subY, mean: yMean))
        let ell = max(0.15, request.config.lengthscale)
        let isOAK = request.method == .oak
        let (grams, colMeans, meanNorms) = buildFeatureGrams(inducing: inducing, lengthscale: ell, orthogonalized: isOAK)
        let weights = computeFeatureWeights(method: request.method, grams: grams, yc: yc, yVar: yVar, sparsityLambda: request.config.sparsityLambda)
        let intW = request.config.maxInteractions == 0 ? 0.0 : (request.method == .skimFA ? 0.55 : (isOAK ? 0.35 : 0.25))
        let sigVar = max(1e-4, yVar / max(1.0, weights.reduce(0.0, +)))
        let gram = assembleTotalGram(grams: grams, weights: weights, sigVar: sigVar, interactionWeight: intW, dim: inducing.count)
        let solved = try AdditiveMath1203.solveSPD(matrix: gram, dim: inducing.count, rhs: yc, initialRidge: max(1e-5, request.config.noiseVariance))
        let setup = GPSetup(grams: grams, colMeans: colMeans, meanNorms: meanNorms, weights: weights, sigVar: sigVar, ell: ell)
        let states = buildGPStates(setup: setup, alpha: solved.solution)
        let pairW = rankGPPairs(grams: grams, weights: weights, alpha: solved.solution, sigVar: sigVar * intW, maxPairs: request.config.maxInteractions, dim: inducing.count)
        let gp = GPFittedModel1203(GPFittedModel1203.Raw(
            inducingX: inducing, means: std.means, scales: std.scales, intercept: yMean,
            noiseVariance: solved.ridge, signalVariance: sigVar,
            alpha: solved.solution, choleskyL: solved.lower, orthogonalized: isOAK,
            interactionWeight: intW, featureStates: states, pairWeights: pairW
        ))
        let orthoErr: Double? = isOAK ? maxGramOrthogonalityError(grams: grams, weights: weights, alpha: solved.solution, dim: inducing.count) : nil
        return try finalizeGP(request: request, gp: gp, std: std, orthoErr: orthoErr)
    }

    private static func buildFeatureGrams(inducing: [[Double]], lengthscale ell: Double, orthogonalized: Bool) -> ([[Double]], [[Double]], [Double]) {
        let m = inducing.count
        var (grams, colMeans, meanNorms) = ([[Double]](), [[Double]](), [Double]())
        for j in 0 ..< inducing[0].count {
            var mat = Array(repeating: 0.0, count: m * m)
            var means = Array(repeating: 0.0, count: m)
            for i in 0 ..< m {
                for r in 0 ... i { let v = rbf1D(inducing[i][j], inducing[r][j], lengthscale: ell); mat[i * m + r] = v; mat[r * m + i] = v }
            }
            for i in 0 ..< m { for r in 0 ..< m { means[r] += mat[i * m + r] / Double(m) } }
            let norm = max(1e-12, AdditiveMath1203.mean(means))
            if orthogonalized { for i in 0 ..< m { for r in 0 ..< m { mat[i * m + r] -= (means[i] * means[r]) / norm } } }
            grams.append(mat); colMeans.append(means); meanNorms.append(norm)
        }
        return (grams, colMeans, meanNorms)
    }

    private static func computeFeatureWeights(method: AdditiveMethod1203, grams: [[Double]], yc: [Double], yVar: Double, sparsityLambda: Double) -> [Double] {
        let (m, ySq) = (yc.count, max(1e-12, AdditiveMath1203.dot(yc, yc)))
        let rawScores: [Double] = grams.map { k in
            var (quad, frobSq) = (0.0, 0.0)
            for i in 0 ..< m {
                var rowDot = 0.0
                for r in 0 ..< m { let v = k[i * m + r]; rowDot += v * yc[r]; frobSq += v * v }
                quad += yc[i] * rowDot
            }
            return Foundation.sqrt(max(0.0, quad) / (ySq * max(1e-12, Foundation.sqrt(frobSq))))
        }
        if method == .skimFA {
            let maxS = max(1e-12, rawScores.max() ?? 1.0)
            let gated = rawScores.map { max(0.0, ($0 / maxS) - sparsityLambda) }
            if gated.contains(where: { $0 > 0.0 }) { return gated.map { $0 * $0 } }
            let bestIdx = rawScores.enumerated().max(by: { $0.element < $1.element })?.offset ?? 0
            return (0 ..< grams.count).map { $0 == bestIdx ? 1.0 : 0.0 }
        }
        return rawScores.map { max(0.05, $0 * $0 * max(1.0, yVar)) }
    }

    private static func assembleTotalGram(grams: [[Double]], weights: [Double], sigVar: Double, interactionWeight: Double, dim m: Int) -> [Double] {
        var s1 = Array(repeating: 0.0, count: m * m)
        var s1Sq = Array(repeating: 0.0, count: m * m)
        for (j, w) in weights.enumerated() where w > 0.0 {
            for idx in 0 ..< (m * m) { let term = w * grams[j][idx]; s1[idx] += term; s1Sq[idx] += term * term }
        }
        return (0 ..< (m * m)).map { sigVar * (s1[$0] + 0.5 * interactionWeight * (s1[$0] * s1[$0] - s1Sq[$0])) }
    }
}

extension DistributionalGAMCore {
    private static func buildGPStates(setup: GPSetup, alpha: [Double]) -> [GPFeatureKernelState1203] {
        let m = alpha.count
        let shares: [Double] = setup.grams.enumerated().map { j, k in
            guard setup.weights[j] > 0.0 else { return 0.0 }
            let vals = (0 ..< m).map { i in setup.sigVar * setup.weights[j] * (0 ..< m).reduce(0.0) { $0 + k[i * m + $1] * alpha[$1] } }
            return AdditiveMath1203.variance(vals, mean: AdditiveMath1203.mean(vals))
        }
        let tot = max(1e-12, shares.reduce(0.0, +))
        return setup.grams.indices.map { j in
            GPFeatureKernelState1203(GPFeatureKernelState1203.Raw(
                featureIndex: j, weight: setup.weights[j], lengthscale: setup.ell,
                empColumnMeans: setup.colMeans[j], empMeanNorm: setup.meanNorms[j],
                varianceShare: shares[j] / tot, active: setup.weights[j] > 0.0
            ))
        }
    }

    private static func rankGPPairs(grams: [[Double]], weights: [Double], alpha: [Double], sigVar: Double, maxPairs: Int, dim m: Int) -> [GPPairKernelWeight1203] {
        guard maxPairs > 0, sigVar > 0.0 else { return [] }
        let d = grams.count
        var items: [GPPairKernelWeight1203] = []
        for i in 0 ..< d where weights[i] > 0.0 {
            for j in (i + 1) ..< d where weights[j] > 0.0 {
                var sq = 0.0
                for r in 0 ..< m {
                    let val = (0 ..< m).reduce(0.0) { $0 + grams[i][r * m + $1] * grams[j][r * m + $1] * alpha[$1] }
                    sq += val * val
                }
                items.append(GPPairKernelWeight1203(firstFeature: i, secondFeature: j, weight: weights[i] * weights[j], score: sigVar * weights[i] * weights[j] * Foundation.sqrt(sq / Double(max(1, m)))))
            }
        }
        items.sort { $0.score != $1.score ? $0.score > $1.score : ($0.firstFeature, $0.secondFeature) < ($1.firstFeature, $1.secondFeature) }
        return Array(items.prefix(maxPairs))
    }

    private static func maxGramOrthogonalityError(grams: [[Double]], weights: [Double], alpha: [Double], dim m: Int) -> Double {
        var maxErr = 0.0
        for (j, k) in grams.enumerated() {
            for r in 0 ..< m { maxErr = max(maxErr, abs((0 ..< m).reduce(0.0) { $0 + k[$1 * m + r] } / Double(m))) }
            let compMean = (0 ..< m).reduce(0.0) { acc, i in acc + weights[j] * (0 ..< m).reduce(0.0) { $0 + k[i * m + $1] * alpha[$1] } } / Double(m)
            maxErr = max(maxErr, abs(compMean))
        }
        return maxErr
    }

    private static func eval1DKernelVector(gp: GPFittedModel1203, state: GPFeatureKernelState1203, rawValue: Double) -> (cross: [Double], selfK: Double) {
        let m = gp.inducingX.count
        let zx = (rawValue - gp.means[state.featureIndex]) / gp.scales[state.featureIndex]
        let raw = (0 ..< m).map { rbf1D(zx, gp.inducingX[$0][state.featureIndex], lengthscale: state.lengthscale) }
        guard gp.orthogonalized else { return (raw, 1.0) }
        let mx = AdditiveMath1203.mean(raw)
        return ((0 ..< m).map { raw[$0] - (mx * state.empColumnMeans[$0]) / state.empMeanNorm }, 1.0 - (mx * mx) / state.empMeanNorm)
    }

    static func predictGP(gp: GPFittedModel1203, samples: [[Double]], zScore: Double) -> [AdditivePrediction1203] {
        let m = gp.inducingX.count
        return samples.map { row in
            var kStar = Array(repeating: 0.0, count: m)
            var s1Sq = Array(repeating: 0.0, count: m)
            var (s1Self, s2SelfSq) = (0.0, 0.0)
            for st in gp.featureStates where st.active {
                let (kv, kSelf) = eval1DKernelVector(gp: gp, state: st, rawValue: row[st.featureIndex])
                s1Self += st.weight * kSelf; s2SelfSq += st.weight * st.weight * kSelf * kSelf
                for i in 0 ..< m { let term = st.weight * kv[i]; kStar[i] += term; s1Sq[i] += term * term }
            }
            for i in 0 ..< m { kStar[i] = gp.signalVariance * (kStar[i] + 0.5 * gp.interactionWeight * (kStar[i] * kStar[i] - s1Sq[i])) }
            let kSelfTot = gp.signalVariance * (s1Self + 0.5 * gp.interactionWeight * (s1Self * s1Self - s2SelfSq))
            let mean = gp.intercept + AdditiveMath1203.dot(kStar, gp.alpha)
            let v = AdditiveMath1203.choleskySolveLower(lower: gp.choleskyL, dim: m, rhs: kStar)
            let sd = Foundation.sqrt(max(1e-12, kSelfTot - AdditiveMath1203.dot(v, v) + gp.noiseVariance))
            return AdditivePrediction1203(mean: mean, stdDev: sd, lowerBound: mean - zScore * sd, upperBound: mean + zScore * sd)
        }
    }

    private static func finalizeGP(request: AdditiveFitRequest1203, gp: GPFittedModel1203, std: AdditiveMath1203.StandardizedColumns, orthoErr: Double?) throws(BasaltError) -> AdditiveReport1203 {
        let names = request.dataset.resolvedFeatureNames()
        let trainPreds = predictGP(gp: gp, samples: request.dataset.samples, zScore: request.config.zScore)
        let totPair = max(1e-12, gp.pairWeights.reduce(0.0) { $0 + $1.score })
        let interactions = gp.pairWeights.enumerated().map { idx, pw in
            AdditiveInteractionSummary1203(firstFeature: pw.firstFeature, secondFeature: pw.secondFeature, featureNames: [names[pw.firstFeature], names[pw.secondFeature]], score: pw.score, varianceShare: pw.score / totPair, rank: idx + 1)
        }
        let summaries = gp.featureStates.map { st -> AdditiveFeatureSummary1203 in
            let grid = AdditiveMath1203.featureGrid(min: std.mins[st.featureIndex], max: std.maxs[st.featureIndex])
            var (vals, stds) = ([Double](), [Double]())
            for x in grid {
                if !st.active { vals.append(0.0); stds.append(Foundation.sqrt(gp.noiseVariance)); continue }
                let (kv, kSelf) = eval1DKernelVector(gp: gp, state: st, rawValue: x)
                let scaled = kv.map { $0 * gp.signalVariance * st.weight }
                vals.append(AdditiveMath1203.dot(scaled, gp.alpha))
                let v = AdditiveMath1203.choleskySolveLower(lower: gp.choleskyL, dim: gp.inducingX.count, rhs: scaled)
                stds.append(Foundation.sqrt(max(1e-12, gp.signalVariance * st.weight * kSelf - AdditiveMath1203.dot(v, v) + gp.noiseVariance)))
            }
            return AdditiveFeatureSummary1203(AdditiveFeatureSummary1203.Raw(featureIndex: st.featureIndex, featureName: names[st.featureIndex], importance: Foundation.sqrt(max(0.0, st.varianceShare)), varianceShare: st.varianceShare, selected: st.active, sampleGrid: grid, shapeValues: vals, stdValues: stds))
        }
        var diagRaw = AdditiveDiagnostics1203.Raw(trainMSE: 0, trainR2: 0, activeFeatureCount: summaries.filter(\.selected).count)
        diagRaw.selectedLambda = gp.noiseVariance
        let model = AdditiveFittedModel1203(AdditiveFittedModel1203.Raw(
            method: request.method, featureNames: names, featureMins: std.mins, featureMaxs: std.maxs,
            intercept: gp.intercept, zScore: request.config.zScore, representation: .gp(gp),
            featureSummaries: summaries, interactions: interactions, diagnostics: AdditiveDiagnostics1203(diagRaw)
        ))
        return try AdditiveReportBuilder1203.buildDistributionalReport(request: request, model: model, trainPreds: trainPreds.map(\.mean), trainOutputs: trainPreds, orthoErr: orthoErr, iterations: 1)
    }
}

private enum DistributionalLSSCore: Sendable {
    struct LSSState: Sendable {
        var muInt: Double; var sigInt: Double; var betaMu: [[Double]]; var betaSig: [[Double]]; var etaMu: [Double]; var etaSig: [Double]
    }

    static func fit(_ request: AdditiveFitRequest1203) throws(BasaltError) -> AdditiveReport1203 {
        let samples = request.dataset.samples
        let targets = request.dataset.targets
        let (n, d) = (samples.count, samples[0].count)
        let k = SplineGAMCore.resolvedBasisCount(config: request.config, sampleCount: n)
        let bases = SplineGAMCore.buildFeatureBases(samples: samples, k: k, degree: request.config.splineDegree)
        let pen = BSplineBasis1203.secondDifferencePenalty(basisCount: k)
        var factors: [[Double]] = []
        for basis in bases { factors.append(try SparseAdditiveSolver1203.buildSmoothFactor(basis: basis, penalty: pen, smoothWeight: 5e-3)) }
        let yMean = AdditiveMath1203.mean(targets)
        let ySd = max(1e-3, Foundation.sqrt(AdditiveMath1203.variance(targets, mean: yMean)))
        let bounds = (lo: Foundation.log(max(1e-4, 0.005 * ySd)), hi: Foundation.log(max(1.0, 10.0 * ySd)))
        var st = LSSState(
            muInt: yMean, sigInt: Foundation.log(ySd),
            betaMu: Array(repeating: Array(repeating: 0.0, count: k), count: d),
            betaSig: Array(repeating: Array(repeating: 0.0, count: k), count: d),
            etaMu: Array(repeating: yMean, count: n), etaSig: Array(repeating: Foundation.log(ySd), count: n)
        )
        let lr = request.config.learningRate
        let warmup = min(5, max(1, request.config.boostingRounds / 6))
        for round in 0 ..< request.config.boostingRounds {
            let invVar = st.etaSig.map { Foundation.exp(-2.0 * $0) }
            let uMu = (0 ..< n).map { (targets[$0] - st.etaMu[$0]) * invVar[$0] }
            if let best = bestBaseStep(bases: bases, factors: factors, grad: uMu, hessWeights: invVar) {
                st.muInt += AdditiveMath1203.mean(best.h) * lr * best.rho
                for a in 0 ..< k { st.betaMu[best.feat][a] += lr * best.rho * best.delta[a] }
                for i in 0 ..< n { st.etaMu[i] += lr * best.rho * best.h[i] }
            }
            if round >= warmup {
                let uSig = (0 ..< n).map { min(8.0, max(-4.0, -1.0 + (targets[$0] - st.etaMu[$0]) * (targets[$0] - st.etaMu[$0]) * Foundation.exp(-2.0 * st.etaSig[$0]))) }
                if let best = bestBaseStep(bases: bases, factors: factors, grad: uSig, hessWeights: Array(repeating: 2.0, count: n)) {
                    st.sigInt += AdditiveMath1203.mean(best.h) * lr * best.rho
                    for a in 0 ..< k { st.betaSig[best.feat][a] += lr * best.rho * best.delta[a] }
                    for i in 0 ..< n { st.etaSig[i] = min(bounds.hi, max(bounds.lo, st.etaSig[i] + lr * best.rho * best.h[i])) }
                }
            }
        }
        return try buildReport(request: request, bases: bases, state: st)
    }

    static func predict(
        intercept: Double, muComps: [SplineComponent1203], logSigComps: [SplineComponent1203],
        logSigInt: Double, samples: [[Double]], zScore: Double
    ) -> [AdditivePrediction1203] {
        samples.map { row in
            let mu = intercept + muComps.reduce(0.0) { $0 + BSplineBasis1203.evaluate(component: $1, at: row[$1.featureIndex]) }
            let rawSig = logSigInt + logSigComps.reduce(0.0) { $0 + BSplineBasis1203.evaluate(component: $1, at: row[$1.featureIndex]) }
            let clamped = min(9.0, max(-9.0, rawSig))
            let sd = Foundation.exp(clamped)
            return AdditivePrediction1203(mean: mu, stdDev: sd, lowerBound: mu - zScore * sd, upperBound: mu + zScore * sd, logScale: clamped)
        }
    }

    private static func bestBaseStep(bases: [BSplineBasis1203.FeatureBasis], factors: [[Double]], grad: [Double], hessWeights: [Double]) -> (feat: Int, delta: [Double], h: [Double], rho: Double)? {
        let (n, k) = (grad.count, bases[0].rawMeans.count)
        var best: (feat: Int, delta: [Double], h: [Double], rho: Double, gain: Double)?
        for j in 0 ..< bases.count {
            var btg = Array(repeating: 0.0, count: k)
            for i in 0 ..< n { for a in 0 ..< k { btg[a] += bases[j].centered[i][a] * grad[i] / Double(n) } }
            let delta = AdditiveMath1203.choleskySolve(lower: factors[j], dim: k, rhs: btg)
            let h = bases[j].centered.map { AdditiveMath1203.dot($0, delta) }
            let num = AdditiveMath1203.dot(grad, h)
            let den = (0 ..< n).reduce(0.0) { $0 + hessWeights[$1] * h[$1] * h[$1] }
            guard den > 1e-12 else { continue }
            let gain = (num * num) / den
            if best.map({ gain > $0.gain }) ?? true { best = (j, delta, h, num / den, gain) }
        }
        return best.map { ($0.feat, $0.delta, $0.h, $0.rho) }
    }

    private static func buildReport(request: AdditiveFitRequest1203, bases: [BSplineBasis1203.FeatureBasis], state: LSSState) throws(BasaltError) -> AdditiveReport1203 {
        let names = request.dataset.resolvedFeatureNames()
        let (mins, maxs) = AdditiveMath1203.columnRanges(request.dataset.samples)
        let muComps = SplineGAMCore.buildSplineComponents(bases: bases, betas: state.betaMu, lambda: 5e-3)
        let sigComps = SplineGAMCore.buildSplineComponents(bases: bases, betas: state.betaSig, lambda: 5e-3)
        let totVar = max(1e-12, muComps.reduce(0.0) { $0 + $1.l2Norm * $1.l2Norm })
        let summaries = (0 ..< names.count).map { j -> AdditiveFeatureSummary1203 in
            let grid = AdditiveMath1203.featureGrid(min: mins[j], max: maxs[j])
            return AdditiveFeatureSummary1203(AdditiveFeatureSummary1203.Raw(
                featureIndex: j, featureName: names[j], importance: muComps[j].l2Norm,
                varianceShare: (muComps[j].l2Norm * muComps[j].l2Norm) / totVar, selected: muComps[j].active || sigComps[j].active,
                sampleGrid: grid, shapeValues: grid.map { BSplineBasis1203.evaluate(component: muComps[j], at: $0) },
                stdValues: grid.map { Foundation.exp(min(9.0, max(-9.0, state.sigInt + BSplineBasis1203.evaluate(component: sigComps[j], at: $0)))) }
            ))
        }
        let z = request.config.zScore
        let trainPreds = (0 ..< state.etaMu.count).map { i in
            let sd = Foundation.exp(state.etaSig[i])
            return AdditivePrediction1203(mean: state.etaMu[i], stdDev: sd, lowerBound: state.etaMu[i] - z * sd, upperBound: state.etaMu[i] + z * sd, logScale: state.etaSig[i])
        }
        let model = AdditiveFittedModel1203(AdditiveFittedModel1203.Raw(
            method: .gamboostLSS, featureNames: names, featureMins: mins, featureMaxs: maxs,
            intercept: state.muInt, zScore: z, representation: .gamboostLSS(mu: muComps, logSigma: sigComps, logSigmaIntercept: state.sigInt),
            featureSummaries: summaries, interactions: [], diagnostics: AdditiveDiagnostics1203(trainMSE: 0, trainR2: 0, activeFeatureCount: summaries.filter(\.selected).count)
        ))
        return try AdditiveReportBuilder1203.buildDistributionalReport(request: request, model: model, trainPreds: state.etaMu, trainOutputs: trainPreds, iterations: request.config.boostingRounds)
    }
}

private enum NeuralAdditiveUncertaintyCore: Sendable {
    struct Net: Sendable { var w1: [Double]; var b1: [Double]; var w2Mu: [Double]; var w2Sig: [Double] }
    struct TrainState: Sendable {
        var nets: [Net]; var muInt: Double; var sigInt: Double; var m: [Double]; var v: [Double]; var step: Int = 0
    }
    struct TrainHyper: Sendable { let ySd: Double; let epochs: Int; let lr: Double; let reg: Double }

    static func silu(_ u: Double) -> (val: Double, deriv: Double) {
        let c = min(30.0, max(-30.0, u))
        let s = 1.0 / (1.0 + Foundation.exp(-c))
        return (c * s, s * (1.0 + c * (1.0 - s)))
    }

    static func fit(_ request: AdditiveFitRequest1203) throws(BasaltError) -> AdditiveReport1203 {
        let samples = request.dataset.samples
        let targets = request.dataset.targets
        let std = AdditiveMath1203.standardize(samples)
        let h = request.config.hiddenWidth
        var rng = SplitMix64(seed: request.config.seed)
        let nets = (0 ..< samples[0].count).map { _ -> Net in
            let w1 = (0 ..< h).map { k in (k.isMultiple(of: 2) ? 1.0 : -1.0) * (0.8 + 1.2 * Double.random(in: 0.0 ... 1.0, using: &rng)) }
            let b1 = (0 ..< h).map { k in -1.6 + 3.2 * Double(k) / Double(max(1, h - 1)) }
            return Net(w1: w1, b1: b1, w2Mu: Array(repeating: 0.0, count: h), w2Sig: Array(repeating: 0.0, count: h))
        }
        let muInt = AdditiveMath1203.mean(targets)
        let ySd = max(1e-3, Foundation.sqrt(AdditiveMath1203.variance(targets, mean: muInt)))
        let paramCount = 2 + nets.count * h * 4
        var st = TrainState(nets: nets, muInt: muInt, sigInt: Foundation.log(ySd), m: Array(repeating: 0.0, count: paramCount), v: Array(repeating: 0.0, count: paramCount))
        let hyper = TrainHyper(
            ySd: ySd, epochs: max(40, min(140, request.config.maxIterations * 2)),
            lr: min(0.08, max(0.02, request.config.learningRate)),
            reg: request.method == .laNAM ? request.config.priorPrecision / Double(max(1, samples.count)) : 1e-4
        )
        trainNAM(z: std.z, targets: targets, hyper: hyper, state: &st)
        let (finalNets, adjMuInt, adjSigInt) = centerNets(nets: st.nets, z: std.z, muInt: st.muInt, sigInt: st.sigInt)
        let covRes = request.method == .laNAM
            ? try computeLaplaceCovariance(nets: finalNets, z: std.z, sigInt: adjSigInt, ySd: ySd, priorPrecision: request.config.priorPrecision)
            : ([], false)
        let nam = NAMFittedModel1203(NAMFittedModel1203.Raw(
            means: std.means, scales: std.scales, muIntercept: adjMuInt, logSigmaIntercept: adjSigInt,
            noiseVariance: request.config.noiseVariance, featureNets: finalNets, laplaceCovariance: covRes.0, fullJacobianCovariance: covRes.1
        ))
        return try finalizeNAM(request: request, nam: nam, std: std, epochs: hyper.epochs)
    }

    private static func trainNAM(z: [[Double]], targets: [Double], hyper: TrainHyper, state: inout TrainState) {
        let warmEpochs = max(16, hyper.epochs / 2)
        for epoch in 0 ..< hyper.epochs {
            let joint = epoch >= warmEpochs
            if epoch == warmEpochs {
                let preds = z.map { row in
                    state.muInt + (0 ..< state.nets.count).reduce(0.0) { acc, j in
                        acc + (0 ..< state.nets[j].w1.count).reduce(0.0) { $0 + state.nets[j].w2Mu[$1] * silu(state.nets[j].w1[$1] * row[j] + state.nets[j].b1[$1]).val }
                    }
                }
                state.sigInt = Foundation.log(max(0.02 * hyper.ySd, Foundation.sqrt(AdditiveMath1203.computeTrainMetrics(targets: targets, predictions: preds).mse)))
            }
            let grad = computeGradients(z: z, targets: targets, state: state, hyper: hyper, joint: joint)
            applyAdamStep(state: &state, grad: grad, lr: hyper.lr, joint: joint)
        }
    }

    private static func computeGradients(z: [[Double]], targets: [Double], state: TrainState, hyper: TrainHyper, joint: Bool) -> [Double] {
        let (n, d, h) = (Double(z.count), state.nets.count, state.nets[0].w1.count)
        let (loS, hiS, yVar) = (Foundation.log(max(1e-4, 0.005 * hyper.ySd)), Foundation.log(max(1.0, 12.0 * hyper.ySd)), max(1e-6, hyper.ySd * hyper.ySd))
        var grad = Array(repeating: 0.0, count: state.m.count)
        for i in 0 ..< z.count {
            let acts = (0 ..< d).map { j in (0 ..< h).map { silu(state.nets[j].w1[$0] * z[i][j] + state.nets[j].b1[$0]) } }
            var (mu, logSig) = (state.muInt, state.sigInt)
            for j in 0 ..< d { for k in 0 ..< h { mu += state.nets[j].w2Mu[k] * acts[j][k].val; logSig += state.nets[j].w2Sig[k] * acts[j][k].val } }
            let invVar = joint ? Foundation.exp(-2.0 * min(hiS, max(loS, logSig))) : (1.0 / yVar)
            let err = mu - targets[i]
            let dMu = (err * invVar) / n
            let dSig = joint ? min(8.0, max(-4.0, 1.0 - err * err * invVar)) / n : 0.0
            grad[0] += dMu; grad[1] += dSig
            for j in 0 ..< d {
                let base = 2 + j * 4 * h
                for k in 0 ..< h {
                    let act = acts[j][k]
                    let comb = dMu * state.nets[j].w2Mu[k] + dSig * state.nets[j].w2Sig[k]
                    grad[base + k] += comb * act.deriv * z[i][j]
                    grad[base + h + k] += comb * act.deriv
                    grad[base + 2 * h + k] += dMu * act.val
                    grad[base + 3 * h + k] += dSig * act.val
                }
            }
        }
        for j in 0 ..< d {
            let base = 2 + j * 4 * h
            for k in 0 ..< h { grad[base + 2 * h + k] += hyper.reg * state.nets[j].w2Mu[k]; grad[base + 3 * h + k] += hyper.reg * state.nets[j].w2Sig[k] }
        }
        return grad
    }

    private static func applyAdamStep(state: inout TrainState, grad: [Double], lr: Double, joint: Bool) {
        state.step += 1
        let normSq = grad.reduce(0.0) { $0 + $1 * $1 }
        let clip = normSq > 25.0 ? 5.0 / Foundation.sqrt(normSq) : 1.0
        let (c1, c2) = (1.0 - Foundation.pow(0.9, Double(state.step)), 1.0 - Foundation.pow(0.999, Double(state.step)))
        var deltas = Array(repeating: 0.0, count: grad.count)
        for idx in 0 ..< grad.count {
            let g = grad[idx] * clip
            state.m[idx] = 0.9 * state.m[idx] + 0.1 * g
            state.v[idx] = 0.999 * state.v[idx] + 0.001 * g * g
            deltas[idx] = -lr * (state.m[idx] / c1) / (Foundation.sqrt(state.v[idx] / c2) + 1e-8)
        }
        state.muInt += deltas[0]
        if joint { state.sigInt = min(6.0, max(-8.0, state.sigInt + deltas[1])) }
        let h = state.nets[0].w1.count
        for j in 0 ..< state.nets.count {
            let base = 2 + j * 4 * h
            for k in 0 ..< h {
                state.nets[j].w1[k] += deltas[base + k]; state.nets[j].b1[k] += deltas[base + h + k]
                state.nets[j].w2Mu[k] += deltas[base + 2 * h + k]
                if joint { state.nets[j].w2Sig[k] += deltas[base + 3 * h + k] }
            }
        }
    }
}

extension NeuralAdditiveUncertaintyCore {
    private static func centerNets(nets: [Net], z: [[Double]], muInt: Double, sigInt: Double) -> ([NAMFeatureNet1203], Double, Double) {
        let h = nets[0].w1.count
        var (adjMu, adjSig) = (muInt, sigInt)
        let out: [NAMFeatureNet1203] = nets.enumerated().map { j, net in
            let pairs: [(Double, Double)] = z.map { row in
                (0 ..< h).reduce((0.0, 0.0)) { acc, k in
                    let act = silu(net.w1[k] * row[j] + net.b1[k]).val
                    return (acc.0 + net.w2Mu[k] * act, acc.1 + net.w2Sig[k] * act)
                }
            }
            let (muC, sigC) = (AdditiveMath1203.mean(pairs.map(\.0)), AdditiveMath1203.mean(pairs.map(\.1)))
            adjMu += muC; adjSig += sigC
            return NAMFeatureNet1203(NAMFeatureNet1203.Raw(
                featureIndex: j, w1: net.w1, b1: net.b1, w2Mu: net.w2Mu, w2LogSigma: net.w2Sig,
                muCenter: muC, logSigmaCenter: sigC, l2Norm: Foundation.sqrt(AdditiveMath1203.variance(pairs.map(\.0), mean: muC))
            ))
        }
        return (out, adjMu, adjSig)
    }

    private static func computeLaplaceCovariance(nets: [NAMFeatureNet1203], z: [[Double]], sigInt: Double, ySd: Double, priorPrecision: Double) throws(BasaltError) -> ([Double], Bool) {
        let fullP = 1 + nets.count * 3 * nets[0].w1.count
        let useFull = fullP <= 180
        let p = useFull ? fullP : min(180, 1 + nets.count * nets[0].w1.count)
        var hess = Array(repeating: 0.0, count: p * p)
        let (loS, hiS) = (Foundation.log(max(1e-4, 0.005 * ySd)), Foundation.log(max(1.0, 12.0 * ySd)))
        for row in z {
            let logSig = nets.reduce(sigInt) { $0 + evalNetPair($1, at: row[$1.featureIndex]).sig }
            let w = Foundation.exp(-2.0 * min(hiS, max(loS, logSig)))
            let jac = jacobianMu(rowZ: row, nets: nets, full: useFull, maxP: p)
            for a in 0 ..< p where jac[a] != 0.0 { for b in 0 ... a { hess[a * p + b] += w * jac[a] * jac[b] } }
        }
        for a in 0 ..< p {
            for b in (a + 1) ..< p { hess[a * p + b] = hess[b * p + a] }
            hess[a * p + a] += max(1e-4, priorPrecision)
        }
        guard let lower = AdditiveMath1203.choleskyFactorize(hess, dim: p, ridge: 1e-6) else {
            throw .inferenceError("additive: LA-NAM Laplace Hessian Cholesky failed")
        }
        return (AdditiveMath1203.choleskyInverse(lower: lower, dim: p), useFull)
    }

    private static func jacobianMu(rowZ: [Double], nets: [NAMFeatureNet1203], full: Bool, maxP: Int) -> [Double] {
        var jac = Array(repeating: 0.0, count: maxP)
        jac[0] = 1.0
        let h = nets[0].w1.count
        var offset = 1
        for net in nets {
            let x = rowZ[net.featureIndex]
            for k in 0 ..< h {
                let s = silu(net.w1[k] * x + net.b1[k])
                if full && offset + 3 * h <= maxP {
                    jac[offset + k] = net.w2Mu[k] * s.deriv * x; jac[offset + h + k] = net.w2Mu[k] * s.deriv; jac[offset + 2 * h + k] = s.val
                } else if !full && offset + k < maxP {
                    jac[offset + k] = s.val
                }
            }
            offset += full ? 3 * h : h
        }
        return jac
    }

    private static func evalNetPair(_ net: NAMFeatureNet1203, at x: Double) -> (mu: Double, sig: Double) {
        var (mu, sig) = (-net.muCenter, -net.logSigmaCenter)
        for k in 0 ..< net.w1.count {
            let act = silu(net.w1[k] * x + net.b1[k]).val
            mu += net.w2Mu[k] * act; sig += net.w2LogSigma[k] * act
        }
        return (mu, sig)
    }

    static func predict(nam: NAMFittedModel1203, samples: [[Double]], zScore: Double, isLaplace: Bool) -> [AdditivePrediction1203] {
        let p = isLaplace ? Int(Foundation.sqrt(Double(nam.laplaceCovariance.count))) : 0
        return samples.map { row in
            let rowZ = (0 ..< nam.means.count).map { (row[$0] - nam.means[$0]) / nam.scales[$0] }
            var (mu, logSig) = (nam.muIntercept, nam.logSigmaIntercept)
            for net in nam.featureNets { let d = evalNetPair(net, at: rowZ[net.featureIndex]); mu += d.mu; logSig += d.sig }
            let clSig = min(9.0, max(-9.0, logSig))
            var variance = Foundation.exp(2.0 * clSig)
            if isLaplace && p > 0 && nam.laplaceCovariance.count == p * p {
                let jac = jacobianMu(rowZ: rowZ, nets: nam.featureNets, full: nam.fullJacobianCovariance, maxP: p)
                let epi = (0 ..< p).reduce(0.0) { acc, a in acc + jac[a] * (0 ..< p).reduce(0.0) { $0 + nam.laplaceCovariance[a * p + $1] * jac[$1] } }
                variance += max(0.0, epi)
            }
            let sd = Foundation.sqrt(max(1e-12, variance))
            return AdditivePrediction1203(mean: mu, stdDev: sd, lowerBound: mu - zScore * sd, upperBound: mu + zScore * sd, logScale: clSig)
        }
    }

    private static func finalizeNAM(request: AdditiveFitRequest1203, nam: NAMFittedModel1203, std: AdditiveMath1203.StandardizedColumns, epochs: Int) throws(BasaltError) -> AdditiveReport1203 {
        let names = request.dataset.resolvedFeatureNames()
        let trainPreds = predict(nam: nam, samples: request.dataset.samples, zScore: request.config.zScore, isLaplace: request.method == .laNAM)
        let totVar = max(1e-12, nam.featureNets.reduce(0.0) { $0 + $1.l2Norm * $1.l2Norm })
        let summaries = nam.featureNets.enumerated().map { j, net -> AdditiveFeatureSummary1203 in
            let grid = AdditiveMath1203.featureGrid(min: std.mins[j], max: std.maxs[j])
            let pairs = grid.map { evalNetPair(net, at: ($0 - nam.means[j]) / nam.scales[j]) }
            return AdditiveFeatureSummary1203(AdditiveFeatureSummary1203.Raw(
                featureIndex: j, featureName: names[j], importance: net.l2Norm, varianceShare: (net.l2Norm * net.l2Norm) / totVar,
                selected: net.l2Norm > 1e-8, sampleGrid: grid, shapeValues: pairs.map(\.mu),
                stdValues: pairs.map { Foundation.exp(min(9.0, max(-9.0, nam.logSigmaIntercept + $0.sig))) }
            ))
        }
        var diagRaw = AdditiveDiagnostics1203.Raw(trainMSE: 0, trainR2: 0, activeFeatureCount: summaries.filter(\.selected).count)
        diagRaw.selectedLambda = request.config.priorPrecision
        let model = AdditiveFittedModel1203(AdditiveFittedModel1203.Raw(
            method: request.method, featureNames: names, featureMins: std.mins, featureMaxs: std.maxs,
            intercept: nam.muIntercept, zScore: request.config.zScore, representation: .nam(nam),
            featureSummaries: summaries, interactions: [], diagnostics: AdditiveDiagnostics1203(diagRaw)
        ))
        return try AdditiveReportBuilder1203.buildDistributionalReport(request: request, model: model, trainPreds: trainPreds.map(\.mean), trainOutputs: trainPreds, iterations: epochs)
    }
}
