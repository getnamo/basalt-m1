import BasaltCore
import Foundation

public enum SobolevKernel1203: Sendable {
    public static func bernoulli1(_ t: Double) -> Double { t - 0.5 }
    public static func bernoulli2(_ t: Double) -> Double { t * t - t + 1.0 / 6.0 }
    public static func bernoulli4(_ t: Double) -> Double {
        let u = t * t - t
        return u * u - 1.0 / 30.0
    }

    public static func evaluate(_ s: Double, _ t: Double, order: Int = 2) -> Double {
        let (cs, ct) = (min(1.0, max(0.0, s)), min(1.0, max(0.0, t)))
        let diff = abs(cs - ct)
        let b1 = bernoulli1(cs) * bernoulli1(ct)
        if order <= 1 { return b1 + 0.5 * bernoulli2(diff) }
        return b1 + 0.25 * bernoulli2(cs) * bernoulli2(ct) - bernoulli4(diff) / 24.0
    }

    static func unitScale(_ value: Double, min lo: Double, max hi: Double) -> Double {
        let span = hi - lo
        return span > 1e-12 ? min(1.0, max(0.0, (value - lo) / span)) : 0.5
    }
}

enum BSplineBasis1203: Sendable {
    struct FeatureBasis: Sendable {
        let knots: [Double]; let degree: Int; let centered: [[Double]]; let rawMeans: [Double]
    }

    static func makeClampedKnots(min lo: Double, max hi: Double, basisCount k: Int, degree p: Int) -> [Double] {
        let (a, b) = (hi - lo > 1e-12) ? (lo, hi) : (lo - 0.5, lo + 0.5)
        var knots = Array(repeating: a, count: p + 1)
        let interior = max(1, k - p)
        if interior > 1 {
            for i in 1 ..< interior { knots.append(a + (b - a) * Double(i) / Double(interior)) }
        }
        knots.append(contentsOf: Array(repeating: b, count: p + 1))
        return knots
    }

    static func basisRow(x: Double, knots: [Double], degree p: Int) -> [Double] {
        let kCount = max(1, knots.count - p - 1)
        let lo = knots[min(p, knots.count - 1)]
        let hi = knots[min(kCount, knots.count - 1)]
        let t = min(hi, max(lo, x))
        var cur = Array(repeating: 0.0, count: max(1, knots.count - 1))
        if t >= hi {
            cur[kCount - 1] = 1.0
        } else {
            for i in p ..< kCount where knots[i] <= t && t < knots[i + 1] { cur[i] = 1.0; break }
        }
        for deg in 1 ... p {
            var next = Array(repeating: 0.0, count: max(1, knots.count - 1 - deg))
            for i in 0 ..< next.count {
                let d1 = knots[i + deg] - knots[i]
                let d2 = knots[i + deg + 1] - knots[i + 1]
                let w1 = d1 > 0.0 ? ((t - knots[i]) / d1) * cur[i] : 0.0
                let w2 = d2 > 0.0 ? ((knots[i + deg + 1] - t) / d2) * cur[i + 1] : 0.0
                next[i] = w1 + w2
            }
            cur = next
        }
        return Array(cur.prefix(kCount))
    }

    static func secondDifferencePenalty(basisCount k: Int) -> [Double] {
        var pen = Array(repeating: 0.0, count: k * k)
        guard k >= 3 else { return pen }
        let coeffs = [1.0, -2.0, 1.0]
        for r in 0 ..< (k - 2) {
            let idxs = [r, r + 1, r + 2]
            for a in 0 ..< 3 { for b in 0 ..< 3 { pen[idxs[a] * k + idxs[b]] += coeffs[a] * coeffs[b] } }
        }
        return pen
    }

    static func buildCentered(values: [Double], basisCount requestedK: Int, degree requestedDeg: Int) -> FeatureBasis {
        let n = values.count
        let p = max(1, min(requestedDeg, requestedK - 1))
        let k = max(p + 1, requestedK)
        let knots = makeClampedKnots(min: values.min() ?? 0.0, max: values.max() ?? 0.0, basisCount: k, degree: p)
        var centered: [[Double]] = []
        centered.reserveCapacity(n)
        var means = Array(repeating: 0.0, count: k)
        for v in values {
            let row = basisRow(x: v, knots: knots, degree: p)
            centered.append(row)
            for j in 0 ..< k { means[j] += row[j] }
        }
        for j in 0 ..< k { means[j] /= Double(max(1, n)) }
        for i in 0 ..< n { for j in 0 ..< k { centered[i][j] -= means[j] } }
        return FeatureBasis(knots: knots, degree: p, centered: centered, rawMeans: means)
    }

    static func evaluate(component: SplineComponent1203, at x: Double) -> Double {
        guard component.active, !component.coefficients.isEmpty, component.knots.count > component.degree + 1 else { return 0.0 }
        return AdditiveMath1203.dot(basisRow(x: x, knots: component.knots, degree: component.degree), component.coefficients) - component.centerOffset
    }

    static func evaluateKernel(component: KernelComponent1203, at x: Double) -> Double {
        guard component.active, !component.weights.isEmpty else { return 0.0 }
        let s = SobolevKernel1203.unitScale(x, min: component.domainMin, max: component.domainMax)
        var acc = 0.0
        for i in 0 ..< min(component.anchors.count, component.weights.count) {
            acc += component.weights[i] * SobolevKernel1203.evaluate(s, component.anchors[i], order: component.order)
        }
        return acc - component.centerOffset
    }
}

enum SplineGAMCore: Sendable {
    static func fit(_ request: AdditiveFitRequest1203) throws(BasaltError) -> AdditiveReport1203 {
        switch request.method {
        case .spline: return try fitSpline(request)
        case .spam: return try SparseAdditiveSolver1203.fitSpAM(request)
        case .hdam: return try SparseAdditiveSolver1203.fitHDAM(request)
        case .cosso: return try COSSOSolver1203.fit(request)
        default: throw .invalidRequestStructure(details: "additive: unsupported spline/sparse method \(request.method.rawValue)")
        }
    }

    static func predict(model: AdditiveFittedModel1203, samples: [[Double]]) throws(BasaltError) -> [AdditivePrediction1203] {
        switch model.representation {
        case .spline(let comps):
            return samples.map { row in
                AdditivePrediction1203(mean: model.intercept + comps.reduce(0.0) { $0 + BSplineBasis1203.evaluate(component: $1, at: row[$1.featureIndex]) })
            }
        case .kernel(let comps):
            return samples.map { row in
                AdditivePrediction1203(mean: model.intercept + comps.reduce(0.0) { $0 + BSplineBasis1203.evaluateKernel(component: $1, at: row[$1.featureIndex]) })
            }
        default:
            throw .invalidRequestStructure(details: "additive: non-spline representation passed to SplineGAMCore")
        }
    }

    static func resolvedBasisCount(config: AdditiveConfig1203, sampleCount n: Int) -> Int {
        max(config.splineDegree + 2, min(config.knotCount, max(5, n - 1), AdditiveLimits1203.maxBasisKnots))
    }

    static func buildFeatureBases(samples: [[Double]], k: Int, degree: Int) -> [BSplineBasis1203.FeatureBasis] {
        (0 ..< samples[0].count).map { j in
            BSplineBasis1203.buildCentered(values: samples.map { $0[j] }, basisCount: k, degree: degree)
        }
    }

    static func buildSplineComponents(bases: [BSplineBasis1203.FeatureBasis], betas: [[Double]], lambda: Double) -> [SplineComponent1203] {
        let n = Double(max(1, bases[0].centered.count))
        return bases.enumerated().map { j, basis in
            let coef = betas[j]
            let sq = basis.centered.reduce(0.0) { acc, row in let v = AdditiveMath1203.dot(row, coef); return acc + v * v }
            let l2 = Foundation.sqrt(sq / n)
            return SplineComponent1203(SplineComponent1203.Raw(
                featureIndex: j, knots: basis.knots, degree: basis.degree, coefficients: coef,
                centerOffset: AdditiveMath1203.dot(basis.rawMeans, coef), selectedLambda: lambda, l2Norm: l2, active: l2 > 1e-9
            ))
        }
    }

    static func emitSplineReport(
        request: AdditiveFitRequest1203, components: [SplineComponent1203], intercept: Double, stats: AdditiveDiagnostics1203
    ) -> AdditiveReport1203 {
        AdditiveReportBuilder1203.buildScalarAdditiveReport(
            request: request,
            meta: AdditiveReportBuilder1203.ScalarFitMeta(intercept: intercept, activeFlags: components.map(\.active), representation: .spline(components), stats: stats),
            evalFeature: { j, x in BSplineBasis1203.evaluate(component: components[j], at: x) }
        )
    }
}

extension SplineGAMCore {
    private static func fitSpline(_ request: AdditiveFitRequest1203) throws(BasaltError) -> AdditiveReport1203 {
        let samples = request.dataset.samples
        let targets = request.dataset.targets
        let k = resolvedBasisCount(config: request.config, sampleCount: samples.count)
        let bases = buildFeatureBases(samples: samples, k: k, degree: request.config.splineDegree)
        let pen = BSplineBasis1203.secondDifferencePenalty(basisCount: k)
        let yMean = AdditiveMath1203.mean(targets)
        let yc = targets.map { $0 - yMean }
        if samples[0].count * k <= 96 && samples.count >= samples[0].count * k + 3 {
            return try fitJointSpline(request: request, bases: bases, penalty: pen, yMean: yMean, yc: yc)
        }
        return try fitBackfittingSpline(request: request, bases: bases, penalty: pen, yMean: yMean, yc: yc)
    }

    private static func fitJointSpline(
        request: AdditiveFitRequest1203, bases: [BSplineBasis1203.FeatureBasis], penalty: [Double], yMean: Double, yc: [Double]
    ) throws(BasaltError) -> AdditiveReport1203 {
        let (n, d, k) = (yc.count, bases.count, bases[0].rawMeans.count)
        let p = d * k
        var btb = Array(repeating: 0.0, count: p * p)
        var bty = Array(repeating: 0.0, count: p)
        for i in 0 ..< n {
            let flat = (0 ..< d).flatMap { bases[$0].centered[i] }
            for a in 0 ..< p where flat[a] != 0.0 {
                bty[a] += flat[a] * yc[i]
                for b in 0 ... a { btb[a * p + b] += flat[a] * flat[b] }
            }
        }
        for a in 0 ..< p { for b in (a + 1) ..< p { btb[a * p + b] = btb[b * p + a] } }
        let lambdas = request.config.lambda.map { [$0] } ?? [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]
        var best = (gcv: Double.infinity, reml: 0.0, lam: 1.0, edf: Double(p), beta: Array(repeating: 0.0, count: p))
        for lam in lambdas {
            let eval = try evaluateJointLambda(btb: btb, bty: bty, penalty: penalty, bases: bases, yc: yc, lambda: lam)
            if eval.gcv < best.gcv { best = eval }
        }
        let betas = (0 ..< d).map { Array(best.beta[($0 * k) ..< (($0 + 1) * k)]) }
        let comps = buildSplineComponents(bases: bases, betas: betas, lambda: best.lam)
        var raw = AdditiveDiagnostics1203.Raw(trainMSE: 0, trainR2: 0, activeFeatureCount: 0)
        raw.selectedLambda = best.lam; raw.gcvScore = best.gcv; raw.remlScore = best.reml; raw.effectiveDegreesOfFreedom = best.edf
        return emitSplineReport(request: request, components: comps, intercept: yMean, stats: AdditiveDiagnostics1203(raw))
    }

    private static func evaluateJointLambda(
        btb: [Double], bty: [Double], penalty: [Double], bases: [BSplineBasis1203.FeatureBasis], yc: [Double], lambda: Double
    ) throws(BasaltError) -> (gcv: Double, reml: Double, lam: Double, edf: Double, beta: [Double]) {
        let (d, k, n) = (bases.count, bases[0].rawMeans.count, yc.count)
        let p = d * k
        var mat = btb
        for j in 0 ..< d {
            let off = j * k
            for a in 0 ..< k { for b in 0 ..< k { mat[(off + a) * p + (off + b)] += lambda * penalty[a * k + b] } }
        }
        let solved = try AdditiveMath1203.solveSPD(matrix: mat, dim: p, rhs: bty, initialRidge: 1e-8)
        let edf = (0 ..< p).reduce(0.0) { acc, col in
            acc + AdditiveMath1203.choleskySolve(lower: solved.lower, dim: p, rhs: (0 ..< p).map { btb[$0 * p + col] })[col]
        }
        var rss = 0.0
        for i in 0 ..< n {
            var pred = 0.0
            for j in 0 ..< d { pred += AdditiveMath1203.dot(bases[j].centered[i], Array(solved.solution[(j * k) ..< ((j + 1) * k)])) }
            rss += (yc[i] - pred) * (yc[i] - pred)
        }
        let denom = max(1e-6, 1.0 - edf / Double(n))
        let gcv = (rss / Double(n)) / (denom * denom)
        let logDetA = 2.0 * (0 ..< p).reduce(0.0) { $0 + Foundation.log(max(1e-15, solved.lower[$1 * p + $1])) }
        let sigma2 = max(1e-12, rss / max(1.0, Double(n) - edf))
        let reml = 0.5 * max(1.0, Double(n - d)) * Foundation.log(sigma2) + 0.5 * logDetA - 0.5 * Double(d * max(1, k - 2)) * Foundation.log(max(1e-12, lambda))
        return (gcv, reml, lambda, edf, solved.solution)
    }
}

extension SplineGAMCore {
    private static func fitBackfittingSpline(
        request: AdditiveFitRequest1203, bases: [BSplineBasis1203.FeatureBasis], penalty: [Double], yMean: Double, yc: [Double]
    ) throws(BasaltError) -> AdditiveReport1203 {
        let (n, d, k) = (yc.count, bases.count, bases[0].rawMeans.count)
        var betas = Array(repeating: Array(repeating: 0.0, count: k), count: d)
        var fitted = Array(repeating: Array(repeating: 0.0, count: n), count: d)
        var lambdas = Array(repeating: request.config.lambda ?? 0.1, count: d)
        var edfs = Array(repeating: 0.0, count: d)
        var residual = yc
        var iters = 0
        for iter in 1 ... min(request.config.maxIterations, 40) {
            iters = iter
            var maxDelta = 0.0
            for j in 0 ..< d {
                for i in 0 ..< n { residual[i] += fitted[j][i] }
                let fit1D = try fit1DGCVSpline(basis: bases[j], penalty: penalty, residual: residual, fixedLambda: iter == 1 ? request.config.lambda : lambdas[j])
                lambdas[j] = fit1D.lambda; edfs[j] = fit1D.edf
                for i in 0 ..< n {
                    maxDelta = max(maxDelta, abs(fit1D.values[i] - fitted[j][i]))
                    fitted[j][i] = fit1D.values[i]; residual[i] -= fit1D.values[i]
                }
                betas[j] = fit1D.beta
            }
            if maxDelta < 1e-6 { break }
        }
        let lamMean = AdditiveMath1203.mean(lambdas)
        let comps = buildSplineComponents(bases: bases, betas: betas, lambda: lamMean)
        let edfSum = edfs.reduce(0.0, +)
        let rss = residual.reduce(0.0) { $0 + $1 * $1 }
        let denom = max(1e-6, 1.0 - edfSum / Double(n))
        var raw = AdditiveDiagnostics1203.Raw(trainMSE: 0, trainR2: 0, activeFeatureCount: 0)
        raw.selectedLambda = lamMean; raw.gcvScore = (rss / Double(n)) / (denom * denom); raw.effectiveDegreesOfFreedom = edfSum; raw.iterationsUsed = iters
        return emitSplineReport(request: request, components: comps, intercept: yMean, stats: AdditiveDiagnostics1203(raw))
    }

    private static func fit1DGCVSpline(
        basis: BSplineBasis1203.FeatureBasis, penalty: [Double], residual: [Double], fixedLambda: Double?
    ) throws(BasaltError) -> (beta: [Double], values: [Double], lambda: Double, edf: Double) {
        let (n, k) = (residual.count, basis.rawMeans.count)
        var btb = Array(repeating: 0.0, count: k * k)
        var btr = Array(repeating: 0.0, count: k)
        for i in 0 ..< n {
            for a in 0 ..< k {
                btr[a] += basis.centered[i][a] * residual[i]
                for b in 0 ... a { btb[a * k + b] += basis.centered[i][a] * basis.centered[i][b] }
            }
        }
        for a in 0 ..< k { for b in (a + 1) ..< k { btb[a * k + b] = btb[b * k + a] } }
        let cands = fixedLambda.map { [$0] } ?? [1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0]
        var best = (gcv: Double.infinity, beta: Array(repeating: 0.0, count: k), vals: Array(repeating: 0.0, count: n), lam: 0.1, edf: 1.0)
        for lam in cands {
            var mat = btb
            for idx in 0 ..< (k * k) { mat[idx] += lam * penalty[idx] }
            let solved = try AdditiveMath1203.solveSPD(matrix: mat, dim: k, rhs: btr, initialRidge: 1e-8)
            let edf = (0 ..< k).reduce(0.0) { acc, c in
                acc + AdditiveMath1203.choleskySolve(lower: solved.lower, dim: k, rhs: (0 ..< k).map { btb[$0 * k + c] })[c]
            }
            let vals = basis.centered.map { AdditiveMath1203.dot($0, solved.solution) }
            let rss = zip(residual, vals).reduce(0.0) { $0 + ($1.0 - $1.1) * ($1.0 - $1.1) }
            let denom = max(1e-6, 1.0 - edf / Double(n))
            let gcv = (rss / Double(n)) / (denom * denom)
            if gcv < best.gcv { best = (gcv, solved.solution, vals, lam, edf) }
        }
        return (best.beta, best.vals, best.lam, best.edf)
    }
}

enum SparseAdditiveSolver1203: Sendable {
    static func fitSpAM(_ request: AdditiveFitRequest1203) throws(BasaltError) -> AdditiveReport1203 {
        let samples = request.dataset.samples
        let k = SplineGAMCore.resolvedBasisCount(config: request.config, sampleCount: samples.count)
        let bases = SplineGAMCore.buildFeatureBases(samples: samples, k: k, degree: request.config.splineDegree)
        let pen = BSplineBasis1203.secondDifferencePenalty(basisCount: k)
        let (yMean, yScale, yNorm) = normalizedTargets(request.dataset.targets)
        var factors: [[Double]] = []
        for basis in bases { factors.append(try buildSmoothFactor(basis: basis, penalty: pen, smoothWeight: 2e-3)) }
        let (betas, iters) = runBackfitting(bases: bases, yNorm: yNorm, maxIterations: request.config.maxIterations) { j, residual, _ in
            spamStep(basis: bases[j], lower: factors[j], residual: residual, lambda: request.config.sparsityLambda)
        }
        let comps = SplineGAMCore.buildSplineComponents(bases: bases, betas: betas.map { $0.map { $0 * yScale } }, lambda: request.config.sparsityLambda)
        var raw = AdditiveDiagnostics1203.Raw(trainMSE: 0, trainR2: 0, activeFeatureCount: 0)
        raw.selectedLambda = request.config.sparsityLambda; raw.iterationsUsed = iters
        return SplineGAMCore.emitSplineReport(request: request, components: comps, intercept: yMean, stats: AdditiveDiagnostics1203(raw))
    }

    static func fitHDAM(_ request: AdditiveFitRequest1203) throws(BasaltError) -> AdditiveReport1203 {
        let samples = request.dataset.samples
        let k = SplineGAMCore.resolvedBasisCount(config: request.config, sampleCount: samples.count)
        let bases = SplineGAMCore.buildFeatureBases(samples: samples, k: k, degree: request.config.splineDegree)
        let pen = BSplineBasis1203.secondDifferencePenalty(basisCount: k)
        let (yMean, yScale, yNorm) = normalizedTargets(request.dataset.targets)
        let smoothLam = max(1e-4, request.config.lambda ?? 2e-3)
        var factors: [[Double]] = []
        var whitened: [[[Double]]] = []
        for basis in bases {
            let lower = try buildSmoothFactor(basis: basis, penalty: pen, smoothWeight: smoothLam)
            factors.append(lower)
            whitened.append(basis.centered.map { AdditiveMath1203.choleskySolveLower(lower: lower, dim: k, rhs: $0) })
        }
        let (gammas, iters) = runBackfitting(bases: bases, yNorm: yNorm, maxIterations: request.config.maxIterations) { j, residual, cur in
            hdamStep(whitened: whitened[j], gamma: cur, residual: residual, lambda1: request.config.sparsityLambda)
        }
        let betas = (0 ..< bases.count).map { j in solveTransposeUpper(lower: factors[j], dim: k, rhs: gammas[j]).map { $0 * yScale } }
        let comps = SplineGAMCore.buildSplineComponents(bases: bases, betas: betas, lambda: request.config.sparsityLambda)
        var raw = AdditiveDiagnostics1203.Raw(trainMSE: 0, trainR2: 0, activeFeatureCount: 0)
        raw.selectedLambda = request.config.sparsityLambda; raw.iterationsUsed = iters
        return SplineGAMCore.emitSplineReport(request: request, components: comps, intercept: yMean, stats: AdditiveDiagnostics1203(raw))
    }

    private static func normalizedTargets(_ targets: [Double]) -> (mean: Double, scale: Double, norm: [Double]) {
        let mu = AdditiveMath1203.mean(targets)
        let sd = max(1e-12, Foundation.sqrt(AdditiveMath1203.variance(targets, mean: mu)))
        return (mu, sd, targets.map { ($0 - mu) / sd })
    }

    private static func runBackfitting(
        bases: [BSplineBasis1203.FeatureBasis], yNorm: [Double], maxIterations: Int,
        stepFn: (Int, [Double], [Double]) -> ([Double], [Double])
    ) -> (params: [[Double]], iterations: Int) {
        let (n, d, k) = (yNorm.count, bases.count, bases[0].rawMeans.count)
        var params = Array(repeating: Array(repeating: 0.0, count: k), count: d)
        var fitted = Array(repeating: Array(repeating: 0.0, count: n), count: d)
        var residual = yNorm
        var iters = 0
        for iter in 1 ... maxIterations {
            iters = iter
            var maxDelta = 0.0
            for j in 0 ..< d {
                for i in 0 ..< n { residual[i] += fitted[j][i] }
                let (nextParam, nextVals) = stepFn(j, residual, params[j])
                for i in 0 ..< n {
                    maxDelta = max(maxDelta, abs(nextVals[i] - fitted[j][i]))
                    fitted[j][i] = nextVals[i]; residual[i] -= nextVals[i]
                }
                params[j] = nextParam
            }
            if maxDelta < 1e-7 { break }
        }
        return (params, iters)
    }

    static func buildSmoothFactor(basis: BSplineBasis1203.FeatureBasis, penalty: [Double], smoothWeight: Double) throws(BasaltError) -> [Double] {
        let n = Double(basis.centered.count)
        let k = basis.rawMeans.count
        var mat = Array(repeating: 0.0, count: k * k)
        for row in basis.centered { for a in 0 ..< k { for b in 0 ... a { mat[a * k + b] += (row[a] * row[b]) / n } } }
        for a in 0 ..< k {
            for b in 0 ..< k {
                if b > a { mat[a * k + b] = mat[b * k + a] }
                mat[a * k + b] += smoothWeight * penalty[a * k + b]
            }
        }
        guard let lower = AdditiveMath1203.choleskyFactorize(mat, dim: k, ridge: 1e-6) else {
            throw .inferenceError("additive: smoother Cholesky failed")
        }
        return lower
    }

    private static func spamStep(basis: BSplineBasis1203.FeatureBasis, lower: [Double], residual: [Double], lambda: Double) -> ([Double], [Double]) {
        let (n, k) = (residual.count, basis.rawMeans.count)
        var btr = Array(repeating: 0.0, count: k)
        for i in 0 ..< n { for a in 0 ..< k { btr[a] += basis.centered[i][a] * residual[i] / Double(n) } }
        let rawBeta = AdditiveMath1203.choleskySolve(lower: lower, dim: k, rhs: btr)
        let rawVals = basis.centered.map { AdditiveMath1203.dot($0, rawBeta) }
        let norm = Foundation.sqrt(rawVals.reduce(0.0) { $0 + $1 * $1 } / Double(max(1, n)))
        let shrink = norm > 1e-12 ? max(0.0, 1.0 - lambda / norm) : 0.0
        return shrink == 0.0 ? (Array(repeating: 0.0, count: k), Array(repeating: 0.0, count: n)) : (rawBeta.map { $0 * shrink }, rawVals.map { $0 * shrink })
    }

    private static func hdamStep(whitened w: [[Double]], gamma: [Double], residual: [Double], lambda1: Double) -> ([Double], [Double]) {
        let (n, k) = (residual.count, gamma.count)
        var g0 = Array(repeating: 0.0, count: k)
        for i in 0 ..< n { for a in 0 ..< k { g0[a] += w[i][a] * residual[i] / Double(n) } }
        if AdditiveMath1203.dot(g0, g0) <= lambda1 * lambda1 { return (Array(repeating: 0.0, count: k), Array(repeating: 0.0, count: n)) }
        var g = gamma
        for _ in 0 ..< 12 {
            var grad = Array(repeating: 0.0, count: k)
            for i in 0 ..< n {
                let err = AdditiveMath1203.dot(w[i], g) - residual[i]
                for a in 0 ..< k { grad[a] += w[i][a] * err / Double(n) }
            }
            let cand = (0 ..< k).map { g[$0] - 0.5 * grad[$0] }
            let nrm = Foundation.sqrt(AdditiveMath1203.dot(cand, cand))
            let shrink = nrm > 1e-12 ? max(0.0, 1.0 - 0.5 * lambda1 / nrm) : 0.0
            for a in 0 ..< k { g[a] = shrink * cand[a] }
        }
        return (g, w.map { AdditiveMath1203.dot($0, g) })
    }

    private static func solveTransposeUpper(lower l: [Double], dim k: Int, rhs y: [Double]) -> [Double] {
        var x = Array(repeating: 0.0, count: k)
        for i in stride(from: k - 1, through: 0, by: -1) {
            var sum = y[i]
            for c in (i + 1) ..< k { sum -= l[c * k + i] * x[c] }
            x[i] = sum / l[i * k + i]
        }
        return x
    }
}

private enum COSSOSolver1203: Sendable {
    struct GramData: Sendable { let anchors: [Double]; let rawK: [Double]; let scaledCentered: [Double]; let scale: Double }

    static func fit(_ request: AdditiveFitRequest1203) throws(BasaltError) -> AdditiveReport1203 {
        let samples = request.dataset.samples
        let targets = request.dataset.targets
        let d = samples[0].count
        let (mins, maxs) = AdditiveMath1203.columnRanges(samples)
        let subIdx = samples.count > 160 ? (0 ..< 160).map { ($0 * (samples.count - 1)) / 159 } : Array(0 ..< samples.count)
        let m = subIdx.count
        let subY = subIdx.map { targets[$0] }
        let yMean = AdditiveMath1203.mean(subY)
        let yScale = max(1e-12, Foundation.sqrt(AdditiveMath1203.variance(subY, mean: yMean)))
        let yNorm = subY.map { ($0 - yMean) / yScale }
        let gramData: [GramData] = (0 ..< d).map { j in
            buildGram(anchors: subIdx.map { SobolevKernel1203.unitScale(samples[$0][j], min: mins[j], max: maxs[j]) })
        }
        let tau0 = max(1e-4, request.config.lambda ?? 0.03)
        var theta = Array(repeating: 1.0, count: d)
        var alpha = Array(repeating: 0.0, count: m)
        var iters = 0
        for iter in 1 ... min(16, request.config.maxIterations) {
            iters = iter
            alpha = try solveDual(grams: gramData, theta: theta, yNorm: yNorm, tau0: tau0, dim: m)
            let nextTheta = updateGarrote(grams: gramData, alpha: alpha, yNorm: yNorm, theta: theta, tau0: tau0, lambda: request.config.sparsityLambda)
            let diff = zip(theta, nextTheta).reduce(0.0) { max($0, abs($1.0 - $1.1)) }
            theta = nextTheta
            if diff < 1e-6 { break }
        }
        alpha = try solveDual(grams: gramData, theta: theta, yNorm: yNorm, tau0: tau0, dim: m)
        let comps = buildComponents(grams: gramData, theta: theta, alpha: alpha, mins: mins, maxs: maxs, yScale: yScale)
        var raw = AdditiveDiagnostics1203.Raw(trainMSE: 0, trainR2: 0, activeFeatureCount: 0)
        raw.selectedLambda = request.config.sparsityLambda; raw.iterationsUsed = iters
        return AdditiveReportBuilder1203.buildScalarAdditiveReport(
            request: request,
            meta: AdditiveReportBuilder1203.ScalarFitMeta(intercept: yMean, activeFlags: comps.map(\.active), representation: .kernel(comps), stats: AdditiveDiagnostics1203(raw)),
            evalFeature: { j, x in BSplineBasis1203.evaluateKernel(component: comps[j], at: x) }
        )
    }

    private static func buildGram(anchors: [Double]) -> GramData {
        let m = anchors.count
        var rawK = Array(repeating: 0.0, count: m * m)
        var colMeans = Array(repeating: 0.0, count: m)
        for i in 0 ..< m {
            for j in 0 ... i {
                let v = SobolevKernel1203.evaluate(anchors[i], anchors[j], order: 2)
                rawK[i * m + j] = v; rawK[j * m + i] = v
            }
        }
        for i in 0 ..< m { for j in 0 ..< m { colMeans[j] += rawK[i * m + j] / Double(m) } }
        let grandMean = AdditiveMath1203.mean(colMeans)
        var centered = Array(repeating: 0.0, count: m * m)
        var trace = 0.0
        for i in 0 ..< m {
            for j in 0 ..< m { centered[i * m + j] = rawK[i * m + j] - colMeans[i] - colMeans[j] + grandMean }
            trace += max(0.0, centered[i * m + i])
        }
        let scale = trace > 1e-12 ? Double(m) / trace : 1.0
        for idx in 0 ..< (m * m) { centered[idx] *= scale }
        return GramData(anchors: anchors, rawK: rawK, scaledCentered: centered, scale: scale)
    }

    private static func solveDual(grams: [GramData], theta: [Double], yNorm: [Double], tau0: Double, dim m: Int) throws(BasaltError) -> [Double] {
        var mat = Array(repeating: 0.0, count: m * m)
        for (j, th) in theta.enumerated() where th > 1e-12 {
            for idx in 0 ..< (m * m) { mat[idx] += th * grams[j].scaledCentered[idx] }
        }
        return try AdditiveMath1203.solveSPD(matrix: mat, dim: m, rhs: yNorm, initialRidge: Double(m) * tau0).solution
    }

    private static func updateGarrote(
        grams: [GramData], alpha: [Double], yNorm: [Double], theta initTheta: [Double], tau0: Double, lambda: Double
    ) -> [Double] {
        let (d, m) = (grams.count, yNorm.count)
        let gVecs: [[Double]] = (0 ..< d).map { j in
            (0 ..< m).map { i in (0 ..< m).reduce(0.0) { $0 + grams[j].scaledCentered[i * m + $1] * alpha[$1] } }
        }
        let gNorms = gVecs.map { $0.reduce(0.0) { $0 + $1 * $1 } / Double(max(1, m)) }
        let rkhsPen = gVecs.map { 0.5 * tau0 * AdditiveMath1203.dot(alpha, $0) }
        var theta = initTheta
        var pred = (0 ..< m).map { i in (0 ..< d).reduce(0.0) { $0 + theta[$1] * gVecs[$1][i] } }
        for _ in 0 ..< 20 {
            for j in 0 ..< d {
                let dotRes = (0 ..< m).reduce(0.0) { $0 + gVecs[j][$1] * (yNorm[$1] - (pred[$1] - theta[j] * gVecs[j][$1])) / Double(m) }
                let penalty = rkhsPen[j] + 0.5 * lambda * Foundation.sqrt(gNorms[j])
                let next = max(0.0, (dotRes - penalty) / (gNorms[j] + 1e-10))
                let delta = next - theta[j]
                if delta != 0.0 { for i in 0 ..< m { pred[i] += delta * gVecs[j][i] }; theta[j] = next }
            }
        }
        return theta
    }

    private static func buildComponents(
        grams: [GramData], theta: [Double], alpha: [Double], mins: [Double], maxs: [Double], yScale: Double
    ) -> [KernelComponent1203] {
        let m = alpha.count
        return theta.enumerated().map { j, th in
            let active = th > 1e-9
            let weights = active ? alpha.map { $0 * th * yScale * grams[j].scale } : Array(repeating: 0.0, count: m)
            let rawVals = active ? (0 ..< m).map { i in AdditiveMath1203.dot(Array(grams[j].rawK[(i * m) ..< ((i + 1) * m)]), weights) } : Array(repeating: 0.0, count: m)
            let offset = AdditiveMath1203.mean(rawVals)
            return KernelComponent1203(KernelComponent1203.Raw(
                featureIndex: j, anchors: grams[j].anchors, weights: weights, centerOffset: offset,
                domainMin: mins[j], domainMax: maxs[j], order: 2, theta: th,
                l2Norm: Foundation.sqrt(AdditiveMath1203.variance(rawVals, mean: offset)), active: active
            ))
        }
    }
}
