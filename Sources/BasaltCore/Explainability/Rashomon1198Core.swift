import Foundation

public struct RashomonOptions1198: Sendable, Equatable, Codable {
    public var ridge: Double
    public var epsilon: Double
    public var relativeEpsilon: Bool
    public var representativeCount: Int
    public var seed: UInt64
    public var fitIntercept: Bool

    public init(
        ridge: Double = 1e-4,
        epsilon: Double = 0.05,
        relativeEpsilon: Bool = true,
        representativeCount: Int = 5,
        seed: UInt64 = 42,
        fitIntercept: Bool = true
    ) {
        self.ridge = ridge
        self.epsilon = epsilon
        self.relativeEpsilon = relativeEpsilon
        self.representativeCount = representativeCount
        self.seed = seed
        self.fitIntercept = fitIntercept
    }

    public func validate() throws(BasaltError) {
        guard ridge.isFinite, ridge >= 0.0, epsilon.isFinite, epsilon > 0.0 else {
            throw .invalidRequestStructure(details: "rashomon: ridge must be >= 0 and epsilon must be > 0")
        }
        guard (1 ... 64).contains(representativeCount) else {
            throw .invalidRequestStructure(details: "rashomon: representativeCount must be in 1...64")
        }
    }
}

public struct RashomonRequest1198: Sendable, Equatable, Codable {
    public var featureNames: [String]?
    public var samples: [[Double]]
    public var targets: [Double]
    public var options: RashomonOptions1198

    public init(
        samples: [[Double]],
        targets: [Double],
        featureNames: [String]? = nil,
        options: RashomonOptions1198 = RashomonOptions1198()
    ) {
        self.samples = samples
        self.targets = targets
        self.featureNames = featureNames
        self.options = options
    }

    public func validate() throws(BasaltError) {
        guard !samples.isEmpty, samples.count <= 8192, samples.count == targets.count else {
            throw .invalidRequestStructure(details: "rashomon: invalid sample/target row counts")
        }
        let d = samples[0].count
        guard (1 ... 32).contains(d) else {
            throw .invalidRequestStructure(details: "rashomon: feature count must be in 1...32")
        }
        if let featureNames, featureNames.count != d {
            throw .invalidRequestStructure(details: "rashomon: featureNames count mismatch")
        }
        for row in samples {
            guard row.count == d, row.allSatisfy(\.isFinite) else {
                throw .invalidRequestStructure(details: "rashomon: non-finite or ragged sample row")
            }
        }
        guard targets.allSatisfy(\.isFinite) else {
            throw .invalidRequestStructure(details: "rashomon: targets must be finite")
        }
        try options.validate()
    }
}

public struct RashomonFeatureBound1198: Sendable, Equatable, Codable {
    public var featureIndex: Int
    public var variableID: String
    public var optimalWeight: Double
    public var minWeight: Double
    public var maxWeight: Double
    public var minImportance: Double = 0.0
    public var maxImportance: Double = 0.0
    public var containsZero: Bool = false

    public init(featureIndex: Int, variableID: String, optimalWeight: Double, minWeight: Double, maxWeight: Double) {
        self.featureIndex = featureIndex
        self.variableID = variableID
        self.optimalWeight = optimalWeight
        self.minWeight = minWeight
        self.maxWeight = maxWeight
    }
}

public struct RashomonRepresentative1198: Sendable, Equatable, Codable {
    public var index: Int
    public var weights: [Double]
    public var intercept: Double
    public var loss: Double
    public var lossDelta: Double
    public var minDistanceToPeers: Double = 0.0
    public var l0Sparsity: Int = 0

    public init(index: Int, weights: [Double], intercept: Double, loss: Double, lossDelta: Double) {
        self.index = index
        self.weights = weights
        self.intercept = intercept
        self.loss = loss
        self.lossDelta = lossDelta
    }
}

public struct RashomonEllipsoid1198: Sendable, Equatable, Codable {
    public var optimalWeights: [Double]
    public var optimalIntercept: Double
    public var optimalLoss: Double
    public var lossThreshold: Double
    public var epsilonAbsolute: Double
    public var eigenvalues: [Double] = []
    public var semiAxisLengths: [Double] = []
    public var principalAxes: [[Double]] = []
    public var conditionNumber: Double = 1.0
    public var logVolumeProxy: Double = 0.0

    public init(optimalWeights: [Double], optimalIntercept: Double, optimalLoss: Double, lossThreshold: Double, epsilonAbsolute: Double) {
        self.optimalWeights = optimalWeights
        self.optimalIntercept = optimalIntercept
        self.optimalLoss = optimalLoss
        self.lossThreshold = lossThreshold
        self.epsilonAbsolute = epsilonAbsolute
    }
}

public struct RashomonReport1198: Sendable, Equatable, Codable {
    public var variableIDs: [String]
    public var ellipsoid: RashomonEllipsoid1198
    public var featureBounds: [RashomonFeatureBound1198]
    public var representatives: [RashomonRepresentative1198]
    public var ambiguousFeatureIndices: [Int]
    public var identifiabilityRatio: Double = 1.0
    public var diversityScore: Double = 0.0

    public init(
        variableIDs: [String],
        ellipsoid: RashomonEllipsoid1198,
        featureBounds: [RashomonFeatureBound1198],
        representatives: [RashomonRepresentative1198],
        ambiguousFeatureIndices: [Int]
    ) {
        self.variableIDs = variableIDs
        self.ellipsoid = ellipsoid
        self.featureBounds = featureBounds
        self.representatives = representatives
        self.ambiguousFeatureIndices = ambiguousFeatureIndices
    }
}

public struct SuppressorReport: Sendable, Equatable, Codable {
    public var naiveWeights: [Double]
    public var purifiedWeights: [Double]
    public var naiveVariances: [Double]
    public var purifiedVariances: [Double]
    public var vifScores: [Double]
    public var uniqueR2Scores: [Double]
    public var suppressorIndices: [Int]
    public var correlationClusters: [[Int]] = []
    public var clusterWeights: [Double] = []
    public var naiveMSE: Double = 0.0
    public var purifiedMSE: Double = 0.0

    public init(naiveWeights: [Double], purifiedWeights: [Double], vifScores: [Double], uniqueR2Scores: [Double], suppressorIndices: [Int]) {
        self.naiveWeights = naiveWeights
        self.purifiedWeights = purifiedWeights
        self.naiveVariances = Array(repeating: 0.0, count: naiveWeights.count)
        self.purifiedVariances = Array(repeating: 0.0, count: purifiedWeights.count)
        self.vifScores = vifScores
        self.uniqueR2Scores = uniqueR2Scores
        self.suppressorIndices = suppressorIndices
    }
}

package struct JacobiEigenResult1198: Sendable {
    package let eigenvalues: [Double]
    package let eigenvectors: [[Double]]

    package func inverseMatrix(floor: Double = 1e-12) -> [Double] {
        let d = eigenvalues.count
        var out = Array(repeating: 0.0, count: d * d)
        for k in 0 ..< d {
            let inv = 1.0 / max(eigenvalues[k], floor)
            for i in 0 ..< d {
                let vi = eigenvectors[k][i]
                for j in 0 ..< d { out[i * d + j] += inv * vi * eigenvectors[k][j] }
            }
        }
        return out
    }

    package func inverseSqrtMatrix(floor: Double = 1e-12) -> [Double] {
        let d = eigenvalues.count
        var out = Array(repeating: 0.0, count: d * d)
        for k in 0 ..< d {
            let invRoot = 1.0 / Foundation.sqrt(max(eigenvalues[k], floor))
            for i in 0 ..< d {
                let vi = eigenvectors[k][i]
                for j in 0 ..< d { out[i * d + j] += invRoot * vi * eigenvectors[k][j] }
            }
        }
        return out
    }
}

package enum SymmetricMatrixOps1198: Sendable {
    package static func jacobiEigen(symmetric matrix: [Double], dim d: Int, maxSweeps: Int = 64) -> JacobiEigenResult1198 {
        var a = matrix
        var v = Array(repeating: 0.0, count: d * d)
        for i in 0 ..< d { v[i * d + i] = 1.0 }
        for _ in 0 ..< maxSweeps {
            var maxOff = 0.0; var p = 0; var q = 1
            for i in 0 ..< d {
                for j in (i + 1) ..< d where abs(a[i * d + j]) > maxOff {
                    maxOff = abs(a[i * d + j]); p = i; q = j
                }
            }
            if maxOff <= 1e-13 { break }
            rotateJacobi(&a, vectors: &v, dim: d, p: p, q: q)
        }
        let pairs = (0 ..< d).map { col in (a[col * d + col], (0 ..< d).map { v[$0 * d + col] }) }.sorted { $0.0 > $1.0 }
        return JacobiEigenResult1198(eigenvalues: pairs.map(\.0), eigenvectors: pairs.map(\.1))
    }

    private static func rotateJacobi(_ a: inout [Double], vectors v: inout [Double], dim d: Int, p: Int, q: Int) {
        let apq = a[p * d + q]
        guard abs(apq) > 0.0 else { return }
        let tau = (a[q * d + q] - a[p * d + p]) / (2.0 * apq)
        let t = tau >= 0.0 ? 1.0 / (tau + Foundation.sqrt(1.0 + tau * tau)) : -1.0 / (-tau + Foundation.sqrt(1.0 + tau * tau))
        let c = 1.0 / Foundation.sqrt(1.0 + t * t); let s = t * c
        a[p * d + p] -= t * apq; a[q * d + q] += t * apq; a[p * d + q] = 0.0; a[q * d + p] = 0.0
        for r in 0 ..< d where r != p && r != q {
            let arp = a[r * d + p]; let arq = a[r * d + q]
            a[r * d + p] = c * arp - s * arq; a[p * d + r] = a[r * d + p]
            a[r * d + q] = s * arp + c * arq; a[q * d + r] = a[r * d + q]
        }
        for r in 0 ..< d {
            let vrp = v[r * d + p]; let vrq = v[r * d + q]
            v[r * d + p] = c * vrp - s * vrq; v[r * d + q] = s * vrp + c * vrq
        }
    }

    package static func multiplySquare(_ m: [Double], vector x: [Double], dim d: Int) -> [Double] {
        (0 ..< d).map { i in (0 ..< d).reduce(0.0) { $0 + m[i * d + $1] * x[$1] } }
    }
}

public enum Rashomon1198Core: Sendable {
    public static func analyze(_ request: RashomonRequest1198) throws(BasaltError) -> RashomonReport1198 {
        try request.validate()
        let d = request.samples[0].count
        let names = request.featureNames ?? (0 ..< d).map { "x\($0)" }
        let centered = centerDesign(samples: request.samples, targets: request.targets, fitIntercept: request.options.fitIntercept)
        let gram = buildHessianHalf(x: centered.x, y: centered.y, ridge: max(request.options.ridge, 1e-10), dim: d)
        let eigen = SymmetricMatrixOps1198.jacobiEigen(symmetric: gram.q, dim: d)
        let floor = max(1e-12, request.options.ridge)
        let qInv = eigen.inverseMatrix(floor: floor)
        let wStar = SymmetricMatrixOps1198.multiplySquare(qInv, vector: gram.xty, dim: d)
        let bStar = centered.yMean - zip(centered.xMean, wStar).reduce(0.0) { $0 + $1.0 * $1.1 }
        let lStar = evaluateLoss(samples: request.samples, targets: request.targets, weights: wStar, intercept: bStar, ridge: request.options.ridge)
        let epsAbs = request.options.relativeEpsilon ? max(request.options.epsilon * max(lStar, 1e-6), 1e-10) : request.options.epsilon
        let ctx = SolveContext(request: request, centered: centered, eigen: eigen, qInv: qInv, wStar: wStar, bStar: bStar, lStar: lStar, epsAbs: epsAbs, floor: floor)
        let bounds = buildBounds(names: names, ctx: ctx)
        let reps = selectDiverseRepresentatives(ctx)
        let ambiguous = bounds.filter(\.containsZero).map(\.featureIndex)
        var report = RashomonReport1198(
            variableIDs: names, ellipsoid: buildEllipsoid(ctx), featureBounds: bounds,
            representatives: reps, ambiguousFeatureIndices: ambiguous
        )
        report.identifiabilityRatio = Double(d - ambiguous.count) / Double(d)
        report.diversityScore = computeMeanPairwiseDistance(reps.map(\.weights))
        return report
    }

    public static func analyzeRubric(
        rubric: RubricDefinition,
        pairs: [PreferencePair],
        options: RashomonOptions1198 = RashomonOptions1198(),
        judge: RubricSyncJudge? = nil
    ) throws(BasaltError) -> RashomonReport1198 {
        try rubric.validate(prefix: "rubric")
        guard !pairs.isEmpty else {
            throw .invalidRequestStructure(details: "rashomon: pairs cannot be empty for rubric analysis")
        }
        let evaluator = RubricEvaluator(rubric: rubric, syncJudge: judge)
        let samples: [[Double]] = pairs.map { pair in
            let task = RLVRTask(prompt: pair.prompt, answer: pair.chosen)
            let chosen = evaluator.evaluateSync(task: task, response: pair.chosen).criteria
            let rejected = evaluator.evaluateSync(task: task, response: pair.rejected).criteria
            return zip(chosen, rejected).map { $0.score - $1.score }
        }
        var opts = options
        opts.fitIntercept = false
        return try analyze(RashomonRequest1198(
            samples: samples, targets: Array(repeating: 1.0, count: pairs.count),
            featureNames: rubric.criteria.map(\.id), options: opts
        ))
    }

    public static func evaluateLoss(
        samples: [[Double]],
        targets: [Double],
        weights: [Double],
        intercept: Double,
        ridge: Double
    ) -> Double {
        let n = Double(samples.count)
        var sse = 0.0
        for i in samples.indices {
            let diff = intercept + zip(samples[i], weights).reduce(0.0) { $0 + $1.0 * $1.1 } - targets[i]
            sse += diff * diff
        }
        return sse / n + ridge * weights.reduce(0.0) { $0 + $1 * $1 }
    }
}

private extension Rashomon1198Core {
    struct CenteredDesign { let x: [[Double]]; let y: [Double]; let xMean: [Double]; let xStd: [Double]; let yMean: Double }
    struct SolveContext {
        let request: RashomonRequest1198; let centered: CenteredDesign; let eigen: JacobiEigenResult1198
        let qInv: [Double]; let wStar: [Double]; let bStar: Double; let lStar: Double; let epsAbs: Double; let floor: Double
    }

    static func centerDesign(samples: [[Double]], targets: [Double], fitIntercept: Bool) -> CenteredDesign {
        let n = samples.count; let d = samples[0].count; let nf = Double(n)
        var xMean = Array(repeating: 0.0, count: d); var yMean = 0.0
        if fitIntercept {
            for i in 0 ..< n { yMean += targets[i]; for j in 0 ..< d { xMean[j] += samples[i][j] } }
            yMean /= nf; for j in 0 ..< d { xMean[j] /= nf }
        }
        var xOut = Array(repeating: Array(repeating: 0.0, count: d), count: n)
        var yOut = Array(repeating: 0.0, count: n); var xSq = Array(repeating: 0.0, count: d)
        for i in 0 ..< n {
            yOut[i] = targets[i] - yMean
            for j in 0 ..< d { let xc = samples[i][j] - xMean[j]; xOut[i][j] = xc; xSq[j] += xc * xc }
        }
        return CenteredDesign(x: xOut, y: yOut, xMean: xMean, xStd: xSq.map { Foundation.sqrt($0 / nf) }, yMean: yMean)
    }

    static func buildHessianHalf(x: [[Double]], y: [Double], ridge: Double, dim d: Int) -> (q: [Double], xty: [Double]) {
        let nf = Double(x.count)
        var q = Array(repeating: 0.0, count: d * d); var xty = Array(repeating: 0.0, count: d)
        for i in x.indices {
            for a in 0 ..< d {
                xty[a] += x[i][a] * y[i]
                for b in 0 ... a { q[a * d + b] += x[i][a] * x[i][b] }
            }
        }
        for a in 0 ..< d {
            xty[a] /= nf
            for b in 0 ... a {
                let v = q[a * d + b] / nf + (a == b ? ridge : 0.0)
                q[a * d + b] = v; q[b * d + a] = v
            }
        }
        return (q, xty)
    }

    static func buildEllipsoid(_ ctx: SolveContext) -> RashomonEllipsoid1198 {
        let safeEigs = ctx.eigen.eigenvalues.map { max($0, ctx.floor) }
        let semiAxes = safeEigs.map { Foundation.sqrt(ctx.epsAbs / $0) }
        var out = RashomonEllipsoid1198(
            optimalWeights: ctx.wStar, optimalIntercept: ctx.bStar, optimalLoss: ctx.lStar,
            lossThreshold: ctx.lStar + ctx.epsAbs, epsilonAbsolute: ctx.epsAbs
        )
        out.eigenvalues = safeEigs; out.semiAxisLengths = semiAxes; out.principalAxes = ctx.eigen.eigenvectors
        out.conditionNumber = safeEigs.max()! / max(safeEigs.min()!, 1e-15)
        out.logVolumeProxy = semiAxes.reduce(0.0) { $0 + Foundation.log(max($1, 1e-15)) }
        return out
    }

    static func buildBounds(names: [String], ctx: SolveContext) -> [RashomonFeatureBound1198] {
        let d = ctx.wStar.count
        return (0 ..< d).map { j in
            let radius = Foundation.sqrt(ctx.epsAbs * max(0.0, ctx.qInv[j * d + j]))
            let wMin = ctx.wStar[j] - radius; let wMax = ctx.wStar[j] + radius
            let containsZero = wMin <= 0.0 && wMax >= 0.0; let scale = ctx.centered.xStd[j]
            var bound = RashomonFeatureBound1198(featureIndex: j, variableID: names[j], optimalWeight: ctx.wStar[j], minWeight: wMin, maxWeight: wMax)
            bound.minImportance = (containsZero ? 0.0 : min(abs(wMin), abs(wMax))) * scale
            bound.maxImportance = max(abs(wMin), abs(wMax)) * scale
            bound.containsZero = containsZero
            return bound
        }
    }

    static func selectDiverseRepresentatives(_ ctx: SolveContext) -> [RashomonRepresentative1198] {
        let d = ctx.wStar.count; let qInvHalf = ctx.eigen.inverseSqrtMatrix(floor: ctx.floor)
        let lossBound = ctx.lStar + ctx.epsAbs
        var candidates: [([Double], Double, Double)] = [(ctx.wStar, ctx.bStar, ctx.lStar)]
        for k in 0 ..< d {
            let step = Foundation.sqrt(ctx.epsAbs / max(ctx.eigen.eigenvalues[k], ctx.floor)) * 0.999
            for sign in [-1.0, 1.0] {
                let w = zip(ctx.wStar, ctx.eigen.eigenvectors[k]).map { $0 + sign * step * $1 }
                appendCandidate(w, ctx: ctx, lossBound: lossBound, into: &candidates)
            }
        }
        var rng = SplitMix64(seed: ctx.request.options.seed)
        for _ in 0 ..< max(32, ctx.request.options.representativeCount * 8) {
            var z = (0 ..< d).map { _ in sampleNormal(&rng) }
            let norm = Foundation.sqrt(max(1e-18, z.reduce(0.0) { $0 + $1 * $1 }))
            let scale = Foundation.sqrt(ctx.epsAbs) * Double.random(in: 0.25 ... 0.995, using: &rng) / norm
            for i in 0 ..< d { z[i] *= scale }
            let delta = SymmetricMatrixOps1198.multiplySquare(qInvHalf, vector: z, dim: d)
            appendCandidate(zip(ctx.wStar, delta).map(+), ctx: ctx, lossBound: lossBound, into: &candidates)
        }
        return farthestFirstSelection(candidates: candidates, targetCount: ctx.request.options.representativeCount, lStar: ctx.lStar)
    }

    static func appendCandidate(_ w: [Double], ctx: SolveContext, lossBound: Double, into candidates: inout [([Double], Double, Double)]) {
        let b = ctx.request.options.fitIntercept ? (ctx.centered.yMean - zip(ctx.centered.xMean, w).reduce(0.0) { $0 + $1.0 * $1.1 }) : 0.0
        let loss = evaluateLoss(samples: ctx.request.samples, targets: ctx.request.targets, weights: w, intercept: b, ridge: ctx.request.options.ridge)
        if loss.isFinite && loss <= lossBound + 1e-12 { candidates.append((w, b, loss)) }
    }

    static func farthestFirstSelection(candidates: [([Double], Double, Double)], targetCount: Int, lStar: Double) -> [RashomonRepresentative1198] {
        let count = min(targetCount, candidates.count); var chosen: [Int] = [0]
        var minD = candidates.map { euclideanDistance($0.0, candidates[0].0) }
        while chosen.count < count {
            guard let best = candidates.indices.filter({ !chosen.contains($0) }).max(by: { minD[$0] < minD[$1] }) else { break }
            chosen.append(best)
            for i in candidates.indices { minD[i] = min(minD[i], euclideanDistance(candidates[i].0, candidates[best].0)) }
        }
        return chosen.enumerated().map { rank, idx in
            let c = candidates[idx]
            var rep = RashomonRepresentative1198(index: rank, weights: c.0, intercept: c.1, loss: c.2, lossDelta: max(0.0, c.2 - lStar))
            rep.minDistanceToPeers = chosen.filter { $0 != idx }.map { euclideanDistance(c.0, candidates[$0].0) }.min() ?? 0.0
            rep.l0Sparsity = c.0.filter { abs($0) > 1e-6 }.count
            return rep
        }
    }

    static func sampleNormal(_ rng: inout SplitMix64) -> Double {
        let u1 = max(1e-12, Double.random(in: 0.0 ... 1.0, using: &rng))
        return Foundation.sqrt(-2.0 * Foundation.log(u1)) * Foundation.cos(2.0 * .pi * Double.random(in: 0.0 ... 1.0, using: &rng))
    }

    static func euclideanDistance(_ a: [Double], _ b: [Double]) -> Double {
        Foundation.sqrt(zip(a, b).reduce(0.0) { $0 + ($1.0 - $1.1) * ($1.0 - $1.1) })
    }

    static func computeMeanPairwiseDistance(_ vectors: [[Double]]) -> Double {
        guard vectors.count >= 2 else { return 0.0 }
        var sum = 0.0; var pairs = 0
        for i in 0 ..< vectors.count { for j in (i + 1) ..< vectors.count { sum += euclideanDistance(vectors[i], vectors[j]); pairs += 1 } }
        return sum / Double(pairs)
    }
}

package enum SuppressorGAM1198Core: Sendable {
    package struct StandardizedData {
        package let xMean: [Double]; package let xScale: [Double]; package let xStd: [[Double]]
        package let yc: [Double]; package let yMean: Double; package let yVar: Double; package let corr: [Double]
    }

    package static func standardize(samples: [[Double]], targets: [Double]) -> StandardizedData {
        let n = samples.count; let d = samples[0].count; let nf = Double(n)
        var xMean = Array(repeating: 0.0, count: d); var yMean = 0.0
        for i in 0 ..< n { yMean += targets[i]; for j in 0 ..< d { xMean[j] += samples[i][j] } }
        yMean /= nf; for j in 0 ..< d { xMean[j] /= nf }
        var xSq = Array(repeating: 0.0, count: d); var ySq = 0.0; var yc = Array(repeating: 0.0, count: n)
        for i in 0 ..< n {
            yc[i] = targets[i] - yMean; ySq += yc[i] * yc[i]
            for j in 0 ..< d { let xc = samples[i][j] - xMean[j]; xSq[j] += xc * xc }
        }
        let xScale = xSq.map { max(1e-12, Foundation.sqrt($0 / nf)) }
        let xStd = samples.map { row in (0 ..< d).map { (row[$0] - xMean[$0]) / xScale[$0] } }
        var corr = Array(repeating: 0.0, count: d * d)
        for row in xStd { for a in 0 ..< d { for b in 0 ... a { corr[a * d + b] += row[a] * row[b] } } }
        for a in 0 ..< d { for b in 0 ... a { let v = corr[a * d + b] / nf; corr[a * d + b] = v; corr[b * d + a] = v } }
        return StandardizedData(xMean: xMean, xScale: xScale, xStd: xStd, yc: yc, yMean: yMean, yVar: ySq / nf, corr: corr)
    }

    package static func solveRidgeWeights(std: StandardizedData, ridge: Double) -> [Double] {
        let d = std.xMean.count; let n = Double(std.xStd.count)
        var regCorr = std.corr
        for i in 0 ..< d { regCorr[i * d + i] += ridge }
        let inv = SymmetricMatrixOps1198.jacobiEigen(symmetric: regCorr, dim: d).inverseMatrix(floor: 1e-12)
        let xty = (0 ..< d).map { j in std.xStd.indices.reduce(0.0) { $0 + std.xStd[$1][j] * std.yc[$1] } / n }
        return SymmetricMatrixOps1198.multiplySquare(inv, vector: xty, dim: d).enumerated().map { $0.element / std.xScale[$0.offset] }
    }

    package static func runSuppressorReport(
        samples: [[Double]],
        targets: [Double],
        ridge: Double,
        suppressorThreshold: Double,
        clusterThreshold: Double
    ) -> (std: StandardizedData, report: SuppressorReport, intercept: Double) {
        let std = standardize(samples: samples, targets: targets)
        let d = std.xMean.count
        let wNaive = solveRidgeWeights(std: std, ridge: max(ridge, 0.05))
        let eigen = SymmetricMatrixOps1198.jacobiEigen(symmetric: std.corr, dim: d)
        let inv = eigen.inverseMatrix(floor: 1e-8)
        let vifs = (0 ..< d).map { inv[$0 * d + $0] }
        let (wPure, uniqueR2, suppressors) = orthogonalPurify(std: std, threshold: suppressorThreshold)
        let clusters = buildCorrelationClusters(corr: std.corr, dim: d, threshold: clusterThreshold)
        let bNaive = std.yMean - zip(std.xMean, wNaive).reduce(0.0) { $0 + $1.0 * $1.1 }
        let bPure = std.yMean - zip(std.xMean, wPure).reduce(0.0) { $0 + $1.0 * $1.1 }
        var sup = SuppressorReport(naiveWeights: wNaive, purifiedWeights: wPure, vifScores: vifs, uniqueR2Scores: uniqueR2, suppressorIndices: suppressors)
        sup.naiveVariances = (0 ..< d).map { pow(wNaive[$0] * std.xScale[$0], 2) }
        sup.purifiedVariances = (0 ..< d).map { pow(wPure[$0] * std.xScale[$0], 2) }
        sup.correlationClusters = clusters
        sup.clusterWeights = clusters.map { g in g.reduce(0.0) { $0 + wPure[$1] } }
        sup.naiveMSE = Rashomon1198Core.evaluateLoss(samples: samples, targets: targets, weights: wNaive, intercept: bNaive, ridge: 0.0)
        sup.purifiedMSE = Rashomon1198Core.evaluateLoss(samples: samples, targets: targets, weights: wPure, intercept: bPure, ridge: 0.0)
        return (std, sup, bPure)
    }

    private static func orthogonalPurify(std: StandardizedData, threshold: Double) -> ([Double], [Double], [Int]) {
        let n = std.xStd.count; let d = std.xMean.count
        let yEnergy = max(1e-15, std.yc.reduce(0.0) { $0 + $1 * $1 })
        let margR2 = (0 ..< d).map { j -> Double in
            let dot = (0 ..< n).reduce(0.0) { $0 + std.xStd[$1][j] * std.yc[$1] }
            let xE = max(1e-15, (0 ..< n).reduce(0.0) { $0 + std.xStd[$1][j] * std.xStd[$1][j] })
            return (dot * dot) / (xE * yEnergy)
        }
        let order = (0 ..< d).sorted { margR2[$0] != margR2[$1] ? margR2[$0] > margR2[$1] : $0 < $1 }
        var basis: [[Double]] = []; var residual = std.yc; var active: [Int] = []
        var uniqueR2 = Array(repeating: 0.0, count: d); var suppressors: [Int] = []
        for j in order {
            var u = (0 ..< n).map { std.xStd[$0][j] }
            for q in basis {
                let proj = zip(u, q).reduce(0.0) { $0 + $1.0 * $1.1 }
                for i in 0 ..< n { u[i] -= proj * q[i] }
            }
            let normSq = u.reduce(0.0) { $0 + $1 * $1 }
            let dotR = zip(u, residual).reduce(0.0) { $0 + $1.0 * $1.1 }
            let deltaR2 = normSq > 1e-12 * Double(n) ? (dotR * dotR) / (normSq * yEnergy) : 0.0
            uniqueR2[j] = deltaR2
            if deltaR2 >= threshold {
                let q = u.map { $0 / Foundation.sqrt(normSq) }
                basis.append(q); active.append(j)
                let qr = zip(q, residual).reduce(0.0) { $0 + $1.0 * $1.1 }
                for i in 0 ..< n { residual[i] -= qr * q[i] }
            } else { suppressors.append(j) }
        }
        return (fitActiveOLS(std: std, active: active), uniqueR2, suppressors.sorted())
    }

    private static func fitActiveOLS(std: StandardizedData, active: [Int]) -> [Double] {
        let d = std.xMean.count; let n = std.xStd.count
        var weights = Array(repeating: 0.0, count: d)
        guard !active.isEmpty else { return weights }
        let k = active.count
        var gram = Array(repeating: 0.0, count: k * k); var rhs = Array(repeating: 0.0, count: k)
        for r in 0 ..< n {
            for a in 0 ..< k {
                let xa = std.xStd[r][active[a]]
                rhs[a] += xa * std.yc[r]
                for b in 0 ... a { gram[a * k + b] += xa * std.xStd[r][active[b]] }
            }
        }
        for a in 0 ..< k {
            rhs[a] /= Double(n)
            for b in 0 ... a { let v = gram[a * k + b] / Double(n) + (a == b ? 1e-10 : 0.0); gram[a * k + b] = v; gram[b * k + a] = v }
        }
        let inv = SymmetricMatrixOps1198.jacobiEigen(symmetric: gram, dim: k).inverseMatrix(floor: 1e-10)
        let wActive = SymmetricMatrixOps1198.multiplySquare(inv, vector: rhs, dim: k)
        for (idx, feat) in active.enumerated() { weights[feat] = wActive[idx] / std.xScale[feat] }
        return weights
    }

    private static func buildCorrelationClusters(corr: [Double], dim d: Int, threshold: Double) -> [[Int]] {
        var visited = Array(repeating: false, count: d); var clusters: [[Int]] = []
        for start in 0 ..< d where !visited[start] {
            var queue = [start]; visited[start] = true; var comp: [Int] = []
            while let cur = queue.popLast() {
                comp.append(cur)
                for nxt in 0 ..< d where !visited[nxt] && abs(corr[cur * d + nxt]) >= threshold {
                    visited[nxt] = true; queue.append(nxt)
                }
            }
            clusters.append(comp.sorted())
        }
        return clusters
    }
}
