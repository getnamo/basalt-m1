import Foundation

enum SymmetricPDMath: Sendable {
    static func meanAndCovariance(background: [[Double]], featureCount d: Int) -> (mean: [Double], covariance: [Double]) {
        let n = Double(background.count)
        var mean = Array(repeating: 0.0, count: d)
        for row in background {
            for j in 0 ..< d { mean[j] += row[j] }
        }
        for j in 0 ..< d { mean[j] /= n }
        var cov = Array(repeating: 0.0, count: d * d)
        let denom = max(1.0, n - 1.0)
        for row in background {
            for i in 0 ..< d {
                let di = row[i] - mean[i]
                for j in 0 ... i { cov[i * d + j] += di * (row[j] - mean[j]) }
            }
        }
        for i in 0 ..< d {
            for j in 0 ... i {
                let val = cov[i * d + j] / denom
                cov[i * d + j] = val
                cov[j * d + i] = val
            }
            cov[i * d + i] += 1e-8
        }
        return (mean, cov)
    }

    static func conditionalDistribution(
        mean: [Double],
        covariance: [Double],
        featureCount d: Int,
        present: [Int],
        absent: [Int],
        targetSample: [Double]
    ) throws(BasaltError) -> (condMean: [Double], chol: [Double]) {
        let m = absent.count
        var condMean = absent.map { mean[$0] }
        var condCov = Array(repeating: 0.0, count: m * m)
        for r in 0 ..< m {
            for c in 0 ..< m { condCov[r * m + c] = covariance[absent[r] * d + absent[c]] }
        }
        if !present.isEmpty {
            let p = present.count
            var covAA = Array(repeating: 0.0, count: p * p)
            for r in 0 ..< p {
                for c in 0 ..< p { covAA[r * p + c] = covariance[present[r] * d + present[c]] }
            }
            let cholAA = try factorWithRidge(covAA, size: p)
            let diff = present.map { targetSample[$0] - mean[$0] }
            let invDiff = solveCholesky(chol: cholAA, rhs: diff, size: p)
            for r in 0 ..< m {
                var shift = 0.0
                for c in 0 ..< p { shift += covariance[absent[r] * d + present[c]] * invDiff[c] }
                condMean[r] += shift
            }
            var gainCols = Array(repeating: 0.0, count: m * p)
            for r in 0 ..< m {
                let rowAB = (0 ..< p).map { covariance[absent[r] * d + present[$0]] }
                let solved = solveCholesky(chol: cholAA, rhs: rowAB, size: p)
                for c in 0 ..< p { gainCols[r * p + c] = solved[c] }
            }
            for r in 0 ..< m {
                for c in 0 ... r {
                    var quad = 0.0
                    for k in 0 ..< p { quad += covariance[absent[r] * d + present[k]] * gainCols[c * p + k] }
                    let v = condCov[r * m + c] - quad
                    condCov[r * m + c] = v
                    condCov[c * m + r] = v
                }
            }
        }
        let cholBB = try factorWithRidge(condCov, size: m)
        return (condMean, cholBB)
    }

    static func sampleStandardNormal(count: Int, rng: inout SplitMix64) -> [Double] {
        var out = Array(repeating: 0.0, count: count)
        var i = 0
        while i < count {
            let u1 = max(1e-12, Double(rng.next() >> 11) * (1.0 / Double(UInt64(1) << 53)))
            let u2 = Double(rng.next() >> 11) * (1.0 / Double(UInt64(1) << 53))
            let mag = Foundation.sqrt(-2.0 * Foundation.log(u1))
            let angle = 2.0 * Double.pi * u2
            out[i] = mag * Foundation.cos(angle)
            if i + 1 < count { out[i + 1] = mag * Foundation.sin(angle) }
            i += 2
        }
        return out
    }

    private static func factorWithRidge(_ matrix: [Double], size n: Int) throws(BasaltError) -> [Double] {
        for ridge in [0.0, 1e-8, 1e-6, 1e-4, 1e-2] {
            if let chol = choleskyFactor(matrix, size: n, ridge: ridge) { return chol }
        }
        throw .inferenceError("conditional Gaussian covariance matrix failed Cholesky factorization")
    }

    private static func choleskyFactor(_ matrix: [Double], size n: Int, ridge: Double) -> [Double]? {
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

    private static func solveCholesky(chol l: [Double], rhs: [Double], size n: Int) -> [Double] {
        var y = Array(repeating: 0.0, count: n)
        for i in 0 ..< n {
            var sum = rhs[i]
            for k in 0 ..< i { sum -= l[i * n + k] * y[k] }
            y[i] = sum / l[i * n + i]
        }
        var x = Array(repeating: 0.0, count: n)
        for i in stride(from: n - 1, through: 0, by: -1) {
            var sum = y[i]
            for k in (i + 1) ..< n { sum -= l[k * n + i] * x[k] }
            x[i] = sum / l[i * n + i]
        }
        return x
    }
}

public struct TabularRemovalOptions: Sendable, Equatable {
    public var semantics: RemovalSemantics
    public var conditionalSamples: Int
    public var seed: UInt64

    public init(semantics: RemovalSemantics = .baseline, conditionalSamples: Int = 32, seed: UInt64 = 42) {
        self.semantics = semantics
        self.conditionalSamples = conditionalSamples
        self.seed = seed
    }
}

public struct TabularRemovalGame: SyncCoalitionGame, CoalitionGame, Sendable {
    public let featureCount: Int
    public let semantics: RemovalSemantics
    public let targetSample: [Double]
    public let baseline: [Double]
    public let background: [[Double]]
    public let predictor: TabularPredictor
    public let conditionalSamples: Int
    public let seed: UInt64
    let mean: [Double]
    let covariance: [Double]

    public init(
        predictor: TabularPredictor,
        targetSample: [Double],
        baseline: [Double]? = nil,
        background: [[Double]],
        options: TabularRemovalOptions = TabularRemovalOptions()
    ) throws(BasaltError) {
        let d = targetSample.count
        guard (1 ... ExplainabilityLimits.maxFeatures).contains(d), targetSample.allSatisfy(\.isFinite) else {
            throw .invalidRequestStructure(details: "targetSample must have 1...\(ExplainabilityLimits.maxFeatures) finite features")
        }
        try predictor.validate(featureCount: d)
        guard !background.isEmpty, background.allSatisfy({ $0.count == d && $0.allSatisfy(\.isFinite) }) else {
            throw .invalidRequestStructure(details: "background must have \(d) finite features per row")
        }
        guard (2 ... 512).contains(options.conditionalSamples) else {
            throw .invalidRequestStructure(details: "conditionalSamples must be in 2...512")
        }
        let stats = SymmetricPDMath.meanAndCovariance(background: background, featureCount: d)
        let resolvedBase = baseline ?? stats.mean
        guard resolvedBase.count == d, resolvedBase.allSatisfy(\.isFinite) else {
            throw .invalidRequestStructure(details: "baseline must have \(d) finite features")
        }
        self.featureCount = d
        self.semantics = options.semantics
        self.targetSample = targetSample
        self.baseline = resolvedBase
        self.background = background
        self.predictor = predictor
        self.conditionalSamples = options.conditionalSamples
        self.seed = options.seed
        self.mean = stats.mean
        self.covariance = stats.covariance
    }

    public func evaluate(_ coalition: CoalitionMask) throws(BasaltError) -> Double {
        guard coalition.featureCount == featureCount else {
            throw .invalidRequestStructure(details: "coalition mask featureCount mismatch")
        }
        switch semantics {
        case .baseline:
            var x = baseline
            for idx in coalition.activeIndices { x[idx] = targetSample[idx] }
            return predictor.predict(x)
        case .marginal:
            var sum = 0.0
            for row in background {
                var x = row
                for idx in coalition.activeIndices { x[idx] = targetSample[idx] }
                sum += predictor.predict(x)
            }
            return sum / Double(background.count)
        case .conditional:
            return try evaluateConditional(coalition)
        }
    }

    public func evaluate(_ coalitions: [CoalitionMask]) async throws(BasaltError) -> [Double] {
        try (self as any SyncCoalitionGame).evaluate(coalitions)
    }

    private func evaluateConditional(_ coalition: CoalitionMask) throws(BasaltError) -> Double {
        if coalition.count == featureCount { return predictor.predict(targetSample) }
        let present = coalition.activeIndices
        var absent: [Int] = []
        absent.reserveCapacity(featureCount - present.count)
        for j in 0 ..< featureCount where !coalition.contains(j) { absent.append(j) }
        let cond = try SymmetricPDMath.conditionalDistribution(
            mean: mean, covariance: covariance, featureCount: featureCount,
            present: present, absent: absent, targetSample: targetSample
        )
        var maskSeed = seed ^ UInt64(featureCount)
        for idx in present { maskSeed = (maskSeed ^ UInt64(idx &+ 1)) &* 0x9E37_79B9_7F4A_7C15 }
        let pairs = max(1, conditionalSamples / 2)
        var rng = SplitMix64(seed: maskSeed)
        var sum = 0.0
        for _ in 0 ..< pairs {
            let z = SymmetricPDMath.sampleStandardNormal(count: absent.count, rng: &rng)
            var xPos = targetSample
            var xNeg = targetSample
            for r in 0 ..< absent.count {
                var shift = 0.0
                for c in 0 ... r { shift += cond.chol[r * absent.count + c] * z[c] }
                xPos[absent[r]] = cond.condMean[r] + shift
                xNeg[absent[r]] = cond.condMean[r] - shift
            }
            sum += predictor.predict(xPos) + predictor.predict(xNeg)
        }
        return sum / Double(2 * pairs)
    }
}

public enum TreeSHAP1196Solver: Sendable {
    private struct PathElement {
        var feature: Int
        var zero: Double
        var one: Double
        var pWeight: Double
    }

    private struct InterventionalState {
        let tree: ContinuousTree
        let sample: [Double]
        let reference: [Double]
        var xCounts: [Int]
        var bCounts: [Int]
        var phi: [Double]
    }

    private struct PathState {
        let tree: ContinuousTree
        let sample: [Double]
        var phi: [Double]
    }

    public static func solveInterventional(
        ensemble: ContinuousTreeEnsemble,
        sample: [Double],
        background: [[Double]]
    ) throws(BasaltError) -> [Double] {
        try ensemble.validate()
        let d = ensemble.featureCount
        guard sample.count == d, sample.allSatisfy(\.isFinite) else {
            throw .invalidRequestStructure(details: "TreeSHAP sample must have \(d) finite values")
        }
        guard !background.isEmpty, background.allSatisfy({ $0.count == d && $0.allSatisfy(\.isFinite) }) else {
            throw .invalidRequestStructure(details: "TreeSHAP background must have \(d) finite values per row")
        }
        var phi = Array(repeating: 0.0, count: d)
        for ref in background {
            for tree in ensemble.trees {
                var state = InterventionalState(
                    tree: tree, sample: sample, reference: ref,
                    xCounts: Array(repeating: 0, count: d), bCounts: Array(repeating: 0, count: d), phi: phi
                )
                traverseInterventional(node: 0, mx: 0, mb: 0, state: &state)
                phi = state.phi
            }
        }
        let invB = 1.0 / Double(background.count)
        for j in 0 ..< d { phi[j] *= invB }
        return phi
    }

    public static func solvePathDependent(
        ensemble: ContinuousTreeEnsemble,
        sample: [Double]
    ) throws(BasaltError) -> [Double] {
        try ensemble.validate()
        let d = ensemble.featureCount
        guard sample.count == d, sample.allSatisfy(\.isFinite) else {
            throw .invalidRequestStructure(details: "TreeSHAP sample must have \(d) finite values")
        }
        var phi = Array(repeating: 0.0, count: d)
        for tree in ensemble.trees {
            var state = PathState(tree: tree, sample: sample, phi: phi)
            traversePathDependent(node: 0, path: [], step: PathElement(feature: -1, zero: 1.0, one: 1.0, pWeight: 0.0), state: &state)
            phi = state.phi
        }
        return phi
    }

    private static func traverseInterventional(node: Int, mx: Int, mb: Int, state: inout InterventionalState) {
        switch state.tree.nodes[node] {
        case .leaf(let val, _):
            accumulateInterventionalLeaf(val: val, mx: mx, mb: mb, state: &state)
        case .split(let f, let thresh, let left, let right, _):
            let goLeftX = state.sample[f] <= thresh
            let goLeftB = state.reference[f] <= thresh
            if goLeftX == goLeftB {
                traverseInterventional(node: goLeftX ? left : right, mx: mx, mb: mb, state: &state)
                return
            }
            stepInterventionalSplit(f: f, mx: mx, mb: mb, children: (goLeftX ? left : right, goLeftB ? left : right), state: &state)
        }
    }

    private static func accumulateInterventionalLeaf(val: Double, mx: Int, mb: Int, state: inout InterventionalState) {
        let total = mx + mb
        guard total > 0 else { return }
        let scaled = state.tree.weight * val
        let wX = mx > 0 ? Foundation.exp(LogCombinatorics.logFactorial(mx - 1) + LogCombinatorics.logFactorial(mb) - LogCombinatorics.logFactorial(total)) : 0.0
        let wB = mb > 0 ? Foundation.exp(LogCombinatorics.logFactorial(mx) + LogCombinatorics.logFactorial(mb - 1) - LogCombinatorics.logFactorial(total)) : 0.0
        for j in 0 ..< state.xCounts.count {
            if state.xCounts[j] > 0 { state.phi[j] += scaled * wX } else if state.bCounts[j] > 0 { state.phi[j] -= scaled * wB }
        }
    }

    private static func stepInterventionalSplit(f: Int, mx: Int, mb: Int, children: (x: Int, b: Int), state: inout InterventionalState) {
        if state.bCounts[f] == 0 {
            state.xCounts[f] += 1
            traverseInterventional(node: children.x, mx: mx + (state.xCounts[f] == 1 ? 1 : 0), mb: mb, state: &state)
            state.xCounts[f] -= 1
        }
        if state.xCounts[f] == 0 {
            state.bCounts[f] += 1
            traverseInterventional(node: children.b, mx: mx, mb: mb + (state.bCounts[f] == 1 ? 1 : 0), state: &state)
            state.bCounts[f] -= 1
        }
    }

    private static func traversePathDependent(node: Int, path: [PathElement], step: PathElement, state: inout PathState) {
        var next = extendPath(path, pz: step.zero, po: step.one, feature: step.feature)
        switch state.tree.nodes[node] {
        case .leaf(let val, _):
            for i in 1 ..< next.count {
                let w = unwoundSum(next, index: i)
                state.phi[next[i].feature] += state.tree.weight * w * (next[i].one - next[i].zero) * val
            }
        case .split(let f, let thresh, let left, let right, let cover):
            let goLeft = state.sample[f] <= thresh
            let hot = goLeft ? left : right
            let cold = goLeft ? right : left
            var invZ = 1.0
            var invO = 1.0
            if let idx = next.firstIndex(where: { $0.feature == f }) {
                invZ = next[idx].zero
                invO = next[idx].one
                next = unwindPath(next, index: idx)
            }
            let total = cover > 0.0 ? cover : (state.tree.nodes[left].cover + state.tree.nodes[right].cover)
            guard total > 0.0 else { return }
            let hotStep = PathElement(feature: f, zero: invZ * state.tree.nodes[hot].cover / total, one: invO, pWeight: 0.0)
            let coldStep = PathElement(feature: f, zero: invZ * state.tree.nodes[cold].cover / total, one: 0.0, pWeight: 0.0)
            traversePathDependent(node: hot, path: next, step: hotStep, state: &state)
            traversePathDependent(node: cold, path: next, step: coldStep, state: &state)
        }
    }

    private static func extendPath(_ path: [PathElement], pz: Double, po: Double, feature: Int) -> [PathElement] {
        let depth = path.count
        var next = path
        next.append(PathElement(feature: feature, zero: pz, one: po, pWeight: depth == 0 ? 1.0 : 0.0))
        if depth == 0 { return next }
        for i in stride(from: depth - 1, through: 0, by: -1) {
            next[i + 1].pWeight += po * next[i].pWeight * Double(i + 1) / Double(depth + 1)
            next[i].pWeight = pz * next[i].pWeight * Double(depth - i) / Double(depth + 1)
        }
        return next
    }

    private static func unwindPath(_ path: [PathElement], index i: Int) -> [PathElement] {
        let l = path.count - 1
        var next = Array(path.prefix(l))
        var n = path[l].pWeight
        let one = path[i].one
        let zero = path[i].zero
        for j in stride(from: l - 1, through: 0, by: -1) {
            if one != 0.0 {
                let t = next[j].pWeight
                next[j].pWeight = n * Double(l + 1) / (Double(j + 1) * one)
                n = t - next[j].pWeight * zero * Double(l - j) / Double(l + 1)
            } else if zero != 0.0 {
                next[j].pWeight = (next[j].pWeight * Double(l + 1)) / (zero * Double(l - j))
            } else {
                next[j].pWeight = 0.0
            }
        }
        if i < l {
            for j in i ..< l {
                next[j].feature = path[j + 1].feature
                next[j].zero = path[j + 1].zero
                next[j].one = path[j + 1].one
            }
        }
        return next
    }

    private static func unwoundSum(_ path: [PathElement], index i: Int) -> Double {
        unwindPath(path, index: i).reduce(0.0) { $0 + $1.pWeight }
    }
}
