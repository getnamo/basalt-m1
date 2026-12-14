import Foundation

public struct GaussLegendreRule1197: Sendable, Equatable {
    public let nodes: [Double]
    public let weights: [Double]

    public static func unitInterval(order n: Int) -> GaussLegendreRule1197 {
        let count = max(1, n)
        var nodes = Array(repeating: 0.0, count: count)
        var weights = Array(repeating: 0.0, count: count)
        let half = (count + 1) / 2
        for i in 0 ..< half {
            var z = Foundation.cos(Double.pi * (Double(i) + 0.75) / (Double(count) + 0.5))
            var pp = 1.0
            for _ in 0 ..< 8 {
                let (p1, deriv) = legendreAndDerivative(order: count, x: z)
                pp = deriv
                let nextZ = z - p1 / pp
                if abs(nextZ - z) < 1e-15 {
                    z = nextZ
                    break
                }
                z = nextZ
            }
            let w = 1.0 / ((1.0 - z * z) * pp * pp)
            let mirror = count - 1 - i
            nodes[i] = 0.5 * (1.0 - z)
            weights[i] = w
            if mirror != i {
                nodes[mirror] = 0.5 * (1.0 + z)
                weights[mirror] = w
            }
        }
        return GaussLegendreRule1197(nodes: nodes, weights: weights)
    }

    private static func legendreAndDerivative(order n: Int, x: Double) -> (value: Double, derivative: Double) {
        var p1 = 1.0
        var p2 = 0.0
        for j in 1 ... n {
            let p3 = p2
            p2 = p1
            p1 = (Double(2 * j - 1) * x * p2 - Double(j - 1) * p3) / Double(j)
        }
        let deriv = Double(n) * (x * p1 - p2) / (x * x - 1.0)
        return (p1, deriv)
    }
}

public struct TensorTrainCore1197: Sendable, Equatable, Codable {
    public var leftRank: Int
    public var rightRank: Int
    public var slice0: [Double]
    public var slice1: [Double]

    public init(leftRank: Int, rightRank: Int, slice0: [Double], slice1: [Double]) throws(BasaltError) {
        guard leftRank >= 1, rightRank >= 1 else {
            throw .invalidRequestStructure(details: "TensorTrainCore ranks must be >= 1")
        }
        let expected = leftRank * rightRank
        guard slice0.count == expected, slice1.count == expected else {
            throw .invalidRequestStructure(details: "TensorTrainCore slices must have \(expected) elements")
        }
        guard slice0.allSatisfy(\.isFinite), slice1.allSatisfy(\.isFinite) else {
            throw .invalidRequestStructure(details: "TensorTrainCore slices contain non-finite values")
        }
        self.leftRank = leftRank
        self.rightRank = rightRank
        self.slice0 = slice0
        self.slice1 = slice1
    }

    func interpolatedSlice(t: Double) -> [Double] {
        let oneMinusT = 1.0 - t
        return zip(slice0, slice1).map { oneMinusT * $0 + t * $1 }
    }

    func deltaSlice() -> [Double] {
        zip(slice1, slice0).map(-)
    }
}

public struct TensorTrainSurrogate1197: Sendable, Equatable, Codable {
    public var featureCount: Int
    public var constant: Double
    public var cores: [TensorTrainCore1197]

    public init(featureCount: Int, constant: Double, cores: [TensorTrainCore1197]) throws(BasaltError) {
        guard featureCount >= 1, cores.count == featureCount, constant.isFinite else {
            throw .invalidRequestStructure(details: "TensorTrainSurrogate requires cores.count == featureCount")
        }
        guard cores.first?.leftRank == 1, cores.last?.rightRank == 1 else {
            throw .invalidRequestStructure(details: "TensorTrainSurrogate boundary ranks must equal 1")
        }
        for i in 0 ..< (featureCount - 1) where cores[i].rightRank != cores[i + 1].leftRank {
            throw .invalidRequestStructure(details: "TensorTrainSurrogate bond rank mismatch at site \(i)")
        }
        self.featureCount = featureCount
        self.constant = constant
        self.cores = cores
    }

    public func evaluate(_ mask: CoalitionMask) -> Double {
        let vec = (0 ..< featureCount).map { mask.contains($0) ? 1.0 : 0.0 }
        return evaluate(vec.span)
    }

    public func evaluate(_ values: Span<Double>) -> Double {
        var state = [1.0]
        for site in 0 ..< featureCount {
            let core = cores[site]
            let x = site < values.count ? values[site] : 0.0
            let mat = core.interpolatedSlice(t: x)
            state = multiplyRowMatrix(state, matrix: mat, rows: core.leftRank, cols: core.rightRank)
        }
        return constant + (state.first ?? 0.0)
    }

    public func exactShapleyValues() throws(BasaltError) -> [Double] {
        let rule = GaussLegendreRule1197.unitInterval(order: max(2, (featureCount + 2) / 2))
        var phi = Array(repeating: 0.0, count: featureCount)
        for (t, w) in zip(rule.nodes, rule.weights) {
            let (prefixes, suffixes) = sweepPrefixesAndSuffixes(t: t)
            for site in 0 ..< featureCount {
                let core = cores[site]
                let delta = core.deltaSlice()
                let rightVec = multiplyMatrixColumn(
                    delta, col: suffixes[site], rows: core.leftRank, cols: core.rightRank
                )
                let dot = zip(prefixes[site], rightVec).reduce(0.0) { $0 + $1.0 * $1.1 }
                phi[site] += w * dot
            }
        }
        return phi
    }

    public static func fromMultilinear(
        featureCount: Int,
        constant: Double = 0.0,
        terms: [(indices: [Int], coefficient: Double)]
    ) throws(BasaltError) -> TensorTrainSurrogate1197 {
        guard (1 ... ExplainabilityLimits.maxFeatures).contains(featureCount) else {
            throw .invalidRequestStructure(details: "featureCount out of range")
        }
        var foldedConstant = constant
        var activeTerms: [(set: Set<Int>, coeff: Double)] = []
        for term in terms {
            guard term.coefficient.isFinite else {
                throw .invalidRequestStructure(details: "multilinear term has non-finite coefficient")
            }
            guard term.indices.allSatisfy({ (0 ..< featureCount).contains($0) }) else {
                throw .invalidRequestStructure(details: "multilinear term index out of range 0..<\(featureCount)")
            }
            if term.indices.isEmpty {
                foldedConstant += term.coefficient
            } else {
                activeTerms.append((Set(term.indices), term.coefficient))
            }
        }
        if activeTerms.isEmpty {
            let cores = try (0 ..< featureCount).map { _ throws(BasaltError) in
                try TensorTrainCore1197(leftRank: 1, rightRank: 1, slice0: [0.0], slice1: [0.0])
            }
            return try TensorTrainSurrogate1197(featureCount: featureCount, constant: foldedConstant, cores: cores)
        }
        let cores = try buildBlockDiagonalCores(featureCount: featureCount, terms: activeTerms)
        return try TensorTrainSurrogate1197(featureCount: featureCount, constant: foldedConstant, cores: cores)
    }

    private static func buildBlockDiagonalCores(
        featureCount d: Int,
        terms: [(set: Set<Int>, coeff: Double)]
    ) throws(BasaltError) -> [TensorTrainCore1197] {
        let rank = terms.count
        var cores: [TensorTrainCore1197] = []
        cores.reserveCapacity(d)
        for site in 0 ..< d {
            let leftRank = site == 0 ? 1 : rank
            let rightRank = site == d - 1 ? 1 : rank
            var s0 = Array(repeating: 0.0, count: leftRank * rightRank)
            var s1 = Array(repeating: 0.0, count: leftRank * rightRank)
            for (r, term) in terms.enumerated() {
                let row = site == 0 ? 0 : r
                let col = site == d - 1 ? 0 : r
                let scale = site == d - 1 ? term.coeff : 1.0
                let idx = row * rightRank + col
                s0[idx] += term.set.contains(site) ? 0.0 : scale
                s1[idx] += scale
            }
            cores.append(try TensorTrainCore1197(leftRank: leftRank, rightRank: rightRank, slice0: s0, slice1: s1))
        }
        return cores
    }
}

extension TensorTrainSurrogate1197 {
    private func sweepPrefixesAndSuffixes(t: Double) -> (prefixes: [[Double]], suffixes: [[Double]]) {
        var prefixes = Array(repeating: [Double](), count: featureCount)
        var left = [1.0]
        for site in 0 ..< featureCount {
            prefixes[site] = left
            let core = cores[site]
            let mat = core.interpolatedSlice(t: t)
            left = multiplyRowMatrix(left, matrix: mat, rows: core.leftRank, cols: core.rightRank)
        }
        var suffixes = Array(repeating: [Double](), count: featureCount)
        var right = [1.0]
        for site in stride(from: featureCount - 1, through: 0, by: -1) {
            suffixes[site] = right
            let core = cores[site]
            let mat = core.interpolatedSlice(t: t)
            right = multiplyMatrixColumn(mat, col: right, rows: core.leftRank, cols: core.rightRank)
        }
        return (prefixes, suffixes)
    }

    private func multiplyRowMatrix(_ row: [Double], matrix: [Double], rows: Int, cols: Int) -> [Double] {
        var out = Array(repeating: 0.0, count: cols)
        for i in 0 ..< rows {
            let ri = row[i]
            if ri == 0.0 { continue }
            let base = i * cols
            for j in 0 ..< cols { out[j] += ri * matrix[base + j] }
        }
        return out
    }

    private func multiplyMatrixColumn(_ matrix: [Double], col: [Double], rows: Int, cols: Int) -> [Double] {
        var out = Array(repeating: 0.0, count: rows)
        for i in 0 ..< rows {
            let base = i * cols
            var sum = 0.0
            for j in 0 ..< cols { sum += matrix[base + j] * col[j] }
            out[i] = sum
        }
        return out
    }
}

public struct CPTensorSurrogate1197: Sendable, Equatable, Codable {
    public var featureCount: Int
    public var constant: Double
    public var weights: [Double]
    public var factors0: [[Double]]
    public var factors1: [[Double]]

    public var rank: Int { weights.count }

    public init(
        featureCount: Int,
        constant: Double,
        weights: [Double],
        factors0: [[Double]],
        factors1: [[Double]]
    ) throws(BasaltError) {
        guard featureCount >= 1, !weights.isEmpty, constant.isFinite else {
            throw .invalidRequestStructure(details: "CPTensorSurrogate requires featureCount >= 1 and rank >= 1")
        }
        guard factors0.count == weights.count, factors1.count == weights.count else {
            throw .invalidRequestStructure(details: "CPTensorSurrogate factor rank mismatch")
        }
        for r in 0 ..< weights.count {
            guard factors0[r].count == featureCount, factors1[r].count == featureCount else {
                throw .invalidRequestStructure(details: "CPTensorSurrogate factor featureCount mismatch")
            }
            guard weights[r].isFinite, factors0[r].allSatisfy(\.isFinite), factors1[r].allSatisfy(\.isFinite) else {
                throw .invalidRequestStructure(details: "CPTensorSurrogate contains non-finite entries")
            }
        }
        self.featureCount = featureCount
        self.constant = constant
        self.weights = weights
        self.factors0 = factors0
        self.factors1 = factors1
    }

    public func evaluate(_ mask: CoalitionMask) -> Double {
        let vec = (0 ..< featureCount).map { mask.contains($0) ? 1.0 : 0.0 }
        return evaluate(vec.span)
    }

    public func evaluate(_ values: Span<Double>) -> Double {
        var total = constant
        for r in 0 ..< rank {
            var prod = weights[r]
            for site in 0 ..< featureCount {
                let x = site < values.count ? values[site] : 0.0
                prod *= (1.0 - x) * factors0[r][site] + x * factors1[r][site]
            }
            total += prod
        }
        return total
    }

    public func exactShapleyValues() throws(BasaltError) -> [Double] {
        let rule = GaussLegendreRule1197.unitInterval(order: max(2, (featureCount + 2) / 2))
        var phi = Array(repeating: 0.0, count: featureCount)
        for (t, w) in zip(rule.nodes, rule.weights) {
            let contribs = rankContributionsAt(t: t)
            for site in 0 ..< featureCount {
                phi[site] += w * contribs[site]
            }
        }
        return phi
    }

    public func exactPairwiseSII() throws(BasaltError) -> [InteractionEntry] {
        guard featureCount >= 2 else { return [] }
        let rule = GaussLegendreRule1197.unitInterval(order: max(2, (featureCount + 3) / 2))
        let pairCount = (featureCount * (featureCount - 1)) / 2
        var totals = Array(repeating: 0.0, count: pairCount)
        for (t, w) in zip(rule.nodes, rule.weights) {
            accumulatePairwiseAt(t: t, weight: w, into: &totals)
        }
        var entries: [InteractionEntry] = []
        entries.reserveCapacity(pairCount)
        var cursor = 0
        for i in 0 ..< featureCount {
            for j in (i + 1) ..< featureCount {
                entries.append(InteractionEntry(subset: InteractionSubset(validatedSortedUnique: [i, j]), value: totals[cursor]))
                cursor += 1
            }
        }
        return entries
    }

    public static func fromMultilinear(
        featureCount: Int,
        constant: Double = 0.0,
        terms: [(indices: [Int], coefficient: Double)]
    ) throws(BasaltError) -> CPTensorSurrogate1197 {
        guard (1 ... ExplainabilityLimits.maxFeatures).contains(featureCount) else {
            throw .invalidRequestStructure(details: "featureCount out of range")
        }
        var foldedConstant = constant
        var weights: [Double] = []
        var f0: [[Double]] = []
        var f1: [[Double]] = []
        for term in terms {
            guard term.coefficient.isFinite, term.indices.allSatisfy({ (0 ..< featureCount).contains($0) }) else {
                throw .invalidRequestStructure(details: "invalid multilinear term for CP surrogate")
            }
            if term.indices.isEmpty {
                foldedConstant += term.coefficient
                continue
            }
            let set = Set(term.indices)
            weights.append(term.coefficient)
            f0.append((0 ..< featureCount).map { set.contains($0) ? 0.0 : 1.0 })
            f1.append(Array(repeating: 1.0, count: featureCount))
        }
        if weights.isEmpty {
            return try CPTensorSurrogate1197(
                featureCount: featureCount,
                constant: foldedConstant,
                weights: [0.0],
                factors0: [Array(repeating: 1.0, count: featureCount)],
                factors1: [Array(repeating: 1.0, count: featureCount)]
            )
        }
        return try CPTensorSurrogate1197(
            featureCount: featureCount, constant: foldedConstant, weights: weights, factors0: f0, factors1: f1
        )
    }
}

extension CPTensorSurrogate1197 {
    private func rankContributionsAt(t: Double) -> [Double] {
        var out = Array(repeating: 0.0, count: featureCount)
        for r in 0 ..< rank {
            var prefix = Array(repeating: 1.0, count: featureCount)
            for k in 1 ..< featureCount {
                let u = (1.0 - t) * factors0[r][k - 1] + t * factors1[r][k - 1]
                prefix[k] = prefix[k - 1] * u
            }
            var suffix = 1.0
            for k in stride(from: featureCount - 1, through: 0, by: -1) {
                let diff = factors1[r][k] - factors0[r][k]
                out[k] += weights[r] * prefix[k] * diff * suffix
                let u = (1.0 - t) * factors0[r][k] + t * factors1[r][k]
                suffix *= u
            }
        }
        return out
    }

    private func accumulatePairwiseAt(t: Double, weight: Double, into totals: inout [Double]) {
        for r in 0 ..< rank {
            let u = (0 ..< featureCount).map { (1.0 - t) * factors0[r][$0] + t * factors1[r][$0] }
            let d = (0 ..< featureCount).map { factors1[r][$0] - factors0[r][$0] }
            var prefix = Array(repeating: 1.0, count: featureCount)
            for k in 1 ..< featureCount { prefix[k] = prefix[k - 1] * u[k - 1] }
            var suffix = Array(repeating: 1.0, count: featureCount)
            for k in stride(from: featureCount - 2, through: 0, by: -1) { suffix[k] = suffix[k + 1] * u[k + 1] }
            var cursor = 0
            for i in 0 ..< featureCount {
                for j in (i + 1) ..< featureCount {
                    var mid = 1.0
                    for m in (i + 1) ..< j { mid *= u[m] }
                    totals[cursor] += weight * weights[r] * prefix[i] * d[i] * mid * d[j] * suffix[j]
                    cursor += 1
                }
            }
        }
    }
}

public struct TNSHAPConfig1197: Sendable, Equatable, Codable {
    public var rank: Int
    public var budget: Int
    public var epochs: Int
    public var order: Int
    public var seed: UInt64

    public init(rank: Int = 4, budget: Int = 128, epochs: Int = 40, order: Int = 1, seed: UInt64 = 42) {
        self.rank = rank
        self.budget = budget
        self.epochs = epochs
        self.order = order
        self.seed = seed
    }
}

public enum CPTensorALS1197: Sendable {
    private struct Problem {
        let featureCount: Int
        let observations: [CoalitionObservation]
        let targets: [Double]
        let obsWeights: [Double]
    }

    public static func fit(
        featureCount d: Int,
        observations: [CoalitionObservation],
        rank: Int = 4,
        epochs: Int = 40,
        seed: UInt64 = 42
    ) throws(BasaltError) -> CPTensorSurrogate1197 {
        guard !observations.isEmpty, rank >= 1 else {
            throw .invalidRequestStructure(details: "CP fitALS requires observations and rank >= 1")
        }
        let empty = CoalitionMask.empty(featureCount: d)
        let baseline = observations.first { $0.mask == empty }?.value
            ?? (observations.reduce(0.0) { $0 + $1.value } / Double(observations.count))
        var rng = SplitMix64(seed: seed)
        var weights = Array(repeating: 1.0 / Double(rank), count: rank)
        var f0 = (0 ..< rank).map { _ in (0 ..< d).map { _ in 0.8 + 0.4 * nextUnit(&rng) } }
        var f1 = (0 ..< rank).map { _ in (0 ..< d).map { _ in 0.8 + 0.4 * nextUnit(&rng) } }
        let problem = Problem(
            featureCount: d,
            observations: observations,
            targets: observations.map { $0.value - baseline },
            obsWeights: observations.map { $0.weight > 0.0 ? $0.weight : 1.0 }
        )
        for _ in 0 ..< max(1, epochs) {
            try alsSweepModes(problem: problem, weights: &weights, f0: &f0, f1: &f1)
            try alsUpdateWeights(problem: problem, weights: &weights, f0: f0, f1: f1)
            normalizeFactors(weights: &weights, f0: &f0, f1: &f1, featureCount: d)
        }
        return try CPTensorSurrogate1197(featureCount: d, constant: baseline, weights: weights, factors0: f0, factors1: f1)
    }

    private static func alsSweepModes(
        problem: Problem,
        weights: inout [Double],
        f0: inout [[Double]],
        f1: inout [[Double]]
    ) throws(BasaltError) {
        let d = problem.featureCount
        let rCount = weights.count
        for mode in 0 ..< d {
            var rows0: [[Double]] = [], y0: [Double] = [], w0: [Double] = []
            var rows1: [[Double]] = [], y1: [Double] = [], w1: [Double] = []
            for (idx, obs) in problem.observations.enumerated() {
                let row = (0 ..< rCount).map { r in
                    var prod = weights[r]
                    for j in 0 ..< d where j != mode {
                        prod *= obs.mask.contains(j) ? f1[r][j] : f0[r][j]
                    }
                    return prod
                }
                if obs.mask.contains(mode) {
                    rows1.append(row); y1.append(problem.targets[idx]); w1.append(problem.obsWeights[idx])
                } else {
                    rows0.append(row); y0.append(problem.targets[idx]); w0.append(problem.obsWeights[idx])
                }
            }
            if !rows0.isEmpty {
                let sol0 = try ConstrainedWLSSolver.solve(design: rows0, targets: y0, weights: w0, constraint: nil)
                for r in 0 ..< rCount { f0[r][mode] = sol0.coefficients[r] }
            }
            if !rows1.isEmpty {
                let sol1 = try ConstrainedWLSSolver.solve(design: rows1, targets: y1, weights: w1, constraint: nil)
                for r in 0 ..< rCount { f1[r][mode] = sol1.coefficients[r] }
            }
        }
    }

    private static func alsUpdateWeights(
        problem: Problem,
        weights: inout [Double],
        f0: [[Double]],
        f1: [[Double]]
    ) throws(BasaltError) {
        let d = problem.featureCount
        let rCount = weights.count
        let design: [[Double]] = problem.observations.map { obs in
            (0 ..< rCount).map { r in
                var prod = 1.0
                for j in 0 ..< d { prod *= obs.mask.contains(j) ? f1[r][j] : f0[r][j] }
                return prod
            }
        }
        let sol = try ConstrainedWLSSolver.solve(
            design: design, targets: problem.targets, weights: problem.obsWeights, constraint: nil
        )
        weights = sol.coefficients
    }

    private static func normalizeFactors(
        weights: inout [Double],
        f0: inout [[Double]],
        f1: inout [[Double]],
        featureCount d: Int
    ) {
        for r in 0 ..< weights.count {
            for site in 0 ..< d {
                let scale = max(abs(f0[r][site]), abs(f1[r][site]))
                if scale > 1e-8 {
                    f0[r][site] /= scale
                    f1[r][site] /= scale
                    weights[r] *= scale
                }
            }
        }
    }

    private static func nextUnit(_ rng: inout SplitMix64) -> Double {
        Double(rng.next() >> 11) * (1.0 / Double(UInt64(1) << 53))
    }
}

public enum TNSHAP1197Solver: Sendable {
    public static func explain(
        game: some SyncCoalitionGame,
        config: TNSHAPConfig1197 = TNSHAPConfig1197()
    ) throws(BasaltError) -> InteractionExplanation {
        let plan = try CoalitionSampler.sample(
            featureCount: game.featureCount, budget: config.budget, kernel: .shapley, paired: true, seed: config.seed
        )
        let values = try game.evaluate(plan.coalitions)
        let observations = zip(plan.coalitions, zip(values, plan.weights)).map { mask, pair in
            CoalitionObservation(mask: mask, value: pair.0, weight: pair.1)
        }
        return try solve(
            featureCount: game.featureCount, observations: observations, config: config, isExact: plan.isExact
        )
    }

    public static func solve(
        featureCount d: Int,
        observations: [CoalitionObservation],
        config: TNSHAPConfig1197 = TNSHAPConfig1197(),
        isExact: Bool = false
    ) throws(BasaltError) -> InteractionExplanation {
        let (baseline, grand) = try FastSHAP1197Solver.extractShapleyBoundaries(observations, featureCount: d)
        let surrogate = try CPTensorALS1197.fit(
            featureCount: d, observations: observations, rank: config.rank, epochs: config.epochs, seed: config.seed
        )
        var phi = try surrogate.exactShapleyValues()
        let totalDelta = grand - baseline
        if d > 0 {
            let shift = (totalDelta - phi.reduce(0.0, +)) / Double(d)
            for i in 0 ..< d { phi[i] += shift }
        }
        var entries = (0 ..< d).map {
            InteractionEntry(subset: InteractionSubset(validatedSortedUnique: [$0]), value: phi[$0])
        }
        let targetOrder = config.order >= 2 && d >= 2 ? 2 : 1
        if targetOrder == 2 {
            entries.append(contentsOf: try surrogate.exactPairwiseSII())
        }
        let effErr = abs(phi.reduce(0.0, +) - totalDelta)
        return InteractionExplanation(
            featureCount: d, baselineValue: baseline, grandCoalitionValue: grand,
            index: targetOrder == 2 ? .sii : .shapley, maxOrder: targetOrder, entries: entries
        ).withDiagnostics(efficiencyError: effErr, evaluationsUsed: observations.count, isExact: isExact)
    }
}
