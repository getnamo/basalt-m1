import Foundation

public enum LogCombinatorics: Sendable {
    public static func logFactorial(_ n: Int) -> Double {
        guard n >= 0 else { return -.infinity }
        return Foundation.lgamma(Double(n + 1))
    }

    public static func logBinomial(_ n: Int, _ k: Int) -> Double {
        guard n >= 0, k >= 0, k <= n else { return -.infinity }
        return logFactorial(n) - logFactorial(k) - logFactorial(n - k)
    }

    public static func binomial(_ n: Int, _ k: Int) -> Double {
        guard n >= 0, k >= 0, k <= n else { return 0.0 }
        return Foundation.exp(logBinomial(n, k))
    }

    public static func shapleyLogWeight(featureCount d: Int, size s: Int) -> Double {
        guard d >= 2, s >= 1, s <= d - 1 else { return -.infinity }
        return Foundation.log(Double(d - 1))
            - logBinomial(d, s)
            - Foundation.log(Double(s))
            - Foundation.log(Double(d - s))
    }

    public static func shapleyKernelWeight(featureCount d: Int, size s: Int) -> Double {
        let logW = shapleyLogWeight(featureCount: d, size: s)
        return logW.isFinite ? Foundation.exp(logW) : 0.0
    }

    public static func bernoulliNumber(_ m: Int) -> Double {
        switch m {
        case 0: 1.0
        case 1: -0.5
        case 2: 1.0 / 6.0
        case 3: 0.0
        case 4: -1.0 / 30.0
        default: 0.0
        }
    }

    public static func siiLeafWeight(presentRemaining q: Int, absentRemaining r: Int, absentSelected sA: Int) -> Double {
        guard q >= 0, r >= 0 else { return 0.0 }
        let sign = (sA & 1) == 0 ? 1.0 : -1.0
        let logDenom = Foundation.log(Double(q + r + 1)) + logBinomial(q + r, q)
        return sign * Foundation.exp(-logDenom)
    }

    public static func faithSHAPUnanimityWeight(unanimitySize t: Int, subsetSize s: Int, maxOrder k: Int) -> Double {
        guard s >= 1, s <= k, t >= s else { return 0.0 }
        if t <= k {
            return t == s ? 1.0 : 0.0
        }
        let sign = ((k - s) & 1) == 0 ? 1.0 : -1.0
        let logRatio = logBinomial(k, s) + logBinomial(t - 1, k) - logBinomial(t + k - 1, k + s)
        return sign * (Double(s) / Double(k + s)) * Foundation.exp(logRatio)
    }
}

public enum ConstrainedWLSSolver: Sendable {
    public struct EqualityConstraint: Sendable, Equatable {
        public var vector: [Double]
        public var rhs: Double

        public init(vector: [Double], rhs: Double) {
            self.vector = vector
            self.rhs = rhs
        }
    }

    public struct Solution: Sendable, Equatable {
        public var coefficients: [Double]
        public var conditionNumberEstimate: Double?
        public var ridgeApplied: Double

        public init(coefficients: [Double], conditionNumberEstimate: Double?, ridgeApplied: Double) {
            self.coefficients = coefficients
            self.conditionNumberEstimate = conditionNumberEstimate
            self.ridgeApplied = ridgeApplied
        }
    }

    public static func solve(
        design: [[Double]],
        targets: [Double],
        weights: [Double],
        constraint: EqualityConstraint? = nil
    ) throws(BasaltError) -> Solution {
        let (rows, cols) = try validateInputs(design: design, targets: targets, weights: weights, constraint: constraint)
        if let constraint {
            return try solveConstrained(design: design, targets: targets, weights: weights, rows: rows, cols: cols, constraint: constraint)
        }
        return try solveWeightedUnconstrained(design: design, targets: targets, weights: weights, rows: rows, cols: cols)
    }

    private static func validateInputs(
        design: [[Double]],
        targets: [Double],
        weights: [Double],
        constraint: EqualityConstraint?
    ) throws(BasaltError) -> (rows: [Int], cols: Int) {
        guard design.count == targets.count, design.count == weights.count else {
            throw .invalidRequestStructure(details: "WLS inputs have mismatched row counts")
        }
        let cols = constraint?.vector.count ?? design.first?.count ?? 0
        guard cols > 0 else {
            throw .invalidRequestStructure(details: "WLS design matrix must have at least one column")
        }
        if let constraint {
            guard constraint.rhs.isFinite, constraint.vector.allSatisfy(\.isFinite) else {
                throw .invalidRequestStructure(details: "WLS equality constraint contains non-finite values")
            }
            let normSq = constraint.vector.reduce(0.0) { $0 + $1 * $1 }
            guard normSq > 0.0, normSq.isFinite else {
                throw .invalidRequestStructure(details: "WLS equality constraint vector must be non-zero")
            }
        }
        var activeRows: [Int] = []
        activeRows.reserveCapacity(design.count)
        for i in 0 ..< design.count {
            guard design[i].count == cols else {
                throw .invalidRequestStructure(details: "WLS design row \(i) has wrong column count")
            }
            guard targets[i].isFinite, weights[i].isFinite, weights[i] >= 0.0 else {
                throw .invalidRequestStructure(details: "WLS target or weight at row \(i) is invalid or non-finite")
            }
            guard design[i].allSatisfy(\.isFinite) else {
                throw .invalidRequestStructure(details: "WLS design row \(i) contains non-finite value")
            }
            if weights[i] > 0.0 {
                activeRows.append(i)
            }
        }
        return (activeRows, cols)
    }

    private static func solveWeightedUnconstrained(
        design: [[Double]],
        targets: [Double],
        weights: [Double],
        rows: [Int],
        cols: Int
    ) throws(BasaltError) -> Solution {
        guard !rows.isEmpty else {
            return Solution(coefficients: Array(repeating: 0.0, count: cols), conditionNumberEstimate: nil, ridgeApplied: 0.0)
        }
        var flat = Array(repeating: 0.0, count: rows.count * cols)
        var rhs = Array(repeating: 0.0, count: rows.count)
        for (rIdx, src) in rows.enumerated() {
            let sw = Foundation.sqrt(weights[src])
            rhs[rIdx] = sw * targets[src]
            let base = rIdx * cols
            for j in 0 ..< cols {
                flat[base + j] = sw * design[src][j]
            }
        }
        return try solveCore(matrix: flat, rowCount: rows.count, colCount: cols, rhs: rhs)
    }

    private static func solveConstrained(
        design: [[Double]],
        targets: [Double],
        weights: [Double],
        rows: [Int],
        cols: Int,
        constraint: EqualityConstraint
    ) throws(BasaltError) -> Solution {
        let c = constraint.vector
        let normCSq = c.reduce(0.0) { $0 + $1 * $1 }
        if cols == 1 {
            let beta0 = constraint.rhs / c[0]
            guard beta0.isFinite else { throw .inferenceError("WLS constrained 1D solution is non-finite") }
            return Solution(coefficients: [beta0], conditionNumberEstimate: 1.0, ridgeApplied: 0.0)
        }
        guard !rows.isEmpty else {
            let scale = constraint.rhs / normCSq
            let beta = c.map { $0 * scale }
            guard beta.allSatisfy(\.isFinite) else { throw .inferenceError("WLS constrained solution is non-finite") }
            return Solution(coefficients: beta, conditionNumberEstimate: nil, ridgeApplied: 0.0)
        }
        let normC = Foundation.sqrt(normCSq)
        let alpha = c[0] >= 0.0 ? -normC : normC
        var v = c
        v[0] -= alpha
        let vNormSq = v.reduce(0.0) { $0 + $1 * $1 }
        let tau = vNormSq > 0.0 ? 2.0 / vNormSq : 0.0
        let z0 = constraint.rhs / alpha
        let reducedCols = cols - 1
        var flat = Array(repeating: 0.0, count: rows.count * reducedCols)
        var rhs = Array(repeating: 0.0, count: rows.count)
        for (rIdx, src) in rows.enumerated() {
            let sw = Foundation.sqrt(weights[src])
            var dot = 0.0
            for j in 0 ..< cols { dot += design[src][j] * v[j] }
            let a0 = sw * (design[src][0] - tau * dot * v[0])
            rhs[rIdx] = sw * targets[src] - a0 * z0
            let base = rIdx * reducedCols
            for j in 1 ..< cols {
                flat[base + j - 1] = sw * (design[src][j] - tau * dot * v[j])
            }
        }
        let reduced = try solveCore(matrix: flat, rowCount: rows.count, colCount: reducedCols, rhs: rhs)
        var z = [z0] + reduced.coefficients
        let zDot = zip(z, v).reduce(0.0) { $0 + $1.0 * $1.1 }
        for j in 0 ..< cols { z[j] -= tau * zDot * v[j] }
        let residual = constraint.rhs - zip(c, z).reduce(0.0) { $0 + $1.0 * $1.1 }
        let correction = residual / normCSq
        for j in 0 ..< cols { z[j] += correction * c[j] }
        guard z.allSatisfy(\.isFinite) else {
            throw .inferenceError("WLS constrained solution contains non-finite entries")
        }
        return Solution(
            coefficients: z,
            conditionNumberEstimate: reduced.conditionNumberEstimate,
            ridgeApplied: reduced.ridgeApplied
        )
    }
}

extension ConstrainedWLSSolver {
    private static func solveCore(
        matrix: [Double],
        rowCount m: Int,
        colCount n: Int,
        rhs: [Double]
    ) throws(BasaltError) -> Solution {
        if m >= n, n <= 256 {
            if let qrResult = try solveHouseholderQR(matrix: matrix, rowCount: m, colCount: n, rhs: rhs) {
                return qrResult
            }
        }
        return try solveCholeskyWithAdaptiveRidge(matrix: matrix, rowCount: m, colCount: n, rhs: rhs)
    }

    private struct ReflectorStep {
        let rows: Int
        let cols: Int
        let step: Int
        let u0: Double
        let beta: Double
    }

    private static func solveHouseholderQR(
        matrix: [Double],
        rowCount m: Int,
        colCount n: Int,
        rhs: [Double]
    ) throws(BasaltError) -> Solution? {
        var a = matrix
        var b = rhs
        var diagMax = 0.0
        var diagMin = Double.infinity
        for k in 0 ..< n {
            var normSq = 0.0
            for i in k ..< m {
                let val = a[i * n + k]
                normSq += val * val
            }
            guard normSq.isFinite else { throw .inferenceError("QR factorization overflowed") }
            if normSq == 0.0 { return nil }
            let norm = Foundation.sqrt(normSq)
            let x0 = a[k * n + k]
            let sign = x0 >= 0.0 ? 1.0 : -1.0
            let u0 = x0 + sign * norm
            let beta = 1.0 / (norm * (norm + abs(x0)))
            a[k * n + k] = -sign * norm
            let spec = ReflectorStep(rows: m, cols: n, step: k, u0: u0, beta: beta)
            applyReflectorToTrailingColumns(&a, rhs: &b, spec: spec)
            let absDiag = abs(a[k * n + k])
            diagMax = max(diagMax, absDiag)
            diagMin = min(diagMin, absDiag)
        }
        guard diagMax > 0.0 else {
            return Solution(coefficients: Array(repeating: 0.0, count: n), conditionNumberEstimate: nil, ridgeApplied: 0.0)
        }
        let cond = diagMin > 0.0 ? diagMax / diagMin : Double.infinity
        guard diagMin > 1e-10 * diagMax else { return nil }
        let x = backSubstitute(upper: a, cols: n, rhs: b)
        guard x.allSatisfy(\.isFinite) else { throw .inferenceError("QR back-substitution produced non-finite value") }
        return Solution(coefficients: x, conditionNumberEstimate: cond, ridgeApplied: 0.0)
    }

    private static func applyReflectorToTrailingColumns(
        _ a: inout [Double],
        rhs b: inout [Double],
        spec: ReflectorStep
    ) {
        let m = spec.rows
        let n = spec.cols
        let k = spec.step
        for j in (k + 1) ..< n {
            var dot = spec.u0 * a[k * n + j]
            for i in (k + 1) ..< m {
                dot += a[i * n + k] * a[i * n + j]
            }
            let scale = spec.beta * dot
            a[k * n + j] -= scale * spec.u0
            for i in (k + 1) ..< m {
                a[i * n + j] -= scale * a[i * n + k]
            }
        }
        var bDot = spec.u0 * b[k]
        for i in (k + 1) ..< m {
            bDot += a[i * n + k] * b[i]
        }
        let bScale = spec.beta * bDot
        b[k] -= bScale * spec.u0
        for i in (k + 1) ..< m {
            b[i] -= bScale * a[i * n + k]
        }
    }

    private static func backSubstitute(upper a: [Double], cols n: Int, rhs b: [Double]) -> [Double] {
        var x = Array(repeating: 0.0, count: n)
        for i in stride(from: n - 1, through: 0, by: -1) {
            var sum = b[i]
            for j in (i + 1) ..< n {
                sum -= a[i * n + j] * x[j]
            }
            x[i] = sum / a[i * n + i]
        }
        return x
    }
}

extension ConstrainedWLSSolver {
    private static func solveCholeskyWithAdaptiveRidge(
        matrix: [Double],
        rowCount m: Int,
        colCount n: Int,
        rhs: [Double]
    ) throws(BasaltError) -> Solution {
        var gram = Array(repeating: 0.0, count: n * n)
        var atr = Array(repeating: 0.0, count: n)
        for r in 0 ..< m {
            let base = r * n
            let yr = rhs[r]
            for i in 0 ..< n {
                let ai = matrix[base + i]
                if ai == 0.0 { continue }
                atr[i] += ai * yr
                let gRow = i * n
                for j in 0 ... i {
                    gram[gRow + j] += ai * matrix[base + j]
                }
            }
        }
        var trace = 0.0
        for i in 0 ..< n { trace += gram[i * n + i] }
        guard trace.isFinite else { throw .inferenceError("normal equations overflowed") }
        if trace == 0.0 {
            return Solution(coefficients: Array(repeating: 0.0, count: n), conditionNumberEstimate: nil, ridgeApplied: 0.0)
        }
        let baseRidge = max(1e-10, 1e-8 * (trace / Double(n)))
        let candidates: [Double] = (m >= n && n > 256)
            ? [0.0, baseRidge, baseRidge * 1e2, baseRidge * 1e4, baseRidge * 1e6, baseRidge * 1e8]
            : [baseRidge, baseRidge * 1e2, baseRidge * 1e4, baseRidge * 1e6, baseRidge * 1e8]
        for ridge in candidates {
            if let (x, cond) = choleskySolve(lowerGram: gram, rhs: atr, size: n, ridge: ridge), x.allSatisfy(\.isFinite) {
                return Solution(coefficients: x, conditionNumberEstimate: cond, ridgeApplied: ridge)
            }
        }
        throw .inferenceError("WLS normal equations failed to factorize cleanly")
    }

    private static func choleskySolve(
        lowerGram: [Double],
        rhs: [Double],
        size n: Int,
        ridge: Double
    ) -> ([Double], Double)? {
        var l = Array(repeating: 0.0, count: n * n)
        var maxDiag = 0.0
        var minDiag = Double.infinity
        for i in 0 ..< n {
            for j in 0 ... i {
                var sum = lowerGram[i * n + j] + (i == j ? ridge : 0.0)
                for k in 0 ..< j {
                    sum -= l[i * n + k] * l[j * n + k]
                }
                if i == j {
                    guard sum > 0.0, sum.isFinite else { return nil }
                    let root = Foundation.sqrt(sum)
                    l[i * n + i] = root
                    maxDiag = max(maxDiag, root)
                    minDiag = min(minDiag, root)
                } else {
                    l[i * n + j] = sum / l[j * n + j]
                }
            }
        }
        let cond = minDiag > 0.0 ? (maxDiag / minDiag) * (maxDiag / minDiag) : Double.infinity
        if ridge == 0.0, cond > 1e12 { return nil }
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
        return (x, cond)
    }
}
