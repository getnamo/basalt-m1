import Foundation

public enum RegMixError: Error, Sendable, Equatable, LocalizedError {
    case emptyInput(String)
    case dimensionMismatch(expected: Int, actual: Int)
    case nonFiniteValue(String)
    case zeroNormInput(String)
    case singularSystem(String)
    case invalidConfiguration(String)

    public var errorDescription: String? {
        switch self {
        case .emptyInput(let ctx): "RegMix empty input: \(ctx)"
        case .dimensionMismatch(let expected, let actual): "RegMix dimension mismatch: expected \(expected), got \(actual)"
        case .nonFiniteValue(let ctx): "RegMix non-finite value in \(ctx)"
        case .zeroNormInput(let ctx): "RegMix zero-norm input in \(ctx)"
        case .singularSystem(let ctx): "RegMix singular linear system in \(ctx)"
        case .invalidConfiguration(let ctx): "RegMix invalid configuration: \(ctx)"
        }
    }
}

public struct RegMixObservation: Sendable, Codable, Equatable {
    public let weights: [Double]
    public let loss: Double

    public init(weights: [Double], loss: Double) {
        self.weights = weights
        self.loss = loss
    }
}

public struct RegMixResult: Sendable, Codable, Equatable {
    public let domainNames: [String]
    public let optimalWeights: [Double]
    public let weightsByDomain: [String: Double]
    public let predictedLoss: Double
    public let intercept: Double
    public let coefficients: [Double]
    public let rSquared: Double

    enum CodingKeys: String, CodingKey {
        case domainNames = "domain_names", optimalWeights = "optimal_weights", weightsByDomain = "weights_by_domain"
        case predictedLoss = "predicted_loss", intercept, coefficients, rSquared = "r_squared"
    }
}

public enum RegMixSolver {
    public static func projectOntoSimplex(_ values: [Double]) throws(RegMixError) -> [Double] {
        guard !values.isEmpty else { throw .emptyInput("simplex projection requires non-empty vector") }
        guard values.allSatisfy(\.isFinite) else { throw .nonFiniteValue("simplex projection input") }
        let shift = values.max() ?? 0.0
        let shifted = values.map { $0 - shift }
        var sorted = shifted
        sorted.sort { $0 > $1 }
        var prefixSum = 0.0
        var theta = 0.0
        for (idx, u) in sorted.enumerated() {
            prefixSum += u
            let candidateTheta = (1.0 - prefixSum) / Double(idx + 1)
            if u + candidateTheta > 0 { theta = candidateTheta }
        }
        var projected = shifted.map { max($0 + theta, 0.0) }
        return try normalizeExactSimplex(&projected)
    }

    public static func fitRidgeRegression(
        observations: [RegMixObservation],
        domainCount: Int,
        ridgeLambda: Double = 1e-4
    ) throws(RegMixError) -> (intercept: Double, coefficients: [Double], rSquared: Double) {
        guard domainCount >= 1 else { throw .invalidConfiguration("domainCount must be >= 1") }
        guard !observations.isEmpty else { throw .emptyInput("observations cannot be empty") }
        guard ridgeLambda.isFinite, ridgeLambda > 0 else { throw .invalidConfiguration("ridgeLambda must be finite and > 0") }
        for (idx, obs) in observations.enumerated() {
            guard obs.weights.count == domainCount else { throw .dimensionMismatch(expected: domainCount, actual: obs.weights.count) }
            guard obs.loss.isFinite, obs.weights.allSatisfy(\.isFinite) else { throw .nonFiniteValue("observation[\(idx)]") }
            let l1 = obs.weights.reduce(0.0) { $0 + abs($1) }
            guard l1 > 0 else { throw .zeroNormInput("observation[\(idx)].weights") }
        }
        let params = domainCount + 1
        var gram = [[Double]](repeating: [Double](repeating: 0.0, count: params), count: params)
        var rhs = [Double](repeating: 0.0, count: params)
        for obs in observations {
            let row = [1.0] + obs.weights
            for i in 0 ..< params {
                rhs[i] += row[i] * obs.loss
                for j in 0 ..< params { gram[i][j] += row[i] * row[j] }
            }
        }
        for i in 1 ..< params { gram[i][i] += ridgeLambda }
        let solved = try solveLinearSystem(matrix: gram, rhs: rhs)
        let intercept = solved[0]
        let coefs = Array(solved[1...])
        let r2 = computeRSquared(observations: observations, intercept: intercept, coefficients: coefs)
        return (intercept, coefs, r2)
    }

    public static func solve(
        domainNames: [String],
        observations: [RegMixObservation],
        ridgeLambda: Double = 1e-4,
        stepSize: Double = 0.25,
        iterations: Int = 200,
        minWeightFloor: Double = 0.0
    ) throws(RegMixError) -> RegMixResult {
        let k = domainNames.count
        guard k >= 1 else { throw .emptyInput("domainNames cannot be empty") }
        guard domainNames.allSatisfy({ !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }), Set(domainNames).count == k else {
            throw .invalidConfiguration("domainNames must be non-empty and unique")
        }
        guard stepSize.isFinite, stepSize > 0, iterations >= 1, minWeightFloor.isFinite, minWeightFloor >= 0, minWeightFloor * Double(k) <= 1.0 else {
            throw .invalidConfiguration("invalid stepSize, iterations, or minWeightFloor")
        }
        let fit = try fitRidgeRegression(observations: observations, domainCount: k, ridgeLambda: ridgeLambda)
        var weights = try projectOntoSimplex([Double](repeating: 1.0 / Double(k), count: k))
        let floorSlack = 1.0 - minWeightFloor * Double(k)
        for _ in 0 ..< iterations {
            var updated = [Double](repeating: 0.0, count: k)
            for i in 0 ..< k {
                let grad = fit.coefficients[i] + 1e-3 * (weights[i] - 1.0 / Double(k))
                updated[i] = weights[i] - stepSize * grad
            }
            var projected = try projectOntoSimplex(updated)
            if minWeightFloor > 0 {
                projected = projected.map { minWeightFloor + floorSlack * $0 }
                projected = try normalizeExactSimplex(&projected)
            }
            weights = projected
        }
        let predicted = fit.intercept + zip(fit.coefficients, weights).reduce(0.0) { $0 + $1.0 * $1.1 }
        guard predicted.isFinite else { throw .nonFiniteValue("predictedLoss") }
        let map = Dictionary(zip(domainNames, weights), uniquingKeysWith: { first, _ in first })
        return RegMixResult(
            domainNames: domainNames, optimalWeights: weights, weightsByDomain: map,
            predictedLoss: predicted, intercept: fit.intercept, coefficients: fit.coefficients, rSquared: fit.rSquared
        )
    }

    public static func stepDoReMi(
        currentWeights: [Double],
        domainLosses: [Double],
        referenceLosses: [Double],
        stepSize: Double = 0.1,
        smoothing: Double = 1e-3
    ) throws(RegMixError) -> [Double] {
        let k = currentWeights.count
        guard k >= 1 else { throw .emptyInput("currentWeights cannot be empty") }
        guard domainLosses.count == k, referenceLosses.count == k else {
            throw .dimensionMismatch(expected: k, actual: min(domainLosses.count, referenceLosses.count))
        }
        guard currentWeights.allSatisfy({ $0.isFinite && $0 >= 0 }),
              domainLosses.allSatisfy(\.isFinite), referenceLosses.allSatisfy(\.isFinite) else {
            throw .nonFiniteValue("DoReMi input vectors")
        }
        guard currentWeights.reduce(0.0, +) > 0 else { throw .zeroNormInput("currentWeights") }
        guard stepSize.isFinite, stepSize > 0, smoothing.isFinite, smoothing >= 0, smoothing < 1 else {
            throw .invalidConfiguration("invalid DoReMi stepSize or smoothing")
        }
        let excess = zip(domainLosses, referenceLosses).map { $0 - $1 }
        let maxExcess = excess.max() ?? 0.0
        var unnormalized = [Double](repeating: 0.0, count: k)
        for i in 0 ..< k {
            unnormalized[i] = currentWeights[i] * exp(min(50.0, max(-50.0, stepSize * (excess[i] - maxExcess))))
        }
        var normalized = try normalizeExactSimplex(&unnormalized)
        if smoothing > 0 {
            let uniform = 1.0 / Double(k)
            normalized = normalized.map { (1.0 - smoothing) * $0 + smoothing * uniform }
            normalized = try normalizeExactSimplex(&normalized)
        }
        return normalized
    }
}

private extension RegMixSolver {
    static func normalizeExactSimplex(_ vector: inout [Double]) throws(RegMixError) -> [Double] {
        guard vector.allSatisfy(\.isFinite) else { throw .nonFiniteValue("simplex normalization") }
        let sum = vector.reduce(0.0, +)
        guard sum.isFinite, sum > 0 else { throw .zeroNormInput("simplex vector has zero mass") }
        for i in vector.indices { vector[i] = max(0.0, vector[i] / sum) }
        guard let maxIdx = vector.indices.max(by: { vector[$0] < vector[$1] }) else {
            throw .zeroNormInput("empty simplex vector")
        }
        for _ in 0 ..< 2 {
            let delta = 1.0 - vector.reduce(0.0, +)
            if delta == 0 { break }
            if vector[maxIdx] + delta >= 0 { vector[maxIdx] += delta }
        }
        return vector
    }

    static func solveLinearSystem(matrix: [[Double]], rhs: [Double]) throws(RegMixError) -> [Double] {
        let n = rhs.count
        var a = matrix
        var b = rhs
        for col in 0 ..< n {
            var pivotRow = col
            var bestAbs = abs(a[col][col])
            for row in (col + 1) ..< n {
                let candidate = abs(a[row][col])
                if candidate > bestAbs { bestAbs = candidate; pivotRow = row }
            }
            guard bestAbs.isFinite, bestAbs > 1e-14 else { throw .singularSystem("pivot near zero at column \(col)") }
            if pivotRow != col {
                a.swapAt(col, pivotRow)
                b.swapAt(col, pivotRow)
            }
            let pivot = a[col][col]
            for row in (col + 1) ..< n {
                let factor = a[row][col] / pivot
                guard factor.isFinite else { throw .nonFiniteValue("Gaussian elimination factor") }
                for j in col ..< n { a[row][j] -= factor * a[col][j] }
                b[row] -= factor * b[col]
            }
        }
        var x = [Double](repeating: 0.0, count: n)
        for i in stride(from: n - 1, through: 0, by: -1) {
            var acc = b[i]
            for j in (i + 1) ..< n { acc -= a[i][j] * x[j] }
            let val = acc / a[i][i]
            guard val.isFinite else { throw .nonFiniteValue("back-substitution") }
            x[i] = val
        }
        return x
    }

    static func computeRSquared(observations: [RegMixObservation], intercept: Double, coefficients: [Double]) -> Double {
        let meanY = observations.reduce(0.0) { $0 + $1.loss } / Double(observations.count)
        var ssTot = 0.0
        var ssRes = 0.0
        for obs in observations {
            let pred = intercept + zip(coefficients, obs.weights).reduce(0.0) { $0 + $1.0 * $1.1 }
            let diffY = obs.loss - meanY
            let diffRes = obs.loss - pred
            ssTot += diffY * diffY
            ssRes += diffRes * diffRes
        }
        guard ssTot > 1e-15 else { return ssRes <= 1e-15 ? 1.0 : 0.0 }
        return max(-1.0, min(1.0, 1.0 - (ssRes / ssTot)))
    }
}
