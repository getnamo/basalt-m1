import Foundation

public struct DKEThresholdConfig: Sendable, Equatable {
    public var tailProbability: Double
    public var exceedanceFraction: Double
    public var minExceedances: Int
    public var backgroundMargin: Double
    public var hardNegativeMargin: Double
    public var confidenceZ: Double

    public init(
        tailProbability: Double = 1e-5,
        exceedanceFraction: Double = 0.05,
        minExceedances: Int = 32,
        backgroundMargin: Double = 0.0,
        hardNegativeMargin: Double = 0.02,
        confidenceZ: Double = 1.6448536269514722
    ) {
        self.tailProbability = tailProbability
        self.exceedanceFraction = exceedanceFraction
        self.minExceedances = minExceedances
        self.backgroundMargin = backgroundMargin
        self.hardNegativeMargin = hardNegativeMargin
        self.confidenceZ = confidenceZ
    }
}

public struct DKEThresholdEstimate: Sendable, Equatable {
    public let threshold: Float
    public let evtQuantileUCL: Double
    public let evtPointEstimate: Double
    public let hardNegativeMax: Double
    public let exceedanceThresholdU: Double
    public let xi: Double
    public let sigma: Double
    public let usedFallback: Bool
}

public struct GPDFitResult: Sendable, Equatable {
    public let xi: Double
    public let sigma: Double
    public let usedFallback: Bool
}

public enum EVTThresholdEngine {
    public static func scoreFP16Vectors(
        keyBits: [UInt16],
        bankBits: [UInt16],
        dimension: Int,
        count: Int
    ) -> [Float] {
        guard dimension > 0, count > 0, keyBits.count == dimension, bankBits.count >= count * dimension else {
            return []
        }
        let keyF32 = keyBits.map { Float(Float16(bitPattern: $0)) }
        var scores = [Float](repeating: 0, count: count)
        for row in 0 ..< count {
            let base = row * dimension
            var acc: Float = 0
            for col in 0 ..< dimension {
                acc += keyF32[col] * Float(Float16(bitPattern: bankBits[base + col]))
            }
            scores[row] = acc
        }
        return scores
    }

    public static func highQuantile(of scores: [Float], probability: Double) -> Double {
        let valid = scores.filter(\.isFinite).sorted()
        guard !valid.isEmpty else { return -.infinity }
        let clamped = min(max(probability, 0.0), 1.0)
        let index = min(valid.count - 1, max(0, Int((Double(valid.count - 1) * clamped).rounded(.down))))
        return Double(valid[index])
    }

    public static func estimateThreshold(
        backgroundScores: [Float],
        hardNegativeScores: [Float],
        config: DKEThresholdConfig = DKEThresholdConfig()
    ) -> DKEThresholdEstimate {
        let validBg = backgroundScores.filter(\.isFinite).sorted()
        let hardMax = hardNegativeScores.filter(\.isFinite).map(Double.init).max() ?? -.infinity
        let hardLimit = hardMax.isFinite ? hardMax + config.hardNegativeMargin : -.infinity

        guard let rawMax = validBg.last else {
            return DKEThresholdEstimate(
                threshold: hardLimit.isFinite ? Float(hardLimit) : 0,
                evtQuantileUCL: -.infinity, evtPointEstimate: -.infinity, hardNegativeMax: hardMax,
                exceedanceThresholdU: -.infinity, xi: 0, sigma: 0, usedFallback: true)
        }
        let empiricalMax = Double(rawMax)

        let n = validBg.count
        let tailCount = min(n - 1, max(config.minExceedances, Int((Double(n) * config.exceedanceFraction).rounded(.down))))
        let thresholdIndex = max(0, n - tailCount - 1)
        let u = Double(validBg[thresholdIndex])
        let exceedances = validBg[(thresholdIndex + 1)...].compactMap { value -> Double? in
            let diff = Double(value) - u
            return diff > 0 ? diff : nil
        }
        let zetaU = Double(exceedances.count) / Double(n)

        guard exceedances.count >= 10, config.tailProbability > 0, config.tailProbability < 1, zetaU > config.tailProbability else {
            return DKEThresholdEstimate(
                threshold: Float(max(empiricalMax + config.backgroundMargin, hardLimit)),
                evtQuantileUCL: empiricalMax, evtPointEstimate: empiricalMax, hardNegativeMax: hardMax,
                exceedanceThresholdU: u, xi: 0, sigma: 0, usedFallback: true)
        }

        let fit = fitGPD(exceedances: exceedances)
        let (point, ucl) = quantileWithUCL(
            u: u, zetaU: zetaU, sampleSize: n, exceedanceCount: exceedances.count, fit: fit, config: config)
        return DKEThresholdEstimate(
            threshold: Float(max(ucl + config.backgroundMargin, hardLimit)),
            evtQuantileUCL: ucl, evtPointEstimate: point, hardNegativeMax: hardMax,
            exceedanceThresholdU: u, xi: fit.xi, sigma: fit.sigma, usedFallback: fit.usedFallback)
    }

    public static func fitGPD(exceedances rawExceedances: [Double]) -> GPDFitResult {
        let sorted = rawExceedances.filter { $0.isFinite && $0 > 0 }.sorted()
        guard let yMin = sorted.first, let yMax = sorted.last, sorted.count >= 10, yMax - yMin > 1e-12 else {
            let meanVal = sorted.isEmpty ? 1e-6 : sorted.reduce(0, +) / Double(sorted.count)
            return GPDFitResult(xi: 0, sigma: max(meanVal, 1e-9), usedFallback: true)
        }
        let pwm = initialPWM(sorted: sorted)
        var bestXi = pwm.xi
        var bestSigma = pwm.sigma
        var bestLogL = logLikelihood(sorted: sorted, xi: bestXi, sigma: bestSigma)

        let gridSteps = 20
        for step in 0 ... gridSteps {
            let xi = -0.45 + (0.95 * Double(step) / Double(gridSteps))
            if let sigma = optimalSigma(sorted: sorted, xi: xi) {
                let ll = logLikelihood(sorted: sorted, xi: xi, sigma: sigma)
                if ll > bestLogL {
                    bestXi = xi
                    bestSigma = sigma
                    bestLogL = ll
                }
            }
        }

        var lo = max(-0.45, bestXi - 0.08)
        var hi = min(0.50, bestXi + 0.08)
        let phi = (5.0.squareRoot() - 1.0) / 2.0
        for _ in 0 ..< 28 {
            let x1 = hi - phi * (hi - lo)
            let x2 = lo + phi * (hi - lo)
            let f1 = profileLogL(sorted: sorted, xi: x1)
            let f2 = profileLogL(sorted: sorted, xi: x2)
            if f1 < f2 { lo = x1 } else { hi = x2 }
        }
        let finalXi = 0.5 * (lo + hi)
        if let finalSigma = optimalSigma(sorted: sorted, xi: finalXi) {
            let finalLL = logLikelihood(sorted: sorted, xi: finalXi, sigma: finalSigma)
            if finalLL >= bestLogL {
                bestXi = finalXi
                bestSigma = finalSigma
            }
        }
        return GPDFitResult(xi: bestXi, sigma: bestSigma, usedFallback: false)
    }
}

extension EVTThresholdEngine {
    private static func initialPWM(sorted: [Double]) -> (xi: Double, sigma: Double) {
        let m = Double(sorted.count)
        var alpha0 = 0.0
        var alpha1 = 0.0
        for (index, y) in sorted.enumerated() {
            let p = (Double(index) + 0.35) / m
            alpha0 += y
            alpha1 += y * (1.0 - p)
        }
        alpha0 /= m
        alpha1 /= m
        let denom = alpha0 - 2.0 * alpha1
        guard denom > 1e-12 else { return (0.0, max(alpha0, 1e-9)) }
        let xi = min(0.45, max(-0.40, 2.0 - alpha0 / denom))
        let sigma = max(1e-9, alpha0 * (1.0 - xi))
        return (xi, sigma)
    }

    private static func profileLogL(sorted: [Double], xi: Double) -> Double {
        guard let sigma = optimalSigma(sorted: sorted, xi: xi) else { return -.infinity }
        return logLikelihood(sorted: sorted, xi: xi, sigma: sigma)
    }

    private static func optimalSigma(sorted: [Double], xi: Double) -> Double? {
        let m = Double(sorted.count)
        let meanY = sorted.reduce(0, +) / m
        if abs(xi) < 1e-6 { return max(meanY, 1e-12) }
        let yMax = sorted[sorted.count - 1]
        let target = 1.0 / (1.0 + xi)
        let lowerBound = xi < 0 ? (-xi * yMax) * (1.0 + 1e-6) : max(1e-12, meanY * 1e-4)
        var lo = lowerBound
        var hi = max(lo * 2.0, meanY * 16.0)
        while let gHi = meanInverseRatio(sorted: sorted, xi: xi, sigma: hi) {
            if xi > 0 ? (gHi >= target) : (gHi <= target) { break }
            hi *= 2.0
            if hi > 1e12 { return nil }
        }
        for _ in 0 ..< 48 {
            let mid = 0.5 * (lo + hi)
            guard let gMid = meanInverseRatio(sorted: sorted, xi: xi, sigma: mid) else {
                lo = mid
                continue
            }
            if xi > 0 {
                if gMid < target { lo = mid } else { hi = mid }
            } else {
                if gMid > target { lo = mid } else { hi = mid }
            }
        }
        return 0.5 * (lo + hi)
    }

    private static func meanInverseRatio(sorted: [Double], xi: Double, sigma: Double) -> Double? {
        var total = 0.0
        for y in sorted {
            let term = 1.0 + xi * y / sigma
            guard term > 1e-12 else { return nil }
            total += 1.0 / term
        }
        return total / Double(sorted.count)
    }

    private static func logLikelihood(sorted: [Double], xi: Double, sigma: Double) -> Double {
        guard sigma > 1e-12 else { return -.infinity }
        let m = Double(sorted.count)
        if abs(xi) < 1e-6 {
            let sumY = sorted.reduce(0, +)
            return -m * log(sigma) - sumY / sigma
        }
        var sumLog = 0.0
        for y in sorted {
            let term = 1.0 + xi * y / sigma
            guard term > 1e-12 else { return -.infinity }
            sumLog += log(term)
        }
        return -m * log(sigma) - (1.0 + 1.0 / xi) * sumLog
    }

    private static func quantileWithUCL(
        u: Double,
        zetaU: Double,
        sampleSize: Int,
        exceedanceCount: Int,
        fit: GPDFitResult,
        config: DKEThresholdConfig
    ) -> (point: Double, ucl: Double) {
        let rho = config.tailProbability / zetaU
        let logRho = log(rho)
        let xi = fit.xi
        let sigma = fit.sigma
        let point: Double
        let dSigma: Double
        let dXi: Double
        let rhoNegXi: Double
        if abs(xi) < 1e-5 {
            rhoNegXi = 1.0
            point = u - sigma * logRho
            dSigma = -logRho
            dXi = 0.5 * sigma * logRho * logRho
        } else {
            rhoNegXi = pow(rho, -xi)
            let diff = rhoNegXi - 1.0
            point = u + (sigma / xi) * diff
            dSigma = diff / xi
            dXi = -(sigma / (xi * xi)) * diff - (sigma / xi) * rhoNegXi * logRho
        }
        let nu = Double(exceedanceCount)
        let varZeta = zetaU * (1.0 - zetaU) / Double(sampleSize)
        let dZeta = (sigma / zetaU) * rhoNegXi
        let onePlusXi = 1.0 + xi
        let vSigmaSigma = (2.0 * sigma * sigma * onePlusXi) / nu
        let vXiXi = (onePlusXi * onePlusXi) / nu
        let vSigmaXi = -(sigma * onePlusXi) / nu
        let varQ = varZeta * dZeta * dZeta
            + vSigmaSigma * dSigma * dSigma
            + 2.0 * vSigmaXi * dSigma * dXi
            + vXiXi * dXi * dXi
        let stdErr = varQ > 0 ? varQ.squareRoot() : 0.0
        return (point, point + config.confidenceZ * stdErr)
    }
}
