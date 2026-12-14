import Foundation

public enum AdditiveEnergyKLCore {
    public static func logSumExp(_ values: Span<Double>) -> Double {
        guard !values.isEmpty else { return -.infinity }
        var maxVal = -Double.infinity
        for i in values.indices {
            let v = values[i]
            if v.isNaN { return .nan }
            if v > maxVal { maxVal = v }
        }
        if maxVal == .infinity { return .infinity }
        if maxVal == -.infinity { return -.infinity }
        var sum = 0.0
        for i in values.indices { sum += exp(values[i] - maxVal) }
        return maxVal + log(sum)
    }

    public static func logSumExp(_ values: [Double]) -> Double {
        logSumExp(values.span)
    }

    public static func klDivergence(logP: Span<Double>, logQ: Span<Double>) -> Double {
        guard logP.count == logQ.count else { return .nan }
        var acc = 0.0
        var hasInfinity = false
        for i in logP.indices {
            let lp = logP[i]
            let lq = logQ[i]
            if lp.isNaN || lq.isNaN { return .nan }
            if lp == -.infinity { continue }
            if lp == .infinity { return .nan }
            let p = exp(lp)
            if p == 0.0 { continue }
            if lq == -.infinity {
                hasInfinity = true
                continue
            }
            if lq == .infinity { return .nan }
            if !hasInfinity { acc += p * (lp - lq) }
        }
        return hasInfinity ? .infinity : acc
    }

    public static func klDivergence(logP: [Double], logQ: [Double]) -> Double {
        klDivergence(logP: logP.span, logQ: logQ.span)
    }

    public static func entropy(logP: Span<Double>) -> Double {
        var acc = 0.0
        for i in logP.indices {
            let lp = logP[i]
            if lp.isNaN { return .nan }
            if lp == -.infinity { continue }
            if lp == .infinity { return .nan }
            let p = exp(lp)
            if p == 0.0 { continue }
            acc -= p * lp
        }
        return acc
    }

    public static func decodeAndDecompose(from data: Data) throws(BasaltError) -> AdditiveKLDecompositionReport {
        try ProbabilisticCircuitSpec.rejectDuplicateJSONKeys(in: data, prefix: "kl_decompose")
        let request: AdditiveKLDecompositionRequest
        do {
            request = try JSONDecoder().decode(AdditiveKLDecompositionRequest.self, from: data)
        } catch {
            throw .invalidRequestStructure(details: "kl_decompose: invalid JSON request: \(error.localizedDescription)")
        }
        return try decompose(request)
    }

    public static func decompose(_ request: AdditiveKLDecompositionRequest) throws(BasaltError) -> AdditiveKLDecompositionReport {
        let (cardinalities, totalStates) = try validateAndCountStates(request)
        let (logP, logZ) = try buildNormalizedLogDistribution(request, cardinalities: cardinalities, totalStates: totalStates)
        let resolvedOrder = min(request.maxOrder, cardinalities.count)
        let h = clampNearZero(entropy(logP: logP.span))
        let uniformLogQ = [Double](repeating: -log(Double(totalStates)), count: totalStates)
        let totalKL = clampNearZero(klDivergence(logP: logP, logQ: uniformLogQ))
        let (levels, models, gainSum, finalKL) = computeHierarchy(
            logP: logP, uniformLogQ: uniformLogQ, totalKL: totalKL,
            cardinalities: cardinalities, resolvedOrder: resolvedOrder, options: request.ipfOptions
        )
        let variableIDs = request.variables.map(\.id)
        let context = CandidateContext(
            logP: logP, cardinalities: cardinalities, variableIDs: variableIDs,
            options: request.ipfOptions, topK: request.topCandidateCount
        )
        let candidates = buildNextModeCandidates(context: context, resolvedOrder: resolvedOrder, models: models)
        let telescopingSum = gainSum + finalKL
        var report = AdditiveKLDecompositionReport(
            variableIDs: variableIDs, cardinalities: cardinalities, stateCount: totalStates,
            logPartitionFunction: logZ, entropy: h, totalKLFromUniform: totalKL
        )
        report.levels = levels
        report.telescopingSum = telescopingSum
        report.telescopingResidual = abs(totalKL - telescopingSum)
        report.residualKL = finalKL
        report.nextModeCandidates = candidates
        return report
    }
}

extension AdditiveEnergyKLCore {
    struct ScopePartition {
        let scope: [Int]
        let buckets: [[Int]]
        let targetLogMarginals: [Double]
    }

    struct CandidateContext {
        let logP: [Double]
        let cardinalities: [Int]
        let variableIDs: [String]
        let options: AdditiveIPFOptions
        let topK: Int
    }

    public static func projectMProjection(
        logP: [Double],
        cardinalities: [Int],
        scopes: [[Int]],
        options: AdditiveIPFOptions = AdditiveIPFOptions()
    ) -> IPFProjectionResult {
        let stateCount = logP.count
        guard stateCount > 0 else {
            return IPFProjectionResult(logQ: [], iterationsUsed: 0, maxMarginalError: 0, converged: true)
        }
        if scopes.isEmpty {
            let uniform = [Double](repeating: -log(Double(stateCount)), count: stateCount)
            return IPFProjectionResult(logQ: uniform, iterationsUsed: 0, maxMarginalError: 0, converged: true)
        }
        guard options.maxIterations >= 1 else {
            let uniform = [Double](repeating: -log(Double(stateCount)), count: stateCount)
            let partitions = scopes.map { buildPartition(logP: logP, cardinalities: cardinalities, scope: $0) }
            let err = computeMaxMarginalError(logQ: uniform, partitions: partitions)
            return IPFProjectionResult(logQ: uniform, iterationsUsed: 0, maxMarginalError: err, converged: err <= options.tolerance)
        }
        if scopes.contains(where: { $0.count == cardinalities.count }) {
            return IPFProjectionResult(logQ: logP, iterationsUsed: 1, maxMarginalError: 0, converged: true)
        }
        let partitions = scopes.map { buildPartition(logP: logP, cardinalities: cardinalities, scope: $0) }
        if partitions.count == cardinalities.count && partitions.allSatisfy({ $0.scope.count == 1 }) {
            return closedFormUnaryProjection(partitions: partitions, stateCount: stateCount)
        }
        return runIPFLoop(partitions: partitions, stateCount: stateCount, options: options)
    }

    public static func rankInteractionModes(
        logP: [Double],
        cardinalities: [Int],
        variableIDs: [String],
        baseOrder: Int,
        candidateOrder: Int,
        options: AdditiveIPFOptions = AdditiveIPFOptions()
    ) -> [AdditiveKLModeCandidate] {
        guard options.maxIterations >= 1,
              candidateOrder >= 1, candidateOrder <= cardinalities.count,
              baseOrder >= 0, baseOrder < candidateOrder else { return [] }
        let baseScopes = baseOrder == 0 ? [] : subsets(of: cardinalities.count, size: baseOrder)
        let baseFit = projectMProjection(logP: logP, cardinalities: cardinalities, scopes: baseScopes, options: options)
        let context = CandidateContext(
            logP: logP, cardinalities: cardinalities, variableIDs: variableIDs,
            options: options, topK: AdditiveKLLimits.maxCandidateModes
        )
        return rankCandidates(
            context: context, baseLogQ: baseFit.logQ, baseOrder: baseOrder,
            baseScopes: baseScopes, candidateOrder: candidateOrder
        )
    }

    private static func computeHierarchy(
        logP: [Double],
        uniformLogQ: [Double],
        totalKL: Double,
        cardinalities: [Int],
        resolvedOrder: Int,
        options: AdditiveIPFOptions
    ) -> ([AdditiveKLModeLevel], [Int: [Double]], Double, Double) {
        var levels: [AdditiveKLModeLevel] = [
            AdditiveKLModeLevel(order: 0, klToTarget: totalKL, incrementalGain: 0, pythagoreanKL: 0, pythagoreanResidual: 0),
        ]
        var prevLogQ = uniformLogQ
        var prevKL = totalKL
        var models: [Int: [Double]] = [0: uniformLogQ]
        var gainSum = 0.0
        for order in 1...resolvedOrder {
            let scopes = subsets(of: cardinalities.count, size: order)
            let fit = projectMProjection(logP: logP, cardinalities: cardinalities, scopes: scopes, options: options)
            let klCurr = clampNearZero(klDivergence(logP: logP, logQ: fit.logQ))
            let gain = clampNearZero(prevKL - klCurr)
            let pythKL = clampNearZero(klDivergence(logP: fit.logQ, logQ: prevLogQ))
            var level = AdditiveKLModeLevel(
                order: order, klToTarget: klCurr, incrementalGain: gain,
                pythagoreanKL: pythKL, pythagoreanResidual: abs((prevKL - klCurr) - pythKL)
            )
            level.ipfIterationsUsed = fit.iterationsUsed
            level.maxMarginalError = fit.maxMarginalError
            level.converged = fit.converged
            levels.append(level)
            models[order] = fit.logQ
            gainSum += gain
            prevLogQ = fit.logQ
            prevKL = klCurr
        }
        return (levels, models, gainSum, prevKL)
    }

    private static func buildNextModeCandidates(
        context: CandidateContext,
        resolvedOrder: Int,
        models: [Int: [Double]]
    ) -> [AdditiveKLModeCandidate] {
        let d = context.cardinalities.count
        guard d >= 2 else { return [] }
        let baseOrder = resolvedOrder < d ? resolvedOrder : max(1, resolvedOrder - 1)
        let candidateOrder = min(d, baseOrder + 1)
        guard candidateOrder > baseOrder, let baseLogQ = models[baseOrder] else { return [] }
        let baseScopes = baseOrder == 0 ? [] : subsets(of: d, size: baseOrder)
        return rankCandidates(
            context: context, baseLogQ: baseLogQ, baseOrder: baseOrder,
            baseScopes: baseScopes, candidateOrder: candidateOrder
        )
    }

    private static func rankCandidates(
        context: CandidateContext,
        baseLogQ: [Double],
        baseOrder: Int,
        baseScopes: [[Int]],
        candidateOrder: Int
    ) -> [AdditiveKLModeCandidate] {
        let baseKL = clampNearZero(klDivergence(logP: context.logP, logQ: baseLogQ))
        let allCandidates = subsets(of: context.cardinalities.count, size: candidateOrder)
        var scored = allCandidates.prefix(AdditiveKLLimits.maxCandidateModes).map { scope -> AdditiveKLModeCandidate in
            let part = buildPartition(logP: context.logP, cardinalities: context.cardinalities, scope: scope)
            let baseMarg = part.buckets.map { logSumExpIndexed(baseLogQ, indices: $0) }
            let miScore = clampNearZero(klDivergence(logP: part.targetLogMarginals, logQ: baseMarg))
            let fit = projectMProjection(
                logP: context.logP, cardinalities: context.cardinalities,
                scopes: baseScopes + [scope], options: context.options
            )
            let residual = clampNearZero(klDivergence(logP: context.logP, logQ: fit.logQ))
            var candidate = AdditiveKLModeCandidate(
                scope: scope, variableIDs: scope.map { context.variableIDs[$0] },
                order: candidateOrder, baseOrder: baseOrder,
                klGain: clampNearZero(baseKL - residual), residualKL: residual
            )
            candidate.mutualInformationScore = miScore
            return candidate
        }
        scored.sort { lhs, rhs in
            if lhs.klGain != rhs.klGain { return lhs.klGain > rhs.klGain }
            if lhs.mutualInformationScore != rhs.mutualInformationScore {
                return lhs.mutualInformationScore > rhs.mutualInformationScore
            }
            return lhs.scope.lexicographicallyPrecedes(rhs.scope)
        }
        return Array(scored.prefix(max(1, min(context.topK, AdditiveKLLimits.maxCandidateModes))))
    }
}

extension AdditiveEnergyKLCore {
    private static func closedFormUnaryProjection(
        partitions: [ScopePartition],
        stateCount: Int
    ) -> IPFProjectionResult {
        var logQ = [Double](repeating: 0.0, count: stateCount)
        for partition in partitions {
            for (bIdx, bucket) in partition.buckets.enumerated() {
                let target = partition.targetLogMarginals[bIdx]
                for state in bucket {
                    logQ[state] = (target == -.infinity || logQ[state] == -.infinity) ? -.infinity : (logQ[state] + target)
                }
            }
        }
        normalizeInPlace(&logQ)
        let maxErr = computeMaxMarginalError(logQ: logQ, partitions: partitions)
        return IPFProjectionResult(logQ: logQ, iterationsUsed: 1, maxMarginalError: maxErr, converged: true)
    }

    private static func runIPFLoop(
        partitions: [ScopePartition],
        stateCount: Int,
        options: AdditiveIPFOptions
    ) -> IPFProjectionResult {
        var logQ = [Double](repeating: -log(Double(stateCount)), count: stateCount)
        guard options.maxIterations >= 1 else {
            let err = computeMaxMarginalError(logQ: logQ, partitions: partitions)
            return IPFProjectionResult(logQ: logQ, iterationsUsed: 0, maxMarginalError: err, converged: err <= options.tolerance)
        }
        var lastError = Double.infinity
        var used = 0
        for iter in 1...options.maxIterations {
            used = iter
            for partition in partitions {
                applyIPFUpdate(partition: partition, logQ: &logQ)
                normalizeInPlace(&logQ)
            }
            lastError = computeMaxMarginalError(logQ: logQ, partitions: partitions)
            if lastError <= options.tolerance {
                return IPFProjectionResult(logQ: logQ, iterationsUsed: used, maxMarginalError: lastError, converged: true)
            }
        }
        return IPFProjectionResult(logQ: logQ, iterationsUsed: used, maxMarginalError: lastError, converged: lastError <= options.tolerance)
    }

    private static func applyIPFUpdate(partition: ScopePartition, logQ: inout [Double]) {
        for (bIdx, bucket) in partition.buckets.enumerated() {
            let target = partition.targetLogMarginals[bIdx]
            if target == -.infinity {
                for state in bucket { logQ[state] = -.infinity }
                continue
            }
            let current = logSumExpIndexed(logQ, indices: bucket)
            guard current.isFinite else { continue }
            let delta = target - current
            for state in bucket where logQ[state] != -.infinity { logQ[state] += delta }
        }
    }

    private static func computeMaxMarginalError(logQ: [Double], partitions: [ScopePartition]) -> Double {
        var maxErr = 0.0
        for partition in partitions {
            for (bIdx, bucket) in partition.buckets.enumerated() {
                let target = partition.targetLogMarginals[bIdx]
                let current = logSumExpIndexed(logQ, indices: bucket)
                let pTarget = target == -.infinity ? 0.0 : exp(target)
                let pCurrent = current == -.infinity ? 0.0 : exp(current)
                maxErr = max(maxErr, abs(pTarget - pCurrent))
            }
        }
        return maxErr
    }

    private static func validateAndCountStates(
        _ request: AdditiveKLDecompositionRequest
    ) throws(BasaltError) -> ([Int], Int) {
        let count = request.variables.count
        guard count >= 1, count <= AdditiveKLLimits.maxExactVariables,
              request.factors.count <= AdditiveKLLimits.maxEnergyFactors,
              request.maxOrder >= 1, request.maxOrder <= AdditiveKLLimits.maxKLOrder,
              request.ipfIterations >= 1, request.ipfIterations <= AdditiveKLLimits.maxIPFIterations,
              request.ipfTolerance.isFinite, request.ipfTolerance > 0,
              request.topCandidateCount >= 1, request.topCandidateCount <= AdditiveKLLimits.maxCandidateModes else {
            throw .invalidRequestStructure(details: "kl_decompose: request parameters exceed allowed limits")
        }
        var seenIDs: Set<String> = []
        var cardinalities: [Int] = []
        var totalStates = 1
        for spec in request.variables {
            guard !spec.id.isEmpty, seenIDs.insert(spec.id).inserted else {
                throw .invalidRequestStructure(details: "kl_decompose: variable IDs must be non-empty and unique")
            }
            guard spec.cardinality >= 1, spec.cardinality <= AdditiveKLLimits.maxExactStates else {
                throw .invalidRequestStructure(details: "kl_decompose: variable '\(spec.id)' cardinality out of range")
            }
            if let labels = spec.labels, labels.count != spec.cardinality {
                throw .invalidRequestStructure(details: "kl_decompose: variable '\(spec.id)' labels count mismatch")
            }
            let (next, overflow) = totalStates.multipliedReportingOverflow(by: spec.cardinality)
            guard !overflow, next <= AdditiveKLLimits.maxExactStates else {
                throw .invalidRequestStructure(details: "kl_decompose: state space exceeds maxExactStates (\(AdditiveKLLimits.maxExactStates))")
            }
            totalStates = next
            cardinalities.append(spec.cardinality)
        }
        return (cardinalities, totalStates)
    }

    private static func buildNormalizedLogDistribution(
        _ request: AdditiveKLDecompositionRequest,
        cardinalities: [Int],
        totalStates: Int
    ) throws(BasaltError) -> ([Double], Double) {
        let modeCount = (!request.factors.isEmpty ? 1 : 0)
            + (request.targetProbabilities != nil ? 1 : 0)
            + (request.targetLogProbabilities != nil ? 1 : 0)
        guard modeCount <= 1 else {
            throw .invalidRequestStructure(details: "kl_decompose: specify at most one of factors, targetProbabilities, or targetLogProbabilities")
        }
        let unnormalized: [Double] = if let probs = request.targetProbabilities {
            try logProbabilities(fromWeights: probs, expectedCount: totalStates)
        } else if let logs = request.targetLogProbabilities {
            try validatedLogProbabilities(logs, expectedCount: totalStates)
        } else {
            try evaluateFactors(request.factors, cardinalities: cardinalities, totalStates: totalStates)
        }
        let logZ = logSumExp(unnormalized)
        guard logZ.isFinite else {
            throw .invalidRequestStructure(details: "kl_decompose: distribution has non-finite partition function")
        }
        return (unnormalized.map { $0 == -.infinity ? -.infinity : ($0 - logZ) }, logZ)
    }
}

extension AdditiveEnergyKLCore {
    private static func logProbabilities(fromWeights weights: [Double], expectedCount: Int) throws(BasaltError) -> [Double] {
        guard weights.count == expectedCount else {
            throw .invalidRequestStructure(details: "kl_decompose: targetProbabilities length \(weights.count) != stateCount \(expectedCount)")
        }
        var out = [Double](repeating: -.infinity, count: expectedCount)
        for i in 0..<expectedCount {
            let w = weights[i]
            guard w.isFinite, w >= 0 else {
                throw .invalidRequestStructure(details: "kl_decompose: targetProbabilities[\(i)] must be finite and >= 0")
            }
            if w > 0 { out[i] = log(w) }
        }
        return out
    }

    private static func validatedLogProbabilities(_ logs: [Double], expectedCount: Int) throws(BasaltError) -> [Double] {
        guard logs.count == expectedCount else {
            throw .invalidRequestStructure(details: "kl_decompose: targetLogProbabilities length \(logs.count) != stateCount \(expectedCount)")
        }
        for (i, lp) in logs.enumerated() {
            guard !lp.isNaN, lp != .infinity else {
                throw .invalidRequestStructure(details: "kl_decompose: targetLogProbabilities[\(i)] must not be NaN or +inf")
            }
        }
        return logs
    }

    private static func evaluateFactors(
        _ factors: [AdditiveEnergyFactor],
        cardinalities: [Int],
        totalStates: Int
    ) throws(BasaltError) -> [Double] {
        var unnormalized = [Double](repeating: 0.0, count: totalStates)
        let fullStrides = computeStrides(cardinalities)
        for (fIdx, factor) in factors.enumerated() {
            let scopeCards = try validateFactorScope(factor, factorIndex: fIdx, cardinalities: cardinalities)
            let scopeStrides = computeStrides(scopeCards)
            for state in 0..<totalStates {
                var localIdx = 0
                for (pos, varIdx) in factor.scope.enumerated() {
                    let digit = (state / fullStrides[varIdx]) % cardinalities[varIdx]
                    localIdx += digit * scopeStrides[pos]
                }
                let energy = factor.energies[localIdx]
                if energy == .infinity {
                    unnormalized[state] = -.infinity
                } else if unnormalized[state] != -.infinity {
                    unnormalized[state] -= energy
                }
            }
        }
        return unnormalized
    }

    private static func validateFactorScope(
        _ factor: AdditiveEnergyFactor,
        factorIndex: Int,
        cardinalities: [Int]
    ) throws(BasaltError) -> [Int] {
        guard !factor.scope.isEmpty else {
            throw .invalidRequestStructure(details: "kl_decompose: factor[\(factorIndex)] scope must not be empty")
        }
        var seen: Set<Int> = []
        var scopeCards: [Int] = []
        var expected = 1
        for varIdx in factor.scope {
            guard varIdx >= 0, varIdx < cardinalities.count, seen.insert(varIdx).inserted else {
                throw .invalidRequestStructure(details: "kl_decompose: factor[\(factorIndex)] invalid or duplicate variable index \(varIdx)")
            }
            let (next, overflow) = expected.multipliedReportingOverflow(by: cardinalities[varIdx])
            guard !overflow, next <= AdditiveKLLimits.maxExactStates else {
                throw .invalidRequestStructure(details: "kl_decompose: factor[\(factorIndex)] table size overflows state limit")
            }
            expected = next
            scopeCards.append(cardinalities[varIdx])
        }
        guard factor.energies.count == expected else {
            throw .invalidRequestStructure(details: "kl_decompose: factor[\(factorIndex)] energies count \(factor.energies.count) != expected \(expected)")
        }
        for (eIdx, e) in factor.energies.enumerated() {
            guard !e.isNaN, e != -.infinity else {
                throw .invalidRequestStructure(details: "kl_decompose: factor[\(factorIndex)].energies[\(eIdx)] must not be NaN or -inf")
            }
        }
        return scopeCards
    }

    private static func buildPartition(logP: [Double], cardinalities: [Int], scope: [Int]) -> ScopePartition {
        let fullStrides = computeStrides(cardinalities)
        let scopeCards = scope.map { cardinalities[$0] }
        let scopeStrides = computeStrides(scopeCards)
        var buckets = [[Int]](repeating: [], count: scopeCards.reduce(1, *))
        for state in 0..<logP.count {
            var localIdx = 0
            for (pos, varIdx) in scope.enumerated() {
                let digit = (state / fullStrides[varIdx]) % cardinalities[varIdx]
                localIdx += digit * scopeStrides[pos]
            }
            buckets[localIdx].append(state)
        }
        return ScopePartition(scope: scope, buckets: buckets, targetLogMarginals: buckets.map { logSumExpIndexed(logP, indices: $0) })
    }

    private static func logSumExpIndexed(_ values: [Double], indices: [Int]) -> Double {
        guard !indices.isEmpty else { return -.infinity }
        var maxVal = -Double.infinity
        for idx in indices {
            let v = values[idx]
            if v.isNaN { return .nan }
            if v > maxVal { maxVal = v }
        }
        if maxVal == .infinity { return .infinity }
        if maxVal == -.infinity { return -.infinity }
        var sum = 0.0
        for idx in indices { sum += exp(values[idx] - maxVal) }
        return maxVal + log(sum)
    }

    private static func normalizeInPlace(_ logQ: inout [Double]) {
        let z = logSumExp(logQ)
        guard z.isFinite else { return }
        for i in logQ.indices where logQ[i] != -.infinity { logQ[i] -= z }
    }

    private static func computeStrides(_ cardinalities: [Int]) -> [Int] {
        var strides = [Int](repeating: 1, count: cardinalities.count)
        var running = 1
        for i in stride(from: cardinalities.count - 1, through: 0, by: -1) {
            strides[i] = running
            running *= cardinalities[i]
        }
        return strides
    }

    static func subsets(of n: Int, size k: Int) -> [[Int]] {
        guard k >= 0, k <= n else { return [] }
        if k == 0 { return [[]] }
        var result: [[Int]] = []
        var combo = Array(0..<k)
        while true {
            result.append(combo)
            var idx = k - 1
            while idx >= 0 && combo[idx] == n - k + idx { idx -= 1 }
            if idx < 0 { break }
            combo[idx] += 1
            for j in (idx + 1)..<k { combo[j] = combo[j - 1] + 1 }
        }
        return result
    }

    private static func clampNearZero(_ value: Double) -> Double {
        (value < 0.0 && value > -1e-13) ? 0.0 : value
    }
}
