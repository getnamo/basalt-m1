import Foundation

public struct AmortizedTrainingConfig: Sendable, Equatable, Codable {
    public var budget: Int
    public var epochs: Int
    public var learningRate: Double
    public var l2Decay: Double
    public var gamR2Threshold: Double
    public var seed: UInt64

    public init(
        budget: Int = 128,
        epochs: Int = 160,
        learningRate: Double = 0.05,
        l2Decay: Double = 1e-4,
        gamR2Threshold: Double = 0.90,
        seed: UInt64 = 42
    ) {
        self.budget = budget
        self.epochs = epochs
        self.learningRate = learningRate
        self.l2Decay = l2Decay
        self.gamR2Threshold = gamR2Threshold
        self.seed = seed
    }

    public func validate(featureCount: Int) throws(BasaltError) {
        guard (1 ... ExplainabilityLimits.maxFeatures).contains(featureCount) else {
            throw .invalidRequestStructure(details: "featureCount must be in 1...\(ExplainabilityLimits.maxFeatures)")
        }
        guard (ExplainabilityLimits.minBudget ... ExplainabilityLimits.maxBudget).contains(budget) else {
            throw .invalidRequestStructure(details: "budget must be in \(ExplainabilityLimits.minBudget)...\(ExplainabilityLimits.maxBudget)")
        }
        guard (1 ... 5_000).contains(epochs) else {
            throw .invalidRequestStructure(details: "epochs must be in 1...5000")
        }
        guard learningRate.isFinite, learningRate > 0.0, learningRate <= 10.0 else {
            throw .invalidRequestStructure(details: "learningRate must be finite and in (0, 10]")
        }
        guard l2Decay.isFinite, l2Decay >= 0.0 else {
            throw .invalidRequestStructure(details: "l2Decay must be finite and non-negative")
        }
        guard gamR2Threshold.isFinite, gamR2Threshold >= 0.0, gamR2Threshold <= 1.0 else {
            throw .invalidRequestStructure(details: "gamR2Threshold must be finite and in [0, 1]")
        }
    }
}

public struct FastSHAP1197Result: Sendable, Equatable {
    public var explanation: InteractionExplanation
    public var lossHistory: [Double]

    public init(explanation: InteractionExplanation, lossHistory: [Double]) {
        self.explanation = explanation
        self.lossHistory = lossHistory
    }
}

public struct InstaSHAP1197Result: Sendable, Equatable {
    public var explanation: InteractionExplanation
    public var gamDiagnostic: GAMFidelityDiagnostic
    public var intercept: Double
    public var lossHistory: [Double]

    public init(
        explanation: InteractionExplanation,
        gamDiagnostic: GAMFidelityDiagnostic,
        intercept: Double,
        lossHistory: [Double]
    ) {
        self.explanation = explanation
        self.gamDiagnostic = gamDiagnostic
        self.intercept = intercept
        self.lossHistory = lossHistory
    }
}

public enum GAMFidelityCheck1197: Sendable {
    public static func evaluate(
        predictions: [Double],
        targets: [Double],
        weights: [Double],
        threshold: Double = 0.90
    ) -> GAMFidelityDiagnostic {
        guard !targets.isEmpty, predictions.count == targets.count, weights.count == targets.count else {
            return GAMFidelityDiagnostic(
                r2: 0.0, shapleyWeightedR2: 0.0, rmse: 0.0, normalizedResidual: 0.0,
                threshold: threshold, recommendedEscalation: nil
            )
        }
        let n = Double(targets.count)
        let meanY = targets.reduce(0.0, +) / n
        var rss = 0.0
        var tss = 0.0
        for (pred, y) in zip(predictions, targets) {
            let err = y - pred
            rss += err * err
            let dev = y - meanY
            tss += dev * dev
        }
        let r2 = computeR2(rss: rss, tss: tss)
        let weightedR2 = computeWeightedR2(predictions: predictions, targets: targets, weights: weights, fallback: r2)
        let rmse = Foundation.sqrt(rss / n)
        let stdY = Foundation.sqrt(tss / n)
        let normalizedResidual = stdY > 1e-12 ? (rmse / stdY) : (rmse > 1e-12 ? 1.0 : 0.0)
        let leakage = r2 < threshold
        return GAMFidelityDiagnostic(
            r2: r2,
            shapleyWeightedR2: weightedR2,
            rmse: rmse,
            normalizedResidual: normalizedResidual,
            threshold: threshold,
            recommendedEscalation: leakage ? AmortizedSHAPMethod.kernelSHAPIQ.rawValue : nil
        )
    }

    private static func computeR2(rss: Double, tss: Double) -> Double {
        if tss <= 1e-12 {
            return rss <= 1e-12 ? 1.0 : 0.0
        }
        return 1.0 - (rss / tss)
    }

    private static func computeWeightedR2(
        predictions: [Double],
        targets: [Double],
        weights: [Double],
        fallback: Double
    ) -> Double {
        let totalW = weights.reduce(0.0, +)
        guard totalW > 1e-12 else { return fallback }
        let meanW = zip(weights, targets).reduce(0.0) { $0 + $1.0 * $1.1 } / totalW
        var rssW = 0.0
        var tssW = 0.0
        for i in targets.indices {
            let w = weights[i]
            guard w > 0.0 else { continue }
            let err = targets[i] - predictions[i]
            let dev = targets[i] - meanW
            rssW += w * err * err
            tssW += w * dev * dev
        }
        return computeR2(rss: rssW, tss: tssW)
    }
}

public enum FastSHAP1197Solver: Sendable {
    public static func explain(
        game: some SyncCoalitionGame,
        config: AmortizedTrainingConfig = AmortizedTrainingConfig()
    ) throws(BasaltError) -> FastSHAP1197Result {
        try config.validate(featureCount: game.featureCount)
        let plan = try CoalitionSampler.sample(
            featureCount: game.featureCount,
            budget: config.budget,
            kernel: .shapley,
            paired: true,
            seed: config.seed
        )
        let values = try game.evaluate(plan.coalitions)
        let observations = zip(plan.coalitions, zip(values, plan.weights)).map { mask, pair in
            CoalitionObservation(mask: mask, value: pair.0, weight: pair.1)
        }
        return try solve(featureCount: game.featureCount, observations: observations, config: config, isExact: plan.isExact)
    }

    public static func solve(
        featureCount d: Int,
        observations: [CoalitionObservation],
        config: AmortizedTrainingConfig = AmortizedTrainingConfig(),
        isExact: Bool = false
    ) throws(BasaltError) -> FastSHAP1197Result {
        try config.validate(featureCount: d)
        let (baseline, grand) = try extractShapleyBoundaries(observations, featureCount: d)
        let totalDelta = grand - baseline
        if d == 1 {
            let entries = [InteractionEntry(subset: InteractionSubset(validatedSortedUnique: [0]), value: totalDelta)]
            let exp = InteractionExplanation(
                featureCount: 1, baselineValue: baseline, grandCoalitionValue: grand,
                index: .shapley, maxOrder: 1, entries: entries
            ).withDiagnostics(efficiencyError: 0.0, evaluationsUsed: observations.count, isExact: true)
            return FastSHAP1197Result(explanation: exp, lossHistory: [0.0])
        }
        let rows = prepareShapleyRows(observations, featureCount: d, baseline: baseline)
        let (phi, losses) = optimizeProjectedShapley(featureCount: d, rows: rows, totalDelta: totalDelta, config: config)
        let entries = (0 ..< d).map { InteractionEntry(subset: InteractionSubset(validatedSortedUnique: [$0]), value: phi[$0]) }
        let effErr = abs(phi.reduce(0.0, +) - totalDelta)
        let explanation = InteractionExplanation(
            featureCount: d, baselineValue: baseline, grandCoalitionValue: grand,
            index: .shapley, maxOrder: 1, entries: entries
        ).withDiagnostics(efficiencyError: effErr, evaluationsUsed: observations.count, isExact: isExact)
        return FastSHAP1197Result(explanation: explanation, lossHistory: losses)
    }

    static func extractShapleyBoundaries(
        _ observations: [CoalitionObservation],
        featureCount d: Int
    ) throws(BasaltError) -> (baseline: Double, grand: Double) {
        guard !observations.isEmpty, observations.count <= ExplainabilityLimits.maxObservations else {
            throw .invalidRequestStructure(details: "observations count must be in 1...\(ExplainabilityLimits.maxObservations)")
        }
        let empty = CoalitionMask.empty(featureCount: d)
        let full = CoalitionMask.full(featureCount: d)
        var baseVal: Double?
        var grandVal: Double?
        for obs in observations {
            guard obs.mask.featureCount == d, obs.value.isFinite, obs.weight.isFinite, obs.weight >= 0.0 else {
                throw .invalidRequestStructure(details: "invalid observation in FastSHAP/InstaSHAP")
            }
            if obs.mask == empty { baseVal = obs.value }
            if obs.mask == full { grandVal = obs.value }
        }
        guard let baseline = baseVal, let grand = grandVal else {
            throw .invalidRequestStructure(details: "FastSHAP/InstaSHAP requires both empty and grand coalition observations")
        }
        return (baseline, grand)
    }
}

extension FastSHAP1197Solver {
    struct WeightedCoalitionRow {
        let active: [Int]
        let target: Double
        let weight: Double
    }

    private static func prepareShapleyRows(
        _ observations: [CoalitionObservation],
        featureCount d: Int,
        baseline: Double
    ) -> [WeightedCoalitionRow] {
        var rows: [WeightedCoalitionRow] = []
        rows.reserveCapacity(observations.count)
        var totalWeight = 0.0
        for obs in observations where !obs.mask.isEmpty && !obs.mask.isFull {
            let w = obs.weight > 0.0
                ? obs.weight
                : LogCombinatorics.shapleyKernelWeight(featureCount: d, size: obs.mask.count)
            guard w > 0.0 else { continue }
            rows.append(WeightedCoalitionRow(active: obs.mask.activeIndices, target: obs.value - baseline, weight: w))
            totalWeight += w
        }
        guard totalWeight > 0.0 else { return rows }
        return rows.map { WeightedCoalitionRow(active: $0.active, target: $0.target, weight: $0.weight / totalWeight) }
    }

    private static func optimizeProjectedShapley(
        featureCount d: Int,
        rows: [WeightedCoalitionRow],
        totalDelta: Double,
        config: AmortizedTrainingConfig
    ) -> (phi: [Double], losses: [Double]) {
        var theta = Array(repeating: totalDelta / Double(d), count: d)
        guard !rows.isEmpty else { return (theta, [0.0]) }
        let maxTarget = rows.reduce(1.0) { max($0, abs($1.target)) }
        let stepLR = config.learningRate * max(1.0, maxTarget)
        var m = Array(repeating: 0.0, count: d)
        var v = Array(repeating: 0.0, count: d)
        var losses: [Double] = []
        losses.reserveCapacity(config.epochs)
        for epoch in 1 ... config.epochs {
            let progress = Double(epoch - 1) / Double(max(1, config.epochs))
            let decay = 0.01 + 0.99 * 0.5 * (1.0 + Foundation.cos(Double.pi * progress))
            let projected = projectToEfficiency(theta, totalDelta: totalDelta)
            let (loss, grad) = computeLossAndGradient(projected: projected, rows: rows, l2Decay: config.l2Decay)
            losses.append(loss)
            applyAdamStep(
                theta: &theta, grad: grad, m: &m, v: &v, step: epoch, learningRate: stepLR * decay
            )
        }
        return (projectToEfficiency(theta, totalDelta: totalDelta), losses)
    }

    private static func projectToEfficiency(_ raw: [Double], totalDelta: Double) -> [Double] {
        let shift = (totalDelta - raw.reduce(0.0, +)) / Double(raw.count)
        return raw.map { $0 + shift }
    }

    private static func computeLossAndGradient(
        projected: [Double],
        rows: [WeightedCoalitionRow],
        l2Decay: Double
    ) -> (loss: Double, grad: [Double]) {
        let d = projected.count
        var loss = 0.0
        var grad = Array(repeating: 0.0, count: d)
        for row in rows {
            var pred = 0.0
            for idx in row.active { pred += projected[idx] }
            let diff = pred - row.target
            loss += row.weight * diff * diff
            let twoW = 2.0 * row.weight * diff
            for idx in row.active { grad[idx] += twoW }
        }
        if l2Decay > 0.0 {
            for i in 0 ..< d {
                loss += l2Decay * projected[i] * projected[i]
                grad[i] += 2.0 * l2Decay * projected[i]
            }
        }
        let meanGrad = grad.reduce(0.0, +) / Double(d)
        for i in 0 ..< d { grad[i] -= meanGrad }
        return (loss, grad)
    }

    private static func applyAdamStep(
        theta: inout [Double],
        grad: [Double],
        m: inout [Double],
        v: inout [Double],
        step: Int,
        learningRate: Double
    ) {
        let b1 = 0.9
        let b2 = 0.999
        let eps = 1e-8
        let corr1 = 1.0 - Foundation.pow(b1, Double(step))
        let corr2 = 1.0 - Foundation.pow(b2, Double(step))
        for i in theta.indices {
            m[i] = b1 * m[i] + (1.0 - b1) * grad[i]
            v[i] = b2 * v[i] + (1.0 - b2) * grad[i] * grad[i]
            let mHat = m[i] / corr1
            let vHat = v[i] / corr2
            theta[i] -= learningRate * mHat / (Foundation.sqrt(vHat) + eps)
        }
    }
}

public enum InstaSHAP1197Solver: Sendable {
    public static func explain(
        game: some SyncCoalitionGame,
        config: AmortizedTrainingConfig = AmortizedTrainingConfig()
    ) throws(BasaltError) -> InstaSHAP1197Result {
        try config.validate(featureCount: game.featureCount)
        let plan = try CoalitionSampler.sample(
            featureCount: game.featureCount,
            budget: config.budget,
            kernel: .shapley,
            paired: true,
            seed: config.seed
        )
        let values = try game.evaluate(plan.coalitions)
        let observations = zip(plan.coalitions, zip(values, plan.weights)).map { mask, pair in
            CoalitionObservation(mask: mask, value: pair.0, weight: pair.1)
        }
        return try solve(featureCount: game.featureCount, observations: observations, config: config, isExact: plan.isExact)
    }

    public static func solve(
        featureCount d: Int,
        observations: [CoalitionObservation],
        config: AmortizedTrainingConfig = AmortizedTrainingConfig(),
        isExact: Bool = false
    ) throws(BasaltError) -> InstaSHAP1197Result {
        let fastResult = try FastSHAP1197Solver.solve(
            featureCount: d, observations: observations, config: config, isExact: isExact
        )
        let (gamCoeffs, intercept) = try fitUnconstrainedGAM(featureCount: d, observations: observations)
        var predictions: [Double] = []
        var targets: [Double] = []
        var weights: [Double] = []
        predictions.reserveCapacity(observations.count)
        targets.reserveCapacity(observations.count)
        weights.reserveCapacity(observations.count)
        for obs in observations {
            var pred = intercept
            for idx in obs.mask.activeIndices { pred += gamCoeffs[idx] }
            predictions.append(pred)
            targets.append(obs.value)
            let w = obs.weight > 0.0
                ? obs.weight
                : ((obs.mask.isEmpty || obs.mask.isFull) ? 0.0 : LogCombinatorics.shapleyKernelWeight(featureCount: d, size: obs.mask.count))
            weights.append(w)
        }
        let diagnostic = GAMFidelityCheck1197.evaluate(
            predictions: predictions, targets: targets, weights: weights, threshold: config.gamR2Threshold
        )
        return InstaSHAP1197Result(
            explanation: fastResult.explanation,
            gamDiagnostic: diagnostic,
            intercept: intercept,
            lossHistory: fastResult.lossHistory
        )
    }

    private static func fitUnconstrainedGAM(
        featureCount d: Int,
        observations: [CoalitionObservation]
    ) throws(BasaltError) -> (weights: [Double], intercept: Double) {
        var design: [[Double]] = []
        var targets: [Double] = []
        var ones: [Double] = []
        design.reserveCapacity(observations.count)
        targets.reserveCapacity(observations.count)
        ones.reserveCapacity(observations.count)
        for obs in observations {
            var row = Array(repeating: 0.0, count: d + 1)
            row[0] = 1.0
            for idx in obs.mask.activeIndices { row[idx + 1] = 1.0 }
            design.append(row)
            targets.append(obs.value)
            ones.append(1.0)
        }
        let sol = try ConstrainedWLSSolver.solve(design: design, targets: targets, weights: ones, constraint: nil)
        return (Array(sol.coefficients.dropFirst()), sol.coefficients[0])
    }
}
