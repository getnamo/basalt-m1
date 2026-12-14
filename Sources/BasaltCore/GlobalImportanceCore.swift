import Foundation

public enum GlobalImportanceMethod: String, Sendable, Codable, Equatable, CaseIterable {
    case loco
    case sage
    case spvim
}

public protocol SampleLevelCoalitionGame: Sendable {
    var featureCount: Int { get }
    var sampleCount: Int { get }
    func evaluatePerSample(_ coalitions: [CoalitionMask]) throws(BasaltError) -> [[Double]]
}

public struct GlobalImportanceConfig: Sendable, Codable, Equatable {
    public var method: GlobalImportanceMethod = .spvim
    public var budget: Int = 128
    public var paired: Bool = true
    public var seed: UInt64 = 42
    public var confidenceLevel: Double = 0.95
    public var topK: Int?

    public init(
        method: GlobalImportanceMethod = .spvim,
        budget: Int = 128,
        paired: Bool = true,
        seed: UInt64 = 42,
        confidenceLevel: Double = 0.95,
        topK: Int? = nil
    ) {
        self.method = method
        self.budget = budget
        self.paired = paired
        self.seed = seed
        self.confidenceLevel = confidenceLevel
        self.topK = topK
    }

    public func validate(featureCount: Int) throws(BasaltError) {
        guard (1 ... ExplainabilityLimits.maxFeatures).contains(featureCount) else {
            throw .invalidRequestStructure(details: "global_importance: featureCount must be in 1...\(ExplainabilityLimits.maxFeatures)")
        }
        guard (ExplainabilityLimits.minBudget ... ExplainabilityLimits.maxBudget).contains(budget) else {
            throw .invalidRequestStructure(details: "global_importance: budget must be in \(ExplainabilityLimits.minBudget)...\(ExplainabilityLimits.maxBudget)")
        }
        guard confidenceLevel.isFinite, confidenceLevel > 0.0, confidenceLevel < 1.0 else {
            throw .invalidRequestStructure(details: "global_importance: confidenceLevel must be finite and in (0, 1)")
        }
        if let topK, !(1 ... ExplainabilityLimits.maxFeatures).contains(topK) {
            throw .invalidRequestStructure(details: "global_importance: topK must be in 1...\(ExplainabilityLimits.maxFeatures)")
        }
    }
}

public struct GlobalFeatureImportanceEntry: Sendable, Codable, Equatable {
    public var index: Int
    public var importance: Double
    public var stdError: Double
    public var confidenceLower: Double
    public var confidenceUpper: Double
    public var label: String?

    public init(
        index: Int, importance: Double, stdError: Double = 0.0,
        confidenceLower: Double? = nil, confidenceUpper: Double? = nil, label: String? = nil
    ) {
        self.index = index
        self.importance = importance
        self.stdError = stdError
        self.confidenceLower = confidenceLower ?? importance
        self.confidenceUpper = confidenceUpper ?? importance
        self.label = label
    }
}

public struct GlobalImportanceReport: Sendable, Codable, Equatable {
    public var method: GlobalImportanceMethod
    public var featureCount: Int
    public var baselineValue: Double
    public var fullValue: Double
    public var evaluationsUsed: Int
    public var isExact: Bool
    public var confidenceLevel: Double
    public var conditionNumberEstimate: Double?
    public var ridgeApplied: Double
    public var entries: [GlobalFeatureImportanceEntry]

    public init(
        method: GlobalImportanceMethod,
        featureCount: Int,
        baselineValue: Double,
        fullValue: Double,
        entries: [GlobalFeatureImportanceEntry]
    ) {
        self.method = method
        self.featureCount = featureCount
        self.baselineValue = baselineValue
        self.fullValue = fullValue
        self.evaluationsUsed = 0
        self.isExact = false
        self.confidenceLevel = 0.95
        self.conditionNumberEstimate = nil
        self.ridgeApplied = 0.0
        self.entries = entries
    }

    public func withDiagnostics(
        evaluationsUsed: Int,
        isExact: Bool,
        confidenceLevel: Double,
        conditionNumberEstimate: Double? = nil,
        ridgeApplied: Double = 0.0
    ) -> GlobalImportanceReport {
        var copy = self
        copy.evaluationsUsed = evaluationsUsed
        copy.isExact = isExact
        copy.confidenceLevel = confidenceLevel
        copy.conditionNumberEstimate = conditionNumberEstimate
        copy.ridgeApplied = ridgeApplied
        return copy
    }

    public func importance(for index: Int) -> Double? {
        entries.first { $0.index == index }?.importance
    }
}

public enum GlobalImportanceCore: Sendable {
    public static func evaluate(
        game: some SyncCoalitionGame,
        config: GlobalImportanceConfig,
        labels: [String]? = nil
    ) throws(BasaltError) -> GlobalImportanceReport {
        try config.validate(featureCount: game.featureCount)
        try validateLabels(labels, featureCount: game.featureCount)
        if config.method == .loco {
            return try evaluateLOCO(featureCount: game.featureCount, config: config, labels: labels) { masks throws(BasaltError) in
                try game.evaluate(masks)
            }
        }
        let plan = try CoalitionSampler.sample(
            featureCount: game.featureCount,
            budget: config.budget,
            kernel: .shapley,
            paired: config.paired,
            seed: config.seed
        )
        let values = try game.evaluate(plan.coalitions)
        return try solveCoalitionImportance(
            plan: plan,
            values: values,
            perSampleValues: nil,
            config: config,
            labels: labels
        )
    }

    public static func evaluate(
        game: some CoalitionGame,
        config: GlobalImportanceConfig,
        labels: [String]? = nil
    ) async throws(BasaltError) -> GlobalImportanceReport {
        try config.validate(featureCount: game.featureCount)
        try validateLabels(labels, featureCount: game.featureCount)
        if config.method == .loco {
            let masks = locoMasks(featureCount: game.featureCount)
            let values = try await game.evaluate(masks)
            return try buildLOCOReport(
                featureCount: game.featureCount,
                values: values,
                perSampleValues: nil,
                config: config,
                labels: labels
            )
        }
        let plan = try CoalitionSampler.sample(
            featureCount: game.featureCount,
            budget: config.budget,
            kernel: .shapley,
            paired: config.paired,
            seed: config.seed
        )
        let values = try await game.evaluate(plan.coalitions)
        return try solveCoalitionImportance(
            plan: plan,
            values: values,
            perSampleValues: nil,
            config: config,
            labels: labels
        )
    }

    public static func evaluate(
        sampleGame: some SampleLevelCoalitionGame,
        config: GlobalImportanceConfig,
        labels: [String]? = nil
    ) throws(BasaltError) -> GlobalImportanceReport {
        try config.validate(featureCount: sampleGame.featureCount)
        try validateLabels(labels, featureCount: sampleGame.featureCount)
        guard sampleGame.sampleCount >= 2 else {
            throw .invalidRequestStructure(details: "global_importance: sampleGame requires sampleCount >= 2")
        }
        if config.method == .loco {
            let masks = locoMasks(featureCount: sampleGame.featureCount)
            let matrix = try sampleGame.evaluatePerSample(masks)
            let means = try meanAcrossSamples(matrix, expectedCols: masks.count, expectedRows: sampleGame.sampleCount)
            return try buildLOCOReport(
                featureCount: sampleGame.featureCount,
                values: means,
                perSampleValues: matrix,
                config: config,
                labels: labels
            )
        }
        let plan = try CoalitionSampler.sample(
            featureCount: sampleGame.featureCount,
            budget: config.budget,
            kernel: .shapley,
            paired: config.paired,
            seed: config.seed
        )
        let matrix = try sampleGame.evaluatePerSample(plan.coalitions)
        let means = try meanAcrossSamples(matrix, expectedCols: plan.coalitions.count, expectedRows: sampleGame.sampleCount)
        return try solveCoalitionImportance(
            plan: plan,
            values: means,
            perSampleValues: matrix,
            config: config,
            labels: labels
        )
    }

    public static func evaluateInlineGame(
        _ spec: InlineCoalitionGameSpec,
        config: GlobalImportanceConfig
    ) throws(BasaltError) -> GlobalImportanceReport {
        try spec.validate()
        let game = try TabularCoalitionGame(featureCount: spec.featureCount, observations: spec.observations)
        return try evaluate(game: game, config: config, labels: spec.featureLabels)
    }

    public static func rankEntries(
        _ entries: [GlobalFeatureImportanceEntry]
    ) throws(BasaltError) -> [GlobalFeatureImportanceEntry] {
        for entry in entries {
            guard entry.importance.isFinite, entry.stdError.isFinite else {
                throw .inferenceError("global_importance: non-finite importance or stdError at feature \(entry.index)")
            }
        }
        return entries.sorted { lhs, rhs in
            if lhs.importance != rhs.importance { return lhs.importance > rhs.importance }
            return lhs.index < rhs.index
        }
    }
}

extension GlobalImportanceCore {
    private static func validateLabels(_ labels: [String]?, featureCount: Int) throws(BasaltError) {
        if let labels, labels.count != featureCount {
            throw .invalidRequestStructure(details: "global_importance: labels count \(labels.count) must match featureCount \(featureCount)")
        }
    }

    private static func locoMasks(featureCount d: Int) -> [CoalitionMask] {
        let full = CoalitionMask.full(featureCount: d)
        var masks = [full]
        masks.reserveCapacity(d + 1)
        for j in 0 ..< d {
            var minusJ = full
            minusJ.remove(j)
            masks.append(minusJ)
        }
        return masks
    }

    private static func evaluateLOCO(
        featureCount d: Int,
        config: GlobalImportanceConfig,
        labels: [String]?,
        evaluator: ([CoalitionMask]) throws(BasaltError) -> [Double]
    ) throws(BasaltError) -> GlobalImportanceReport {
        let masks = locoMasks(featureCount: d)
        let values = try evaluator(masks)
        return try buildLOCOReport(
            featureCount: d,
            values: values,
            perSampleValues: nil,
            config: config,
            labels: labels
        )
    }

    private static func buildLOCOReport(
        featureCount d: Int,
        values: [Double],
        perSampleValues: [[Double]]?,
        config: GlobalImportanceConfig,
        labels: [String]?
    ) throws(BasaltError) -> GlobalImportanceReport {
        guard values.count == d + 1, values.allSatisfy(\.isFinite) else {
            throw .inferenceError("global_importance: LOCO expected \(d + 1) finite values")
        }
        let fullVal = values[0]
        let z = normalQuantile(0.5 + 0.5 * config.confidenceLevel)
        var entries: [GlobalFeatureImportanceEntry] = []
        entries.reserveCapacity(d)
        for j in 0 ..< d {
            let imp = fullVal - values[j + 1]
            let se = perSampleValues.map { sampleLOCOStdError(matrix: $0, col: j + 1) } ?? 0.0
            entries.append(GlobalFeatureImportanceEntry(
                index: j,
                importance: imp,
                stdError: se,
                confidenceLower: imp - z * se,
                confidenceUpper: imp + z * se,
                label: labels?[j]
            ))
        }
        let ranked = try rankEntries(entries)
        let reported = config.topK.map { Array(ranked.prefix($0)) } ?? ranked
        return GlobalImportanceReport(
            method: .loco,
            featureCount: d,
            baselineValue: fullVal,
            fullValue: fullVal,
            entries: reported
        ).withDiagnostics(
            evaluationsUsed: d + 1,
            isExact: true,
            confidenceLevel: config.confidenceLevel
        )
    }

    private static func sampleLOCOStdError(matrix: [[Double]], col: Int) -> Double {
        let n = matrix.count
        guard n >= 2 else { return 0.0 }
        let diffs = matrix.map { $0[0] - $0[col] }
        let mean = diffs.reduce(0.0, +) / Double(n)
        let varSum = diffs.reduce(0.0) { acc, v in
            let d = v - mean
            return acc + d * d
        }
        return Foundation.sqrt(max(0.0, varSum / Double(n * (n - 1))))
    }

    private static func meanAcrossSamples(
        _ matrix: [[Double]],
        expectedCols: Int,
        expectedRows: Int
    ) throws(BasaltError) -> [Double] {
        guard matrix.count == expectedRows, expectedRows >= 2 else {
            throw .invalidRequestStructure(details: "global_importance: sample matrix row count mismatch")
        }
        var means = Array(repeating: 0.0, count: expectedCols)
        for (r, row) in matrix.enumerated() {
            guard row.count == expectedCols, row.allSatisfy(\.isFinite) else {
                throw .invalidRequestStructure(details: "global_importance: sample row \(r) is invalid or non-finite")
            }
            for c in 0 ..< expectedCols {
                means[c] += row[c]
            }
        }
        let inv = 1.0 / Double(expectedRows)
        for c in 0 ..< expectedCols {
            means[c] *= inv
        }
        return means
    }
}

extension GlobalImportanceCore {
    private static func solveCoalitionImportance(
        plan: CoalitionSamplingPlan,
        values: [Double],
        perSampleValues: [[Double]]?,
        config: GlobalImportanceConfig,
        labels: [String]?
    ) throws(BasaltError) -> GlobalImportanceReport {
        let d = plan.featureCount
        let boundary = try extractBoundaries(plan: plan, values: values)
        if d == 1 {
            return buildSingleFeatureReport(
                boundary: boundary,
                perSampleValues: perSampleValues,
                plan: plan,
                config: config,
                label: labels?.first
            )
        }
        let wlsInput = buildWLSInput(plan: plan, values: values, vEmpty: boundary.vEmpty)
        let constraint = ConstrainedWLSSolver.EqualityConstraint(
            vector: Array(repeating: 1.0, count: d),
            rhs: boundary.vFull - boundary.vEmpty
        )
        let solution = try ConstrainedWLSSolver.solve(
            design: wlsInput.design,
            targets: wlsInput.targets,
            weights: wlsInput.weights,
            constraint: constraint
        )
        let context = OrthogonalSPVIMContext(
            featureCount: d,
            plan: plan,
            wlsInput: wlsInput,
            phi: solution.coefficients,
            ridge: solution.ridgeApplied,
            boundaryIndices: (empty: boundary.emptyIdx, full: boundary.fullIdx),
            boundaryDiff: boundary.vFull - boundary.vEmpty
        )
        let stdErrors = try OrthogonalSPVIMVariance.compute(context: context, perSampleValues: perSampleValues)
        let entries = buildImportanceEntries(
            phi: solution.coefficients, stdErrors: stdErrors, confidenceLevel: config.confidenceLevel, labels: labels
        )
        let ranked = try rankEntries(entries)
        let reported = config.topK.map { Array(ranked.prefix($0)) } ?? ranked
        return GlobalImportanceReport(
            method: config.method,
            featureCount: d,
            baselineValue: boundary.vEmpty,
            fullValue: boundary.vFull,
            entries: reported
        ).withDiagnostics(
            evaluationsUsed: plan.coalitions.count,
            isExact: plan.isExact,
            confidenceLevel: config.confidenceLevel,
            conditionNumberEstimate: solution.conditionNumberEstimate,
            ridgeApplied: solution.ridgeApplied
        )
    }

    private struct SPVIMBoundary {
        let emptyIdx: Int
        let fullIdx: Int
        let vEmpty: Double
        let vFull: Double
    }

    private static func extractBoundaries(
        plan: CoalitionSamplingPlan,
        values: [Double]
    ) throws(BasaltError) -> SPVIMBoundary {
        let d = plan.featureCount
        guard values.count == plan.coalitions.count, values.allSatisfy(\.isFinite) else {
            throw .inferenceError("global_importance: coalition evaluation returned invalid or non-finite values")
        }
        guard let emptyIdx = plan.coalitions.firstIndex(of: .empty(featureCount: d)),
              let fullIdx = plan.coalitions.firstIndex(of: .full(featureCount: d)) else {
            throw .inferenceError("global_importance: sampling plan is missing boundary coalitions")
        }
        return SPVIMBoundary(emptyIdx: emptyIdx, fullIdx: fullIdx, vEmpty: values[emptyIdx], vFull: values[fullIdx])
    }

    private static func buildImportanceEntries(
        phi: [Double],
        stdErrors: [Double],
        confidenceLevel: Double,
        labels: [String]?
    ) -> [GlobalFeatureImportanceEntry] {
        let z = normalQuantile(0.5 + 0.5 * confidenceLevel)
        return (0 ..< phi.count).map { j in
            let imp = phi[j]
            let se = stdErrors[j]
            return GlobalFeatureImportanceEntry(
                index: j,
                importance: imp,
                stdError: se,
                confidenceLower: imp - z * se,
                confidenceUpper: imp + z * se,
                label: labels?[j]
            )
        }
    }

    private static func buildSingleFeatureReport(
        boundary: SPVIMBoundary,
        perSampleValues: [[Double]]?,
        plan: CoalitionSamplingPlan,
        config: GlobalImportanceConfig,
        label: String?
    ) -> GlobalImportanceReport {
        let imp = boundary.vFull - boundary.vEmpty
        let se: Double
        if let perSampleValues, perSampleValues.count >= 2 {
            let n = perSampleValues.count
            let diffs = perSampleValues.map { $0[boundary.fullIdx] - $0[boundary.emptyIdx] }
            let mean = diffs.reduce(0.0, +) / Double(n)
            let varSum = diffs.reduce(0.0) { acc, v in let d = v - mean; return acc + d * d }
            se = Foundation.sqrt(max(0.0, varSum / Double(n * (n - 1))))
        } else {
            se = 0.0
        }
        let z = normalQuantile(0.5 + 0.5 * config.confidenceLevel)
        let entry = GlobalFeatureImportanceEntry(
            index: 0, importance: imp, stdError: se, confidenceLower: imp - z * se, confidenceUpper: imp + z * se, label: label
        )
        return GlobalImportanceReport(
            method: config.method, featureCount: 1, baselineValue: boundary.vEmpty, fullValue: boundary.vFull, entries: [entry]
        ).withDiagnostics(evaluationsUsed: plan.coalitions.count, isExact: plan.isExact, confidenceLevel: config.confidenceLevel)
    }

    private static func buildWLSInput(
        plan: CoalitionSamplingPlan,
        values: [Double],
        vEmpty: Double
    ) -> SPVIMWLSInput {
        let d = plan.featureCount
        var design: [[Double]] = []
        var targets: [Double] = []
        var weights: [Double] = []
        var interiorIndices: [Int] = []
        for (idx, mask) in plan.coalitions.enumerated() where plan.weights[idx] > 0.0 {
            var row = Array(repeating: 0.0, count: d)
            for j in 0 ..< d where mask.contains(j) {
                row[j] = 1.0
            }
            design.append(row)
            targets.append(values[idx] - vEmpty)
            weights.append(plan.weights[idx])
            interiorIndices.append(idx)
        }
        return SPVIMWLSInput(design: design, targets: targets, weights: weights, interiorIndices: interiorIndices)
    }
}

extension GlobalImportanceCore {
    static func normalQuantile(_ p: Double) -> Double {
        let clamped = min(max(p, 1e-12), 1.0 - 1e-12)
        let a = [-39.69683028665376, 220.9460984245205, -275.9285104469687, 138.3577518672690, -30.66479806614716, 2.506628277459239]
        let b = [-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572]
        let c = [-0.007784894002430293, -0.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783]
        let d = [0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416]
        let pLow = 0.02425
        if clamped < pLow {
            let q = Foundation.sqrt(-2.0 * Foundation.log(clamped))
            return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
                ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        }
        if clamped > 1.0 - pLow {
            let q = Foundation.sqrt(-2.0 * Foundation.log(1.0 - clamped))
            return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
                ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        }
        let q = clamped - 0.5
        let r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    }
}
