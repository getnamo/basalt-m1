import Foundation

public enum MSRPolicy: String, Sendable, Equatable, Hashable, Codable, CaseIterable {
    case disabled
    case auto
    case forced
}

public struct MSRReport: Sendable, Equatable, Codable {
    public var policy: MSRPolicy
    public var applied: Bool
    public var reason: String
    public var proxyCVMSE: Double?
    public var combinedCVMSE: Double?
    public var residualVariance: Double

    public init(
        policy: MSRPolicy,
        applied: Bool,
        reason: String,
        proxyCVMSE: Double? = nil,
        combinedCVMSE: Double? = nil,
        residualVariance: Double = 0.0
    ) {
        self.policy = policy
        self.applied = applied
        self.reason = reason
        self.proxyCVMSE = proxyCVMSE
        self.combinedCVMSE = combinedCVMSE
        self.residualVariance = residualVariance
    }
}

public struct MSRContext: Sendable, Equatable {
    public var featureCount: Int
    public var frontier: InteractionFrontier
    public var index: InteractionIndexKind
    public var kernel: CoalitionKernel
    public var policy: MSRPolicy

    public init(
        featureCount: Int,
        frontier: InteractionFrontier,
        index: InteractionIndexKind,
        kernel: CoalitionKernel,
        policy: MSRPolicy
    ) {
        self.featureCount = featureCount
        self.frontier = frontier
        self.index = index
        self.kernel = kernel
        self.policy = policy
    }
}

public enum MSRVerifier: Sendable {
    public static let autoMaxFeatures = 32
    public static let autoMaxOrder = 2
    public static let autoMinResidualVariance = 1e-12
    public static let cvFoldCount = 5

    public static func evaluateAndRefine(
        proxy: ProxyTreeEnsemble,
        proxyExplanation: InteractionExplanation,
        observations: [CoalitionObservation],
        context: MSRContext
    ) throws(BasaltError) -> InteractionExplanation {
        let residuals = observations.map { obs in
            CoalitionObservation(mask: obs.mask, value: obs.value - proxy.predict(obs.mask), weight: obs.weight)
        }
        let residualVar = computeResidualVariance(residuals, kernel: context.kernel)
        switch context.policy {
        case .disabled:
            let report = MSRReport(policy: .disabled, applied: false, reason: "disabled", residualVariance: residualVar)
            return attach(report, to: proxyExplanation)
        case .forced:
            let refined = try applyCorrection(
                proxyExplanation: proxyExplanation, residuals: residuals,
                observations: observations, context: context
            )
            let report = MSRReport(policy: .forced, applied: true, reason: "forced", residualVariance: residualVar)
            return attach(report, to: refined)
        case .auto:
            return try evaluateAuto(
                proxyExplanation: proxyExplanation, residuals: residuals,
                observations: observations, residualVariance: residualVar, context: context
            )
        }
    }

    private static func evaluateAuto(
        proxyExplanation: InteractionExplanation,
        residuals: [CoalitionObservation],
        observations: [CoalitionObservation],
        residualVariance: Double,
        context: MSRContext
    ) throws(BasaltError) -> InteractionExplanation {
        let subsets = try context.frontier.subsets(featureCount: context.featureCount)
        if let gateFailure = regimeGateFailure(
            context: context,
            observations: observations,
            frontierSize: subsets.count,
            residualVariance: residualVariance
        ) {
            let report = MSRReport(policy: .auto, applied: false, reason: gateFailure, residualVariance: residualVariance)
            return attach(report, to: proxyExplanation)
        }
        guard let cv = try fiveFoldCV(residuals: residuals, subsets: subsets, context: context) else {
            let report = MSRReport(policy: .auto, applied: false, reason: "regime_gate_insufficient_folds", residualVariance: residualVariance)
            return attach(report, to: proxyExplanation)
        }
        guard cv.combinedMSE.isFinite, cv.combinedMSE < cv.proxyMSE * (1.0 - 1e-9) else {
            let report = MSRReport(
                policy: .auto, applied: false, reason: "cv_not_improved",
                proxyCVMSE: cv.proxyMSE, combinedCVMSE: cv.combinedMSE, residualVariance: residualVariance
            )
            return attach(report, to: proxyExplanation)
        }
        let refined = try applyCorrection(
            proxyExplanation: proxyExplanation, residuals: residuals,
            observations: observations, context: context
        )
        let report = MSRReport(
            policy: .auto, applied: true, reason: "cv_improved",
            proxyCVMSE: cv.proxyMSE, combinedCVMSE: cv.combinedMSE, residualVariance: residualVariance
        )
        return attach(report, to: refined)
    }

    private static func regimeGateFailure(
        context: MSRContext,
        observations: [CoalitionObservation],
        frontierSize: Int,
        residualVariance: Double
    ) -> String? {
        if context.featureCount > autoMaxFeatures { return "regime_gate_feature_count" }
        if context.frontier.maxOrder > autoMaxOrder { return "regime_gate_order" }
        if observations.count < 2 * frontierSize { return "regime_gate_sample_ratio" }
        if !(residualVariance > autoMinResidualVariance) { return "regime_gate_zero_residual" }
        if case .shapley = context.kernel {
            let emptyMask = CoalitionMask.empty(featureCount: context.featureCount)
            let fullMask = CoalitionMask.full(featureCount: context.featureCount)
            let hasEmpty = observations.contains { $0.mask == emptyMask }
            let hasFull = observations.contains { $0.mask == fullMask }
            if !hasEmpty || !hasFull {
                return "regime_gate_missing_shapley_boundary"
            }
        }
        return nil
    }
}

extension MSRVerifier {
    private static func computeResidualVariance(_ residuals: [CoalitionObservation], kernel: CoalitionKernel) -> Double {
        let active: [Double]
        if case .shapley = kernel {
            active = residuals.filter { !$0.mask.isEmpty && !$0.mask.isFull }.map(\.value)
        } else {
            active = residuals.map(\.value)
        }
        guard !active.isEmpty else { return 0.0 }
        let mean = active.reduce(0.0, +) / Double(active.count)
        let sumSq = active.reduce(0.0) { $0 + ($1 - mean) * ($1 - mean) }
        return sumSq / Double(active.count)
    }

    private static func fiveFoldCV(
        residuals: [CoalitionObservation],
        subsets: [InteractionSubset],
        context: MSRContext
    ) throws(BasaltError) -> (proxyMSE: Double, combinedMSE: Double)? {
        let boundary = residuals.filter { $0.mask.isEmpty || $0.mask.isFull }
        let interior: [CoalitionObservation]
        if case .shapley = context.kernel {
            interior = residuals.filter { !$0.mask.isEmpty && !$0.mask.isFull }
        } else {
            interior = residuals
        }
        guard interior.count >= cvFoldCount else { return nil }
        let fitIndex: InteractionIndexKind = (context.kernel == .shapley) ? .faithSHAP : .banzhaf
        let fitConfig = PolySHAPConfig(
            frontier: context.frontier, kernel: context.kernel, index: fitIndex,
            budget: max(ExplainabilityLimits.minBudget, residuals.count), paired: true, seed: 0
        )
        var proxySqSum = 0.0
        var combinedSqSum = 0.0
        var evaluated = 0
        for fold in 0 ..< cvFoldCount {
            var train: [CoalitionObservation] = (context.kernel == .shapley) ? boundary : []
            var val: [CoalitionObservation] = []
            for (idx, obs) in interior.enumerated() {
                if idx % cvFoldCount == fold { val.append(obs) } else { train.append(obs) }
            }
            guard !val.isEmpty, !train.isEmpty else { continue }
            let fit = try PolySHAPCore.solveWithIntercept(
                featureCount: context.featureCount, observations: train, config: fitConfig, isExact: false
            )
            let coeffs = fit.explanation.entries.map(\.value)
            for obs in val {
                let pred = predictResidual(
                    mask: obs.mask, intercept: fit.intercept,
                    subsets: subsets, coefficients: coeffs, kernel: context.kernel
                )
                proxySqSum += obs.value * obs.value
                let err = obs.value - pred
                combinedSqSum += err * err
                evaluated += 1
            }
        }
        guard evaluated > 0 else { return nil }
        return (proxySqSum / Double(evaluated), combinedSqSum / Double(evaluated))
    }

    private static func predictResidual(
        mask: CoalitionMask,
        intercept: Double,
        subsets: [InteractionSubset],
        coefficients: [Double],
        kernel: CoalitionKernel
    ) -> Double {
        switch kernel {
        case .shapley:
            return PolySHAPCore.predictMonomial(mask: mask, baseline: intercept, subsets: subsets, coefficients: coefficients)
        case .banzhaf(let p):
            var total = intercept
            for (subset, coeff) in zip(subsets, coefficients) {
                var prod = 1.0
                for idx in subset.indices {
                    prod *= mask.contains(idx) ? (1.0 - p) : -p
                }
                total += coeff * prod
            }
            return total
        }
    }

    private static func applyCorrection(
        proxyExplanation: InteractionExplanation,
        residuals: [CoalitionObservation],
        observations: [CoalitionObservation],
        context: MSRContext
    ) throws(BasaltError) -> InteractionExplanation {
        let config = PolySHAPConfig(
            frontier: context.frontier, kernel: context.kernel, index: context.index,
            budget: max(ExplainabilityLimits.minBudget, residuals.count), paired: true, seed: 0
        )
        let delta = try PolySHAPCore.solve(
            featureCount: context.featureCount, observations: residuals, config: config, isExact: false
        )
        let deltaMap = Dictionary(delta.entries.map { ($0.subset, $0.value) }, uniquingKeysWith: { _, latest in latest })
        let merged = proxyExplanation.entries.map { entry in
            InteractionEntry(subset: entry.subset, value: entry.value + (deltaMap[entry.subset] ?? 0.0), label: entry.label)
        }
        let emptyMask = CoalitionMask.empty(featureCount: context.featureCount)
        let fullMask = CoalitionMask.full(featureCount: context.featureCount)
        let baseline = observations.first { $0.mask == emptyMask }?.value ?? proxyExplanation.baselineValue
        let grand = observations.first { $0.mask == fullMask }?.value ?? proxyExplanation.grandCoalitionValue
        let effErr: Double
        switch context.index {
        case .shapley, .kSII, .faithSHAP:
            effErr = abs(merged.reduce(0.0) { $0 + $1.value } - (grand - baseline))
        case .sii, .banzhaf:
            effErr = 0.0
        }
        return InteractionExplanation(
            featureCount: proxyExplanation.featureCount,
            baselineValue: baseline,
            grandCoalitionValue: grand,
            index: proxyExplanation.index,
            maxOrder: proxyExplanation.maxOrder,
            entries: merged
        ).withDiagnostics(
            efficiencyError: effErr,
            evaluationsUsed: observations.count,
            isExact: false,
            conditionNumberEstimate: delta.conditionNumberEstimate,
            ridgeApplied: delta.ridgeApplied
        )
    }

    private static func attach(_ report: MSRReport, to explanation: InteractionExplanation) -> InteractionExplanation {
        var copy = explanation
        copy.msrReport = report
        return copy
    }
}
