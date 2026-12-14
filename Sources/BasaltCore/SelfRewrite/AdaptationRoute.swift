import Foundation

public enum AdaptationRoute: String, Sendable, Codable, Equatable, CaseIterable {
    case dkeFactOverride = "dke_fact_override"
    case wscDomainTable = "wsc_domain_table"
    case selfRewriteEdit = "self_rewrite_edit"
}

public struct AdaptationRoutingPolicy: Sendable, Codable, Equatable {
    public let outlierMaxAbsOverP50Threshold: Double
    public let loopCollapseRateThreshold: Double
    public let cutCollapseRateThreshold: Double
    public let wrongFinishedThreshold: Double
    public let domainUncertaintyThreshold: Double
    public let periodicityCosineThreshold: Double

    public init(
        outlierMaxAbsOverP50Threshold: Double = 12.0,
        loopCollapseRateThreshold: Double = 0.15,
        cutCollapseRateThreshold: Double = 0.20,
        wrongFinishedThreshold: Double = 0.20,
        domainUncertaintyThreshold: Double = 0.50,
        periodicityCosineThreshold: Double = 0.85
    ) {
        self.outlierMaxAbsOverP50Threshold = outlierMaxAbsOverP50Threshold
        self.loopCollapseRateThreshold = loopCollapseRateThreshold
        self.cutCollapseRateThreshold = cutCollapseRateThreshold
        self.wrongFinishedThreshold = wrongFinishedThreshold
        self.domainUncertaintyThreshold = domainUncertaintyThreshold
        self.periodicityCosineThreshold = periodicityCosineThreshold
    }
}

public struct AdaptationDomainSignals: Sendable, Codable, Equatable {
    public let isLocalizedFactualError: Bool
    public let domainUncertaintyScore: Double
    public let multiLayerDynamicsPresent: Bool
    public let outlierMaxAbsOverP50: Double
    public let affectedLayerCount: Int?

    public init(
        isLocalizedFactualError: Bool = false,
        domainUncertaintyScore: Double = 0.0,
        multiLayerDynamicsPresent: Bool = false,
        outlierMaxAbsOverP50: Double = 0.0,
        affectedLayerCount: Int? = nil
    ) {
        self.isLocalizedFactualError = isLocalizedFactualError
        self.domainUncertaintyScore = domainUncertaintyScore
        self.multiLayerDynamicsPresent = multiLayerDynamicsPresent
        self.outlierMaxAbsOverP50 = outlierMaxAbsOverP50
        self.affectedLayerCount = affectedLayerCount
    }
}

public struct AdaptationRouteDecision: Sendable, Codable, Equatable {
    public let route: AdaptationRoute
    public let reasons: [String]
    public let summary: String

    public init(route: AdaptationRoute, reasons: [String], summary: String) {
        self.route = route
        self.reasons = reasons
        self.summary = summary
    }
}

public enum AdaptationRouter {
    public static func route(
        diagnosis: FailureDiagnosisSummary,
        outliers: [OutlierPeakSummary] = [],
        periodicityPeaks: [CosinePeriodicityPeak] = [],
        signals: AdaptationDomainSignals = AdaptationDomainSignals(),
        policy: AdaptationRoutingPolicy = AdaptationRoutingPolicy()
    ) -> AdaptationRouteDecision {
        let rewriteReasons = selfRewriteTriggers(
            diagnosis: diagnosis,
            outliers: outliers,
            periodicityPeaks: periodicityPeaks,
            signals: signals,
            policy: policy
        )
        if !rewriteReasons.isEmpty {
            return makeDecision(.selfRewriteEdit, reasons: rewriteReasons)
        }

        let mode = (diagnosis.census.dominantFailureMode ?? "").lowercased()
        let totalCutRate = diagnosis.census.loopingCutRate + diagnosis.census.nonLoopCutRate
        let cleanReasoning = diagnosis.census.loopingCutRate < policy.loopCollapseRateThreshold
            && totalCutRate < policy.cutCollapseRateThreshold
        let hasWscSignal = signals.domainUncertaintyScore >= policy.domainUncertaintyThreshold
            || ["domain", "long_tail", "uncertainty"].contains(where: mode.contains)
        let hasDkeSignal = signals.isLocalizedFactualError
            || mode.contains("fact")
            || (cleanReasoning && diagnosis.census.wrongFinishedRate >= policy.wrongFinishedThreshold && !hasWscSignal)

        if hasDkeSignal {
            let reasons = dkeReasons(diagnosis: diagnosis, signals: signals, policy: policy)
            return makeDecision(.dkeFactOverride, reasons: reasons)
        }
        if hasWscSignal {
            return makeDecision(.wscDomainTable, reasons: [String(format: "long-tail domain uncertainty=%.2f", signals.domainUncertaintyScore)])
        }
        return makeDecision(.selfRewriteEdit, reasons: ["no localized factual override or long-tail uncertainty signal; default to SelfRewrite inspection"])
    }

    private static func makeDecision(_ route: AdaptationRoute, reasons: [String]) -> AdaptationRouteDecision {
        let prefix = switch route {
        case .dkeFactOverride: "dkeFactOverride"
        case .wscDomainTable: "wscDomainTable"
        case .selfRewriteEdit: "selfRewriteEdit"
        }
        return AdaptationRouteDecision(route: route, reasons: reasons, summary: "\(prefix): " + reasons.joined(separator: "; "))
    }

    private static func dkeReasons(
        diagnosis: FailureDiagnosisSummary,
        signals: AdaptationDomainSignals,
        policy: AdaptationRoutingPolicy
    ) -> [String] {
        var reasons = ["clean finished reasoning with localized factual failure"]
        if signals.isLocalizedFactualError {
            reasons.append("localized factual error signal active")
        }
        if diagnosis.census.wrongFinishedRate >= policy.wrongFinishedThreshold {
            reasons.append(String(format: "wrongFinishedRate=%.2f", diagnosis.census.wrongFinishedRate))
        }
        return reasons
    }

    private static func selfRewriteTriggers(
        diagnosis: FailureDiagnosisSummary,
        outliers: [OutlierPeakSummary],
        periodicityPeaks: [CosinePeriodicityPeak],
        signals: AdaptationDomainSignals,
        policy: AdaptationRoutingPolicy
    ) -> [String] {
        var reasons: [String] = []
        let mode = (diagnosis.census.dominantFailureMode ?? "").lowercased()
        let maxOutlierRatio = max(
            signals.outlierMaxAbsOverP50,
            outliers.map(\.maxAbsOverP50Ratio).max() ?? 0
        )
        let hasOutlierHint = diagnosis.hints.contains { $0.recommendedOp == "clip" }
        if maxOutlierRatio >= policy.outlierMaxAbsOverP50Threshold || hasOutlierHint {
            reasons.append(String(format: "outlier spike maxAbs/p50=%.1f", maxOutlierRatio))
        }

        let cutRate = diagnosis.census.loopingCutRate + diagnosis.census.nonLoopCutRate
        let hasLoopHint = diagnosis.hints.contains {
            $0.recommendedOp.contains("rank1Damp") || $0.recommendedOp.contains("per_expert_scale") || $0.recommendedOp.contains("dt_bias")
        }
        let hasPeriodicity = periodicityPeaks.contains {
            $0.lag >= 2 && $0.cosineSimilarity >= policy.periodicityCosineThreshold
        }
        if diagnosis.census.loopingCutRate >= policy.loopCollapseRateThreshold
            || cutRate >= policy.cutCollapseRateThreshold
            || hasLoopHint
            || hasPeriodicity
        {
            reasons.append(String(format: "loop/cut collapse loop=%.2f cut=%.2f", diagnosis.census.loopingCutRate, cutRate))
        }

        let hintLayers = Set(diagnosis.hints.compactMap(\.layerIndex))
        let multiLayer = signals.multiLayerDynamicsPresent
            || (signals.affectedLayerCount ?? hintLayers.count) >= 2
            || mode.contains("multi_layer")
        if multiLayer {
            reasons.append("multi-layer dynamics across \(max(signals.affectedLayerCount ?? 0, hintLayers.count)) layers")
        }
        return reasons
    }
}

extension FailureDiagnosisSummary {
    public func recommendedRoute(
        outliers: [OutlierPeakSummary] = [],
        periodicityPeaks: [CosinePeriodicityPeak] = [],
        signals: AdaptationDomainSignals = AdaptationDomainSignals(),
        policy: AdaptationRoutingPolicy = AdaptationRoutingPolicy()
    ) -> AdaptationRouteDecision {
        AdaptationRouter.route(
            diagnosis: self,
            outliers: outliers,
            periodicityPeaks: periodicityPeaks,
            signals: signals,
            policy: policy
        )
    }
}
