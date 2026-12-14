import BasaltCore
import Foundation
import Testing

@Suite("Adaptation Route Policy Tests")
struct AdaptationRouteTests {
    @Test("Localized factual error with clean reasoning routes to DKE")
    func localizedFactualErrorRoutesToDKE() {
        let census = CensusFailureSignals(
            loopingCutRate: 0.0,
            nonLoopCutRate: 0.02,
            wrongFinishedRate: 0.35,
            dominantFailureMode: "factual_lookup"
        )
        let diagnosis = FailureDiagnosisSummary.diagnose(census: census)
        let decision = diagnosis.recommendedRoute(
            signals: AdaptationDomainSignals(isLocalizedFactualError: true)
        )
        #expect(decision.route == .dkeFactOverride)
        #expect(!decision.reasons.isEmpty)
    }

    @Test("Clean finished wrong-answer without uncertainty defaults to DKE")
    func cleanWrongFinishedWithoutUncertaintyRoutesToDKE() {
        let census = CensusFailureSignals(
            loopingCutRate: 0.01,
            nonLoopCutRate: 0.03,
            wrongFinishedRate: 0.30
        )
        let diagnosis = FailureDiagnosisSummary.diagnose(census: census)
        let decision = diagnosis.recommendedRoute()
        #expect(decision.route == .dkeFactOverride)
    }

    @Test("Long-tail domain uncertainty with clean reasoning routes to WSC")
    func longTailUncertaintyRoutesToWSC() {
        let census = CensusFailureSignals(
            loopingCutRate: 0.0,
            nonLoopCutRate: 0.02,
            wrongFinishedRate: 0.12
        )
        let diagnosis = FailureDiagnosisSummary.diagnose(census: census)
        let decision = diagnosis.recommendedRoute(
            signals: AdaptationDomainSignals(domainUncertaintyScore: 0.78)
        )
        #expect(decision.route == .wscDomainTable)
    }

    @Test("Outlier spike routes to SelfRewrite even with factual or domain signals")
    func outlierSpikeOverridesToSelfRewrite() {
        let census = CensusFailureSignals(
            loopingCutRate: 0.0,
            nonLoopCutRate: 0.0,
            wrongFinishedRate: 0.30
        )
        let outlier = OutlierPeakSummary(
            layerIndex: 2,
            tensorName: "model.layers.2.mlp.down_proj.weight",
            maxAbsOverP50Ratio: 18.5
        )
        let diagnosis = FailureDiagnosisSummary.diagnose(census: census, outliers: [outlier])
        let decision = diagnosis.recommendedRoute(
            outliers: [outlier],
            signals: AdaptationDomainSignals(
                isLocalizedFactualError: true,
                domainUncertaintyScore: 0.90
            )
        )
        #expect(decision.route == .selfRewriteEdit)
        #expect(decision.summary.contains("outlier"))
    }

    @Test("Loop or cut collapse routes to SelfRewrite")
    func loopAndCutCollapseRouteToSelfRewrite() {
        let loopCensus = CensusFailureSignals(
            loopingCutRate: 0.24,
            nonLoopCutRate: 0.05,
            wrongFinishedRate: 0.08
        )
        let loopDecision = FailureDiagnosisSummary.diagnose(census: loopCensus).recommendedRoute()
        #expect(loopDecision.route == .selfRewriteEdit)

        let cutCensus = CensusFailureSignals(
            loopingCutRate: 0.02,
            nonLoopCutRate: 0.25,
            wrongFinishedRate: 0.05
        )
        let cutDecision = FailureDiagnosisSummary.diagnose(census: cutCensus).recommendedRoute()
        #expect(cutDecision.route == .selfRewriteEdit)
    }

    @Test("Multi-layer dynamics routes to SelfRewrite")
    func multiLayerDynamicsRoutesToSelfRewrite() {
        let census = CensusFailureSignals(
            loopingCutRate: 0.0,
            nonLoopCutRate: 0.01,
            wrongFinishedRate: 0.30
        )
        let diagnosis = FailureDiagnosisSummary.diagnose(census: census)
        let byFlag = diagnosis.recommendedRoute(
            signals: AdaptationDomainSignals(
                isLocalizedFactualError: true,
                multiLayerDynamicsPresent: true
            )
        )
        #expect(byFlag.route == .selfRewriteEdit)

        let byCount = diagnosis.recommendedRoute(
            signals: AdaptationDomainSignals(affectedLayerCount: 3)
        )
        #expect(byCount.route == .selfRewriteEdit)
    }

    @Test("AdaptationRoute and AdaptationRouteDecision round-trip Codable")
    func codableRoundTrip() throws {
        let decision = AdaptationRouteDecision(
            route: .wscDomainTable,
            reasons: ["long-tail domain uncertainty=0.72"],
            summary: "wscDomainTable: long-tail domain uncertainty=0.72"
        )
        let data = try JSONEncoder().encode(decision)
        let decoded = try JSONDecoder().decode(AdaptationRouteDecision.self, from: data)
        #expect(decoded == decision)
        #expect(AdaptationRoute.allCases.count == 3)
    }
}
