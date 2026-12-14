import ArgumentParser
import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltServer

@Suite("Generalized fANOVA, Suppressor Correction, and Rashomon Sets (#1198)")
struct GeneralizedFANOVA1198Tests {
    @Test("Sobol-Hoeffding satisfies exact variance sum identity, orthogonality, and prediction preservation")
    func sobolHoeffdingVarianceSumIdentity() throws {
        let px0 = [0.3, 0.7]
        let px1 = [0.2, 0.5, 0.3]
        let px2 = [0.4, 0.6]
        let x0Vals = [-1.4, 0.6]
        let x1Vals = [-1.2, 0.1, 1.4]
        let x2Vals = [-0.5, 0.9]
        var values: [Double] = []
        var probs: [Double] = []
        for i in 0 ..< 2 {
            for j in 0 ..< 3 {
                for k in 0 ..< 2 {
                    let v = 1.2 + 2.0 * x0Vals[i] + 0.8 * x1Vals[j] + 1.5 * x0Vals[i] * x1Vals[j] + 0.9 * x0Vals[i] * x1Vals[j] * x2Vals[k]
                    values.append(v)
                    probs.append(px0[i] * px1[j] * px2[k])
                }
            }
        }
        let grid = FANOVAGridSpec(variableIDs: ["x0", "x1", "x2"], cardinalities: [2, 3, 2], values: values, probabilities: probs)
        let report = try GeneralizedFANOVA1198Core.sobolHoeffding(grid: grid, maxOrder: 3)
        #expect(report.totalVariance > 1.0)
        #expect(report.varianceSumResidual < 1e-11)
        #expect(abs(report.explainedVariance - report.totalVariance) < 1e-11)
        #expect(report.maxOrthogonalityViolation < 1e-11)
        #expect(report.predictionPreservationError < 1e-11)
        #expect(report.sobolIndices.count == 3)
        for idx in report.sobolIndices {
            #expect(idx.totalOrder >= idx.firstOrder - 1e-12)
        }
        #expect(report.sobolIndices[2].firstOrder < 1e-11)
        #expect(report.sobolIndices[2].totalOrder > 0.01)
    }

    @Test("Stone-Hooker orthogonal purification preserves correlated predictions and enforces conditional zero-mean constraints")
    func stoneHookerCorrelatedPairPurification() throws {
        var grid = FANOVAGridSpec(
            variableIDs: ["a", "b"],
            cardinalities: [3, 3],
            probabilities: [
                0.28, 0.05, 0.01,
                0.06, 0.24, 0.04,
                0.01, 0.05, 0.26,
            ],
            intercept: 0.75
        )
        grid.mainEffects = [
            [-0.4, 0.2, 0.9],
            [0.3, -0.5, 0.8],
        ]
        grid.pairEffects = [
            FANOVAPairTable(i: 0, j: 1, values: [
                1.2, 0.4, -0.3,
                -0.2, 0.9, 0.5,
                0.1, -0.4, 1.4,
            ])
        ]
        let report = try GeneralizedFANOVA1198Core.stoneHooker(grid: grid, maxIterations: 200, tolerance: 1e-12)
        #expect(report.converged)
        #expect(report.maxOrthogonalityViolation < 1e-10)
        #expect(report.predictionPreservationError < 1e-10)
        #expect(report.totalVariance > 0.1)

        let corrReport = try GeneralizedFANOVA1198Core.cFANOVA(grid: grid, maxOrder: 2)
        #expect(corrReport.sobolIndices.count == 2)
        #expect(corrReport.sobolIndices[0].conditionalShare != nil)
    }

    @Test("Amari-ANOVA decomposes correlated joint distribution with tight Pythagorean residuals")
    func amariANOVAHierarchicalDecomposition() throws {
        let probs = [0.35, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.35]
        let grid = FANOVAGridSpec(variableIDs: ["s0", "s1", "s2"], cardinalities: [2, 2, 2], values: probs, probabilities: probs)
        let report = try GeneralizedFANOVA1198Core.amariANOVA(grid: grid, maxOrder: 3)
        let amari = try #require(report.amari)
        #expect(report.converged)
        #expect(report.varianceSumResidual < 1e-10)
        #expect((amari.pythagoreanResiduals.max() ?? 1.0) < 1e-9)
        #expect(amari.totalKLFromUniform > 0.2)
    }

    @Test("Planted correlated suppressor benchmark: naive fit leaks onto suppressor while pureGAM, DIP, and PatternGAM isolate true split")
    func suppressorBenchmarkRecovery() throws {
        let dataset = makeSuppressedDataset(sampleCount: 400, rho: 0.96, seed: 101)
        let pureReport = try GeneralizedFANOVA1198Core.analyze(FANOVADispatchRequest(method: .pureGAM, dataset: dataset))
        let sup = try #require(pureReport.suppressor)
        #expect(abs(sup.naiveWeights[1]) > 0.3)
        #expect(abs(sup.purifiedWeights[0] - 2.5) < 0.15)
        #expect(abs(sup.purifiedWeights[1]) < 1e-9)
        #expect(abs(sup.purifiedWeights[2] + 1.2) < 0.15)
        #expect(sup.suppressorIndices.contains(1))
        #expect(sup.vifScores[0] > 5.0)
        #expect(sup.vifScores[1] > 5.0)

        let patternReport = try GeneralizedFANOVA1198Core.analyze(FANOVADispatchRequest(method: .patternGAM, dataset: dataset))
        let patSup = try #require(patternReport.suppressor)
        #expect(patSup.correlationClusters.contains([0, 1]))
        #expect(patSup.correlationClusters.contains([2]))

        let dipReport = try GeneralizedFANOVA1198Core.runDIP(dataset: dataset, ridge: 1e-6)
        #expect(dipReport.sobolIndices.count == 3)
        #expect(dipReport.explainedVariance > 0.5 * dipReport.totalVariance)
    }

    @Test("Rashomon ellipsoid, VIP bounds, and diverse representative selection satisfy loss bounds deterministically")
    func rashomonEllipsoidAndDiverseRepresentatives() throws {
        let dataset = makeSuppressedDataset(sampleCount: 300, rho: 0.97, seed: 77)
        let req = RashomonRequest1198(
            samples: dataset.samples,
            targets: dataset.targets,
            featureNames: dataset.featureNames,
            options: RashomonOptions1198(ridge: 1e-4, epsilon: 0.45, relativeEpsilon: false, representativeCount: 5, seed: 19)
        )
        let reportA = try Rashomon1198Core.analyze(req)
        let reportB = try Rashomon1198Core.analyze(req)
        #expect(reportA == reportB)
        #expect(reportA.representatives.count == 5)
        #expect(reportA.diversityScore > 0.05)
        #expect(reportA.ambiguousFeatureIndices.contains(0))
        #expect(reportA.ambiguousFeatureIndices.contains(1))
        #expect(!reportA.ambiguousFeatureIndices.contains(2))
        for rep in reportA.representatives {
            let directLoss = Rashomon1198Core.evaluateLoss(
                samples: dataset.samples, targets: dataset.targets,
                weights: rep.weights, intercept: rep.intercept, ridge: 1e-4
            )
            #expect(abs(directLoss - rep.loss) < 1e-10)
            #expect(rep.loss <= reportA.ellipsoid.lossThreshold + 1e-10)
            #expect(rep.lossDelta <= reportA.ellipsoid.epsilonAbsolute + 1e-10)
        }
    }

    @Test("Auto-Rubric criteria multiplicity enumerates diverse rubric weights inside Rashomon epsilon ball")
    func autoRubricRashomonMultiplicity() throws {
        let rubric = RubricDefinition(
            name: "multiplicity-rubric",
            passThreshold: 0.5,
            criteria: [
                RubricCriterion(id: "has_json", weight: 0.5, spec: .containsAll(terms: ["json"])),
                RubricCriterion(id: "has_verified", weight: 0.5, spec: .containsAll(terms: ["verified"])),
                RubricCriterion(id: "no_error", weight: 0.5, spec: .forbids(terms: ["hallucination"])),
            ]
        )
        let pairs = [
            PreferencePair(prompt: "p1", chosen: "json verified ok", rejected: "hallucination bad"),
            PreferencePair(prompt: "p2", chosen: "json verified pass", rejected: "plain fail"),
            PreferencePair(prompt: "p3", chosen: "json verified answer", rejected: "hallucination fail"),
            PreferencePair(prompt: "p4", chosen: "clean ok", rejected: "hallucination"),
        ]
        let opts = RashomonOptions1198(ridge: 1e-3, epsilon: 0.1, relativeEpsilon: true, representativeCount: 4, seed: 33)
        let report = try Rashomon1198Core.analyzeRubric(rubric: rubric, pairs: pairs, options: opts)
        #expect(report.variableIDs == ["has_json", "has_verified", "no_error"])
        #expect(report.ambiguousFeatureIndices.contains(0))
        #expect(report.ambiguousFeatureIndices.contains(1))
        #expect(report.representatives.count == 4)
        #expect(report.diversityScore > 0.05)
        for rep in report.representatives {
            #expect(rep.loss <= report.ellipsoid.lossThreshold + 1e-10)
        }
    }

    @Test("CLI parser, MCP catalog descriptor, duplicate key rejection, and validation guards behave cleanly")
    func surfacesAndValidationGuards() throws {
        #expect(MCPToolCatalog.fanovaToolName == "explain_fanova")
        #expect(MCPToolCatalog.fanovaToolDefinition.name == "explain_fanova")
        #expect(XrayController.fanovaBodyLimit == FANOVALimits1198.maxPayloadBytes)

        let payload = """
        {"method":"pure_gam","dataset":{"samples":[[1.0,0.99],[2.0,1.98],[3.0,3.01],[4.0,3.99]],"targets":[2.0,4.0,6.0,8.0]}}
        """
        let cmd = try XrayFANOVACommand.parse(["--request", payload, "--method", "rashomon", "--representatives", "3", "--json"])
        let req = try cmd.buildRequest()
        #expect(req.method == .rashomon)
        #expect(req.representativeCount == 3)
        let report = try GeneralizedFANOVA1198Core.analyze(req)
        #expect(report.rashomon?.representatives.count == 3)
        #expect(XrayFANOVAFormatter1198.format(report).contains("rashomon"))

        let dupJSON = Data(#"{"method":"sobol_hoeffding","method":"dip","grid":{"variableIDs":["x"],"cardinalities":[2],"values":[0,1]}}"#.utf8)
        #expect(throws: BasaltError.self) {
            _ = try GeneralizedFANOVA1198Core.decodeAndAnalyze(from: dupJSON)
        }
    }

    private func makeSuppressedDataset(sampleCount n: Int, rho: Double, seed: UInt64) -> FANOVATabularDataset {
        var rng = SplitMix64(seed: seed)
        var samples: [[Double]] = []
        var targets: [Double] = []
        let epsScale = Foundation.sqrt(max(1e-6, 1.0 - rho * rho))
        for _ in 0 ..< n {
            let x1 = normalSample(&rng)
            let x2 = rho * x1 + epsScale * normalSample(&rng)
            let x3 = normalSample(&rng)
            let noise = 0.02 * normalSample(&rng)
            samples.append([x1, x2, x3])
            targets.append(2.5 * x1 - 1.2 * x3 + noise)
        }
        return FANOVATabularDataset(samples: samples, targets: targets, featureNames: ["driver", "suppressor", "independent"])
    }

    private func normalSample(_ rng: inout SplitMix64) -> Double {
        let u1 = max(1e-12, Double.random(in: 0.0 ... 1.0, using: &rng))
        return Foundation.sqrt(-2.0 * Foundation.log(u1)) * Foundation.cos(2.0 * .pi * Double.random(in: 0.0 ... 1.0, using: &rng))
    }
}
