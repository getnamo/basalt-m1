import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

@Suite("Survival & Time-Series Additive Explanations (#1202)")
struct SurvivalAdditive1202Tests {
    @Test("Cox partial log-likelihood, gradient finite-difference, and Breslow S(t|x) monotonicity")
    func coxLikelihoodAndBreslowSanity() throws {
        let times: [Double] = [1.0, 2.0, 2.0, 4.0, 5.0]
        let events: [Int] = [1, 1, 0, 1, 0]
        let eta: [Double] = [0.6, -0.3, 0.1, -0.8, 0.2]
        let res = try CoxSurvivalMath1202.partialLogLikelihood(
            times: times.span, events: events.span, eta: eta.span
        )
        let expEta = eta.map { Foundation.exp($0) }
        let s1 = expEta[0] + expEta[1] + expEta[2] + expEta[3] + expEta[4]
        let s2 = expEta[1] + expEta[2] + expEta[3] + expEta[4]
        let s4 = expEta[3] + expEta[4]
        let refLL = (eta[0] - Foundation.log(s1))
            + (eta[1] - Foundation.log(s2))
            + (eta[3] - Foundation.log(s4))
        #expect(abs(res.logLikelihood - refLL) < 1e-12)
        #expect(res.eventCount == 3)
        #expect(abs(res.logLikelihoodGradient.reduce(0.0, +)) < 1e-12)

        let eps = 1e-6
        for j in 0 ..< eta.count {
            var plus = eta
            var minus = eta
            plus[j] += eps
            minus[j] -= eps
            let llPlus = try CoxSurvivalMath1202.partialLogLikelihood(
                times: times.span, events: events.span, eta: plus.span
            ).logLikelihood
            let llMinus = try CoxSurvivalMath1202.partialLogLikelihood(
                times: times.span, events: events.span, eta: minus.span
            ).logLikelihood
            let fd = (llPlus - llMinus) / (2.0 * eps)
            #expect(abs(res.logLikelihoodGradient[j] - fd) < 1e-7)
        }

        let breslow = try BreslowBaseline1202(times: times.span, events: events.span, eta: eta.span)
        #expect(breslow.eventTimes == [1.0, 2.0, 4.0])
        let refH0 = [1.0 / s1, 1.0 / s1 + 1.0 / s2, 1.0 / s1 + 1.0 / s2 + 1.0 / s4]
        for k in 0 ..< refH0.count {
            #expect(abs(breslow.cumulativeHazards[k] - refH0[k]) < 1e-12)
        }
        let queryGrid = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
        let curve = breslow.survivalCurve(times: queryGrid.span, eta: 0.4)
        for i in 0 ..< curve.count {
            #expect(curve[i].survivalProbability >= 0.0 && curve[i].survivalProbability <= 1.0)
            #expect(curve[i].baselineCumulativeHazard >= 0.0)
            if i > 0 {
                #expect(curve[i].survivalProbability <= curve[i - 1].survivalProbability + 1e-15)
                #expect(curve[i].baselineCumulativeHazard >= curve[i - 1].baselineCumulativeHazard - 1e-15)
            }
        }
    }

    @Test("OrdShap satisfies time-order efficiency and detects lag-permutation sensitivity vs lag-invariant baseline")
    func ordShapEfficiencyAndLagSensitivity() throws {
        let values = [1.0, 2.0, 3.0, 4.0]
        let lagInvariantGame = ClosureOrderedSequenceGame1202(stepCount: 4) { seq in
            let s = seq.reduce(0.0) { $0 + values[$1] }
            let pair = seq.contains(0) && seq.contains(1) ? 0.5 : 0.0
            return 0.25 + s + pair
        }
        let invRes = try OrdShapSolver1202.explain(game: lagInvariantGame, budget: 128, seed: 7)
        #expect(invRes.efficiencyError < 1e-12)
        #expect(invRes.lagSensitivity < 1e-12)
        for item in invRes.attributions {
            #expect(abs(item.positionImportance) < 1e-12)
            #expect(abs(item.positionSlope) < 1e-12)
        }

        let posWeights = [0.2, 0.6, 1.4, 3.0]
        let lagSensitiveGame = ClosureOrderedSequenceGame1202(stepCount: 4) { seq in
            var total = 0.1
            for (pos, idx) in seq.enumerated() {
                total += posWeights[pos] * values[idx]
            }
            return total
        }
        let sensRes = try OrdShapSolver1202.explain(game: lagSensitiveGame, budget: 128, seed: 7)
        #expect(sensRes.efficiencyError < 1e-12)
        #expect(sensRes.lagSensitivity > 0.1)
        #expect(sensRes.attributions.contains { abs($0.positionSlope) > 0.1 })
    }

    @Test("SurvFD enforces dummy=0, non-negativity, and Pythagorean decomposition across time")
    func survFDDummyAndNonNegativity() throws {
        let grid = [1.0, 2.0, 3.0, 4.0]
        let game = ClosureSurvivalGame1202(featureCount: 3, times: grid) { mask in
            let x0 = mask.contains(0) ? 1.2 : 0.0
            let x1 = mask.contains(1) ? -0.9 : 0.0
            let inter = (mask.contains(0) && mask.contains(1)) ? 0.45 : 0.0
            let eta = x0 + x1 + inter
            return grid.map { t in
                Foundation.exp(-0.25 * t * Foundation.exp(eta))
            }
        }
        let horizons = try SurvSHAPIQSolver1202.explain(
            game: game, order: 2, index: .faithSHAP, budget: 64, seed: 11
        )
        let components = try SurvFDSolver1202.decompose(featureLabels: ["age", "stage", "dummy"], horizons: horizons)
        for comp in components {
            #expect(comp.timeInvariantEnergy >= 0.0)
            #expect(comp.timeVaryingEnergy >= 0.0)
            #expect(comp.totalEnergy >= 0.0)
            #expect(comp.timeVaryingShare >= 0.0 && comp.timeVaryingShare <= 1.0)
            let lhs = comp.totalEnergy * comp.totalEnergy
            let rhs = comp.timeInvariantEnergy * comp.timeInvariantEnergy + comp.timeVaryingEnergy * comp.timeVaryingEnergy
            #expect(abs(lhs - rhs) < 1e-12)
            if comp.subset.contains(2) {
                #expect(comp.totalEnergy < 1e-12)
                #expect(comp.timeInvariantEnergy < 1e-12)
                #expect(comp.timeVaryingEnergy < 1e-12)
            }
        }
        let f0 = try #require(components.first { $0.subset == InteractionSubset([0]) })
        #expect(f0.totalEnergy > 0.05)
    }
}

@Suite("Survival Trajectory & MLX Additive Parity (#1202)")
struct SurvivalAdditive1202EngineTests {
    @Test("SurvSHAP-IQ matches brute-force Faith-SHAP trajectory and exact time-point additivity")
    func survSHAPIQBruteForceTrajectoryMatch() throws {
        let p = 3
        let grid = [0.5, 1.5, 3.0, 5.0]
        let game = ClosureSurvivalGame1202(featureCount: p, times: grid) { mask in
            let a = mask.contains(0) ? 0.8 : -0.2
            let b = mask.contains(1) ? -0.6 : 0.1
            let c = mask.contains(2) ? 0.5 : 0.0
            let syn = (mask.contains(0) && mask.contains(2)) ? 0.4 : 0.0
            let eta = a + b + c + syn
            return grid.map { t in Foundation.exp(-0.18 * t * Foundation.exp(eta)) }
        }
        let horizons = try SurvSHAPIQSolver1202.explain(
            game: game, order: 2, index: .faithSHAP, budget: 64, seed: 5
        )
        #expect(horizons.count == grid.count)
        let total = 1 << p
        for (hIdx, horizon) in horizons.enumerated() {
            #expect(horizon.efficiencyError < 1e-10)
            let delta = horizon.predictedSurvival - horizon.baselineSurvival
            let sumEntries = horizon.entries.reduce(0.0) { $0 + $1.value }
            #expect(abs(sumEntries - delta) < 1e-10)

            var mobius = Array(repeating: 0.0, count: total)
            for bits in 0 ..< total {
                let mask = CoalitionMask.fromBitmask(UInt64(bits), featureCount: p)
                mobius[bits] = try game.evaluate(coalition: mask)[hIdx]
            }
            for i in 0 ..< p {
                let step = 1 << i
                for bits in 0 ..< total where (bits & step) != 0 {
                    mobius[bits] -= mobius[bits ^ step]
                }
            }
            for entry in horizon.entries {
                var subMask = 0
                for idx in entry.subset.indices { subMask |= (1 << idx) }
                var oracle = 0.0
                for bits in 1 ..< total where (bits & subMask) == subMask {
                    oracle += mobius[bits] * LogCombinatorics.faithSHAPUnanimityWeight(
                        unanimitySize: bits.nonzeroBitCount, subsetSize: entry.subset.order, maxOrder: 2
                    )
                }
                #expect(abs(entry.value - oracle) < 1e-10)
            }
        }
    }

    @Test("MLX SurvNAM & CoxNAM recover synthetic planted additive hazard (C-index >= 0.90)")
    func mlxSurvNAMAndCoxNAMRecovery() throws {
        let records: [SurvivalRecord1202] = (0 ..< 40).map { i in
            let x0 = Foundation.cos(Double(i) * 0.37)
            let x1 = Foundation.sin(Double(i) * 0.61)
            let x2 = 0.05 * Foundation.cos(Double(i) * 1.13)
            let trueEta = 1.8 * x0 - 1.4 * x1
            let censored = (i % 7 == 6)
            let t = Foundation.exp(-trueEta / 1.5) * (censored ? 0.65 : 1.0)
            return SurvivalRecord1202(features: [x0, x1, x2], time: t, event: censored ? 0 : 1)
        }
        for method in [SurvivalExplainMethod1202.survnam, .coxnam] {
            var req = SurvivalExplainRequest1202(
                method: method, records: records, featureLabels: ["bio_a", "bio_b", "noise"]
            )
            req.trainConfig = SurvivalTrainConfig1202(epochs: 80, learningRate: 0.08, l2Penalty: 1e-4, hiddenWidth: 8, seed: 42)
            let report = try SurvivalAdditive1202Engine.run(req)
            let cIndex = try #require(report.cIndex)
            #expect(cIndex >= 0.90)
            #expect(report.lossHistory.last! < report.lossHistory.first!)
            #expect(report.additiveShapes.count == 3)
            #expect(!report.survivalCurve.isEmpty)
            for pt in report.survivalCurve {
                #expect(pt.survivalProbability >= 0.0 && pt.survivalProbability <= 1.0)
            }
        }
    }

    @Test("MLX NATM, GATSM, SurvFD engine, and CSV/MCP/REST surfaces work end-to-end")
    func mlxTemporalSurfacesAndIntegration() throws {
        let seqRecords: [SurvivalRecord1202] = (0 ..< 24).map { i in
            let a0 = Foundation.sin(Double(i) * 0.4)
            let b0 = Foundation.cos(Double(i) * 0.5)
            let a1 = Foundation.sin(Double(i + 1) * 0.4)
            let b1 = Foundation.cos(Double(i + 1) * 0.5)
            let y = 1.6 * a1 - 1.1 * b0 + 0.3
            return SurvivalRecord1202(features: [a1, b1], target: y, sequence: [[a0, b0], [a1, b1]])
        }
        for method in [SurvivalExplainMethod1202.natm, .gatsm] {
            var req = SurvivalExplainRequest1202(method: method, records: seqRecords, featureLabels: ["hr", "spo2"])
            req.trainConfig = SurvivalTrainConfig1202(epochs: 60, learningRate: 0.08, l2Penalty: 1e-4, hiddenWidth: 8, seed: 9)
            let report = try SurvivalAdditive1202Engine.run(req)
            #expect(report.lossHistory.last! < report.lossHistory.first! * 0.3)
            #expect(report.additiveShapes.count == 2)
            if method == .gatsm {
                let gate = try #require(report.additiveShapes[0].gateWeight)
                #expect(gate > 0.0 && gate < 1.0)
            }
        }

        let csv = """
        time,event,age,biomarker
        1.2,1,0.9,-0.8
        2.4,1,0.3,-0.2
        3.5,0,-0.4,0.5
        4.8,1,-0.9,0.9
        """
        let parsed = try SurvivalDataParser1202.parse(data: Data(csv.utf8), methodOverride: .survshapIQ, fileExtension: "csv")
        let iqReport = try SurvivalAdditive1202CoreRunner.run(parsed)
        #expect(iqReport.method == .survshapIQ)
        #expect(!iqReport.survSHAPIQ.isEmpty)
        #expect(!iqReport.survFD.isEmpty)

        let mcpReq = try SurvivalExplainRequest1202(mcp: [
            "method": "ordshap",
            "records": [["features": [1.0, 2.0, 3.0]]],
            "budget": 24,
        ])
        let ordReport = try SurvivalAdditive1202CoreRunner.run(mcpReq)
        #expect(ordReport.ordShap.count == 3)
        #expect((ordReport.ordShapEfficiencyError ?? 1.0) < 1e-12)
        #expect((ordReport.ordShapLagSensitivity ?? 0.0) > 0.0)
    }
}
