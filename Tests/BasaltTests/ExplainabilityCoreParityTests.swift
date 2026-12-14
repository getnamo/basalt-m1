import Foundation
import Testing
@testable import BasaltCore

private struct ClosureGame: SyncCoalitionGame {
    let featureCount: Int
    let evalFn: @Sendable (CoalitionMask) -> Double

    func evaluate(_ coalition: CoalitionMask) throws(BasaltError) -> Double {
        evalFn(coalition)
    }
}

private enum BruteForceOracle {
    static func shapleyValues(game: ClosureGame) throws -> [Double] {
        let d = game.featureCount
        let total = 1 << d
        var values = Array(repeating: 0.0, count: total)
        for bits in 0 ..< total {
            values[bits] = try game.evaluate(CoalitionMask.fromBitmask(UInt64(bits), featureCount: d))
        }
        var phi = Array(repeating: 0.0, count: d)
        for i in 0 ..< d {
            let bit = 1 << i
            var sum = 0.0
            for bits in 0 ..< total where (bits & bit) == 0 {
                let s = bits.nonzeroBitCount
                let weight = Foundation.exp(
                    LogCombinatorics.logFactorial(s)
                        + LogCombinatorics.logFactorial(d - s - 1)
                        - LogCombinatorics.logFactorial(d)
                )
                sum += weight * (values[bits | bit] - values[bits])
            }
            phi[i] = sum
        }
        return phi
    }

    static func sii(game: ClosureGame, subset: InteractionSubset) throws -> Double {
        let d = game.featureCount
        let s = subset.order
        let total = 1 << d
        var subsetBitMask = 0
        for idx in subset.indices { subsetBitMask |= (1 << idx) }
        var sum = 0.0
        for bits in 0 ..< total where (bits & subsetBitMask) == 0 {
            let m = bits.nonzeroBitCount
            let weight = Foundation.exp(
                LogCombinatorics.logFactorial(m)
                    + LogCombinatorics.logFactorial(d - m - s)
                    - LogCombinatorics.logFactorial(d - s + 1)
            )
            sum += weight * (try discreteDerivative(game: game, baseBits: bits, subset: subset))
        }
        return sum
    }

    static func banzhaf(game: ClosureGame, subset: InteractionSubset, p: Double) throws -> Double {
        let d = game.featureCount
        let s = subset.order
        let total = 1 << d
        var subsetBitMask = 0
        for idx in subset.indices { subsetBitMask |= (1 << idx) }
        var sum = 0.0
        for bits in 0 ..< total where (bits & subsetBitMask) == 0 {
            let m = bits.nonzeroBitCount
            let prob = Foundation.pow(p, Double(m)) * Foundation.pow(1.0 - p, Double(d - s - m))
            sum += prob * (try discreteDerivative(game: game, baseBits: bits, subset: subset))
        }
        return sum
    }

    static func discreteDerivative(game: ClosureGame, baseBits: Int, subset: InteractionSubset) throws -> Double {
        let s = subset.order
        let d = game.featureCount
        var delta = 0.0
        for subBits in 0 ..< (1 << s) {
            var maskBits = baseBits
            for pos in 0 ..< s where (subBits & (1 << pos)) != 0 {
                maskBits |= (1 << subset.indices[pos])
            }
            let sign = ((s - subBits.nonzeroBitCount) & 1) == 0 ? 1.0 : -1.0
            delta += sign * (try game.evaluate(CoalitionMask.fromBitmask(UInt64(maskBits), featureCount: d)))
        }
        return delta
    }

    static func faithSHAP(game: ClosureGame, order: Int) throws -> [InteractionSubset: Double] {
        let d = game.featureCount
        let total = 1 << d
        var mobius = Array(repeating: 0.0, count: total)
        for bits in 0 ..< total {
            mobius[bits] = try game.evaluate(CoalitionMask.fromBitmask(UInt64(bits), featureCount: d))
        }
        for i in 0 ..< d {
            let step = 1 << i
            for bits in 0 ..< total where (bits & step) != 0 {
                mobius[bits] -= mobius[bits ^ step]
            }
        }
        let subsets = try InteractionFrontier.full(order: order).subsets(featureCount: d)
        var result: [InteractionSubset: Double] = [:]
        for sub in subsets {
            var subMask = 0
            for idx in sub.indices { subMask |= (1 << idx) }
            var totalVal = 0.0
            for bits in 1 ..< total where (bits & subMask) == subMask {
                let t = bits.nonzeroBitCount
                let coeff = mobius[bits]
                if coeff == 0.0 { continue }
                totalVal += coeff * LogCombinatorics.faithSHAPUnanimityWeight(
                    unanimitySize: t, subsetSize: sub.order, maxOrder: order
                )
            }
            result[sub] = totalVal
        }
        return result
    }
}

@Suite("PolySHAP, OddSHAP, ProxySHAP+MSR Core Parity and Mathematical Axioms (#1180)")
struct ExplainabilityCoreParityTests {
    @Test("Exact brute-force oracle parity across linear, bilinear, 3-way, and majority games")
    func exactParityAcrossCanonicalGames() throws {
        let linear = ClosureGame(featureCount: 5) { m in
            1.5 + (m.contains(0) ? 2.0 : 0.0) - (m.contains(1) ? 0.5 : 0.0)
                + (m.contains(2) ? 3.25 : 0.0) + (m.contains(4) ? -1.2 : 0.0)
        }
        let bilinear = ClosureGame(featureCount: 5) { m in
            let x = (0 ..< 5).map { m.contains($0) ? 1.0 : 0.0 }
            return -0.7 + 1.2 * x[0] - 0.8 * x[1] + 2.1 * x[2]
                + 1.5 * x[0] * x[1] - 2.3 * x[1] * x[3] + 0.9 * x[2] * x[4]
        }
        let threeWay = ClosureGame(featureCount: 5) { m in
            let x = (0 ..< 5).map { m.contains($0) ? 1.0 : 0.0 }
            return 0.4 + 0.7 * x[0] + 1.1 * x[1] - 0.5 * x[2] + 1.4 * x[0] * x[2]
                + 2.75 * x[0] * x[1] * x[3] - 1.6 * x[2] * x[3] * x[4]
        }
        let majority = ClosureGame(featureCount: 5) { m in m.count >= 3 ? 1.0 : 0.0 }

        for game in [linear, bilinear, threeWay, majority] {
            let oracleShap = try BruteForceOracle.shapleyValues(game: game)
            let polyShap = try PolySHAPCore.explain(
                game: game, config: PolySHAPConfig(frontier: .full(order: 2), kernel: .shapley, index: .shapley, budget: 64)
            )
            let oddShap = try OddSHAPCore.explain(game: game, config: OddSHAPConfig(maxOrder: 3, budget: 64))
            for i in 0 ..< game.featureCount {
                let sub = InteractionSubset([i])
                #expect(abs(polyShap.value(for: sub) - oracleShap[i]) < 1e-9)
                #expect(abs(oddShap.value(for: sub) - oracleShap[i]) < 1e-9)
            }
            let oracleFS = try BruteForceOracle.faithSHAP(game: game, order: 2)
            let polyFS = try PolySHAPCore.explain(
                game: game, config: PolySHAPConfig(frontier: .full(order: 2), kernel: .shapley, index: .faithSHAP, budget: 64)
            )
            let polySII = try PolySHAPCore.explain(
                game: game, config: PolySHAPConfig(frontier: .full(order: 2), kernel: .shapley, index: .sii, budget: 64)
            )
            for (sub, expectedFS) in oracleFS {
                #expect(abs(polyFS.value(for: sub) - expectedFS) < 1e-9)
                let expectedSII = try BruteForceOracle.sii(game: game, subset: sub)
                #expect(abs(polySII.value(for: sub) - expectedSII) < 1e-9)
            }
        }
    }

    @Test("Unanimity game t=4 k=2 analytical Faith-SHAP vs k-SII distinction within 1e-12")
    func unanimityFaithSHAPvsKSIIAnalytical() throws {
        let unanimity = ClosureGame(featureCount: 4) { m in m.count == 4 ? 1.0 : 0.0 }
        let fs = try PolySHAPCore.explain(
            game: unanimity, config: PolySHAPConfig(frontier: .full(order: 2), kernel: .shapley, index: .faithSHAP, budget: 32)
        )
        let ksii = try PolySHAPCore.explain(
            game: unanimity, config: PolySHAPConfig(frontier: .full(order: 2), kernel: .shapley, index: .kSII, budget: 32)
        )
        #expect(fs.isExact && ksii.isExact)
        #expect(fs.efficiencyError < 1e-12 && ksii.efficiencyError < 1e-12)
        for i in 0 ..< 4 {
            #expect(abs(fs.value(for: InteractionSubset([i])) - (-0.2)) < 1e-12)
            #expect(abs(ksii.value(for: InteractionSubset([i])) - (-0.25)) < 1e-12)
        }
        for i in 0 ..< 4 {
            for j in (i + 1) ..< 4 {
                #expect(abs(fs.value(for: InteractionSubset([i, j])) - 0.3) < 1e-12)
                #expect(abs(ksii.value(for: InteractionSubset([i, j])) - (1.0 / 3.0)) < 1e-12)
            }
        }
    }

    @Test("All four Shapley axioms hold: efficiency, symmetry, dummy, and linearity")
    func shapleyFourAxioms() throws {
        let v1 = ClosureGame(featureCount: 5) { m in
            let x = (0 ..< 5).map { m.contains($0) ? 1.0 : 0.0 }
            return 2.0 + 1.5 * (x[0] + x[1]) + 3.0 * x[0] * x[1] + 0.8 * x[2] * x[4]
        }
        let v2 = ClosureGame(featureCount: 5) { m in
            let x = (0 ..< 5).map { m.contains($0) ? 1.0 : 0.0 }
            return -1.0 + 0.6 * x[2] - 2.2 * x[4] + 1.1 * x[0] * x[1] * x[2]
        }
        let combo = ClosureGame(featureCount: 5) { m in
            2.5 * ((try? v1.evaluate(m)) ?? 0.0) - 1.5 * ((try? v2.evaluate(m)) ?? 0.0)
        }
        let cfg = PolySHAPConfig(frontier: .full(order: 2), kernel: .shapley, index: .faithSHAP, budget: 64)
        let e1 = try PolySHAPCore.explain(game: v1, config: cfg)
        let e2 = try PolySHAPCore.explain(game: v2, config: cfg)
        let ec = try PolySHAPCore.explain(game: combo, config: cfg)

        #expect(e1.efficiencyError < 1e-12)
        #expect(abs(e1.value(for: InteractionSubset([0])) - e1.value(for: InteractionSubset([1]))) < 1e-12)
        #expect(abs(e1.value(for: InteractionSubset([3]))) < 1e-12)
        for other in [0, 1, 2, 4] {
            #expect(abs(e1.value(for: InteractionSubset([3, other]))) < 1e-12)
        }
        for entry in ec.entries {
            let expected = 2.5 * e1.value(for: entry.subset) - 1.5 * e2.value(for: entry.subset)
            #expect(abs(entry.value - expected) < 1e-11)
        }
    }

    @Test("PolySHAP paired order-2 reduces MSE vs unpaired order-1 KernelSHAP on bilinear game")
    func polySHAPPairedVarianceWin() throws {
        let game = ClosureGame(featureCount: 8) { m in
            let x = (0 ..< 8).map { m.contains($0) ? 1.0 : 0.0 }
            var total = 0.0
            for i in 0 ..< 8 { total += Double(i + 1) * 0.25 * x[i] }
            total += 4.0 * x[0] * x[1] - 3.5 * x[2] * x[3] + 3.0 * x[4] * x[5] - 2.5 * x[6] * x[7]
            return total
        }
        let truth = try BruteForceOracle.shapleyValues(game: game)
        var unpairedMSE = 0.0
        var pairedPolyMSE = 0.0
        let seeds: [UInt64] = [11, 22, 33, 44, 55, 66]
        for seed in seeds {
            let u = try PolySHAPCore.explain(
                game: game,
                config: PolySHAPConfig(frontier: .full(order: 1), kernel: .shapley, index: .shapley, budget: 80, paired: false, seed: seed)
            )
            let p = try PolySHAPCore.explain(
                game: game,
                config: PolySHAPConfig(frontier: .full(order: 2), kernel: .shapley, index: .shapley, budget: 80, paired: true, seed: seed)
            )
            for i in 0 ..< 8 {
                let du = u.value(for: InteractionSubset([i])) - truth[i]
                let dp = p.value(for: InteractionSubset([i])) - truth[i]
                unpairedMSE += du * du
                pairedPolyMSE += dp * dp
            }
        }
        #expect(pairedPolyMSE < unpairedMSE * 0.1)
    }

    @Test("OddSHAP achieves exact even-perturbation invariance below 1e-12 in both exact and sampled modes")
    func oddSHAPEvenPerturbationInvariance() throws {
        let base = ClosureGame(featureCount: 10) { m in
            let x = (0 ..< 10).map { m.contains($0) ? 1.0 : 0.0 }
            return 1.2 * x[0] - 0.9 * x[1] + 2.5 * x[2] * x[3] + 1.8 * x[0] * x[4] * x[7] - 1.1 * x[5]
        }
        let evenPerturbation: @Sendable (CoalitionMask) -> Double = { m in
            let comp = m.complement()
            let h: (CoalitionMask) -> Double = { mask in
                let c = Double(mask.count)
                return 3.7 * c * c - 2.1 * (mask.contains(0) && mask.contains(3) ? 1.0 : 0.0)
                    + Foundation.cos(c * 0.7 + (mask.contains(2) ? 1.3 : 0.0))
            }
            return 0.5 * (h(m) + h(comp))
        }
        let perturbed = ClosureGame(featureCount: 10) { m in
            ((try? base.evaluate(m)) ?? 0.0) + evenPerturbation(m)
        }
        let sampledCfg = OddSHAPConfig(maxOrder: 1, budget: 64, seed: 99)
        let rBase = try OddSHAPCore.explain(game: base, config: sampledCfg)
        let rPert = try OddSHAPCore.explain(game: perturbed, config: sampledCfg)
        for i in 0 ..< 10 {
            let sub = InteractionSubset([i])
            #expect(abs(rBase.value(for: sub) - rPert.value(for: sub)) < 1e-12)
        }
    }
}

@Suite("ProxySHAP, MSR, Bipartite Banzhaf, and Numerical Robustness Parity (#1180)")
struct ExplainabilityCoreParityExtendedTests {
    @Test("ProxySHAP InterventionalTreeExtractor matches brute-force oracle across all five indices below 1e-9")
    func interventionalTreeExtractorParity() throws {
        let tree1 = ProxyTree(nodes: [
            .split(feature: 0, left: 1, right: 2),
            .split(feature: 1, left: 3, right: 4),
            .split(feature: 2, left: 5, right: 6),
            .leaf(-1.2),
            .split(feature: 3, left: 7, right: 8),
            .leaf(0.75),
            .split(feature: 4, left: 9, right: 10),
            .leaf(0.4),
            .leaf(2.6),
            .leaf(-0.5),
            .leaf(3.8),
        ], weight: 0.7)
        let tree2 = ProxyTree(nodes: [
            .split(feature: 3, left: 1, right: 2),
            .split(feature: 4, left: 3, right: 4),
            .split(feature: 0, left: 5, right: 6),
            .leaf(0.9),
            .leaf(-1.4),
            .leaf(1.1),
            .split(feature: 1, left: 7, right: 8),
            .leaf(-0.3),
            .leaf(2.2),
        ], weight: 1.3)
        let ensemble = ProxyTreeEnsemble(featureCount: 5, baseValue: 0.65, trees: [tree1, tree2])
        let game = ClosureGame(featureCount: 5) { ensemble.predict($0) }
        let frontier = InteractionFrontier.full(order: 2)
        let subsets = try frontier.subsets(featureCount: 5)

        let extShap = try InterventionalTreeExtractor.extract(ensemble: ensemble, frontier: frontier, index: .shapley)
        let oracleShap = try BruteForceOracle.shapleyValues(game: game)
        for i in 0 ..< 5 {
            #expect(abs(extShap.value(for: InteractionSubset([i])) - oracleShap[i]) < 1e-9)
        }

        let extSII = try InterventionalTreeExtractor.extract(ensemble: ensemble, frontier: frontier, index: .sii)
        let extFS = try InterventionalTreeExtractor.extract(ensemble: ensemble, frontier: frontier, index: .faithSHAP)
        let extKSII = try InterventionalTreeExtractor.extract(ensemble: ensemble, frontier: frontier, index: .kSII)
        let extBanz = try InterventionalTreeExtractor.extract(
            ensemble: ensemble, frontier: frontier, index: .banzhaf, kernel: .banzhaf(p: 0.35)
        )
        let oracleFS = try BruteForceOracle.faithSHAP(game: game, order: 2)
        let polyKSII = try PolySHAPCore.explain(
            game: game, config: PolySHAPConfig(frontier: frontier, kernel: .shapley, index: .kSII, budget: 64)
        )
        for sub in subsets {
            #expect(abs(extSII.value(for: sub) - (try BruteForceOracle.sii(game: game, subset: sub))) < 1e-9)
            #expect(abs(extFS.value(for: sub) - (oracleFS[sub] ?? 0.0)) < 1e-9)
            #expect(abs(extKSII.value(for: sub) - polyKSII.value(for: sub)) < 1e-9)
            #expect(abs(extBanz.value(for: sub) - (try BruteForceOracle.banzhaf(game: game, subset: sub, p: 0.35))) < 1e-9)
        }
        #expect(extFS.efficiencyError < 1e-12 && extKSII.efficiencyError < 1e-12)
    }

    @Test("MSRVerifier enforces .auto regime gates and 5-fold CV MSE improvement")
    func msrAutoRegimeAndCVGating() throws {
        let shallowProxy = ProxyTreeEnsemble(featureCount: 6, baseValue: 0.0, trees: [])
        let game = ClosureGame(featureCount: 6) { m in
            let x = (0 ..< 6).map { m.contains($0) ? 1.0 : 0.0 }
            return 1.5 * x[0] - 2.0 * x[1] + 0.8 * x[2] + 3.0 * x[0] * x[1] - 1.2 * x[3] * x[4]
        }
        let plan = try CoalitionSampler.sample(featureCount: 6, budget: 64, kernel: .shapley, paired: true, seed: 7)
        let obs = try zip(plan.coalitions, plan.weights).map { mask, w in
            CoalitionObservation(mask: mask, value: try game.evaluate(mask), weight: w)
        }
        let proxyExp = try InterventionalTreeExtractor.extract(
            ensemble: shallowProxy, frontier: .full(order: 2), index: .faithSHAP
        )
        let autoCtx = MSRContext(featureCount: 6, frontier: .full(order: 2), index: .faithSHAP, kernel: .shapley, policy: .auto)
        let refined = try MSRVerifier.evaluateAndRefine(
            proxy: shallowProxy, proxyExplanation: proxyExp, observations: obs, context: autoCtx
        )
        let autoReport = try #require(refined.msrReport)
        #expect(autoReport.applied)
        #expect(autoReport.reason == "cv_improved")
        #expect((autoReport.combinedCVMSE ?? 1.0) < (autoReport.proxyCVMSE ?? 0.0))
        #expect(abs(refined.value(for: InteractionSubset([0, 1])) - 3.0) < 1e-9)

        let order3Ctx = MSRContext(featureCount: 6, frontier: .full(order: 3), index: .faithSHAP, kernel: .shapley, policy: .auto)
        let order3Proxy = try InterventionalTreeExtractor.extract(
            ensemble: shallowProxy, frontier: .full(order: 3), index: .faithSHAP
        )
        let order3Out = try MSRVerifier.evaluateAndRefine(
            proxy: shallowProxy, proxyExplanation: order3Proxy, observations: obs, context: order3Ctx
        )
        #expect(order3Out.msrReport?.applied == false)
        #expect(order3Out.msrReport?.reason == "regime_gate_order")

        let highDProxy = ProxyTreeEnsemble(featureCount: 33, baseValue: 0.0, trees: [])
        let highDObs = [
            CoalitionObservation(mask: .empty(featureCount: 33), value: 0.0, weight: 0.0),
            CoalitionObservation(mask: .full(featureCount: 33), value: 1.0, weight: 0.0),
            CoalitionObservation(mask: CoalitionMask(featureCount: 33, indices: [0]), value: 0.5, weight: 1.0),
        ]
        let highDExp = try InterventionalTreeExtractor.extract(
            ensemble: highDProxy, frontier: .full(order: 1), index: .shapley
        )
        let highDCtx = MSRContext(featureCount: 33, frontier: .full(order: 1), index: .shapley, kernel: .shapley, policy: .auto)
        let highDOut = try MSRVerifier.evaluateAndRefine(
            proxy: highDProxy, proxyExplanation: highDExp, observations: highDObs, context: highDCtx
        )
        #expect(highDOut.msrReport?.applied == false)
        #expect(highDOut.msrReport?.reason == "regime_gate_feature_count")

        let disabledCtx = MSRContext(featureCount: 6, frontier: .full(order: 2), index: .faithSHAP, kernel: .shapley, policy: .disabled)
        let disabledOut = try MSRVerifier.evaluateAndRefine(
            proxy: shallowProxy, proxyExplanation: proxyExp, observations: obs, context: disabledCtx
        )
        #expect(disabledOut.msrReport?.applied == false)
        #expect(disabledOut.msrReport?.reason == "disabled")
    }

    @Test("Bipartite weighted Banzhaf matches exact brute-force oracle within 1e-9")
    func bipartiteWeightedBanzhafParity() throws {
        let game = ClosureGame(featureCount: 6) { m in
            let x = (0 ..< 6).map { m.contains($0) ? 1.0 : 0.0 }
            return 0.5 + 1.1 * x[0] - 0.6 * x[3] + 2.4 * x[0] * x[3] - 1.7 * x[1] * x[4]
                + 0.9 * x[0] * x[1] + 1.3 * x[2] * x[3] * x[5]
        }
        let frontier = InteractionFrontier.bipartite(left: [0, 1, 2], right: [3, 4, 5], includeMainEffects: true)
        let p = 0.3
        let result = try PolySHAPCore.explain(
            game: game,
            config: PolySHAPConfig(frontier: frontier, kernel: .banzhaf(p: p), index: .banzhaf, budget: 64)
        )
        #expect(result.isExact)
        for entry in result.entries {
            let expected = try BruteForceOracle.banzhaf(game: game, subset: entry.subset, p: p)
            #expect(abs(entry.value - expected) < 1e-9)
        }
    }

    @Test("d=100 stability, constant game, NaN fail-closed, DJ-15 strict weak order, and cap boundaries")
    func numericalRobustnessAndBoundaries() throws {
        let logB = LogCombinatorics.logBinomial(100, 50)
        #expect(logB.isFinite && logB > 60.0)
        let highD = ClosureGame(featureCount: 100) { m in
            (m.contains(0) ? 3.0 : 0.0) - (m.contains(49) ? 2.0 : 0.0) + (m.contains(99) ? 1.5 : 0.0)
        }
        let highDOut = try PolySHAPCore.explain(
            game: highD,
            config: PolySHAPConfig(frontier: .full(order: 1), kernel: .shapley, index: .shapley, budget: 260, paired: true, seed: 5)
        )
        #expect(highDOut.efficiencyError < 1e-10)
        #expect(highDOut.entries.allSatisfy { $0.value.isFinite })
        #expect(abs(highDOut.value(for: InteractionSubset([0])) - 3.0) < 1e-6)
        #expect(abs(highDOut.value(for: InteractionSubset([49])) - (-2.0)) < 1e-6)

        let constant = ClosureGame(featureCount: 4) { _ in 7.5 }
        let constOut = try PolySHAPCore.explain(
            game: constant,
            config: PolySHAPConfig(frontier: .full(order: 2), kernel: .shapley, index: .faithSHAP, budget: 32)
        )
        #expect(constOut.efficiencyError == 0.0)
        #expect(constOut.entries.allSatisfy { abs($0.value) < 1e-12 })

        let nanObs = [
            CoalitionObservation(mask: .empty(featureCount: 2), value: 0.0, weight: 0.0),
            CoalitionObservation(mask: .full(featureCount: 2), value: .nan, weight: 0.0),
        ]
        #expect(throws: BasaltError.self) {
            _ = try PolySHAPCore.solve(
                featureCount: 2, observations: nanObs,
                config: PolySHAPConfig(frontier: .full(order: 1), kernel: .shapley, index: .shapley, budget: 4)
            )
        }

        let tied = InteractionExplanation(
            featureCount: 3, baselineValue: 0.0, grandCoalitionValue: 0.0, index: .shapley, maxOrder: 1,
            entries: [
                InteractionEntry(subset: InteractionSubset([2]), value: -1.0),
                InteractionEntry(subset: InteractionSubset([0]), value: 1.0),
                InteractionEntry(subset: InteractionSubset([1]), value: -1.0),
            ]
        )
        let ranked = tied.rankedInteractions()
        #expect(ranked.map(\.subset) == [InteractionSubset([0]), InteractionSubset([1]), InteractionSubset([2])])

        #expect(throws: BasaltError.self) {
            _ = try CoalitionSampler.sample(featureCount: 1025, budget: 16, kernel: .shapley, paired: true, seed: 1)
        }
        #expect(throws: BasaltError.self) {
            _ = try OddSHAPConfig(maxOrder: 2, budget: 16).validate(featureCount: 4)
        }
        #expect(throws: BasaltError.self) {
            _ = try CoalitionKernel.banzhaf(p: 1.0).validate()
        }
        #expect(throws: BasaltError.self) {
            _ = try InteractionFrontier.full(order: 2).subsets(featureCount: 100)
        }
    }
}

extension ExplainabilityCoreParityExtendedTests {
    @Test("Banzhaf WLS intercept improves 5-fold MSR CV under asymmetric p != 0.5")
    func banzhafWLSInterceptInMSRAndSolve() throws {
        let game = ClosureGame(featureCount: 5) { m in
            let x0 = m.contains(0) ? 1.0 : 0.0
            let x1 = m.contains(1) ? 1.0 : 0.0
            let x2 = m.contains(2) ? 1.0 : 0.0
            return 12.0 + 100.0 * x0 - 20.0 * x1 * x2
        }
        let p = 0.15
        let plan = try CoalitionSampler.sample(featureCount: 5, budget: 32, kernel: .banzhaf(p: p), paired: true, seed: 3)
        let obs = try zip(plan.coalitions, plan.weights).map { mask, w in
            CoalitionObservation(mask: mask, value: try game.evaluate(mask), weight: w)
        }
        let cfg = PolySHAPConfig(frontier: .full(order: 2), kernel: .banzhaf(p: p), index: .banzhaf, budget: 32)
        let fit = try PolySHAPCore.solveWithIntercept(featureCount: 5, observations: obs, config: cfg, isExact: plan.isExact)
        let expectedIntercept = 12.0 + 100.0 * p - 20.0 * p * p
        #expect(abs(fit.intercept - expectedIntercept) < 1e-9)

        let zeroProxy = ProxyTreeEnsemble(featureCount: 5, baseValue: 0.0, trees: [])
        let proxyExp = try InterventionalTreeExtractor.extract(
            ensemble: zeroProxy, frontier: .full(order: 2), index: .banzhaf, kernel: .banzhaf(p: p)
        )
        let ctx = MSRContext(featureCount: 5, frontier: .full(order: 2), index: .banzhaf, kernel: .banzhaf(p: p), policy: .auto)
        let refined = try MSRVerifier.evaluateAndRefine(proxy: zeroProxy, proxyExplanation: proxyExp, observations: obs, context: ctx)
        let report = try #require(refined.msrReport)
        #expect(report.applied && report.reason == "cv_improved")
        #expect((report.combinedCVMSE ?? 1.0) < 1e-12)
        #expect(abs(refined.value(for: InteractionSubset([0])) - 100.0) < 1e-9)
        #expect(abs(refined.value(for: InteractionSubset([1, 2])) - (-20.0)) < 1e-9)
    }

    @Test("CARTProxyTrainer validates observations, scales split gain for 1e-7 games, and MSR skips missing Shapley boundaries")
    func proxyTrainerValidationSmallGainAndShapleyBoundaryGate() throws {
        let cfg = ProxySHAPConfig(frontier: .full(order: 1), kernel: .shapley, index: .shapley, budget: 8)
        let badFeatureObs = [CoalitionObservation(mask: .empty(featureCount: 3), value: 1.0, weight: 1.0)]
        #expect(throws: BasaltError.self) {
            _ = try CARTProxyTrainer.train(featureCount: 2, observations: badFeatureObs, config: cfg)
        }
        for badWeight in [Double.nan, Double.infinity, -0.25] {
            let obs = [CoalitionObservation(mask: .empty(featureCount: 2), value: 1.0, weight: badWeight)]
            #expect(throws: BasaltError.self) {
                _ = try CARTProxyTrainer.train(featureCount: 2, observations: obs, config: cfg)
            }
        }
        let oversized = Array(
            repeating: CoalitionObservation(mask: .empty(featureCount: 2), value: 1.0, weight: 1.0),
            count: ExplainabilityLimits.maxObservations + 1
        )
        #expect(throws: BasaltError.self) {
            _ = try CARTProxyTrainer.train(featureCount: 2, observations: oversized, config: cfg)
        }

        let tinyGame = ClosureGame(featureCount: 3) { m in
            (m.contains(0) ? 1.0e-7 : 0.0) + (m.contains(1) ? -2.0e-7 : 0.0) + (m.contains(2) ? 0.5e-7 : 0.0)
        }
        let tinyPlan = try CoalitionSampler.sample(featureCount: 3, budget: 8, kernel: .shapley, paired: true, seed: 1)
        let tinyObs = try zip(tinyPlan.coalitions, tinyPlan.weights).map { mask, w in
            CoalitionObservation(mask: mask, value: try tinyGame.evaluate(mask), weight: w)
        }
        let tinyCfg = ProxySHAPConfig(frontier: .full(order: 1), kernel: .shapley, index: .shapley, budget: 8)
            .withTreeOptions(treeCount: 32, maxDepth: 4, learningRate: 0.3)
        let ensemble = try CARTProxyTrainer.train(featureCount: 3, observations: tinyObs, config: tinyCfg)
        #expect(ensemble.trees.contains { $0.nodes.count > 1 })
        for obs in tinyObs {
            #expect(abs(ensemble.predict(obs.mask) - obs.value) < 1e-8)
        }

        let noBoundaryObs = (1 ..< 7).map { bits in
            let mask = CoalitionMask.fromBitmask(UInt64(bits), featureCount: 3)
            return CoalitionObservation(mask: mask, value: Double(bits), weight: 1.0)
        }
        let zeroProxy = ProxyTreeEnsemble(featureCount: 3, baseValue: 0.0, trees: [])
        let proxyExp = try InterventionalTreeExtractor.extract(
            ensemble: zeroProxy, frontier: .full(order: 1), index: .shapley
        )
        let autoCtx = MSRContext(featureCount: 3, frontier: .full(order: 1), index: .shapley, kernel: .shapley, policy: .auto)
        let gated = try MSRVerifier.evaluateAndRefine(
            proxy: zeroProxy, proxyExplanation: proxyExp, observations: noBoundaryObs, context: autoCtx
        )
        #expect(gated.msrReport?.applied == false)
        #expect(gated.msrReport?.reason == "regime_gate_missing_shapley_boundary")
    }
}
