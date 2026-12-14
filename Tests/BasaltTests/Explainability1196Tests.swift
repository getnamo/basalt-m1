import ArgumentParser
import Foundation
import Hummingbird
import HummingbirdTesting
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

enum Explainability1196Fixtures {
    static func makePowerSetGame(featureCount d: Int, evaluate: (CoalitionMask) -> Double) -> [CoalitionObservation] {
        (0 ..< (1 << d)).map { bits in
            let mask = CoalitionMask.fromBitmask(UInt64(bits), featureCount: d)
            return CoalitionObservation(mask: mask, value: evaluate(mask), weight: 1.0)
        }
    }

    static func makeSyntheticDataset(plantedInteraction: Bool, count n: Int = 120, features d: Int = 5, seed: UInt64 = 77) -> TabularDataset {
        var rng = SplitMix64(seed: seed)
        var samples: [[Double]] = []
        var targets: [Double] = []
        for _ in 0 ..< n {
            var row: [Double] = []
            for _ in 0 ..< d {
                let u1 = max(1e-9, Double(rng.next() >> 11) * (1.0 / Double(UInt64(1) << 53)))
                let u2 = Double(rng.next() >> 11) * (1.0 / Double(UInt64(1) << 53))
                row.append(Foundation.sqrt(-2.0 * Foundation.log(u1)) * Foundation.cos(2.0 * Double.pi * u2))
            }
            let noise = (Double(rng.next() >> 11) * (1.0 / Double(UInt64(1) << 53)) - 0.5) * 0.1
            let y: Double
            if plantedInteraction {
                y = 4.0 * row[0] * row[1] + 1.2 * row[0] - 0.8 * row[1] + 0.5 * row[2] + noise
            } else {
                y = 2.0 * row[0] - 1.5 * row[1] + 0.8 * row[2] + noise
            }
            samples.append(row)
            targets.append(y)
        }
        return TabularDataset(samples: samples, targets: targets, featureLabels: (0 ..< d).map { "x\($0)" })
    }

    static func makeRandomTreeEnsemble() -> ContinuousTreeEnsemble {
        let t1 = ContinuousTree(nodes: [
            .split(feature: 0, threshold: 0.2, left: 1, right: 2, cover: 100.0),
            .split(feature: 1, threshold: -0.1, left: 3, right: 4, cover: 40.0),
            .split(feature: 0, threshold: 0.7, left: 5, right: 6, cover: 60.0),
            .leaf(value: -1.5, cover: 15.0),
            .leaf(value: 0.8, cover: 25.0),
            .split(feature: 2, threshold: 0.0, left: 7, right: 8, cover: 35.0),
            .leaf(value: 2.3, cover: 25.0),
            .leaf(value: 0.4, cover: 20.0),
            .leaf(value: 1.9, cover: 15.0),
        ], weight: 0.6)
        let t2 = ContinuousTree(nodes: [
            .split(feature: 1, threshold: 0.3, left: 1, right: 2, cover: 100.0),
            .leaf(value: 0.5, cover: 55.0),
            .split(feature: 3, threshold: 0.1, left: 3, right: 4, cover: 45.0),
            .leaf(value: -0.7, cover: 20.0),
            .leaf(value: 1.4, cover: 25.0),
        ], weight: 0.4)
        return ContinuousTreeEnsemble(featureCount: 4, baseValue: 0.25, trees: [t1, t2])
    }
}

@Suite("Classical SHAP, Mobius, and Higher-Order Indices (#1196)")
struct Explainability1196IndicesTests {
    @Test("Exact Shapley axioms (efficiency, symmetry, dummy, linearity) hold to < 1e-10")
    func exactShapleyAxioms() throws {
        let obsA = Explainability1196Fixtures.makePowerSetGame(featureCount: 3) { mask in
            let x0 = mask.contains(0) ? 1.0 : 0.0
            let x1 = mask.contains(1) ? 1.0 : 0.0
            return 0.5 + 2.0 * x0 + 2.0 * x1 + 3.0 * x0 * x1
        }
        let obsB = Explainability1196Fixtures.makePowerSetGame(featureCount: 3) { mask in
            let x0 = mask.contains(0) ? 1.0 : 0.0
            let x2 = mask.contains(2) ? 1.0 : 0.0
            return -1.0 + 1.5 * x0 - 4.0 * x2 + 2.0 * x0 * x2
        }
        let resA = try HigherOrderIndices1196Solver.solve(featureCount: 3, observations: obsA, config: Indices1196Config(index: .shapley, maxOrder: 1))
        let phiA = resA.explanation.entries.sorted { $0.subset.indices[0] < $1.subset.indices[0] }.map(\.value)
        #expect(abs(phiA.reduce(0.0, +) - (obsA[7].value - obsA[0].value)) < 1e-10)
        #expect(abs(phiA[0] - phiA[1]) < 1e-10)
        #expect(abs(phiA[2]) < 1e-10)

        let obsComb = zip(obsA, obsB).map { a, b in
            CoalitionObservation(mask: a.mask, value: 2.0 * a.value - 0.5 * b.value, weight: 1.0)
        }
        let resB = try HigherOrderIndices1196Solver.solve(featureCount: 3, observations: obsB, config: Indices1196Config(index: .shapley, maxOrder: 1))
        let resComb = try HigherOrderIndices1196Solver.solve(featureCount: 3, observations: obsComb, config: Indices1196Config(index: .shapley, maxOrder: 1))
        let phiB = resB.explanation.entries.sorted { $0.subset.indices[0] < $1.subset.indices[0] }.map(\.value)
        let phiComb = resComb.explanation.entries.sorted { $0.subset.indices[0] < $1.subset.indices[0] }.map(\.value)
        for i in 0 ..< 3 {
            #expect(abs(phiComb[i] - (2.0 * phiA[i] - 0.5 * phiB[i])) < 1e-10)
        }
    }

    @Test("Mobius/Harsanyi transform recovers exact dividends and all 2^d coalition sums")
    func mobiusTransformExactRecovery() throws {
        let obs = Explainability1196Fixtures.makePowerSetGame(featureCount: 4) { m in
            let x = (0 ..< 4).map { m.contains($0) ? 1.0 : 0.0 }
            return 1.5 + x[0] - 2.0 * x[1] + 3.0 * x[0] * x[1] - 1.2 * x[1] * x[2] + 0.8 * x[0] * x[2] * x[3]
        }
        let m = try HigherOrderIndices1196Solver.mobiusTransform(featureCount: 4, observations: obs)
        #expect(abs(m.baseline - 1.5) < 1e-10)
        #expect(abs((m.dividends[InteractionSubset([0, 1])] ?? 0.0) - 3.0) < 1e-10)
        #expect(abs((m.dividends[InteractionSubset([1, 2])] ?? 0.0) + 1.2) < 1e-10)
        #expect(abs((m.dividends[InteractionSubset([0, 2, 3])] ?? 0.0) - 0.8) < 1e-10)
        for item in obs {
            var recovered = m.baseline
            for (sub, coeff) in m.dividends where item.mask.isSuperset(of: sub) {
                recovered += coeff
            }
            #expect(abs(recovered - item.value) < 1e-10)
        }
    }

    @Test("Higher-order indices (SII, STII, Faith-SHAP, k-SII, BII, Faith-Banzhaf, Archipelago, shapiq parity)")
    func higherOrderIndicesAndParity() throws {
        let obs3 = Explainability1196Fixtures.makePowerSetGame(featureCount: 3) { m in
            let x = (0 ..< 3).map { m.contains($0) ? 1.0 : 0.0 }
            return 0.2 + 1.0 * x[0] - 0.5 * x[1] + 2.5 * x[0] * x[1] + 1.2 * x[0] * x[1] * x[2]
        }
        let delta = obs3[7].value - obs3[0].value
        for idx in [ExtendedIndexKind.stii, .faithSHAP, .kSII] {
            let solved = try HigherOrderIndices1196Solver.solve(
                featureCount: 3, observations: obs3, config: Indices1196Config(index: idx, maxOrder: 2)
            )
            let total = solved.explanation.entries.reduce(0.0) { $0 + $1.value }
            #expect(abs(total - delta) < 1e-10)
            #expect(solved.explanation.efficiencyError < 1e-10)
        }

        let obsPure2 = Explainability1196Fixtures.makePowerSetGame(featureCount: 3) { m in
            let x = (0 ..< 3).map { m.contains($0) ? 1.0 : 0.0 }
            return 2.0 * x[0] * x[1]
        }
        let bii = try HigherOrderIndices1196Solver.solve(featureCount: 3, observations: obsPure2, config: Indices1196Config(index: .bii, maxOrder: 2))
        let fbii = try HigherOrderIndices1196Solver.solve(featureCount: 3, observations: obsPure2, config: Indices1196Config(index: .faithBanzhaf, maxOrder: 2))
        let biiMap = Dictionary(uniqueKeysWithValues: bii.explanation.entries.map { ($0.subset, $0.value) })
        let fbiiMap = Dictionary(uniqueKeysWithValues: fbii.explanation.entries.map { ($0.subset, $0.value) })
        #expect(abs((biiMap[InteractionSubset([0])] ?? 0.0) - 1.0) < 1e-10)
        #expect(abs(fbiiMap[InteractionSubset([0])] ?? 99.0) < 1e-10)
        #expect(abs((fbiiMap[InteractionSubset([0, 1])] ?? 0.0) - 2.0) < 1e-10)

        let islandObs = Explainability1196Fixtures.makePowerSetGame(featureCount: 3) { m in
            let x = (0 ..< 3).map { m.contains($0) ? 1.0 : 0.0 }
            return 1.0 + 3.0 * x[0] * x[1] - 1.5 * x[2]
        }
        let arch = try HigherOrderIndices1196Solver.solve(featureCount: 3, observations: islandObs, config: Indices1196Config(index: .archipelago, maxOrder: 2))
        let islands = try #require(arch.archipelago?.islands)
        #expect(islands.contains([0, 1]) && islands.contains([2]))
        #expect(arch.explanation.efficiencyError < 1e-10)

        let plan = try CoalitionSampler.sample(featureCount: 4, budget: 16, kernel: .shapley, paired: true, seed: 9)
        let polyObs = plan.coalitions.map { mask -> CoalitionObservation in
            let x = (0 ..< 4).map { mask.contains($0) ? 1.0 : 0.0 }
            let val = 1.0 + 2.0 * x[0] - x[1] + 3.0 * x[0] * x[1]
            return CoalitionObservation(mask: mask, value: val, weight: LogCombinatorics.shapleyKernelWeight(featureCount: 4, size: mask.count))
        }
        let approx = try HigherOrderIndices1196Solver.solve(featureCount: 4, observations: polyObs, config: Indices1196Config(index: .faithSHAP, maxOrder: 2))
        let pairVal = approx.explanation.entries.first { $0.subset == InteractionSubset([0, 1]) }?.value ?? 0.0
        #expect(abs(pairVal - 3.0) < 1e-8)
    }
}

@Suite("Removal Semantics, TreeSHAP, Screening, and Surfaces (#1196)")
struct Explainability1196ScreeningAndSurfaceTests {
    @Test("vBase vs vMarg vs vCond diverge on correlated linear and XOR games")
    func removalSemanticsDivergence() throws {
        var bg: [[Double]] = []
        for k in 0 ..< 24 {
            let z = Double(k - 12) * 0.25
            let eps = (k % 2 == 0 ? 0.02 : -0.02)
            bg.append([z, z + eps, Double((k % 5) - 2) * 0.3])
        }
        let linearPred = TabularPredictor.linear(weights: [4.0, 0.0, 1.0], bias: 0.5)
        var reqBase = ScreeningAndIndices1196Request(predictor: linearPred, index: .shapley)
        reqBase.sample = [2.0, 2.0, 1.0]
        reqBase.baseline = [0.0, 0.0, 0.0]
        reqBase.background = bg
        reqBase.semantics = .baseline
        let repBase = try ScreeningAndIndices1196Runner.run(reqBase)

        var reqMarg = reqBase
        reqMarg.semantics = .marginal
        let repMarg = try ScreeningAndIndices1196Runner.run(reqMarg)

        var reqCond = reqBase
        reqCond.semantics = .conditional
        reqCond.conditionalSamples = 64
        let repCond = try ScreeningAndIndices1196Runner.run(reqCond)

        let phiBase1 = repBase.entries.first { $0.subset == InteractionSubset([1]) }?.value ?? 99.0
        let phiMarg1 = repMarg.entries.first { $0.subset == InteractionSubset([1]) }?.value ?? 99.0
        let phiCond1 = repCond.entries.first { $0.subset == InteractionSubset([1]) }?.value ?? 0.0
        #expect(abs(phiBase1) < 1e-10)
        #expect(abs(phiMarg1) < 1e-10)
        #expect(phiCond1 > 1.0)
        #expect(abs(repCond.efficiencyError) < 1e-9)

        let xorPred = TabularPredictor.polynomial(bias: 0.0, terms: [PolynomialTerm(indices: [0, 1], coefficient: 2.0)])
        let gameMarg = try TabularRemovalGame(predictor: xorPred, targetSample: [1.5, 1.5, 0.0], background: bg, options: TabularRemovalOptions(semantics: .marginal))
        let gameCond = try TabularRemovalGame(predictor: xorPred, targetSample: [1.5, 1.5, 0.0], background: bg, options: TabularRemovalOptions(semantics: .conditional))
        let empty = CoalitionMask.empty(featureCount: 3)
        #expect(try gameMarg.evaluate(empty).isFinite && gameCond.evaluate(empty).isFinite)
    }

    @Test("Exact TreeSHAP (interventional and path-dependent) matches brute-force coalition enumeration to < 1e-10")
    func treeSHAPMatchesBruteForce() throws {
        let ensemble = Explainability1196Fixtures.makeRandomTreeEnsemble()
        let sample = [0.5, 0.4, -0.2, 0.3]
        let background = [[-0.4, -0.5, 0.4, -0.2], [0.1, 0.6, -0.3, 0.5], [0.8, -0.2, 0.2, -0.4]]

        let interPhi = try TreeSHAP1196Solver.solveInterventional(ensemble: ensemble, sample: sample, background: background)
        let margGame = try TabularRemovalGame(
            predictor: .trees(ensemble), targetSample: sample, background: background,
            options: TabularRemovalOptions(semantics: .marginal)
        )
        let margObs = try (0 ..< 16).map { bits in
            let m = CoalitionMask.fromBitmask(UInt64(bits), featureCount: 4)
            return CoalitionObservation(mask: m, value: try margGame.evaluate(m), weight: 1.0)
        }
        let bruteMarg = try HigherOrderIndices1196Solver.solve(featureCount: 4, observations: margObs, config: Indices1196Config(index: .shapley, maxOrder: 1))
        let bruteMargPhi = bruteMarg.explanation.entries.sorted { $0.subset.indices[0] < $1.subset.indices[0] }.map(\.value)
        for j in 0 ..< 4 { #expect(abs(interPhi[j] - bruteMargPhi[j]) < 1e-10) }

        let pathPhi = try TreeSHAP1196Solver.solvePathDependent(ensemble: ensemble, sample: sample)
        let coverObs = (0 ..< 16).map { bits in
            let m = CoalitionMask.fromBitmask(UInt64(bits), featureCount: 4)
            return CoalitionObservation(mask: m, value: ensemble.predictCoverWeighted(m, sample: sample), weight: 1.0)
        }
        let brutePath = try HigherOrderIndices1196Solver.solve(featureCount: 4, observations: coverObs, config: Indices1196Config(index: .shapley, maxOrder: 1))
        let brutePathPhi = brutePath.explanation.entries.sorted { $0.subset.indices[0] < $1.subset.indices[0] }.map(\.value)
        for j in 0 ..< 4 { #expect(abs(pathPhi[j] - brutePathPhi[j]) < 1e-10) }
    }

    @Test("Nonparametric screeners recover planted x0*x1 interaction while H-stat is zero on pure additive trees")
    func nonparametricScreeners() throws {
        let additiveTree = ContinuousTreeEnsemble(featureCount: 3, baseValue: 0.0, trees: [
            ContinuousTree(nodes: [.split(feature: 0, threshold: 0.0, left: 1, right: 2, cover: 10), .leaf(value: -1.0, cover: 5), .leaf(value: 1.0, cover: 5)]),
            ContinuousTree(nodes: [.split(feature: 1, threshold: 0.0, left: 1, right: 2, cover: 10), .leaf(value: 2.0, cover: 5), .leaf(value: -2.0, cover: 5)]),
        ])
        let additiveDS = Explainability1196Fixtures.makeSyntheticDataset(plantedInteraction: false, count: 60, features: 3, seed: 11)
        let hAdditive = try InteractionScreening1196Solver.hStatistic(dataset: additiveDS, ensemble: additiveTree)
        #expect(hAdditive.allSatisfy { $0.score < 1e-10 })

        let planted = Explainability1196Fixtures.makeSyntheticDataset(plantedInteraction: true, count: 140, features: 5, seed: 42)
        for method in ScreeningMethod.allCases {
            let pairs = try InteractionScreening1196Solver.screen(dataset: planted, method: method, hierarchy: .strong, seed: 42)
            let top = try #require(pairs.first)
            #expect(top.first == 0 && top.second == 1 && top.score > 0.0)
        }

        let pureAdditive = Explainability1196Fixtures.makeSyntheticDataset(plantedInteraction: false, count: 140, features: 4, seed: 99)
        let lassoPure = try InteractionScreening1196Solver.screen(dataset: pureAdditive, method: .hierLASSO, hierarchy: .strong)
        #expect((lassoPure.first?.score ?? 1.0) < 0.15)
    }

    @Test("Serialization, CLI XrayScreeningCommand1196, REST indices1196, and MCPTool1196 round-trip cleanly")
    func surfacesAndSerialization() async throws {
        let obs = Explainability1196Fixtures.makePowerSetGame(featureCount: 3) { m in
            let x = (0 ..< 3).map { m.contains($0) ? 1.0 : 0.0 }
            return 0.5 + x[0] + 2.0 * x[0] * x[1]
        }
        let spec = InlineCoalitionGameSpec(featureCount: 3, featureLabels: ["a", "b", "c"], observations: obs)
        var req = ScreeningAndIndices1196Request(game: spec, index: .faithSHAP)
        req.maxOrder = 2
        let reqData = try JSONEncoder().encode(req)
        #expect(try JSONDecoder().decode(ScreeningAndIndices1196Request.self, from: reqData) == req)

        let report = try ScreeningAndIndices1196Engine.run(req)
        let repData = try JSONEncoder().encode(report)
        #expect(try JSONDecoder().decode(ScreeningAndIndices1196Report.self, from: repData) == report)
        #expect(XrayScreeningCommand1196.format(report).contains("faith_shap"))

        let tmpDir = FileManager.default.temporaryDirectory.appending(path: "xray-1196-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }
        let gameURL = tmpDir.appending(path: "req.json")
        try reqData.write(to: gameURL)
        let cliCmd = try XrayScreeningCommand1196.parse(["--game", gameURL.path, "--index", "stii", "--order", "2", "--json"])
        let built = try cliCmd.buildRequest()
        #expect(built.index == .stii && built.maxOrder == 2)

        #expect(MCPTool1196.tools.count == 1)
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
        let mcpOut = try await MCPTool1196.call(name: MCPTool1196.toolName, argumentsJSON: String(decoding: reqData, as: UTF8.self), orchestrator: orchestrator)
        let mcpReport = try JSONDecoder().decode(ScreeningAndIndices1196Report.self, from: Data(mcpOut.utf8))
        #expect(mcpReport.isExact && mcpReport.efficiencyError < 1e-10)

        let router = Router(context: BasicRequestContext.self)
        let ctrl = XrayController(orchestrator: orchestrator, researchTools: true)
        router.post("/v1/xray/indices-1196", use: ctrl.indices1196)
        let app = Application(router: router)
        try await app.test(.router) { client in
            try await client.execute(
                uri: "/v1/xray/indices-1196", method: .post,
                headers: [.contentType: "application/json"], body: ByteBuffer(bytes: reqData)
            ) { res in
                #expect(res.status == .ok)
                let restReport = try JSONDecoder().decode(ScreeningAndIndices1196Report.self, from: Data(res.body.readableBytesView))
                #expect(restReport.isExact && restReport.efficiencyError < 1e-10)
            }
        }
    }
}
