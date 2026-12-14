import ArgumentParser
import Foundation
import Hummingbird
import HummingbirdTesting
import MLX
import MLXNN
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

private struct ClosureGame1197: SyncCoalitionGame {
    let featureCount: Int
    let evalFn: @Sendable (CoalitionMask) -> Double

    func evaluate(_ coalition: CoalitionMask) throws(BasaltError) -> Double {
        evalFn(coalition)
    }
}

private enum BruteForceOracle1197 {
    static func shapleyValues(game: ClosureGame1197) throws -> [Double] {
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

    static func sii(game: ClosureGame1197, subset: InteractionSubset) throws -> Double {
        let d = game.featureCount
        let s = subset.order
        let total = 1 << d
        var subMask = 0
        for idx in subset.indices { subMask |= (1 << idx) }
        var sum = 0.0
        for bits in 0 ..< total where (bits & subMask) == 0 {
            let m = bits.nonzeroBitCount
            let weight = Foundation.exp(
                LogCombinatorics.logFactorial(m)
                    + LogCombinatorics.logFactorial(d - m - s)
                    - LogCombinatorics.logFactorial(d - s + 1)
            )
            var delta = 0.0
            for subBits in 0 ..< (1 << s) {
                var maskBits = bits
                for pos in 0 ..< s where (subBits & (1 << pos)) != 0 {
                    maskBits |= (1 << subset.indices[pos])
                }
                let sign = ((s - subBits.nonzeroBitCount) & 1) == 0 ? 1.0 : -1.0
                delta += sign * (try game.evaluate(CoalitionMask.fromBitmask(UInt64(maskBits), featureCount: d)))
            }
            sum += weight * delta
        }
        return sum
    }
}

private final class SyntheticMLXMLP1197: Module {
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear

    init(inputDim: Int, hiddenDim: Int = 16, seed: UInt64 = 7) {
        let k1 = MLXRandom.key(seed)
        let k2 = MLXRandom.key(seed &+ 1)
        let w1 = (MLXRandom.normal([hiddenDim, inputDim], key: k1) * 0.6).asType(.float32)
        let b1 = MLXArray.zeros([hiddenDim], dtype: .float32)
        let w2 = (MLXRandom.normal([1, hiddenDim], key: k2) * 0.6).asType(.float32)
        let b2 = MLXArray.zeros([1], dtype: .float32)
        _fc1.wrappedValue = Linear(weight: w1, bias: b1)
        _fc2.wrappedValue = Linear(weight: w2, bias: b2)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        fc2(gelu(fc1(x.asType(.float32)))).squeezed(axis: -1)
    }
}

@Suite("Amortized SHAP-GAM, KernelSHAP-IQ, TN-SHAP & Metagame (#1197)", .serialized)
struct AmortizedSHAP1197Tests {
    fileprivate static func makeInlineMultilinearGame() -> InlineCoalitionGameSpec {
        var observations: [CoalitionObservation] = []
        for bits in 0 ..< 16 {
            let mask = CoalitionMask.fromBitmask(UInt64(bits), featureCount: 4)
            let x0 = mask.contains(0) ? 1.0 : 0.0
            let x1 = mask.contains(1) ? 1.0 : 0.0
            let x2 = mask.contains(2) ? 1.0 : 0.0
            let x3 = mask.contains(3) ? 1.0 : 0.0
            let val = 0.25 + 1.5 * x0 - 0.8 * x1 + 2.2 * x0 * x1 + 0.6 * x2 - 1.1 * x2 * x3
            observations.append(CoalitionObservation(mask: mask, value: val, weight: 1.0))
        }
        return InlineCoalitionGameSpec(featureCount: 4, featureLabels: ["f0", "f1", "f2", "f3"], observations: observations)
    }

    @Test("KernelSHAP-IQ matches brute-force Shapley, SII, and k-SII efficiency")
    func kernelSHAPIQBruteForceParity() throws {
        let game = ClosureGame1197(featureCount: 4) { mask in
            let x0 = mask.contains(0) ? 1.0 : 0.0
            let x1 = mask.contains(1) ? 1.0 : 0.0
            let x2 = mask.contains(2) ? 1.0 : 0.0
            let x3 = mask.contains(3) ? 1.0 : 0.0
            return 1.0 + 2.0 * x0 - 1.5 * x1 + 3.0 * x0 * x1 + 0.5 * x2 - 2.0 * x1 * x2 * x3
        }
        let brutePhi = try BruteForceOracle1197.shapleyValues(game: game)
        let shapleyExp = try KernelSHAPIQ1197Solver.explain(
            game: game, config: KernelSHAPIQConfig(maxOrder: 1, index: .shapley, budget: 32, seed: 11)
        )
        #expect(shapleyExp.isExact)
        #expect(shapleyExp.efficiencyError < 1e-10)
        for i in 0 ..< 4 {
            #expect(abs(shapleyExp.value(for: InteractionSubset([i])) - brutePhi[i]) < 1e-9)
        }

        let siiExp = try KernelSHAPIQ1197Solver.explain(
            game: game, config: KernelSHAPIQConfig(maxOrder: 2, index: .sii, budget: 32, seed: 11)
        )
        #expect(siiExp.isExact)
        for entry in siiExp.entries {
            let expected = try BruteForceOracle1197.sii(game: game, subset: entry.subset)
            #expect(abs(entry.value - expected) < 1e-9)
        }

        let ksiiExp = try KernelSHAPIQ1197Solver.explain(
            game: game, config: KernelSHAPIQConfig(maxOrder: 2, index: .kSII, budget: 32, seed: 11)
        )
        #expect(ksiiExp.efficiencyError < 1e-10)
    }

    @Test("FastSHAP converges to exact Shapley values with exact efficiency on core and MLX MLP")
    func fastSHAPConvergenceAndMLXParity() throws {
        let game = ClosureGame1197(featureCount: 4) { mask in
            let x0 = mask.contains(0) ? 1.0 : 0.0
            let x1 = mask.contains(1) ? 1.0 : 0.0
            let x2 = mask.contains(2) ? 1.0 : 0.0
            let x3 = mask.contains(3) ? 1.0 : 0.0
            return 0.5 + 1.8 * x0 - 0.9 * x1 + 2.4 * x0 * x1 + 0.7 * x2 - 0.4 * x3
        }
        let brutePhi = try BruteForceOracle1197.shapleyValues(game: game)
        let coreRes = try FastSHAP1197Solver.explain(
            game: game, config: AmortizedTrainingConfig(budget: 32, epochs: 250, learningRate: 0.08, l2Decay: 0.0, seed: 9)
        )
        #expect(coreRes.explanation.efficiencyError < 1e-10)
        for i in 0 ..< 4 {
            #expect(abs(coreRes.explanation.value(for: InteractionSubset([i])) - brutePhi[i]) < 5e-2)
        }

        let mlp = SyntheticMLXMLP1197(inputDim: 3, hiddenDim: 16, seed: 21)
        let inputVec: [Float] = [1.0, -0.75, 0.5]
        let xTrain = MLXArray(inputVec).reshaped([1, 3])
        let baseline = MLXArray.zeros([1, 3], dtype: .float32)
        let table: [Double] = (0 ..< 8).map { bits in
            let masked = (0 ..< 3).map { (bits & (1 << $0)) != 0 ? inputVec[$0] : Float(0.0) }
            let out = mlp(MLXArray(masked).reshaped([1, 3]))
            eval(out)
            return Double(out.item(Float.self))
        }
        let mlxGame = ClosureGame1197(featureCount: 3) { mask in
            let bits = (0 ..< 3).reduce(0) { $0 | (mask.contains($1) ? (1 << $1) : 0) }
            return table[bits]
        }
        let exactPhi = try BruteForceOracle1197.shapleyValues(game: mlxGame)
        let delta = try mlxGame.evaluate(CoalitionMask.full(featureCount: 3)) - mlxGame.evaluate(CoalitionMask.empty(featureCount: 3))
        let mlxRes = try AmortizedSHAP1197Engine.trainFastSHAPOnMLXModel(
            inputs: xTrain,
            baseline: baseline,
            config: AmortizedTrainingConfig(epochs: 220, learningRate: 0.015, l2Decay: 0.0, seed: 21)
        ) { arr in mlp(arr) }
        #expect(mlxRes.attributions.count == 1)
        let predPhi = mlxRes.attributions[0]
        #expect(abs(predPhi.reduce(0.0, +) - delta) < 1e-4)
        for i in 0 ..< 3 {
            #expect(abs(predPhi[i] - exactPhi[i]) < 0.15)
        }
    }

    @Test("InstaSHAP recovers pure-additive GAMs and catches planted pairwise XOR leakage")
    func instaSHAPAdditiveRecoveryAndXORLeakage() throws {
        let additiveGame = ClosureGame1197(featureCount: 4) { mask in
            let w = [1.4, -2.1, 0.85, 3.0]
            var total = 0.7
            for i in 0 ..< 4 where mask.contains(i) { total += w[i] }
            return total
        }
        let addRes = try InstaSHAP1197Solver.explain(
            game: additiveGame, config: AmortizedTrainingConfig(budget: 32, epochs: 220, learningRate: 0.08, l2Decay: 0.0, gamR2Threshold: 0.90, seed: 5)
        )
        #expect(addRes.gamDiagnostic.r2 > 0.999)
        #expect(addRes.gamDiagnostic.rmse < 1e-6)
        #expect(!addRes.gamDiagnostic.additiveLeakageDetected)
        #expect(addRes.gamDiagnostic.recommendedEscalation == nil)
        let expectedAdd = [1.4, -2.1, 0.85, 3.0]
        for i in 0 ..< 4 {
            #expect(abs(addRes.explanation.value(for: InteractionSubset([i])) - expectedAdd[i]) < 5e-2)
        }

        let xorGame = ClosureGame1197(featureCount: 3) { mask in
            let x0 = mask.contains(0) ? 1 : 0
            let x1 = mask.contains(1) ? 1 : 0
            return Double(x0 ^ x1)
        }
        let xorRes = try InstaSHAP1197Solver.explain(
            game: xorGame, config: AmortizedTrainingConfig(budget: 16, epochs: 120, learningRate: 0.05, gamR2Threshold: 0.90, seed: 5)
        )
        #expect(xorRes.gamDiagnostic.r2 < 0.1)
        #expect(xorRes.gamDiagnostic.additiveLeakageDetected)
        #expect(xorRes.gamDiagnostic.recommendedEscalation == AmortizedSHAPMethod.kernelSHAPIQ.rawValue)

        let xBatch = MLXArray([Float(1.0), Float(1.0), Float(0.0), Float(1.0), Float(0.0), Float(1.0)]).reshaped([2, 3])
        let base = MLXArray.zeros([1, 3], dtype: .float32)
        let mlxAdditive = try AmortizedSHAP1197Engine.trainInstaSHAPOnMLXModel(
            inputs: xBatch, baseline: base,
            config: AmortizedTrainingConfig(epochs: 180, learningRate: 0.04, gamR2Threshold: 0.85, seed: 3)
        ) { arr in
            let w = MLXArray([Float(2.0), Float(-1.5), Float(1.0)]).reshaped([3, 1])
            return matmul(arr, w).squeezed(axis: -1)
        }
        let diag = try #require(mlxAdditive.gamDiagnostic)
        #expect(diag.r2 > 0.95)
        #expect(!diag.additiveLeakageDetected)
    }
}

@Suite("TN-SHAP & Metagame Parity (#1197)", .serialized)
struct AmortizedSHAP1197MetaTests {
    @Test("TN-SHAP TT and CP surrogates match brute-force Shapley values on degree <= 4 multilinear polynomials")
    func tnSHAPExactMultilinearParity() throws {
        let terms: [(indices: [Int], coefficient: Double)] = [
            ([0], 1.25),
            ([1], -0.75),
            ([0, 1], 2.5),
            ([1, 2, 3], -1.8),
            ([0, 2, 3, 4], 3.2),
            ([2, 4], 0.9),
        ]
        let game = ClosureGame1197(featureCount: 5) { mask in
            var sum = 0.4
            for term in terms where term.indices.allSatisfy({ mask.contains($0) }) {
                sum += term.coefficient
            }
            return sum
        }
        let brutePhi = try BruteForceOracle1197.shapleyValues(game: game)

        let tt = try TensorTrainSurrogate1197.fromMultilinear(featureCount: 5, constant: 0.4, terms: terms)
        let cp = try CPTensorSurrogate1197.fromMultilinear(featureCount: 5, constant: 0.4, terms: terms)
        for bits in 0 ..< 32 {
            let mask = CoalitionMask.fromBitmask(UInt64(bits), featureCount: 5)
            let target = try game.evaluate(mask)
            #expect(abs(tt.evaluate(mask) - target) < 1e-10)
            #expect(abs(cp.evaluate(mask) - target) < 1e-10)
        }

        let ttPhi = try tt.exactShapleyValues()
        let cpPhi = try cp.exactShapleyValues()
        for i in 0 ..< 5 {
            #expect(abs(ttPhi[i] - brutePhi[i]) < 1e-10)
            #expect(abs(cpPhi[i] - brutePhi[i]) < 1e-10)
        }

        let cpSII = try cp.exactPairwiseSII()
        for entry in cpSII {
            let expected = try BruteForceOracle1197.sii(game: game, subset: entry.subset)
            #expect(abs(entry.value - expected) < 1e-10)
        }

        let fittedExp = try TNSHAP1197Solver.explain(
            game: game, config: TNSHAPConfig1197(rank: 6, budget: 64, epochs: 50, order: 1, seed: 42)
        )
        #expect(fittedExp.efficiencyError < 1e-6)
        for i in 0 ..< 5 {
            #expect(abs(fittedExp.value(for: InteractionSubset([i])) - brutePhi[i]) < 0.15)
        }
    }

    @Test("Metagame directed attributions satisfy hierarchical efficiency and comparison invariants")
    func metagameEfficiencyAndComparisons() throws {
        let additiveGame = ClosureGame1197(featureCount: 3) { mask in
            (mask.contains(0) ? 1.5 : 0.0) + (mask.contains(1) ? -0.6 : 0.0) + (mask.contains(2) ? 2.1 : 0.0)
        }
        let addSummary = try Metagame1197Solver.decompose(
            explainer: ShapleyClosureExplainer1197(game: additiveGame, budget: 32, seed: 1),
            budget: 32, seed: 1, featureLabels: ["a", "b", "c"]
        )
        #expect(addSummary.maxHierarchicalEfficiencyError < 1e-10)
        #expect(addSummary.totalEfficiencyError < 1e-10)
        for i in 0 ..< 3 {
            for j in 0 ..< 3 where i != j {
                #expect(abs(addSummary.directedMatrix[i][j]) < 1e-10)
            }
        }

        let interactingGame = ClosureGame1197(featureCount: 3) { mask in
            let x0 = mask.contains(0) ? 1.0 : 0.0
            let x1 = mask.contains(1) ? 1.0 : 0.0
            let x2 = mask.contains(2) ? 1.0 : 0.0
            return 1.0 * x0 + 2.0 * x0 * x1 - 0.5 * x2
        }
        let interSummary = try Metagame1197Solver.decompose(
            explainer: ShapleyClosureExplainer1197(game: interactingGame, budget: 32, seed: 1),
            budget: 32, seed: 1
        )
        #expect(interSummary.maxHierarchicalEfficiencyError < 1e-10)
        #expect(abs(interSummary.directedMatrix[0][1] - 1.0) < 1e-10)
        #expect(abs(interSummary.directedMatrix[1][0] - 1.0) < 1e-10)

        let v1 = NamedAttributionVector1197(name: "A", values: [1.0, 2.0, -3.0], baselineValue: 0.0, grandCoalitionValue: 0.0)
        let v2 = NamedAttributionVector1197(name: "B", values: [2.0, 4.0, -6.0], baselineValue: 0.0, grandCoalitionValue: 0.0)
        let v3 = NamedAttributionVector1197(name: "C", values: [-1.0, -2.0, 3.0], baselineValue: 0.0, grandCoalitionValue: 0.0)
        let comps = try MetagameComparison1197Core.compareAll([v1, v2, v3], topK: 2)
        #expect(comps.count == 3)
        #expect(abs(comps[0].spearmanRankCorrelation - 1.0) < 1e-10)
        #expect(abs(comps[0].signAgreement - 1.0) < 1e-10)
        #expect(abs(comps[0].topKOverlap - 1.0) < 1e-10)
        #expect(abs(comps[1].spearmanRankCorrelation + 1.0) < 1e-10)
        #expect(abs(comps[1].signAgreement - 0.0) < 1e-10)
    }

    @Test("TinyModel.qwen3 runs all 5 amortized and metagame estimators end-to-end")
    func tinyQwen3EndToEnd() async throws {
        let engine = try await TinyModel.engine(.qwen3)
        for method in AmortizedSHAPMethod.allCases {
            var req = AmortizedExplainRequest(spans: ["alpha", "beta", "gamma"], method: method)
            req.objective = .targetLogProb
            req.targetTokenID = 1
            req.budget = 16
            req.epochs = 40
            let report = try await engine.explainAmortized(req)
            #expect(report.method == method)
            #expect(report.featureCount == 3)
            #expect(report.allInteractions.allSatisfy { $0.value.isFinite })
            if method == .instaSHAP {
                #expect(report.gamDiagnostic != nil)
            }
            if method == .metagame {
                let meta = try #require(report.metagame)
                #expect(meta.maxHierarchicalEfficiencyError < 1e-6)
                #expect(!meta.comparisons.isEmpty)
            }
        }
    }

    @Test("CLI, REST controller, and MCP explain_metagame handle inline games and reject bad inputs")
    func cliRestAndMcpSurfaces() async throws {
        let tmpDir = FileManager.default.temporaryDirectory.appending(path: "xray-amortized-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let gameFile = tmpDir.appending(path: "game.json")
        try JSONEncoder().encode(AmortizedSHAP1197Tests.makeInlineMultilinearGame()).write(to: gameFile)
        let symlinkFile = tmpDir.appending(path: "link.json")
        try FileManager.default.createSymbolicLink(at: symlinkFile, withDestinationURL: gameFile)

        let cliCmd = try XrayAmortizedCommand1197.parse(["--game", gameFile.path, "--method", "kernelshap-iq", "--order", "2"])
        let cliReq = try cliCmd.buildRequest()
        let cliReport = try AmortizedSHAP1197Core.explainInline(cliReq)
        #expect(cliReport.isExact)
        #expect(XrayAmortizedFormatter1197.format(cliReport).contains("Amortized Attribution"))

        let symlinkCmd = try XrayAmortizedCommand1197.parse(["--game", symlinkFile.path])
        #expect(throws: (any Error).self) { _ = try symlinkCmd.buildRequest() }

        let engine = try await TinyModel.engine(.qwen3)
        let orchestrator = ModelOrchestratorActor(engine: engine)
        let controller = XrayController(orchestrator: orchestrator, researchTools: true)
        let router = Router()
        router.post("/v1/xray/amortized", use: controller.amortizedSHAP)
        let app = Application(router: router)
        let body = try JSONEncoder().encode(AmortizedExplainRequest(game: AmortizedSHAP1197Tests.makeInlineMultilinearGame(), method: .metagame))
        try await app.test(.router) { client in
            try await client.execute(
                uri: "/v1/xray/amortized", method: .post,
                headers: [.contentType: "application/json"], body: ByteBuffer(bytes: body)
            ) { res in
                #expect(res.status == .ok)
                let decoded = try JSONDecoder().decode(AmortizedExplainReport.self, from: Data(res.body.readableBytesView))
                #expect(decoded.method == .metagame)
                #expect(decoded.metagame != nil)
            }
        }

        let mcpServer = MCPServer(orchestrator: orchestrator) { _ in }
        let gameDict = try JSONSerialization.jsonObject(with: JSONEncoder().encode(AmortizedSHAP1197Tests.makeInlineMultilinearGame()))
        let result = try await mcpServer.explainMetagame(["game": gameDict, "method": "instashap"])
        #expect(!(result.isError ?? false))
        #expect(MCPToolCatalog.explainMetagameDescriptor.name == "explain_metagame")
    }
}
