import Foundation
import MLX
import Testing
@testable import BasaltAdditiveMLX
@testable import BasaltCore

@Suite("BasaltAdditiveMLX Config, Validation & Formatting", .serialized)
struct BasaltAdditiveMLXValidationTests {
    @Test("Flexible method decoding, explicit init(from:) defaults, and family mapping work across all methods")
    func decodingDefaultsAndAliases() throws {
        let json = """
        {
          "method": "gami-net",
          "dataset": {
            "features": [[0.1, 0.2], [0.4, 0.5], [0.8, 0.9]],
            "targets": [1.0, 2.0, 3.0]
          }
        }
        """
        let req = try NeuralGAMRequest.decodeAndValidate(from: Data(json.utf8))
        #expect(req.method == .gamiNet)
        #expect(req.targetIndex == 0)
        #expect(req.config.epochs == 80)
        #expect(req.config.learningRate == 0.05)
        #expect(req.config.hiddenWidth == 16)
        #expect(req.config.seed == 42)
        #expect(req.dataset.resolvedFeatureNames() == ["x0", "x1"])

        for method in NeuralGAMMethod.allCases {
            let parsed = NeuralGAMMethod(flexibleRawValue: method.rawValue.replacingOccurrences(of: "_", with: "-"))
            #expect(parsed == method)
            #expect(!method.family.rawValue.isEmpty)
        }
    }

    @Test("Validation rejects duplicate JSON keys, out-of-range targetIndex, and non-finite inputs")
    func validationRejectsMalformedPayloads() throws {
        let dupJSON = """
        {"method":"nam","method":"nbm","dataset":{"features":[[0,1],[1,2]],"targets":[1,2]}}
        """
        var dupRejected = false
        do {
            _ = try NeuralGAMRequest.decodeAndValidate(from: Data(dupJSON.utf8))
        } catch {
            dupRejected = true
        }
        #expect(dupRejected)

        let badTarget = NeuralGAMRequest(
            method: .nam,
            dataset: NeuralGAMDataset(features: [[0.0, 1.0], [1.0, 2.0]], targets: [1.0, 2.0]),
            targetIndex: 3
        )
        var targetRejected = false
        do {
            try badTarget.validate()
        } catch {
            targetRejected = true
        }
        #expect(targetRejected)

        let nanDataset = NeuralGAMRequest(
            method: .nam,
            dataset: NeuralGAMDataset(features: [[0.0, .nan], [1.0, 2.0]], targets: [1.0, 2.0])
        )
        var nanRejected = false
        do {
            try nanDataset.validate()
        } catch {
            nanRejected = true
        }
        #expect(nanRejected)
    }
}

@Suite("BasaltAdditiveMLX Neural, Higher-Order, Purified, Regional & GAMformer Tests", .serialized)
struct BasaltAdditiveMLXEngineTests {
    private static func makeAdditiveDataset(count n: Int = 48) -> NeuralGAMDataset {
        var rows: [[Double]] = []
        var ys: [Double] = []
        for i in 0 ..< n {
            let x0 = Foundation.cos(Double(i) * 0.37) * 1.4
            let x1 = Foundation.sin(Double(i) * 0.61) * 1.4
            let x2 = Foundation.cos(Double(i) * 1.29) * 1.2
            rows.append([x0, x1, x2])
            ys.append(2.0 * x0 - 1.4 * Foundation.sin(1.3 * x1) + 0.5)
        }
        return NeuralGAMDataset(features: rows, targets: ys, featureNames: ["signal_a", "signal_b", "dummy"])
    }

    private static func makePairwiseDataset(count n: Int = 60) -> NeuralGAMDataset {
        var rows: [[Double]] = []
        var ys: [Double] = []
        for i in 0 ..< n {
            let x0 = Foundation.cos(Double(i) * 0.31) * 1.4
            let x1 = Foundation.sin(Double(i) * 0.53) * 1.4
            let x2 = Foundation.cos(Double(i) * 1.17) * 1.1
            rows.append([x0, x1, x2])
            ys.append(1.2 * x0 - 0.9 * x1 + 1.8 * x0 * x1 + 0.3)
        }
        return NeuralGAMDataset(features: rows, targets: ys, featureNames: ["x0", "x1", "noise"])
    }

    @Test("Synthetic 1D additive shape recovery across NAM, ExU-NAM, ORSF, HONAM, ScalPol-AM, SALSA, and NIT")
    func additiveShapeRecovery() throws {
        let dataset = Self.makeAdditiveDataset()
        let methods: [NeuralGAMMethod] = [.nam, .orsf, .honam, .scalpolAM, .salsa, .nit]
        for method in methods {
            var cfg = NeuralGAMTrainConfig(epochs: 90, learningRate: 0.06, l2Penalty: 1e-4, hiddenWidth: 16, seed: 17)
            cfg.sparsityPenalty = 1e-4
            cfg.binCount = 10
            cfg.basisCount = 16
            let report = try AdditiveMLXRunner.run(NeuralGAMRequest(method: method, dataset: dataset, config: cfg))
            let firstLoss = try #require(report.lossHistory.first)
            let lastLoss = try #require(report.lossHistory.last)
            #expect(lastLoss < firstLoss)
            #expect(report.rSquared >= 0.85)
            #expect(report.shapeFunctions.count == 3)
            #expect(report.shapeFunctions[0].meanAbsEffect > report.shapeFunctions[2].meanAbsEffect * 2.5)
            #expect(report.shapeFunctions[1].meanAbsEffect > report.shapeFunctions[2].meanAbsEffect * 2.0)
            if method == .orsf {
                let stumps = try #require(report.activeStumpCount)
                #expect(stumps >= 2)
            }
        }

        var exuCfg = NeuralGAMTrainConfig(epochs: 80, learningRate: 0.05, l2Penalty: 1e-4, hiddenWidth: 16, seed: 19)
        exuCfg.useExU = true
        let exuReport = try AdditiveMLXRunner.run(NeuralGAMRequest(method: .nam, dataset: dataset, config: exuCfg))
        #expect(exuReport.rSquared >= 0.85)
    }

    @Test("Pairwise interaction recovery for GAMI-Net, NODE-GA2M, SIAN, G-SLAMIN, AHOFM, and OptFeature")
    func pairwiseInteractionRecovery() throws {
        let dataset = Self.makePairwiseDataset()
        let namCfg = NeuralGAMTrainConfig(epochs: 80, learningRate: 0.06, l2Penalty: 1e-4, hiddenWidth: 12, seed: 42)
        let namBase = try AdditiveMLXRunner.run(NeuralGAMRequest(method: .nam, dataset: dataset, config: namCfg))
        #expect(namBase.rSquared < 0.72)

        let pairwiseMethods: [NeuralGAMMethod] = [.gamiNet, .nodeGA2M, .sian, .gSlamin, .ahofm, .optFeature]
        for method in pairwiseMethods {
            var cfg = NeuralGAMTrainConfig(epochs: 110, learningRate: 0.07, l2Penalty: 1e-4, hiddenWidth: 16, seed: 29)
            cfg.treeCount = 20
            cfg.treeDepth = 2
            cfg.maxOrder = 2
            cfg.maxInteractions = 3
            cfg.sparsityPenalty = 1e-4
            let report = try AdditiveMLXRunner.run(NeuralGAMRequest(method: method, dataset: dataset, config: cfg))
            #expect(report.rSquared >= 0.82)
            let lastLoss = try #require(report.lossHistory.last)
            let firstLoss = try #require(report.lossHistory.first)
            #expect(lastLoss < firstLoss)
            if method != .nodeGA2M {
                let topInter = try #require(report.interactions.first)
                #expect(topInter.scope == [0, 1])
            }
        }
    }

    @Test("NBM shares identical neural basis functions across features and achieves strong basis sharing ratio")
    func nbmBasisSharingAndRecovery() throws {
        let nbm = withRandomState(MLXRandom.RandomState(seed: 13)) {
            NBMModule(featureCount: 4, basisCount: 10, hiddenWidth: 12)
        }
        #expect(nbm.parameterSharingRatio() > 0.4)
        let probe = MLXArray([Float(-0.5), Float(0.75)]).reshaped([2, 1])
        let bOut = nbm.basisActivations(probe)
        let rowA = MLXArray([Float(-0.5), Float(0.0), Float(0.75), Float(0.0)]).reshaped([1, 4])
        eval(bOut, rowA)
        let valsA = bOut.asArray(Float.self)
        #expect(valsA.count == 20)
        #expect(valsA.allSatisfy { $0.isFinite })

        let dataset = Self.makePairwiseDataset()
        var cfg = NeuralGAMTrainConfig(epochs: 90, learningRate: 0.06, l2Penalty: 1e-4, hiddenWidth: 16, seed: 31)
        cfg.basisCount = 12
        cfg.maxOrder = 2
        let report = try AdditiveMLXRunner.run(NeuralGAMRequest(method: .nbm, dataset: dataset, config: cfg))
        let sharing = try #require(report.basisSharingRatio)
        #expect(sharing > 0.4)
        #expect(report.rSquared >= 0.88)
        let formatted = AdditiveMLXFormatter.format(report)
        #expect(formatted.contains("basis_sharing_ratio="))
    }
}

@Suite("BasaltAdditiveMLX Purified, Regional & GAMformer Tests", .serialized)
struct BasaltAdditiveMLXRegionalTests {
    private static func makeRegimeDataset(count n: Int = 64) -> (dataset: NeuralGAMDataset, queryTargets: [Double]) {
        var rows: [[Double]] = []
        var ys: [Double] = []
        for i in 0 ..< n {
            let x0 = Foundation.cos(Double(i) * 0.33) * 1.5
            let x1 = (i % 2 == 0) ? (0.35 + Double(i % 16) * 0.08) : -(0.35 + Double(i % 16) * 0.08)
            let x2 = Foundation.sin(Double(i) * 1.13)
            rows.append([x0, x1, x2])
            ys.append((x1 < 0.0 ? 2.2 * x0 : -2.2 * x0) + 0.4 * x1)
        }
        var qRows: [[Double]] = []
        var qTargets: [Double] = []
        for k in 0 ..< 16 {
            let x0 = -1.2 + Double(k) * 0.16
            let x1 = (k % 2 == 0) ? 0.9 : -0.9
            let x2 = Foundation.cos(Double(k) * 0.7)
            qRows.append([x0, x1, x2])
            qTargets.append((x1 < 0.0 ? 2.2 * x0 : -2.2 * x0) + 0.4 * x1)
        }
        return (NeuralGAMDataset(features: rows, targets: ys, queryFeatures: qRows, featureNames: ["slope_x", "gate_z", "dummy"]), qTargets)
    }

    private static func rSquared(targets: [Double], preds: [Double]) -> Double {
        let meanY = targets.reduce(0.0, +) / Double(targets.count)
        let tot = targets.reduce(0.0) { $0 + ($1 - meanY) * ($1 - meanY) }
        let res = zip(targets, preds).reduce(0.0) { $0 + ($1.0 - $1.1) * ($1.0 - $1.1) }
        return 1.0 - res / Swift.max(1e-12, tot)
    }

    @Test("ANOVA-TPNN achieves Stone-Hooker orthogonality and prediction preservation on correlated features")
    func anovaTPNNHookerPurificationCheck() throws {
        var rows: [[Double]] = []
        var ys: [Double] = []
        for i in 0 ..< 72 {
            let u = Foundation.cos(Double(i) * 0.29) * 1.3
            let v = Foundation.sin(Double(i) * 0.59) * 1.3
            let x0 = u
            let x1 = 0.85 * u + 0.52 * v
            rows.append([x0, x1])
            ys.append(1.5 * x0 + 1.0 * x1 + 1.2 * x0 * x1 + 0.4)
        }
        let dataset = NeuralGAMDataset(features: rows, targets: ys, featureNames: ["corr_a", "corr_b"])
        var cfg = NeuralGAMTrainConfig(epochs: 90, learningRate: 0.06, l2Penalty: 1e-4, hiddenWidth: 12, seed: 7)
        cfg.binCount = 5
        cfg.basisCount = 8
        cfg.purifyIterations = 128
        cfg.purifyTolerance = 1e-10
        let report = try AdditiveMLXRunner.run(NeuralGAMRequest(method: .anovaTPNN, dataset: dataset, config: cfg))
        let pur = try #require(report.purification)
        #expect(pur.converged)
        #expect(pur.maxOrthogonalityViolation < 1e-10)
        #expect(pur.predictionPreservationError < 1e-10)
        #expect(report.rSquared >= 0.85)
        let pair = try #require(report.interactions.first)
        #expect(pair.scope == [0, 1])
        #expect(pair.strength > 0.05)
    }

    @Test("Regional CALM, FlagGAM, Conditional GAM Trees, and RAM recover threshold regime splits")
    func regionalCALMAndFlagGAMRegimeRecovery() throws {
        let (dataset, qTargets) = Self.makeRegimeDataset()
        let baseCfg = NeuralGAMTrainConfig(epochs: 70, learningRate: 0.06, l2Penalty: 1e-4, hiddenWidth: 12, seed: 21)
        let namBase = try AdditiveMLXRunner.run(NeuralGAMRequest(method: .nam, dataset: dataset, config: baseCfg))
        #expect(namBase.rSquared < 0.45)

        var cfg = NeuralGAMTrainConfig(epochs: 80, learningRate: 0.06, l2Penalty: 1e-4, hiddenWidth: 12, seed: 21)
        cfg.sparsityPenalty = 1e-4
        cfg.regimeCount = 2
        cfg.treeDepth = 2

        let calm = try AdditiveMLXRunner.run(NeuralGAMRequest(method: .calm, dataset: dataset, config: cfg))
        #expect(calm.rSquared >= 0.90)
        #expect(calm.regimes.count == 2)
        #expect(calm.regimes[0].gateFeatureIndex == 1)
        #expect(Swift.abs(calm.regimes[0].threshold) < 0.45)
        #expect(calm.regimes[0].featureSlopes[0] > 1.0)
        #expect(calm.regimes[1].featureSlopes[0] < -1.0)
        let calmQueryR2 = Self.rSquared(targets: qTargets, preds: calm.queryPredictions)
        #expect(calmQueryR2 >= 0.85)

        let flag = try AdditiveMLXRunner.run(NeuralGAMRequest(method: .flagGAM, dataset: dataset, config: cfg))
        #expect(flag.rSquared >= 0.88)
        #expect(flag.regimes.count == 2)
        #expect(flag.regimes[0].gateFeatureIndex == 1)
        #expect(flag.regimes[0].featureSlopes[0] * flag.regimes[1].featureSlopes[0] < 0.0)

        let tree = try AdditiveMLXRunner.run(NeuralGAMRequest(method: .conditionalGAMTree, dataset: dataset, config: cfg))
        #expect(tree.rSquared >= 0.88)
        #expect(tree.regimes.count >= 2)

        let ram = try AdditiveMLXRunner.run(NeuralGAMRequest(method: .ram, dataset: dataset, config: cfg))
        #expect(ram.rSquared >= 0.70)
        #expect(ram.regimes.count == 2)
    }

    @Test("GAMformer performs single-pass in-context binned shape prediction with zero gradient updates")
    func gamformerInContextShapePrediction() throws {
        var ctxRows: [[Double]] = [], ctxTargets: [Double] = []
        for i in 0 ..< 72 {
            let x0 = -1.8 + 3.6 * Double(i) / 71.0
            let x1 = Foundation.sin(Double(i) * 0.43) * 1.5
            let x2 = Foundation.cos(Double(i) * 1.19) * 1.2
            ctxRows.append([x0, x1, x2])
            ctxTargets.append(2.0 * Foundation.sin(1.2 * x0) + 1.3 * x1 + 0.75)
        }
        var qRows: [[Double]] = [], qTargets: [Double] = []
        for k in 0 ..< 24 {
            let x0 = -1.5 + 3.0 * Double(k) / 23.0
            let x1 = Foundation.cos(Double(k) * 0.51) * 1.2
            let x2 = Foundation.sin(Double(k) * 0.97) * 1.0
            qRows.append([x0, x1, x2])
            qTargets.append(2.0 * Foundation.sin(1.2 * x0) + 1.3 * x1 + 0.75)
        }
        let dataset = NeuralGAMDataset(features: ctxRows, targets: ctxTargets, queryFeatures: qRows, featureNames: ["wave", "linear", "dummy"])
        var cfg = NeuralGAMTrainConfig()
        cfg.binCount = 12
        let report = try AdditiveMLXRunner.run(NeuralGAMRequest(method: .gamformer, dataset: dataset, config: cfg))
        #expect(report.lossHistory.isEmpty)
        #expect(report.queryCount == 24)
        #expect(report.queryPredictions.count == 24)
        #expect(report.rSquared >= 0.85)
        let qR2 = Self.rSquared(targets: qTargets, preds: report.queryPredictions)
        #expect(qR2 >= 0.85)
        #expect(report.shapeFunctions[0].meanAbsEffect > 0.5)
        #expect(report.shapeFunctions[1].meanAbsEffect > 0.5)
        #expect(report.shapeFunctions[2].meanAbsEffect < 0.2)
        #expect(report.shapeFunctions[0].binCenters?.count == 12)
        #expect(report.shapeFunctions[0].binValues?.count == 12)

        let module = withRandomState(MLXRandom.RandomState(seed: 55)) {
            GAMformerModule(dModel: 16, heads: 4, layerCount: 2)
        }
        try module.pretrainOnSyntheticTables(episodes: 2, stepsPerEpisode: 2, seed: 55)
        let jsonOut = try AdditiveMLXFormatter.json(report, pretty: false)
        #expect(jsonOut.contains("\"gamformer\""))
    }
}
