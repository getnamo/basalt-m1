@testable import BasaltCLI
import BasaltCore
import BasaltEnvs
@testable import BasaltSolver
@testable import BasaltSolverMLX
import Foundation
import MLX
import MLXOptimizers
import Testing

@Suite("TS-03 E-Means Acceptance: Masks, 1/K Ablation, Donor Split & Outlier Bounds")
struct PhaseOneBankAcceptanceTests {
    @Test("Bank validMask excludes inactive unit macro slots, and 1/K ablation keeps sum(w) = 1 under partial revival")
    func bankMaskAndUniformAblation() {
        var cfg = SphericalEMeansConfig(clusters: 8, dimensions: 32, totalSteps: 50)
        cfg.useDonorSplit = false
        cfg.revivalCheckInterval = 1
        let bank = OnlineSphericalEMeansBank(config: cfg)
        let initPts = MLXRandom.normal([16, 32], dtype: .float32, key: MLXRandom.key(31))
        bank.update(initPts)
        let sBefore = bank.sums
        let stepBefore = bank.step[0].item(Int64.self)

        let unitMasked = MLXArray.identity(32, type: Float.self)[0 ..< 8]
        bank.update(unitMasked, validMask: MLXArray.zeros([8], dtype: .bool))
        #expect(bank.step[0].item(Int64.self) == stepBefore)
        #expect(MLX.max(MLX.abs(bank.sums - sBefore)).item(Float.self) == 0)

        let skewedW = MLXArray([Float(0.45), 0.30, 0.249, 0.0002, 0.0002, 0.0002, 0.0002, 0.0002])
        bank.weights = skewedW
        bank.sums = bank.centroids() * skewedW.expandedDimensions(axis: -1)
        let twoPts = MLXRandom.normal([2, 32], dtype: .float32, key: MLXRandom.key(32))
        bank.update(twoPts, stepOverride: 0)
        let wSum = bank.weights.sum().item(Float.self)
        let cNorms = MLX.sqrt(MLX.sum(bank.centroids().square(), axis: -1)).asArray(Float.self)
        #expect(abs(wSum - 1.0) < 1e-4)
        #expect(cNorms.allSatisfy { abs($0 - 1.0) < 1e-5 })
    }

    @Test("Bank donor split resists 2% orthogonal outliers and follows eta cosine schedule")
    func bankDonorSplitAndSchedule() {
        var cfg = SphericalEMeansConfig(clusters: 16, dimensions: 32, totalSteps: 80)
        cfg.revivalCheckInterval = 5
        let bank = OnlineSphericalEMeansBank(config: cfg)
        var dataset = [Float](repeating: 0, count: 1024 * 32)
        var rng = SplitMix64(seed: 99)
        let outlierRows = 20
        for row in 0 ..< 1024 {
            let isOutlier = row < outlierRows
            for col in 0 ..< 32 {
                if isOutlier {
                    dataset[row * 32 + col] = col == (12 + (row % 20)) ? 1.0 : 0.0
                } else {
                    let u = Float.random(in: -0.05 ... 0.05, using: &rng)
                    dataset[row * 32 + col] = (col < 4 ? 0.5 : 0.0) + u
                }
            }
        }
        let fullData = MLXArray(dataset).reshaped(1024, 32)
        for step in 0 ..< 90 {
            let start = (step * 64) % (1024 - 64)
            let idx = MLXArray((0 ..< 64).map { Int32((start + $0) % 1024) })
            bank.update(fullData[idx])
        }
        #expect(abs(bank.currentEta().item(Float.self) - cfg.etaMin) < 1e-6)
        let aliveCount = bank.weights.asArray(Float.self).count { $0 >= cfg.deadWeightCutoff }
        #expect(aliveCount == 16)
        let outliers = fullData[0 ..< outlierRows]
        let outCos = matmul(bank.centroids(), outliers.swappedAxes(-1, -2)).asArray(Float.self)
        #expect(outCos.allSatisfy { $0 < 0.85 })
    }

    @Test("Centroid rotation stays within analytical bound and batch scaling matches 1 - (1 - eta)^k")
    func bankRotationBoundAndBatchScaling() {
        var rotCfg = SphericalEMeansConfig(clusters: 4, dimensions: 32, totalSteps: 100)
        rotCfg.revivalCheckInterval = 1000
        for rk in [Float(1.0), Float(0.55)] {
            for outlierCount in [1, 4] {
                let rb = OnlineSphericalEMeansBank(config: rotCfg)
                var cInit = [Float](repeating: 0, count: 4 * 32)
                for r in 0 ..< 4 { cInit[r * 32 + r] = 1.0 }
                let wInit = MLXArray([Float(0.25), 0.25, 0.25, 0.25])
                let cMat = MLXArray(cInit).reshaped(4, 32)
                rb.weights = wInit
                rb.sums = cMat * (wInit * MLXArray(rk)).expandedDimensions(axis: -1)
                rb.isInitialized = true
                rb.lastValidCentroids = cMat

                var pts = [Float](repeating: 0, count: 64 * 32)
                for row in 0 ..< 64 {
                    if row < outlierCount {
                        pts[row * 32 + 0] = 0.05
                        pts[row * 32 + 10] = 1.0
                    } else {
                        pts[row * 32 + (row % 4)] = 1.0
                    }
                }
                let eta: Float = 0.1
                let c0Before = rb.centroids()[0]
                rb.update(MLXArray(pts).reshaped(64, 32), stepOverride: eta)
                let c0After = rb.centroids()[0]
                let cosAngle = min(Float(1.0), max(Float(-1.0), MLX.sum(c0Before * c0After).item(Float.self)))
                let theta = acos(cosAngle)
                let bound = atan((eta * Float(outlierCount)) / ((1.0 - eta) * 64.0 * 0.25 * rk))
                #expect(theta <= bound + 1e-4)
            }
        }
        let expectedScaled = 1.0 - pow(Float(1.0 - 0.05), 16.0)
        #expect(abs(SphericalEMeansConfig.scaledStepRate(etaRef: 0.05, batchSize: 1024, refBatchSize: 64) - expectedScaled) < 1e-5)
    }

    @Test("SolverPhaseOneDiagnostics, SolverBankBenchmarks, and CLI sampleTrajectories run end-to-end")
    func diagnosticsAndBenchmarksCoverage() throws {
        var cfg = SolverModelConfig(spec: RubikCube.spec)
        cfg.latentDimensions = 32
        cfg.operatorDimensions = 16
        cfg.attentionHeads = 4
        let model = SolverDualLatentModel(config: cfg, condLayers: 1, goalLayers: 1)
        let bankS = OnlineSphericalEMeansBank(config: SphericalEMeansConfig(clusters: 8, dimensions: 32, totalSteps: 20))
        let bankO = OnlineSphericalEMeansBank(config: SphericalEMeansConfig(clusters: 8, dimensions: 16, totalSteps: 20))
        var rng = EnvRNG(seed: 17)
        let rubikTrajs = SolverCommand.Train.sampleTrajectories(env: "rubik", count: 8, rng: &rng)
        let chkTrajs = SolverCommand.Train.sampleTrajectories(env: "checkers", count: 4, rng: &rng)
        #expect(rubikTrajs.count == 8 && chkTrajs.count == 4)

        let pool = TrajectoryPool(rubikTrajs)!
        let batch = pool.sample(batchSize: 16, horizon: 8, terminalFraction: 0.25, using: &rng)!
        let goalTokens = RubikCube().goalTokens(solverToMove: true)
        _ = SolverPhaseOneTrainer.trainStep(
            model: model, optimizer: AdamW(learningRate: 1e-3), bankS: bankS, bankO: bankO,
            input: PhaseOneStepInput(batch: batch, goalTokens: goalTokens, stepIndex: 0, config: PhaseOneTrainConfig()))
        let diag = SolverPhaseOneDiagnostics.evaluate(
            model: model, bankS: bankS, bankO: bankO, batches: [batch], goalTokens: goalTokens)
        let bench = SolverBankBenchmarks.runSuite(dimensions: 32, clusters: 8, steps: 20)
        let pur = SolverBankBenchmarks.rubikPurity(model: model, bankO: bankO, batchSize: 16)
        #expect(diag.logKS > 0 && diag.val.muError.isFinite)
        #expect(bench.coneSurvivalFPS.isFinite && pur.firstMovePurity >= 0)
    }
}
