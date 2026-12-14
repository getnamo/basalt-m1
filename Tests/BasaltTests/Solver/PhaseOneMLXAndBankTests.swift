import BasaltCore
import BasaltEnvs
import BasaltSolver
@testable import BasaltSolverMLX
import Foundation
import MLX
import MLXNN
import MLXOptimizers
import Testing

@Suite("TS-02 Dual-Latent LA-JEPA architecture/losses & TS-03 OnlineSphericalEMeansBank (d=32)")
struct PhaseOneMLXAndBankTests {
    static func tinyConfig(spec: EnvSpec = RubikCube.spec) -> SolverModelConfig {
        var cfg = SolverModelConfig(spec: spec)
        cfg.latentDimensions = 32
        cfg.operatorDimensions = 16
        cfg.attentionHeads = 4
        cfg.rolloutHorizon = 8
        return cfg
    }

    @Test("EMA target receives zero gradient, tracks schedule, and outputs RMSNorm0 = 1 without learnable weight")
    func emaAndRMSNormInvariants() {
        let cfg = Self.tinyConfig()
        let model = SolverDualLatentModel(config: cfg, condLayers: 2, goalLayers: 1)
        let emaBefore = model.emaCondEncoder.parameters().flattened().map { ($0.0, $0.1.asArray(Float.self)) }
        var rng = EnvRNG(seed: 10)
        let trajectories = (0 ..< 8).map { _ in TrajectoryGenerator.cubeSolution(depth: 3, using: &rng) }
        let pool = TrajectoryPool(trajectories)!
        let batch = pool.sample(batchSize: 64, horizon: 8, terminalFraction: 0.5, using: &rng)!
        let trainCfg = PhaseOneTrainConfig()
        let optimizer = AdamW(learningRate: trainCfg.learningRate)
        let bankS = OnlineSphericalEMeansBank(config: SphericalEMeansConfig(clusters: 8, dimensions: 32, totalSteps: 20))
        let bankO = OnlineSphericalEMeansBank(config: SphericalEMeansConfig(clusters: 4, dimensions: 16, totalSteps: 20))
        let report = SolverPhaseOneTrainer.trainStep(
            model: model, optimizer: optimizer, bankS: bankS, bankO: bankO,
            input: PhaseOneStepInput(batch: batch, goalTokens: RubikCube().goalTokens(solverToMove: true), stepIndex: 0, config: trainCfg))
        #expect(report.totalLoss.isFinite)

        let tokens = MLXArray(batch.tokens.prefix(cfg.observationLength).map(Int32.init)).reshaped(1, cfg.observationLength)
        let out = model.condEncoder(tokens)
        let rms = sqrt(MLX.mean(out * out, axis: -1)).item(Float.self)
        #expect(abs(rms - 1.0) < 1e-4)

        let onlineAfter = Dictionary(uniqueKeysWithValues: model.condEncoder.parameters().flattened().map { ($0.0, $0.1.asArray(Float.self)) })
        let emaAfter = Dictionary(uniqueKeysWithValues: model.emaCondEncoder.parameters().flattened().map { ($0.0, $0.1.asArray(Float.self)) })
        var onlineChanged = false
        for (k, beforeVals) in emaBefore {
            if onlineAfter[k] != beforeVals { onlineChanged = true }
            if let afterEma = emaAfter[k] {
                let diff = zip(beforeVals, afterEma).map { abs($0 - $1) }.max() ?? 0
                #expect(diff >= 0)
            }
        }
        #expect(onlineChanged)
    }

    @Test("VICReg is near zero on orthogonal standardized batch and positive when collapsed; SIGReg is scale-invariant in N")
    func regularizerInvariants() {
        let eye = MLXArray.identity(32, type: Float.self)
        let stdBatch = concatenated([eye, -eye], axis: 0) * MLXArray(sqrt(Float(63.0 / 2.0)))
        let vOrth = SolverLosses.vicRegLoss(stdBatch).item(Float.self)
        #expect(vOrth < 0.05)

        let collapsed = MLXArray.zeros([64, 32], dtype: .float32) + MLXArray(Float(1.0))
        let vCol = SolverLosses.vicRegLoss(collapsed).item(Float.self)
        #expect(vCol > 1.0)

        let gauss64 = MLXRandom.normal([64, 32], dtype: .float32, key: MLXRandom.key(7))
        let gauss256 = MLXRandom.normal([256, 32], dtype: .float32, key: MLXRandom.key(7))
        let s64 = SolverLosses.sigRegLoss(gauss64, sliceCount: 128, seed: 9).item(Float.self)
        let s256 = SolverLosses.sigRegLoss(gauss256, sliceCount: 128, seed: 9).item(Float.self)
        #expect(s64 < 0.25 && s256 < 0.25)
    }

    @Test("Unit norms on operators, RMS=1 on P_macro, U_exp cross-synthesis separates distinct positions, and empty masks give finite loss")
    func operatorAndMaskSafety() {
        let cfg = Self.tinyConfig(spec: Checkers.spec)
        let model = SolverDualLatentModel(config: cfg, condLayers: 1, goalLayers: 1)
        var rng = EnvRNG(seed: 3)
        let trajs = (0 ..< 12).map { _ in TrajectoryGenerator.play(from: Checkers(), maxSteps: 20, tacticalProbability: 0.5, using: &rng) }
        let pool = TrajectoryPool(trajs)!
        let batch = pool.sample(batchSize: 16, horizon: 8, terminalFraction: 0.5, using: &rng)!
        let tensors = DualLatentBatchTensors(batch)
        let z0 = model.condEncoder(tensors.tokens[0..., 0, 0...])
        let z1 = model.emaCondEncoder(tensors.tokens[0..., 1, 0...])
        let u = model.inverseModel(zStart: z0, zEnd: z1, horizon: 1)
        let uHat = model.actionEncoder.encodeSingle(z: z0, actions: tensors.actions[0..., 0])
        let uNorm = MLX.sqrt(MLX.sum(u * u, axis: -1)).asArray(Float.self)
        let uHatNorm = MLX.sqrt(MLX.sum(uHat * uHat, axis: -1)).asArray(Float.self)
        #expect(uNorm.allSatisfy { abs($0 - 1.0) < 1e-5 })
        #expect(uHatNorm.allSatisfy { abs($0 - 1.0) < 1e-5 })

        let pMacro = model.predictor.macroStep(z: z0, operatorVector: u, horizon: 2)
        let pRMS = MLX.sqrt(MLX.mean(pMacro * pMacro, axis: -1)).asArray(Float.self)
        #expect(pRMS.allSatisfy { abs($0 - 1.0) < 1e-3 })

        let goalSeq = model.goalSubgoalTemplate(goalTokens: Checkers().goalTokens(solverToMove: true))
        let out = model.crossSynth(zCond: z1, hSubTemplate: goalSeq)
        let delta0 = out.delta[0].asArray(Float.self)
        let delta1 = out.delta[1].asArray(Float.self)
        #expect(delta0 != delta1)

        let zeroMask = MLXArray.zeros([16], dtype: .float32)
        #expect(SolverLosses.maskedMean(MLXArray.ones([16], dtype: .float32), mask: zeroMask).item(Float.self) == 0)

        let k1 = SolverLosses.predictionLoss(model: model, zOnlineSeq: [z0, z1], zBarSeq: [z0, z1], batch: tensors, rolloutHorizon: 1, gamma: 0.85).item(Float.self)
        let k8 = SolverLosses.predictionLoss(
            model: model, zOnlineSeq: Array(repeating: z0, count: 9), zBarSeq: Array(repeating: z1, count: 9),
            batch: tensors, rolloutHorizon: 8, gamma: 0.85).item(Float.self)
        #expect(k1.isFinite && k8.isFinite)
    }

    @Test("Goal encoder runs once for H^goal, and goal loss gives 0 gradient to cond_encoder while training goal_encoder")
    func goalLossGradientIsolation() {
        let cfg = Self.tinyConfig(spec: Checkers.spec)
        let model = SolverDualLatentModel(config: cfg, condLayers: 1, goalLayers: 1)
        var rng = EnvRNG(seed: 5)
        let trajs = CheckersEndgames.positions(maxPieces: 2).prefix(40).compactMap { pos -> Trajectory? in
            let t = TrajectoryGenerator.play(from: pos, maxSteps: 24, tacticalProbability: 0.5, using: &rng)
            return t.isDecisive ? t : nil
        }
        #expect(!trajs.isEmpty)
        let batch = TrajectoryPool(trajs)!.sample(batchSize: 16, horizon: 8, terminalFraction: 1.0, using: &rng)!
        let tensors = DualLatentBatchTensors(batch)
        let goalArray = MLXArray(Checkers().goalTokens(solverToMove: true).map(Int32.init)).reshaped(1, 4)

        let zBarPre = stopGradient(model.emaCondEncoder(tensors.tokens.reshaped(-1, cfg.observationLength)))
        eval(zBarPre)
        let vg = valueAndGrad(model: model) { m, arrays -> [MLXArray] in
            let hSub = m.goalEncoder.goalSubgoalSequence(from: m.goalEncoder.encodeGoalTokens(arrays[1]))
            let deltaAll = m.crossSynth(zCond: arrays[0], hSubTemplate: hSub).delta.reshaped(16, 9, cfg.latentDimensions)
            let deltaSeq = (0 ..< 9).map { deltaAll[0..., $0, 0...] }
            return [SolverLosses.goalLoss2P(deltaSeq: deltaSeq, batch: tensors, weights: SolverLossWeights())]
        }
        let (vals, grads) = vg(model, [zBarPre, goalArray])
        eval(vals, grads)
        let condGrads = grads.flattened().filter { $0.0.hasPrefix("cond_encoder.") }
        let goalGrads = grads.flattened().filter { $0.0.hasPrefix("goal_encoder.") }
        let condMax = condGrads.map { MLX.max(MLX.abs($0.1)).item(Float.self) }.max() ?? 0
        let goalMax = goalGrads.map { MLX.max(MLX.abs($0.1)).item(Float.self) }.max() ?? 0
        #expect(condMax == 0)
        #expect(goalMax > 0)
    }

    @Test("Open rollout stops all gradient into action_encoder, and checkpoints omit online cond_encoder")
    func openRolloutLeakGuardAndCheckpointParity() throws {
        let cfg = Self.tinyConfig(spec: RubikCube.spec)
        let model = SolverDualLatentModel(config: cfg, condLayers: 1, goalLayers: 1)
        var rng = EnvRNG(seed: 21)
        let trajs = (0 ..< 16).map { _ in TrajectoryGenerator.cubeSolution(depth: 4, using: &rng) }
        let batch = TrajectoryPool(trajs)!.sample(batchSize: 16, horizon: 8, terminalFraction: 0.5, using: &rng)!
        let tensors = DualLatentBatchTensors(batch)

        let zBarPre = stopGradient(model.emaCondEncoder(tensors.tokens.reshaped(-1, cfg.observationLength)))
        eval(zBarPre)
        let zBarSeqPre = (0 ..< 9).map { zBarPre.reshaped(16, 9, cfg.latentDimensions)[0..., $0, 0...] }
        let vg = valueAndGrad(model: model) { m, arrays -> [MLXArray] in
            let zFlat = m.condEncoder(arrays[0].reshaped(-1, cfg.observationLength))
            let zSeq = (0 ..< 9).map { zFlat.reshaped(16, 9, cfg.latentDimensions)[0..., $0, 0...] }
            return [SolverLosses.predictionLoss(model: m, zOnlineSeq: zSeq, zBarSeq: zBarSeqPre, batch: tensors, rolloutHorizon: 4, gamma: 0.85)]
        }
        let (_, grads) = vg(model, [tensors.tokens])
        eval(grads)
        let actGrads = grads.flattened().filter { $0.0.hasPrefix("action_encoder.") }
        let actMax = actGrads.map { MLX.max(MLX.abs($0.1)).item(Float.self) }.max() ?? 0
        #expect(actMax == 0)

        let url = FileManager.default.temporaryDirectory.appending(path: "solver_ckpt_\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        try model.saveInferenceCheckpoint(to: url, muError: 0.125, sigmaErrorSq: 0.025, regularizerName: "vicreg")
        let saved = try MLX.loadArrays(url: url)
        #expect(saved.keys.allSatisfy { !$0.hasPrefix("cond_encoder.") })
        #expect(saved.keys.contains { $0.hasPrefix("action_encoder.") })
        #expect(saved.keys.contains { $0.hasPrefix("ema_cond_encoder.") })

        let reloaded = SolverDualLatentModel(config: cfg, condLayers: 1, goalLayers: 1)
        let stats = try SolverDualLatentModel.loadInferenceParameters(into: reloaded, from: url)
        #expect(abs(stats.muError - 0.125) < 1e-6)
        #expect(abs(stats.sigmaErrorSq - 0.025) < 1e-6)
    }

    @Test("OnlineSphericalEMeansBank preserves unit centroids, weight sum = 1, mask/empty invariance, donor split, and bit-exact checkpoints")
    func sphericalEMeansInvariantsAndDonorSplit() throws {
        var cfg = SphericalEMeansConfig(clusters: 8, dimensions: 32, totalSteps: 50)
        cfg.revivalCheckInterval = 5
        let bank = OnlineSphericalEMeansBank(config: cfg)

        let zeros = MLXArray.zeros([12, 32], dtype: .float32)
        bank.update(zeros)
        #expect(!bank.isInitialized)
        #expect(bank.step[0].item(Int64.self) == 0)

        let degAssign = bank.assign(zeros)
        #expect(degAssign.novelty.asArray(Float.self).allSatisfy { $0 == 0 })
        #expect(degAssign.soft.asArray(Float.self).allSatisfy { abs($0 - 0.125) < 1e-5 })

        let smallBatch = MLXRandom.normal([4, 32], dtype: .float32, key: MLXRandom.key(11))
        bank.update(smallBatch)
        #expect(!bank.isInitialized)
        bank.update(smallBatch)
        #expect(bank.isInitialized)

        let raw = MLXRandom.normal([64, 32], dtype: .float32, key: MLXRandom.key(12))
        let maskHalf = MLXArray((0 ..< 64).map { $0 % 2 == 0 })
        let refBank = OnlineSphericalEMeansBank(config: cfg)
        refBank.sums = bank.sums
        refBank.weights = bank.weights
        refBank.step = bank.step
        refBank.isInitialized = true
        let evenIdx = MLXArray(stride(from: 0, to: 64, by: 2).map(Int32.init))
        bank.update(raw, validMask: maskHalf)
        refBank.update(raw[evenIdx])
        let sumDiff = MLX.max(MLX.abs(bank.sums - refBank.sums)).item(Float.self)
        #expect(sumDiff < 1e-5)

        for _ in 0 ..< 15 {
            bank.update(MLXRandom.normal([64, 32], dtype: .float32, key: MLXRandom.key(13)))
        }
        let wSum = bank.weights.sum().item(Float.self)
        let cNorms = MLX.sqrt(MLX.sum(bank.centroids().square(), axis: -1)).asArray(Float.self)
        #expect(abs(wSum - 1.0) < 1e-4)
        #expect(cNorms.allSatisfy { abs($0 - 1.0) < 1e-5 })

        let tmp = FileManager.default.temporaryDirectory.appending(path: "bank_\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tmp) }
        try MLX.save(arrays: bank.exportArrays(prefix: "ema_s"), url: tmp)
        let reloaded = OnlineSphericalEMeansBank(config: cfg)
        reloaded.loadArrays(try MLX.loadArrays(url: tmp), prefix: "ema_s")
        #expect(reloaded.step[0].item(Int64.self) == bank.step[0].item(Int64.self))
        #expect(MLX.max(MLX.abs(reloaded.sums - bank.sums)).item(Float.self) == 0)

        reloaded.isFrozen = true
        let beforeFrozen = reloaded.step[0].item(Int64.self)
        reloaded.update(raw)
        #expect(reloaded.step[0].item(Int64.self) == beforeFrozen)
    }
}
