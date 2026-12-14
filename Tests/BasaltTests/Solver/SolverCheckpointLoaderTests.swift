import BasaltEnvs
import BasaltSolver
import BasaltSolverMLX
import Foundation
import MLX
import Testing

@Suite("TS-13 Unified Environment Tokens & HuggingFace Checkpoint Loader")
struct SolverCheckpointLoaderTests {
    @Test("UnifiedRubikEnv encodes 2x2..5x5 tokens cleanly and steps through moves")
    func unifiedRubikEncoding() throws {
        let expectedSizes = [(2, 24, 18), (3, 54, 18), (4, 96, 36), (5, 150, 45)]
        for (size, stickerCount, actionCount) in expectedSizes {
            var env = try UnifiedRubikEnv(size: size)
            #expect(env.observation.count == UnifiedSolverToken.observationLength)
            #expect(env.observation[0] == UnifiedSolverToken.envRubik)
            #expect(env.observation[1] == UnifiedSolverToken.varRubikBase + UInt8(size - 2))
            #expect(env.goalTokens(solverToMove: true).count == UnifiedSolverToken.goalLength)
            #expect(env.legalMask.isEmpty)
            let applied = env.scramble(depth: 3, seed: UInt64(size * 17))
            #expect(applied.count == 3)
            #expect(env.outcome == .ongoing)
            #expect(env.legalMask.count == actionCount)
            var faceCounts = [UInt8: Int]()
            for i in 0 ..< stickerCount {
                let tok = env.observation[2 + i]
                #expect((1 ... 6).contains(tok))
                faceCounts[tok, default: 0] += 1
            }
            for f in UInt8(1) ... 6 {
                #expect(faceCounts[f] == stickerCount / 6)
            }
        }
    }

    @Test("UnifiedBoardEnv matches Draughts100, Chess, and Chess960 castling contracts")
    func unifiedBoardEncoding() throws {
        let dEnv = UnifiedBoardEnv(draughts100: Draughts100())
        let dObs = dEnv.observation
        #expect(dObs[0] == UnifiedSolverToken.envDraughts100)
        #expect(dObs[1] == UnifiedSolverToken.varDraughts100)
        #expect(dObs[52] == 13)
        #expect(dObs[54] == 73)
        let dGoal = dEnv.goalTokens(solverToMove: false)
        #expect(dGoal[0] == UnifiedSolverToken.envDraughts100)
        #expect(dGoal[2] == 74)
        #expect(dGoal[3] == 10)

        let cStd = UnifiedBoardEnv(chess: Chess())
        let cObs = cStd.observation
        #expect(cObs[0] == UnifiedSolverToken.envChess)
        #expect(cObs[1] == UnifiedSolverToken.varChessStandard)
        #expect(cStd.legalMask.count == 20)

        let c960 = try UnifiedBoardEnv(chess: Chess(fischerRandomIndex: 0))
        let obs960 = c960.observation
        #expect(obs960[0] == UnifiedSolverToken.envChess)
        #expect(obs960[1] == UnifiedSolverToken.varChess960)
        #expect(c960.legalMask.count == 20)

        let kingSideAction = 4 * 73 + 2 * 7 + 1
        var castleEnv = try UnifiedBoardEnv(chess: Chess(fen: "r3k2r/8/8/8/8/8/8/R3K2R w HAha - 0 1", isChess960: true))
        #expect(castleEnv.legalMask.contains(kingSideAction))
        _ = try castleEnv.step(kingSideAction)
        #expect(castleEnv.outcome == .ongoing)
    }

    @Test("SolverCheckpointLoader throws missingFile for absent checkpoint dir")
    func missingCheckpointError() {
        let missing = FileManager.default.temporaryDirectory.appending(path: "nonexistent-\(UUID().uuidString)")
        #expect(throws: SolverCheckpointError.missingFile(missing.appending(path: "config.json").path)) {
            _ = try SolverCheckpointLoader.load(from: missing)
        }
    }

    @Test("SolverCheckpointLoader round-trips config + model weights and verifies self parity")
    func localCheckpointParityRoundTrip() throws {
        let tmpDir = FileManager.default.temporaryDirectory.appending(path: "ts13-ckpt-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmpDir) }
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)

        var mCfg = SolverModelConfig(spec: UnifiedSolverToken.baseSpec)
        mCfg.latentDimensions = 64
        mCfg.operatorDimensions = 32
        mCfg.attentionHeads = 4
        let phase1 = SolverDualLatentModel(config: mCfg, condLayers: 1, goalLayers: 1, seed: 7)
        let routerCfg = SystemTwoRouterConfig(ksClusters: 16, tacticalCount: 2, structuralCount: 2, topK: 2)
        let model = SolverSystemTwoModel(phase1: phase1, routerConfig: routerCfg, freezeActionHead: false)
        model.router.loadBias = [0.05, -0.02, 0.01, -0.04]
        let bankS = OnlineSphericalEMeansBank(config: SphericalEMeansConfig(clusters: 16, dimensions: 64, totalSteps: 100))
        let bankO = OnlineSphericalEMeansBank(config: SphericalEMeansConfig(clusters: 8, dimensions: 32, totalSteps: 100))
        bankS.update(MLXRandom.normal([32, 64], dtype: .float32, key: MLXRandom.key(11)))
        bankO.update(MLXRandom.normal([32, 32], dtype: .float32, key: MLXRandom.key(12)))
        let depthReg = DepthRegulatorModule(config: DepthRegulatorConfig(sigmaD: 0.68, dCap: 32.0))
        eval(model, bankS.sums, bankS.weights, bankO.sums, bankO.weights, depthReg)

        var tensors: [String: MLXArray] = [:]
        for (k, v) in model.parameters().flattened() { tensors[k] = v }
        tensors.merge(bankS.exportArrays(prefix: "ema_s")) { a, _ in a }
        tensors.merge(bankO.exportArrays(prefix: "ema_o")) { a, _ in a }
        tensors["depth_regulator.weights"] = depthReg.weights
        tensors["depth_regulator.bias"] = depthReg.bias
        tensors["stats.mu_e"] = MLXArray([Float(0.1)])
        tensors["stats.sigma_e2"] = MLXArray([Float(0.9)])
        try MLX.save(arrays: tensors, url: tmpDir.appending(path: "model.safetensors"))

        let cfgDict: [String: Any] = [
            "vocab_size": 128, "goal_vocab_size": 128, "observation_length": 160, "goal_length": 154,
            "action_count": 4672, "latent_dimensions": 64, "operator_dimensions": 32, "attention_heads": 4,
            "cond_layers": 1, "goal_layers": 1, "rollout_horizon": 8, "ks_clusters": 16, "ko_clusters": 8,
            "tactical_count": 2, "structural_count": 2, "top_k": 2, "bias_inside_softmax": false,
            "depth_regulator_sigma_d": 0.68, "depth_regulator_d_cap": 32.0,
            "router_load_bias": [0.05, -0.02, 0.01, -0.04], "step": 10, "stage_index": 1, "stage_name": "test",
        ]
        let cfgData = try JSONSerialization.data(withJSONObject: cfgDict, options: [.sortedKeys])
        try cfgData.write(to: tmpDir.appending(path: "config.json"))

        let fixtureURL = tmpDir.appending(path: "parity_fixture.safetensors")
        #expect(throws: SolverCheckpointError.missingFile(fixtureURL.path)) {
            _ = try SolverCheckpointLoader.verifyParity(checkpoint: try SolverCheckpointLoader.load(from: tmpDir), fixtureURL: fixtureURL)
        }
        try saveParityFixture(model: model, bankS: bankS, bankO: bankO, depthReg: depthReg, to: fixtureURL)

        let loaded = try SolverCheckpointLoader.load(from: tmpDir)
        #expect(loaded.config.stageName == "test")
        #expect(loaded.model.router.loadBias == [0.05, -0.02, 0.01, -0.04])
        #expect(loaded.depthConfig().dCap == 32.0)
        let report = try SolverCheckpointLoader.verifyParity(checkpoint: loaded, fixtureURL: fixtureURL)
        #expect(report.passed)
        #expect(report.routerIndicesMatch)
        #expect(report.maxAbsDiff <= 1e-5)

        let (actor, actorCfg, _) = try SolverCheckpointLoader.loadActor(from: tmpDir)
        #expect(actorCfg.step == 10)
        _ = actor
    }

    @Test("SolverCheckpointLoader root-only snapshot filter skips datasets, runs, and ckpt subfolders unless subfolder is explicit (#1268)")
    func checkpointSnapshotRootOnlyFiltering() {
        let repoFiles = [
            "config.json",
            "model.safetensors",
            "adapter_chess.safetensors",
            "adapter_rubik_3x3.safetensors",
            "README.md",
            "datasets/train.jsonl",
            "corpus/selfplay.parquet",
            "runs/run-1/metrics.json",
            "ckpt-80/config.json",
            "ckpt-80/model.safetensors",
        ]
        #expect(SolverCheckpointLoader.filterSnapshotFilenames(repoFiles) == [
            "config.json",
            "model.safetensors",
            "adapter_chess.safetensors",
            "adapter_rubik_3x3.safetensors",
            "README.md",
        ])
        #expect(SolverCheckpointLoader.filterSnapshotFilenames(repoFiles, subfolder: "ckpt-80") == [
            "ckpt-80/config.json",
            "ckpt-80/model.safetensors",
        ])
    }

    @Test(
        "HuggingFace goodmai/basalt-ts-v2-solver matches parity_fixture.safetensors within 1e-4",
        .enabled(if: ProcessInfo.processInfo.environment["BASALT_RUN_HF_SOLVER_PARITY"] != nil))
    func hfRemoteParityVerification() async throws {
        let rootURL = try await SolverCheckpointLoader.downloadCheckpoint(repoId: "goodmai/basalt-ts-v2-solver")
        let loaded = try SolverCheckpointLoader.load(from: rootURL)
        let fixture = rootURL.appending(path: "parity_fixture.safetensors")
        let report = try SolverCheckpointLoader.verifyParity(checkpoint: loaded, fixtureURL: fixture)
        #expect(report.routerIndicesMatch)
        #expect(report.maxAbsDiff <= 1e-4)
    }
}

extension SolverCheckpointLoaderTests {
    private func saveParityFixture(
        model: SolverSystemTwoModel,
        bankS: OnlineSphericalEMeansBank,
        bankO: OnlineSphericalEMeansBank,
        depthReg: DepthRegulatorModule,
        to url: URL
    ) throws {
        var env0 = try UnifiedRubikEnv(size: 2)
        _ = env0.scramble(depth: 2, seed: 5)
        let env1 = UnifiedBoardEnv(chess: Chess())
        let obs = MLXArray((env0.observation + env1.observation).map(Int32.init)).reshaped(2, UnifiedSolverToken.observationLength)
        let goal = MLXArray((env0.goalTokens(solverToMove: true) + env1.goalTokens(solverToMove: false)).map(Int32.init)).reshaped(2, UnifiedSolverToken.goalLength)
        let mot = MLXArray([Float(0.7), 0.3, 1.0, 0.4, 0.6, 0.0]).reshaped(2, 3)
        let masks = [env0.legalMask, env1.legalMask]
        var maskBools = [Bool](repeating: false, count: 2 * UnifiedSolverToken.actionCount)
        for row in 0 ..< 2 {
            masks[row].forEach { maskBools[row * UnifiedSolverToken.actionCount + $0] = true }
        }
        let maskArr = MLXArray(maskBools).reshaped(2, UnifiedSolverToken.actionCount)
        let zCond = model.phase1.emaCondEncoder(obs)
        let z0Goal = SolverMath.rmsNorm0(MLX.mean(model.phase1.goalEncoder.encodeGoalTokens(goal), axis: 1))
        let zSubInit = model.projectGoalToConditionSpace(z0Goal)
        let out = model.forwardStep(
            input: SystemTwoInput(zCond: zCond, zSub: zSubInit, z0Goal: z0Goal, motivation: mot),
            bankS: bankS, bankO: bankO, subgoalActive: true)
        let rawLogits = model.phase1.actionClassifier(out.operatorVector).asType(.float32)
        let (maskedLogits, probs) = try model.decodePolicy(operatorVector: out.operatorVector, legalMasks: masks)
        let normDist = clip(out.dWin / MLXArray(max(Float(1), depthReg.dCap)), min: 0, max: 1)
        let normEnt = out.router.entropy / MLXArray(max(Float(1e-6), Foundation.log(Float(max(2, model.router.expertCount)))))
        let dFeats = stacked([normDist, MLXArray(Float(1)) - mot[0..., 0], mot[0..., 1], normEnt], axis: -1)
        let depthPsi = depthReg.psi(features: dFeats)
        let allowed = MLXArray([Bool](repeating: true, count: 12)).reshaped(2, 6)
        let depthLogProbs = depthReg.logProbabilities(features: dFeats, allowedMask: allowed)
        eval(
            obs, goal, mot, maskArr, zCond, z0Goal, zSubInit, out.zTildeCond, out.zTildeSub, out.delta,
            out.operatorVector, out.router.selectedIndices, out.router.mixtureWeights, rawLogits,
            maskedLogits, probs, out.value, out.dWin, out.dLoss, out.updatedSubgoal, depthPsi, depthLogProbs)
        try MLX.save(arrays: [
            "obs_tokens": obs, "goal_tokens": goal, "motivation": mot, "legal_mask": maskArr,
            "expected_z_cond": zCond, "expected_z0_goal": z0Goal, "expected_z_sub_init": zSubInit,
            "expected_z_tilde_cond": out.zTildeCond, "expected_z_tilde_sub": out.zTildeSub,
            "expected_delta": out.delta, "expected_operator_vector": out.operatorVector,
            "expected_router_selected_indices": out.router.selectedIndices,
            "expected_router_mixture_weights": out.router.mixtureWeights,
            "expected_raw_logits": rawLogits, "expected_masked_logits": maskedLogits, "expected_probs": probs,
            "expected_value": out.value, "expected_d_win": out.dWin, "expected_d_loss": out.dLoss,
            "expected_updated_subgoal": out.updatedSubgoal, "expected_depth_psi": depthPsi,
            "expected_depth_log_probs": depthLogProbs,
        ], url: url)
    }
}
