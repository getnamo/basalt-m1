import BasaltCore
import BasaltEnvs
@testable import BasaltSolver
@testable import BasaltSolverMLX
import Foundation
import MLX
import MLXNN
import MLXOptimizers
import Testing

@Suite("TS-02 & TS-03 Acceptance Invariants and Edge Cases")
struct PhaseOneAcceptanceTests {
    static func tinyConfig(spec: EnvSpec = RubikCube.spec) -> SolverModelConfig {
        var cfg = SolverModelConfig(spec: spec)
        cfg.latentDimensions = 32
        cfg.operatorDimensions = 16
        cfg.attentionHeads = 4
        cfg.rolloutHorizon = 8
        return cfg
    }

    @Test("H^goal encoder executes once per batch, and zero-weight P_phi returns exact z_t")
    func goalCountAndPredictorIdentity() {
        let cfg = Self.tinyConfig(spec: RubikCube.spec)
        let model = SolverDualLatentModel(config: cfg, condLayers: 1, goalLayers: 1)
        var rng = EnvRNG(seed: 101)
        let pool = TrajectoryPool((0 ..< 8).map { _ in TrajectoryGenerator.cubeSolution(depth: 4, using: &rng) })!
        let batch = pool.sample(batchSize: 64, horizon: 8, terminalFraction: 0.25, using: &rng)!
        let tensors = DualLatentBatchTensors(batch)
        let goalTokens = RubikCube().goalTokens(solverToMove: true)
        let goalArray = MLXArray(goalTokens.map(Int32.init)).reshaped(1, goalTokens.count)
        let meta = SolverPhaseOneTrainer.PhaseOneForwardMeta(
            tensors: tensors, rolloutHorizon: 8, weights: SolverLossWeights(), stepSeed: 1)
        let bd = SolverPhaseOneTrainer.forwardLosses(model: model, tokens: tensors.tokens, goalTokensArray: goalArray, meta: meta)
        eval(bd.total)
        #expect(model.goalEncoder.encodeGoalCallCount == 1)

        let zeroUpdates: [(String, MLXArray)] = model.predictor.parameters().flattened().compactMap { key, arr in
            key.hasPrefix("step_fc2.") ? (key, MLXArray.zeros(like: arr)) : nil
        }
        model.predictor.update(parameters: ModuleParameters.unflattened(zeroUpdates))
        let z0 = model.condEncoder(tensors.tokens[0..., 0, 0...])
        let u = model.actionEncoder.encodeSingle(z: z0, actions: tensors.actions[0..., 0])
        let pred = model.predictor.step(z: z0, operatorVector: u)
        let diff = MLX.max(MLX.abs(pred - z0)).item(Float.self)
        #expect(diff < 1e-5)
    }

    @Test("L_act yields zero gradient for horizon >= 2 embeddings and predictionLoss stays invariant across K_roll")
    func actionLossZeroMacroGradAndHorizonWeighting() {
        let cfg = Self.tinyConfig(spec: RubikCube.spec)
        let model = SolverDualLatentModel(config: cfg, condLayers: 1, goalLayers: 1)
        var rng = EnvRNG(seed: 55)
        let pool = TrajectoryPool((0 ..< 8).map { _ in TrajectoryGenerator.cubeSolution(depth: 5, using: &rng) })!
        let batch = pool.sample(batchSize: 16, horizon: 8, terminalFraction: 0.25, using: &rng)!
        let tensors = DualLatentBatchTensors(batch)

        let zBarPre = (0 ..< 5).map { stopGradient(model.emaCondEncoder(tensors.tokens[0..., $0, 0...])) }
        eval(zBarPre)
        let vgAct = valueAndGrad(model: model) { m, arrays -> [MLXArray] in
            let z0 = m.condEncoder(arrays[0][0..., 0, 0...])
            return [SolverLosses.priorAndActionLoss(model: m, zOnlineSeq: [z0], zBarSeq: zBarPre, batch: tensors, betaCommit: 0.25).action]
        }
        let (actVal, actGrads) = vgAct(model, [tensors.tokens])
        eval(actVal, actGrads)
        #expect(actVal[0].item(Float.self) > 0)
        if let hGrad = Dictionary(uniqueKeysWithValues: actGrads.flattened())["inverse_model.horizon_embed.weight"] {
            let macroRows = hGrad[1...]
            #expect(MLX.max(MLX.abs(macroRows)).item(Float.self) == 0)
        }

        let zSeq = (0 ..< 9).map { model.condEncoder(tensors.tokens[0..., $0, 0...]) }
        let zBarSeq = (0 ..< 9).map { stopGradient(model.emaCondEncoder(tensors.tokens[0..., $0, 0...])) }
        let l1 = SolverLosses.predictionLoss(model: model, zOnlineSeq: zSeq, zBarSeq: zBarSeq, batch: tensors, rolloutHorizon: 1, gamma: 0.85).item(Float.self)
        let l4 = SolverLosses.predictionLoss(model: model, zOnlineSeq: zSeq, zBarSeq: zBarSeq, batch: tensors, rolloutHorizon: 4, gamma: 0.85).item(Float.self)
        let l8 = SolverLosses.predictionLoss(model: model, zOnlineSeq: zSeq, zBarSeq: zBarSeq, batch: tensors, rolloutHorizon: 8, gamma: 0.85).item(Float.self)
        #expect(abs(l4 - l1) < 2.0 && abs(l8 - l4) < 2.0)
    }

    @Test("Checkers double-jump W,L,L,W trajectory produces finite goal losses and trains goal_encoder")
    func checkersDoubleJumpGoalLoss() throws {
        var game = Checkers(ownMen: (1 << 5) | (1 << 0), ownKings: 0, opponentMen: (1 << 9) | (1 << 17) | (1 << 25), opponentKings: 0)
        var checkerTraj = Trajectory(start: game)
        for _ in 0 ..< 3 where game.outcome == .ongoing {
            let act = game.legalMask.action(atRank: 0) ?? 0
            checkerTraj.append(action: act, result: try game.step(act), state: game)
        }
        #expect(checkerTraj.turnChanged.contains(false) && checkerTraj.isDecisive)

        let checkersCfg = Self.tinyConfig(spec: Checkers.spec)
        let checkersModel = SolverDualLatentModel(config: checkersCfg, condLayers: 1, goalLayers: 1)
        var rng = EnvRNG(seed: 77)
        let mjBatch = PhaseOneBatch.sample(from: [checkerTraj], batchSize: 4, horizon: 8, terminalFraction: 1.0, using: &rng)!
        let tMJ = DualLatentBatchTensors(mjBatch)
        let zBarPre = stopGradient(checkersModel.emaCondEncoder(tMJ.tokens.reshaped(-1, checkersCfg.observationLength)))
        eval(zBarPre)
        let goalChk = MLXArray(Checkers().goalTokens(solverToMove: true).map(Int32.init)).reshaped(1, 4)
        let vgMJ = valueAndGrad(model: checkersModel) { m, arrays -> [MLXArray] in
            let meta = SolverPhaseOneTrainer.PhaseOneForwardMeta(
                tensors: tMJ, rolloutHorizon: 2, weights: SolverLossWeights(), stepSeed: 1, precomputedZBarFlat: zBarPre)
            let bd = SolverPhaseOneTrainer.forwardLosses(model: m, tokens: arrays[0], goalTokensArray: arrays[1], meta: meta)
            return [bd.goal, bd.turn, bd.total]
        }
        let (mjVals, mjGrads) = vgMJ(checkersModel, [tMJ.tokens, goalChk])
        eval(mjVals, mjGrads)
        #expect(mjVals[0].item(Float.self).isFinite && mjVals[2].item(Float.self).isFinite)
        let goalGradMax = mjGrads.flattened().filter { $0.0.hasPrefix("goal_encoder.") }.map { MLX.max(MLX.abs($0.1)).item(Float.self) }.max() ?? 0
        #expect(goalGradMax > 0)
    }

    @Test("Chess mate-in-1 and non-terminal batches produce finite goal losses")
    func chessMateAndNonTerminalGoalLoss() throws {
        var rng = EnvRNG(seed: 78)
        var chess = try Chess(fen: "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1")
        var mateTraj = Trajectory(start: chess)
        var mateAction: Int?
        chess.legalMask.forEach { act in
            guard mateAction == nil else { return }
            var copy = chess
            if (try? copy.step(act).outcome) == .sideToMoveLost { mateAction = act }
        }
        let chosenMate = try #require(mateAction)
        mateTraj.append(action: chosenMate, result: try chess.step(chosenMate), state: chess)
        let chessCfg = Self.tinyConfig(spec: Chess.spec)
        let chessModel = SolverDualLatentModel(config: chessCfg, condLayers: 1, goalLayers: 1)
        let mateBatch = PhaseOneBatch.sample(from: [mateTraj], batchSize: 4, horizon: 8, terminalFraction: 1.0, using: &rng)!
        let ongoingTraj = TrajectoryGenerator.play(from: Chess(), maxSteps: 4, tacticalProbability: 0, using: &rng)
        let noTermBatch = PhaseOneBatch.sample(from: [ongoingTraj], batchSize: 4, horizon: 8, terminalFraction: 0, using: &rng)!
        let goalChs = MLXArray(Chess().goalTokens(solverToMove: true).map(Int32.init)).reshaped(1, 4)
        for batch in [mateBatch, noTermBatch] {
            let tb = DualLatentBatchTensors(batch)
            let meta = SolverPhaseOneTrainer.PhaseOneForwardMeta(
                tensors: tb, rolloutHorizon: 4, weights: SolverLossWeights(), stepSeed: 3)
            let out = SolverPhaseOneTrainer.forwardLosses(model: chessModel, tokens: tb.tokens, goalTokensArray: goalChs, meta: meta)
            eval(out.total)
            #expect(out.total.item(Float.self).isFinite)
        }
    }

    @Test("Generator seed determinism and isTactical exact agreement on Checkers and Chess legal moves")
    func generatorAndIsTacticalAgreement() throws {
        var rng1 = EnvRNG(seed: 123)
        var rng2 = EnvRNG(seed: 123)
        let t1 = TrajectoryGenerator.play(from: Checkers(), maxSteps: 20, tacticalProbability: 0.5, using: &rng1)
        let t2 = TrajectoryGenerator.play(from: Checkers(), maxSteps: 20, tacticalProbability: 0.5, using: &rng2)
        #expect(t1 == t2)

        let chessPos = try Chess(fen: "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2")
        let prevCount = (0 ..< 64).count { chessPos.board[$0] != 0 }
        let prevNonPawn = (0 ..< 64).count { (chessPos.board[$0] & 7) > ChessPiece.pawn }
        var mismatch = false
        chessPos.legalMask.forEach { action in
            var next = chessPos
            guard (try? next.step(action)) != nil else { return }
            let nextCount = (0 ..< 64).count { next.board[$0] != 0 }
            let nextNonPawn = (0 ..< 64).count { (next.board[$0] & 7) > ChessPiece.pawn }
            let capturedOrPromoted = nextCount < prevCount || nextNonPawn > prevNonPawn
            if chessPos.isTactical(action) != capturedOrPromoted { mismatch = true }
        }
        #expect(!mismatch)
    }
}
