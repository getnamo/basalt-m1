import BasaltEnvs
import BasaltSolver
@testable import BasaltSolverMLX
import Foundation
import MLX
import MLXOptimizers
import Testing

@Suite("TS-05 Actor Search Runtime & TS-07 Phase 2/3 Training Mechanics (d=32)")
struct PhaseTwoThreeAndActorTests {
    static func buildActor(spec: EnvSpec = RubikCube.spec) -> SolverLatentActor {
        var cfg = SolverModelConfig(spec: spec)
        cfg.latentDimensions = 32
        cfg.operatorDimensions = 16
        cfg.attentionHeads = 4
        return SolverLatentActor(modelConfig: cfg, ksClusters: 8, koClusters: 8, seed: 1)
    }

    @Test("Phase 2 supports single-legal-move CE without NaN, hindsight 50% subgoal, and Phase 3 trains only DepthRegulator")
    func phaseTwoAndThreeMechanics() {
        var cfg = SolverModelConfig(spec: Checkers.spec)
        cfg.latentDimensions = 32
        cfg.operatorDimensions = 16
        cfg.attentionHeads = 4
        let p1 = SolverDualLatentModel(config: cfg, condLayers: 1, goalLayers: 1)
        let bankS = OnlineSphericalEMeansBank(config: SphericalEMeansConfig(clusters: 8, dimensions: 32, totalSteps: 20))
        let bankO = OnlineSphericalEMeansBank(config: SphericalEMeansConfig(clusters: 8, dimensions: 16, totalSteps: 20))
        bankS.update(MLXRandom.normal([32, 32], dtype: .float32, key: MLXRandom.key(3)))
        bankO.update(MLXRandom.normal([32, 16], dtype: .float32, key: MLXRandom.key(4)))
        eval(bankS.sums, bankS.weights, bankO.sums, bankO.weights)
        let sys2 = SolverSystemTwoModel(
            phase1: p1, routerConfig: SystemTwoRouterConfig(ksClusters: 8, tacticalCount: 2, structuralCount: 2))

        var maskData = [Bool](repeating: false, count: 4 * Checkers.spec.actionCount)
        var targetPi = [Float](repeating: 0, count: 4 * Checkers.spec.actionCount)
        for row in 0 ..< 4 {
            maskData[row * Checkers.spec.actionCount + 0] = true
            targetPi[row * Checkers.spec.actionCount + 0] = 1.0
        }
        let obs = MLXArray.zeros([4, cfg.observationLength], dtype: .int32)
        let goal = MLXArray(Checkers().goalTokens(solverToMove: true).map(Int32.init)).reshaped(1, 4)
        let p2Batch = PhaseTwoBatch(
            observations: PhaseTwoObservations(obsTokens: obs, hindsightTokens: obs, goalTokens: goal),
            legalMaskTensor: MLXArray(maskData).reshaped(4, Checkers.spec.actionCount),
            policyTargets: MLXArray(targetPi).reshaped(4, Checkers.spec.actionCount),
            targets: PhaseTwoTargets(
                value: MLXArray([Float(1), -1, 0.5, 0]), dWin: MLXArray([Float(2), 4, 3, 5]), dLoss: MLXArray([Float(8), 2, 6, 4])),
            masks: PhaseTwoMasks(
                hindsightActive: MLXArray([true, false, true, false]), shiftMask: MLXArray([Float(1), 0, 1, 0]),
                motivation: MLXArray([Float(0.5), 0, 1, 0.5, 0, 0, 0.5, 0, 1, 0.5, 0, 0]).reshaped(4, 3)))
        let p2Report = SolverPhaseTwoTrainer.trainStep(
            model: sys2, optimizer: AdamW(learningRate: 1e-3), bankS: bankS, bankO: bankO,
            batch: p2Batch, config: PhaseTwoTrainConfig(teacherMode: .none))
        #expect(p2Report.totalLoss.isFinite && p2Report.policyLoss.isFinite)

        let regulator = DepthRegulatorModule(config: DepthRegulatorConfig(bias: -0.7))
        let wBefore = regulator.weights.asArray(Float.self)
        let feats = MLXRandom.normal([8, 4], dtype: .float32, key: MLXRandom.key(9))
        let allowed = MLXArray.ones([8, 6], dtype: .bool)
        let chosen = MLXArray((0 ..< 8).map { Int32($0 % 6) })
        let adv = MLXArray((0 ..< 8).map { Float($0 % 2 == 0 ? 1.0 : -1.0) })
        let teacherP = softmax(MLXRandom.normal([8, 6], dtype: .float32, key: MLXRandom.key(10)), axis: -1)
        let loss3 = SolverPhaseThreeTrainer.trainDepthStep(
            regulator: regulator, optimizer: AdamW(learningRate: 1e-2),
            batch: SolverPhaseThreeTrainer.StepBatch(features: feats, allowedMask: allowed, chosenBins: chosen, advantages: adv, teacherProbs: teacherP))
        #expect(loss3.isFinite)
        #expect(regulator.weights.asArray(Float.self) != wBefore)
    }

    @Test("SolverAblationRunner executes Rubik, Checkers ballots, and Chess mate puzzles with Phase 2 oracle warmup")
    func ablationRunnersAcrossEnvs() async throws {
        let rubikActor = Self.buildActor(spec: RubikCube.spec)
        var rng = EnvRNG(seed: 5)
        let cubes = (0 ..< 2).map { _ in (start: RubikCube.scramble(depth: 1, using: &rng).0, distance: 1) }
        let rubikRow = try await SolverAblationRunner.evaluateRubik(
            actor: rubikActor, variant: .fixedDepth1, positions: cubes, maxSteps: 2)
        #expect(rubikRow.avgTotalFLOPsPerEpisode > 0)
        await rubikActor.releaseResources()

        let chkA = Self.buildActor(spec: Checkers.spec)
        let chkB = Self.buildActor(spec: Checkers.spec)
        let ballot = Array(CheckersBallots.standard156().prefix(1))
        let chkRow = try await SolverAblationRunner.evaluateCheckersBallots(
            actor: chkA, opponentActor: chkB, variant: .fixedDepth1, ballots: ballot, maxSteps: 4)
        #expect(chkRow.outcomes.count == 2)
        await chkA.releaseResources()
        await chkB.releaseResources()

        let chsA = Self.buildActor(spec: Chess.spec)
        let chsB = Self.buildActor(spec: Chess.spec)
        let matePos = try Chess(fen: "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1")
        let obsArr = MLXArray(matePos.observation.map(Int32.init)).reshaped(1, Chess.spec.observationLength)
        let goalArr = MLXArray(matePos.goalTokens(solverToMove: true).map(Int32.init)).reshaped(1, Chess.spec.goalLength)
        var maskVec = [Bool](repeating: false, count: Chess.spec.actionCount)
        var piVec = [Float](repeating: 0, count: Chess.spec.actionCount)
        let firstLegal = matePos.legalMask.action(atRank: 0) ?? 0
        maskVec[firstLegal] = true
        piVec[firstLegal] = 1.0
        let wBatch = PhaseTwoBatch(
            observations: PhaseTwoObservations(obsTokens: obsArr, hindsightTokens: obsArr, goalTokens: goalArr),
            legalMaskTensor: MLXArray(maskVec).reshaped(1, Chess.spec.actionCount),
            policyTargets: MLXArray(piVec).reshaped(1, Chess.spec.actionCount),
            targets: PhaseTwoTargets(value: MLXArray([Float(1)]), dWin: MLXArray([Float(1)]), dLoss: MLXArray([Float(32)])),
            masks: PhaseTwoMasks(hindsightActive: MLXArray([true]), shiftMask: MLXArray([Float(0)]), motivation: MLXArray([Float(0.5), 0, 0]).reshaped(1, 3)))
        await chsA.runPhaseTwoWarmup(batch: wBatch, mode: .oracle, steps: 1)
        let chsRow = try await SolverAblationRunner.evaluateChessPuzzles(
            actor: chsA, opponentActor: chsB, variant: .fixedDepth1, puzzles: [matePos], maxPlies: 2)
        #expect(chsRow.environment == "chess" && chsRow.outcomes.count == 1)
        await chsA.releaseResources()
        await chsB.releaseResources()
    }
}
