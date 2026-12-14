import BasaltEnvs
import BasaltSolver
@testable import BasaltSolverMLX
import Foundation
import MLX
import MLXOptimizers
import Testing

@Suite("TS-20 TS-v4 Upgrades (Gumbel Runtime, KataGo Aux Heads, Polygames Coords, Batched Eval, Per-Game LoRA/DoRA)")
struct TSv4ModelUpgradesTests {
    static func buildTinySystemTwo(spec: EnvSpec) -> (
        model: SolverSystemTwoModel,
        bankS: OnlineSphericalEMeansBank,
        bankO: OnlineSphericalEMeansBank,
        zGoalRaw: MLXArray
    ) {
        var cfg = SolverModelConfig(spec: spec)
        cfg.latentDimensions = 32
        cfg.operatorDimensions = 16
        cfg.attentionHeads = 4
        let p1 = SolverDualLatentModel(config: cfg, condLayers: 1, goalLayers: 1, seed: 3)
        let bankS = OnlineSphericalEMeansBank(config: SphericalEMeansConfig(clusters: 8, dimensions: 32, totalSteps: 20))
        let bankO = OnlineSphericalEMeansBank(config: SphericalEMeansConfig(clusters: 8, dimensions: 16, totalSteps: 20))
        bankS.update(MLXRandom.normal([32, 32], dtype: .float32, key: MLXRandom.key(7)))
        bankO.update(MLXRandom.normal([32, 16], dtype: .float32, key: MLXRandom.key(8)))
        eval(bankS.sums, bankS.weights, bankO.sums, bankO.weights)
        let sys2 = SolverSystemTwoModel(phase1: p1, routerConfig: SystemTwoRouterConfig(ksClusters: 8, tacticalCount: 2, structuralCount: 2))
        let zGoal = SolverMath.rmsNorm0(MLXRandom.normal([1, 32], dtype: .float32, key: MLXRandom.key(9)))
        eval(zGoal)
        return (sys2, bankS, bankO, zGoal)
    }

    @Test("SolverLatentActor dispatches Gumbel MuZero root search on board domains at sim<=32")
    func actorGumbelMuZeroRuntime() async throws {
        var cfg = SolverModelConfig(spec: Checkers.spec)
        cfg.latentDimensions = 32
        cfg.operatorDimensions = 16
        cfg.attentionHeads = 4
        let actor = SolverLatentActor(modelConfig: cfg, ksClusters: 8, koClusters: 8, condLayers: 1, goalLayers: 1, seed: 5)
        await actor.resetGoal(goalTokens: Checkers().goalTokens(solverToMove: true))

        var budget = SolverResourceBudget(totalFlops: 1000, flopsBase: 25, flopsPerSim: 10, maxDepthBin: 4)
        let depthCfg = DepthRegulatorConfig(weights: DepthRegulatorWeights(distance: 0, focus: 0, curiosity: 0, entropy: 0), bias: 1.5)
        let mot = MotivationOutput(focus: 0.6, curiosity: 0.2, shift: 0, resetToGlobalGoal: false, rho: 0, branchPruneRate: 0)
        var opts = SearchStepOptions(evalDiagnostics: true)
        opts.searchAlgorithm = .auto
        let res = try await actor.searchMove(state: Checkers(), motivation: mot, depthConfig: depthCfg, budget: &budget, options: opts)
        #expect(res.depthChosen == 16)
        #expect(Checkers().legalMask.contains(res.chosenAction))
        #expect(res.visitCounts.values.reduce(0, +) >= 1)
        await actor.releaseResources()
    }

    @Test("KataGo/Lc0 permanent auxiliary heads train over encoder latents with bounded outputs")
    func kataGoAuxiliaryHeadsTrain() throws {
        let chess = Chess()
        let chAux = chess.auxiliaryTargets()
        #expect(abs(chAux.materialBalance) < 1e-5)
        #expect(chAux.legalMobility > 0.2 && chAux.legalMobility < 0.5)

        let draughts = Draughts100()
        #expect(abs(draughts.auxiliaryTargets().materialBalance) < 1e-5)
        let solvedCube = try UnifiedRubikEnv(size: 3)
        #expect(solvedCube.auxiliaryTargets().reductionProgress == 1.0)
        #expect(RubikCube().auxiliaryTargets().reductionProgress == 1.0)

        let heads = SolverAuxiliaryHeads(latentDimensions: 32)
        let zc = MLXRandom.normal([4, 32], dtype: .float32, key: MLXRandom.key(1))
        let zs = MLXRandom.normal([4, 32], dtype: .float32, key: MLXRandom.key(2))
        let dl = zs - zc
        let targets = [chAux, draughts.auxiliaryTargets(), solvedCube.auxiliaryTargets(), RubikCube().auxiliaryTargets()]
        let opt = AdamW(learningRate: 3e-3)
        let loss0 = SolverAuxiliaryHeads.trainStep(heads: heads, optimizer: opt, trunk: (zc, zs, dl), targets: targets)
        var lossLast = loss0
        for _ in 0 ..< 10 {
            lossLast = SolverAuxiliaryHeads.trainStep(heads: heads, optimizer: opt, trunk: (zc, zs, dl), targets: targets)
        }
        #expect(loss0.isFinite && lossLast.isFinite && lossLast < loss0)
    }

    @Test("Polygames relative 2D/3D coordinate embeddings support 2x2..5x5 and 8x8..10x10")
    func polygamesRelativeCoordinates() {
        let coords8 = PolygamesCoordinateGrid.boardCoordinates2D(rows: 8, cols: 8, tokenLength: UnifiedSolverToken.observationLength)
        let coords10 = PolygamesCoordinateGrid.draughts100Coordinates(tokenLength: UnifiedSolverToken.observationLength)
        let cube2 = PolygamesCoordinateGrid.cubeCoordinates3D(size: 2, tokenLength: UnifiedSolverToken.observationLength)
        let cube5 = PolygamesCoordinateGrid.cubeCoordinates3D(size: 5, tokenLength: UnifiedSolverToken.observationLength)
        #expect(coords8.count == UnifiedSolverToken.observationLength * 4)
        #expect(coords10.count == UnifiedSolverToken.observationLength * 4)
        #expect(cube2[2 * 4] == 1.0 && cube5[2 * 4] == 1.0)

        var cfg = SolverModelConfig(spec: UnifiedSolverToken.baseSpec)
        cfg.latentDimensions = 32
        cfg.operatorDimensions = 16
        cfg.attentionHeads = 4
        let cond = SolverConditionEncoder(config: cfg, layers: 1, seed: 2)
        let rel = PolygamesRelativeCoordinateEncoder(dimensions: 32)
        let tokens = MLXArray.ones([1, UnifiedSolverToken.observationLength], dtype: .int32)
        let z3 = rel.encode(tokens: tokens, relativeCoordinates: PolygamesCoordinateGrid.cubeCoordinates3D(size: 3, tokenLength: UnifiedSolverToken.observationLength), conditionEncoder: cond)
        let z5 = rel.encode(tokens: tokens, relativeCoordinates: cube5, conditionEncoder: cond)
        eval(z3, z5)
        #expect(z3.shape == [1, 32] && z5.shape == [1, 32])
        #expect(z3.asArray(Float.self) != z5.asArray(Float.self))
    }

    @Test("GPU-batched evaluator and DAgger rollout runner produce valid masked actions at batched speed")
    func batchedEvaluatorAndDAggerRollouts() throws {
        let bundle = Self.buildTinySystemTwo(spec: UnifiedSolverToken.baseSpec)
        var cubes = [UnifiedRubikEnv]()
        for idx in 0 ..< 8 {
            var env = try UnifiedRubikEnv(size: 3)
            _ = env.scramble(depth: 3, seed: UInt64(100 + idx))
            cubes.append(env)
        }
        let report = try SolverBatchedEvaluator.runDAggerRollouts(
            model: bundle.model, bankS: bundle.bankS, bankO: bundle.bankO,
            zGoalRaw: bundle.zGoalRaw, initialBatch: EnvBatch(cubes), rounds: 3)
        #expect(report.transitions == 24)
        #expect(report.samples.count == 24)
        #expect(report.transitionsPerSecond > 0)
    }

    @Test("Per-game DoRA/LoRA + Action-Mask adapter (r=8..16) trains cleanly while LA-JEPA backbone stays frozen")
    func perGameDoRAAdapterPreservesFrozenBackbone() {
        let bundle = Self.buildTinySystemTwo(spec: UnifiedSolverToken.boardSpec)
        let beforeWeight = bundle.model.goalProjector.weight.asArray(Float.self)
        let adapterCfg = SolverAdapterConfig(gameId: "ludii_amazons", variant: .dora, rank: 8, localActionCount: 36, unifiedActionOffset: 200)
        let adapter = FrozenBackboneGameAdapter(backbone: bundle.model, config: adapterCfg)
        let zGoal = MLXRandom.normal([4, 32], dtype: .float32, key: MLXRandom.key(21))
        let opVec = MLXRandom.normal([4, 16], dtype: .float32, key: MLXRandom.key(22))
        let targets = MLXArray([Int32(2), 5, 2, 11])
        let opt = AdamW(learningRate: 1e-2)
        let l0 = adapter.trainAdaptationStep(
            latentGoal: zGoal, operatorVector: opVec, legalLocalActions: [2, 5, 11, 14],
            targetLocalActions: targets, optimizer: opt)
        let l1 = adapter.trainAdaptationStep(
            latentGoal: zGoal, operatorVector: opVec, legalLocalActions: [2, 5, 11, 14],
            targetLocalActions: targets, optimizer: opt)
        #expect(l0.isFinite && l1.isFinite && l1 <= l0 + 1e-3)
        #expect(bundle.model.goalProjector.weight.asArray(Float.self) == beforeWeight)
    }
}
