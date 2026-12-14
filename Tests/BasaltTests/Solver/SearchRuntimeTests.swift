import BasaltEnvs
import BasaltSolver
@testable import BasaltSolverMLX
import Foundation
import Testing

@Suite("TS-05 SolverLatentActor Runtime Coverage & Budget Invariants (d=32)")
struct SearchRuntimeTests {
    static func buildActor(spec: EnvSpec) -> SolverLatentActor {
        var cfg = SolverModelConfig(spec: spec)
        cfg.latentDimensions = 32
        cfg.operatorDimensions = 16
        cfg.attentionHeads = 4
        return SolverLatentActor(modelConfig: cfg, ksClusters: 8, koClusters: 8, seed: 1)
    }

    @Test("SolverLatentActor runs D_t=1 (0 sims) and D_t>1 tree search on Rubik & Checkers within budget and releases cleanly")
    func actorSearchOptionsAndBudget() async throws {
        let actor = Self.buildActor(spec: RubikCube.spec)
        await actor.resetGoal(goalTokens: RubikCube().goalTokens(solverToMove: true))
        var rng = EnvRNG(seed: 12)
        let (cube, _) = RubikCube.scramble(depth: 3, using: &rng)
        let mot = MotivationOutput(focus: 0.5, curiosity: 0, shift: 0, resetToGlobalGoal: false, rho: 0, branchPruneRate: 0)

        var budget0 = SolverResourceBudget(totalFlops: 30, flopsBase: 25, flopsPerSim: 10)
        let res0 = try await actor.searchMove(state: cube, motivation: mot, depthConfig: DepthRegulatorConfig(), budget: &budget0)
        #expect(res0.depthChosen == 1 && res0.envSteps == 0 && res0.flopsSpent == 25 && budget0.remainingFlops >= 0)

        var budgetFull = SolverResourceBudget(totalFlops: 1000, flopsBase: 25, flopsPerSim: 10)
        let resFull = try await actor.searchMove(
            state: cube, motivation: mot,
            depthConfig: DepthRegulatorConfig(weights: DepthRegulatorWeights(distance: 0, focus: 0, curiosity: 0, entropy: 0), bias: 0.4),
            budget: &budgetFull)
        #expect(resFull.depthChosen == 8 && resFull.envSteps > 0 && budgetFull.remainingFlops >= 0)
        await actor.releaseResources()

        let chkActor = Self.buildActor(spec: Checkers.spec)
        await chkActor.resetGoal(goalTokens: Checkers().goalTokens(solverToMove: true))
        var bChk = SolverResourceBudget(totalFlops: 1000, flopsBase: 25, flopsPerSim: 10)
        let motShift = MotivationOutput(focus: 0.5, curiosity: 0.2, shift: 1, resetToGlobalGoal: false, rho: 0.1, branchPruneRate: 0)
        let resChk = try await chkActor.searchMove(
            state: Checkers(), motivation: motShift,
            depthConfig: DepthRegulatorConfig(weights: DepthRegulatorWeights(distance: 0, focus: 0, curiosity: 0, entropy: 0), bias: -0.5),
            budget: &bChk, options: SearchStepOptions(sampleDepth: true, useEncoderInsteadOfPredictor: true, temperature: 0.5))
        #expect(resChk.flopsSpent >= 25 && resChk.chosenAction >= 0 && resChk.chosenAction < Checkers.spec.actionCount)
        let motReset = MotivationOutput(focus: 0.5, curiosity: 0, shift: 0, resetToGlobalGoal: true, rho: 0, branchPruneRate: 0)
        var bGreedy = SolverResourceBudget(totalFlops: 30, flopsBase: 25, flopsPerSim: 10)
        let resGreedy = try await chkActor.searchMove(
            state: Checkers(), motivation: motReset, depthConfig: DepthRegulatorConfig(), budget: &bGreedy,
            options: SearchStepOptions(sampleDepth: false, useEncoderInsteadOfPredictor: false, temperature: 0.5))
        #expect(resGreedy.depthChosen == 1 && resGreedy.envSteps == 0)
        await chkActor.releaseResources()
    }
}
