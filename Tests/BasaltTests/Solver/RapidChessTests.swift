import BasaltEnvs
import BasaltSolver
@testable import BasaltSolverMLX
import Foundation
import Testing

@Suite("Rapid 8x8 Chess policy, budget caps, search deadline timeout, and Chess960 evaluation")
struct RapidChessTests {
    static func buildChessActor() -> SolverLatentActor {
        var cfg = SolverModelConfig(spec: Chess.spec)
        cfg.latentDimensions = 32
        cfg.operatorDimensions = 16
        cfg.attentionHeads = 4
        return SolverLatentActor(modelConfig: cfg, ksClusters: 8, koClusters: 8, seed: 3)
    }

    @Test("Rapid presets, clock increment/flag-fall, 8x8 time allocation, and SolverResourceBudget caps work deterministically")
    func rapidPresetsClockAndBudgetCaps() {
        #expect(RapidTimePreset.bullet1p0.timeControl == RapidTimeControl(initialMilliseconds: 60_000, incrementMilliseconds: 0))
        #expect(RapidTimePreset.rapid3p2.timeControl == RapidTimeControl(initialMilliseconds: 180_000, incrementMilliseconds: 2_000))
        #expect(RapidTimePreset.rapid5p0.timeControl == RapidTimeControl(initialMilliseconds: 300_000, incrementMilliseconds: 0))
        #expect(RapidTimePreset.fastEval.timeControl == RapidTimeControl(initialMilliseconds: 15_000, incrementMilliseconds: 200))

        var clock = RapidClockState(control: RapidTimePreset.rapid3p2.timeControl)
        #expect(clock.formattedClock(whiteToMove: true) == "03:00")
        let move1OK = clock.recordMove(whiteToMove: true, elapsedMilliseconds: 5_000)
        #expect(move1OK)
        #expect(clock.whiteRemainingMilliseconds == 177_000)

        clock.blackRemainingMilliseconds = 500
        let move2OK = clock.recordMove(whiteToMove: false, elapsedMilliseconds: 600)
        #expect(!move2OK)
        #expect(clock.blackRemainingMilliseconds == 0 && clock.isFlagged(whiteToMove: false))

        let budget = SolverResourceBudget(maxSteps: 10, totalFlops: 10_000, flopsBase: 25, flopsPerSim: 10, maxFlopsPerMove: 120, maxDepthBin: 4)
        #expect(budget.stepCost(forDepthIndex: 3) == 105)
        #expect(budget.activeStepMaxDepthBin == 3)
        #expect(budget.isBinAllowed(3) && !budget.isBinAllowed(4))

        let plenty = RapidTimeControlPolicy.allocateMove(
            clock: RapidClockState(control: RapidTimePreset.rapid5p0.timeControl),
            whiteToMove: true, ply: 4, control: RapidTimePreset.rapid5p0.timeControl, budget: budget)
        #expect(plenty.maxDepthBin == 3 && plenty.hardMilliseconds > plenty.softMilliseconds)

        var lowClock = RapidClockState(control: RapidTimePreset.bullet1p0.timeControl)
        lowClock.whiteRemainingMilliseconds = 600
        let emergency = RapidTimeControlPolicy.allocateMove(
            clock: lowClock, whiteToMove: true, ply: 40, control: RapidTimePreset.bullet1p0.timeControl, budget: budget)
        #expect(emergency.maxDepthBin == 0 && emergency.maxFlopsForMove == 25)

        var cappedBudget = SolverResourceBudget(maxSteps: 1, totalFlops: 500, flopsBase: 25, flopsPerSim: 10, maxFlopsPerMove: 45, maxDepthBin: 2)
        let cap2 = cappedBudget.consume(depthIndex: 2)
        let cap1 = cappedBudget.consume(depthIndex: 1)
        let cap0 = cappedBudget.consume(depthIndex: 0)
        #expect(!cap2)
        #expect(cap1)
        #expect(!cap0)
    }

    @Test("SolverLatentActor enforces budget.consume failure and moveDeadline timeout cleanly")
    func searchRuntimeBudgetCheckAndDeadlineTimeout() async throws {
        let actor = Self.buildChessActor()
        await actor.resetGoal(goalTokens: Chess().goalTokens(solverToMove: true))
        let pos = try Chess(fischerRandomIndex: 284)
        let mot = MotivationOutput(focus: 0.5, curiosity: 0, shift: 0, resetToGlobalGoal: false, rho: 0, branchPruneRate: 0)

        var zeroStepBudget = SolverResourceBudget(maxSteps: 0, totalFlops: 1000, flopsBase: 25, flopsPerSim: 10)
        await #expect(throws: SolverDecodeError.self) {
            try await actor.searchMove(state: pos, motivation: mot, depthConfig: DepthRegulatorConfig(), budget: &zeroStepBudget)
        }

        var budget = SolverResourceBudget(maxSteps: 20, totalFlops: 5000, flopsBase: 25, flopsPerSim: 10)
        let expired = ContinuousClock.now.advanced(by: .milliseconds(-10))
        let summary = try await actor.searchMove(
            state: pos, motivation: mot,
            depthConfig: DepthRegulatorConfig(weights: DepthRegulatorWeights(distance: 0, focus: 0, curiosity: 0, entropy: 0), bias: 1.0),
            budget: &budget,
            options: SearchStepOptions(moveDeadline: expired))
        #expect(summary.timedOut)
        #expect(pos.legalMask.contains(summary.chosenAction))

        var capped = SolverResourceBudget(maxSteps: 20, totalFlops: 5000, flopsBase: 25, flopsPerSim: 10, maxFlopsPerMove: 50, maxDepthBin: 1)
        let cappedSummary = try await actor.searchMove(
            state: pos, motivation: mot,
            depthConfig: DepthRegulatorConfig(weights: DepthRegulatorWeights(distance: 0, focus: 0, curiosity: 0, entropy: 0), bias: 10.0),
            budget: &capped)
        #expect(cappedSummary.depthBin <= 1 && !cappedSummary.timedOut)
        await actor.releaseResources()
    }

    @Test("SolverAblationRunner evaluates Rapid Chess960 with color swapping, flag-fall adjudication, and Chess960 puzzles")
    func rapidChess960EvaluationColorSwapIncrementAndFlagFall() async throws {
        let actorA = Self.buildChessActor()
        let actorB = Self.buildChessActor()

        let rapidCfg = RapidChess960EvalConfig(
            timePreset: .fastEval, maxPlies: 4, scharnaglIndices: [0, 284], swapColors: true, allowTimeoutFlagFall: true)
        let rapidRow = try await SolverAblationRunner.evaluateRapidChess960(
            actor: actorA, opponentActor: actorB, variant: .fixedDepth1, config: rapidCfg)
        #expect(rapidRow.environment == "chess960_rapid")
        #expect(rapidRow.outcomes.count == 4)
        #expect(rapidRow.avgTotalFLOPsPerEpisode > 0)

        let tightCfg = RapidChess960EvalConfig(
            timeControl: RapidTimeControl(initialMilliseconds: 1, incrementMilliseconds: 0),
            maxPlies: 6, scharnaglIndices: [518], swapColors: true, allowTimeoutFlagFall: true)
        let flagRow = try await SolverAblationRunner.evaluateRapidChess960(
            actor: actorA, opponentActor: actorB, variant: .fixedDepth1, config: tightCfg)
        #expect(flagRow.outcomes == [0.0, 1.0])

        let p0 = try Chess(fischerRandomIndex: 0)
        let p284 = try Chess(fischerRandomIndex: 284)
        let puzzleRow = try await SolverAblationRunner.evaluateChess960Puzzles(
            actor: actorA, opponentActor: actorB, variant: .fixedDepth1, puzzles: [p0, p284], maxPlies: 2)
        #expect(puzzleRow.environment == "chess960" && puzzleRow.outcomes.count == 2)

        await actorA.releaseResources()
        await actorB.releaseResources()
    }
}
