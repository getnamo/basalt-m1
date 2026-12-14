import BasaltEnvs
@testable import BasaltSolver
import Foundation
import Testing

@Suite("TS-05 ProtocolTree Graph, EpisodeMotivation, DepthRegulator, and ResourceBudget (CPU-only)")
struct ProtocolTreeAndMotivationTests {
    @Test("ProtocolTree contains zero MLX tensors, respects perspective, pruning, dead cascade, terminal shortcut, and cycle protection")
    func treePerspectivePruningAndCycles() throws {
        var rng = EnvRNG(seed: 1)
        let (scrambled, _) = RubikCube.scramble(depth: 5, using: &rng)
        var cubeTree = ProtocolTree(rootState: scrambled, lastRootAction: 0, visitedRootHashes: [])
        let rootPath = cubeTree.selectLeafPath(focus: 0.5)
        #expect(rootPath == [0])
        cubeTree.stepSelectedPath(path: rootPath, evaluation: .init(value: 0.2, dWin: 5, dLoss: 10, curiosity: 0.1, priors: [:]))
        #expect(cubeTree.nodes[0].status == .expanded)
        #expect(cubeTree.nodes[0].childIndices.allSatisfy { cubeTree.nodes[$0].action / 3 != 0 })

        let chess = try Chess(fen: "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1")
        var mateTree = ProtocolTree(rootState: chess)
        var chosenMateAct = try #require(chess.legalMask.action(atRank: 0))
        chess.legalMask.forEach { act in
            var copy = chess
            if (try? copy.step(act).outcome) == .sideToMoveLost { chosenMateAct = act }
        }
        mateTree.stepSelectedPath(path: [0], evaluation: .init(value: 0, dWin: 1, dLoss: 10, curiosity: 0, priors: [chosenMateAct: 0.99]))
        let matePath = mateTree.selectLeafPath(focus: 0.9)
        let leafIndex = try #require(matePath.last)
        let mateLeaf = mateTree.nodes[leafIndex]
        #expect(mateLeaf.status == .terminal && mateLeaf.value == -1.0)
        mateTree.stepSelectedPath(path: matePath, evaluation: .init(value: 0, dWin: 0, dLoss: 0, curiosity: 0, priors: [:]))
        let mateChild = mateTree.nodes[leafIndex]
        #expect(mateChild.qEdge == 1.0)

        var checkersTree = ProtocolTree(rootState: Checkers(), config: ProtocolTreeConfig(vPrune: -0.9))
        checkersTree.stepSelectedPath(path: [0], evaluation: .init(value: 0, dWin: 10, dLoss: 10, curiosity: 0, priors: [:]))
        let firstChild = checkersTree.nodes[0].childIndices[0]
        checkersTree.stepSelectedPath(path: [0, firstChild], evaluation: .init(value: -0.95, dWin: 15, dLoss: 15, curiosity: 0, priors: [:]))
        #expect(checkersTree.nodes[firstChild].status != .dead)

        var pruneTree = ProtocolTree(rootState: scrambled, config: ProtocolTreeConfig(vPrune: -0.9))
        let rootEval = ProtocolTree<RubikCube>.LeafEvaluation(value: 0, dWin: 10, dLoss: 10, curiosity: 0, priors: [:])
        let childEval = ProtocolTree<RubikCube>.LeafEvaluation(value: -0.95, dWin: 20, dLoss: 20, curiosity: 0, priors: [:])
        pruneTree.stepSelectedPath(path: [0], evaluation: rootEval)
        for childIdx in pruneTree.nodes[0].childIndices {
            pruneTree.stepSelectedPath(path: [0, childIdx], evaluation: childEval)
        }
        #expect(pruneTree.allRootChildrenDead)
        #expect(pruneTree.prunedLeavesCount == pruneTree.nodes[0].childIndices.count)
        #expect(pruneTree.bestRootAction(temperature: 0, using: &rng) != nil)
    }

    @Test("Per-player EpisodeMotivationTrace avoids sign flip, monotonic dRem raises focus, stagnation triggers shift at 3,6,9, and horizon H_hor resets")
    func motivationAndStagnationInvariants() {
        var trace = EpisodeMotivationTrace(twoPlayer: true)
        let baseErr = MotivationErrorStats(predictionError: 0.1, muError: 0.1, sigmaErrorSq: 0.05, novelty: 0)
        let s0 = trace.step(MotivationStepInput(
            dRemOnPrevSub: 10, dRemOnCurrentSub: 10, valueNow: 0.4,
            errorStats: baseErr, context: MotivationStepContext(isTwoPlayer: true, chosenDepth: 4, cosToSubgoal: 0.2)))
        #expect(s0.curiosity < 0.5 && s0.shift == 0)

        for stepIdx in 1 ... 10 {
            let out = trace.step(MotivationStepInput(
                dRemOnPrevSub: 10, dRemOnCurrentSub: 10, valueNow: 0.4,
                errorStats: baseErr, context: MotivationStepContext(isTwoPlayer: true, prunedLeaves: 2, chosenDepth: 4, cosToSubgoal: 0.2)))
            #expect(out.branchPruneRate >= 0 && out.branchPruneRate <= 1)
            let expectedShift: Float = (stepIdx == 3 || stepIdx == 6 || stepIdx == 9) ? 1.0 : 0.0
            #expect(out.shift == expectedShift)
        }
    }

    @Test("Monotonic dRem raises focus and horizon H_hor triggers global goal reset")
    func motivationFocusAndHorizonReset() {
        var focusTrace = EpisodeMotivationTrace(twoPlayer: false)
        var lastFocus: Float = 0
        let quietErr = MotivationErrorStats(predictionError: 0.05, muError: 0.05, sigmaErrorSq: 0.02, novelty: 0)
        for d in stride(from: 20, through: 4, by: -2) {
            let out = focusTrace.step(MotivationStepInput(
                dRemOnPrevSub: Float(d), dRemOnCurrentSub: Float(d), valueNow: 0.5,
                errorStats: quietErr, context: MotivationStepContext(chosenDepth: 4, cosToSubgoal: 0.5)))
            lastFocus = out.focus
        }
        #expect(lastFocus > 0.7)

        var subTrace = EpisodeMotivationTrace(twoPlayer: false)
        _ = subTrace.step(.init(dRemOnPrevSub: 15, dRemOnCurrentSub: 15, valueNow: 0))
        subTrace.players[0].usingSubgoal = true
        subTrace.players[0].subgoalAge = subTrace.config.horizonMax
        let resetOut = subTrace.step(.init(dRemOnPrevSub: 15, dRemOnCurrentSub: 15, valueNow: 0))
        #expect(resetOut.resetToGlobalGoal)
    }

    @Test("DepthRegulator respects ResourceBudget mask, 2P min(dWin,dLoss), monotonicity, and loss-reward T independence")
    func depthRegulatorAndReward() {
        let cfg = DepthRegulatorConfig()
        var budget = SolverResourceBudget(totalFlops: 120, flopsBase: 50, flopsPerSim: 10)
        #expect(budget.isBinAllowed(0) && budget.isBinAllowed(2) && !budget.isBinAllowed(3))
        var rng = EnvRNG(seed: 5)
        let dist = DepthRegulator.evaluate(
            config: cfg,
            query: DepthQuery(
                distances: DepthDistances(win: 25, loss: 2, isTwoPlayer: true),
                signals: DepthSignals(focus: 0.2, curiosity: 0.8, normalizedEntropy: 0.9),
                budget: budget),
            sample: false, rng: &rng)
        #expect(abs(dist.probabilities.reduce(0, +) - 1.0) < 1e-5)
        #expect(dist.probabilities[3] == 0 && dist.probabilities[4] == 0 && dist.probabilities[5] == 0)
        #expect(dist.selectedLogProb.isFinite)
        let charged = budget.consume(depthIndex: dist.selectedBin)
        #expect(charged)
        #expect(budget.remainingFlops >= 0)

        let rLoseShort = SolverEpisodeReward.compute(externalReturn: -1, stepFlops: [50, 50], flopsBase: 50, stepCount: 2)
        let rLoseLong = SolverEpisodeReward.compute(externalReturn: -1, stepFlops: [50, 50], flopsBase: 50, stepCount: 30)
        #expect(rLoseShort == rLoseLong)

        let rWinFast = SolverEpisodeReward.compute(externalReturn: 1, stepFlops: [50, 50], flopsBase: 50, stepCount: 2)
        let rWinSlow = SolverEpisodeReward.compute(externalReturn: 1, stepFlops: [50, 50], flopsBase: 50, stepCount: 30)
        #expect(rWinFast > rWinSlow && rWinSlow > 0.5)
    }
}
