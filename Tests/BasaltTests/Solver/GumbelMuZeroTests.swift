import BasaltEnvs
@testable import BasaltSolver
import Foundation
import Testing

@Suite("TS-21 Gumbel MuZero Search, ProtocolTree Integration, and GPUBatchFrame Contract")
struct GumbelMuZeroTests {
    @Test(
        "Sequential halving strictly conserves the simulation budget",
        arguments: [
            (0, 10), (4, 0), (1, 1), (1, 10), (3, 10),
            (4, 16), (8, 16), (16, 16), (16, 32), (16, 8), (32, 64),
        ] as [(Int, Int)]
    )
    func sequentialHalvingConservesBudget(considered: Int, simulations: Int) {
        let phases = GumbelMuZero.sequentialHalvingPhases(considered: considered, simulations: simulations)
        let spent = phases.reduce(0) { $0 + $1.survivors * $1.visitsPerAction }
        #expect(spent <= max(0, simulations))
        if considered <= 0 || simulations <= 0 {
            #expect(phases.isEmpty)
        } else {
            #expect(!phases.isEmpty)
            for phase in phases {
                #expect(phase.survivors >= 1)
                #expect(phase.visitsPerAction >= 1)
                #expect(phase.survivors <= considered)
            }
        }
    }

    @Test("completedQValues, improvedPolicy, and sequentialHalvingPhases match Python parity vector within 1e-5")
    func completedQAndImprovedPolicyMatchReferenceVector() {
        let config = GumbelMuZeroConfig(
            maxConsideredActions: 4, numSimulations: 10, cVisit: 50.0, cScale: 1.0, gumbelScale: 1.0)
        let rootValue: Float = 0.25
        let stats: [GumbelActionStats] = [
            GumbelActionStats(action: 3, logit: 1.2, prior: 0.4417439771934483, gumbel: 0.45, visits: 5, qValue: 0.60),
            GumbelActionStats(action: 7, logit: -0.4, prior: 0.08918657084046767, gumbel: -0.20, visits: 0, qValue: 0.0),
            GumbelActionStats(action: 11, logit: 0.7, prior: 0.2679312659112247, gumbel: 1.05, visits: 3, qValue: -0.35),
            GumbelActionStats(action: 19, logit: 0.1, prior: 0.1470437964054829, gumbel: 0.30, visits: 2, qValue: 0.85),
            GumbelActionStats(action: 42, logit: -0.9, prior: 0.05409438964937638, gumbel: -0.75, visits: 0, qValue: 0.0),
        ]
        #expect(abs(GumbelMuZero.mixedValue(rootValue: rootValue, stats: stats) - 0.3370953937787324) < 1e-5)

        let expectedCompleted: [Int: Float] = [
            3: 0.7916666666666666, 7: 0.5725794948156103, 11: 0.0, 19: 1.0, 42: 0.5725794948156103,
        ]
        let completed = GumbelMuZero.completedQValues(rootValue: rootValue, stats: stats)
        for (action, expected) in expectedCompleted {
            #expect(abs((completed[action] ?? -1) - expected) < 1e-5)
        }

        let expectedPolicy: [Int: Float] = [
            3: 3.172628438669322e-05, 7: 3.74445661736532e-11, 11: 2.3679166194224193e-24,
            19: 0.9999682736554575, 42: 2.271127742395923e-11,
        ]
        let policy = GumbelMuZero.improvedPolicy(rootValue: rootValue, stats: stats, config: config)
        for (action, expected) in expectedPolicy {
            #expect(abs((policy[action] ?? -1) - expected) < 1e-5)
        }
        #expect(abs(policy.values.reduce(0, +) - 1.0) < 1e-5)
        let phases = GumbelMuZero.sequentialHalvingPhases(considered: 4, simulations: 10)
        #expect(phases.count == 2 && phases[0] == (4, 1) && phases[1] == (2, 1))
        #expect(GumbelMuZero.bestGumbelScoreAction(rootValue: rootValue, candidates: stats, allStats: stats, config: config) == 19)
        #expect(GumbelMuZero.bestGumbelScoreAction(rootValue: rootValue, candidates: [stats[0]], allStats: [], config: config) == 3)
        #expect(GumbelMuZero.bestGumbelScoreAction(rootValue: rootValue, candidates: [], allStats: stats, config: config) == nil)
        #expect(GumbelMuZero.rankedConsideredActions(stats: stats, considered: 3, gumbelScale: 1.0).map(\.action) == [11, 3, 19])
        #expect(GumbelMuZero.rankedConsideredActions(stats: [], considered: 3, gumbelScale: 1.0).isEmpty)
        #expect(GumbelMuZero.mixedValue(rootValue: -0.2, stats: []) == -0.2)
        #expect(GumbelMuZero.completedQValues(rootValue: 0, stats: []).isEmpty)
        #expect(GumbelMuZero.improvedPolicy(rootValue: 0, stats: [], config: config).isEmpty)
        #expect(GumbelMuZero.normalizedQ(0.0, minQ: 0.5, maxQ: 0.5) == 0.5)
    }

    @Test("improvedPolicy guarantees monotonic expected Q improvement over prior policy")
    func improvedPolicyGuaranteesMonotonicPolicyImprovement() {
        let scenarios: [([Int], [Float], [Float])] = [
            ([0, 1, 2, 3], [1.4, -0.3, 0.8, -0.9], [-0.5, 0.9, 0.1, -0.2]),
            ([10, 20, 30], [0.0, 0.0, 0.0], [0.2, 0.8, -0.6]),
            ([5, 6, 7, 8], [2.0, 0.1, -0.5, 0.3], [-0.9, 0.95, 0.4, -0.1]),
        ]
        let config = GumbelMuZeroConfig(maxConsideredActions: 4, numSimulations: 16, cVisit: 50.0, cScale: 1.0)
        for (actions, logits, qVals) in scenarios {
            let maxLogit = logits.max() ?? 0
            let exps = logits.map { exp(Double($0 - maxLogit)) }
            let sumExp = exps.reduce(0, +)
            let priors = exps.map { Float($0 / sumExp) }
            let stats = zip(actions, zip(zip(logits, priors), qVals)).map { action, pair in
                GumbelActionStats(action: action, logit: pair.0.0, prior: pair.0.1, gumbel: 0, visits: 4, qValue: pair.1)
            }
            let improved = GumbelMuZero.improvedPolicy(rootValue: 0.0, stats: stats, config: config)
            let expectedPriorQ = zip(priors, qVals).reduce(Float(0)) { $0 + $1.0 * $1.1 }
            let expectedImprovedQ = zip(actions, qVals).reduce(Float(0)) { $0 + (improved[$1.0] ?? 0) * $1.1 }
            #expect(abs(improved.values.reduce(0, +) - 1.0) < 1e-5)
            #expect(expectedImprovedQ >= expectedPriorQ - 1e-5)
        }
    }

    @Test("ProtocolTree.runGumbelRootSearch works on RubikCube and Chess and avoids bad traps")
    func protocolTreeGumbelSearchOnRubikAndChess() throws {
        try verifyRubikGumbelSearch()
        try verifyChessGumbelSearch()
    }

    @Test("EnvBatch.toGPUBatchFrame produces validated frames matching ActionMask and observation layout")
    func envBatchGPUBatchFrameParity() throws {
        verifyDescriptorPresets()
        var rng = EnvRNG(seed: 9)
        let cubeBatch = EnvBatch([RubikCube(), RubikCube.scramble(depth: 3, using: &rng).cube])
        let cubeFrame = cubeBatch.toGPUBatchFrame(backend: .nativeBatch, solverToMove: true)
        try cubeFrame.validate()
        #expect(cubeFrame.outcomes == [.solved, .ongoing] && cubeFrame.rewards == [1.0, 0.0])
        var expectedCubeObs: [UInt8] = []
        cubeBatch.writeObservations(into: &expectedCubeObs)
        #expect(cubeFrame.observations == expectedCubeObs)
        #expect(cubeFrame.legalActions(at: 0) == [] && cubeFrame.legalActions(at: 1) == Array(0 ..< 18))
        #expect(cubeFrame.legalActions(at: -1) == [])

        let ongoingChess = Chess()
        var matedChess = try Chess(fen: "7k/5Q2/6K1/8/8/8/8/8 w - - 0 1")
        _ = try matedChess.step(matedChess.action(uci: "f7g7"))
        let drawChess = try Chess(fen: "7k/8/6K1/8/8/8/8/8 w - - 0 1")
        let chessBatch = EnvBatch([ongoingChess, matedChess, drawChess])
        let chessFrame = chessBatch.toGPUBatchFrame(backend: .pgx, solverToMove: false)
        try chessFrame.validate()
        #expect(chessFrame.backend == .pgx)
        #expect(chessFrame.outcomes == [.ongoing, .sideToMoveLost, .draw])
        #expect(chessFrame.rewards == [0.0, -1.0, 0.0])
        var expectedChessMask: [Int] = []
        ongoingChess.legalMask.forEach { expectedChessMask.append($0) }
        #expect(chessFrame.legalActions(at: 0) == expectedChessMask)
        #expect(chessFrame.legalActions(at: 1) == [] && chessFrame.legalActions(at: 2) == [])
        verifyInvalidFrameValidation()
    }
}

extension GumbelMuZeroTests {
    private func verifyRubikGumbelSearch() throws {
        var cube = RubikCube()
        cube.apply(0)
        let solveAction = RubikCube.inverse(0)
        var tree = ProtocolTree(rootState: cube, config: ProtocolTreeConfig(vPrune: -0.9))
        var rng = EnvRNG(seed: 17)
        let res = try #require(tree.runGumbelRootSearch(
            config: GumbelMuZeroConfig(maxConsideredActions: 8, numSimulations: 24, cVisit: 20, cScale: 2.0),
            rootLogits: [solveAction: -0.2, 3: 0.4, 6: 0.3],
            rootEvaluation: .init(value: 0.0, dWin: 2, dLoss: 10, curiosity: 0, priors: [:]),
            using: &rng
        ) { node in
            if node.state.isSolved {
                return .init(value: 1.0, dWin: 0, dLoss: 10, curiosity: 0, priors: [:])
            }
            return .init(value: -0.95, dWin: 8, dLoss: 2, curiosity: 0, priors: [:])
        })
        #expect(cube.legalMask.contains(res.selectedAction) && res.selectedAction == solveAction && res.phasesExecuted > 0)
        #expect(abs(res.improvedPolicy.values.reduce(0, +) - 1.0) < 1e-5)
        let alive = Set(tree.nodes[0].childIndices.filter { tree.nodes[$0].status != .dead }.map { tree.nodes[$0].action })
        #expect(Set(res.improvedPolicy.keys) == alive)

        var zeroSimTree = ProtocolTree(rootState: cube)
        let zeroRes = try #require(zeroSimTree.runGumbelRootSearch(
            config: GumbelMuZeroConfig(maxConsideredActions: 4, numSimulations: 0),
            rootLogits: [solveAction: 3.0],
            rootEvaluation: .init(value: 0.0, dWin: 2, dLoss: 10, curiosity: 0, priors: [:]),
            using: &rng
        ) { _ in .init(value: 0, dWin: 1, dLoss: 1, curiosity: 0, priors: [:]) })
        #expect(zeroRes.phasesExecuted == 0 && cube.legalMask.contains(zeroRes.selectedAction))

        var terminalTree = ProtocolTree(rootState: RubikCube())
        let termRes = terminalTree.runGumbelRootSearch(
            rootLogits: [:],
            rootEvaluation: .init(value: 1, dWin: 0, dLoss: 10, curiosity: 0, priors: [:]),
            using: &rng
        ) { _ in .init(value: 0, dWin: 1, dLoss: 1, curiosity: 0, priors: [:]) }
        #expect(termRes == nil)
    }

    private func verifyChessGumbelSearch() throws {
        let chess = try Chess(fen: "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1")
        var mateAction = try #require(chess.legalMask.action(atRank: 0))
        chess.legalMask.forEach { act in
            var copy = chess
            if (try? copy.step(act).outcome) == .sideToMoveLost { mateAction = act }
        }
        var tree = ProtocolTree(rootState: chess, config: ProtocolTreeConfig(vPrune: -1.1))
        var rng = EnvRNG(seed: 42)
        var rootLogits: [Int: Float] = [:]
        chess.legalMask.forEach { act in rootLogits[act] = act == mateAction ? 0.5 : 0.0 }
        let res = try #require(tree.runGumbelRootSearch(
            config: GumbelMuZeroConfig(maxConsideredActions: 32, numSimulations: 64, cVisit: 25, cScale: 2.0),
            rootLogits: rootLogits,
            rootEvaluation: .init(value: 0.2, dWin: 1, dLoss: 10, curiosity: 0, priors: [:]),
            using: &rng
        ) { node in
            if node.state.outcome == .sideToMoveLost {
                return .init(value: -1.0, dWin: 10, dLoss: 0, curiosity: 0, priors: [:])
            }
            return .init(value: 0.8, dWin: 2, dLoss: 8, curiosity: 0, priors: [:])
        })
        #expect(chess.legalMask.contains(res.selectedAction) && res.selectedAction == mateAction)
        #expect(abs(res.improvedPolicy.values.reduce(0, +) - 1.0) < 1e-5)
        let alive = Set(tree.nodes[0].childIndices.filter { tree.nodes[$0].status != .dead }.map { tree.nodes[$0].action })
        #expect(Set(res.improvedPolicy.keys) == alive)
        let second = try #require(tree.runGumbelRootSearch(
            config: GumbelMuZeroConfig(maxConsideredActions: 4, numSimulations: 8),
            rootLogits: rootLogits,
            rootEvaluation: .init(value: 0.2, dWin: 1, dLoss: 10, curiosity: 0, priors: [:]),
            using: &rng
        ) { _ in .init(value: 0.5, dWin: 2, dLoss: 8, curiosity: 0, priors: [:]) })
        #expect(chess.legalMask.contains(second.selectedAction))
    }

    private func verifyDescriptorPresets() {
        #expect(UnifiedSolverToken.envExternalPgx == 115 && UnifiedSolverToken.envExternalLudax == 116)
        let pgxChess = ExternalEnvDescriptor.pgxChess
        #expect(pgxChess.usesUnifiedChessActions && pgxChess.envToken == UnifiedSolverToken.envChess)
        let pgxGo = ExternalEnvDescriptor.pgx(gameId: "go_9x9", variantToken: 3)
        #expect(pgxGo.backend == .pgx && pgxGo.envToken == 115 && !pgxGo.usesUnifiedChessActions)
        let ludaxHex = ExternalEnvDescriptor.ludax(gameId: "hex", variantToken: 2)
        #expect(ludaxHex.backend == .ludax && ludaxHex.envToken == 116 && !ludaxHex.usesUnifiedChessActions)
    }

    private func verifyInvalidFrameValidation() {
        let h1 = GPUBatchFrame.Header(backend: .ludax, batchSize: -1, observationLength: 1, goalLength: 1, maskWords: 1)
        let h2 = GPUBatchFrame.Header(backend: .ludax, batchSize: 1, observationLength: 2, goalLength: 1, maskWords: 1)
        let h3 = GPUBatchFrame.Header(backend: .ludax, batchSize: 1, observationLength: 1, goalLength: 1, maskWords: 1)
        let badFrames = [
            GPUBatchFrame(header: h1, observations: [], goals: [], legalMaskWords: [], outcomes: [], rewards: []),
            GPUBatchFrame(header: h2, observations: [0], goals: [0], legalMaskWords: [0], outcomes: [.ongoing], rewards: [0]),
            GPUBatchFrame(header: h3, observations: [0], goals: [], legalMaskWords: [0], outcomes: [.ongoing], rewards: [0]),
            GPUBatchFrame(header: h3, observations: [0], goals: [0], legalMaskWords: [], outcomes: [.ongoing], rewards: [0]),
            GPUBatchFrame(header: h3, observations: [0], goals: [0], legalMaskWords: [0], outcomes: [], rewards: [0]),
            GPUBatchFrame(header: h3, observations: [0], goals: [0], legalMaskWords: [0], outcomes: [.ongoing], rewards: []),
        ]
        for frame in badFrames {
            #expect(throws: EnvError.self) { try frame.validate() }
        }
    }
}
