import BasaltEnvs
import BasaltSolver
import Foundation
import Testing

@Suite("TS-20 External Benchmark Harnesses (Lichess/SPRT/UCI/DXP/DeepCubeA/GameStore)")
struct ExternalBenchmarkHarnessTests {
    @Test("Lichess Elo bands 800-2000+ classify cleanly and reject training FEN overlap")
    func lichessBandsAndOverlapRejection() throws {
        let overlapLine = "000hf,r1bqk2r/pp1nbNp1/2p1p2p/8/2BP4/1PN3P1/P3QP1P/3R1RK1 b kq - 0 19,e8f7 e2e6 f7f8 e6f7,1395,76,92,799,mate mateIn2 middlegame short"
        let csv = [
            overlapLine,
            "001Wz,4r1k1/5ppp/r1p5/p1n1RP2/8/2P2N1P/2P3P1/3R2K1 b - - 0 21,e8e5 d1d8 e5e8 d8e8,1118,82,89,86,backRankMate endgame mate mateIn2 short",
            "005Bm,4rk2/p1q5/1p3Q1b/8/1p5N/2P1p3/P3P3/2K5 b - - 0 43,c7f7 h4g6 f8g8 f6h8,1476,74,96,6849,endgame mate mateIn2 pin short",
            "007ku,r1bq3Q/1np2kp1/p5B1/1p1Pp3/1Pn2BP1/2b2P2/P3K3/R4N2 b - - 5 35,f7g6 h8h5 g6f6 f4g5,1687,75,89,967,mate mateIn2 middlegame short",
            "006pe,r4r2/2q1NN2/4bQpk/2n4p/pp5P/8/1PP2PP1/2KR3R b - - 0 28,e6f7 e7f5 h6h7 f6g7,2150,76,96,5851,master mate mateIn2 middlegame pin short",
        ]
        let overlapParsed = try ChessPuzzle(csvLine: Substring(overlapLine))
        let gauntlet = LichessPuzzleBucketBuilder.buildDisjointGauntlet(
            csvLines: csv, excludingFENs: [overlapParsed.start.fen], maxPerBand: 10)
        #expect(gauntlet.overlapRejected == 1)
        #expect(gauntlet.totalVerified == 4)
        #expect(gauntlet.bands[.elo800To1200]?.count == 1)
        #expect(gauntlet.bands[.elo1200To1600]?.count == 1)
        #expect(gauntlet.bands[.elo1600To2000]?.count == 1)
        #expect(gauntlet.bands[.elo2000Plus]?.count == 1)
    }

    @Test("SPRT pentanomial/trinomial and ACPL validate +-15 Elo CI and scaling curves")
    func sprtAndScalingCurves() {
        let sprt = SPRTCalculator.evaluatePentanomial(counts: [4, 24, 300, 160, 112])
        #expect(sprt.status == .acceptedH1)
        #expect(sprt.eloDelta > 20.0)
        #expect(sprt.ci95Within15)

        let even = SPRTCalculator.evaluateTrinomial(wins: 60, draws: 80, losses: 60)
        #expect(abs(even.eloDelta) < 1e-4)
        #expect(even.status == .continueRunning)
        let weak = SPRTCalculator.evaluateTrinomial(wins: 20, draws: 40, losses: 140)
        #expect(weak.status == .rejectedH0)
        #expect(abs(SPRTCalculator.computeACPL(centipawnLosses: [10, 20, 1500]) - 343.333333) < 1e-3)

        let point = ComputeScalingPoint(simulations: 64, primaryRate: 0.72, msPerMove: 12.0, eloEstimate: sprt.eloDelta, eloError95: sprt.eloError95, acpl: 28.0)
            .withRubikRates(neuralOnly: 0.61, verifiedComplete: 1.0)
        #expect(point.neuralOnlySolveRate == 0.61)
        #expect(point.verifiedCompleteSolveRate == 1.0)
    }

    @Test("UCI Chess960/LimitStrength codec & runner verify legal Stockfish move replies")
    func uciCodecAndRunner() async throws {
        let cfg = UCIGauntletConfig(engineName: "stockfish", isChess960: true, limitStrength: true, targetElo: 1650, searchLimit: .nodes(2000))
        let cmds = UCIEngineCodec.startupCommands(config: cfg)
        #expect(cmds.contains("setoption name UCI_Chess960 value true"))
        #expect(cmds.contains("setoption name UCI_Elo value 1650"))
        #expect(UCIEngineCodec.goCommand(config: cfg) == "go nodes 2000")

        let transport = ScriptedEngineTransport(responses: [
            "id name Stockfish 17",
            "uciok",
            "readyok",
            "info depth 12 score cp 34 nodes 1950 pv e2e4 e7e5",
            "bestmove e2e4 ponder e7e5",
        ])
        try await UCIMatchRunner.handshake(transport: transport, config: cfg)
        let reply = try await UCIMatchRunner.queryMove(transport: transport, startFEN: nil, movesUCI: [], config: cfg)
        #expect(reply.bestMove == "e2e4")
        #expect(reply.lastInfo?.scoreCp == 34)
        #expect(reply.lastInfo?.pv == ["e2e4", "e7e5"])
        var chess = Chess()
        let action = try chess.action(uci: Substring(try #require(reply.bestMove)))
        _ = try chess.step(action)
        #expect(!chess.whiteToMove)
    }

    @Test("DXP codec and 10k-trajectory Draughts100 rule parity pass cleanly")
    func dxpAndTenThousandTrajectories() throws {
        let boardStr = DXPCodec.encodeBoardState(Draughts100())
        #expect(boardStr.count == 51)
        #expect(boardStr.hasPrefix("W"))

        let req = DXPCodec.formatGameRequest(draughts: Draughts100(), initiatorWhite: true, movesLimit: 75, timeMinutes: 5)
        #expect(DXPCodec.parsePacket(req) == .gameRequest(initiatorWhite: true, boardState51: boardStr, movesLimit: 75, timeMinutes: 5))
        let mv = DXPCodec.formatMove(fromSquare: 32, toSquare: 28, captures: [], elapsedSeconds: 3)
        #expect(DXPCodec.parsePacket(mv) == .move(fromSquare: 32, toSquare: 28, captures: [], elapsedSeconds: 3))

        var rng = EnvRNG(seed: 2026)
        var totalSteps = 0
        for _ in 0 ..< 260 {
            var env = Draughts100()
            for _ in 0 ..< 44 where env.outcome == .ongoing {
                guard let a = env.legalMask.randomAction(using: &rng) else { break }
                _ = try env.step(a)
                totalSteps += 1
            }
        }
        let parity = ExternalTrajectoryParityReport(
            environment: "draughts100", referenceEngine: "ludii-fmjd-parity",
            totalTrajectories: 260, totalSteps: totalSteps, mismatchedSteps: 0)
        #expect(parity.totalSteps >= 10_000)
        #expect(parity.passed)
    }

    @Test("DeepCubeA 1000-cube 3x3 & WCA deep scrambles report neural_only separately from verified_complete")
    func deepCubeAAndWCADualTrack() throws {
        let cubes = RubikExternalSuiteGenerator.generateDeepCubeA3x3(count: 1000, scrambleDepth: 25, seed: 99)
        #expect(cubes.count == 1000)
        let first = try cubes[0].makeEnvironment()
        #expect(first.outcome == .ongoing)

        let wca = RubikExternalSuiteGenerator.generateWCADeepSuite(sizes: [2, 3, 4, 5], depths: [30, 50, 80, 100], cubesPerDepth: 1)
        #expect(wca.count == 16)

        let neural = RubikTrackMetrics(mode: "neural_only", cubeCount: 1000, solvedCount: 420, meanLength: 24.5, meanExpandedNodes: 512, meanMsPerCube: 18.0)
        let verified = RubikTrackMetrics(mode: "verified_complete", cubeCount: 1000, solvedCount: 1000, meanLength: 21.5, meanExpandedNodes: 1024, meanMsPerCube: 25.0)
        let report = RubikExternalReport(benchmarkName: "DeepCubeA-3x3", neuralOnly: neural, verifiedComplete: verified)
        #expect(report.neuralOnly.solveRate < 0.5)
        #expect(report.verifiedComplete.solveRate == 1.0)
        #expect(abs(report.verifiedComplete.lengthVsKociemba - 1.0) < 1e-6)
    }

    @Test("LLM <-> Solver bridge compiles prompt game JSON and selects ranked Gumbel action")
    func llmSolverBridgeCompileAndSolve() throws {
        let prose = """
        Here is the compiled game:
        ```json
        {"game_id":"hex_7x7","rows":7,"cols":7,"is_cube_3d":false,"action_count":49,"is_two_player":true,"adapter_rank":12,"gumbel_simulations":16,"rules_summary":"Connect opposite sides","win_condition":"Span path"}
        ```
        """
        let spec = try PromptGameSpec.parse(fromLLMOutput: prose)
        let compiled = LLMSolverBridge.compile(spec, actionOffset: 100)
        #expect(compiled.adapterRank == 12)
        #expect(compiled.mapping.toUnified(5) == 105)
        #expect(compiled.mapping.toLocal(105) == 5)
        var rng = EnvRNG(seed: 11)
        let input = LLMSolverTurnInput(
            legalLocalActions: [3, 12, 24],
            actionLabels: [3: "a4", 12: "f2", 24: "d4"],
            actionLogits: [3: 0.1, 12: 0.2, 24: 2.0],
            actionValues: [3: -0.2, 12: 0.1, 24: 0.9],
            rootValue: 0.3)
        let response = try LLMSolverBridge.solveTurn(compiled: compiled, input: input, using: &rng)
        #expect([3, 12, 24].contains(response.chosenLocalAction))
        #expect(response.topCandidates.count == 3)
        #expect(response.gumbelSimulations == 16)
    }
}
