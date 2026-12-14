import BasaltEnvs
import BasaltSolver
@testable import BasaltSolverMLX
import Foundation
import MLX
import Testing

@Suite("Issue #1115 HalfKAv2 + FullThreats Evaluator, PreSearch/PUCT Verifier & Calibration Bench")
struct ChessNNUEEvaluatorAndBenchTests {
    @Test("HalfKAv2 accumulator incremental updates match full recomputation across castling, Chess960, promotions, and en passant")
    func halfKAv2IncrementalParity() throws {
        let positions = [
            try Chess(fen: "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"),
            try Chess(fen: "4k3/P7/8/8/8/8/8/4K3 w - - 0 1"),
            try Chess(fen: "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1"),
            try Chess(fen: "4k3/8/8/8/8/8/8/5KR1 w G - 0 1", isChess960: true),
            try Chess(fen: "4k3/8/8/8/8/8/8/R1K5 w A - 0 1", isChess960: true),
        ]
        for start in positions {
            let baseAcc = ChessHalfKAv2Accumulator(position: start)
            var invalidAcc = baseAcc
            let invalidApplied = invalidAcc.applyAction(-1, on: start)
            #expect(!invalidApplied)
            start.legalMask.forEach { action in
                var next = start
                guard (try? next.step(action)) != nil else { return }
                var inc = baseAcc
                let applied = inc.applyAction(action, on: start)
                #expect(applied)
                let fresh = ChessHalfKAv2Accumulator(position: next)
                #expect(inc == fresh)
                #expect(inc.evaluateCentipawns(whiteToMove: next.whiteToMove) == fresh.evaluateCentipawns(whiteToMove: next.whiteToMove))
            }
        }
    }

    @Test("HalfKAv2 and FullThreats preserve color-flip and horizontal mirror symmetries and detect hanging threats")
    func halfKAv2SymmetryAndThreats() throws {
        let posWhite = try Chess(fen: "6k1/5ppp/8/8/8/2N5/5PPP/6K1 w - - 0 1")
        let posBlackFlipped = try Chess(fen: "6k1/5ppp/2n5/8/8/8/5PPP/6K1 b - - 0 1")
        let posMirroredX = try Chess(fen: "1k6/ppp5/8/8/8/5N2/PPP5/1K6 w - - 0 1")

        let evalWhite = ChessNNUELeafEvaluator.evaluateCentipawns(position: posWhite)
        let evalBlack = ChessNNUELeafEvaluator.evaluateCentipawns(position: posBlackFlipped)
        let evalMirror = ChessNNUELeafEvaluator.evaluateCentipawns(position: posMirroredX)
        #expect(evalWhite == evalBlack)
        #expect(evalWhite == evalMirror)

        let threatQuiet = ChessFullThreats(position: posWhite)
        let hangingPos = try Chess(fen: "6k1/5ppp/3q4/8/8/3R4/5PPP/6K1 w - - 0 1")
        let threatAttacking = ChessFullThreats(position: hangingPos)
        #expect(threatAttacking.activeThreatCount(whiteToMove: true) > threatQuiet.activeThreatCount(whiteToMove: true))
        #expect(threatAttacking.evaluateThreatCentipawns(whiteToMove: true, phaseBucket: hangingPos.phaseBucket) > threatQuiet.evaluateThreatCentipawns(whiteToMove: true, phaseBucket: posWhite.phaseBucket))
    }

    @Test("ChessPreSearch flags tactical hanging pieces via Eval-QSearch gap and detects PUCT tactical blunders")
    func preSearchTacticalDetectionAndPUCTVerifier() throws {
        let quietStart = Chess()
        let quietRes = ChessPreSearch.preSearch(position: quietStart, depth: 2, qSearchDepth: 4, quietThresholdCp: 65.0)
        #expect(quietRes.isQuietPosition)
        #expect(quietRes.nodesVisited > 0)

        let tacticalPos = try Chess(fen: "4k3/8/3q4/8/8/3R4/8/4K3 w - - 0 1")
        let tacticalRes = ChessPreSearch.preSearch(position: tacticalPos, depth: 2, qSearchDepth: 4, quietThresholdCp: 65.0)
        #expect(!tacticalRes.isQuietPosition)
        #expect(tacticalRes.absEvalQSearchDiff > 65.0)
        #expect(tacticalRes.qSearchCentipawns > tacticalRes.staticEvalCentipawns + 400.0)

        let captureAction = try tacticalPos.action(uci: "d3d6")
        let blunderAction = try tacticalPos.action(uci: "d3d5")
        let captureCheck = ChessPreSearch.verifyPUCTChoice(
            position: tacticalPos, candidateAction: captureAction, blunderThresholdCp: 150.0)
        let blunderCheck = ChessPreSearch.verifyPUCTChoice(
            position: tacticalPos, candidateAction: blunderAction, blunderThresholdCp: 150.0)
        #expect(!captureCheck.isTacticalBlunder)
        #expect(captureCheck.centipawnLoss == 0)
        #expect(blunderCheck.isTacticalBlunder)
        #expect(blunderCheck.centipawnLoss >= 400.0)

        let quietRec = ChessPreSearch.makePositionRecord(position: quietStart, outcomeZ: 0.5)
        let tacticalRec = ChessPreSearch.makePositionRecord(position: tacticalPos, outcomeZ: 1.0)
        let filtered = NNUEChessDatasetFilter.filter([quietRec, quietRec, quietRec, quietRec, tacticalRec])
        #expect(filtered.valueWDLCount == 4)
        #expect(filtered.samples.contains { $0.role == .tacticalPolicyValue })
    }

    @Test("SolverAblationRunner computes WDL Brier, ECE, quiet stability MAE, material correlation & Elo across Chess and Chess960")
    func solverAblationCalibrationBenchmarks() async throws {
        var cfg = SolverModelConfig(spec: Chess.spec)
        cfg.latentDimensions = 32
        cfg.operatorDimensions = 16
        cfg.attentionHeads = 4
        cfg.rolloutHorizon = 4
        let actor = SolverLatentActor(modelConfig: cfg, ksClusters: 16, koClusters: 8, seed: 77)
        let heads = SolverAuxiliaryHeads(latentDimensions: 32)

        let chessPositions: [(Chess, Float)] = [
            (Chess(), 0.5),
            (try Chess(fen: "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"), 1.0),
            (try Chess(fen: "4k3/8/8/8/8/8/PPPPPPPP/RNBQKBNR w KQ - 0 1"), 1.0),
            (try Chess(fen: "8/8/8/8/8/4k3/4P3/4K3 w - - 0 1"), 1.0),
        ]
        let chessSamples = chessPositions.map { NNUECalibrationSample(position: $0.0, outcomeZ: $0.1) }
        let chessReport = try await SolverAblationRunner.evaluateChessNNUECalibration(
            actor: actor, auxiliaryHeads: heads, samples: chessSamples)
        #expect(chessReport.environment == "chess")
        #expect(chessReport.sampleCount == chessSamples.count)
        #expect(chessReport.wdlBrierScore.isFinite && chessReport.wdlBrierScore >= 0)
        #expect(chessReport.expectedCalibrationError.isFinite && chessReport.expectedCalibrationError >= 0)
        #expect(chessReport.quietStabilityMAE.isFinite)
        #expect(chessReport.smoothedElo.isFinite)

        let chess960Samples = try SolverAblationRunner.defaultChess960CalibrationSamples()
        let chess960Report = try await SolverAblationRunner.evaluateChess960NNUECalibration(
            actor: actor, auxiliaryHeads: heads, samples: chess960Samples)
        #expect(chess960Report.environment == "chess960")
        #expect(chess960Report.sampleCount == chess960Samples.count)
        #expect(chess960Report.wdlBrierScore.isFinite)
        #expect(chess960Report.midgameMaterialCorrelation.isFinite)
    }
}
