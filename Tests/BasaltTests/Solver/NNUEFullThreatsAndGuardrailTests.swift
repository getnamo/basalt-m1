import BasaltEnvs
import BasaltSolver
@testable import BasaltSolverMLX
import Foundation
import MLX
import MLXOptimizers
import Testing

@Suite("Issue #1115 FullThreats Incremental Parity, CReLU/SCReLU & Quantization Bounds")
struct NNUEFullThreatsAccumulatorTests {
    @Test("FullThreats incremental updates match fresh recomputation bit-for-bit across all legal moves in castling, Chess960, promotions, and en passant")
    func fullThreatsSingleMoveExactParity() throws {
        let positions = [
            try Chess(fen: "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"),
            try Chess(fen: "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1"),
            try Chess(fen: "4k3/P7/8/8/8/8/8/4K3 w - - 0 1"),
            try Chess(fen: "4k3/8/8/8/8/8/p7/4K3 b - - 0 1"),
            try Chess(fen: "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1"),
            try Chess(fen: "4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1"),
            try Chess(fen: "4k3/8/8/8/8/8/8/5KR1 w G - 0 1", isChess960: true),
            try Chess(fen: "4k3/8/8/8/8/8/8/R1K5 w A - 0 1", isChess960: true),
            try Chess(fen: "5kr1/8/8/8/8/8/8/4K3 b g - 0 1", isChess960: true),
        ]
        let evaluator = ChessHalfKAv2FullThreatsEvaluator(activationMode: .screlu)
        for start in positions {
            let baseThreat = ChessFullThreatsAccumulator(position: start)
            var badThreat = baseThreat
            let badApplied = badThreat.applyAction(-1, on: start)
            #expect(!badApplied)
            #expect(badThreat == baseThreat)

            let baseState = ChessHalfKAv2FullThreatsState(position: start)
            start.legalMask.forEach { action in
                var next = start
                guard (try? next.step(action)) != nil else { return }
                var incThreat = baseThreat
                let threatApplied = incThreat.applyAction(action, on: start)
                #expect(threatApplied)
                #expect(incThreat.lastUpdateChangedThreats <= ChessFullThreatsAccumulator.maxTheoreticalThreatPairs)
                let freshThreat = ChessFullThreatsAccumulator(position: next)
                #expect(incThreat == freshThreat)

                var incState = baseState
                let stateApplied = incState.applyAction(action, on: start)
                #expect(stateApplied)
                let freshState = ChessHalfKAv2FullThreatsState(position: next)
                #expect(incState == freshState)
                #expect(evaluator.evaluateCentipawns(state: incState, whiteToMove: next.whiteToMove)
                    == evaluator.evaluateCentipawns(state: freshState, whiteToMove: next.whiteToMove))
            }
        }
    }

    @Test("FullThreats and combined evaluator preserve bit-for-bit parity across multi-ply sequences of captures, checks, promotions, castling, and en passant")
    func fullThreatsMultiPlySequenceExactParity() throws {
        let sequences: [(start: Chess, uciMoves: [String])] = [
            (
                try Chess(fen: "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"),
                ["e2a6", "e8g8", "d5e6", "f7e6", "e1g1", "f6e4"]
            ),
            (
                try Chess(fen: "4k3/3p4/8/4P3/8/8/8/4K3 b - - 0 1"),
                ["d7d5", "e5d6", "e8f7", "d6d7", "f7f6", "d7d8q", "f6e6"]
            ),
            (
                try Chess(fen: "1rk4r/1pp2ppp/p7/8/4Q3/P7/1PP2PPP/1RK4R w BHbh - 0 1", isChess960: true),
                ["c1b1", "b8a8", "e4e8", "h8e8"]
            ),
        ]
        let evaluator = ChessHalfKAv2FullThreatsEvaluator(activationMode: .screlu)
        for (start, moves) in sequences {
            var cur = start
            var threatAcc = ChessFullThreatsAccumulator(position: cur)
            var state = ChessHalfKAv2FullThreatsState(position: cur)
            for uci in moves {
                let action = try cur.action(uci: Substring(uci))
                let threatApplied = threatAcc.applyAction(action, on: cur)
                let stateApplied = state.applyAction(action, on: cur)
                #expect(threatApplied)
                #expect(stateApplied)
                _ = try cur.step(action)
                let freshThreat = ChessFullThreatsAccumulator(position: cur)
                let freshState = ChessHalfKAv2FullThreatsState(position: cur)
                #expect(threatAcc == freshThreat)
                #expect(state == freshState)
                #expect(evaluator.evaluateCentipawns(state: state, whiteToMove: cur.whiteToMove)
                    == evaluator.evaluateCentipawns(position: cur))
            }
        }
    }

    @Test("NNUEActivationMode computes exact CReLU and SCReLU math across boundary inputs", arguments: [
        (Int32(-100), Int32(0), Int32(0)),
        (Int32(-1), Int32(0), Int32(0)),
        (Int32(0), Int32(0), Int32(0)),
        (Int32(32), Int32(32), Int32(8)),
        (Int32(64), Int32(64), Int32(32)),
        (Int32(127), Int32(127), Int32(127)),
        (Int32(250), Int32(127), Int32(127)),
    ])
    func activationModeCReLUAndSCReLUMath(raw: Int32, expectedCReLU: Int32, expectedSCReLU: Int32) {
        #expect(NNUEActivationMode.crelu.activateInt32(raw) == expectedCReLU)
        #expect(NNUEActivationMode.screlu.activateInt32(raw) == expectedSCReLU)
        #expect(NNUEActivationMode.crelu.activateInt16(Int16(clamping: raw)) == expectedCReLU)
        #expect(NNUEActivationMode.screlu.activateInt16(Int16(clamping: raw)) == expectedSCReLU)

        let unit = max(Float(-1.0), min(Float(2.0), Float(raw) / 127.0))
        let expectedUnitCReLU = min(Float(1.0), max(Float(0.0), unit))
        #expect(abs(NNUEActivationMode.crelu.activateFloat(unit) - expectedUnitCReLU) < 1e-6)
        #expect(abs(NNUEActivationMode.screlu.activateFloat(unit) - expectedUnitCReLU * expectedUnitCReLU) < 1e-6)
    }

    @Test("Quantization bounds prevent INT16 accumulator overflow and combined evaluator preserves Chess and Chess960 symmetries")
    func quantizationBoundsAndSymmetry() throws {
        let defaultBounds = NNUEQuantizationBounds.default
        let stockfishBounds = NNUEQuantizationBounds.stockfishInt16
        #expect(ChessFullThreatsAccumulator.verifyStaticWeights(within: defaultBounds))
        #expect(ChessFullThreatsAccumulator.verifyStaticWeights(within: stockfishBounds))
        #expect(defaultBounds.isAccumulatorSafe(maxActiveFeatures: ChessFullThreatsAccumulator.maxTheoreticalThreatPairs))
        #expect(stockfishBounds.isAccumulatorSafe(maxActiveFeatures: ChessFullThreatsAccumulator.maxTheoreticalThreatPairs))

        let tightBounds = NNUEQuantizationBounds(maxAbsFeatureWeight: 12, maxAbsOutputWeight: 6, maxAbsWeight: 1.5)
        #expect(tightBounds.clampFeatureWeight(40) == 12)
        #expect(tightBounds.clampFeatureWeight(-40) == -12)
        #expect(tightBounds.clampOutputWeight(20) == 6)
        #expect(tightBounds.clampOutputWeight(-20) == -6)
        #expect(abs(tightBounds.clampFloatWeight(2.5) - 1.5) < 1e-6)
        #expect(!tightBounds.isWithinBounds(featureWeights: [15], outputWeights: [4]))
        #expect(tightBounds.isWithinBounds(featureWeights: [12, -12], outputWeights: [6, -6]))

        let posWhite = try Chess(fen: "6k1/5ppp/8/8/8/2N5/5PPP/6K1 w - - 0 1")
        let posBlackFlipped = try Chess(fen: "6k1/5ppp/2n5/8/8/8/5PPP/6K1 b - - 0 1")
        let posMirroredX = try Chess(fen: "1k6/ppp5/8/8/8/5N2/PPP5/1K6 w - - 0 1")
        let screluEval = ChessHalfKAv2FullThreatsEvaluator(activationMode: .screlu, quantizationBounds: defaultBounds)
        let creluEval = ChessHalfKAv2FullThreatsEvaluator(activationMode: .crelu, quantizationBounds: defaultBounds)

        #expect(screluEval.evaluateCentipawns(position: posWhite) == screluEval.evaluateCentipawns(position: posBlackFlipped))
        #expect(screluEval.evaluateCentipawns(position: posWhite) == screluEval.evaluateCentipawns(position: posMirroredX))
        #expect(creluEval.evaluateCentipawns(position: posWhite) == creluEval.evaluateCentipawns(position: posBlackFlipped))

        let asymmetric = try Chess(fen: "6k1/5ppp/3q4/8/8/3R4/5PPP/6K1 w - - 0 1")
        let bdScrelu = screluEval.evaluateBreakdown(state: ChessHalfKAv2FullThreatsState(position: asymmetric), whiteToMove: true)
        let bdCrelu = creluEval.evaluateBreakdown(state: ChessHalfKAv2FullThreatsState(position: asymmetric), whiteToMove: true)
        #expect(bdScrelu.materialCp == -400)
        #expect(bdCrelu.materialCp == -400)
        #expect(bdScrelu.fullThreatsCp != bdCrelu.fullThreatsCp || bdScrelu.halfKACp != bdCrelu.halfKACp)
    }
}

@Suite("Issue #1115 Quiet/Endgame Corpus Guardrails, Midgame Correlation & Mate-in-6..50 Search Verification")
struct NNUEIssue1115GuardrailTests {
    @Test("Issue #1115 corpus split validator accepts 88% quiet + 12% DTZ/DTM endgame split and routes MLH cleanly")
    func corpusSplitAccepts88QuietAnd12Endgame() {
        let validRecords = Self.makeValidRecords(quietCount: 88, endgameCount: 12)
        let cfg = ChessCorpusGuardrailConfig()
        let curated = ChessCorpusGuardrail.curate(validRecords, config: cfg)
        #expect(curated.validation.passed)
        #expect(curated.validation.violations.isEmpty)
        #expect(abs(curated.validation.quietFraction - 0.88) < 1e-9)
        #expect(abs(curated.validation.endgameFraction - 0.12) < 1e-9)
        let mlhSamples = curated.samples.filter { $0.role == .movesLeftHead }
        #expect(mlhSamples.count == 12)
        for sample in mlhSamples {
            #expect(sample.valueWeight == 0.0 && sample.mlhWeight == 1.0)
            #expect(sample.mlhTarget >= 6.0 && sample.mlhTarget <= 50.0)
        }
    }

    @Test("Issue #1115 corpus guardrail rejects noisy tactical positions, composed mate studies, material inversions, and unbalanced splits")
    func corpusGuardrailRejectsNoisyComposedAndInverted() {
        let cfg = ChessCorpusGuardrailConfig()
        let validRecords = Self.makeValidRecords(quietCount: 88, endgameCount: 12)
        let invertedRecord = ChessPositionRecord(
            fen: "4k3/8/8/8/8/8/8/q3K3 w - - 0 1",
            evalCentipawns: 780.0, qSearchCentipawns: 780.0, outcomeZ: 1.0, pieceCount: 3)
        #expect(ChessCorpusGuardrail.isMaterialInverted(record: invertedRecord, config: cfg))

        let composedRecord = ChessPositionRecord(
            fen: "5rk1/pBp2ppp/5n2/5q2/Q3r3/2B4P/PP2nPPK/R3R3 w - - 3 18",
            evalCentipawns: 0.0, qSearchCentipawns: 0.0, outcomeZ: 1.0, pieceCount: 22,
            tags: ChessPositionTags(isComposedMateStudy: true))
        let noisyRecord = ChessPositionRecord(
            fen: Chess().fen, evalCentipawns: 100.0, qSearchCentipawns: 220.0, outcomeZ: 0.75, pieceCount: 24)

        let curated = ChessCorpusGuardrail.curate(
            validRecords + [invertedRecord, composedRecord, noisyRecord], config: cfg)
        #expect(curated.validation.passed)
        #expect(curated.rejectedMaterialInversionCount == 1)
        #expect(curated.rejectedComposedMateCount == 1)
        #expect(curated.rejectedNoisyCount == 1)

        var badSplit = curated.samples
        badSplit[0] = TaggedChessTrainingSample(
            record: invertedRecord, role: .valueAndWDL, phaseBucket: 0, valueWeight: 1.0, mlhWeight: 0.0, mlhTarget: 0.0)
        badSplit[1] = TaggedChessTrainingSample(
            record: noisyRecord, role: .valueAndWDL, phaseBucket: 5, valueWeight: 1.0, mlhWeight: 0.0, mlhTarget: 0.0)
        badSplit[2] = TaggedChessTrainingSample(
            record: composedRecord, role: .valueAndWDL, phaseBucket: 5, valueWeight: 1.0, mlhWeight: 0.0, mlhTarget: 0.0)
        let badReport = ChessCorpusGuardrail.validate(samples: badSplit, config: cfg)
        #expect(!badReport.passed)
        #expect(badReport.violations.contains(.materialInversionInValueSplit))
        #expect(badReport.violations.contains(.noisyPositionInValueSplit))
        #expect(badReport.violations.contains(.composedMateStudyInValueSplit))

        let unbalanced = ChessCorpusGuardrail.validate(
            samples: Array(curated.samples.prefix(50)) + Array(curated.samples.suffix(12)), config: cfg)
        #expect(!unbalanced.passed)
        #expect(unbalanced.violations.contains(.quietFractionOutOfRange))
    }

    @Test("Zugzwang NMP/LMR suppression, Zobrist cycle detection, and mate-in-6..50 PN-search diagnostics verify search improvements")
    func zugzwangSuppressionAndMateSearchDiagnostics() throws {
        let zugzwangPos = try Chess(fen: "6k1/5p1p/2p1pPpP/1pPpP1P1/1P1P4/8/8/7K w - - 0 1")
        let zugzwangClock15 = try Chess(fen: "6k1/5p1p/2p1pPpP/1pPpP1P1/1P1P4/8/8/7K w - - 15 9")
        #expect(ChessSearchMovePolicy.shouldSuppressNullMovePruning(position: zugzwangPos))
        #expect(ChessSearchMovePolicy.lateMoveReductionPlies(
            position: zugzwangPos, moveIndex: 5, depth: 6, givesCheck: false, isTactical: false) == 0)
        #expect(ChessSearchMovePolicy.shouldRouteToProofNumberSearch(position: zugzwangPos, expectedMatePlies: 20))
        #expect(ChessSearchMovePolicy.shouldPreserveLeafFromPruning(position: zugzwangPos))
        #expect(ChessSearchMovePolicy.detectsZobristCycle(
            position: zugzwangClock15, ancestorHashes: [zugzwangPos.zobristHash]))

        let openMid = try Chess(fen: "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
        #expect(!ChessSearchMovePolicy.shouldSuppressNullMovePruning(position: openMid))
        #expect(ChessSearchMovePolicy.lateMoveReductionPlies(
            position: openMid, moveIndex: 6, depth: 6, givesCheck: false, isTactical: false) > 0)

        let mateSuite = Self.mateValidationSuite()
        let baseline = try ChessMateSearchHarness.evaluateSuite(mateSuite, mode: .baselineShallowPruned, maxNodesPerCase: 15_000)
        let upgraded = try ChessMateSearchHarness.evaluateSuite(mateSuite, mode: .upgradedZobristPNS, maxNodesPerCase: 15_000)
        let searchDiag = ChessEndgameGuardrail.aggregateSearchDiagnostics(
            cases: mateSuite, baseline: baseline, upgraded: upgraded)
        #expect(searchDiag.passed)
        #expect(searchDiag.solveRateDelta >= 0.5)
        #expect(searchDiag.mate6To50Solved >= 3)
        #expect(searchDiag.totalCyclesDetected > 0)
        #expect(searchDiag.totalZugzwangGuardsTriggered > 0)
    }

    @Test("Midgame material-balance guardrail and SolverAblationBench Chess and Chess960 calibration pass issue #1115 checks")
    func midgameMaterialGuardrailAcrossChessAndChess960() async throws {
        let chessMidPositions = try Self.midgameChessPositions()
        let chess960MidPositions = try Self.midgameChess960Positions()
        let evaluator = ChessHalfKAv2FullThreatsEvaluator(activationMode: .screlu)
        let chessMidReport = ChessEndgameGuardrail.evaluateMidgameCorrelation(
            positions: chessMidPositions, evaluator: evaluator, environment: "chess")
        let chess960MidReport = ChessEndgameGuardrail.evaluateMidgameCorrelation(
            positions: chess960MidPositions, evaluator: evaluator, environment: "chess960")
        #expect(chessMidReport.passed && chessMidReport.pearsonRho >= 0.85)
        #expect(chess960MidReport.passed && chess960MidReport.pearsonRho >= 0.85)

        let (benchChess, bench960) = try await Self.runTrainedCalibrationBench(
            chessPositions: chessMidPositions, chess960Positions: chess960MidPositions, evaluator: evaluator)
        #expect(benchChess.environment == "chess" && bench960.environment == "chess960")
        #expect(benchChess.midgameSampleCount == chessMidPositions.count)
        #expect(bench960.midgameSampleCount == chess960MidPositions.count)
        #expect(benchChess.wdlBrierScore.isFinite && benchChess.expectedCalibrationError.isFinite)
        #expect(bench960.wdlBrierScore.isFinite && bench960.expectedCalibrationError.isFinite)
        #expect(benchChess.midgameMaterialCorrelation.isFinite && bench960.midgameMaterialCorrelation.isFinite)

        let mateSuite = Self.mateValidationSuite()
        let baseline = try ChessMateSearchHarness.evaluateSuite(mateSuite, mode: .baselineShallowPruned, maxNodesPerCase: 15_000)
        let upgraded = try ChessMateSearchHarness.evaluateSuite(mateSuite, mode: .upgradedZobristPNS, maxNodesPerCase: 15_000)
        let searchDiag = ChessEndgameGuardrail.aggregateSearchDiagnostics(
            cases: mateSuite, baseline: baseline, upgraded: upgraded)
        let corpusSamples = Self.makeCorpusSamples(
            positions: chessMidPositions + chess960MidPositions, evaluator: evaluator)
        let corpusReport = ChessCorpusGuardrail.validate(samples: corpusSamples)
        let fullGuardrail = ChessEndgameGuardrail.verify(
            corpus: corpusReport,
            chessMidgame: chessMidReport,
            chess960Midgame: chess960MidReport,
            searchDiagnostics: searchDiag)
        #expect(fullGuardrail.overallPassed)
    }
}

extension NNUEIssue1115GuardrailTests {
    private static func makeValidRecords(quietCount: Int, endgameCount: Int) -> [ChessPositionRecord] {
        let startFen = Chess().fen
        let endgameFen = "8/8/8/8/8/4k3/4P3/4K3 w - - 0 1"
        var records: [ChessPositionRecord] = []
        for idx in 0 ..< quietCount {
            records.append(ChessPositionRecord(
                fen: startFen,
                evalCentipawns: Float((idx % 40) - 20),
                qSearchCentipawns: Float((idx % 40) - 20) + (idx % 2 == 0 ? 25.0 : -35.0),
                outcomeZ: 0.5,
                pieceCount: 24))
        }
        for idx in 0 ..< endgameCount {
            records.append(ChessPositionRecord(
                fen: endgameFen,
                evalCentipawns: 350.0,
                qSearchCentipawns: 350.0,
                outcomeZ: 1.0,
                pieceCount: 3,
                tags: ChessPositionTags(naturalEndgameDistance: 6 + idx * 3)))
        }
        return records
    }

    private static func mateValidationSuite() -> [ChessMateBenchmarkCase] {
        [
            ChessMateBenchmarkCase(id: "mate_6", fen: "5rk1/pBp2ppp/5n2/5q2/Q3r3/2B4P/PP2nPPK/R3R3 w - - 3 18", expectedMateIn: 6),
            ChessMateBenchmarkCase(id: "mate_8", fen: "7k/3N1p1p/5P1P/8/8/1p6/1P1K4/8 w - - 0 1", expectedMateIn: 8, isZugzwang: true),
            ChessMateBenchmarkCase(id: "mate_10", fen: "6k1/3N1p1p/2p1pPpP/2PpP1P1/3P4/8/8/1K6 w - - 0 1", expectedMateIn: 10, isZugzwang: true),
            ChessMateBenchmarkCase(id: "mate_14", fen: "6k1/3N1p1p/2p1pPpP/2PpP1P1/3P4/8/8/7K w - - 0 1", expectedMateIn: 14, isZugzwang: true),
        ]
    }
    private static func midgameChessPositions() throws -> [Chess] {
        [
            try Chess(fen: "2r2rk1/1pp2ppp/p7/8/8/P7/1PP2PPP/2R2RK1 w - - 0 1"),
            try Chess(fen: "2r2rk1/1pp2ppp/p7/8/4N3/P7/1PP2PPP/2R2RK1 w - - 0 1"),
            try Chess(fen: "5rk1/1pp2ppp/p7/8/8/P7/1PP2PPP/2R2RK1 w - - 0 1"),
            try Chess(fen: "2r2rk1/1pp2ppp/p7/8/3Q4/P7/1PP2PPP/2R2RK1 w - - 0 1"),
            try Chess(fen: "2r2rk1/1pp2ppp/p2n4/8/8/P7/1PP2PPP/2R2RK1 w - - 0 1"),
            try Chess(fen: "2r2rk1/1pp2ppp/p7/8/8/P7/1PP2PPP/5RK1 w - - 0 1"),
            try Chess(fen: "2r2rk1/1pp2ppp/p2q4/8/8/P7/1PP2PPP/2R2RK1 w - - 0 1"),
        ]
    }

    private static func midgameChess960Positions() throws -> [Chess] {
        [
            try Chess(fen: "1r1q1rk1/1pp2ppp/p7/8/8/P7/1PP2PPP/1R1Q1RK1 w - - 0 1", isChess960: true),
            try Chess(fen: "1r1q1rk1/1pp2ppp/p7/8/4B3/P7/1PP2PPP/1R1Q1RK1 w - - 0 1", isChess960: true),
            try Chess(fen: "1r3rk1/1pp2ppp/p7/8/8/P7/1PP2PPP/1R1Q1RK1 w - - 0 1", isChess960: true),
            try Chess(fen: "1rk4r/1pp2ppp/p7/8/4Q3/P7/1PP2PPP/1RK4R w BHbh - 0 1", isChess960: true),
            try Chess(fen: "1r1q1rk1/1pp2ppp/p2n4/8/8/P7/1PP2PPP/1R1Q1RK1 w - - 0 1", isChess960: true),
            try Chess(fen: "1r1q1rk1/1pp2ppp/p7/8/8/P7/1PP2PPP/1R3RK1 w - - 0 1", isChess960: true),
            try Chess(fen: "1r1q1rk1/1pp2ppp/p2b4/8/8/P7/1PP2PPP/5RK1 w - - 0 1", isChess960: true),
        ]
    }

    private static func makeCalibrationSamples(
        positions: [Chess],
        evaluator: ChessHalfKAv2FullThreatsEvaluator
    ) -> [NNUECalibrationSample] {
        positions.map { pos in
            let cp = Float(evaluator.evaluateCentipawns(position: pos))
            let z = NNUELossMath.sigmoid(cp / 410.0)
            let rec = ChessPositionRecord(position: pos, evalCentipawns: cp, qSearchCentipawns: cp, outcomeZ: z)
            return NNUECalibrationSample(position: pos, record: rec)
        }
    }

    private static func makeCorpusSamples(
        positions: [Chess],
        evaluator: ChessHalfKAv2FullThreatsEvaluator
    ) -> [TaggedChessTrainingSample] {
        var quiet: [TaggedChessTrainingSample] = []
        for idx in 0 ..< 44 {
            let pos = positions[idx % positions.count]
            let cp = Float(evaluator.evaluateCentipawns(position: pos))
            let z = NNUELossMath.sigmoid(cp / 410.0)
            let rec = ChessPositionRecord(position: pos, evalCentipawns: cp, qSearchCentipawns: cp, outcomeZ: z)
            quiet.append(TaggedChessTrainingSample(
                record: rec, role: .valueAndWDL, phaseBucket: pos.phaseBucket,
                valueWeight: 1.0, mlhWeight: 0.0, mlhTarget: 0.0))
        }
        let endPos = try? Chess(fen: "8/8/8/8/8/4k3/4P3/4K3 w - - 0 1")
        let endFen = endPos?.fen ?? "8/8/8/8/8/4k3/4P3/4K3 w - - 0 1"
        var endgame: [TaggedChessTrainingSample] = []
        for idx in 0 ..< 6 {
            let rec = ChessPositionRecord(
                fen: endFen, evalCentipawns: 350.0, qSearchCentipawns: 350.0, outcomeZ: 1.0,
                pieceCount: 3, tags: ChessPositionTags(naturalEndgameDistance: 10 + idx * 4))
            endgame.append(TaggedChessTrainingSample(
                record: rec, role: .movesLeftHead, phaseBucket: 0,
                valueWeight: 0.0, mlhWeight: 1.0, mlhTarget: Float(10 + idx * 4)))
        }
        return quiet + endgame
    }

    private static func runTrainedCalibrationBench(
        chessPositions: [Chess],
        chess960Positions: [Chess],
        evaluator: ChessHalfKAv2FullThreatsEvaluator
    ) async throws -> (chess: ChessNNUECalibrationReport, chess960: ChessNNUECalibrationReport) {
        var cfg = SolverModelConfig(spec: Chess.spec)
        cfg.latentDimensions = 32
        cfg.operatorDimensions = 16
        cfg.attentionHeads = 4
        cfg.rolloutHorizon = 4
        let actor = SolverLatentActor(modelConfig: cfg, ksClusters: 16, koClusters: 8, seed: 77)
        let heads = SolverAuxiliaryHeads(latentDimensions: 32)
        let opt = AdamW(learningRate: 1e-2)
        let endPos = try Chess(fen: "8/8/8/8/8/4k3/4P3/4K3 w - - 0 1")
        let allPositions = chessPositions + chess960Positions + [endPos, endPos]
        let encoded = try await actor.encodePhaseBucketTrunks(positions: allPositions)
        let b = encoded.count
        let d = encoded.latentDim
        let trunk = AuxTrunkLatents(
            zTildeCond: MLXArray(encoded.zTildeCondFlat).reshaped(b, d),
            zTildeSub: MLXArray(encoded.zTildeSubFlat).reshaped(b, d),
            delta: MLXArray(encoded.deltaFlat).reshaped(b, d))
        let chessSamples = makeCalibrationSamples(positions: chessPositions, evaluator: evaluator)
        let chess960Samples = makeCalibrationSamples(positions: chess960Positions, evaluator: evaluator)
        let trainSamples = (chessSamples + chess960Samples).map {
            TaggedChessTrainingSample(
                record: $0.record, role: .valueAndWDL, phaseBucket: $0.position.phaseBucket,
                valueWeight: 1.0, mlhWeight: 0.0, mlhTarget: 0.0)
        } + (0 ..< 2).map { idx in
            TaggedChessTrainingSample(
                record: ChessPositionRecord(
                    position: endPos, evalCentipawns: 350.0, qSearchCentipawns: 350.0, outcomeZ: 1.0,
                    tags: ChessPositionTags(naturalEndgameDistance: 12 + idx * 4)),
                role: .movesLeftHead, phaseBucket: endPos.phaseBucket,
                valueWeight: 0.0, mlhWeight: 1.0, mlhTarget: Float(12 + idx * 4))
        }
        let batch = NNUEPhaseBucketBatch(samples: trainSamples, auxTargets: allPositions.map { $0.auxiliaryTargets() })
        for _ in 0 ..< 48 {
            _ = SolverAuxiliaryHeads.trainPhaseBucketedStep(
                heads: heads, optimizer: opt, trunk: trunk, batch: batch,
                config: NNUELossConfig(lambda: 0.8, gamma: 2.6, quantWeightLimit: 1.98))
        }
        let chessReport = try await SolverAblationRunner.evaluateChessNNUECalibration(
            actor: actor, auxiliaryHeads: heads, samples: chessSamples)
        let chess960Report = try await SolverAblationRunner.evaluateChess960NNUECalibration(
            actor: actor, auxiliaryHeads: heads, samples: chess960Samples)
        return (chessReport, chess960Report)
    }
}
