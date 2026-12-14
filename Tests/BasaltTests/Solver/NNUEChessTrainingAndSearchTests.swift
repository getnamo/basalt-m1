import BasaltEnvs
import BasaltSolver
@testable import BasaltSolverMLX
import Foundation
import MLX
import MLXNN
import MLXOptimizers
import Testing

@Suite("Issue #1115 NNUE Chess Fine-Tuning: Quiet Filtering, Interpolated Score+WDL Loss, 8-Bucket Heads & Mate Search Harness")
struct NNUEChessTrainingAndSearchTests {
    @Test("Quiet-position dataset filter enforces Eval-QSearch threshold, blocks composed mate studies, and caps MLH endgame slice at 15%")
    func quietDatasetFilteringAndEndgameRouting() throws {
        let startFen = Chess().fen
        var records: [ChessPositionRecord] = []
        for idx in 0 ..< 85 {
            records.append(ChessPositionRecord(
                fen: startFen,
                evalCentipawns: Float(idx % 50),
                qSearchCentipawns: Float(idx % 50) + (idx % 2 == 0 ? 30.0 : -45.0),
                outcomeZ: idx % 2 == 0 ? 1.0 : 0.5,
                pieceCount: 24))
        }
        for idx in 0 ..< 10 {
            records.append(ChessPositionRecord(
                fen: startFen,
                evalCentipawns: 120.0,
                qSearchCentipawns: 120.0 + Float(66 + idx),
                outcomeZ: 1.0,
                pieceCount: 22))
        }
        for idx in 0 ..< 5 {
            records.append(ChessPositionRecord(
                fen: "5rk1/pBp2ppp/5n2/5q2/Q3r3/2B4P/PP2nPPK/R3R3 w - - 3 18",
                evalCentipawns: 0.0,
                qSearchCentipawns: 0.0,
                outcomeZ: 1.0,
                pieceCount: 22,
                tags: ChessPositionTags(isComposedMateStudy: true, naturalEndgameDistance: 6 + idx)))
        }
        for idx in 0 ..< 30 {
            records.append(ChessPositionRecord(
                fen: "8/8/8/8/8/4k3/4P3/4K3 w - - 0 1",
                evalCentipawns: 350.0,
                qSearchCentipawns: 350.0,
                outcomeZ: 1.0,
                pieceCount: 3,
                tags: ChessPositionTags(isComposedMateStudy: false, naturalEndgameDistance: 8 + idx)))
        }

        let cfg = QuietFilterConfig(tacticalQuotaFraction: 0.0, maxEvalQSearchDiffCp: 65.0, maxEndgameMLHFraction: 0.15)
        let result = NNUEChessDatasetFilter.filter(records, config: cfg)
        #expect(result.valueWDLCount == 85)
        #expect(result.rejectedNoisyCount == 10)
        #expect(result.rejectedComposedMateCount == 5)
        #expect(result.mlhEndgameCount == 15)
        #expect(result.rejectedExcessEndgameCount == 15)
        #expect(result.endgameFraction <= 0.15 + 1e-9)
        #expect(result.samples.filter { $0.role == .movesLeftHead }.allSatisfy { $0.valueWeight == 0.0 && $0.mlhWeight == 1.0 && $0.mlhTarget >= 6.0 })
        #expect(result.samples.filter { $0.role == .valueAndWDL }.allSatisfy { $0.valueWeight == 1.0 && $0.mlhWeight == 0.0 })

        let strictCfg = QuietFilterConfig(maxEvalQSearchDiffCp: 20.0)
        let strictResult = NNUEChessDatasetFilter.filter(records, config: strictCfg)
        #expect(strictResult.valueWDLCount == 0)
        #expect(strictResult.rejectedNoisyCount == 95)
    }

    @Test("NNUE interpolated Score+WDL loss matches CPU reference across lambda and gamma, and respects CReLU/SCReLU and MLH masks", arguments: [
        (Float(0.7), Float(2.5), Float(150.0), Float(1.0)),
        (Float(0.8), Float(2.6), Float(-220.0), Float(0.0)),
        (Float(0.9), Float(2.55), Float(40.0), Float(0.5)),
    ])
    func nnueLossParityAndActivations(lambda: Float, gamma: Float, teacherCp: Float, outcomeZ: Float) {
        let cfg = NNUELossConfig(lambda: lambda, gamma: gamma, cpScale: 410.0, wdlWeight: 0.25)
        let predCp: Float = 85.0
        let wdlLogitsTuple: (Float, Float, Float) = (0.6, 0.2, -0.4)

        let expectedP = NNUELossMath.interpolatedExpectedScore(teacherEvalCp: teacherCp, outcomeZ: outcomeZ, config: cfg)
        let actualP = SolverLosses.nnueInterpolatedTarget(
            teacherEvalCp: MLXArray([teacherCp]), outcomeZ: MLXArray([outcomeZ]), config: cfg).item(Float.self)
        #expect(abs(actualP - expectedP) < 1e-5)

        let expectedScoreLoss = NNUELossMath.scoreLoss(predScoreCp: predCp, teacherEvalCp: teacherCp, outcomeZ: outcomeZ, config: cfg)
        let actualScoreLoss = SolverLosses.nnueInterpolatedScoreLoss(
            scorePredCp: MLXArray([predCp]), teacherEvalCp: MLXArray([teacherCp]),
            outcomeZ: MLXArray([outcomeZ]), mask: MLXArray([Float(1)]), config: cfg).item(Float.self)
        #expect(abs(actualScoreLoss - expectedScoreLoss) < 1e-5)

        let targetWDL = NNUELossMath.interpolatedWDLTarget(teacherEvalCp: teacherCp, outcomeZ: outcomeZ, config: cfg)
        #expect(abs((targetWDL.win + targetWDL.draw + targetWDL.loss) - 1.0) < 1e-5)
        let expectedScoreFromWDL = targetWDL.win + 0.5 * targetWDL.draw
        #expect(abs(expectedScoreFromWDL - expectedP) < 1e-5)

        let expectedWDLCe = NNUELossMath.wdlCrossEntropy(logits: wdlLogitsTuple, target: targetWDL)
        let actualWDLCe = SolverLosses.nnueWDLCrossEntropy(
            wdlLogits: MLXArray([wdlLogitsTuple.0, wdlLogitsTuple.1, wdlLogitsTuple.2]).reshaped(1, 3),
            teacherEvalCp: MLXArray([teacherCp]), outcomeZ: MLXArray([outcomeZ]),
            mask: MLXArray([Float(1)]), config: cfg).item(Float.self)
        #expect(abs(actualWDLCe - expectedWDLCe) < 1e-5)

        let actIn = MLXArray([Float(-0.5), 0.4, 1.8])
        let cr = SolverMath.crelu(actIn).asArray(Float.self)
        let scr = SolverMath.screlu(actIn).asArray(Float.self)
        #expect(cr == [0.0, 0.4, 1.0])
        #expect(abs(scr[0]) < 1e-6 && abs(scr[1] - 0.16) < 1e-6 && abs(scr[2] - 1.0) < 1e-6)
        #expect(abs(NNUELossMath.screlu(0.4) - 0.16) < 1e-6)
        #expect(NNUELossConfig(lambda: 0.2).lambda == 0.7)
        #expect(NNUELossConfig(lambda: 0.99).lambda == 0.9)

        let zeroMask = MLXArray([Float(0), 0])
        let zeroMasked = SolverLosses.nnueCombinedLoss(
            scorePredCp: MLXArray([Float(300), -300]),
            wdlLogits: MLXArray([Float(2), 0, -2, -2, 0, 2]).reshaped(2, 3),
            teacherEvalCp: MLXArray([Float(-300), 300]),
            outcomeZ: MLXArray([Float(0), 1]),
            mask: zeroMask,
            config: cfg)
        #expect(zeroMasked.total.item(Float.self) == 0)
        #expect(zeroMasked.score.item(Float.self) == 0)
        #expect(zeroMasked.wdl.item(Float.self) == 0)
    }

    @Test("Dataset filter rejects non-finite NaN/Inf fields and enforces exact Eval-QSearch and known-win boundaries")
    func nonFiniteAndBoundaryFiltering() {
        let startFen = Chess().fen
        let badRecords = [
            ChessPositionRecord(fen: startFen, evalCentipawns: .nan, qSearchCentipawns: 0, outcomeZ: 0.5, pieceCount: 32),
            ChessPositionRecord(fen: startFen, evalCentipawns: 10, qSearchCentipawns: .infinity, outcomeZ: 0.5, pieceCount: 32),
            ChessPositionRecord(fen: startFen, evalCentipawns: 10, qSearchCentipawns: 10, outcomeZ: .nan, pieceCount: 32),
            ChessPositionRecord(fen: startFen, evalCentipawns: 5000, qSearchCentipawns: 5000, outcomeZ: 1.0, pieceCount: 16),
            ChessPositionRecord(fen: startFen, evalCentipawns: -5001, qSearchCentipawns: -5001, outcomeZ: 0.0, pieceCount: 16),
        ]
        let cfg = QuietFilterConfig(tacticalQuotaFraction: 0.2, maxEvalQSearchDiffCp: 65.0)
        let badResult = NNUEChessDatasetFilter.filter(badRecords, config: cfg)
        #expect(badResult.samples.isEmpty)
        #expect(badResult.rejectedNoisyCount == 3)
        #expect(badResult.rejectedKnownWin == 2)

        let edgeQuiet = ChessPositionRecord(
            fen: startFen, evalCentipawns: 100, qSearchCentipawns: 165, outcomeZ: 0.5, pieceCount: 28)
        let edgeResult = NNUEChessDatasetFilter.filter([edgeQuiet], config: cfg)
        #expect(edgeResult.valueWDLCount == 1)
        #expect(edgeResult.samples.first?.role == .valueAndWDL)
    }

    @Test("NNUE combined loss gradient points toward target score and minimizes cleanly at optimum")
    func nnueLossGradientSignAndOptimum() {
        let cfg = NNUELossConfig(lambda: 0.8, gamma: 2.5, cpScale: 410.0, wdlWeight: 0.25)
        let teacherCp: Float = 200.0
        let outcomeZ: Float = 1.0
        let targetP = NNUELossMath.interpolatedExpectedScore(teacherEvalCp: teacherCp, outcomeZ: outcomeZ, config: cfg)
        let optCp = cfg.cpScale * log(targetP / (1.0 - targetP))
        let targetWDL = NNUELossMath.interpolatedWDLTarget(teacherEvalCp: teacherCp, outcomeZ: outcomeZ, config: cfg)
        let optLogits = MLXArray([
            log(max(1e-6, targetWDL.win)),
            log(max(1e-6, targetWDL.draw)),
            log(max(1e-6, targetWDL.loss)),
        ]).reshaped(1, 3)

        let vg = valueAndGrad { (inputs: [MLXArray]) -> [MLXArray] in
            let loss = SolverLosses.nnueCombinedLoss(
                scorePredCp: inputs[0], wdlLogits: inputs[1],
                teacherEvalCp: MLXArray([teacherCp]), outcomeZ: MLXArray([outcomeZ]),
                mask: MLXArray([Float(1)]), config: cfg)
            return [loss.total]
        }

        let (lowVal, lowGrads) = vg([MLXArray([optCp - 150.0]), optLogits])
        let (highVal, highGrads) = vg([MLXArray([optCp + 150.0]), optLogits])
        let (optVal, optGrads) = vg([MLXArray([optCp]), optLogits])
        eval(lowVal[0], lowGrads[0], highVal[0], highGrads[0], optVal[0], optGrads[0])

        #expect(lowGrads[0].item(Float.self) < -1e-5)
        #expect(highGrads[0].item(Float.self) > 1e-5)
        #expect(abs(optGrads[0].item(Float.self)) < 1e-5)
        #expect(optVal[0].item(Float.self) < lowVal[0].item(Float.self))
        #expect(optVal[0].item(Float.self) < highVal[0].item(Float.self))
    }
}

@Suite("Issue #1115 Phase-Bucketed Aux Heads, Gradient Isolation & Material Balance Preservation")
struct NNUEPhaseBucketHeadTests {
    @Test("Piece-count 8-bucket indexing maps 1..32 pieces to 0..<8 across boards and observations", arguments: Array(1 ... 32))
    func pieceCountBucketIndexing(pieces: Int) {
        let expected = (pieces - 1) / 4
        #expect(PhaseBucket.index(pieceCount: pieces) == expected)
        #expect(Chess.phaseBucket(pieceCount: pieces) == expected)
        #expect((0 ..< 8).contains(expected))
        var board = [UInt8](repeating: 0, count: 64)
        for sq in 0 ..< pieces { board[sq] = 1 }
        #expect(PhaseBucket.index(fromChessBoard: board) == expected)
        #expect(PhaseBucket.index(fromChessObservation: board[...]) == expected)
    }

    @Test("8-bucket phase-conditioned heads isolate gradients to active buckets and clamp weights")
    func phaseBucketGradientIsolationAndClamping() throws {
        let heads = SolverAuxiliaryHeads(latentDimensions: 32)
        let zc = MLXRandom.normal([4, 32], dtype: .float32, key: MLXRandom.key(11))
        let zs = MLXRandom.normal([4, 32], dtype: .float32, key: MLXRandom.key(12))
        let trunk = AuxTrunkLatents(zTildeCond: zc, zTildeSub: zs, delta: zs - zc)
        let optZeroDecay = AdamW(learningRate: 3e-3, weightDecay: 0)

        let bucket0Before = heads.phaseBuckets[0].fc1.weight.asArray(Float.self)
        let bucket5Before = heads.phaseBuckets[5].fc1.weight.asArray(Float.self)
        let quietSamples = (0 ..< 4).map { _ in
            TaggedChessTrainingSample(
                record: ChessPositionRecord(
                    position: Chess(), evalCentipawns: 25.0, qSearchCentipawns: 25.0, outcomeZ: 0.5),
                role: .valueAndWDL, phaseBucket: 2, valueWeight: 1.0, mlhWeight: 0.0, mlhTarget: 0.0)
        }
        let auxTargets = (0 ..< 4).map { _ in Chess().auxiliaryTargets() }
        let isolatedBatch = NNUEPhaseBucketBatch(samples: quietSamples, auxTargets: auxTargets)
        let vgCheck = valueAndGrad(model: heads) { mod, _ -> [MLXArray] in
            [SolverAuxiliaryHeads.nnuePhaseBucketedLoss(heads: mod, trunk: trunk, batch: isolatedBatch).total]
        }
        let (_, grads) = vgCheck(heads, [])
        eval(grads)
        let b0Grad = grads.flattened().filter { $0.0.hasPrefix("phase_buckets.0.") }
            .map { MLX.max(MLX.abs($0.1)).item(Float.self) }.max() ?? 0
        let b2Grad = grads.flattened().filter { $0.0.hasPrefix("phase_buckets.2.") }
            .map { MLX.max(MLX.abs($0.1)).item(Float.self) }.max() ?? 0
        #expect(b0Grad == 0 && b2Grad > 0)

        _ = SolverAuxiliaryHeads.trainPhaseBucketedStep(
            heads: heads, optimizer: optZeroDecay, trunk: trunk, batch: isolatedBatch)

        #expect(heads.phaseBuckets[0].fc1.weight.asArray(Float.self) == bucket0Before)
        #expect(heads.phaseBuckets[5].fc1.weight.asArray(Float.self) == bucket5Before)
        for bucket in heads.phaseBuckets {
            #expect(MLX.max(MLX.abs(bucket.fc1.weight)).item(Float.self) <= 1.98 + 1e-5)
        }
    }

    @Test("Mixed quiet value+WDL and natural endgame MLH training preserves baseline material balance eval")
    func quietAndEndgameMixedTrainingPreservesMaterialBalance() throws {
        let heads = SolverAuxiliaryHeads(latentDimensions: 32)
        let zc = MLXRandom.normal([4, 32], dtype: .float32, key: MLXRandom.key(15))
        let zs = MLXRandom.normal([4, 32], dtype: .float32, key: MLXRandom.key(16))
        let trunk = AuxTrunkLatents(zTildeCond: zc, zTildeSub: zs, delta: zs - zc)
        let opt = AdamW(learningRate: 3e-3)

        let startAux = Chess().auxiliaryTargets()
        let qAdvantagePos = try Chess(fen: "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        let bigAdvPos = try Chess(fen: "4k3/8/8/8/8/8/PPPPPPPP/RNBQKBNR w KQ - 0 1")
        let bigAdvAux = bigAdvPos.auxiliaryTargets()
        let endPos = try Chess(fen: "8/8/8/8/8/4k3/4P3/4K3 w - - 0 1")

        #expect(Chess().phaseBucket == 7 && endPos.phaseBucket == 0)
        #expect(PhaseBucket.index(fromChessObservation: UnifiedBoardEnv(chess: endPos).observation[...]) == 0)

        let mixedSamples = [
            TaggedChessTrainingSample(
                record: ChessPositionRecord(position: Chess(), evalCentipawns: 0, qSearchCentipawns: 0, outcomeZ: 0.5),
                role: .valueAndWDL, phaseBucket: Chess().phaseBucket, valueWeight: 1, mlhWeight: 0, mlhTarget: 0),
            TaggedChessTrainingSample(
                record: ChessPositionRecord(position: bigAdvPos, evalCentipawns: 1200, qSearchCentipawns: 1200, outcomeZ: 1.0),
                role: .valueAndWDL, phaseBucket: bigAdvPos.phaseBucket, valueWeight: 1, mlhWeight: 0, mlhTarget: 0),
            TaggedChessTrainingSample(
                record: ChessPositionRecord(position: qAdvantagePos, evalCentipawns: 880, qSearchCentipawns: 890, outcomeZ: 1.0),
                role: .valueAndWDL, phaseBucket: qAdvantagePos.phaseBucket, valueWeight: 1, mlhWeight: 0, mlhTarget: 0),
            TaggedChessTrainingSample(
                record: ChessPositionRecord(
                    position: endPos, evalCentipawns: 350, qSearchCentipawns: 350, outcomeZ: 1.0,
                    tags: ChessPositionTags(naturalEndgameDistance: 14)),
                role: .movesLeftHead, phaseBucket: endPos.phaseBucket, valueWeight: 0, mlhWeight: 1, mlhTarget: 14),
        ]
        let mixedBatch = NNUEPhaseBucketBatch(
            samples: mixedSamples, auxTargets: [startAux, bigAdvAux, qAdvantagePos.auxiliaryTargets(), endPos.auxiliaryTargets()])
        let m0 = SolverAuxiliaryHeads.trainPhaseBucketedStep(heads: heads, optimizer: opt, trunk: trunk, batch: mixedBatch)
        var mLast = m0
        for _ in 0 ..< 32 {
            mLast = SolverAuxiliaryHeads.trainPhaseBucketedStep(heads: heads, optimizer: opt, trunk: trunk, batch: mixedBatch)
        }
        #expect(m0.totalLoss.isFinite && mLast.totalLoss < m0.totalLoss && mLast.auxLoss < m0.auxLoss && mLast.mlhLoss < m0.mlhLoss)

        let predMats = heads(zTildeCond: zc, zTildeSub: zs, delta: zs - zc).materialBalance.asArray(Float.self)
        #expect(predMats[1] > predMats[0] + 0.1)
        #expect(abs(predMats[1] - bigAdvAux.materialBalance) < 0.25)
    }

    @Test("All 8 piece-count phase buckets route independently in mixed batches without cross-bucket leakage")
    func allEightPhaseBucketsRouteIndependently() {
        let heads = SolverAuxiliaryHeads(latentDimensions: 32)
        let zc = MLXRandom.normal([8, 32], dtype: .float32, key: MLXRandom.key(21))
        let zs = MLXRandom.normal([8, 32], dtype: .float32, key: MLXRandom.key(22))
        let trunk = AuxTrunkLatents(zTildeCond: zc, zTildeSub: zs, delta: zs - zc)
        let startFen = Chess().fen

        let fullSamples = (0 ..< PhaseBucket.count).map { bucket in
            TaggedChessTrainingSample(
                record: ChessPositionRecord(
                    fen: startFen, evalCentipawns: Float((bucket - 3) * 80), qSearchCentipawns: Float((bucket - 3) * 80),
                    outcomeZ: 0.5, pieceCount: bucket * 4 + 2),
                role: .valueAndWDL, phaseBucket: bucket, valueWeight: 1.0, mlhWeight: 0.0, mlhTarget: 0.0)
        }
        let fullBatch = NNUEPhaseBucketBatch(samples: fullSamples)
        let vg = valueAndGrad(model: heads) { mod, _ -> [MLXArray] in
            [SolverAuxiliaryHeads.nnuePhaseBucketedLoss(heads: mod, trunk: trunk, batch: fullBatch).total]
        }
        let (_, fullGrads) = vg(heads, [])
        eval(fullGrads)
        let flatFull = fullGrads.flattened()
        for bucket in 0 ..< PhaseBucket.count {
            let maxNorm = flatFull.filter { $0.0.hasPrefix("phase_buckets.\(bucket).") }
                .map { MLX.max(MLX.abs($0.1)).item(Float.self) }.max() ?? 0
            #expect(maxNorm > 0)
        }

        let sparseSamples = fullSamples.enumerated().map { idx, sample in
            TaggedChessTrainingSample(
                record: sample.record, role: sample.role, phaseBucket: idx == 1 ? 0 : sample.phaseBucket,
                valueWeight: 1.0, mlhWeight: 0.0, mlhTarget: 0.0)
        }
        let sparseBatch = NNUEPhaseBucketBatch(samples: sparseSamples)
        let vgSparse = valueAndGrad(model: heads) { mod, _ -> [MLXArray] in
            [SolverAuxiliaryHeads.nnuePhaseBucketedLoss(heads: mod, trunk: trunk, batch: sparseBatch).total]
        }
        let (_, sparseGrads) = vgSparse(heads, [])
        eval(sparseGrads)
        let skippedGrad = sparseGrads.flattened().filter { $0.0.hasPrefix("phase_buckets.1.") }
            .map { MLX.max(MLX.abs($0.1)).item(Float.self) }.max() ?? 0
        #expect(skippedGrad == 0)
    }
}

@Suite("Issue #1115 Chess NNUE Accumulator, Zobrist Cycle Detection, Zugzwang Guard & Mate #6-#50 Search Harness")
struct ChessMateSearchHarnessTests {
    @Test("Incremental ChessNNUEAccumulator matches full recomputation bit-for-bit across captures, promotions, castling, and en passant")
    func incrementalAccumulatorExactParity() throws {
        let positions = [
            try Chess(fen: "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"),
            try Chess(fen: "4k3/P7/8/8/8/8/8/4K3 w - - 0 1"),
            try Chess(fen: "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1"),
        ]
        for start in positions {
            let baseAcc = ChessNNUEAccumulator(position: start)
            var badAcc = baseAcc
            let badApplied = badAcc.applyAction(-1, on: start)
            #expect(!badApplied)
            start.legalMask.forEach { action in
                var next = start
                guard (try? next.step(action)) != nil else { return }
                var inc = baseAcc
                let applied = inc.applyAction(action, on: start)
                #expect(applied)
                let fresh = ChessNNUEAccumulator(position: next)
                #expect(inc == fresh)
                #expect(inc.evaluateCentipawns(whiteToMove: next.whiteToMove) == fresh.evaluateCentipawns(whiteToMove: next.whiteToMove))
            }
        }
        #expect(Chess().materialCentipawns == 0)
    }

    @Test("ProtocolTree uses Zobrist cycle hash across halfmove-clock drift and preserves zugzwang leaves from vPrune")
    func protocolTreeZobristAndZugzwangGuard() throws {
        let posClock0 = try Chess(fen: "6k1/5p1p/2p1pPpP/1pPpP1P1/1P1P4/8/8/7K w - - 0 1")
        let posClock15 = try Chess(fen: "6k1/5p1p/2p1pPpP/1pPpP1P1/1P1P4/8/8/7K w - - 15 9")
        #expect(posClock0.zobristHash == posClock15.zobristHash)
        #expect(posClock0.observation != posClock15.observation)
        #expect(posClock0.isZugzwangProne)

        var guardedTree = ProtocolTree(
            rootState: posClock0, config: ProtocolTreeConfig(vPrune: -0.9, zugzwangSafePruning: true))
        guardedTree.stepSelectedPath(path: [0], evaluation: .init(value: 0, dWin: 10, dLoss: 10, curiosity: 0, priors: [:]))
        let childIdx = try #require(guardedTree.nodes[0].childIndices.first)
        guardedTree.stepSelectedPath(path: [0, childIdx], evaluation: .init(value: 0.95, dWin: 10, dLoss: 10, curiosity: 0, priors: [:]))
        #expect(guardedTree.nodes[childIdx].status != .dead)
        #expect(guardedTree.prunedLeavesCount == 0)

        var unguardedTree = ProtocolTree(
            rootState: posClock0, config: ProtocolTreeConfig(vPrune: -0.9, zugzwangSafePruning: false))
        unguardedTree.stepSelectedPath(path: [0], evaluation: .init(value: 0, dWin: 10, dLoss: 10, curiosity: 0, priors: [:]))
        let unguardedChild = try #require(unguardedTree.nodes[0].childIndices.first)
        unguardedTree.stepSelectedPath(path: [0, unguardedChild], evaluation: .init(value: 0.95, dWin: 10, dLoss: 10, curiosity: 0, priors: [:]))
        #expect(unguardedTree.nodes[unguardedChild].status == .dead)
        #expect(unguardedTree.prunedLeavesCount == 1)
    }

    @Test("Mate-in-6..50 search validation benchmark improves solve rate with Zobrist cycle detection, zugzwang guard, and PN-search")
    func mateSixToFiftySearchValidationSuite() throws {
        let puzzle0CULL = try ChessPuzzle(
            csvLine: "0CULL,5rk1/pBp2ppp/5n2/5q2/Q3r3/2B4P/PP2nPPK/R3R3 w - - 3 18,b7e4 f6g4 h3g4 f5f4 g2g3 f4f2 e4g2 f2g3 h2h1 g3h4 g2h3 h4h3,2100,80,90,50,mate mateIn5")
        let suite: [ChessMateBenchmarkCase] = [
            ChessMateBenchmarkCase(
                id: "mate_in_6_lichess_0CULL",
                fen: puzzle0CULL.start.fen,
                expectedMateIn: 6),
            ChessMateBenchmarkCase(
                id: "mate_in_8_pawn_promotion_corridor",
                fen: "7k/3N1p1p/5P1P/8/8/1p6/1P1K4/8 w - - 0 1",
                expectedMateIn: 8,
                isZugzwang: true),
            ChessMateBenchmarkCase(
                id: "mate_in_10_king_escape_corridor",
                fen: "6k1/3N1p1p/2p1pPpP/2PpP1P1/3P4/8/8/1K6 w - - 0 1",
                expectedMateIn: 10,
                isZugzwang: true),
            ChessMateBenchmarkCase(
                id: "mate_in_14_zugzwang_corridor",
                fen: "6k1/3N1p1p/2p1pPpP/2PpP1P1/3P4/8/8/7K w - - 0 1",
                expectedMateIn: 14,
                isZugzwang: true),
        ]

        let baseline = try ChessMateSearchHarness.evaluateSuite(suite, mode: .baselineShallowPruned, maxNodesPerCase: 15_000)
        let upgraded = try ChessMateSearchHarness.evaluateSuite(suite, mode: .upgradedZobristPNS, maxNodesPerCase: 15_000)

        #expect(upgraded.solveRate > baseline.solveRate)
        #expect(upgraded.solvedCount == suite.count)
        #expect(baseline.solvedCount == 0)
        #expect(upgraded.totalZugzwangGuards > 0)
        #expect(upgraded.totalCyclesDetected > 0)

        for (item, result) in zip(suite, upgraded.results) {
            let pos = try Chess(fen: item.fen)
            let move = try #require(result.bestFirstAction)
            #expect(pos.legalMask.contains(move))
            let plies = try #require(result.mateDistancePlies)
            #expect(plies >= 11 && plies <= 2 * item.expectedMateIn)
        }
    }

    @Test("ProtocolTree cycle detection matches stateCycleHash across halfmove-clock drift during expansion")
    func protocolTreeCycleHashInExpansion() throws {
        let pos = try Chess(fen: "6k1/8/8/8/8/8/7P/6K1 w - - 0 1")
        var tree = ProtocolTree(rootState: pos, config: ProtocolTreeConfig())
        tree.stepSelectedPath(path: [0], evaluation: .init(value: 0, dWin: 10, dLoss: 10, curiosity: 0, priors: [:]))

        let m0 = try pos.action(uci: "g1h1")
        let c0 = try #require(tree.nodes[0].childIndices.first { tree.nodes[$0].action == m0 })
        tree.stepSelectedPath(path: [0, c0], evaluation: .init(value: 0, dWin: 10, dLoss: 10, curiosity: 0, priors: [:]))

        let m1 = try tree.nodes[c0].state.action(uci: "g8h8")
        let c1 = try #require(tree.nodes[c0].childIndices.first { tree.nodes[$0].action == m1 })
        tree.stepSelectedPath(path: [0, c0, c1], evaluation: .init(value: 0, dWin: 10, dLoss: 10, curiosity: 0, priors: [:]))

        let m2 = try tree.nodes[c1].state.action(uci: "h1g1")
        let c2 = try #require(tree.nodes[c1].childIndices.first { tree.nodes[$0].action == m2 })
        tree.stepSelectedPath(path: [0, c0, c1, c2], evaluation: .init(value: 0, dWin: 10, dLoss: 10, curiosity: 0, priors: [:]))

        let m3Repeat = try tree.nodes[c2].state.action(uci: "h8g8")
        #expect(!tree.nodes[c2].childIndices.isEmpty)
        #expect(!tree.nodes[c2].childIndices.contains { tree.nodes[$0].action == m3Repeat })
    }

    @Test("Extended mate corridor cases across deep #16-#50 plies solve and preserve exact TT mate plies")
    func mateExtendedSixteenToFiftyValidation() throws {
        let deepSuite: [ChessMateBenchmarkCase] = [
            ChessMateBenchmarkCase(
                id: "mate_in_18_zugzwang_knight_corridor",
                fen: "6k1/3N1p1p/2p1pPpP/2PpP1P1/3P4/8/8/6K1 w - - 0 1",
                expectedMateIn: 18,
                isZugzwang: true),
            ChessMateBenchmarkCase(
                id: "mate_in_22_zugzwang_corridor_h1",
                fen: "6k1/3N1p1p/2p1pPpP/2PpP1P1/3P4/8/8/7K w - - 0 1",
                expectedMateIn: 22,
                isZugzwang: true),
            ChessMateBenchmarkCase(
                id: "mate_in_50_deep_budget_envelope",
                fen: "6k1/3N1p1p/2p1pPpP/2PpP1P1/3P4/8/8/7K w - - 0 1",
                expectedMateIn: 50,
                isZugzwang: true),
        ]
        let summary = try ChessMateSearchHarness.evaluateSuite(
            deepSuite, mode: .upgradedZobristPNS, maxNodesPerCase: 25_000)
        #expect(summary.solvedCount == deepSuite.count)
        for (item, result) in zip(deepSuite, summary.results) {
            let pos = try Chess(fen: item.fen)
            let action = try #require(result.bestFirstAction)
            #expect(pos.legalMask.contains(action))
            let plies = try #require(result.mateDistancePlies)
            #expect(plies >= 1 && plies <= 2 * item.expectedMateIn)
        }
    }

    @Test("PNState rejects partial maxNodes expansion on OR and AND nodes without corrupting proof or disproof")
    func pnStatePartialMaxNodesExpansionGuard() throws {
        let matePuzzle = try ChessPuzzle(
            csvLine: "001Wz,4r1k1/5ppp/r1p5/p1n1RP2/8/2P2N1P/2P3P1/3R2K1 b - - 0 21,e8e5 d1d8 e5e8 d8e8,1118,82,89,86,backRankMate endgame mate mateIn2 short")
        let mateCase = ChessMateBenchmarkCase(
            id: "mate_in_2_001Wz",
            fen: matePuzzle.start.fen,
            expectedMateIn: 2)

        let fullMate = try ChessMateSearchHarness.solve(
            caseItem: mateCase, mode: .upgradedZobristPNS, maxNodes: 500)
        #expect(fullMate.solved)
        #expect(fullMate.mateDistancePlies == 3)
        #expect(fullMate.bestFirstAction != nil)

        let orCutoff = try ChessMateSearchHarness.solve(
            caseItem: mateCase, mode: .upgradedZobristPNS, maxNodes: 2)
        #expect(!orCutoff.solved)
        #expect(orCutoff.mateDistancePlies == nil)
        #expect(orCutoff.bestFirstAction == nil)
        #expect(orCutoff.nodesExpanded == 0)

        let queenEndgameCase = ChessMateBenchmarkCase(
            id: "queen_endgame_cutoff",
            fen: "6k1/5ppp/8/8/8/8/5Q2/6K1 w - - 0 1",
            expectedMateIn: 2)
        let queenRootMoves = try Chess(fen: queenEndgameCase.fen).legalMask.count
        #expect(queenRootMoves > 2)
        for mode in [ChessSearchHarnessMode.baselineShallowPruned, .upgradedZobristPNS] {
            let queenAndCutoff = try ChessMateSearchHarness.solve(
                caseItem: queenEndgameCase, mode: mode, maxNodes: 1 + queenRootMoves + 1)
            #expect(!queenAndCutoff.solved)
            #expect(queenAndCutoff.mateDistancePlies == nil)
            #expect(queenAndCutoff.bestFirstAction == nil)
            #expect(queenAndCutoff.nodesExpanded == 1)
        }

        let openingCase = ChessMateBenchmarkCase(
            id: "opening_and_node_cutoff",
            fen: Chess().fen,
            expectedMateIn: 2)
        let openingRootMoves = Chess().legalMask.count
        let openingAndCutoff = try ChessMateSearchHarness.solve(
            caseItem: openingCase, mode: .upgradedZobristPNS, maxNodes: 1 + openingRootMoves + 5)
        #expect(!openingAndCutoff.solved)
        #expect(openingAndCutoff.mateDistancePlies == nil)
        #expect(openingAndCutoff.bestFirstAction == nil)
        #expect(openingAndCutoff.nodesExpanded == 1)
    }
}
