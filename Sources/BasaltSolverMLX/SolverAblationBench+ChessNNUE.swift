import BasaltCore
import BasaltEnvs
import BasaltSolver
import Foundation
import MLX

public struct NNUECalibrationSample: Sendable {
    public let position: Chess
    public let record: ChessPositionRecord

    public init(position: Chess, record: ChessPositionRecord) {
        self.position = position
        self.record = record
    }

    public init(position: Chess, outcomeZ: Float, qSearchDepth: Int = 4, tags: ChessPositionTags = ChessPositionTags()) {
        self.position = position
        self.record = ChessPreSearch.makePositionRecord(
            position: position, outcomeZ: outcomeZ, qSearchDepth: qSearchDepth, tags: tags)
    }
}

public struct EncodedChessTrunkLatents: Sendable {
    public let count: Int
    public let latentDim: Int
    public let zTildeCondFlat: [Float]
    public let zTildeSubFlat: [Float]
    public let deltaFlat: [Float]
    public let values: [Float]
    public let buckets: [Int]
}

public struct NNUEPhaseBucketPrediction: Sendable, Equatable {
    public let scoreCp: Float
    public let wdlProbs: [Float]
    public let mlh: Float
    public let value: Float
    public let bucket: Int

    public init(scoreCp: Float, wdlProbs: [Float], mlh: Float, value: Float, bucket: Int) {
        self.scoreCp = scoreCp
        self.wdlProbs = wdlProbs
        self.mlh = mlh
        self.value = value
        self.bucket = bucket
    }
}

public struct ChessNNUECalibrationReport: Sendable, Equatable {
    public let environment: String
    public let sampleCount: Int
    public let quietSampleCount: Int
    public let midgameSampleCount: Int
    public let wdlBrierScore: Double
    public let expectedCalibrationError: Double
    public let quietStabilityMAE: Double
    public let midgameMaterialCorrelation: Double
    public let scoreMeanAbsoluteErrorCp: Double
    public let preSearchAgreementRate: Double
    public let smoothedElo: Double
}

extension SolverLatentActor {
    public func encodePhaseBucketTrunks(
        positions: [Chess],
        motivation: MotivationOutput = MotivationOutput.neutral
    ) throws -> EncodedChessTrunkLatents {
        guard !positions.isEmpty else {
            return EncodedChessTrunkLatents(
                count: 0, latentDim: 0, zTildeCondFlat: [], zTildeSubFlat: [],
                deltaFlat: [], values: [], buckets: [])
        }
        if globalGoalRaw == nil || subgoalVector == nil {
            resetGoal(goalTokens: Chess().goalTokens(solverToMove: true))
        }
        guard let model, let bankS, let bankO, let globalRaw = globalGoalRaw, let zSub = subgoalVector else {
            throw SolverDecodeError.emptyLegalMask
        }
        let b = positions.count
        let obsLen = Chess.spec.observationLength
        let obsArr = MLXArray(positions.flatMap { $0.observation.map(Int32.init) }).reshaped(b, obsLen)
        let zRoot = stopGradient(model.phase1.emaCondEncoder(obsArr))
        let d = zRoot.dim(-1)
        let zSubB = MLX.broadcast(zSub.reshaped(1, d), to: [b, d])
        let zGoalB = MLX.broadcast(globalRaw.reshaped(1, d), to: [b, d])
        let mot = MLXArray([motivation.focus, motivation.curiosity, motivation.shift]).reshaped(1, 3)
        let motB = MLX.broadcast(mot, to: [b, 3])
        let sysOut = model.forwardStep(
            input: SystemTwoInput(zCond: zRoot, zSub: zSubB, z0Goal: zGoalB, motivation: motB),
            bankS: bankS, bankO: bankO, subgoalActive: false)
        eval(sysOut.zTildeCond, sysOut.zTildeSub, sysOut.delta, sysOut.value)
        return EncodedChessTrunkLatents(
            count: b,
            latentDim: d,
            zTildeCondFlat: sysOut.zTildeCond.asArray(Float.self),
            zTildeSubFlat: sysOut.zTildeSub.asArray(Float.self),
            deltaFlat: sysOut.delta.asArray(Float.self),
            values: sysOut.value.asArray(Float.self),
            buckets: positions.map(\.phaseBucket))
    }
}

extension SolverAblationRunner {
    public static func evaluateChessNNUECalibration(
        actor: SolverLatentActor,
        auxiliaryHeads: SolverAuxiliaryHeads,
        samples: [NNUECalibrationSample],
        quietThresholdCp: Float = 65.0
    ) async throws -> ChessNNUECalibrationReport {
        try await evaluateNNUECalibrationSuite(
            environment: "chess",
            actor: actor,
            auxiliaryHeads: auxiliaryHeads,
            samples: samples,
            quietThresholdCp: quietThresholdCp)
    }

    public static func defaultChess960CalibrationSamples(
        scharnaglIndices: [Int] = [0, 284, 518, 959]
    ) throws -> [NNUECalibrationSample] {
        var out: [NNUECalibrationSample] = []
        for idx in scharnaglIndices {
            let start = try Chess(fischerRandomIndex: idx)
            out.append(NNUECalibrationSample(position: start, outcomeZ: 0.5))
            var firstMove: Int?
            start.legalMask.forEach { if firstMove == nil { firstMove = $0 } }
            if let firstMove {
                var child = start
                if (try? child.step(firstMove)) != nil {
                    out.append(NNUECalibrationSample(position: child, outcomeZ: 0.5))
                }
            }
        }
        return out
    }

    static func evaluateNNUECalibrationSuite(
        environment: String,
        actor: SolverLatentActor,
        auxiliaryHeads: SolverAuxiliaryHeads,
        samples: [NNUECalibrationSample],
        quietThresholdCp: Float
    ) async throws -> ChessNNUECalibrationReport {
        guard !samples.isEmpty else {
            return ChessNNUECalibrationReport(
                environment: environment, sampleCount: 0, quietSampleCount: 0, midgameSampleCount: 0,
                wdlBrierScore: 0, expectedCalibrationError: 0, quietStabilityMAE: 0,
                midgameMaterialCorrelation: 0, scoreMeanAbsoluteErrorCp: 0,
                preSearchAgreementRate: 0, smoothedElo: 0)
        }
        let encoded = try await actor.encodePhaseBucketTrunks(positions: samples.map(\.position))
        let preds = predictPhaseBuckets(encoded: encoded, auxiliaryHeads: auxiliaryHeads)
        return ChessNNUECalibrationReport.aggregate(
            environment: environment, samples: samples, preds: preds, quietThresholdCp: quietThresholdCp)
    }

    private static func predictPhaseBuckets(
        encoded: EncodedChessTrunkLatents,
        auxiliaryHeads: SolverAuxiliaryHeads
    ) -> [NNUEPhaseBucketPrediction] {
        let b = encoded.count
        let d = encoded.latentDim
        let zc = MLXArray(encoded.zTildeCondFlat).reshaped(b, d)
        let zs = MLXArray(encoded.zTildeSubFlat).reshaped(b, d)
        let delta = MLXArray(encoded.deltaFlat).reshaped(b, d)
        let bucketArr = MLXArray(encoded.buckets.map(Int32.init))
        let phaseOut = auxiliaryHeads.forwardPhaseBucketed(
            zTildeCond: zc, zTildeSub: zs, delta: delta, bucketIndices: bucketArr)
        let wdlProbs = softmax(phaseOut.wdlLogits, axis: -1)
        eval(phaseOut.scoreCp, wdlProbs, phaseOut.mlh)
        let scoreArr = phaseOut.scoreCp.asArray(Float.self)
        let wdlArr = wdlProbs.asArray(Float.self)
        let mlhArr = phaseOut.mlh.asArray(Float.self)
        return (0 ..< b).map { i in
            let base = i * 3
            return NNUEPhaseBucketPrediction(
                scoreCp: scoreArr[i],
                wdlProbs: [wdlArr[base], wdlArr[base + 1], wdlArr[base + 2]],
                mlh: mlhArr[i],
                value: encoded.values[i],
                bucket: encoded.buckets[i])
        }
    }
}

extension ChessNNUECalibrationReport {
    static func aggregate(
        environment: String,
        samples: [NNUECalibrationSample],
        preds: [NNUEPhaseBucketPrediction],
        quietThresholdCp: Float
    ) -> ChessNNUECalibrationReport {
        var telemetry = DecisionCalibrationTelemetry()
        var brierSum = 0.0
        var scoreAbsErrSum = 0.0
        var quietErrSum = 0.0
        var quietCount = 0
        var preSearchAgree = 0
        var wins = 0.0
        var draws = 0.0
        var midPreds: [Double] = []
        var midMats: [Double] = []

        for (sample, pred) in zip(samples, preds) {
            let rec = sample.record
            let (brier, expected) = sampleBrierAndExpected(pred: pred, record: rec)
            brierSum += brier
            let conf = expected >= 0.5 ? expected : (1.0 - expected)
            telemetry.record(confidence: conf, agreed: (expected >= 0.5) == (rec.outcomeZ >= 0.5))
            scoreAbsErrSum += abs(Double(pred.scoreCp - rec.evalCentipawns))
            if rec.absEvalQSearchDiff <= quietThresholdCp {
                quietErrSum += abs(Double(pred.scoreCp - rec.qSearchCentipawns))
                quietCount += 1
            }
            if (pred.scoreCp >= 0) == (rec.qSearchCentipawns >= 0) { preSearchAgree += 1 }
            let expErr = abs(expected - Double(rec.outcomeZ))
            if expErr < 0.25 { wins += 1 } else if expErr < 0.5 { draws += 1 }
            let bucket = sample.position.phaseBucket
            if bucket >= 2 && bucket <= 6 {
                midPreds.append(Double(pred.scoreCp))
                midMats.append(Double(sample.position.materialCentipawns))
            }
        }
        let n = Double(samples.count)
        return ChessNNUECalibrationReport(
            environment: environment, sampleCount: samples.count,
            quietSampleCount: quietCount, midgameSampleCount: midPreds.count,
            wdlBrierScore: brierSum / n,
            expectedCalibrationError: telemetry.expectedCalibrationError,
            quietStabilityMAE: quietCount > 0 ? quietErrSum / Double(quietCount) : 0.0,
            midgameMaterialCorrelation: pearsonCorrelation(midPreds, midMats),
            scoreMeanAbsoluteErrorCp: scoreAbsErrSum / n,
            preSearchAgreementRate: Double(preSearchAgree) / n,
            smoothedElo: PairedTestStatistics.smoothedEloDelta(wins: wins, draws: draws, totalGames: n))
    }

    private static func sampleBrierAndExpected(
        pred: NNUEPhaseBucketPrediction,
        record: ChessPositionRecord
    ) -> (brier: Double, expectedScore: Double) {
        let targetWDL = NNUELossMath.interpolatedWDLTarget(
            teacherEvalCp: record.evalCentipawns, outcomeZ: record.outcomeZ, config: NNUELossConfig())
        let pW = Double(pred.wdlProbs[0])
        let pD = Double(pred.wdlProbs[1])
        let pL = Double(pred.wdlProbs[2])
        let brier = ((pW - Double(targetWDL.win)) * (pW - Double(targetWDL.win))
            + (pD - Double(targetWDL.draw)) * (pD - Double(targetWDL.draw))
            + (pL - Double(targetWDL.loss)) * (pL - Double(targetWDL.loss))) / 3.0
        return (brier, pW + 0.5 * pD)
    }

    private static func pearsonCorrelation(_ xs: [Double], _ ys: [Double]) -> Double {
        guard xs.count >= 2, xs.count == ys.count else { return 0 }
        let n = Double(xs.count)
        let mx = xs.reduce(0, +) / n
        let my = ys.reduce(0, +) / n
        var num = 0.0
        var vx = 0.0
        var vy = 0.0
        for (x, y) in zip(xs, ys) {
            let dx = x - mx
            let dy = y - my
            num += dx * dy
            vx += dx * dx
            vy += dy * dy
        }
        let denom = sqrt(vx * vy)
        return denom > 1e-12 ? num / denom : 0.0
    }
}
