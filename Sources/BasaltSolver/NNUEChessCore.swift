import BasaltEnvs
import Foundation

public enum PhaseBucket {
    public static let count = 8

    public static func index(pieceCount: Int) -> Int {
        max(0, min(count - 1, (max(1, pieceCount) - 1) / 4))
    }

    public static func index(fromChessBoard board: some Collection<UInt8>) -> Int {
        var pieces = 0
        for token in board.prefix(64) where token != 0 { pieces += 1 }
        return index(pieceCount: pieces)
    }

    public static func index(fromChessObservation observation: ArraySlice<UInt8>) -> Int {
        if observation.count >= 160, observation.first == UnifiedSolverToken.envChess {
            var pieces = 0
            for token in observation.dropFirst(2).prefix(64) where token > 75 { pieces += 1 }
            return index(pieceCount: pieces)
        }
        return index(fromChessBoard: observation)
    }
}

public enum ChessTrainingSupervisionRole: String, Sendable, Codable, Equatable {
    case valueAndWDL
    case movesLeftHead
    case tacticalPolicyValue

    public var isTactical: Bool {
        self == .tacticalPolicyValue
    }
}

public typealias ChessTrainingSampleRole = ChessTrainingSupervisionRole

public struct ChessPositionTags: Sendable, Codable, Equatable {
    public var isComposedMateStudy: Bool
    public var naturalEndgameDistance: Int?

    public init(isComposedMateStudy: Bool = false, naturalEndgameDistance: Int? = nil) {
        self.isComposedMateStudy = isComposedMateStudy
        self.naturalEndgameDistance = naturalEndgameDistance
    }
}

public struct ChessPositionRecord: Sendable, Codable, Equatable {
    public let fen: String
    public let evalCentipawns: Float
    public let qSearchCentipawns: Float
    public let outcomeZ: Float
    public let pieceCount: Int
    public let tags: ChessPositionTags

    public var isComposedMateStudy: Bool { tags.isComposedMateStudy }
    public var naturalEndgameDistance: Int? { tags.naturalEndgameDistance }
    public var absEvalQSearchDiff: Float { abs(evalCentipawns - qSearchCentipawns) }
    public var phaseBucket: Int { PhaseBucket.index(pieceCount: pieceCount) }

    public init(
        fen: String,
        evalCentipawns: Float,
        qSearchCentipawns: Float,
        outcomeZ: Float,
        pieceCount: Int,
        tags: ChessPositionTags = ChessPositionTags()
    ) {
        self.fen = fen
        self.evalCentipawns = evalCentipawns
        self.qSearchCentipawns = qSearchCentipawns
        self.outcomeZ = outcomeZ.isFinite ? min(1.0, max(0.0, outcomeZ)) : outcomeZ
        self.pieceCount = pieceCount
        self.tags = tags
    }

    public init(
        position: Chess,
        evalCentipawns: Float,
        qSearchCentipawns: Float,
        outcomeZ: Float,
        tags: ChessPositionTags = ChessPositionTags()
    ) {
        self.init(
            fen: position.fen,
            evalCentipawns: evalCentipawns,
            qSearchCentipawns: qSearchCentipawns,
            outcomeZ: outcomeZ,
            pieceCount: position.pieceCount,
            tags: tags
        )
    }
}

public struct QuietFilterConfig: Sendable, Codable, Equatable {
    public var maxEvalQSearchDiffCp: Float
    public var endgameDistanceRange: ClosedRange<Int>
    public var maxEndgameMLHFraction: Double
    public var requireQuietForEndgame: Bool
    public var excludeComposedMateStudies: Bool
    public var tacticalQuotaFraction: Float
    public var maxQuietAbsEvalCp: Float

    public init(
        maxEvalQSearchDiffCp: Float = 65.0,
        endgameDistanceRange: ClosedRange<Int> = 6 ... 50,
        maxEndgameMLHFraction: Double = 0.15,
        requireQuietForEndgame: Bool = false,
        excludeComposedMateStudies: Bool = true
    ) {
        self.maxEvalQSearchDiffCp = max(0, maxEvalQSearchDiffCp)
        self.endgameDistanceRange = endgameDistanceRange
        self.maxEndgameMLHFraction = min(1.0, max(0.0, maxEndgameMLHFraction))
        self.requireQuietForEndgame = requireQuietForEndgame
        self.excludeComposedMateStudies = excludeComposedMateStudies
        self.tacticalQuotaFraction = 0.20
        self.maxQuietAbsEvalCp = 5000.0
    }

    public init(
        tacticalQuotaFraction: Float,
        maxQuietAbsEvalCp: Float = 5000.0,
        maxEvalQSearchDiffCp: Float = 65.0,
        maxEndgameMLHFraction: Double = 0.15,
        excludeComposedMateStudies: Bool = true
    ) {
        self.init(
            maxEvalQSearchDiffCp: maxEvalQSearchDiffCp,
            maxEndgameMLHFraction: maxEndgameMLHFraction,
            excludeComposedMateStudies: excludeComposedMateStudies
        )
        self.tacticalQuotaFraction = min(1.0, max(0.0, tacticalQuotaFraction))
        self.maxQuietAbsEvalCp = max(0, maxQuietAbsEvalCp)
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.maxEvalQSearchDiffCp = max(0, try c.decodeIfPresent(Float.self, forKey: .maxEvalQSearchDiffCp) ?? 65.0)
        self.endgameDistanceRange = try c.decodeIfPresent(ClosedRange<Int>.self, forKey: .endgameDistanceRange) ?? (6 ... 50)
        self.maxEndgameMLHFraction = min(1.0, max(0.0, try c.decodeIfPresent(Double.self, forKey: .maxEndgameMLHFraction) ?? 0.15))
        self.requireQuietForEndgame = try c.decodeIfPresent(Bool.self, forKey: .requireQuietForEndgame) ?? false
        self.excludeComposedMateStudies = try c.decodeIfPresent(Bool.self, forKey: .excludeComposedMateStudies) ?? true
        self.tacticalQuotaFraction = min(1.0, max(0.0, try c.decodeIfPresent(Float.self, forKey: .tacticalQuotaFraction) ?? 0.20))
        self.maxQuietAbsEvalCp = max(0, try c.decodeIfPresent(Float.self, forKey: .maxQuietAbsEvalCp) ?? 5000.0)
    }
}

public struct TaggedChessTrainingSample: Sendable, Equatable {
    public let record: ChessPositionRecord
    public let role: ChessTrainingSupervisionRole
    public let phaseBucket: Int
    public let valueWeight: Float
    public let mlhWeight: Float
    public let mlhTarget: Float

    public var isTactical: Bool { role.isTactical }

    public init(
        record: ChessPositionRecord,
        role: ChessTrainingSupervisionRole,
        phaseBucket: Int,
        valueWeight: Float,
        mlhWeight: Float,
        mlhTarget: Float
    ) {
        self.record = record
        self.role = role
        self.phaseBucket = phaseBucket
        self.valueWeight = valueWeight
        self.mlhWeight = mlhWeight
        self.mlhTarget = mlhTarget
    }
}

public struct QuietDatasetFilterResult: Sendable, Equatable {
    public let samples: [TaggedChessTrainingSample]
    public let valueWDLCount: Int
    public let retainedTactical: Int
    public let mlhEndgameCount: Int
    public let rejectedNoisyCount: Int
    public let rejectedKnownWin: Int
    public let rejectedComposedMateCount: Int
    public let rejectedExcessEndgameCount: Int

    public var endgameFraction: Double {
        samples.isEmpty ? 0.0 : Double(mlhEndgameCount) / Double(samples.count)
    }
}

public enum NNUEChessDatasetFilter {
    private enum RoutedRecord {
        case rejectedComposed
        case rejectedNoisy
        case rejectedKnownWin
        case quiet(TaggedChessTrainingSample)
        case tactical(TaggedChessTrainingSample)
        case endgame(TaggedChessTrainingSample)
    }

    private static func route(
        _ record: ChessPositionRecord,
        config: QuietFilterConfig,
        maxAbsCp: Float
    ) -> RoutedRecord {
        if config.excludeComposedMateStudies && record.isComposedMateStudy {
            return .rejectedComposed
        }
        guard record.evalCentipawns.isFinite,
              record.qSearchCentipawns.isFinite,
              record.outcomeZ.isFinite else {
            return .rejectedNoisy
        }
        let isQuiet = record.absEvalQSearchDiff <= config.maxEvalQSearchDiffCp
        if let dtz = record.naturalEndgameDistance, config.endgameDistanceRange.contains(dtz) {
            if config.requireQuietForEndgame && !isQuiet {
                return .rejectedNoisy
            }
            return .endgame(TaggedChessTrainingSample(
                record: record, role: .movesLeftHead, phaseBucket: record.phaseBucket,
                valueWeight: 0.0, mlhWeight: 1.0, mlhTarget: Float(dtz)))
        }
        if abs(record.evalCentipawns) >= maxAbsCp {
            return .rejectedKnownWin
        }
        let role: ChessTrainingSupervisionRole = isQuiet ? .valueAndWDL : .tacticalPolicyValue
        let sample = TaggedChessTrainingSample(
            record: record, role: role, phaseBucket: record.phaseBucket,
            valueWeight: 1.0, mlhWeight: 0.0, mlhTarget: 0.0)
        return isQuiet ? .quiet(sample) : .tactical(sample)
    }

    private static func cappedCount(
        poolCount: Int,
        baseCount: Int,
        fraction: Double,
        allowEmptyBase: Bool
    ) -> Int {
        let clamped = min(1.0, max(0.0, fraction))
        guard clamped > 0 else { return 0 }
        if baseCount == 0 {
            return allowEmptyBase ? poolCount : 0
        }
        if clamped >= 1.0 {
            return poolCount
        }
        let ratio = clamped / max(1e-9, 1.0 - clamped)
        return min(poolCount, Int(floor(Double(baseCount) * ratio)))
    }

    public static func filter(
        _ records: [ChessPositionRecord],
        config: QuietFilterConfig = QuietFilterConfig()
    ) -> QuietDatasetFilterResult {
        var quietSamples: [TaggedChessTrainingSample] = []
        var tacticalPool: [TaggedChessTrainingSample] = []
        var endgamePool: [TaggedChessTrainingSample] = []
        var rejectedNoisy = 0
        var rejectedKnownWin = 0
        var rejectedComposed = 0
        let maxAbsCp = max(0, config.maxQuietAbsEvalCp)

        for record in records {
            switch route(record, config: config, maxAbsCp: maxAbsCp) {
            case .rejectedComposed: rejectedComposed += 1
            case .rejectedNoisy: rejectedNoisy += 1
            case .rejectedKnownWin: rejectedKnownWin += 1
            case .quiet(let sample): quietSamples.append(sample)
            case .tactical(let sample): tacticalPool.append(sample)
            case .endgame(let sample): endgamePool.append(sample)
            }
        }

        let keptTactical = Array(tacticalPool.prefix(cappedCount(
            poolCount: tacticalPool.count, baseCount: quietSamples.count,
            fraction: Double(config.tacticalQuotaFraction), allowEmptyBase: false)))
        rejectedNoisy += tacticalPool.count - keptTactical.count
        let keptEndgame = Array(endgamePool.prefix(cappedCount(
            poolCount: endgamePool.count, baseCount: quietSamples.count + keptTactical.count,
            fraction: config.maxEndgameMLHFraction, allowEmptyBase: true)))
        return QuietDatasetFilterResult(
            samples: quietSamples + keptTactical + keptEndgame,
            valueWDLCount: quietSamples.count,
            retainedTactical: keptTactical.count,
            mlhEndgameCount: keptEndgame.count,
            rejectedNoisyCount: rejectedNoisy,
            rejectedKnownWin: rejectedKnownWin,
            rejectedComposedMateCount: rejectedComposed,
            rejectedExcessEndgameCount: endgamePool.count - keptEndgame.count
        )
    }
}

public struct NNUELossConfig: Sendable, Codable, Equatable {
    public var lambda: Float
    public var gamma: Float
    public var cpScale: Float
    public var wdlWeight: Float
    public var mlhWeight: Float
    public var quantWeightLimit: Float?

    public init(
        lambda: Float = 0.8,
        gamma: Float = 2.6,
        cpScale: Float = 410.0,
        wdlWeight: Float = 0.25,
        mlhWeight: Float = 0.2,
        quantWeightLimit: Float? = 1.98
    ) {
        self.lambda = min(0.9, max(0.7, lambda))
        self.gamma = max(0.5, gamma)
        self.cpScale = max(1.0, cpScale)
        self.wdlWeight = max(0.0, wdlWeight)
        self.mlhWeight = max(0.0, mlhWeight)
        self.quantWeightLimit = quantWeightLimit
    }
}

public enum NNUELossMath {
    public static func sigmoid(_ x: Float) -> Float {
        let clamped = max(-30.0, min(30.0, x))
        return 1.0 / (1.0 + exp(-clamped))
    }

    public static func crelu(_ x: Float, maxValue: Float = 1.0) -> Float {
        min(maxValue, max(0.0, x))
    }

    public static func screlu(_ x: Float, maxValue: Float = 1.0) -> Float {
        let c = crelu(x, maxValue: maxValue)
        return c * c
    }

    public static func wdlFromExpectedScore(_ p: Float) -> (win: Float, draw: Float, loss: Float) {
        let clamped = min(1.0, max(0.0, p))
        let oneMinus = 1.0 - clamped
        return (clamped * clamped, 2.0 * clamped * oneMinus, oneMinus * oneMinus)
    }

    public static func wdlFromOutcome(_ z: Float) -> (win: Float, draw: Float, loss: Float) {
        let clamped = min(1.0, max(0.0, z))
        let win = max(0.0, 2.0 * clamped - 1.0)
        let loss = max(0.0, 1.0 - 2.0 * clamped)
        let draw = max(0.0, 1.0 - abs(2.0 * clamped - 1.0))
        return (win, draw, loss)
    }

    public static func interpolatedExpectedScore(
        teacherEvalCp: Float,
        outcomeZ: Float,
        config: NNUELossConfig
    ) -> Float {
        let pTeacher = sigmoid(teacherEvalCp / config.cpScale)
        let z = min(1.0, max(0.0, outcomeZ))
        return config.lambda * pTeacher + (1.0 - config.lambda) * z
    }

    public static func interpolatedWDLTarget(
        teacherEvalCp: Float,
        outcomeZ: Float,
        config: NNUELossConfig
    ) -> (win: Float, draw: Float, loss: Float) {
        let pTeacher = sigmoid(teacherEvalCp / config.cpScale)
        let wt = wdlFromExpectedScore(pTeacher)
        let wz = wdlFromOutcome(outcomeZ)
        let lam = config.lambda
        let oneMinus = 1.0 - lam
        return (
            lam * wt.win + oneMinus * wz.win,
            lam * wt.draw + oneMinus * wz.draw,
            lam * wt.loss + oneMinus * wz.loss
        )
    }

    public static func scoreLoss(
        predScoreCp: Float,
        teacherEvalCp: Float,
        outcomeZ: Float,
        config: NNUELossConfig
    ) -> Float {
        let pPred = sigmoid(predScoreCp / config.cpScale)
        let pTarget = interpolatedExpectedScore(teacherEvalCp: teacherEvalCp, outcomeZ: outcomeZ, config: config)
        let diff = pPred - pTarget
        return pow(diff * diff + 1e-12, 0.5 * config.gamma)
    }

    public static func wdlCrossEntropy(
        logits: (Float, Float, Float),
        target: (win: Float, draw: Float, loss: Float)
    ) -> Float {
        let m = max(logits.0, max(logits.1, logits.2))
        let e0 = exp(logits.0 - m)
        let e1 = exp(logits.1 - m)
        let e2 = exp(logits.2 - m)
        let logZ = m + log(max(1e-12, e0 + e1 + e2))
        let lp0 = logits.0 - logZ
        let lp1 = logits.1 - logZ
        let lp2 = logits.2 - logZ
        return -(target.win * lp0 + target.draw * lp1 + target.loss * lp2)
    }
}
