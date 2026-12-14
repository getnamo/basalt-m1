import BasaltEnvs
import Foundation

public enum NNUEActivationMode: String, Sendable, Codable, Equatable, CaseIterable {
    case crelu
    case screlu

    public func activateInt32(_ raw: Int32) -> Int32 {
        let clamped = max(Int32(0), min(Int32(127), raw))
        switch self {
        case .crelu: return clamped
        case .screlu: return (clamped * clamped) / 127
        }
    }

    public func activateInt16(_ raw: Int16) -> Int32 {
        activateInt32(Int32(raw))
    }

    public func activateFloat(_ x: Float, maxValue: Float = 1.0) -> Float {
        let clamped = min(maxValue, max(0.0, x))
        switch self {
        case .crelu: return clamped
        case .screlu: return (clamped * clamped) / max(Float(1e-6), maxValue)
        }
    }
}

public struct NNUEQuantizationBounds: Sendable, Codable, Equatable {
    public static let `default` = NNUEQuantizationBounds(
        maxAbsFeatureWeight: 64, maxAbsOutputWeight: 64, maxAbsWeight: 1.98)
    public static let stockfishInt16 = NNUEQuantizationBounds(
        maxAbsFeatureWeight: 127, maxAbsOutputWeight: 126, maxAbsWeight: 1.98)

    public var maxAbsFeatureWeight: Int16
    public var maxAbsOutputWeight: Int8
    public var maxAbsWeight: Float

    public init(maxAbsFeatureWeight: Int16 = 64, maxAbsOutputWeight: Int8 = 64, maxAbsWeight: Float = 1.98) {
        self.maxAbsFeatureWeight = max(1, maxAbsFeatureWeight)
        self.maxAbsOutputWeight = max(1, maxAbsOutputWeight)
        self.maxAbsWeight = max(0.01, maxAbsWeight)
    }

    public func clampFeatureWeight(_ value: Int32) -> Int16 {
        let bound = Int32(maxAbsFeatureWeight)
        return Int16(max(-bound, min(bound, value)))
    }

    public func clampOutputWeight(_ value: Int32) -> Int8 {
        let bound = Int32(maxAbsOutputWeight)
        return Int8(max(-bound, min(bound, value)))
    }

    public func clampFloatWeight(_ value: Float) -> Float {
        max(-maxAbsWeight, min(maxAbsWeight, value))
    }

    public func maxAccumulatorMagnitude(maxActiveFeatures: Int) -> Int32 {
        Int32(max(0, maxActiveFeatures)) * Int32(maxAbsFeatureWeight)
    }

    public func isAccumulatorSafe(maxActiveFeatures: Int) -> Bool {
        maxAccumulatorMagnitude(maxActiveFeatures: maxActiveFeatures) <= Int32(Int16.max)
    }

    public func isWithinBounds(featureWeights: [Int16], outputWeights: [Int8]) -> Bool {
        let fBound = maxAbsFeatureWeight
        let oBound = maxAbsOutputWeight
        return featureWeights.allSatisfy { $0 >= -fBound && $0 <= fBound }
            && outputWeights.allSatisfy { $0 >= -oBound && $0 <= oBound }
    }
}

public struct ChessFullThreatsAccumulator: Sendable, Equatable {
    public static let threatDimensions = 32
    public static let geometryBuckets = 4
    public static let featureCount = 12 * 12 * geometryBuckets
    public static let maxTheoreticalThreatPairs = 256

    fileprivate static let featureWeights: [Int16] = {
        var table = [Int16](repeating: 0, count: featureCount * threatDimensions)
        var rng = EnvRNG(seed: 0xD1B5_4A32_D192_ED03)
        for idx in table.indices { table[idx] = Int16(Int(rng.next() % 33) - 16) }
        return table
    }()

    fileprivate static let bucketOutputWeights: [Int8] = {
        var table = [Int8](repeating: 0, count: PhaseBucket.count * threatDimensions)
        var rng = EnvRNG(seed: 0x94D0_49BB_1331_11EB)
        for idx in table.indices { table[idx] = Int8(Int(rng.next() % 17) - 8) }
        return table
    }()

    public private(set) var whiteAccum = InlineArray<32, Int16>(repeating: 0)
    public private(set) var blackAccum = InlineArray<32, Int16>(repeating: 0)
    private var board = InlineArray<64, UInt8>(repeating: 0)
    private var whiteAttackCounts = InlineArray<64, UInt8>(repeating: 0)
    private var blackAttackCounts = InlineArray<64, UInt8>(repeating: 0)
    public private(set) var whiteThreatCount = 0
    public private(set) var blackThreatCount = 0
    public private(set) var totalThreatPairs = 0
    public private(set) var whiteDirectThreatCp: Int32 = 0
    public private(set) var lastUpdateChangedThreats = 0

    public init(position: Chess) {
        for absSq in 0 ..< 64 {
            guard let info = position.boardPiece(atAbsoluteSquare: absSq) else { continue }
            board[absSq] = info.isWhite ? info.kind : info.kind + ChessPiece.opponent
        }
        for absSq in 0 ..< 64 where board[absSq] != 0 {
            updateOutgoingAttacks(from: absSq, piece: board[absSq], add: true)
        }
        lastUpdateChangedThreats = totalThreatPairs
    }

    public static func featureIndex(
        attackerPiece: UInt8,
        victimPiece: UInt8,
        attackerSquare: Int,
        victimSquare: Int,
        whitePerspective: Bool
    ) -> Int? {
        guard attackerPiece >= 1, attackerPiece <= 12,
              victimPiece >= 1, victimPiece <= 12,
              (0 ..< 64).contains(attackerSquare),
              (0 ..< 64).contains(victimSquare) else { return nil }
        let attViewPiece = whitePerspective ? attackerPiece : flipPieceColor(attackerPiece)
        let vicViewPiece = whitePerspective ? victimPiece : flipPieceColor(victimPiece)
        let attViewSq = whitePerspective ? attackerSquare : (attackerSquare ^ 56)
        let vicViewSq = whitePerspective ? victimSquare : (victimSquare ^ 56)
        let dr = (vicViewSq / 8) - (attViewSq / 8)
        let df = abs((vicViewSq % 8) - (attViewSq % 8))
        let geo = (dr > 0 ? 2 : 0) + (max(abs(dr), df) > 2 ? 1 : 0)
        return ((Int(attViewPiece - 1) * 12 + Int(vicViewPiece - 1)) * geometryBuckets) + geo
    }

    public static func verifyStaticWeights(within bounds: NNUEQuantizationBounds) -> Bool {
        bounds.isWithinBounds(featureWeights: featureWeights, outputWeights: bucketOutputWeights)
    }

    public func activeThreatCount(whiteToMove: Bool) -> Int {
        whiteToMove ? whiteThreatCount : blackThreatCount
    }

    public mutating func applyDelta(_ delta: ChessBoardDelta) {
        lastUpdateChangedThreats = 0
        for item in Self.coalesceTransitions(delta: delta) {
            let oldPiece = board[item.square]
            if oldPiece != item.piece {
                applySquareTransition(square: item.square, oldPiece: oldPiece, newPiece: item.piece)
            }
        }
    }

    public mutating func applyAction(_ action: Int, on beforePosition: Chess) -> Bool {
        guard let delta = beforePosition.boardDelta(forAction: action) else { return false }
        applyDelta(delta)
        return true
    }

    public func evaluateCentipawns(
        whiteToMove: Bool,
        phaseBucket: Int,
        activation: NNUEActivationMode = .screlu,
        bounds: NNUEQuantizationBounds = .default
    ) -> Int32 {
        let bucket = min(PhaseBucket.count - 1, max(0, phaseBucket))
        let base = bucket * Self.threatDimensions
        var sum: Int32 = 0
        for dim in 0 ..< Self.threatDimensions {
            let act = activation.activateInt16(whiteToMove ? whiteAccum[dim] : blackAccum[dim])
            sum += act * Int32(bounds.clampOutputWeight(Int32(Self.bucketOutputWeights[base + dim])))
        }
        return (whiteToMove ? whiteDirectThreatCp : -whiteDirectThreatCp) + (sum >> 4)
    }

    public static func == (lhs: ChessFullThreatsAccumulator, rhs: ChessFullThreatsAccumulator) -> Bool {
        guard lhs.whiteThreatCount == rhs.whiteThreatCount,
              lhs.blackThreatCount == rhs.blackThreatCount,
              lhs.totalThreatPairs == rhs.totalThreatPairs,
              lhs.whiteDirectThreatCp == rhs.whiteDirectThreatCp else { return false }
        for dim in 0 ..< Self.threatDimensions {
            if lhs.whiteAccum[dim] != rhs.whiteAccum[dim] || lhs.blackAccum[dim] != rhs.blackAccum[dim] { return false }
        }
        for sq in 0 ..< 64 {
            if lhs.board[sq] != rhs.board[sq] || lhs.whiteAttackCounts[sq] != rhs.whiteAttackCounts[sq]
                || lhs.blackAttackCounts[sq] != rhs.blackAttackCounts[sq] { return false }
        }
        return true
    }
}

private struct SquareTargetState {
    let square: Int
    var piece: UInt8
}

private struct SquareStep {
    let df: Int
    let dr: Int
}

private enum ThreatStepTables {
    static let knightSteps = [
        SquareStep(df: -2, dr: -1), SquareStep(df: -2, dr: 1), SquareStep(df: -1, dr: -2), SquareStep(df: -1, dr: 2),
        SquareStep(df: 1, dr: -2), SquareStep(df: 1, dr: 2), SquareStep(df: 2, dr: -1), SquareStep(df: 2, dr: 1),
    ]
    static let diagSteps = [
        SquareStep(df: -1, dr: -1), SquareStep(df: -1, dr: 1), SquareStep(df: 1, dr: -1), SquareStep(df: 1, dr: 1),
    ]
    static let orthoSteps = [
        SquareStep(df: -1, dr: 0), SquareStep(df: 1, dr: 0), SquareStep(df: 0, dr: -1), SquareStep(df: 0, dr: 1),
    ]
    static let allSteps = diagSteps + orthoSteps
    static let rayAxes = [
        SquareStep(df: 0, dr: 1), SquareStep(df: 1, dr: 0), SquareStep(df: 1, dr: 1), SquareStep(df: 1, dr: -1),
    ]
}

extension ChessFullThreatsAccumulator {
    fileprivate static func coalesceTransitions(delta: ChessBoardDelta) -> [SquareTargetState] {
        var result: [SquareTargetState] = []
        result.reserveCapacity(4)
        for rem in delta.removals where !result.contains(where: { $0.square == rem.square }) {
            result.append(SquareTargetState(square: rem.square, piece: 0))
        }
        for add in delta.additions {
            if let idx = result.firstIndex(where: { $0.square == add.square }) {
                result[idx].piece = add.piece
            } else {
                result.append(SquareTargetState(square: add.square, piece: add.piece))
            }
        }
        return result
    }

    fileprivate mutating func applySquareTransition(square: Int, oldPiece: UInt8, newPiece: UInt8) {
        if oldPiece != 0 {
            whiteDirectThreatCp -= Self.hangingPenalty(
                piece: oldPiece, whiteAtk: whiteAttackCounts[square], blackAtk: blackAttackCounts[square])
            updateOutgoingAttacks(from: square, piece: oldPiece, add: false)
            updateIncomingThreats(to: square, targetPiece: oldPiece, add: false)
        }
        board[square] = newPiece
        if (oldPiece == 0) != (newPiece == 0) {
            updatePassingRays(through: square, add: newPiece == 0)
        }
        if newPiece != 0 {
            updateOutgoingAttacks(from: square, piece: newPiece, add: true)
            updateIncomingThreats(to: square, targetPiece: newPiece, add: true)
            whiteDirectThreatCp += Self.hangingPenalty(
                piece: newPiece, whiteAtk: whiteAttackCounts[square], blackAtk: blackAttackCounts[square])
        }
    }

    fileprivate mutating func updatePassingRays(through square: Int, add: Bool) {
        for axis in ThreatStepTables.rayAxes {
            let sideA = firstOccupied(from: square, df: -axis.df, dr: -axis.dr)
            let sideB = firstOccupied(from: square, df: axis.df, dr: axis.dr)
            if let sideA, Self.isSlider(board[sideA], df: axis.df, dr: axis.dr) {
                propagateSliderRay(from: sideA, through: square, step: axis, add: add)
            }
            if let sideB, Self.isSlider(board[sideB], df: -axis.df, dr: -axis.dr) {
                let rev = SquareStep(df: -axis.df, dr: -axis.dr)
                propagateSliderRay(from: sideB, through: square, step: rev, add: add)
            }
        }
    }

    private mutating func propagateSliderRay(from sliderSq: Int, through origin: Int, step: SquareStep, add: Bool) {
        let sliderPiece = board[sliderSq]
        let f0 = origin % 8
        let r0 = origin / 8
        for dist in 1 ... 7 {
            let nf = f0 + step.df * dist
            let nr = r0 + step.dr * dist
            guard (0 ..< 8).contains(nf), (0 ..< 8).contains(nr) else { break }
            let target = nr * 8 + nf
            recordDirectedAttack(fromSq: sliderSq, fromPiece: sliderPiece, toSq: target, add: add)
            if board[target] != 0 { break }
        }
    }

    fileprivate mutating func recordDirectedAttack(fromSq: Int, fromPiece: UInt8, toSq: Int, add: Bool) {
        let targetPiece = board[toSq]
        if targetPiece != 0 {
            whiteDirectThreatCp -= Self.hangingPenalty(
                piece: targetPiece, whiteAtk: whiteAttackCounts[toSq], blackAtk: blackAttackCounts[toSq])
        }
        if fromPiece <= ChessPiece.king {
            whiteAttackCounts[toSq] = add ? (whiteAttackCounts[toSq] &+ 1) : (whiteAttackCounts[toSq] &- 1)
        } else {
            blackAttackCounts[toSq] = add ? (blackAttackCounts[toSq] &+ 1) : (blackAttackCounts[toSq] &- 1)
        }
        if targetPiece != 0 {
            whiteDirectThreatCp += Self.hangingPenalty(
                piece: targetPiece, whiteAtk: whiteAttackCounts[toSq], blackAtk: blackAttackCounts[toSq])
            adjustThreatFeatureOnly(fromSq: fromSq, fromPiece: fromPiece, toSq: toSq, toPiece: targetPiece, add: add)
        }
    }

    fileprivate mutating func adjustThreatFeatureOnly(
        fromSq: Int, fromPiece: UInt8, toSq: Int, toPiece: UInt8, add: Bool
    ) {
        guard let wIdx = Self.featureIndex(
            attackerPiece: fromPiece, victimPiece: toPiece,
            attackerSquare: fromSq, victimSquare: toSq, whitePerspective: true),
              let bIdx = Self.featureIndex(
                attackerPiece: fromPiece, victimPiece: toPiece,
                attackerSquare: fromSq, victimSquare: toSq, whitePerspective: false) else { return }
        let sign: Int16 = add ? 1 : -1
        let wBase = wIdx * Self.threatDimensions
        let bBase = bIdx * Self.threatDimensions
        for dim in 0 ..< Self.threatDimensions {
            whiteAccum[dim] = whiteAccum[dim] &+ sign &* Self.featureWeights[wBase + dim]
            blackAccum[dim] = blackAccum[dim] &+ sign &* Self.featureWeights[bBase + dim]
        }
        let delta = add ? 1 : -1
        totalThreatPairs += delta
        lastUpdateChangedThreats += 1
        let fromWhite = fromPiece <= ChessPiece.king
        if fromWhite != (toPiece <= ChessPiece.king) {
            if fromWhite { whiteThreatCount += delta } else { blackThreatCount += delta }
        }
    }
}

extension ChessFullThreatsAccumulator {
    fileprivate mutating func updateOutgoingAttacks(from sq: Int, piece: UInt8, add: Bool) {
        let isWhite = piece <= ChessPiece.king
        let kind = isWhite ? piece : piece - ChessPiece.opponent
        switch kind {
        case ChessPiece.pawn: updatePawnOutgoing(from: sq, piece: piece, isWhite: isWhite, add: add)
        case ChessPiece.knight: updateStepOutgoing(from: sq, piece: piece, steps: ThreatStepTables.knightSteps, sliding: false, add: add)
        case ChessPiece.bishop: updateStepOutgoing(from: sq, piece: piece, steps: ThreatStepTables.diagSteps, sliding: true, add: add)
        case ChessPiece.rook: updateStepOutgoing(from: sq, piece: piece, steps: ThreatStepTables.orthoSteps, sliding: true, add: add)
        case ChessPiece.queen: updateStepOutgoing(from: sq, piece: piece, steps: ThreatStepTables.allSteps, sliding: true, add: add)
        case ChessPiece.king: updateStepOutgoing(from: sq, piece: piece, steps: ThreatStepTables.allSteps, sliding: false, add: add)
        default: break
        }
    }

    private mutating func updatePawnOutgoing(from sq: Int, piece: UInt8, isWhite: Bool, add: Bool) {
        let file = sq % 8
        let rank = sq / 8 + (isWhite ? 1 : -1)
        guard (0 ..< 8).contains(rank) else { return }
        if file > 0 { recordDirectedAttack(fromSq: sq, fromPiece: piece, toSq: rank * 8 + file - 1, add: add) }
        if file < 7 { recordDirectedAttack(fromSq: sq, fromPiece: piece, toSq: rank * 8 + file + 1, add: add) }
    }

    private mutating func updateStepOutgoing(
        from sq: Int, piece: UInt8, steps: [SquareStep], sliding: Bool, add: Bool
    ) {
        let maxSteps = sliding ? 7 : 1
        let startFile = sq % 8
        let startRank = sq / 8
        for step in steps {
            for dist in 1 ... maxSteps {
                let nf = startFile + step.df * dist
                let nr = startRank + step.dr * dist
                guard (0 ..< 8).contains(nf), (0 ..< 8).contains(nr) else { break }
                let target = nr * 8 + nf
                recordDirectedAttack(fromSq: sq, fromPiece: piece, toSq: target, add: add)
                if board[target] != 0 { break }
            }
        }
    }

    fileprivate mutating func updateIncomingThreats(to sq: Int, targetPiece: UInt8, add: Bool) {
        updatePawnIncoming(to: sq, targetPiece: targetPiece, add: add)
        updateStepIncoming(to: sq, targetPiece: targetPiece, steps: ThreatStepTables.knightSteps, targetKind: ChessPiece.knight, add: add)
        updateStepIncoming(to: sq, targetPiece: targetPiece, steps: ThreatStepTables.allSteps, targetKind: ChessPiece.king, add: add)
        updateSliderIncoming(to: sq, targetPiece: targetPiece, add: add)
    }

    private mutating func updatePawnIncoming(to sq: Int, targetPiece: UInt8, add: Bool) {
        let file = sq % 8
        let rank = sq / 8
        if rank > 0 {
            if file > 0, board[sq - 9] == ChessPiece.pawn {
                adjustThreatFeatureOnly(fromSq: sq - 9, fromPiece: ChessPiece.pawn, toSq: sq, toPiece: targetPiece, add: add)
            }
            if file < 7, board[sq - 7] == ChessPiece.pawn {
                adjustThreatFeatureOnly(fromSq: sq - 7, fromPiece: ChessPiece.pawn, toSq: sq, toPiece: targetPiece, add: add)
            }
        }
        let blackPawn = ChessPiece.pawn + ChessPiece.opponent
        if rank < 7 {
            if file > 0, board[sq + 7] == blackPawn {
                adjustThreatFeatureOnly(fromSq: sq + 7, fromPiece: blackPawn, toSq: sq, toPiece: targetPiece, add: add)
            }
            if file < 7, board[sq + 9] == blackPawn {
                adjustThreatFeatureOnly(fromSq: sq + 9, fromPiece: blackPawn, toSq: sq, toPiece: targetPiece, add: add)
            }
        }
    }

    private mutating func updateStepIncoming(
        to sq: Int, targetPiece: UInt8, steps: [SquareStep], targetKind: UInt8, add: Bool
    ) {
        let file = sq % 8
        let rank = sq / 8
        for step in steps {
            let nf = file + step.df
            let nr = rank + step.dr
            guard (0 ..< 8).contains(nf), (0 ..< 8).contains(nr) else { continue }
            let src = nr * 8 + nf
            let p = board[src]
            let kind = p > ChessPiece.king ? p - ChessPiece.opponent : p
            if kind == targetKind {
                adjustThreatFeatureOnly(fromSq: src, fromPiece: p, toSq: sq, toPiece: targetPiece, add: add)
            }
        }
    }

    private mutating func updateSliderIncoming(to sq: Int, targetPiece: UInt8, add: Bool) {
        for step in ThreatStepTables.allSteps {
            guard let src = firstOccupied(from: sq, df: step.df, dr: step.dr) else { continue }
            let p = board[src]
            if Self.isSlider(p, df: step.df, dr: step.dr) {
                adjustThreatFeatureOnly(fromSq: src, fromPiece: p, toSq: sq, toPiece: targetPiece, add: add)
            }
        }
    }

    fileprivate func firstOccupied(from sq: Int, df: Int, dr: Int) -> Int? {
        let startFile = sq % 8
        let startRank = sq / 8
        for dist in 1 ... 7 {
            let nf = startFile + df * dist
            let nr = startRank + dr * dist
            guard (0 ..< 8).contains(nf), (0 ..< 8).contains(nr) else { return nil }
            let cur = nr * 8 + nf
            if board[cur] != 0 { return cur }
        }
        return nil
    }

    fileprivate static func isSlider(_ piece: UInt8, df: Int, dr: Int) -> Bool {
        guard piece != 0 else { return false }
        let kind = piece > ChessPiece.king ? piece - ChessPiece.opponent : piece
        if kind == ChessPiece.queen { return true }
        return (df != 0 && dr != 0) ? (kind == ChessPiece.bishop) : (kind == ChessPiece.rook)
    }

    private static func flipPieceColor(_ piece: UInt8) -> UInt8 {
        piece > ChessPiece.opponent ? piece - ChessPiece.opponent : piece + ChessPiece.opponent
    }

    fileprivate static func hangingPenalty(piece: UInt8, whiteAtk: UInt8, blackAtk: UInt8) -> Int32 {
        guard piece != 0 else { return 0 }
        let isWhite = piece <= ChessPiece.king
        let kind = isWhite ? piece : piece - ChessPiece.opponent
        if kind == ChessPiece.king { return 0 }
        let enemyAtk = isWhite ? blackAtk : whiteAtk
        if enemyAtk == 0 { return 0 }
        let allyDef = isWhite ? whiteAtk : blackAtk
        let value = Chess.pieceCentipawns(kind: kind)
        let penalty = allyDef == 0 ? (value / 4) : (value / 12)
        return isWhite ? -penalty : penalty
    }
}

public struct ChessHalfKAv2FullThreatsState: Sendable, Equatable {
    public private(set) var halfKA: ChessHalfKAv2Accumulator
    public private(set) var fullThreats: ChessFullThreatsAccumulator

    public var phaseBucket: Int { halfKA.phaseBucket }

    public init(position: Chess) {
        self.halfKA = ChessHalfKAv2Accumulator(position: position)
        self.fullThreats = ChessFullThreatsAccumulator(position: position)
    }

    public mutating func applyDelta(_ delta: ChessBoardDelta, after afterPosition: Chess) {
        halfKA.applyDelta(delta, after: afterPosition)
        fullThreats.applyDelta(delta)
    }

    public mutating func applyAction(_ action: Int, on beforePosition: Chess) -> Bool {
        guard let delta = beforePosition.boardDelta(forAction: action) else { return false }
        var after = beforePosition
        guard (try? after.step(action)) != nil else { return false }
        applyDelta(delta, after: after)
        return true
    }
}

public struct ChessNNUELeafBreakdown: Sendable, Codable, Equatable {
    public let phaseBucket: Int
    public let materialCp: Int32
    public let halfKACp: Int32
    public let fullThreatsCp: Int32
    public let totalCp: Int32
}

public struct ChessHalfKAv2FullThreatsEvaluator: Sendable, Codable, Equatable {
    private static let halfKABucketWeights: [Int8] = {
        var table = [Int8](repeating: 0, count: PhaseBucket.count * ChessHalfKAv2Accumulator.hiddenDimensions)
        var rng = EnvRNG(seed: 0xBF58_476D_1CE4_E5B9)
        for idx in table.indices { table[idx] = Int8(Int(rng.next() % 9) - 4) }
        return table
    }()

    public let activationMode: NNUEActivationMode
    public let quantizationBounds: NNUEQuantizationBounds
    public let maxCpBound: Int32

    public init(
        activationMode: NNUEActivationMode = .screlu,
        quantizationBounds: NNUEQuantizationBounds = .default,
        maxCpBound: Int32 = 15_000
    ) {
        self.activationMode = activationMode
        self.quantizationBounds = quantizationBounds
        self.maxCpBound = max(100, maxCpBound)
    }

    public func evaluateCentipawns(position: Chess) -> Int32 {
        evaluateCentipawns(state: ChessHalfKAv2FullThreatsState(position: position), whiteToMove: position.whiteToMove)
    }

    public func evaluateCentipawns(state: borrowing ChessHalfKAv2FullThreatsState, whiteToMove: Bool) -> Int32 {
        evaluateBreakdown(halfKA: state.halfKA, fullThreats: state.fullThreats, whiteToMove: whiteToMove).totalCp
    }

    public func evaluateBreakdown(state: borrowing ChessHalfKAv2FullThreatsState, whiteToMove: Bool) -> ChessNNUELeafBreakdown {
        evaluateBreakdown(halfKA: state.halfKA, fullThreats: state.fullThreats, whiteToMove: whiteToMove)
    }

    public func evaluateBreakdown(
        halfKA: borrowing ChessHalfKAv2Accumulator,
        fullThreats: borrowing ChessFullThreatsAccumulator,
        whiteToMove: Bool
    ) -> ChessNNUELeafBreakdown {
        let bucket = halfKA.phaseBucket
        let material = whiteToMove ? halfKA.whiteMaterialCp : -halfKA.whiteMaterialCp
        let halfKACp = halfKAPositionalCentipawns(halfKA: halfKA, whiteToMove: whiteToMove, bucket: bucket)
        let threatsCp = fullThreats.evaluateCentipawns(
            whiteToMove: whiteToMove, phaseBucket: bucket,
            activation: activationMode, bounds: quantizationBounds)
        let clamped = max(-maxCpBound, min(maxCpBound, material + halfKACp + threatsCp))
        return ChessNNUELeafBreakdown(
            phaseBucket: bucket, materialCp: material, halfKACp: halfKACp, fullThreatsCp: threatsCp, totalCp: clamped)
    }

    private func halfKAPositionalCentipawns(
        halfKA: borrowing ChessHalfKAv2Accumulator, whiteToMove: Bool, bucket: Int
    ) -> Int32 {
        let dims = ChessHalfKAv2Accumulator.hiddenDimensions
        let base = bucket * dims
        var sum: Int32 = 0
        for dim in 0 ..< dims {
            let act = activationMode.activateInt16(whiteToMove ? halfKA.whiteAccum[dim] : halfKA.blackAccum[dim])
            sum += act * Int32(quantizationBounds.clampOutputWeight(Int32(Self.halfKABucketWeights[base + dim])))
        }
        return sum >> 4
    }
}
