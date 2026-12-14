import BasaltEnvs
import Foundation

public struct ChessHalfKAv2Accumulator: Sendable, Equatable {
    public static let hiddenDimensions = 32
    public static let kingBucketCount = 32
    public static let planesPerKingBucket = 11
    public static let featureCount = kingBucketCount * planesPerKingBucket * 64

    fileprivate static let featureWeights: [Int16] = {
        var table = [Int16](repeating: 0, count: featureCount * hiddenDimensions)
        var rng = EnvRNG(seed: 0x9E37_79B9_7F4A_7C15)
        for idx in table.indices {
            table[idx] = Int16(Int(rng.next() % 17) - 8)
        }
        return table
    }()

    fileprivate static let bucketOutputWeights: [Int8] = {
        var table = [Int8](repeating: 0, count: PhaseBucket.count * hiddenDimensions)
        var rng = EnvRNG(seed: 0xBF58_476D_1CE4_E5B9)
        for idx in table.indices {
            table[idx] = Int8(Int(rng.next() % 9) - 4)
        }
        return table
    }()

    public private(set) var whiteAccum: InlineArray<32, Int16>
    public private(set) var blackAccum: InlineArray<32, Int16>
    public private(set) var whiteKingSquare: Int
    public private(set) var blackKingSquare: Int
    public private(set) var pieceCount: Int
    public private(set) var whiteMaterialCp: Int32

    public var phaseBucket: Int {
        PhaseBucket.index(pieceCount: pieceCount)
    }

    public init(position: Chess) {
        let (wKing, bKing, count, mat) = Self.scanMetadata(position: position)
        self.whiteKingSquare = wKing
        self.blackKingSquare = bKing
        self.pieceCount = count
        self.whiteMaterialCp = mat
        self.whiteAccum = Self.buildPerspective(position: position, kingSquare: wKing, whitePerspective: true)
        self.blackAccum = Self.buildPerspective(position: position, kingSquare: bKing, whitePerspective: false)
    }

    public static func kingBucketIndex(kingSquare: Int, whitePerspective: Bool) -> (bucket: Int, mirrorX: Bool) {
        let clamped = min(63, max(0, kingSquare))
        let oriented = whitePerspective ? clamped : (clamped ^ 56)
        let rank = oriented / 8
        let file = oriented % 8
        let mirrorX = file >= 4
        let halfFile = mirrorX ? (7 - file) : file
        return (rank * 4 + halfFile, mirrorX)
    }

    public static func featureIndex(
        piece: UInt8,
        square: Int,
        kingSquare: Int,
        whitePerspective: Bool
    ) -> Int? {
        guard (0 ..< 64).contains(square), (0 ..< 64).contains(kingSquare) else { return nil }
        let viewPiece = whitePerspective ? piece : flipPieceColor(piece)
        guard viewPiece >= 1, viewPiece <= 12, viewPiece != ChessPiece.king else { return nil }
        let plane = Int(viewPiece <= ChessPiece.queen ? viewPiece - 1 : viewPiece - 2)
        let (bucket, mirrorX) = kingBucketIndex(kingSquare: kingSquare, whitePerspective: whitePerspective)
        let viewSquare = whitePerspective ? square : (square ^ 56)
        let orientedSquare = mirrorX ? (viewSquare ^ 7) : viewSquare
        return (bucket * planesPerKingBucket + plane) * 64 + orientedSquare
    }

    public mutating func applyDelta(_ delta: ChessBoardDelta, after afterPosition: Chess) {
        var whiteKingMoved = false
        var blackKingMoved = false
        for rem in delta.removals {
            pieceCount -= 1
            whiteMaterialCp -= Self.pieceCentipawns(absPiece: rem.piece)
            if rem.piece == ChessPiece.king { whiteKingMoved = true }
            if rem.piece == ChessPiece.king + ChessPiece.opponent { blackKingMoved = true }
        }
        for add in delta.additions {
            pieceCount += 1
            whiteMaterialCp += Self.pieceCentipawns(absPiece: add.piece)
            if add.piece == ChessPiece.king { whiteKingMoved = true }
            if add.piece == ChessPiece.king + ChessPiece.opponent { blackKingMoved = true }
        }
        if whiteKingMoved {
            whiteKingSquare = Self.findKingSquare(in: afterPosition, isWhite: true)
            whiteAccum = Self.buildPerspective(position: afterPosition, kingSquare: whiteKingSquare, whitePerspective: true)
        } else {
            Self.applyIncremental(delta: delta, kingSquare: whiteKingSquare, whitePerspective: true, accum: &whiteAccum)
        }
        if blackKingMoved {
            blackKingSquare = Self.findKingSquare(in: afterPosition, isWhite: false)
            blackAccum = Self.buildPerspective(position: afterPosition, kingSquare: blackKingSquare, whitePerspective: false)
        } else {
            Self.applyIncremental(delta: delta, kingSquare: blackKingSquare, whitePerspective: false, accum: &blackAccum)
        }
    }

    public mutating func applyAction(_ action: Int, on beforePosition: Chess) -> Bool {
        guard let delta = beforePosition.boardDelta(forAction: action) else { return false }
        let needsStep = Self.touchesAnyKing(delta: delta)
        if needsStep {
            var after = beforePosition
            guard (try? after.step(action)) != nil else { return false }
            applyDelta(delta, after: after)
            return true
        }
        for rem in delta.removals {
            pieceCount -= 1
            whiteMaterialCp -= Self.pieceCentipawns(absPiece: rem.piece)
        }
        for add in delta.additions {
            pieceCount += 1
            whiteMaterialCp += Self.pieceCentipawns(absPiece: add.piece)
        }
        Self.applyIncremental(delta: delta, kingSquare: whiteKingSquare, whitePerspective: true, accum: &whiteAccum)
        Self.applyIncremental(delta: delta, kingSquare: blackKingSquare, whitePerspective: false, accum: &blackAccum)
        return true
    }

    public func evaluateCentipawns(whiteToMove: Bool) -> Int32 {
        let base = phaseBucket * Self.hiddenDimensions
        var sum: Int32 = 0
        for dim in 0 ..< Self.hiddenDimensions {
            let raw = whiteToMove ? Int32(whiteAccum[dim]) : Int32(blackAccum[dim])
            let clamped = max(Int32(0), min(Int32(127), raw))
            let sq = (clamped * clamped) >> 7
            sum += sq * Int32(Self.bucketOutputWeights[base + dim])
        }
        let mat = whiteToMove ? whiteMaterialCp : -whiteMaterialCp
        return mat + (sum >> 4)
    }

    public static func == (lhs: ChessHalfKAv2Accumulator, rhs: ChessHalfKAv2Accumulator) -> Bool {
        guard lhs.pieceCount == rhs.pieceCount,
              lhs.whiteMaterialCp == rhs.whiteMaterialCp,
              lhs.whiteKingSquare == rhs.whiteKingSquare,
              lhs.blackKingSquare == rhs.blackKingSquare else {
            return false
        }
        for dim in 0 ..< Self.hiddenDimensions {
            if lhs.whiteAccum[dim] != rhs.whiteAccum[dim] || lhs.blackAccum[dim] != rhs.blackAccum[dim] {
                return false
            }
        }
        return true
    }
}

extension ChessHalfKAv2Accumulator {
    fileprivate static func touchesAnyKing(delta: ChessBoardDelta) -> Bool {
        let bk = ChessPiece.king + ChessPiece.opponent
        for rem in delta.removals where rem.piece == ChessPiece.king || rem.piece == bk { return true }
        for add in delta.additions where add.piece == ChessPiece.king || add.piece == bk { return true }
        return false
    }

    fileprivate static func scanMetadata(position: Chess) -> (wKing: Int, bKing: Int, count: Int, whiteMat: Int32) {
        var wKing = 4
        var bKing = 60
        var count = 0
        var mat: Int32 = 0
        for absSq in 0 ..< 64 {
            guard let info = position.boardPiece(atAbsoluteSquare: absSq) else { continue }
            count += 1
            if info.kind == ChessPiece.king {
                if info.isWhite { wKing = absSq } else { bKing = absSq }
            }
            let value = Chess.pieceCentipawns(kind: info.kind)
            mat += info.isWhite ? value : -value
        }
        return (wKing, bKing, count, mat)
    }

    private static func findKingSquare(in position: Chess, isWhite: Bool) -> Int {
        for absSq in 0 ..< 64 {
            if let info = position.boardPiece(atAbsoluteSquare: absSq),
               info.kind == ChessPiece.king,
               info.isWhite == isWhite {
                return absSq
            }
        }
        return isWhite ? 4 : 60
    }

    private static func buildPerspective(
        position: Chess,
        kingSquare: Int,
        whitePerspective: Bool
    ) -> InlineArray<32, Int16> {
        var accum = InlineArray<32, Int16>(repeating: 0)
        for absSq in 0 ..< 64 {
            guard let info = position.boardPiece(atAbsoluteSquare: absSq) else { continue }
            let absPiece = info.isWhite ? info.kind : info.kind + ChessPiece.opponent
            accumulateFeature(
                piece: absPiece, square: absSq, kingSquare: kingSquare,
                whitePerspective: whitePerspective, sign: 1, accum: &accum)
        }
        return accum
    }

    private static func applyIncremental(
        delta: ChessBoardDelta,
        kingSquare: Int,
        whitePerspective: Bool,
        accum: inout InlineArray<32, Int16>
    ) {
        for rem in delta.removals {
            accumulateFeature(
                piece: rem.piece, square: rem.square, kingSquare: kingSquare,
                whitePerspective: whitePerspective, sign: -1, accum: &accum)
        }
        for add in delta.additions {
            accumulateFeature(
                piece: add.piece, square: add.square, kingSquare: kingSquare,
                whitePerspective: whitePerspective, sign: 1, accum: &accum)
        }
    }

    private static func accumulateFeature(
        piece: UInt8,
        square: Int,
        kingSquare: Int,
        whitePerspective: Bool,
        sign: Int16,
        accum: inout InlineArray<32, Int16>
    ) {
        guard let feat = featureIndex(
            piece: piece, square: square, kingSquare: kingSquare, whitePerspective: whitePerspective)
        else { return }
        let base = feat * hiddenDimensions
        for dim in 0 ..< hiddenDimensions {
            accum[dim] = accum[dim] &+ sign &* featureWeights[base + dim]
        }
    }

    private static func flipPieceColor(_ piece: UInt8) -> UInt8 {
        piece > ChessPiece.opponent ? piece - ChessPiece.opponent : piece + ChessPiece.opponent
    }

    private static func pieceCentipawns(absPiece: UInt8) -> Int32 {
        let isWhite = absPiece <= ChessPiece.king
        let kind = isWhite ? absPiece : absPiece - ChessPiece.opponent
        let value = Chess.pieceCentipawns(kind: kind)
        return isWhite ? value : -value
    }
}

public struct ChessFullThreats: Sendable, Equatable {
    public static let threatDimensions = 16
    public static let featureCount = 144

    private static let threatWeights: [Int16] = {
        var table = [Int16](repeating: 0, count: featureCount * threatDimensions)
        var rng = EnvRNG(seed: 0xD1B5_4A32_D192_ED03)
        for idx in table.indices {
            table[idx] = Int16(Int(rng.next() % 13) - 6)
        }
        return table
    }()

    private static let outputWeights: [Int8] = {
        var table = [Int8](repeating: 0, count: PhaseBucket.count * threatDimensions)
        var rng = EnvRNG(seed: 0x94D0_49BB_1331_11EB)
        for idx in table.indices {
            table[idx] = Int8(Int(rng.next() % 7) - 3)
        }
        return table
    }()

    public let whiteThreats: InlineArray<16, Int16>
    public let blackThreats: InlineArray<16, Int16>
    public let whiteThreatCount: Int
    public let blackThreatCount: Int
    public let whiteDirectThreatCp: Int32

    public init(position: Chess) {
        var state = ThreatScanState(position: position)
        state.evaluateAll()
        self.whiteThreats = state.whiteThreats
        self.blackThreats = state.blackThreats
        self.whiteThreatCount = state.whiteThreatCount
        self.blackThreatCount = state.blackThreatCount
        self.whiteDirectThreatCp = state.whiteDirectCp
    }

    public func activeThreatCount(whiteToMove: Bool) -> Int {
        whiteToMove ? whiteThreatCount : blackThreatCount
    }

    public func evaluateThreatCentipawns(whiteToMove: Bool, phaseBucket: Int) -> Int32 {
        let bucket = min(PhaseBucket.count - 1, max(0, phaseBucket))
        let base = bucket * Self.threatDimensions
        var sum: Int32 = 0
        for dim in 0 ..< Self.threatDimensions {
            let raw = whiteToMove ? Int32(whiteThreats[dim]) : Int32(blackThreats[dim])
            let clamped = max(Int32(0), min(Int32(127), raw))
            let sq = (clamped * clamped) >> 7
            sum += sq * Int32(Self.outputWeights[base + dim])
        }
        let direct = whiteToMove ? whiteDirectThreatCp : -whiteDirectThreatCp
        return direct + (sum >> 4)
    }

    public static func == (lhs: ChessFullThreats, rhs: ChessFullThreats) -> Bool {
        guard lhs.whiteThreatCount == rhs.whiteThreatCount,
              lhs.blackThreatCount == rhs.blackThreatCount,
              lhs.whiteDirectThreatCp == rhs.whiteDirectThreatCp else {
            return false
        }
        for dim in 0 ..< Self.threatDimensions {
            if lhs.whiteThreats[dim] != rhs.whiteThreats[dim] || lhs.blackThreats[dim] != rhs.blackThreats[dim] {
                return false
            }
        }
        return true
    }

    fileprivate static func addThreatFeature(
        index: Int,
        to accum: inout InlineArray<16, Int16>
    ) {
        let base = index * threatDimensions
        for dim in 0 ..< threatDimensions {
            accum[dim] = accum[dim] &+ threatWeights[base + dim]
        }
    }
}

private struct ThreatScanState {
    var board = InlineArray<64, UInt8>(repeating: 0)
    var whiteAttacks = InlineArray<64, UInt8>(repeating: 0)
    var blackAttacks = InlineArray<64, UInt8>(repeating: 0)
    var whiteKingSq = 4
    var blackKingSq = 60
    var whiteThreats = InlineArray<16, Int16>(repeating: 0)
    var blackThreats = InlineArray<16, Int16>(repeating: 0)
    var whiteThreatCount = 0
    var blackThreatCount = 0
    var whiteDirectCp: Int32 = 0

    init(position: Chess) {
        for absSq in 0 ..< 64 {
            guard let info = position.boardPiece(atAbsoluteSquare: absSq) else { continue }
            let absPiece = info.isWhite ? info.kind : info.kind + ChessPiece.opponent
            board[absSq] = absPiece
            if info.kind == ChessPiece.king {
                if info.isWhite { whiteKingSq = absSq } else { blackKingSq = absSq }
            }
        }
    }

    mutating func evaluateAll() {
        for sq in 0 ..< 64 where board[sq] != 0 {
            scanPiece(at: sq, absPiece: board[sq])
        }
        scoreHangingTargets()
    }

    private mutating func scanPiece(at sq: Int, absPiece: UInt8) {
        let isWhite = absPiece <= ChessPiece.king
        let kind = isWhite ? absPiece : absPiece - ChessPiece.opponent
        switch kind {
        case ChessPiece.pawn: scanPawn(at: sq, isWhite: isWhite)
        case ChessPiece.knight: scanOffsets(at: sq, kind: kind, isWhite: isWhite, offsets: Self.knightOffsets, sliding: false)
        case ChessPiece.bishop: scanOffsets(at: sq, kind: kind, isWhite: isWhite, offsets: Self.diagOffsets, sliding: true)
        case ChessPiece.rook: scanOffsets(at: sq, kind: kind, isWhite: isWhite, offsets: Self.orthoOffsets, sliding: true)
        case ChessPiece.queen: scanOffsets(at: sq, kind: kind, isWhite: isWhite, offsets: Self.allOffsets, sliding: true)
        case ChessPiece.king: scanOffsets(at: sq, kind: kind, isWhite: isWhite, offsets: Self.allOffsets, sliding: false)
        default: break
        }
    }

    private mutating func scanPawn(at sq: Int, isWhite: Bool) {
        let dr = isWhite ? 1 : -1
        let file = sq % 8
        let rank = sq / 8 + dr
        guard (0 ..< 8).contains(rank) else { return }
        if file > 0 { recordAttack(fromKind: ChessPiece.pawn, targetSq: rank * 8 + file - 1, isWhite: isWhite) }
        if file < 7 { recordAttack(fromKind: ChessPiece.pawn, targetSq: rank * 8 + file + 1, isWhite: isWhite) }
    }

    private mutating func scanOffsets(
        at sq: Int,
        kind: UInt8,
        isWhite: Bool,
        offsets: [(Int, Int)],
        sliding: Bool
    ) {
        let maxSteps = sliding ? 7 : 1
        let startFile = sq % 8
        let startRank = sq / 8
        for (df, dr) in offsets {
            for dist in 1 ... maxSteps {
                let nf = startFile + df * dist
                let nr = startRank + dr * dist
                guard (0 ..< 8).contains(nf), (0 ..< 8).contains(nr) else { break }
                let target = nr * 8 + nf
                recordAttack(fromKind: kind, targetSq: target, isWhite: isWhite)
                if board[target] != 0 { break }
            }
        }
    }

    private mutating func recordAttack(fromKind: UInt8, targetSq: Int, isWhite: Bool) {
        if isWhite { whiteAttacks[targetSq] &+= 1 } else { blackAttacks[targetSq] &+= 1 }
        let targetPiece = board[targetSq]
        guard targetPiece != 0 else { return }
        let targetIsWhite = targetPiece <= ChessPiece.king
        let victimKind = targetIsWhite ? targetPiece : targetPiece - ChessPiece.opponent
        let isEnemy = targetIsWhite != isWhite
        let enemyKing = isWhite ? blackKingSq : whiteKingSq
        let nearKing = abs((targetSq / 8) - (enemyKing / 8)) <= 1 && abs((targetSq % 8) - (enemyKing % 8)) <= 1
        let idx = ((Int(fromKind - 1) * 6 + Int(victimKind - 1)) * 2 + (isEnemy ? 1 : 0)) * 2 + (nearKing ? 1 : 0)
        if isWhite {
            ChessFullThreats.addThreatFeature(index: idx, to: &whiteThreats)
            if isEnemy { whiteThreatCount += 1 }
        } else {
            ChessFullThreats.addThreatFeature(index: idx, to: &blackThreats)
            if isEnemy { blackThreatCount += 1 }
        }
    }

    private mutating func scoreHangingTargets() {
        for sq in 0 ..< 64 where board[sq] != 0 {
            let piece = board[sq]
            let isWhite = piece <= ChessPiece.king
            let kind = isWhite ? piece : piece - ChessPiece.opponent
            if kind == ChessPiece.king { continue }
            let enemyAtk = isWhite ? blackAttacks[sq] : whiteAttacks[sq]
            if enemyAtk == 0 { continue }
            let allyDef = isWhite ? whiteAttacks[sq] : blackAttacks[sq]
            let value = Chess.pieceCentipawns(kind: kind)
            let penalty = allyDef == 0 ? (value / 4) : (value / 12)
            whiteDirectCp += isWhite ? -penalty : penalty
        }
    }

    private static let knightOffsets = [(-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1)]
    private static let diagOffsets = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    private static let orthoOffsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    private static let allOffsets = [(-1, -1), (-1, 1), (1, -1), (1, 1), (-1, 0), (1, 0), (0, -1), (0, 1)]
}

public enum ChessNNUELeafEvaluator {
    public static func evaluateCentipawns(position: Chess) -> Int32 {
        let accum = ChessHalfKAv2Accumulator(position: position)
        return evaluateCentipawns(accumulator: accum, position: position)
    }

    public static func evaluateCentipawns(
        accumulator: borrowing ChessHalfKAv2Accumulator,
        position: Chess
    ) -> Int32 {
        let base = accumulator.evaluateCentipawns(whiteToMove: position.whiteToMove)
        let threats = ChessFullThreats(position: position)
        let threatBonus = threats.evaluateThreatCentipawns(
            whiteToMove: position.whiteToMove,
            phaseBucket: accumulator.phaseBucket)
        return base + threatBonus
    }
}
