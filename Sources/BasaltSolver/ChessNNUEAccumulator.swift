import BasaltEnvs
import Foundation

public struct ChessNNUEAccumulator: Sendable, Equatable {
    public static let hiddenDimensions = 32
    public static let featureCount = 12 * 64

    private static let featureWeights: [Int16] = {
        var table = [Int16](repeating: 0, count: featureCount * hiddenDimensions)
        var rng = EnvRNG(seed: 0x5F37_59DF_C4E5_5115)
        for idx in table.indices {
            let raw = Int(rng.next() % 17) - 8
            table[idx] = Int16(raw)
        }
        return table
    }()

    private static let bucketOutputWeights: [Int8] = {
        var table = [Int8](repeating: 0, count: PhaseBucket.count * hiddenDimensions)
        var rng = EnvRNG(seed: 0x243F_6A88_85A3_08D3)
        for idx in table.indices {
            let raw = Int(rng.next() % 9) - 4
            table[idx] = Int8(raw)
        }
        return table
    }()

    public private(set) var whiteAccum: InlineArray<32, Int16>
    public private(set) var blackAccum: InlineArray<32, Int16>
    public private(set) var pieceCount: Int
    public private(set) var whiteMaterialCp: Int32

    public var phaseBucket: Int {
        PhaseBucket.index(pieceCount: pieceCount)
    }

    public init(position: Chess) {
        var wAcc = InlineArray<32, Int16>(repeating: 0)
        var bAcc = InlineArray<32, Int16>(repeating: 0)
        var count = 0
        var mat: Int32 = 0
        for absSq in 0 ..< 64 {
            guard let info = position.boardPiece(atAbsoluteSquare: absSq) else { continue }
            count += 1
            let absPiece = info.isWhite ? info.kind : info.kind + ChessPiece.opponent
            mat += Self.pieceCentipawns(kind: info.kind, isWhite: info.isWhite)
            Self.accumulate(piece: absPiece, square: absSq, sign: 1, whiteAccum: &wAcc, blackAccum: &bAcc)
        }
        self.whiteAccum = wAcc
        self.blackAccum = bAcc
        self.pieceCount = count
        self.whiteMaterialCp = mat
    }

    public mutating func applyDelta(_ delta: ChessBoardDelta) {
        for rem in delta.removals {
            pieceCount -= 1
            whiteMaterialCp -= Self.pieceCentipawns(absPiece: rem.piece)
            Self.accumulate(piece: rem.piece, square: rem.square, sign: -1, whiteAccum: &whiteAccum, blackAccum: &blackAccum)
        }
        for add in delta.additions {
            pieceCount += 1
            whiteMaterialCp += Self.pieceCentipawns(absPiece: add.piece)
            Self.accumulate(piece: add.piece, square: add.square, sign: 1, whiteAccum: &whiteAccum, blackAccum: &blackAccum)
        }
    }

    public mutating func applyAction(_ action: Int, on beforePosition: Chess) -> Bool {
        guard let delta = beforePosition.boardDelta(forAction: action) else { return false }
        applyDelta(delta)
        return true
    }

    public func evaluateCentipawns(whiteToMove: Bool) -> Int32 {
        let bucket = phaseBucket
        let base = bucket * Self.hiddenDimensions
        var sum: Int32 = 0
        for dim in 0 ..< Self.hiddenDimensions {
            let raw = whiteToMove ? Int32(whiteAccum[dim]) : Int32(blackAccum[dim])
            let clamped = max(Int32(0), min(Int32(127), raw))
            let sq = (clamped * clamped) >> 7
            sum += sq * Int32(Self.bucketOutputWeights[base + dim])
        }
        let mat = whiteToMove ? whiteMaterialCp : -whiteMaterialCp
        return mat + (sum >> 2)
    }

    public static func == (lhs: ChessNNUEAccumulator, rhs: ChessNNUEAccumulator) -> Bool {
        guard lhs.pieceCount == rhs.pieceCount, lhs.whiteMaterialCp == rhs.whiteMaterialCp else { return false }
        for dim in 0 ..< Self.hiddenDimensions {
            if lhs.whiteAccum[dim] != rhs.whiteAccum[dim] || lhs.blackAccum[dim] != rhs.blackAccum[dim] {
                return false
            }
        }
        return true
    }

    private static func accumulate(
        piece: UInt8,
        square: Int,
        sign: Int16,
        whiteAccum: inout InlineArray<32, Int16>,
        blackAccum: inout InlineArray<32, Int16>
    ) {
        guard let wFeat = featureIndex(piece: piece, square: square),
              let bFeat = featureIndex(piece: flipPieceColor(piece), square: square ^ 56)
        else { return }
        let wBase = wFeat * hiddenDimensions
        let bBase = bFeat * hiddenDimensions
        for dim in 0 ..< hiddenDimensions {
            whiteAccum[dim] = whiteAccum[dim] &+ sign &* featureWeights[wBase + dim]
            blackAccum[dim] = blackAccum[dim] &+ sign &* featureWeights[bBase + dim]
        }
    }

    private static func featureIndex(piece: UInt8, square: Int) -> Int? {
        guard piece >= 1, piece <= 12, (0 ..< 64).contains(square) else { return nil }
        return Int(piece - 1) * 64 + square
    }

    private static func flipPieceColor(_ piece: UInt8) -> UInt8 {
        piece > ChessPiece.opponent ? piece - ChessPiece.opponent : piece + ChessPiece.opponent
    }

    private static func pieceCentipawns(absPiece: UInt8) -> Int32 {
        let isWhite = absPiece <= ChessPiece.king
        let kind = isWhite ? absPiece : absPiece - ChessPiece.opponent
        return pieceCentipawns(kind: kind, isWhite: isWhite)
    }

    private static func pieceCentipawns(kind: UInt8, isWhite: Bool) -> Int32 {
        let v = Chess.pieceCentipawns(kind: kind)
        return isWhite ? v : -v
    }
}
