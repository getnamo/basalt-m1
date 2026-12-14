public struct ChessMove: Sendable, Equatable {
    public enum Kind: UInt8, Sendable {
        case quiet
        case doublePush
        case enPassant
        case castleKingSide
        case castleQueenSide
    }

    public let from: UInt8
    public let to: UInt8
    public let promotion: UInt8
    public let kind: Kind

    public var action: Int {
        let rankDelta = Int(to) / 8 - Int(from) / 8
        let fileDelta = Int(to) % 8 - Int(from) % 8
        if promotion >= ChessPiece.knight, promotion <= ChessPiece.rook {
            return Int(from) * 73 + 64 + Int(promotion - ChessPiece.knight) * 3 + fileDelta + 1
        }
        if let knight = ChessGeometry.knightOffsets.firstIndex(where: { $0.rank == rankDelta && $0.file == fileDelta }) {
            return Int(from) * 73 + 56 + knight
        }
        let direction = ChessGeometry.directions.firstIndex {
            $0.rank == rankDelta.signum() && $0.file == fileDelta.signum()
        }
        return Int(from) * 73 + (direction ?? 0) * 7 + max(abs(rankDelta), abs(fileDelta)) - 1
    }
}

extension ChessMove {
    static func target(ofAction action: Int) -> Int? {
        guard action >= 0, action < 4672 else { return nil }
        let from = action / 73
        let plane = action % 73
        if plane >= 64 {
            return ChessGeometry.square(from, ChessGeometry.Offset(rank: 1, file: (plane - 64) % 3 - 1))
        }
        if plane >= 56 { return ChessGeometry.square(from, ChessGeometry.knightOffsets[plane - 56]) }
        return ChessGeometry.square(from, ChessGeometry.directions[plane / 7], times: plane % 7 + 1)
    }
}

public enum ChessPiece {
    public static let pawn: UInt8 = 1
    public static let knight: UInt8 = 2
    public static let bishop: UInt8 = 3
    public static let rook: UInt8 = 4
    public static let queen: UInt8 = 5
    public static let king: UInt8 = 6
    public static let opponent: UInt8 = 6
}

enum ChessGeometry {
    struct Offset: Sendable {
        let rank: Int
        let file: Int
    }

    static let directions: [Offset] = [
        Offset(rank: 1, file: 0), Offset(rank: 1, file: 1), Offset(rank: 0, file: 1), Offset(rank: -1, file: 1),
        Offset(rank: -1, file: 0), Offset(rank: -1, file: -1), Offset(rank: 0, file: -1), Offset(rank: 1, file: -1),
    ]

    static let knightOffsets: [Offset] = [
        Offset(rank: 2, file: 1), Offset(rank: 1, file: 2), Offset(rank: -1, file: 2), Offset(rank: -2, file: 1),
        Offset(rank: -2, file: -1), Offset(rank: -1, file: -2), Offset(rank: 1, file: -2), Offset(rank: 2, file: -1),
    ]

    static let hashKeys: [UInt64] = {
        var rng = EnvRNG(seed: 0x0BA5_A17C_4E55)
        return (0 ..< 64 * 13 + 16 + 9 + 1).map { _ in rng.next() }
    }()

    static func square(_ from: Int, _ offset: Offset, times: Int = 1) -> Int? {
        let rank = from / 8 + offset.rank * times
        let file = from % 8 + offset.file * times
        guard (0 ..< 8).contains(rank), (0 ..< 8).contains(file) else { return nil }
        return rank * 8 + file
    }
}

struct ChessMoveList {
    private(set) var moves: InlineArray<256, ChessMove>
    private(set) var count = 0

    init() {
        moves = InlineArray(repeating: ChessMove(from: 0, to: 0, promotion: 0, kind: .quiet))
    }

    subscript(index: Int) -> ChessMove { moves[index] }

    mutating func append(_ move: ChessMove) {
        guard count < 256 else { return }
        moves[count] = move
        count += 1
    }

    mutating func retain(where isIncluded: (ChessMove) -> Bool) {
        var kept = 0
        for index in 0 ..< count where isIncluded(moves[index]) {
            moves[kept] = moves[index]
            kept += 1
        }
        count = kept
    }
}

public struct Chess: TaskEnvironment {
    public static let spec = EnvSpec(
        actionCount: 4672, observationLength: 71, vocabSize: 37,
        goalLength: TwoPlayerGoal.length, goalVocabSize: TwoPlayerGoal.vocabSize, isTwoPlayer: true)
    public static let drawAfterHalfmoves = 100
    public static let drawAfterRepetitions = 3

    public internal(set) var board: InlineArray<64, UInt8>
    public internal(set) var castling: UInt8
    public internal(set) var enPassantSquare: Int8
    public internal(set) var halfmoveClock: UInt8
    public internal(set) var whiteToMove: Bool
    public internal(set) var outcome: EnvOutcome = .ongoing
    public internal(set) var isChess960: Bool
    public internal(set) var castlingFiles: InlineArray<4, UInt8>
    var history: InlineArray<101, UInt64>
    var historyCount = 0

    struct InitOptions {
        var whiteToMove: Bool = true
        var ready: Bool = true
        var isChess960: Bool = false
        var castlingFiles: InlineArray<4, UInt8> = [7, 0, 7, 0]
    }

    public init() {
        let backRank: [UInt8] = [4, 2, 3, 5, 6, 3, 2, 4]
        var squares = InlineArray<64, UInt8>(repeating: 0)
        for file in 0 ..< 8 {
            squares[file] = backRank[file]
            squares[8 + file] = ChessPiece.pawn
            squares[48 + file] = ChessPiece.pawn + ChessPiece.opponent
            squares[56 + file] = backRank[file] + ChessPiece.opponent
        }
        self.init(
            board: squares, castling: 15, enPassantSquare: -1,
            halfmoveClock: 0, options: InitOptions())
    }

    init(
        board: InlineArray<64, UInt8>,
        castling: UInt8,
        enPassantSquare: Int8,
        halfmoveClock: UInt8,
        options: InitOptions = InitOptions()
    ) {
        self.board = board
        self.castling = castling
        self.castlingFiles = options.castlingFiles
        self.enPassantSquare = enPassantSquare
        self.halfmoveClock = halfmoveClock
        self.whiteToMove = options.whiteToMove
        self.isChess960 = options.isChess960
        history = InlineArray(repeating: 0)
        if options.ready {
            recordPosition()
            outcome = evaluateOutcome()
        }
    }

    public var repetitions: Int {
        guard historyCount > 0 else { return 0 }
        let current = history[historyCount - 1]
        var total = 0
        for index in 0 ..< historyCount where history[index] == current { total += 1 }
        return total
    }

    public var legalMask: ActionMask {
        var mask = ActionMask()
        guard outcome == .ongoing else { return mask }
        let moves = legalMoves()
        for index in 0 ..< moves.count { mask.insert(moves[index].action) }
        return mask
    }

    public func goalTokens(solverToMove: Bool) -> [UInt8] {
        TwoPlayerGoal.tokens(solverToMove: solverToMove)
    }

    public func writeObservation(into tokens: inout [UInt8], at offset: Int) {
        for square in 0 ..< 64 { tokens[offset + square] = board[square] }
        for bit in 0 ..< 4 { tokens[offset + 64 + bit] = 13 + ((castling >> UInt8(bit)) & 1) }
        tokens[offset + 68] = enPassantSquare < 0 ? 15 : 16 + UInt8(enPassantSquare % 8)
        tokens[offset + 69] = 24 + min(halfmoveClock / 10, 9)
        tokens[offset + 70] = 34 + UInt8(min(max(repetitions, 1), 3) - 1)
    }

    public mutating func step(_ action: Int) throws(EnvError) -> StepResult {
        guard outcome == .ongoing else { throw .episodeOver }
        let moves = legalMoves()
        for index in 0 ..< moves.count where moves[index].action == action {
            play(moves[index])
            outcome = evaluateOutcome()
            return StepResult(outcome: outcome, sideToMoveChanged: true)
        }
        throw .illegalAction(action)
    }

    public func perft(_ depth: Int) -> Int {
        let moves = legalMoves()
        guard depth > 1 else { return depth == 1 ? moves.count : 1 }
        var total = 0
        for index in 0 ..< moves.count {
            var next = self
            next.play(moves[index])
            total += next.perft(depth - 1)
        }
        return total
    }
}
