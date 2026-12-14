extension Chess {
    public init(fen: String, isChess960: Bool? = nil) throws(EnvError) {
        let fields = fen.split(separator: " ")
        guard fields.count >= 4 else { throw .malformed("FEN needs at least 4 fields: \(fen)") }
        let squares = try Self.board(placement: fields[0])
        let parsedCastling = try ChessXFENParser.parseCastlingField(fields[2], in: squares, isChess960: isChess960)
        var enPassant: Int8 = -1
        if fields[3] != "-" {
            guard let square = Self.square(named: fields[3]) else { throw .malformed("bad en passant square: \(fields[3])") }
            enPassant = Int8(square)
        }
        let clock: UInt8
        if fields.count > 4 {
            guard let parsed = Int(fields[4]), parsed >= 0 else {
                throw .malformed("bad halfmove clock: \(fields[4])")
            }
            clock = UInt8(clamping: parsed)
        } else {
            clock = 0
        }
        guard fields[1] == "w" || fields[1] == "b" else { throw .malformed("bad side to move: \(fields[1])") }
        var position = Chess(
            board: squares,
            castling: parsedCastling.bits,
            enPassantSquare: enPassant,
            halfmoveClock: clock,
            options: InitOptions(
                whiteToMove: true, ready: false,
                isChess960: parsedCastling.isChess960, castlingFiles: parsedCastling.files))
        if fields[1] == "b" { position.flip() }
        if position.enPassantSquare >= 0 {
            let target = Int(position.enPassantSquare)
            guard target / 8 == 5,
                position.board[target] == 0,
                position.board[target + 8] == 0,
                position.board[target - 8] == ChessPiece.pawn + ChessPiece.opponent
            else {
                throw .malformed("en passant square \(fields[3]) has no pawn that just advanced two squares")
            }
            if !position.hasLegalEnPassant { position.enPassantSquare = -1 }
        }
        position.recordPosition()
        position.outcome = position.evaluateOutcome()
        self = position
    }

    static func castlingRights(_ field: Substring, in squares: borrowing InlineArray<64, UInt8>) throws(EnvError) -> UInt8 {
        if field == "-" { return 0 }
        var rights: UInt8 = 0
        for character in field {
            let bit: UInt8
            switch character {
            case "K": bit = 1
            case "Q": bit = 2
            case "k": bit = 4
            case "q": bit = 8
            default: throw .malformed("bad castling rights: \(field)")
            }
            guard rights & bit == 0 else { throw .malformed("duplicate castling right: \(field)") }
            rights |= bit
        }
        if squares[4] != ChessPiece.king { rights &= ~3 }
        if squares[7] != ChessPiece.rook { rights &= ~1 }
        if squares[0] != ChessPiece.rook { rights &= ~2 }
        if squares[60] != ChessPiece.king + ChessPiece.opponent { rights &= ~12 }
        if squares[63] != ChessPiece.rook + ChessPiece.opponent { rights &= ~4 }
        if squares[56] != ChessPiece.rook + ChessPiece.opponent { rights &= ~8 }
        return rights
    }

    static func board(placement: Substring) throws(EnvError) -> InlineArray<64, UInt8> {
        var squares = InlineArray<64, UInt8>(repeating: 0)
        let ranks = placement.split(separator: "/", omittingEmptySubsequences: false)
        guard ranks.count == 8 else { throw .malformed("FEN needs 8 ranks: \(placement)") }
        var whiteKings = 0
        var blackKings = 0
        for (row, rank) in ranks.enumerated() {
            var file = 0
            for character in rank {
                if let scalar = character.asciiValue, (49 ... 56).contains(scalar) {
                    file += Int(scalar - 48)
                    continue
                }
                guard file < 8, let piece = Self.piece(for: character) else { throw .malformed("bad FEN rank: \(rank)") }
                if piece == ChessPiece.king { whiteKings += 1 }
                if piece == ChessPiece.king + ChessPiece.opponent { blackKings += 1 }
                squares[(7 - row) * 8 + file] = piece
                file += 1
            }
            guard file == 8 else { throw .malformed("bad FEN rank: \(rank)") }
        }
        guard whiteKings == 1, blackKings == 1 else { throw .malformed("FEN needs one king per side: \(placement)") }
        return squares
    }

    static func piece(for character: Character) -> UInt8? {
        guard let index = "pnbrqk".firstIndex(of: Character(character.lowercased())) else { return nil }
        let piece = UInt8("pnbrqk".distance(from: "pnbrqk".startIndex, to: index)) + 1
        return character.isUppercase ? piece : piece + ChessPiece.opponent
    }

    static func square(named name: Substring) -> Int? {
        let scalars = Array(name.utf8)
        guard scalars.count == 2, (97 ... 104).contains(scalars[0]), (49 ... 56).contains(scalars[1]) else { return nil }
        return Int(scalars[1] - 49) * 8 + Int(scalars[0] - 97)
    }

    public func action(uci: Substring) throws(EnvError) -> Int {
        guard uci.count == 4 || uci.count == 5, let from = Self.square(named: uci.prefix(2)),
            let to = Self.square(named: uci.dropFirst(2).prefix(2))
        else { throw .malformed("bad UCI move: \(uci)") }
        var promotion: UInt8 = 0
        if uci.count == 5 {
            guard let piece = Self.piece(for: Character(uci.dropFirst(4).prefix(1).uppercased())) else {
                throw .malformed("bad UCI promotion: \(uci)")
            }
            promotion = piece
        }
        let mirror = whiteToMove ? 0 : 56
        let moves = legalMoves()
        for index in 0 ..< moves.count {
            let move = moves[index]
            let expectedTo: Int
            if !isChess960 && (move.kind == .castleKingSide || move.kind == .castleQueenSide) {
                expectedTo = move.kind == .castleKingSide ? 6 : 2
            } else {
                expectedTo = Int(move.to)
            }
            if Int(move.from) == from ^ mirror, expectedTo == to ^ mirror, move.promotion == promotion {
                return move.action
            }
        }
        throw .illegalAction(-1)
    }
}

public struct ChessPuzzle: Sendable {
    public let identifier: String
    public let start: Chess
    public let solution: [Int]
    public let mateIn: Int
    public let isChess960: Bool
    public let fischerRandomIndex: Int?

    public var distance: Int { solution.count }

    public init(csvLine: Substring, isChess960: Bool? = nil, fischerRandomIndex: Int? = nil) throws(EnvError) {
        let fields = csvLine.split(separator: ",", omittingEmptySubsequences: false)
        guard fields.count >= 8 else { throw .malformed("puzzle line needs 8 fields") }
        let themes = fields[7].split(separator: " ")
        let moves = fields[2].split(separator: " ")
        guard themes.contains(where: { $0.hasPrefix("mateIn") }) else {
            throw .malformed("puzzle \(fields[0]) has no mateIn theme")
        }
        guard moves.count >= 2, moves.count % 2 == 0 else {
            throw .malformed("puzzle \(fields[0]) has \(moves.count) moves; a mate line is one reply and an odd solution")
        }
        let theme960 = themes.contains { $0.utf8.map { $0 >= 65 && $0 <= 90 ? $0 + 32 : $0 }.elementsEqual("chess960".utf8) }
        let resolved960: Bool? = isChess960 ?? (fischerRandomIndex != nil || theme960 ? true : nil)
        var position = try Chess(fen: String(fields[1]), isChess960: resolved960)
        _ = try position.step(try position.action(uci: moves[0]))
        let begin = position
        var actions: [Int] = []
        var last = EnvOutcome.ongoing
        for move in moves.dropFirst() {
            let action = try position.action(uci: move)
            actions.append(action)
            last = try position.step(action).outcome
        }
        guard last == .sideToMoveLost else { throw .malformed("puzzle \(fields[0]) does not end in checkmate") }
        identifier = String(fields[0])
        start = begin
        solution = actions
        mateIn = moves.count / 2
        self.isChess960 = begin.isChess960
        self.fischerRandomIndex = fischerRandomIndex
    }
}
