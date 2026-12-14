enum ChessXFENParser {
    struct ParsedCastling {
        var bits: UInt8 = 0
        var files: InlineArray<4, UInt8> = [7, 0, 7, 0]
        var isChess960: Bool
    }

    static func parseCastlingField(
        _ field: Substring, in squares: borrowing InlineArray<64, UInt8>, isChess960: Bool?
    ) throws(EnvError) -> ParsedCastling {
        let hasFileLetters = field.contains { character in
            guard let ascii = character.asciiValue else { return false }
            return (65 ... 72).contains(ascii) || (97 ... 104).contains(ascii)
        }
        if isChess960 == false && hasFileLetters {
            throw .malformed("Shredder-FEN castling letter requires Chess960: \(field)")
        }
        let resolved960 = isChess960 ?? hasFileLetters
        if field == "-" {
            return ParsedCastling(bits: 0, files: [7, 0, 7, 0], isChess960: resolved960)
        }
        if !resolved960 {
            let bits = try Chess.castlingRights(field, in: squares)
            return ParsedCastling(bits: bits, files: [7, 0, 7, 0], isChess960: false)
        }
        return try parseChess960Castling(field, in: squares)
    }

    private static func findKingFile(
        base: Int, king: UInt8, in squares: borrowing InlineArray<64, UInt8>
    ) -> Int? {
        for file in 0 ..< 8 where squares[base + file] == king {
            return file
        }
        return nil
    }

    private static func parseChess960Castling(
        _ field: Substring, in squares: borrowing InlineArray<64, UInt8>
    ) throws(EnvError) -> ParsedCastling {
        let wKing = findKingFile(base: 0, king: ChessPiece.king, in: squares)
        let bKing = findKingFile(base: 56, king: ChessPiece.king + ChessPiece.opponent, in: squares)
        var state = ParsedCastling(isChess960: true)
        for character in field {
            switch character {
            case "K":
                let file = try findOuterRook(king: wKing, base: 0, rook: ChessPiece.rook, kingSide: true, field: field, squares: squares)
                try record(bit: 1, slot: 0, file: file, field: field, state: &state)
            case "Q":
                let file = try findOuterRook(king: wKing, base: 0, rook: ChessPiece.rook, kingSide: false, field: field, squares: squares)
                try record(bit: 2, slot: 1, file: file, field: field, state: &state)
            case "k":
                let file = try findOuterRook(king: bKing, base: 56, rook: ChessPiece.rook + ChessPiece.opponent, kingSide: true, field: field, squares: squares)
                try record(bit: 4, slot: 2, file: file, field: field, state: &state)
            case "q":
                let file = try findOuterRook(king: bKing, base: 56, rook: ChessPiece.rook + ChessPiece.opponent, kingSide: false, field: field, squares: squares)
                try record(bit: 8, slot: 3, file: file, field: field, state: &state)
            default:
                try applyShredderLetter(character, field: field, squares: squares, kings: (wKing, bKing), state: &state)
            }
        }
        return state
    }

    private static func applyShredderLetter(
        _ character: Character, field: Substring, squares: borrowing InlineArray<64, UInt8>,
        kings: (white: Int?, black: Int?), state: inout ParsedCastling
    ) throws(EnvError) {
        guard let ascii = character.asciiValue else { throw .malformed("bad castling rights: \(field)") }
        let isWhite: Bool
        let file: Int
        if (65 ... 72).contains(ascii) {
            isWhite = true
            file = Int(ascii - 65)
        } else if (97 ... 104).contains(ascii) {
            isWhite = false
            file = Int(ascii - 97)
        } else {
            throw .malformed("bad castling rights: \(field)")
        }
        let kingOpt = isWhite ? kings.white : kings.black
        let base = isWhite ? 0 : 56
        let rook = isWhite ? ChessPiece.rook : ChessPiece.rook + ChessPiece.opponent
        guard let king = kingOpt, file != king, squares[base + file] == rook else {
            throw .malformed("invalid Chess960 castling rook for '\(character)': \(field)")
        }
        let isKingSide = file > king
        let bit: UInt8 = isWhite ? (isKingSide ? 1 : 2) : (isKingSide ? 4 : 8)
        let slot = (isWhite ? 0 : 2) + (isKingSide ? 0 : 1)
        try record(bit: bit, slot: slot, file: file, field: field, state: &state)
    }

    private static func findOuterRook(
        king: Int?, base: Int, rook: UInt8, kingSide: Bool, field: Substring, squares: borrowing InlineArray<64, UInt8>
    ) throws(EnvError) -> Int {
        guard let king else { throw .malformed("castling right without back-rank king: \(field)") }
        var found: Int?
        if kingSide {
            for file in (king + 1 ..< 8).reversed() where squares[base + file] == rook {
                found = file
                break
            }
        } else {
            for file in 0 ..< king where squares[base + file] == rook {
                found = file
                break
            }
        }
        guard let found else { throw .malformed("castling right without rook: \(field)") }
        return found
    }

    private static func record(
        bit: UInt8, slot: Int, file: Int, field: Substring, state: inout ParsedCastling
    ) throws(EnvError) {
        guard state.bits & bit == 0 else { throw .malformed("duplicate castling right: \(field)") }
        state.bits |= bit
        state.files[slot] = UInt8(file)
    }
}

extension Chess {
    public var xfen: String {
        formatFEN(shredder: false)
    }

    func formatFEN(shredder: Bool) -> String {
        let mirror = whiteToMove ? 0 : 56
        var rows: [String] = []
        rows.reserveCapacity(8)
        for rank in stride(from: 7, through: 0, by: -1) {
            rows.append(formatFENRank(rank: rank, mirror: mirror))
        }
        let side = whiteToMove ? "w" : "b"
        let rights = formatCastlingRights(shredder: shredder)
        let ep = enPassantSquare >= 0 ? Self.squareName(Int(enPassantSquare) ^ mirror) : "-"
        return "\(rows.joined(separator: "/")) \(side) \(rights) \(ep) \(halfmoveClock) 1"
    }

    private func formatFENRank(rank: Int, mirror: Int) -> String {
        var line = ""
        var empty = 0
        for file in 0 ..< 8 {
            let piece = board[(rank * 8 + file) ^ mirror]
            if piece == 0 {
                empty += 1
                continue
            }
            if empty > 0 {
                line += String(empty)
                empty = 0
            }
            line.append(Self.fenCharacter(for: piece, whitePerspective: whiteToMove))
        }
        if empty > 0 { line += String(empty) }
        return line
    }

    private func formatCastlingRights(shredder: Bool) -> String {
        let specs: [(bit: UInt8, fileSlot: Int, isWhiteSide: Bool, kingSide: Bool)] = [
            (whiteToMove ? 1 : 4, whiteToMove ? 0 : 2, true, true),
            (whiteToMove ? 2 : 8, whiteToMove ? 1 : 3, true, false),
            (whiteToMove ? 4 : 1, whiteToMove ? 2 : 0, false, true),
            (whiteToMove ? 8 : 2, whiteToMove ? 3 : 1, false, false),
        ]
        var text = ""
        for spec in specs where (castling & spec.bit) != 0 {
            text.append(formatSingleCastlingToken(spec: spec, shredder: shredder))
        }
        return text.isEmpty ? "-" : text
    }

    private func formatSingleCastlingToken(
        spec: (bit: UInt8, fileSlot: Int, isWhiteSide: Bool, kingSide: Bool), shredder: Bool
    ) -> Character {
        let file = castlingFiles[spec.fileSlot]
        let isOwnSide = spec.isWhiteSide == whiteToMove
        let base = isOwnSide ? 0 : 56
        let rook = isOwnSide ? ChessPiece.rook : ChessPiece.rook + ChessPiece.opponent
        let useStandard = !isChess960 || (!shredder && isOutermostRook(file: Int(file), base: base, rook: rook, kingSide: spec.kingSide))
        if useStandard {
            return spec.kingSide ? (spec.isWhiteSide ? "K" : "k") : (spec.isWhiteSide ? "Q" : "q")
        }
        let scalarBase: UInt8 = spec.isWhiteSide ? 65 : 97
        return Character(UnicodeScalar(scalarBase + min(7, file)))
    }

    private func isOutermostRook(file: Int, base: Int, rook: UInt8, kingSide: Bool) -> Bool {
        if kingSide {
            return !(file + 1 ..< 8).contains { board[base + $0] == rook }
        }
        return !(0 ..< file).contains { board[base + $0] == rook }
    }
}
