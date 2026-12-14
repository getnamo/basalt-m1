extension Chess {
    static func isOpponent(_ piece: UInt8) -> Bool { piece > ChessPiece.opponent }

    static func isOwn(_ piece: UInt8) -> Bool { piece != 0 && piece <= ChessPiece.opponent }

    static func isAttacked(_ square: Int, in board: borrowing InlineArray<64, UInt8>) -> Bool {
        let file = square % 8
        if square < 56 {
            if file > 0, board[square + 7] == ChessPiece.pawn + ChessPiece.opponent { return true }
            if file < 7, board[square + 9] == ChessPiece.pawn + ChessPiece.opponent { return true }
        }
        for offset in ChessGeometry.knightOffsets {
            if let target = ChessGeometry.square(square, offset), board[target] == ChessPiece.knight + ChessPiece.opponent {
                return true
            }
        }
        for (index, direction) in ChessGeometry.directions.enumerated()
        where isAttackedAlong(direction, diagonal: index % 2 == 1, from: square, in: board) {
            return true
        }
        return false
    }

    private static func isAttackedAlong(
        _ direction: ChessGeometry.Offset, diagonal: Bool, from square: Int, in board: borrowing InlineArray<64, UInt8>
    ) -> Bool {
        let slider = (diagonal ? ChessPiece.bishop : ChessPiece.rook) + ChessPiece.opponent
        for distance in 1 ..< 8 {
            guard let target = ChessGeometry.square(square, direction, times: distance) else { return false }
            let piece = board[target]
            guard piece != 0 else { continue }
            if piece == slider || piece == ChessPiece.queen + ChessPiece.opponent { return true }
            return distance == 1 && piece == ChessPiece.king + ChessPiece.opponent
        }
        return false
    }

    static func apply(_ move: ChessMove, to board: inout InlineArray<64, UInt8>) {
        let from = Int(move.from)
        let to = Int(move.to)
        let piece = board[from]
        board[from] = 0
        switch move.kind {
        case .enPassant:
            board[to - 8] = 0
            board[to] = piece
        case .castleKingSide:
            board[to] = 0
            board[6] = ChessPiece.king
            board[5] = ChessPiece.rook
        case .castleQueenSide:
            board[to] = 0
            board[2] = ChessPiece.king
            board[3] = ChessPiece.rook
        case .quiet, .doublePush:
            board[to] = move.promotion != 0 ? move.promotion : piece
        }
    }

    var kingSquare: Int {
        for square in 0 ..< 64 where board[square] == ChessPiece.king { return square }
        return -1
    }

    var isInCheck: Bool {
        let king = kingSquare
        return king >= 0 && Self.isAttacked(king, in: board)
    }

    public var isChecked: Bool { isInCheck }
}
