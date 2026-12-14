extension Chess {
    private func isSafe(_ move: ChessMove, king: Int) -> Bool {
        var next = board
        Self.apply(move, to: &next)
        let kingAfter: Int
        switch move.kind {
        case .castleKingSide: kingAfter = 6
        case .castleQueenSide: kingAfter = 2
        default: kingAfter = Int(move.from) == king ? Int(move.to) : king
        }
        return kingAfter >= 0 && !Self.isAttacked(kingAfter, in: next)
    }

    func legalMoves() -> ChessMoveList {
        var moves = pseudoMoves()
        let king = kingSquare
        moves.retain { isSafe($0, king: king) }
        return moves
    }

    var hasLegalEnPassant: Bool {
        let target = Int(enPassantSquare)
        guard target / 8 == 5, target < 64 else { return false }
        let king = kingSquare
        let file = target % 8
        if file > 0, board[target - 9] == ChessPiece.pawn,
            isSafe(ChessMove(from: UInt8(target - 9), to: UInt8(target), promotion: 0, kind: .enPassant), king: king)
        {
            return true
        }
        if file < 7, board[target - 7] == ChessPiece.pawn,
            isSafe(ChessMove(from: UInt8(target - 7), to: UInt8(target), promotion: 0, kind: .enPassant), king: king)
        {
            return true
        }
        return false
    }

    var hasLegalMove: Bool {
        let moves = pseudoMoves()
        let king = kingSquare
        for index in 0 ..< moves.count where isSafe(moves[index], king: king) { return true }
        return false
    }

    func pseudoMoves() -> ChessMoveList {
        var moves = ChessMoveList()
        for square in 0 ..< 64 {
            switch board[square] {
            case ChessPiece.pawn: addPawnMoves(from: square, to: &moves)
            case ChessPiece.knight: addLeaps(ChessGeometry.knightOffsets, from: square, to: &moves)
            case ChessPiece.bishop: addSlides(from: square, diagonal: true, straight: false, to: &moves)
            case ChessPiece.rook: addSlides(from: square, diagonal: false, straight: true, to: &moves)
            case ChessPiece.queen: addSlides(from: square, diagonal: true, straight: true, to: &moves)
            case ChessPiece.king:
                addLeaps(ChessGeometry.directions, from: square, to: &moves)
                addCastles(to: &moves)
            default: break
            }
        }
        return moves
    }

    private func addLeaps(_ offsets: [ChessGeometry.Offset], from square: Int, to moves: inout ChessMoveList) {
        for offset in offsets {
            guard let target = ChessGeometry.square(square, offset), !Self.isOwn(board[target]) else { continue }
            moves.append(ChessMove(from: UInt8(square), to: UInt8(target), promotion: 0, kind: .quiet))
        }
    }

    private func addSlides(from square: Int, diagonal: Bool, straight: Bool, to moves: inout ChessMoveList) {
        for (index, direction) in ChessGeometry.directions.enumerated() where index % 2 == 1 ? diagonal : straight {
            for distance in 1 ..< 8 {
                guard let target = ChessGeometry.square(square, direction, times: distance),
                    !Self.isOwn(board[target])
                else { break }
                moves.append(ChessMove(from: UInt8(square), to: UInt8(target), promotion: 0, kind: .quiet))
                if board[target] != 0 { break }
            }
        }
    }

    private func addPawnAdvance(from square: Int, to target: Int, kind: ChessMove.Kind, moves: inout ChessMoveList) {
        guard target / 8 == 7 else {
            moves.append(ChessMove(from: UInt8(square), to: UInt8(target), promotion: 0, kind: kind))
            return
        }
        for promotion in [ChessPiece.queen, ChessPiece.knight, ChessPiece.bishop, ChessPiece.rook] {
            moves.append(ChessMove(from: UInt8(square), to: UInt8(target), promotion: promotion, kind: .quiet))
        }
    }

    private func addPawnMoves(from square: Int, to moves: inout ChessMoveList) {
        let rank = square / 8
        let file = square % 8
        guard rank < 7 else { return }
        if board[square + 8] == 0 {
            addPawnAdvance(from: square, to: square + 8, kind: .quiet, moves: &moves)
            if rank == 1, board[square + 16] == 0 {
                addPawnAdvance(from: square, to: square + 16, kind: .doublePush, moves: &moves)
            }
        }
        for target in [file > 0 ? square + 7 : -1, file < 7 ? square + 9 : -1] where target >= 0 {
            if Self.isOpponent(board[target]) {
                addPawnAdvance(from: square, to: target, kind: .quiet, moves: &moves)
            } else if board[target] == 0, target == Int(enPassantSquare) {
                addPawnAdvance(from: square, to: target, kind: .enPassant, moves: &moves)
            }
        }
    }

    private func addCastles(to moves: inout ChessMoveList) {
        guard castling & 3 != 0 else { return }
        let king = kingSquare
        guard (0 ..< 8).contains(king) else { return }
        tryAddCastle(kind: .castleKingSide, kingFrom: king, to: &moves)
        tryAddCastle(kind: .castleQueenSide, kingFrom: king, to: &moves)
    }

    private func tryAddCastle(kind: ChessMove.Kind, kingFrom: Int, to moves: inout ChessMoveList) {
        let isKingSide = kind == .castleKingSide
        let bit: UInt8 = isKingSide ? 1 : 2
        let rookFrom = Int(castlingFiles[isKingSide ? 0 : 1])
        guard (castling & bit) != 0,
            isKingSide ? rookFrom > kingFrom : rookFrom < kingFrom,
            board[rookFrom] == ChessPiece.rook
        else { return }
        let kingDest = isKingSide ? 6 : 2
        let rookDest = isKingSide ? 5 : 3
        let minSq = min(min(kingFrom, kingDest), min(rookFrom, rookDest))
        let maxSq = max(max(kingFrom, kingDest), max(rookFrom, rookDest))
        for sq in minSq ... maxSq where sq != kingFrom && sq != rookFrom && board[sq] != 0 {
            return
        }
        for sq in min(kingFrom, kingDest) ... max(kingFrom, kingDest) where Self.isAttacked(sq, in: board) {
            return
        }
        moves.append(ChessMove(from: UInt8(kingFrom), to: UInt8(rookFrom), promotion: 0, kind: kind))
    }
}
