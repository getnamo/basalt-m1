public struct ChessSquareChange: Sendable, Equatable {
    public let square: Int
    public let piece: UInt8

    public init(square: Int, piece: UInt8) {
        self.square = square
        self.piece = piece
    }
}

public struct ChessBoardDelta: Sendable, Equatable {
    public let removals: [ChessSquareChange]
    public let additions: [ChessSquareChange]

    public init(removals: [ChessSquareChange], additions: [ChessSquareChange]) {
        self.removals = removals
        self.additions = additions
    }
}

extension Chess {
    public func boardDelta(forAction action: Int) -> ChessBoardDelta? {
        let moves = legalMoves()
        for index in 0 ..< moves.count where moves[index].action == action {
            return delta(for: moves[index])
        }
        return nil
    }

    private func delta(for move: ChessMove) -> ChessBoardDelta {
        let from = Int(move.from)
        let to = Int(move.to)
        let moving = board[from]
        var removals = [ChessSquareChange(square: absoluteSquare(from), piece: absolutePiece(moving))]
        var additions: [ChessSquareChange] = []
        switch move.kind {
        case .enPassant:
            let capSq = to - 8
            removals.append(ChessSquareChange(square: absoluteSquare(capSq), piece: absolutePiece(board[capSq])))
            additions.append(ChessSquareChange(square: absoluteSquare(to), piece: absolutePiece(moving)))
        case .castleKingSide, .castleQueenSide:
            let kingDest = move.kind == .castleKingSide ? 6 : 2
            let rookDest = move.kind == .castleKingSide ? 5 : 3
            removals.append(ChessSquareChange(square: absoluteSquare(to), piece: absolutePiece(ChessPiece.rook)))
            additions.append(ChessSquareChange(square: absoluteSquare(kingDest), piece: absolutePiece(ChessPiece.king)))
            additions.append(ChessSquareChange(square: absoluteSquare(rookDest), piece: absolutePiece(ChessPiece.rook)))
        case .quiet, .doublePush:
            if board[to] != 0 {
                removals.append(ChessSquareChange(square: absoluteSquare(to), piece: absolutePiece(board[to])))
            }
            let landed = move.promotion != 0 ? move.promotion : moving
            additions.append(ChessSquareChange(square: absoluteSquare(to), piece: absolutePiece(landed)))
        }
        return ChessBoardDelta(removals: removals, additions: additions)
    }

    private func absoluteSquare(_ square: Int) -> Int {
        whiteToMove ? square : (square ^ 56)
    }

    private func absolutePiece(_ rawPiece: UInt8) -> UInt8 {
        whiteToMove ? rawPiece : Self.recolored(rawPiece)
    }
}
