extension Chess {
    private static let scharnaglKnights: [(Int, Int)] = [
        (0, 1), (0, 2), (0, 3), (0, 4),
        (1, 2), (1, 3), (1, 4),
        (2, 3), (2, 4),
        (3, 4),
    ]

    public static func scharnaglBackRank(index: Int) throws(EnvError) -> [UInt8] {
        guard (0 ..< 960).contains(index) else {
            throw .malformed("Chess960 index out of range 0...959: \(index)")
        }
        var rank = [UInt8](repeating: 0, count: 8)
        rank[(index % 4) * 2 + 1] = ChessPiece.bishop
        let n2 = index / 4
        rank[(n2 % 4) * 2] = ChessPiece.bishop

        let n3 = n2 / 4
        var empty = (0 ..< 8).filter { rank[$0] == 0 }
        rank[empty.remove(at: n3 % 6)] = ChessPiece.queen

        let (k1, k2) = scharnaglKnights[n3 / 6]
        let knight1 = empty[k1]
        let knight2 = empty[k2]
        rank[knight1] = ChessPiece.knight
        rank[knight2] = ChessPiece.knight

        let rest = empty.filter { $0 != knight1 && $0 != knight2 }
        rank[rest[0]] = ChessPiece.rook
        rank[rest[1]] = ChessPiece.king
        rank[rest[2]] = ChessPiece.rook
        return rank
    }

    public init(fischerRandomIndex: Int) throws(EnvError) {
        let backRank = try Self.scharnaglBackRank(index: fischerRandomIndex)
        guard let queenRook = backRank.firstIndex(of: ChessPiece.rook),
            let kingRook = backRank.lastIndex(of: ChessPiece.rook)
        else {
            throw .malformed("Scharnagl back rank missing rooks")
        }
        var squares = InlineArray<64, UInt8>(repeating: 0)
        for file in 0 ..< 8 {
            squares[file] = backRank[file]
            squares[8 + file] = ChessPiece.pawn
            squares[48 + file] = ChessPiece.pawn + ChessPiece.opponent
            squares[56 + file] = backRank[file] + ChessPiece.opponent
        }
        let files: InlineArray<4, UInt8> = [UInt8(kingRook), UInt8(queenRook), UInt8(kingRook), UInt8(queenRook)]
        self.init(
            board: squares, castling: 15, enPassantSquare: -1,
            halfmoveClock: 0, options: InitOptions(isChess960: true, castlingFiles: files))
    }
}
