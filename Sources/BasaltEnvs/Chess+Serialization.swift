extension Chess {
    public var fen: String {
        formatFEN(shredder: isChess960)
    }

    public func uci(forAction action: Int) -> String? {
        let moves = legalMoves()
        let mirror = whiteToMove ? 0 : 56
        for index in 0 ..< moves.count where moves[index].action == action {
            return uciString(for: moves[index], mirror: mirror)
        }
        return nil
    }

    public var legalMovesUCI: [(action: Int, uci: String)] {
        let moves = legalMoves()
        let mirror = whiteToMove ? 0 : 56
        var result: [(action: Int, uci: String)] = []
        result.reserveCapacity(moves.count)
        for index in 0 ..< moves.count {
            let move = moves[index]
            result.append((move.action, uciString(for: move, mirror: mirror)))
        }
        return result
    }

    private func uciString(for move: ChessMove, mirror: Int) -> String {
        let targetSquare: Int
        if !isChess960 && (move.kind == .castleKingSide || move.kind == .castleQueenSide) {
            targetSquare = move.kind == .castleKingSide ? 6 : 2
        } else {
            targetSquare = Int(move.to)
        }
        var result = Self.squareName(Int(move.from) ^ mirror) + Self.squareName(targetSquare ^ mirror)
        if move.promotion > 0 {
            result.append(Self.fenCharacter(for: move.promotion, whitePerspective: false))
        }
        return result
    }

    public func boardPiece(atAbsoluteSquare square: Int) -> (kind: UInt8, isWhite: Bool)? {
        guard (0 ..< 64).contains(square) else { return nil }
        let internalSquare = whiteToMove ? square : (square ^ 56)
        let raw = board[internalSquare]
        guard raw > 0 else { return nil }
        let isOwn = raw <= ChessPiece.king
        let kind = isOwn ? raw : raw - ChessPiece.opponent
        let isWhite = whiteToMove ? isOwn : !isOwn
        return (kind, isWhite)
    }

    static func fenCharacter(for rawPiece: UInt8, whitePerspective: Bool) -> Character {
        let isOwn = rawPiece <= ChessPiece.king
        let kind = isOwn ? rawPiece : rawPiece - ChessPiece.opponent
        let isUpper = whitePerspective ? isOwn : !isOwn
        let base: Character
        switch kind {
        case ChessPiece.pawn: base = "p"
        case ChessPiece.knight: base = "n"
        case ChessPiece.bishop: base = "b"
        case ChessPiece.rook: base = "r"
        case ChessPiece.queen: base = "q"
        default: base = "k"
        }
        return isUpper ? Character(base.uppercased()) : base
    }

    public static func squareName(_ square: Int) -> String {
        let file = Character(UnicodeScalar(UInt8(97 + (square % 8))))
        let rank = Character(UnicodeScalar(UInt8(49 + (square / 8))))
        return "\(file)\(rank)"
    }

    public static func verifyMateLine(fen: String, solutionUCI: [String], isChess960: Bool? = nil) -> Int? {
        guard !solutionUCI.isEmpty, solutionUCI.count % 2 == 1 else { return nil }
        guard var position = try? Chess(fen: fen, isChess960: isChess960) else { return nil }
        var lastOutcome = EnvOutcome.ongoing
        for uci in solutionUCI {
            guard let action = try? position.action(uci: Substring(uci)),
                  let result = try? position.step(action) else { return nil }
            lastOutcome = result.outcome
        }
        guard lastOutcome == .sideToMoveLost else { return nil }
        return (solutionUCI.count + 1) / 2
    }
}

public struct VerifiedChessPuzzle: Sendable, Codable, Equatable {
    public let id: String
    public let game: String
    public let sideToMove: String
    public let mateIn: Int
    public let rating: Int
    public let fen: String
    public let solutionUCI: [String]
    public let solutionNotation: String
    public let fischerRandomIndex: Int?

    public var isChess960: Bool {
        game == "chess960" || fischerRandomIndex != nil
    }

    enum CodingKeys: String, CodingKey {
        case id, game, fen, rating
        case sideToMove = "side_to_move"
        case mateIn = "mate_in"
        case solutionUCI = "solution_uci"
        case solutionNotation = "solution_notation"
        case fischerRandomIndex = "fischer_random_index"
    }

    public init(
        id: String,
        mateIn: Int,
        rating: Int,
        fen: String,
        solutionUCI: [String],
        game: String = "chess"
    ) {
        self.id = id
        self.game = game
        self.sideToMove = "white"
        self.mateIn = mateIn
        self.rating = rating
        self.fen = fen
        self.solutionUCI = solutionUCI
        self.solutionNotation = solutionUCI.joined(separator: " ")
        self.fischerRandomIndex = nil
    }

    public init(
        id: String,
        mateIn: Int,
        rating: Int,
        fen: String,
        solutionUCI: [String],
        fischerRandomIndex: Int
    ) {
        self.id = id
        self.game = "chess960"
        self.sideToMove = "white"
        self.mateIn = mateIn
        self.rating = rating
        self.fen = fen
        self.solutionUCI = solutionUCI
        self.solutionNotation = solutionUCI.joined(separator: " ")
        self.fischerRandomIndex = fischerRandomIndex
    }
}
