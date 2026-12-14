public struct CheckersDisplayPiece: Sendable, Equatable {
    public let isWhite: Bool
    public let isKing: Bool

    public init(isWhite: Bool, isKing: Bool) {
        self.isWhite = isWhite
        self.isKing = isKing
    }
}

extension Checkers {
    public static func coordinates(pdnSquare: Int) -> (row: Int, col: Int)? {
        guard (1 ... 32).contains(pdnSquare) else { return nil }
        let zeroBased = pdnSquare - 1
        let row = zeroBased / 4
        let col = 2 * (zeroBased % 4) + ((row + 1) % 2)
        return (row, col)
    }

    public static func pdnSquare(fromCoordinates row: Int, col: Int) -> Int? {
        guard (0 ..< 8).contains(row), (0 ..< 8).contains(col), (row + col) % 2 == 1 else { return nil }
        return row * 4 + (col / 2) + 1
    }

    static func pdnSquare(whiteSquare: Int) -> Int {
        let row = whiteSquare / 4
        return (7 - row) * 4 + (whiteSquare % 4) + 1
    }

    static func whiteSquare(pdnSquare: Int) -> Int? {
        guard (1 ... 32).contains(pdnSquare) else { return nil }
        let zero = pdnSquare - 1
        let row = 7 - (zero / 4)
        return row * 4 + (zero % 4)
    }

    public func absoluteWhiteMasks() -> (whiteMen: UInt32, whiteKings: UInt32, blackMen: UInt32, blackKings: UInt32) {
        if firstPlayerToMove {
            return (ownMen, ownKings, opponentMen, opponentKings)
        }
        return (CheckersGeometry.reversed(opponentMen), CheckersGeometry.reversed(opponentKings), CheckersGeometry.reversed(ownMen), CheckersGeometry.reversed(ownKings))
    }

    public func displayPiece(atPDNSquare pdnSquare: Int) -> CheckersDisplayPiece? {
        guard let sq = Self.whiteSquare(pdnSquare: pdnSquare) else { return nil }
        let bit: UInt32 = 1 << UInt32(sq)
        let masks = absoluteWhiteMasks()
        if masks.whiteMen & bit != 0 { return CheckersDisplayPiece(isWhite: true, isKing: false) }
        if masks.whiteKings & bit != 0 { return CheckersDisplayPiece(isWhite: true, isKing: true) }
        if masks.blackMen & bit != 0 { return CheckersDisplayPiece(isWhite: false, isKing: false) }
        if masks.blackKings & bit != 0 { return CheckersDisplayPiece(isWhite: false, isKing: true) }
        return nil
    }

    public var pdn: String {
        let masks = absoluteWhiteMasks()
        let side = firstPlayerToMove ? "W" : "B"
        let whitePart = Self.formatPDNPieces(prefix: "W", men: masks.whiteMen, kings: masks.whiteKings)
        let blackPart = Self.formatPDNPieces(prefix: "B", men: masks.blackMen, kings: masks.blackKings)
        return "\(side):\(whitePart):\(blackPart)"
    }

    public init(pdn: String) throws(EnvError) {
        let parts = pdn.split(separator: ":", omittingEmptySubsequences: false)
        guard parts.count == 3 else { throw .malformed("PDN needs turn:W...:B...: \(pdn)") }
        guard parts[0] == "W" || parts[0] == "B" else { throw .malformed("bad PDN turn: \(parts[0])") }
        let isWhiteTurn = parts[0] == "W"
        var whiteMen: UInt32 = 0
        var whiteKings: UInt32 = 0
        var blackMen: UInt32 = 0
        var blackKings: UInt32 = 0
        for section in parts.dropFirst() {
            if section.hasPrefix("W") {
                try Self.parsePDNSection(section.dropFirst(), men: &whiteMen, kings: &whiteKings)
            } else if section.hasPrefix("B") {
                try Self.parsePDNSection(section.dropFirst(), men: &blackMen, kings: &blackKings)
            } else {
                throw .malformed("bad PDN side section: \(section)")
            }
        }
        guard (whiteMen | whiteKings) & (blackMen | blackKings) == 0 else {
            throw .malformed("overlapping pieces in PDN: \(pdn)")
        }
        if isWhiteTurn {
            self.init(
                ownMen: whiteMen,
                ownKings: whiteKings,
                opponentMen: blackMen,
                opponentKings: blackKings,
                firstPlayerToMove: true
            )
        } else {
            self.init(
                ownMen: CheckersGeometry.reversed(blackMen),
                ownKings: CheckersGeometry.reversed(blackKings),
                opponentMen: CheckersGeometry.reversed(whiteMen),
                opponentKings: CheckersGeometry.reversed(whiteKings),
                firstPlayerToMove: false
            )
        }
    }
}

public struct VerifiedCheckersPuzzle: Sendable, Codable, Equatable {
    public let id: String
    public let game: String
    public let sideToMove: String
    public let winInPlies: Int
    public let pdn: String
    public let solutionPDN: [String]
    public let solutionNotation: String

    enum CodingKeys: String, CodingKey {
        case id, game, pdn
        case sideToMove = "side_to_move"
        case winInPlies = "win_in_plies"
        case solutionPDN = "solution_pdn"
        case solutionNotation = "solution_notation"
    }

    public init(id: String, sideToMove: String, winInPlies: Int, pdn: String, solutionPDN: [String]) {
        self.id = id
        self.game = "checkers"
        self.sideToMove = sideToMove
        self.winInPlies = winInPlies
        self.pdn = pdn
        self.solutionPDN = solutionPDN
        self.solutionNotation = solutionPDN.joined(separator: " ")
    }

    public static func verify(pdn: String, solutionPDN: [String]) -> Bool {
        guard !solutionPDN.isEmpty, var position = try? Checkers(pdn: pdn) else { return false }
        var lastOutcome = EnvOutcome.ongoing
        for hop in solutionPDN {
            guard let action = try? position.action(pdnHop: Substring(hop)),
                  let result = try? position.step(action) else { return false }
            lastOutcome = result.outcome
        }
        return lastOutcome == .sideToMoveLost
    }
}
