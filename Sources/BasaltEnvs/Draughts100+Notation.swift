public struct Draughts100DisplayPiece: Sendable, Equatable {
    public let isWhite: Bool
    public let isKing: Bool
    public let isCapturedMidTurn: Bool

    public init(isWhite: Bool, isKing: Bool, isCapturedMidTurn: Bool = false) {
        self.isWhite = isWhite
        self.isKing = isKing
        self.isCapturedMidTurn = isCapturedMidTurn
    }
}

extension Draughts100 {
    public static func coordinates(pdnSquare: Int) -> (row: Int, col: Int)? {
        guard (1 ... 50).contains(pdnSquare) else { return nil }
        let zeroBased = pdnSquare - 1
        let row = zeroBased / 5
        let col = 2 * (zeroBased % 5) + ((row + 1) % 2)
        return (row, col)
    }

    public static func pdnSquare(fromCoordinates row: Int, col: Int) -> Int? {
        guard (0 ..< 10).contains(row), (0 ..< 10).contains(col), (row + col) % 2 == 1 else { return nil }
        return row * 5 + (col / 2) + 1
    }

    static func pdnSquare(whiteSquare: Int) -> Int {
        let row = whiteSquare / 5
        return (9 - row) * 5 + (whiteSquare % 5) + 1
    }

    static func whiteSquare(pdnSquare: Int) -> Int? {
        guard (1 ... 50).contains(pdnSquare) else { return nil }
        let zero = pdnSquare - 1
        let row = 9 - (zero / 5)
        return row * 5 + (zero % 5)
    }

    public func absoluteWhiteMasks() -> (whiteMen: UInt64, whiteKings: UInt64, blackMen: UInt64, blackKings: UInt64) {
        if firstPlayerToMove {
            return (ownMen, ownKings, opponentMen, opponentKings)
        }
        return (
            Draughts100Geometry.reversed(opponentMen),
            Draughts100Geometry.reversed(opponentKings),
            Draughts100Geometry.reversed(ownMen),
            Draughts100Geometry.reversed(ownKings)
        )
    }

    public func absoluteCapturedMask() -> UInt64 {
        firstPlayerToMove ? capturedMask : Draughts100Geometry.reversed(capturedMask)
    }

    public func displayPiece(atPDNSquare pdnSquare: Int) -> Draughts100DisplayPiece? {
        guard let sq = Self.whiteSquare(pdnSquare: pdnSquare) else { return nil }
        let bit = UInt64(1) << UInt64(sq)
        let masks = absoluteWhiteMasks()
        let captured = (absoluteCapturedMask() & bit) != 0
        if masks.whiteMen & bit != 0 { return Draughts100DisplayPiece(isWhite: true, isKing: false, isCapturedMidTurn: captured) }
        if masks.whiteKings & bit != 0 { return Draughts100DisplayPiece(isWhite: true, isKing: true, isCapturedMidTurn: captured) }
        if masks.blackMen & bit != 0 { return Draughts100DisplayPiece(isWhite: false, isKing: false, isCapturedMidTurn: captured) }
        if masks.blackKings & bit != 0 { return Draughts100DisplayPiece(isWhite: false, isKing: true, isCapturedMidTurn: captured) }
        return nil
    }

    public var pdn: String {
        let masks = absoluteWhiteMasks()
        let side = firstPlayerToMove ? "W" : "B"
        let whitePart = Self.formatPDNPieces(prefix: "W", men: masks.whiteMen, kings: masks.whiteKings)
        let blackPart = Self.formatPDNPieces(prefix: "B", men: masks.blackMen, kings: masks.blackKings)
        return "\(side):\(whitePart):\(blackPart)"
    }

    public var compactFEN: String {
        let masks = absoluteWhiteMasks()
        let side = firstPlayerToMove ? "W" : "B"
        let whitePart = Self.formatCompactPDNPieces(prefix: "W", men: masks.whiteMen, kings: masks.whiteKings)
        let blackPart = Self.formatCompactPDNPieces(prefix: "B", men: masks.blackMen, kings: masks.blackKings)
        return "\(side):\(whitePart):\(blackPart)"
    }

    public init(pdn: String) throws(EnvError) {
        let parts = pdn.split(separator: ":", omittingEmptySubsequences: false)
        guard parts.count == 3 else { throw .malformed("PDN needs turn:W...:B...: \(pdn)") }
        guard parts[0] == "W" || parts[0] == "B" else { throw .malformed("bad PDN turn: \(parts[0])") }
        let isWhiteTurn = parts[0] == "W"
        var whiteMen: UInt64 = 0
        var whiteKings: UInt64 = 0
        var blackMen: UInt64 = 0
        var blackKings: UInt64 = 0
        var sawWhite = false
        var sawBlack = false
        for section in parts.dropFirst() {
            if section.hasPrefix("W") {
                guard !sawWhite else { throw .malformed("duplicate W section in PDN: \(pdn)") }
                sawWhite = true
                try Self.parsePDNSection(section.dropFirst(), men: &whiteMen, kings: &whiteKings)
            } else if section.hasPrefix("B") {
                guard !sawBlack else { throw .malformed("duplicate B section in PDN: \(pdn)") }
                sawBlack = true
                try Self.parsePDNSection(section.dropFirst(), men: &blackMen, kings: &blackKings)
            } else {
                throw .malformed("bad PDN side section: \(section)")
            }
        }
        guard (whiteMen | whiteKings) & (blackMen | blackKings) == 0 else {
            throw .malformed("overlapping pieces in PDN: \(pdn)")
        }
        guard (whiteMen | whiteKings | blackMen | blackKings) != 0 else {
            throw .malformed("empty board in PDN: \(pdn)")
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
                ownMen: Draughts100Geometry.reversed(blackMen),
                ownKings: Draughts100Geometry.reversed(blackKings),
                opponentMen: Draughts100Geometry.reversed(whiteMen),
                opponentKings: Draughts100Geometry.reversed(whiteKings),
                firstPlayerToMove: false
            )
        }
    }
}

public struct VerifiedDraughts100Puzzle: Sendable, Codable, Equatable {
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
        self.game = "draughts100"
        self.sideToMove = sideToMove
        self.winInPlies = winInPlies
        self.pdn = pdn
        self.solutionPDN = solutionPDN
        self.solutionNotation = solutionPDN.joined(separator: " ")
    }

    public static func verify(pdn: String, solutionPDN: [String]) -> Bool {
        guard !solutionPDN.isEmpty, var position = try? Draughts100(pdn: pdn) else { return false }
        var lastOutcome = EnvOutcome.ongoing
        for hop in solutionPDN {
            guard let action = try? position.action(pdnHop: Substring(hop)),
                  let result = try? position.step(action) else { return false }
            lastOutcome = result.outcome
        }
        return lastOutcome == .sideToMoveLost
    }
}
