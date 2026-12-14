extension Draughts100 {
    public func pdnMove(forAction action: Int) -> String? {
        guard legalMask.contains(action) else { return nil }
        let from = Int(Draughts100Geometry.fromSquare[action])
        let to = Int(Draughts100Geometry.toSquare[action])
        let isCapture = (Draughts100Geometry.betweenMask[action] & (opponentMen | opponentKings)) != 0
        let absFrom = firstPlayerToMove ? from : (49 - from)
        let absTo = firstPlayerToMove ? to : (49 - to)
        let sep = isCapture ? "x" : "-"
        return "\(Self.pdnSquare(whiteSquare: absFrom))\(sep)\(Self.pdnSquare(whiteSquare: absTo))"
    }

    public var legalMovesPDN: [(action: Int, notation: String)] {
        var moves: [(action: Int, notation: String)] = []
        legalMask.forEach { action in
            if let text = pdnMove(forAction: action) {
                moves.append((action, text))
            }
        }
        return moves
    }

    public func action(pdnHop: Substring) throws(EnvError) -> Int {
        for (action, text) in legalMovesPDN where Substring(text) == pdnHop {
            return action
        }
        throw .illegalAction(-1)
    }

    static func sortedPDNSquares(men: UInt64, kings: UInt64) -> [(pdn: Int, isKing: Bool)] {
        var squares: [(pdn: Int, isKing: Bool)] = []
        for sq in 0 ..< 50 {
            let bit = UInt64(1) << UInt64(sq)
            if kings & bit != 0 {
                squares.append((pdnSquare(whiteSquare: sq), true))
            } else if men & bit != 0 {
                squares.append((pdnSquare(whiteSquare: sq), false))
            }
        }
        squares.sort { $0.pdn < $1.pdn }
        return squares
    }

    static func formatPDNPieces(prefix: String, men: UInt64, kings: UInt64) -> String {
        let squares = sortedPDNSquares(men: men, kings: kings)
        let items = squares.map { $0.isKing ? "K\($0.pdn)" : "\($0.pdn)" }
        return prefix + items.joined(separator: ",")
    }

    static func formatCompactPDNPieces(prefix: String, men: UInt64, kings: UInt64) -> String {
        let squares = sortedPDNSquares(men: men, kings: kings)
        guard let first = squares.first else { return prefix }
        var items: [String] = []
        var runStart = first.pdn
        var runEnd = first.pdn
        var runKing = first.isKing
        for item in squares.dropFirst() {
            if item.isKing == runKing && item.pdn == runEnd + 1 {
                runEnd = item.pdn
            } else {
                items.append(formatRun(start: runStart, end: runEnd, isKing: runKing))
                runStart = item.pdn
                runEnd = item.pdn
                runKing = item.isKing
            }
        }
        items.append(formatRun(start: runStart, end: runEnd, isKing: runKing))
        return prefix + items.joined(separator: ",")
    }

    private static func formatRun(start: Int, end: Int, isKing: Bool) -> String {
        let lead = isKing ? "K" : ""
        return start == end ? "\(lead)\(start)" : "\(lead)\(start)-\(end)"
    }

    static func parsePDNSection(_ text: Substring, men: inout UInt64, kings: inout UInt64) throws(EnvError) {
        guard !text.isEmpty else { return }
        for token in text.split(separator: ",", omittingEmptySubsequences: false) {
            let isKing = token.hasPrefix("K") || token.hasPrefix("k")
            let body = isKing ? token.dropFirst() : token
            if body.contains("-") {
                let bounds = body.split(separator: "-", omittingEmptySubsequences: false)
                guard bounds.count == 2, let lo = Int(bounds[0]), let hi = Int(bounds[1]), lo <= hi else {
                    throw .malformed("bad PDN square range: \(token)")
                }
                for pdnSq in lo ... hi {
                    try setSquare(pdnSq, isKing: isKing, men: &men, kings: &kings)
                }
            } else if let pdnSq = Int(body) {
                try setSquare(pdnSq, isKing: isKing, men: &men, kings: &kings)
            } else {
                throw .malformed("bad PDN token: \(token)")
            }
        }
    }

    private static func setSquare(_ pdnSq: Int, isKing: Bool, men: inout UInt64, kings: inout UInt64) throws(EnvError) {
        guard let sq = whiteSquare(pdnSquare: pdnSq) else {
            throw .malformed("PDN square out of range 1...50: \(pdnSq)")
        }
        let bit = UInt64(1) << UInt64(sq)
        guard ((men | kings) & bit) == 0 else {
            throw .malformed("duplicate PDN square: \(pdnSq)")
        }
        if isKing { kings |= bit } else { men |= bit }
    }
}
