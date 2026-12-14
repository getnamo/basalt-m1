extension Checkers {
    public func pdnMove(forAction action: Int) -> String? {
        guard legalMask.contains(action) else { return nil }
        let square = action / 4
        let direction = action % 4
        let jumpSq = Int(CheckersGeometry.jumps[square * 4 + direction])
        let stepSq = Int(CheckersGeometry.steps[square * 4 + direction])
        let isJump = jumpSq >= 0 && stepSq >= 0
            && (opponentMen | opponentKings) & (1 << UInt32(stepSq)) != 0
            && ((ownMen | ownKings | opponentMen | opponentKings) & (1 << UInt32(jumpSq))) == 0
        let targetOwn = isJump ? jumpSq : stepSq
        let absFrom = firstPlayerToMove ? square : (31 - square)
        let absTo = firstPlayerToMove ? targetOwn : (31 - targetOwn)
        let sep = isJump ? "x" : "-"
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

    static func formatPDNPieces(prefix: String, men: UInt32, kings: UInt32) -> String {
        var items: [String] = []
        var squares: [(pdn: Int, isKing: Bool)] = []
        for sq in 0 ..< 32 {
            let bit: UInt32 = 1 << UInt32(sq)
            if kings & bit != 0 {
                squares.append((pdnSquare(whiteSquare: sq), true))
            } else if men & bit != 0 {
                squares.append((pdnSquare(whiteSquare: sq), false))
            }
        }
        squares.sort { $0.pdn < $1.pdn }
        for item in squares {
            items.append(item.isKing ? "K\(item.pdn)" : "\(item.pdn)")
        }
        return prefix + items.joined(separator: ",")
    }

    static func parsePDNSection(_ text: Substring, men: inout UInt32, kings: inout UInt32) throws(EnvError) {
        guard !text.isEmpty else { return }
        for token in text.split(separator: ",") {
            let isKing = token.hasPrefix("K") || token.hasPrefix("k")
            let body = isKing ? token.dropFirst() : token
            if body.contains("-") {
                let bounds = body.split(separator: "-")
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

    private static func setSquare(_ pdnSq: Int, isKing: Bool, men: inout UInt32, kings: inout UInt32) throws(EnvError) {
        guard let sq = whiteSquare(pdnSquare: pdnSq) else {
            throw .malformed("PDN square out of range 1...32: \(pdnSq)")
        }
        let bit: UInt32 = 1 << UInt32(sq)
        if isKing { kings |= bit } else { men |= bit }
    }
}
