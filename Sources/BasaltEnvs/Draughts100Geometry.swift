public struct Draughts100Key: Hashable, Sendable {
    public let ownMen: UInt64
    public let ownKings: UInt64
    public let opponentMen: UInt64
    public let opponentKings: UInt64

    public init(ownMen: UInt64, ownKings: UInt64, opponentMen: UInt64, opponentKings: UInt64) {
        self.ownMen = ownMen
        self.ownKings = ownKings
        self.opponentMen = opponentMen
        self.opponentKings = opponentKings
    }
}

public enum Draughts100Geometry {
    public static let actionCount = 570
    public static let maskWords = 9
    public static let boardMask: UInt64 = (UInt64(1) << 50) - 1
    public static let backRankMask: UInt64 = UInt64(0b11111) << 45
    public static let initialOwnMen: UInt64 = (UInt64(1) << 20) - 1
    public static let initialOpponentMen: UInt64 = ((UInt64(1) << 20) - 1) << 30

    private struct Tables: Sendable {
        var fromSquare = InlineArray<570, UInt8>(repeating: 0)
        var toSquare = InlineArray<570, UInt8>(repeating: 0)
        var directionOfAction = InlineArray<570, UInt8>(repeating: 0)
        var distanceOfAction = InlineArray<570, UInt8>(repeating: 0)
        var actionMatrix = InlineArray<2500, Int16>(repeating: -1)
        var raySquares = InlineArray<1800, Int8>(repeating: -1)
        var betweenMask = InlineArray<570, UInt64>(repeating: 0)
    }

    private static let tables = buildTables()

    public static let fromSquare: InlineArray<570, UInt8> = tables.fromSquare
    public static let toSquare: InlineArray<570, UInt8> = tables.toSquare
    public static let directionOfAction: InlineArray<570, UInt8> = tables.directionOfAction
    public static let distanceOfAction: InlineArray<570, UInt8> = tables.distanceOfAction
    public static let actionMatrix: InlineArray<2500, Int16> = tables.actionMatrix
    public static let raySquares: InlineArray<1800, Int8> = tables.raySquares
    public static let betweenMask: InlineArray<570, UInt64> = tables.betweenMask

    public static func target(_ square: Int, _ direction: Int, _ distance: Int) -> Int8 {
        guard (0 ..< 50).contains(square), (0 ..< 4).contains(direction), (1 ... 9).contains(distance) else { return -1 }
        let row = square / 5
        let col = 2 * (square % 5) + (row % 2)
        let targetRow = row + (direction < 2 ? distance : -distance)
        let targetCol = col + (direction % 2 == 0 ? -distance : distance)
        guard (0 ..< 10).contains(targetRow), (0 ..< 10).contains(targetCol) else { return -1 }
        return Int8(targetRow * 5 + targetCol / 2)
    }

    public static func action(from: Int, to: Int) -> Int {
        guard (0 ..< 50).contains(from), (0 ..< 50).contains(to) else { return -1 }
        return Int(actionMatrix[from * 50 + to])
    }

    public static func raySquare(from square: Int, direction: Int, step: Int) -> Int8 {
        raySquares[(square * 4 + direction) * 9 + step]
    }

    public static func reversed(_ bits: UInt64) -> UInt64 {
        var value = bits & boardMask
        value = ((value >> 1) & 0x5555_5555_5555_5555) | ((value & 0x5555_5555_5555_5555) << 1)
        value = ((value >> 2) & 0x3333_3333_3333_3333) | ((value & 0x3333_3333_3333_3333) << 2)
        value = ((value >> 4) & 0x0F0F_0F0F_0F0F_0F0F) | ((value & 0x0F0F_0F0F_0F0F_0F0F) << 4)
        return value.byteSwapped >> 14
    }

    private static func buildTables() -> Tables {
        var built = Tables()
        var action = 0
        for from in 0 ..< 50 {
            for direction in 0 ..< 4 {
                var between: UInt64 = 0
                for distance in 1 ... 9 {
                    let dest = target(from, direction, distance)
                    guard dest >= 0 else { break }
                    let to = Int(dest)
                    built.raySquares[(from * 4 + direction) * 9 + (distance - 1)] = dest
                    built.fromSquare[action] = UInt8(from)
                    built.toSquare[action] = UInt8(to)
                    built.directionOfAction[action] = UInt8(direction)
                    built.distanceOfAction[action] = UInt8(distance)
                    built.actionMatrix[from * 50 + to] = Int16(action)
                    built.betweenMask[action] = between
                    between |= UInt64(1) << UInt64(to)
                    action += 1
                }
            }
        }
        return built
    }
}
