enum CheckersGeometry {
    static let steps: [Int8] = table(distance: 1)
    static let jumps: [Int8] = table(distance: 2)

    static func table(distance: Int) -> [Int8] {
        var targets: [Int8] = []
        for square in 0 ..< 32 {
            for direction in 0 ..< 4 {
                targets.append(target(square, direction, distance))
            }
        }
        return targets
    }

    static func target(_ square: Int, _ direction: Int, _ distance: Int) -> Int8 {
        let row = square / 4
        let file = 2 * (square % 4) + row % 2
        let targetRow = row + (direction < 2 ? distance : -distance)
        let targetFile = file + (direction % 2 == 0 ? -distance : distance)
        guard (0 ..< 8).contains(targetRow), (0 ..< 8).contains(targetFile) else { return -1 }
        return Int8(targetRow * 4 + targetFile / 2)
    }

    static func reversed(_ bits: UInt32) -> UInt32 {
        var value = bits
        value = (value >> 1) & 0x5555_5555 | (value & 0x5555_5555) << 1
        value = (value >> 2) & 0x3333_3333 | (value & 0x3333_3333) << 2
        value = (value >> 4) & 0x0F0F_0F0F | (value & 0x0F0F_0F0F) << 4
        return value.byteSwapped
    }
}

public struct CheckersKey: Hashable, Sendable {
    public let ownMen: UInt32
    public let ownKings: UInt32
    public let opponentMen: UInt32
    public let opponentKings: UInt32
}

public struct Checkers: TaskEnvironment {
    public static let spec = EnvSpec(
        actionCount: 128, observationLength: 35, vocabSize: 50,
        goalLength: TwoPlayerGoal.length, goalVocabSize: TwoPlayerGoal.vocabSize, isTwoPlayer: true)
    public static let drawAfterQuietPlies = 80
    public static let drawAfterRepetitions = 3

    public private(set) var ownMen: UInt32
    public private(set) var ownKings: UInt32
    public private(set) var opponentMen: UInt32
    public private(set) var opponentKings: UInt32
    public private(set) var activeJumpSquare: Int8 = -1
    public private(set) var firstPlayerToMove = true
    public private(set) var quietPlies: UInt8 = 0
    public private(set) var outcome: EnvOutcome = .ongoing
    var history = InlineArray<81, UInt64>(repeating: 0)
    var historyCount = 0

    public init() {
        self.init(ownMen: 0x0000_0FFF, ownKings: 0, opponentMen: 0xFFF0_0000, opponentKings: 0)
    }

    public init(ownMen: UInt32, ownKings: UInt32, opponentMen: UInt32, opponentKings: UInt32) {
        self.init(ownMen: ownMen, ownKings: ownKings, opponentMen: opponentMen, opponentKings: opponentKings, firstPlayerToMove: true)
    }

    init(ownMen: UInt32, ownKings: UInt32, opponentMen: UInt32, opponentKings: UInt32, firstPlayerToMove: Bool) {
        self.ownMen = ownMen
        self.ownKings = ownKings
        self.opponentMen = opponentMen
        self.opponentKings = opponentKings
        self.firstPlayerToMove = firstPlayerToMove
        if movesMask().isEmpty { outcome = .sideToMoveLost }
        recordPosition()
    }

    public var key: CheckersKey {
        CheckersKey(ownMen: ownMen, ownKings: ownKings, opponentMen: opponentMen, opponentKings: opponentKings)
    }

    public var repetitions: Int {
        guard historyCount > 0 else { return 0 }
        var total = 0
        for index in 0 ..< historyCount where history[index] == history[historyCount - 1] { total += 1 }
        return total
    }

    public var legalMask: ActionMask {
        outcome == .ongoing ? movesMask() : ActionMask()
    }

    public func goalTokens(solverToMove: Bool) -> [UInt8] {
        TwoPlayerGoal.tokens(solverToMove: solverToMove)
    }

    public func writeObservation(into tokens: inout [UInt8], at offset: Int) {
        for square in 0 ..< 32 {
            let bit: UInt32 = 1 << UInt32(square)
            var token: UInt8 = 0
            if ownMen & bit != 0 { token = 1 }
            if ownKings & bit != 0 { token = 2 }
            if opponentMen & bit != 0 { token = 3 }
            if opponentKings & bit != 0 { token = 4 }
            tokens[offset + square] = token
        }
        tokens[offset + 32] = UInt8(5 + (activeJumpSquare >= 0 ? Int(activeJumpSquare) : 32))
        tokens[offset + 33] = UInt8(38 + min(Int(quietPlies) / 10, 8))
        tokens[offset + 34] = UInt8(47 + min(max(repetitions, 1), 3) - 1)
    }

    public mutating func step(_ action: Int) throws(EnvError) -> StepResult {
        guard outcome == .ongoing else { throw .episodeOver }
        guard movesMask().contains(action) else { throw .illegalAction(action) }
        let square = action / 4
        let direction = action % 4
        let turnEnded = canJump(square, direction) ? jump(square, direction) : slide(square, direction)
        guard turnEnded else { return StepResult(outcome: .ongoing, sideToMoveChanged: false) }
        passTurn()
        return StepResult(outcome: outcome, sideToMoveChanged: true)
    }

    public func isTactical(_ action: Int) -> Bool {
        guard action >= 0, action < 128 else { return false }
        let square = action / 4
        let direction = action % 4
        let bit: UInt32 = 1 << UInt32(square)
        guard (ownMen | ownKings) & bit != 0, directions(from: square).contains(direction) else { return false }
        if canJump(square, direction) { return true }
        let target = CheckersGeometry.steps[square * 4 + direction]
        return target >= 0 && ownMen & bit != 0 && target / 4 == 7 && occupied & (1 << UInt32(target)) == 0
    }

    public func perft(_ depth: Int) -> Int {
        guard depth > 0 else { return 1 }
        var total = 0
        legalMask.forEach { action in
            var next = self
            guard let result = try? next.step(action) else { return }
            total += next.perft(result.sideToMoveChanged ? depth - 1 : depth)
        }
        return total
    }
}

extension Checkers {
    private var occupied: UInt32 { ownMen | ownKings | opponentMen | opponentKings }

    private func directions(from square: Int) -> Range<Int> {
        ownKings & (1 << UInt32(square)) != 0 ? 0 ..< 4 : 0 ..< 2
    }

    func canJump(_ square: Int, _ direction: Int) -> Bool {
        let landing = CheckersGeometry.jumps[square * 4 + direction]
        guard landing >= 0 else { return false }
        let over = CheckersGeometry.steps[square * 4 + direction]
        return (opponentMen | opponentKings) & (1 << UInt32(over)) != 0 && occupied & (1 << UInt32(landing)) == 0
    }

    private func addJumps(from square: Int, to mask: inout ActionMask) {
        for direction in directions(from: square) where canJump(square, direction) {
            mask.insert(square * 4 + direction)
        }
    }

    private func movesMask() -> ActionMask {
        var mask = ActionMask()
        if activeJumpSquare >= 0 {
            addJumps(from: Int(activeJumpSquare), to: &mask)
            return mask
        }
        let own = ownMen | ownKings
        for square in 0 ..< 32 where own & (1 << UInt32(square)) != 0 {
            addJumps(from: square, to: &mask)
        }
        guard mask.isEmpty else { return mask }
        for square in 0 ..< 32 where own & (1 << UInt32(square)) != 0 {
            for direction in directions(from: square) {
                let target = CheckersGeometry.steps[square * 4 + direction]
                if target >= 0, occupied & (1 << UInt32(target)) == 0 { mask.insert(square * 4 + direction) }
            }
        }
        return mask
    }

    private mutating func relocate(from square: Int, to target: Int) -> Bool {
        let from: UInt32 = 1 << UInt32(square)
        let to: UInt32 = 1 << UInt32(target)
        guard ownMen & from != 0 else {
            ownKings = ownKings & ~from | to
            return false
        }
        ownMen &= ~from
        guard target / 4 == 7 else {
            ownMen |= to
            return false
        }
        ownKings |= to
        return true
    }

    private mutating func slide(_ square: Int, _ direction: Int) -> Bool {
        let wasKing = ownKings & (1 << UInt32(square)) != 0
        _ = relocate(from: square, to: Int(CheckersGeometry.steps[square * 4 + direction]))
        quietPlies = wasKing ? quietPlies + 1 : 0
        return true
    }

    private mutating func jump(_ square: Int, _ direction: Int) -> Bool {
        let captured: UInt32 = ~(1 << UInt32(CheckersGeometry.steps[square * 4 + direction]))
        let landing = Int(CheckersGeometry.jumps[square * 4 + direction])
        opponentMen &= captured
        opponentKings &= captured
        quietPlies = 0
        let crowned = relocate(from: square, to: landing)
        var continuation = ActionMask()
        if !crowned { addJumps(from: landing, to: &continuation) }
        activeJumpSquare = continuation.isEmpty ? -1 : Int8(landing)
        return continuation.isEmpty
    }

    private mutating func passTurn() {
        let men = CheckersGeometry.reversed(ownMen)
        let kings = CheckersGeometry.reversed(ownKings)
        ownMen = CheckersGeometry.reversed(opponentMen)
        ownKings = CheckersGeometry.reversed(opponentKings)
        opponentMen = men
        opponentKings = kings
        firstPlayerToMove.toggle()
        activeJumpSquare = -1
        if quietPlies == 0 { historyCount = 0 }
        recordPosition()
        if movesMask().isEmpty {
            outcome = .sideToMoveLost
        } else if Int(quietPlies) >= Self.drawAfterQuietPlies || repetitions >= Self.drawAfterRepetitions {
            outcome = .draw
        }
    }

    private mutating func recordPosition() {
        guard historyCount < 81 else { return }
        var hash = UInt64(ownMen) << 32 | UInt64(opponentMen)
        hash = (hash ^ (UInt64(ownKings) << 32 | UInt64(opponentKings)) &* 0x9E37_79B9_7F4A_7C15) &* 0xBF58_476D_1CE4_E5B9
        history[historyCount] = hash ^ (hash >> 29) ^ (firstPlayerToMove ? 1 : 0)
        historyCount += 1
    }
}
