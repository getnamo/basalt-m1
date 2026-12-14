public struct Draughts100: TaskEnvironment {
    public static let spec = EnvSpec(
        actionCount: Draughts100Geometry.actionCount,
        observationLength: 53,
        vocabSize: 67,
        goalLength: TwoPlayerGoal.length,
        goalVocabSize: TwoPlayerGoal.vocabSize,
        isTwoPlayer: true
    )
    public static let drawAfterQuietPlies = 50
    public static let drawAfterRepetitions = 3

    public internal(set) var ownMen: UInt64
    public internal(set) var ownKings: UInt64
    public internal(set) var opponentMen: UInt64
    public internal(set) var opponentKings: UInt64
    public internal(set) var capturedMask: UInt64 = 0
    public internal(set) var activeCaptureSquare: Int8 = -1
    public internal(set) var firstPlayerToMove = true
    public internal(set) var quietPlies: UInt8 = 0
    public internal(set) var outcome: EnvOutcome = .ongoing
    var history = InlineArray<51, UInt64>(repeating: 0)
    var historyCount = 0

    public init() {
        self.init(
            ownMen: Draughts100Geometry.initialOwnMen,
            ownKings: 0,
            opponentMen: Draughts100Geometry.initialOpponentMen,
            opponentKings: 0
        )
    }

    public init(ownMen: UInt64, ownKings: UInt64, opponentMen: UInt64, opponentKings: UInt64) {
        self.init(
            ownMen: ownMen,
            ownKings: ownKings,
            opponentMen: opponentMen,
            opponentKings: opponentKings,
            firstPlayerToMove: true
        )
    }

    init(ownMen: UInt64, ownKings: UInt64, opponentMen: UInt64, opponentKings: UInt64, firstPlayerToMove: Bool) {
        self.ownMen = ownMen & Draughts100Geometry.boardMask
        self.ownKings = ownKings & Draughts100Geometry.boardMask
        self.opponentMen = opponentMen & Draughts100Geometry.boardMask
        self.opponentKings = opponentKings & Draughts100Geometry.boardMask
        self.firstPlayerToMove = firstPlayerToMove
        if movesMask().isEmpty { outcome = .sideToMoveLost }
        recordPosition()
    }

    public var key: Draughts100Key {
        Draughts100Key(ownMen: ownMen, ownKings: ownKings, opponentMen: opponentMen, opponentKings: opponentKings)
    }

    public var repetitions: Int {
        guard historyCount > 0 else { return 0 }
        let current = history[historyCount - 1]
        var total = 0
        for index in 0 ..< historyCount where history[index] == current { total += 1 }
        return total
    }

    public var legalMask: ActionMask {
        outcome == .ongoing ? movesMask() : ActionMask()
    }

    public func goalTokens(solverToMove: Bool) -> [UInt8] {
        TwoPlayerGoal.tokens(solverToMove: solverToMove)
    }

    public func writeObservation(into tokens: inout [UInt8], at offset: Int) {
        for square in 0 ..< 50 {
            let bit = UInt64(1) << UInt64(square)
            var token: UInt8 = 0
            if ownMen & bit != 0 {
                token = 1
            } else if ownKings & bit != 0 {
                token = 2
            } else if opponentMen & bit != 0 {
                token = (capturedMask & bit != 0) ? 5 : 3
            } else if opponentKings & bit != 0 {
                token = (capturedMask & bit != 0) ? 6 : 4
            }
            tokens[offset + square] = token
        }
        tokens[offset + 50] = UInt8(7 + (activeCaptureSquare >= 0 ? Int(activeCaptureSquare) : 50))
        tokens[offset + 51] = UInt8(58 + min(Int(quietPlies) / 10, 5))
        tokens[offset + 52] = UInt8(64 + min(max(repetitions, 1), 3) - 1)
    }

    public mutating func step(_ action: Int) throws(EnvError) -> StepResult {
        guard outcome == .ongoing else { throw .episodeOver }
        guard movesMask().contains(action) else { throw .illegalAction(action) }
        let capturedPiece = Draughts100Geometry.betweenMask[action] & (opponentMen | opponentKings)
        let turnEnded = capturedPiece != 0
            ? applyCapture(action: action, capturedPiece: capturedPiece)
            : applySlide(action: action)
        guard turnEnded else { return StepResult(outcome: .ongoing, sideToMoveChanged: false) }
        passTurn()
        return StepResult(outcome: outcome, sideToMoveChanged: true)
    }

    public func isTactical(_ action: Int) -> Bool {
        guard action >= 0, action < Draughts100Geometry.actionCount else { return false }
        let from = Int(Draughts100Geometry.fromSquare[action])
        let to = Int(Draughts100Geometry.toSquare[action])
        let fromBit = UInt64(1) << UInt64(from)
        guard (ownMen | ownKings) & fromBit != 0 else { return false }
        if (Draughts100Geometry.betweenMask[action] & (opponentMen | opponentKings)) != 0 { return true }
        return ownMen & fromBit != 0
            && to >= 45
            && Draughts100Geometry.distanceOfAction[action] == 1
            && (occupied & (UInt64(1) << UInt64(to))) == 0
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

    mutating func recordPosition() {
        guard historyCount < 51 else { return }
        var h = ownMen &* 0x9E37_79B9_7F4A_7C15
        h ^= ownKings &* 0xBF58_476D_1CE4_E5B9
        h ^= opponentMen &* 0x94D0_49BB_1331_11EB
        h ^= opponentKings &* 0xD6E8_FEB8_6659_FD93
        h ^= firstPlayerToMove ? 0xA076_1D64_78BD_642F : 0
        h = (h ^ (h >> 30)) &* 0xBF58_476D_1CE4_E5B9
        history[historyCount] = h ^ (h >> 27)
        historyCount += 1
    }
}
