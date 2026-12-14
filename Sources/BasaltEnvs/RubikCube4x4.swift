public struct CubeKey4x4: Hashable, Sendable {
    public let w0: UInt64
    public let w1: UInt64
    public let w2: UInt64
    public let w3: UInt64
    public let w4: UInt64
}

public struct RubikCube4x4: TaskEnvironment {
    public static let spec = EnvSpec(
        actionCount: 36, observationLength: 96, vocabSize: 6,
        goalLength: 96, goalVocabSize: 6, isTwoPlayer: false)

    public private(set) var stickers: InlineArray<96, UInt8>

    public init() {
        stickers = InlineArray { UInt8($0 / 16) }
    }

    public init(stickers: [UInt8]) throws(CubeSearchError) {
        guard stickers.count == 96 else {
            throw .invalidState("expected 96 stickers, got \(stickers.count)")
        }
        self.stickers = InlineArray { stickers[$0] }
    }

    public var isSolved: Bool {
        var seenColors: UInt8 = 0
        for face in 0 ..< 6 {
            let base = face * 16
            let color = stickers[base]
            guard color < 6 else { return false }
            let bit: UInt8 = 1 << color
            guard (seenColors & bit) == 0 else { return false }
            seenColors |= bit
            for offset in 1 ..< 16 where stickers[base + offset] != color { return false }
        }
        return true
    }

    public var outcome: EnvOutcome { isSolved ? .solved : .ongoing }

    public var legalMask: ActionMask { isSolved ? ActionMask() : ActionMask(first: 36) }

    public var key: CubeKey4x4 {
        CubeKey4x4(
            w0: pack(start: 0, count: 20),
            w1: pack(start: 20, count: 20),
            w2: pack(start: 40, count: 20),
            w3: pack(start: 60, count: 20),
            w4: pack(start: 80, count: 16))
    }

    public func writeObservation(into tokens: inout [UInt8], at offset: Int) {
        for index in 0 ..< 96 { tokens[offset + index] = stickers[index] }
    }

    public func goalTokens(solverToMove: Bool) -> [UInt8] {
        (0 ..< 96).map { UInt8($0 / 16) }
    }

    public mutating func step(_ action: Int) throws(EnvError) -> StepResult {
        guard outcome == .ongoing else { throw .episodeOver }
        guard action >= 0, action < 36 else { throw .illegalAction(action) }
        apply(action)
        return StepResult(outcome: outcome, sideToMoveChanged: false)
    }

    public mutating func apply(_ action: Int) {
        guard action >= 0, action < 36 else { return }
        let previous = stickers
        let base = action * 96
        for index in 0 ..< 96 {
            stickers[index] = previous[Int(CubeGeometry.moves4x4[base + index])]
        }
    }

    private func pack(start: Int, count: Int) -> UInt64 {
        var word: UInt64 = 0
        for i in 0 ..< count {
            word |= UInt64(stickers[start + i]) << UInt64(i * 3)
        }
        return word
    }
}

extension RubikCube4x4 {
    public static func isCanonicalRootAction(_ action: Int, after previous: Int?) -> Bool {
        isCanonical(action, after: previous)
    }

    public static func inverse(_ action: Int) -> Int {
        guard action >= 0, action < 36 else { return -1 }
        return (action / 3) * 3 + (2 - action % 3)
    }

    public static func isCanonical(_ action: Int, after previous: Int?) -> Bool {
        guard let previous else { return true }
        let axis = action / 12
        let prevAxis = previous / 12
        if axis != prevAxis { return true }
        let block = (action % 12) / 3
        let prevBlock = (previous % 12) / 3
        guard block > prevBlock else { return false }
        if prevBlock == 1 && block == 3 && (action % 3) == (previous % 3) { return false }
        return true
    }

    public static func scramble(
        depth: Int, using rng: inout some RandomNumberGenerator
    ) -> (cube: RubikCube4x4, moves: [Int]) {
        var cube = RubikCube4x4()
        guard depth > 0 else { return (cube, []) }
        var moves: [Int] = []
        moves.reserveCapacity(depth)
        while moves.count < depth {
            let action = Int.random(in: 0 ..< 36, using: &rng)
            guard isCanonical(action, after: moves.last) else { continue }
            cube.apply(action)
            moves.append(action)
        }
        return (cube, moves)
    }

    public static func solution(ofScramble moves: [Int]) -> [Int] {
        moves.reversed().map(inverse)
    }

    public static func canonicalSequenceCount(length: Int) -> Int {
        var endingAt = [Int](repeating: 1, count: 36)
        for _ in 1 ..< max(1, length) {
            endingAt = (0 ..< 36).map { action in
                (0 ..< 36).reduce(0) { $0 + (isCanonical(action, after: $1) ? endingAt[$1] : 0) }
            }
        }
        return length < 1 ? 1 : endingAt.reduce(0, +)
    }

    public static func exactDistances(maxDepth: Int) -> [CubeKey4x4: UInt8] {
        var distances: [CubeKey4x4: UInt8] = [RubikCube4x4().key: 0]
        guard maxDepth > 0 else { return distances }
        var frontier = [RubikCube4x4()]
        for depth in 0 ..< min(maxDepth, 254) {
            var next: [RubikCube4x4] = []
            for cube in frontier {
                for action in 0 ..< 36 {
                    var moved = cube
                    moved.apply(action)
                    guard !moved.isSolved else { continue }
                    let key = moved.key
                    guard distances[key] == nil else { continue }
                    distances[key] = UInt8(depth + 1)
                    next.append(moved)
                }
            }
            frontier = next
        }
        return distances
    }
}
