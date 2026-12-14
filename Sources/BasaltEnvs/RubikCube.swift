public struct CubeKey: Hashable, Sendable {
    public let low: UInt64
    public let middle: UInt64
    public let high: UInt64
}

public struct RubikCube: TaskEnvironment {
    public static let spec = EnvSpec(
        actionCount: 18, observationLength: 48, vocabSize: 6,
        goalLength: 48, goalVocabSize: 6, isTwoPlayer: false)

    public private(set) var stickers: InlineArray<48, UInt8>

    public init() {
        stickers = InlineArray { UInt8($0 / 8) }
    }

    public init(stickers: [UInt8]) throws(CubeSearchError) {
        guard stickers.count == 48 else {
            throw .invalidState("expected 48 stickers, got \(stickers.count)")
        }
        self.stickers = InlineArray { stickers[$0] }
    }

    public var isSolved: Bool {
        for index in 0 ..< 48 where stickers[index] != UInt8(index / 8) { return false }
        return true
    }

    public var outcome: EnvOutcome { isSolved ? .solved : .ongoing }

    public var legalMask: ActionMask { isSolved ? ActionMask() : ActionMask(first: 18) }

    public var key: CubeKey {
        var low: UInt64 = 0
        var middle: UInt64 = 0
        var high: UInt64 = 0
        for index in 0 ..< 16 { low |= UInt64(stickers[index]) << UInt64(index * 3) }
        for index in 0 ..< 16 { middle |= UInt64(stickers[index + 16]) << UInt64(index * 3) }
        for index in 0 ..< 16 { high |= UInt64(stickers[index + 32]) << UInt64(index * 3) }
        return CubeKey(low: low, middle: middle, high: high)
    }

    public func writeObservation(into tokens: inout [UInt8], at offset: Int) {
        for index in 0 ..< 48 { tokens[offset + index] = stickers[index] }
    }

    public func goalTokens(solverToMove: Bool) -> [UInt8] {
        (0 ..< 48).map { UInt8($0 / 8) }
    }

    public mutating func step(_ action: Int) throws(EnvError) -> StepResult {
        guard outcome == .ongoing else { throw .episodeOver }
        guard action >= 0, action < 18 else { throw .illegalAction(action) }
        apply(action)
        return StepResult(outcome: outcome, sideToMoveChanged: false)
    }

    public mutating func apply(_ action: Int) {
        guard action >= 0, action < 18 else { return }
        let previous = stickers
        let base = action * 48
        for index in 0 ..< 48 {
            stickers[index] = previous[Int(CubeGeometry.moves3x3[base + index])]
        }
    }
}

extension RubikCube {
    public static func isCanonicalRootAction(_ action: Int, after previous: Int?) -> Bool {
        isCanonical(action, after: previous)
    }

    public static func inverse(_ action: Int) -> Int {
        guard action >= 0, action < 18 else { return -1 }
        return action / 3 * 3 + (2 - action % 3)
    }

    public static func isCanonical(_ action: Int, after previous: Int?) -> Bool {
        guard let previous else { return true }
        let face = action / 3
        let lastFace = previous / 3
        return face != lastFace && !(face / 2 == lastFace / 2 && face < lastFace)
    }

    public static func scramble(
        depth: Int, using rng: inout some RandomNumberGenerator
    ) -> (cube: RubikCube, moves: [Int]) {
        var cube = RubikCube()
        guard depth > 0 else { return (cube, []) }
        var moves: [Int] = []
        moves.reserveCapacity(depth)
        while moves.count < depth {
            let action = Int.random(in: 0 ..< 18, using: &rng)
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
        var endingAt = [Int](repeating: 1, count: 18)
        for _ in 1 ..< max(1, length) {
            endingAt = (0 ..< 18).map { action in
                (0 ..< 18).reduce(0) { $0 + (isCanonical(action, after: $1) ? endingAt[$1] : 0) }
            }
        }
        return length < 1 ? 1 : endingAt.reduce(0, +)
    }

    public static func exactDistances(maxDepth: Int) -> [CubeKey: UInt8] {
        var distances: [CubeKey: UInt8] = [RubikCube().key: 0]
        guard maxDepth > 0 else { return distances }
        var frontier = [RubikCube()]
        for depth in 0 ..< min(maxDepth, 254) {
            var next: [RubikCube] = []
            for cube in frontier {
                for action in 0 ..< 18 {
                    var moved = cube
                    moved.apply(action)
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
