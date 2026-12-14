public struct CubeKey2x2: Hashable, Sendable {
    public let low: UInt64
    public let high: UInt64
}

public struct RubikCube2x2: TaskEnvironment {
    public static let spec = EnvSpec(
        actionCount: 9, observationLength: 24, vocabSize: 6,
        goalLength: 24, goalVocabSize: 6, isTwoPlayer: false)

    public private(set) var stickers: InlineArray<24, UInt8>

    public init() {
        stickers = InlineArray { UInt8($0 / 4) }
    }

    public init(stickers: [UInt8]) throws(CubeSearchError) {
        guard stickers.count == 24 else {
            throw .invalidState("expected 24 stickers, got \(stickers.count)")
        }
        self.stickers = InlineArray { stickers[$0] }
    }

    public var isSolved: Bool {
        for index in 0 ..< 24 where stickers[index] != UInt8(index / 4) { return false }
        return true
    }

    public var outcome: EnvOutcome { isSolved ? .solved : .ongoing }

    public var legalMask: ActionMask { isSolved ? ActionMask() : ActionMask(first: 9) }

    public var key: CubeKey2x2 {
        var low: UInt64 = 0
        var high: UInt64 = 0
        for index in 0 ..< 16 { low |= UInt64(stickers[index]) << UInt64(index * 3) }
        for index in 0 ..< 8 { high |= UInt64(stickers[index + 16]) << UInt64(index * 3) }
        return CubeKey2x2(low: low, high: high)
    }

    public func writeObservation(into tokens: inout [UInt8], at offset: Int) {
        for index in 0 ..< 24 { tokens[offset + index] = stickers[index] }
    }

    public func goalTokens(solverToMove: Bool) -> [UInt8] {
        (0 ..< 24).map { UInt8($0 / 4) }
    }

    public mutating func step(_ action: Int) throws(EnvError) -> StepResult {
        guard outcome == .ongoing else { throw .episodeOver }
        guard action >= 0, action < 9 else { throw .illegalAction(action) }
        apply(action)
        return StepResult(outcome: outcome, sideToMoveChanged: false)
    }

    public mutating func apply(_ action: Int) {
        guard action >= 0, action < 9 else { return }
        let previous = stickers
        let base = action * 24
        for index in 0 ..< 24 {
            stickers[index] = previous[Int(CubeGeometry.moves2x2[base + index])]
        }
    }
}

extension RubikCube2x2 {
    public static func isCanonicalRootAction(_ action: Int, after previous: Int?) -> Bool {
        isCanonical(action, after: previous)
    }

    public static func inverse(_ action: Int) -> Int {
        guard action >= 0, action < 9 else { return -1 }
        return (action / 3) * 3 + (2 - action % 3)
    }

    public static func isCanonical(_ action: Int, after previous: Int?) -> Bool {
        guard let previous else { return true }
        return action / 3 != previous / 3
    }

    public static func scramble(
        depth: Int, using rng: inout some RandomNumberGenerator
    ) -> (cube: RubikCube2x2, moves: [Int]) {
        var cube = RubikCube2x2()
        guard depth > 0 else { return (cube, []) }
        var moves: [Int] = []
        moves.reserveCapacity(depth)
        while moves.count < depth {
            let action = Int.random(in: 0 ..< 9, using: &rng)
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
        guard length > 0 else { return 1 }
        var count = 9
        for _ in 1 ..< length { count *= 6 }
        return count
    }

    public static func exactDistances(maxDepth: Int) -> [CubeKey2x2: UInt8] {
        var distances: [CubeKey2x2: UInt8] = [RubikCube2x2().key: 0]
        guard maxDepth > 0 else { return distances }
        var frontier = [RubikCube2x2()]
        for depth in 0 ..< min(maxDepth, 11) {
            var next: [RubikCube2x2] = []
            for cube in frontier {
                for action in 0 ..< 9 {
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
