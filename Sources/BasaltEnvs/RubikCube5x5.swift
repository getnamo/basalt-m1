public struct CubeKey5x5: Hashable, Sendable {
    public let w0: UInt64
    public let w1: UInt64
    public let w2: UInt64
    public let w3: UInt64
    public let w4: UInt64
    public let w5: UInt64
    public let w6: UInt64
    public let w7: UInt64
}

public struct RubikCube5x5: TaskEnvironment {
    public static let spec = EnvSpec(
        actionCount: 36, observationLength: 150, vocabSize: 6,
        goalLength: 150, goalVocabSize: 6, isTwoPlayer: false)

    public private(set) var stickers: InlineArray<150, UInt8>

    public init() {
        stickers = InlineArray { UInt8($0 / 25) }
    }

    public init(stickers: [UInt8]) throws(CubeSearchError) {
        guard stickers.count == 150 else {
            throw .invalidState("expected 150 stickers, got \(stickers.count)")
        }
        self.stickers = InlineArray { stickers[$0] }
    }

    public var isSolved: Bool {
        for index in 0 ..< 150 where stickers[index] != UInt8(index / 25) { return false }
        return true
    }

    public var outcome: EnvOutcome { isSolved ? .solved : .ongoing }

    public var legalMask: ActionMask { isSolved ? ActionMask() : ActionMask(first: 36) }

    public var key: CubeKey5x5 {
        CubeKey5x5(
            w0: pack(start: 0, count: 20),
            w1: pack(start: 20, count: 20),
            w2: pack(start: 40, count: 20),
            w3: pack(start: 60, count: 20),
            w4: pack(start: 80, count: 20),
            w5: pack(start: 100, count: 20),
            w6: pack(start: 120, count: 20),
            w7: pack(start: 140, count: 10))
    }

    public func writeObservation(into tokens: inout [UInt8], at offset: Int) {
        for index in 0 ..< 150 { tokens[offset + index] = stickers[index] }
    }

    public func goalTokens(solverToMove: Bool) -> [UInt8] {
        (0 ..< 150).map { UInt8($0 / 25) }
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
        let base = action * 150
        for index in 0 ..< 150 {
            stickers[index] = previous[Int(CubeGeometry.moves5x5[base + index])]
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

extension RubikCube5x5 {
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
        return block > prevBlock
    }

    public static func scramble(
        depth: Int, using rng: inout some RandomNumberGenerator
    ) -> (cube: RubikCube5x5, moves: [Int]) {
        var cube = RubikCube5x5()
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

    public static func exactDistances(maxDepth: Int) -> [CubeKey5x5: UInt8] {
        var distances: [CubeKey5x5: UInt8] = [RubikCube5x5().key: 0]
        guard maxDepth > 0 else { return distances }
        var frontier = [RubikCube5x5()]
        for depth in 0 ..< min(maxDepth, 254) {
            var next: [RubikCube5x5] = []
            for cube in frontier {
                for action in 0 ..< 36 {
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
