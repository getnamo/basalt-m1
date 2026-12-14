import BasaltEnvs
import Foundation
import Testing

@Suite("Rubik's cube in the half-turn metric with canonical scrambles")
struct RubikCubeTests {
    static func statesByDepth(_ maxDepth: Int) -> [Int] {
        var counts = [Int](repeating: 0, count: maxDepth + 1)
        for distance in RubikCube.exactDistances(maxDepth: maxDepth).values { counts[Int(distance)] += 1 }
        return counts
    }

    @Test("Quarter turns have order four and half turns order two", arguments: 0 ..< 18)
    func movesHaveTheirOrder(action: Int) {
        var cube = RubikCube()
        let order = action % 3 == 1 ? 2 : 4
        for turn in 1 ... order {
            cube.apply(action)
            #expect(cube.isSolved == (turn == order))
        }
    }

    @Test("A move followed by its inverse restores the cube", arguments: 0 ..< 18)
    func inverseUndoesMove(action: Int) throws {
        var rng = EnvRNG(seed: UInt64(action))
        var cube = RubikCube.scramble(depth: 9, using: &rng).cube
        let before = cube.key
        _ = try cube.step(action)
        #expect(cube.key != before)
        _ = try cube.step(RubikCube.inverse(action))
        #expect(cube.key == before)
    }

    @Test("The commutator of two adjacent faces has order six")
    func adjacentCommutatorHasOrderSix() {
        var cube = RubikCube()
        for round in 1 ... 6 {
            for action in [0, 6, RubikCube.inverse(0), RubikCube.inverse(6)] { cube.apply(action) }
            #expect(cube.isSolved == (round == 6))
        }
    }

    @Test("Breadth-first search finds 18, 243, 3240 and 43239 states at depths one to four")
    func stateCountsMatchTheGroup() {
        #expect(Self.statesByDepth(4) == [1, 18, 243, 3240, 43239])
    }

    @Test(
        "Breadth-first search finds 574908 states at depth five",
        .enabled(if: ProcessInfo.processInfo.environment["BASALT_ENVS_DEEP"] != nil))
    func deepStateCountMatchesTheGroup() {
        #expect(Self.statesByDepth(5).last == 574_908)
    }

    @Test("Canonical scrambles of length one and two number 18 and 243, the same as the states they reach")
    func canonicalSequencesAreCounted() {
        #expect(RubikCube.canonicalSequenceCount(length: 1) == 18)
        #expect(RubikCube.canonicalSequenceCount(length: 2) == 243)
        #expect(RubikCube.isCanonical(3, after: 0))
        #expect(!RubikCube.isCanonical(0, after: 3))
        #expect(!RubikCube.isCanonical(1, after: 2))
    }

    @Test("A scramble of depth k is canonical and its reversed inverse solves it in k moves", arguments: [1, 5, 13, 20, 26])
    func scrambleIsSolvedByItsInverse(depth: Int) throws {
        var rng = EnvRNG(seed: UInt64(depth))
        var (cube, moves) = RubikCube.scramble(depth: depth, using: &rng)
        #expect(moves.count == depth)
        for index in moves.indices.dropFirst() {
            #expect(RubikCube.isCanonical(moves[index], after: moves[index - 1]))
        }
        var last = EnvOutcome.ongoing
        for action in RubikCube.solution(ofScramble: moves) { last = try cube.step(action).outcome }
        #expect(last == .solved)
        #expect(cube.observation == cube.goalTokens(solverToMove: true))
    }

    @Test("Scrambles of depth up to four never land further from solved than their depth", arguments: 1 ... 4)
    func scrambleDepthBoundsDistance(depth: Int) {
        let distances = RubikCube.exactDistances(maxDepth: 4)
        var rng = EnvRNG(seed: 99)
        for _ in 0 ..< 50 {
            let cube = RubikCube.scramble(depth: depth, using: &rng).cube
            #expect(distances[cube.key].map { Int($0) <= depth } == true)
        }
    }

    @Test("The cube rejects an action outside its eighteen moves and guards negative helper bounds")
    func outOfRangeActionIsRejected() {
        var solved = RubikCube()
        #expect(throws: EnvError.episodeOver) { try solved.step(18) }
        var rng = EnvRNG(seed: 1)
        var scrambled = RubikCube.scramble(depth: 3, using: &rng).cube
        #expect(throws: EnvError.illegalAction(18)) { try scrambled.step(18) }
        #expect(RubikCube.inverse(18) == -1)
        #expect(RubikCube.scramble(depth: -1, using: &rng).moves.isEmpty)
        #expect(RubikCube.exactDistances(maxDepth: -1).count == 1)
    }

    @Test("Meet-in-the-middle 4+3 BFS solves scrambles up to depth 7 within bounded table")
    func meetInTheMiddleSolvesDepthSeven() throws {
        let back = RubikCube.backwardTableDepthThree()
        #expect(back.count == 1 + 18 + 243 + 3_240)
        #expect(RubikCube().shortestPath(maxDepth: 7) == [])
        var rng = EnvRNG(seed: 2026)
        for depth in 1 ... 7 {
            let cube = RubikCube.scramble(depth: depth, using: &rng).cube
            let path = try #require(cube.shortestPath(maxDepth: 7))
            #expect(path.count <= depth)
            var cursor = cube
            for action in path { cursor.apply(action) }
            #expect(cursor.isSolved)
        }
        let deep = RubikCube.scramble(depth: 6, using: &rng).cube
        #expect(deep.shortestPath(maxDepth: 3) == nil)
    }
}
