@testable import BasaltEnvs
import BasaltSolver
import Foundation
import Testing

@Suite("Multi-size Rubik's cubes 2x2 through 5x5 group invariants and route solvers")
struct RubikCubeMultiTests {
    @Test("2x2 moves have quarter order four, half order two, [U,R]^6 is identity, and BFS matches [1,9,54,321,1847]")
    func cube2x2GroupAndBFS() {
        for action in 0 ..< 9 {
            var cube = RubikCube2x2()
            let order = action % 3 == 1 ? 2 : 4
            for turn in 1 ... order {
                cube.apply(action)
                #expect(cube.isSolved == (turn == order))
            }
        }
        var comm = RubikCube2x2()
        let seq = [3, 0, RubikCube2x2.inverse(3), RubikCube2x2.inverse(0)]
        for round in 1 ... 6 {
            for a in seq { comm.apply(a) }
            #expect(comm.isSolved == (round == 6))
        }
        var counts = [Int](repeating: 0, count: 5)
        for d in RubikCube2x2.exactDistances(maxDepth: 4).values { counts[Int(d)] += 1 }
        #expect(counts == [1, 9, 54, 321, 1847])
    }

    @Test("2x2 packed depth-5 table is under 200 KB and 6+5 MITM solves scrambles optimally up to 11 HTM")
    func cube2x2OptimalSolver() throws {
        let table = RubikCube2x2.backwardTableDepthFive
        #expect(table.byteCount < 200_000)
        #expect(table.count == 12_224)
        #expect(try RubikCube2x2().solveOptimal().moves.isEmpty)

        var rng = EnvRNG(seed: 2026)
        for depth in 1 ... 11 {
            let cube = RubikCube2x2.scramble(depth: depth, using: &rng).cube
            let result = try cube.solveOptimal()
            #expect(result.isExactOptimal)
            #expect(result.optimalityGap == 0)
            #expect(result.moves.count <= min(11, depth))
            var cursor = cube
            for m in result.moves { cursor.apply(m) }
            #expect(cursor.isSolved)
        }
    }

    @Test("3x3 3-PDB IDA* solves optimally and Kociemba Two-Phase solves depth-26+ scrambles within 22 HTM")
    func cube3x3OptimalAndTwoPhase() throws {
        var rng = EnvRNG(seed: 333)
        for depth in [1, 4, 6, 8] {
            let cube = RubikCube.scramble(depth: depth, using: &rng).cube
            let exact = try cube.solveOptimal(maxDepth: depth)
            #expect(exact.isExactOptimal)
            #expect(exact.optimalityGap == 0)
            #expect(exact.moves.count <= depth)
            var cursor = cube
            for m in exact.moves { cursor.apply(m) }
            #expect(cursor.isSolved)
        }
        for _ in 0 ..< 5 {
            let deep = RubikCube.scramble(depth: 28, using: &rng).cube
            let res = try deep.solveTwoPhase(targetLength: 21)
            #expect(res.moves.count <= 22)
            var cursor = deep
            for m in res.moves { cursor.apply(m) }
            #expect(cursor.isSolved)
        }
    }

    @Test("4x4 moves have order 4/2, [U,R]^6 and [Uw,Rw]^6 hold, Lw(k)Rw(k) is excluded, and BFS matches [1,36,1017]")
    func cube4x4GroupAndBFS() throws {
        for action in 0 ..< 36 {
            var cube = RubikCube4x4()
            let order = action % 3 == 1 ? 2 : 4
            for turn in 1 ... order {
                cube.apply(action)
                #expect(cube.isSolved == (turn == order))
            }
        }
        for pair in [("U", "R"), ("Uw", "Rw")] {
            var comm = RubikCube4x4()
            let a = try #require(CubeGeometry.obtmAction(pair.0))
            let b = try #require(CubeGeometry.obtmAction(pair.1))
            let seq = [a, b, RubikCube4x4.inverse(a), RubikCube4x4.inverse(b)]
            for round in 1 ... 6 {
                for m in seq { comm.apply(m) }
                #expect(comm.isSolved == (round == 6))
            }
        }
        let rw = try #require(CubeGeometry.obtmAction("Rw"))
        let lw = try #require(CubeGeometry.obtmAction("Lw"))
        let lwp = try #require(CubeGeometry.obtmAction("Lw'"))
        let rwp = try #require(CubeGeometry.obtmAction("Rw'"))
        #expect(!RubikCube4x4.isCanonical(lwp, after: rw))
        #expect(!RubikCube4x4.isCanonical(lw, after: rwp))
        #expect(RubikCube4x4.isCanonical(lw, after: rw))
        #expect(!RubikCube4x4.isCanonical(rwp, after: lw))
        #expect(RubikCube4x4.canonicalSequenceCount(length: 1) == 36)
        #expect(RubikCube4x4.canonicalSequenceCount(length: 2) == 1017)
        var counts = [Int](repeating: 0, count: 3)
        for d in RubikCube4x4.exactDistances(maxDepth: 2).values { counts[Int(d)] += 1 }
        #expect(counts == [1, 36, 1017])
    }

    @Test("4x4 shallow IDA* solves depth <= 5, monochromatic isSolved works, and Reduction solves within 95 moves")
    func cube4x4ParityAndReduction() throws {
        var rotCube = RubikCube4x4()
        for m in CubeGeometry.obtmSequence("Rw' Lw") { rotCube.apply(m) }
        #expect(rotCube.isSolved)

        var rng = EnvRNG(seed: 444)
        let shallow = RubikCube4x4.scramble(depth: 4, using: &rng).cube
        let exact = try shallow.solveShallowOptimal(maxDepth: 5)
        #expect(exact.isExactOptimal && exact.moves.count <= 4)
        var sCursor = shallow
        for m in exact.moves { sCursor.apply(m) }
        #expect(sCursor.isSolved)

        for depth in [12, 24] {
            let cube = RubikCube4x4.scramble(depth: depth, using: &rng).cube
            let res = try cube.solveReduction(maxTotalLength: 95)
            #expect(res.moves.count <= 95)
            var cursor = cube
            for m in res.moves { cursor.apply(m) }
            #expect(cursor.isSolved)
        }
    }

    @Test("5x5 moves have fixed centers, [U,R]^6 and [Uw,Rw]^6 hold, BFS matches [1,36,1026], and Reduction solves within 140 moves")
    func cube5x5GroupParityAndReduction() throws {
        for action in 0 ..< 36 {
            var cube = RubikCube5x5()
            let order = action % 3 == 1 ? 2 : 4
            for turn in 1 ... order {
                cube.apply(action)
                #expect(cube.isSolved == (turn == order))
            }
            for face in 0 ..< 6 { #expect(cube.stickers[face * 25 + 12] == UInt8(face)) }
        }
        for pair in [("U", "R"), ("Uw", "Rw")] {
            var comm = RubikCube5x5()
            let a = try #require(CubeGeometry.obtmAction(pair.0))
            let b = try #require(CubeGeometry.obtmAction(pair.1))
            let seq = [a, b, RubikCube5x5.inverse(a), RubikCube5x5.inverse(b)]
            for round in 1 ... 6 {
                for m in seq { comm.apply(m) }
                #expect(comm.isSolved == (round == 6))
            }
        }
        #expect(RubikCube5x5.canonicalSequenceCount(length: 2) == 1026)
        var counts = [Int](repeating: 0, count: 3)
        for d in RubikCube5x5.exactDistances(maxDepth: 2).values { counts[Int(d)] += 1 }
        #expect(counts == [1, 36, 1026])

        var wingFlip = RubikCube5x5()
        for m in Cube5x5Tables.shared.wingFlipMacro { wingFlip.apply(m) }
        for face in 0 ..< 6 { #expect(wingFlip.stickers[face * 25 + 12] == UInt8(face)) }

        var rng = EnvRNG(seed: 555)
        let shallow = RubikCube5x5.scramble(depth: 4, using: &rng).cube
        let exact = try shallow.solveShallowOptimal(maxDepth: 5)
        #expect(exact.isExactOptimal && exact.moves.count <= 4)

        let scrambled = RubikCube5x5.scramble(depth: 18, using: &rng).cube
        let red = try scrambled.solveReduction(maxTotalLength: 140)
        #expect(red.moves.count <= 140)
        var cursor = scrambled
        for m in red.moves { cursor.apply(m) }
        #expect(cursor.isSolved)
    }

    @Test("DatasetSplit.assign(stickers:) and ProtocolTree.isCanonicalRootAction dispatch per environment")
    func splitAndProtocolTreeDispatch() {
        var rng = EnvRNG(seed: 77)
        let c2 = RubikCube2x2.scramble(depth: 5, using: &rng).cube
        let c4 = RubikCube4x4.scramble(depth: 5, using: &rng).cube
        let c5 = RubikCube5x5.scramble(depth: 5, using: &rng).cube
        #expect(DatasetSplit.assign(stickers: c2.observation) == DatasetSplit.assign(stickers: c2.observation))
        #expect(DatasetSplit.assign(stickers: c4.observation) == DatasetSplit.assign(stickers: c4.observation))
        #expect(DatasetSplit.assign(stickers: c5.observation) == DatasetSplit.assign(stickers: c5.observation))

        var tree2 = ProtocolTree(rootState: c2, lastRootAction: 0)
        let p2 = tree2.selectLeafPath(focus: 0.5)
        tree2.stepSelectedPath(path: p2, evaluation: .init(value: 0, dWin: 5, dLoss: 5, curiosity: 0, priors: [:]))
        #expect(tree2.nodes[0].childIndices.count == 6)

        var tree4 = ProtocolTree(rootState: c4, lastRootAction: CubeGeometry.obtmAction("Rw'"))
        let p4 = tree4.selectLeafPath(focus: 0.5)
        tree4.stepSelectedPath(path: p4, evaluation: .init(value: 0, dWin: 5, dLoss: 5, curiosity: 0, priors: [:]))
        let lw = CubeGeometry.obtmAction("Lw") ?? -1
        #expect(tree4.nodes[0].childIndices.allSatisfy { tree4.nodes[$0].action != lw })
    }

    @Test(
        "Deep route verification across 2x2..5x5 scrambles",
        .enabled(if: ProcessInfo.processInfo.environment["BASALT_ENVS_DEEP"] != nil))
    func deepMultiCubeRoutes() throws {
        var rng = EnvRNG(seed: 9001)
        for _ in 0 ..< 25 {
            let c2 = RubikCube2x2.scramble(depth: 20, using: &rng).cube
            let r2 = try c2.solveOptimal()
            #expect(r2.isExactOptimal && r2.moves.count <= 11)
            let c3 = RubikCube.scramble(depth: 30, using: &rng).cube
            let r3 = try c3.solveTwoPhase(targetLength: 21)
            #expect(r3.moves.count <= 22)
        }
        for _ in 0 ..< 10 {
            let c4 = RubikCube4x4.scramble(depth: 40, using: &rng).cube
            let r4 = try c4.solveReduction(maxTotalLength: 95)
            #expect(r4.moves.count <= 95)
            let c5 = RubikCube5x5.scramble(depth: 40, using: &rng).cube
            let r5 = try c5.solveReduction(maxTotalLength: 140)
            #expect(r5.moves.count <= 140)
        }
    }
}
