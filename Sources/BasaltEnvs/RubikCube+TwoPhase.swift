import Foundation

public struct Cube3x3PDBTables: Sendable {
    public static let shared = Cube3x3PDBTables.build()

    public let cornerPDB: [UInt8]
    public let edgeAPDB: [UInt8]
    public let edgeBPDB: [UInt8]
    public let backwardDepthFour: [CubeKey: UInt16]

    public var byteCount: Int {
        cornerPDB.count + edgeAPDB.count + edgeBPDB.count + backwardDepthFour.count * 32
    }

    public func lowerBound(cube: RubikCube, cubie: Cube3x3Cubie) -> Int {
        let c = Int(cornerPDB[Self.cornerCoord(cubie)])
        let a = Int(edgeAPDB[Self.edgeCoord(cubie, base: 0)])
        let b = Int(edgeBPDB[Self.edgeCoord(cubie, base: 5)])
        let pdbMax = max(c, max(a, b))
        if pdbMax > 4 { return pdbMax }
        if let encoded = backwardDepthFour[cube.key] { return Int(encoded >> 8) }
        return max(pdbMax, 5)
    }

    static func cornerCoord(_ cubie: Cube3x3Cubie) -> Int {
        var packed: UInt32 = 0
        for pos in 0 ..< 8 {
            let cid = Int(cubie.cp[pos])
            if cid < 5 {
                packed |= UInt32(pos * 3 + Int(cubie.co[pos])) << UInt32(cid * 5)
            }
        }
        return encode5Corner(packed)
    }

    static func edgeCoord(_ cubie: Cube3x3Cubie, base: Int) -> Int {
        var packed: UInt32 = 0
        for pos in 0 ..< 12 {
            let eid = Int(cubie.ep[pos])
            if eid >= base && eid < base + 5 {
                packed |= UInt32(pos * 2 + Int(cubie.eo[pos])) << UInt32((eid - base) * 5)
            }
        }
        return encode5Edge(packed)
    }

    private static func encode5Corner(_ packed: UInt32) -> Int {
        var pIdx = 0
        var oIdx = 0
        var usedMask = 0
        for i in 0 ..< 5 {
            let v = Int((packed >> UInt32(i * 5)) & 31)
            let slot = v / 3
            let ori = v % 3
            let smaller = (usedMask & ((1 << slot) - 1)).nonzeroBitCount
            pIdx = pIdx * (8 - i) + (slot - smaller)
            usedMask |= 1 << slot
            oIdx = oIdx * 3 + ori
        }
        return pIdx * 243 + oIdx
    }

    private static func encode5Edge(_ packed: UInt32) -> Int {
        var pIdx = 0
        var oIdx = 0
        var usedMask = 0
        for i in 0 ..< 5 {
            let v = Int((packed >> UInt32(i * 5)) & 31)
            let slot = v >> 1
            let ori = v & 1
            let smaller = (usedMask & ((1 << slot) - 1)).nonzeroBitCount
            pIdx = pIdx * (12 - i) + (slot - smaller)
            usedMask |= 1 << slot
            oIdx = (oIdx << 1) | ori
        }
        return pIdx * 32 + oIdx
    }

    private static func build() -> Cube3x3PDBTables {
        Cube3x3PDBTables(
            cornerPDB: build5CornerPDB(),
            edgeAPDB: build5EdgePDB(base: 0),
            edgeBPDB: build5EdgePDB(base: 5),
            backwardDepthFour: buildBackwardDepthFour()
        )
    }

    private static func build5CornerPDB() -> [UInt8] {
        var single = [Int](repeating: 0, count: 18 * 24)
        for m in 0 ..< 18 {
            let mc = Cube3x3Cubie.moveCubies[m]
            for dst in 0 ..< 8 {
                let src = Int(mc.cp[dst])
                for o in 0 ..< 3 {
                    single[m * 24 + src * 3 + o] = dst * 3 + (o + Int(mc.co[dst])) % 3
                }
            }
        }
        var dist = [UInt8](repeating: 255, count: 1_632_960)
        var startPacked: UInt32 = 0
        for i in 0 ..< 5 { startPacked |= UInt32(i * 3) << UInt32(i * 5) }
        dist[encode5Corner(startPacked)] = 0
        var frontier: [UInt32] = [startPacked]
        var depth = 0
        while !frontier.isEmpty && depth < 14 {
            var next: [UInt32] = []
            for p in frontier {
                for m in 0 ..< 18 {
                    let baseM = m * 24
                    let np = UInt32(single[baseM + Int(p & 31)])
                        | (UInt32(single[baseM + Int((p >> 5) & 31)]) << 5)
                        | (UInt32(single[baseM + Int((p >> 10) & 31)]) << 10)
                        | (UInt32(single[baseM + Int((p >> 15) & 31)]) << 15)
                        | (UInt32(single[baseM + Int((p >> 20) & 31)]) << 20)
                    let c = encode5Corner(np)
                    if dist[c] == 255 {
                        dist[c] = UInt8(depth + 1)
                        next.append(np)
                    }
                }
            }
            frontier = next
            depth += 1
        }
        return dist
    }

    private static func build5EdgePDB(base: Int) -> [UInt8] {
        var single = [Int](repeating: 0, count: 18 * 24)
        for m in 0 ..< 18 {
            let mc = Cube3x3Cubie.moveCubies[m]
            for dst in 0 ..< 12 {
                let src = Int(mc.ep[dst])
                for o in 0 ..< 2 {
                    single[m * 24 + (src << 1) + o] = (dst << 1) + (o ^ Int(mc.eo[dst]))
                }
            }
        }
        var dist = [UInt8](repeating: 255, count: 3_041_280)
        var startPacked: UInt32 = 0
        for i in 0 ..< 5 { startPacked |= UInt32((base + i) << 1) << UInt32(i * 5) }
        dist[encode5Edge(startPacked)] = 0
        var frontier: [UInt32] = [startPacked]
        var depth = 0
        while !frontier.isEmpty && depth < 14 {
            var next: [UInt32] = []
            for p in frontier {
                for m in 0 ..< 18 {
                    let baseM = m * 24
                    let np = UInt32(single[baseM + Int(p & 31)])
                        | (UInt32(single[baseM + Int((p >> 5) & 31)]) << 5)
                        | (UInt32(single[baseM + Int((p >> 10) & 31)]) << 10)
                        | (UInt32(single[baseM + Int((p >> 15) & 31)]) << 15)
                        | (UInt32(single[baseM + Int((p >> 20) & 31)]) << 20)
                    let c = encode5Edge(np)
                    if dist[c] == 255 {
                        dist[c] = UInt8(depth + 1)
                        next.append(np)
                    }
                }
            }
            frontier = next
            depth += 1
        }
        return dist
    }

    private static func buildBackwardDepthFour() -> [CubeKey: UInt16] {
        var table: [CubeKey: UInt16] = [RubikCube().key: 0x00FF]
        table.reserveCapacity(48_000)
        var frontier: [(cube: RubikCube, last: Int?)] = [(RubikCube(), nil)]
        for depth in 0 ..< 4 {
            var next: [(cube: RubikCube, last: Int?)] = []
            for entry in frontier {
                for action in 0 ..< 18 where RubikCube.isCanonical(action, after: entry.last) {
                    var moved = entry.cube
                    moved.apply(action)
                    let k = moved.key
                    guard table[k] == nil else { continue }
                    table[k] = UInt16((depth + 1) << 8) | UInt16(RubikCube.inverse(action))
                    if depth < 3 { next.append((moved, action)) }
                }
            }
            frontier = next
        }
        return table
    }
}

private struct IDA3x3State {
    let pdb: Cube3x3PDBTables
    let heuristic: CubeDistanceHeuristic
    let maxNodes: Int
    var nodes: Int = 0
    var bound: Int = 0
    var prefix: [Int] = []
    var solution: [Int]?

    mutating func search(
        cube: RubikCube,
        cubie: Cube3x3Cubie,
        g: Int,
        lastAction: Int?
    ) throws(CubeSearchError) -> Bool {
        nodes += 1
        if nodes > maxNodes { throw .nodeBudgetExceeded(limit: maxNodes) }
        let rem = bound - g
        if rem <= 4 {
            guard let encoded = pdb.backwardDepthFour[cube.key], Int(encoded >> 8) <= rem else { return false }
            solution = prefix + cube.followBackwardFour(table: pdb.backwardDepthFour)
            return true
        }
        let h = Self.lowerBound(cube: cube, cubie: cubie, pdb: pdb, heuristic: heuristic)
        if g + h > bound { return false }
        for action in 0 ..< 18 where RubikCube.isCanonical(action, after: lastAction) {
            var nextCube = cube
            nextCube.apply(action)
            var nextCubie = cubie
            nextCubie.apply(action)
            prefix.append(action)
            if try search(cube: nextCube, cubie: nextCubie, g: g + 1, lastAction: action) {
                return true
            }
            prefix.removeLast()
        }
        return false
    }

    static func lowerBound(
        cube: RubikCube,
        cubie: Cube3x3Cubie,
        pdb: Cube3x3PDBTables,
        heuristic: CubeDistanceHeuristic
    ) -> Int {
        switch heuristic {
        case .patternDatabase:
            return pdb.lowerBound(cube: cube, cubie: cubie)
        case .manhattan:
            var wrongC = 0
            var wrongE = 0
            for i in 0 ..< 8 where cubie.cp[i] != UInt8(i) || cubie.co[i] != 0 { wrongC += 1 }
            for i in 0 ..< 12 where cubie.ep[i] != UInt8(i) || cubie.eo[i] != 0 { wrongE += 1 }
            return max((wrongC + 3) / 4, (wrongE + 3) / 4)
        case .zero:
            return 0
        }
    }
}

private struct TwoPhaseSearchState {
    let tables: Cube3x3KociembaTables
    let rootCubie: Cube3x3Cubie
    let targetLength: Int
    let maxNodes: Int
    var nodes: Int = 0
    var bestMoves: [Int]?
    var path1: [Int] = []
    var path2: [Int] = []

    mutating func phase1(tw: Int, fl: Int, sl: Int, rem: Int, prev: Int?) -> Bool {
        nodes += 1
        if nodes > maxNodes { return true }
        let h1 = max(tables.nibble(in: tables.twistSlicePrune, at: tw * 495 + sl),
                     tables.nibble(in: tables.flipSlicePrune, at: fl * 495 + sl))
        if h1 > rem { return false }
        if rem == 0 {
            guard tw == 0, fl == 0, sl == 0 else { return false }
            if solvePhase2FromG1(), let best = bestMoves, best.count <= targetLength { return true }
            return false
        }
        for move in 0 ..< 18 where RubikCube.isCanonical(move, after: prev) {
            path1.append(move)
            let hit = phase1(
                tw: Int(tables.twistMove[tw * 18 + move]),
                fl: Int(tables.flipMove[fl * 18 + move]),
                sl: Int(tables.sliceMove[sl * 18 + move]),
                rem: rem - 1, prev: move)
            path1.removeLast()
            if hit { return true }
        }
        return false
    }

    private mutating func solvePhase2FromG1() -> Bool {
        var cubie = rootCubie
        for move in path1 { cubie.apply(move) }
        let cp0 = cubie.cpIndex
        let ud0 = cubie.udEdgesIndex
        let sp0 = cubie.slicePermIndex
        let h2 = max(tables.nibble(in: tables.cpSpPrune, at: cp0 * 24 + sp0),
                     tables.nibble(in: tables.udSpPrune, at: ud0 * 24 + sp0))
        let maxTotal = min(22, (bestMoves?.count ?? 23) - 1)
        let limit2 = maxTotal - path1.count
        guard h2 <= limit2 else { return false }
        let prev = path1.last
        for d2 in h2 ... limit2 {
            path2.removeAll(keepingCapacity: true)
            if phase2(cp: cp0, ud: ud0, sp: sp0, rem: d2, prev: prev) {
                bestMoves = path1 + path2
                return true
            }
        }
        return false
    }

    private mutating func phase2(cp: Int, ud: Int, sp: Int, rem: Int, prev: Int?) -> Bool {
        nodes += 1
        let h2 = max(tables.nibble(in: tables.cpSpPrune, at: cp * 24 + sp),
                     tables.nibble(in: tables.udSpPrune, at: ud * 24 + sp))
        if h2 > rem { return false }
        if h2 == 0 { return true }
        for (j, move) in Cube3x3Cubie.g1Moves.enumerated() where RubikCube.isCanonical(move, after: prev) {
            path2.append(move)
            if phase2(
                cp: Int(tables.cpMove[cp * 10 + j]),
                ud: Int(tables.udEdgesMove[ud * 10 + j]),
                sp: Int(tables.spMove[sp * 10 + j]),
                rem: rem - 1, prev: move
            ) {
                return true
            }
            path2.removeLast()
        }
        return false
    }
}

extension RubikCube {
    public func solveOptimal(
        maxDepth: Int = 12,
        heuristic: CubeDistanceHeuristic = .patternDatabase,
        maxNodes: Int = 10_000_000
    ) throws(CubeSearchError) -> CubeSolveResult {
        let clock = ContinuousClock()
        let start = clock.now
        guard let cubie = Cube3x3Cubie.extract(from: stickersArray()), cubie.hasValidParity else {
            throw .unsolvableState
        }
        if isSolved {
            return CubeSolveResult(moves: [], isExactOptimal: true, lowerBound: 0, nodesExpanded: 1, elapsedSeconds: 0)
        }
        let pdb = Cube3x3PDBTables.shared
        let limit = max(0, maxDepth)
        if let encoded = pdb.backwardDepthFour[key] {
            let d = Int(encoded >> 8)
            guard d <= limit else { throw .depthLimitExceeded(limit: limit) }
            let moves = followBackwardFour(table: pdb.backwardDepthFour)
            try verify3x3Solved(moves)
            return CubeSolveResult(moves: moves, isExactOptimal: true, lowerBound: d, nodesExpanded: 1, elapsedSeconds: Self.elapsed(since: start, on: clock))
        }
        let h0 = max(5, IDA3x3State.lowerBound(cube: self, cubie: cubie, pdb: pdb, heuristic: heuristic))
        guard h0 <= limit else { throw .depthLimitExceeded(limit: limit) }
        var state = IDA3x3State(pdb: pdb, heuristic: heuristic, maxNodes: maxNodes)
        for bound in h0 ... limit {
            state.bound = bound
            state.prefix.removeAll(keepingCapacity: true)
            if try state.search(cube: self, cubie: cubie, g: 0, lastAction: nil), let moves = state.solution {
                try verify3x3Solved(moves)
                return CubeSolveResult(
                    moves: moves, isExactOptimal: true, lowerBound: moves.count,
                    nodesExpanded: state.nodes, elapsedSeconds: Self.elapsed(since: start, on: clock))
            }
        }
        throw .depthLimitExceeded(limit: limit)
    }

    public func solveTwoPhase(
        targetLength: Int = 21,
        maxNodes: Int = 2_000_000
    ) throws(CubeSearchError) -> CubeSolveResult {
        let clock = ContinuousClock()
        let start = clock.now
        guard let cubie = Cube3x3Cubie.extract(from: stickersArray()), cubie.hasValidParity else {
            throw .unsolvableState
        }
        if isSolved {
            return CubeSolveResult(moves: [], isExactOptimal: true, lowerBound: 0, nodesExpanded: 1, elapsedSeconds: 0)
        }
        let tables = Cube3x3KociembaTables.shared
        let tw0 = cubie.twist
        let fl0 = cubie.flip
        let sl0 = cubie.slice
        let h1 = max(tables.nibble(in: tables.twistSlicePrune, at: tw0 * 495 + sl0),
                     tables.nibble(in: tables.flipSlicePrune, at: fl0 * 495 + sl0))
        var state = TwoPhaseSearchState(tables: tables, rootCubie: cubie, targetLength: max(1, targetLength), maxNodes: maxNodes)
        for d1 in h1 ... 12 {
            if let best = state.bestMoves, d1 >= best.count { break }
            state.path1.removeAll(keepingCapacity: true)
            let done = state.phase1(tw: tw0, fl: fl0, sl: sl0, rem: d1, prev: nil)
            if done || state.nodes >= maxNodes { break }
        }
        guard let rawMoves = state.bestMoves else {
            throw state.nodes >= maxNodes ? .nodeBudgetExceeded(limit: maxNodes) : .depthLimitExceeded(limit: 22)
        }
        let moves = CubeMoveNormalizer.normalize3x3(rawMoves)
        try verify3x3Solved(moves)
        return CubeSolveResult(
            moves: moves, isExactOptimal: moves.count <= h1, lowerBound: h1,
            nodesExpanded: state.nodes, elapsedSeconds: Self.elapsed(since: start, on: clock))
    }

    fileprivate func followBackwardFour(table: [CubeKey: UInt16]) -> [Int] {
        var cursor = self
        var actions: [Int] = []
        while !cursor.isSolved {
            guard let encoded = table[cursor.key] else { break }
            let action = Int(encoded & 0xFF)
            guard action < 18 else { break }
            cursor.apply(action)
            actions.append(action)
        }
        return actions
    }

    private func stickersArray() -> [UInt8] {
        (0 ..< 48).map { stickers[$0] }
    }

    private func verify3x3Solved(_ moves: [Int]) throws(CubeSearchError) {
        var cursor = self
        for m in moves { cursor.apply(m) }
        guard cursor.isSolved else {
            throw .verificationFailed("3x3 solution did not reach solved state")
        }
    }

    private static func elapsed(since start: ContinuousClock.Instant, on clock: ContinuousClock) -> Double {
        let d = start.duration(to: clock.now)
        return Double(d.components.seconds) + Double(d.components.attoseconds) * 1e-18
    }
}
