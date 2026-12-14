private struct SearchState4x4 {
    let table: [CubeKey4x4: UInt16]
    let maxNodes: Int
    var nodes: Int = 0
    var prefix: [Int] = []
}

extension RubikCube4x4 {
    public static let backwardTableDepthTwo: [CubeKey4x4: UInt16] = buildBackwardDepthTwo()

    public func shortestPath(maxDepth: Int = 5) -> [Int]? {
        try? solveShallowOptimal(maxDepth: maxDepth).moves
    }

    public func solve(
        maxShallowDepth: Int = 5,
        maxTotalLength: Int = 95
    ) throws(CubeSearchError) -> CubeSolveResult {
        do {
            return try solveShallowOptimal(maxDepth: maxShallowDepth)
        } catch .depthLimitExceeded, .nodeBudgetExceeded {
            return try solveReduction(maxTotalLength: maxTotalLength)
        }
    }

    public func solveShallowOptimal(
        maxDepth: Int = 5,
        maxNodes: Int = 2_000_000
    ) throws(CubeSearchError) -> CubeSolveResult {
        let clock = ContinuousClock()
        let start = clock.now
        if isSolved {
            return CubeSolveResult(moves: [], isExactOptimal: true, lowerBound: 0, nodesExpanded: 1, elapsedSeconds: 0)
        }
        let limit = min(max(0, maxDepth), 5)
        let table = Self.backwardTableDepthTwo
        if let encoded = table[key] {
            let d = Int(encoded >> 8)
            guard d <= limit else { throw .depthLimitExceeded(limit: limit) }
            let moves = followBackwardTwo(table: table)
            try verify4x4Solved(moves)
            return CubeSolveResult(
                moves: moves, isExactOptimal: true, lowerBound: d,
                nodesExpanded: 1, elapsedSeconds: Self.elapsed(since: start, on: clock))
        }
        guard limit > 2 else { throw .depthLimitExceeded(limit: limit) }
        var state = SearchState4x4(table: table, maxNodes: maxNodes)
        for forwardDepth in 1 ... (limit - 2) {
            state.prefix.removeAll(keepingCapacity: true)
            if let suffix = try searchForward4x4(cube: self, depthLeft: forwardDepth, lastAction: nil, state: &state) {
                let full = state.prefix + suffix
                try verify4x4Solved(full)
                return CubeSolveResult(
                    moves: full, isExactOptimal: true, lowerBound: full.count,
                    nodesExpanded: state.nodes, elapsedSeconds: Self.elapsed(since: start, on: clock))
            }
        }
        throw .depthLimitExceeded(limit: limit)
    }

    private func searchForward4x4(
        cube: RubikCube4x4,
        depthLeft: Int,
        lastAction: Int?,
        state: inout SearchState4x4
    ) throws(CubeSearchError) -> [Int]? {
        state.nodes += 1
        if state.nodes > state.maxNodes { throw .nodeBudgetExceeded(limit: state.maxNodes) }
        if depthLeft == 0 {
            guard state.table[cube.key] != nil else { return nil }
            return cube.followBackwardTwo(table: state.table)
        }
        for action in 0 ..< 36 where Self.isCanonical(action, after: lastAction) {
            var next = cube
            next.apply(action)
            state.prefix.append(action)
            if let hit = try searchForward4x4(cube: next, depthLeft: depthLeft - 1, lastAction: action, state: &state) {
                return hit
            }
            state.prefix.removeLast()
        }
        return nil
    }

    private func followBackwardTwo(table: [CubeKey4x4: UInt16]) -> [Int] {
        var cursor = self
        var actions: [Int] = []
        while !cursor.isSolved {
            guard let encoded = table[cursor.key] else { break }
            let action = Int(encoded & 0xFF)
            guard action < 36 else { break }
            cursor.apply(action)
            actions.append(action)
        }
        return actions
    }

    private func verify4x4Solved(_ moves: [Int]) throws(CubeSearchError) {
        var cursor = self
        for m in moves { cursor.apply(m) }
        guard cursor.isSolved else {
            throw .verificationFailed("4x4 solution did not reach solved state")
        }
    }

    private static func buildBackwardDepthTwo() -> [CubeKey4x4: UInt16] {
        let solvedRoots = allSolvedOrientations()
        var table: [CubeKey4x4: UInt16] = [:]
        table.reserveCapacity(30_000)
        var frontier: [(cube: RubikCube4x4, last: Int?)] = []
        for root in solvedRoots {
            table[root.key] = 0x00FF
            frontier.append((root, nil))
        }
        for depth in 0 ..< 2 {
            var next: [(cube: RubikCube4x4, last: Int?)] = []
            for entry in frontier {
                for action in 0 ..< 36 where isCanonical(action, after: entry.last) {
                    var moved = entry.cube
                    moved.apply(action)
                    let k = moved.key
                    guard table[k] == nil else { continue }
                    table[k] = UInt16((depth + 1) << 8) | UInt16(inverse(action))
                    if depth == 0 { next.append((moved, action)) }
                }
            }
            frontier = next
        }
        return table
    }

    private static func allSolvedOrientations() -> [RubikCube4x4] {
        let rotSeqs = [
            CubeGeometry.obtmSequence("Rw' Lw"),
            CubeGeometry.obtmSequence("Uw' Dw"),
            CubeGeometry.obtmSequence("Fw' Bw"),
        ]
        var seen: Set<CubeKey4x4> = []
        var out: [RubikCube4x4] = [RubikCube4x4()]
        seen.insert(out[0].key)
        var head = 0
        while head < out.count {
            let cur = out[head]; head += 1
            for seq in rotSeqs {
                var rotated = cur
                for m in seq { rotated.apply(m) }
                if seen.insert(rotated.key).inserted { out.append(rotated) }
            }
        }
        return out
    }

    private static func elapsed(since start: ContinuousClock.Instant, on clock: ContinuousClock) -> Double {
        let d = start.duration(to: clock.now)
        return Double(d.components.seconds) + Double(d.components.attoseconds) * 1e-18
    }
}
