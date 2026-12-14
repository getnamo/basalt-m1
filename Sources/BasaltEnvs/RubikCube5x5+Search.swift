struct Macro5x5: Sendable {
    let seq: [Int]
    let perm: [UInt8]
}

private struct SearchState5x5 {
    let table: [CubeKey5x5: UInt16]
    let maxNodes: Int
    var nodes: Int = 0
    var prefix: [Int] = []
}

extension RubikCube5x5 {
    public static let backwardTableDepthTwo: [CubeKey5x5: UInt16] = buildBackwardDepthTwo()

    public func shortestPath(maxDepth: Int = 5) -> [Int]? {
        try? solveShallowOptimal(maxDepth: maxDepth).moves
    }

    public func solve(
        maxShallowDepth: Int = 5,
        maxTotalLength: Int = 140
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
            try verify5x5Solved(moves)
            return CubeSolveResult(
                moves: moves, isExactOptimal: true, lowerBound: d,
                nodesExpanded: 1, elapsedSeconds: Self.elapsed(since: start, on: clock))
        }
        guard limit > 2 else { throw .depthLimitExceeded(limit: limit) }
        var state = SearchState5x5(table: table, maxNodes: maxNodes)
        for forwardDepth in 1 ... (limit - 2) {
            state.prefix.removeAll(keepingCapacity: true)
            if let suffix = try searchForward5x5(cube: self, depthLeft: forwardDepth, lastAction: nil, state: &state) {
                let full = state.prefix + suffix
                try verify5x5Solved(full)
                return CubeSolveResult(
                    moves: full, isExactOptimal: true, lowerBound: full.count,
                    nodesExpanded: state.nodes, elapsedSeconds: Self.elapsed(since: start, on: clock))
            }
        }
        throw .depthLimitExceeded(limit: limit)
    }

    private func searchForward5x5(
        cube: RubikCube5x5,
        depthLeft: Int,
        lastAction: Int?,
        state: inout SearchState5x5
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
            if let hit = try searchForward5x5(cube: next, depthLeft: depthLeft - 1, lastAction: action, state: &state) {
                return hit
            }
            state.prefix.removeLast()
        }
        return nil
    }

    private func followBackwardTwo(table: [CubeKey5x5: UInt16]) -> [Int] {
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

    private func verify5x5Solved(_ moves: [Int]) throws(CubeSearchError) {
        var cursor = self
        for m in moves { cursor.apply(m) }
        guard cursor.isSolved else {
            throw .verificationFailed("5x5 solution did not reach solved state")
        }
    }

    private static func buildBackwardDepthTwo() -> [CubeKey5x5: UInt16] {
        let solved = RubikCube5x5()
        var table: [CubeKey5x5: UInt16] = [solved.key: 0x00FF]
        table.reserveCapacity(1200)
        var frontier: [(cube: RubikCube5x5, last: Int?)] = [(solved, nil)]
        for depth in 0 ..< 2 {
            var next: [(cube: RubikCube5x5, last: Int?)] = []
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

    private static func elapsed(since start: ContinuousClock.Instant, on clock: ContinuousClock) -> Double {
        let d = start.duration(to: clock.now)
        return Double(d.components.seconds) + Double(d.components.attoseconds) * 1e-18
    }
}
