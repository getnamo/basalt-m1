extension RubikCube {
    public static func backwardTableDepthThree() -> [CubeKey: UInt16] {
        var table: [CubeKey: UInt16] = [RubikCube().key: 0x00FF]
        table.reserveCapacity(3600)
        var frontier: [(cube: RubikCube, last: Int?)] = [(RubikCube(), nil)]
        for depth in 0 ..< 3 {
            var next: [(cube: RubikCube, last: Int?)] = []
            for entry in frontier {
                for action in 0 ..< 18 where isCanonical(action, after: entry.last) {
                    var moved = entry.cube
                    moved.apply(action)
                    let key = moved.key
                    guard table[key] == nil else { continue }
                    let back = inverse(action)
                    table[key] = UInt16((depth + 1) << 8) | UInt16(back)
                    if depth < 2 {
                        next.append((moved, action))
                    }
                }
            }
            frontier = next
        }
        return table
    }

    public func shortestPath(maxDepth: Int = 7) -> [Int]? {
        let limit = min(max(0, maxDepth), 7)
        if isSolved { return [] }
        let table = Self.backwardTableDepthThree()
        let directMax = min(3, limit)
        if let encoded = table[key], Int(encoded >> 8) <= directMax {
            return followBackward(from: self, table: table)
        }
        guard limit > 3 else { return nil }
        for forwardDepth in 1 ... (limit - 3) {
            var prefix: [Int] = []
            prefix.reserveCapacity(forwardDepth)
            if let suffix = searchForward(
                cube: self,
                depthLeft: forwardDepth,
                lastAction: nil,
                prefix: &prefix,
                table: table
            ) {
                return prefix + suffix
            }
        }
        return nil
    }

    private func searchForward(
        cube: RubikCube,
        depthLeft: Int,
        lastAction: Int?,
        prefix: inout [Int],
        table: [CubeKey: UInt16]
    ) -> [Int]? {
        if depthLeft == 0 {
            guard table[cube.key] != nil else { return nil }
            return followBackward(from: cube, table: table)
        }
        for action in 0 ..< 18 where Self.isCanonical(action, after: lastAction) {
            var next = cube
            next.apply(action)
            prefix.append(action)
            if let hit = searchForward(
                cube: next,
                depthLeft: depthLeft - 1,
                lastAction: action,
                prefix: &prefix,
                table: table
            ) {
                return hit
            }
            prefix.removeLast()
        }
        return nil
    }

    private func followBackward(from start: RubikCube, table: [CubeKey: UInt16]) -> [Int] {
        var cursor = start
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
}
