import Foundation

public struct PackedBackwardTable2x2: Sendable {
    public static let slotCount = 32_768
    public let slots: [UInt32]
    public let count: Int

    public var byteCount: Int { slots.count * MemoryLayout<UInt32>.stride }

    public func lookup(_ coordinate: Int) -> (depth: Int, backAction: Int)? {
        let target = UInt32(coordinate + 1)
        var index = Self.hash(coordinate)
        while true {
            let entry = slots[index]
            if entry == 0 { return nil }
            if (entry & 0x3F_FFFF) == target {
                let depth = Int((entry >> 22) & 0x7)
                let action = Int((entry >> 25) & 0xF)
                return (depth, action)
            }
            index = (index + 1) & (Self.slotCount - 1)
        }
    }

    fileprivate static func build() -> PackedBackwardTable2x2 {
        var slots = [UInt32](repeating: 0, count: slotCount)
        let solved = RubikCube2x2()
        let rootCoord = solved.coordinate22 ?? 0
        insert(coord: rootCoord, depth: 0, backAction: 15, into: &slots)
        var inserted = 1
        var frontier: [(cube: RubikCube2x2, last: Int?)] = [(solved, nil)]
        for depth in 0 ..< 5 {
            var next: [(cube: RubikCube2x2, last: Int?)] = []
            for entry in frontier {
                for action in 0 ..< 9 where RubikCube2x2.isCanonical(action, after: entry.last) {
                    var moved = entry.cube
                    moved.apply(action)
                    guard let coord = moved.coordinate22 else { continue }
                    let back = RubikCube2x2.inverse(action)
                    if insert(coord: coord, depth: depth + 1, backAction: back, into: &slots) {
                        inserted += 1
                        if depth < 4 { next.append((moved, action)) }
                    }
                }
            }
            frontier = next
        }
        return PackedBackwardTable2x2(slots: slots, count: inserted)
    }

    private static func hash(_ coordinate: Int) -> Int {
        Int((UInt32(coordinate) &* 0x9E37_79B9) >> 17) & (slotCount - 1)
    }

    @discardableResult
    private static func insert(
        coord: Int,
        depth: Int,
        backAction: Int,
        into slots: inout [UInt32]
    ) -> Bool {
        let target = UInt32(coord + 1)
        var index = hash(coord)
        while true {
            let existing = slots[index]
            if existing == 0 {
                slots[index] = target | (UInt32(depth & 0x7) << 22) | (UInt32(backAction & 0xF) << 25)
                return true
            }
            if (existing & 0x3F_FFFF) == target { return false }
            index = (index + 1) & (slotCount - 1)
        }
    }
}

private enum Coord2x2Tables {
    static let movableCorners: [(Int, Int, Int)] = buildCorners()
    static let cornerSignatures: [UInt16: Int] = buildSignatures()
    static let dlbExpected: [(Int, UInt8)] = buildDLBExpected()

    private static func buildDLBExpected() -> [(Int, UInt8)] {
        let stickers = CubeGeometry.stickers2x2
        let solved = RubikCube2x2()
        let sY = stickers.firstIndex { $0.normal == SIMD3(0, -1, 0) && $0.position.x == -1 && $0.position.z == -1 } ?? 0
        let sX = stickers.firstIndex { $0.normal == SIMD3(-1, 0, 0) && $0.position.y == -1 && $0.position.z == -1 } ?? 0
        let sZ = stickers.firstIndex { $0.normal == SIMD3(0, 0, -1) && $0.position.x == -1 && $0.position.y == -1 } ?? 0
        return [(sY, solved.stickers[sY]), (sX, solved.stickers[sX]), (sZ, solved.stickers[sZ])]
    }

    private static func buildCorners() -> [(Int, Int, Int)] {
        let stickers = CubeGeometry.stickers2x2
        var result: [(Int, Int, Int)] = []
        for sx in [1, -1] {
            for sy in [1, -1] {
                for sz in [1, -1] {
                    if sx == -1 && sy == -1 && sz == -1 { continue }
                    let sY = stickers.firstIndex { $0.normal == SIMD3(0, sy, 0) && $0.position.x == sx && $0.position.z == sz } ?? 0
                    let sX = stickers.firstIndex { $0.normal == SIMD3(sx, 0, 0) && $0.position.y == sy && $0.position.z == sz } ?? 0
                    let sZ = stickers.firstIndex { $0.normal == SIMD3(0, 0, sz) && $0.position.x == sx && $0.position.y == sy } ?? 0
                    result.append(sx * sy * sz == 1 ? (sY, sZ, sX) : (sY, sX, sZ))
                }
            }
        }
        return result
    }

    private static func buildSignatures() -> [UInt16: Int] {
        let solved = RubikCube2x2()
        var map: [UInt16: Int] = [:]
        for (cid, triple) in movableCorners.enumerated() {
            let key = packColors(solved.stickers[triple.0], solved.stickers[triple.1], solved.stickers[triple.2])
            map[key] = cid
        }
        return map
    }

    static func packColors(_ c0: UInt8, _ c1: UInt8, _ c2: UInt8) -> UInt16 {
        UInt16(c0) | (UInt16(c1) << 3) | (UInt16(c2) << 6)
    }
}

private struct SearchContext2x2 {
    let table: PackedBackwardTable2x2
    let maxNodes: Int
    var nodes: Int = 0
    var prefix: [Int] = []
}

extension RubikCube2x2 {
    public static let backwardTableDepthFive: PackedBackwardTable2x2 = PackedBackwardTable2x2.build()

    public var coordinate22: Int? {
        for (idx, color) in Coord2x2Tables.dlbExpected where stickers[idx] != color { return nil }
        var perm = InlineArray<7, Int>(repeating: 0)
        var orient = InlineArray<7, Int>(repeating: 0)
        var seenMask = 0
        var orientSum = 0
        for pos in 0 ..< 7 {
            let triple = Coord2x2Tables.movableCorners[pos]
            let c0 = stickers[triple.0]
            let c1 = stickers[triple.1]
            let c2 = stickers[triple.2]
            let o: Int
            let sig: UInt16
            if c0 == 2 || c0 == 3 {
                o = 0; sig = Coord2x2Tables.packColors(c0, c1, c2)
            } else if c1 == 2 || c1 == 3 {
                o = 1; sig = Coord2x2Tables.packColors(c1, c2, c0)
            } else if c2 == 2 || c2 == 3 {
                o = 2; sig = Coord2x2Tables.packColors(c2, c0, c1)
            } else {
                return nil
            }
            guard let cid = Coord2x2Tables.cornerSignatures[sig] else { return nil }
            let bit = 1 << cid
            guard (seenMask & bit) == 0 else { return nil }
            seenMask |= bit
            perm[pos] = cid
            orient[pos] = o
            orientSum += o
        }
        guard orientSum % 3 == 0 else { return nil }
        var pIdx = 0
        for i in 0 ..< 7 {
            var smaller = 0
            for j in (i + 1) ..< 7 where perm[j] < perm[i] { smaller += 1 }
            pIdx = pIdx * (7 - i) + smaller
        }
        var oIdx = 0
        for i in 0 ..< 6 { oIdx = oIdx * 3 + orient[i] }
        return pIdx * 729 + oIdx
    }

    public func shortestPath(maxDepth: Int = 11) -> [Int]? {
        let limit = min(max(0, maxDepth), 11)
        if isSolved { return [] }
        guard let result = try? solveOptimal(maxDepth: limit) else { return nil }
        return result.moves
    }

    public func solveOptimal(maxDepth: Int = 11, maxNodes: Int = 5_000_000) throws(CubeSearchError) -> CubeSolveResult {
        let clock = ContinuousClock()
        let start = clock.now
        guard coordinate22 != nil else { throw .unsolvableState }
        if isSolved {
            return CubeSolveResult(moves: [], isExactOptimal: true, lowerBound: 0, nodesExpanded: 1, elapsedSeconds: 0)
        }
        let table = Self.backwardTableDepthFive
        let limit = min(max(0, maxDepth), 11)
        if let rootCoord = coordinate22, let hit = table.lookup(rootCoord), hit.depth <= limit {
            let moves = followBackward(from: self, table: table)
            try verifySolved(moves: moves)
            let secs = Self.elapsed(since: start, on: clock)
            return CubeSolveResult(moves: moves, isExactOptimal: true, lowerBound: moves.count, nodesExpanded: 1, elapsedSeconds: secs)
        }
        guard limit > 5 else { throw .depthLimitExceeded(limit: limit) }
        var ctx = SearchContext2x2(table: table, maxNodes: maxNodes)
        for forwardDepth in 1 ... (limit - 5) {
            ctx.prefix.removeAll(keepingCapacity: true)
            if let suffix = try searchForward2x2(cube: self, depthLeft: forwardDepth, lastAction: nil, ctx: &ctx) {
                let full = ctx.prefix + suffix
                try verifySolved(moves: full)
                let secs = Self.elapsed(since: start, on: clock)
                return CubeSolveResult(moves: full, isExactOptimal: true, lowerBound: full.count, nodesExpanded: ctx.nodes, elapsedSeconds: secs)
            }
        }
        throw .depthLimitExceeded(limit: limit)
    }

    private func searchForward2x2(
        cube: RubikCube2x2,
        depthLeft: Int,
        lastAction: Int?,
        ctx: inout SearchContext2x2
    ) throws(CubeSearchError) -> [Int]? {
        ctx.nodes += 1
        if ctx.nodes > ctx.maxNodes { throw .nodeBudgetExceeded(limit: ctx.maxNodes) }
        if depthLeft == 0 {
            guard let coord = cube.coordinate22, ctx.table.lookup(coord) != nil else { return nil }
            return followBackward(from: cube, table: ctx.table)
        }
        for action in 0 ..< 9 where Self.isCanonical(action, after: lastAction) {
            var next = cube
            next.apply(action)
            ctx.prefix.append(action)
            if let hit = try searchForward2x2(cube: next, depthLeft: depthLeft - 1, lastAction: action, ctx: &ctx) {
                return hit
            }
            ctx.prefix.removeLast()
        }
        return nil
    }

    private func followBackward(from start: RubikCube2x2, table: PackedBackwardTable2x2) -> [Int] {
        var cursor = start
        var actions: [Int] = []
        while !cursor.isSolved {
            guard let coord = cursor.coordinate22, let hit = table.lookup(coord), hit.backAction < 9 else { break }
            cursor.apply(hit.backAction)
            actions.append(hit.backAction)
        }
        return actions
    }

    private func verifySolved(moves: [Int]) throws(CubeSearchError) {
        var cursor = self
        for action in moves { cursor.apply(action) }
        guard cursor.isSolved else {
            throw .verificationFailed("2x2 solution did not reach solved state")
        }
    }

    private static func elapsed(since start: ContinuousClock.Instant, on clock: ContinuousClock) -> Double {
        let d = start.duration(to: clock.now)
        return Double(d.components.seconds) + Double(d.components.attoseconds) * 1e-18
    }
}
