public struct Cube3x3Cubie: Sendable, Equatable {
    public var cp: InlineArray<8, UInt8>
    public var co: InlineArray<8, UInt8>
    public var ep: InlineArray<12, UInt8>
    public var eo: InlineArray<12, UInt8>

    public static let solved = Cube3x3Cubie(
        cp: InlineArray { UInt8($0) },
        co: InlineArray(repeating: 0),
        ep: InlineArray { UInt8($0) },
        eo: InlineArray(repeating: 0)
    )

    public static let g1Moves = [6, 7, 8, 9, 10, 11, 1, 4, 13, 16]

    public static func == (lhs: Cube3x3Cubie, rhs: Cube3x3Cubie) -> Bool {
        for i in 0 ..< 8 where lhs.cp[i] != rhs.cp[i] || lhs.co[i] != rhs.co[i] { return false }
        for i in 0 ..< 12 where lhs.ep[i] != rhs.ep[i] || lhs.eo[i] != rhs.eo[i] { return false }
        return true
    }

    public mutating func apply(_ move: Int) {
        let m = Self.moveCubies[move]
        let prevCP = cp
        let prevCO = co
        let prevEP = ep
        let prevEO = eo
        for i in 0 ..< 8 {
            let src = Int(m.cp[i])
            cp[i] = prevCP[src]
            co[i] = (prevCO[src] + m.co[i]) % 3
        }
        for i in 0 ..< 12 {
            let src = Int(m.ep[i])
            ep[i] = prevEP[src]
            eo[i] = prevEO[src] ^ m.eo[i]
        }
    }

    public var twist: Int {
        var v = 0
        for i in 0 ..< 7 { v = v * 3 + Int(co[i]) }
        return v
    }

    public var flip: Int {
        var v = 0
        for i in 0 ..< 11 { v = (v << 1) | Int(eo[i]) }
        return v
    }

    public var slice: Int {
        var idx = 0
        var k = 1
        for pos in stride(from: 11, through: 0, by: -1) where ep[pos] >= 8 {
            let q = 11 - pos
            if q >= k { idx += Self.comb(q, k) }
            k += 1
        }
        return idx
    }

    public var cpIndex: Int { Self.permToIndex8(cp) }

    public var udEdgesIndex: Int { Self.permToIndex8(InlineArray { ep[$0] }) }

    public var slicePermIndex: Int {
        var idx = 0
        for i in 0 ..< 4 {
            var smaller = 0
            for j in (i + 1) ..< 4 where ep[8 + j] < ep[8 + i] { smaller += 1 }
            idx = idx * (4 - i) + smaller
        }
        return idx
    }

    public static func permToIndex8(_ perm: InlineArray<8, UInt8>) -> Int {
        var idx = 0
        for i in 0 ..< 8 {
            var smaller = 0
            for j in (i + 1) ..< 8 where perm[j] < perm[i] { smaller += 1 }
            idx = idx * (8 - i) + smaller
        }
        return idx
    }

    public static func indexToPerm(_ index: Int, count: Int) -> [UInt8] {
        var elems = (0 ..< count).map(UInt8.init)
        var out = [UInt8](repeating: 0, count: count)
        var fact = 1
        if count > 2 {
            for i in 2 ..< count { fact *= i }
        }
        var rem = index
        for i in 0 ..< count {
            let divisor = count - 1 - i
            let q = divisor > 0 ? rem / fact : 0
            if divisor > 0 {
                rem %= fact
                fact /= divisor
            }
            out[i] = elems.remove(at: q)
        }
        return out
    }

    public static func comb(_ n: Int, _ k: Int) -> Int {
        guard k >= 0, k <= n else { return 0 }
        if k == 0 || k == n { return 1 }
        var res = 1
        let m = min(k, n - k)
        for i in 0 ..< m {
            res = res * (n - i) / (i + 1)
        }
        return res
    }
}

extension Cube3x3Cubie {
    static let cornerStickers: [(Int, Int, Int)] = buildCornerStickers()
    static let edgeStickers: [(Int, Int)] = buildEdgeStickers()
    static let cornerSignatures: [UInt16: Int] = buildCornerSignatures()
    static let edgeSignatures: [UInt16: (id: Int, ori: UInt8)] = buildEdgeSignatures()
    static let moveCubies: [Cube3x3Cubie] = buildMoveCubies()

    public static func extract(from stickers: some Collection<UInt8>) -> Cube3x3Cubie? {
        guard stickers.count == 48 else { return nil }
        let arr = Array(stickers)
        var cubie = Cube3x3Cubie.solved
        var cMask = 0
        var coSum = 0
        for pos in 0 ..< 8 {
            let t = cornerStickers[pos]
            let c0 = arr[t.0], c1 = arr[t.1], c2 = arr[t.2]
            let o: UInt8
            let sig: UInt16
            if c0 == 2 || c0 == 3 {
                o = 0; sig = pack3(c0, c1, c2)
            } else if c1 == 2 || c1 == 3 {
                o = 1; sig = pack3(c1, c2, c0)
            } else if c2 == 2 || c2 == 3 {
                o = 2; sig = pack3(c2, c0, c1)
            } else {
                return nil
            }
            guard let cid = cornerSignatures[sig], (cMask & (1 << cid)) == 0 else { return nil }
            cMask |= 1 << cid
            cubie.cp[pos] = UInt8(cid)
            cubie.co[pos] = o
            coSum += Int(o)
        }
        guard coSum % 3 == 0 else { return nil }
        var eMask = 0
        var eoSum = 0
        for pos in 0 ..< 12 {
            let pair = edgeStickers[pos]
            guard let hit = edgeSignatures[pack2(arr[pair.0], arr[pair.1])], (eMask & (1 << hit.id)) == 0 else { return nil }
            eMask |= 1 << hit.id
            cubie.ep[pos] = UInt8(hit.id)
            cubie.eo[pos] = hit.ori
            eoSum += Int(hit.ori)
        }
        guard eoSum % 2 == 0 else { return nil }
        return cubie
    }

    public var hasValidParity: Bool {
        var cInv = 0
        for i in 0 ..< 8 {
            for j in (i + 1) ..< 8 where cp[i] > cp[j] { cInv += 1 }
        }
        var eInv = 0
        for i in 0 ..< 12 {
            for j in (i + 1) ..< 12 where ep[i] > ep[j] { eInv += 1 }
        }
        return (cInv & 1) == (eInv & 1)
    }

    private static func buildCornerStickers() -> [(Int, Int, Int)] {
        let s = CubeGeometry.stickers3x3
        var out: [(Int, Int, Int)] = []
        for sx in [1, -1] {
            for sy in [1, -1] {
                for sz in [1, -1] {
                    let sY = s.firstIndex { $0.normal == SIMD3(0, sy, 0) && $0.position.x == sx * 2 && $0.position.z == sz * 2 } ?? 0
                    let sX = s.firstIndex { $0.normal == SIMD3(sx, 0, 0) && $0.position.y == sy * 2 && $0.position.z == sz * 2 } ?? 0
                    let sZ = s.firstIndex { $0.normal == SIMD3(0, 0, sz) && $0.position.x == sx * 2 && $0.position.y == sy * 2 } ?? 0
                    out.append(sx * sy * sz == 1 ? (sY, sZ, sX) : (sY, sX, sZ))
                }
            }
        }
        return out
    }

    private static func findEdge(
        in s: [CubeGeometry.Sticker],
        normA: SIMD3<Int>,
        normB: SIMD3<Int>,
        pos: SIMD3<Int>
    ) -> (Int, Int) {
        let a = s.firstIndex { $0.normal == normA && $0.position == pos &+ normA } ?? 0
        let b = s.firstIndex { $0.normal == normB && $0.position == pos &+ normB } ?? 0
        return (a, b)
    }

    private static func buildEdgeStickers() -> [(Int, Int)] {
        let s = CubeGeometry.stickers3x3
        var out: [(Int, Int)] = []
        for sy in [1, -1] {
            for sx in [1, -1] {
                out.append(findEdge(in: s, normA: SIMD3(0, sy, 0), normB: SIMD3(sx, 0, 0), pos: SIMD3(sx * 2, sy * 2, 0)))
            }
            for sz in [1, -1] {
                out.append(findEdge(in: s, normA: SIMD3(0, sy, 0), normB: SIMD3(0, 0, sz), pos: SIMD3(0, sy * 2, sz * 2)))
            }
        }
        for sx in [1, -1] {
            for sz in [1, -1] {
                out.append(findEdge(in: s, normA: SIMD3(0, 0, sz), normB: SIMD3(sx, 0, 0), pos: SIMD3(sx * 2, 0, sz * 2)))
            }
        }
        return out
    }

    private static func buildCornerSignatures() -> [UInt16: Int] {
        let solved = (0 ..< 48).map { UInt8($0 / 8) }
        var map: [UInt16: Int] = [:]
        for (cid, t) in cornerStickers.enumerated() {
            map[pack3(solved[t.0], solved[t.1], solved[t.2])] = cid
        }
        return map
    }

    private static func buildEdgeSignatures() -> [UInt16: (id: Int, ori: UInt8)] {
        let solved = (0 ..< 48).map { UInt8($0 / 8) }
        var map: [UInt16: (id: Int, ori: UInt8)] = [:]
        for (eid, pair) in edgeStickers.enumerated() {
            map[pack2(solved[pair.0], solved[pair.1])] = (eid, 0)
            map[pack2(solved[pair.1], solved[pair.0])] = (eid, 1)
        }
        return map
    }

    private static func buildMoveCubies() -> [Cube3x3Cubie] {
        let base = (0 ..< 48).map { UInt8($0 / 8) }
        return (0 ..< 18).map { move in
            let offset = move * 48
            let moved = (0 ..< 48).map { base[Int(CubeGeometry.moves3x3[offset + $0])] }
            return extract(from: moved) ?? .solved
        }
    }

    private static func pack3(_ a: UInt8, _ b: UInt8, _ c: UInt8) -> UInt16 {
        UInt16(a) | (UInt16(b) << 3) | (UInt16(c) << 6)
    }

    private static func pack2(_ a: UInt8, _ b: UInt8) -> UInt16 {
        UInt16(a) | (UInt16(b) << 3)
    }
}

public struct Cube3x3KociembaTables: Sendable {
    public static let shared = Cube3x3KociembaTables.build()

    public let twistMove: [UInt16]
    public let flipMove: [UInt16]
    public let sliceMove: [UInt16]
    public let cpMove: [UInt16]
    public let udEdgesMove: [UInt16]
    public let spMove: [UInt16]
    public let twistSlicePrune: [UInt8]
    public let flipSlicePrune: [UInt8]
    public let cpSpPrune: [UInt8]
    public let udSpPrune: [UInt8]

    public var byteCount: Int {
        (twistMove.count + flipMove.count + sliceMove.count + cpMove.count + udEdgesMove.count + spMove.count) * 2
            + twistSlicePrune.count + flipSlicePrune.count + cpSpPrune.count + udSpPrune.count
    }

    public func nibble(in table: [UInt8], at index: Int) -> Int {
        let byte = table[index >> 1]
        return (index & 1) == 0 ? Int(byte & 0x0F) : Int(byte >> 4)
    }

    private static func setNibble(_ value: Int, in table: inout [UInt8], at index: Int) {
        let byteIdx = index >> 1
        if (index & 1) == 0 {
            table[byteIdx] = (table[byteIdx] & 0xF0) | UInt8(value & 0x0F)
        } else {
            table[byteIdx] = (table[byteIdx] & 0x0F) | UInt8((value & 0x0F) << 4)
        }
    }

    private static func readNibble(in table: [UInt8], at index: Int) -> Int {
        let byte = table[index >> 1]
        return (index & 1) == 0 ? Int(byte & 0x0F) : Int(byte >> 4)
    }

    private static func build() -> Cube3x3KociembaTables {
        let twM = buildTwistMove()
        let flM = buildFlipMove()
        let slM = buildSliceMove()
        let cpM = buildPermMove(count: 8, isCorner: true)
        let udM = buildPermMove(count: 8, isCorner: false)
        let spM = buildSlicePermMove()
        let tsP = buildPrune(n1: 2187, n2: 495, move1: twM, move2: slM, moveCount: 18)
        let fsP = buildPrune(n1: 2048, n2: 495, move1: flM, move2: slM, moveCount: 18)
        let csP = buildPrune(n1: 40320, n2: 24, move1: cpM, move2: spM, moveCount: 10)
        let usP = buildPrune(n1: 40320, n2: 24, move1: udM, move2: spM, moveCount: 10)
        return Cube3x3KociembaTables(
            twistMove: twM, flipMove: flM, sliceMove: slM,
            cpMove: cpM, udEdgesMove: udM, spMove: spM,
            twistSlicePrune: tsP, flipSlicePrune: fsP, cpSpPrune: csP, udSpPrune: usP
        )
    }

    private static func buildTwistMove() -> [UInt16] {
        var table = [UInt16](repeating: 0, count: 2187 * 18)
        for i in 0 ..< 2187 {
            var co = InlineArray<8, UInt8>(repeating: 0)
            var rem = i
            var sum = 0
            for k in stride(from: 6, through: 0, by: -1) {
                let d = rem % 3
                co[k] = UInt8(d)
                sum += d
                rem /= 3
            }
            co[7] = UInt8((3 - sum % 3) % 3)
            for m in 0 ..< 18 {
                let mc = Cube3x3Cubie.moveCubies[m]
                var v = 0
                for k in 0 ..< 7 {
                    let c = (co[Int(mc.cp[k])] + mc.co[k]) % 3
                    v = v * 3 + Int(c)
                }
                table[i * 18 + m] = UInt16(v)
            }
        }
        return table
    }

    private static func buildFlipMove() -> [UInt16] {
        var table = [UInt16](repeating: 0, count: 2048 * 18)
        for i in 0 ..< 2048 {
            var eo = InlineArray<12, UInt8>(repeating: 0)
            var rem = i
            var parity = 0
            for k in stride(from: 10, through: 0, by: -1) {
                let b = rem & 1
                eo[k] = UInt8(b)
                parity ^= b
                rem >>= 1
            }
            eo[11] = UInt8(parity)
            for m in 0 ..< 18 {
                let mc = Cube3x3Cubie.moveCubies[m]
                var v = 0
                for k in 0 ..< 11 {
                    let e = eo[Int(mc.ep[k])] ^ mc.eo[k]
                    v = (v << 1) | Int(e)
                }
                table[i * 18 + m] = UInt16(v)
            }
        }
        return table
    }

    private static func buildSliceMove() -> [UInt16] {
        var table = [UInt16](repeating: 0, count: 495 * 18)
        for i in 0 ..< 495 {
            var rem = i
            var isSlice = InlineArray<12, Bool>(repeating: false)
            for k in stride(from: 4, through: 1, by: -1) {
                var q = k - 1
                while Cube3x3Cubie.comb(q + 1, k) <= rem { q += 1 }
                rem -= Cube3x3Cubie.comb(q, k)
                isSlice[11 - q] = true
            }
            for m in 0 ..< 18 {
                let mc = Cube3x3Cubie.moveCubies[m]
                var idx = 0
                var k = 1
                for pos in stride(from: 11, through: 0, by: -1) where isSlice[Int(mc.ep[pos])] {
                    let q = 11 - pos
                    if q >= k { idx += Cube3x3Cubie.comb(q, k) }
                    k += 1
                }
                table[i * 18 + m] = UInt16(idx)
            }
        }
        return table
    }

    private static func buildPermMove(count: Int, isCorner: Bool) -> [UInt16] {
        var table = [UInt16](repeating: 0, count: 40_320 * 10)
        for i in 0 ..< 40_320 {
            let p = Cube3x3Cubie.indexToPerm(i, count: count)
            for (j, move) in Cube3x3Cubie.g1Moves.enumerated() {
                let mc = Cube3x3Cubie.moveCubies[move]
                var np = InlineArray<8, UInt8>(repeating: 0)
                for k in 0 ..< 8 {
                    let src = isCorner ? Int(mc.cp[k]) : Int(mc.ep[k])
                    np[k] = p[src]
                }
                table[i * 10 + j] = UInt16(Cube3x3Cubie.permToIndex8(np))
            }
        }
        return table
    }

    private static func buildSlicePermMove() -> [UInt16] {
        var table = [UInt16](repeating: 0, count: 24 * 10)
        for i in 0 ..< 24 {
            let p = Cube3x3Cubie.indexToPerm(i, count: 4)
            for (j, move) in Cube3x3Cubie.g1Moves.enumerated() {
                let mc = Cube3x3Cubie.moveCubies[move]
                var np = InlineArray<4, UInt8>(repeating: 0)
                for k in 0 ..< 4 { np[k] = p[Int(mc.ep[8 + k]) - 8] }
                var idx = 0
                for a in 0 ..< 4 {
                    var smaller = 0
                    for b in (a + 1) ..< 4 where np[b] < np[a] { smaller += 1 }
                    idx = idx * (4 - a) + smaller
                }
                table[i * 10 + j] = UInt16(idx)
            }
        }
        return table
    }

    private static func buildPrune(
        n1: Int,
        n2: Int,
        move1: [UInt16],
        move2: [UInt16],
        moveCount: Int
    ) -> [UInt8] {
        let total = n1 * n2
        var dist = [UInt8](repeating: 0xFF, count: (total + 1) / 2)
        setNibble(0, in: &dist, at: 0)
        var done = 1
        var depth = 0
        while done < total && depth < 14 {
            for idx in 0 ..< total where readNibble(in: dist, at: idx) == depth {
                let a = idx / n2
                let b = idx % n2
                let base1 = a * moveCount
                let base2 = b * moveCount
                for m in 0 ..< moveCount {
                    let nidx = Int(move1[base1 + m]) * n2 + Int(move2[base2 + m])
                    if readNibble(in: dist, at: nidx) == 15 {
                        setNibble(depth + 1, in: &dist, at: nidx)
                        done += 1
                    }
                }
            }
            depth += 1
        }
        return dist
    }
}
