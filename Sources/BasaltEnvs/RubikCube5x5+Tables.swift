import Foundation

struct Cube5x5Tables: Sendable {
    static let shared = Cube5x5Tables.build()

    let tIndices: [[Int]]
    let xIndices: [[Int]]
    let cIndices: [[Int]]
    let edges: [(wn: (Int, Int), mid: (Int, Int), wp: (Int, Int))]
    let map3to5: [Int]
    let outerMoves: [Int]
    let wideMoves: [Int]
    let fastCenterMacros: [[[Macro5x5]]]
    let shortCenterMacros: [[[Macro5x5]]]
    let tFallbackMacros: [[[Macro5x5]]]
    let xFallbackMacros: [[[Macro5x5]]]
    let shortEdgeMacros: [Macro5x5]
    let edgeMacros: [Macro5x5]
    let axisWides: [[(face: Int, move: Int, delta: Int)]]
    let axisInserts: [[Macro5x5]]
    let axisUDEdges: [[Int]]
    let edgePermOuter: [Int: [Int]]
    let last2Finishers: [[Int]]
    let wingFlipMacro: [Int]
    let frEdgeIndex: Int
    let blEdgeIndex: Int
    let ufEdgeIndex: Int

    static let orders: [[(face: Int, preserved: [Int])]] = [
        [(2, []), (3, [2]), (4, [2, 3]), (0, [2, 3, 4]), (5, [2, 3, 4, 0])],
        [(3, []), (2, [3]), (4, [3, 2]), (0, [3, 2, 4]), (5, [3, 2, 4, 0])],
        [(4, []), (5, [4]), (2, [4, 5]), (0, [4, 5, 2]), (3, [4, 5, 2, 0])],
        [(5, []), (4, [5]), (2, [5, 4]), (0, [5, 4, 2]), (3, [5, 4, 2, 0])],
        [(0, []), (1, [0]), (2, [0, 1]), (4, [0, 1, 2]), (3, [0, 1, 2, 4])],
        [(1, []), (0, [1]), (2, [1, 0]), (4, [1, 0, 2]), (3, [1, 0, 2, 4])],
    ]

    static func compose5(_ seq: [Int]) -> [UInt8] {
        var cur = Array(0 ..< UInt8(150))
        var buf = cur
        for move in seq {
            let base = move * 150
            for i in 0 ..< 150 { buf[i] = cur[Int(CubeGeometry.moves5x5[base + i])] }
            swap(&cur, &buf)
        }
        return cur
    }

    static func apply5(_ state: [UInt8], seq: [Int]) -> [UInt8] {
        var cur = state
        var buf = state
        for move in seq {
            let base = move * 150
            for i in 0 ..< 150 { buf[i] = cur[Int(CubeGeometry.moves5x5[base + i])] }
            swap(&cur, &buf)
        }
        return cur
    }

    static func countSolved(_ st: [UInt8], face: Int, table: [[Int]]) -> Int {
        let target = UInt8(face)
        var count = 0
        for idx in table[face] where st[idx] == target { count += 1 }
        return count
    }

    private static func build() -> Cube5x5Tables {
        let s5 = CubeGeometry.stickers5x5
        let (tIdx, xIdx, cIdx) = buildCenterIndices(s5)
        let edges = buildEdges(s5)
        let map3 = buildMap3to5(s5)
        let outer = (0 ..< 36).filter { ($0 % 6) < 3 }
        let wide = (0 ..< 36).filter { ($0 % 6) >= 3 }
        let slices = buildInnerSlices()
        let centerInput = Center5x5Input(cIdx: cIdx, tIdx: tIdx, xIdx: xIdx, outer: outer, wide: wide, slices: slices)
        let fastM = orders.map { $0.map { buildFastCenterMacros(input: centerInput, face: $0.face, preserved: $0.preserved) } }
        let shortM = fastM.map { $0.map { $0.filter { $0.seq.count <= 5 } } }
        let tFb = orders.map { $0.map { buildTFallback(input: centerInput, face: $0.face, preserved: $0.preserved) } }
        let xFb = orders.map { $0.map { buildXFallback(input: centerInput, face: $0.face, preserved: $0.preserved) } }
        let eMacros = buildEdgeMacros(cIdx: cIdx)
        let axWides: [[(face: Int, move: Int, delta: Int)]] = (0 ..< 3).map { ax in
            let fa = ax * 2
            let fb = ax * 2 + 1
            return [
                (0, fa * 6 + 5, 1), (0, fa * 6 + 4, 2), (0, fa * 6 + 3, 3),
                (1, fb * 6 + 5, 1), (1, fb * 6 + 4, 2), (1, fb * 6 + 3, 3),
            ]
        }
        let axIns = (0 ..< 3).map { buildAxisInserts(axis: $0) }
        let axUD: [[Int]] = (0 ..< 3).map { ax in
            edges.indices.filter { s5[edges[$0].mid.0].position[ax] != 0 || s5[edges[$0].mid.1].position[ax] != 0 }
        }
        let ePerm = buildEdgePermOuter(edges: edges, outer: outer)
        let fins = buildFinishers()
        let fr = edges.firstIndex { s5[$0.mid.0].position.x > 0 && s5[$0.mid.0].position.z > 0 && s5[$0.mid.0].position.y == 0 } ?? 4
        let bl = edges.firstIndex { s5[$0.mid.0].position.x < 0 && s5[$0.mid.0].position.z < 0 && s5[$0.mid.0].position.y == 0 } ?? 7
        let uf = edges.firstIndex { s5[$0.mid.0].position.y > 0 && s5[$0.mid.0].position.z > 0 && s5[$0.mid.0].position.x == 0 } ?? 2
        return Cube5x5Tables(
            tIndices: tIdx, xIndices: xIdx, cIndices: cIdx, edges: edges, map3to5: map3,
            outerMoves: outer, wideMoves: wide, fastCenterMacros: fastM, shortCenterMacros: shortM,
            tFallbackMacros: tFb, xFallbackMacros: xFb,
            shortEdgeMacros: eMacros.filter { $0.seq.count <= 5 }, edgeMacros: eMacros,
            axisWides: axWides, axisInserts: axIns, axisUDEdges: axUD, edgePermOuter: ePerm, last2Finishers: fins,
            wingFlipMacro: CubeGeometry.obtmSequence("Rw2 B2 U2 Lw U2 Rw' U2 Rw U2 F2 Rw F2 Lw' B2 Rw2"),
            frEdgeIndex: fr, blEdgeIndex: bl, ufEdgeIndex: uf)
    }

    private static func buildCenterIndices(_ s5: [CubeGeometry.Sticker]) -> ([[Int]], [[Int]], [[Int]]) {
        var t = [[Int]](repeating: [], count: 6)
        var x = [[Int]](repeating: [], count: 6)
        var c = [[Int]](repeating: [], count: 6)
        for (i, st) in s5.enumerated() {
            for face in 0 ..< 6 {
                let axis = face / 2
                let sign = face % 2 == 0 ? 1 : -1
                if st.normal[axis] == sign && st.position[axis] == sign * 5 {
                    let other = (0 ..< 3).filter { $0 != axis }.map { abs(st.position[$0]) }.sorted()
                    if other == [0, 2] { t[face].append(i); c[face].append(i) }
                    else if other == [2, 2] { x[face].append(i); c[face].append(i) }
                }
            }
        }
        return (t, x, c)
    }

    private static func buildEdges(_ s5: [CubeGeometry.Sticker]) -> [(wn: (Int, Int), mid: (Int, Int), wp: (Int, Int))] {
        var byPos: [SIMD3<Int>: Int] = [:]
        for (i, st) in s5.enumerated() { byPos[st.position] = i }
        var out: [(wn: (Int, Int), mid: (Int, Int), wp: (Int, Int))] = []
        for freeAxis in 0 ..< 3 {
            let a1 = (freeAxis + 1) % 3
            let a2 = (freeAxis + 2) % 3
            for s1 in [1, -1] {
                for s2 in [1, -1] {
                    var trip: [(Int, Int)] = []
                    for t in [-2, 0, 2] {
                        var p1 = SIMD3<Int>.zero; p1[a1] = s1 * 5; p1[a2] = s2 * 4; p1[freeAxis] = t
                        var p2 = SIMD3<Int>.zero; p2[a2] = s2 * 5; p2[a1] = s1 * 4; p2[freeAxis] = t
                        trip.append((byPos[p1] ?? 0, byPos[p2] ?? 0))
                    }
                    out.append((trip[0], trip[1], trip[2]))
                }
            }
        }
        return out
    }

    private static func buildMap3to5(_ s5: [CubeGeometry.Sticker]) -> [Int] {
        var byPos: [SIMD3<Int>: Int] = [:]
        for (i, st) in s5.enumerated() { byPos[st.position] = i }
        return CubeGeometry.stickers3x3.map { st in
            let axis = (0 ..< 3).first { st.normal[$0] != 0 } ?? 0
            var p5 = SIMD3<Int>.zero
            for a in 0 ..< 3 {
                p5[a] = a == axis ? st.position[a] * 5 / 3 : st.position[a] * 2
            }
            return byPos[p5] ?? 0
        }
    }

    private static func buildInnerSlices() -> [(face: Int, turn: Int, seq: [Int], inv: [Int])] {
        var out: [(face: Int, turn: Int, seq: [Int], inv: [Int])] = []
        for f in 0 ..< 6 {
            for t in 0 ..< 3 {
                let seq = [f * 6 + 3 + t, f * 6 + (2 - t)]
                let inv = [f * 6 + t, f * 6 + 3 + (2 - t)]
                out.append((f, t, seq, inv))
            }
        }
        return out
    }
}

extension Cube5x5Tables {
    private struct Center5x5Input {
        let cIdx: [[Int]]
        let tIdx: [[Int]]
        let xIdx: [[Int]]
        let outer: [Int]
        let wide: [Int]
        let slices: [(face: Int, turn: Int, seq: [Int], inv: [Int])]
    }

    private static func sortedMacros(_ values: Dictionary< [UInt8], Macro5x5 >.Values) -> [Macro5x5] {
        values.sorted {
            if $0.seq.count != $1.seq.count { return $0.seq.count < $1.seq.count }
            return $0.seq.lexicographicallyPrecedes($1.seq)
        }
    }

    private static func buildFastCenterMacros(
        input: Center5x5Input,
        face target: Int,
        preserved: [Int]
    ) -> [Macro5x5] {
        let allC = input.cIdx.flatMap { $0 }
        var seen: [[UInt8]: Macro5x5] = [:]
        func add(_ seq: [Int]) {
            let perm = compose5(seq)
            let res = perm.map { UInt8($0 / 25) }
            for f in preserved where countSolved(res, face: f, table: input.cIdx) != 8 { return }
            guard countSolved(res, face: target, table: input.cIdx) < 8 else { return }
            let key = allC.map { res[$0] }
            if let old = seen[key], old.seq.count <= seq.count { return }
            seen[key] = Macro5x5(seq: seq, perm: perm)
        }
        for m in 0 ..< 36 { add([m]) }
        if preserved.count <= 1 {
            for w1 in input.wide {
                for w2 in input.wide where w1 / 6 != w2 / 6 { add([w1, w2]) }
            }
        }
        for w in input.wide {
            let wi = RubikCube5x5.inverse(w)
            for o in input.outer where o / 6 == target { add([w, o, wi]) }
        }
        let tOuters = (0 ..< 3).map { target * 6 + $0 }
        for s in input.slices where s.face / 2 != target / 2 {
            for o in tOuters { add(s.seq + [o] + s.inv) }
        }
        for w in input.wide {
            let wi = RubikCube5x5.inverse(w)
            for o1 in input.outer where o1 / 6 != target {
                for o2 in tOuters {
                    add([w, o1, wi, o2, w, RubikCube5x5.inverse(o1), wi, RubikCube5x5.inverse(o2)])
                }
            }
        }
        return sortedMacros(seen.values)
    }

    private static func buildTFallback(
        input: Center5x5Input,
        face target: Int,
        preserved: [Int]
    ) -> [Macro5x5] {
        let allT = input.tIdx.flatMap { $0 }
        var seen: [[UInt8]: Macro5x5] = [:]
        func add(_ seq: [Int]) {
            let perm = compose5(seq)
            let res = perm.map { UInt8($0 / 25) }
            for f in preserved where countSolved(res, face: f, table: input.cIdx) != 8 { return }
            guard countSolved(res, face: target, table: input.tIdx) < 4 else { return }
            let key = allT.map { res[$0] }
            if let old = seen[key], old.seq.count <= seq.count { return }
            seen[key] = Macro5x5(seq: seq, perm: perm)
        }
        for w in input.wide {
            let wi = RubikCube5x5.inverse(w)
            for o in input.outer where o / 6 == target { add([w, o, wi]) }
        }
        let tOuters = (0 ..< 3).map { target * 6 + $0 }
        for w1 in input.wide where w1 / 12 != target / 2 {
            let w1i = RubikCube5x5.inverse(w1)
            for w2 in input.wide where w2 / 12 != target / 2 && (w2 / 6 == (w1 / 6 ^ 1) || w1 % 3 == 1) {
                let w2i = RubikCube5x5.inverse(w2)
                for o in tOuters {
                    let oi = RubikCube5x5.inverse(o)
                    add([w1, o, w2, oi, w1i, o, w2i, oi])
                }
            }
        }
        for s in input.slices where s.face / 2 != target / 2 {
            for o1 in input.outer where o1 / 6 != target {
                for o2 in tOuters {
                    add(s.seq + [o1] + s.inv + [o2] + s.seq + [RubikCube5x5.inverse(o1)] + s.inv + [RubikCube5x5.inverse(o2)])
                }
            }
        }
        return sortedMacros(seen.values)
    }

    private static func buildXFallback(
        input: Center5x5Input,
        face target: Int,
        preserved: [Int]
    ) -> [Macro5x5] {
        let allX = input.xIdx.flatMap { $0 }
        var seen: [[UInt8]: Macro5x5] = [:]
        func add(_ seq: [Int]) {
            let perm = compose5(seq)
            let res = perm.map { UInt8($0 / 25) }
            for f in 0 ..< 6 where countSolved(res, face: f, table: input.tIdx) != 4 { return }
            for f in preserved where countSolved(res, face: f, table: input.xIdx) != 4 { return }
            guard countSolved(res, face: target, table: input.xIdx) < 4 else { return }
            let key = allX.map { res[$0] }
            if let old = seen[key], old.seq.count <= seq.count { return }
            seen[key] = Macro5x5(seq: seq, perm: perm)
        }
        let tOuters = [target * 6, target * 6 + 1, target * 6 + 2]
        for w1 in input.wide where w1 / 12 != target / 2 {
            let w1i = RubikCube5x5.inverse(w1)
            for w2 in input.wide where w2 / 12 != target / 2 && (w2 / 6 == (w1 / 6 ^ 1) || w1 % 3 == 1) {
                let w2i = RubikCube5x5.inverse(w2)
                for o in tOuters {
                    let oi = RubikCube5x5.inverse(o)
                    add([w1, o, w2, oi, w1i, o, w2i, oi])
                }
            }
        }
        for s1 in input.slices where s1.face / 2 != target / 2 {
            for s2 in input.slices where s2.face / 2 != target / 2 && (s2.face == (s1.face ^ 1) || s1.turn == 1) {
                for o in tOuters {
                    let oi = RubikCube5x5.inverse(o)
                    add(s1.seq + [o] + s2.seq + [oi] + s1.inv + [o] + s2.inv + [oi])
                }
            }
        }
        return sortedMacros(seen.values)
    }
}

extension Cube5x5Tables {
    private static func buildEdgeMacros(cIdx: [[Int]]) -> [Macro5x5] {
        var seen: Set<[UInt8]> = []
        var out: [Macro5x5] = []
        let flip = CubeGeometry.obtmSequence("R U R' F R' F' R")
        for ax in 0 ..< 3 {
            let wides = (0 ..< 3).map { ax * 12 + 3 + $0 }
            let others = (0 ..< 6).filter { $0 / 2 != ax }
            var qs: [[Int]] = []
            for af in others {
                for at in [0, 2] {
                    let a = af * 6 + at
                    let ai = RubikCube5x5.inverse(a)
                    for bf in [ax * 2, ax * 2 + 1] {
                        for bt in 0 ..< 3 { qs.append([a, bf * 6 + bt, ai]) }
                    }
                }
            }
            if ax == 1 { qs.append(flip) }
            for w in wides {
                let wi = RubikCube5x5.inverse(w)
                for q in qs {
                    let seq = [w] + q + [wi]
                    let perm = compose5(seq)
                    let res = perm.map { UInt8($0 / 25) }
                    if (0 ..< 6).allSatisfy({ countSolved(res, face: $0, table: cIdx) == 8 }) {
                        if seen.insert(res).inserted { out.append(Macro5x5(seq: seq, perm: perm)) }
                    }
                }
            }
        }
        return out
    }

    private static func buildAxisInserts(axis ax: Int) -> [Macro5x5] {
        var out: [Macro5x5] = []
        let others = (0 ..< 6).filter { $0 / 2 != ax }
        for af in others {
            for at in [0, 2] {
                let a = af * 6 + at
                let ai = RubikCube5x5.inverse(a)
                for bf in [ax * 2, ax * 2 + 1] {
                    for bt in 0 ..< 3 {
                        let seq = [a, bf * 6 + bt, ai]
                        out.append(Macro5x5(seq: seq, perm: compose5(seq)))
                    }
                }
            }
        }
        return out
    }

    private static func buildEdgePermOuter(
        edges: [(wn: (Int, Int), mid: (Int, Int), wp: (Int, Int))],
        outer: [Int]
    ) -> [Int: [Int]] {
        var map: [Int: [Int]] = [:]
        for o in outer {
            var arr = [UInt8](repeating: 255, count: 150)
            for (ei, e) in edges.enumerated() {
                arr[e.wn.0] = UInt8(ei); arr[e.wn.1] = UInt8(ei)
                arr[e.mid.0] = UInt8(ei); arr[e.mid.1] = UInt8(ei)
                arr[e.wp.0] = UInt8(ei); arr[e.wp.1] = UInt8(ei)
            }
            let nxt = apply5(arr, seq: [o])
            var dstOf = [Int](repeating: 0, count: 12)
            for (dst, e) in edges.enumerated() { dstOf[Int(nxt[e.mid.0])] = dst }
            map[o] = dstOf
        }
        return map
    }

    private static func buildFinishers() -> [[Int]] {
        let m1 = CubeGeometry.obtmSequence("Uw2 R U R' F R' F' R Uw2")
        let m2 = CubeGeometry.obtmSequence("Dw2 R U R' F R' F' R Dw2")
        let m3 = CubeGeometry.obtmSequence("L2 Uw' R U R' F R' F' R Uw L2")
        let m4 = CubeGeometry.obtmSequence("L2 Dw R U R' F R' F' R Dw' L2")
        let ff = CubeGeometry.obtmSequence("R U R' F R' F' R")
        func inv(_ s: [Int]) -> [Int] { s.reversed().map(RubikCube5x5.inverse) }
        let ops = [m1, m2, m3, m4, ff]
        var list: [[Int]] = []
        for a in ops { list.append(inv(a)) }
        for a in ops { for b in ops { list.append(inv(a + b)) } }
        for a in ops.prefix(4) {
            for b in ops.prefix(4) {
                for c in ops.prefix(4) { list.append(inv(a + b + c)) }
            }
        }
        return list.sorted { $0.count < $1.count }
    }
}

extension Cube5x5Tables {
    static func apply5(_ state: [UInt8], move: Int) -> [UInt8] {
        var buf = [UInt8](repeating: 0, count: 150)
        let base = move * 150
        for i in 0 ..< 150 { buf[i] = state[Int(CubeGeometry.moves5x5[base + i])] }
        return buf
    }

    static func apply5(_ state: [UInt8], perm: [UInt8]) -> [UInt8] {
        var buf = [UInt8](repeating: 0, count: 150)
        for i in 0 ..< 150 { buf[i] = state[Int(perm[i])] }
        return buf
    }

    static func countSolvedDirect(_ state: [UInt8], perm: [UInt8], face: Int, table: [[Int]]) -> Int {
        let target = UInt8(face)
        var count = 0
        for idx in table[face] where state[Int(perm[idx])] == target { count += 1 }
        return count
    }
}
