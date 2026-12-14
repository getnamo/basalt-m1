struct Macro4x4: Sendable {
    let seq: [Int]
    let perm: [UInt8]
}

struct Cube4x4Tables: Sendable {
    static let shared = Cube4x4Tables.build()

    let centerIndices: [[Int]]
    let edges: [((Int, Int), (Int, Int))]
    let map3to4: [Int]
    let orientations24: [[UInt8]]
    let outerMoves: [Int]
    let wideMoves: [Int]
    let centerMacrosByFace: [[[Macro4x4]]]
    let edgeMacros: [Macro4x4]
    let yWides: [(move: Int, delta: Int)]
    let yInserts: [[Int]]
    let edgePermOuter: [Int: [Int]]
    let last2Finishers: [[Int]]
    let ollMacro: [Int]
    let pllMacro: [Int]
    let frEdgeIndex: Int
    let blEdgeIndex: Int
    let ufEdgeIndex: Int

    static let orders: [[(face: Int, preserved: [Int])]] = [
        [(2, []), (3, [2]), (4, [2, 3]), (0, [2, 3, 4]), (5, [2, 3, 4, 0])],
        [(0, []), (1, [0]), (2, [0, 1]), (4, [0, 1, 2]), (3, [0, 1, 2, 4])],
    ]

    static func apply4(_ state: [UInt8], seq: [Int]) -> [UInt8] {
        var cur = state
        var buf = state
        for move in seq {
            let base = move * 96
            for i in 0 ..< 96 { buf[i] = cur[Int(CubeGeometry.moves4x4[base + i])] }
            swap(&cur, &buf)
        }
        return cur
    }

    static func centerCount(_ state: [UInt8], face: Int, color: UInt8, table: [[Int]]) -> Int {
        var count = 0
        for idx in table[face] where state[idx] == color { count += 1 }
        return count
    }

    private static func build() -> Cube4x4Tables {
        let s4 = CubeGeometry.stickers4x4
        let cIdx = buildCenterIndices(s4)
        let edges = buildEdges(s4)
        let map3 = buildMap3to4(s4)
        let outer = (0 ..< 36).filter { ($0 % 6) < 3 }
        let wide = (0 ..< 36).filter { ($0 % 6) >= 3 }
        let oris = buildOrientations(cIdx)
        let cMacros = orders.map { ord in ord.map { buildCenterMacros(cIdx: cIdx, preserved: $0.preserved, target: $0.face, outer: outer, wide: wide) } }
        let eMacros = buildEdgeMacros(cIdx: cIdx)
        let yW = [(CubeGeometry.obtmAction("Uw") ?? 14, 1), (CubeGeometry.obtmAction("Uw2") ?? 13, 2), (CubeGeometry.obtmAction("Uw'") ?? 12, 3)]
        let yIns = buildYInserts()
        let ePerm = buildEdgePermOuter(edges: edges, outer: outer)
        let fins = buildFinishers()
        let fr = edges.firstIndex { s4[$0.0.0].position.x > 0 && s4[$0.0.0].position.z > 0 && abs(s4[$0.0.0].position.y) == 1 } ?? 4
        let bl = edges.firstIndex { s4[$0.0.0].position.x < 0 && s4[$0.0.0].position.z < 0 && abs(s4[$0.0.0].position.y) == 1 } ?? 7
        let uf = edges.firstIndex { s4[$0.0.0].position.y > 0 && s4[$0.0.0].position.z > 0 && abs(s4[$0.0.0].position.x) == 1 } ?? 2
        return Cube4x4Tables(
            centerIndices: cIdx, edges: edges, map3to4: map3, orientations24: oris,
            outerMoves: outer, wideMoves: wide, centerMacrosByFace: cMacros, edgeMacros: eMacros,
            yWides: yW, yInserts: yIns, edgePermOuter: ePerm, last2Finishers: fins,
            ollMacro: CubeGeometry.obtmSequence("Rw2 B2 U2 Lw U2 Rw' U2 Rw U2 F2 Rw F2 Lw' B2 Rw2"),
            pllMacro: CubeGeometry.obtmSequence("Rw2 R2 U2 Rw2 R2 Uw2 Rw2 R2 Uw2 U2"),
            frEdgeIndex: fr, blEdgeIndex: bl, ufEdgeIndex: uf)
    }

    private static func buildCenterIndices(_ s4: [CubeGeometry.Sticker]) -> [[Int]] {
        var out = [[Int]](repeating: [], count: 6)
        for (i, st) in s4.enumerated() {
            for face in 0 ..< 6 {
                let axis = face / 2
                let sign = face % 2 == 0 ? 1 : -1
                if st.normal[axis] == sign && st.position[axis] == sign * 4 {
                    let other = (0 ..< 3).filter { $0 != axis }.map { abs(st.position[$0]) }
                    if other == [1, 1] { out[face].append(i) }
                }
            }
        }
        return out
    }

    private static func buildEdges(_ s4: [CubeGeometry.Sticker]) -> [((Int, Int), (Int, Int))] {
        var byPos: [SIMD3<Int>: Int] = [:]
        for (i, st) in s4.enumerated() { byPos[st.position] = i }
        var out: [((Int, Int), (Int, Int))] = []
        for freeAxis in 0 ..< 3 {
            let a1 = (freeAxis + 1) % 3
            let a2 = (freeAxis + 2) % 3
            for s1 in [1, -1] {
                for s2 in [1, -1] {
                    var wings: [(Int, Int)] = []
                    for t in [-1, 1] {
                        var p1 = SIMD3<Int>.zero; p1[a1] = s1 * 4; p1[a2] = s2 * 3; p1[freeAxis] = t
                        var p2 = SIMD3<Int>.zero; p2[a2] = s2 * 4; p2[a1] = s1 * 3; p2[freeAxis] = t
                        wings.append((byPos[p1] ?? 0, byPos[p2] ?? 0))
                    }
                    out.append((wings[0], wings[1]))
                }
            }
        }
        return out
    }

    private static func buildMap3to4(_ s4: [CubeGeometry.Sticker]) -> [Int] {
        var byPos: [SIMD3<Int>: Int] = [:]
        for (i, st) in s4.enumerated() { byPos[st.position] = i }
        return CubeGeometry.stickers3x3.map { st in
            let axis = (0 ..< 3).first { st.normal[$0] != 0 } ?? 0
            var p4 = SIMD3<Int>.zero
            for a in 0 ..< 3 {
                if a == axis { p4[a] = st.position[a] * 4 / 3 }
                else if st.position[a] == 0 { p4[a] = 1 }
                else { p4[a] = st.position[a] * 3 / 2 }
            }
            return byPos[p4] ?? 0
        }
    }

    private static func buildOrientations(_ cIdx: [[Int]]) -> [[UInt8]] {
        let rots = [[3, 9], [15, 21], [27, 33]]
        var seen: Set<[UInt8]> = []
        var queue: [[UInt8]] = [(0 ..< 96).map { UInt8($0 / 16) }]
        var out: [[UInt8]] = []
        var head = 0
        while head < queue.count {
            let cur = queue[head]; head += 1
            let sig = (0 ..< 6).map { cur[cIdx[$0][0]] }
            guard seen.insert(sig).inserted else { continue }
            out.append(sig)
            for rot in rots { queue.append(apply4(cur, seq: rot)) }
        }
        return out
    }
}

extension Cube4x4Tables {
    private static func buildCenterMacros(
        cIdx: [[Int]],
        preserved: [Int],
        target: Int,
        outer: [Int],
        wide: [Int]
    ) -> [Macro4x4] {
        let solved = (0 ..< 96).map { UInt8($0 / 16) }
        let allC = cIdx.flatMap { $0 }
        var seen: [[UInt8]: [Int]] = [:]
        func add(_ seq: [Int]) {
            let res = apply4(solved, seq: seq)
            for f in preserved where centerCount(res, face: f, color: UInt8(f), table: cIdx) != 4 { return }
            guard centerCount(res, face: target, color: UInt8(target), table: cIdx) < 4 else { return }
            let key = allC.map { res[$0] }
            if let old = seen[key], old.count <= seq.count { return }
            seen[key] = seq
        }
        for m in 0 ..< 36 { add([m]) }
        if preserved.count <= 1 {
            for w in wide {
                for m2 in 0 ..< 36 where m2 / 3 != w / 3 { add([w, m2]) }
            }
        }
        for w in wide {
            let wi = RubikCube4x4.inverse(w)
            for o in outer where o / 6 == target { add([w, o, wi]) }
        }
        let tOuters = (0 ..< 3).map { target * 6 + $0 }
        for w in wide {
            let wi = RubikCube4x4.inverse(w)
            for o1 in outer where o1 / 6 != target {
                for o2 in tOuters {
                    add([w, o1, wi, o2, w, RubikCube4x4.inverse(o1), wi, RubikCube4x4.inverse(o2)])
                }
            }
        }
        return seen.values.map { Self.makeMacro($0) }
    }

    private static func buildEdgeMacros(cIdx: [[Int]]) -> [Macro4x4] {
        let solved = (0 ..< 96).map { UInt8($0 / 16) }
        var seen: Set<[UInt8]> = []
        var out: [Macro4x4] = []
        let flip = CubeGeometry.obtmSequence("R U R' F R' F' R")
        for ax in 0 ..< 3 {
            let wides = (0 ..< 3).map { ax * 12 + 3 + $0 }
            let others = (0 ..< 6).filter { $0 / 2 != ax }
            var qs: [[Int]] = []
            for af in others {
                for at in [0, 2] {
                    let a = af * 6 + at
                    let ai = RubikCube4x4.inverse(a)
                    for bf in [ax * 2, ax * 2 + 1] {
                        for bt in 0 ..< 3 { qs.append([a, bf * 6 + bt, ai]) }
                    }
                }
            }
            if ax == 1 { qs.append(flip) }
            for w in wides {
                let wi = RubikCube4x4.inverse(w)
                for q in qs {
                    let seq = [w] + q + [wi]
                    let res = apply4(solved, seq: seq)
                    if (0 ..< 6).allSatisfy({ centerCount(res, face: $0, color: UInt8($0), table: cIdx) == 4 }) {
                        if seen.insert(res).inserted { out.append(Self.makeMacro(seq)) }
                    }
                }
            }
        }
        return out
    }

    private static func buildYInserts() -> [[Int]] {
        var out: [[Int]] = []
        for af in [0, 1, 4, 5] {
            for at in [0, 2] {
                let a = af * 6 + at
                let ai = RubikCube4x4.inverse(a)
                for bf in [2, 3] {
                    for bt in 0 ..< 3 { out.append([a, bf * 6 + bt, ai]) }
                }
            }
        }
        return out
    }

    private static func buildEdgePermOuter(edges: [((Int, Int), (Int, Int))], outer: [Int]) -> [Int: [Int]] {
        var map: [Int: [Int]] = [:]
        for o in outer {
            var arr = [UInt8](repeating: 255, count: 96)
            for (ei, pair) in edges.enumerated() {
                arr[pair.0.0] = UInt8(ei); arr[pair.0.1] = UInt8(ei)
                arr[pair.1.0] = UInt8(ei); arr[pair.1.1] = UInt8(ei)
            }
            let nxt = apply4(arr, seq: [o])
            var dstOf = [Int](repeating: 0, count: 12)
            for (dst, pair) in edges.enumerated() {
                dstOf[Int(nxt[pair.0.0])] = dst
            }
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
        func inv(_ s: [Int]) -> [Int] { s.reversed().map(RubikCube4x4.inverse) }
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

extension Cube4x4Tables {
    static let identity4: [UInt8] = (0 ..< 96).map(UInt8.init)

    static func makeMacro(_ seq: [Int]) -> Macro4x4 {
        Macro4x4(seq: seq, perm: apply4(identity4, seq: seq))
    }

    static func centerCountDirect(
        _ state: [UInt8],
        perm: [UInt8],
        face: Int,
        color: UInt8,
        table: [[Int]]
    ) -> Int {
        var count = 0
        for idx in table[face] where state[Int(perm[idx])] == color { count += 1 }
        return count
    }
}

private struct Cube4x4Reducer {
    let tables = Cube4x4Tables.shared
    let setups1: [[Int]]
    let setups2: [[Int]]

    init() {
        setups1 = [[]] + tables.outerMoves.map { [$0] }
        var s2 = setups1
        for o1 in tables.outerMoves {
            for o2 in tables.outerMoves where o1 / 6 < o2 / 6 { s2.append([o1, o2]) }
        }
        setups2 = s2
    }

    func reduceAndSolve(_ cube: RubikCube4x4, maxTotalLength: Int) throws(CubeSearchError) -> [Int] {
        let startStickers = (0 ..< 96).map { cube.stickers[$0] }
        let rankedOris = tables.orientations24.sorted { lhs, rhs in
            matchSum(startStickers, ori: lhs) > matchSum(startStickers, ori: rhs)
        }
        var best: [Int]?
        for ori in rankedOris.prefix(6) {
            for orderIdx in Cube4x4Tables.orders.indices {
                guard let candidate = try? runCandidate(startStickers, ori: ori, orderIdx: orderIdx, maxTotalLength: maxTotalLength) else { continue }
                if best == nil || candidate.count < (best?.count ?? Int.max) {
                    best = candidate
                }
                if candidate.count <= maxTotalLength { return candidate }
            }
        }
        if let best { return best }
        throw .unsolvableState
    }

    private func runCandidate(_ start: [UInt8], ori: [UInt8], orderIdx: Int, maxTotalLength: Int) throws -> [Int] {
        var st = start
        var path: [Int] = []
        let cSeq = try solveCenters(&st, ori: ori, orderIdx: orderIdx)
        path += cSeq
        let eSeq = solveEdges(&st)
        path += eSeq
        var invOri = [UInt8](repeating: 0, count: 6)
        for f in 0 ..< 6 { invOri[Int(ori[f])] = UInt8(f) }
        var lifted = lift3x3(st, invOri: invOri)
        let firstCubie = Cube3x3Cubie.extract(from: lifted)
        let needsOLL = firstCubie.map { c in (0 ..< 12).reduce(0) { $0 + Int(c.eo[$1]) } % 2 != 0 } ?? true
        if needsOLL {
            st = Cube4x4Tables.apply4(st, seq: tables.ollMacro)
            path += tables.ollMacro
            lifted = lift3x3(st, invOri: invOri)
        }
        guard let cubie = (needsOLL ? Cube3x3Cubie.extract(from: lifted) : firstCubie) else {
            throw CubeSearchError.unsolvableState
        }
        if !cubie.hasValidParity {
            st = Cube4x4Tables.apply4(st, seq: tables.pllMacro)
            path += tables.pllMacro
            lifted = lift3x3(st, invOri: invOri)
        }
        let cube3 = try RubikCube(stickers: lifted)
        let res3 = try cube3.solveTwoPhase(targetLength: maxTotalLength >= 200 ? 22 : 21, maxNodes: maxTotalLength >= 200 ? 200_000 : 2_000_000)
        path += res3.moves.map { ($0 / 3) * 6 + ($0 % 3) }
        return CubeMoveNormalizer.normalizeOBTM(path)
    }

    private func solveCenters(_ st: inout [UInt8], ori: [UInt8], orderIdx: Int) throws -> [Int] {
        var path: [Int] = []
        let stages = Cube4x4Tables.orders[orderIdx]
        let macrosByStage = tables.centerMacrosByFace[orderIdx]
        for (stageIdx, stage) in stages.enumerated() {
            let face = stage.face
            let col = ori[face]
            let macros = macrosByStage[stageIdx]
            while Cube4x4Tables.centerCount(st, face: face, color: col, table: tables.centerIndices) < 4 {
                let cur = Cube4x4Tables.centerCount(st, face: face, color: col, table: tables.centerIndices)
                guard let step = bestCenterStep(st, face: face, col: col, cur: cur, macros: macros) else {
                    throw CubeSearchError.unsolvableState
                }
                st = Cube4x4Tables.apply4(st, seq: step)
                path += step
            }
        }
        return path
    }

    private func bestCenterStep(_ st: [UInt8], face: Int, col: UInt8, cur: Int, macros: [Macro4x4]) -> [Int]? {
        for setups in [setups1, setups2] {
            var best: [Int]?
            var bestScore = -1.0
            for pre in setups {
                let sp = pre.isEmpty ? st : Cube4x4Tables.apply4(st, seq: pre)
                for mac in macros {
                    if mac.seq.count == 1 && !pre.isEmpty { continue }
                    let gain = Cube4x4Tables.centerCountDirect(sp, perm: mac.perm, face: face, color: col, table: tables.centerIndices) - cur
                    if gain > 0 {
                        let cand = pre + mac.seq
                        let score = Double(gain) / Double(cand.count)
                        if score > bestScore { bestScore = score; best = cand }
                    }
                }
            }
            if let best { return best }
        }
        return nil
    }

    private func matchSum(_ st: [UInt8], ori: [UInt8]) -> Int {
        (0 ..< 6).reduce(0) { $0 + Cube4x4Tables.centerCount(st, face: $1, color: ori[$1], table: tables.centerIndices) }
    }

    private func lift3x3(_ st: [UInt8], invOri: [UInt8]) -> [UInt8] {
        tables.map3to4.map { invOri[Int(st[$0])] }
    }
}

extension Cube4x4Reducer {
    private func solveEdges(_ st: inout [UInt8]) -> [Int] {
        var path = runFreeslice(&st)
        for _ in 0 ..< 32 where pairedEdges(st) < 12 {
            let cur = pairedEdges(st)
            if cur == 10 {
                let hit = finishLastTwoEdges(st)
                let nxt = Cube4x4Tables.apply4(st, seq: hit)
                if pairedEdges(nxt) > cur {
                    st = nxt
                    path += hit
                    continue
                }
            }
            if cur == 11 {
                let hit = finishSingleFlippedEdge(st)
                let nxt = Cube4x4Tables.apply4(st, seq: hit)
                if pairedEdges(nxt) > cur {
                    st = nxt
                    path += hit
                    continue
                }
            }
            guard let step = bestEdgeStep(st, cur: cur) else { break }
            st = Cube4x4Tables.apply4(st, seq: step)
            path += step
        }
        return path
    }

    private func runFreeslice(_ st: inout [UInt8]) -> [Int] {
        var path: [Int] = []
        var uOff = 0
        let udSetups = [[]] + tables.outerMoves.filter { $0 / 12 == 1 }.map { [$0] }
        while pairedEdges(st) < 8 {
            let cur = pairedEdges(st)
            guard let (chosen, du) = bestFreesliceStep(st, cur: cur, pres: uOff == 0 ? setups1 : udSetups) else { break }
            st = Cube4x4Tables.apply4(st, seq: chosen)
            path += chosen
            uOff = (uOff + du) % 4
        }
        if uOff != 0 {
            let fixName = uOff == 1 ? "Uw'" : (uOff == 2 ? "Uw2" : "Uw")
            if let fix = CubeGeometry.obtmAction(fixName) {
                st = Cube4x4Tables.apply4(st, seq: [fix])
                path.append(fix)
            }
        }
        return path
    }

    private func bestFreesliceStep(_ st: [UInt8], cur: Int, pres: [[Int]]) -> ([Int], Int)? {
        var best: [Int]?
        var bestScore = -1.0
        var bestDu = 0
        for (w, du) in tables.yWides {
            let gain = pairedEdges(Cube4x4Tables.apply4(st, seq: [w])) - cur
            if gain > 0 && Double(gain) > bestScore { bestScore = Double(gain); best = [w]; bestDu = du }
        }
        if let best { return (best, bestDu) }
        for pre in pres {
            let sp = pre.isEmpty ? st : Cube4x4Tables.apply4(st, seq: pre)
            for (w, du) in tables.yWides {
                let sw = Cube4x4Tables.apply4(sp, seq: [w])
                let gW = pairedEdges(sw) - cur
                if gW > 0, Double(gW) / Double(pre.count + 1) > bestScore {
                    bestScore = Double(gW) / Double(pre.count + 1); best = pre + [w]; bestDu = du
                }
                for ins in tables.yInserts {
                    let gI = pairedEdges(Cube4x4Tables.apply4(sw, seq: ins)) - cur
                    let len = pre.count + 1 + ins.count
                    if gI > 0, Double(gI) / Double(len) > bestScore {
                        bestScore = Double(gI) / Double(len); best = pre + [w] + ins; bestDu = du
                    }
                }
            }
        }
        return best.map { ($0, bestDu) }
    }
}

extension Cube4x4Reducer {
    private func bestEdgeStep(_ st: [UInt8], cur: Int) -> [Int]? {
        for setups in [setups1, setups2] {
            var best: [Int]?
            var bestScore = -1.0
            for pre in setups {
                let sp = pre.isEmpty ? st : Cube4x4Tables.apply4(st, seq: pre)
                for mac in tables.edgeMacros {
                    let gain = pairedEdgesDirect(sp, perm: mac.perm) - cur
                    if gain > 0 {
                        let cand = pre + mac.seq
                        let sc = Double(gain) / Double(cand.count)
                        if sc > bestScore { bestScore = sc; best = cand }
                    }
                }
            }
            if let best { return best }
        }
        return nil
    }

    private func finishLastTwoEdges(_ st: [UInt8]) -> [Int] {
        let unpaired = unpairedIndices(st)
        let prep = moveUnpairedTo(unpaired, target: [tables.frEdgeIndex, tables.blEdgeIndex])
        let sp = prep.isEmpty ? st : Cube4x4Tables.apply4(st, seq: prep)
        for fin in tables.last2Finishers where pairedEdges(Cube4x4Tables.apply4(sp, seq: fin)) == 12 {
            return prep + fin
        }
        return prep
    }

    private func finishSingleFlippedEdge(_ st: [UInt8]) -> [Int] {
        let unpaired = unpairedIndices(st)
        let prep = moveUnpairedTo(unpaired, target: [tables.ufEdgeIndex])
        return prep + tables.ollMacro
    }

    private func moveUnpairedTo(_ unpaired: [Int], target: Set<Int>) -> [Int] {
        let start = unpaired.sorted()
        if Set(start) == target { return [] }
        var queue: [(pair: [Int], seq: [Int])] = [(start, [])]
        var seen: Set<[Int]> = [start]
        var head = 0
        while head < queue.count {
            let item = queue[head]; head += 1
            for o in tables.outerMoves {
                if let last = item.seq.last, o / 6 == last / 6 { continue }
                guard let perm = tables.edgePermOuter[o] else { continue }
                let np = item.pair.map { perm[$0] }.sorted()
                if Set(np) == target { return item.seq + [o] }
                if seen.insert(np).inserted { queue.append((np, item.seq + [o])) }
            }
        }
        return []
    }

    private func pairedEdges(_ st: [UInt8]) -> Int {
        var count = 0
        for (a, b) in tables.edges where st[a.0] == st[b.0] && st[a.1] == st[b.1] { count += 1 }
        return count
    }

    private func pairedEdgesDirect(_ st: [UInt8], perm: [UInt8]) -> Int {
        var count = 0
        for (a, b) in tables.edges
            where st[Int(perm[a.0])] == st[Int(perm[b.0])] && st[Int(perm[a.1])] == st[Int(perm[b.1])]
        {
            count += 1
        }
        return count
    }

    private func unpairedIndices(_ st: [UInt8]) -> [Int] {
        var out: [Int] = []
        for (i, pair) in tables.edges.enumerated() where !(st[pair.0.0] == st[pair.1.0] && st[pair.0.1] == st[pair.1.1]) {
            out.append(i)
        }
        return out
    }
}

extension RubikCube4x4 {
    public func solveReduction(maxTotalLength: Int = 95) throws(CubeSearchError) -> CubeSolveResult {
        let clock = ContinuousClock()
        let start = clock.now
        if isSolved {
            return CubeSolveResult(moves: [], isExactOptimal: true, lowerBound: 0, nodesExpanded: 1, elapsedSeconds: 0)
        }
        let reducer = Cube4x4Reducer()
        let moves = try reducer.reduceAndSolve(self, maxTotalLength: maxTotalLength)
        var cursor = self
        for m in moves { cursor.apply(m) }
        guard cursor.isSolved else {
            throw .verificationFailed("4x4 reduction did not reach solved state")
        }
        let d = start.duration(to: clock.now)
        let secs = Double(d.components.seconds) + Double(d.components.attoseconds) * 1e-18
        return CubeSolveResult(
            moves: moves, isExactOptimal: false, lowerBound: 0,
            nodesExpanded: moves.count, elapsedSeconds: secs)
    }
}
