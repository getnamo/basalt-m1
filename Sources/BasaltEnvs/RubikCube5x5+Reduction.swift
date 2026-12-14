private struct Cube5x5Reducer {
    let tables = Cube5x5Tables.shared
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

    func reduceAndSolve(_ cube: RubikCube5x5, maxTotalLength: Int = 140) throws(CubeSearchError) -> [Int] {
        try reduceWithLimit(cube, maxTotalLength: maxTotalLength)
    }

    private func solveCenters(_ st: inout [UInt8], orderIdx: Int, fast: Bool = false) throws(CubeSearchError) -> [Int] {
        var path: [Int] = []
        for (stageIdx, stage) in Cube5x5Tables.orders[orderIdx].enumerated() {
            let face = stage.face
            if stageIdx == 0 {
                path += beamStageZero(&st, face: face, maxBeam: fast ? 24 : 80)
            } else if stageIdx <= 2 {
                path += beamShortStage(&st, face: face, macros: tables.shortCenterMacros[orderIdx][stageIdx], maxBeam: fast ? 8 : 24)
            }
            for _ in 0 ..< 16 where Cube5x5Tables.countSolved(st, face: face, table: tables.cIndices) < 8 {
                let step = bestGainStep(
                    st, face: face, table: tables.cIndices,
                    macros: tables.fastCenterMacros[orderIdx][stageIdx], setupsList: [setups1, setups2]
                )
                guard let step else { break }
                st = Cube5x5Tables.apply5(st, seq: step)
                path += step
            }
            for _ in 0 ..< 16 where Cube5x5Tables.countSolved(st, face: face, table: tables.tIndices) < 4 {
                guard let step = bestGainStep(
                    st, face: face, table: tables.tIndices,
                    macros: tables.tFallbackMacros[orderIdx][stageIdx], setupsList: [setups1, setups2]
                ) else { throw .unsolvableState }
                st = Cube5x5Tables.apply5(st, seq: step)
                path += step
            }
            for _ in 0 ..< 16 where Cube5x5Tables.countSolved(st, face: face, table: tables.xIndices) < 4 {
                guard let step = bestGainStep(
                    st, face: face, table: tables.xIndices,
                    macros: tables.xFallbackMacros[orderIdx][stageIdx], setupsList: [setups1, setups2]
                ) else { throw .unsolvableState }
                st = Cube5x5Tables.apply5(st, seq: step)
                path += step
            }
            guard Cube5x5Tables.countSolved(st, face: face, table: tables.cIndices) == 8 else {
                throw .unsolvableState
            }
        }
        return path
    }

    private func stageZeroHeuristic(_ s: [UInt8], face: Int) -> Int {
        let solved = Cube5x5Tables.countSolved(s, face: face, table: tables.cIndices)
        let target = UInt8(face)
        var ready = 0
        for f in 0 ..< 6 where f != face {
            var count = 0
            for idx in tables.cIndices[f] where s[idx] == target { count += 1 }
            let weight = (f / 2 != face / 2) ? 4 : 1
            ready += count * weight + (count >= 2 && f / 2 != face / 2 ? 6 : 0)
        }
        return solved * 96 + ready
    }

    private func beamStageZero(_ st: inout [UInt8], face: Int, maxBeam: Int = 80) -> [Int] {
        let startCount = Cube5x5Tables.countSolved(st, face: face, table: tables.cIndices)
        if startCount == 8 { return [] }
        var beam: [(state: [UInt8], seq: [Int], solved: Int, score: Int)] = [
            (st, [], startCount, stageZeroHeuristic(st, face: face))
        ]
        var best = beam[0]
        for _ in 0 ..< (maxBeam <= 24 ? 8 : 14) {
            var next: [(state: [UInt8], seq: [Int], solved: Int, score: Int)] = []
            for node in beam {
                let last = node.seq.last
                for m in 0 ..< 36 {
                    if let l = last, !RubikCube5x5.isCanonical(m, after: l) { continue }
                    let ns = Cube5x5Tables.apply5(node.state, move: m)
                    let slv = Cube5x5Tables.countSolved(ns, face: face, table: tables.cIndices)
                    let nextSeq = node.seq + [m]
                    let cand = (ns, nextSeq, slv, stageZeroHeuristic(ns, face: face))
                    if slv > best.solved || (slv == best.solved && nextSeq.count < best.seq.count) { best = cand }
                    if slv == 8 { st = ns; return nextSeq }
                    next.append(cand)
                }
            }
            next.sort { $0.score > $1.score }
            var seen: Set<[UInt8]> = []
            beam = []
            for item in next where seen.insert(item.state).inserted {
                beam.append(item)
                if beam.count >= maxBeam { break }
            }
            if beam.isEmpty { break }
        }
        st = best.state
        return best.seq
    }

    private struct ShortStageNode {
        let state: [UInt8]
        let seq: [Int]
        let score: Int
        let len: Int
    }

    private func beamShortStage(_ st: inout [UInt8], face: Int, macros: [Macro5x5], maxBeam: Int = 24) -> [Int] {
        let startScore = Cube5x5Tables.countSolved(st, face: face, table: tables.cIndices)
        if startScore == 8 { return [] }
        var beam = [ShortStageNode(state: st, seq: [], score: startScore, len: 0)]
        var best = beam[0]
        var seen: Set<[UInt8]> = [st]
        for _ in 0 ..< (maxBeam <= 8 ? 4 : 8) {
            var next: [ShortStageNode] = []
            for node in beam {
                if let solved = expandShortStage(node: node, face: face, macros: macros, seen: &seen, next: &next) {
                    st = solved.state
                    return solved.seq
                }
            }
            if next.isEmpty { break }
            next.sort { ($0.score != $1.score) ? ($0.score > $1.score) : ($0.len < $1.len) }
            beam = Array(next.prefix(maxBeam))
            for cand in next where cand.score > best.score || (cand.score == best.score && cand.len < best.len) {
                best = cand
            }
        }
        st = best.state
        return best.seq
    }

    private func expandShortStage(
        node: ShortStageNode,
        face: Int,
        macros: [Macro5x5],
        seen: inout Set<[UInt8]>,
        next: inout [ShortStageNode]
    ) -> ShortStageNode? {
        for pre in setups1 {
            let sp = pre.isEmpty ? node.state : Cube5x5Tables.apply5(node.state, move: pre[0])
            for mac in macros where mac.seq.count <= 5 {
                if mac.seq.count == 1 && !pre.isEmpty && (mac.seq[0] % 6) < 3 { continue }
                let sc = Cube5x5Tables.countSolvedDirect(sp, perm: mac.perm, face: face, table: tables.cIndices)
                if sc < node.score { continue }
                let ns = Cube5x5Tables.apply5(sp, perm: mac.perm)
                if !seen.insert(ns).inserted { continue }
                let cand = ShortStageNode(state: ns, seq: node.seq + pre + mac.seq, score: sc, len: node.seq.count + pre.count + mac.seq.count)
                if sc == 8 { return cand }
                next.append(cand)
            }
        }
        return nil
    }
}

extension Cube5x5Reducer {
    private func bestGainStep(
        _ st: [UInt8],
        face: Int,
        table: [[Int]],
        macros: [Macro5x5],
        setupsList: [[[Int]]]
    ) -> [Int]? {
        let cur = Cube5x5Tables.countSolved(st, face: face, table: table)
        let target = UInt8(face)
        let indices = table[face]
        for setups in setupsList {
            var bestPre = -1
            var bestMac = -1
            var bestScore = -1.0
            for (preIdx, pre) in setups.enumerated() {
                let sp = pre.isEmpty ? st : Cube5x5Tables.apply5(st, seq: pre)
                let preLen = pre.count
                for macIdx in macros.indices {
                    let seqLen = macros[macIdx].seq.count
                    if seqLen == 1 && preLen > 0 && (macros[macIdx].seq[0] % 6) < 3 { continue }
                    var after = 0
                    for idx in indices where sp[Int(macros[macIdx].perm[idx])] == target { after += 1 }
                    let gain = after - cur
                    if gain > 0 {
                        let score = Double(gain) / Double(preLen + seqLen)
                        if score > bestScore {
                            bestScore = score
                            bestPre = preIdx
                            bestMac = macIdx
                        }
                    }
                }
            }
            if bestPre >= 0 { return setups[bestPre] + macros[bestMac].seq }
        }
        return nil
    }
}

extension Cube5x5Reducer {
    private func bestSolveEdges(_ startSt: [UInt8], fast: Bool = false) -> ([Int], [UInt8]) {
        var bestSeq: [Int]?
        var bestSt = startSt
        for ax in 0 ..< 3 {
            var st = startSt
            let seq = solveEdges(&st, axis: ax, fast: fast)
            guard pairedWings(st) == 24 else { continue }
            if fast { return (seq, st) }
            if bestSeq == nil || seq.count < (bestSeq?.count ?? Int.max) {
                bestSeq = seq
                bestSt = st
            }
        }
        return (bestSeq ?? [], bestSt)
    }

    private func solveEdges(_ st: inout [UInt8], axis ax: Int, fast: Bool = false) -> [Int] {
        var path = runFreeslice(&st, axis: ax, fast: fast)
        for _ in 0 ..< 48 where pairedWings(st) < 24 {
            let cur = pairedWings(st)
            let unp = unpairedEdgeIndices(st)
            if unp.count == 1 {
                let prep = moveUnpairedTo(unp, target: [tables.ufEdgeIndex])
                let hit = prep + tables.wingFlipMacro
                let nxt = Cube5x5Tables.apply5(st, seq: hit)
                guard pairedWings(nxt) > cur else { break }
                st = nxt
                path += hit
                continue
            }
            if unp.count == 2 {
                let hit = finishTwoEdges(st, unpaired: unp)
                let nxt = Cube5x5Tables.apply5(st, seq: hit)
                if pairedWings(nxt) > cur {
                    st = nxt
                    path += hit
                    continue
                }
            }
            if let step = bestEdgeStep(st, cur: cur) {
                st = Cube5x5Tables.apply5(st, seq: step)
                path += step
                continue
            }
            if unp.count == 2 {
                let parityFlip = moveUnpairedTo([unp[0]], target: [tables.ufEdgeIndex]) + tables.wingFlipMacro
                st = Cube5x5Tables.apply5(st, seq: parityFlip)
                path += parityFlip
                continue
            }
            break
        }
        return path
    }

    private struct FreesliceNode {
        let state: [UInt8]
        let seq: [Int]
        let offA: Int
        let offB: Int
        let pw: Int
        let score: Int
    }

    private func runFreeslice(_ st: inout [UInt8], axis ax: Int, fast: Bool = false) -> [Int] {
        let startPW = pairedWings(st)
        var beam = [FreesliceNode(
            state: st, seq: [], offA: 0, offB: 0, pw: startPW,
            score: freesliceScore(st, axis: ax, len: 0, offA: 0, offB: 0))]
        var best = beam[0]
        var seen: Set<[UInt8]> = [st]
        for _ in 0 ..< (fast ? 20 : 26) {
            var next: [FreesliceNode] = []
            for node in beam where node.pw < 22 {
                expandFreeslice(node: node, axis: ax, seen: &seen, next: &next)
            }
            if next.isEmpty { break }
            next.sort { $0.score > $1.score }
            beam = Array(next.prefix(fast ? 4 : 10))
            for cand in next where isBetterFreeslice(cand, than: best) { best = cand }
            if best.pw >= 22 { break }
        }
        let fa = ax * 2
        let fb = ax * 2 + 1
        var out = best.seq
        if best.offA != 0 { out.append(fa * 6 + 3 + (best.offA - 1)) }
        if best.offB != 0 { out.append(fb * 6 + 3 + (best.offB - 1)) }
        st = Cube5x5Tables.apply5(st, seq: out)
        return out
    }

    private func isBetterFreeslice(_ lhs: FreesliceNode, than rhs: FreesliceNode) -> Bool {
        if lhs.pw != rhs.pw { return lhs.pw > rhs.pw }
        let lCost = lhs.seq.count + (lhs.offA == 0 ? 0 : 1) + (lhs.offB == 0 ? 0 : 1)
        let rCost = rhs.seq.count + (rhs.offA == 0 ? 0 : 1) + (rhs.offB == 0 ? 0 : 1)
        return lCost < rCost
    }

    private func expandFreeslice(
        node: FreesliceNode,
        axis ax: Int,
        seen: inout Set<[UInt8]>,
        next: inout [FreesliceNode]
    ) {
        for (faceSlot, w, du) in tables.axisWides[ax] {
            let pw = pairedWingsAfterMove(node.state, move: w)
            if pw < node.pw { continue }
            let ns = Cube5x5Tables.apply5(node.state, move: w)
            if !seen.insert(ns).inserted { continue }
            let nA = faceSlot == 0 ? (node.offA + du) % 4 : node.offA
            let nB = faceSlot == 1 ? (node.offB + du) % 4 : node.offB
            let nseq = node.seq + [w]
            let sc = freesliceScore(ns, axis: ax, len: nseq.count, offA: nA, offB: nB)
            next.append(FreesliceNode(state: ns, seq: nseq, offA: nA, offB: nB, pw: pw, score: sc))
        }
        for ins in tables.axisInserts[ax] {
            let pw = pairedWingsDirect(node.state, perm: ins.perm)
            if pw < node.pw { continue }
            let ns = Cube5x5Tables.apply5(node.state, perm: ins.perm)
            if !seen.insert(ns).inserted { continue }
            let nseq = node.seq + ins.seq
            let sc = freesliceScore(ns, axis: ax, len: nseq.count, offA: node.offA, offB: node.offB)
            next.append(FreesliceNode(state: ns, seq: nseq, offA: node.offA, offB: node.offB, pw: pw, score: sc))
        }
    }

    private func freesliceScore(_ st: [UInt8], axis ax: Int, len: Int, offA: Int, offB: Int) -> Int {
        let pw = pairedWings(st)
        var bestNext = pw
        for (_, w, _) in tables.axisWides[ax] {
            let nw = pairedWingsAfterMove(st, move: w)
            if nw > bestNext { bestNext = nw }
        }
        var saved = 0
        for idx in tables.axisUDEdges[ax] {
            let e = tables.edges[idx]
            if st[e.wn.0] == st[e.mid.0] && st[e.wn.1] == st[e.mid.1] { saved += 1 }
            if st[e.wp.0] == st[e.mid.0] && st[e.wp.1] == st[e.mid.1] { saved += 1 }
        }
        let fix = (offA == 0 ? 0 : 1) + (offB == 0 ? 0 : 1)
        return pw * 120 + (bestNext - pw) * 70 + saved * 45 - (len + fix) * 14
    }
}

extension Cube5x5Reducer {
    private func bestEdgeStep(_ st: [UInt8], cur: Int) -> [Int]? {
        for macroList in [tables.shortEdgeMacros, tables.edgeMacros] {
            for setups in [setups1, setups2] {
                var bestPre = -1
                var bestMac = -1
                var bestScore = -1.0
                for (preIdx, pre) in setups.enumerated() {
                    let sp = pre.isEmpty ? st : Cube5x5Tables.apply5(st, seq: pre)
                    let preLen = pre.count
                    for macIdx in macroList.indices {
                        let gain = pairedWingsDirect(sp, perm: macroList[macIdx].perm) - cur
                        if gain > 0 {
                            let score = Double(gain) / Double(preLen + macroList[macIdx].seq.count)
                            if score > bestScore { bestScore = score; bestPre = preIdx; bestMac = macIdx }
                        }
                    }
                }
                if bestPre >= 0 { return setups[bestPre] + macroList[bestMac].seq }
            }
        }
        return nil
    }

    private func finishTwoEdges(_ st: [UInt8], unpaired: [Int]) -> [Int] {
        let prep = moveUnpairedTo(unpaired, target: [tables.frEdgeIndex, tables.blEdgeIndex])
        let sp = prep.isEmpty ? st : Cube5x5Tables.apply5(st, seq: prep)
        let cur = pairedWings(sp)
        for fin in tables.last2Finishers {
            let next = Cube5x5Tables.apply5(sp, seq: fin)
            if pairedWings(next) == 24 || unpairedEdgeIndices(next).count == 1 { return prep + fin }
        }
        for fin in tables.last2Finishers where pairedWings(Cube5x5Tables.apply5(sp, seq: fin)) > cur {
            return prep + fin
        }
        return prep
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

    private func pairedWings(_ st: [UInt8]) -> Int {
        var count = 0
        for e in tables.edges {
            if st[e.wn.0] == st[e.mid.0] && st[e.wn.1] == st[e.mid.1] { count += 1 }
            if st[e.wp.0] == st[e.mid.0] && st[e.wp.1] == st[e.mid.1] { count += 1 }
        }
        return count
    }

    private func pairedWingsDirect(_ st: [UInt8], perm: [UInt8]) -> Int {
        var count = 0
        for e in tables.edges {
            let m0 = st[Int(perm[e.mid.0])]
            let m1 = st[Int(perm[e.mid.1])]
            if st[Int(perm[e.wn.0])] == m0 && st[Int(perm[e.wn.1])] == m1 { count += 1 }
            if st[Int(perm[e.wp.0])] == m0 && st[Int(perm[e.wp.1])] == m1 { count += 1 }
        }
        return count
    }

    private func pairedWingsAfterMove(_ st: [UInt8], move: Int) -> Int {
        let base = move * 150
        var count = 0
        for e in tables.edges {
            let m0 = st[Int(CubeGeometry.moves5x5[base + e.mid.0])]
            let m1 = st[Int(CubeGeometry.moves5x5[base + e.mid.1])]
            if st[Int(CubeGeometry.moves5x5[base + e.wn.0])] == m0 && st[Int(CubeGeometry.moves5x5[base + e.wn.1])] == m1 { count += 1 }
            if st[Int(CubeGeometry.moves5x5[base + e.wp.0])] == m0 && st[Int(CubeGeometry.moves5x5[base + e.wp.1])] == m1 { count += 1 }
        }
        return count
    }

    private func unpairedEdgeIndices(_ st: [UInt8]) -> [Int] {
        var out: [Int] = []
        for (i, e) in tables.edges.enumerated() {
            let wnOK = st[e.wn.0] == st[e.mid.0] && st[e.wn.1] == st[e.mid.1]
            let wpOK = st[e.wp.0] == st[e.mid.0] && st[e.wp.1] == st[e.mid.1]
            if !(wnOK && wpOK) { out.append(i) }
        }
        return out
    }
}

extension Cube5x5Reducer {
    private func reduceWithLimit(_ cube: RubikCube5x5, maxTotalLength: Int) throws(CubeSearchError) -> [Int] {
        if maxTotalLength >= 200 {
            return try reduceAndSolveFast(cube, maxTotalLength: maxTotalLength)
        }
        return try reduceStandard(cube, maxTotalLength: 140, targetLength: 19, maxNodes: 2_000_000)
    }

    private func reduceStandard(
        _ cube: RubikCube5x5,
        maxTotalLength: Int,
        targetLength: Int,
        maxNodes: Int
    ) throws(CubeSearchError) -> [Int] {
        let start = (0 ..< 150).map { cube.stickers[$0] }
        var centerCandidates: [(orderIdx: Int, cSeq: [Int], st: [UInt8])] = []
        for orderIdx in Cube5x5Tables.orders.indices {
            var st = start
            if let cSeq = try? solveCenters(&st, orderIdx: orderIdx) {
                centerCandidates.append((orderIdx, cSeq, st))
            }
        }
        centerCandidates.sort { $0.cSeq.count < $1.cSeq.count }
        var best: [Int]?
        for entry in centerCandidates.prefix(3) {
            let (eSeq, solvedSt) = bestSolveEdges(entry.st)
            guard let cand = finishWith3x3(
                cSeq: entry.cSeq, eSeq: eSeq, solvedSt: solvedSt,
                targetLength: targetLength, maxNodes: maxNodes
            ) else { continue }
            if best == nil || cand.count < (best?.count ?? Int.max) { best = cand }
            if cand.count <= maxTotalLength { return cand }
        }
        if let best { return best }
        throw .unsolvableState
    }

    private func reduceAndSolveFast(_ cube: RubikCube5x5, maxTotalLength: Int) throws(CubeSearchError) -> [Int] {
        let start = (0 ..< 150).map { cube.stickers[$0] }
        var best: [Int]?
        for orderIdx in Cube5x5Tables.orders.indices {
            var st = start
            guard let cSeq = try? solveCenters(&st, orderIdx: orderIdx, fast: true) else { continue }
            let (eSeq, solvedSt) = bestSolveEdges(st, fast: true)
            guard let cand = finishWith3x3(
                cSeq: cSeq, eSeq: eSeq, solvedSt: solvedSt,
                targetLength: 22, maxNodes: 200_000
            ) else { continue }
            if best == nil || cand.count < (best?.count ?? Int.max) { best = cand }
            if cand.count <= maxTotalLength { return cand }
        }
        if let best { return best }
        return try reduceStandard(cube, maxTotalLength: maxTotalLength, targetLength: 22, maxNodes: 200_000)
    }

    private func finishWith3x3(
        cSeq: [Int],
        eSeq: [Int],
        solvedSt: [UInt8],
        targetLength: Int,
        maxNodes: Int
    ) -> [Int]? {
        guard pairedWings(solvedSt) == 24 else { return nil }
        let lifted = tables.map3to5.map { solvedSt[$0] }
        guard let cube3 = try? RubikCube(stickers: lifted),
              let res3 = try? cube3.solveTwoPhase(targetLength: targetLength, maxNodes: maxNodes) else { return nil }
        let kSeq = res3.moves.map { ($0 / 3) * 6 + ($0 % 3) }
        return CubeMoveNormalizer.normalizeOBTM(cSeq + eSeq + kSeq)
    }
}

extension RubikCube5x5 {
    public func solveReduction(maxTotalLength: Int = 140) throws(CubeSearchError) -> CubeSolveResult {
        let clock = ContinuousClock()
        let start = clock.now
        if isSolved {
            return CubeSolveResult(moves: [], isExactOptimal: true, lowerBound: 0, nodesExpanded: 1, elapsedSeconds: 0)
        }
        let reducer = Cube5x5Reducer()
        let moves = try reducer.reduceAndSolve(self, maxTotalLength: maxTotalLength)
        var cursor = self
        for m in moves { cursor.apply(m) }
        guard cursor.isSolved else {
            throw .verificationFailed("5x5 reduction did not reach solved state")
        }
        let d = start.duration(to: clock.now)
        let secs = Double(d.components.seconds) + Double(d.components.attoseconds) * 1e-18
        return CubeSolveResult(
            moves: moves, isExactOptimal: false, lowerBound: 0,
            nodesExpanded: moves.count, elapsedSeconds: secs)
    }
}
