extension PuzzleCorpusBuilder {
    public static func sampleDraughts100Candidates(seed: UInt64, count: Int) -> [Draughts100] {
        var rng = EnvRNG(seed: seed)
        var candidates: [Draughts100] = []
        candidates.reserveCapacity(count)
        for index in 0 ..< count {
            if index % 5 == 0 {
                var pos = Draughts100()
                let plies = Int.random(in: 8 ... 80, using: &rng)
                for _ in 0 ..< plies where pos.outcome == .ongoing {
                    if let action = pos.legalMask.randomAction(using: &rng) {
                        _ = try? pos.step(action)
                    }
                }
                if pos.outcome == .ongoing, pos.activeCaptureSquare < 0, let clean = try? Draughts100(pdn: pos.pdn) {
                    candidates.append(clean)
                }
            } else if let sparse = randomSparseDraughts100(using: &rng) {
                candidates.append(sparse)
            }
        }
        return candidates
    }

    private static func randomSparseDraughts100(using rng: inout EnvRNG) -> Draughts100? {
        var used: UInt64 = 0
        var ownMen: UInt64 = 0
        var ownKings: UInt64 = 0
        var oppMen: UInt64 = 0
        var oppKings: UInt64 = 0
        let ownCount = Int.random(in: 1 ... 5, using: &rng)
        let oppCount = Int.random(in: 1 ... 4, using: &rng)
        for _ in 0 ..< ownCount {
            let isKing = Bool.random(using: &rng)
            guard let sq = pickDraughts100Square(range: isKing ? 0 ..< 50 : 0 ..< 45, used: &used, using: &rng) else { continue }
            if isKing { ownKings |= (UInt64(1) << UInt64(sq)) } else { ownMen |= (UInt64(1) << UInt64(sq)) }
        }
        for _ in 0 ..< oppCount {
            let isKing = Bool.random(using: &rng)
            guard let sq = pickDraughts100Square(range: isKing ? 0 ..< 50 : 5 ..< 50, used: &used, using: &rng) else { continue }
            if isKing { oppKings |= (UInt64(1) << UInt64(sq)) } else { oppMen |= (UInt64(1) << UInt64(sq)) }
        }
        guard (ownMen | ownKings) != 0, (oppMen | oppKings) != 0 else { return nil }
        let pos = Draughts100(
            ownMen: ownMen, ownKings: ownKings, opponentMen: oppMen, opponentKings: oppKings,
            firstPlayerToMove: Bool.random(using: &rng)
        )
        return pos.outcome == .ongoing ? pos : nil
    }

    private static func pickDraughts100Square(
        range: Range<Int>,
        used: inout UInt64,
        using rng: inout EnvRNG
    ) -> Int? {
        for _ in 0 ..< 16 {
            let sq = Int.random(in: range, using: &rng)
            let bit = UInt64(1) << UInt64(sq)
            guard (used & bit) == 0 else { continue }
            used |= bit
            return sq
        }
        return nil
    }

    public static func solveDraughts100Puzzle(from pos: Draughts100, id: String, maxTurns: Int = 5) -> VerifiedDraughts100Puzzle? {
        guard pos.activeCaptureSquare < 0,
              let actions = Draughts100ForcedWinSolver.forcedWinActions(from: pos, maxTurns: maxTurns) else { return nil }
        var cursor = pos
        var hops: [String] = []
        hops.reserveCapacity(actions.count)
        for action in actions {
            guard let hop = cursor.pdnMove(forAction: action), (try? cursor.step(action)) != nil else { return nil }
            hops.append(hop)
        }
        let pdn = pos.pdn
        guard cursor.outcome == .sideToMoveLost, !hops.isEmpty,
              VerifiedDraughts100Puzzle.verify(pdn: pdn, solutionPDN: hops) else { return nil }
        return VerifiedDraughts100Puzzle(
            id: id,
            sideToMove: pos.firstPlayerToMove ? "white" : "black",
            winInPlies: hops.count,
            pdn: pdn,
            solutionPDN: hops
        )
    }
}
