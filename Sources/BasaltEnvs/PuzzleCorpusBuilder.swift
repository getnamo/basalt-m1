public struct CorpusSplit<T: Sendable>: Sendable {
    public let train1k: [T]
    public let train10k: [T]
    public let train100k: [T]
    public let eval1k: [T]
}

public enum PuzzleCorpusBuilder {
    public static func buildChessSplit<S: Sequence<String>>(
        csvLines: S, evalPerDepth: Int = 250, oneKPerDepth: Int = 250, tenKPerDepth: Int = 2500
    ) -> CorpusSplit<VerifiedChessPuzzle> {
        buildChessVariantSplit(
            csvLines: csvLines, isChess960: nil,
            evalPerDepth: evalPerDepth, oneKPerDepth: oneKPerDepth, tenKPerDepth: tenKPerDepth)
    }

    static func buildChessVariantSplit<S: Sequence<String>>(
        csvLines: S, isChess960: Bool?, evalPerDepth: Int, oneKPerDepth: Int, tenKPerDepth: Int
    ) -> CorpusSplit<VerifiedChessPuzzle> {
        var buckets: [[VerifiedChessPuzzle]] = [[], [], [], []]
        var seenFEN: Set<String> = []
        let caps = [48_000, 52_000, 15_700, 3_500]
        for line in csvLines {
            guard !line.isEmpty,
                  let puzzle = verifiedPuzzle(csvLine: Substring(line), isChess960: isChess960),
                  (2 ... 5).contains(puzzle.mateIn)
            else { continue }
            let bucket = puzzle.mateIn - 2
            guard buckets[bucket].count < caps[bucket], seenFEN.insert(puzzle.fen).inserted else { continue }
            buckets[bucket].append(puzzle)
            if buckets[0].count >= 50_000 && buckets[1].count >= 50_000 && buckets[2].count >= 15_500 && buckets[3].count >= 3_500 {
                break
            }
        }
        return partitionChessBuckets(buckets: buckets, evalPerDepth: evalPerDepth, oneKPerDepth: oneKPerDepth, tenKPerDepth: tenKPerDepth)
    }

    static func verifiedPuzzle(csvLine: Substring, isChess960: Bool? = nil) -> VerifiedChessPuzzle? {
        guard let parsed = try? ChessPuzzle(csvLine: csvLine, isChess960: isChess960), parsed.start.whiteToMove else {
            return nil
        }
        var cursor = parsed.start
        var ucis: [String] = []
        ucis.reserveCapacity(parsed.solution.count)
        for action in parsed.solution {
            guard let uci = cursor.uci(forAction: action), (try? cursor.step(action)) != nil else { return nil }
            ucis.append(uci)
        }
        guard cursor.outcome == .sideToMoveLost else { return nil }
        let rating = Int(csvLine.split(separator: ",", omittingEmptySubsequences: false).dropFirst(3).first ?? "") ?? 1500
        if let spIndex = parsed.fischerRandomIndex {
            return VerifiedChessPuzzle(
                id: parsed.identifier,
                mateIn: parsed.mateIn,
                rating: rating,
                fen: parsed.start.fen,
                solutionUCI: ucis,
                fischerRandomIndex: spIndex
            )
        }
        return VerifiedChessPuzzle(
            id: parsed.identifier,
            mateIn: parsed.mateIn,
            rating: rating,
            fen: parsed.start.fen,
            solutionUCI: ucis,
            game: parsed.isChess960 ? "chess960" : "chess"
        )
    }

    private static func partitionChessBuckets(
        buckets: [[VerifiedChessPuzzle]],
        evalPerDepth: Int,
        oneKPerDepth: Int,
        tenKPerDepth: Int
    ) -> CorpusSplit<VerifiedChessPuzzle> {
        var eval1k: [VerifiedChessPuzzle] = []
        var train1k: [VerifiedChessPuzzle] = []
        var train10k: [VerifiedChessPuzzle] = []
        var leftovers: [VerifiedChessPuzzle] = []
        for depthIndex in 0 ..< 4 {
            let list = buckets[depthIndex]
            let eCount = min(evalPerDepth, list.count)
            eval1k.append(contentsOf: list.prefix(eCount))
            let remAfterEval = list.dropFirst(eCount)
            let k1Count = min(oneKPerDepth, remAfterEval.count)
            train1k.append(contentsOf: remAfterEval.prefix(k1Count))
            let k10Count = min(tenKPerDepth, remAfterEval.count)
            train10k.append(contentsOf: remAfterEval.prefix(k10Count))
            leftovers.append(contentsOf: remAfterEval.dropFirst(k10Count))
        }
        let target10k = min(tenKPerDepth * 4, train10k.count + leftovers.count)
        let extra10k = max(0, target10k - train10k.count)
        let filled10k = train10k + Array(leftovers.prefix(extra10k))
        let target100k = min(tenKPerDepth * 40, train10k.count + leftovers.count)
        let extra100k = max(0, target100k - train10k.count)
        let train100k = train10k + Array(leftovers.prefix(extra100k))
        return CorpusSplit(train1k: train1k, train10k: filled10k, train100k: train100k, eval1k: eval1k)
    }

    public static func sampleCheckersCandidates(seed: UInt64, count: Int) -> [Checkers] {
        var rng = EnvRNG(seed: seed)
        var candidates: [Checkers] = []
        candidates.reserveCapacity(count)
        for index in 0 ..< count {
            if index % 5 == 0 {
                var pos = Checkers()
                let plies = Int.random(in: 8 ... 60, using: &rng)
                for _ in 0 ..< plies where pos.outcome == .ongoing {
                    if let action = pos.legalMask.randomAction(using: &rng) {
                        _ = try? pos.step(action)
                    }
                }
                if pos.outcome == .ongoing { candidates.append(pos) }
            } else {
                if let sparse = randomSparseCheckers(using: &rng) { candidates.append(sparse) }
            }
        }
        return candidates
    }

    private static func randomSparseCheckers(using rng: inout EnvRNG) -> Checkers? {
        var used: UInt32 = 0
        var ownMen: UInt32 = 0
        var ownKings: UInt32 = 0
        var oppMen: UInt32 = 0
        var oppKings: UInt32 = 0
        let ownCount = Int.random(in: 1 ... 4, using: &rng)
        let oppCount = Int.random(in: 1 ... 3, using: &rng)
        func pickSquare(allowBackRank: Bool) -> Int? {
            for _ in 0 ..< 16 {
                let sq = Int.random(in: 0 ..< 32, using: &rng)
                if used & (1 << UInt32(sq)) != 0 { continue }
                if !allowBackRank && sq >= 28 { continue }
                used |= (1 << UInt32(sq))
                return sq
            }
            return nil
        }
        for _ in 0 ..< ownCount {
            let isKing = Bool.random(using: &rng)
            guard let sq = pickSquare(allowBackRank: isKing) else { continue }
            if isKing { ownKings |= (1 << UInt32(sq)) } else { ownMen |= (1 << UInt32(sq)) }
        }
        for _ in 0 ..< oppCount {
            let isKing = Bool.random(using: &rng)
            guard let sq = pickSquare(allowBackRank: isKing) else { continue }
            if isKing { oppKings |= (1 << UInt32(sq)) } else { oppMen |= (1 << UInt32(sq)) }
        }
        guard (ownMen | ownKings) != 0, (oppMen | oppKings) != 0 else { return nil }
        let pos = Checkers(
            ownMen: ownMen, ownKings: ownKings, opponentMen: oppMen, opponentKings: oppKings,
            firstPlayerToMove: Bool.random(using: &rng)
        )
        return pos.outcome == .ongoing ? pos : nil
    }

    public static func solveCheckersPuzzle(from pos: Checkers, id: String, maxTurns: Int = 5) -> VerifiedCheckersPuzzle? {
        guard let actions = CheckersForcedWinSolver.forcedWinActions(from: pos, maxTurns: maxTurns) else { return nil }
        var cursor = pos
        var hops: [String] = []
        hops.reserveCapacity(actions.count)
        for action in actions {
            guard let hop = cursor.pdnMove(forAction: action), (try? cursor.step(action)) != nil else { return nil }
            hops.append(hop)
        }
        guard cursor.outcome == .sideToMoveLost, !hops.isEmpty else { return nil }
        return VerifiedCheckersPuzzle(
            id: id,
            sideToMove: pos.firstPlayerToMove ? "white" : "black",
            winInPlies: hops.count,
            pdn: pos.pdn,
            solutionPDN: hops
        )
    }
}
