extension PuzzleCorpusBuilder {
    public static func buildChess960Split<S: Sequence<String>>(
        csvLines: S, evalPerDepth: Int = 250, oneKPerDepth: Int = 250, tenKPerDepth: Int = 2500
    ) -> CorpusSplit<VerifiedChessPuzzle> {
        buildChessVariantSplit(
            csvLines: csvLines, isChess960: true,
            evalPerDepth: evalPerDepth, oneKPerDepth: oneKPerDepth, tenKPerDepth: tenKPerDepth)
    }

    public static func sampleChess960Candidates(
        seed: UInt64, split: DatasetSplit = .train, count: Int
    ) -> [(index: Int, position: Chess)] {
        let indices = DatasetSplit.fischerRandomIndices(for: split)
        guard !indices.isEmpty, count > 0 else { return [] }
        var rng = EnvRNG(seed: seed)
        var out: [(index: Int, position: Chess)] = []
        out.reserveCapacity(count)
        for item in 0 ..< count {
            let spIndex = indices[item % indices.count]
            guard var pos = try? Chess(fischerRandomIndex: spIndex) else { continue }
            let plies = Int.random(in: 6 ... 36, using: &rng)
            for _ in 0 ..< plies where pos.outcome == .ongoing {
                if let action = pos.legalMask.randomAction(using: &rng) {
                    _ = try? pos.step(action)
                }
            }
            if pos.outcome == .ongoing && pos.whiteToMove {
                out.append((spIndex, pos))
            }
        }
        return out
    }

    public static func solveChess960Puzzle(
        from pos: Chess, id: String, fischerRandomIndex: Int? = nil, maxMoves: Int = 3
    ) -> VerifiedChessPuzzle? {
        guard pos.whiteToMove, pos.outcome == .ongoing,
              let plies = ChessMateSolver.forcedMateDistance(from: pos, maxMoves: maxMoves),
              plies >= 3, plies % 2 == 1
        else { return nil }
        var cursor = pos
        var ucis: [String] = []
        for ply in 0 ..< plies where cursor.outcome == .ongoing {
            let action: Int?
            if ply % 2 == 0 {
                action = findForcingMateMove(from: cursor, remainingPlies: plies - ply)
            } else {
                action = ChessMateSolver.bestDefensiveReply(from: cursor, maxDefenderPlies: max(1, plies - ply))
            }
            guard let chosen = action, let uci = cursor.uci(forAction: chosen), (try? cursor.step(chosen)) != nil else {
                return nil
            }
            ucis.append(uci)
        }
        guard cursor.outcome == .sideToMoveLost, !ucis.isEmpty, ucis.count % 2 == 1 else { return nil }
        if let fischerRandomIndex {
            return VerifiedChessPuzzle(
                id: id,
                mateIn: (ucis.count + 1) / 2,
                rating: 1500,
                fen: pos.fen,
                solutionUCI: ucis,
                fischerRandomIndex: fischerRandomIndex
            )
        }
        return VerifiedChessPuzzle(
            id: id,
            mateIn: (ucis.count + 1) / 2,
            rating: 1500,
            fen: pos.fen,
            solutionUCI: ucis,
            game: "chess960"
        )
    }

    private static func findForcingMateMove(from pos: Chess, remainingPlies: Int) -> Int? {
        let maxMoves = max(1, (remainingPlies + 1) / 2)
        var bestAction: Int?
        pos.legalMask.forEach { action in
            guard bestAction == nil else { return }
            var next = pos
            guard (try? next.step(action)) != nil else { return }
            if remainingPlies == 1 {
                if next.outcome == .sideToMoveLost { bestAction = action }
            } else if isForcedMateForOpponentToDefend(next, remainingPlies: remainingPlies - 1, maxMoves: maxMoves) {
                bestAction = action
            }
        }
        return bestAction
    }

    private static func isForcedMateForOpponentToDefend(_ pos: Chess, remainingPlies: Int, maxMoves: Int) -> Bool {
        guard pos.outcome == .ongoing else { return pos.outcome == .sideToMoveLost }
        var allLeadToMate = true
        var count = 0
        pos.legalMask.forEach { reply in
            guard allLeadToMate else { return }
            count += 1
            var afterReply = pos
            guard (try? afterReply.step(reply)) != nil else { allLeadToMate = false; return }
            if remainingPlies <= 1 {
                allLeadToMate = false
            } else {
                let d = ChessMateSolver.forcedMateDistance(from: afterReply, maxMoves: max(1, (remainingPlies - 1 + 1) / 2))
                if d == nil || (d ?? Int.max) > remainingPlies - 1 {
                    allLeadToMate = false
                }
            }
        }
        return count > 0 && allLeadToMate
    }
}
