public enum ChessMateSolver {
    static let mateScore = 10_000

    public static func forcedMateDistance(from position: Chess, maxMoves: Int = 5) -> Int? {
        guard position.outcome == .ongoing, maxMoves >= 1 else { return nil }
        let maxPlies = 2 * min(maxMoves, 5) - 1
        var budget = 1_500_000
        for plies in stride(from: 1, through: maxPlies, by: 2) {
            let score = negamax(
                position: position,
                depthLeft: plies,
                plyFromRoot: 0,
                alpha: mateScore - 100,
                beta: mateScore,
                budget: &budget
            )
            if score >= mateScore - 100 {
                return mateScore - score
            }
            if budget <= 0 { break }
        }
        return nil
    }

    public static func bestDefensiveReply(from position: Chess, maxDefenderPlies: Int = 8) -> Int? {
        guard position.outcome == .ongoing else { return nil }
        let moves = position.legalMoves()
        guard moves.count > 0 else { return nil }
        var budget = 1_000_000
        var bestAction = moves[0].action
        var bestScore = -20_000
        let depth = max(1, maxDefenderPlies)
        for index in 0 ..< moves.count {
            let move = moves[index]
            var next = position
            next.play(move)
            next.outcome = next.evaluateOutcome()
            let score = -negamax(
                position: next,
                depthLeft: depth - 1,
                plyFromRoot: 1,
                alpha: -20_000,
                beta: 20_000,
                budget: &budget
            )
            if score > bestScore {
                bestScore = score
                bestAction = move.action
            }
        }
        return bestAction
    }

    private static func negamax(
        position: Chess,
        depthLeft: Int,
        plyFromRoot: Int,
        alpha: Int,
        beta: Int,
        budget: inout Int
    ) -> Int {
        if position.outcome == .sideToMoveLost { return -mateScore + plyFromRoot }
        if position.outcome == .draw || depthLeft <= 0 || budget <= 0 { return 0 }
        budget -= 1
        let rawMoves = position.legalMoves()
        guard rawMoves.count > 0 else { return 0 }
        var low = alpha
        var best = -20_000
        let ordered = orderedMoveIndices(position: position, rawMoves: rawMoves, prioritizeChecks: depthLeft % 2 == 1 && depthLeft > 1)
        for orderIndex in ordered {
            var next = position
            next.play(rawMoves[orderIndex])
            next.outcome = next.evaluateOutcome()
            let score = -negamax(
                position: next,
                depthLeft: depthLeft - 1,
                plyFromRoot: plyFromRoot + 1,
                alpha: -beta,
                beta: -low,
                budget: &budget
            )
            if score > best { best = score }
            if score > low { low = score }
            if low >= beta { break }
        }
        return best
    }

    private static func orderedMoveIndices(
        position: Chess,
        rawMoves: ChessMoveList,
        prioritizeChecks: Bool
    ) -> [Int] {
        guard prioritizeChecks else { return Array(0 ..< rawMoves.count) }
        var checks: [Int] = []
        var rest: [Int] = []
        checks.reserveCapacity(rawMoves.count)
        rest.reserveCapacity(rawMoves.count)
        for index in 0 ..< rawMoves.count {
            var probe = position
            probe.play(rawMoves[index])
            let king = probe.kingSquare
            let givesCheck = king >= 0 && Chess.isAttacked(king, in: probe.board)
            if givesCheck { checks.append(index) } else { rest.append(index) }
        }
        return checks + rest
    }
}
