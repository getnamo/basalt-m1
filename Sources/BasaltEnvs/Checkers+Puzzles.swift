public enum CheckersForcedWinSolver {
    static let lossScore = 10_000

    public static func forcedWinActions(from position: Checkers, maxTurns: Int = 7) -> [Int]? {
        guard position.outcome == .ongoing else { return nil }
        var budget = 100_000
        let rootScore = negamax(
            position: position,
            depthLeft: maxTurns,
            plyFromRoot: 0,
            alpha: lossScore - 500,
            beta: lossScore,
            budget: &budget
        )
        guard rootScore >= lossScore - 500 else { return nil }
        return extractLine(from: position, maxTurns: maxTurns, budget: &budget)
    }

    private static func extractLine(from start: Checkers, maxTurns: Int, budget: inout Int) -> [Int]? {
        var current = start
        var actions: [Int] = []
        var turnsLeft = maxTurns
        var ply = 0
        while current.outcome == .ongoing, ply < maxTurns * 4 {
            guard let chosen = bestAction(for: current, depthLeft: turnsLeft, plyFromRoot: ply, budget: &budget),
                  let stepResult = try? current.step(chosen) else {
                return nil
            }
            actions.append(chosen)
            ply += 1
            if stepResult.sideToMoveChanged { turnsLeft -= 1 }
            if turnsLeft < 0 { return nil }
        }
        return current.outcome == .sideToMoveLost ? actions : nil
    }

    private static func bestAction(for position: Checkers, depthLeft: Int, plyFromRoot: Int, budget: inout Int) -> Int? {
        var candidates: [Int] = []
        position.legalMask.forEach { candidates.append($0) }
        guard !candidates.isEmpty else { return nil }
        var best = candidates[0]
        var bestScore = -30_000
        for action in candidates {
            var next = position
            guard let step = try? next.step(action) else { continue }
            let score = step.sideToMoveChanged
                ? -negamax(position: next, depthLeft: depthLeft - 1, plyFromRoot: plyFromRoot + 1, alpha: -20_000, beta: 20_000, budget: &budget)
                : negamax(position: next, depthLeft: depthLeft, plyFromRoot: plyFromRoot + 1, alpha: -20_000, beta: 20_000, budget: &budget)
            if score > bestScore {
                bestScore = score
                best = action
            }
        }
        return best
    }

    private static func negamax(
        position: Checkers,
        depthLeft: Int,
        plyFromRoot: Int,
        alpha: Int,
        beta: Int,
        budget: inout Int
    ) -> Int {
        if position.outcome == .sideToMoveLost { return -lossScore + plyFromRoot }
        if position.outcome == .draw || depthLeft <= 0 || budget <= 0 { return 0 }
        budget -= 1
        var low = alpha
        var best = -20_000
        var stop = false
        position.legalMask.forEach { action in
            guard !stop else { return }
            var next = position
            guard let step = try? next.step(action) else { return }
            let value = step.sideToMoveChanged
                ? -negamax(position: next, depthLeft: depthLeft - 1, plyFromRoot: plyFromRoot + 1, alpha: -beta, beta: -low, budget: &budget)
                : negamax(position: next, depthLeft: depthLeft, plyFromRoot: plyFromRoot + 1, alpha: low, beta: beta, budget: &budget)
            if value > best { best = value }
            if value > low { low = value }
            if low >= beta { stop = true }
        }
        return best
    }
}
