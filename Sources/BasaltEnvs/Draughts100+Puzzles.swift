public enum Draughts100ForcedWinSolver {
    static let lossScore = 10_000

    public static func forcedWinActions(from position: Draughts100, maxTurns: Int = 7) -> [Int]? {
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

    private static func extractLine(from start: Draughts100, maxTurns: Int, budget: inout Int) -> [Int]? {
        var current = start
        var actions: [Int] = []
        var turnsLeft = maxTurns
        var ply = 0
        while current.outcome == .ongoing, ply < maxTurns * 8 {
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

    private static func bestAction(for position: Draughts100, depthLeft: Int, plyFromRoot: Int, budget: inout Int) -> Int? {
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
        position: Draughts100,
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

public enum Draughts100Endgames {
    public static func positions(maxPieces: Int) -> [Draughts100] {
        guard maxPieces >= 2 else { return [] }
        var all: [Draughts100] = []
        for total in 2 ... maxPieces {
            for own in 1 ..< total {
                for ownKings in 0 ... own {
                    for opponentKings in 0 ... total - own {
                        let counts = [own - ownKings, ownKings, total - own - opponentKings, opponentKings]
                        place(counts, group: 0, from: 0, boards: [0, 0, 0, 0], into: &all)
                    }
                }
            }
        }
        return all
    }

    private static func place(_ counts: [Int], group: Int, from start: Int, boards: [UInt64], into all: inout [Draughts100]) {
        guard group < 4 else {
            all.append(Draughts100(ownMen: boards[0], ownKings: boards[1], opponentMen: boards[2], opponentKings: boards[3]))
            return
        }
        guard counts[group] > 0 else {
            place(counts, group: group + 1, from: 0, boards: boards, into: &all)
            return
        }
        let occupied = boards[0] | boards[1] | boards[2] | boards[3]
        let allowed = group == 0 ? 0 ..< 45 : group == 2 ? 5 ..< 50 : 0 ..< 50
        for square in allowed where square >= start && occupied & (UInt64(1) << UInt64(square)) == 0 {
            var remaining = counts
            remaining[group] -= 1
            var next = boards
            next[group] |= UInt64(1) << UInt64(square)
            place(remaining, group: group, from: square + 1, boards: next, into: &all)
        }
    }

    public static func turns(from position: Draughts100) -> [Draughts100] {
        var results: [Draughts100] = []
        position.legalMask.forEach { action in
            var next = position
            guard let result = try? next.step(action) else { return }
            results += result.sideToMoveChanged ? [next] : turns(from: next)
        }
        return results
    }

    public static func distances(maxPieces: Int) -> [Draughts100Key: Int16] {
        let all = positions(maxPieces: maxPieces)
        var solved: [Draughts100Key: Int16] = [:]
        var open: [(key: Draughts100Key, successors: [Draughts100Key])] = []
        for position in all {
            if position.outcome == .sideToMoveLost {
                solved[position.key] = 0
            } else {
                let successors = turns(from: position)
                for successor in successors where successor.outcome == .sideToMoveLost { solved[successor.key] = 0 }
                open.append((position.key, successors.map(\.key)))
            }
        }
        var depth: Int16 = 1
        var progressed = true
        while progressed {
            var found: [(Draughts100Key, Int16)] = []
            var rest: [(key: Draughts100Key, successors: [Draughts100Key])] = []
            for entry in open {
                if let value = resolve(entry.successors, at: depth, in: solved) {
                    found.append((entry.key, value))
                } else {
                    rest.append(entry)
                }
            }
            for (key, value) in found { solved[key] = value }
            progressed = !found.isEmpty
            open = rest
            depth += 1
        }
        return solved
    }

    private static func resolve(_ successors: [Draughts100Key], at depth: Int16, in solved: [Draughts100Key: Int16]) -> Int16? {
        var allWins = true
        for successor in successors {
            guard let value = solved[successor] else {
                allWins = false
                continue
            }
            if value <= 0 {
                if -value == depth - 1 { return depth }
                allWins = false
            }
        }
        return allWins && !successors.isEmpty ? -depth : nil
    }
}
