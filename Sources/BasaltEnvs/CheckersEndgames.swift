public enum CheckersEndgames {
    public static func positions(maxPieces: Int) -> [Checkers] {
        guard maxPieces >= 2 else { return [] }
        var all: [Checkers] = []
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

    private static func place(_ counts: [Int], group: Int, from start: Int, boards: [UInt32], into all: inout [Checkers]) {
        guard group < 4 else {
            all.append(Checkers(ownMen: boards[0], ownKings: boards[1], opponentMen: boards[2], opponentKings: boards[3]))
            return
        }
        guard counts[group] > 0 else {
            place(counts, group: group + 1, from: 0, boards: boards, into: &all)
            return
        }
        let occupied = boards[0] | boards[1] | boards[2] | boards[3]
        let allowed = group == 0 ? 0 ..< 28 : group == 2 ? 4 ..< 32 : 0 ..< 32
        for square in allowed where square >= start && occupied & (1 << UInt32(square)) == 0 {
            var remaining = counts
            remaining[group] -= 1
            var next = boards
            next[group] |= 1 << UInt32(square)
            place(remaining, group: group, from: square + 1, boards: next, into: &all)
        }
    }

    public static func turns(from position: Checkers) -> [Checkers] {
        var results: [Checkers] = []
        position.legalMask.forEach { action in
            var next = position
            guard let result = try? next.step(action) else { return }
            results += result.sideToMoveChanged ? [next] : turns(from: next)
        }
        return results
    }

    public static func distances(maxPieces: Int) -> [CheckersKey: Int16] {
        let all = positions(maxPieces: maxPieces)
        var solved: [CheckersKey: Int16] = [:]
        var open: [(key: CheckersKey, successors: [CheckersKey])] = []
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
            var found: [(CheckersKey, Int16)] = []
            var rest: [(key: CheckersKey, successors: [CheckersKey])] = []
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

    private static func resolve(_ successors: [CheckersKey], at depth: Int16, in solved: [CheckersKey: Int16]) -> Int16? {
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
