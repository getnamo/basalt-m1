import BasaltEnvs
import Foundation

public struct CheckersBallot: Sendable, Equatable {
    public let actions: [Int]
    public let start: Checkers

    public static func == (lhs: CheckersBallot, rhs: CheckersBallot) -> Bool {
        lhs.actions == rhs.actions && lhs.start.key == rhs.start.key
    }

    public init(actions: [Int], start: Checkers) {
        self.actions = actions
        self.start = start
    }
}

public enum CheckersBallots {
    public static let standardCount = 156

    public static func standard156() -> [CheckersBallot] {
        let root = Checkers()
        var candidates: [(absEval: Int, ballot: CheckersBallot)] = []
        var firstMoves: [Int] = []
        root.legalMask.forEach { firstMoves.append($0) }
        for a in firstMoves {
            var s1 = root
            guard (try? s1.step(a)) != nil else { continue }
            var secondMoves: [Int] = []
            s1.legalMask.forEach { secondMoves.append($0) }
            for b in secondMoves {
                var s2 = s1
                guard (try? s2.step(b)) != nil else { continue }
                var thirdMoves: [Int] = []
                s2.legalMask.forEach { thirdMoves.append($0) }
                for c in thirdMoves {
                    var s3 = s2
                    guard (try? s3.step(c)) != nil else { continue }
                    let score = alphabeta(position: s3, depth: 3, alpha: -10_000, beta: 10_000)
                    candidates.append((abs(score), CheckersBallot(actions: [a, b, c], start: s3)))
                }
            }
        }
        let ordered = candidates.sorted { lhs, rhs in
            if lhs.absEval != rhs.absEval { return lhs.absEval < rhs.absEval }
            return lhs.ballot.actions.lexicographicallyPrecedes(rhs.ballot.actions)
        }
        return Array(ordered.prefix(standardCount).map(\.ballot))
    }

    private static func alphabeta(position: Checkers, depth: Int, alpha: Int, beta: Int) -> Int {
        switch position.outcome {
        case .sideToMoveLost: return -9000 - depth
        case .solved: return 9000 + depth
        case .draw: return 0
        case .ongoing: break
        }
        guard depth > 0 else { return staticEval(position) }
        var a = alpha
        var best = -10_000
        var moves: [Int] = []
        position.legalMask.forEach { moves.append($0) }
        for m in moves {
            var next = position
            guard let res = try? next.step(m) else { continue }
            let val = res.sideToMoveChanged
                ? -alphabeta(position: next, depth: depth - 1, alpha: -beta, beta: -a)
                : alphabeta(position: next, depth: depth - 1, alpha: a, beta: beta)
            if val > best { best = val }
            if val > a { a = val }
            if a >= beta { break }
        }
        return best
    }

    private static func staticEval(_ p: Checkers) -> Int {
        let own = p.ownMen.nonzeroBitCount * 100 + p.ownKings.nonzeroBitCount * 160
        let opp = p.opponentMen.nonzeroBitCount * 100 + p.opponentKings.nonzeroBitCount * 160
        return own - opp
    }
}
