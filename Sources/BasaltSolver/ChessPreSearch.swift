import BasaltEnvs
import Foundation

public struct ChessPreSearchResult: Sendable, Equatable {
    public let staticEvalCentipawns: Float
    public let qSearchCentipawns: Float
    public let searchScoreCentipawns: Float
    public let bestAction: Int
    public let isQuietPosition: Bool
    public let nodesVisited: Int

    public var absEvalQSearchDiff: Float {
        abs(staticEvalCentipawns - qSearchCentipawns)
    }

    public init(
        staticEvalCentipawns: Float,
        qSearchCentipawns: Float,
        searchScoreCentipawns: Float,
        bestAction: Int,
        isQuietPosition: Bool,
        nodesVisited: Int
    ) {
        self.staticEvalCentipawns = staticEvalCentipawns
        self.qSearchCentipawns = qSearchCentipawns
        self.searchScoreCentipawns = searchScoreCentipawns
        self.bestAction = bestAction
        self.isQuietPosition = isQuietPosition
        self.nodesVisited = nodesVisited
    }
}

public struct ChessPUCTVerificationResult: Sendable, Equatable {
    public let candidateAction: Int
    public let recommendedAction: Int
    public let candidateScoreCp: Float
    public let bestScoreCp: Float
    public let centipawnLoss: Float
    public let isTacticalBlunder: Bool

    public init(
        candidateAction: Int,
        recommendedAction: Int,
        candidateScoreCp: Float,
        bestScoreCp: Float,
        centipawnLoss: Float,
        isTacticalBlunder: Bool
    ) {
        self.candidateAction = candidateAction
        self.recommendedAction = recommendedAction
        self.candidateScoreCp = candidateScoreCp
        self.bestScoreCp = bestScoreCp
        self.centipawnLoss = centipawnLoss
        self.isTacticalBlunder = isTacticalBlunder
    }
}

public enum ChessPreSearch {
    private static let mateScore: Int32 = 20_000

    public static func quiescenceCentipawns(position: Chess, maxDepth: Int = 6) -> Int32 {
        var search = PreSearchContext(maxQDepth: max(0, maxDepth))
        let accum = ChessHalfKAv2Accumulator(position: position)
        return search.quiescence(
            position: position, accum: accum, alpha: -mateScore, beta: mateScore,
            depthRemaining: search.maxQDepth, ply: 0)
    }

    public static func preSearch(
        position: Chess,
        depth: Int = 2,
        qSearchDepth: Int = 4,
        quietThresholdCp: Float = 65.0
    ) -> ChessPreSearchResult {
        var search = PreSearchContext(maxQDepth: max(0, qSearchDepth))
        let accum = ChessHalfKAv2Accumulator(position: position)
        let staticCp = Float(ChessNNUELeafEvaluator.evaluateCentipawns(accumulator: accum, position: position))
        let qCp = Float(search.quiescence(
            position: position, accum: accum, alpha: -mateScore, beta: mateScore,
            depthRemaining: search.maxQDepth, ply: 0))
        let (searchCpInt, bestAction) = search.rootAlphaBeta(
            position: position, accum: accum, depth: max(1, depth))
        let diff = abs(staticCp - qCp)
        return ChessPreSearchResult(
            staticEvalCentipawns: staticCp,
            qSearchCentipawns: qCp,
            searchScoreCentipawns: Float(searchCpInt),
            bestAction: bestAction,
            isQuietPosition: diff <= quietThresholdCp,
            nodesVisited: search.nodesVisited)
    }

    public static func verifyPUCTChoice(
        position: Chess,
        candidateAction: Int,
        blunderThresholdCp: Float = 150.0,
        preSearchDepth: Int = 2,
        qSearchDepth: Int = 4
    ) -> ChessPUCTVerificationResult {
        let depth = max(1, preSearchDepth)
        var search = PreSearchContext(maxQDepth: max(0, qSearchDepth))
        let accum = ChessHalfKAv2Accumulator(position: position)
        let (bestInt, bestAction) = search.rootAlphaBeta(position: position, accum: accum, depth: depth)
        let bestScore = Float(bestInt)
        let candidateInt = search.evaluateSingleMove(
            position: position, accum: accum, action: candidateAction, depthRemaining: depth - 1)
        let candidateScore = Float(candidateInt)
        let loss = max(0, bestScore - candidateScore)
        return ChessPUCTVerificationResult(
            candidateAction: candidateAction,
            recommendedAction: bestAction,
            candidateScoreCp: candidateScore,
            bestScoreCp: bestScore,
            centipawnLoss: loss,
            isTacticalBlunder: loss >= blunderThresholdCp)
    }

    public static func makePositionRecord(
        position: Chess,
        outcomeZ: Float,
        qSearchDepth: Int = 4,
        tags: ChessPositionTags = ChessPositionTags()
    ) -> ChessPositionRecord {
        let accum = ChessHalfKAv2Accumulator(position: position)
        let evalCp = Float(ChessNNUELeafEvaluator.evaluateCentipawns(accumulator: accum, position: position))
        let qCp = Float(quiescenceCentipawns(position: position, maxDepth: qSearchDepth))
        return ChessPositionRecord(
            position: position,
            evalCentipawns: evalCp,
            qSearchCentipawns: qCp,
            outcomeZ: outcomeZ,
            tags: tags)
    }
}

private struct PreSearchContext {
    let maxQDepth: Int
    var nodesVisited = 0

    mutating func rootAlphaBeta(
        position: Chess,
        accum: ChessHalfKAv2Accumulator,
        depth: Int
    ) -> (score: Int32, bestAction: Int) {
        let moves = orderedActions(from: position, tacticalOnly: false)
        guard let first = moves.first else {
            return (terminalOrStatic(position: position, accum: accum, ply: 0), 0)
        }
        var alpha = -ChessPreSearchMateBounds.mateScore
        let beta = ChessPreSearchMateBounds.mateScore
        var bestAction = first
        var bestScore = alpha
        for action in moves {
            let score = evaluateSingleMove(
                position: position, accum: accum, action: action,
                alpha: alpha, beta: beta, depthRemaining: depth - 1)
            if score > bestScore {
                bestScore = score
                bestAction = action
            }
            if score > alpha { alpha = score }
        }
        return (bestScore, bestAction)
    }

    mutating func evaluateSingleMove(
        position: Chess,
        accum: ChessHalfKAv2Accumulator,
        action: Int,
        alpha: Int32 = -ChessPreSearchMateBounds.mateScore,
        beta: Int32 = ChessPreSearchMateBounds.mateScore,
        depthRemaining: Int
    ) -> Int32 {
        var child = position
        guard (try? child.step(action)) != nil else {
            return -ChessPreSearchMateBounds.mateScore
        }
        var childAcc = accum
        if let delta = position.boardDelta(forAction: action) {
            childAcc.applyDelta(delta, after: child)
        }
        return -alphaBeta(
            position: child, accum: childAcc, alpha: -beta, beta: -alpha,
            depthRemaining: depthRemaining, ply: 1)
    }

    mutating func alphaBeta(
        position: Chess,
        accum: ChessHalfKAv2Accumulator,
        alpha initialAlpha: Int32,
        beta: Int32,
        depthRemaining: Int,
        ply: Int
    ) -> Int32 {
        nodesVisited += 1
        if position.outcome != .ongoing {
            return terminalOrStatic(position: position, accum: accum, ply: ply)
        }
        if depthRemaining <= 0 {
            return quiescence(
                position: position, accum: accum, alpha: initialAlpha, beta: beta,
                depthRemaining: maxQDepth, ply: ply)
        }
        var alpha = initialAlpha
        var best = -ChessPreSearchMateBounds.mateScore
        for action in orderedActions(from: position, tacticalOnly: false) {
            var child = position
            guard (try? child.step(action)) != nil else { continue }
            var childAcc = accum
            if let delta = position.boardDelta(forAction: action) {
                childAcc.applyDelta(delta, after: child)
            }
            let score = -alphaBeta(
                position: child, accum: childAcc, alpha: -beta, beta: -alpha,
                depthRemaining: depthRemaining - 1, ply: ply + 1)
            if score > best { best = score }
            if score > alpha { alpha = score }
            if alpha >= beta { break }
        }
        return best
    }

    mutating func quiescence(
        position: Chess,
        accum: ChessHalfKAv2Accumulator,
        alpha initialAlpha: Int32,
        beta: Int32,
        depthRemaining: Int,
        ply: Int
    ) -> Int32 {
        nodesVisited += 1
        if position.outcome != .ongoing {
            return terminalOrStatic(position: position, accum: accum, ply: ply)
        }
        let inCheck = position.isChecked
        let standPat = ChessNNUELeafEvaluator.evaluateCentipawns(accumulator: accum, position: position)
        var alpha = initialAlpha
        if !inCheck {
            if standPat >= beta { return beta }
            if standPat > alpha { alpha = standPat }
        }
        if depthRemaining <= 0 { return standPat }
        let actions = orderedActions(from: position, tacticalOnly: !inCheck)
        if actions.isEmpty { return standPat }
        for action in actions {
            var child = position
            guard (try? child.step(action)) != nil else { continue }
            var childAcc = accum
            if let delta = position.boardDelta(forAction: action) {
                childAcc.applyDelta(delta, after: child)
            }
            let score = -quiescence(
                position: child, accum: childAcc, alpha: -beta, beta: -alpha,
                depthRemaining: depthRemaining - 1, ply: ply + 1)
            if score >= beta { return beta }
            if score > alpha { alpha = score }
        }
        return alpha
    }

    private func terminalOrStatic(
        position: Chess,
        accum: borrowing ChessHalfKAv2Accumulator,
        ply: Int
    ) -> Int32 {
        if position.outcome == .sideToMoveLost { return -(ChessPreSearchMateBounds.mateScore - Int32(ply)) }
        if position.outcome == .draw { return 0 }
        return ChessNNUELeafEvaluator.evaluateCentipawns(accumulator: accum, position: position)
    }

    private func orderedActions(from position: Chess, tacticalOnly: Bool) -> [Int] {
        var scored: [(action: Int, score: Int32)] = []
        position.legalMask.forEach { action in
            let isTactical = position.isTactical(action)
            if tacticalOnly && !isTactical { return }
            let mvScore = mvvLvaScore(action: action, on: position, isTactical: isTactical)
            scored.append((action, mvScore))
        }
        scored.sort { $0.score > $1.score }
        return scored.map(\.action)
    }

    private func mvvLvaScore(action: Int, on position: Chess, isTactical: Bool) -> Int32 {
        guard isTactical else { return 0 }
        let fromSq = action / 73
        let plane = action % 73
        let attacker = position.board[fromSq]
        let attackerVal = attacker > 0 ? Chess.pieceCentipawns(kind: attacker) : 100
        let victimSq = destinationSquare(from: fromSq, plane: plane)
        let victim = (0 ..< 64).contains(victimSq) ? position.board[victimSq] : 0
        let victimKind = victim > ChessPiece.opponent ? victim - ChessPiece.opponent : victim
        let victimVal = victimKind > 0 ? Chess.pieceCentipawns(kind: victimKind) : 100
        return 10_000 + victimVal * 10 - attackerVal
    }

    private func destinationSquare(from fromSq: Int, plane: Int) -> Int {
        let fromRank = fromSq / 8
        let fromFile = fromSq % 8
        if plane >= 64 {
            let nf = fromFile + (plane - 64) % 3 - 1
            let nr = fromRank + 1
            return (0 ..< 8).contains(nf) && (0 ..< 8).contains(nr) ? nr * 8 + nf : -1
        }
        if plane >= 56 {
            let k = Self.knightSteps[plane - 56]
            let nf = fromFile + k.0
            let nr = fromRank + k.1
            return (0 ..< 8).contains(nf) && (0 ..< 8).contains(nr) ? nr * 8 + nf : -1
        }
        let d = Self.queenSteps[plane / 7]
        let dist = (plane % 7) + 1
        let nf = fromFile + d.0 * dist
        let nr = fromRank + d.1 * dist
        return (0 ..< 8).contains(nf) && (0 ..< 8).contains(nr) ? nr * 8 + nf : -1
    }

    private static let knightSteps = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]
    private static let queenSteps = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]
}

private enum ChessPreSearchMateBounds {
    static let mateScore: Int32 = 20_000
}
