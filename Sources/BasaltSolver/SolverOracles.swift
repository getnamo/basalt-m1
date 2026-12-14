import BasaltEnvs
import Foundation

public struct SolverDatasetSplit<Item: Sendable>: Sendable {
    public let train: [Item]
    public let test: [Item]

    public init(items: [Item], testFraction: Double = 0.2, seed: UInt64 = 1, keyOf: (Item) -> String) {
        var seen: Set<String> = []
        var tr: [Item] = []
        var te: [Item] = []
        for item in items {
            let k = keyOf(item)
            guard seen.insert(k).inserted else { continue }
            var h = seed &+ 14_695_981_039_346_656_037
            for b in k.utf8 { h ^= UInt64(b); h &*= 1_099_511_628_211 }
            let unit = Double(h & 0xFFFF_FFFF) / Double(0x1_0000_0000)
            if unit < testFraction { te.append(item) } else { tr.append(item) }
        }
        self.train = tr
        self.test = te
    }
}

public enum ChessMateDefender {
    public static func isForcedMateWin(position: Chess, maxDefenderPlies: Int) -> Bool {
        mateIn(position: position, remainingSolverMoves: maxDefenderPlies) != nil
    }

    public static func mateIn(position: Chess, remainingSolverMoves: Int) -> Int? {
        if position.outcome == .sideToMoveLost { return 0 }
        guard position.outcome == .ongoing, remainingSolverMoves > 0 else { return nil }
        var actions: [Int] = []
        position.legalMask.forEach { actions.append($0) }
        var bestMate: Int?
        for action in actions {
            var afterSolver = position
            guard (try? afterSolver.step(action)) != nil else { continue }
            if afterSolver.outcome == .sideToMoveLost { return 1 }
            guard afterSolver.outcome == .ongoing, remainingSolverMoves > 1 else { continue }
            guard let worstReply = worstDefenderMate(afterSolver: afterSolver, remainingSolverMoves: remainingSolverMoves - 1) else {
                continue
            }
            let total = 1 + worstReply
            bestMate = bestMate.map { min($0, total) } ?? total
        }
        return bestMate
    }

    private static func worstDefenderMate(afterSolver: Chess, remainingSolverMoves: Int) -> Int? {
        var replies: [Int] = []
        afterSolver.legalMask.forEach { replies.append($0) }
        guard !replies.isEmpty else { return 0 }
        var maxDelay = 0
        for reply in replies {
            var nextPos = afterSolver
            guard (try? nextPos.step(reply)) != nil else { continue }
            guard let childMate = mateIn(position: nextPos, remainingSolverMoves: remainingSolverMoves) else {
                return nil
            }
            if childMate > maxDelay { maxDelay = childMate }
        }
        return maxDelay
    }
}

public enum SolverBellman {
    public struct ChildEstimate: Sendable {
        public let sideToMoveChanged: Bool
        public let outcome: EnvOutcome
        public let dWin: Float
        public let dLoss: Float

        public init(sideToMoveChanged: Bool, outcome: EnvOutcome, dWin: Float, dLoss: Float) {
            self.sideToMoveChanged = sideToMoveChanged
            self.outcome = outcome
            self.dWin = dWin
            self.dLoss = dLoss
        }
    }

    public static func bootstrapDistances(children: [ChildEstimate], isTwoPlayer: Bool = true, dCap: Float = 32.0) -> (dWin: Float, dLoss: Float) {
        guard !children.isEmpty else { return (dCap, 0) }
        var minWin = dCap
        var maxLoss: Float = 0
        for c in children {
            let terminalD: (win: Float, loss: Float)
            switch c.outcome {
            case .solved: terminalD = (0, dCap)
            case .sideToMoveLost: terminalD = (dCap, 0)
            case .draw: terminalD = (dCap, dCap)
            case .ongoing: terminalD = (c.dWin, c.dLoss)
            }
            let cost: Float = c.sideToMoveChanged ? 1.0 : 0.0
            let swap = isTwoPlayer && c.sideToMoveChanged
            let candWin = cost + (swap ? terminalD.loss : terminalD.win)
            let candLoss = cost + (swap ? terminalD.win : terminalD.loss)
            minWin = min(minWin, candWin)
            maxLoss = max(maxLoss, candLoss)
        }
        return (min(dCap, minWin), min(dCap, maxLoss))
    }

    public static func rubikTeacherValue(distance: Int) -> Float {
        max(-1.0, 1.0 - 2.0 * Float(max(0, distance)) / 20.0)
    }

    public static func raoBlackwellStepAdvantages(
        episodeReturns: [Float],
        stepCostRatios: [[Float]],
        expectedCostRatios: [[Float]],
        lambdaComp: Float = 0.01
    ) -> [[Float]] {
        let g = max(1, episodeReturns.count)
        let meanR = episodeReturns.reduce(0, +) / Float(g)
        let varR = episodeReturns.reduce(Float(0)) { acc, r in
            let d = r - meanR
            return acc + d * d
        } / Float(g)
        let stdR = sqrt(max(1e-6, varR))
        return zip(episodeReturns, zip(stepCostRatios, expectedCostRatios)).map { r, pair in
            let baseAdv = (r - meanR) / stdR
            return zip(pair.0, pair.1).map { cObs, cExp in
                baseAdv - lambdaComp * (cObs - cExp)
            }
        }
    }
}
