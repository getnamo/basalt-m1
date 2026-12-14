import BasaltEnvs
import Foundation

extension ArenaNotationParser {
    public static func draughts100MovePrompt(draughts: Draughts100, recentMoves: [String]) -> (system: String, user: String) {
        let side = draughts.firstPlayerToMove ? "White (W)" : "Black (B)"
        let legal = draughts.legalMovesPDN.map(\.notation).joined(separator: " ")
        let history = recentMoves.isEmpty ? "start" : recentMoves.suffix(12).joined(separator: " ")
        let system = "You are a strong International Draughts (10x10) engine. Reply with ONLY one legal PDN hop (e.g. 31-27 or 28x19)."
        let user = "PDN: \(draughts.pdn)\nSide to move: \(side)\nRecent hops: \(history)\nLegal PDN hops: \(legal)\nChoose the best legal hop:"
        return (system, user)
    }

    public static func draughts100PuzzlePrompt(puzzle: VerifiedDraughts100Puzzle) -> (system: String, user: String) {
        let system = "You are an International Draughts (10x10) tactical solver. Reply with space-separated PDN hops (e.g. 32x23 23x12) proving the forced win."
        let user = "PDN: \(puzzle.pdn)\nSide to move: \(puzzle.sideToMove)\nObjective: Forced win ending in \(puzzle.winInPlies) hops.\nOutput the PDN hop sequence:"
        return (system, user)
    }

    public static func extractDraughts100Hop(from response: String, draughts: Draughts100) -> (action: Int, notation: String)? {
        let legalMap = Dictionary(
            draughts.legalMovesPDN.map { ($0.notation.lowercased(), ($0.action, $0.notation)) },
            uniquingKeysWith: { first, _ in first }
        )
        for rawToken in tokenizeCheckers(response).reversed() {
            if let match = legalMap[rawToken] { return match }
        }
        return nil
    }

    public static func verifyDraughts100PuzzleResponse(
        _ response: String,
        puzzle: VerifiedDraughts100Puzzle
    ) -> (actions: [Int], hops: [String], solved: Bool) {
        guard var position = try? Draughts100(pdn: puzzle.pdn) else { return ([], [], false) }
        var actions: [Int] = []
        var hops: [String] = []
        for token in tokenizeCheckers(response) {
            if position.outcome != .ongoing || actions.count >= max(puzzle.winInPlies + 2, puzzle.solutionPDN.count) { break }
            guard let action = try? position.action(pdnHop: Substring(token)),
                  let hop = position.pdnMove(forAction: action),
                  let step = try? position.step(action) else {
                continue
            }
            actions.append(action)
            hops.append(hop)
            if step.outcome == .sideToMoveLost {
                return (actions, hops, true)
            }
        }
        return (actions, hops, false)
    }
}
