import BasaltEnvs
import Foundation

extension ArenaStore {
    public func solveCurrentPuzzleWithModel() async {
        guard !isThinking, let gateway = makeGateway() else { return }
        isThinking = true
        defer { isThinking = false }
        puzzlesAttempted += 1
        switch game {
        case .chess, .chess960:
            guard let puzzle = currentChessPuzzle() else { return }
            let is960 = puzzle.isChess960 || game == .chess960
            let prompts = is960
                ? ArenaNotationParser.chess960PuzzlePrompt(puzzle: puzzle)
                : ArenaNotationParser.chessPuzzlePrompt(puzzle: puzzle)
            await runPuzzleQuery(gateway: gateway, system: prompts.system, user: prompts.user) { reply in
                let check = is960
                    ? ArenaNotationParser.verifyChess960PuzzleResponse(reply, puzzle: puzzle)
                    : ArenaNotationParser.verifyChessPuzzleResponse(reply, puzzle: puzzle)
                applyChessVerification(puzzle: puzzle, ucis: check.ucis, solved: check.solved)
            }
        case .checkers:
            guard let puzzle = currentCheckersPuzzle() else { return }
            let prompts = ArenaNotationParser.checkersPuzzlePrompt(puzzle: puzzle)
            await runPuzzleQuery(gateway: gateway, system: prompts.system, user: prompts.user) { reply in
                let check = ArenaNotationParser.verifyCheckersPuzzleResponse(reply, puzzle: puzzle)
                applyCheckersVerification(puzzle: puzzle, hops: check.hops, solved: check.solved)
            }
        case .draughts100:
            guard let puzzle = currentDraughts100Puzzle() else { return }
            let prompts = ArenaNotationParser.draughts100PuzzlePrompt(puzzle: puzzle)
            await runPuzzleQuery(gateway: gateway, system: prompts.system, user: prompts.user) { reply in
                let check = ArenaNotationParser.verifyDraughts100PuzzleResponse(reply, puzzle: puzzle)
                applyDraughts100Verification(puzzle: puzzle, hops: check.hops, solved: check.solved)
            }
        }
    }

    public func replayExpectedSolution() {
        applyCurrentPuzzlePosition()
        switch game {
        case .chess, .chess960:
            guard let puzzle = currentChessPuzzle() else { return }
            for uci in puzzle.solutionUCI {
                if let action = try? chess.action(uci: Substring(uci)) {
                    performChessMove(action: action, uci: uci, actor: chess.whiteToMove ? "Solution (W)" : "Solution (B)")
                }
            }
        case .checkers:
            guard let puzzle = currentCheckersPuzzle() else { return }
            for hop in puzzle.solutionPDN {
                if let action = try? checkers.action(pdnHop: Substring(hop)) {
                    performCheckersHop(action: action, notation: hop, actor: "Solution")
                }
            }
        case .draughts100:
            guard let puzzle = currentDraughts100Puzzle() else { return }
            for hop in puzzle.solutionPDN {
                if let action = try? draughts100.action(pdnHop: Substring(hop)) {
                    performDraughts100Hop(action: action, notation: hop, actor: "Solution")
                }
            }
        }
    }
}
