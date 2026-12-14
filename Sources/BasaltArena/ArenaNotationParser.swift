import BasaltAppCore
import BasaltEnvs
import Foundation

public enum ArenaNotationParser {
    public static func chatRequest(model: String?, system: String, user: String) -> ChatRequest {
        var snapshot = ConversationSnapshot(id: ConversationID(), model: model, systemPrompt: system)
        snapshot.messages = [
            MessageSnapshot(id: MessageID(), role: .user, parts: [.text(user)]),
        ]
        return ChatRequest(snapshot)
    }

    public static func chessMovePrompt(chess: Chess, recentMoves: [String]) -> (system: String, user: String) {
        let side = chess.whiteToMove ? "White" : "Black"
        let legal = chess.legalMovesUCI.map(\.uci).joined(separator: " ")
        let history = recentMoves.isEmpty ? "startpos" : recentMoves.suffix(12).joined(separator: " ")
        let system = "You are a strong Chess engine. Reply with ONLY one legal UCI move (e.g. e2e4 or e7e8q) on the final line."
        let user = "FEN: \(chess.fen)\nSide to move: \(side)\nRecent moves: \(history)\nLegal UCI moves: \(legal)\nChoose the strongest move in UCI format:"
        return (system, user)
    }

    public static func checkersMovePrompt(checkers: Checkers, recentMoves: [String]) -> (system: String, user: String) {
        let side = checkers.firstPlayerToMove ? "White (W)" : "Black (B)"
        let legal = checkers.legalMovesPDN.map(\.notation).joined(separator: " ")
        let history = recentMoves.isEmpty ? "start" : recentMoves.suffix(12).joined(separator: " ")
        let system = "You are a strong English Checkers engine. Reply with ONLY one legal PDN hop (e.g. 22-18 or 18x11)."
        let user = "PDN: \(checkers.pdn)\nSide to move: \(side)\nRecent hops: \(history)\nLegal PDN hops: \(legal)\nChoose the best legal hop:"
        return (system, user)
    }

    public static func chessPuzzlePrompt(puzzle: VerifiedChessPuzzle) -> (system: String, user: String) {
        let system = "You are a Chess tactical puzzle solver. White is to move and has a forced checkmate in \(puzzle.mateIn) moves. Reply with space-separated UCI moves for the full forcing line (White move, Black reply, ..., White mate)."
        let user = "FEN: \(puzzle.fen)\nObjective: White to move, checkmate in \(puzzle.mateIn) moves.\nOutput the forcing UCI move sequence:"
        return (system, user)
    }

    public static func checkersPuzzlePrompt(puzzle: VerifiedCheckersPuzzle) -> (system: String, user: String) {
        let system = "You are an English Checkers tactical solver. Reply with space-separated PDN hops (e.g. 18x9 1-5) proving the forced win."
        let user = "PDN: \(puzzle.pdn)\nSide to move: \(puzzle.sideToMove)\nObjective: Forced win ending in \(puzzle.winInPlies) hops.\nOutput the PDN hop sequence:"
        return (system, user)
    }

    public static func extractChessMove(from response: String, chess: Chess) -> (action: Int, uci: String)? {
        let legalMap = Dictionary(chess.legalMovesUCI.map { ($0.uci.lowercased(), ($0.action, $0.uci)) }, uniquingKeysWith: { first, _ in first })
        for rawToken in tokenize(response).reversed() {
            if let match = legalMap[rawToken] { return match }
        }
        return nil
    }

    public static func extractCheckersHop(from response: String, checkers: Checkers) -> (action: Int, notation: String)? {
        let legalMap = Dictionary(checkers.legalMovesPDN.map { ($0.notation.lowercased(), ($0.action, $0.notation)) }, uniquingKeysWith: { first, _ in first })
        for rawToken in tokenizeCheckers(response).reversed() {
            if let match = legalMap[rawToken] { return match }
        }
        return nil
    }

    public static func verifyChessPuzzleResponse(
        _ response: String,
        puzzle: VerifiedChessPuzzle
    ) -> (actions: [Int], ucis: [String], solved: Bool) {
        guard var position = try? Chess(fen: puzzle.fen) else { return ([], [], false) }
        var actions: [Int] = []
        var ucis: [String] = []
        let expectedPlies = puzzle.mateIn * 2 - 1
        for token in tokenize(response) {
            if position.outcome != .ongoing || actions.count >= expectedPlies { break }
            guard let action = try? position.action(uci: Substring(token)),
                  let uci = position.uci(forAction: action),
                  let step = try? position.step(action) else {
                continue
            }
            actions.append(action)
            ucis.append(uci)
            if step.outcome == .sideToMoveLost {
                return (actions, ucis, true)
            }
        }
        return (actions, ucis, false)
    }

    public static func verifyCheckersPuzzleResponse(
        _ response: String,
        puzzle: VerifiedCheckersPuzzle
    ) -> (actions: [Int], hops: [String], solved: Bool) {
        guard var position = try? Checkers(pdn: puzzle.pdn) else { return ([], [], false) }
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

    static func tokenize(_ text: String) -> [String] {
        text.lowercased().split { character in
            !character.isASCII || (!character.isLetter && !character.isNumber)
        }.map(String.init)
    }

    static func tokenizeCheckers(_ text: String) -> [String] {
        var expanded: [String] = []
        let rawTokens = text.lowercased().split { character in
            !character.isASCII || (!character.isNumber && character != "-" && character != "x")
        }
        for token in rawTokens {
            let str = String(token)
            if str.contains("x") {
                let parts = str.split(separator: "x")
                if parts.count > 2 {
                    for index in 0 ..< (parts.count - 1) {
                        expanded.append("\(parts[index])x\(parts[index + 1])")
                    }
                    continue
                }
            }
            expanded.append(str)
        }
        return expanded
    }
}
