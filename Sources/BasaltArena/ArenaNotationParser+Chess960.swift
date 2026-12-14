import BasaltEnvs
import Foundation

extension ArenaNotationParser {
    public static func chess960MovePrompt(
        chess: Chess, scharnaglIndex: Int, recentMoves: [String], clockSummary: String? = nil
    ) -> (system: String, user: String) {
        let side = chess.whiteToMove ? "White" : "Black"
        let legal = chess.legalMovesUCI.map(\.uci).joined(separator: " ")
        let history = recentMoves.isEmpty ? "startpos" : recentMoves.suffix(12).joined(separator: " ")
        let clockLine = clockSummary.map { "\nClock: \($0)" } ?? ""
        let system = "You are a strong Chess960 (Fischer Random) engine. Castling uses UCI KxR notation (king square to rook square, e.g. e1h1). Reply with ONLY one legal UCI move on the final line."
        let user = "Chess960 #\(scharnaglIndex)\nFEN: \(chess.fen)\nXFEN: \(chess.xfen)\nSide to move: \(side)\(clockLine)\nRecent moves: \(history)\nLegal UCI moves: \(legal)\nChoose the strongest move in UCI format:"
        return (system, user)
    }

    public static func chess960PuzzlePrompt(puzzle: VerifiedChessPuzzle) -> (system: String, user: String) {
        let idx = puzzle.fischerRandomIndex.map { " (Scharnagl #\($0))" } ?? ""
        let system = "You are a Chess960 tactical puzzle solver. White is to move and has a forced checkmate in \(puzzle.mateIn) moves. Castling uses UCI KxR (king-to-rook). Reply with space-separated UCI moves for the full forcing line."
        let user = "Chess960\(idx)\nFEN: \(puzzle.fen)\nObjective: White to move, checkmate in \(puzzle.mateIn) moves.\nOutput the forcing UCI move sequence:"
        return (system, user)
    }

    public static func extractChess960Move(from response: String, chess: Chess) -> (action: Int, uci: String)? {
        if let exact = extractChessMove(from: response, chess: chess) {
            return exact
        }
        for token in tokenize(response).reversed() where token.count == 4 {
            if let mapped = mapKingDestCastle(token: token, chess: chess) {
                return mapped
            }
        }
        return nil
    }

    public static func verifyChess960PuzzleResponse(
        _ response: String, puzzle: VerifiedChessPuzzle
    ) -> (actions: [Int], ucis: [String], solved: Bool) {
        guard var position = try? Chess(fen: puzzle.fen, isChess960: puzzle.isChess960) else {
            return ([], [], false)
        }
        var actions: [Int] = []
        var ucis: [String] = []
        let expectedPlies = puzzle.mateIn * 2 - 1
        for token in tokenize(response) {
            if position.outcome != .ongoing || actions.count >= expectedPlies { break }
            let resolvedAction = (try? position.action(uci: Substring(token)))
                ?? mapKingDestCastle(token: token, chess: position)?.action
            guard let action = resolvedAction,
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

    private static func mapKingDestCastle(token: String, chess: Chess) -> (action: Int, uci: String)? {
        guard chess.isChess960, token.count == 4 else { return nil }
        let fromPrefix = String(token.prefix(2))
        let dest = String(token.dropFirst(2))
        let rank = chess.whiteToMove ? "1" : "8"
        let wantKingSide: Bool
        if dest == "g\(rank)" {
            wantKingSide = true
        } else if dest == "c\(rank)" {
            wantKingSide = false
        } else {
            return nil
        }
        for entry in chess.legalMovesUCI where entry.uci.hasPrefix(fromPrefix) {
            let fromBytes = Array(entry.uci.prefix(2).utf8)
            let toBytes = Array(entry.uci.dropFirst(2).prefix(2).utf8)
            guard fromBytes.count == 2, toBytes.count == 2, fromBytes[1] == toBytes[1] else { continue }
            let toSquare = Int(toBytes[1] - 49) * 8 + Int(toBytes[0] - 97)
            guard let piece = chess.boardPiece(atAbsoluteSquare: toSquare),
                  piece.kind == ChessPiece.rook, piece.isWhite == chess.whiteToMove
            else { continue }
            if (toBytes[0] > fromBytes[0]) == wantKingSide {
                return entry
            }
        }
        return nil
    }
}
