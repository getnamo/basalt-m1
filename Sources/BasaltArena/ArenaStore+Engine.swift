import BasaltAppCore
import BasaltEnvs
import Foundation

extension ArenaStore {
    func runPuzzleQuery(
        gateway: any ArenaModelGateway,
        system: String,
        user: String,
        onReply: (String) -> Void
    ) async {
        do {
            let reply = try await gateway.complete(request: ArenaNotationParser.chatRequest(model: activeModel(), system: system, user: user))
            modelTranscript = reply
            onReply(reply)
        } catch {
            statusText = "Error: \(error.localizedDescription)"
            lastPuzzleVerdict = false
        }
    }

    func applyChessVerification(puzzle: VerifiedChessPuzzle, ucis: [String], solved: Bool) {
        applyCurrentPuzzlePosition()
        for uci in ucis {
            if let action = try? chess.action(uci: Substring(uci)) {
                performChessMove(action: action, uci: uci, actor: "Model")
            }
        }
        lastPuzzleVerdict = solved
        if solved { puzzlesSolved += 1 }
        statusText = solved ? "Solved \(puzzle.id) in \(ucis.count) plies" : "Failed \(puzzle.id) (parsed: \(ucis.joined(separator: " ")))"
    }

    func applyCheckersVerification(puzzle: VerifiedCheckersPuzzle, hops: [String], solved: Bool) {
        applyCurrentPuzzlePosition()
        for hop in hops {
            if let action = try? checkers.action(pdnHop: Substring(hop)) {
                performCheckersHop(action: action, notation: hop, actor: "Model")
            }
        }
        lastPuzzleVerdict = solved
        if solved { puzzlesSolved += 1 }
        statusText = solved ? "Solved \(puzzle.id)" : "Failed \(puzzle.id) (parsed: \(hops.joined(separator: " ")))"
    }

    func playChessModelTurn(gateway: any ArenaModelGateway) async {
        guard chess.outcome == .ongoing else { return }
        let side = chess.whiteToMove ? "Model (W)" : "Model (B)"
        let clockNote = rapidClockEnabled
            ? "W \(rapidClock.formattedClock(whiteToMove: true)) | B \(rapidClock.formattedClock(whiteToMove: false))"
            : nil
        var prompt = chess.isChess960
            ? ArenaNotationParser.chess960MovePrompt(
                chess: chess, scharnaglIndex: scharnaglIndex,
                recentMoves: moveHistory.map(\.notation), clockSummary: clockNote)
            : ArenaNotationParser.chessMovePrompt(chess: chess, recentMoves: moveHistory.map(\.notation))
        for attempt in 0 ..< 2 {
            do {
                let reply = try await gateway.complete(request: ArenaNotationParser.chatRequest(model: activeModel(), system: prompt.system, user: prompt.user))
                modelTranscript = reply
                let picked = chess.isChess960
                    ? ArenaNotationParser.extractChess960Move(from: reply, chess: chess)
                    : ArenaNotationParser.extractChessMove(from: reply, chess: chess)
                if let picked {
                    performChessMove(action: picked.action, uci: picked.uci, actor: side)
                    return
                }
                prompt.user += "\nPrevious reply had no legal move (\(attempt + 1)/2). Choose strictly from the Legal UCI moves list."
            } catch {
                statusText = "Model error: \(error.localizedDescription)"
                return
            }
        }
        if let fallback = chess.legalMovesUCI.first {
            performChessMove(action: fallback.action, uci: fallback.uci, actor: "\(side)*")
        }
    }

    func playCheckersModelTurn(gateway: any ArenaModelGateway) async {
        guard checkers.outcome == .ongoing else { return }
        let turnOwner = checkers.firstPlayerToMove
        while checkers.outcome == .ongoing && checkers.firstPlayerToMove == turnOwner {
            let side = turnOwner ? "Model (W)" : "Model (B)"
            let prompt = ArenaNotationParser.checkersMovePrompt(checkers: checkers, recentMoves: moveHistory.map(\.notation))
            do {
                let reply = try await gateway.complete(request: ArenaNotationParser.chatRequest(model: activeModel(), system: prompt.system, user: prompt.user))
                modelTranscript = reply
                if let picked = ArenaNotationParser.extractCheckersHop(from: reply, checkers: checkers) {
                    performCheckersHop(action: picked.action, notation: picked.notation, actor: side)
                } else if let fallback = checkers.legalMovesPDN.first {
                    performCheckersHop(action: fallback.action, notation: fallback.notation, actor: "\(side)*")
                } else {
                    return
                }
            } catch {
                statusText = "Model error: \(error.localizedDescription)"
                return
            }
        }
    }

    func matchingChessLegalMove(from origin: Int, to target: Int) -> (action: Int, uci: String)? {
        let prefix = Chess.squareName(origin) + Chess.squareName(target)
        let matches = chess.legalMovesUCI.filter { $0.uci.hasPrefix(prefix) }
        if let direct = matches.first(where: { $0.uci.hasSuffix("q") }) ?? matches.first {
            return direct
        }
        return resolveChess960GuiCastle(from: origin, to: target)
    }

    func performChessMove(action: Int, uci: String, actor: String) {
        let movedByWhite = chess.whiteToMove
        _ = try? chess.step(action)
        moveHistory.append(ArenaMoveRecord(ply: moveHistory.count + 1, actor: actor, notation: uci))
        if let from = parseAbsSquare(uci.prefix(2)), let to = parseAbsSquare(uci.dropFirst(2).prefix(2)) {
            lastMoveSquares = [from, to]
        }
        guard recordRapidTurnMove(whiteMoved: movedByWhite) else { return }
        statusText = chess.outcome == .ongoing ? (chess.whiteToMove ? "White to move" : "Black to move") : (chess.outcome == .draw ? "Draw" : (chess.whiteToMove ? "Black wins (Checkmate)" : "White wins (Checkmate)"))
    }

    func performCheckersHop(action: Int, notation: String, actor: String) {
        _ = try? checkers.step(action)
        moveHistory.append(ArenaMoveRecord(ply: moveHistory.count + 1, actor: actor, notation: notation))
        let parts = notation.split { $0 == "-" || $0 == "x" }
        lastMoveSquares = Set(parts.compactMap { Int($0) })
        statusText = checkers.outcome == .ongoing ? (checkers.firstPlayerToMove ? "White (W) to move" : "Black (B) to move") : (checkers.outcome == .draw ? "Draw" : (checkers.firstPlayerToMove ? "Black wins" : "White wins"))
    }

    func parseAbsSquare(_ text: Substring) -> Int? {
        let chars = Array(text.utf8)
        guard chars.count == 2, (97 ... 104).contains(chars[0]), (49 ... 56).contains(chars[1]) else { return nil }
        return Int(chars[1] - 49) * 8 + Int(chars[0] - 97)
    }

    func activeModel() -> String? {
        selectedModel.isEmpty ? nil : selectedModel
    }

    func makeGateway() -> (any ArenaModelGateway)? {
        if let customGateway { return customGateway }
        guard let url = URL(string: serverURLText.trimmingCharacters(in: .whitespacesAndNewlines)) else { return nil }
        return RESTArenaGateway(baseURL: url)
    }
}
