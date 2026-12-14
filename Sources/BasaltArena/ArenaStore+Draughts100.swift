import BasaltAppCore
import BasaltEnvs
import Foundation

extension ArenaStore {
    public func currentDraughts100Puzzle() -> VerifiedDraughts100Puzzle? {
        guard draughts100Puzzles.indices.contains(currentPuzzleIndex) else { return nil }
        return draughts100Puzzles[currentPuzzleIndex]
    }

    public func tapDraughts100Square(_ pdnSquare: Int) {
        guard mode != .playModelVsModel, draughts100.outcome == .ongoing else { return }
        if let origin = selectedSquare {
            let candidates = draughts100.legalMovesPDN.filter {
                $0.notation.hasPrefix("\(origin)-") || $0.notation.hasPrefix("\(origin)x")
            }
            if let match = candidates.first(where: {
                $0.notation.hasSuffix("-\(pdnSquare)") || $0.notation.hasSuffix("x\(pdnSquare)")
            }) {
                let sideLabel = draughts100.firstPlayerToMove ? "Human (W)" : "Human (B)"
                let previousTurn = draughts100.firstPlayerToMove
                performDraughts100Hop(action: match.action, notation: match.notation, actor: sideLabel)
                selectedSquare = nil
                if mode == .playHumanVsModel && draughts100.outcome == .ongoing && draughts100.firstPlayerToMove != previousTurn {
                    Task { await requestModelMove() }
                }
                return
            }
            if origin == pdnSquare {
                selectedSquare = nil
                return
            }
        }
        let hasLegalFromOrigin = draughts100.legalMovesPDN.contains {
            $0.notation.hasPrefix("\(pdnSquare)-") || $0.notation.hasPrefix("\(pdnSquare)x")
        }
        selectedSquare = hasLegalFromOrigin ? pdnSquare : nil
    }

    public func legalDraughts100Destinations(from pdnOrigin: Int) -> Set<Int> {
        var targets: Set<Int> = []
        for entry in draughts100.legalMovesPDN {
            let parts = entry.notation.split { $0 == "-" || $0 == "x" }
            if parts.count == 2, Int(parts[0]) == pdnOrigin, let dest = Int(parts[1]) {
                targets.insert(dest)
            }
        }
        return targets
    }

    func applyDraughts100Verification(puzzle: VerifiedDraughts100Puzzle, hops: [String], solved: Bool) {
        applyCurrentPuzzlePosition()
        for hop in hops {
            if let action = try? draughts100.action(pdnHop: Substring(hop)) {
                performDraughts100Hop(action: action, notation: hop, actor: "Model")
            }
        }
        lastPuzzleVerdict = solved
        if solved { puzzlesSolved += 1 }
        statusText = solved ? "Solved \(puzzle.id)" : "Failed \(puzzle.id) (parsed: \(hops.joined(separator: " ")))"
    }

    func playDraughts100ModelTurn(gateway: any ArenaModelGateway) async {
        guard draughts100.outcome == .ongoing else { return }
        let turnOwner = draughts100.firstPlayerToMove
        while draughts100.outcome == .ongoing && draughts100.firstPlayerToMove == turnOwner {
            let side = turnOwner ? "Model (W)" : "Model (B)"
            let prompt = ArenaNotationParser.draughts100MovePrompt(draughts: draughts100, recentMoves: moveHistory.map(\.notation))
            do {
                let reply = try await gateway.complete(request: ArenaNotationParser.chatRequest(model: activeModel(), system: prompt.system, user: prompt.user))
                modelTranscript = reply
                if let picked = ArenaNotationParser.extractDraughts100Hop(from: reply, draughts: draughts100) {
                    performDraughts100Hop(action: picked.action, notation: picked.notation, actor: side)
                } else if let fallback = draughts100.legalMovesPDN.first {
                    performDraughts100Hop(action: fallback.action, notation: fallback.notation, actor: "\(side)*")
                } else {
                    return
                }
            } catch {
                statusText = "Model error: \(error.localizedDescription)"
                return
            }
        }
    }

    func performDraughts100Hop(action: Int, notation: String, actor: String) {
        _ = try? draughts100.step(action)
        moveHistory.append(ArenaMoveRecord(ply: moveHistory.count + 1, actor: actor, notation: notation))
        let parts = notation.split { $0 == "-" || $0 == "x" }
        lastMoveSquares = Set(parts.compactMap { Int($0) })
        statusText = draughts100.outcome == .ongoing
            ? (draughts100.firstPlayerToMove ? "White (W) to move" : "Black (B) to move")
            : (draughts100.outcome == .draw ? "Draw" : (draughts100.firstPlayerToMove ? "Black wins" : "White wins"))
    }
}
