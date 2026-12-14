import BasaltAppCore
import BasaltEnvs
import Foundation

extension ArenaStore {
    public func connectServer() async {
        guard let gateway = makeGateway() else {
            statusText = "Invalid server URL"
            return
        }
        do {
            let models = try await gateway.listModels()
            availableModels = models
            if selectedModel.isEmpty || !models.contains(selectedModel) {
                selectedModel = models.first ?? ""
            }
            statusText = models.isEmpty ? "Connected (no models listed)" : "Connected (\(models.count) models)"
        } catch {
            statusText = "Server offline: \(error.localizedDescription)"
        }
    }

    public func tapChessSquare(_ absSquare: Int) {
        guard mode != .playModelVsModel, chess.outcome == .ongoing else { return }
        if let origin = selectedSquare {
            if let move = matchingChessLegalMove(from: origin, to: absSquare) {
                performChessMove(action: move.action, uci: move.uci, actor: "Human")
                selectedSquare = nil
                if mode == .playHumanVsModel && chess.outcome == .ongoing {
                    Task { await requestModelMove() }
                }
                return
            }
            if origin == absSquare {
                selectedSquare = nil
                return
            }
        }
        if let piece = chess.boardPiece(atAbsoluteSquare: absSquare), piece.isWhite == chess.whiteToMove {
            selectedSquare = absSquare
        } else {
            selectedSquare = nil
        }
    }

    public func tapCheckersSquare(_ pdnSquare: Int) {
        guard mode != .playModelVsModel, checkers.outcome == .ongoing else { return }
        if let origin = selectedSquare {
            let candidates = checkers.legalMovesPDN.filter {
                $0.notation.hasPrefix("\(origin)-") || $0.notation.hasPrefix("\(origin)x")
            }
            if let match = candidates.first(where: {
                $0.notation.hasSuffix("-\(pdnSquare)") || $0.notation.hasSuffix("x\(pdnSquare)")
            }) {
                let sideLabel = checkers.firstPlayerToMove ? "Human (W)" : "Human (B)"
                let previousTurn = checkers.firstPlayerToMove
                performCheckersHop(action: match.action, notation: match.notation, actor: sideLabel)
                selectedSquare = nil
                if mode == .playHumanVsModel && checkers.outcome == .ongoing && checkers.firstPlayerToMove != previousTurn {
                    Task { await requestModelMove() }
                }
                return
            }
            if origin == pdnSquare {
                selectedSquare = nil
                return
            }
        }
        let hasLegalFromOrigin = checkers.legalMovesPDN.contains {
            $0.notation.hasPrefix("\(pdnSquare)-") || $0.notation.hasPrefix("\(pdnSquare)x")
        }
        selectedSquare = hasLegalFromOrigin ? pdnSquare : nil
    }

    public func legalChessDestinations(from origin: Int) -> Set<Int> {
        let prefix = Chess.squareName(origin)
        var targets: Set<Int> = []
        for entry in chess.legalMovesUCI where entry.uci.hasPrefix(prefix) {
            if let dest = parseAbsSquare(entry.uci.dropFirst(2).prefix(2)) {
                targets.insert(dest)
            }
        }
        return targets.union(chess960GuiTargets(from: origin))
    }

    public func legalCheckersDestinations(from pdnOrigin: Int) -> Set<Int> {
        var targets: Set<Int> = []
        for entry in checkers.legalMovesPDN {
            let parts = entry.notation.split { $0 == "-" || $0 == "x" }
            if parts.count == 2, Int(parts[0]) == pdnOrigin, let dest = Int(parts[1]) {
                targets.insert(dest)
            }
        }
        return targets
    }

    public func requestModelMove() async {
        guard !isThinking, let gateway = makeGateway() else { return }
        isThinking = true
        defer { isThinking = false }
        switch game {
        case .chess, .chess960: await playChessModelTurn(gateway: gateway)
        case .checkers: await playCheckersModelTurn(gateway: gateway)
        case .draughts100: await playDraughts100ModelTurn(gateway: gateway)
        }
    }

    public func toggleModelVsModel() {
        if isAutoPlaying {
            stopAutoPlay()
            return
        }
        isAutoPlaying = true
        autoPlayTask = Task {
            while !Task.isCancelled && isAutoPlaying {
                let ongoing: Bool
                switch game {
                case .chess, .chess960: ongoing = chess.outcome == .ongoing
                case .checkers: ongoing = checkers.outcome == .ongoing
                case .draughts100: ongoing = draughts100.outcome == .ongoing
                }
                if !ongoing { break }
                await requestModelMove()
                if moveHistory.count >= 160 { break }
            }
            isAutoPlaying = false
        }
    }
}
