import BasaltEnvs
import BasaltSolver
import Foundation

extension ArenaStore {
    public static let chess960QuickPresets: [Int] = [0, 284, 518, 959]

    func makeInitialChessBoard() -> Chess {
        guard game == .chess960 else { return Chess() }
        return (try? Chess(fischerRandomIndex: scharnaglIndex)) ?? Chess()
    }

    public func selectScharnaglIndex(_ index: Int) {
        let clamped = max(0, min(959, index))
        scharnaglIndex = clamped
        game = .chess960
        if mode.isPuzzleMode { mode = .playHumanVsModel }
        resetLiveBoard()
    }

    public func selectRandomScharnaglIndex() {
        selectScharnaglIndex(Int.random(in: 0 ..< 960))
    }

    public func selectRapidPreset(_ preset: RapidTimePreset) {
        rapidPreset = preset
        rapidClockEnabled = true
        resetRapidClock()
    }

    public func toggleRapidClock(_ enabled: Bool) {
        rapidClockEnabled = enabled
        resetRapidClock()
    }

    public func resetRapidClock() {
        rapidClock = RapidClockState(control: rapidPreset.timeControl)
        turnStartedAt = .now
    }

    func recordRapidTurnMove(whiteMoved: Bool) -> Bool {
        guard rapidClockEnabled, !mode.isPuzzleMode else { return true }
        let now = ContinuousClock.now
        let start = turnStartedAt ?? now
        let elapsed = start.duration(to: now)
        let ms = max(1, Int(elapsed.components.seconds) * 1000 + Int(elapsed.components.attoseconds / 1_000_000_000_000_000))
        turnStartedAt = now
        let inTime = rapidClock.recordMove(whiteToMove: whiteMoved, elapsedMilliseconds: ms)
        if !inTime {
            stopAutoPlay()
            statusText = whiteMoved ? "White flagged — Black wins" : "Black flagged — White wins"
            return false
        }
        return true
    }

    public func chess960GuiTargets(from origin: Int) -> Set<Int> {
        guard chess.isChess960,
              let originPiece = chess.boardPiece(atAbsoluteSquare: origin),
              originPiece.kind == ChessPiece.king,
              originPiece.isWhite == chess.whiteToMove
        else { return [] }
        let prefix = Chess.squareName(origin)
        var extra: Set<Int> = []
        for entry in chess.legalMovesUCI where entry.uci.hasPrefix(prefix) {
            guard let dest = parseAbsSquare(entry.uci.dropFirst(2).prefix(2)),
                  let destPiece = chess.boardPiece(atAbsoluteSquare: dest),
                  destPiece.kind == ChessPiece.rook,
                  destPiece.isWhite == chess.whiteToMove
            else { continue }
            let rankBase = (origin / 8) * 8
            let kingDest = rankBase + (dest % 8 > origin % 8 ? 6 : 2)
            extra.insert(kingDest)
        }
        return extra
    }

    public func resolveChess960GuiCastle(from origin: Int, to target: Int) -> (action: Int, uci: String)? {
        guard chess.isChess960,
              origin / 8 == target / 8,
              target % 8 == 6 || target % 8 == 2,
              let originPiece = chess.boardPiece(atAbsoluteSquare: origin),
              originPiece.kind == ChessPiece.king,
              originPiece.isWhite == chess.whiteToMove
        else { return nil }
        let wantKingSide = target % 8 == 6
        let prefix = Chess.squareName(origin)
        for entry in chess.legalMovesUCI where entry.uci.hasPrefix(prefix) {
            guard let rookSquare = parseAbsSquare(entry.uci.dropFirst(2).prefix(2)),
                  let rookPiece = chess.boardPiece(atAbsoluteSquare: rookSquare),
                  rookPiece.kind == ChessPiece.rook,
                  rookPiece.isWhite == chess.whiteToMove,
                  (rookSquare % 8 > origin % 8) == wantKingSide
            else { continue }
            return entry
        }
        return nil
    }
}
