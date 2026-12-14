import BasaltAppCore
import BasaltEnvs
import BasaltSolver
import Foundation
import Observation

@MainActor
@Observable
public final class ArenaStore {
    public var game: ArenaGame = .chess
    public var mode: ArenaMode = .playHumanVsModel
    public var corpusKind: ArenaCorpusKind = .corpus1k
    public var serverURLText: String = "http://127.0.0.1:8080"
    public var availableModels: [String] = []
    public var selectedModel: String = ""
    public var chess = Chess()
    public var checkers = Checkers()
    public var draughts100 = Draughts100()
    public var scharnaglIndex: Int = 518
    public var rapidPreset: RapidTimePreset = .rapid3p2
    public var rapidClock = RapidClockState(control: RapidTimeControl.preset(.rapid3p2))
    public var rapidClockEnabled = false
    public var selectedSquare: Int?
    public var lastMoveSquares: Set<Int> = []
    public var moveHistory: [ArenaMoveRecord] = []
    public var modelTranscript: String = ""
    public var statusText: String = "Ready"
    public var isThinking = false
    public var isAutoPlaying = false
    public var chessPuzzles: [VerifiedChessPuzzle] = ArenaCorpusLoader.sampleChessPuzzles
    public var chess960Puzzles: [VerifiedChessPuzzle] = ArenaCorpusLoader.sampleChess960Puzzles
    public var checkersPuzzles: [VerifiedCheckersPuzzle] = ArenaCorpusLoader.sampleCheckersPuzzles
    public var draughts100Puzzles: [VerifiedDraughts100Puzzle] = ArenaCorpusLoader.sampleDraughts100Puzzles
    public var currentPuzzleIndex = 0
    public var puzzlesSolved = 0
    public var puzzlesAttempted = 0
    public var lastPuzzleVerdict: Bool?

    let customGateway: (any ArenaModelGateway)?
    let puzzleDirectory: URL?
    var autoPlayTask: Task<Void, Never>?
    var turnStartedAt: ContinuousClock.Instant?

    public init(gateway: (any ArenaModelGateway)? = nil, puzzleDirectory: URL? = nil) {
        self.customGateway = gateway
        self.puzzleDirectory = puzzleDirectory
        reloadPuzzles()
    }

    public func currentChessPuzzle() -> VerifiedChessPuzzle? {
        let list = game == .chess960 ? chess960Puzzles : chessPuzzles
        guard list.indices.contains(currentPuzzleIndex) else { return nil }
        return list[currentPuzzleIndex]
    }

    public func currentCheckersPuzzle() -> VerifiedCheckersPuzzle? {
        guard checkersPuzzles.indices.contains(currentPuzzleIndex) else { return nil }
        return checkersPuzzles[currentPuzzleIndex]
    }

    public func selectMode(_ newMode: ArenaMode) {
        stopAutoPlay()
        mode = newMode
        game = newMode.isPuzzleMode ? newMode.game : game
        resetSelectionAndTranscript()
        if newMode.isPuzzleMode {
            reloadPuzzles()
            applyCurrentPuzzlePosition()
        } else {
            resetLiveBoard()
        }
    }

    public func selectGame(_ newGame: ArenaGame) {
        stopAutoPlay()
        game = newGame
        if mode.isPuzzleMode {
            switch newGame {
            case .chess: mode = .chessMatePuzzles
            case .chess960: mode = .chess960MatePuzzles
            case .checkers: mode = .checkersWinPuzzles
            case .draughts100: mode = .draughts100WinPuzzles
            }
        }
        resetSelectionAndTranscript()
        if mode.isPuzzleMode {
            reloadPuzzles()
            applyCurrentPuzzlePosition()
        } else {
            resetLiveBoard()
        }
    }

    public func selectCorpus(_ kind: ArenaCorpusKind) {
        corpusKind = kind
        reloadPuzzles()
        if mode.isPuzzleMode { applyCurrentPuzzlePosition() }
    }

    public func reloadPuzzles() {
        chessPuzzles = ArenaCorpusLoader.loadChessPuzzles(kind: corpusKind, directory: puzzleDirectory)
        chess960Puzzles = ArenaCorpusLoader.loadChess960Puzzles(kind: corpusKind, directory: puzzleDirectory)
        checkersPuzzles = ArenaCorpusLoader.loadCheckersPuzzles(kind: corpusKind, directory: puzzleDirectory)
        draughts100Puzzles = ArenaCorpusLoader.loadDraughts100Puzzles(kind: corpusKind, directory: puzzleDirectory)
        currentPuzzleIndex = 0
        if mode.isPuzzleMode { applyCurrentPuzzlePosition() }
    }

    public func selectPuzzle(at index: Int) {
        let count: Int
        switch game {
        case .chess: count = chessPuzzles.count
        case .chess960: count = chess960Puzzles.count
        case .checkers: count = checkersPuzzles.count
        case .draughts100: count = draughts100Puzzles.count
        }
        guard count > 0 else { return }
        currentPuzzleIndex = ((index % count) + count) % count
        applyCurrentPuzzlePosition()
    }

    public func applyCurrentPuzzlePosition() {
        selectedSquare = nil
        lastMoveSquares = []
        moveHistory = []
        lastPuzzleVerdict = nil
        switch game {
        case .chess, .chess960:
            if let puzzle = currentChessPuzzle(),
               let pos = try? Chess(fen: puzzle.fen, isChess960: puzzle.isChess960 || game == .chess960) {
                chess = pos
                let label = game == .chess960 ? "Chess960" : "Chess"
                statusText = "\(label) Mate-in-\(puzzle.mateIn) (\(puzzle.id))"
            }
        case .checkers:
            if let puzzle = currentCheckersPuzzle(), let pos = try? Checkers(pdn: puzzle.pdn) {
                checkers = pos
                statusText = "Checkers Win-in-\(puzzle.winInPlies) (\(puzzle.id))"
            }
        case .draughts100:
            if let puzzle = currentDraughts100Puzzle(), let pos = try? Draughts100(pdn: puzzle.pdn) {
                draughts100 = pos
                statusText = "Draughts 100 Win-in-\(puzzle.winInPlies) (\(puzzle.id))"
            }
        }
    }

    public func resetLiveBoard() {
        stopAutoPlay()
        chess = makeInitialChessBoard()
        checkers = Checkers()
        draughts100 = Draughts100()
        resetRapidClock()
        resetSelectionAndTranscript()
        moveHistory = []
        statusText = game == .chess960 ? "Chess960 #\(scharnaglIndex) Ready" : "\(game.rawValue) Ready"
    }

    public func stopAutoPlay() {
        isAutoPlaying = false
        autoPlayTask?.cancel()
        autoPlayTask = nil
    }

    func resetSelectionAndTranscript() {
        selectedSquare = nil
        lastMoveSquares = []
        lastPuzzleVerdict = nil
        modelTranscript = ""
    }
}
