import BasaltEnvs
import Foundation

public enum ArenaGame: String, CaseIterable, Identifiable, Sendable {
    case chess = "Chess"
    case chess960 = "Chess960"
    case checkers = "Checkers"
    case draughts100 = "Draughts 100"

    public var id: String { rawValue }
    public var isChessFamily: Bool { self == .chess || self == .chess960 }
}

public enum ArenaMode: String, CaseIterable, Identifiable, Sendable {
    case playHumanVsModel = "Human vs Model"
    case playModelVsModel = "Model vs Model"
    case chessMatePuzzles = "Chess Mate 2-5 Puzzles"
    case chess960MatePuzzles = "Chess960 Mate Puzzles"
    case checkersWinPuzzles = "Checkers Win Puzzles"
    case draughts100WinPuzzles = "Draughts 100 Win Puzzles"

    public var id: String { rawValue }

    public var isPuzzleMode: Bool {
        switch self {
        case .playHumanVsModel, .playModelVsModel: false
        case .chessMatePuzzles, .chess960MatePuzzles, .checkersWinPuzzles, .draughts100WinPuzzles: true
        }
    }

    public var game: ArenaGame {
        switch self {
        case .playHumanVsModel, .playModelVsModel, .chessMatePuzzles: .chess
        case .chess960MatePuzzles: .chess960
        case .checkersWinPuzzles: .checkers
        case .draughts100WinPuzzles: .draughts100
        }
    }
}

public struct ArenaMoveRecord: Identifiable, Equatable, Sendable {
    public let id: UUID
    public let ply: Int
    public let actor: String
    public let notation: String

    public init(id: UUID = UUID(), ply: Int, actor: String, notation: String) {
        self.id = id
        self.ply = ply
        self.actor = actor
        self.notation = notation
    }
}

public enum ArenaCorpusKind: String, CaseIterable, Identifiable, Sendable {
    case builtIn = "Built-in"
    case corpus1k = "1K"
    case corpus10k = "10K"
    case corpus100k = "100K"
    case eval1k = "Eval 1K"

    public var id: String { rawValue }

    private var fileSuffix: String? {
        switch self {
        case .builtIn: nil
        case .corpus1k: "1k"
        case .corpus10k: "10k"
        case .corpus100k: "100k"
        case .eval1k: "eval_1k"
        }
    }

    public func fileURL(game: ArenaGame, directory: URL? = nil) -> URL? {
        guard let suffix = fileSuffix else { return nil }
        let base = directory ?? FileManager.default.homeDirectoryForCurrentUser.appending(path: ".basalt/puzzles")
        let prefix = switch game {
        case .chess: "chess/chess_mate2to5"
        case .chess960: "chess960/chess960_mate2to5"
        case .checkers: "checkers/checkers_win"
        case .draughts100: "draughts100/draughts100_win"
        }
        return base.appending(path: "\(prefix)_\(suffix).jsonl")
    }
}

public enum ArenaCorpusLoader {
    public static let sampleChessPuzzles: [VerifiedChessPuzzle] = [
        VerifiedChessPuzzle(
            id: "sample_mate2_backrank",
            mateIn: 2,
            rating: 1134,
            fen: "6k1/5ppp/r1p5/p1n1rP2/8/2P2N1P/2P3P1/3R2K1 w - - 0 1",
            solutionUCI: ["d1d8", "e5e8", "d8e8"]
        ),
        VerifiedChessPuzzle(
            id: "sample_mate2_promotion",
            mateIn: 2,
            rating: 1034,
            fen: "1r3r1k/q5P1/4p2p/3p3p/3P1P2/2P5/2QK3P/3R2R1 w - - 0 1",
            solutionUCI: ["c2h7", "h8h7", "g7g8q"]
        ),
        VerifiedChessPuzzle(
            id: "sample_mate3_endgame",
            mateIn: 3,
            rating: 1163,
            fen: "6nr/p4p1p/k1p5/1p6/1QN5/2P1P3/4KPqP/8 w - - 6 1",
            solutionUCI: ["b4a5", "a6b7", "c4d6", "b7b8", "a5d8"]
        ),
    ]

    public static let sampleChess960Puzzles: [VerifiedChessPuzzle] = [
        VerifiedChessPuzzle(
            id: "sample_960_mate1_castle",
            mateIn: 1,
            rating: 1100,
            fen: "4rkr1/4p1p1/p7/8/8/8/8/3K3R w H - 0 1",
            solutionUCI: ["d1h1"],
            fischerRandomIndex: 518
        ),
        VerifiedChessPuzzle(
            id: "sample_960_mate2_backrank",
            mateIn: 2,
            rating: 1200,
            fen: "6k1/5ppp/r1p5/p1n1rP2/8/2P2N1P/2P3P1/3R2K1 w - - 0 1",
            solutionUCI: ["d1d8", "e5e8", "d8e8"],
            fischerRandomIndex: 284
        ),
    ]

    public static let sampleCheckersPuzzles: [VerifiedCheckersPuzzle] = [
        VerifiedCheckersPuzzle(
            id: "sample_checkers_doublejump",
            sideToMove: "white",
            winInPlies: 2,
            pdn: "W:W22:B18,11",
            solutionPDN: ["22x15", "15x8"]
        ),
        VerifiedCheckersPuzzle(
            id: "sample_checkers_win1",
            sideToMove: "white",
            winInPlies: 1,
            pdn: "W:W14:B10",
            solutionPDN: ["14x7"]
        ),
    ]

    public static let sampleDraughts100Puzzles: [VerifiedDraughts100Puzzle] = [
        VerifiedDraughts100Puzzle(
            id: "sample_draughts100_doublejump",
            sideToMove: "white",
            winInPlies: 2,
            pdn: "W:W32:B18,28",
            solutionPDN: ["32x23", "23x12"]
        ),
        VerifiedDraughts100Puzzle(
            id: "sample_draughts100_kingwin1",
            sideToMove: "white",
            winInPlies: 1,
            pdn: "W:WK19:B10",
            solutionPDN: ["19x5"]
        ),
    ]

    public static func loadChessPuzzles(kind: ArenaCorpusKind, directory: URL? = nil, limit: Int = 200) -> [VerifiedChessPuzzle] {
        loadPuzzles(game: .chess, kind: kind, directory: directory, fallback: sampleChessPuzzles, limit: limit)
    }

    public static func loadChess960Puzzles(kind: ArenaCorpusKind, directory: URL? = nil, limit: Int = 200) -> [VerifiedChessPuzzle] {
        loadPuzzles(game: .chess960, kind: kind, directory: directory, fallback: sampleChess960Puzzles, limit: limit)
    }

    public static func loadCheckersPuzzles(kind: ArenaCorpusKind, directory: URL? = nil, limit: Int = 200) -> [VerifiedCheckersPuzzle] {
        loadPuzzles(game: .checkers, kind: kind, directory: directory, fallback: sampleCheckersPuzzles, limit: limit)
    }

    private static func loadPuzzles<T: Decodable>(
        game: ArenaGame, kind: ArenaCorpusKind, directory: URL?, fallback: [T], limit: Int
    ) -> [T] {
        guard let url = kind.fileURL(game: game, directory: directory),
              let content = try? String(contentsOf: url, encoding: .utf8) else {
            return fallback
        }
        return decodeLines(content, as: T.self, limit: limit)
    }

    public static func loadDraughts100Puzzles(kind: ArenaCorpusKind, directory: URL? = nil, limit: Int = 200) -> [VerifiedDraughts100Puzzle] {
        guard let url = kind.fileURL(game: .draughts100, directory: directory),
              let content = try? String(contentsOf: url, encoding: .utf8) else {
            return sampleDraughts100Puzzles
        }
        return decodeLines(content, as: VerifiedDraughts100Puzzle.self, limit: limit)
    }

    private static func decodeLines<T: Decodable>(_ content: String, as type: T.Type, limit: Int) -> [T] {
        let decoder = JSONDecoder()
        var items: [T] = []
        for line in content.split(whereSeparator: \.isNewline) {
            if items.count >= limit { break }
            guard let data = line.data(using: .utf8),
                  let decoded = try? decoder.decode(T.self, from: data) else { continue }
            items.append(decoded)
        }
        return items
    }
}
