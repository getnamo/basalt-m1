import Foundation

public enum LichessTokenError: Error, Sendable, Equatable, CustomStringConvertible {
    case missingToken
    case emptyToken

    public var description: String {
        switch self {
        case .missingToken:
            "Missing Lichess Bot OAuth token: set environment variable li_token."
        case .emptyToken:
            "Empty Lichess Bot OAuth token in environment variable li_token."
        }
    }
}

public enum LichessBotError: Error, Sendable, Equatable, CustomStringConvertible {
    case token(LichessTokenError)
    case invalidBaseURL(String)
    case notABotAccount(username: String, title: String?)
    case httpStatus(statusCode: Int, message: String)
    case rateLimited(retryAfterSeconds: Int)
    case malformedNDJSON(String)
    case invalidPosition(String)
    case illegalMove(uci: String, fen: String)
    case transportFailure(String)

    public var description: String {
        switch self {
        case .token(let err):
            err.description
        case .invalidBaseURL(let url):
            "Invalid Lichess base URL: \(url)"
        case .notABotAccount(let username, let title):
            "Lichess account '\(username)' is not a BOT account (title: \(title ?? "none"))."
        case .httpStatus(let code, let message):
            "Lichess API HTTP \(code): \(message)"
        case .rateLimited(let seconds):
            "Lichess API rate limited (429); retry after \(seconds)s."
        case .malformedNDJSON(let detail):
            "Malformed Lichess NDJSON payload: \(detail)"
        case .invalidPosition(let detail):
            "Invalid chess position from Lichess state: \(detail)"
        case .illegalMove(let uci, let fen):
            "Refused illegal UCI move '\(uci)' for FEN '\(fen)'."
        case .transportFailure(let detail):
            "Lichess transport failure: \(detail)"
        }
    }
}

public enum LichessSecretRedactor {
    public static func resolveToken(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws(LichessTokenError) -> String {
        if let raw = environment["li_token"] {
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { throw .emptyToken }
            return trimmed
        }
        if let fallback = environment["LI_TOKEN"] {
            let trimmed = fallback.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { throw .emptyToken }
            return trimmed
        }
        throw .missingToken
    }

    public static func redact(_ text: String, token: String) -> String {
        let trimmed = token.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return text }
        var out = text.replacingOccurrences(of: trimmed, with: "[REDACTED]")
        out = out.replacingOccurrences(of: "Bearer \(trimmed)", with: "Bearer [REDACTED]")
        return out
    }
}

public enum LichessVariantKey: String, Sendable, Codable, Equatable, CaseIterable, Hashable {
    case standard
    case chess960
}

public struct LichessPerfSummary: Sendable, Codable, Equatable {
    public let games: Int?
    public let rating: Int?
    public let rd: Int?
    public let prov: Bool?
}

public struct LichessAccountProfile: Sendable, Codable, Equatable {
    public let id: String
    public let username: String
    public let title: String?
    public let disabled: Bool?
    public let perfs: [String: LichessPerfSummary]?

    public var isBot: Bool {
        title?.uppercased() == "BOT"
    }

    public init(
        id: String,
        username: String,
        title: String? = nil,
        disabled: Bool? = nil,
        perfs: [String: LichessPerfSummary]? = nil
    ) {
        self.id = id
        self.username = username
        self.title = title
        self.disabled = disabled
        self.perfs = perfs
    }
}

public struct LichessOnlineBotUser: Sendable, Codable, Equatable {
    public let id: String
    public let username: String
    public let title: String?
    public let disabled: Bool?
    public let perfs: [String: LichessPerfSummary]?

    public var isBot: Bool {
        title?.uppercased() == "BOT"
    }
}

public struct LichessUserSummary: Sendable, Codable, Equatable {
    public let id: String
    public let name: String
    public let title: String?
    public let rating: Int?
    public let provisional: Bool?
    public let online: Bool?

    public var isBot: Bool {
        title?.uppercased() == "BOT"
    }

    public init(
        id: String,
        name: String,
        title: String? = nil,
        rating: Int? = nil,
        provisional: Bool? = nil,
        online: Bool? = nil
    ) {
        self.id = id
        self.name = name
        self.title = title
        self.rating = rating
        self.provisional = provisional
        self.online = online
    }
}

public struct LichessOpponentSummary: Sendable, Codable, Equatable {
    public let id: String?
    public let username: String?
    public let rating: Int?
    public let ai: Int?
}

public struct LichessVariantInfo: Sendable, Codable, Equatable {
    public let key: String
    public let name: String?
    public let short: String?

    public var variantKey: LichessVariantKey? {
        LichessVariantKey(rawValue: key.lowercased())
    }

    public init(key: String, name: String? = nil, short: String? = nil) {
        self.key = key
        self.name = name
        self.short = short
    }
}

public struct LichessTimeControlInfo: Sendable, Codable, Equatable {
    public let type: String
    public let limit: Int?
    public let increment: Int?
    public let daysPerTurn: Int?
    public let show: String?

    public init(
        type: String,
        limit: Int? = nil,
        increment: Int? = nil,
        daysPerTurn: Int? = nil,
        show: String? = nil
    ) {
        self.type = type
        self.limit = limit
        self.increment = increment
        self.daysPerTurn = daysPerTurn
        self.show = show
    }
}

public struct LichessChallenge: Sendable, Codable, Equatable {
    public var id: String
    public var url: String?
    public var status: String?
    public var challenger: LichessUserSummary
    public var destUser: LichessUserSummary?
    public var variant: LichessVariantInfo
    public var rated: Bool
    public var speed: String?
    public var timeControl: LichessTimeControlInfo
    public var color: String?
    public var finalColor: String?
    public var initialFen: String?

    public init(
        id: String,
        challenger: LichessUserSummary,
        variant: LichessVariantInfo,
        rated: Bool,
        timeControl: LichessTimeControlInfo
    ) {
        self.id = id
        self.challenger = challenger
        self.variant = variant
        self.rated = rated
        self.timeControl = timeControl
    }
}

public struct LichessGameSummary: Sendable, Codable, Equatable {
    public let gameId: String?
    public let id: String?
    public let fullId: String?
    public let color: String?
    public let fen: String?
    public let hasMoved: Bool?
    public let isMyTurn: Bool?
    public let lastMove: String?
    public let rated: Bool?
    public let variant: LichessVariantInfo?
    public let speed: String?
    public let opponent: LichessOpponentSummary?

    public var resolvedGameId: String {
        gameId ?? id ?? fullId ?? ""
    }
}

public enum LichessStreamEvent: Sendable, Equatable {
    case challenge(LichessChallenge)
    case challengeCanceled(LichessChallenge)
    case challengeDeclined(LichessChallenge)
    case gameStart(LichessGameSummary)
    case gameFinish(LichessGameSummary)
    case unknown(String)
}

public struct LichessGamePlayer: Sendable, Codable, Equatable {
    public let id: String?
    public let name: String?
    public let title: String?
    public let rating: Int?
    public let provisional: Bool?
    public let aiLevel: Int?

    public var isBot: Bool {
        title?.uppercased() == "BOT"
    }

    public init(
        id: String? = nil,
        name: String? = nil,
        title: String? = nil,
        rating: Int? = nil,
        provisional: Bool? = nil,
        aiLevel: Int? = nil
    ) {
        self.id = id
        self.name = name
        self.title = title
        self.rating = rating
        self.provisional = provisional
        self.aiLevel = aiLevel
    }
}

public struct LichessGameClock: Sendable, Codable, Equatable {
    public let initial: Int
    public let increment: Int

    public init(initial: Int, increment: Int) {
        self.initial = initial
        self.increment = increment
    }
}

public struct LichessGameStatePayload: Sendable, Codable, Equatable {
    public var moves: String
    public var wtime: Int
    public var btime: Int
    public var winc: Int
    public var binc: Int
    public var status: String
    public var winner: String?
    public var wdraw: Bool?
    public var bdraw: Bool?

    public var isOngoing: Bool {
        status == "created" || status == "started"
    }

    public var moveList: [String] {
        moves.split(whereSeparator: \.isWhitespace).map(String.init)
    }

    public init(
        moves: String,
        wtime: Int,
        btime: Int,
        winc: Int,
        binc: Int,
        status: String
    ) {
        self.moves = moves
        self.wtime = wtime
        self.btime = btime
        self.winc = winc
        self.binc = binc
        self.status = status
    }
}

public struct LichessGameFullPayload: Sendable, Codable, Equatable {
    public var id: String
    public var variant: LichessVariantInfo
    public var clock: LichessGameClock?
    public var speed: String?
    public var rated: Bool?
    public var createdAt: Int64?
    public var white: LichessGamePlayer
    public var black: LichessGamePlayer
    public var initialFen: String
    public var state: LichessGameStatePayload

    public init(
        id: String,
        variant: LichessVariantInfo,
        white: LichessGamePlayer,
        black: LichessGamePlayer,
        initialFen: String,
        state: LichessGameStatePayload
    ) {
        self.id = id
        self.variant = variant
        self.white = white
        self.black = black
        self.initialFen = initialFen
        self.state = state
    }
}

public enum LichessGameStreamEvent: Sendable, Equatable {
    case gameFull(LichessGameFullPayload)
    case gameState(LichessGameStatePayload)
    case chatLine(username: String, text: String, room: String)
    case opponentGone(gone: Bool, claimWinInSeconds: Int?)
    case unknown(String)
}

public struct LichessCreatedChallenge: Sendable, Codable, Equatable {
    public let id: String
    public let url: String?
    public let status: String?
}

public enum LichessNDJSONParser {
    private struct EventEnvelope: Decodable {
        let type: String
        let challenge: LichessChallenge?
        let game: LichessGameSummary?
    }

    private struct GameEnvelope: Decodable {
        let type: String
        let username: String?
        let text: String?
        let room: String?
        let gone: Bool?
        let claimWinInSeconds: Int?
    }

    public static func decodeStreamEvent(line: String) throws(LichessBotError) -> LichessStreamEvent? {
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        let data = Data(trimmed.utf8)
        let decoder = JSONDecoder()
        let envelope: EventEnvelope
        do {
            envelope = try decoder.decode(EventEnvelope.self, from: data)
        } catch {
            throw .malformedNDJSON("event envelope: \(error.localizedDescription)")
        }
        return try mapStreamEnvelope(envelope)
    }

    public static func decodeGameEvent(line: String) throws(LichessBotError) -> LichessGameStreamEvent? {
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        let data = Data(trimmed.utf8)
        let decoder = JSONDecoder()
        let envelope: GameEnvelope
        do {
            envelope = try decoder.decode(GameEnvelope.self, from: data)
        } catch {
            throw .malformedNDJSON("game envelope: \(error.localizedDescription)")
        }
        return try mapGameEnvelope(envelope, data: data, decoder: decoder)
    }

    public static func decodeOnlineBot(line: String) throws(LichessBotError) -> LichessOnlineBotUser? {
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        do {
            return try JSONDecoder().decode(LichessOnlineBotUser.self, from: Data(trimmed.utf8))
        } catch {
            throw .malformedNDJSON("online bot user: \(error.localizedDescription)")
        }
    }

    private static func mapStreamEnvelope(_ env: EventEnvelope) throws(LichessBotError) -> LichessStreamEvent {
        switch env.type {
        case "challenge":
            guard let ch = env.challenge else { throw .malformedNDJSON("missing challenge payload") }
            return .challenge(ch)
        case "challengeCanceled":
            guard let ch = env.challenge else { throw .malformedNDJSON("missing challengeCanceled payload") }
            return .challengeCanceled(ch)
        case "challengeDeclined":
            guard let ch = env.challenge else { throw .malformedNDJSON("missing challengeDeclined payload") }
            return .challengeDeclined(ch)
        case "gameStart":
            guard let game = env.game else { throw .malformedNDJSON("missing gameStart payload") }
            return .gameStart(game)
        case "gameFinish":
            guard let game = env.game else { throw .malformedNDJSON("missing gameFinish payload") }
            return .gameFinish(game)
        default:
            return .unknown(env.type)
        }
    }

    private static func mapGameEnvelope(
        _ env: GameEnvelope,
        data: Data,
        decoder: JSONDecoder
    ) throws(LichessBotError) -> LichessGameStreamEvent {
        switch env.type {
        case "gameFull":
            do {
                return .gameFull(try decoder.decode(LichessGameFullPayload.self, from: data))
            } catch {
                throw .malformedNDJSON("gameFull: \(error.localizedDescription)")
            }
        case "gameState":
            do {
                return .gameState(try decoder.decode(LichessGameStatePayload.self, from: data))
            } catch {
                throw .malformedNDJSON("gameState: \(error.localizedDescription)")
            }
        case "chatLine":
            return .chatLine(username: env.username ?? "", text: env.text ?? "", room: env.room ?? "player")
        case "opponentGone":
            return .opponentGone(gone: env.gone ?? false, claimWinInSeconds: env.claimWinInSeconds)
        default:
            return .unknown(env.type)
        }
    }
}
