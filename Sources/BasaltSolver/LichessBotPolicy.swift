import BasaltEnvs
import Darwin
import Foundation

public struct LichessTimeControlSpec: Sendable, Equatable, Codable {
    public let initialSeconds: Int
    public let incrementSeconds: Int

    public init(initialSeconds: Int, incrementSeconds: Int) {
        self.initialSeconds = max(0, initialSeconds)
        self.incrementSeconds = max(0, incrementSeconds)
    }

    public var label: String {
        "\(initialSeconds)+\(incrementSeconds)"
    }

    public static func parse(_ raw: String) throws(LichessBotError) -> LichessTimeControlSpec {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        switch trimmed {
        case "bullet": return LichessTimeControlSpec(initialSeconds: 60, incrementSeconds: 0)
        case "blitz": return LichessTimeControlSpec(initialSeconds: 180, incrementSeconds: 0)
        case "rapid": return LichessTimeControlSpec(initialSeconds: 300, incrementSeconds: 0)
        default: break
        }
        let parts = trimmed.split(separator: "+", omittingEmptySubsequences: false)
        guard parts.count == 2 else {
            throw .invalidPosition("Invalid time control '\(raw)'; expected <init>+<inc> (e.g. 1+0, 3+2, 60s+0s)")
        }
        let initSec = try parseInitialComponent(String(parts[0]), fullRaw: raw)
        let incSec = try parseIncrementComponent(String(parts[1]), fullRaw: raw)
        guard initSec > 0 || incSec > 0 else {
            throw .invalidPosition("Time control '\(raw)' must have positive initial or increment time")
        }
        return LichessTimeControlSpec(initialSeconds: initSec, incrementSeconds: incSec)
    }

    private static func parseInitialComponent(_ part: String, fullRaw: String) throws(LichessBotError) -> Int {
        if part.hasSuffix("s"), let sec = Int(part.dropLast()), sec >= 0 { return sec }
        if part.hasSuffix("m"), let mins = Int(part.dropLast()), mins >= 0 { return mins * 60 }
        guard let val = Int(part), val >= 0 else {
            throw .invalidPosition("Invalid initial time in '\(fullRaw)'")
        }
        return val <= 20 ? val * 60 : val
    }

    private static func parseIncrementComponent(_ part: String, fullRaw: String) throws(LichessBotError) -> Int {
        if part.hasSuffix("s"), let sec = Int(part.dropLast()), sec >= 0 { return sec }
        if part.hasSuffix("m"), let mins = Int(part.dropLast()), mins >= 0 { return mins * 60 }
        guard let val = Int(part), val >= 0 else {
            throw .invalidPosition("Invalid increment time in '\(fullRaw)'")
        }
        return val
    }
}

public struct LichessChallengeFilterConfig: Sendable, Equatable {
    public var botsOnly: Bool
    public var allowedVariants: Set<LichessVariantKey>
    public var allowedTimeControls: [LichessTimeControlSpec]
    public var minInitialSeconds: Int = 15
    public var maxInitialSeconds: Int = 1800
    public var minIncrementSeconds: Int = 0
    public var maxIncrementSeconds: Int = 30
    public var minChallengerRating: Int?
    public var maxChallengerRating: Int?
    public var allowRated: Bool = true
    public var allowCasual: Bool = true
    public var maxConcurrentGames: Int

    public init(
        botsOnly: Bool = true,
        allowedVariants: Set<LichessVariantKey> = [.standard, .chess960],
        allowedTimeControls: [LichessTimeControlSpec] = [],
        maxConcurrentGames: Int = 1
    ) {
        self.botsOnly = botsOnly
        self.allowedVariants = allowedVariants
        self.allowedTimeControls = allowedTimeControls
        self.maxConcurrentGames = max(1, maxConcurrentGames)
    }
}

public enum LichessChallengeDecision: Sendable, Equatable {
    case accept
    case decline(reason: String)
}

public enum LichessChallengePolicy {
    public static func evaluate(
        challenge: LichessChallenge,
        activeGameCount: Int,
        selfUsername: String? = nil,
        config: LichessChallengeFilterConfig
    ) -> LichessChallengeDecision {
        if let selfName = selfUsername?.lowercased(), challenge.challenger.id.lowercased() == selfName {
            return .decline(reason: "generic")
        }
        if activeGameCount >= max(1, config.maxConcurrentGames) {
            return .decline(reason: "later")
        }
        if config.botsOnly, !challenge.challenger.isBot {
            return .decline(reason: "onlyBot")
        }
        guard let variant = challenge.variant.variantKey, config.allowedVariants.contains(variant) else {
            return .decline(reason: "variant")
        }
        if challenge.rated, !config.allowRated {
            return .decline(reason: "casual")
        }
        if !challenge.rated, !config.allowCasual {
            return .decline(reason: "rated")
        }
        if let timeDecline = evaluateTimeControl(challenge.timeControl, config: config) {
            return .decline(reason: timeDecline)
        }
        if let ratingDecline = evaluateRating(challenge.challenger.rating, config: config) {
            return .decline(reason: ratingDecline)
        }
        return .accept
    }

    private static func evaluateTimeControl(
        _ tc: LichessTimeControlInfo,
        config: LichessChallengeFilterConfig
    ) -> String? {
        guard tc.type == "clock", let limit = tc.limit, let inc = tc.increment else {
            return "timeControl"
        }
        if !config.allowedTimeControls.isEmpty {
            let matched = config.allowedTimeControls.contains {
                $0.initialSeconds == limit && $0.incrementSeconds == inc
            }
            return matched ? nil : "timeControl"
        }
        if limit < config.minInitialSeconds { return "tooFast" }
        if limit > config.maxInitialSeconds { return "tooSlow" }
        if inc < config.minIncrementSeconds || inc > config.maxIncrementSeconds {
            return "timeControl"
        }
        return nil
    }

    private static func evaluateRating(_ rating: Int?, config: LichessChallengeFilterConfig) -> String? {
        if let minRating = config.minChallengerRating {
            guard let rating, rating >= minRating else { return "generic" }
        }
        if let maxRating = config.maxChallengerRating {
            guard let rating, rating <= maxRating else { return "generic" }
        }
        return nil
    }
}

public enum LichessPositionReconstructor {
    public static func reconstructPosition(
        initialFen: String,
        variant: LichessVariantKey,
        moves: [String]
    ) throws(LichessBotError) -> Chess {
        var pos = try makeInitialPosition(initialFen: initialFen, variant: variant)
        for uci in moves {
            let trimmed = uci.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }
            let action: Int
            do {
                action = try pos.action(uci: Substring(trimmed))
                _ = try pos.step(action)
            } catch {
                throw .illegalMove(uci: trimmed, fen: pos.fen)
            }
        }
        return pos
    }

    private static func makeInitialPosition(
        initialFen: String,
        variant: LichessVariantKey
    ) throws(LichessBotError) -> Chess {
        let trimmed = initialFen.trimmingCharacters(in: .whitespacesAndNewlines)
        let is960 = variant == .chess960
        if trimmed.isEmpty || trimmed == "startpos" {
            if is960 {
                do {
                    return try Chess(fischerRandomIndex: 518)
                } catch {
                    throw .invalidPosition("\(error)")
                }
            }
            return Chess()
        }
        do {
            return try Chess(fen: trimmed, isChess960: is960)
        } catch {
            throw .invalidPosition("FEN '\(trimmed)': \(error)")
        }
    }

    public static func canonicalToChessAction(position: Chess, canonicalAction: Int) -> Int? {
        let candidates = position.legalMovesUCI
        for item in candidates where item.action == canonicalAction {
            return item.action
        }
        var env = UnifiedBoardEnv(chess: position)
        guard env.legalMask.contains(canonicalAction) else { return nil }
        guard (try? env.step(canonicalAction)) != nil, case .chess(let nextChess) = env.state else {
            return nil
        }
        let targetHash = nextChess.zobristHash
        for item in candidates {
            var copy = position
            if (try? copy.step(item.action)) != nil, copy.zobristHash == targetHash {
                return item.action
            }
        }
        return nil
    }

    public static func legalUCI(position: Chess, chessAction: Int) -> String? {
        for item in position.legalMovesUCI where item.action == chessAction {
            return item.uci
        }
        return nil
    }
}

public enum LichessClockBridge {
    public static func allocateMove(
        state: LichessGameStatePayload,
        clockConfig: LichessGameClock?,
        botIsWhite: Bool,
        ply: Int,
        budget: SolverResourceBudget,
        networkBufferMs: Int = 250
    ) -> RapidMoveAllocation {
        let initialMs = max(1_000, clockConfig?.initial ?? max(state.wtime, state.btime))
        let incMs = max(0, clockConfig?.increment ?? (botIsWhite ? state.winc : state.binc))
        let reserve = max(150, networkBufferMs)
        let control = RapidTimeControl(
            initialMilliseconds: initialMs,
            incrementMilliseconds: incMs,
            minReserveMilliseconds: reserve,
            maxMovesHorizon: 60,
            hardFractionCap: 0.15
        )
        var clock = RapidClockState(control: control)
        clock.whiteRemainingMilliseconds = max(0, state.wtime)
        clock.blackRemainingMilliseconds = max(0, state.btime)
        clock.moveCountWhite = (ply + 1) / 2
        clock.moveCountBlack = ply / 2
        return RapidTimeControlPolicy.allocateMove(
            clock: clock,
            whiteToMove: botIsWhite,
            ply: ply,
            control: control,
            budget: budget
        )
    }
}

public struct LichessScorecardEntry: Sendable, Codable, Equatable {
    public var timestamp: String
    public var gameId: String
    public var url: String
    public var variant: String
    public var rated: Bool = false
    public var botColor: String
    public var opponent: String
    public var opponentIsBot: Bool = true
    public var result: String
    public var status: String
    public var plies: Int = 0
    public var avgMoveMs: Double = 0
    public var maxMoveMs: Double = 0
    public var modelId: String = "goodmai/basalt-ts-v3-solver"

    public init(
        gameId: String,
        variant: String,
        botColor: String,
        opponent: String,
        result: String,
        status: String
    ) {
        self.timestamp = ISO8601DateFormatter().string(from: Date())
        self.gameId = gameId
        self.url = "https://lichess.org/\(gameId)"
        self.variant = variant
        self.botColor = botColor
        self.opponent = opponent
        self.result = result
        self.status = status
    }
}

public enum LichessScorecardWriter {
    public static func append(
        entry: LichessScorecardEntry,
        to path: String,
        redactToken: String? = nil
    ) throws {
        let expanded = (path as NSString).expandingTildeInPath
        let url = URL(fileURLWithPath: expanded)
        let parent = url.deletingLastPathComponent()
        try FileManager.default.createDirectory(
            at: parent,
            withIntermediateDirectories: true,
            attributes: [.posixPermissions: 0o700]
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let encoded = try encoder.encode(entry)
        var line = String(decoding: encoded, as: UTF8.self)
        if let redactToken, !redactToken.isEmpty {
            line = LichessSecretRedactor.redact(line, token: redactToken)
        }
        line.append("\n")
        let fd = Darwin.open(
            expanded,
            O_WRONLY | O_CREAT | O_APPEND | O_NOFOLLOW | O_CLOEXEC,
            0o600
        )
        guard fd >= 0 else {
            throw LichessBotError.transportFailure("Unable to open scorecard file '\(expanded)': errno \(errno)")
        }
        defer { _ = Darwin.close(fd) }
        var info = stat()
        guard fstat(fd, &info) == 0, (info.st_mode & S_IFMT) == S_IFREG else {
            throw LichessBotError.transportFailure("Refused non-regular scorecard file '\(expanded)'")
        }
        let bytes = Array(line.utf8)
        let written = bytes.withUnsafeBytes { ptr in
            Darwin.write(fd, ptr.baseAddress, ptr.count)
        }
        guard written == bytes.count else {
            throw LichessBotError.transportFailure("Short write to scorecard '\(expanded)'")
        }
    }
}
