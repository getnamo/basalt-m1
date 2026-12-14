import BasaltEnvs
import Foundation

public struct LichessMoveRequest: Sendable {
    public let gameId: String
    public let position: Chess
    public let state: LichessGameStatePayload
    public let clockConfig: LichessGameClock?
    public let botIsWhite: Bool
    public let ply: Int

    public init(
        gameId: String,
        position: Chess,
        state: LichessGameStatePayload,
        clockConfig: LichessGameClock?,
        botIsWhite: Bool,
        ply: Int
    ) {
        self.gameId = gameId
        self.position = position
        self.state = state
        self.clockConfig = clockConfig
        self.botIsWhite = botIsWhite
        self.ply = ply
    }
}

public struct LichessMoveChoice: Sendable, Equatable {
    public let uci: String
    public let elapsedMs: Double
    public let searchScoreCp: Float
    public let depthBin: Int
    public let usedPreSearchOverride: Bool

    public init(
        uci: String,
        elapsedMs: Double,
        searchScoreCp: Float = 0,
        depthBin: Int = 0,
        usedPreSearchOverride: Bool = false
    ) {
        self.uci = uci
        self.elapsedMs = elapsedMs
        self.searchScoreCp = searchScoreCp
        self.depthBin = depthBin
        self.usedPreSearchOverride = usedPreSearchOverride
    }
}

public protocol LichessMoveSelector: Sendable {
    func selectMove(for request: LichessMoveRequest) async throws -> LichessMoveChoice
}

public struct LichessMatchSessionConfig: Sendable, Equatable {
    public var filter: LichessChallengeFilterConfig
    public var challengeBot: String?
    public var autoMatchCount: Int
    public var maxGames: Int?
    public var ratedChallenges: Bool
    public var outgoingTimeControl: LichessTimeControlSpec = LichessTimeControlSpec(initialSeconds: 60, incrementSeconds: 0)
    public var outgoingVariant: LichessVariantKey = .standard
    public var scorecardPath: String?
    public var modelId: String = "goodmai/basalt-ts-v3-solver"
    public var baseURLString: String = "https://lichess.org"

    public init(
        filter: LichessChallengeFilterConfig = LichessChallengeFilterConfig(),
        challengeBot: String? = nil,
        autoMatchCount: Int = 0,
        maxGames: Int? = nil,
        ratedChallenges: Bool = false,
        scorecardPath: String? = ".basalt/lichess-games.jsonl"
    ) {
        self.filter = filter
        self.challengeBot = challengeBot
        self.autoMatchCount = max(0, autoMatchCount)
        self.maxGames = maxGames
        self.ratedChallenges = ratedChallenges
        self.scorecardPath = scorecardPath
    }
}

public struct LichessSessionReport: Sendable, Equatable {
    public let account: LichessAccountProfile
    public let games: [LichessScorecardEntry]
    public let acceptedChallenges: Int
    public let declinedChallenges: Int

    public init(
        account: LichessAccountProfile,
        games: [LichessScorecardEntry],
        acceptedChallenges: Int,
        declinedChallenges: Int
    ) {
        self.account = account
        self.games = games
        self.acceptedChallenges = acceptedChallenges
        self.declinedChallenges = declinedChallenges
    }
}

public actor LichessBotRunner {
    private enum Signal: Sendable {
        case event(LichessStreamEvent)
        case eventStreamEnded(String?)
        case gameFinished(gameId: String, entry: LichessScorecardEntry?, error: String?)
    }

    private struct OutgoingState {
        var queue: [String] = []
        var pendingChallengeId: String?
        var remainingAutoChallenges: Int
        var completedCount: Int = 0
    }

    private struct SessionState {
        let account: LichessAccountProfile
        var outgoing: OutgoingState
        var activeGames: Set<String> = []
        var completedGames: [LichessScorecardEntry] = []
        var acceptedCount: Int = 0
        var declinedCount: Int = 0
        let targetGames: Int?
    }

    private let client: LichessBotClient
    private let moveSelector: any LichessMoveSelector
    private let config: LichessMatchSessionConfig
    private let tokenForRedaction: String
    private let logHandler: @Sendable (String) -> Void

    public init(
        client: LichessBotClient,
        moveSelector: any LichessMoveSelector,
        config: LichessMatchSessionConfig,
        tokenForRedaction: String = "",
        logHandler: @escaping @Sendable (String) -> Void = { print($0) }
    ) {
        self.client = client
        self.moveSelector = moveSelector
        self.config = config
        self.tokenForRedaction = tokenForRedaction
        self.logHandler = logHandler
    }

    public func runSession() async throws -> LichessSessionReport {
        let account = try await client.verifyBotAccount()
        log("Lichess BOT verified: @\(account.username) (title=\(account.title ?? "none"))")
        let outgoing = try await buildInitialOutgoingState(selfUsername: account.username)
        var session = SessionState(
            account: account,
            outgoing: outgoing,
            targetGames: resolvedTargetGames()
        )
        try await dispatchNextChallengeIfIdle(
            outgoing: &session.outgoing,
            activeGames: session.activeGames,
            targetGames: session.targetGames
        )

        let (signals, continuation) = AsyncStream<Signal>.makeStream()
        try await withThrowingTaskGroup(of: Void.self) { group in
            group.addTask {
                await self.pumpEvents(into: continuation)
            }
            for await signal in signals {
                try await processSignal(
                    signal,
                    session: &session,
                    group: &group,
                    continuation: continuation
                )
            }
            group.cancelAll()
        }

        return LichessSessionReport(
            account: account,
            games: session.completedGames,
            acceptedChallenges: session.acceptedCount,
            declinedChallenges: session.declinedCount
        )
    }

    public func playSingleGame(gameId: String, selfUsername: String) async throws -> LichessScorecardEntry? {
        var gameFull: LichessGameFullPayload?
        var latestState: LichessGameStatePayload?
        var lastSubmittedPly = -1
        var moveTimesMs: [Double] = []

        for try await event in await client.streamGame(gameId: gameId) {
            switch event {
            case .gameFull(let full):
                gameFull = full
                latestState = full.state
                if let ms = try await maybePlayTurn(
                    full: full, state: full.state, selfUsername: selfUsername, lastSubmittedPly: &lastSubmittedPly
                ) {
                    moveTimesMs.append(ms)
                }
            case .gameState(let state):
                latestState = state
                if let full = gameFull, let ms = try await maybePlayTurn(
                    full: full, state: state, selfUsername: selfUsername, lastSubmittedPly: &lastSubmittedPly
                ) {
                    moveTimesMs.append(ms)
                }
            case .chatLine, .opponentGone, .unknown:
                break
            }
        }
        guard let full = gameFull, let finalState = latestState else { return nil }
        return buildScorecardEntry(full: full, state: finalState, selfUsername: selfUsername, moveTimesMs: moveTimesMs)
    }
}

extension LichessBotRunner {
    private func processSignal(
        _ signal: Signal,
        session: inout SessionState,
        group: inout ThrowingTaskGroup<Void, Error>,
        continuation: AsyncStream<Signal>.Continuation
    ) async throws {
        switch signal {
        case .event(let ev):
            try await handleStreamEvent(ev, session: &session, group: &group, continuation: continuation)
        case .eventStreamEnded(let errMsg):
            if let errMsg { log("Event stream ended: \(errMsg)") }
            if session.activeGames.isEmpty { continuation.finish() }
        case .gameFinished(let gameId, let entry, let errMsg):
            session.activeGames.remove(gameId)
            if let errMsg { log("Game \(gameId) error: \(errMsg)") }
            if let entry {
                session.completedGames.append(entry)
                session.outgoing.completedCount = session.completedGames.count
                recordScorecard(entry)
            }
            if let targetGames = session.targetGames, session.completedGames.count >= targetGames {
                continuation.finish()
            } else {
                try? await dispatchNextChallengeIfIdle(
                    outgoing: &session.outgoing,
                    activeGames: session.activeGames,
                    targetGames: session.targetGames
                )
            }
        }
    }

    private func resolvedTargetGames() -> Int? {
        if let maxGames = config.maxGames { return max(1, maxGames) }
        if config.autoMatchCount > 0 { return config.autoMatchCount }
        if config.challengeBot != nil { return 1 }
        return nil
    }

    private func buildInitialOutgoingState(selfUsername: String) async throws -> OutgoingState {
        var queue: [String] = []
        if let targetBot = config.challengeBot, !targetBot.isEmpty {
            queue.append(targetBot)
        } else if config.autoMatchCount > 0 {
            let bots = try await client.onlineBots(limit: 50)
            let selfLower = selfUsername.lowercased()
            queue = bots.filter { $0.id.lowercased() != selfLower && $0.disabled != true }.map(\.username)
        }
        let budget = config.challengeBot != nil ? 1 : config.autoMatchCount
        return OutgoingState(queue: queue, pendingChallengeId: nil, remainingAutoChallenges: budget)
    }

    private func dispatchNextChallengeIfIdle(
        outgoing: inout OutgoingState,
        activeGames: Set<String>,
        targetGames: Int?
    ) async throws {
        if let targetGames, outgoing.completedCount >= targetGames { return }
        guard activeGames.count < config.filter.maxConcurrentGames,
              outgoing.pendingChallengeId == nil,
              outgoing.remainingAutoChallenges > 0,
              !outgoing.queue.isEmpty
        else { return }
        let target = outgoing.queue.removeFirst()
        outgoing.remainingAutoChallenges -= 1
        let req = LichessChallengeCreateRequest(
            rated: config.ratedChallenges,
            clockLimitSeconds: config.outgoingTimeControl.initialSeconds,
            clockIncrementSeconds: config.outgoingTimeControl.incrementSeconds,
            variant: config.outgoingVariant
        )
        let created = try await client.createChallenge(username: target, options: req)
        outgoing.pendingChallengeId = created.id
        log("Challenged bot @\(target) (id=\(created.id), \(config.outgoingVariant.rawValue) \(config.outgoingTimeControl.label))")
    }

    private func pumpEvents(into continuation: AsyncStream<Signal>.Continuation) async {
        do {
            for try await event in await client.streamEvents() {
                if Task.isCancelled { break }
                continuation.yield(.event(event))
            }
            continuation.yield(.eventStreamEnded(nil))
        } catch is CancellationError {
            continuation.yield(.eventStreamEnded(nil))
        } catch {
            continuation.yield(.eventStreamEnded(LichessSecretRedactor.redact("\(error)", token: tokenForRedaction)))
        }
    }

    private func handleStreamEvent(
        _ event: LichessStreamEvent,
        session: inout SessionState,
        group: inout ThrowingTaskGroup<Void, Error>,
        continuation: AsyncStream<Signal>.Continuation
    ) async throws {
        switch event {
        case .challenge(let ch):
            if ch.challenger.id.lowercased() == session.account.id.lowercased() { return }
            let decision = LichessChallengePolicy.evaluate(
                challenge: ch, activeGameCount: session.activeGames.count,
                selfUsername: session.account.username, config: config.filter)
            switch decision {
            case .accept:
                try await client.acceptChallenge(id: ch.id)
                session.acceptedCount += 1
                log("Accepted challenge \(ch.id) from @\(ch.challenger.name)")
            case .decline(let reason):
                try await client.declineChallenge(id: ch.id, reason: reason)
                session.declinedCount += 1
                log("Declined challenge \(ch.id) from @\(ch.challenger.name) (reason=\(reason))")
            }
        case .challengeCanceled(let ch), .challengeDeclined(let ch):
            if session.outgoing.pendingChallengeId == ch.id {
                session.outgoing.pendingChallengeId = nil
                try? await dispatchNextChallengeIfIdle(
                    outgoing: &session.outgoing, activeGames: session.activeGames, targetGames: session.targetGames)
            }
        case .gameStart(let game):
            let gameId = game.resolvedGameId
            guard !gameId.isEmpty, !session.activeGames.contains(gameId) else { return }
            if session.outgoing.pendingChallengeId != nil { session.outgoing.pendingChallengeId = nil }
            session.activeGames.insert(gameId)
            log("Starting game \(config.baseURLString)/\(gameId)")
            let username = session.account.username
            group.addTask {
                do {
                    let entry = try await self.playSingleGame(gameId: gameId, selfUsername: username)
                    continuation.yield(.gameFinished(gameId: gameId, entry: entry, error: nil))
                } catch {
                    let safeErr = LichessSecretRedactor.redact("\(error)", token: self.tokenForRedaction)
                    continuation.yield(.gameFinished(gameId: gameId, entry: nil, error: safeErr))
                }
            }
        case .gameFinish, .unknown:
            break
        }
    }
}

extension LichessBotRunner {
    private func maybePlayTurn(
        full: LichessGameFullPayload,
        state: LichessGameStatePayload,
        selfUsername: String,
        lastSubmittedPly: inout Int
    ) async throws -> Double? {
        guard state.isOngoing else { return nil }
        guard let variant = full.variant.variantKey else {
            throw LichessBotError.invalidPosition("Unsupported variant '\(full.variant.key)'")
        }
        let moves = state.moveList
        let ply = moves.count
        guard ply != lastSubmittedPly else { return nil }
        let botIsWhite = full.white.id?.lowercased() == selfUsername.lowercased()
            || full.white.name?.lowercased() == selfUsername.lowercased()
        let position = try LichessPositionReconstructor.reconstructPosition(
            initialFen: full.initialFen, variant: variant, moves: moves)
        guard position.outcome == .ongoing, position.whiteToMove == botIsWhite else { return nil }
        let request = LichessMoveRequest(
            gameId: full.id, position: position, state: state,
            clockConfig: full.clock, botIsWhite: botIsWhite, ply: ply)
        let choice = try await moveSelector.selectMove(for: request)
        guard let validUCI = verifyLegalMove(choice.uci, in: position) else {
            throw LichessBotError.illegalMove(uci: choice.uci, fen: position.fen)
        }
        lastSubmittedPly = ply
        try await client.submitMove(gameId: full.id, uci: validUCI)
        log("Game \(full.id) ply=\(ply) move=\(validUCI) (\(String(format: "%.1f", choice.elapsedMs))ms)")
        return choice.elapsedMs
    }

    private func verifyLegalMove(_ uci: String, in position: Chess) -> String? {
        for item in position.legalMovesUCI where item.uci == uci {
            return item.uci
        }
        return nil
    }

    private func buildScorecardEntry(
        full: LichessGameFullPayload,
        state: LichessGameStatePayload,
        selfUsername: String,
        moveTimesMs: [Double]
    ) -> LichessScorecardEntry {
        let botIsWhite = full.white.id?.lowercased() == selfUsername.lowercased()
            || full.white.name?.lowercased() == selfUsername.lowercased()
        let opponent = botIsWhite ? full.black : full.white
        let result: String
        if state.status == "aborted" || state.status == "noStart" {
            result = "aborted"
        } else if let winner = state.winner {
            result = (winner == "white") == botIsWhite ? "win" : "loss"
        } else {
            result = "draw"
        }
        var entry = LichessScorecardEntry(
            gameId: full.id,
            variant: full.variant.key,
            botColor: botIsWhite ? "white" : "black",
            opponent: opponent.name ?? opponent.id ?? "unknown",
            result: result,
            status: state.status
        )
        entry.url = "\(config.baseURLString)/\(full.id)"
        entry.rated = full.rated ?? false
        entry.opponentIsBot = opponent.isBot
        entry.plies = state.moveList.count
        entry.avgMoveMs = moveTimesMs.isEmpty ? 0 : moveTimesMs.reduce(0, +) / Double(moveTimesMs.count)
        entry.maxMoveMs = moveTimesMs.max() ?? 0
        entry.modelId = config.modelId
        return entry
    }

    private func recordScorecard(_ entry: LichessScorecardEntry) {
        guard let path = config.scorecardPath, !path.isEmpty else { return }
        do {
            try LichessScorecardWriter.append(entry: entry, to: path, redactToken: tokenForRedaction)
            log("Scorecard recorded: \(entry.url) result=\(entry.result) status=\(entry.status) plies=\(entry.plies)")
        } catch {
            log("Scorecard write warning: \(LichessSecretRedactor.redact("\(error)", token: tokenForRedaction))")
        }
    }

    private func log(_ message: String) {
        logHandler(LichessSecretRedactor.redact(message, token: tokenForRedaction))
    }
}
