import BasaltEnvs
import BasaltSolver
import BasaltSolverMLX
import Foundation
import Testing

@Suite("TS-21 Lichess Bot API v2 Client, Policy, Chess960 Replay, and Solver Match Runner")
struct LichessBotClientTests {
    @Test("li_token resolution prefers li_token, falls back to LI_TOKEN, and fails closed when missing or empty")
    func tokenResolutionAndRedaction() throws {
        #expect(try LichessSecretRedactor.resolveToken(environment: ["li_token": " lip_abc123 ", "LI_TOKEN": "lip_other"]) == "lip_abc123")
        #expect(try LichessSecretRedactor.resolveToken(environment: ["LI_TOKEN": "lip_fallback"]) == "lip_fallback")
        #expect(throws: LichessTokenError.missingToken) {
            _ = try LichessSecretRedactor.resolveToken(environment: [:])
        }
        #expect(throws: LichessTokenError.emptyToken) {
            _ = try LichessSecretRedactor.resolveToken(environment: ["li_token": "   \n"])
        }

        let secret = "lip_super_secret_token_987"
        let scrubbed = LichessSecretRedactor.redact("Authorization: Bearer \(secret) failed for \(secret)", token: secret)
        #expect(!scrubbed.contains(secret))
        #expect(scrubbed.contains("[REDACTED]"))
    }

    @Test("NDJSON parser decodes event and game streams cleanly and skips keepalive or unknown types")
    func ndjsonDecodingAndResilience() throws {
        #expect(try LichessNDJSONParser.decodeStreamEvent(line: "   ") == nil)
        #expect(try LichessNDJSONParser.decodeGameEvent(line: "") == nil)

        let challengeLine = #"{"type":"challenge","challenge":{"id":"ch1","challenger":{"id":"stockbot","name":"StockBot","title":"BOT","rating":1900},"variant":{"key":"chess960"},"rated":false,"timeControl":{"type":"clock","limit":180,"increment":2}}}"#
        let ev1 = try LichessNDJSONParser.decodeStreamEvent(line: challengeLine)
        guard case .challenge(let ch) = ev1 else {
            Issue.record("Expected challenge event")
            return
        }
        #expect(ch.id == "ch1")
        #expect(ch.challenger.isBot)
        #expect(ch.variant.variantKey == .chess960)
        #expect(ch.timeControl.limit == 180)

        let startLine = #"{"type":"gameStart","game":{"gameId":"gm42","color":"white","isMyTurn":true,"opponent":{"id":"opp","username":"OppBot","rating":1800}}}"#
        let ev2 = try LichessNDJSONParser.decodeStreamEvent(line: startLine)
        guard case .gameStart(let summary) = ev2 else {
            Issue.record("Expected gameStart event")
            return
        }
        #expect(summary.resolvedGameId == "gm42")

        let unknownEv = try LichessNDJSONParser.decodeStreamEvent(line: #"{"type":"futureEvent"}"#)
        #expect(unknownEv == .unknown("futureEvent"))

        let gameFullLine = #"{"type":"gameFull","id":"gm42","variant":{"key":"standard"},"clock":{"initial":60000,"increment":0},"rated":false,"white":{"id":"mybot","name":"MyBot","title":"BOT"},"black":{"id":"opp","name":"OppBot","title":"BOT"},"initialFen":"startpos","state":{"moves":"e2e4 e7e5","wtime":60000,"btime":60000,"winc":0,"binc":0,"status":"started"}}"#
        let g1 = try LichessNDJSONParser.decodeGameEvent(line: gameFullLine)
        guard case .gameFull(let full) = g1 else {
            Issue.record("Expected gameFull event")
            return
        }
        #expect(full.state.moveList == ["e2e4", "e7e5"])
        #expect(full.state.isOngoing)

        let chat = try LichessNDJSONParser.decodeGameEvent(line: #"{"type":"chatLine","username":"opp","text":"gl","room":"player"}"#)
        #expect(chat == .chatLine(username: "opp", text: "gl", room: "player"))

        #expect(throws: LichessBotError.self) {
            _ = try LichessNDJSONParser.decodeStreamEvent(line: "{not-json")
        }
    }

    @Test("Challenge filter enforces botsOnly, variants, time controls, rating bounds, and maxConcurrent")
    func challengeAdmissionPolicy() throws {
        let tc1p0 = try LichessTimeControlSpec.parse("1+0")
        let tc3p2 = try LichessTimeControlSpec.parse("3+2")
        let tc60s = try LichessTimeControlSpec.parse("60s+0s")
        #expect(tc1p0 == tc60s)
        #expect(tc3p0Equals(tc3p2, 180, 2))

        var config = LichessChallengeFilterConfig(
            botsOnly: true,
            allowedVariants: [.standard, .chess960],
            allowedTimeControls: [tc1p0, tc3p2],
            maxConcurrentGames: 1
        )
        config.minChallengerRating = 1200
        config.maxChallengerRating = 2400
        let validChallenge = makeChallenge(id: "c1", challengerTitle: "BOT", rating: 1700, variant: "chess960", limit: 180, inc: 2)
        #expect(LichessChallengePolicy.evaluate(challenge: validChallenge, activeGameCount: 0, selfUsername: "mybot", config: config) == .accept)
        #expect(LichessChallengePolicy.evaluate(challenge: validChallenge, activeGameCount: 1, selfUsername: "mybot", config: config) == .decline(reason: "later"))

        let humanChallenge = makeChallenge(id: "c2", challengerTitle: nil, rating: 1700, variant: "standard", limit: 60, inc: 0)
        #expect(LichessChallengePolicy.evaluate(challenge: humanChallenge, activeGameCount: 0, selfUsername: "mybot", config: config) == .decline(reason: "onlyBot"))

        let crazyChallenge = makeChallenge(id: "c3", challengerTitle: "BOT", rating: 1700, variant: "crazyhouse", limit: 60, inc: 0)
        #expect(LichessChallengePolicy.evaluate(challenge: crazyChallenge, activeGameCount: 0, selfUsername: "mybot", config: config) == .decline(reason: "variant"))

        let badTC = makeChallenge(id: "c4", challengerTitle: "BOT", rating: 1700, variant: "standard", limit: 600, inc: 5)
        #expect(LichessChallengePolicy.evaluate(challenge: badTC, activeGameCount: 0, selfUsername: "mybot", config: config) == .decline(reason: "timeControl"))

        let lowRated = makeChallenge(id: "c5", challengerTitle: "BOT", rating: 900, variant: "standard", limit: 60, inc: 0)
        #expect(LichessChallengePolicy.evaluate(challenge: lowRated, activeGameCount: 0, selfUsername: "mybot", config: config) == .decline(reason: "generic"))
    }

    @Test("Standard Chess and Chess960 replay handles initialFen, castling, and canonical action mapping")
    func standardAndChess960Replay() throws {
        let stdPos = try LichessPositionReconstructor.reconstructPosition(
            initialFen: "startpos",
            variant: .standard,
            moves: ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "e1g1"]
        )
        #expect(!stdPos.whiteToMove)
        #expect(!stdPos.isChess960)
        #expect(stdPos.boardPiece(atAbsoluteSquare: 6)?.kind == ChessPiece.king)
        #expect(stdPos.boardPiece(atAbsoluteSquare: 5)?.kind == ChessPiece.rook)

        let fen960 = "r3k2r/8/8/8/8/8/8/R3K2R w HAha - 0 1"
        let pos960 = try LichessPositionReconstructor.reconstructPosition(
            initialFen: fen960,
            variant: .chess960,
            moves: ["e1h1", "e8a8"]
        )
        #expect(pos960.isChess960)
        #expect(pos960.whiteToMove)
        #expect(pos960.boardPiece(atAbsoluteSquare: 6)?.kind == ChessPiece.king)
        #expect(pos960.boardPiece(atAbsoluteSquare: 5)?.kind == ChessPiece.rook)
        #expect(pos960.boardPiece(atAbsoluteSquare: 58)?.kind == ChessPiece.king)
        #expect(pos960.boardPiece(atAbsoluteSquare: 59)?.kind == ChessPiece.rook)

        let castleReady = try LichessPositionReconstructor.reconstructPosition(
            initialFen: fen960, variant: .chess960, moves: [])
        let kingSideCanonical = 4 * 73 + 2 * 7 + 1
        let chessAct = try #require(LichessPositionReconstructor.canonicalToChessAction(
            position: castleReady, canonicalAction: kingSideCanonical))
        let uci = try #require(LichessPositionReconstructor.legalUCI(position: castleReady, chessAction: chessAct))
        #expect(uci == "e1h1")

        #expect(throws: LichessBotError.self) {
            _ = try LichessPositionReconstructor.reconstructPosition(
                initialFen: "startpos", variant: .standard, moves: ["e2e5"])
        }
    }

    @Test("Mocked transport handles HTTP 429 Retry-After, BOT verification, and end-to-end game play with redacted scorecard")
    func mockedEndToEndGameAndRateLimit() async throws {
        let token = "lip_mock_secret_value_42"
        let tempDir = FileManager.default.temporaryDirectory.appending(path: "lichess-test-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tempDir) }
        let scorecardPath = tempDir.appending(path: "scorecard.jsonl").path

        let transport = MockLichessTransport(token: token)
        await transport.configureScriptedMatch()
        let sleepRecorder = SleepRecorder()

        let client = try LichessBotClient(
            baseURLString: "https://lichess.org",
            token: token,
            transport: transport,
            backoff: LichessBackoffPolicy(baseDelaySeconds: 0.05, maxDelaySeconds: 1.0, defaultRateLimitSeconds: 2, maxRetries: 2),
            sleep: { duration in await sleepRecorder.record(duration) }
        )

        let selector = FixedFirstLegalSelector()
        var sessionCfg = LichessMatchSessionConfig(
            filter: LichessChallengeFilterConfig(botsOnly: true, allowedVariants: [.standard, .chess960], maxConcurrentGames: 1),
            maxGames: 1,
            scorecardPath: scorecardPath
        )
        sessionCfg.modelId = "goodmai/basalt-ts-v3-solver"
        let runner = LichessBotRunner(
            client: client,
            moveSelector: selector,
            config: sessionCfg,
            tokenForRedaction: token,
            logHandler: { _ in }
        )

        let report = try await runner.runSession()
        #expect(report.account.username == "BasaltBot")
        #expect(report.account.isBot)
        #expect(report.acceptedChallenges == 1)
        #expect(report.declinedChallenges == 1)
        #expect(report.games.count == 1)
        #expect(report.games.first?.result == "win")
        #expect(report.games.first?.gameId == "g99")

        let recordedSleeps = await sleepRecorder.delays
        #expect(recordedSleeps.contains(.seconds(1)))

        let submittedMoves = await transport.submittedMoves
        #expect(submittedMoves.count == 1)
        #expect(submittedMoves.first?.gameId == "g99")

        let declinedIds = await transport.declinedChallengeIds
        #expect(declinedIds == ["ch_human"])

        let rawScorecard = try String(contentsOfFile: scorecardPath, encoding: .utf8)
        #expect(!rawScorecard.contains(token))
        #expect(rawScorecard.contains("g99"))
    }

    private func tc3p0Equals(_ spec: LichessTimeControlSpec, _ initSec: Int, _ incSec: Int) -> Bool {
        spec.initialSeconds == initSec && spec.incrementSeconds == incSec
    }

    private func makeChallenge(
        id: String,
        challengerTitle: String?,
        rating: Int?,
        variant: String,
        limit: Int,
        inc: Int
    ) -> LichessChallenge {
        LichessChallenge(
            id: id,
            challenger: LichessUserSummary(id: "u_\(id)", name: "User_\(id)", title: challengerTitle, rating: rating),
            variant: LichessVariantInfo(key: variant),
            rated: false,
            timeControl: LichessTimeControlInfo(type: "clock", limit: limit, increment: inc)
        )
    }
}

@Suite("TS-21 Lichess Bot Account Redaction & Solver Move Selection")
struct LichessBotSolverTests {
    @Test("LichessBotClient rejects non-BOT accounts and redacts secrets in HTTP errors")
    func nonBotAccountAndErrorRedaction() async throws {
        let token = "lip_private_leak_check"
        let transport = MockLichessTransport(token: token)
        await transport.setAccountResponse(status: 200, json: #"{"id":"human1","username":"HumanUser"}"#)
        let client = try LichessBotClient(
            token: token,
            transport: transport,
            backoff: LichessBackoffPolicy(maxRetries: 0),
            sleep: { _ in }
        )
        await #expect(throws: LichessBotError.notABotAccount(username: "HumanUser", title: nil)) {
            _ = try await client.verifyBotAccount()
        }

        await transport.setAccountResponse(status: 401, json: #"{"error":"invalid token \#(token)"}"#)
        do {
            _ = try await client.verifyBotAccount()
            Issue.record("Expected HTTP 401 error")
        } catch let err as LichessBotError {
            #expect(!err.description.contains(token))
            #expect(err.description.contains("[REDACTED]"))
        }
    }

    @Test("LichessSolverMoveSelector picks legal UCI moves on Standard Chess and Chess960 with synthetic actor")
    func syntheticSolverMoveSelection() async throws {
        var cfg = SolverModelConfig(spec: UnifiedSolverToken.boardSpec)
        cfg.latentDimensions = 32
        cfg.operatorDimensions = 16
        cfg.attentionHeads = 2
        let actor = SolverLatentActor(modelConfig: cfg, ksClusters: 8, koClusters: 8, condLayers: 1, goalLayers: 1, seed: 7)
        let selector = LichessSolverMoveSelector(actor: actor, depthConfig: DepthRegulatorConfig(), maxDepthBinCap: 1)

        let stdPos = Chess()
        let stdState = LichessGameStatePayload(
            moves: "", wtime: 60_000, btime: 60_000, winc: 0, binc: 0, status: "started")
        let stdChoice = try await selector.selectMove(for: LichessMoveRequest(
            gameId: "std1", position: stdPos, state: stdState,
            clockConfig: LichessGameClock(initial: 60_000, increment: 0), botIsWhite: true, ply: 0))
        #expect(stdPos.legalMovesUCI.map(\.uci).contains(stdChoice.uci))

        let pos960 = try Chess(fischerRandomIndex: 284)
        let choice960 = try await selector.selectMove(for: LichessMoveRequest(
            gameId: "c960", position: pos960, state: stdState,
            clockConfig: LichessGameClock(initial: 60_000, increment: 0), botIsWhite: true, ply: 0))
        #expect(pos960.legalMovesUCI.map(\.uci).contains(choice960.uci))
        await selector.releaseResources()
    }
}

private struct FixedFirstLegalSelector: LichessMoveSelector {
    func selectMove(for request: LichessMoveRequest) async throws -> LichessMoveChoice {
        guard let first = request.position.legalMovesUCI.first?.uci else {
            throw LichessBotError.invalidPosition("no legal move")
        }
        return LichessMoveChoice(uci: first, elapsedMs: 1.5)
    }
}

private actor SleepRecorder {
    var delays: [Duration] = []

    func record(_ delay: Duration) {
        delays.append(delay)
    }
}

private actor MockLichessTransport: LichessTransport {
    private let expectedToken: String
    private var accountStatus = 200
    private var accountJSON = #"{"id":"basaltbot","username":"BasaltBot","title":"BOT"}"#
    private var eventStreamCalls = 0
    private var eventLines: [String] = []
    private var gameLines: [String] = []
    private var return429OnFirstMove = false
    private(set) var submittedMoves: [(gameId: String, uci: String)] = []
    private(set) var declinedChallengeIds: [String] = []

    init(token: String) {
        self.expectedToken = token
    }

    func setAccountResponse(status: Int, json: String) {
        accountStatus = status
        accountJSON = json
    }

    func configureScriptedMatch() {
        return429OnFirstMove = true
        eventLines = [
            "",
            #"{"type":"challenge","challenge":{"id":"ch_human","challenger":{"id":"human","name":"Human"},"variant":{"key":"standard"},"rated":false,"timeControl":{"type":"clock","limit":60,"increment":0}}}"#,
            #"{"type":"challenge","challenge":{"id":"ch_bot","challenger":{"id":"oppbot","name":"OppBot","title":"BOT","rating":1600},"variant":{"key":"chess960"},"rated":false,"timeControl":{"type":"clock","limit":60,"increment":0}}}"#,
            #"{"type":"gameStart","game":{"gameId":"g99","color":"white"}}"#,
        ]
        gameLines = [
            #"{"type":"gameFull","id":"g99","variant":{"key":"chess960"},"clock":{"initial":60000,"increment":0},"rated":false,"white":{"id":"basaltbot","name":"BasaltBot","title":"BOT"},"black":{"id":"oppbot","name":"OppBot","title":"BOT"},"initialFen":"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1","state":{"moves":"","wtime":60000,"btime":60000,"winc":0,"binc":0,"status":"started"}}"#,
            #"{"type":"gameState","moves":"a2a3","wtime":59500,"btime":60000,"winc":0,"binc":0,"status":"started"}"#,
            #"{"type":"gameState","moves":"a2a3 a7a6","wtime":59500,"btime":59000,"winc":0,"binc":0,"status":"mate","winner":"white"}"#,
        ]
    }

    func data(for request: URLRequest) async throws -> LichessHTTPResponse {
        let auth = request.value(forHTTPHeaderField: "Authorization") ?? ""
        if auth != "Bearer \(expectedToken)" {
            return LichessHTTPResponse(statusCode: 401, body: Data("unauthorized".utf8))
        }
        let path = request.url?.path ?? ""
        if path == "/api/account" {
            return LichessHTTPResponse(statusCode: accountStatus, body: Data(accountJSON.utf8))
        }
        if path.hasPrefix("/api/challenge/") && path.hasSuffix("/decline") {
            let comps = path.split(separator: "/")
            if comps.count >= 3 { declinedChallengeIds.append(String(comps[2])) }
            return LichessHTTPResponse(statusCode: 200, body: Data(#"{"ok":true}"#.utf8))
        }
        if path.hasPrefix("/api/challenge/") && path.hasSuffix("/accept") {
            return LichessHTTPResponse(statusCode: 200, body: Data(#"{"ok":true}"#.utf8))
        }
        if path.hasPrefix("/api/bot/game/") && path.contains("/move/") {
            if return429OnFirstMove {
                return429OnFirstMove = false
                return LichessHTTPResponse(statusCode: 429, headers: ["retry-after": "1"], body: Data("slow down".utf8))
            }
            let comps = path.split(separator: "/")
            if comps.count >= 6 {
                submittedMoves.append((gameId: String(comps[3]), uci: String(comps[5])))
            }
            return LichessHTTPResponse(statusCode: 200, body: Data(#"{"ok":true}"#.utf8))
        }
        return LichessHTTPResponse(statusCode: 200, body: Data(#"{"ok":true}"#.utf8))
    }

    func lineStream(for request: URLRequest) async throws -> (
        statusCode: Int,
        headers: [String: String],
        lines: AsyncThrowingStream<String, Error>
    ) {
        let path = request.url?.path ?? ""
        let payload: [String]
        if path == "/api/stream/event" {
            eventStreamCalls += 1
            payload = eventStreamCalls == 1 ? eventLines : []
        } else if path == "/api/bot/game/stream/g99" {
            payload = gameLines
        } else {
            payload = []
        }
        let stream = AsyncThrowingStream<String, Error> { continuation in
            for line in payload {
                continuation.yield(line)
            }
            continuation.finish()
        }
        return (200, [:], stream)
    }
}
