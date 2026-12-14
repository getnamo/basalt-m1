import ArgumentParser
import BasaltBench
import BasaltCore
import BasaltEnvs
import BasaltSolver
import BasaltSolverMLX
import Foundation

extension SolverCommand {
    struct Lichess: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "lichess",
            abstract: "Connect TS-LAJEPA-MoE solver to Lichess Bot API v2 (Standard Chess & Chess960)"
        )

        @Option(name: .long, help: "HuggingFace repo ID or local checkpoint directory.")
        var model: String = "goodmai/basalt-ts-v3-solver"

        @Flag(name: .long, inversion: .prefixedNo, help: "Only accept challenges from BOT accounts.")
        var botsOnly: Bool = true

        @Option(name: .long, help: "Comma-separated variants to play: standard,chess960.")
        var variants: String = "standard,chess960"

        @Option(name: .long, help: "Optional comma-separated allowed time controls (e.g. 1+0,3+2,5+0).")
        var timeControls: String?

        @Option(name: .long, help: "Optional minimum challenger rating.")
        var minRating: Int?

        @Option(name: .long, help: "Optional maximum challenger rating.")
        var maxRating: Int?

        @Option(name: .long, help: "Challenge a specific Lichess bot handle.")
        var challengeBot: String?

        @Option(name: .long, help: "Automatically challenge up to N online bots.")
        var autoMatch: Int = 0

        @Option(name: .long, help: "Maximum concurrent games.")
        var maxConcurrent: Int = 1

        @Flag(name: .long, help: "Play rated games when issuing outgoing challenges (default casual).")
        var rated: Bool = false

        @Flag(name: .long, help: "Play casual games (mutually exclusive with --rated).")
        var casual: Bool = false

        @Option(name: .long, help: "JSONL scorecard output path.")
        var scorecard: String = ".basalt/lichess-games.jsonl"

        @Option(name: .long, help: "Maximum completed games before exiting.")
        var maxGames: Int?

        @Option(name: .long, help: "Lichess API base URL.")
        var baseUrl: String = "https://lichess.org"

        @Flag(name: .long, help: "Verify li_token, BOT account status, and model checkpoint without playing.")
        var dryRun: Bool = false

        mutating func validate() throws {
            if rated && casual {
                throw ValidationError("--rated and --casual are mutually exclusive")
            }
            if maxConcurrent < 1 {
                throw ValidationError("--max-concurrent must be at least 1")
            }
            if autoMatch < 0 {
                throw ValidationError("--auto-match cannot be negative")
            }
            if let maxGames, maxGames < 1 {
                throw ValidationError("--max-games must be at least 1")
            }
            if let minRating, let maxRating, minRating > maxRating {
                throw ValidationError("--min-rating cannot exceed --max-rating")
            }
        }

        mutating func run() async throws {
            let token: String
            do {
                token = try LichessSecretRedactor.resolveToken()
            } catch {
                throw ValidationError("\(error)")
            }
            let sessionConfig = try buildSessionConfig()
            let client = try LichessBotClient(baseURLString: sessionConfig.baseURLString, token: token)
            if dryRun {
                try await runDryCheck(client: client, config: sessionConfig, token: token)
                return
            }
            let modelSpec = model
            let report = try await GPULock.withLock(timeout: .seconds(300)) {
                let selector = try await LichessSolverMoveSelector.load(modelSpec: modelSpec)
                let runner = LichessBotRunner(
                    client: client,
                    moveSelector: selector,
                    config: sessionConfig,
                    tokenForRedaction: token
                )
                do {
                    let result = try await runner.runSession()
                    await withTaskCancellationShield {
                        await selector.releaseResources()
                    }
                    return result
                } catch {
                    await withTaskCancellationShield {
                        await selector.releaseResources()
                    }
                    throw error
                }
            }
            print("LICHESS_SESSION bot=@\(report.account.username) games=\(report.games.count) accepted=\(report.acceptedChallenges) declined=\(report.declinedChallenges)")
        }
    }
}

extension SolverCommand.Lichess {
    private func buildSessionConfig() throws -> LichessMatchSessionConfig {
        let parsedVariants = try parseVariants(variants)
        let parsedTCs = try parseTimeControls(timeControls)
        var filter = LichessChallengeFilterConfig(
            botsOnly: botsOnly,
            allowedVariants: parsedVariants,
            allowedTimeControls: parsedTCs,
            maxConcurrentGames: maxConcurrent
        )
        filter.minChallengerRating = minRating
        filter.maxChallengerRating = maxRating
        let outgoingTC = parsedTCs.first ?? LichessTimeControlSpec(initialSeconds: 60, incrementSeconds: 0)
        let outgoingVariant: LichessVariantKey = parsedVariants.contains(.standard) ? .standard : .chess960
        var sessionConfig = LichessMatchSessionConfig(
            filter: filter,
            challengeBot: challengeBot,
            autoMatchCount: autoMatch,
            maxGames: maxGames,
            ratedChallenges: rated && !casual,
            scorecardPath: scorecard
        )
        sessionConfig.outgoingTimeControl = outgoingTC
        sessionConfig.outgoingVariant = outgoingVariant
        sessionConfig.modelId = model
        sessionConfig.baseURLString = baseUrl
        return sessionConfig
    }

    private func parseVariants(_ csv: String) throws -> Set<LichessVariantKey> {
        var out: Set<LichessVariantKey> = []
        for token in csv.split(separator: ",") {
            let key = token.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            guard let parsed = LichessVariantKey(rawValue: key) else {
                throw ValidationError("Unsupported variant '\(key)'; expected standard,chess960")
            }
            out.insert(parsed)
        }
        guard !out.isEmpty else {
            throw ValidationError("--variants must specify at least one variant")
        }
        return out
    }

    private func parseTimeControls(_ csv: String?) throws -> [LichessTimeControlSpec] {
        guard let csv, !csv.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return [] }
        var specs: [LichessTimeControlSpec] = []
        for raw in csv.split(separator: ",") {
            specs.append(try LichessTimeControlSpec.parse(String(raw)))
        }
        return specs
    }

    private func runDryCheck(
        client: LichessBotClient,
        config: LichessMatchSessionConfig,
        token: String
    ) async throws {
        let profile = try await client.verifyBotAccount()
        let ckptDir = try await LichessSolverMoveSelector.resolveCheckpointDirectory(modelSpec: model)
        let hasConfig = FileManager.default.fileExists(atPath: ckptDir.appending(path: "config.json").path)
        let hasWeights = FileManager.default.fileExists(atPath: ckptDir.appending(path: "model.safetensors").path)
        guard hasConfig && hasWeights else {
            throw ValidationError("Checkpoint at \(ckptDir.path) is incomplete (missing config.json or model.safetensors)")
        }
        var onlineCount = 0
        if config.autoMatchCount > 0 || config.challengeBot != nil {
            let online = try await client.onlineBots(limit: 20)
            let selfLower = profile.id.lowercased()
            onlineCount = online.filter { $0.id.lowercased() != selfLower && $0.disabled != true }.count
        }
        let msg = "LICHESS_DRY_RUN ok=true bot=@\(profile.username) title=\(profile.title ?? "none") "
            + "variants=\(config.filter.allowedVariants.map(\.rawValue).sorted().joined(separator: ",")) "
            + "botsOnly=\(config.filter.botsOnly) onlineBots=\(onlineCount) model=\(config.modelId)"
        print(LichessSecretRedactor.redact(msg, token: token))
    }
}
