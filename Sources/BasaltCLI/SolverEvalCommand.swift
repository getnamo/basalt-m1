import ArgumentParser
import BasaltBench
import BasaltCore
import BasaltEnvs
import BasaltSolver
import BasaltSolverMLX
import Foundation

public struct SolverEvalVariantReport: Sendable, Codable, Equatable {
    public let variant: String
    public let primaryMetric: Double
    public let smoothedElo: Double
    public let avgTotalFlopsPerEpisode: Double
    public let avgSearchFlopsPerEpisode: Double
    public let avgEnvStepsPerEpisode: Double
    public let avgMsPerEpisode: Double
    public let rawPValue: Double
    public let perDepthHolmP: Double
    public let extended: SolverExtendedMetrics?

    enum CodingKeys: String, CodingKey {
        case variant
        case primaryMetric = "primary_metric"
        case smoothedElo = "smoothed_elo"
        case avgTotalFlopsPerEpisode = "avg_total_flops_per_episode"
        case avgSearchFlopsPerEpisode = "avg_search_flops_per_episode"
        case avgEnvStepsPerEpisode = "avg_env_steps_per_episode"
        case avgMsPerEpisode = "avg_ms_per_episode"
        case rawPValue = "raw_p_value"
        case perDepthHolmP = "per_depth_holm_p"
        case extended
    }

    public init(row: AblationMetricsRow) {
        self.variant = row.variant.rawValue
        self.primaryMetric = row.primaryMetric
        self.smoothedElo = row.smoothedElo
        self.avgTotalFlopsPerEpisode = row.avgTotalFLOPsPerEpisode
        self.avgSearchFlopsPerEpisode = row.avgSearchOnlyFLOPsPerEpisode
        self.avgEnvStepsPerEpisode = row.avgEnvStepsPerEpisode
        self.avgMsPerEpisode = row.avgMsPerEpisode
        self.rawPValue = row.rawPValue
        self.perDepthHolmP = row.perDepthHolmP
        self.extended = row.extended
    }
}

public struct SolverEvalReport: Sendable, Codable, Equatable {
    public let schemaVersion: Int
    public let environment: String
    public let teacherMode: String
    public let episodes: Int
    public let variants: [SolverEvalVariantReport]

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case environment
        case teacherMode = "teacher_mode"
        case episodes
        case variants
    }

    public init(
        schemaVersion: Int = 2,
        environment: String,
        teacherMode: String,
        episodes: Int,
        variants: [SolverEvalVariantReport]
    ) {
        self.schemaVersion = schemaVersion
        self.environment = environment
        self.teacherMode = teacherMode
        self.episodes = episodes
        self.variants = variants
    }
}

extension SolverCommand {
    struct Eval: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            abstract: "Evaluate TS-LAJEPA-MoE with TS-11 diagnostics and emit eval_metrics.json (schema_version 2)"
        )

        @Option(name: .long, help: "Environment: rubik | checkers | chess.")
        var env: String = "rubik"

        @Option(name: .long, help: "Teacher mode: oracle | none.")
        var teacher: String = "oracle"

        @Option(name: .long, help: "Latent dimension.")
        var dim: Int = 256

        @Option(name: .long, help: "Episodes / ballots count.")
        var episodes: Int = 16

        @Option(name: .long, help: "Phase 2 warmup steps before eval.")
        var trainSteps: Int = 16

        @Option(name: .long, help: "Chess Lichess JSONL path.")
        var puzzlesPath: String = FileManager.default.homeDirectoryForCurrentUser
            .appending(path: ".basalt/puzzles/chess/chess_mate2to5_10k.jsonl").path

        @Option(name: .long, help: "Output JSON path.")
        var output: String = "eval_metrics.json"

        mutating func run() async throws {
            let envName = env.lowercased()
            guard let teacherMode = SolverTeacherMode(rawValue: teacher.lowercased()) else {
                throw ValidationError("Invalid --teacher '\(teacher)'; expected oracle | none")
            }
            let setup = try Train.environmentSetup(env: envName)
            var modelCfg = SolverModelConfig(spec: setup.spec)
            modelCfg.latentDimensions = dim
            modelCfg.operatorDimensions = min(64, dim / 2)
            modelCfg.attentionHeads = max(1, min(8, dim / 16))
            try modelCfg.validate()

            let frozenCfg = modelCfg
            let epCount = max(1, episodes)
            let warmup = max(0, trainSteps)
            let chessPath = puzzlesPath
            let outPath = output
            try await GPULock.withLock {
                let rows = try await Self.evaluateUnderLock(
                    envName: envName, modelCfg: frozenCfg,
                    teacherMode: teacherMode, episodes: epCount, trainSteps: warmup, puzzlesPath: chessPath)
                let report = SolverEvalReport(
                    environment: envName,
                    teacherMode: teacherMode.rawValue,
                    episodes: epCount,
                    variants: rows.map(SolverEvalVariantReport.init(row:)))
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
                let data = try encoder.encode(report)
                let outURL = URL(fileURLWithPath: outPath)
                try FileManager.default.createDirectory(at: outURL.deletingLastPathComponent(), withIntermediateDirectories: true)
                try data.write(to: outURL, options: .atomic)
                for r in rows {
                    print(String(
                        format: "EVAL ENV=%@ VAR=%@ metric=%.3f p=%.4f holm=%.4f sol_s=%.2f",
                        r.environment, r.variant.rawValue, r.primaryMetric, r.rawPValue, r.perDepthHolmP,
                        r.extended?.solutionsPerSecond ?? 0.0))
                }
            }
        }

        private static func evaluateUnderLock(
            envName: String, modelCfg: SolverModelConfig,
            teacherMode: SolverTeacherMode, episodes: Int, trainSteps: Int, puzzlesPath: String
        ) async throws -> [AblationMetricsRow] {
            let setup = try Train.environmentSetup(env: envName)
            let actorA = SolverLatentActor(modelConfig: modelCfg, seed: 1)
            let actorB = SolverLatentActor(modelConfig: modelCfg, seed: 2)
            var setupRNG = EnvRNG(seed: 42)
            let trajs = Train.sampleTrajectories(env: envName, count: 64, puzzlesPath: puzzlesPath, rng: &setupRNG)
            if trainSteps > 0, let pool = TrajectoryPool(trajs) {
                await Ablate.warmupActor(
                    actor: actorA, pool: pool, modelCfg: modelCfg,
                    goalTokens: setup.goalTokens, mode: teacherMode, steps: trainSteps)
            }
            let opts = SolverEvalOptions(evalDiagnostics: true)
            let evalVariants: [SolverAblationVariant] = [.full, .fixedDepth1]
            var rows: [AblationMetricsRow] = []
            if envName == "checkers" {
                let ballots = Array(CheckersBallots.standard156().prefix(min(156, episodes)))
                for v in evalVariants {
                    rows.append(try await SolverAblationRunner.evaluateCheckersBallots(
                        actor: actorA, opponentActor: actorB, variant: v, ballots: ballots, options: opts))
                }
            } else if envName == "chess" {
                let puzzles = Ablate.loadChessPositions(path: puzzlesPath, limit: episodes)
                for v in evalVariants {
                    rows.append(try await SolverAblationRunner.evaluateChessPuzzles(
                        actor: actorA, opponentActor: actorB, variant: v, puzzles: puzzles, options: opts))
                }
            } else {
                var rng = EnvRNG(seed: 77)
                let positions = (0 ..< episodes).map { i in
                    let depth = 1 + (i % 5)
                    return (start: RubikCube.scramble(depth: depth, using: &rng).0, distance: depth)
                }
                for v in evalVariants {
                    rows.append(try await SolverAblationRunner.evaluateRubik(
                        actor: actorA, variant: v, positions: positions, options: opts))
                }
            }
            await actorA.releaseResources()
            await actorB.releaseResources()
            return SolverAblationRunner.applySignificance(rows, baselineVariant: .fixedDepth1)
        }
    }
}
