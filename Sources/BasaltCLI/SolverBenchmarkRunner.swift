import ArgumentParser
import BasaltBench
import BasaltCore
import BasaltEnvs
import BasaltSolver
import BasaltSolverMLX
import Foundation
import MLX
import MLXOptimizers

extension SolverCommand {
    struct Ablate: AsyncParsableCommand {
        static let configuration = CommandConfiguration(abstract: "Run TS-06 paired ablations and TS-07 teacher comparisons under GPULock")

        @Option(name: .long, help: "Environment: rubik | checkers | chess | chess960 | chess960_rapid.")
        var env: String = "rubik"

        @Option(name: .long, help: "Rapid preset for chess960_rapid: bullet1p0 | rapid3p2 | rapid5p0 | fastEval.")
        var rapidPreset: String = "fastEval"

        @Option(name: .long, help: "Teacher mode: oracle | none.")
        var teacher: String = "oracle"

        @Option(name: .long, help: "Latent dimension.")
        var dim: Int = 256

        @Option(name: .long, help: "Episodes / ballots count.")
        var episodes: Int = 32

        @Option(name: .long, help: "Phase 2 warmup steps before ablation eval.")
        var trainSteps: Int = 16

        @Option(name: .long, help: "Chess Lichess JSONL path.")
        var puzzlesPath: String = FileManager.default.homeDirectoryForCurrentUser
            .appending(path: ".basalt/puzzles/chess/chess_mate2to5_10k.jsonl").path

        mutating func run() async throws {
            let envName = env.lowercased()
            guard let teacherMode = SolverTeacherMode(rawValue: teacher.lowercased()) else {
                throw ValidationError("Invalid --teacher '\(teacher)'; expected oracle | none")
            }
            guard let parsedPreset = RapidTimePreset(rawValue: rapidPreset) else {
                throw ValidationError("Invalid --rapid-preset '\(rapidPreset)'; expected bullet1p0 | rapid3p2 | rapid5p0 | fastEval")
            }
            let setup = try Train.environmentSetup(env: envName)
            var modelCfg = SolverModelConfig(spec: setup.spec)
            modelCfg.latentDimensions = dim
            modelCfg.operatorDimensions = min(64, dim / 2)
            modelCfg.attentionHeads = max(1, min(8, dim / 16))
            try modelCfg.validate()

            let request = AblateRunRequest(
                envName: envName, modelCfg: modelCfg, teacherMode: teacherMode,
                episodes: episodes, trainSteps: trainSteps, puzzlesPath: puzzlesPath, rapidPreset: parsedPreset)
            try await GPULock.withLock {
                let rows = try await Self.runUnderLock(request)
                for r in rows {
                    print(String(
                        format: "ENV=%@ TEACHER=%@ VAR=%@ metric=%.3f elo=%.1f p=%.4f holm=%.4f totalFLOPs=%.1f searchFLOPs=%.1f envSteps=%.1f ms=%.2f",
                        r.environment, teacherMode.rawValue, r.variant.rawValue, r.primaryMetric, r.smoothedElo,
                        r.rawPValue, r.perDepthHolmP,
                        r.avgTotalFLOPsPerEpisode, r.avgSearchOnlyFLOPsPerEpisode, r.avgEnvStepsPerEpisode, r.avgMsPerEpisode))
                }
            }
        }

        private struct AblateRunRequest: Sendable {
            let envName: String
            let modelCfg: SolverModelConfig
            let teacherMode: SolverTeacherMode
            let episodes: Int
            let trainSteps: Int
            let puzzlesPath: String
            let rapidPreset: RapidTimePreset
        }

        private static func runUnderLock(_ req: AblateRunRequest) async throws -> [AblationMetricsRow] {
            let setup = try Train.environmentSetup(env: req.envName)
            let actorA = SolverLatentActor(modelConfig: req.modelCfg, seed: 1)
            let actorB = SolverLatentActor(modelConfig: req.modelCfg, seed: 2)
            var setupRNG = EnvRNG(seed: 42)
            let trajs = Train.sampleTrajectories(env: req.envName, count: 64, puzzlesPath: req.puzzlesPath, rng: &setupRNG)
            if req.trainSteps > 0, let pool = TrajectoryPool(trajs) {
                await warmupActor(actor: actorA, pool: pool, modelCfg: req.modelCfg, goalTokens: setup.goalTokens, mode: req.teacherMode, steps: req.trainSteps)
            }
            let variants: [SolverAblationVariant] = [.full, .fixedDepth1, .fixedDepth8, .fixedDepth32, .noMSub, .noMotivation, .noPredictor]
            let rows = try await evaluateVariants(variants: variants, actorA: actorA, actorB: actorB, req: req)
            await actorA.releaseResources()
            await actorB.releaseResources()
            return rows
        }

        private static func evaluateVariants(
            variants: [SolverAblationVariant], actorA: SolverLatentActor, actorB: SolverLatentActor, req: AblateRunRequest
        ) async throws -> [AblationMetricsRow] {
            var rows: [AblationMetricsRow] = []
            switch req.envName {
            case "checkers":
                let ballots = Array(CheckersBallots.standard156().prefix(max(1, min(156, req.episodes))))
                for v in variants {
                    rows.append(try await SolverAblationRunner.evaluateCheckersBallots(actor: actorA, opponentActor: actorB, variant: v, ballots: ballots))
                }
            case "chess":
                let puzzles = loadChessPositions(path: req.puzzlesPath, limit: max(1, req.episodes), isChess960: false)
                for v in variants {
                    rows.append(try await SolverAblationRunner.evaluateChessPuzzles(actor: actorA, opponentActor: actorB, variant: v, puzzles: puzzles))
                }
            case "chess960":
                let puzzles = loadChessPositions(path: req.puzzlesPath, limit: max(1, req.episodes), isChess960: true)
                for v in variants {
                    rows.append(try await SolverAblationRunner.evaluateChess960Puzzles(actor: actorA, opponentActor: actorB, variant: v, puzzles: puzzles))
                }
            case "chess960_rapid":
                let indices = Array(DatasetSplit.fischerRandomIndices(for: .test).prefix(max(1, req.episodes)))
                let evalCfg = RapidChess960EvalConfig(timePreset: req.rapidPreset, scharnaglIndices: indices)
                for v in variants {
                    rows.append(try await SolverAblationRunner.evaluateRapidChess960(actor: actorA, opponentActor: actorB, variant: v, config: evalCfg))
                }
            default:
                var rng = EnvRNG(seed: 77)
                let positions = (0 ..< max(1, req.episodes)).map { i in
                    let depth = 1 + (i % 5)
                    return (start: RubikCube.scramble(depth: depth, using: &rng).0, distance: depth)
                }
                for v in variants {
                    rows.append(try await SolverAblationRunner.evaluateRubik(actor: actorA, variant: v, positions: positions))
                }
            }
            return SolverAblationRunner.applySignificance(rows)
        }

        static func warmupActor(
            actor: SolverLatentActor, pool: TrajectoryPool, modelCfg: SolverModelConfig,
            goalTokens: [UInt8], mode: SolverTeacherMode, steps: Int
        ) async {
            var rng = EnvRNG(seed: 19)
            guard let b0 = pool.sample(batchSize: 16, horizon: 1, terminalFraction: 0.25, using: &rng) else { return }
            let obs = DualLatentBatchTensors(b0).tokens[0..., 0, 0...]
            let goal = MLXArray(goalTokens.map(Int32.init)).reshaped(1, goalTokens.count)
            let legalMask = MLXArray.ones([16, modelCfg.actionCount], dtype: .bool)
            var piTargetData = [Float](repeating: 0, count: 16 * modelCfg.actionCount)
            for row in 0 ..< 16 {
                let act = mode == .oracle ? Int(b0.actions[row]) : (row % modelCfg.actionCount)
                piTargetData[row * modelCfg.actionCount + max(0, min(modelCfg.actionCount - 1, act))] = 1.0
            }
            let dTarget = MLXArray(Array(repeating: Float(mode == .oracle ? 2.0 : 8.0), count: 16))
            let batch = PhaseTwoBatch(
                observations: PhaseTwoObservations(obsTokens: obs, hindsightTokens: obs, goalTokens: goal),
                legalMaskTensor: legalMask,
                policyTargets: MLXArray(piTargetData).reshaped(16, modelCfg.actionCount),
                targets: PhaseTwoTargets(value: MLXArray(Array(repeating: Float(mode == .oracle ? 1.0 : 0.0), count: 16)), dWin: dTarget, dLoss: dTarget),
                masks: PhaseTwoMasks(
                    hindsightActive: MLXArray(Array(repeating: true, count: 16)),
                    shiftMask: MLXArray(Array(repeating: Float(0.5), count: 16)),
                    motivation: MLXArray(Array(repeating: Float(0.5), count: 16 * 3)).reshaped(16, 3)))
            await actor.runPhaseTwoWarmup(batch: batch, mode: mode, steps: steps)
        }

        static func loadChessPositions(path: String, limit: Int, isChess960: Bool = false) -> [Chess] {
            guard let raw = try? String(contentsOfFile: path, encoding: .utf8) else {
                return isChess960 ? (DatasetSplit.fischerRandomIndices(for: .test).prefix(limit).compactMap { try? Chess(fischerRandomIndex: $0) }) : [Chess()]
            }
            struct Row: Decodable { let fen: String; let game: String?; let fischer_random_index: Int? }
            let dec = JSONDecoder()
            let parsed = raw.split(separator: "\n").compactMap { line -> Chess? in
                guard let d = line.data(using: .utf8), let row = try? dec.decode(Row.self, from: d) else { return nil }
                let row960 = row.game == "chess960" || row.fischer_random_index != nil || isChess960
                return try? Chess(fen: row.fen, isChess960: row960)
            }
            if !parsed.isEmpty { return Array(parsed.prefix(limit)) }
            return isChess960 ? (DatasetSplit.fischerRandomIndices(for: .test).prefix(limit).compactMap { try? Chess(fischerRandomIndex: $0) }) : [Chess()]
        }
    }
}
