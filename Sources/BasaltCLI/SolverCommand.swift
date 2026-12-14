import ArgumentParser
import BasaltEnvs
import BasaltSolver
import BasaltSolverMLX
import Foundation
import MLX
import MLXOptimizers

struct SolverCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "solver",
        abstract: "Train and evaluate TS-LAJEPA-MoE world models",
        subcommands: [Train.self, Bench.self, Ablate.self, Eval.self, HFVerify.self, ExternalBench.self, Lichess.self]
    )

    struct Train: AsyncParsableCommand {
        static let configuration = CommandConfiguration(abstract: "Train phase-1 Dual-Latent JEPA and E-Means banks")

        @Option(name: .long, help: "Training phase (1).")
        var phase: Int = 1

        @Option(name: .long, help: "Environment: rubik | checkers | draughts100 | chess | chess960 | chess960_rapid.")
        var env: String = "rubik"

        @Option(name: .long, help: "Latent dimension.")
        var dim: Int = 256

        @Option(name: .long, help: "Training steps.")
        var steps: Int = 100

        @Option(name: .long, help: "Batch size.")
        var batchSize: Int = 512

        @Option(name: .long, help: "Regularizer: vicreg | sigreg.")
        var regularizer: String = "vicreg"

        @Option(name: .long, help: "Optional Chess Lichess JSONL corpus path.")
        var puzzlesPath: String = FileManager.default.homeDirectoryForCurrentUser
            .appending(path: ".basalt/puzzles/chess/chess_mate2to5_10k.jsonl").path

        @Option(name: .long, help: "Output checkpoint directory.")
        var output: String = FileManager.default.homeDirectoryForCurrentUser
            .appending(path: ".basalt/solver").path

        mutating func run() async throws {
            guard phase == 1 else { throw ValidationError("Only --phase 1 is supported here") }
            guard let reg = SolverRegularizerKind(rawValue: regularizer.lowercased()) else {
                throw ValidationError("Invalid regularizer: \(regularizer)")
            }
            var trainConfig = PhaseOneTrainConfig()
            trainConfig.totalSteps = max(1, steps)
            trainConfig.lossWeights.regularizer = reg
            let setup = try Self.environmentSetup(env: env)
            var modelConfig = SolverModelConfig(spec: setup.spec)
            modelConfig.latentDimensions = dim
            modelConfig.operatorDimensions = min(64, dim / 2)
            modelConfig.attentionHeads = max(1, min(8, dim / 16))
            try modelConfig.validate()

            var rng = EnvRNG(seed: 42)
            let trajectories = Self.sampleTrajectories(env: env.lowercased(), count: 256, puzzlesPath: puzzlesPath, rng: &rng)
            guard let pool = TrajectoryPool(trajectories) else {
                throw ValidationError("Failed to generate trajectories for \(env)")
            }
            let model = SolverDualLatentModel(config: modelConfig)
            let optimizer = AdamW(learningRate: trainConfig.learningRate)
            let bankS = OnlineSphericalEMeansBank(config: SphericalEMeansConfig(clusters: trainConfig.ksClusters, dimensions: dim, totalSteps: Int64(steps)))
            let bankO = OnlineSphericalEMeansBank(config: SphericalEMeansConfig(clusters: trainConfig.koClusters, dimensions: modelConfig.operatorDimensions, totalSteps: Int64(steps)))
            let h = PhaseOneSchedule.batchHorizon(full: modelConfig.rolloutHorizon)

            for s in 0 ..< steps {
                guard let batch = pool.sample(batchSize: batchSize, horizon: h, terminalFraction: 0.25, using: &rng) else { continue }
                let report = SolverPhaseOneTrainer.trainStep(
                    model: model, optimizer: optimizer, bankS: bankS, bankO: bankO,
                    input: PhaseOneStepInput(batch: batch, goalTokens: setup.goalTokens, stepIndex: s, config: trainConfig))
                if s == 0 || s == steps - 1 || (s + 1) % max(1, steps / 5) == 0 {
                    print(String(format: "step=%d loss=%.4f pred=%.4f goal=%.4f k_roll=%d", s + 1, report.totalLoss, report.predLoss, report.goalLoss, report.rolloutHorizon))
                }
            }
            let valBatches = (0 ..< 4).compactMap { _ in pool.sample(batchSize: min(256, batchSize), horizon: h, terminalFraction: 0.25, using: &rng) }
            let val = SolverPhaseOneTrainer.validate(model: model, bankS: bankS, bankO: bankO, batches: valBatches)
            let outDir = URL(fileURLWithPath: output)
            try model.saveInferenceCheckpoint(
                to: outDir.appending(path: "\(env.lowercased())_phase1.safetensors"),
                muError: val.muError, sigmaErrorSq: val.sigmaErrorSq, regularizerName: reg.rawValue)
            try MLX.save(arrays: bankS.exportArrays(prefix: "ema_s").merging(bankO.exportArrays(prefix: "ema_o")) { a, _ in a },
                         url: outDir.appending(path: "\(env.lowercased())_banks.safetensors"))
            print(String(format: "done top1=%.3f mu_e=%.5f sigma_e2=%.5f utilS=%.2f utilO=%.2f", val.top1ActionAccuracy, val.muError, val.sigmaErrorSq, val.bankSUtilization, val.bankOUtilization))
        }

        struct EnvSetup {
            let spec: EnvSpec
            let goalTokens: [UInt8]
        }

        static func environmentSetup(env: String) throws -> EnvSetup {
            switch env.lowercased() {
            case "rubik": return EnvSetup(spec: RubikCube.spec, goalTokens: RubikCube().goalTokens(solverToMove: true))
            case "checkers": return EnvSetup(spec: Checkers.spec, goalTokens: Checkers().goalTokens(solverToMove: true))
            case "draughts100": return EnvSetup(spec: Draughts100.spec, goalTokens: Draughts100().goalTokens(solverToMove: true))
            case "chess", "fast_chess", "chess960", "chess960_rapid":
                return EnvSetup(spec: Chess.spec, goalTokens: Chess().goalTokens(solverToMove: true))
            default: throw ValidationError("Unknown env '\(env)'; expected rubik | checkers | draughts100 | chess | chess960 | chess960_rapid")
            }
        }

        static func sampleTrajectories(
            env: String, count: Int, puzzlesPath: String = "", offset: Int = 0, rng: inout EnvRNG
        ) -> [Trajectory] {
            let lower = env.lowercased()
            if lower == "chess" || lower == "chess960" || lower == "chess960_rapid" {
                return sampleChessFamily(env: lower, count: count, puzzlesPath: puzzlesPath, offset: offset, rng: &rng)
            }
            let endgames = lower == "checkers" ? CheckersEndgames.positions(maxPieces: 3) : []
            let draughtsEndgames = lower == "draughts100" ? Draughts100Endgames.positions(maxPieces: 2) : []
            return (0 ..< count).map { idx in
                sampleBoardOrCubeTrajectory(
                    env: lower, idx: idx, offset: offset,
                    endgames: endgames, draughtsEndgames: draughtsEndgames, rng: &rng)
            }
        }

        private static func sampleChessFamily(
            env: String, count: Int, puzzlesPath: String, offset: Int, rng: inout EnvRNG
        ) -> [Trajectory] {
            let is960 = env != "chess"
            let loaded = loadChessPuzzleTrajectories(path: puzzlesPath, offset: offset, limit: count / 2, default960: is960)
            let indices = is960 ? DatasetSplit.fischerRandomIndices(for: .train) : []
            return loaded + (0 ..< max(1, count - loaded.count)).map { idx in
                let start: Chess = is960 && !indices.isEmpty
                    ? ((try? Chess(fischerRandomIndex: indices[(idx + offset) % indices.count])) ?? Chess())
                    : Chess()
                return TrajectoryGenerator.play(from: start, maxSteps: 48, tacticalProbability: idx % 2 == 0 ? 0.5 : 0.0, using: &rng)
            }
        }

        private static func sampleBoardOrCubeTrajectory(
            env: String, idx: Int, offset: Int,
            endgames: [Checkers], draughtsEndgames: [Draughts100], rng: inout EnvRNG
        ) -> Trajectory {
            let tacProb: Double = idx % 2 == 0 ? 0.5 : 0.0
            switch env {
            case "rubik":
                return TrajectoryGenerator.cubeSolution(depth: 1 + ((idx + offset) % 12), using: &rng)
            case "checkers":
                if !endgames.isEmpty, idx % 3 == 0 {
                    let pos = endgames[(idx + offset) % endgames.count]
                    return TrajectoryGenerator.play(from: pos, maxSteps: 40, tacticalProbability: 0.5, using: &rng)
                }
                return TrajectoryGenerator.play(from: Checkers(), maxSteps: 64, tacticalProbability: tacProb, using: &rng)
            case "draughts100":
                if !draughtsEndgames.isEmpty, idx % 3 == 0 {
                    let pos = draughtsEndgames[(idx + offset) % draughtsEndgames.count]
                    return TrajectoryGenerator.play(from: pos, maxSteps: 40, tacticalProbability: 0.5, using: &rng)
                }
                return TrajectoryGenerator.play(from: Draughts100(), maxSteps: 64, tacticalProbability: tacProb, using: &rng)
            default:
                return TrajectoryGenerator.play(from: Chess(), maxSteps: 48, tacticalProbability: 0.25, using: &rng)
            }
        }

        private static func loadChessPuzzleTrajectories(
            path: String, offset: Int, limit: Int, default960: Bool = false
        ) -> [Trajectory] {
            guard !path.isEmpty, limit > 0, let raw = try? String(contentsOfFile: path, encoding: .utf8) else { return [] }
            struct Row: Decodable { let fen: String; let solution_uci: [String]; let game: String?; let fischer_random_index: Int? }
            let decoder = JSONDecoder()
            var out: [Trajectory] = []
            for line in raw.split(separator: "\n").dropFirst(offset) {
                guard out.count < limit, let data = line.data(using: .utf8),
                      let row = try? decoder.decode(Row.self, from: data) else { continue }
                let is960 = row.game == "chess960" || row.fischer_random_index != nil || default960
                guard var pos = try? Chess(fen: row.fen, isChess960: is960) else { continue }
                let startPos = pos
                var actions: [Int] = []
                for uci in row.solution_uci {
                    guard let a = try? pos.action(uci: Substring(uci)), (try? pos.step(a)) != nil else { break }
                    actions.append(a)
                }
                if actions.count == row.solution_uci.count, let traj = try? TrajectoryGenerator.replay(from: startPos, actions: actions) {
                    out.append(traj)
                }
            }
            return out
        }
    }
}
