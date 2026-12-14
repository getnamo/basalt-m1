import ArgumentParser
import BasaltEnvs
import BasaltSolver
import BasaltSolverMLX
import Foundation
import MLX
import MLXOptimizers

extension SolverCommand {
    struct Bench: AsyncParsableCommand {
        static let configuration = CommandConfiguration(abstract: "Run TS-02 / TS-03 acceptance benchmarks on an environment")

        @Option(name: .long, help: "Environment: rubik | checkers | chess | chess960.")
        var env: String = "rubik"

        @Option(name: .long, help: "Latent dimension.")
        var dim: Int = 256

        @Option(name: .long, help: "Training steps per regularizer.")
        var steps: Int = 300

        @Option(name: .long, help: "Batch size (defaults to 2 * dim).")
        var batchSize: Int = 512

        @Option(name: .long, help: "Optional Chess Lichess JSONL corpus path.")
        var puzzlesPath: String = FileManager.default.homeDirectoryForCurrentUser
            .appending(path: ".basalt/puzzles/chess/chess_mate2to5_10k.jsonl").path

        @Flag(name: .long, help: "Benchmark single-thread EnvBatch transitions/sec only.")
        var envSpeed: Bool = false

        mutating func run() async throws {
            if envSpeed {
                runEnvSpeedBenchmark()
                return
            }
            let setup = try Train.environmentSetup(env: env)
            var modelCfg = SolverModelConfig(spec: setup.spec)
            modelCfg.latentDimensions = dim
            modelCfg.operatorDimensions = min(64, dim / 2)
            modelCfg.attentionHeads = max(1, min(8, dim / 16))
            try modelCfg.validate()

            var rng = EnvRNG(seed: 42)
            let trainTrajs = Train.sampleTrajectories(env: env, count: 512, puzzlesPath: puzzlesPath, rng: &rng)
            let evalTrajs = Train.sampleTrajectories(env: env, count: 128, puzzlesPath: puzzlesPath, offset: 512, rng: &rng)
            guard let trainPool = TrajectoryPool(trainTrajs), let evalPool = TrajectoryPool(evalTrajs) else {
                throw ValidationError("Insufficient trajectories for \(env)")
            }
            let h = PhaseOneSchedule.batchHorizon(full: modelCfg.rolloutHorizon)
            let valBatches = (0 ..< 4).compactMap { _ in evalPool.sample(batchSize: min(256, batchSize), horizon: h, terminalFraction: 0.25, using: &rng) }

            var lastStepMs = 100.0
            for reg in SolverRegularizerKind.allCases {
                let outcome = runSingle(
                    modelCfg: modelCfg, setup: setup, reg: reg,
                    trainPool: trainPool, valBatches: valBatches, h: h)
                lastStepMs = outcome.msPerStep
                printReport(reg: reg, outcome: outcome)
                if env.lowercased() == "rubik" {
                    let pur = SolverBankBenchmarks.rubikPurity(model: outcome.model, bankO: outcome.bankO)
                    print(String(
                        format: "  PURITY(%@) firstMove=%.3f horizonM=%.3f facePair=%.3f structuredMacro=%.3f",
                        reg.rawValue, pur.firstMovePurity, pur.horizonPurity, pur.facePairPurity, pur.structuredMacroPurity))
                }
            }
            let bankBench = SolverBankBenchmarks.runSuite(dimensions: dim, clusters: 64, steps: 1000)
            let overheadPct = (Double(bankBench.overheadFraction) * 1000.0) / max(0.01, lastStepMs) * 100.0
            print(String(
                format: "BANK coneFPS=%.3f coneRand=%.3f drift=[%.4f->%.4f->%.4f] km=%.4f em=%.4f matchStep=%d/%d speedup=%.2fx updateMs=%.3f overhead=%.2f%%",
                bankBench.coneSurvivalFPS, bankBench.coneSurvivalRandom,
                bankBench.driftErrorPre, bankBench.driftErrorImmediate, bankBench.driftErrorRecovered,
                bankBench.kmeansFinalDistortion, bankBench.emFinalDistortion,
                bankBench.emStepsToMatchKMeans, bankBench.kmeansSteps, bankBench.speedupRatio, bankBench.overheadFraction * 1000.0, overheadPct))
        }

        private func runSingle(
            modelCfg: SolverModelConfig,
            setup: Train.EnvSetup,
            reg: SolverRegularizerKind,
            trainPool: TrajectoryPool,
            valBatches: [PhaseOneBatch],
            h: Int
        ) -> (report: PhaseOneFullReport, msPerStep: Double, model: SolverDualLatentModel, bankO: OnlineSphericalEMeansBank) {
            var trainCfg = PhaseOneTrainConfig()
            trainCfg.totalSteps = max(1, steps)
            trainCfg.lossWeights.regularizer = reg
            let model = SolverDualLatentModel(config: modelCfg)
            let optimizer = AdamW(learningRate: trainCfg.learningRate)
            let bankS = OnlineSphericalEMeansBank(config: SphericalEMeansConfig(clusters: trainCfg.ksClusters, dimensions: dim, totalSteps: Int64(steps)))
            let bankO = OnlineSphericalEMeansBank(config: SphericalEMeansConfig(clusters: trainCfg.koClusters, dimensions: modelCfg.operatorDimensions, totalSteps: Int64(steps)))
            var sampleRNG = EnvRNG(seed: 99)
            let t0 = CFAbsoluteTimeGetCurrent()
            for s in 0 ..< steps {
                guard let batch = trainPool.sample(batchSize: batchSize, horizon: h, terminalFraction: 0.25, using: &sampleRNG) else { continue }
                _ = SolverPhaseOneTrainer.trainStep(
                    model: model, optimizer: optimizer, bankS: bankS, bankO: bankO,
                    input: PhaseOneStepInput(batch: batch, goalTokens: setup.goalTokens, stepIndex: s, config: trainCfg))
            }
            let msPerStep = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0 / Double(max(1, steps))
            let full = SolverPhaseOneDiagnostics.evaluate(model: model, bankS: bankS, bankO: bankO, batches: valBatches, goalTokens: setup.goalTokens)
            return (full, msPerStep, model, bankO)
        }

        private func printReport(reg: SolverRegularizerKind, outcome: (report: PhaseOneFullReport, msPerStep: Double, model: SolverDualLatentModel, bankO: OnlineSphericalEMeansBank)) {
            let r = outcome.report
            let cosStr = r.val.rolloutCosines.map { String(format: "%.3f", $0) }.joined(separator: ",")
            let idStr = r.val.identityCosines.map { String(format: "%.3f", $0) }.joined(separator: ",")
            let shStr = r.val.shiftCosines.map { String(format: "%.3f", $0) }.joined(separator: ",")
            print(String(
                format: "ENV=%@ REG=%@ ms/step=%.2f minStd=%.3f meanRatio=%.4f top1=[%@] uCos=[%@] cross=[%.3f,%.3f,%.3f]",
                env, reg.rawValue, outcome.msPerStep, r.minCoordStd, r.meanNormRatio,
                r.top1ByHorizon.map { String(format: "%.3f", $0) }.joined(separator: ","),
                r.actionCosByHorizon.map { String(format: "%.3f", $0) }.joined(separator: ","),
                r.crossHorizonCos.first ?? 0, r.crossHorizonCos.dropFirst().first ?? 0, r.crossHorizonCos.last ?? 0))
            print(String(format: "  rollout=[%@] id=[%@] shift=[%@]", cosStr, idStr, shStr))
            print(String(
                format: "  macroMSE=%.4f macroId=%.4f macroShuf=%.4f subFollow=%.3f subOld=%.3f sameActCos=%.3f diffActCos=%.3f",
                r.macroMSE, r.macroIdentityMSE, r.macroShuffledMSE, r.stateSubFollowCos, r.stateSubOldTargetCos, r.sameActionCos, r.diffActionCos))
            print(String(
                format: "  defRank=%.1f defPairCos=%.3f turnRec=%.3f turnF1=%.3f winDelta=%.3f lossDelta=%.3f qEnt=%.3f/%.3f utilS=%.3f utilO=%.3f rmsErr=%.1e opErr=%.1e mu_e=%.5f var_e=%.5f",
                r.deficitEffectiveRank, r.deficitMeanPairCos, r.turnMinorityRecall, r.turnMacroF1,
                r.winnerTermDeltaNorm, r.loserTermDeltaNorm, r.qSoftEntropy, r.logKS,
                r.val.bankSUtilization, r.val.bankOUtilization, r.maxLatentRMSDiff, r.maxOpNormDiff, r.val.muError, r.val.sigmaErrorSq))
        }

        private func runEnvSpeedBenchmark() {
            let rubik = EnvBatch.measureTransitionsPerSecond(initial: RubikCube(), batchSize: 1024, rounds: 300)
            let checkers = EnvBatch.measureTransitionsPerSecond(initial: Checkers(), batchSize: 1024, rounds: 300)
            let chess = EnvBatch.measureTransitionsPerSecond(initial: Chess(), batchSize: 1024, rounds: 100)
            let chess960 = EnvBatch.measureTransitionsPerSecond(initial: (try? Chess(fischerRandomIndex: 0)) ?? Chess(), batchSize: 1024, rounds: 100)
            for (name, res) in [("rubik", rubik), ("checkers", checkers), ("chess", chess), ("chess960", chess960)] {
                print(String(
                    format: "ENV_SPEED env=%@ batch=1024 transitions=%d elapsed=%.3fs transitionsPerSec=%.0f",
                    name, res.transitions, res.elapsedSeconds, res.transitionsPerSecond))
            }
        }
    }
}
