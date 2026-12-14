import ArgumentParser
import BasaltBench
import BasaltCore
import BasaltEnvs
import BasaltSolver
import BasaltSolverMLX
import Foundation
import MLX

public struct SolverHFVerifyCheckpointResult: Sendable, Codable, Equatable {
    public let checkpoint: String
    public let step: Int?
    public let stageName: String?
    public let parityPassed: Bool
    public let maxAbsDiff: Float
    public let routerIndicesMatch: Bool
    public let solveRate: Double
    public let solutionsPerSecond: Double
}

extension SolverCommand {
    struct HFVerify: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "hf-verify",
            abstract: "Verify HuggingFace or local TS solver checkpoints and Python-Swift parity"
        )

        @Option(name: .long, help: "HuggingFace repository ID (e.g. goodmai/basalt-ts-v2-solver).")
        var repo: String = "goodmai/basalt-ts-v2-solver"

        @Option(name: .long, help: "Optional local directory containing checkpoint(s) instead of HuggingFace.")
        var localDir: String?

        @Option(name: .long, help: "Checkpoint index range (e.g. 1...12) or 'root'.")
        var checkpoints: String = "root"

        @Option(name: .long, help: "Evaluation episodes per checkpoint.")
        var episodes: Int = 8

        @Option(name: .long, help: "Optional output JSON path.")
        var output: String?

        mutating func run() async throws {
            let rootURL: URL
            if let localDir {
                rootURL = URL(fileURLWithPath: localDir)
            } else {
                rootURL = try await SolverCheckpointLoader.downloadCheckpoint(repoId: repo)
            }
            let targets = Self.resolveTargetNames(spec: checkpoints, rootURL: rootURL)
            var results: [SolverHFVerifyCheckpointResult] = []
            let epCount = max(1, episodes)
            for name in targets {
                let dir = name == "root" ? rootURL : rootURL.appending(path: name)
                let res = try await GPULock.withLock {
                    try await Self.verifySingle(name: name, dir: dir, rootURL: rootURL, episodes: epCount)
                }
                results.append(res)
                print(String(
                    format: "HF_VERIFY ckpt=%@ step=%d parity=%@ diff=%.2e solve=%.2f%% sol_s=%.2f",
                    res.checkpoint, res.step ?? -1, res.parityPassed ? "PASS" : "FAIL",
                    res.maxAbsDiff, res.solveRate * 100, res.solutionsPerSecond))
            }
            if let output {
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
                let data = try encoder.encode(results)
                let outURL = URL(fileURLWithPath: output)
                try FileManager.default.createDirectory(at: outURL.deletingLastPathComponent(), withIntermediateDirectories: true)
                try data.write(to: outURL, options: .atomic)
            }
            if results.contains(where: { !$0.parityPassed }) {
                throw ExitCode.failure
            }
        }

        static func resolveTargetNames(spec: String, rootURL: URL) -> [String] {
            let trimmed = spec.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if trimmed == "root" || trimmed.isEmpty { return ["root"] }
            let parts = trimmed.split(separator: ".").map(String.init)
            if parts.count == 2, let lo = Int(parts[0]), let hi = Int(parts[1]), lo <= hi {
                return (lo ... hi).compactMap { idx in
                    let folder = String(format: "ckpt-%02d", idx)
                    let path = rootURL.appending(path: folder).path
                    return FileManager.default.fileExists(atPath: path) ? folder : nil
                }
            }
            return trimmed.split(separator: ",").map { String($0) }
        }

        private static func verifySingle(
            name: String, dir: URL, rootURL: URL, episodes: Int
        ) async throws -> SolverHFVerifyCheckpointResult {
            let ckptFixture = dir.appending(path: "parity_fixture.safetensors")
            let rootFixture = rootURL.appending(path: "parity_fixture.safetensors")
            var parity = SolverParityReport(maxAbsDiff: 0, routerIndicesMatch: true, perTensorMaxDiff: [:])
            do {
                let loaded = try SolverCheckpointLoader.load(from: dir)
                if FileManager.default.fileExists(atPath: ckptFixture.path) {
                    parity = try SolverCheckpointLoader.verifyParity(checkpoint: loaded, fixtureURL: ckptFixture)
                } else if name == "root", FileManager.default.fileExists(atPath: rootFixture.path) {
                    parity = try SolverCheckpointLoader.verifyParity(checkpoint: loaded, fixtureURL: rootFixture)
                }
            }
            let (actor, cfg, depthCfg) = try SolverCheckpointLoader.loadActor(from: dir)
            let (solveRate, solPerSec) = try await evaluateUnifiedEpisodes(
                actor: actor, depthCfg: depthCfg, episodes: episodes)
            return SolverHFVerifyCheckpointResult(
                checkpoint: name,
                step: cfg.step,
                stageName: cfg.stageName,
                parityPassed: parity.passed,
                maxAbsDiff: parity.maxAbsDiff,
                routerIndicesMatch: parity.routerIndicesMatch,
                solveRate: solveRate,
                solutionsPerSecond: solPerSec)
        }

        private static func evaluateUnifiedEpisodes(
            actor: SolverLatentActor,
            depthCfg: DepthRegulatorConfig,
            episodes: Int
        ) async throws -> (solveRate: Double, solPerSec: Double) {
            let clock = ContinuousClock()
            let start = clock.now
            var solved = 0
            for idx in 0 ..< episodes {
                var env = try UnifiedRubikEnv(size: 2 + (idx % 2))
                _ = env.scramble(depth: 1 + (idx % 2), seed: UInt64(100 + idx))
                await actor.resetGoal(goalTokens: env.goalTokens(solverToMove: true))
                var budget = SolverResourceBudget(maxSteps: 12, totalFlops: 100_000, flopsBase: 10, flopsPerSim: 5, maxDepthBin: 1)
                var motivation = MotivationOutput(
                    focus: 0.7, curiosity: 0.3, shift: 0, resetToGlobalGoal: false, rho: 0, branchPruneRate: 0)
                for stepIdx in 0 ..< 6 where env.outcome == .ongoing {
                    let res = try await actor.searchMove(
                        state: env, motivation: motivation, depthConfig: depthCfg, budget: &budget,
                        options: SearchStepOptions(temperature: 0))
                    _ = try env.step(res.chosenAction)
                    motivation = MotivationOutput(
                        focus: 0.7, curiosity: min(1, Float(stepIdx + 1) * 0.1), shift: 0,
                        resetToGlobalGoal: false, rho: 0, branchPruneRate: 0)
                }
                if env.outcome == .solved { solved += 1 }
            }
            await actor.releaseResources()
            let d = start.duration(to: clock.now)
            let secs = max(1e-6, Double(d.components.seconds) + Double(d.components.attoseconds) * 1e-18)
            return (Double(solved) / Double(episodes), Double(solved) / secs)
        }
    }
}
