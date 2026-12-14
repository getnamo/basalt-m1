import ArgumentParser
import Foundation
import MLX
import MLXLMCommon
import Synchronization
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltEnvs
@testable import BasaltInference

private struct StubSandboxRuntime: ContainerRuntimeDriving {
    let exitCode: Int32
    let record: @Sendable (ContainerLaunchSpec) -> Void

    func probe(requested: ContainerRuntimeKind) async -> [ContainerRuntimeProbeResult] { [] }

    func login(
        registry: String,
        username: String,
        token: String,
        runtime: ContainerRuntimeKind
    ) async throws -> ContainerRuntimeKind { .appleContainer }

    func run(
        spec: ContainerLaunchSpec,
        environment: [String: String],
        runtime: ContainerRuntimeKind
    ) async throws -> ContainerExecutionResult {
        record(spec)
        return ContainerExecutionResult(exitCode: exitCode, stdout: "", stderr: "", runtime: .appleContainer)
    }

    func stop(name: String, runtime: ContainerRuntimeKind) async {}
}

@Suite("RLVR advantage estimators (RLOO, GDPO) and DynamicPromptPool reducer (#1134)")
struct RLVRAdvantageAndPoolTests {
    @Test("RLVRAdvantageMath.rloo matches leave-one-out formula, sums to zero, and zeroes degenerate groups")
    func rlooOracleAndZeroing() {
        #expect(RLVRAdvantageMath.rloo(rewards: []).isEmpty)
        #expect(RLVRAdvantageMath.rloo(rewards: [1.0]) == [0.0])
        #expect(RLVRAdvantageMath.rloo(rewards: [1.0, 1.0, 1.0, 1.0]) == [0.0, 0.0, 0.0, 0.0])
        #expect(RLVRAdvantageMath.rloo(rewards: [1.0, .nan, 0.0]) == [0.0, 0.0, 0.0])

        let rewards: [Float] = [1.0, 0.0, 0.5, 2.0]
        let advantages = RLVRAdvantageMath.rloo(rewards: rewards)
        #expect(Swift.abs(advantages.reduce(Float(0), +)) < 1e-5)
        for idx in rewards.indices {
            let othersMean = (rewards.reduce(Float(0), +) - rewards[idx]) / Float(rewards.count - 1)
            let expected = rewards[idx] - othersMean
            #expect(Swift.abs(advantages[idx] - expected) < 1e-5)
        }
    }

    @Test("RLVRAdvantageMath.gdpo normalizes each channel independently, zeroes constant channels, and decouples length")
    func gdpoMultiChannelOracle() {
        let constantAndActive = RLVRAdvantageMath.gdpo(
            channelMatrix: [[1.0, 1.0, 1.0, 1.0], [1.0, 0.0, 1.0, 0.0]],
            weights: [1.0, 0.5]
        )
        for (actual, expected) in zip(constantAndActive, [Float(1), Float(-1), Float(1), Float(-1)]) {
            #expect(Swift.abs(actual - expected) < 1e-5)
        }

        let weighted = RLVRAdvantageMath.gdpo(
            channelMatrix: [[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 1.0, 0.0]],
            weights: [1.0, 0.5]
        )
        #expect(weighted[2] > weighted[0] && weighted[0] > weighted[1] && weighted[1] > weighted[3])
        #expect(Swift.abs(weighted.reduce(Float(0), +)) < 1e-5)

        let single = RLVRAdvantageMath.gdpo(channelMatrix: [[1.0, 0.0, 0.25, 0.75]], weights: [1.0])
        let grpo = GRPOAdvantage.normalize(rewards: [1.0, 0.0, 0.25, 0.75])
        for (a, b) in zip(single, grpo) {
            #expect(Swift.abs(a - b) < 1e-5)
        }

        let constantCorrectnessScores = (0 ..< 4).map { _ in
            RLVRScore(scalar: 1.0, channels: [RLVRRewardChannel(name: "correctness", value: 1.0, weight: 1.0)], passed: true)
        }
        let gdpoLength = RLVRAdvantageMath.compute(
            estimator: .gdpo,
            scores: constantCorrectnessScores,
            lengths: [10, 12, 28, 32],
            overlongMax: 32,
            overlongCache: 8
        )
        #expect(gdpoLength.advantages[0] > 0 && gdpoLength.advantages[3] < 0)
        #expect(Swift.abs(gdpoLength.advantages[0] - gdpoLength.advantages[1]) < 1e-5)

        #expect(RLVRAdvantageMath.compute(estimator: .grpo, scores: [], lengths: [], overlongMax: 8, overlongCache: 2).advantages.isEmpty)
        let grpoRes = RLVRAdvantageMath.compute(
            estimator: .grpo,
            scores: [RLVRScore(scalar: 1), RLVRScore(scalar: 0), RLVRScore(scalar: 1), RLVRScore(scalar: 0)],
            lengths: [4, 4, 4, 4],
            overlongMax: 8,
            overlongCache: 2
        )
        #expect(Swift.abs(grpoRes.advantages[0] - 1.0) < 1e-5)
        let rlooRes = RLVRAdvantageMath.compute(
            estimator: .rloo,
            scores: [RLVRScore(scalar: 1), RLVRScore(scalar: 0), RLVRScore(scalar: 1), RLVRScore(scalar: 0)],
            lengths: [4, 4, 4, 4],
            overlongMax: 8,
            overlongCache: 2
        )
        #expect(Swift.abs(rlooRes.advantages.reduce(Float(0), +)) < 1e-5)
    }

    @Test("DynamicPromptPool skips zero-variance tasks, draws fresh unseen prompts, and stops at budget cap")
    func dynamicPromptPoolBehavior() {
        var pool = DynamicPromptPool(
            taskCount: 5,
            rounds: 2,
            options: DynamicPromptPool.Options(
                targetActiveGroupsPerRound: 2,
                maxDynamicResampleAttempts: 2,
                samePromptRetries: 1,
                dynamicSampling: true,
                seed: 99
            )
        )
        var draws: [DynamicPromptPool.Draw] = []
        while let draw = pool.nextDraw() {
            draws.append(draw)
            let hadVariance = draws.count % 3 == 0
            pool.recordOutcome(draw: draw, hadVariance: hadVariance)
        }
        #expect(pool.isFinished && pool.uniquePromptsEvaluated >= 2 && pool.dynamicResamples > 0 && pool.skippedGroups > 0)
        #expect(draws.count <= 2 * 2 * (1 + 2))

        var exhausted = DynamicPromptPool(
            taskCount: 3,
            rounds: 1,
            options: DynamicPromptPool.Options(
                targetActiveGroupsPerRound: 2,
                maxDynamicResampleAttempts: 1,
                samePromptRetries: 1,
                dynamicSampling: true,
                seed: 7
            )
        )
        var exhaustedCount = 0
        while let draw = exhausted.nextDraw() {
            exhaustedCount += 1
            exhausted.recordOutcome(draw: draw, hadVariance: false)
        }
        #expect(exhaustedCount == 4 && exhausted.skippedGroups == 2 && exhausted.dynamicResamples == 3 && exhausted.uniquePromptsEvaluated == 2)

        var staticPool = DynamicPromptPool(taskCount: 3, rounds: 2, options: DynamicPromptPool.Options(dynamicSampling: false, seed: 1))
        var visited: [Int] = []
        while let draw = staticPool.nextDraw() {
            visited.append(draw.taskIndex)
            staticPool.recordOutcome(draw: draw, hadVariance: draw.taskIndex == 1)
        }
        #expect(visited == [0, 1, 2, 0, 1, 2] && staticPool.dynamicResamples == 0 && staticPool.skippedGroups == 4)

        var zeroResamplePool = DynamicPromptPool(
            taskCount: 2,
            rounds: 1,
            options: DynamicPromptPool.Options(maxDynamicResampleAttempts: 0, samePromptRetries: 1, dynamicSampling: true, seed: 3)
        )
        var zeroDraws = 0
        while let draw = zeroResamplePool.nextDraw() {
            zeroDraws += 1
            zeroResamplePool.recordOutcome(draw: draw, hadVariance: false)
        }
        #expect(zeroDraws == 2 && zeroResamplePool.dynamicResamples == 0 && zeroResamplePool.skippedGroups == 2)
    }

    @Test("RLVRTask JSONL loader and GRPOConfig/GRPOReport decodeIfPresent remain backwards compatible")
    func jsonlAndBackwardsCompatibleCodable() throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "rlvr-jsonl-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        let file = scratch.appending(component: "tasks.jsonl")
        let content = """
        {"prompt":"2 + 2?","answer":"4"}
        {"prompt":"Mate in 1","answer":"f2f7","metadata":{"fen":"6k1/5ppp/8/8/8/8/5Q2/4R1K1 w - - 0 1","mate_in":1,"is_chess960":false,"ratio":0.5}}
        """
        try Data(content.utf8).write(to: file)
        let loaded = try RLVRTask.load(.file(file.path))
        #expect(loaded.count == 2 && loaded[0].metadata.isEmpty)
        #expect(loaded[1].metadata["mate_in"] == "1" && loaded[1].metadata["is_chess960"] == "false")
        #expect(try RLVRTask.load(.arithmetic(count: 3, seed: 9)).count == 3)
        #expect(throws: BasaltError.self) { _ = try RLVRTask.load(.arithmetic(count: 1, seed: 9)) }
        #expect(throws: BasaltError.self) { _ = try RLVRTask.file("/nonexistent-\(UUID().uuidString).jsonl") }

        let legacyConfigJSON = Data(#"{"groupSize":4,"betaKL":0.0,"clipEpsilon":0.2,"rounds":3,"maxTokens":128,"temperature":0.7,"learningRate":0.0001,"seed":42,"tasks":{"arithmetic":{"count":4,"seed":42}}}"#.utf8)
        let decodedCfg = try JSONDecoder().decode(GRPOConfig.self, from: legacyConfigJSON)
        #expect(decodedCfg.advantageEstimator == .grpo && decodedCfg.verifier == .arithmetic && decodedCfg.samePromptRetries == 1 && !decodedCfg.enableThinking)

        var badSandboxCfg = decodedCfg
        badSandboxCfg.sandboxImage = "python:3.12-slim"
        #expect(throws: BasaltError.self) { try badSandboxCfg.validate(prefix: "grpo") }

        let legacyReportJSON = Data(#"{"losses":[0.5],"updatesApplied":2,"skippedGroups":1,"dynamicResamples":0}"#.utf8)
        let decodedRep = try JSONDecoder().decode(GRPOReport.self, from: legacyReportJSON)
        #expect(decodedRep.uniquePromptsEvaluated == 0 && decodedRep.updatesApplied == 2)
    }
}

@Suite("Deterministic RLVR verifiers: math, format tags, BasaltEnvs puzzles, and pinned code sandbox (#1134)")
struct RLVRVerifierTests {
    @Test("FormatTagVerifier, ArithmeticRLVRVerifier, and MathRLVRVerifier validate Listing B4 tags and LaTeX math equivalence")
    func formatAndMathVerifiers() async {
        #expect(FormatTagVerifier.matches("<think>step 1</think>\n<answer>\\boxed{\\frac{1}{2}}</answer>"))
        #expect(!FormatTagVerifier.matches("<think>step 1</think> extra <answer>0.5</answer>"))
        #expect(!FormatTagVerifier.matches("<think>step 1</think><answer>   </answer>"))
        #expect(!FormatTagVerifier.matches("<think>step 1</think><answer>1</answer>extra</answer>"))

        let arithmetic = ArithmeticRLVRVerifier(formatWeight: 0.5)
        let arithTask = RLVRTask(prompt: "2 + 2?", answer: "4")
        let arithAsync = await arithmetic.score(task: arithTask, response: "<think>add</think><answer>4</answer>")
        #expect(arithAsync.passed && Swift.abs(arithAsync.scalar - 1.5) < 1e-5)

        let math = MathRLVRVerifier(formatWeight: 0.5)
        let task = RLVRTask(prompt: "Compute 1/2.", answer: "0.5")
        let full = math.scoreSync(task: task, response: "<think>1 divided by 2</think><answer>\\boxed{\\frac{1}{2}}</answer>")
        #expect(full.passed && Swift.abs(full.scalar - 1.5) < 1e-5 && full.channels.map(\.name) == ["correctness", "format"])

        let unformatted = math.scoreSync(task: task, response: "#### 0.5")
        #expect(unformatted.passed && Swift.abs(unformatted.scalar - 1.0) < 1e-5)
    }

    @Test("ChessRLVRVerifier, Draughts100RLVRVerifier, and RubikRLVRVerifier score legality and exactness")
    func envVerifiers() throws {
        let chess = ChessRLVRVerifier()
        let mate1 = RLVRTask(
            prompt: "Find mate in 1",
            answer: "f2f7",
            metadata: ["fen": "6k1/5ppp/8/8/8/8/5Q2/4R1K1 w - - 0 1", "mate_in": "1"]
        )
        let chessMate = chess.scoreSync(task: mate1, response: "<answer>e1e8</answer>")
        #expect(chessMate.passed && chessMate.channels[0].value == 1.0 && chessMate.channels[1].value == 1.0)
        let chessLegalOnly = chess.scoreSync(task: mate1, response: "e1e2")
        #expect(!chessLegalOnly.passed && chessLegalOnly.channels[0].value == 1.0 && chessLegalOnly.channels[1].value == 0.0)
        let chessIllegal = chess.scoreSync(task: mate1, response: "e1e9")
        #expect(!chessIllegal.passed && chessIllegal.channels[0].value == 0.0)

        let mate2 = RLVRTask(
            prompt: "Find mate in 2",
            answer: "h3h7",
            metadata: ["fen": "7k/5K2/6Q1/8/8/8/8/8 w - - 0 1", "mate_in": "2"]
        )
        let chessMate2 = chess.scoreSync(task: mate2, response: "<answer>g6h6</answer>")
        #expect(chessMate2.passed)

        let puzzle = try Draughts100(pdn: "W:W32:B18,28")
        let actions = try #require(Draughts100ForcedWinSolver.forcedWinActions(from: puzzle, maxTurns: 5))
        var cursor = puzzle
        var hops: [String] = []
        for action in actions {
            hops.append(try #require(cursor.pdnMove(forAction: action)))
            _ = try cursor.step(action)
        }
        let draughtsTask = RLVRTask(
            prompt: "Win in draughts",
            answer: hops.joined(separator: " "),
            metadata: ["pdn": puzzle.pdn, "solution_pdn": hops.joined(separator: " ")]
        )
        let draughts = Draughts100RLVRVerifier()
        let draughtsPass = draughts.scoreSync(task: draughtsTask, response: "<answer>\(hops.joined(separator: " "))</answer>")
        #expect(draughtsPass.passed && draughtsPass.channels[1].value == 1.0)
        let draughtsFail = draughts.scoreSync(task: draughtsTask, response: "99-98")
        #expect(!draughtsFail.passed && draughtsFail.channels[0].value == 0.0)

        let rubik = RubikRLVRVerifier()
        let rubikTask = RLVRTask(prompt: "Solve cube", answer: "B D' L2 F U' R'", metadata: ["scramble": "R U F' L2 D B'"])
        let rubikExact = rubik.scoreSync(task: rubikTask, response: "<answer>B D' L2 F U' R'</answer>")
        #expect(rubikExact.passed && Swift.abs(rubikExact.channels[2].value - 1.0) < 1e-5)
        let rubikLonger = rubik.scoreSync(task: rubikTask, response: "<answer>B D' L2 F U' R' U U'</answer>")
        #expect(rubikLonger.passed && rubikLonger.channels[2].value < 1.0 && rubikLonger.channels[2].value > 0)
        let rubikWide = rubik.scoreSync(task: rubikTask, response: "<answer>Rw U</answer>")
        #expect(!rubikWide.passed && rubikWide.channels[0].value == 0.0)
    }

    @Test("CodeSandboxRLVRVerifier refuses unpinned images and runs pinned images with ContainerNetworkPolicy.none")
    func codeSandboxSecurityAndExecution() async throws {
        let digest = String(repeating: "a", count: 64)
        let pinned = "python:3.12-slim@sha256:\(digest)"
        _ = try CodeSandboxRLVRVerifier.validateImage(pinned)

        for bad in ["", "python:3.12-slim", "python:3.12-slim@sha512:\(String(repeating: "b", count: 128))", "python:3.12-slim@sha256:short"] {
            #expect(throws: BasaltError.self) { _ = try CodeSandboxRLVRVerifier.validateImage(bad) }
        }
        #expect(throws: BasaltError.self) {
            try CodeSandboxRLVRVerifier.validateTasks([RLVRTask(prompt: "p", answer: "a")], defaultImage: nil)
        }

        let captured = Mutex<[ContainerLaunchSpec]>([])
        let driver = StubSandboxRuntime(exitCode: 0) { spec in captured.withLock { $0.append(spec) } }
        let verifier = CodeSandboxRLVRVerifier(driver: driver, defaultImage: pinned)
        let task = RLVRTask(prompt: "Write add(a, b)", answer: "from solution import add\nassert add(1, 2) == 3")
        let passScore = await verifier.score(task: task, response: "```python\ndef add(a, b): return a + b\n```")
        #expect(passScore.passed && passScore.scalar == 1.0)
        let spec = try #require(captured.withLock { $0.first })
        #expect(spec.network == .none && spec.image.isPinnedDigest)
        let allReadOnly = !spec.readOnlyMounts.isEmpty && spec.readOnlyMounts.allSatisfy(\.readOnly)
        #expect(allReadOnly)

        let failVerifier = CodeSandboxRLVRVerifier(driver: StubSandboxRuntime(exitCode: 1) { _ in }, defaultImage: pinned)
        let failScore = await failVerifier.score(task: task, response: "def add(a, b): return 0")
        #expect(!failScore.passed && failScore.scalar == 0.0)
    }

    @Test("TrainSubcommand parses RLVR flags, wires verifier scorers, and refuses unpinned code sandbox")
    func cliRLVROptionsAndValidation() throws {
        let sha = String(repeating: "d", count: 64)
        let cmd = try TrainSubcommand.parse([
            "org/model", "--dapo", "--grpo-tasks-file", "math.jsonl",
            "--grpo-verifier", "math", "--grpo-advantage", "gdpo",
            "--grpo-max-tokens", "256", "--grpo-temperature", "0.9",
            "--grpo-ppo-epochs", "3", "--grpo-max-resamples", "5",
            "--grpo-format-weight", "0.5", "--grpo-enable-thinking", "--grpo-overlong-cache", "128",
        ])
        let cfg = cmd.buildGRPOConfig(method: nil, effectiveLR: 1e-4)
        #expect(cfg.advantageEstimator == .gdpo && cfg.verifier == .math && cfg.maxTokens == 256 && cfg.overlongCacheLength == 128)
        #expect(cfg.ppoEpochs == 3 && cfg.maxDynamicResampleAttempts == 5 && cfg.enableThinking && cfg.tasks == .file("math.jsonl"))

        let dapoDefault256 = try TrainSubcommand.parse(["org/model", "--dapo", "--grpo-max-tokens", "256"])
        #expect(dapoDefault256.buildGRPOConfig(method: nil, effectiveLR: 1e-4).overlongCacheLength == 64)

        for kind in ["arithmetic", "math", "chess", "draughts100", "rubik"] {
            let parsed = try TrainSubcommand.parse(["org/model", "--dapo", "--grpo-verifier", kind])
            let scorers = try parsed.grpoOptions.makeScorers(tasks: [RLVRTask(prompt: "p", answer: "a")])
            #expect(scorers.async == nil)
        }
        let codeCmd = try TrainSubcommand.parse([
            "org/model", "--dapo", "--grpo-verifier", "code", "--grpo-sandbox-image", "python:3.12-slim@sha256:\(sha)",
        ])
        let codeScorers = try codeCmd.grpoOptions.makeScorers(tasks: [RLVRTask(prompt: "p", answer: "a")])
        #expect(codeScorers.async != nil && codeScorers.sync == nil)

        for badArgs in [
            ["org/model", "--dapo", "--grpo-verifier", "code", "--grpo-sandbox-image", "python:3.12-slim"],
            ["org/model", "--dapo", "--grpo-verifier", "code"],
            ["org/model", "--dapo", "--grpo-max-tokens", "256", "--grpo-overlong-cache", "300"],
            ["org/model", "--dapo", "--grpo-temperature", "0"],
            ["org/model", "--dapo", "--grpo-ppo-epochs", "0"],
        ] {
            #expect(throws: (any Error).self, "\(badArgs)") { _ = try TrainSubcommand.parse(badArgs) }
        }
    }
}

@Suite("RLVR RLOO and GDPO on TinyModel Qwen3 and Gemma4 (#1134, #228)", .serialized)
struct RLVRModalityEngineTests {
    private static func parameterBits(_ container: ModelContainer) async -> [String: [UInt32]] {
        await container.perform { context in
            let flat = context.model.parameters().flattened()
            eval(flat.map(\.1))
            var out: [String: [UInt32]] = [:]
            for (key, array) in flat {
                out[key] = array.dtype == .uint32
                    ? array.asArray(UInt32.self)
                    : array.asType(.float32).asArray(Float.self).map(\.bitPattern)
            }
            return out
        }
    }

    @Test("DAPO + RLOO on TinyModel Qwen3 applies updates, restores base weights, and reloads LoRA")
    func tinyModelQwen3RLOORLVR() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "rlvr-qwen3-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }

        let qwenOut = scratch.appending(component: "qwen3-rloo")
        let qwenContainer = try TinyModel.container(.qwen3)
        let qwenBefore = await Self.parameterBits(qwenContainer)
        var qwenCfg = GRPOConfig.dapo(groupSize: 4, rounds: 2, maxTokens: 6, learningRate: 1e-3, overlongCacheLength: 2, seed: 1134)
        qwenCfg.advantageEstimator = .rloo
        qwenCfg.verifier = .math
        qwenCfg.rank = 4
        qwenCfg.layers = [2, 3]
        qwenCfg.gate = GateRequest(heldOut: ["Hello."], maxKL: 50.0, maxPerplexityRise: 50.0)
        let tasks = (0 ..< 4).map { idx in RLVRTask(prompt: "Solve x + 0 = \(idx + 1)", answer: "\(idx + 1)") }

        let qwenReport = try await qwenContainer.performEvaluating(nonSendable: ()) { [qwenCfg] context, _ in
            var counter = 0
            return try GRPOTrainer.trainRLVR(tasks: tasks, config: qwenCfg, directory: qwenOut, family: nil, context: context) { _, output in
                counter += 1
                let val: Float = ((output.unicodeScalars.count + counter) & 1) == 0 ? 1.0 : 0.0
                return RLVRScore(scalar: val, channels: [RLVRRewardChannel(name: "correctness", value: val, weight: 1.0)], passed: val > 0)
            }
        }
        #expect(qwenReport.updatesApplied >= 2 && qwenReport.uniquePromptsEvaluated >= 2)
        let qwenFinite = qwenReport.losses.allSatisfy { $0.isFinite }
        #expect(qwenFinite)
        #expect(await Self.parameterBits(qwenContainer) == qwenBefore)
        try LoRAContainer.from(directory: qwenOut).load(into: try TinyModel.make(.qwen3))
    }

    @Test("DAPO + GDPO on TinyModel Gemma4 applies updates, restores base weights, and reloads LoRA")
    func tinyModelGemma4GDPORLVR() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "rlvr-gemma4-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }

        let gemmaOut = scratch.appending(component: "gemma4-gdpo")
        let gemmaContainer = try TinyModel.container(.gemma4)
        let gemmaBefore = await Self.parameterBits(gemmaContainer)
        var gemmaCfg = GRPOConfig.dapo(groupSize: 4, rounds: 2, maxTokens: 6, learningRate: 1e-3, overlongCacheLength: 2, seed: 1135)
        gemmaCfg.advantageEstimator = .gdpo
        gemmaCfg.verifier = .chess
        gemmaCfg.formatRewardWeight = 0.5
        gemmaCfg.rank = 4
        gemmaCfg.layers = [0, 1]
        gemmaCfg.gate = GateRequest(heldOut: ["Hello."], maxKL: 50.0, maxPerplexityRise: 50.0)
        let tasks = (0 ..< 4).map { idx in RLVRTask(prompt: "Solve x + 0 = \(idx + 1)", answer: "\(idx + 1)") }

        let gemmaReport = try await gemmaContainer.performEvaluating(nonSendable: ()) { [gemmaCfg] context, _ in
            var counter = 0
            return try GRPOTrainer.trainRLVR(tasks: tasks, config: gemmaCfg, directory: gemmaOut, family: nil, context: context) { _, output in
                counter += 1
                let legal: Float = (counter % 2 == 0) ? 1.0 : 0.0
                let solved: Float = (output.count % 2 == 0) ? 1.0 : 0.0
                return RLVRScore(
                    scalar: 0.3 * legal + solved,
                    channels: [
                        RLVRRewardChannel(name: "legal", value: legal, weight: 0.3),
                        RLVRRewardChannel(name: "solved", value: solved, weight: 1.0),
                    ],
                    passed: solved > 0
                )
            }
        }
        #expect(gemmaReport.updatesApplied >= 2)
        let gemmaFinite = gemmaReport.losses.allSatisfy { $0.isFinite }
        #expect(gemmaFinite)
        #expect(await Self.parameterBits(gemmaContainer) == gemmaBefore)
        let loadedGemma = try LoRAContainer.from(directory: gemmaOut)
        let gemmaLoraBMax = loadedGemma.parameters.flattened()
            .filter { $0.0.hasSuffix(".lora_b") }
            .map { MLX.abs($0.1).max().item(Float.self) }
            .max() ?? 0
        #expect(gemmaLoraBMax > 0)
        try loadedGemma.load(into: try TinyModel.make(.gemma4))
    }

    @Test("MLXInferenceEngine.trainGRPO async scorer path restores base weights bit-identically and saves valid LoRA")
    func asyncGRPOEnginePath() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "rlvr-async-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let outDir = scratch.appending(component: "async-adapter")

        let engine = try await TinyModel.engine(.qwen3)
        let container = try #require(await engine.container)
        let beforeBits = await Self.parameterBits(container)

        var config = GRPOConfig.dapo(groupSize: 4, rounds: 1, maxTokens: 6, learningRate: 1e-3, overlongCacheLength: 2, seed: 4242)
        config.advantageEstimator = .gdpo
        config.verifier = .code
        config.rank = 4
        config.layers = [2, 3]
        config.output = outDir.path
        config.gate = GateRequest(heldOut: ["Hello."], maxKL: 50.0, maxPerplexityRise: 50.0)
        let tasks = (0 ..< 3).map { idx in RLVRTask(prompt: "Write f(\(idx))", answer: "assert True") }

        let calls = Mutex<Int>(0)
        let report = try await engine.trainGRPO(config, tasks: tasks, asyncScorer: { _, output in
            let idx = calls.withLock { c in c += 1; return c }
            let hash = output.unicodeScalars.reduce(idx) { ($0 &* 31) &+ Int($1.value) }
            let passed = (hash & 1) == 0
            let val: Float = passed ? 1.0 : 0.0
            return RLVRScore(scalar: val, channels: [RLVRRewardChannel(name: "tests_passed", value: val, weight: 1.0)], passed: passed)
        })
        #expect(report.updatesApplied >= 1)
        let asyncFinite = report.losses.allSatisfy { $0.isFinite }
        #expect(asyncFinite)
        #expect(await Self.parameterBits(container) == beforeBits)
        try LoRAContainer.from(directory: outDir).load(into: try TinyModel.make(.qwen3))
    }

    @Test("ADPOTrainer.tokenLogProbs matches explicit logSoftmax oracle without full-prompt fp32 cast")
    func tokenLogProbsSliceOracle() async throws {
        let container = try TinyModel.container(.qwen3)
        let (sliced, explicit) = await container.perform { context in
            let promptIds = [1, 2, 3, 4]
            let responseIds = [5, 6, 7]
            let fast = ADPOTrainer.tokenLogProbs(model: context.model, promptIds: promptIds, responseIds: responseIds)
            let full = promptIds + responseIds
            let inputs = MLXArray(full.dropLast().map(Int32.init)).reshaped([1, full.count - 1])
            let logits = context.model(inputs, cache: nil).asType(.float32)
            let slice = logits[0..., (promptIds.count - 1) ..< (promptIds.count - 1 + responseIds.count), 0...].reshaped([responseIds.count, logits.dim(-1)])
            let ref = takeAlong(slice - logSumExp(slice, axis: -1, keepDims: true), MLXArray(responseIds.map(Int32.init)).reshaped([responseIds.count, 1]), axis: -1).reshaped([responseIds.count])
            eval(fast, ref)
            return (fast.asArray(Float.self), ref.asArray(Float.self))
        }
        for (a, b) in zip(sliced, explicit) {
            #expect(Swift.abs(a - b) < 1e-5)
        }
    }
}

@Suite("RLVR advantage normalization scale and DynamicPromptPool round boundary regressions")
struct RLVRPrecisionAndPoolRegressionTests {
    @Test("GRPOAdvantage.normalize preserves small-scale reward variance above eps and RLOO avoids high-offset cancellation")
    func smallScaleNormalizationAndRLOOPrecision() {
        let smallRewards: [Float] = [0.001, 0.0, 0.0, 0.0]
        #expect(GRPOAdvantage.hasNonZeroVariance(rewards: smallRewards))
        let norm = GRPOAdvantage.normalize(rewards: smallRewards)
        #expect(norm[0] > 1.7 && norm[1] < -0.5)
        #expect(Swift.abs(norm.reduce(0, +)) < 1e-4)

        let gdpo = RLVRAdvantageMath.gdpo(channelMatrix: [[0.001, 0.0, 0.0, 0.0]], weights: [1.0])
        #expect(gdpo[0] > 1.7 && gdpo[1] < -0.5)

        let offsetRewards: [Float] = [10_000.0 + 0.01, 10_000.0, 10_000.0, 10_000.0]
        let rloo = RLVRAdvantageMath.rloo(rewards: offsetRewards)
        #expect(Swift.abs(rloo[0] - 0.01) < 1e-3)
        #expect(Swift.abs(rloo[1] + (0.01 / 3.0)) < 1e-3)
    }

    @Test("DynamicPromptPool advances cursor past failed final draw across round boundaries without overflow")
    func dynamicPromptPoolAdvancesAcrossRounds() {
        var pool = DynamicPromptPool(
            taskCount: 3,
            rounds: 3,
            options: DynamicPromptPool.Options(
                targetActiveGroupsPerRound: 1,
                maxDynamicResampleAttempts: 0,
                samePromptRetries: 0,
                dynamicSampling: true,
                seed: 5
            )
        )
        var seen: [Int] = []
        while let draw = pool.nextDraw() {
            seen.append(draw.taskIndex)
            pool.recordOutcome(draw: draw, hadVariance: false)
        }
        #expect(seen.count == 3 && Set(seen).count == 3)

        var maxAttemptsPool = DynamicPromptPool(
            taskCount: 2,
            rounds: 1,
            options: DynamicPromptPool.Options(
                targetActiveGroupsPerRound: 1,
                maxDynamicResampleAttempts: Int.max,
                samePromptRetries: 0,
                dynamicSampling: true,
                seed: 7
            )
        )
        let first = maxAttemptsPool.nextDraw()
        #expect(first != nil)
    }
}
