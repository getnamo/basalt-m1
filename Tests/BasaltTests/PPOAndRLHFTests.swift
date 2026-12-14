import ArgumentParser
import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference

@Suite("RLHF PPO-ptx value core: PPOMath CPU oracles, RewardHeadConfig/PPOConfig validation, and CLI parsing (#1135)")
struct PPOValueCoreAndMathTests {
    @Test("PPOMath computes Bradley-Terry loss, clamped Schulman KL, shaped rewards, GAE, whitening, and value loss")
    func ppoMathOracles() {
        let btGood = PPOMath.bradleyTerryLoss(chosenScore: 2.0, rejectedScore: 0.0)
        let btBad = PPOMath.bradleyTerryLoss(chosenScore: 0.0, rejectedScore: 2.0)
        #expect(btGood < btBad)
        #expect(Swift.abs(btGood - Float(Foundation.log(1.0 + Foundation.exp(-2.0)))) < 1e-6)

        #expect(Swift.abs(PPOMath.clampedSchulmanKL(logPolicy: -1.0, logReference: -1.0)) < 1e-7)
        let smallKL = PPOMath.clampedSchulmanKL(logPolicy: -1.0, logReference: -1.0 + 1e-6)
        #expect(smallKL >= 0 && smallKL.isFinite)
        let hugeKL = PPOMath.clampedSchulmanKL(logPolicy: -200.0, logReference: 0.0)
        let expectedMaxKL = Float(Foundation.exp(20.0) - 20.0 - 1.0)
        #expect(Swift.abs(hugeKL - expectedMaxKL) < 1.0)
        let negKL = PPOMath.clampedSchulmanKL(logPolicy: 0.0, logReference: -200.0)
        let expectedMinKL = Float(max(0.0, Foundation.exp(-20.0) - (-20.0) - 1.0))
        #expect(Swift.abs(negKL - expectedMinKL) < 1e-5)

        let shaped = PPOMath.shapedTokenRewards(
            reward: 1.5,
            logPolicies: [-1.0, -2.0, -1.5],
            logReferences: [-1.0, -1.0, -1.5],
            betaKL: 0.1
        )
        #expect(shaped.rewards.count == 3 && shaped.kls.count == 3)
        #expect(Swift.abs(shaped.rewards[0]) < 1e-6)
        #expect(shaped.rewards[1] < 0)
        #expect(Swift.abs(shaped.rewards[2] - 1.5) < 1e-6)

        let gae = PPOMath.computeGAE(rewards: [0.0, 0.0, 1.0], values: [0.2, 0.4, 0.5], gamma: 1.0, lambda: 0.95)
        let d2: Float = 1.0 + 0.0 - 0.5
        let a2 = d2
        let d1: Float = 0.0 + 0.5 - 0.4
        let a1 = d1 + 0.95 * a2
        let d0: Float = 0.0 + 0.4 - 0.2
        let a0 = d0 + 0.95 * a1
        #expect(Swift.abs(gae.advantages[2] - a2) < 1e-5)
        #expect(Swift.abs(gae.advantages[1] - a1) < 1e-5)
        #expect(Swift.abs(gae.advantages[0] - a0) < 1e-5)
        #expect(Swift.abs(gae.returns[0] - (a0 + 0.2)) < 1e-5)

        let whitened = PPOMath.whiten([1.0, 2.0, 3.0, 4.0])
        let meanW = whitened.reduce(Float(0), +) / 4.0
        #expect(Swift.abs(meanW) < 1e-5)
        #expect(PPOMath.whiten([5.0]) == [0.0])
        #expect(PPOMath.whiten([2.0, 2.0]) == [0.0, 0.0])

        let vUnclipped = PPOMath.valueLoss(predicted: [1.0, 2.0], returns: [2.0, 2.0])
        #expect(Swift.abs(vUnclipped - 0.25) < 1e-6)
        let vClipped = PPOMath.valueLoss(predicted: [2.5], returns: [2.0], oldValues: [1.0], clipRange: 0.2)
        #expect(Swift.abs(vClipped - 0.32) < 1e-5)
    }

    @Test("RewardHeadConfig and PPOConfig validate bounds and round-trip Codable")
    func configsValidateAndRoundTrip() throws {
        let rm = RewardHeadConfig(pairsPath: "pairs.jsonl", hiddenDim: 64, iterations: 10, learningRate: 1e-3, batchSize: 2, maxSeqLen: 256)
        try rm.validate(prefix: "rm")
        #expect(try JSONDecoder().decode(RewardHeadConfig.self, from: JSONEncoder().encode(rm)) == rm)

        var badRM = rm
        badRM.pairsPath = "  "
        #expect(throws: BasaltError.self) { try badRM.validate(prefix: "rm") }

        var ppo = PPOConfig(rewardPairsPath: "pairs.jsonl", betaKL: 0.04, rounds: 4, learningRate: 5e-5, seed: 7)
        ppo.ptxDatasetPath = "ptx.jsonl"
        ppo.ptxWeight = 0.1
        try ppo.validate(prefix: "ppo")
        #expect(try JSONDecoder().decode(PPOConfig.self, from: JSONEncoder().encode(ppo)) == ppo)

        var missingReward = PPOConfig()
        #expect(throws: BasaltError.self) { try missingReward.validate(prefix: "ppo") }
        missingReward.rewardPairsPath = "p.jsonl"
        missingReward.rewardHeadPath = "h"
        #expect(throws: BasaltError.self) { try missingReward.validate(prefix: "ppo") }

        var missingPTX = ppo
        missingPTX.ptxDatasetPath = nil
        #expect(throws: BasaltError.self) { try missingPTX.validate(prefix: "ppo") }
    }

    @Test("TrainSubcommand parses --ppo options and rejects conflicting or malformed invocations")
    func ppoCLIParsing() throws {
        let cmd = try TrainSubcommand.parse([
            "org/model", "--ppo", "--ppo-reward-pairs", "pairs.jsonl",
            "--ppo-prompts", "prompts.jsonl", "--ppo-ptx-dataset", "ptx.jsonl",
            "--ppo-ptx-weight", "0.15", "--ppo-beta-kl", "0.05", "--ppo-gae-lambda", "0.9",
            "--ppo-value-coeff", "0.25", "--ppo-rounds", "3", "--ppo-rollouts", "2",
            "--ppo-max-tokens", "16", "--ppo-epochs", "2", "--ppo-value-lr", "5e-4",
        ])
        let cfg = cmd.buildPPOConfig(method: nil, effectiveLR: 5e-5)
        #expect(cfg.rewardPairsPath == "pairs.jsonl" && cfg.promptsPath == "prompts.jsonl")
        #expect(cfg.ptxDatasetPath == "ptx.jsonl" && Swift.abs(cfg.ptxWeight - 0.15) < 1e-6)
        #expect(Swift.abs(cfg.betaKL - 0.05) < 1e-6 && Swift.abs(cfg.gaeLambda - 0.9) < 1e-6)
        #expect(Swift.abs(cfg.valueLossCoeff - 0.25) < 1e-6 && cfg.rounds == 3 && cfg.rolloutsPerRound == 2)
        #expect(cfg.maxTokens == 16 && cfg.ppoEpochs == 2 && Swift.abs(cfg.valueLearningRate - 5e-4) < 1e-6)

        let badInvocations: [[String]] = [
            ["org/model", "--ppo"],
            ["org/model", "--ppo", "--ppo-reward-pairs", "p.jsonl", "--ppo-reward-head", "h"],
            ["org/model", "--ppo", "--ppo-reward-pairs", "p.jsonl", "--ppo-ptx-weight", "0.1"],
            ["org/model", "--ppo", "--ppo-reward-pairs", "p.jsonl", "--dataset", "d.jsonl"],
            ["org/model", "--ppo", "--ppo-reward-pairs", "p.jsonl", "--grpo"],
            ["org/model", "--ppo", "--ppo-reward-pairs", "p.jsonl", "--ppo-gae-lambda", "1.5"],
        ]
        for args in badInvocations {
            #expect(throws: (any Error).self, "\(args)") {
                _ = try TrainSubcommand.parse(args)
            }
        }
    }
}

@Suite("RLHF PPO-ptx MLX parity, TinyModel convergence, base-weight restore, and ForwardProbe refusal (#1135, #228)", .serialized)
struct PPOAndRLHFEngineTests {
    @Test("MLX Bradley-Terry, clipped surrogate, and value critic losses match PPOMath CPU oracles to < 1e-5")
    func mlxParityWithCPUMath() {
        let btMLX = RewardHeadTrainer.bradleyTerryLoss(
            chosenScores: MLXArray([Float(1.5), 0.5]),
            rejectedScores: MLXArray([Float(-0.5), 0.25])
        )
        eval(btMLX)
        let btCPU = 0.5 * (
            PPOMath.bradleyTerryLoss(chosenScore: 1.5, rejectedScore: -0.5)
                + PPOMath.bradleyTerryLoss(chosenScore: 0.5, rejectedScore: 0.25)
        )
        #expect(Swift.abs(btMLX.item(Float.self) - btCPU) < 1e-5)

        let logPi = MLXArray([Float(-1.0), -2.0, -0.5])
        let logOld = MLXArray([Float(-1.2), -1.8, -0.5])
        let adv: [Float] = [1.0, -0.5, 0.2]
        let surrMLX = PPOTrainer.clippedSurrogateLoss(logPolicy: logPi, logOld: logOld, advantages: MLXArray(adv), clipEpsilon: 0.2)
        eval(surrMLX)
        let piArr: [Float] = [-1.0, -2.0, -0.5]
        let oldArr: [Float] = [-1.2, -1.8, -0.5]
        var surrCPU: Float = 0
        for i in 0 ..< 3 {
            let ratio = Foundation.exp(piArr[i] - oldArr[i])
            let clipped = min(1.2, max(0.8, ratio))
            surrCPU += -min(ratio * adv[i], clipped * adv[i]) / 3.0
        }
        #expect(Swift.abs(surrMLX.item(Float.self) - surrCPU) < 1e-5)

        let pred: [Float] = [1.0, 2.5, 0.3]
        let ret: [Float] = [1.5, 2.0, 0.1]
        let oldV: [Float] = [0.8, 1.0, 0.4]
        let valUnclippedMLX = PPOTrainer.valueCriticLoss(predicted: MLXArray(pred), returns: MLXArray(ret))
        let valClippedMLX = PPOTrainer.valueCriticLoss(
            predicted: MLXArray(pred), returns: MLXArray(ret), oldValues: MLXArray(oldV), clipEpsilon: 0.2
        )
        eval(valUnclippedMLX, valClippedMLX)
        #expect(Swift.abs(valUnclippedMLX.item(Float.self) - PPOMath.valueLoss(predicted: pred, returns: ret)) < 1e-5)
        #expect(Swift.abs(valClippedMLX.item(Float.self) - PPOMath.valueLoss(predicted: pred, returns: ret, oldValues: oldV, clipRange: 0.2)) < 1e-5)
    }

    @Test("RewardHeadTrainer trains linear and MLP heads on TinyModel Qwen3 and Gemma4, reloads identically, and preserves base weights")
    func rewardHeadOnQwen3AndGemma4() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "rm-e2e-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let fixtures = try Self.writeFixtures(in: scratch)

        for (family, hiddenDim) in [(TinyModel.Family.qwen3, Int?.none), (.gemma4, Optional(32))] {
            let outDir = scratch.appending(component: "rm-\(family.rawValue)")
            let engine = try await TinyModel.engine(family)
            let container = try #require(await engine.container)
            let beforeBits = await Self.parameterBits(container)

            var config = RewardHeadConfig(
                pairsPath: fixtures.pairs.path,
                hiddenDim: hiddenDim,
                iterations: 20,
                learningRate: 2e-2,
                batchSize: 4,
                maxSeqLen: 128
            )
            config.output = outDir.path
            let report = try await engine.trainRewardHead(config)
            #expect(report.losses.count == 20 && report.losses.allSatisfy(\.isFinite))
            #expect(try #require(report.losses.last) < (try #require(report.losses.first)))
            #expect(report.meanMarginAfter > report.meanMarginBefore)
            #expect(report.accuracyAfter >= report.accuracyBefore)
            #expect(await Self.parameterBits(container) == beforeBits)

            let reloaded = try ScalarProjectionHead.load(from: outDir.path, prefix: "reward_head")
            let sampleInput = MLXArray(Array(repeating: Float(0.25), count: reloaded.inputDim)).reshaped([1, reloaded.inputDim])
            let score = reloaded(sampleInput)
            eval(score)
            #expect(score.item(Float.self).isFinite)
        }
    }

    @Test("PPO-ptx on TinyModel Qwen3 trains policy LoRA and value head, saves artifacts, reloads reward head, and restores base weights")
    func ppoPtxEndToEndOnQwen3() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "ppo-e2e-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let fixtures = try Self.writeFixtures(in: scratch)

        let qwenOut = scratch.appending(component: "ppo-qwen3")
        let engine = try await TinyModel.engine(.qwen3)
        let container = try #require(await engine.container)
        let beforeBits = await Self.parameterBits(container)

        var config = PPOConfig(rewardPairsPath: fixtures.pairs.path, betaKL: 0.04, rounds: 2, learningRate: 5e-4, seed: 1135)
        config.promptsPath = fixtures.prompts.path
        config.ptxDatasetPath = fixtures.ptx.path
        config.ptxWeight = 0.1
        config.rolloutsPerRound = 2
        config.ppoEpochs = 2
        config.maxTokens = 8
        config.maxSeqLen = 128
        config.rank = 4
        config.layers = [2, 3]
        config.rewardIterations = 12
        config.rewardLearningRate = 2e-2
        config.output = qwenOut.path

        let report = try await engine.trainPPO(config)
        #expect(report.losses.count == 4 && report.losses.allSatisfy(\.isFinite))
        #expect(report.policyLosses.count == 4 && report.policyLosses.allSatisfy(\.isFinite))
        #expect(report.valueLosses.count == 4 && report.valueLosses.allSatisfy(\.isFinite))
        #expect(report.ptxLosses.count == 4 && report.ptxLosses.allSatisfy(\.isFinite))
        #expect(report.meanRewards.count == 2 && report.meanRewards.allSatisfy(\.isFinite))
        #expect(report.meanKL >= 0 && report.meanKL.isFinite)
        #expect(report.rewardAccuracyAfter != nil)
        #expect(await Self.parameterBits(container) == beforeBits)

        let lora = try LoRAContainer.from(directory: qwenOut)
        try lora.load(into: try TinyModel.make(.qwen3))
        _ = try ScalarProjectionHead.load(from: qwenOut.path, prefix: "value_head")
        _ = try ScalarProjectionHead.load(from: qwenOut.path, prefix: "reward_head")

        let reuseOut = scratch.appending(component: "ppo-qwen3-reuse")
        var reuseCfg = PPOConfig(rewardHeadPath: qwenOut.path, betaKL: 0.04, rounds: 1, learningRate: 5e-4, seed: 1136)
        reuseCfg.promptsPath = fixtures.prompts.path
        reuseCfg.rolloutsPerRound = 2
        reuseCfg.ppoEpochs = 1
        reuseCfg.maxTokens = 6
        reuseCfg.maxSeqLen = 128
        reuseCfg.rank = 4
        reuseCfg.layers = [2, 3]
        reuseCfg.output = reuseOut.path
        let reuseReport = try await engine.trainPPO(reuseCfg)
        #expect(reuseReport.losses.count == 1 && reuseReport.rewardAccuracyBefore == nil)
        #expect(await Self.parameterBits(container) == beforeBits)
    }

    @Test("PPO on TinyModel Gemma4, Gemma4Unified, and NemotronH trains policy LoRA and value head and restores base weights")
    func ppoEndToEndOnGemma4AndNemotronH() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "ppo-families-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let fixtures = try Self.writeFixtures(in: scratch)

        for family in [TinyModel.Family.gemma4, .gemma4Unified, .nemotronH] {
            let outDir = scratch.appending(component: "ppo-\(family.rawValue)")
            let engine = try await TinyModel.engine(family)
            let container = try #require(await engine.container)
            let beforeBits = await Self.parameterBits(container)
            var cfg = PPOConfig(rewardPairsPath: fixtures.pairs.path, betaKL: 0.04, rounds: 1, learningRate: 5e-4, seed: 1135)
            cfg.promptsPath = fixtures.prompts.path
            cfg.rolloutsPerRound = 2
            cfg.ppoEpochs = 1
            cfg.maxTokens = 6
            cfg.maxSeqLen = 128
            cfg.rank = 4
            cfg.layers = [1, 2]
            cfg.valueClipEpsilon = 0.2
            cfg.rewardIterations = 6
            cfg.output = outDir.path
            let report = try await engine.trainPPO(cfg)
            #expect(report.losses.count == 1 && report.losses.allSatisfy(\.isFinite))
            #expect(await Self.parameterBits(container) == beforeBits)
        }
    }

    @Test("Architectures without ForwardProbe residuals fail fast with BasaltError.invalidRequestStructure before attaching adapters")
    func nonForwardProbeRefusal() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "ppo-refuse-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let fixtures = try Self.writeFixtures(in: scratch)

        let engine = try await TinyModel.engine(.retnet)
        let container = try #require(await engine.container)
        let beforeBits = await Self.parameterBits(container)

        var rmCfg = RewardHeadConfig(pairsPath: fixtures.pairs.path, iterations: 4, maxSeqLen: 64)
        rmCfg.output = scratch.appending(component: "rm-refused").path
        await #expect(throws: BasaltError.self) {
            _ = try await engine.trainRewardHead(rmCfg)
        }

        var ppoCfg = PPOConfig(rewardPairsPath: fixtures.pairs.path, rounds: 1, seed: 42)
        ppoCfg.maxSeqLen = 64
        ppoCfg.output = scratch.appending(component: "ppo-refused").path
        let err = await #expect(throws: BasaltError.self) {
            _ = try await engine.trainPPO(ppoCfg)
        }
        if case .invalidRequestStructure = err { } else {
            Issue.record("Expected invalidRequestStructure, got \(String(describing: err))")
        }
        #expect(await Self.parameterBits(container) == beforeBits)
    }
}

private extension PPOAndRLHFEngineTests {
    static func parameterBits(_ container: ModelContainer) async -> [String: [UInt32]] {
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

    static func writeFixtures(in dir: URL) throws -> (pairs: URL, prompts: URL, ptx: URL) {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let pairs = dir.appending(component: "pairs.jsonl")
        let prompts = dir.appending(component: "prompts.jsonl")
        let ptx = dir.appending(component: "ptx.jsonl")
        let pairsText = [
            #"{"prompt":"Greet warmly.","chosen":"hello warm morning friend","rejected":"zzzzz qqqqq xxxxx kkkkk"}"#,
            #"{"prompt":"Pick a colour.","chosen":"bright clear azure blue","rejected":"xxxxx vvvvv kkkkk jjjjj"}"#,
            #"{"prompt":"Name a fruit.","chosen":"sweet crisp green apple","rejected":"wwwww jjjjj qqqqq zzzzz"}"#,
            #"{"prompt":"Describe breeze.","chosen":"cool golden autumn wind","rejected":"kkkkk zzzzz vvvvv qqqqq"}"#,
        ].joined(separator: "\n")
        let promptsText = [
            #"{"prompt":"Greet warmly."}"#,
            #"{"prompt":"Pick a colour."}"#,
        ].joined(separator: "\n")
        let ptxText = [
            #"{"prompt":"Say hello.","completion":"hello warm morning friend"}"#,
            #"{"text":"bright clear azure blue sky above"}"#,
        ].joined(separator: "\n")
        try Data(pairsText.utf8).write(to: pairs)
        try Data(promptsText.utf8).write(to: prompts)
        try Data(ptxText.utf8).write(to: ptx)
        return (pairs, prompts, ptx)
    }
}

@Suite("PPO and alignment regression checks (#1135)")
struct PPORegressionTests {
    @Test("PPO rejects mismatched reward head inputDim and restores model.training after SimPO and PPO")
    func rewardHeadDimMismatchAndTrainingModeRestore() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "ppo-reg-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)

        let pairs = scratch.appending(component: "pairs.jsonl")
        let prompts = scratch.appending(component: "prompts.jsonl")
        let pairsText = [
            #"{"prompt":"Greet warmly.","chosen":"hello warm morning friend","rejected":"zzzzz qqqqq xxxxx kkkkk"}"#,
            #"{"prompt":"Pick a colour.","chosen":"bright clear azure blue","rejected":"xxxxx vvvvv kkkkk jjjjj"}"#,
        ].joined(separator: "\n")
        try Data(pairsText.utf8).write(to: pairs)
        try Data(#"{"prompt":"Greet warmly."}"#.utf8).write(to: prompts)

        let mismatchedDir = scratch.appending(component: "wrong-rm")
        let wrongHead = ScalarProjectionHead(inputDim: 999, hiddenDim: nil)
        try wrongHead.save(to: mismatchedDir, prefix: "reward_head")

        let engine = try await TinyModel.engine(.qwen3)
        let container = try #require(await engine.container)
        await container.perform { context in
            context.model.train(false)
        }

        var mismatchCfg = PPOConfig(rewardHeadPath: mismatchedDir.path, rounds: 1, seed: 7)
        mismatchCfg.promptsPath = prompts.path
        mismatchCfg.maxSeqLen = 64
        mismatchCfg.output = scratch.appending(component: "ppo-mismatch").path
        let dimErr = await #expect(throws: BasaltError.self) {
            _ = try await engine.trainPPO(mismatchCfg)
        }
        if case .invalidRequestStructure = dimErr { } else {
            Issue.record("Expected invalidRequestStructure, got \(String(describing: dimErr))")
        }
        let afterErrTraining = await container.perform { $0.model.training }
        #expect(!afterErrTraining)

        var simpoCfg = OfflineDPOConfig.simpo(pairsPath: pairs.path, iterations: 2, learningRate: 1e-3, batchSize: 1)
        simpoCfg.maxSeqLen = 64
        simpoCfg.rank = 4
        simpoCfg.layers = [2, 3]
        simpoCfg.output = scratch.appending(component: "simpo-mode").path
        _ = try await engine.trainOfflineDPO(simpoCfg)
        let afterSimpoTraining = await container.perform { $0.model.training }
        #expect(!afterSimpoTraining)

        var ppoCfg = PPOConfig(rewardPairsPath: pairs.path, rounds: 1, learningRate: 5e-4, seed: 11)
        ppoCfg.promptsPath = prompts.path
        ppoCfg.rolloutsPerRound = 1
        ppoCfg.ppoEpochs = 1
        ppoCfg.maxTokens = 4
        ppoCfg.maxSeqLen = 64
        ppoCfg.rank = 4
        ppoCfg.layers = [2, 3]
        ppoCfg.rewardIterations = 4
        ppoCfg.output = scratch.appending(component: "ppo-mode").path
        _ = try await engine.trainPPO(ppoCfg)
        let afterPPOTraining = await container.perform { $0.model.training }
        #expect(!afterPPOTraining)
    }
}
