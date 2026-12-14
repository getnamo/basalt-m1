import ArgumentParser
import Darwin
import Foundation
import Hummingbird
import HummingbirdTesting
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

@Suite("SARM value core: config bounds, override parser, and FP64 attribution math (#1178)")
struct SARMValueCoreTests {
    @Test("SARMConfig and SARMTrainConfig validate bounds and round-trip Codable")
    func configValidationAndCodable() throws {
        let topKCfg = SARMConfig(inputDim: 64, saeDim: 256, sparsityMode: .topK(16), reconWeight: 1.0, l1Weight: 1e-3)
        try topKCfg.validate()
        #expect(try JSONDecoder().decode(SARMConfig.self, from: JSONEncoder().encode(topKCfg)) == topKCfg)

        let jumpCfg = SARMConfig(inputDim: 64, saeDim: 128, sparsityMode: .jumpReLU(0.25))
        try jumpCfg.validate()
        #expect(try JSONDecoder().decode(SARMConfig.self, from: JSONEncoder().encode(jumpCfg)) == jumpCfg)

        let badConfigs: [SARMConfig] = [
            SARMConfig(inputDim: 0, saeDim: 16, sparsityMode: .topK(4)),
            SARMConfig(inputDim: 16, saeDim: 0, sparsityMode: .topK(1)),
            SARMConfig(inputDim: 16, saeDim: 65_537, sparsityMode: .topK(4)),
            SARMConfig(inputDim: 16, saeDim: 16, sparsityMode: .topK(17)),
            SARMConfig(inputDim: 16, saeDim: 16, sparsityMode: .topK(0)),
            SARMConfig(inputDim: 16, saeDim: 16, sparsityMode: .jumpReLU(1e-7)),
            SARMConfig(inputDim: 16, saeDim: 16, sparsityMode: .jumpReLU(1e4)),
            SARMConfig(inputDim: 16, saeDim: 16, sparsityMode: .jumpReLU(.nan)),
            SARMConfig(inputDim: 16, saeDim: 16, sparsityMode: .topK(4), reconWeight: -0.1),
            SARMConfig(inputDim: 16, saeDim: 16, sparsityMode: .topK(4), l1Weight: .infinity),
        ]
        for cfg in badConfigs {
            #expect(throws: BasaltError.self) { try cfg.validate() }
        }

        let trainCfg = SARMTrainConfig(pairsPath: "pairs.jsonl", saeDim: 64, sparsityMode: .topK(8), stage: .joint, iterations: 10)
        try trainCfg.validate()
        #expect(try JSONDecoder().decode(SARMTrainConfig.self, from: JSONEncoder().encode(trainCfg)) == trainCfg)

        var badTrain = trainCfg
        badTrain.pairsPath = "   "
        #expect(throws: BasaltError.self) { try badTrain.validate() }
    }

    @Test("SARMFeatureOverrideParser enforces finite floats, bounds, uniqueness, and 1024 cap")
    func overrideParserValidation() throws {
        let parsed = try SARMFeatureOverrideParser.parse("0=1.5, 4=-2.25, 7=0.0", saeDim: 16)
        #expect(parsed == [
            SARMFeatureOverride(index: 0, value: 1.5),
            SARMFeatureOverride(index: 4, value: -2.25),
            SARMFeatureOverride(index: 7, value: 0.0),
        ])
        #expect(try SARMFeatureOverrideParser.parse("").isEmpty)

        for bad in ["0=nan", "0=inf", "-1=1.0", "16=1.0", "2=1.0,2=3.0", "bad", "1=2=3"] {
            #expect(throws: BasaltError.self, "\(bad)") {
                _ = try SARMFeatureOverrideParser.parse(bad, saeDim: 16)
            }
        }

        let tooMany = (0 ..< 1_025).map { SARMFeatureOverride(index: $0, value: 1.0) }
        #expect(throws: BasaltError.self) {
            _ = try SARMFeatureOverrideParser.validate(tooMany, saeDim: 2_048)
        }
    }

    @Test("SARMAttributionMath computes FP64 conservation, strict weak total-order sort, and dead-feature guards")
    func attributionMathAndGuards() throws {
        let acts: [Float] = [0.0, 2.0, 1.0, 2.0, 2.0]
        let weights: [Float] = [5.0, 1.5, -3.0, 1.5, -1.5]
        let bias: Float = 0.25
        let attr = try SARMAttributionMath.attribute(activations: acts, weights: weights, bias: bias, topK: 4)
        #expect(attr.activeFeatureCount == 4)
        #expect(attr.saeDim == 5)
        #expect(attr.conservationError < 1e-12)
        #expect(Swift.abs(attr.reconstructedReward - 0.25) < 1e-12)
        #expect(attr.topFeatures.map(\.featureIndex) == [1, 3, 2, 4])

        #expect(throws: BasaltError.self) {
            _ = try SARMAttributionMath.attribute(activations: [.nan, 1.0], weights: [1.0, 1.0], bias: 0)
        }
        #expect(throws: BasaltError.self) {
            _ = try SARMAttributionMath.attribute(activations: [1.0, 1.0], weights: [1.0, .infinity], bias: 0)
        }
        #expect(throws: BasaltError.self) {
            _ = try SARMAttributionMath.attribute(activations: [1.0], weights: [1.0], bias: 0, observedReward: .nan)
        }

        let stepZero = SARMAttributionMath.deadFeatureMetrics(activationCounts: [0, 0, 0], totalSamples: 0)
        #expect(stepZero.deadCount == 0 && stepZero.deadFraction == 0.0)
        let afterSamples = SARMAttributionMath.deadFeatureMetrics(activationCounts: [0, 3, 0, 5], totalSamples: 10)
        #expect(afterSamples.deadCount == 2 && Swift.abs(afterSamples.deadFraction - 0.5) < 1e-12)
        #expect(SARMAttributionMath.l0Norm([0, 1e-4, -0.5, .nan]) == 2)
        #expect(throws: BasaltError.self) {
            try SARMSteerRequest(headPath: "/tmp/h", overrides: [SARMFeatureOverride(index: 0, value: 1.0)], clear: true).validate()
        }
        try SARMSteerRequest(headPath: "/tmp/h", clear: true).validate()
    }
}

@Suite("SARM SparseAutoencoderModule, SARMRewardHead, and RewardHeadLoader security (#1178)")
struct SARMModuleAndStorageTests {
    @Test("Index-based Top-K enforces exact L0 <= k even when all pre-activations tie")
    func topKEnforcesExactSparsityUnderTies() {
        let sae = SparseAutoencoderModule(inputDim: 4, saeDim: 12, sparsityMode: .topK(3))
        let zeroW = MLXArray.zeros([12, 4], dtype: .float32)
        let onesB = MLXArray.ones([12], dtype: .float32)
        sae.encoder.update(parameters: ModuleParameters.unflattened(["weight": zeroW, "bias": onesB]))
        eval(sae)

        let x = MLXArray.ones([2, 4], dtype: .float32)
        let z = sae.encode(x)
        eval(z)
        let vals = z.asArray(Float.self)
        let row0L0 = vals[0 ..< 12].count { $0 > 0 }
        let row1L0 = vals[12 ..< 24].count { $0 > 0 }
        #expect(row0L0 == 3 && row1L0 == 3)
    }

    @Test("JumpReLU STE gates strictly in forward, clamps thresholds, and propagates gradients to logThreshold")
    func jumpReLUSTEForwardAndGrad() {
        let sae = withRandomState(MLXRandom.RandomState(seed: 13)) {
            SparseAutoencoderModule(inputDim: 4, saeDim: 8, sparsityMode: .jumpReLU(0.2))
        }
        sae.update(parameters: ModuleParameters.unflattened(["log_threshold": MLXArray(Array(repeating: Float(50.0), count: 8))]))
        let clampedHigh = sae.currentJumpThresholds()!
        eval(clampedHigh)
        #expect(clampedHigh.asArray(Float.self).allSatisfy { Swift.abs($0 - 1e3) < 1e-2 })

        sae.update(parameters: ModuleParameters.unflattened(["log_threshold": MLXArray(Array(repeating: Float(Foundation.log(0.1)), count: 8))]))
        eval(sae)
        let x = MLXArray([Float(1.0), -0.5, 0.8, 0.3, -0.2, 0.9, 0.4, -0.6]).reshaped([2, 4])
        let vg = valueAndGrad(model: sae) { model, arrays in
            let (z, xHat) = model(arrays[0])
            return [mean(square(xHat - arrays[0])) + MLXArray(Float(0.05)) * mean(abs(z))]
        }
        let (values, grads) = vg(sae, [x])
        eval(values, grads)
        #expect(values[0].item(Float.self).isFinite)
        let flatGrads = Dictionary(uniqueKeysWithValues: grads.flattened())
        let logGrad = flatGrads["log_threshold"]
        #expect(logGrad != nil)
        if let logGrad {
            let arr = logGrad.asArray(Float.self)
            #expect(arr.allSatisfy { $0.isFinite })
            #expect(arr.contains { $0 != 0 })
        }
    }

    @Test("Decoder unit-norm projection normalizes columns and avoids NaN on zero columns")
    func decoderUnitNormAndDirection() throws {
        let sae = SparseAutoencoderModule(inputDim: 4, saeDim: 6, sparsityMode: .topK(2))
        var raw = Array(repeating: Float(3.0), count: 4 * 6)
        for row in 0 ..< 4 { raw[row * 6] = 0.0 }
        sae.decoder.update(parameters: ModuleParameters.unflattened(["weight": MLXArray(raw).reshaped([4, 6])]))
        sae.projectDecoderColumnsToUnitNorm()
        eval(sae.decoder)

        let col0 = try sae.decoderDirection(forFeature: 0)
        #expect(col0.allSatisfy { $0.isFinite })
        let col1 = try sae.decoderDirection(forFeature: 1)
        let norm1 = sqrt(col1.reduce(0.0) { $0 + Double($1) * Double($1) })
        #expect(Swift.abs(norm1 - 1.0) < 1e-5)
        #expect(throws: BasaltError.self) { _ = try sae.decoderDirection(forFeature: 6) }
    }

    @Test("SARMRewardHead save/load preserves parity, 0700/0600 modes, counterfactual steering, and O_NOFOLLOW/256KiB guards")
    func saveLoadSteeringAndSecurityGuards() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "sarm-io-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let sarmDir = root.appending(component: "sarm-head")
        let scalarDir = root.appending(component: "scalar-head")

        let cfg = SARMConfig(inputDim: 8, saeDim: 16, sparsityMode: .topK(4))
        let head = withRandomState(MLXRandom.RandomState(seed: 9)) { SARMRewardHead(config: cfg) }
        try head.save(to: sarmDir, prefix: "sarm_head")

        var dirStat = stat()
        #expect(Darwin.lstat(sarmDir.path, &dirStat) == 0 && (dirStat.st_mode & 0o777) == 0o700)
        var cfgStat = stat()
        let cfgURL = sarmDir.appending(component: "sarm_config.json")
        let wtURL = sarmDir.appending(component: "sarm_head.safetensors")
        #expect(Darwin.lstat(cfgURL.path, &cfgStat) == 0 && (cfgStat.st_mode & 0o777) == 0o600)
        var wtStat = stat()
        #expect(Darwin.lstat(wtURL.path, &wtStat) == 0 && (wtStat.st_mode & 0o777) == 0o600)

        let probe = MLXArray((0 ..< 8).map { Float($0 + 1) * 0.25 })
        let beforeAttr = try head.scoreWithAttribution(probe, topK: 16)
        #expect(beforeAttr.conservationError < 1e-5)

        let loadedAny = try RewardHeadLoader.load(from: sarmDir.path)
        let loadedSARM = try #require(loadedAny as? SARMRewardHead)
        let afterAttr = try loadedSARM.scoreWithAttribution(probe, topK: 16)
        #expect(Swift.abs(beforeAttr.reward - afterAttr.reward) < 1e-6)

        if let topFeature = afterAttr.topFeatures.first {
            let zeroed = try loadedSARM.scoreWithAttribution(probe, overrides: [topFeature.featureIndex: 0.0], topK: 16)
            #expect(Swift.abs((afterAttr.reward - zeroed.reward) - topFeature.contribution) < 1e-5)
        }

        let scalar = ScalarProjectionHead(inputDim: 8, hiddenDim: nil)
        try scalar.save(to: scalarDir, prefix: "reward_head")
        #expect(try RewardHeadLoader.load(from: scalarDir.path) is ScalarProjectionHead)
        var sDirStat = stat()
        #expect(Darwin.lstat(scalarDir.path, &sDirStat) == 0 && (sDirStat.st_mode & 0o777) == 0o700)
        var sWtStat = stat()
        #expect(Darwin.lstat(scalarDir.appending(component: "reward_head.safetensors").path, &sWtStat) == 0 && (sWtStat.st_mode & 0o777) == 0o600)

        #expect(throws: (any Error).self) { _ = try SARMRewardHead.load(from: sarmDir.path, expectedInputDim: 16) }
        #expect(throws: BasaltError.self) { try RewardHeadLoader.verifyRegularFile(at: wtURL.path, maxBytes: 16, prefix: "sarm") }

        let nanHeadDir = root.appending(component: "nan-sarm")
        try head.save(to: nanHeadDir, prefix: "sarm_head")
        try MLX.save(arrays: ["reward_proj.weight": MLXArray(Array(repeating: Float.nan, count: 16)).reshaped([1, 16]), "reward_proj.bias": MLXArray([Float(0)]), "sae.encoder.weight": MLXArray.zeros([16, 8]), "sae.encoder.bias": MLXArray.zeros([16]), "sae.decoder.weight": MLXArray.zeros([8, 16]), "sae.decoder.bias": MLXArray.zeros([8])], url: nanHeadDir.appending(component: "sarm_head.safetensors"))
        #expect(throws: (any Error).self) { _ = try SARMRewardHead.load(from: nanHeadDir.path) }

        let badScalarDir = root.appending(component: "bad-scalar")
        try FileManager.default.createDirectory(at: badScalarDir, withIntermediateDirectories: true)
        try JSONEncoder().encode(ScalarProjectionConfig(inputDim: 8, hiddenDim: SARMConfig.maxSAEDim + 1)).write(to: badScalarDir.appending(component: "reward_head_config.json"))
        try MLX.save(arrays: [:], url: badScalarDir.appending(component: "reward_head.safetensors"))
        #expect(throws: (any Error).self) { _ = try ScalarProjectionHead.load(from: badScalarDir.path, prefix: "reward_head") }

        try verifySymlinkAndCapRejections(root: root, validConfig: cfgURL, validWeights: wtURL)
    }

    private func verifySymlinkAndCapRejections(root: URL, validConfig: URL, validWeights: URL) throws {
        let symlinkDir = root.appending(component: "symlink-dir")
        try FileManager.default.createSymbolicLink(at: symlinkDir, withDestinationURL: validConfig.deletingLastPathComponent())
        #expect(throws: (any Error).self) { _ = try RewardHeadLoader.load(from: symlinkDir.path) }

        let symCfgDir = root.appending(component: "sym-cfg-dir")
        try FileManager.default.createDirectory(at: symCfgDir, withIntermediateDirectories: true)
        try FileManager.default.createSymbolicLink(at: symCfgDir.appending(component: "sarm_config.json"), withDestinationURL: validConfig)
        try FileManager.default.copyItem(at: validWeights, to: symCfgDir.appending(component: "sarm_head.safetensors"))
        #expect(throws: (any Error).self) { _ = try RewardHeadLoader.load(from: symCfgDir.path) }

        let symWtDir = root.appending(component: "sym-wt-dir")
        try FileManager.default.createDirectory(at: symWtDir, withIntermediateDirectories: true)
        try FileManager.default.copyItem(at: validConfig, to: symWtDir.appending(component: "sarm_config.json"))
        try FileManager.default.createSymbolicLink(at: symWtDir.appending(component: "sarm_head.safetensors"), withDestinationURL: validWeights)
        #expect(throws: (any Error).self) { _ = try RewardHeadLoader.load(from: symWtDir.path) }

        let bigCfgDir = root.appending(component: "big-cfg-dir")
        try FileManager.default.createDirectory(at: bigCfgDir, withIntermediateDirectories: true)
        let huge = Data(repeating: UInt8(ascii: " "), count: RewardHeadLoader.maxConfigBytes + 64)
        try huge.write(to: bigCfgDir.appending(component: "sarm_config.json"))
        try FileManager.default.copyItem(at: validWeights, to: bigCfgDir.appending(component: "sarm_head.safetensors"))
        #expect(throws: (any Error).self) { _ = try RewardHeadLoader.load(from: bigCfgDir.path) }
    }
}

@Suite("SARM end-to-end training, TinyModel (#228 .qwen3/.gemma4), steering, and PPO drop-in (#1178)", .serialized)
struct SARMTrainingAndPPOTests {
    @Test("Synthetic two-stage and joint SARM training learn preference margins with unit-norm decoders")
    func syntheticTwoStageAndJointTraining() throws {
        let pairs: [CachedHiddenPair] = [
            CachedHiddenPair(chosen: [2.0, 1.5, -1.0, 0.5, 1.2, 0.8, -0.5, 1.0], rejected: [-2.0, -1.5, 1.0, -0.5, -1.2, -0.8, 0.5, -1.0]),
            CachedHiddenPair(chosen: [1.8, 1.2, -0.9, 0.6, 1.0, 0.7, -0.4, 1.1], rejected: [-1.8, -1.2, 0.9, -0.6, -1.0, -0.7, 0.4, -1.1]),
            CachedHiddenPair(chosen: [2.2, 1.4, -1.1, 0.4, 1.3, 0.9, -0.6, 0.9], rejected: [-2.2, -1.4, 1.1, -0.4, -1.3, -0.9, 0.6, -0.9]),
        ]
        var twoStageCfg = SARMTrainConfig(pairsPath: "synthetic", saeDim: 16, sparsityMode: .topK(4), stage: .twoStage, iterations: 12, learningRate: 1e-2)
        twoStageCfg.saeIterations = 8
        twoStageCfg.batchSize = 3
        let (twoHead, twoReport) = try SARMTrainer.trainOnCachedHidden(cached: pairs, hiddenDim: 8, config: twoStageCfg, directory: nil)
        #expect(twoReport.saeLosses.count == 8 && twoReport.rewardLosses.count == 12)
        #expect(twoReport.accuracyAfter >= 0.99 && twoReport.meanMarginAfter > twoReport.meanMarginBefore)
        #expect(!twoHead.training)

        var jointCfg = SARMTrainConfig(pairsPath: "synthetic", saeDim: 16, sparsityMode: .jumpReLU(0.1), stage: .joint, iterations: 12, learningRate: 1e-2)
        jointCfg.batchSize = 3
        let (jointHead, jointReport) = try SARMTrainer.trainOnCachedHidden(cached: pairs, hiddenDim: 8, config: jointCfg, directory: nil)
        #expect(jointReport.saeLosses.isEmpty && jointReport.rewardLosses.count == 12)
        #expect(jointReport.accuracyAfter >= 0.99 && !jointHead.training)
    }

    @Test("TinyModel(.qwen3) trains SARM, runs attribution/steering, and drops SARM head into PPOTrainer (#228)")
    func qwen3SARMAndPPODropIn() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "sarm-qwen3-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)

        let pairsURL = scratch.appending(component: "pairs.jsonl")
        let promptsURL = scratch.appending(component: "prompts.jsonl")
        let pairsText = [
            #"{"prompt":"Greet warmly.","chosen":"hello warm morning friend","rejected":"zzzzz qqqqq xxxxx kkkkk"}"#,
            #"{"prompt":"Pick a colour.","chosen":"bright clear azure blue","rejected":"xxxxx vvvvv kkkkk jjjjj"}"#,
        ].joined(separator: "\n")
        try Data(pairsText.utf8).write(to: pairsURL)
        try Data(#"{"prompt":"Greet warmly."}"#.utf8).write(to: promptsURL)

        let engine = try await TinyModel.engine(.qwen3)
        let sarmDir = scratch.appending(component: "sarm-out")
        var sarmCfg = SARMTrainConfig(pairsPath: pairsURL.path, saeDim: 16, sparsityMode: .topK(4), stage: .twoStage, iterations: 6, learningRate: 1e-2)
        sarmCfg.saeIterations = 4
        sarmCfg.batchSize = 2
        sarmCfg.maxSeqLen = 64
        sarmCfg.output = sarmDir.path

        let report = try await engine.trainSARM(sarmCfg)
        #expect(report.rewardLosses.count == 6 && report.saeLosses.count == 4)
        #expect(FileManager.default.fileExists(atPath: sarmDir.appending(component: "sarm_config.json").path))
        #expect(FileManager.default.fileExists(atPath: sarmDir.appending(component: "sarm_head.safetensors").path))

        let baseAttr = try await engine.runSARMAttribute(SARMAttributeRequest(prompt: "Greet warmly.", response: "hello", headPath: sarmDir.path, topK: 8, maxSeqLen: 64))
        #expect(baseAttr.conservationError < 1e-5 && baseAttr.saeDim == 16)

        let targetIdx = baseAttr.topFeatures.first?.featureIndex ?? 0
        let steerReport = try await engine.runSARMSteer(SARMSteerRequest(
            headPath: sarmDir.path,
            overrides: [SARMFeatureOverride(index: targetIdx, value: 0.0)],
            prompt: "Greet warmly.",
            response: "hello",
            topK: 8
        ))
        #expect(steerReport.activeOverrideCount == 1)
        let afterSteer = try #require(steerReport.after)
        let steeredAttr = try await engine.runSARMAttribute(SARMAttributeRequest(prompt: "Greet warmly.", response: "hello", headPath: sarmDir.path, topK: 8, maxSeqLen: 64))
        #expect(Swift.abs(steeredAttr.reward - afterSteer.reward) < 1e-5)

        let cleared = try await engine.runSARMSteer(SARMSteerRequest(headPath: sarmDir.path, clear: true))
        #expect(cleared.activeOverrideCount == 0)

        var ppoCfg = PPOConfig(rewardHeadPath: sarmDir.path, rounds: 1, learningRate: 5e-4, seed: 11)
        ppoCfg.promptsPath = promptsURL.path
        ppoCfg.rolloutsPerRound = 1
        ppoCfg.ppoEpochs = 1
        ppoCfg.maxTokens = 4
        ppoCfg.maxSeqLen = 64
        ppoCfg.rank = 4
        ppoCfg.layers = [2, 3]
        ppoCfg.output = scratch.appending(component: "ppo-sarm").path
        let ppoReport = try await engine.trainPPO(ppoCfg)
        #expect(!ppoReport.meanRewards.isEmpty && ppoReport.meanRewards.allSatisfy { $0.isFinite })
    }

    @Test("TinyModel(.gemma4) trains joint SARM head and computes conserved attributions (#228)")
    func gemma4SARMJointParity() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "sarm-gemma4-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)

        let pairsURL = scratch.appending(component: "pairs.jsonl")
        let pairsText = [
            #"{"prompt":"Count up.","chosen":"one two three four","rejected":"bad noise noise"}"#,
            #"{"prompt":"Say hello.","chosen":"hello there friend","rejected":"zzz xxx yyy"}"#,
        ].joined(separator: "\n")
        try Data(pairsText.utf8).write(to: pairsURL)

        let engine = try await TinyModel.engine(.gemma4)
        let sarmDir = scratch.appending(component: "gemma4-sarm")
        var cfg = SARMTrainConfig(pairsPath: pairsURL.path, saeDim: 16, sparsityMode: .jumpReLU(0.1), stage: .joint, iterations: 4, learningRate: 1e-2)
        cfg.batchSize = 2
        cfg.maxSeqLen = 64
        cfg.output = sarmDir.path
        let report = try await engine.trainSARM(cfg)
        #expect(report.stage == .joint && report.rewardLosses.count == 4 && report.rewardLosses.allSatisfy { $0.isFinite })

        let attr = try await engine.runSARMAttribute(SARMAttributeRequest(prompt: "Count up.", headPath: sarmDir.path, topK: 8, maxSeqLen: 64))
        #expect(attr.conservationError < 1e-5 && attr.reward.isFinite)
    }

    @Test("Per-head steering isolates canonical dir/safetensors paths and concurrent steers, and PPO/PPOMath fail closed")
    func perHeadSteeringAndPPOFailClosed() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "sarm-w12-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let engine = try await TinyModel.engine(.qwen3)
        let container = try #require(await engine.container)
        let hiddenDim = try await container.perform { try ForwardHiddenExtractor.validateSupport(model: $0.model, prefix: "test").hiddenDim }
        let headA = scratch.appending(component: "headA")
        let headB = scratch.appending(component: "headB")
        let modelA = withRandomState(MLXRandom.RandomState(seed: 3)) { SARMRewardHead(config: SARMConfig(inputDim: hiddenDim, saeDim: 8, sparsityMode: .topK(2))) }
        let modelB = withRandomState(MLXRandom.RandomState(seed: 7)) { SARMRewardHead(config: SARMConfig(inputDim: hiddenDim, saeDim: 8, sparsityMode: .topK(2))) }
        try modelA.save(to: headA, prefix: "sarm_head")
        try modelB.save(to: headB, prefix: "sarm_head")

        let fileA = headA.appending(component: "sarm_head.safetensors").path
        let fileB = headB.appending(component: "sarm_head.safetensors").path
        try await withThrowingTaskGroup(of: Void.self) { group in
            group.addTask { _ = try await engine.runSARMSteer(SARMSteerRequest(headPath: headA.path, overrides: [SARMFeatureOverride(index: 0, value: 1.5)], prompt: "hi")) }
            group.addTask { _ = try await engine.runSARMSteer(SARMSteerRequest(headPath: fileB, overrides: [SARMFeatureOverride(index: 1, value: -1.5)], prompt: "hi")) }
            try await group.waitForAll()
        }
        let steeredA = try await engine.runSARMSteer(SARMSteerRequest(headPath: fileA, overrides: [SARMFeatureOverride(index: 0, value: 2.0)], prompt: "hi"))
        #expect(steeredA.before != nil && steeredA.activeOverrideCount == 1)
        _ = try await engine.runSARMSteer(SARMSteerRequest(headPath: fileA, clear: true))
        let checkB = try await engine.runSARMSteer(SARMSteerRequest(headPath: headB.path, overrides: [SARMFeatureOverride(index: 1, value: -1.5)], prompt: "hi"))
        #expect(Swift.abs((checkB.before?.reward ?? 0) - (checkB.after?.reward ?? 1)) < 1e-5)

        #expect(throws: BasaltError.self) { _ = try PPOMath.validatedSchulmanKL(logPolicy: .nan, logReference: 0) }
        #expect(throws: BasaltError.self) { _ = try PPOMath.validatedWhiten([1.0, .infinity]) }
        #expect(throws: BasaltError.self) { _ = try PPOMath.validatedComputeGAE(rewards: [1.0, .nan], values: [0.0, 0.0], gamma: 1.0, lambda: 0.95) }

        let retnetEngine = try await TinyModel.engine(.retnet)
        let retnetContainer = try #require(await retnetEngine.container)
        let (threw, allFinite) = await retnetContainer.perform { ctx -> (Bool, Bool) in
            let vh = ScalarProjectionHead(inputDim: 8, hiddenDim: nil)
            var didThrow = false
            do {
                _ = try PPOTrainer.checkedPolicyLogProbsAndValues(model: ctx.model, valueHead: vh, norm: RMSNorm(dimensions: 8), promptIds: [1, 2], responseIds: [3])
            } catch {
                didThrow = true
            }
            let (_, nanVals) = PPOTrainer.policyLogProbsAndValues(model: ctx.model, valueHead: vh, norm: RMSNorm(dimensions: 8), promptIds: [1, 2], responseIds: [3])
            eval(nanVals)
            return (didThrow, nanVals.asArray(Float.self).allSatisfy(\.isFinite))
        }
        #expect(threw && !allFinite)
    }
}

@Suite("SARM CLI, REST, MCP, admin-only auth, containment, and HITL governance (#1178)", .serialized)
struct SARMSurfaceAndSecurityTests {
    @Test("TrainSubcommand and XrayCommand parse SARM options and reject mutual-exclusion conflicts")
    func cliParsingAndConflictMatrix() throws {
        let trainCmd = try TrainSubcommand.parse([
            "org/model", "--sarm-pairs", "pairs.jsonl", "--sarm-sae-dim", "256",
            "--sarm-topk", "16", "--sarm-sparsity-mode", "topk", "--sarm-stage", "joint",
            "--sarm-recon-weight", "0.5", "--sarm-l1-weight", "0.01", "--iterations", "12",
        ])
        let cfg = try trainCmd.buildSARMConfig()
        #expect(cfg.saeDim == 256 && cfg.sparsityMode == .topK(16) && cfg.stage == .joint)
        #expect(Swift.abs(cfg.reconWeight - 0.5) < 1e-6 && Swift.abs(cfg.l1Weight - 0.01) < 1e-6)

        let badTrains: [[String]] = [
            ["org/model", "--sarm-pairs", "p.jsonl", "--dataset", "d.jsonl"],
            ["org/model", "--sarm-pairs", "p.jsonl", "--dpo-pairs", "d.jsonl"],
            ["org/model", "--sarm-pairs", "p.jsonl", "--grpo"],
            ["org/model", "--sarm-pairs", "p.jsonl", "--ppo", "--ppo-reward-pairs", "p.jsonl"],
            ["org/model", "--sarm-pairs", "p.jsonl", "--full-rank"],
            ["org/model", "--sarm-pairs", "p.jsonl", "--check-gate"],
            ["org/model", "--sarm-pairs", "p.jsonl", "--adapter-method", "lora"],
            ["org/model", "--sarm-pairs", "p.jsonl", "--sarm-sae-dim", "16", "--sarm-topk", "32"],
            ["org/model", "--sarm-pairs", "p.jsonl", "--sarm-sparsity-mode", "bogus"],
            ["org/model", "--sarm-pairs", "p.jsonl", "--sarm-stage", "bogus"],
            ["org/model", "--sarm-pairs", "p.jsonl", "--lora-alpha", "32"],
            ["org/model", "--sarm-pairs", "p.jsonl", "--rslora"],
            ["org/model", "--sarm-pairs", "p.jsonl", "--qalora-group-size", "32"],
            ["org/model", "--sarm-pairs", "p.jsonl", "--oft-block-size", "8"],
            ["org/model", "--sarm-pairs", "p.jsonl", "--phm-dim", "4"],
            ["org/model", "--sarm-pairs", "p.jsonl", "--assume-residual-base"],
            ["org/model", "--sarm-pairs", "p.jsonl", "--spectral-export", "residual-base"],
            ["org/model", "--sarm-pairs", "p.jsonl", "--optimizer", "muon"],
            ["org/model", "--sarm-pairs", "p.jsonl", "--lora-plus-ratio", "2"],
            ["org/model", "--sarm-pairs", "p.jsonl", "--layers", "0,1"],
            ["org/model", "--sarm-pairs", "p.jsonl", "--iterations", "0"],
        ]
        for args in badTrains {
            #expect(throws: (any Error).self, "\(args)") { _ = try TrainSubcommand.parse(args) }
        }
        let ppoCmd = try TrainSubcommand.parse(["org/model", "--ppo", "--ppo-reward-pairs", "p.jsonl", "--layers", "1,3"])
        #expect(ppoCmd.buildPPOConfig(method: nil, effectiveLR: 5e-5).layers == [1, 3])
        #expect(throws: BasaltError.self) { _ = try SARMHeadPathPolicy.validateHeadPath("bad\0path", allowedRoots: [URL(fileURLWithPath: "/tmp")]) }

        let xray = try #require(try XrayCommand.parseAsRoot([
            "reward-sarm", "org/model", "--head", "/tmp/head", "--prompt", "hello", "--override", "0=1.5,2=0.0", "--top-k", "4", "--json",
        ]) as? XrayCommand.RewardSARM)
        let req = try xray.buildRequest()
        #expect(req.overrides.count == 2 && req.topK == 4 && xray.json)
        #expect(throws: (any Error).self) {
            _ = try XrayCommand.parseAsRoot(["reward-sarm", "org/model", "--head", "/tmp/head", "--prompt", "hi", "--override", "1=1,1=2"])
        }
    }

    @Test("REST /v1/xray/reward-sarm* enforces research-tools, admin-only auth, empty-root fail-closed, and containment")
    func restSecurityAndContainment() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "sarm-rest-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let allowedRoot = scratch.appending(component: "allowed")
        let outsideRoot = scratch.appending(component: "outside")
        let insideHead = allowedRoot.appending(component: "head1")
        let outsideHead = outsideRoot.appending(component: "head2")
        let symlinkInside = allowedRoot.appending(component: "symlink-head")

        let engine = try await TinyModel.engine(.qwen3)
        let container = try #require(await engine.container)
        let hiddenDim = try await container.perform { try ForwardHiddenExtractor.validateSupport(model: $0.model, prefix: "test").hiddenDim }
        let head = SARMRewardHead(config: SARMConfig(inputDim: hiddenDim, saeDim: 8, sparsityMode: .topK(2)))
        try head.save(to: insideHead, prefix: "sarm_head")
        try head.save(to: outsideHead, prefix: "sarm_head")
        try FileManager.default.createSymbolicLink(at: symlinkInside, withDestinationURL: outsideHead)

        let orchestrator = ModelOrchestratorActor(engine: engine)
        let authConfig = try ServerConfig(
            modelPath: "tiny-qwen3",
            apiKey: "admin-secret",
            access: .init(virtualKeys: [VirtualKey(key: "tenant-secret", id: "tenant")])
        )
        let authApp = Application(router: RESTServer(orchestrator: orchestrator, config: authConfig).withResearchTools(true).makeRouter())
        let body = try JSONEncoder().encode(SARMAttributeRequest(prompt: "hello", headPath: insideHead.path))
        try await authApp.test(.router) { client in
            for path in ["/v1/xray/reward-sarm", "/v1/xray/reward-sarm/steer", "/api/v1/xray/reward-sarm", "/api/v1/xray/reward-sarm/steer"] {
                try await client.execute(uri: path, method: .post, headers: [.contentType: "application/json", .authorization: "Bearer tenant-secret"], body: ByteBuffer(bytes: body)) {
                    #expect($0.status == .forbidden)
                }
            }
        }

        try await verifyControllerRoots(orchestrator: orchestrator, allowedRoot: allowedRoot, insideHead: insideHead, outsideHead: outsideHead, symlinkInside: symlinkInside)
    }

    private func verifyControllerRoots(
        orchestrator: any ModelOrchestrating,
        allowedRoot: URL,
        insideHead: URL,
        outsideHead: URL,
        symlinkInside: URL
    ) async throws {
        let disabledRouter = Router()
        XrayController(orchestrator: orchestrator, researchTools: false, allowedHeadRoots: [allowedRoot]).add(to: disabledRouter.group("/v1"))
        let okBody = try JSONEncoder().encode(SARMAttributeRequest(prompt: "hello", headPath: insideHead.path))
        try await Application(router: disabledRouter).test(.router) { client in
            try await client.execute(uri: "/v1/xray/reward-sarm", method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(bytes: okBody)) {
                #expect($0.status == .forbidden)
            }
        }

        let emptyRootRouter = Router()
        XrayController(orchestrator: orchestrator, researchTools: true, allowedHeadRoots: []).add(to: emptyRootRouter.group("/v1"))
        try await Application(router: emptyRootRouter).test(.router) { client in
            try await client.execute(uri: "/v1/xray/reward-sarm", method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(bytes: okBody)) {
                #expect($0.status == .badRequest)
            }
        }

        let router = Router()
        XrayController(orchestrator: orchestrator, researchTools: true, allowedHeadRoots: [allowedRoot]).add(to: router.group("/v1"))
        let outsideBody = try JSONEncoder().encode(SARMAttributeRequest(prompt: "hello", headPath: outsideHead.path))
        let symBody = try JSONEncoder().encode(SARMAttributeRequest(prompt: "hello", headPath: symlinkInside.path))
        let steerBody = try JSONEncoder().encode(SARMSteerRequest(headPath: insideHead.path, overrides: [SARMFeatureOverride(index: 0, value: 0.5)], prompt: "hello"))
        try await Application(router: router).test(.router) { client in
            try await client.execute(uri: "/v1/xray/reward-sarm", method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(bytes: outsideBody)) { #expect($0.status == .badRequest) }
            try await client.execute(uri: "/v1/xray/reward-sarm", method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(bytes: symBody)) { #expect($0.status == .badRequest) }
            try await client.execute(uri: "/v1/xray/reward-sarm", method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(bytes: okBody)) { #expect($0.status == .ok) }
            try await client.execute(uri: "/v1/xray/reward-sarm/steer", method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(bytes: steerBody)) { #expect($0.status == .ok) }
        }
    }

    @Test("MCP sarm_attribute and sarm_steer enforce research-tools, HITL governance, and root containment")
    func mcpToolsAndHITLGovernance() async throws {
        #expect(HITLToolPolicy.defaultMutatingTools.contains("sarm_steer"))
        #expect(!HITLToolPolicy.defaultMutatingTools.contains("sarm_attribute"))

        let scratch = FileManager.default.temporaryDirectory.appending(path: "sarm-mcp-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let headDir = scratch.appending(component: "head")
        let engine = try await TinyModel.engine(.qwen3)
        let container = try #require(await engine.container)
        let hiddenDim = try await container.perform { try ForwardHiddenExtractor.validateSupport(model: $0.model, prefix: "test").hiddenDim }
        let head = SARMRewardHead(config: SARMConfig(inputDim: hiddenDim, saeDim: 8, sparsityMode: .topK(2)))
        try head.save(to: headDir, prefix: "sarm_head")

        let approvals = HITLApprovalActor()
        let capturer = OutputCapturer()
        let mcp = MCPServer(
            orchestrator: ModelOrchestratorActor(engine: engine),
            harnessRoots: [scratch],
            writer: { capturer.capture($0) }
        )
            .withResearchTools(true)
            .withHITLApprovals(approvals)

        let attrLine = #"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"sarm_attribute","arguments":{"prompt":"hello","headPath":"\#(headDir.path)"}}}"#
        await mcp.dispatch(attrLine)
        #expect(capturer.lines.count == 1 && capturer.lines[0].contains("conservationError"))

        let steerLine = #"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"sarm_steer","arguments":{"headPath":"\#(headDir.path)","overrides":[{"index":0,"value":0.5}],"prompt":"hello"}}}"#
        let steerTask = Task { await mcp.dispatch(steerLine) }
        var pending = await approvals.pendingRequests()
        while pending.isEmpty {
            await Task.yield()
            pending = await approvals.pendingRequests()
        }
        let reqID = try #require(pending.first?.id)
        _ = try await approvals.decide(id: reqID, approved: false, reviewer: "sec", reason: "blocked", now: 1)
        await steerTask.value
        #expect(capturer.lines.count == 2 && capturer.lines[1].contains("denied by HITL governance"))

        await #expect(throws: MCPFailure.self) {
            _ = try await mcp.sarmAttribute(["prompt": "hello", "headPath": headDir.path], allowedRoots: [])
        }
    }
}
