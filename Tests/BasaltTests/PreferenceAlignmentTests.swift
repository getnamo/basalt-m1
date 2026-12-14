import ArgumentParser
import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference

@Suite("Preference alignment value core: ORPO, SimPO, KTO math, unpaired BinaryFeedbackLoader, and OfflineDPOConfig validation (#1075)")
struct PreferenceAlignmentCoreTests {
    @Test("BinaryFeedbackLoader parses unpaired JSONL schemas, paired fallbacks, and refuses malformed rows")
    func binaryFeedbackLoaderParsing() throws {
        let jsonl = """
        {"prompt": "Greet nicely.", "completion": "Good morning!", "label": true}
        {"prompt": "Say hi.", "response": "xzq!!?", "label": false}
        {"messages": [{"role": "user", "content": "Pick fruit."}], "output": "Crisp apple.", "desirable": 1}
        {"prompt": "Old pair.", "chosen": "Yes.", "rejected": "No."}
        """
        let examples = try BinaryFeedbackLoader.parse(jsonl: jsonl)
        #expect(examples.count == 5)
        #expect(examples[0] == BinaryFeedbackExample(prompt: "Greet nicely.", completion: "Good morning!", desirable: true))
        #expect(examples[1] == BinaryFeedbackExample(prompt: "Say hi.", completion: "xzq!!?", desirable: false))
        #expect(examples[2] == BinaryFeedbackExample(prompt: "Pick fruit.", completion: "Crisp apple.", desirable: true))
        #expect(examples[3] == BinaryFeedbackExample(prompt: "Old pair.", completion: "Yes.", desirable: true))
        #expect(examples[4] == BinaryFeedbackExample(prompt: "Old pair.", completion: "No.", desirable: false))

        let badRows = [
            "",
            "not json",
            #"{"completion": "hello", "label": true}"#,
            #"{"prompt": "q", "completion": "   ", "label": true}"#,
            #"{"prompt": "q", "completion": "a"}"#,
            #"{"prompt": "q", "completion": "a", "label": 2}"#,
        ]
        for bad in badRows {
            #expect(throws: BasaltError.self) {
                _ = try BinaryFeedbackLoader.parse(jsonl: bad)
            }
        }
    }

    @Test("ORPOMath, SimPOMath, and KTOMath satisfy closed-form formulas, signs, and edge cases")
    func preferenceMathOracles() {
        #expect(Swift.abs(ORPOMath.logOdds(meanLogProb: Float(Foundation.log(0.5)))) < 1e-5)
        #expect(ORPOMath.logOdds(meanLogProb: 0.0).isFinite)
        #expect(Swift.abs(ORPOMath.logOdds(meanLogProb: -50.0) - (-50.0)) < 1e-4)

        let orpo = ORPOMath.loss(policyChosenMeanLogp: -0.5, policyRejectedMeanLogp: -2.0, lambda: 0.1)
        #expect(Swift.abs(orpo.sftLoss - 0.5) < 1e-6)
        #expect(orpo.logOddsRatio > 0 && orpo.loss > orpo.sftLoss)

        let simpoNoMargin = SimPOMath.loss(policyChosenMeanLogp: -1.0, policyRejectedMeanLogp: -2.0, beta: 2.0, gamma: 0.0)
        let simpoWithMargin = SimPOMath.loss(policyChosenMeanLogp: -1.0, policyRejectedMeanLogp: -2.0, beta: 2.0, gamma: 0.5)
        #expect(Swift.abs(simpoNoMargin.margin - 2.0) < 1e-6)
        #expect(simpoWithMargin.loss > simpoNoMargin.loss)

        #expect(KTOMath.referenceKLBaseline(logRatios: [2.0]) == 0.0)
        #expect(KTOMath.referenceKLBaseline(logRatios: [-1.0, -3.0]) == 0.0)
        #expect(Swift.abs(KTOMath.referenceKLBaseline(logRatios: [1.0, 3.0]) - 2.0) < 1e-6)

        let goodBetter = KTOMath.exampleLoss(policyLogp: -1.0, refLogp: -2.0, desirable: true, beta: 0.5, z0: 0.0, weight: 1.5)
        let goodWorse = KTOMath.exampleLoss(policyLogp: -3.0, refLogp: -2.0, desirable: true, beta: 0.5, z0: 0.0, weight: 1.5)
        #expect(goodBetter.loss < goodWorse.loss && goodBetter.reward > 0)

        let badLower = KTOMath.exampleLoss(policyLogp: -3.0, refLogp: -2.0, desirable: false, beta: 0.5, z0: 0.0, weight: 1.0)
        let badHigher = KTOMath.exampleLoss(policyLogp: -1.0, refLogp: -2.0, desirable: false, beta: 0.5, z0: 0.0, weight: 1.0)
        #expect(badLower.loss < badHigher.loss)

        let ema1 = KTOMath.emaKLBaseline(previousZ0: 0.0, logRatios: [2.0], decay: 0.9)
        #expect(Swift.abs(ema1 - 0.2) < 1e-6)
        let ema2 = KTOMath.emaKLBaseline(previousZ0: ema1, logRatios: [2.0], decay: 0.9)
        #expect(Swift.abs(ema2 - 0.38) < 1e-6)
    }

    @Test("OfflineDPOConfig orpo, simpo, and kto presets encode cleanly and enforce bounds")
    func preferenceConfigPresetsAndValidation() throws {
        let orpo = OfflineDPOConfig.orpo(pairsPath: "pairs.jsonl", lambda: 0.2)
        let simpo = OfflineDPOConfig.simpo(pairsPath: "pairs.jsonl", beta: 2.0, gamma: 0.6)
        let kto = OfflineDPOConfig.kto(dataPath: "kto.jsonl", beta: 0.15, desirableWeight: 1.2, undesirableWeight: 0.8)
        #expect(orpo.effectiveReferenceFree && simpo.effectiveReferenceFree && !kto.effectiveReferenceFree)
        try orpo.validate(prefix: "orpo")
        try simpo.validate(prefix: "simpo")
        try kto.validate(prefix: "kto")

        let decoded = try JSONDecoder().decode(OfflineDPOConfig.self, from: JSONEncoder().encode(simpo))
        #expect(decoded == simpo)

        var badGamma = simpo
        badGamma.simpoGamma = -0.1
        #expect(throws: BasaltError.self) { try badGamma.validate(prefix: "simpo") }

        var badKtoWeight = kto
        badKtoWeight.ktoDesirableWeight = 0
        #expect(throws: BasaltError.self) { try badKtoWeight.validate(prefix: "kto") }

        var badKtoRefFree = kto
        badKtoRefFree.referenceFree = true
        #expect(throws: BasaltError.self) { try badKtoRefFree.validate(prefix: "kto") }

        var badThrottle = simpo
        badThrottle.entropyCheckEvery = 0
        #expect(throws: BasaltError.self) { try badThrottle.validate(prefix: "simpo") }

        var badEMA = kto
        badEMA.ktoZ0EMADecay = 1.0
        #expect(throws: BasaltError.self) { try badEMA.validate(prefix: "kto") }
    }
}

@Suite("Preference alignment CLI flags: ORPO, SimPO, KTO, and unpaired --kto-data parsing and validation (#1075)")
struct PreferenceAlignmentCLITests {
    @Test("TrainSubcommand resolves --orpo, --simpo, --kto, --kto-data, and --preference-loss into OfflineDPOConfig")
    func parsesPreferenceFlags() throws {
        let orpoCmd = try TrainSubcommand.parse(["org/model", "--dpo-pairs", "p.jsonl", "--orpo", "--orpo-lambda", "0.25"])
        let orpoCfg = orpoCmd.buildDPOConfig(pairsPath: "p.jsonl", method: nil, effectiveLR: 1e-4, outputPath: nil, initialAdapterPath: nil)
        #expect(orpoCfg.algorithm == .orpo && orpoCfg.effectiveReferenceFree && Swift.abs(orpoCfg.beta - 0.25) < 1e-6)

        let simpoCmd = try TrainSubcommand.parse(["org/model", "--dpo-pairs", "p.jsonl", "--simpo", "--simpo-gamma", "0.7"])
        let simpoCfg = simpoCmd.buildDPOConfig(pairsPath: "p.jsonl", method: nil, effectiveLR: 1e-4, outputPath: nil, initialAdapterPath: nil)
        #expect(simpoCfg.algorithm == .simpo && simpoCfg.effectiveReferenceFree)
        #expect(Swift.abs(simpoCfg.beta - 2.0) < 1e-6 && Swift.abs(simpoCfg.simpoGamma - 0.7) < 1e-6)

        let ktoCmd = try TrainSubcommand.parse([
            "org/model", "--kto-data", "kto.jsonl", "--kto-desirable-weight", "1.3", "--kto-undesirable-weight", "0.9",
        ])
        let ktoCfg = ktoCmd.buildDPOConfig(pairsPath: "kto.jsonl", method: nil, effectiveLR: 5e-5, outputPath: nil, initialAdapterPath: nil)
        #expect(ktoCfg.algorithm == .kto && !ktoCfg.effectiveReferenceFree)
        #expect(Swift.abs(ktoCfg.ktoDesirableWeight - 1.3) < 1e-6 && Swift.abs(ktoCfg.ktoUndesirableWeight - 0.9) < 1e-6)

        let explicitSimPO = try TrainSubcommand.parse(["org/model", "--dpo-pairs", "p.jsonl", "--preference-loss", "simpo", "--dpo-beta", "1.5"])
        let explicitCfg = explicitSimPO.buildDPOConfig(pairsPath: "p.jsonl", method: nil, effectiveLR: 5e-5, outputPath: nil, initialAdapterPath: nil)
        #expect(explicitCfg.algorithm == .simpo && Swift.abs(explicitCfg.beta - 1.5) < 1e-6)

        let twoStageSimPO = try TrainSubcommand.parse(["org/model", "--dataset", "sft.jsonl", "--dpo-pairs", "p.jsonl", "--simpo"])
        let twoStageResolved = try twoStageSimPO.resolvedTwoStageParameters(pairsPath: "p.jsonl")
        #expect(twoStageResolved.algorithm == .simpo && Swift.abs(twoStageResolved.stages.beta - 2.0) < 1e-6)
        #expect(TrainSubcommand.twoStageOutputDirectory(sftDirectory: "/tmp/a-sft", algorithm: .simpo) == "/tmp/a-sft-simpo")
        #expect(TrainSubcommand.twoStageOutputDirectory(sftDirectory: "/tmp/a-sft", algorithm: .orpo) == "/tmp/a-sft-orpo")
        #expect(TrainSubcommand.twoStageOutputDirectory(sftDirectory: "/tmp/a-sft", algorithm: .kto) == "/tmp/a-sft-kto")
        #expect(TrainSubcommand.twoStageOutputDirectory(sftDirectory: "/tmp/a-sft", algorithm: .dpo) == "/tmp/a-sft-dpo")

        let ktoEMACmd = try TrainSubcommand.parse(["org/model", "--kto-data", "k.jsonl", "--kto-z0-ema-decay", "0.9"])
        let ktoEMACfg = ktoEMACmd.buildDPOConfig(pairsPath: "k.jsonl", method: nil, effectiveLR: 5e-5, outputPath: nil, initialAdapterPath: nil)
        #expect(ktoEMACfg.ktoZ0EMADecay == 0.9)
    }

    @Test("TrainSubcommand rejects conflicting alignment flags, incompatible --kto-data combinations, and out-of-range hyperparameters")
    func rejectsInvalidPreferenceFlags() {
        let badInvocations: [[String]] = [
            ["org/model", "--dpo-pairs", "p.jsonl", "--orpo", "--simpo"],
            ["org/model", "--dpo-pairs", "p.jsonl", "--orpo", "--preference-loss", "simpo"],
            ["org/model", "--dpo-pairs", "p.jsonl", "--kto-data", "k.jsonl"],
            ["org/model", "--kto-data", "k.jsonl", "--orpo"],
            ["org/model", "--orpo"],
            ["org/model", "--grpo", "--kto-data", "k.jsonl"],
            ["org/model", "--dpo-pairs", "p.jsonl", "--simpo", "--simpo-gamma=-0.1"],
            ["org/model", "--dpo-pairs", "p.jsonl", "--orpo", "--orpo-lambda", "0"],
            ["org/model", "--kto-data", "k.jsonl", "--kto-desirable-weight", "0"],
            ["org/model", "--kto-data", "k.jsonl", "--kto-undesirable-weight", "0"],
            ["org/model", "--kto-data", "k.jsonl", "--kto-z0-ema-decay", "1.0"],
            ["org/model", "--dpo-pairs", "p.jsonl", "--simpo", "--kto-z0-ema-decay", "0.9"],
        ]
        for args in badInvocations {
            #expect(throws: (any Error).self, "\(args)") {
                _ = try TrainSubcommand.parse(args)
            }
        }
    }
}

@Suite("Preference alignment MLX parity and end-to-end TinyModel Qwen3 training for ORPO, SimPO, and unpaired KTO (#1075, #228)", .serialized)
struct PreferenceAlignmentEngineTests {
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

    private static func writePairedJSONL(to directory: URL) throws -> URL {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let file = directory.appending(component: "pairs.jsonl")
        let lines = [
            #"{"prompt":"Choose a calm greeting.","chosen":"hello warm morning friend","rejected":"zzzzz qqqqq xxxxx kkkkk"}"#,
            #"{"prompt":"Pick a short colour.","chosen":"bright clear azure blue","rejected":"xxxxx vvvvv kkkkk jjjjj"}"#,
            #"{"prompt":"Name a sweet fruit.","chosen":"sweet crisp green apple","rejected":"wwwww jjjjj qqqqq zzzzz"}"#,
            #"{"prompt":"Pick an autumn note.","chosen":"cool golden autumn wind","rejected":"kkkkk zzzzz vvvvv qqqqq"}"#,
        ].joined(separator: "\n")
        try Data(lines.utf8).write(to: file)
        return file
    }

    @Test("MLX ORPO, SimPO, and KTO batch losses match CPU scalar oracles to < 1e-5")
    func mlxLossParityOracles() {
        let cw = MLXArray([Float(-1.2), -0.8])
        let cl = MLXArray([Float(-2.4), -3.0, -2.1])

        let mlxOrpo = OfflineDPOTrainer.orpoLoss(chosenLogProbs: cw, rejectedLogProbs: cl, lambda: 0.2)
        eval(mlxOrpo.loss, mlxOrpo.margin)
        let cpuOrpo = ORPOMath.loss(policyChosenMeanLogp: -1.0, policyRejectedMeanLogp: -2.5, lambda: 0.2)
        #expect(Swift.abs(mlxOrpo.loss.item(Float.self) - cpuOrpo.loss) < 1e-5)
        #expect(Swift.abs(mlxOrpo.margin.item(Float.self) - cpuOrpo.logOddsRatio) < 1e-5)

        let mlxSimpo = OfflineDPOTrainer.simpoLoss(chosenLogProbs: cw, rejectedLogProbs: cl, beta: 2.0, gamma: 0.5, labelSmoothing: 0.1)
        eval(mlxSimpo.loss, mlxSimpo.margin)
        let cpuSimpo = SimPOMath.loss(policyChosenMeanLogp: -1.0, policyRejectedMeanLogp: -2.5, beta: 2.0, gamma: 0.5, labelSmoothing: 0.1)
        #expect(Swift.abs(mlxSimpo.loss.item(Float.self) - cpuSimpo.loss) < 1e-5)
        #expect(Swift.abs(mlxSimpo.margin.item(Float.self) - cpuSimpo.margin) < 1e-5)

        let ktoPol = [MLXArray([Float(-0.6), -0.4]), MLXArray([Float(-1.5), -1.5, -1.0])]
        let ktoRef: [Float] = [-2.0, -3.0]
        let ktoLabels = [true, false]
        let mlxKto = KTOTrainer.batchLoss(policyLogProbs: ktoPol, refLogps: ktoRef, desirable: ktoLabels, beta: 0.5, weights: KTOWeights(desirable: 1.2, undesirable: 0.8))
        eval(mlxKto)
        let cpuKto = KTOMath.batchLoss(policyLogps: [-1.0, -4.0], refLogps: ktoRef, desirable: ktoLabels, beta: 0.5, desirableWeight: 1.2, undesirableWeight: 0.8)
        #expect(Swift.abs(mlxKto.item(Float.self) - cpuKto.loss) < 1e-5)
    }

    @Test("Reference-free ORPO on TinyModel Qwen3 improves odds-ratio margin, reports zero KL, restores base weights, and reloads LoRA")
    func orpoEndToEndOnTinyModel() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "orpo-e2e-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let jsonl = try Self.writePairedJSONL(to: scratch)
        let outDir = scratch.appending(component: "orpo-adapter")

        let engine = try await TinyModel.engine(.qwen3)
        let container = try #require(await engine.container)
        let beforeBits = await Self.parameterBits(container)

        var config = OfflineDPOConfig.orpo(pairsPath: jsonl.path, lambda: 0.25, iterations: 10, learningRate: 1e-3, batchSize: 2, maxSeqLen: 128)
        (config.rank, config.layers, config.seed, config.output) = (4, [2, 3], 1075, outDir.path)

        let report = try await engine.trainOfflineDPO(config)
        #expect(report.losses.count == 10 && report.losses.allSatisfy(\.isFinite))
        #expect(try #require(report.losses.last) < (try #require(report.losses.first)))
        #expect(report.meanMarginAfter > report.meanMarginBefore)
        #expect(report.preferenceAccuracyAfter >= report.preferenceAccuracyBefore)
        #expect(report.klDivergence == 0.0)
        #expect(await Self.parameterBits(container) == beforeBits)

        let loaded = try LoRAContainer.from(directory: outDir)
        try loaded.load(into: try TinyModel.make(.qwen3))
    }

    @Test("Reference-free length-normalized SimPO on TinyModel Qwen3 improves margin with target gamma, reports zero KL, and reloads LoRA")
    func simpoEndToEndOnTinyModel() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "simpo-e2e-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let jsonl = try Self.writePairedJSONL(to: scratch)
        let outDir = scratch.appending(component: "simpo-adapter")

        let engine = try await TinyModel.engine(.qwen3)
        let container = try #require(await engine.container)
        let beforeBits = await Self.parameterBits(container)

        var config = OfflineDPOConfig.simpo(pairsPath: jsonl.path, beta: 2.0, gamma: 0.5, iterations: 10, learningRate: 1e-3, batchSize: 2)
        (config.maxSeqLen, config.rank, config.layers, config.seed, config.output) = (128, 4, [2, 3], 1075, outDir.path)

        let report = try await engine.trainOfflineDPO(config)
        #expect(report.losses.count == 10 && report.losses.allSatisfy(\.isFinite))
        #expect(try #require(report.losses.last) < (try #require(report.losses.first)))
        #expect(report.meanMarginAfter > report.meanMarginBefore)
        #expect(report.preferenceAccuracyAfter >= report.preferenceAccuracyBefore)
        #expect(report.klDivergence == 0.0)
        #expect(await Self.parameterBits(container) == beforeBits)

        let loaded = try LoRAContainer.from(directory: outDir)
        try loaded.load(into: try TinyModel.make(.qwen3))
    }

    @Test("Unpaired KTO on TinyModel Qwen3 learns from unpaired desirable/undesirable feedback, increases margin, and restores base weights")
    func ktoUnpairedEndToEndOnTinyModel() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "kto-e2e-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let ktoFile = scratch.appending(component: "kto.jsonl")
        let lines = [
            #"{"prompt":"Greet kindly.","completion":"hello warm morning friend","label":true}"#,
            #"{"prompt":"Describe sky.","completion":"bright clear azure blue","label":true}"#,
            #"{"prompt":"Name a fruit.","completion":"sweet crisp green apple","label":true}"#,
            #"{"prompt":"Reply clearly.","completion":"zzzzz qqqqq xxxxx kkkkk","label":false}"#,
            #"{"prompt":"Give an answer.","completion":"vvvvv jjjjj wwwww qqqqq","label":false}"#,
        ].joined(separator: "\n")
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        try Data(lines.utf8).write(to: ktoFile)
        let outDir = scratch.appending(component: "kto-adapter")

        let engine = try await TinyModel.engine(.qwen3)
        let container = try #require(await engine.container)
        let beforeBits = await Self.parameterBits(container)

        var config = OfflineDPOConfig.kto(dataPath: ktoFile.path, beta: 0.25, desirableWeight: 1.0, undesirableWeight: 1.2, iterations: 10, learningRate: 1e-3)
        (config.batchSize, config.maxSeqLen, config.rank, config.layers, config.seed, config.output) = (4, 128, 4, [2, 3], 1075, outDir.path)

        let report = try await engine.trainOfflineDPO(config)
        #expect(report.losses.count == 10 && report.losses.allSatisfy(\.isFinite))
        #expect(try #require(report.losses.last) < (try #require(report.losses.first)))
        #expect(report.meanMarginAfter > report.meanMarginBefore)
        #expect(report.preferenceAccuracyAfter > report.preferenceAccuracyBefore)
        #expect(report.klDivergence.isFinite && report.klDivergence >= 0)
        #expect(report.entropyBefore != nil && report.entropyAfter != nil)
        #expect(await Self.parameterBits(container) == beforeBits)

        let loaded = try LoRAContainer.from(directory: outDir)
        try loaded.load(into: try TinyModel.make(.qwen3))
    }

    @Test("KTO with EMA z0 baseline at batchSize 1 converges and matches CPU EMA oracle, and throttled entropy guard catches collapse")
    func ktoEMABatchSizeOneAndThrottledEntropyGuard() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "kto-ema-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let ktoFile = scratch.appending(component: "kto.jsonl")
        let lines = [
            #"{"prompt":"Greet kindly.","completion":"hello warm morning friend","label":true}"#,
            #"{"prompt":"Describe sky.","completion":"bright clear azure blue","label":true}"#,
            #"{"prompt":"Reply clearly.","completion":"zzzzz qqqqq xxxxx kkkkk","label":false}"#,
            #"{"prompt":"Give an answer.","completion":"vvvvv jjjjj wwwww qqqqq","label":false}"#,
        ].joined(separator: "\n")
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        try Data(lines.utf8).write(to: ktoFile)

        var cfg = OfflineDPOConfig.kto(dataPath: ktoFile.path, beta: 0.25, desirableWeight: 1.0, undesirableWeight: 1.2, iterations: 8, learningRate: 1e-3)
        cfg.batchSize = 1
        cfg.ktoZ0EMADecay = 0.9
        cfg.entropyCheckEvery = 4

        let mlxEMA = KTOTrainer.batchLossWithMeanRatio(
            policyLogProbs: [MLXArray([Float(-0.5), -0.5])],
            refLogps: [-3.0],
            desirable: [true],
            config: cfg,
            previousZ0: 0.0
        )
        eval(mlxEMA.loss, mlxEMA.meanLogRatio)
        let cpuZ0 = KTOMath.emaKLBaseline(previousZ0: 0.0, logRatios: [2.0], decay: 0.9)
        let cpuLoss = KTOMath.exampleLoss(policyLogp: -1.0, refLogp: -3.0, desirable: true, beta: 0.25, z0: cpuZ0, weight: 1.0).loss
        #expect(Swift.abs(mlxEMA.loss.item(Float.self) - cpuLoss) < 1e-5)

        let engine = try await TinyModel.engine(.qwen3)
        let container = try #require(await engine.container)
        let beforeBits = await Self.parameterBits(container)

        cfg.maxSeqLen = 128
        cfg.rank = 4
        cfg.layers = [2, 3]
        cfg.seed = 1135
        cfg.output = scratch.appending(component: "kto-bs1").path
        let report = try await engine.trainOfflineDPO(cfg)
        #expect(report.losses.count == 8 && report.losses.allSatisfy(\.isFinite))
        #expect(report.meanMarginAfter > report.meanMarginBefore)
        #expect(await Self.parameterBits(container) == beforeBits)

        let collapseFile = scratch.appending(component: "collapse.jsonl")
        let collapseLines = [
            #"{"prompt":"Repeat a.","chosen":"aaaaaaaaaaaaaaaa","rejected":"bcdefghijklmnopq"}"#,
            #"{"prompt":"Repeat a again.","chosen":"aaaaaaaaaaaaaaaa","rejected":"zyxwvutsrqponmlk"}"#,
        ].joined(separator: "\n")
        try Data(collapseLines.utf8).write(to: collapseFile)

        var throttledSimpo = OfflineDPOConfig.simpo(pairsPath: collapseFile.path, beta: 2.0, gamma: 0.5, iterations: 10, learningRate: 2e-2, batchSize: 2)
        (throttledSimpo.maxSeqLen, throttledSimpo.rank, throttledSimpo.layers) = (128, 4, [0, 1, 2, 3])
        throttledSimpo.entropyCheckEvery = 5
        throttledSimpo.maxSharpeningTax = 1e-4
        throttledSimpo.output = scratch.appending(component: "simpo-throttled").path
        let guardErr = await #expect(throws: BasaltError.self) {
            _ = try await engine.trainOfflineDPO(throttledSimpo)
        }
        #expect(guardErr?.localizedDescription.contains("sharpening-tax/entropy guard") == true)
        #expect(await Self.parameterBits(container) == beforeBits)
    }
}

@Suite("ADPOTrainer edge guards and policyEntropy training mode restoration regressions", .serialized)
struct PreferenceAlignmentRegressionTests {
    @Test("ADPOTrainer.tokenLogProbs handles empty sequences safely and policyEntropy preserves model.training")
    func emptySequenceGuardAndTrainingModeRestore() async throws {
        let container = try TinyModel.container(.qwen3)
        let result = await container.perform { context -> (Int, Int, Float, Bool) in
            let emptyPrompt = ADPOTrainer.tokenLogProbs(model: context.model, promptIds: [], responseIds: [1, 2])
            let emptyResponse = ADPOTrainer.tokenLogProbs(model: context.model, promptIds: [1, 2], responseIds: [])
            let wasTraining = context.model.training
            context.model.train(true)
            let pair = TokenizedPreferencePair(promptIds: [1, 2], chosenIds: [3, 4], rejectedIds: [5, 6])
            let emptyPair = TokenizedPreferencePair(promptIds: [], chosenIds: [3], rejectedIds: [4])
            let entropy = ADPOTrainer.policyEntropy(model: context.model, pairs: [pair, emptyPair])
            let keptTraining = context.model.training
            context.model.train(wasTraining)
            eval(emptyPrompt, emptyResponse)
            return (emptyPrompt.size, emptyResponse.size, entropy, keptTraining)
        }
        #expect(result.0 == 0 && result.1 == 0)
        #expect(result.2.isFinite && result.2 > 0)
        #expect(result.3 == true)
    }
}
