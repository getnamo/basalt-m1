import ArgumentParser
import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference

@Suite("DAPO value core: asymmetric Clip-Higher, overlong reward shaping, config validation, and telemetry (#1075)")
struct DAPOValueCoreTests {
    @Test("GRPOConfig.dapo defaults match Listing B4, round-trip Codable, and validate bounds")
    func dapoConfigDefaultsAndValidation() throws {
        let config = GRPOConfig.dapo(groupSize: 8, rounds: 4, maxTokens: 32, learningRate: 5e-5, seed: 1075)
        #expect(config.lossType == .dapo)
        #expect(config.betaKL == 0.0)
        #expect(config.clipEpsilon == 0.2)
        #expect(config.effectiveClipEpsilonHigh == 0.28)
        #expect(config.dynamicSampling)
        #expect(config.maxDynamicResampleAttempts == 3)
        #expect(config.overlongCacheLength == 8)
        try config.validate(prefix: "dapo")

        let decoded = try JSONDecoder().decode(GRPOConfig.self, from: JSONEncoder().encode(config))
        #expect(decoded == config)

        var badClipHigh = config
        badClipHigh.clipEpsilonHigh = 0.15
        #expect(throws: BasaltError.self) { try badClipHigh.validate(prefix: "dapo") }

        var badCache = config
        badCache.overlongCacheLength = 64
        #expect(throws: BasaltError.self) { try badCache.validate(prefix: "dapo") }

        var badMaxLen = config
        badMaxLen.overlongMaxLength = 4
        #expect(throws: BasaltError.self) { try badMaxLen.validate(prefix: "dapo") }
    }

    @Test("GRPOAdvantage.overlongPenalty matches Monograph 2 linear soft-shaping curve across buffer boundaries")
    func overlongPenaltyBoundaries() {
        #expect(GRPOAdvantage.overlongPenalty(length: 10, maxLength: 20, cacheLength: 0) == 0)
        #expect(GRPOAdvantage.overlongPenalty(length: 12, maxLength: 20, cacheLength: 8) == 0)
        #expect(Swift.abs(GRPOAdvantage.overlongPenalty(length: 16, maxLength: 20, cacheLength: 8) - Float(-0.5)) < 1e-6)
        #expect(Swift.abs(GRPOAdvantage.overlongPenalty(length: 20, maxLength: 20, cacheLength: 8) - Float(-1.0)) < 1e-6)
        #expect(Swift.abs(GRPOAdvantage.overlongPenalty(length: 25, maxLength: 20, cacheLength: 8) - Float(-1.0)) < 1e-6)

        let shaped = GRPOAdvantage.applyOverlongShaping(
            rewards: [1.0, 1.0, 0.0],
            lengths: [12, 16, 20],
            maxLength: 20,
            cacheLength: 8
        )
        #expect(Swift.abs(shaped[0] - 1.0) < 1e-6)
        #expect(Swift.abs(shaped[1] - 0.5) < 1e-6)
        #expect(Swift.abs(shaped[2] - Float(-1.0)) < 1e-6)
    }

    @Test("TrainingStabilityMath and Monitor honor asymmetric clipEpsilonHigh on positive advantages")
    func asymmetricTelemetryClipParity() {
        let logOld = [0.0, 0.0, 0.0]
        let logPolicy = [Foundation.log(1.24), Foundation.log(1.30), Foundation.log(0.75)]
        let cpuPos = TrainingStabilityMath.grpoClippedTokenCount(
            logPolicy: logPolicy, logOld: logOld, advantage: 1.0, clipEpsilon: 0.2, clipEpsilonHigh: 0.28
        )
        let cpuNeg = TrainingStabilityMath.grpoClippedTokenCount(
            logPolicy: logPolicy, logOld: logOld, advantage: -1.0, clipEpsilon: 0.2, clipEpsilonHigh: 0.28
        )
        #expect(cpuPos == 1)
        #expect(cpuNeg == 1)

        let (gpuPos, total) = TrainingStabilityMonitor.grpoClippedTokenCount(
            logPolicy: MLXArray(logPolicy.map(Float.init)),
            logOld: MLXArray(logOld.map(Float.init)),
            advantage: 1.0,
            clipEpsilon: 0.2,
            clipEpsilonHigh: 0.28
        )
        eval(gpuPos)
        #expect(total == 3 && Int(gpuPos.item(Int32.self)) == 1)
    }
}

@Suite("DAPO CLI flags: TrainSubcommand parses --dapo and explicit DAPO knobs and rejects conflicts (#1075)")
struct DAPOCLIOptionsTests {
    @Test("TrainSubcommand resolves --dapo preset and custom DAPO options into GRPOConfig")
    func parsesDAPOFlags() throws {
        let preset = try TrainSubcommand.parse(["org/model", "--dapo", "--grpo-group-size", "8"])
        #expect(preset.dapo)
        let presetConfig = preset.buildGRPOConfig(method: nil, effectiveLR: 5e-5)
        #expect(presetConfig.lossType == .dapo)
        #expect(presetConfig.betaKL == 0.0)
        #expect(presetConfig.clipEpsilon == 0.2)
        #expect(presetConfig.effectiveClipEpsilonHigh == 0.28)
        #expect(presetConfig.dynamicSampling)
        #expect(presetConfig.overlongCacheLength == 16)

        let explicit = try TrainSubcommand.parse([
            "org/model", "--grpo", "--grpo-loss-type", "dapo",
            "--grpo-clip-low", "0.2", "--grpo-clip-high", "0.3",
            "--grpo-dynamic-sampling", "--grpo-overlong-cache", "12", "--grpo-beta-kl", "0.02",
        ])
        let explicitConfig = explicit.buildGRPOConfig(method: nil, effectiveLR: 5e-5)
        #expect(explicitConfig.lossType == .dapo)
        #expect(Swift.abs(explicitConfig.betaKL - 0.02) < 1e-6)
        #expect(Swift.abs(explicitConfig.effectiveClipEpsilonHigh - 0.3) < 1e-6)
        #expect(explicitConfig.dynamicSampling && explicitConfig.overlongCacheLength == 12)
    }

    @Test("TrainSubcommand rejects incompatible --dapo combinations and inverted clip bounds")
    func rejectsInvalidDAPOFlags() {
        let badInvocations: [[String]] = [
            ["org/model", "--dapo", "--dataset", "sft.jsonl"],
            ["org/model", "--dapo", "--dpo-pairs", "pairs.jsonl"],
            ["org/model", "--grpo", "--grpo-clip-low", "0.3", "--grpo-clip-high", "0.2"],
            ["org/model", "--grpo", "--grpo-overlong-cache=-1"],
        ]
        for args in badInvocations {
            #expect(throws: (any Error).self, "\(args)") {
                _ = try TrainSubcommand.parse(args)
            }
        }
    }
}

@Suite("DAPO engine and math parity on TinyModel Qwen3 (#1075, #228)", .serialized)
struct DAPOEngineTests {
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

    @Test("surrogateTerms Clip-Higher asymmetric bounds and token-level aggregateGroupObjective match scalar oracles")
    func clipHigherAndTokenLevelLossOracle() {
        let logOld = MLXArray([Float(0.0), 0.0])
        let logPolicy = MLXArray([Float(Foundation.log(1.25)), Float(Foundation.log(1.35))])
        let asym = GRPOTrainer.surrogateTerms(
            logPolicy: logPolicy,
            logOld: logOld,
            logReference: nil,
            advantage: 1.0,
            clipBounds: GRPOClipBounds(low: 0.2, high: 0.28),
            betaKL: 0.0
        )
        eval(asym.unreducedLoss, asym.klPerToken)
        let losses = asym.unreducedLoss.asArray(Float.self)
        #expect(Swift.abs(losses[0] - Float(-1.25)) < 1e-5)
        #expect(Swift.abs(losses[1] - Float(-1.28)) < 1e-5)
        #expect(asym.klPerToken.asArray(Float.self) == [0.0, 0.0])

        let shortSeq = MLXArray([Float(1.0), 1.0])
        let longSeq = MLXArray([Float(3.0), 3.0, 3.0, 3.0, 3.0, 3.0])
        let terms = [(loss: shortSeq, kl: MLXArray([Float(0), 0]), count: 2), (loss: longSeq, kl: MLXArray([Float(0), 0, 0, 0, 0, 0]), count: 6)]
        let seqOut = GRPOTrainer.aggregateGroupObjective(terms: terms, lossType: .grpo, clipped: [], trackClip: false)
        let tokOut = GRPOTrainer.aggregateGroupObjective(terms: terms, lossType: .dapo, clipped: [], trackClip: false)
        eval(seqOut[0], tokOut[0])
        #expect(Swift.abs(seqOut[0].item(Float.self) - Float(2.0)) < 1e-5)
        #expect(Swift.abs(tokOut[0].item(Float.self) - Float(2.5)) < 1e-5)
    }

    @Test("Dynamic sampling retries zero-variance groups until mixed rewards appear and stops on maxDynamicResampleAttempts")
    func dynamicSamplingRetriesZeroVariance() async throws {
        let container = try TinyModel.container(.qwen3)
        let (firstAttemptResamples, disabledResamples, noMixRewards, exhaustedResamples) = try await container.performEvaluating(nonSendable: ()) { context, _ in
            let stops = MLXInferenceEngine.stopTokenIds(context)
            let task = TrainingTask(prompt: "2 + 2?", answer: "4")
            let promptIds = try MLXInferenceEngine.labPrompt(task.prompt, context)
            let slot = GRPOTaskSlot(task: task, promptIds: promptIds, round: 0, taskIndex: 0)

            var offCfg = GRPOConfig.dapo(groupSize: 2, rounds: 1, maxTokens: 4, overlongCacheLength: 0, seed: 11)
            offCfg.dynamicSampling = false
            offCfg.temperature = 0.8
            var calls = 0
            let offOut = try GRPOTrainer.resolveGroupRollouts(slot, config: offCfg, stops: stops, context: context) { _, _ in
                calls += 1
                return calls <= 2 ? 0.0 : Float(calls % 2)
            }

            var onCfg = offCfg
            onCfg.dynamicSampling = true
            onCfg.maxDynamicResampleAttempts = 2
            var onCalls = 0
            let onOut = try GRPOTrainer.resolveGroupRollouts(slot, config: onCfg, stops: stops, context: context) { _, _ in
                onCalls += 1
                return onCalls <= 2 ? 0.0 : (onCalls == 3 ? 1.0 : 0.0)
            }

            var capCfg = onCfg
            capCfg.maxDynamicResampleAttempts = 1
            let capOut = try GRPOTrainer.resolveGroupRollouts(slot, config: capCfg, stops: stops, context: context) { _, _ in 0.0 }
            return (onOut.resamples, offOut.resamples, offOut.rewards, capOut.resamples)
        }
        #expect(disabledResamples == 0 && !GRPOAdvantage.hasNonZeroVariance(rewards: noMixRewards))
        #expect(firstAttemptResamples == 1)
        #expect(exhaustedResamples == 1)
    }

    @Test("End-to-end DAPO on TinyModel Qwen3 runs token-level loss, Clip-Higher, dynamic sampling, zero KL, overlong shaping, and bit-identical base restore")
    func endToEndDAPOTrainingAndParity() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "dapo-e2e-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let outDir = scratch.appending(component: "dapo-adapter")

        let container = try TinyModel.container(.qwen3)
        let beforeBits = await Self.parameterBits(container)
        var config = GRPOConfig.dapo(groupSize: 4, rounds: 2, maxTokens: 6, learningRate: 1e-3, overlongCacheLength: 2, seed: 1075)
        config.temperature = 0.8
        config.rank = 4
        config.layers = [2, 3]
        config.stabilityTelemetryEvery = 1
        config.gate = GateRequest(heldOut: ["Hello."], maxKL: 50.0, maxPerplexityRise: 50.0)
        let tasks = TrainingTask.arithmetic(count: 3, seed: 19)

        let report = try await container.performEvaluating(nonSendable: ()) { [config, tasks] context, _ in
            var seenIndex = 0
            return try GRPOTrainer.train(tasks: tasks, config: config, directory: outDir, family: nil, context: context) { _, output in
                seenIndex += 1
                let hash = output.unicodeScalars.reduce(seenIndex) { ($0 &* 31) &+ Int($1.value) }
                return (hash & 1) == 0 ? 1.0 : 0.0
            }
        }
        #expect(!report.losses.isEmpty && report.losses.allSatisfy { $0.isFinite })
        #expect(report.updatesApplied == report.losses.count * config.ppoEpochs && report.updatesApplied >= 2)
        #expect(report.meanKL == 0.0)
        #expect(report.stabilitySummary != nil)
        #expect(await Self.parameterBits(container) == beforeBits)

        let loaded = try LoRAContainer.from(directory: outDir)
        let loraBMax = loaded.parameters.flattened()
            .filter { $0.0.hasSuffix(".lora_b") }
            .map { MLX.abs($0.1).max().item(Float.self) }
            .max() ?? 0
        #expect(loraBMax > 0)
        try loaded.load(into: try TinyModel.make(.qwen3))
    }
}
