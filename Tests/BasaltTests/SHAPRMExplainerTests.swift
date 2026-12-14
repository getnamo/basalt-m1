import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

private struct StubConceptScoringHead: RewardSHAPScoringHead {
    let expectedInputDim: Int

    func score(hidden: MLXArray) throws(BasaltError) -> RewardSHAPHeadOutput {
        let vec = hidden.asType(.float32)
        eval(vec)
        let values = vec.asArray(Float.self)
        let sum = values.prefix(4).reduce(0.0) { $0 + Double($1) }
        let concepts = [
            RewardConceptContribution(featureIndex: 12, activation: 0.9, weight: 0.5, contribution: 0.45, label: "helpfulness"),
            RewardConceptContribution(featureIndex: 3, activation: 1.2, weight: -0.8, contribution: -0.96, label: "verbosity"),
            RewardConceptContribution(featureIndex: 7, activation: 0.4, weight: 0.5, contribution: 0.20, label: "clarity"),
        ]
        return RewardSHAPHeadOutput(score: sum, conceptContributions: concepts)
    }
}

@Suite("SHAPRMExplainer E2E on TinyModel (.qwen3, .gemma4, .raon1Mini) with ScalarProjectionHead, SARM seam, and implicit DPO (#1179)", .serialized)
struct SHAPRMExplainerTests {
    private static func makeSavedScalarHead(hiddenDim: Int, in dir: URL) throws -> URL {
        let head = withRandomState(MLXRandom.RandomState(seed: 1179)) {
            ScalarProjectionHead(inputDim: hiddenDim, hiddenDim: 16)
        }
        try head.save(to: dir, prefix: "reward_head")
        return dir
    }

    @Test("ScalarProjectionHead E2E works across TinyModel .qwen3, .gemma4, and .raon1Mini with exact, paired_kernel, odd_shap, and faith_shap")
    func scalarHeadEndToEndAcrossFamilies() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "shap-rm-head-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }

        let families: [TinyModel.Family] = [.qwen3, .gemma4, .raon1Mini]
        for family in families {
            let container = try TinyModel.container(family)
            let headDir = scratch.appending(component: family.rawValue)
            let hiddenDim: Int = try await container.perform { context in
                let (_, dim) = try ForwardHiddenExtractor.validateSupport(model: context.model, prefix: "test")
                return dim
            }
            _ = try Self.makeSavedScalarHead(hiddenDim: hiddenDim, in: headDir)

            let estimators: [RewardSHAPEstimator] = family == .qwen3
                ? [.exact, .pairedKernel, .oddSHAP, .faithSHAP]
                : [.pairedKernel, .faithSHAP]

            for estimator in estimators {
                var request = RewardSHAPRequest(
                    prompt: "User: Explain gravity.\nAssistant: Gravity pulls mass.",
                    response: "It curves spacetime. Planets orbit stars.",
                    source: .rewardHead,
                    headPath: headDir.path,
                    granularity: family == .gemma4 ? .turn : .sentence,
                    estimator: estimator
                )
                request.samples = 16
                request.batchSize = 2
                request.baseline = family == .raon1Mini ? .pad : .neutral

                let finalRequest = request
                let report = try await container.perform { context in
                    try SHAPRMExplainer.run(finalRequest, context: context)
                }
                #expect(report.source == .rewardHead)
                #expect(report.estimator == estimator)
                #expect(report.baselineReward.isFinite && report.fullReward.isFinite)
                #expect(report.efficiencyError < 1e-5)
                #expect(report.evaluatedCoalitions >= 2)
                #expect(report.tokenSequenceLength > 0)
                #expect(!report.segments.isEmpty)
                #expect(report.segments.allSatisfy { $0.shapleyValue.isFinite && $0.tokenEnd > $0.tokenStart })
                if estimator == .faithSHAP && report.segments.count >= 2 {
                    #expect(!report.interactions.isEmpty)
                    #expect(report.interactions.allSatisfy { $0.interactionValue.isFinite })
                }
            }
        }
    }

    @Test("RewardSHAPHeadLoader enforces O_NOFOLLOW + fstat(S_IFREG) and SARMHeadLoaderSeam fails closed while injected SARM head reports sorted concepts")
    func headLoaderSecurityAndSARMSeam() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "shap-rm-sec-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let realDir = scratch.appending(component: "real")
        _ = try Self.makeSavedScalarHead(hiddenDim: 64, in: realDir)

        let symlinkDir = scratch.appending(component: "link-dir")
        try FileManager.default.createSymbolicLink(at: symlinkDir, withDestinationURL: realDir)
        #expect(throws: BasaltError.self) {
            _ = try RewardSHAPHeadLoader.loadScalarProjectionHead(from: symlinkDir.path, expectedHiddenDim: 64)
        }

        let badWeightsDir = scratch.appending(component: "link-weights")
        try FileManager.default.createDirectory(at: badWeightsDir, withIntermediateDirectories: true)
        try FileManager.default.copyItem(
            at: realDir.appending(component: "reward_head_config.json"),
            to: badWeightsDir.appending(component: "reward_head_config.json")
        )
        try FileManager.default.createSymbolicLink(
            at: badWeightsDir.appending(component: "reward_head.safetensors"),
            withDestinationURL: realDir.appending(component: "reward_head.safetensors")
        )
        #expect(throws: BasaltError.self) {
            _ = try RewardSHAPHeadLoader.loadScalarProjectionHead(from: badWeightsDir.path, expectedHiddenDim: 64)
        }

        #expect(throws: BasaltError.self) {
            _ = try RewardSHAPHeadLoader.loadScalarProjectionHead(from: realDir.path, expectedHiddenDim: 128)
        }

        #expect(throws: BasaltError.self) {
            _ = try SARMHeadLoaderSeam.load(from: realDir.path, expectedHiddenDim: 64)
        }

        let sarmDir = scratch.appending(component: "sarm-real")
        let sarmHead = withRandomState(MLXRandom.RandomState(seed: 1178)) {
            SARMRewardHead(config: SARMConfig(inputDim: 64, saeDim: 128, sparsityMode: .topK(8)))
        }
        try sarmHead.save(to: sarmDir, prefix: "sarm_head")
        let loadedSARM = try SARMHeadLoaderSeam.load(from: sarmDir.path, expectedHiddenDim: 64)
        #expect(loadedSARM.expectedInputDim == 64)
        #expect(throws: BasaltError.self) {
            _ = try SARMHeadLoaderSeam.load(from: sarmDir.path, expectedHiddenDim: 128)
        }

        let container = try TinyModel.container(.qwen3)
        var sarmRequest = RewardSHAPRequest(
            prompt: "User: Hi.",
            response: "Hello there. Nice day.",
            source: .sarmHead,
            headPath: sarmDir.path,
            granularity: .sentence,
            estimator: .exact
        )
        sarmRequest.topK = 4
        let finalSarmRequest = sarmRequest
        let realSarmReport = try await container.perform { context in
            try SHAPRMExplainer.run(finalSarmRequest, context: context)
        }
        let realConcepts = try #require(realSarmReport.topConcepts)
        #expect(!realConcepts.isEmpty && realConcepts.count <= 4)
        #expect(realSarmReport.efficiencyError < 1e-5)

        let injectedReport = try await container.perform { context in
            try SHAPRMExplainer.run(finalSarmRequest, context: context, injectedHead: StubConceptScoringHead(expectedInputDim: 64))
        }
        let concepts = try #require(injectedReport.topConcepts)
        #expect(concepts.count == 4 || concepts.count == 3)
        #expect(concepts[0].featureIndex == 3 && concepts[1].featureIndex == 12)
    }

    @Test("Implicit DPO works on .qwen3, .gemma4, and .raon1Mini, produces non-zero attribution with active LoRA, and restores weights")
    func implicitDPOAndLoRARestoration() async throws {
        for family in [TinyModel.Family.qwen3, .gemma4, .raon1Mini] {
            let engine = try await TinyModel.engine(family)
            var request = RewardSHAPRequest(
                prompt: "User: Summarize this.",
                response: "First point. Second point.",
                source: .implicitDPO,
                granularity: .sentence,
                estimator: .exact
            )
            request.baseline = .mask
            request.batchSize = 2
            let report = try await engine.runRewardSHAP(request)
            #expect(report.source == .implicitDPO)
            #expect(report.efficiencyError < 1e-6)
            #expect(report.segments.allSatisfy { $0.shapleyValue.isFinite })
        }

        let container = try TinyModel.container(.qwen3)
        let (report, loraEnabledAfter, paramDiff) = try await container.perform { context -> (RewardSHAPReport, Bool, Float) in
            let lora = try LoRAContainer.from(
                model: context.model,
                configuration: LoRAConfiguration(numLayers: 2, fineTuneType: .lora, loraParameters: .init(rank: 2, scale: 8.0))
            )
            let nonZeroB = lora.parameters.flattened().map { key, arr -> (String, MLXArray) in
                key.hasSuffix("lora_b") ? (key, MLXArray.ones(arr.shape, dtype: arr.dtype) * Float(0.25)) : (key, arr)
            }
            context.model.update(parameters: .unflattened(nonZeroB))
            eval(context.model)
            let before = context.model.trainableParameters().flattened().map { ($0.0, ($0.1 + Float(0))) }
            eval(before.map(\.1))

            var request = RewardSHAPRequest(
                prompt: "User: Hello world.",
                response: "Good answer. Extra detail.",
                source: .implicitDPO,
                granularity: .sentence,
                estimator: .pairedKernel
            )
            request.samples = 8
            request.dpoBeta = 0.5
            let report = try SHAPRMExplainer.run(request, context: context)

            let afterMap = Dictionary(uniqueKeysWithValues: context.model.trainableParameters().flattened())
            var maxDiff: Float = 0
            for (key, orig) in before {
                if let now = afterMap[key] {
                    let d = abs(now - orig).max()
                    eval(d)
                    maxDiff = max(maxDiff, d.item(Float.self))
                }
            }
            let allEnabled = context.model.namedModules().compactMap { $0.1 as? LoRALayer }.allSatisfy(\.loraEnabled)
            return (report, allEnabled, maxDiff)
        }
        #expect(loraEnabledAfter)
        #expect(paramDiff < 1e-6)
        #expect(abs(report.fullReward) > 1e-6)
        #expect(report.efficiencyError < 1e-5)
    }

    @Test("MLXInferenceEngine.runRewardSHAP fails closed when no model is loaded")
    func unloadedEngineFailsClosed() async throws {
        let engine = MLXInferenceEngine(.standard)
        let request = RewardSHAPRequest(prompt: "hi", response: "hello")
        await #expect(throws: BasaltError.self) {
            _ = try await engine.runRewardSHAP(request)
        }
    }
}

extension SHAPRMExplainerTests {
    @Test("RewardSHAPHeadLoader validates ScalarProjectionConfig.hiddenDim and SARMConfig bounds before allocation")
    func headConfigBoundsCheckedBeforeAllocation() throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "shap-rm-bounds-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)

        for (name, hiddenDim) in [("zero", 0), ("negative", -8), ("oversized", SARMConfig.maxSAEDim + 1)] {
            let dir = scratch.appending(component: "scalar-\(name)")
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            let configData = try JSONEncoder().encode(ScalarProjectionConfig(inputDim: 64, hiddenDim: hiddenDim))
            try configData.write(to: dir.appending(component: "reward_head_config.json"))
            try Data([0]).write(to: dir.appending(component: "reward_head.safetensors"))
            #expect(throws: BasaltError.self) {
                _ = try RewardSHAPHeadLoader.loadScalarProjectionHead(from: dir.path, expectedHiddenDim: 64)
            }
        }

        let sarmOversizedDir = scratch.appending(component: "sarm-oversized")
        try FileManager.default.createDirectory(at: sarmOversizedDir, withIntermediateDirectories: true)
        let sarmBadData = try JSONEncoder().encode(SARMConfig(inputDim: 64, saeDim: SARMConfig.maxSAEDim + 1, sparsityMode: .topK(8)))
        try sarmBadData.write(to: sarmOversizedDir.appending(component: "sarm_config.json"))
        try Data([0]).write(to: sarmOversizedDir.appending(component: "sarm_head.safetensors"))
        #expect(throws: BasaltError.self) {
            _ = try SARMHeadLoaderSeam.load(from: sarmOversizedDir.path, expectedHiddenDim: 64)
        }
    }

    @Test("SARMRewardHead preserves topK > 16 concepts and matches batched coalition scores with per-row attribution")
    func sarmTopKAbove16AndBatchedScores() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "shap-rm-topk24-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let sarmDir = scratch.appending(component: "sarm-top32")
        let sarmHead = withRandomState(MLXRandom.RandomState(seed: 1180)) {
            SARMRewardHead(config: SARMConfig(inputDim: 64, saeDim: 128, sparsityMode: .topK(32)))
        }
        try sarmHead.save(to: sarmDir, prefix: "sarm_head")

        let probeBatch = withRandomState(MLXRandom.RandomState(seed: 1181)) {
            MLXRandom.normal([3, 64]).asType(.float32)
        }
        let batchOutputs = try sarmHead.scoreBatch(hidden: probeBatch, topK: 24, extractConcepts: false)
        #expect(batchOutputs.count == 3)
        #expect(batchOutputs.allSatisfy { $0.conceptContributions == nil })
        for idx in 0 ..< 3 {
            let single = try sarmHead.score(hidden: probeBatch[idx], topK: 24)
            #expect(abs(batchOutputs[idx].score - single.score) < 1e-5)
            #expect((single.conceptContributions?.count ?? 0) == 24)
        }

        let container = try TinyModel.container(.qwen3)
        var request = RewardSHAPRequest(
            prompt: "User: Explain gravity.",
            response: "It curves spacetime. Planets orbit stars.",
            source: .sarmHead,
            headPath: sarmDir.path,
            granularity: .sentence,
            estimator: .pairedKernel
        )
        request.samples = 8
        request.batchSize = 4
        request.topK = 24
        let finalRequest = request
        let report = try await container.perform { context in
            try SHAPRMExplainer.run(finalRequest, context: context)
        }
        let concepts = try #require(report.topConcepts)
        #expect(concepts.count == 24)
        #expect(report.efficiencyError < 1e-5)
    }
}
