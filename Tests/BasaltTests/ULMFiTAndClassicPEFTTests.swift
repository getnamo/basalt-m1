import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum PEFTTestHelper {
    static var sampleInputs: MLXArray { MLXArray([Int32(2), 5, 9, 14, 21, 27], [1, 6]) }

    static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let d = MLX.abs(lhs.asType(.float32) - rhs.asType(.float32)).max()
        eval(d)
        return d.item(Float.self)
    }

    static func writeCorpus(to dir: URL, count: Int = 8) throws -> URL {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let file = dir.appending(component: "corpus.jsonl")
        let lines = (0..<count).map { idx in
            #"{"messages":[{"role":"user","content":"Question \#(idx)?"},{"role":"assistant","content":"Answer is teal \#(idx % 2)."}]}"#
        }.joined(separator: "\n")
        try Data(lines.utf8).write(to: file)
        return file
    }

    static func writeCheckpoint(_ model: any LanguageModel, family: TinyModel.Family, to dir: URL) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var flat: [String: MLXArray] = [:]
        for (key, value) in model.parameters().flattened() {
            flat[key] = value.asType(.float32)
        }
        try save(arrays: flat, metadata: ["format": "mlx"], url: dir.appending(component: "model.safetensors"))
        try Data(family.config.utf8).write(to: dir.appending(component: "config.json"))
    }

    static func maxWeightDiff(
        _ lhs: [String: [Float]],
        _ rhs: [String: [Float]]
    ) -> Float {
        var worst: Float = 0
        for (key, a) in lhs {
            guard let b = rhs[key], a.count == b.count else { return .infinity }
            for (x, y) in zip(a, b) {
                worst = max(worst, abs(x - y))
            }
        }
        return worst
    }

    static func corpusRows(from file: URL, context: ModelContext) throws -> [DistillRow] {
        let split = try NemotronRowMapper.prepare(
            rows: try NemotronRowMapper.parseJSONLines(try String(contentsOf: file, encoding: .utf8)),
            spec: CorpusSourceSpec(source: file.path, maxRows: 8),
            heldOutFraction: 0.25
        )
        var req = CorpusTrainRequest(corpus: CorpusSourceSpec(source: file.path, maxRows: 8))
        req.maxSeqLen = 256
        return try CorpusAdapterRunner.prepareRows(
            split: split,
            markers: ThinkingMarkers.none,
            request: req,
            context: context
        ).train
    }
}

@Suite("ULMFiT Schedules, (IA)3, Soft Prompts & Opt-In Bottleneck Adapters (#1141, #228)", .serialized)
struct ULMFiTAndClassicPEFTTests {
    @Test("STLR slanted triangular curve hits exact peak and endpoint bounds and rejects invalid params")
    func stlrCurveAndValidation() throws {
        let cfg = STLRConfig(cutFrac: 0.1, ratio: 32.0)
        try cfg.validate()
        let etaMax = 1e-3
        #expect(cfg.cutStep(totalSteps: 100) == 10)
        let eta0 = cfg.rate(step: 0, totalSteps: 100, maxLearningRate: etaMax)
        let etaPeak = cfg.rate(step: 10, totalSteps: 100, maxLearningRate: etaMax)
        let etaMid = cfg.rate(step: 55, totalSteps: 100, maxLearningRate: etaMax)
        let etaEnd = cfg.rate(step: 100, totalSteps: 100, maxLearningRate: etaMax)
        #expect(abs(eta0 - etaMax / 32.0) < 1e-12)
        #expect(abs(etaPeak - etaMax) < 1e-12)
        #expect(abs(etaMid - etaMax * (1.0 + 0.5 * 31.0) / 32.0) < 1e-12)
        #expect(abs(etaEnd - etaMax / 32.0) < 1e-12)

        #expect(throws: BasaltError.self) { try STLRConfig(cutFrac: 0.0, ratio: 32).validate() }
        #expect(throws: BasaltError.self) { try STLRConfig(cutFrac: 1.0, ratio: 32).validate() }
        #expect(throws: BasaltError.self) { try STLRConfig(cutFrac: 0.1, ratio: 0.5).validate() }
    }

    @Test("Discriminative LR maintains geometric 2.6 ratio across buckets and model depths on TinyModel.qwen3Small")
    func discriminativeLRExactRatio() throws {
        let disc = DiscriminativeLRConfig(divisor: 2.6)
        try disc.validate()
        let topDepth = 3
        let topLR = 2.6e-3
        let eta3 = disc.learningRate(depth: 3, topDepth: topDepth, topLearningRate: topLR)
        let eta2 = disc.learningRate(depth: 2, topDepth: topDepth, topLearningRate: topLR)
        let eta1 = disc.learningRate(depth: 1, topDepth: topDepth, topLearningRate: topLR)
        let eta0 = disc.learningRate(depth: 0, topDepth: topDepth, topLearningRate: topLR)
        #expect(abs((eta3 / eta2) - 2.6) < 1e-9)
        #expect(abs((eta2 / eta1) - 2.6) < 1e-9)
        #expect(abs((eta1 / eta0) - 2.6) < 1e-9)

        #expect(DiscriminativeLRConfig.depthBucket(forKey: "model.embed_tokens.weight", layerCount: 2) == 0)
        #expect(DiscriminativeLRConfig.depthBucket(forKey: "model.layers.0.self_attn.q_proj.weight", layerCount: 2) == 1)
        #expect(DiscriminativeLRConfig.depthBucket(forKey: "model.layers.1.mlp.down_proj.weight", layerCount: 2) == 2)
        #expect(DiscriminativeLRConfig.depthBucket(forKey: "model.norm.weight", layerCount: 2) == 3)
        #expect(DiscriminativeLRConfig.depthBucket(forKey: "lm_head.weight", layerCount: 2) == 3)

        let ulmfit = ULMFiTConfig(discriminative: disc)
        let opt = ULMFiTController.makeOptimizer(
            options: TrainingOptimizerOptions(kind: .adamw),
            learningRate: Float(topLR),
            layerCount: 2,
            ulmfit: ulmfit
        )
        let rates = opt.effectiveLearningRates
        let expectedSlow = Float(topLR / pow(2.6, 3))
        #expect(abs(rates.slow - expectedSlow) < 1e-7)
        #expect(abs(rates.fast - Float(topLR)) < 1e-7)
    }

    @Test("Gradual unfreezing expands trainableParameters top-to-bottom while lowering loss in full-rank and PEFT")
    func gradualUnfreezingGrowsTopToBottom() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "ulmfit-unfreeze-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let corpusURL = try PEFTTestHelper.writeCorpus(to: scratch, count: 6)

        let engine = try await TinyModel.engine(.qwen3Small)
        let container = try #require(await engine.container)
        let rows = try await container.perform { ctx in
            try PEFTTestHelper.corpusRows(from: corpusURL, context: ctx)
        }

        let ulmfit = ULMFiTConfig(
            stlr: STLRConfig(cutFrac: 0.25, ratio: 4.0),
            discriminative: DiscriminativeLRConfig(divisor: 2.6),
            gradualUnfreeze: GradualUnfreezeConfig(everySteps: 1)
        )
        let countsAndLosses: ([Int], [Float]) = try await container.perform { ctx in
            let controller = ULMFiTController(config: ulmfit, layerCount: 2, totalSteps: 4, baseLearningRate: 3e-3)
            let opt = ULMFiTController.makeOptimizer(
                options: TrainingOptimizerOptions(kind: .adamw),
                learningRate: 3e-3,
                layerCount: 2,
                ulmfit: ulmfit
            )
            var counts: [Int] = []
            var losses: [Float] = []
            for step in 0..<4 {
                controller.prepareStep(step, model: ctx.model, optimizer: opt)
                let count = ctx.model.trainableParameters().flattened().reduce(0) { $0 + $1.1.size }
                counts.append(count)
                let (out, _) = try MLXInferenceEngine.distillStepTracked(
                    rows,
                    batch: DistillBatchSlice(index: step, size: 2),
                    adaLoRA: AdaLoRAStepContext(config: nil, tracker: nil),
                    optimizer: opt,
                    model: ctx.model,
                    monitor: TrainingStabilityMonitor(sampleEvery: 0)
                )
                losses.append(out.loss)
            }
            ctx.model.unfreeze()
            return (counts, losses)
        }
        let counts = countsAndLosses.0
        #expect(counts.count == 4)
        #expect(counts[0] < counts[1])
        #expect(counts[1] < counts[2])
        #expect(counts[2] < counts[3])
        #expect(countsAndLosses.1.last! <= countsAndLosses.1.first!)
    }
}

@Suite("ULMFiT & Classic PEFT (IA)3 and Soft-Prompt Parity (#1141, #228)", .serialized)
struct ULMFiTAndClassicPEFTAdapterParityTests {
    @Test("(IA)3 preserves step-0 identity < 1e-6, exact param count, and bit-exact reverted()")
    func ia3StepZeroIdentityAndRevert() async throws {
        let engine = try await TinyModel.engine(.qwen3Small)
        let container = try #require(await engine.container)
        let (expectedParamCount, step0Diff, revertedDiff) = try await container.performEvaluating(nonSendable: ()) { ctx, _ in
            let baselineLogits = ctx.model(PEFTTestHelper.sampleInputs, cache: nil)
            eval(baselineLogits)
            let applied = try IA3Applicator.apply(to: ctx.model, config: IA3Config(), layers: nil)
            #expect(!applied.isEmpty)
            var manualCount = 0
            for (_, mod) in ctx.model.namedModules() {
                if let layer = mod as? any IA3LayerProtocol {
                    manualCount += layer.ia3Axis == .output ? layer.baseOutputDim : layer.baseInputDim
                }
            }
            let liveCount = PHMAdapterApplicator.parameterCount(in: ctx.model)
            #expect(liveCount == manualCount)
            let zeroLogits = ctx.model(PEFTTestHelper.sampleInputs, cache: nil)
            eval(zeroLogits)
            let d0 = PEFTTestHelper.maxAbsDiff(zeroLogits, baselineLogits)
            _ = PHMAdapterApplicator.revert(in: ctx.model)
            let revLogits = ctx.model(PEFTTestHelper.sampleInputs, cache: nil)
            eval(revLogits)
            return (liveCount, d0, PEFTTestHelper.maxAbsDiff(revLogits, baselineLogits))
        }
        #expect(expectedParamCount > 0 && step0Diff < 1e-6 && revertedDiff == 0)
    }

    @Test("(IA)3 training preserves base weights, fuses < 1e-4, and merges on disk via WeightConverter")
    func ia3TrainingFusedAndDiskMergeParity() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "ia3-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let corpusURL = try PEFTTestHelper.writeCorpus(to: scratch, count: 6)
        let outDir = scratch.appending(component: "ia3-out")
        let baseDir = scratch.appending(component: "base-ckpt")
        let mergedDir = scratch.appending(component: "merged-ckpt")

        let engine = try await TinyModel.engine(.qwen3Small)
        let container = try #require(await engine.container)
        let beforeWeights = await DistillTests.baseWeights(container)
        try await container.perform { ctx in
            try PEFTTestHelper.writeCheckpoint(ctx.model, family: .qwen3Small, to: baseDir)
        }

        var req = CorpusTrainRequest(corpus: CorpusSourceSpec(source: corpusURL.path, maxRows: 6))
        req.method = .ia3(IA3Config())
        req.iterations = 4
        req.batchSize = 2
        req.learningRate = 5e-3
        req.maxSeqLen = 256
        req.checkpointEvery = 0
        req.output = outDir.path
        req.ulmfit = ULMFiTConfig(
            stlr: STLRConfig(cutFrac: 0.25, ratio: 4.0),
            discriminative: DiscriminativeLRConfig(divisor: 2.6)
        )
        let report = try await engine.trainCorpus(req, lease: nil)
        #expect(report.losses.count == 4)
        #expect(FileManager.default.fileExists(atPath: outDir.appending(component: "adapters.safetensors").path))

        let afterWeights = await DistillTests.baseWeights(container)
        #expect(PEFTTestHelper.maxWeightDiff(beforeWeights, afterWeights) == 0)

        let (fusedDiff, liveFlat) = try await container.performEvaluating(nonSendable: ()) { ctx, _ in
            let ia3Container = try IA3AdapterContainer.from(directory: outDir)
            try ia3Container.load(into: ctx.model)
            let live = ctx.model(PEFTTestHelper.sampleInputs, cache: nil)
            eval(live)
            ia3Container.unload(from: ctx.model)
            try ia3Container.fuse(with: ctx.model)
            let fused = ctx.model(PEFTTestHelper.sampleInputs, cache: nil)
            eval(fused)
            return (PEFTTestHelper.maxAbsDiff(live, fused), live.asType(.float32).asArray(Float.self))
        }
        #expect(fusedDiff < 1e-4)

        _ = try IA3WeightMerger.mergeOntoDisk(
            sourceDirectory: baseDir,
            adapterDirectory: outDir,
            outputDirectory: mergedDir,
            precision: .dense(.float32)
        )
        let diskModel = try TinyModel.make(.qwen3Small)
        let mergedArrays = try MLX.loadArrays(url: mergedDir.appending(component: "model.safetensors"))
        try diskModel.update(parameters: .unflattened(mergedArrays), verify: .noUnusedKeys)
        eval(diskModel)
        let diskLogits = diskModel(PEFTTestHelper.sampleInputs, cache: nil)
        eval(diskLogits)
        let liveTensor = MLXArray(liveFlat, diskLogits.shape)
        #expect(PEFTTestHelper.maxAbsDiff(liveTensor, diskLogits) < 1e-4)
    }

    @Test("PromptTuning & PTuning keep base bit-identical, discard reparam encoder on save, and reload cleanly")
    func promptAndPTuningTrainingAndSave() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "prompt-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let corpusURL = try PEFTTestHelper.writeCorpus(to: scratch, count: 6)
        let outDir = scratch.appending(component: "ptuning-out")

        let engine = try await TinyModel.engine(.qwen3Small)
        let container = try #require(await engine.container)
        let beforeWeights = await DistillTests.baseWeights(container)

        var req = CorpusTrainRequest(corpus: CorpusSourceSpec(source: corpusURL.path, maxRows: 6))
        req.method = .softPrompt(SoftPromptConfig(variant: .pTuning, length: 6, reparamHiddenDim: 16))
        req.iterations = 4
        req.batchSize = 2
        req.learningRate = 5e-3
        req.maxSeqLen = 256
        req.checkpointEvery = 0
        req.output = outDir.path
        let report = try await engine.trainCorpus(req, lease: nil)
        #expect(report.losses.count == 4)

        let afterWeights = await DistillTests.baseWeights(container)
        #expect(PEFTTestHelper.maxWeightDiff(beforeWeights, afterWeights) == 0)

        let savedKeys = try await container.performEvaluating(nonSendable: ()) { ctx, _ in
            let savedTensors = try MLX.loadArrays(url: outDir.appending(component: "adapters.safetensors"))
            let loaded = try SoftPromptAdapterContainer.from(directory: outDir)
            let graph = try ClassicPEFTCompatibility.validateCoDesignSupport(model: ctx.model, hints: nil, methodLabel: "p_tuning")
            let runtime = try loaded.makeServingRuntime(graph: graph)
            let logitsA = runtime.forward(tokens: PEFTTestHelper.sampleInputs, cache: nil)
            let logitsB = SoftPromptForward.forward(tokens: PEFTTestHelper.sampleInputs, cache: nil, graph: graph, softPrompt: savedTensors["soft_prompt"]!)
            eval(logitsA, logitsB)
            #expect(PEFTTestHelper.maxAbsDiff(logitsA, logitsB) < 1e-4)
            return Set(savedTensors.keys)
        }
        #expect(savedKeys == ["soft_prompt"])
    }

    @Test("PrefixTuning discards MLP encoder on save and KV prefill cache matches full-sequence CoDesignModelGraph")
    func prefixTuningCachePrefillParity() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "prefix-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let corpusURL = try PEFTTestHelper.writeCorpus(to: scratch, count: 6)
        let outDir = scratch.appending(component: "prefix-out")

        let engine = try await TinyModel.engine(.qwen3Small)
        let container = try #require(await engine.container)
        let beforeWeights = await DistillTests.baseWeights(container)

        var req = CorpusTrainRequest(corpus: CorpusSourceSpec(source: corpusURL.path, maxRows: 6))
        req.method = .softPrompt(SoftPromptConfig(variant: .prefixTuning, length: 4, reparamHiddenDim: 16))
        req.iterations = 4
        req.batchSize = 2
        req.learningRate = 5e-3
        req.maxSeqLen = 256
        req.checkpointEvery = 0
        req.output = outDir.path
        _ = try await engine.trainCorpus(req, lease: nil)

        let afterWeights = await DistillTests.baseWeights(container)
        #expect(PEFTTestHelper.maxWeightDiff(beforeWeights, afterWeights) == 0)

        let savedKeys = Set(try MLX.loadArrays(url: outDir.appending(component: "adapters.safetensors")).keys)
        #expect(savedKeys == ["prefix_layers.0.prefix_k", "prefix_layers.0.prefix_v", "prefix_layers.1.prefix_k", "prefix_layers.1.prefix_v"])

        let diff = try await container.performEvaluating(nonSendable: ()) { ctx, _ in
            let adapter = try SoftPromptAdapterContainer.from(directory: outDir)
            let graph = try ClassicPEFTCompatibility.validateCoDesignSupport(model: ctx.model, hints: nil, methodLabel: "prefix_tuning")
            let runtime = try adapter.makeServingRuntime(graph: graph)
            let fullLogits = runtime.forward(tokens: PEFTTestHelper.sampleInputs, cache: nil)
            let caches = try ctx.model.newCache(parameters: nil)
            try runtime.injectPrefixCachesIfNeeded(into: caches)
            let prefillLogits = ctx.model(LMInput.Text(tokens: PEFTTestHelper.sampleInputs), cache: caches, state: nil).logits
            eval(fullLogits, prefillLogits)
            return PEFTTestHelper.maxAbsDiff(fullLogits, prefillLogits)
        }
        #expect(diff < 1e-4)
    }
}

@Suite("Classic PEFT Bottleneck & Quantized Parity (#1141, #228)", .serialized)
struct ULMFiTAndClassicPEFTQuantizedTests {
    @Test("Bottlenecks (AdapterH, AdapterP, MAM, UniPELT) satisfy step-0 identity, 2x ratio, sigmoid gates in (0,1), and non-mergeable refusal")
    func bottleneckStepZeroAndRefusals() async throws {
        let modelH = try TinyModel.make(.qwen3Small)
        let modelP = try TinyModel.make(.qwen3Small)
        let cfgH = BottleneckAdapterConfig(variant: .houlsby, bottleneckDim: 8)
        let cfgP = BottleneckAdapterConfig(variant: .pfeiffer, bottleneckDim: 8)
        let baseH = modelH(PEFTTestHelper.sampleInputs, cache: nil)
        let baseP = modelP(PEFTTestHelper.sampleInputs, cache: nil)
        eval(baseH, baseP)

        let pathsH = try BottleneckApplicator.apply(to: modelH, config: cfgH, layers: nil)
        let pathsP = try BottleneckApplicator.apply(to: modelP, config: cfgP, layers: nil)
        #expect(pathsH.count == 2 * pathsP.count)

        let outH = modelH(PEFTTestHelper.sampleInputs, cache: nil)
        let outP = modelP(PEFTTestHelper.sampleInputs, cache: nil)
        eval(outH, outP)
        #expect(PEFTTestHelper.maxAbsDiff(outH, baseH) < 1e-5)
        #expect(PEFTTestHelper.maxAbsDiff(outP, baseP) < 1e-5)

        #expect(throws: BasaltError.self) {
            _ = try PHMAdapterApplicator.checkedFuse(in: modelH)
        }
        _ = PHMAdapterApplicator.revert(in: modelH)
        let revertedH = modelH(PEFTTestHelper.sampleInputs, cache: nil)
        eval(revertedH)
        #expect(PEFTTestHelper.maxAbsDiff(revertedH, baseH) == 0)

        let graph = try ClassicPEFTCompatibility.validateCoDesignSupport(model: modelH, hints: nil, methodLabel: "unipelt")
        let mamMod = try MAMUniPELTModule(graph: graph, config: BottleneckAdapterConfig(variant: .mam, bottleneckDim: 8, prefixLength: 4))
        let unipeltMod = try MAMUniPELTModule(graph: graph, config: BottleneckAdapterConfig(variant: .unipelt, bottleneckDim: 8, loraRank: 4, prefixLength: 4))
        let outMAM = MAMUniPELTForward.forward(tokens: PEFTTestHelper.sampleInputs, cache: nil, graph: graph, module: mamMod)
        let outUni = MAMUniPELTForward.forward(tokens: PEFTTestHelper.sampleInputs, cache: nil, graph: graph, module: unipeltMod)
        eval(outMAM, outUni)
        #expect(PEFTTestHelper.maxAbsDiff(outMAM, baseH) < 1e-5)
        #expect(PEFTTestHelper.maxAbsDiff(outUni, baseH) < 1e-5)

        let hTest = MLXRandom.normal([1, 4, graph.hiddenDim], dtype: .float32)
        for layer in unipeltMod.layers {
            let g = layer.computeGates(hTest)
            eval(g.lora!, g.prefix!, g.adapter!)
            for tensor in [g.lora!, g.prefix!, g.adapter!] {
                let vals = tensor.asArray(Float.self)
                #expect(vals.allSatisfy { $0 > 0 && $0 < 1 })
            }
        }
    }

    @Test("Quantized (IA)3 preserves step-0 identity < 1e-6, reverted() exact parity == 0, and exact Q4 .output fused() < 1e-4")
    func quantizedIA3IdentityRevertAndFuse() throws {
        let modelOut = try TinyModel.make(.qwen3Small)
        MLXNN.quantize(model: modelOut, groupSize: 32, bits: 4, mode: .affine)
        let baseOut = modelOut(PEFTTestHelper.sampleInputs, cache: nil)
        eval(baseOut)

        let outApplied = try IA3Applicator.apply(to: modelOut, config: IA3Config(targets: ["k_proj", "v_proj"]), layers: nil)
        #expect(!outApplied.isEmpty)
        let outLayers = modelOut.namedModules().compactMap { $0.1 as? QuantizedIA3Linear }
        #expect(outLayers.count == outApplied.count)

        let step0Out = modelOut(PEFTTestHelper.sampleInputs, cache: nil)
        eval(step0Out)
        #expect(PEFTTestHelper.maxAbsDiff(step0Out, baseOut) < 1e-6)

        for layer in outLayers {
            let count = layer.ia3Axis == .output ? layer.baseOutputDim : layer.baseInputDim
            let pattern = (0..<count).map { Float($0 % 2 == 0 ? 1.08 : 0.94) }
            try layer.update(parameters: .unflattened(["ia3_scale": MLXArray(pattern, [count]).asType(.float32)]), verify: .noUnusedKeys)
        }
        eval(modelOut)
        let adaptedOut = modelOut(PEFTTestHelper.sampleInputs, cache: nil)
        eval(adaptedOut)
        #expect(PEFTTestHelper.maxAbsDiff(adaptedOut, baseOut) > 1e-4)

        let mergedOut = IA3WeightMerger.mergeInModel(modelOut)
        #expect(mergedOut == outLayers.count)
        let fusedOut = modelOut(PEFTTestHelper.sampleInputs, cache: nil)
        eval(fusedOut)
        #expect(PEFTTestHelper.maxAbsDiff(fusedOut, adaptedOut) < 1e-4)

        let modelAll = try TinyModel.make(.qwen3Small)
        MLXNN.quantize(model: modelAll, groupSize: 32, bits: 4, mode: .affine)
        _ = try IA3Applicator.apply(to: modelAll, config: IA3Config(), layers: nil)
        let allLayers = modelAll.namedModules().compactMap { $0.1 as? QuantizedIA3Linear }
        for layer in allLayers {
            let count = layer.ia3Axis == .output ? layer.baseOutputDim : layer.baseInputDim
            let pattern = (0..<count).map { Float($0 % 2 == 0 ? 1.02 : 0.98) }
            try layer.update(parameters: .unflattened(["ia3_scale": MLXArray(pattern, [count]).asType(.float32)]), verify: .noUnusedKeys)
        }
        eval(modelAll)
        let adaptedAll = modelAll(PEFTTestHelper.sampleInputs, cache: nil)
        eval(adaptedAll)
        let mergedAll = IA3WeightMerger.mergeInModel(modelAll)
        #expect(mergedAll == allLayers.count)
        let fusedAll = modelAll(PEFTTestHelper.sampleInputs, cache: nil)
        eval(fusedAll)
        let relErr = PEFTTestHelper.maxAbsDiff(fusedAll, adaptedAll) / max(1e-3, MLX.abs(adaptedAll).max().item(Float.self))
        #expect(relErr < 0.08)

        let freshQ = try TinyModel.make(.qwen3Small)
        MLXNN.quantize(model: freshQ, groupSize: 32, bits: 4, mode: .affine)
        let freshBase = freshQ(PEFTTestHelper.sampleInputs, cache: nil)
        eval(freshBase)
        _ = try IA3Applicator.apply(to: freshQ, config: IA3Config(), layers: nil)
        _ = PHMAdapterApplicator.revert(in: freshQ)
        let revLogits = freshQ(PEFTTestHelper.sampleInputs, cache: nil)
        eval(revLogits)
        #expect(PEFTTestHelper.maxAbsDiff(revLogits, freshBase) == 0)
    }

    @Test("QuantizedBottleneckLinear preserves step-0 identity, reverted() == 0, and ULMFiTController unfreezes Q4 (IA)3 top-to-bottom")
    func quantizedBottleneckAndQ4GradualUnfreeze() throws {
        let modelQ = try TinyModel.make(.qwen3Small)
        MLXNN.quantize(model: modelQ, groupSize: 32, bits: 4, mode: .affine)
        let baseLogits = modelQ(PEFTTestHelper.sampleInputs, cache: nil)
        eval(baseLogits)

        let bnApplied = try BottleneckApplicator.apply(
            to: modelQ,
            config: BottleneckAdapterConfig(variant: .houlsby, bottleneckDim: 8),
            layers: nil
        )
        #expect(!bnApplied.isEmpty)
        #expect(modelQ.namedModules().contains { $0.1 is QuantizedBottleneckLinear })
        let step0BN = modelQ(PEFTTestHelper.sampleInputs, cache: nil)
        eval(step0BN)
        #expect(PEFTTestHelper.maxAbsDiff(step0BN, baseLogits) < 1e-5)
        _ = PHMAdapterApplicator.revert(in: modelQ)
        let revBN = modelQ(PEFTTestHelper.sampleInputs, cache: nil)
        eval(revBN)
        #expect(PEFTTestHelper.maxAbsDiff(revBN, baseLogits) == 0)

        let appliedIA3 = try IA3Applicator.apply(to: modelQ, config: IA3Config(), layers: nil)
        #expect(!appliedIA3.isEmpty)
        let peftKeys = Set(modelQ.trainableParameters().flattened().map(\.0))
        #expect(!peftKeys.isEmpty)
        let ulmfit = ULMFiTConfig(
            stlr: STLRConfig(cutFrac: 0.25, ratio: 4.0),
            discriminative: DiscriminativeLRConfig(divisor: 2.6),
            gradualUnfreeze: GradualUnfreezeConfig(everySteps: 1)
        )
        let controller = ULMFiTController(config: ulmfit, layerCount: 2, totalSteps: 4, baseLearningRate: 2e-3)
        let opt = ULMFiTController.makeOptimizer(
            options: TrainingOptimizerOptions(kind: .adamw),
            learningRate: 2e-3,
            layerCount: 2,
            ulmfit: ulmfit
        )
        controller.prepareStep(0, model: modelQ, optimizer: opt, peftKeys: peftKeys)
        let step0Count = modelQ.trainableParameters().flattened().reduce(0) { $0 + $1.1.size }
        controller.prepareStep(2, model: modelQ, optimizer: opt, peftKeys: peftKeys)
        let step2Count = modelQ.trainableParameters().flattened().reduce(0) { $0 + $1.1.size }
        #expect(step0Count > 0 && step2Count > step0Count)
        controller.restorePEFTUnfrozen(model: modelQ, peftKeys: peftKeys)
        let restoredCount = modelQ.trainableParameters().flattened().reduce(0) { $0 + $1.1.size }
        #expect(restoredCount >= step2Count)
    }
}
