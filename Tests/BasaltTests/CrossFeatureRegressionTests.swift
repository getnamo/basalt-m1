import ArgumentParser
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXOptimizers
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference

@Suite("Cross-Feature Gate C Regressions", .serialized)
struct CrossFeatureRegressionTests {
    @Test("QAD on Raon1 Nano runs in training mode without CustomKernel VJP crash")
    func raon1NanoQADTrainingMode() async throws {
        let container = try TinyModel.container(.raon1Nano)
        let rows = [DistillRow(tokens: [1, 2, 3, 4, 5, 6], promptCount: 2)]
        let examples = try await QATAdapterApplicator.collectQADExamples(rows: rows, teacherSpec: nil, studentContainer: container)
        #expect(examples.count == 1)

        let wasTrainingAfter: Bool = try await container.performEvaluating(nonSendable: ()) { context, _ in
            let root = context.model as Module
            root.train(false)
            let qat = QATTrainConfig(targetSpec: "affine:4:32", activationMode: .w4a16, qadEnabled: true)
            let cfg = try MLXInferenceEngine.attachConfiguredAdapter(to: root, layers: [0], method: .lora(rank: 4, scale: 8.0))
            defer { _ = PHMAdapterApplicator.revert(in: root) }
            _ = try QATAdapterApplicator.apply(to: root, config: qat, adapterScale: QATAdapterApplicator.scale(for: cfg))
            let opt = TrainingOptimizerFactory.make(options: TrainingOptimizerOptions(kind: .adamw), learningRate: 1e-4)
            let loss0 = try QATAdapterApplicator.qadDistillStep(examples, index: 0, optimizer: opt, model: context.model, qat: qat)
            let loss1 = try QATAdapterApplicator.qadDistillStep(examples, index: 0, optimizer: opt, model: context.model, qat: qat)
            #expect(loss0.isFinite && loss1.isFinite)
            return root.training
        }
        #expect(!wasTrainingAfter)
    }

    @Test("DoRA + QAT preserves finite gradients on zero-row weights and LFM3 conv layers")
    func doraQATZeroRowAndLFM3Finite() async throws {
        let rng = MLXRandom.RandomState(seed: 11)
        let denseW = MLXRandom.normal([32, 32], key: rng).asType(.bfloat16) * 0.1
        denseW[0] = MLXArray.zeros([32], dtype: .bfloat16)
        eval(denseW)
        let base = QuantizedLinear(weight: denseW, bias: nil, groupSize: 32, bits: 4, mode: .affine)
        let dora = try #require(DoRALinear.from(linear: base, rank: 4, scale: 8.0) as? QDoRALinear)
        let qatLayer = try #require(QATAdapterLinear(
            wrapping: dora, scale: 8.0, grid: QATGridSpec(kind: .affine, bits: 4, groupSize: 32)))
        let x = MLXRandom.normal([1, 4, 32], key: rng).asType(.bfloat16)
        eval(qatLayer, x)

        let vg = valueAndGrad(model: qatLayer) { mod, arrs in
            let y = mod(arrs[0])
            return [(y * y).mean()]
        }
        let (vals, grads) = vg(qatLayer, [x])
        eval(vals, grads)
        #expect(vals[0].item(Float.self).isFinite)
        for (_, g) in grads.flattened() {
            let finite = MLX.isFinite(g).all().item(Bool.self)
            #expect(finite)
        }

        let container = try TinyModel.container(.lfm3)
        let examples = try await QATAdapterApplicator.collectQADExamples(
            rows: [DistillRow(tokens: [1, 3, 5, 7, 9], promptCount: 2)],
            teacherSpec: nil,
            studentContainer: container)
        try await container.performEvaluating(nonSendable: ()) { context, _ in
            let root = context.model as Module
            quantize(model: root, groupSize: 32, bits: 4, mode: .affine) { _, mod in
                guard let lin = mod as? Linear, !(mod is Quantized) else { return false }
                return lin.shape.1.isMultiple(of: 32)
            }
            MLXInferenceEngine.settle(root)
            let qat = QATTrainConfig(targetSpec: "affine:4:32", qadEnabled: true)
            let cfg = try MLXInferenceEngine.attachConfiguredAdapter(to: root, layers: [0], method: .dora(rank: 4, scale: 8.0))
            defer { _ = PHMAdapterApplicator.revert(in: root) }
            _ = try QATAdapterApplicator.apply(to: root, config: qat, adapterScale: QATAdapterApplicator.scale(for: cfg))
            let opt = TrainingOptimizerFactory.make(options: TrainingOptimizerOptions(kind: .adamw), learningRate: 1e-4)
            let l0 = try QATAdapterApplicator.qadDistillStep(examples, index: 0, optimizer: opt, model: context.model, qat: qat)
            let l1 = try QATAdapterApplicator.qadDistillStep(examples, index: 0, optimizer: opt, model: context.model, qat: qat)
            #expect(l0.isFinite && l1.isFinite)
        }
    }

    @Test("IA3 default targets adapt LFM3 SwiGLU w2 projections")
    func ia3DefaultTargetsAdaptLFM3() throws {
        #expect(IA3Config.defaultTargets.contains("w2"))
        #expect(IA3Config.defaultTargets.contains("fc2"))
        let model = try TinyModel.make(.lfm3)
        quantize(model: model as Module, groupSize: 32, bits: 4, mode: .affine) { _, mod in
            guard let lin = mod as? Linear, !(mod is Quantized) else { return false }
            return lin.shape.1.isMultiple(of: 32)
        }
        MLXInferenceEngine.settle(model as Module)
        let applied = try IA3Applicator.apply(to: model as Module, config: IA3Config(), layers: [0])
        #expect(!applied.isEmpty)
        #expect(applied.contains { $0.hasSuffix(".feed_forward.w2") })
    }
}

extension CrossFeatureRegressionTests {
    @Test("Language-model-prefixed safetensors merge BitFit, WaveFT, and IA3 and reload via InjectedBiasLoader")
    func prefixedSafetensorsMergeAndInjectedBias() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "gatec-prefix-\(UUID().uuidString)")
        let denseDir = root.appending(component: "dense")
        let q4PrefixedDir = root.appending(component: "q4-prefixed")
        try FileManager.default.createDirectory(at: denseDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let model = try TinyModel.make(.qwen3Small)
        let flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let configJSON = TinyModel.Family.qwen3Small.config.replacingOccurrences(of: "{", with: "{\"model_type\": \"qwen3\", ")
        try save(arrays: flat, metadata: ["format": "mlx"], url: denseDir.appending(component: "model.safetensors"))
        try Data(configJSON.utf8).write(to: denseDir.appending(component: "config.json"))
        let q4RawDir = root.appending(component: "q4-raw")
        _ = try WeightConverter(precision: .affine(bits: 4, groupSize: 32)).run(source: denseDir, output: q4RawDir)

        try FileManager.default.createDirectory(at: q4PrefixedDir, withIntermediateDirectories: true)
        let q4Arrays = try loadArrays(url: q4RawDir.appending(component: "model.safetensors"))
        let prefixedArrays = Dictionary(uniqueKeysWithValues: q4Arrays.map { ("language_model.\($0.key)", $0.value) })
        try save(arrays: prefixedArrays, url: q4PrefixedDir.appending(component: "model.safetensors"))
        try Data(contentsOf: q4RawDir.appending(component: "config.json")).write(to: q4PrefixedDir.appending(component: "config.json"))

        try verifyBitFitPrefixedMerge(sourceDir: q4PrefixedDir, root: root)
        try verifyWaveFTAndIA3PrefixedMerge(sourceDir: q4PrefixedDir, root: root)

        let q4Model = try TinyModel.make(.qwen3Small)
        quantize(model: q4Model as Module, groupSize: 32, bits: 4, mode: .affine) { _, mod in
            guard let lin = mod as? Linear, !(mod is Quantized) else { return false }
            return lin.shape.1.isMultiple(of: 32)
        }
        try InjectedBiasLoader.installInjectedBiases(
            biasKeys: ["language_model.model.layers.0.mlp.down_proj.bias"],
            in: q4Model as Module)
        let q4Check = q4Model.leafModules().flattened().first { $0.0 == "model.layers.0.mlp.down_proj" }?.1
        #expect(q4Check is QuantizedLinear)

        let denseCheckModel = try TinyModel.make(.qwen3Small)
        try InjectedBiasLoader.installInjectedBiases(
            biasKeys: ["language_model.model.layers.0.mlp.down_proj.bias"],
            in: denseCheckModel as Module)
        let denseLeaf = denseCheckModel.leafModules().flattened().first { $0.0 == "model.layers.0.mlp.down_proj" }?.1 as? Linear
        #expect(denseLeaf?.bias != nil)
    }

    @Test("QAT compatibility refuses non-LoRA PEFT methods upfront and resolveDirectory respects refs/main")
    func qatRefusalAndRefsMainResolve() throws {
        #expect(AdapterMethod.lora(rank: 4).supportsQAT)
        #expect(AdapterMethod.dora(rank: 4).supportsQAT)
        #expect(!AdapterMethod.ia3().supportsQAT)
        #expect(!AdapterMethod.bitFit(BitFitConfig()).supportsQAT)
        #expect(!AdapterMethod.softPrompt(SoftPromptConfig()).supportsQAT)
        do {
            _ = try TrainSubcommand.parse(["org/m", "--dataset", "nemotron:code", "--qad", "--adapter-method", "ia3"])
            Issue.record("Expected ia3 + --qad to fail")
        } catch {
            #expect(String(describing: error).contains("ia3"))
        }
        do {
            _ = try TrainSubcommand.parse(["org/m", "--dataset", "nemotron:code", "--qad", "--adapter-method", "prompt-tuning"])
            Issue.record("Expected prompt-tuning + --qad to fail")
        } catch {
            #expect(String(describing: error).contains("prompt_tuning"))
        }
        #expect(throws: BasaltError.self) {
            try QATAdapterApplicator.validateCompatibility(method: .bitFit(BitFitConfig()), prefix: "train")
        }

        let hub = FileManager.default.temporaryDirectory.appending(path: "gatec-hub-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: hub) }
        let repo = hub.appending(path: "models--org--demo")
        let refs = repo.appending(component: "refs")
        let snapGood = repo.appending(path: "snapshots/aaaa1111")
        let snapStale = repo.appending(path: "snapshots/ffff9999")
        try FileManager.default.createDirectory(at: refs, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: snapGood, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: snapStale, withIntermediateDirectories: true)
        try Data("aaaa1111\n".utf8).write(to: refs.appending(component: "main"))
        try Data("{}".utf8).write(to: snapGood.appending(component: "config.json"))
        let resolved = try UniversalModelConverter.resolveDirectory("org/demo", cacheRoot: hub)
        #expect(resolved.lastPathComponent == "aaaa1111")
    }

    private func trainQuickSteps(_ model: any LanguageModel) {
        let mod = model as Module
        let opt = AdamW(learningRate: 2e-2)
        let prompt = MLXArray([Int32(2), 6, 11, 17, 25], [1, 5])
        let targets = MLXArray([Int32(6), 11, 17, 25, 3], [1, 5])
        let fn = valueAndGrad(model: mod) { _, arrays in
            [crossEntropy(logits: model(arrays[0], cache: nil).asType(.float32), targets: arrays[1], reduction: .mean)]
        }
        for _ in 0 ..< 2 {
            let (vals, grads) = fn(mod, [prompt, targets])
            opt.update(model: mod, gradients: grads)
            eval(mod, opt, vals)
        }
    }

    private func verifyBitFitPrefixedMerge(sourceDir: URL, root: URL) throws {
        let model = try TinyModel.make(.qwen3Small)
        let cfg = try MLXInferenceEngine.attachConfiguredAdapter(
            to: model as Module, layers: [0], method: .bitFit(BitFitConfig(mode: .injectMissing)))
        trainQuickSteps(model)
        let adapterDir = root.appending(component: "bf-adapter")
        try MLXInferenceEngine.saveConfiguredAdapter(cfg, model: model as Module, to: adapterDir)
        let mergedDir = root.appending(component: "bf-merged")
        _ = try WeightConverter(precision: .source, adapter: adapterDir).run(source: sourceDir, output: mergedDir)
        #expect(InjectedBiasLoader.hasInjectedBiases(in: mergedDir))
        let outTensors = try loadArrays(url: mergedDir.appending(component: "model.safetensors"))
        #expect(outTensors["language_model.model.layers.0.mlp.down_proj.bias"] != nil)
    }

    private func verifyWaveFTAndIA3PrefixedMerge(sourceDir: URL, root: URL) throws {
        let wModel = try TinyModel.make(.qwen3Small)
        let wCfg = try MLXInferenceEngine.attachConfiguredAdapter(
            to: wModel as Module, layers: [0], method: .sparse(SparseWeightConfig(kind: .waveft, sparsityCount: 8)))
        trainQuickSteps(wModel)
        let wDir = root.appending(component: "wave-adapter")
        try MLXInferenceEngine.saveConfiguredAdapter(wCfg, model: wModel as Module, to: wDir)
        let wMerged = root.appending(component: "wave-merged")
        _ = try WeightConverter(precision: .source, adapter: wDir).run(source: sourceDir, output: wMerged)

        let iModel = try TinyModel.make(.qwen3Small)
        let iCfg = try MLXInferenceEngine.attachConfiguredAdapter(
            to: iModel as Module, layers: [0], method: .ia3(IA3Config()))
        trainQuickSteps(iModel)
        let iDir = root.appending(component: "ia3-adapter")
        try MLXInferenceEngine.saveConfiguredAdapter(iCfg, model: iModel as Module, to: iDir)
        let iMerged = root.appending(component: "ia3-merged")
        _ = try WeightConverter(precision: .source, adapter: iDir).run(source: sourceDir, output: iMerged)
    }
}
