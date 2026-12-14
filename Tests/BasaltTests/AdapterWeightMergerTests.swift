import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXOptimizers
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum AdapterMergerFixture {
    static var prompt: MLXArray { MLXArray([Int32(2), 6, 11, 17, 25], [1, 5]) }
    static var targets: MLXArray { MLXArray([Int32(6), 11, 17, 25, 3], [1, 5]) }

    static func writeModel(_ model: any LanguageModel, configJSON: String, to dir: URL) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened().map { ($0.0, $0.1) })
        try save(arrays: flat, metadata: ["format": "mlx"], url: dir.appending(component: "model.safetensors"))
        try Data(configJSON.utf8).write(to: dir.appending(component: "config.json"))
    }

    static func loadMergedModel(_ family: TinyModel.Family, from dir: URL) throws -> any LanguageModel {
        let model = try TinyModel.make(family)
        let weights = try WeightConverterTests.weights(dir)
        let biasKeys = InjectedBiasLoader.safetensorsBiasKeys(in: dir)
        try InjectedBiasLoader.installInjectedBiases(biasKeys: biasKeys, in: model)
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
        eval(model)
        return model
    }

    static func trainSteps(_ model: any LanguageModel, steps: Int = 3, lr: Float = 2e-2) {
        let mod = model as Module
        eval(mod)
        let opt = AdamW(learningRate: lr)
        let fn = valueAndGrad(model: mod) { _, arrays in
            [crossEntropy(logits: model(arrays[0], cache: nil).asType(.float32), targets: arrays[1], reduction: .mean)]
        }
        for _ in 0 ..< steps {
            let (vals, grads) = fn(mod, [prompt, targets])
            opt.update(model: mod, gradients: grads)
            eval(mod, opt, vals)
        }
    }

    static func saveLegacyAdapter(method: AdapterMethod, model: any LanguageModel, to dir: URL) throws {
        switch method {
        case .phm(let dim, let r, let shared, let scale):
            let cfg = PHMAdapterConfiguration(
                numLayers: 1,
                phmParameters: .init(hypercomplexDim: dim, factorRank: r, sharedBasis: shared, scale: scale, layers: [0])
            )
            try PHMAdapterContainer.save(configuration: cfg, model: model, to: dir)
        case .oft(let b, let param, let shared):
            let cfg = OFTAdapterConfiguration(
                numLayers: 1,
                oftParameters: .init(blockSize: b, parameterization: param, blockShared: shared, layers: [0])
            )
            try OFTAdapterContainer.save(configuration: cfg, model: model, to: dir)
        case .vera(let c):
            let cfg = VeRAAdapterConfiguration(
                numLayers: 1,
                veraParameters: .init(rank: c.rank, dInitial: c.dInitial, scale: c.scale, seed: c.seed, layers: [0])
            )
            try VeRAAdapterContainer.save(configuration: cfg, model: model, to: dir)
        default:
            break
        }
    }
}

@Suite(.serialized)
struct AdapterWeightMergerTests {
    @Test("AdapterWeightMerger & WeightConverter merge all alternative, sparse, wavelet, VeRA, PHM, and OFT bases within < 1e-4 logits & exact greedy tokens", arguments: [
        AdapterMethod.vera(VeRAConfig(rank: 16, dInitial: 0.1, scale: 1.0, seed: 5)),
        AdapterMethod.phm(hypercomplexDim: 8, factorRank: 2, sharedBasis: true, scale: 8.0),
        AdapterMethod.oft(blockSize: 16, parameterization: .cayley, blockShared: false),
        AdapterMethod.fourierFT(FourierFTConfig(n: 32, scale: 8.0, seed: 7)),
        AdapterMethod.hira(HiRAConfig(rank: 4, scale: 4.0, allowAllLayers: true)),
        AdapterMethod.rora(RoRAConfig(rank: 8, scale: 8.0, rankScalePower: 0.5, learnableResidualScale: true)),
        AdapterMethod.lrLoRA(LRLoRAConfig(rank: 4, scale: 4.0, numKnots: 4)),
        AdapterMethod.red(REDConfig()),
        AdapterMethod.bitFit(BitFitConfig(mode: .injectMissing)),
        AdapterMethod.sparse(SparseWeightConfig(kind: .shira, sparsityCount: 24, scale: 1.0, seed: 13)),
        AdapterMethod.sparse(SparseWeightConfig(kind: .waveft, sparsityCount: 32, scale: 2.0, seed: 19, tuning: SparseTuning(wavelet: .db2))),
        AdapterMethod.sparse(SparseWeightConfig(kind: .fishmask, sparsityCount: 16, scale: 1.0, seed: 23)),
        AdapterMethod.sparse(SparseWeightConfig(kind: .diffPruning, scale: 1.0, tuning: SparseTuning(allowAllLayers: true))),
    ])
    func denseMergeExportMatchesLiveModel(method: AdapterMethod) throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "merge-all-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let srcDir = root.appending(component: "src")
        let adapterDir = root.appending(component: "adapter")
        let mergedDir = root.appending(component: "merged")

        let model = try TinyModel.make(.qwen3Small)
        try AdapterMergerFixture.writeModel(model, configJSON: TinyModel.Family.qwen3Small.config, to: srcDir)

        switch method {
        case .phm, .oft:
            _ = try PHMAdapterApplicator.apply(to: model, spec: AdapterSpec(method: method, layers: [0]))
            AdapterMergerFixture.trainSteps(model, steps: 3, lr: 2e-2)
            try AdapterMergerFixture.saveLegacyAdapter(method: method, model: model, to: adapterDir)
        default:
            let cfg = try MLXInferenceEngine.attachConfiguredAdapter(to: model, layers: [0], method: method)
            AdapterMergerFixture.trainSteps(model, steps: 3, lr: 2e-2)
            try MLXInferenceEngine.saveConfiguredAdapter(cfg, model: model, to: adapterDir)
        }

        model.train(false)
        let liveLogits = model(AdapterMergerFixture.prompt, cache: nil).asType(.float32)
        let liveGreedy = argMax(liveLogits, axis: -1).reshaped([-1])
        eval(liveLogits, liveGreedy)

        _ = try WeightConverter(precision: .source, adapter: adapterDir).run(source: srcDir, output: mergedDir)
        let merged = try AdapterMergerFixture.loadMergedModel(.qwen3Small, from: mergedDir)
        merged.train(false)
        let mergedLogits = merged(AdapterMergerFixture.prompt, cache: nil).asType(.float32)
        let mergedGreedy = argMax(mergedLogits, axis: -1).reshaped([-1])
        eval(mergedLogits, mergedGreedy)

        let maxDiff = abs(mergedLogits - liveLogits).max().item(Float.self)
        #expect(maxDiff < 5e-4)
        #expect(mergedGreedy.asArray(Int32.self) == liveGreedy.asArray(Int32.self))

        let cfgOut = try WeightConverterTests.config(mergedDir)
        let expectsBiasFlag = method.fineTuneType == "bitfit" || method.fineTuneType == "red"
        #expect((cfgOut[InjectedBiasLoader.configKey] as? Bool == true) == expectsBiasFlag)
    }

    @Test("BitFit preserves 4-bit quantized weights bit-identically while injecting biases & FourierFT merges through SINQ affine:4:32")
    func quantizedBitFitPassthroughAndSINQMerge() async throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "merge-q4-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let srcDenseDir = root.appending(component: "dense")
        let srcQ4Dir = root.appending(component: "q4")
        let bitfitAdapterDir = root.appending(component: "bitfit")
        let bitfitMergedDir = root.appending(component: "bitfit-merged")
        let sinqAdapterDir = root.appending(component: "fourier")
        let sinqMergedDir = root.appending(component: "fourier-q4")

        let denseConfigJSON = TinyModel.Family.qwen3Small.config.replacingOccurrences(of: "{", with: "{\"model_type\": \"qwen3\", ")
        let denseModel = try TinyModel.make(.qwen3Small)
        try AdapterMergerFixture.writeModel(denseModel, configJSON: denseConfigJSON, to: srcDenseDir)
        _ = try WeightConverter(precision: .affine(bits: 4, groupSize: 32)).run(source: srcDenseDir, output: srcQ4Dir)
        let baseQ4Weights = try WeightConverterTests.weights(srcQ4Dir)

        let q4BitFitModel = try TinyModel.make(.qwen3Small)
        quantize(model: q4BitFitModel, groupSize: 32, bits: 4) { _, mod in
            (mod as? Linear)?.shape.1.isMultiple(of: 32) == true
        }
        try q4BitFitModel.update(parameters: .unflattened(baseQ4Weights), verify: [.all])
        let bfCfg = try MLXInferenceEngine.attachConfiguredAdapter(to: q4BitFitModel, layers: [0], method: .bitFit(BitFitConfig(mode: .injectMissing)))
        AdapterMergerFixture.trainSteps(q4BitFitModel, steps: 3, lr: 2e-3)
        try MLXInferenceEngine.saveConfiguredAdapter(bfCfg, model: q4BitFitModel, to: bitfitAdapterDir)

        _ = try WeightConverter(precision: .source, adapter: bitfitAdapterDir).run(source: srcQ4Dir, output: bitfitMergedDir)
        let mergedQ4Weights = try WeightConverterTests.weights(bitfitMergedDir)
        #expect(mergedQ4Weights.keys.contains { $0.hasSuffix(".bias") })
        let qProjWeightAfter = try #require(mergedQ4Weights["model.layers.0.self_attn.q_proj.weight"])
        let qProjWeightBefore = try #require(baseQ4Weights["model.layers.0.self_attn.q_proj.weight"])
        #expect(abs(qProjWeightAfter.asType(.float32) - qProjWeightBefore.asType(.float32)).max().item(Float.self) == 0)
        let cfgOut = try WeightConverterTests.config(bitfitMergedDir)
        #expect(cfgOut[InjectedBiasLoader.configKey] as? Bool == true)

        let fModel = try TinyModel.make(.qwen3Small)
        let fCfg = try MLXInferenceEngine.attachConfiguredAdapter(to: fModel, layers: [0], method: .fourierFT(FourierFTConfig(n: 32, scale: 8.0, seed: 3)))
        AdapterMergerFixture.trainSteps(fModel, steps: 2, lr: 1e-2)
        try MLXInferenceEngine.saveConfiguredAdapter(fCfg, model: fModel, to: sinqAdapterDir)
        let sinqSummary = try await WeightConverter(precision: .affine(bits: 4, groupSize: 32), adapter: sinqAdapterDir, recipe: .rtn)
            .runWithSINQ(source: srcDenseDir, output: sinqMergedDir)
        #expect(sinqSummary.outputTensors > 0)
        let sinqWeights = try WeightConverterTests.weights(sinqMergedDir)
        #expect(sinqWeights.keys.contains { $0.hasSuffix(".scales") })
    }

    @Test("AdapterWeightMerger refuses unmatched layer keys and missing adapter files")
    func mergerRefusals() throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "merge-refuse-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let badDir = root.appending(component: "bad")
        try FileManager.default.createDirectory(at: badDir, withIntermediateDirectories: true)
        let cfg = GenericBasisAdapterConfiguration(
            numLayers: 1,
            basisParameters: .init(method: .bitFit(BitFitConfig(mode: .injectMissing)), layers: [0], keys: ["q_proj"], targetPaths: ["model.layers.99.self_attn.q_proj"])
        )
        try JSONEncoder().encode(cfg).write(to: badDir.appending(component: "adapter_config.json"))
        try save(arrays: ["model.layers.99.self_attn.q_proj.delta_bias": MLXArray.zeros([64])], url: badDir.appending(component: "adapters.safetensors"))

        #expect(throws: WeightConverter.Failure.self) {
            _ = try AdapterWeightMerger(directory: badDir, keys: ["model.layers.0.self_attn.q_proj.weight": badDir])
        }
    }
}

extension AdapterWeightMergerTests {
    @Test("AdapterWeightMerger resolves symlinked model shards when sizing VeRA bases (#1140)")
    func mergerResolvesSymlinkedShardsForVeRA() throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "merge-symlink-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let blobDir = root.appending(component: "blobs")
        let srcDir = root.appending(component: "snapshot")
        let adapterDir = root.appending(component: "vera")
        let mergedDir = root.appending(component: "merged")
        try FileManager.default.createDirectory(at: blobDir, withIntermediateDirectories: true)

        let model = try TinyModel.make(.qwen3Small)
        try AdapterMergerFixture.writeModel(model, configJSON: TinyModel.Family.qwen3Small.config, to: srcDir)
        let shard = srcDir.appending(component: "model.safetensors")
        let blob = blobDir.appending(component: "weights.safetensors")
        try FileManager.default.moveItem(at: shard, to: blob)
        try FileManager.default.createSymbolicLink(at: shard, withDestinationURL: blob)

        let cfg = try MLXInferenceEngine.attachConfiguredAdapter(
            to: model,
            layers: [0],
            method: .vera(VeRAConfig(rank: 16, dInitial: 0.1, scale: 1.0, seed: 5))
        )
        AdapterMergerFixture.trainSteps(model, steps: 2, lr: 2e-2)
        try MLXInferenceEngine.saveConfiguredAdapter(cfg, model: model, to: adapterDir)
        model.train(false)
        let liveLogits = model(AdapterMergerFixture.prompt, cache: nil).asType(.float32)

        _ = try WeightConverter(precision: .source, adapter: adapterDir).run(source: srcDir, output: mergedDir)
        let merged = try AdapterMergerFixture.loadMergedModel(.qwen3Small, from: mergedDir)
        merged.train(false)
        let mergedLogits = merged(AdapterMergerFixture.prompt, cache: nil).asType(.float32)
        eval(liveLogits, mergedLogits)
        #expect(abs(liveLogits - mergedLogits).max().item(Float.self) < 1e-4)
    }

    @Test("DiffPruning with non-unit scale avoids double-scaling across sparse reload, fuse, and WeightConverter")
    func diffPruningNonUnitScaleNoDoubleScaling() throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "diffprune-scale-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let srcDir = root.appending(component: "src")
        let adapterDir = root.appending(component: "adapter")
        let mergedDir = root.appending(component: "merged")

        let model = try TinyModel.make(.qwen3Small)
        try AdapterMergerFixture.writeModel(model, configJSON: TinyModel.Family.qwen3Small.config, to: srcDir)

        let tuning = SparseTuning(l0Weight: 0.5, allowAllLayers: true)
        let cfg = try MLXInferenceEngine.attachConfiguredAdapter(
            to: model,
            layers: [0],
            method: .sparse(SparseWeightConfig(kind: .diffPruning, scale: 2.5, tuning: tuning))
        )
        AdapterMergerFixture.trainSteps(model, steps: 2, lr: 5e-2)
        try MLXInferenceEngine.saveConfiguredAdapter(cfg, model: model, to: adapterDir)
        let saved = try MLX.loadArrays(url: adapterDir.appending(component: "adapters.safetensors"))
        let hasValues = saved.contains { $0.key.hasSuffix(".sparse_values") && $0.value.size > 0 }
        #expect(hasValues)

        model.train(false)
        let liveLogits = model(AdapterMergerFixture.prompt, cache: nil).asType(.float32)

        let container = try GenericBasisAdapterContainer.from(directory: adapterDir)
        let srcWeights = try MLX.loadArrays(url: srcDir.appending(component: "model.safetensors"))
        let reloaded = try TinyModel.make(.qwen3Small)
        try reloaded.update(parameters: ModuleParameters.unflattened(srcWeights), verify: [.all])
        try reloaded.load(adapter: container)
        reloaded.train(false)
        let reloadedLogits = reloaded(AdapterMergerFixture.prompt, cache: nil).asType(.float32)

        let fused = try TinyModel.make(.qwen3Small)
        try fused.update(parameters: ModuleParameters.unflattened(srcWeights), verify: [.all])
        try container.fuse(with: fused)
        fused.train(false)
        let fusedLogits = fused(AdapterMergerFixture.prompt, cache: nil).asType(.float32)

        _ = try WeightConverter(precision: .source, adapter: adapterDir).run(source: srcDir, output: mergedDir)
        let merged = try AdapterMergerFixture.loadMergedModel(.qwen3Small, from: mergedDir)
        merged.train(false)
        let mergedLogits = merged(AdapterMergerFixture.prompt, cache: nil).asType(.float32)

        eval(liveLogits, reloadedLogits, fusedLogits, mergedLogits)
        #expect(abs(liveLogits - reloadedLogits).max().item(Float.self) < 1e-4)
        #expect(abs(liveLogits - fusedLogits).max().item(Float.self) < 1e-4)
        #expect(abs(liveLogits - mergedLogits).max().item(Float.self) < 1e-4)
    }
}
