import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private final class LanguagePrefixedTestWrapper: Module {
    @ModuleInfo(key: "language_model") var languageModel: Module

    init(wrapping model: Module) {
        self._languageModel.wrappedValue = model
        super.init()
    }
}

private enum AuditR2Fixtures {
    static var samplePrompt: MLXArray {
        MLXArray([Int32(1), Int32(2), Int32(3), Int32(4)])[.newAxis]
    }

    static func tempRoot(_ tag: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(component: "basalt-audit-r2-\(tag)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func writeTokenizerSidecars(to dir: URL) throws {
        try Data(#"{"tokenizer_class": "LlamaTokenizerFast", "legacy": false}"#.utf8)
            .write(to: dir.appending(component: "tokenizer_config.json"))
        try Data(#"{"model": {"type": "BPE", "vocab": {"<unk>": 0, "a": 1, "b": 2, "ab": 3, " ": 4}, "merges": ["a b"], "unk_token": "<unk>"}, "added_tokens": []}"#.utf8)
            .write(to: dir.appending(component: "tokenizer.json"))
    }

    static func writeDenseDirectory(
        _ family: TinyModel.Family,
        to dir: URL,
        transform: (String, MLXArray) -> MLXArray = { _, v in v },
        extraConfig: [String: Any] = [:]
    ) throws -> any LanguageModel {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let model = try TinyModel.make(family)
        let flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened().map { ($0.0, transform($0.0, $0.1)) })
        eval(Array(flat.values))
        try save(arrays: flat, metadata: ["format": "mlx"], url: dir.appending(component: "model.safetensors"))
        var cfg = (try JSONSerialization.jsonObject(with: Data(family.config.utf8)) as? [String: Any]) ?? [:]
        if cfg["model_type"] == nil, family == .qwen3Small { cfg["model_type"] = "qwen3" }
        for (k, v) in extraConfig { cfg[k] = v }
        try JSONSerialization.data(withJSONObject: cfg, options: [.sortedKeys]).write(to: dir.appending(component: "config.json"))
        try writeTokenizerSidecars(to: dir)
        return model
    }

    static func writeNVFP4RaonDirectory(to dir: URL) throws -> (layerPath: String, denseWeight: MLXArray) {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let model = try TinyModel.make(.raon1Mini)
        let candidates = (model as Module).leafModules().flattened().compactMap { path, mod -> (String, Linear)? in
            guard !(mod is Quantized), let lin = mod as? Linear,
                  WeightConverter.isLinearPath("\(path).weight"), lin.shape.1.isMultiple(of: 32) else {
                return nil
            }
            return (path, lin)
        }
        let target = try #require(candidates.first)
        var arrays = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let targetDense = target.1.weight.asType(.float32)
        eval(targetDense)
        let pack = QuantAlignedQuantizer.quantize(targetDense, format: .nvfp4, dtype: .bfloat16, directGlobalScale: true)
        arrays["\(target.0).weight"] = pack.wq
        arrays["\(target.0).scales"] = pack.scales
        arrays["\(target.0).global_scale"] = pack.globalScale
        try save(arrays: arrays, metadata: ["format": "mlx"], url: dir.appending(component: "model.safetensors"))
        var cfg = (try JSONSerialization.jsonObject(with: Data(TinyModel.Family.raon1Mini.config.utf8)) as? [String: Any]) ?? [:]
        cfg["quantization"] = ["bits": 4, "group_size": 16, "mode": "nvfp4", target.0: ["bits": 4, "group_size": 16, "mode": "nvfp4"]]
        cfg["raon_global_scaled_linears"] = [target.0]
        try JSONSerialization.data(withJSONObject: cfg, options: [.sortedKeys]).write(to: dir.appending(component: "config.json"))
        try writeTokenizerSidecars(to: dir)
        return (target.0, targetDense)
    }

    static func writeFullRankDir(deltas: [String: MLXArray], extraWeights: [String: MLXArray] = [:], to dir: URL) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let count = deltas.values.reduce(0) { $0 + $1.size }
        let cfg = FullRankAdapterConfig(optimizer: "galore", config: GaLoreConfig(), trainableParamCount: count, layers: [0])
        try JSONEncoder().encode(cfg).write(to: dir.appending(component: FullRankDeltaAdapterContainer.configFile))
        try save(arrays: deltas, url: dir.appending(component: FullRankDeltaAdapterContainer.deltasFile))
        if !extraWeights.isEmpty {
            try save(arrays: extraWeights, url: dir.appending(component: LongLoRAAdapterContainer.extraWeightsFile))
        }
    }

    static func writeLoRADir(base: String, a: MLXArray, b: MLXArray, scale: Float, numLayers: Int, to dir: URL) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let cfg = LoRAConfiguration(
            numLayers: numLayers,
            fineTuneType: .lora,
            loraParameters: .init(rank: a.dim(1), scale: scale, keys: [base])
        )
        try JSONEncoder().encode(cfg).write(to: dir.appending(component: "adapter_config.json"))
        try save(arrays: ["\(base).lora_a": a, "\(base).lora_b": b], url: dir.appending(component: "adapters.safetensors"))
    }

    static func writeIA3Dir(base: String, scale: MLXArray, numLayers: Int, to dir: URL) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let cfg = IA3AdapterConfiguration(numLayers: numLayers, axisByModule: [base: .output])
        try JSONEncoder().encode(cfg).write(to: dir.appending(component: "adapter_config.json"))
        try save(arrays: ["\(base).\(IA3Math.scaleKey)": scale], url: dir.appending(component: "adapters.safetensors"))
    }

    static func writeBitFitDir(
        entries: [(base: String, deltaBias: MLXArray)],
        targetPaths: [String],
        to dir: URL
    ) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let cfg = GenericBasisAdapterConfiguration(
            numLayers: 2,
            basisParameters: .init(
                method: .bitFit(BitFitConfig(mode: .injectMissing)),
                layers: [0],
                keys: ["q_proj"],
                targetPaths: targetPaths
            )
        )
        try JSONEncoder().encode(cfg).write(to: dir.appending(component: "adapter_config.json"))
        let arrays = Dictionary(uniqueKeysWithValues: entries.map { ("\($0.base).delta_bias", $0.deltaBias) })
        try save(arrays: arrays, url: dir.appending(component: "adapters.safetensors"))
    }

    static func logits(fromContainer container: ModelContainer) async -> [Float] {
        await container.performEvaluating(nonSendable: ()) { ctx, _ in
            let out = ctx.model(LMInput.Text(tokens: samplePrompt), cache: nil, state: nil).logits[0].asType(.float32)
            eval(out)
            return out.asArray(Float.self)
        }
    }

    static func logitsViaEngine(at dir: URL) async throws -> [Float] {
        let engine = MLXInferenceEngine(.conversion)
        try await engine.load(modelPath: dir.path)
        guard let container = await engine.container else {
            await engine.unload()
            throw BasaltError.modelNotLoaded
        }
        let values = await logits(fromContainer: container)
        await engine.unload()
        return values
    }
}

@Suite("Quantization, Merger & Native Loader Audit Round 2", .serialized)
struct QuantAndMergerAuditR2Tests {
    @Test("FullRank deltas and LongLoRA extras preserve source quantization and quantized embeddings")
    func fullRankAndLongLoRAPreserveQuantization() async throws {
        let root = try AuditR2Fixtures.tempRoot("fullrank-longlora")
        defer { try? FileManager.default.removeItem(at: root) }
        let denseDir = root.appending(component: "dense")
        let q4Dir = root.appending(component: "q4")
        let adapterDir = root.appending(component: "adapter")
        let mergedSourceDir = root.appending(component: "merged-source")
        let embedDir = root.appending(component: "embed-out")

        let model = try AuditR2Fixtures.writeDenseDirectory(.qwen3Small, to: denseDir)
        _ = try WeightConverter(precision: .affine(bits: 4, groupSize: 32)).run(source: denseDir, output: q4Dir)

        let qBase = "model.layers.0.self_attn.q_proj"
        let qShard = try loadArrays(url: q4Dir.appending(component: "model.safetensors"))
        let qW = try #require(qShard["\(qBase).weight"])
        let qS = try #require(qShard["\(qBase).scales"])
        let qB = qShard["\(qBase).biases"]
        let qDense = dequantized(qW, scales: qS, biases: qB, groupSize: 32, bits: 4, mode: .affine, dtype: .float32)
        let delta = MLXArray.ones(qDense.shape, dtype: .float32) * 0.05
        let embedExtra = MLXArray.ones(
            try #require(model.parameters().flattened().first { $0.0 == "model.embed_tokens.weight" }?.1.shape),
            dtype: .float32
        ) * 0.25
        try AuditR2Fixtures.writeFullRankDir(deltas: ["\(qBase).weight": delta], to: adapterDir)

        _ = try WeightConverter(precision: .source, adapter: adapterDir).run(source: q4Dir, output: mergedSourceDir)
        let outShard = try loadArrays(url: mergedSourceDir.appending(component: "model.safetensors"))
        let outW = try #require(outShard["\(qBase).weight"])
        let outS = try #require(outShard["\(qBase).scales"])
        let outB = try #require(outShard["\(qBase).biases"])
        #expect(outW.dtype == .uint32)
        let restored = dequantized(outW, scales: outS, biases: outB, groupSize: 32, bits: 4, mode: .affine, dtype: .float32)
        let err = abs(restored - (qDense + delta)).max()
        eval(err)
        #expect(err.item(Float.self) < 0.15)
        let engineLogits = try await AuditR2Fixtures.logitsViaEngine(at: mergedSourceDir)
        #expect(!engineLogits.isEmpty && engineLogits.allSatisfy(\.isFinite))

        let qEmbedSrc = root.appending(component: "q-embed-src")
        try FileManager.default.createDirectory(at: qEmbedSrc, withIntermediateDirectories: true)
        let rawEmbed = try #require(qShard["model.embed_tokens.weight"]).asType(.float32)
        let (eqW, eqS, eqB) = MLX.quantized(rawEmbed, groupSize: 32, bits: 4, mode: .affine)
        var qEmbedShard = qShard
        qEmbedShard["model.embed_tokens.weight"] = eqW
        qEmbedShard["model.embed_tokens.scales"] = eqS
        qEmbedShard["model.embed_tokens.biases"] = eqB
        try save(arrays: qEmbedShard, metadata: ["format": "mlx"], url: qEmbedSrc.appending(component: "model.safetensors"))
        try Data(contentsOf: q4Dir.appending(component: "config.json")).write(to: qEmbedSrc.appending(component: "config.json"))
        try AuditR2Fixtures.writeTokenizerSidecars(to: qEmbedSrc)
        let longAdapterDir = root.appending(component: "long-adapter")
        try AuditR2Fixtures.writeFullRankDir(deltas: ["\(qBase).weight": delta], extraWeights: ["model.embed_tokens.weight": embedExtra], to: longAdapterDir)

        _ = try WeightConverter(precision: .affine(bits: 4, groupSize: 32), adapter: longAdapterDir).run(source: qEmbedSrc, output: embedDir)
        let embedShard = try loadArrays(url: embedDir.appending(component: "model.safetensors"))
        #expect(embedShard["model.embed_tokens.scales"] != nil && embedShard["model.embed_tokens.biases"] != nil)
    }

    @Test("NVFP4 global_scale is preserved across LoRA, IA3, and FullRank merges under source precision")
    func nvfp4GlobalScalePreservedAcrossMerges() throws {
        let root = try AuditR2Fixtures.tempRoot("nvfp4-merge")
        defer { try? FileManager.default.removeItem(at: root) }
        let denseDir = root.appending(component: "dense")
        let nvDir = root.appending(component: "nvfp4")
        let qBase = "model.layers.0.self_attn.q_proj"
        _ = try AuditR2Fixtures.writeDenseDirectory(.qwen3Small, to: denseDir)
        _ = try WeightConverter(precision: .nvfp4).run(source: denseDir, output: nvDir)
        let nvShard = try loadArrays(url: nvDir.appending(component: "model.safetensors"))
        #expect(nvShard["\(qBase).global_scale"] != nil)
        let nvBase = UniversalSourceReader.dequantizeWithGlobalScale(
            try #require(nvShard["\(qBase).weight"]),
            scales: try #require(nvShard["\(qBase).scales"]),
            biases: nil,
            globalScale: nvShard["\(qBase).global_scale"],
            quantization: BaseConfiguration.Quantization(groupSize: 16, bits: 4, mode: .nvfp4),
            dtype: .float32
        )

        let (loraDir, ia3Dir, frDir) = (root.appending(component: "nv-lora"), root.appending(component: "nv-ia3"), root.appending(component: "nv-fr"))
        let a = MLXArray.ones([nvBase.dim(1), 2], dtype: .float32) * 0.05
        let b = MLXArray.ones([2, nvBase.dim(0)], dtype: .float32) * 0.05
        try AuditR2Fixtures.writeLoRADir(base: qBase, a: a, b: b, scale: 1.0, numLayers: 2, to: loraDir)
        let ia3Scale = MLXArray.full([nvBase.dim(0)], values: MLXArray(Float(1.25)))
        try AuditR2Fixtures.writeIA3Dir(base: qBase, scale: ia3Scale, numLayers: 2, to: ia3Dir)
        let frDelta = MLXArray.ones(nvBase.shape, dtype: .float32) * 0.1
        try AuditR2Fixtures.writeFullRankDir(deltas: ["\(qBase).weight": frDelta], to: frDir)

        for (tag, adir, expected) in [
            ("lora", loraDir, nvBase + matmul(b.T, a.T)),
            ("ia3", ia3Dir, nvBase * ia3Scale.reshaped(-1, 1)),
            ("fr", frDir, nvBase + frDelta),
        ] {
            let outDir = root.appending(component: "out-\(tag)")
            _ = try WeightConverter(precision: .source, adapter: adir).run(source: nvDir, output: outDir)
            let out = try loadArrays(url: outDir.appending(component: "model.safetensors"))
            let gs = try #require(out["\(qBase).global_scale"], "missing global_scale for \(tag)")
            let decoded = UniversalSourceReader.dequantizeWithGlobalScale(
                try #require(out["\(qBase).weight"]), scales: try #require(out["\(qBase).scales"]),
                biases: nil, globalScale: gs,
                quantization: BaseConfiguration.Quantization(groupSize: 16, bits: 4, mode: .nvfp4), dtype: .float32
            )
            let maxDiff = abs(decoded - expected).max()
            eval(maxDiff)
            #expect(maxDiff.item(Float.self) < 1.5, "nvfp4 \(tag) diff \(maxDiff.item(Float.self))")
        }
    }

    @Test("Raon1 direct global_scale merges preserve scale convention and reload cleanly")
    func raonDirectGlobalScaleMergeReloadsCleanly() async throws {
        let root = try AuditR2Fixtures.tempRoot("raon-merge")
        defer { try? FileManager.default.removeItem(at: root) }
        let raonSrc = root.appending(component: "raon-src")
        let (raonPath, raonDense) = try AuditR2Fixtures.writeNVFP4RaonDirectory(to: raonSrc)
        let raonLoRA = root.appending(component: "raon-lora")
        let raonA = MLXArray.ones([raonDense.dim(1), 2], dtype: .float32) * 0.02
        let raonB = MLXArray.ones([2, raonDense.dim(0)], dtype: .float32) * 0.02
        try AuditR2Fixtures.writeLoRADir(base: raonPath, a: raonA, b: raonB, scale: 1.0, numLayers: 3, to: raonLoRA)
        let raonMerged = root.appending(component: "raon-merged")
        _ = try WeightConverter(precision: .source, adapter: raonLoRA).run(source: raonSrc, output: raonMerged)
        let raonArrays = try loadArrays(url: raonMerged.appending(component: "model.safetensors"))
        let raonGS = try #require(raonArrays["\(raonPath).global_scale"])
        let raonRestored = UniversalSourceReader.dequantizeDirectGlobalScale(
            try #require(raonArrays["\(raonPath).weight"]),
            scales: try #require(raonArrays["\(raonPath).scales"]),
            biases: nil,
            globalScale: raonGS,
            quantization: BaseConfiguration.Quantization(groupSize: 16, bits: 4, mode: .nvfp4),
            dtype: .float32
        )
        let raonErr = abs(raonRestored - (raonDense + matmul(raonB.T, raonA.T))).max()
        eval(raonErr)
        #expect(raonErr.item(Float.self) < 0.25)
        let raonLogits = try await AuditR2Fixtures.logitsViaEngine(at: raonMerged)
        #expect(!raonLogits.isEmpty && raonLogits.allSatisfy(\.isFinite))
    }
}

extension QuantAndMergerAuditR2Tests {
    @Test("InjectedBiasLoader integrates with Raon1GlobalScaledLinear, NF4NativeLoader, and ExpertStreamingLoader")
    func injectedBiasesLoadAcrossRaonNF4AndStreaming() async throws {
        let root = try AuditR2Fixtures.tempRoot("injected-bias-1")
        defer { try? FileManager.default.removeItem(at: root) }

        let raonSrc = root.appending(component: "raon-src")
        let (raonPath, raonDense) = try AuditR2Fixtures.writeNVFP4RaonDirectory(to: raonSrc)
        let raonBitFit = root.appending(component: "raon-bitfit")
        try AuditR2Fixtures.writeBitFitDir(
            entries: [(raonPath, MLXArray.full([raonDense.dim(0)], values: MLXArray(Float(0.125))))],
            targetPaths: [raonPath],
            to: raonBitFit
        )
        let raonBiasOut = root.appending(component: "raon-bias-out")
        _ = try WeightConverter(precision: .source, adapter: raonBitFit).run(source: raonSrc, output: raonBiasOut)
        #expect(InjectedBiasLoader.hasInjectedBiases(in: raonBiasOut))
        let raonBiasLogits = try await AuditR2Fixtures.logitsViaEngine(at: raonBiasOut)
        #expect(!raonBiasLogits.isEmpty && raonBiasLogits.allSatisfy(\.isFinite))

        let qwenDense = root.appending(component: "qwen-dense")
        let qwenModel = try AuditR2Fixtures.writeDenseDirectory(.qwen3Small, to: qwenDense)
        let qBiasBase = "model.layers.0.self_attn.q_proj"
        let lmBase = "lm_head"
        let qOutDim = try #require(qwenModel.parameters().flattened().first { $0.0 == "\(qBiasBase).weight" }?.1.dim(0))
        let lmOutDim = try #require(qwenModel.parameters().flattened().first { $0.0 == "\(lmBase).weight" }?.1.dim(0))
        let qwenBitFit = root.appending(component: "qwen-bitfit")
        try AuditR2Fixtures.writeBitFitDir(
            entries: [
                (qBiasBase, MLXArray.full([qOutDim], values: MLXArray(Float(0.25)))),
                (lmBase, MLXArray.full([lmOutDim], values: MLXArray(Float(-0.1)))),
            ],
            targetPaths: [qBiasBase, lmBase],
            to: qwenBitFit
        )
        let nf4Dir = root.appending(component: "qwen-nf4")
        _ = try WeightConverter(precision: .nf4(groupSize: 32), adapter: qwenBitFit).run(source: qwenDense, output: nf4Dir)
        let nf4Container = try #require(try await NF4NativeLoader.loadContainer(from: nf4Dir, tokenizerLoader: DefaultTokenizerLoader()))
        let nf4Logits = await AuditR2Fixtures.logits(fromContainer: nf4Container)
        #expect(!nf4Logits.isEmpty && nf4Logits.allSatisfy(\.isFinite))

        let moeDense = root.appending(component: "moe-dense")
        let moeModel = try AuditR2Fixtures.writeDenseDirectory(.gemma4Moe, to: moeDense)
        let moeFused = root.appending(component: "moe-fused")
        let moeBitFit = root.appending(component: "moe-bitfit")
        let moeQDim = try #require(moeModel.parameters().flattened().first { $0.0 == "\(qBiasBase).weight" }?.1.dim(0))
        try AuditR2Fixtures.writeBitFitDir(
            entries: [(qBiasBase, MLXArray.full([moeQDim], values: MLXArray(Float(0.1))))],
            targetPaths: [qBiasBase],
            to: moeBitFit
        )
        _ = try WeightConverter(precision: .dense(.bfloat16), adapter: moeBitFit).run(source: moeDense, output: moeFused)
        let streamed = try #require(try await ExpertStreamingLoader.loadContainer(
            from: moeFused, streaming: ExpertStreaming(), tokenizerLoader: DefaultTokenizerLoader()
        ))
        let streamedLogits = await AuditR2Fixtures.logits(fromContainer: streamed)
        #expect(!streamedLogits.isEmpty && streamedLogits.allSatisfy(\.isFinite))
    }

    @Test("InjectedBiasLoader integrates with BasisTransformConverter, BasisTransformNativeLoader, and StaticW4A8NativeLoader")
    func injectedBiasesLoadThroughBasisAndW4A8() async throws {
        let root = try AuditR2Fixtures.tempRoot("injected-bias-2")
        defer { try? FileManager.default.removeItem(at: root) }

        let qwenDense = root.appending(component: "qwen-dense")
        let qwenModel = try AuditR2Fixtures.writeDenseDirectory(.qwen3Small, to: qwenDense)
        let qBiasBase = "model.layers.0.self_attn.q_proj"
        let lmBase = "lm_head"
        let qOutDim = try #require(qwenModel.parameters().flattened().first { $0.0 == "\(qBiasBase).weight" }?.1.dim(0))
        let lmOutDim = try #require(qwenModel.parameters().flattened().first { $0.0 == "\(lmBase).weight" }?.1.dim(0))
        let qwenBitFit = root.appending(component: "qwen-bitfit")
        try AuditR2Fixtures.writeBitFitDir(
            entries: [
                (qBiasBase, MLXArray.full([qOutDim], values: MLXArray(Float(0.25)))),
                (lmBase, MLXArray.full([lmOutDim], values: MLXArray(Float(-0.1)))),
            ],
            targetPaths: [qBiasBase, lmBase],
            to: qwenBitFit
        )
        let fusedDir = root.appending(component: "qwen-fused")
        _ = try WeightConverter(precision: .dense(.bfloat16), adapter: qwenBitFit).run(source: qwenDense, output: fusedDir)

        let fqDir = root.appending(component: "qwen-flatquant")
        _ = try await BasisTransformConverter.convertDirectory(
            source: fusedDir, output: fqDir, target: .flatQuant(bits: 4, groupSize: 32), calibrationText: "ab a b ab "
        )
        let fqContainer = try #require(try await BasisTransformNativeLoader.loadContainer(from: fqDir, tokenizerLoader: DefaultTokenizerLoader()))
        let fqLogits = await AuditR2Fixtures.logits(fromContainer: fqContainer)
        #expect(!fqLogits.isEmpty && fqLogits.allSatisfy(\.isFinite))

        let w4a8Dir = root.appending(component: "qwen-w4a8")
        var w4a8Req = ModelConversionRequest(source: fusedDir.path, outputId: "local/w4a8-bias", target: .affine(bits: 4, groupSize: 32), stream: false)
        w4a8Req.qatRefine = true
        w4a8Req.qatSteps = 1
        w4a8Req.qatActMode = .w4a8
        w4a8Req.calibrationText = String(repeating: "ab a b ab ", count: 32)
        _ = try await UniversalModelConverter.convertToDirectory(request: w4a8Req, sourceURL: fusedDir, outputURL: w4a8Dir) { _ in }
        let w4a8Container = try #require(try await StaticW4A8NativeLoader.loadContainer(from: w4a8Dir, tokenizerLoader: DefaultTokenizerLoader()))
        let w4a8Logits = await AuditR2Fixtures.logits(fromContainer: w4a8Container)
        #expect(!w4a8Logits.isEmpty && w4a8Logits.allSatisfy(\.isFinite))
    }
}

extension QuantAndMergerAuditR2Tests {
    @Test("Symmetric language_model. prefix lookup works in StaticW4A8NativeLoader, MACaQNativeLoader, and PVTuner.writeTunedShards")
    func symmetricLanguageModelPrefixResolution() throws {
        let root = try AuditR2Fixtures.tempRoot("lm-prefix")
        defer { try? FileManager.default.removeItem(at: root) }

        let targetPath = "model.layers.0.self_attn.q_proj"
        let prefixedPath = "language_model.\(targetPath)"
        let cfgJSON = """
        {"model_type": "qwen3", "quantization": {"bits": 4, "group_size": 32, "mode": "affine", "\(prefixedPath)": {"bits": 8, "group_size": 32, "mode": "affine"}}}
        """
        let perLayer = try #require(try JSONDecoder.json5().decode(BaseConfiguration.self, from: Data(cfgJSON.utf8)).perLayerQuantization)

        let w4a8Model = try TinyModel.make(.qwen3Small)
        let qDim = try #require((w4a8Model as Module).leafModules().flattened().first { $0.0 == targetPath }?.1 as? Linear).shape.1
        try StaticW4A8NativeLoader.install(in: w4a8Model, perLayer: perLayer, actScaleShapes: [prefixedPath: [qDim]])
        let installedW4A8 = try #require((w4a8Model as Module).leafModules().flattened().first { $0.0 == targetPath }?.1 as? StaticW4A8Linear)
        #expect(installedW4A8.bits == 8)

        let macaqModel = try TinyModel.make(.qwen3Small)
        try MACaQNativeLoader.installUntouchedQuantized(perLayer: perLayer, scaleKeys: ["\(prefixedPath).scales"], in: macaqModel)
        let installedQuantized = try #require((macaqModel as Module).leafModules().flattened().first { $0.0 == targetPath }?.1 as? QuantizedLinear)
        #expect(installedQuantized.bits == 8)

        let inner = try TinyModel.make(.qwen3Small)
        quantize(model: inner as Module, groupSize: 32, bits: 4, mode: .affine) { p, _ in p == targetPath }
        let shardDir = root.appending(component: "pv-unprefixed")
        try FileManager.default.createDirectory(at: shardDir, withIntermediateDirectories: true)
        let innerFlat = Dictionary(uniqueKeysWithValues: inner.parameters().flattened())
        try save(arrays: innerFlat, metadata: ["format": "mlx"], url: shardDir.appending(component: "model.safetensors"))

        let wrapped = LanguagePrefixedTestWrapper(wrapping: inner)
        let origScales = try #require(innerFlat["\(targetPath).scales"])
        let tunedScales = origScales + MLXArray(Float(0.5), dtype: origScales.dtype)
        eval(tunedScales)
        wrapped.update(parameters: ModuleParameters.unflattened(["language_model.\(targetPath).scales": tunedScales]))
        let rewritten = try PVTuner.writeTunedShards(from: wrapped, into: shardDir)
        #expect(rewritten > 0)
        let diskArrays = try loadArrays(url: shardDir.appending(component: "model.safetensors"))
        let diff = abs(try #require(diskArrays["\(targetPath).scales"]).asType(.float32) - tunedScales.asType(.float32)).max()
        eval(diff)
        #expect(diff.item(Float.self) < 1e-5)
    }

    @Test("QuantAlignedConverter merges basis biases and IA3 weights under affine and NVFP4 targets")
    func quantAlignedBasisBiasAndIA3LoftQ() async throws {
        let root = try AuditR2Fixtures.tempRoot("quant-aligned-basis")
        defer { try? FileManager.default.removeItem(at: root) }

        let denseDir = root.appending(component: "dense")
        let qwenModel = try AuditR2Fixtures.writeDenseDirectory(.qwen3Small, to: denseDir)
        let qBase = "model.layers.0.self_attn.q_proj"
        let qOutDim = try #require(qwenModel.parameters().flattened().first { $0.0 == "\(qBase).weight" }?.1.dim(0))
        let bitfitDir = root.appending(component: "bitfit")
        let biasDelta = MLXArray.full([qOutDim], values: MLXArray(Float(0.25)))
        try AuditR2Fixtures.writeBitFitDir(entries: [(qBase, biasDelta)], targetPaths: [qBase], to: bitfitDir)

        let qpissaDir = root.appending(component: "qpissa-out")
        var conv = WeightConverter(precision: .affine(bits: 4, groupSize: 32), adapter: bitfitDir, recipe: .qpissa)
        conv.loftqConfig = LoftQConfig(iterations: 1, rank: 4)
        let summary = try conv.run(source: denseDir, output: qpissaDir)
        #expect(summary.adapterInitPath != nil)
        #expect(InjectedBiasLoader.hasInjectedBiases(in: qpissaDir))
        let qpArrays = try loadArrays(url: qpissaDir.appending(component: "model.safetensors"))
        #expect(qpArrays["\(qBase).bias"] != nil)
        let qpContainer = try #require(try await InjectedBiasLoader.loadContainer(from: qpissaDir, tokenizerLoader: DefaultTokenizerLoader()))
        let qpLogits = await AuditR2Fixtures.logits(fromContainer: qpContainer)
        #expect(!qpLogits.isEmpty && qpLogits.allSatisfy(\.isFinite))

        let ia3Dir = root.appending(component: "ia3")
        try AuditR2Fixtures.writeIA3Dir(base: qBase, scale: MLXArray.full([qOutDim], values: MLXArray(Float(2.0))), numLayers: 2, to: ia3Dir)
        let nvLoftqOut = root.appending(component: "nv-loftq-out")
        var nvConv = WeightConverter(precision: .nvfp4, adapter: ia3Dir, recipe: .loftq)
        nvConv.loftqConfig = LoftQConfig(iterations: 1, rank: 4)
        let nvSummary = try nvConv.run(source: denseDir, output: nvLoftqOut)
        #expect(nvSummary.adapterInitPath != nil)
        let nvOutArrays = try loadArrays(url: nvLoftqOut.appending(component: "model.safetensors"))
        #expect(nvOutArrays["\(qBase).global_scale"] != nil && nvOutArrays["\(qBase).biases"] == nil)
        let qOrigW = try #require(qwenModel.parameters().flattened().first { $0.0 == "\(qBase).weight" }?.1).asType(.float32)
        let baseRecon = UniversalSourceReader.dequantizeWithGlobalScale(
            try #require(nvOutArrays["\(qBase).weight"]), scales: try #require(nvOutArrays["\(qBase).scales"]),
            biases: nil, globalScale: nvOutArrays["\(qBase).global_scale"],
            quantization: BaseConfiguration.Quantization(groupSize: 16, bits: 4, mode: .nvfp4), dtype: .float32
        )
        let adapterArrays = try loadArrays(url: URL(fileURLWithPath: try #require(nvSummary.adapterInitPath)).appending(component: "adapters.safetensors"))
        let loraDelta = Float(nvConv.loftqConfig.scale) * matmul(
            try #require(adapterArrays["\(qBase).lora_b"]).asType(.float32).T,
            try #require(adapterArrays["\(qBase).lora_a"]).asType(.float32).T
        )
        let diff = abs((baseRecon + loraDelta) - (qOrigW * 2.0)).max()
        eval(diff)
        #expect(diff.item(Float.self) < 1.5)
    }

    @Test("MACaQ, QTIP, and NF4 text_config fallback load injected biases cleanly")
    func macaqQTIPInjectedBiasesAndNF4TextConfig() async throws {
        let root = try AuditR2Fixtures.tempRoot("macaq-qtip-nf4")
        defer { try? FileManager.default.removeItem(at: root) }

        let nestedCfg = Data(#"{"quantization":{"mode":"nf4","group_size":32},"text_config":{"model_type":"qwen3_5_text"}}"#.utf8)
        let stripped = try #require(try NF4NativeLoader.strippedConfigData(nestedCfg))
        #expect(stripped.modelType == "qwen3_5_text")

        let denseDir = root.appending(component: "dense")
        let model = try AuditR2Fixtures.writeDenseDirectory(.qwen3Small, to: denseDir)
        let qBase = "model.layers.0.self_attn.q_proj"
        let lmBase = "lm_head"
        let qDim = try #require(model.parameters().flattened().first { $0.0 == "\(qBase).weight" }?.1.dim(0))
        let lmDim = try #require(model.parameters().flattened().first { $0.0 == "\(lmBase).weight" }?.1.dim(0))
        let bitfitDir = root.appending(component: "bitfit")
        try AuditR2Fixtures.writeBitFitDir(
            entries: [(qBase, MLXArray.full([qDim], values: MLXArray(Float(0.2)))), (lmBase, MLXArray.full([lmDim], values: MLXArray(Float(-0.1))))],
            targetPaths: [qBase, lmBase],
            to: bitfitDir
        )
        let fusedDir = root.appending(component: "fused")
        _ = try WeightConverter(precision: .dense(.bfloat16), adapter: bitfitDir).run(source: denseDir, output: fusedDir)

        let macaqDir = root.appending(component: "macaq")
        let calText = String(repeating: "ab a b ab ", count: 80)
        _ = try await MACaQRefiner.convertDirectory(
            source: fusedDir, output: macaqDir, targetMode: .affine(bits: 4, groupSize: 32), calibrationText: calText
        )
        let macaqContainer = try #require(try await MACaQNativeLoader.loadContainer(from: macaqDir, tokenizerLoader: DefaultTokenizerLoader()))
        let macaqLogits = await AuditR2Fixtures.logits(fromContainer: macaqContainer)
        #expect(!macaqLogits.isEmpty && macaqLogits.allSatisfy(\.isFinite))

        let qtipDir = root.appending(component: "qtip")
        _ = try await QTIPNativeLoader.convertDirectory(
            source: fusedDir, output: qtipDir, rate: .threeBPW, calibrationText: calText
        )
        let qtipContainer = try #require(try await QTIPNativeLoader.loadContainer(from: qtipDir, tokenizerLoader: DefaultTokenizerLoader()))
        let qtipLogits = await AuditR2Fixtures.logits(fromContainer: qtipContainer)
        #expect(!qtipLogits.isEmpty && qtipLogits.allSatisfy(\.isFinite))
    }
}
