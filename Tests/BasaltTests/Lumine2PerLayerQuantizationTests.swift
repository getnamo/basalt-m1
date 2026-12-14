import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM
import Testing
@testable import BasaltCore
@testable import BasaltInference

private final class Lumine2LMHeadHost: Module {
    @ModuleInfo(key: "language_model") var languageModel: Lumine2LMHeadInner

    init(inFeatures: Int, outFeatures: Int) {
        self._languageModel.wrappedValue = Lumine2LMHeadInner(inFeatures: inFeatures, outFeatures: outFeatures)
        super.init()
    }
}

private final class Lumine2LMHeadInner: Module {
    @ModuleInfo(key: "lm_head") var lmHead: Linear

    init(inFeatures: Int, outFeatures: Int) {
        self._lmHead.wrappedValue = Linear(inFeatures, outFeatures, bias: false)
        super.init()
    }
}

private enum Lumine2Fixture {
    static func configJSON(
        hiddenSize: Int = 64,
        intermediateSize: Int = 128,
        vocabSize: Int = 32,
        quantization: [String: Any],
        macaq: [String: Any]? = nil
    ) throws -> Data {
        var root: [String: Any] = [
            "model_type": "qwen3_5",
            "tie_word_embeddings": false,
            "quantization": quantization,
            "text_config": [
                "model_type": "qwen3_5_text",
                "hidden_size": hiddenSize,
                "num_hidden_layers": 2,
                "intermediate_size": intermediateSize,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 32,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "linear_key_head_dim": 16,
                "linear_value_head_dim": 16,
                "linear_conv_kernel_dim": 4,
                "full_attention_interval": 2,
                "vocab_size": vocabSize,
                "tie_word_embeddings": false,
                "rms_norm_eps": 1e-6,
                "rope_theta": 100_000.0,
                "partial_rotary_factor": 0.25,
                "max_position_embeddings": 256,
            ] as [String: Any],
            "vision_config": [
                "model_type": "qwen3_5",
                "depth": 1,
                "hidden_size": 16,
                "intermediate_size": 32,
                "out_hidden_size": hiddenSize,
                "num_heads": 2,
                "patch_size": 2,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2,
                "num_position_embeddings": 16,
            ] as [String: Any],
        ]
        if let macaq { root[MACaQNativeLoader.configKey] = macaq }
        return try JSONSerialization.data(withJSONObject: root, options: [.sortedKeys])
    }

    static func writeSidecars(to dir: URL) throws {
        try Data(#"{"tokenizer_class": "Qwen2Tokenizer", "legacy": false}"#.utf8)
            .write(to: dir.appending(component: "tokenizer_config.json"))
        try Data(#"{"model": {"type": "BPE", "vocab": {"<unk>": 0, "a": 1, "b": 2, " ": 3}, "merges": [], "unk_token": "<unk>"}, "added_tokens": []}"#.utf8)
            .write(to: dir.appending(component: "tokenizer.json"))
        let preproc: [String: Any] = [
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "merge_size": 2,
            "patch_size": 2,
            "temporal_patch_size": 2,
            "image_processor_type": "Qwen2VLImageProcessorFast",
            "processor_class": "Qwen3VLProcessor",
            "size": ["shortest_edge": 65_536, "longest_edge": 16_777_216],
        ]
        try JSONSerialization.data(withJSONObject: preproc, options: [.sortedKeys])
            .write(to: dir.appending(component: "preprocessor_config.json"))
        try Data(#"{"processor_class": "Qwen3VLProcessor"}"#.utf8)
            .write(to: dir.appending(component: "processor_config.json"))
    }

    static func buildCheckpoint(
        at dir: URL,
        macaq: Bool,
        metadata: [String: String],
        lmHeadConfigKey: String = "lm_head"
    ) throws -> (configData: Data, model: MLXVLM.Qwen35) {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let quant: [String: Any] = [
            "bits": 4,
            "group_size": 64,
            "mode": "affine",
            "language_model.model.embed_tokens": ["bits": 6, "group_size": 64, "mode": "affine"] as [String: Any],
            lmHeadConfigKey: ["bits": 6, "group_size": 64, "mode": "affine"] as [String: Any],
        ]
        let baseConfigData = try configJSON(quantization: quant)
        let qwenCfg = try JSONDecoder.json5().decode(MLXVLM.Qwen35Configuration.self, from: baseConfigData)
        let model = withRandomState(MLXRandom.RandomState(seed: 1252)) { MLXVLM.Qwen35(qwenCfg) }
        try model.prepare()
        quantize(model: model as Module) { path, mod in
            if path == "language_model.model.embed_tokens" || path == "language_model.lm_head" {
                return (64, 6, .affine)
            }
            if !macaq, path.hasPrefix("language_model.model.layers."), mod is Linear {
                return (64, 4, .affine)
            }
            return nil
        }
        var macaqModules: [String: [String: Any]] = [:]
        if macaq {
            let spec = MACaQLayerSpec(bits: 4, groupSize: 64, mode: .affine, hadamardBlock: 64)
            var updates: [(String, Module)] = []
            for (path, mod) in model.leafModules().flattened()
            where path.hasPrefix("language_model.model.layers.") && mod is Linear && !(mod is Quantized) {
                guard let lin = mod as? Linear, lin.shape.1.isMultiple(of: 64) else { continue }
                updates.append((path, MACaQQuantizedLinear(replacing: lin, spec: spec)))
                macaqModules[path] = ["bits": 4, "group_size": 64, "mode": "affine", "hadamard_block": 64]
            }
            FlintModel.applyLeafModuleUpdates(updates, in: model)
        }
        eval(model)
        let rawParams = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let exported = unsanitizeForExport(rawParams)
        eval(Array(exported.values))
        try save(arrays: exported, metadata: metadata, url: dir.appending(component: "model.safetensors"))
        let macaqObj: [String: Any]? = macaq ? ["version": 1, "alpha": 1.0, "modules": macaqModules] : nil
        let finalConfigData = try configJSON(quantization: quant, macaq: macaqObj)
        try finalConfigData.write(to: dir.appending(component: "config.json"))
        try writeSidecars(to: dir)
        return (finalConfigData, model)
    }

    private static func unsanitizeForExport(_ params: [String: MLXArray]) -> [String: MLXArray] {
        let shiftedNormSuffixes = [
            ".input_layernorm.weight",
            ".post_attention_layernorm.weight",
            "model.norm.weight",
            ".q_norm.weight",
            ".k_norm.weight",
        ]
        var out: [String: MLXArray] = [:]
        for (key, value) in params {
            var k = key
            var v = value
            if k.hasPrefix("vision_tower.") {
                k = "model.visual." + k.dropFirst("vision_tower.".count)
            } else if k.hasPrefix("language_model.lm_head.") {
                k = "lm_head." + k.dropFirst("language_model.lm_head.".count)
            }
            if k.contains("conv1d.weight") && v.ndim == 3 && v.dim(-1) == 1 {
                v = v.movedAxis(source: 2, destination: 1)
            }
            if k.contains("patch_embed.proj.weight") && v.ndim == 5 && v.dim(-1) == 3 {
                v = v.transposed(0, 4, 1, 2, 3)
            }
            if shiftedNormSuffixes.contains(where: { key.hasSuffix($0) }) && v.ndim == 1 {
                v = v - MLXArray(1, dtype: v.dtype)
            }
            out[k] = v
        }
        return out
    }
}

@Suite("Lumine2 per-layer quantization prefix resolution and VLM loading", .serialized)
struct Lumine2PerLayerQuantizationTests {
    @Test("Bidirectional prefix resolution resolves lm_head, embed_tokens, skip, and ModelInspector overrides without falling back to default")
    func bidirectionalPrefixResolutionMatrix() throws {
        let cfgJSON = """
        {
          "model_type": "qwen3_5",
          "quantization": {
            "bits": 4,
            "group_size": 64,
            "mode": "affine",
            "lm_head": {"bits": 6, "group_size": 32, "mode": "affine"},
            "embed_tokens": {"bits": 8, "group_size": 64, "mode": "affine"},
            "language_model.model.layers.0.self_attn.o_proj": {"bits": 5, "group_size": 64, "mode": "affine"},
            "model.layers.0.mlp.gate_proj": false
          }
        }
        """
        let data = Data(cfgJSON.utf8)
        let perLayer = try #require(try JSONDecoder.json5().decode(BaseConfiguration.self, from: data).perLayerQuantization)

        #expect(perLayer.resolvedQuantization(layer: "language_model.lm_head")?.bits == 6)
        #expect(perLayer.resolvedQuantization(layer: "language_model.lm_head")?.groupSize == 32)
        #expect(perLayer.resolvedQuantization(layer: "lm_head")?.bits == 6)

        for embedKey in ["embed_tokens", "model.embed_tokens", "language_model.embed_tokens", "language_model.model.embed_tokens", "model.language_model.embed_tokens"] {
            #expect(perLayer.resolvedQuantization(layer: embedKey)?.bits == 8, "\(embedKey)")
        }

        #expect(perLayer.resolvedQuantization(layer: "model.layers.0.self_attn.o_proj")?.bits == 5)
        #expect(perLayer.resolvedQuantization(layer: "language_model.model.layers.0.self_attn.o_proj")?.bits == 5)

        if case .skip = perLayer.resolvedQuantizationOption(layer: "language_model.model.layers.0.mlp.gate_proj") {
            #expect(perLayer.resolvedQuantization(layer: "language_model.model.layers.0.mlp.gate_proj") == nil)
        } else {
            Issue.record("expected .skip option for language_model.model.layers.0.mlp.gate_proj")
        }

        #expect(perLayer.resolvedQuantization(layer: "language_model.model.layers.0.mlp.down_proj")?.bits == 4)
        #expect(perLayer.resolvedQuantization(layer: "vision_tower.blocks.0.attn.qkv")?.bits == 4)

        let rawJSON = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        let inspector = ModelInspector.QuantizationConfig(json: rawJSON)
        #expect(inspector.groupSize(forLayer: "language_model.lm_head") == 32)
        #expect(inspector.groupSize(forLayer: "lm_head") == 32)
    }

    @Test("Exact [rows, 768] 6-bit packed lm_head shape resolves under language_model.lm_head instead of 4-bit [rows, 512]")
    func exactLumine2PackedWidth768Vs512() throws {
        let host = Lumine2LMHeadHost(inFeatures: 4096, outFeatures: 8)
        let cfgJSON = """
        {
          "model_type": "qwen3_5",
          "quantization": {
            "bits": 4,
            "group_size": 64,
            "mode": "affine",
            "lm_head": {"bits": 6, "group_size": 64, "mode": "affine"}
          }
        }
        """
        let perLayer = try #require(try JSONDecoder.json5().decode(BaseConfiguration.self, from: Data(cfgJSON.utf8)).perLayerQuantization)
        try MACaQNativeLoader.installUntouchedQuantized(perLayer: perLayer, scaleKeys: ["lm_head.scales"], in: host)
        let lmHead = try #require(host.languageModel.lmHead as? QuantizedLinear)
        #expect(lmHead.bits == 6)
        #expect(lmHead.groupSize == 64)
        #expect(lmHead.weight.shape == [8, 768])

        let packed6 = MLXArray.zeros([8, 768], dtype: .uint32)
        let scales6 = MLXArray.ones([8, 64], dtype: .bfloat16)
        let biases6 = MLXArray.zeros([8, 64], dtype: .bfloat16)
        try host.update(parameters: ModuleParameters.unflattened([
            "language_model.lm_head.weight": packed6,
            "language_model.lm_head.scales": scales6,
            "language_model.lm_head.biases": biases6,
        ]), verify: [.all])
    }

    @Test("Lumine2-style MACaQ VLM checkpoint with top-level lm_head 6-bit override and format=mlx loads as MLXVLM.Qwen35 and runs")
    func lumine2MACaQVLMCheckpointLoadsAndRuns() async throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "lumine2-macaq-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }

        let dir = root.appending(component: "lumine2")
        _ = try Lumine2Fixture.buildCheckpoint(at: dir, macaq: true, metadata: ["format": "mlx"])

        let container = try #require(try await MACaQNativeLoader.loadContainer(from: dir, tokenizerLoader: DefaultTokenizerLoader()))
        let check = await container.perform { ctx -> (Bool, Int?, Int?, [Int], Bool) in
            let isVLM = ctx.model is MLXVLM.Qwen35
            let leaves = Dictionary(uniqueKeysWithValues: (ctx.model as Module).leafModules().flattened())
            let head = leaves["language_model.lm_head"] as? QuantizedLinear
            let embed = leaves["language_model.model.embed_tokens"] as? QuantizedEmbedding
            let tokens = MLXArray([Int32(1), Int32(2), Int32(3)]).reshaped([1, 3])
            let logits = ctx.model(LMInput.Text(tokens: tokens), cache: nil, state: nil).logits.asType(.float32)
            eval(logits)
            let finite = logits.asArray(Float.self).allSatisfy(\.isFinite)
            return (isVLM, head?.bits, embed?.bits, head?.weight.shape ?? [], finite)
        }
        #expect(check.0)
        #expect(check.1 == 6)
        #expect(check.2 == 6)
        #expect(check.3 == [32, 12])
        #expect(check.4)

        let engine = MLXInferenceEngine()
        try await engine.load(modelPath: dir.path)
        let loadedIsVLM = await engine.container?.perform { $0.model is MLXVLM.Qwen35 } ?? false
        #expect(loadedIsVLM)
        await engine.unload()
    }

    @Test("Standard MLX VLM checkpoint with top-level lm_head 6-bit override passes ModelDeepCheck, WeightConverter, and resident loader")
    func standardMLXVLMTopLevelLMHeadLoadsAndChecks() async throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "lumine2-std-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }

        for (tag, meta) in [("no-meta", [String: String]()), ("mlx-meta", ["format": "mlx"])] {
            let dir = root.appending(component: tag)
            let (cfgData, _) = try Lumine2Fixture.buildCheckpoint(at: dir, macaq: false, metadata: meta)
            let shardURL = dir.appending(component: "model.safetensors")
            let shardSize = (try FileManager.default.attributesOfItem(atPath: shardURL.path)[.size] as? Int64) ?? 0
            let header = try ModelInspector.readSafetensors(at: shardURL, fileSize: shardSize).get()
            let problems = await ModelDeepCheck.loadProblems(configuration: cfgData, tensors: header.tensors, metadata: header.metadata)
            #expect(problems.isEmpty, "\(tag): \(problems)")

            let container = try await ModelContainerLoadRequest.loadResidentContainer(from: dir, tokenizerLoader: DefaultTokenizerLoader())
            let (isVLM, headBits, headShape) = await container.perform { ctx in
                let leaves = Dictionary(uniqueKeysWithValues: (ctx.model as Module).leafModules().flattened())
                let head = leaves["language_model.lm_head"] as? QuantizedLinear
                return (ctx.model is MLXVLM.Qwen35, head?.bits, head?.weight.shape ?? [])
            }
            #expect(isVLM, "\(tag)")
            #expect(headBits == 6, "\(tag)")
            #expect(headShape == [32, 12], "\(tag)")
        }

        let prefixedDir = root.appending(component: "prefixed-cfg-unprefixed-weights")
        _ = try Lumine2Fixture.buildCheckpoint(
            at: prefixedDir, macaq: false, metadata: ["format": "mlx"], lmHeadConfigKey: "language_model.lm_head")
        let layoutRawCfg = try Data(contentsOf: prefixedDir.appending(component: "config.json"))
        let layoutCfgJSON = try #require(JSONSerialization.jsonObject(with: layoutRawCfg) as? [String: Any])
        let layout = try SourceLayout(directory: prefixedDir, config: layoutCfgJSON, configData: layoutRawCfg)
        var arrays = try loadArrays(url: prefixedDir.appending(component: "model.safetensors"))
        let packedLMHead = try #require(try layout.packed("lm_head.weight", taking: &arrays))
        #expect(packedLMHead.quantization.bits == 6)
    }

    @Test("BasisTransformConverter and StaticW4A8NativeLoader resolve bidirectional language_model prefix overrides")
    func basisTransformAndStaticW4A8ResolveOverrides() throws {
        let w = withRandomState(MLXRandom.RandomState(seed: 1253)) {
            MLXRandom.normal([8, 64], dtype: .bfloat16)
        }
        let (wq, scales, rawBiases) = MLX.quantized(w, groupSize: 64, bits: 6, mode: .affine)
        let biases = try #require(rawBiases)
        let ref = MLX.dequantized(wq, scales: scales, biases: biases, groupSize: 64, bits: 6, mode: .affine, dtype: .float32)
        eval(wq, scales, biases, ref)

        let cfgJSON = """
        {
          "model_type": "qwen3_5",
          "quantization": {
            "bits": 4,
            "group_size": 64,
            "mode": "affine",
            "lm_head": {"bits": 6, "group_size": 64, "mode": "affine"}
          }
        }
        """
        let perLayer = try #require(try JSONDecoder.json5().decode(BaseConfiguration.self, from: Data(cfgJSON.utf8)).perLayerQuantization)
        let ctx = BasisTransformConverter.UntouchedQuantizedContext(perLayer: perLayer)
        let (decoded, count) = BasisTransformConverter.decodeUntouchedQuantized(
            base: "language_model.lm_head",
            tensor: wq,
            scales: scales,
            arrays: ["language_model.lm_head.scales": scales, "language_model.lm_head.biases": biases],
            dtype: .float32,
            context: ctx)
        eval(decoded)
        #expect(count == 3)
        let diff = abs(decoded - ref).max().item(Float.self)
        #expect(diff < 1e-4)

        let host = Lumine2LMHeadHost(inFeatures: 64, outFeatures: 8)
        let w4a8JSON = """
        {
          "model_type": "qwen3_5",
          "quantization": {
            "bits": 4,
            "group_size": 64,
            "mode": "affine",
            "lm_head": {"bits": 8, "group_size": 64, "mode": "affine"}
          }
        }
        """
        let w4a8PerLayer = try #require(try JSONDecoder.json5().decode(BaseConfiguration.self, from: Data(w4a8JSON.utf8)).perLayerQuantization)
        try StaticW4A8NativeLoader.install(in: host, perLayer: w4a8PerLayer, actScaleShapes: ["lm_head": [64]])
        let installed = try #require(host.languageModel.lmHead as? StaticW4A8Linear)
        #expect(installed.bits == 8)
    }
}
