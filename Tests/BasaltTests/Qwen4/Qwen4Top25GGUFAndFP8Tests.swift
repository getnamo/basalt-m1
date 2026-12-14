import BasaltCLI
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum Qwen4GGUFTestFixtures {
    static let nestedHFConfig = """
    {
      "architectures": ["Qwen4MoeForConditionalGeneration"],
      "model_type": "qwen4_moe",
      "text_config": {
        "model_type": "qwen4_moe_text",
        "vocab_size": 256,
        "eos_token_id": 255,
        "hidden_size": 64,
        "intermediate_size": 64,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 32,
        "linear_value_head_dim": 16,
        "linear_conv_kernel_dim": 4,
        "hc_count": 4,
        "hc_lowrank": 64,
        "indexer_n_heads": 2,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 32,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 32,
        "shared_expert_intermediate_size": 32,
        "ple_layer_ids": [2],
        "ple_embed_dim": 256,
        "ngram_vocab_size_base": 31,
        "ngram_size": 3,
        "heads_per_ngram": 2,
        "split_ngram_parts": 4,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
      },
      "vision_config": { "hidden_size": 64 }
    }
    """

    static func encodeGGUF(
        architecture: String,
        blockCount: Int,
        tensors: [GGUFImportTests.Tensor]
    ) -> Data {
        var data = Data()
        func put<T: FixedWidthInteger>(_ v: T) { withUnsafeBytes(of: v.littleEndian) { data.append(contentsOf: $0) } }
        func str(_ s: String) { put(UInt64(s.utf8.count)); data.append(contentsOf: Array(s.utf8)) }
        let meta: [(String, UInt32, () -> Void)] = [
            ("general.alignment", 4, { put(UInt32(32)) }),
            ("general.architecture", 8, { str(architecture) }),
            ("\(architecture).block_count", 4, { put(UInt32(blockCount)) }),
            ("\(architecture).embedding_length", 4, { put(UInt32(64)) }),
            ("\(architecture).attention.head_count", 4, { put(UInt32(4)) }),
            ("\(architecture).attention.head_count_kv", 4, { put(UInt32(2)) }),
            ("\(architecture).attention.key_length", 4, { put(UInt32(32)) }),
            ("\(architecture).ssm.conv_kernel", 4, { put(UInt32(4)) }),
            ("\(architecture).ssm.state_size", 4, { put(UInt32(32)) }),
            ("\(architecture).ssm.group_count", 4, { put(UInt32(2)) }),
            ("\(architecture).ssm.time_step_rank", 4, { put(UInt32(4)) }),
            ("\(architecture).ssm.inner_size", 4, { put(UInt32(64)) }),
            ("\(architecture).hc_count", 4, { put(UInt32(4)) }),
            ("\(architecture).hc_lowrank", 4, { put(UInt32(64)) })
        ]
        put(GGUFFile.magic); put(UInt32(3)); put(UInt64(tensors.count)); put(UInt64(meta.count))
        for (k, t, fn) in meta { str(k); put(t); fn() }
        var offset = 0
        for t in tensors {
            str(t.name); put(UInt32(t.dims.count))
            for d in t.dims { put(UInt64(d)) }
            put(t.type.rawValue); put(UInt64(offset))
            offset += (t.bytes.count + 31) / 32 * 32
        }
        data.append(contentsOf: [UInt8](repeating: 0, count: (32 - data.count % 32) % 32))
        for t in tensors {
            data.append(contentsOf: t.bytes)
            data.append(contentsOf: [UInt8](repeating: 0, count: (32 - t.bytes.count % 32) % 32))
        }
        return data
    }

    private static func shouldQuantizeQ8(_ name: String, dims: [Int]) -> Bool {
        guard dims.count >= 2, dims[0] % 32 == 0 else { return false }
        if dims.count == 3 { return true }
        let skip = ["norm", "gate_inp", "conv1d", "ssm_alpha", "ssm_beta"]
        return !skip.contains { name.contains($0) }
    }

    static func tensorBytes(_ name: String, shape: [Int], seed: Int) -> GGUFImportTests.Tensor {
        let dims = shape.count == 1 ? shape : (shape.count == 2 ? [shape[1], shape[0]] : [shape[2], shape[1], shape[0]])
        let count = dims.reduce(1, *)
        if shouldQuantizeQ8(name, dims: dims) {
            let bytes = GGUFKernelTests.blocks(.q8_0, count: count / 32, seed: UInt64(seed), scale: 0.004)
            return GGUFImportTests.Tensor(name: name, type: .q8_0, dims: dims, bytes: bytes)
        }
        var gen = SystemRandomNumberGenerator()
        let vals: [Float] = (0 ..< count).map { _ in
            if name.hasSuffix("ssm_a") { return -Float.random(in: 0.5 ... 2.0, using: &gen) }
            if name.contains("norm") { return 1 + Float.random(in: -0.05 ... 0.05, using: &gen) }
            return Float.random(in: -0.04 ... 0.04, using: &gen)
        }
        return GGUFImportTests.Tensor(name: name, type: .f32, dims: dims, bytes: GGUFImportTests.floats(vals))
    }

    private static let combinedSuffixes = Set([
        "hc_attn_down_inject.weight", "hc_attn_down.weight", "hc_attn_inject.weight",
        "hc_ffn_down_inject.weight", "hc_ffn_down.weight", "hc_ffn_inject.weight",
        "attn_qkv_gate.weight", "attn_qkv.weight", "attn_gate.weight",
        "ssm_beta_alpha.weight", "ssm_beta.weight", "ssm_alpha.weight",
        "indexer.qk_proj.weight", "indexer.q_proj.weight", "indexer.k_proj.weight",
        "ple_conv1d.weight", "ple_key.weight", "ple_value.weight",
        "ple_norm_conv.weight", "ple_norm_key.weight", "ple_norm_query.weight"
    ])

    private static func appendLayerGGUFSpecs(layer: Int, params: [String: [Int]], into specs: inout [(String, [Int])]) {
        let p = "model.layers.\(layer)."
        for map in [GGUFQwen4ExpLayout.sharedNames, GGUFQwen4ExpLayout.linearNames, GGUFQwen4ExpLayout.indexedNames] {
            for (g, m) in map where !combinedSuffixes.contains(g) {
                if let shape = params[p + m] { specs.append(("blk.\(layer).\(g)", shape)) }
            }
        }
        if let d = params["\(p)attn_hyper_connection.input_mix_weight_down.weight"],
           let j = params["\(p)attn_hyper_connection.block_inject_weight.weight"] {
            specs.append(("blk.\(layer).hc_attn_down_inject.weight", [d[0] + j[0], d[1]]))
        }
        if let d = params["\(p)mlp_hyper_connection.input_mix_weight_down.weight"],
           let j = params["\(p)mlp_hyper_connection.block_inject_weight.weight"] {
            specs.append(("blk.\(layer).hc_ffn_down_inject.weight", [d[0] + j[0], d[1]]))
        }
        if let qkv = params["\(p)linear_attn.in_proj_qkv.weight"], let z = params["\(p)linear_attn.in_proj_z.weight"] {
            specs.append(("blk.\(layer).attn_qkv_gate.weight", [qkv[0] + z[0], qkv[1]]))
        }
        if let b = params["\(p)linear_attn.in_proj_b.weight"], let a = params["\(p)linear_attn.in_proj_a.weight"] {
            specs.append(("blk.\(layer).ssm_beta_alpha.weight", [b[0] + a[0], b[1]]))
        }
        if let qk = params["\(p)self_attn.indexer.index_qk_proj.weight"] {
            let qRows = qk[0] * 2 / 3
            specs.append(("blk.\(layer).indexer.q_proj.weight", [qRows, qk[1]]))
            specs.append(("blk.\(layer).indexer.k_proj.weight", [qk[0] - qRows, qk[1]]))
        }
        if let conv = params["\(p)ple.conv1d.weight"] {
            specs.append(("blk.\(layer).ple_conv1d.weight", [conv[0], conv[1]]))
            specs.append(("blk.\(layer).ple_key.weight", params["\(p)ple.key_proj.weight"]!))
            specs.append(("blk.\(layer).ple_value.weight", params["\(p)ple.value_proj.weight"]!))
            specs.append(("blk.\(layer).ple_norm_conv.weight", params["\(p)ple.norm_conv.weight"]!))
            specs.append(("blk.\(layer).ple_norm_key.weight", params["\(p)ple.norm_key.weight"]!))
            specs.append(("blk.\(layer).ple_norm_query.weight", params["\(p)ple.norm_query.weight"]!))
        }
    }

    static func buildSyntheticQwen4MoeGGUF(from model: Module) -> [GGUFImportTests.Tensor] {
        let params = Dictionary(uniqueKeysWithValues: model.parameters().flattened().map { ($0.0, $0.1.shape) })
        var specs: [(String, [Int])] = [
            ("token_embd.weight", params["model.embed_tokens.weight"]!),
            ("output.weight", params["lm_head.weight"]!),
            ("output_hc_norm.weight", params["model.hyper_connection_mixer.hc_norm.weight"]!),
            ("output_hc_down.weight", params["model.hyper_connection_mixer.input_mix_weight_down.weight"]!),
            ("output_hc_up.weight", params["model.hyper_connection_mixer.input_mix_weight_up.weight"]!)
        ]
        for layer in 0 ..< 4 { appendLayerGGUFSpecs(layer: layer, params: params, into: &specs) }
        let pleHeads = (0 ..< 4).compactMap { params["model.layers.1.ple.ple_embedding.ngram_embedding.\($0).weight"] }
        if pleHeads.count == 4 {
            specs.append(("per_layer_token_embd.weight", [pleHeads.reduce(0) { $0 + $1[0] }, pleHeads[0][1]]))
        }
        specs.append(("blk.4.nextn.enorm.weight", [64]))
        return specs.sorted { $0.0 < $1.0 }.enumerated().map { tensorBytes($1.0, shape: $1.1, seed: $0 + 1) }
    }
}

private enum Qwen4FP8TestFixtures {
    static let qwen4FP8Config = """
    {
      "architectures": ["Qwen4MoeForConditionalGeneration"],
      "model_type": "qwen4_moe",
      "quantization_config": {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [128, 128]
      },
      "text_config": {
        "model_type": "qwen4_moe_text",
        "vocab_size": 256,
        "hidden_size": 64,
        "intermediate_size": 64,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 32,
        "linear_value_head_dim": 16,
        "linear_conv_kernel_dim": 4,
        "hc_count": 4,
        "hc_lowrank": 64,
        "indexer_n_heads": 2,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 32,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 32,
        "shared_expert_intermediate_size": 32,
        "ple_layer_ids": [2],
        "ple_embed_dim": 256,
        "ngram_vocab_size_base": 31,
        "ngram_size": 3,
        "heads_per_ngram": 2,
        "split_ngram_parts": 4,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
      }
    }
    """

    static func quantizeBlockFP8(
        _ array: MLXArray,
        blockSize: (Int, Int)
    ) -> (weight8: MLXArray, scaleInv: MLXArray, reference: MLXArray) {
        let f = array.asType(.float32)
        if f.ndim == 2 {
            let (rows, cols) = (f.dim(0), f.dim(1))
            let bm = blockSize.0
            let bn = blockSize.1
            let rb = (rows + bm - 1) / bm
            let cb = (cols + bn - 1) / bn
            let padR = rb * bm - rows
            let padC = cb * bn - cols
            let padded = (padR > 0 || padC > 0) ? MLX.padded(f, widths: [.init((0, padR)), .init((0, padC))]) : f
            let tiled = padded.reshaped([rb, bm, cb, bn])
            let scale = MLX.maximum(abs(tiled).max(axes: [1, 3]) / Float(448.0), MLXArray(Float(1e-6)))
            let qTiles = MLX.toFP8(tiled / scale.reshaped([rb, 1, cb, 1]))
            let w8 = qTiles.reshaped([rb * bm, cb * bn])[0 ..< rows, 0 ..< cols]
            let dqTiles = MLX.fromFP8(qTiles, dtype: .float32) * scale.reshaped([rb, 1, cb, 1])
            let ref = dqTiles.reshaped([rb * bm, cb * bn])[0 ..< rows, 0 ..< cols].asType(.bfloat16)
            return (w8, scale, ref)
        }
        let experts = f.dim(0)
        var wList: [MLXArray] = []
        var sList: [MLXArray] = []
        var rList: [MLXArray] = []
        for e in 0 ..< experts {
            let (w, s, r) = quantizeBlockFP8(f[e], blockSize: blockSize)
            wList.append(w); sList.append(s); rList.append(r)
        }
        return (stacked(wList, axis: 0), stacked(sList, axis: 0), stacked(rList, axis: 0))
    }

    static func buildFP8Checkpoint(from reference: Qwen4ExpModel) -> (raw: [String: MLXArray], expected: [String: MLXArray]) {
        var raw: [String: MLXArray] = [:]
        var expected: [String: MLXArray] = [:]
        let flat = Dictionary(uniqueKeysWithValues: reference.parameters().flattened())
        let plePrefix = "model.layers.1.ple.ple_embedding.ngram_embedding"
        let pleHeads = (0 ..< 4).compactMap { flat["\(plePrefix).\($0).weight"] }
        if pleHeads.count == 4 {
            let scale = MLXArray([Float(0.02)]).asType(.bfloat16)
            let full = concatenated(pleHeads, axis: 0)
            let q = MLX.toFP8(full.asType(.float32) / scale.asType(.float32))
            raw["\(plePrefix).weight_scale"] = scale
            let chunkRows = (full.dim(0) + 3) / 4
            for shard in 0 ..< 4 {
                let lo = shard * chunkRows
                let hi = min(full.dim(0), lo + chunkRows)
                raw["\(plePrefix).shard_\(shard).weight"] = q[lo ..< hi]
            }
            let dq = (MLX.fromFP8(q, dtype: .float32) * scale.asType(.float32)).asType(.bfloat16)
            var offset = 0
            for (h, head) in pleHeads.enumerated() {
                expected["\(plePrefix).\(h).weight"] = dq[offset ..< (offset + head.dim(0))]
                offset += head.dim(0)
            }
        }
        for (key, value) in flat where !key.hasPrefix(plePrefix + ".") {
            if value.ndim >= 2, (key.contains("switch_mlp") || key.contains("o_proj.weight") || key.contains("out_proj.weight")) {
                let (w8, inv, ref) = quantizeBlockFP8(value, blockSize: (128, 128))
                raw[key] = w8
                raw[key + "_scale_inv"] = inv
                expected[key] = ref
                continue
            }
            raw[key] = value.asType(.bfloat16)
            expected[key] = value.asType(.bfloat16)
        }
        return (raw, expected)
    }
}

@Suite("Qwen4 Top-25 GGUF qwen4moe import, streaming, and [128,128] FP8 sanitize (#1251)", .serialized)
struct Qwen4Top25GGUFAndFP8Tests {
    @Test("GGUFQwen4ExpLayout recognizes qwen4moe/qwen4_moe/qwen4exp variants and flattens nested template")
    func layoutRecognitionAndTemplateFlattening() throws {
        for arch in ["qwen4exp", "qwen4moe", "qwen4_moe", "qwen4-moe", "qwen4_moe_text"] {
            #expect(GGUFQwen4ExpLayout.matches(architecture: arch, metadata: [:]))
        }
        #expect(!GGUFQwen4ExpLayout.matches(architecture: "qwen35", metadata: [:]))

        let dir = FileManager.default.temporaryDirectory.appending(path: "q4-template-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try Data(Qwen4GGUFTestFixtures.nestedHFConfig.utf8).write(to: dir.appending(path: "config.json"))
        let layout = try #require(try GGUFImporter.layout(template: dir) as? GGUFQwen4ExpLayout)
        #expect(layout.hiddenLayers == 4)
        #expect(layout.hcCount == 4 && layout.hcLowrank == 64)
        #expect(layout.plan(GGUFTensor(name: "blk.4.nextn.enorm.weight", type: .f32, dims: [64], offset: 0)) == nil)
        let hcPlan = try #require(layout.plan(GGUFTensor(name: "blk.0.hc_attn_down_inject.weight", type: .q8_0, dims: [64, 320], offset: 0)))
        #expect(hcPlan.target == "model.layers.0.attn_hyper_connection.input_mix_weight_down.weight")
        let outUp = try #require(layout.plan(GGUFTensor(name: "output_hc_up.weight", type: .q8_0, dims: [64, 256], offset: 0)))
        #expect(outUp.target == "model.hyper_connection_mixer.input_mix_weight_up.weight")
    }

    @Test("Synthetic qwen4moe GGUF imports directly via GGUFImporter, enables stackedExperts, and streams cleanly")
    func qwen4MoeGGUFImportAndStreamingParity() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "q4-gguf-e2e-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let template = root.appending(path: "template")
        try FileManager.default.createDirectory(at: template, withIntermediateDirectories: true)
        try Data(Qwen4GGUFTestFixtures.nestedHFConfig.utf8).write(to: template.appending(path: "config.json"))
        try Data("{}".utf8).write(to: template.appending(path: "tokenizer_config.json"))

        let reference = try TinyModel.make(.qwen4Moe)
        let ggufURL = root.appending(path: "tiny-qwen4moe.gguf")
        let tensors = Qwen4GGUFTestFixtures.buildSyntheticQwen4MoeGGUF(from: reference)
        try Qwen4GGUFTestFixtures.encodeGGUF(architecture: "qwen4moe", blockCount: 5, tensors: tensors).write(to: ggufURL)

        let gguf = try GGUFFile(url: ggufURL)
        #expect(gguf.metadata["general.architecture"] == .string("qwen4moe"))
        let layout = try #require(try GGUFImporter.layout(template: template) as? GGUFQwen4ExpLayout)
            .withHiddenLayers(4)
            .withHyperConnection(count: 4, lowrank: 64)

        let nativeOut = root.appending(path: "native")
        _ = try GGUFImporter(file: gguf, layout: layout, grid: .native).run(output: nativeOut, template: template)
        let cfg = try #require(JSONSerialization.jsonObject(with: Data(contentsOf: nativeOut.appending(path: "config.json"))) as? [String: Any])
        #expect(cfg["model_type"] as? String == "qwen4_moe_text")
        #expect(cfg["vision_config"] == nil)
        #expect(cfg["language_model_only"] as? Bool == true)
        #expect(ModelFitAnalyzer.stackedExperts(in: nativeOut) != nil)

        let directPlan = try ExpertPlan(model: reference, ggufURLs: [ggufURL], modelType: "qwen4moe")
        #expect(directPlan.layouts.count == 12)

        let resident = try #require(try await GGUFNativeLoader.loadContainer(from: nativeOut, tokenizerLoader: ByteTokenizerLoader()))
        let streamed = try #require(try await ExpertStreamingLoader.loadContainer(
            from: nativeOut,
            streaming: ExpertStreaming(cacheBytes: ByteCount(1 << 20)),
            kvBytes: .zero,
            tokenizerLoader: ByteTokenizerLoader()
        ))
        let prompt = TinyModel.tokens("qwen4moe gguf streaming")
        let residentTokens = try await resident.perform { ctx in try CacheBlendQualityTests.greedy(prompt, count: 6, model: ctx.model) }
        let streamedTokens = try await streamed.perform { ctx in try CacheBlendQualityTests.greedy(prompt, count: 6, model: ctx.model) }
        #expect(residentTokens == streamedTokens)
    }

    @Test("Qwen/Qwen4-35B-A3B-FP8 config decodes cleanly, UniversalSourceReader reports hf:mxfp8, and sanitize matches dequantized reference")
    func fp8ConfigDetectionAndBlockDequantParity() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "q4-fp8-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try Data(Qwen4FP8TestFixtures.qwen4FP8Config.utf8).write(to: dir.appending(path: "config.json"))

        let base = try JSONDecoder().decode(BaseConfiguration.self, from: Data(Qwen4FP8TestFixtures.qwen4FP8Config.utf8))
        #expect(base.perLayerQuantization == nil)
        let q4Cfg = try JSONDecoder().decode(Qwen4ExpConfiguration.self, from: Data(Qwen4FP8TestFixtures.qwen4FP8Config.utf8))
        #expect(q4Cfg.fp8BlockSize.map { $0.0 == 128 && $0.1 == 128 } == true)

        let reference = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        let (rawFP8, expectedWeights) = Qwen4FP8TestFixtures.buildFP8Checkpoint(from: reference)
        try MLX.save(arrays: rawFP8, url: dir.appending(path: "model.safetensors"))

        let detected = try UniversalSourceReader.detect(at: dir)
        #expect(detected.format == "hf:mxfp8")
        #expect(UniversalSourceReader.hfMXFP8BlockSize(at: dir) == (128, 128))

        let fp8Model = Qwen4ExpModel(q4Cfg)
        let sanitized = fp8Model.sanitize(weights: rawFP8)
        #expect(sanitized.keys.contains { $0.hasSuffix("_scale_inv") || $0.contains("ngram_embedding.weight_scale") } == false)
        #expect(sanitized["model.layers.0.mlp.switch_mlp.gate_proj.weight"]?.dtype == DType.bfloat16)
        #expect(sanitized["model.layers.1.ple.ple_embedding.ngram_embedding.0.weight"]?.dtype == DType.bfloat16)

        try fp8Model.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.noUnusedKeys, .shapeMismatch])
        let expectedModel = Qwen4ExpModel(q4Cfg)
        let expectedSanitized = expectedModel.sanitize(weights: expectedWeights)
        try expectedModel.update(parameters: ModuleParameters.unflattened(expectedSanitized), verify: [.noUnusedKeys, .shapeMismatch])
        eval(fp8Model, expectedModel)

        let input = MLXArray(TinyModel.tokens("fp8 block 128 parity").map(Int32.init))[.newAxis]
        let diff = GGUFKernelTests.relativeError(fp8Model(input, cache: nil), expectedModel(input, cache: nil).asType(.float32))
        #expect(diff < 1e-4)
        #expect(try CacheBlendQualityTests.greedy(TinyModel.tokens("fp8 parity"), count: 6, model: fp8Model)
            == CacheBlendQualityTests.greedy(TinyModel.tokens("fp8 parity"), count: 6, model: expectedModel))
    }
}
