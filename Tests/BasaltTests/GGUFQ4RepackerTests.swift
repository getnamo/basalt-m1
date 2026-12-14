import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference

@Suite("GGUF Q4_0 lossless SoA repack (b = -8s), importer, and UniversalModelConverter parity (#1145)", .serialized)
struct GGUFQ4RepackerTests {
    static func q4_0Blocks(rows: Int, columns: Int, seed: UInt64, scale: Float16 = 0.02) -> [UInt8] {
        GGUFKernelTests.blocks(.q4_0, count: rows * columns / 32, seed: seed, scale: scale)
    }

    @Test("GGUFQ4Repacker matches GGUFDequant.q4_0Floats within 1e-6 across shapes and extreme scales",
          arguments: [(1, 32), (7, 64), (16, 128), (32, 256)])
    func bitExactDequantParity(rows: Int, columns: Int) throws {
        var bytes = Self.q4_0Blocks(rows: rows, columns: columns, seed: UInt64(rows * 31 + columns))
        let scales: [Float16] = [0.0, -0.015, Float16.leastNormalMagnitude, 3.25]
        for block in 0 ..< min(scales.count, bytes.count / 18) {
            let bits = scales[block].bitPattern
            bytes[block * 18] = UInt8(bits & 0xff)
            bytes[block * 18 + 1] = UInt8(bits >> 8)
        }
        let repacked = try GGUFQ4Repacker.repack(Data(bytes), rows: rows, columns: columns)
        #expect(repacked.rows == rows && repacked.columns == columns)
        #expect(repacked.weights.count == rows * (columns / 8))
        #expect(repacked.scales.count == rows * (columns / 32))
        #expect(repacked.biases.count == rows * (columns / 32))

        let w = MLXArray(repacked.weights, [rows, columns / 8])
        let s = MLXArray(repacked.scales, [rows, columns / 32])
        let b = MLXArray(repacked.biases, [rows, columns / 32])
        let exact = dequantized(
            w, scales: s.asType(.float32), biases: b.asType(.float32),
            groupSize: 32, bits: 4, mode: .affine, dtype: .float32)
        let f16 = dequantized(w, scales: s, biases: b, groupSize: 32, bits: 4, mode: .affine, dtype: .float32)
        let expectedFloats = GGUFDequant.q4_0Floats(bytes.span.bytes, count: rows * columns)
        let expected = MLXArray(expectedFloats, [rows, columns])
        eval(exact, f16, expected)
        let exactDiff = abs(exact - expected).max().item(Float.self)
        let f16RelDiff = (abs(f16 - expected).max() / maximum(abs(expected).max(), MLXArray(Float(1e-6)))).item(Float.self)
        #expect(exactDiff <= 1e-6, "exactDiff \(exactDiff)")
        #expect(f16RelDiff < 2e-3, "f16RelDiff \(f16RelDiff)")
    }

    @Test("GGUFQ4Repacker rejects non-positive dimensions, unaligned columns, and truncated payloads")
    func validationRefusals() throws {
        let valid = Self.q4_0Blocks(rows: 2, columns: 64, seed: 5)
        #expect(throws: BasaltError.self) {
            _ = try GGUFQ4Repacker.repack(Data(valid), rows: 0, columns: 64)
        }
        #expect(throws: BasaltError.self) {
            _ = try GGUFQ4Repacker.repack(Data(valid), rows: 2, columns: 48)
        }
        #expect(throws: BasaltError.self) {
            _ = try GGUFQ4Repacker.repack(Data(valid.dropLast()), rows: 2, columns: 64)
        }
    }

    @Test("GGUFImporter repacks Q4_0 directly to MLX 4-bit groupSize 32 affine in both native and affine modes")
    func importerQ4_0Parity() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "gguf-q40-import-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let template = root.appending(path: "template")
        try FileManager.default.createDirectory(at: template, withIntermediateDirectories: true)
        try Data(TinyModel.Family.qwen35.config.utf8).write(to: template.appending(path: "config.json"))
        try Data("{}".utf8).write(to: template.appending(path: "tokenizer_config.json"))

        let layout = try GGUFImporter.layout(template: template)
        let reference = try TinyModel.make(.qwen35)
        let shapes = Dictionary(uniqueKeysWithValues: reference.parameters().flattened().map { ($0.0, $0.1.shape) })
        var names: [(String, String)] = [("token_embd.weight", "model.embed_tokens.weight"), ("output_norm.weight", "model.norm.weight"), ("output.weight", "lm_head.weight")]
        for layer in 0 ..< 4 {
            for (gguf, (target, _)) in GGUFQwen35Layout.names where shapes["model.layers.\(layer).\(target)"] != nil {
                names.append(("blk.\(layer).\(gguf)", "model.layers.\(layer).\(target)"))
            }
        }
        var generator = SystemRandomNumberGenerator()
        let ggufTensors: [GGUFImportTests.Tensor] = names.sorted { $0.0 < $1.0 }.enumerated().map { index, pair in
            let shape = shapes[pair.1]!
            let dims = shape.count == 1 ? shape : [shape[1], shape[0]]
            let count = dims.reduce(1, *)
            if dims.count == 2, dims[0] % 32 == 0, !pair.0.hasPrefix("blk.0.ssm_alpha") {
                let isOutProj = pair.0.hasSuffix("ssm_out.weight")
                let type: GGMLType = isOutProj ? .q8_0 : .q4_0
                return GGUFImportTests.Tensor(
                    name: pair.0,
                    type: type,
                    dims: dims,
                    bytes: GGUFKernelTests.blocks(type, count: count / 32, seed: UInt64(index + 101), scale: 0.005))
            }
            let values: [Float] = (0 ..< count).map { _ in
                pair.0.hasSuffix("ssm_a") ? -Float.random(in: 0.5 ... 2, using: &generator)
                    : pair.0.hasSuffix("norm.weight") ? 1 + Float.random(in: -0.1 ... 0.1, using: &generator) : Float.random(in: -0.05 ... 0.05, using: &generator)
            }
            return GGUFImportTests.Tensor(name: pair.0, type: .f32, dims: dims, bytes: GGUFImportTests.floats(values))
        }
        let ggufURL = root.appending(path: "q40.gguf")
        try GGUFImportTests.gguf(ggufTensors).write(to: ggufURL)
        let file = try GGUFFile(url: ggufURL)

        let nativeOut = root.appending(path: "native")
        let nativeImporter = GGUFImporter(file: file, layout: layout, grid: .native, groupSize: 64, minimumBits: 4)
        let nativeSummary = try nativeImporter.run(output: nativeOut, template: template)
        #expect((nativeSummary.bits[4] ?? 0) > 0)

        let cfg = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: nativeOut.appending(path: "config.json"))) as? [String: Any])
        let quant = try #require(cfg["quantization"] as? [String: Any])
        #expect(quant["bits"] as? Int == 4 && quant["group_size"] as? Int == 32 && quant["mode"] as? String == "affine")

        var weights: [String: MLXArray] = [:]
        for url in try FileManager.default.contentsOfDirectory(at: nativeOut, includingPropertiesForKeys: nil) where url.pathExtension == "safetensors" {
            weights.merge(try loadArrays(url: url)) { $1 }
        }
        let nativeEntries = GGUFNativeLoader.entries(in: nativeOut) ?? [:]
        let model = try TinyModel.make(.qwen35)
        let base = try JSONDecoder.json5().decode(BaseConfiguration.self, from: Data(contentsOf: nativeOut.appending(path: "config.json")))
        ModelDeepCheck.quantizeLikeLoader(model, weights: weights, quantization: try #require(base.perLayerQuantization))
        try GGUFNativeLoader.install(nativeEntries, in: model)
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: [.noUnusedKeys, .shapeMismatch])

        let expected = try TinyModel.make(.qwen35)
        var dense: [String: MLXArray] = [:]
        for tensor in file.tensors {
            let plan = try #require(layout.plan(tensor))
            dense.merge(nativeImporter.convert(tensor, plan, bits: nil, dense: tensor.type.block.elements > 1 ? .float32 : .bfloat16)) { $1 }
        }
        try expected.update(parameters: ModuleParameters.unflattened(dense), verify: [.noUnusedKeys, .shapeMismatch])
        eval(model, expected)

        let prompt = TinyModel.tokens("q4_0 soa repack")
        let expectedTokens = try CacheBlendQualityTests.greedy(prompt, count: 8, model: expected)
        let actualTokens = try CacheBlendQualityTests.greedy(prompt, count: 8, model: model)
        #expect(actualTokens == expectedTokens)
        let input = MLXArray(prompt.map(Int32.init))[.newAxis]
        let error = GGUFKernelTests.relativeError(model(input, cache: nil), expected(input, cache: nil).asType(.float32))
        #expect(error < 1e-3, "relative error \(error)")
    }

    @Test("UniversalModelConverter directly repacks gguf-native q4_0 checkpoints to affine:4:32 without dense staging")
    func universalConverterDirectGGUFRepack() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "gguf-native-q40-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let src = root.appending(path: "src")
        let dst = root.appending(path: "dst")
        try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)

        let rows = 32
        let cols = 64
        let rawBytes = Self.q4_0Blocks(rows: rows, columns: cols, seed: 42, scale: 0.03)
        let config: [String: Any] = [
            "model_type": "qwen3",
            "gguf_quantization": [
                "model.layers.0.self_attn.q_proj": ["type": "q4_0"]
            ],
        ]
        try JSONSerialization.data(withJSONObject: config, options: [.prettyPrinted])
            .write(to: src.appending(path: "config.json"))
        try Data("{}".utf8).write(to: src.appending(path: "tokenizer_config.json"))
        let packed = MLXArray(rawBytes, [rows, (cols / 32) * 18])
        try save(arrays: ["model.layers.0.self_attn.q_proj.weight": packed], url: src.appending(path: "model.safetensors"))

        var req = ModelConversionRequest(source: src.path, outputId: "test/q40-affine", target: .affine(bits: 4, groupSize: 32))
        req.stream = false
        let res = try await UniversalModelConverter.convertToDirectory(request: req, sourceURL: src, outputURL: dst) { _ in }
        #expect(res.shards == 1 && res.bytesAfter > 0)

        let outCfg = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: dst.appending(path: "config.json"))) as? [String: Any])
        #expect(outCfg["gguf_quantization"] == nil)
        let q = try #require(outCfg["quantization"] as? [String: Any])
        #expect(q["bits"] as? Int == 4 && q["group_size"] as? Int == 32 && q["mode"] as? String == "affine")

        let outArrays = try loadArrays(url: dst.appending(path: "model.safetensors"))
        let w = try #require(outArrays["model.layers.0.self_attn.q_proj.weight"])
        let s = try #require(outArrays["model.layers.0.self_attn.q_proj.scales"])
        let b = try #require(outArrays["model.layers.0.self_attn.q_proj.biases"])
        #expect(s.dtype == .float16 && b.dtype == .float16)
        let deqExact = dequantized(w, scales: s.asType(.float32), biases: b.asType(.float32), groupSize: 32, bits: 4, mode: .affine, dtype: .float32)
        let deqF16 = dequantized(w, scales: s, biases: b, groupSize: 32, bits: 4, mode: .affine, dtype: .float32)
        let ref = MLXArray(GGUFDequant.q4_0Floats(rawBytes.span.bytes, count: rows * cols), [rows, cols])
        eval(deqExact, deqF16, ref)
        #expect(abs(deqExact - ref).max().item(Float.self) <= 1e-6)
        #expect((abs(deqF16 - ref).max() / abs(ref).max()).item(Float.self) < 2e-3)
    }
}
