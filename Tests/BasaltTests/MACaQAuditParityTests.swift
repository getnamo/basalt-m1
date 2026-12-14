import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum MACaQAuditGGUFBuilder {
    static func build(hadamardBlock: UInt32, tensors: [GGUFImportTests.Tensor]) -> Data {
        var data = Data()
        func put<T: FixedWidthInteger>(_ value: T) {
            withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) }
        }
        func putString(_ text: String) {
            put(UInt64(text.utf8.count))
            data.append(contentsOf: Array(text.utf8))
        }
        let metadata: [(String, UInt32, () -> Void)] = [
            ("general.alignment", 4, { put(UInt32(32)) }),
            ("general.architecture", 8, { putString("qwen3next") }),
            ("macaq.hadamard_block", 4, { put(hadamardBlock) }),
        ]
        put(GGUFFile.magic)
        put(UInt32(3))
        put(UInt64(tensors.count))
        put(UInt64(metadata.count))
        for (key, type, writer) in metadata {
            putString(key)
            put(type)
            writer()
        }
        var offset = 0
        for tensor in tensors {
            putString(tensor.name)
            put(UInt32(tensor.dims.count))
            for dim in tensor.dims { put(UInt64(dim)) }
            put(tensor.type.rawValue)
            put(UInt64(offset))
            offset += (tensor.bytes.count + 31) / 32 * 32
        }
        data.append(contentsOf: [UInt8](repeating: 0, count: (32 - data.count % 32) % 32))
        for tensor in tensors {
            data.append(contentsOf: tensor.bytes)
            data.append(contentsOf: [UInt8](repeating: 0, count: (32 - tensor.bytes.count % 32) % 32))
        }
        return data
    }

    static func encodeQ8_0(_ values: [Float]) -> [UInt8] {
        var out: [UInt8] = []
        out.reserveCapacity((values.count / 32) * 34)
        for base in stride(from: 0, to: values.count, by: 32) {
            let block = values[base ..< (base + 32)]
            let amax = block.map { abs($0) }.max() ?? 0
            let scale = amax > 0 ? (amax / 127.0) : 0
            let inv = scale > 0 ? (1.0 / scale) : 0
            let f16Bits = Float16(scale).bitPattern
            out.append(UInt8(f16Bits & 0xff))
            out.append(UInt8(f16Bits >> 8))
            for v in block {
                let q = Int8(clamping: Int((v * inv).rounded()))
                out.append(UInt8(bitPattern: q))
            }
        }
        return out
    }

    static func loadSafetensors(in directory: URL) throws -> [String: MLXArray] {
        var weights: [String: MLXArray] = [:]
        for url in try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
            where url.pathExtension == "safetensors" {
            weights.merge(try loadArrays(url: url)) { $1 }
        }
        return weights
    }
}

@Suite("MACaQ audit parity fixes: 3D MoE GGUF untransform, MXFP4 screen flag, DiT BF16 preScale", .serialized)
struct MACaQAuditParityTests {
    private static func makeSyntheticMACaQGGUF(
        in folder: URL, block: Int
    ) throws -> (url: URL, wOrig3D: MLXArray, wOrigShared: MLXArray, wOrig2D: MLXArray) {
        let (experts, rows, cols) = (4, 16, 64)
        let wOrig3D = MLXRandom.normal([experts, rows, cols], scale: 0.4, key: MLXRandom.key(9101)).asType(.float32)
        let prePerExpert = MLXRandom.uniform(low: 0.5, high: 2.0, [experts, cols], key: MLXRandom.key(9102)).asType(.float32)
        let wRotPerExpert = MACaQMath.rotateBlocks(wOrig3D / prePerExpert.expandedDimensions(axis: 1), blockSize: block)

        let wOrigShared = MLXRandom.normal([experts, rows, cols], scale: 0.4, key: MLXRandom.key(9103)).asType(.float32)
        let preShared = MLXRandom.uniform(low: 0.6, high: 1.8, [cols], key: MLXRandom.key(9104)).asType(.float32)
        let wRotShared = MACaQMath.rotateBlocks(wOrigShared / preShared.reshaped(1, 1, cols), blockSize: block)

        let wOrig2D = MLXRandom.normal([32, cols], scale: 0.4, key: MLXRandom.key(9105)).asType(.float32)
        let pre2D = MLXRandom.uniform(low: 0.5, high: 1.9, [cols], key: MLXRandom.key(9106)).asType(.float32)
        let wRot2D = MACaQMath.rotateBlocks(wOrig2D / pre2D.expandedDimensions(axis: 0), blockSize: block)
        eval(wOrig3D, prePerExpert, wRotPerExpert, wOrigShared, preShared, wRotShared, wOrig2D, pre2D, wRot2D)

        let tensors = [
            GGUFImportTests.Tensor(
                name: "blk.0.ffn_gate_exps.weight", type: .q8_0, dims: [cols, rows, experts],
                bytes: MACaQAuditGGUFBuilder.encodeQ8_0(wRotPerExpert.asArray(Float.self))),
            GGUFImportTests.Tensor(
                name: "blk.0.ffn_gate_exps.pre_scale", type: .f32, dims: [cols, experts],
                bytes: GGUFImportTests.floats(prePerExpert.asArray(Float.self))),
            GGUFImportTests.Tensor(
                name: "blk.0.ffn_up_exps.weight", type: .f32, dims: [cols, rows, experts],
                bytes: GGUFImportTests.floats(wRotShared.asArray(Float.self))),
            GGUFImportTests.Tensor(
                name: "blk.0.ffn_up_exps.pre_scale", type: .f32, dims: [cols],
                bytes: GGUFImportTests.floats(preShared.asArray(Float.self))),
            GGUFImportTests.Tensor(
                name: "blk.3.attn_q.weight", type: .q8_0, dims: [cols, 32],
                bytes: MACaQAuditGGUFBuilder.encodeQ8_0(wRot2D.asArray(Float.self))),
            GGUFImportTests.Tensor(
                name: "blk.3.attn_q.pre_scale", type: .f32, dims: [cols],
                bytes: GGUFImportTests.floats(pre2D.asArray(Float.self))),
        ]
        let fileURL = folder.appending(path: "macaq-moe.gguf")
        try MACaQAuditGGUFBuilder.build(hadamardBlock: UInt32(block), tensors: tensors).write(to: fileURL)
        return (fileURL, wOrig3D, wOrigShared, wOrig2D)
    }

    private static func dequantizeImported(_ weights: [String: MLXArray], base: String) throws -> MLXArray {
        let w = try #require(weights[base + ".weight"])
        guard let scales = weights[base + ".scales"] else { return w.asType(.float32) }
        return dequantized(w, scales: scales, biases: weights[base + ".biases"], groupSize: 64, bits: 8, mode: .affine, dtype: .float32)
    }

    @Test("GGUFImporter un-rotates and un-scales 3D MoE MACaQ expert banks in both affine and native grids while preserving 2D native MACaQ")
    func ggufImporterHandles3DMACaQMoETensors() throws {
        let folder = FileManager.default.temporaryDirectory.appending(path: "macaq-3d-gguf-\(UUID().uuidString)")
        let template = folder.appending(path: "template")
        try FileManager.default.createDirectory(at: template, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        try Data(TinyModel.Family.qwen3Next.config.utf8).write(to: template.appending(path: "config.json"))
        let layout = try #require(try GGUFImporter.layout(template: template) as? GGUFQwen3NextLayout)

        let block = 64
        let synth = try Self.makeSyntheticMACaQGGUF(in: folder, block: block)
        let gguf = try GGUFFile(url: synth.url)
        let gBase = "model.layers.0.mlp.switch_mlp.gate_proj"
        let uBase = "model.layers.0.mlp.switch_mlp.up_proj"
        let qBase = "model.layers.3.self_attn.q_proj"

        let affineOut = folder.appending(path: "affine")
        _ = try GGUFImporter(file: gguf, layout: layout, grid: .affine, groupSize: 64, minimumBits: 8).run(output: affineOut, template: template)
        let affineWeights = try MACaQAuditGGUFBuilder.loadSafetensors(in: affineOut)
        let gateDeq = try Self.dequantizeImported(affineWeights, base: gBase)
        let upDeq = try Self.dequantizeImported(affineWeights, base: uBase)
        let qDeq = try Self.dequantizeImported(affineWeights, base: qBase)
        eval(gateDeq, upDeq, qDeq)
        #expect(GGUFKernelTests.relativeError(gateDeq, synth.wOrig3D) < 2e-2)
        #expect(GGUFKernelTests.relativeError(upDeq, synth.wOrigShared) < 2e-2)
        #expect(GGUFKernelTests.relativeError(qDeq, synth.wOrig2D) < 2e-2)

        let nativeOut = folder.appending(path: "native")
        let nativeImporter = GGUFImporter(file: gguf, layout: layout, grid: .native, groupSize: 64, minimumBits: 4)
        let nativeSummary = try nativeImporter.run(output: nativeOut, template: template)
        let nativeWeights = try MACaQAuditGGUFBuilder.loadSafetensors(in: nativeOut)
        #expect(nativeWeights[gBase + ".pre_scale"] == nil)
        #expect(nativeWeights[qBase + ".pre_scale"] != nil)
        #expect(nativeSummary.types["q8_0"] == 1)
        let nativeGateDeq = try Self.dequantizeImported(nativeWeights, base: gBase)
        eval(nativeGateDeq)
        #expect(GGUFKernelTests.relativeError(nativeGateDeq, synth.wOrig3D) < 2e-2)

        let dense3D = nativeImporter.denseMatrix(try #require(gguf.tensor("blk.0.ffn_up_exps.weight")), macaqBlock: block)
        let dense2D = nativeImporter.denseMatrix(try #require(gguf.tensor("blk.3.attn_q.weight")), macaqBlock: block)
        eval(dense3D, dense2D)
        #expect(GGUFKernelTests.relativeError(dense3D, synth.wOrigShared) < 1e-5)
        #expect(GGUFKernelTests.relativeError(dense2D, synth.wOrig2D) < 2e-2)
    }

    @Test("MACaQRefiner.encodeMXFP4Frame and quantizeModel honor config.screenMXFP4 for dense and switch experts")
    func mxfp4EncodingHonorsScreenFlag() throws {
        var wHost = (0 ..< (8 * 64)).map { Float(($0 % 15) - 7) * 0.12 }
        wHost[0] = 5.5
        wHost[64] = -5.7
        let w = MLXArray(wHost, [8, 64])
        var hdHost = [Float](repeating: 1.0, count: 64)
        hdHost[0] = 0.001
        let hessian = diag(MLXArray(hdHost))
        let frame = (weight: w, hessian: hessian)

        let unscreened = MACaQRefiner.encodeMXFP4Frame(frame: frame, screenMXFP4: false, maxIters: 0)
        let screened = MACaQRefiner.encodeMXFP4Frame(frame: frame, screenMXFP4: true, maxIters: 0)
        let refBase = MACaQMath.mxfp4RTNSignedIndex(weight: w, exponentOffset: 0)
        let refScreened = MACaQMath.screenMXFP4Exponents(weight: w, hessianDiag: MLXArray(hdHost))
        eval(unscreened.packed.scales, screened.packed.scales, refBase.e8m0, refScreened.e8m0)
        #expect(unscreened.packed.scales.asArray(UInt8.self) == refBase.e8m0.asArray(UInt8.self))
        #expect(screened.packed.scales.asArray(UInt8.self) == refScreened.e8m0.asArray(UInt8.self))
        #expect(screened.packed.scales.asArray(UInt8.self) != unscreened.packed.scales.asArray(UInt8.self))
        #expect(screened.res.lossAfter < unscreened.res.lossAfter)

        let modelNoScreen = try TinyModel.make(.qwen3Moe)
        let modelScreen = try TinyModel.make(.qwen3Moe)
        let params = Dictionary(uniqueKeysWithValues: (modelNoScreen as Module).parameters().flattened())
        (modelScreen as Module).update(parameters: ModuleParameters.unflattened(Array(params)))
        eval(modelScreen as Module)

        let batches: [[Int32]] = [(0 ..< 24).map { Int32(($0 * 11 + 5) % 180) }]
        var cfgOff = MACaQConfig()
        cfgOff.hadamardBlock = 32
        cfgOff.maxFlipIterations = 4
        cfgOff.screenMXFP4 = false
        var cfgOn = cfgOff
        cfgOn.screenMXFP4 = true

        let (sumOff, manOff) = try MACaQRefiner.quantizeModel(
            modelNoScreen, targetMode: .mxfp4, calibrationTokenBatches: batches, config: cfgOff)
        let (sumOn, manOn) = try MACaQRefiner.quantizeModel(
            modelScreen, targetMode: .mxfp4, calibrationTokenBatches: batches, config: cfgOn)
        #expect(sumOff.refinedLayers > 0 && sumOff.refinedLayers == sumOn.refinedLayers)
        #expect(manOff.count == manOn.count)
    }

    @Test("DiTBlockQuantizer uses BF16-rounded preScale before weight division so MACaQ dequantize round-trips without BF16 scale drift")
    func ditBlockQuantizerPreScaleRoundTrip() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "dit-macaq-prescale-\(UUID().uuidString)")
        let src = dir.appending(path: "src")
        let quant = dir.appending(path: "quant")
        let deq = dir.appending(path: "deq")
        try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let w = MLXRandom.normal([64, 64], scale: 0.5, key: MLXRandom.key(9201)).asType(.float32)
            * MLXRandom.uniform(low: 0.2, high: 3.5, [1, 64], key: MLXRandom.key(9202)).asType(.float32)
        eval(w)
        try save(arrays: ["blocks.0.attn.weight": w.asType(.bfloat16)], metadata: ["format": "pt"], url: src.appending(path: "model.safetensors"))
        try Data(#"{"model_type":"flux_klein"}"#.utf8).write(to: src.appending(path: "config.json"))

        let res = try DiTBlockQuantizer.convertMACaQDirectory(
            source: src, output: quant, targetMode: .mxfp4, hadamardBlock: 32, alpha: 0.75)
        #expect(res.shards == 1 && res.bytesAfter > 0)

        let quantArrays = try MACaQAuditGGUFBuilder.loadSafetensors(in: quant)
        let savedPre = try #require(quantArrays["blocks.0.attn.pre_scale"])
        #expect(savedPre.dtype == .bfloat16)

        _ = try DiTBlockQuantizer.dequantizeMACaQDirectory(source: quant, output: deq, dtype: .float32)
        let deqArrays = try MACaQAuditGGUFBuilder.loadSafetensors(in: deq)
        let restored = try #require(deqArrays["blocks.0.attn.weight"]).asType(.float32)
        eval(restored)
        #expect(GGUFKernelTests.relativeError(restored, w) < 0.15)
    }
}
