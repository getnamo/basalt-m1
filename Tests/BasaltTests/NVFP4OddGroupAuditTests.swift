import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Fused D=512 Gemma 4 Gate 3d & NVFP4 odd-group audit (#768, #782)", .serialized)
struct NVFP4OddGroupAuditTests {
    static let scale512: Float = 1.0 / sqrt(512.0)

    static func checkAttentionParity(
        q: MLXArray,
        k: MLXArray,
        v: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        referenceMask: MLXFast.ScaledDotProductAttentionMaskMode? = nil,
        tolerance: Float
    ) throws {
        let fused = try #require(FusedPrefillD512Kernel.attention(
            queries: q, keys: k, values: v, scale: scale512, mask: mask))
        let stock = MLXFast.scaledDotProductAttention(
            queries: q, keys: k, values: v, scale: scale512, mask: referenceMask ?? mask)
        eval(fused, stock)
        #expect(fused.shape == q.shape)
        #expect(fused.dtype == q.dtype)
        let fused32 = fused.asType(.float32)
        #expect(isNaN(fused32).any().item(Bool.self) == false)
        #expect(isInf(fused32).any().item(Bool.self) == false)
        let maxDiff = abs(fused32 - stock.asType(.float32)).max().item(Float.self)
        #expect(maxDiff.isFinite)
        #expect(maxDiff <= tolerance)
    }

    static func writeOddGroupModelOptCheckpoint(
        configJSON: String,
        at directory: URL,
        algorithm: String = "NVFP4",
        seed: UInt64 = 782
    ) throws -> (model: Gemma4TextModel, reference: [String: MLXArray]) {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let configData = Data(configJSON.utf8)
        let model = try withRandomState(MLXRandom.RandomState(seed: seed)) {
            let cfg = try JSONDecoder.json5().decode(Gemma4TextConfiguration.self, from: configData)
            let created = Gemma4TextModel(cfg)
            try created.prepare()
            eval(created)
            return created
        }
        let switches = Set(model.leafModules().flattened().filter { $0.1 is SwitchLinear }.map(\.0))
        var source: [String: MLXArray] = [:]
        var reference: [String: MLXArray] = [:]
        for (key, value) in model.parameters().flattened() {
            let stem = key.hasSuffix(".weight") ? String(key.dropLast(".weight".count)) : key
            if switches.contains(stem) {
                let (prefix, projection) = ModelOptImporterTests.expertSource(stem)
                var dense: [MLXArray] = []
                for expert in 0 ..< value.dim(0) {
                    let scale2 = Float(0.02 * Double(expert + 1))
                    let (wq, scales, _) = MLX.quantized(value[expert].asType(.float32) / scale2, groupSize: 16, bits: 4, mode: .nvfp4)
                    let name = "\(prefix).\(expert).\(projection)"
                    source[name + ".weight"] = wq.view(dtype: .uint8)
                    source[name + ".weight_scale"] = scales
                    source[name + ".weight_scale_2"] = MLXArray(scale2)
                    dense.append(MLX.dequantized(wq, scales: scales, biases: nil, groupSize: 16, bits: 4, mode: .nvfp4, dtype: .float32) * scale2)
                }
                reference[key] = stacked(dense).asType(value.dtype)
            } else if key.hasSuffix(".weight"), value.ndim == 2, value.dim(1).isMultiple(of: 16),
                      WeightConverter.isLinearPath(key) {
                let scale2 = Float(0.03)
                let (wq, scales, _) = MLX.quantized(value.asType(.float32) / scale2, groupSize: 16, bits: 4, mode: .nvfp4)
                source[key] = wq.view(dtype: .uint8)
                source[stem + ".weight_scale"] = scales
                source[stem + ".weight_scale_2"] = MLXArray(scale2)
                reference[key] = (MLX.dequantized(wq, scales: scales, biases: nil, groupSize: 16, bits: 4, mode: .nvfp4, dtype: .float32) * scale2).asType(value.dtype)
            } else {
                source[key] = value
                reference[key] = value
            }
        }
        try save(arrays: source, url: directory.appending(component: "model.safetensors"))
        try configData.write(to: directory.appending(component: "config.json"))
        let quant: [String: Any] = ["quantization": ["quant_algo": algorithm, "group_size": 16, "exclude_modules": ["lm_head", "model.embed_tokens*"]]]
        try JSONSerialization.data(withJSONObject: quant).write(to: directory.appending(component: "hf_quant_config.json"))
        try Data("{}".utf8).write(to: directory.appending(component: "tokenizer.json"))
        return (model, reference)
    }

    @Test("Gate 3d: all Gemma 4 Metal template combinations (causal, array masks, GQA 16/1 & 16/2, bf16 & fp16, K==V & K!=V, WM=2 & WM=4) execute cleanly")
    func gemma4TemplateCombinationsParity() throws {
        let kLen = 48
        for (dtype, tol) in [(DType.bfloat16, Float(2e-3)), (.float16, Float(3e-3))] {
            for qLen in [16, 32] {
                #expect(FusedPrefillD512Kernel.threadgroupMemoryBytes(dtype: dtype, qLen: qLen) <= FusedPrefillD512Kernel.maxThreadgroupMemoryBytes)
                let boolMask = FusedPrefillD512Tests.makeCausalBoolMask(qLen: qLen, kLen: kLen, offset: kLen - qLen)
                let addMask = MLX.where(boolMask, MLXArray(Float(0)), MLXArray(-Float.infinity)).reshaped([1, 1, qLen, kLen])
                let matchingAddMask = addMask.asType(dtype)
                let maskPairs: [(MLXFast.ScaledDotProductAttentionMaskMode, MLXFast.ScaledDotProductAttentionMaskMode)] = [
                    (.causal, .causal),
                    (.array(boolMask), .array(boolMask)),
                    (.array(matchingAddMask), .array(matchingAddMask)),
                    (.array(addMask), .array(matchingAddMask)),
                ]
                for kvHeads in [1, 2] {
                    let spec = FusedPrefillD512Tests.AttentionSpec(
                        batch: 1, qHeads: 16, kvHeads: kvHeads, qLen: qLen, kLen: kLen, dtype: dtype, amplitude: 0.125)
                    let (q, k, vSeparate) = FusedPrefillD512Tests.makeQKV(spec, seed: UInt64(7680 + qLen * 10 + kvHeads))
                    for v in [vSeparate, k] {
                        for (mask, refMask) in maskPairs {
                            try Self.checkAttentionParity(q: q, k: k, v: v, mask: mask, referenceMask: refMask, tolerance: tol)
                        }
                    }
                }
            }
        }
    }

    @Test(
        "Gate 3d: [1, 16, C, 512] parity vs stock SDPA across C={64, 512}, keys={1024, 4096}, GQA 16/1 & 16/2 in bf16 <= 2e-3",
        arguments: [
            (64, 1024, 1), (64, 1024, 2),
            (64, 4096, 1), (64, 4096, 2),
            (512, 1024, 1), (512, 1024, 2),
            (512, 4096, 1), (512, 4096, 2),
        ]
    )
    func gemma4LargeShapeBF16Parity(qLen: Int, kLen: Int, kvHeads: Int) throws {
        let spec = FusedPrefillD512Tests.AttentionSpec(
            batch: 1, qHeads: 16, kvHeads: kvHeads, qLen: qLen, kLen: kLen, dtype: .bfloat16, amplitude: 0.125)
        let (q, k, v) = FusedPrefillD512Tests.makeQKV(spec, seed: UInt64(9000 + qLen + kLen + kvHeads))
        try Self.checkAttentionParity(q: q, k: k, v: v, mask: .causal, tolerance: 2e-3)
        let boolMask = FusedPrefillD512Tests.makeCausalBoolMask(qLen: qLen, kLen: kLen, offset: kLen - qLen).reshaped([1, 1, qLen, kLen])
        try Self.checkAttentionParity(q: q, k: k, v: k, mask: .array(boolMask), tolerance: 2e-3)
    }

    @Test("Gate 3d: TinyModel.make(.gemma4) and .gemma4KEqV512 match stock greedy tokens and preserve opt-in guard")
    func tinyGemma4TokenParity() throws {
        #expect(FusedPrefillD512Kernel.shouldFuseRuntime(nax: false, optIn: false) == false)
        #expect(FusedPrefillD512Kernel.shouldFuseRuntime(nax: false, optIn: true))

        let gemma4Config = try JSONSerialization.jsonObject(with: Data(TinyModel.Family.gemma4.config.utf8)) as? [String: Any]
        #expect(FusedPrefillD512Plan.detect(config: gemma4Config, nax: false, optIn: true) == nil)
        let gemma4 = try TinyModel.make(.gemma4)
        gemma4.train(false)
        let prompt = (0 ..< 48).map { Int32(3 + ($0 * 5) % 100) }
        let gemma4Stock = FusedPrefillD512Tests.greedyDecode(
            model: gemma4, prompt: prompt, steps: 6, caches: try gemma4.newCache(parameters: nil))
        #expect(gemma4Stock.tokens.count == 6)
        #expect(isNaN(gemma4Stock.prefillLogits).any().item(Bool.self) == false)

        let gemma4D512 = try TinyModel.make(.gemma4KEqV512)
        gemma4D512.train(false)
        let plan = try #require(FusedPrefillD512Plan.detect(
            config: try JSONSerialization.jsonObject(with: Data(TinyModel.Family.gemma4KEqV512.config.utf8)) as? [String: Any],
            nax: false, optIn: true))
        let d512Stock = FusedPrefillD512Tests.greedyDecode(
            model: gemma4D512, prompt: prompt, steps: 6, caches: try gemma4D512.newCache(parameters: nil))
        let d512Caches = plan.wrap(try gemma4D512.newCache(parameters: nil))
        let d512Run = FusedPrefillD512Tests.greedyDecode(
            model: gemma4D512, prompt: prompt, steps: 6, caches: d512Caches)
        #expect(d512Run.tokens == d512Stock.tokens)
        #expect(abs(d512Run.prefillLogits - d512Stock.prefillLogits).max().item(Float.self) <= 1e-4)
        #expect(d512Caches.compactMap { $0 as? FusedPrefillD512KVCache }.allSatisfy { $0.fusedInvocationCount == 1 })
    }
}

extension NVFP4OddGroupAuditTests {
    @Test("Audit #782: gatherQuantizedMM (M >= 13) is finite and tail-independent on even groups, and probes odd-group boundary",
          arguments: [16, 32, 48, 64, 96])
    func gatherQuantizedMMBoundaryProbe(inputs: Int) {
        let experts = 4
        let outputs = 64
        let rows = 24
        let weight = MLXRandom.normal([experts, outputs, inputs], key: MLXRandom.key(UInt64(7820 + inputs)))
        let x = MLXRandom.normal([2, rows, inputs], key: MLXRandom.key(UInt64(7830 + inputs)))
        let lhsIdx = MLXArray([UInt32(0), UInt32(1)])
        let rhsIdx = MLXArray([UInt32(2), UInt32(0)])
        let (wq, scales, _) = MLX.quantized(weight, groupSize: 16, bits: 4, mode: .nvfp4)
        let direct = gatherQuantizedMM(
            x, wq, scales: scales, biases: nil, lhsIndices: lhsIdx, rhsIndices: rhsIdx,
            transpose: true, groupSize: 16, bits: 4, mode: .nvfp4)
        eval(direct)
        #expect(isNaN(direct).any().item(Bool.self) == false)
        #expect(isInf(direct).any().item(Bool.self) == false)

        func product(_ tail: UInt8) -> [UInt32] {
            let bytes = scales.asData(access: .copy).data + Data(repeating: tail, count: 256)
            let view = MLXArray(bytes, [scales.size + 256], dtype: .uint8)[0 ..< scales.size].reshaped(scales.shape)
            return gatherQuantizedMM(
                x, wq, scales: view, biases: nil, lhsIndices: lhsIdx, rhsIndices: rhsIdx,
                transpose: true, groupSize: 16, bits: 4, mode: .nvfp4)
                .asArray(Float.self).map(\.bitPattern)
        }

        if (inputs / 16).isMultiple(of: 2) {
            #expect(product(0x7F) == product(0))
            let deq = MLX.dequantized(wq, scales: scales, biases: nil, groupSize: 16, bits: 4, mode: .nvfp4, dtype: .float32)
            let ref = stacked([matmul(x[0], deq[2].T), matmul(x[1], deq[0].T)])
            eval(ref)
            #expect(abs(direct - ref).max().item(Float.self) <= 1e-4)
        } else {
            withKnownIssue("MLX fp_quantized.h load_safe ignores column bound in gatherQuantizedMM on odd 16-wide groups (#782)", isIntermittent: true) {
                #expect(product(0x7F) == product(0))
            }
        }
    }

    @Test("Audit #782: qmm_n (transpose=false, M >= 13) is finite and tail-independent on even groups, and probes odd-group boundary",
          arguments: [16, 32, 48, 64, 96])
    func qmmNBoundaryProbe(outputs: Int) {
        let inputs = 64
        let rows = 24
        let weight = MLXRandom.normal([inputs, outputs], key: MLXRandom.key(UInt64(7840 + outputs)))
        let x = MLXRandom.normal([1, rows, inputs], key: MLXRandom.key(UInt64(7850 + outputs)))
        let (wq, scales, _) = MLX.quantized(weight, groupSize: 16, bits: 4, mode: .nvfp4)
        let direct = quantizedMM(
            x, wq, scales: scales, biases: nil, transpose: false, groupSize: 16, bits: 4, mode: .nvfp4)
        eval(direct)
        #expect(isNaN(direct).any().item(Bool.self) == false)
        #expect(isInf(direct).any().item(Bool.self) == false)

        func product(_ tail: UInt8) -> [UInt32] {
            let bytes = scales.asData(access: .copy).data + Data(repeating: tail, count: 256)
            let view = MLXArray(bytes, [scales.size + 256], dtype: .uint8)[0 ..< scales.size].reshaped(scales.shape)
            return quantizedMM(
                x, wq, scales: view, biases: nil, transpose: false, groupSize: 16, bits: 4, mode: .nvfp4)
                .asArray(Float.self).map(\.bitPattern)
        }

        if (outputs / 16).isMultiple(of: 2) {
            #expect(product(0x7F) == product(0))
            let deq = MLX.dequantized(wq, scales: scales, biases: nil, groupSize: 16, bits: 4, mode: .nvfp4, dtype: .float32)
            let ref = matmul(x, deq)
            eval(ref)
            #expect(abs(direct - ref).max().item(Float.self) <= 1e-4)
        } else {
            withKnownIssue("MLX fp_quantized.h load_safe ignores column bound in qmm_n on odd 16-wide groups (#782)", isIntermittent: true) {
                #expect(product(0x7F) == product(0))
            }
        }
    }
}

extension NVFP4OddGroupAuditTests {
    @Test("Audit #782: ModelOptImporter odd-group keepDense and refuse policies protect dense and MoE Gemma 4 checkpoints with 100% finite logits")
    func modelOptOddGroupPoliciesAndFiniteLogits() throws {
        let denseOddConfig = TinyModel.Family.gemma4.config
            .replacingOccurrences(of: "\"intermediate_size\": 128", with: "\"intermediate_size\": 48")
        let moeOddConfig = TinyModel.Family.gemma4Moe.config
            .replacingOccurrences(of: "\"moe_intermediate_size\": 32", with: "\"moe_intermediate_size\": 48")

        for (label, configJSON) in [("dense-odd", denseOddConfig), ("moe-odd", moeOddConfig)] {
            let root = ModelOptImporterTests.temporary("odd-\(label)")
            defer { try? FileManager.default.removeItem(at: root) }
            let source = root.appending(component: "source")
            let (skeleton, reference) = try Self.writeOddGroupModelOptCheckpoint(configJSON: configJSON, at: source)

            let refusedImporter = try ModelOptImporter(source: source, oddGroupPolicy: .refuse)
            #expect(throws: ModelOptImporter.Refused.self) {
                _ = try refusedImporter.run(output: root.appending(component: "refused"), model: skeleton)
            }

            let importer = try ModelOptImporter(source: source)
            #expect(importer.oddGroupPolicy == .keepDense)
            let outDir = root.appending(component: "kept-dense")
            let summary = try importer.run(output: outDir, model: skeleton)
            #expect(summary.nvfp4 > 0)
            #expect(summary.oddGroupReport.hasOddGroups)
            #expect(summary.oddGroupReport.keptDenseStems.isEmpty == false)
            #expect(summary.oddGroupReport.findings.contains { $0.reason == .oddGroupCount && $0.cols == 48 && $0.groupCount == 3 })
            #expect(summary.oddGroupReport.findings.allSatisfy { $0.reason == .oddGroupCount && !$0.groupCount.isMultiple(of: 2) })

            let written = try ModelOptImporter.loadShards(in: outDir)
            for (key, scales) in written where key.hasSuffix(".scales") {
                #expect(scales.dim(-1).isMultiple(of: 2))
            }

            let cfgData = try Data(contentsOf: outDir.appending(component: "config.json"))
            let base = try JSONDecoder.json5().decode(BaseConfiguration.self, from: cfgData)
            let loaded = try withRandomState(MLXRandom.RandomState(seed: 782)) {
                Gemma4TextModel(try JSONDecoder.json5().decode(Gemma4TextConfiguration.self, from: cfgData))
            }
            try loadWeights(modelDirectory: outDir, model: loaded, perLayerQuantization: base.perLayerQuantization)
            let expectedModel = try withRandomState(MLXRandom.RandomState(seed: 782)) {
                Gemma4TextModel(try JSONDecoder.json5().decode(Gemma4TextConfiguration.self, from: Data(configJSON.utf8)))
            }
            try expectedModel.update(parameters: ModuleParameters.unflattened(reference), verify: [.all])

            let got = loaded(ModelOptImporterTests.tokens, cache: nil).asType(.float32)
            let expected = expectedModel(ModelOptImporterTests.tokens, cache: nil).asType(.float32)
            eval(got, expected)
            #expect(isNaN(got).any().item(Bool.self) == false)
            #expect(isInf(got).any().item(Bool.self) == false)
            #expect(abs(got - expected).max().item(Float.self) < 5e-3)
            #expect(argMax(got, axis: -1).asArray(Int32.self) == argMax(expected, axis: -1).asArray(Int32.self))
        }
    }

    @Test("Audit #782: cols % 16 != 0 NVFP4 weights are caught by OddGroupAuditReport, refused in strict mode, and decoded safely under keepDense")
    func colsNotMultipleOf16PolicyAndAudit() throws {
        let root = ModelOptImporterTests.temporary("odd-cols24")
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let quant: [String: Any] = ["quantization": ["quant_algo": "NVFP4", "group_size": 16]]
        try JSONSerialization.data(withJSONObject: quant).write(to: root.appending(component: "hf_quant_config.json"))

        let stem = "model.layers.0.mlp.down_proj"
        let packedWeight = MLXArray((0 ..< (8 * 12)).map { UInt8(($0 * 7) % 256) }, [8, 12])
        let scale = MLXArray([UInt8](repeating: 0x3C, count: 8 * 2), [8, 2])
        let scale2 = MLXArray(Float(0.25))
        let arrays: [String: MLXArray] = [
            stem + ".weight": packedWeight,
            stem + ".weight_scale": scale,
            stem + ".weight_scale_2": scale2,
        ]

        let audit = ModelOptImporter.auditOddGroups(in: arrays)
        #expect(audit.hasOddGroups)
        #expect(audit.findings.count == 1)
        #expect(audit.findings.first?.reason == .colsNotMultipleOfGroupSize)
        #expect(audit.findings.first?.cols == 24)

        let strictImporter = try ModelOptImporter(source: root, oddGroupPolicy: .refuse)
        var strictSummary = ModelOptImporter.Summary()
        #expect(throws: ModelOptImporter.Refused.self) {
            _ = try strictImporter.convert(stem: stem, arrays: arrays, summary: &strictSummary)
        }

        let safeImporter = try ModelOptImporter(source: root, oddGroupPolicy: .keepDense)
        var safeSummary = ModelOptImporter.Summary()
        let converted = try safeImporter.convert(stem: stem, arrays: arrays, denseDType: .float32, summary: &safeSummary)
        let dense = try #require(converted[stem + ".weight"])
        #expect(converted[stem + ".scales"] == nil)
        #expect(converted[stem + ".global_scale"] == nil)
        #expect(dense.shape == [8, 24])
        #expect(isNaN(dense).any().item(Bool.self) == false)
        #expect(isInf(dense).any().item(Bool.self) == false)
        #expect(safeSummary.plain == 1)
        #expect(safeSummary.oddGroupReport.keptDenseStems == [stem])
    }
}
