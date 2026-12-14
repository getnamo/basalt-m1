import Foundation
import Testing
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
@testable import BasaltCore
@testable import BasaltInference

private final class GuardSwitchBlock: Module {
    @ModuleInfo(key: "experts") var experts: QuantizedSwitchLinear

    override init() {
        let raw = SwitchLinear(inputDims: 32, outputDims: 16, numExperts: 20, bias: false)
        self._experts.wrappedValue = QuantizedSwitchLinear(raw, groupSize: 32, bits: 4, mode: .affine)
        super.init()
    }
}

private final class GuardModelRoot: Module {
    @ModuleInfo(key: "layers") var layers: [GuardSwitchBlock]

    override init() {
        self._layers.wrappedValue = [GuardSwitchBlock(), GuardSwitchBlock()]
        super.init()
    }
}

private final class GuardModelHost: Module {
    @ModuleInfo(key: "model") var model: GuardModelRoot

    override init() {
        self._model.wrappedValue = GuardModelRoot()
        super.init()
    }
}

@Suite("Raon-1 PR #1096 guards, converter NVFP4 parity, Dk=128 kernel, and coverage tests", .serialized)
struct Raon1GuardAndCoverageTests {
    @Test("Raon1GlobalScaledLinear guards protect TensorPacker, SelfRewrite, QKClip, NF4, MACaQ, and CausalSweep")
    func globalScaledLinearCrossModuleGuards() throws {
        let dense = withRandomState(MLXRandom.RandomState(seed: 10961)) {
            MLXRandom.normal([16, 32]).asType(.float32) * 0.25
        }
        let encodeGS = MLXArray(Float(0.25))
        let gs = MLXArray(Float(0.25 / Float(448 * 6)))
        let (wq, scales, _) = MLX.quantized(dense, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: encodeGS)
        let rgs = Raon1GlobalScaledLinear(weight: wq, scales: scales, globalScale: gs, bias: nil)

        let packedDense = TensorPacker.dense(rgs)
        let refDense = UniversalSourceReader.dequantizeDirectGlobalScale(wq, scales: scales, globalScale: gs, dtype: .bfloat16)
        #expect(Raon1ParitySupport.maxAbsDiff(packedDense, refDense) < 1e-5)
        #expect(TensorPacker.describe(rgs) == "4-bit nvfp4-global g16")
        #expect(EditOpExecutor.computeType(of: rgs) == .bfloat16)
        let uRow = withRandomState(MLXRandom.RandomState(seed: 10962)) { MLXRandom.normal([1, 16]).asType(.float32) }
        let transposed = EditOpExecutor.exactTransposeMatVec(uRow: uRow, linear: rgs).asType(.float32)
        let refTransposed = matmul(uRow, packedDense.asType(.float32)).squeezed(axis: 0)
        #expect(Raon1ParitySupport.maxAbsDiff(transposed, refTransposed) < 1e-2)
        #expect(!QKClipController.isPlainDenseProjection(rgs))

        let nano = try TinyModel.make(.raon1Nano)
        let denseClipTargets = try #require(QKClipController.targetKeysIfNeeded(for: nano as Module, usesQKClip: true))
        #expect(!denseClipTargets.contains("self_attn.q_proj") && !denseClipTargets.contains("self_attn.k_proj"))
        Raon1GlobalScaledLinear.install(in: nano as Module, paths: ["model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.k_proj"])
        #expect(throws: BasaltError.self) { try QKClipController.validateModelSupport(for: nano as Module) }
        let keptForQuantized = QKClipController.adapterTargetKeys(defaultKeys: ["self_attn.q_proj", "self_attn.v_proj"], model: nano as Module, usesQKClip: true)
        #expect(keptForQuantized.contains("self_attn.q_proj"))

        NF4NativeLoader.quantize(model: nano as Module, groupSize: 32) { path, _ in path.contains("layers.0.self_attn") }
        let leaves = Dictionary(uniqueKeysWithValues: (nano as Module).leafModules().flattened())
        #expect(leaves["model.layers.0.self_attn.q_proj"] is Raon1GlobalScaledLinear)
        #expect(leaves["model.layers.0.self_attn.v_proj"] is NF4Linear)
        let macaqSpec = MACaQLayerSpec(bits: 4, groupSize: 32, mode: .affine, hadamardBlock: 16)
        #expect(throws: BasaltError.self) {
            try MACaQNativeLoader.install(["model.layers.0.self_attn.q_proj": macaqSpec], in: nano as Module)
        }
        try verifyCausalSweepWithGlobalScaledHead()
    }

    @Test("WeightConverter NVFP4 preserves quantized affine embeddings and requantizes 32-aligned direct global_scale")
    func weightConverterNVFP4PreservesEmbeddingsAnd32AlignedGlobalScale() throws {
        let dir = try makeTempDir("wc-nvfp4")
        defer { try? FileManager.default.removeItem(at: dir) }
        let src = dir.appending(component: "src")
        let dst = dir.appending(component: "dst")
        try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)

        let embedDense = withRandomState(MLXRandom.RandomState(seed: 10964)) { MLXRandom.normal([64, 64]).asType(.float32) * 0.25 }
        let (ew, es, eb) = MLX.quantized(embedDense, groupSize: 32, bits: 4, mode: .affine)
        let downDense = withRandomState(MLXRandom.RandomState(seed: 10965)) { MLXRandom.normal([64, 64]).asType(.float32) * 0.25 }
        let encodeGS = maximum(abs(downDense).max(), MLXArray(Float(1e-12)))
        let directGS = encodeGS / Float(448 * 6)
        let (dw, ds, _) = MLX.quantized(downDense, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: encodeGS)
        var arrays: [String: MLXArray] = [
            "model.embed_tokens.weight": ew,
            "model.embed_tokens.scales": es,
            "model.layers.0.mlp.down_proj.weight": dw,
            "model.layers.0.mlp.down_proj.scales": ds,
            "model.layers.0.mlp.down_proj.global_scale": directGS,
            "model.norm.weight": MLXArray.ones([64], dtype: .float32),
        ]
        if let eb { arrays["model.embed_tokens.biases"] = eb }
        try MLX.save(arrays: arrays, url: src.appending(component: "model.safetensors"))

        let cfg: [String: Any] = [
            "model_type": "raon1_mini", "hidden_size": 64, "intermediate_size": 64, "num_hidden_layers": 1,
            "num_attention_heads": 2, "head_dim": 32, "vocab_size": 64, "tie_word_embeddings": false,
            "rda_config": ["num_heads": 2, "head_dim": 32, "conv_kernel_size": 4, "rda_layers": [], "mla_layers": [1]],
            "raon_global_scaled_linears": ["model.layers.0.mlp.down_proj"],
            "quantization": [
                "bits": 4, "group_size": 32, "mode": "affine",
                "model.embed_tokens": ["bits": 4, "group_size": 32, "mode": "affine"],
                "model.layers.0.mlp.down_proj": ["bits": 4, "group_size": 16, "mode": "nvfp4"],
            ],
        ]
        try writeJSON(cfg, to: src.appending(component: "config.json"))

        _ = try WeightConverter(precision: .nvfp4).run(source: src, output: dst)
        let outWeights = try ModelOptImporter.loadShards(in: dst)
        #expect(outWeights["model.embed_tokens.global_scale"] == nil)
        #expect(outWeights["model.embed_tokens.biases"] != nil)
        let outW = try #require(outWeights["model.layers.0.mlp.down_proj.weight"])
        let outS = try #require(outWeights["model.layers.0.mlp.down_proj.scales"])
        let outGS = try #require(outWeights["model.layers.0.mlp.down_proj.global_scale"])
        #expect(outS.dim(-1).isMultiple(of: 2))
        let reqDense = UniversalSourceReader.dequantizeWithGlobalScale(
            outW, scales: outS, biases: nil, globalScale: outGS,
            quantization: BaseConfiguration.Quantization(groupSize: 16, bits: 4, mode: .nvfp4), dtype: .float32)
        #expect(Raon1ParitySupport.maxAbsDiff(reqDense, downDense) < 0.25)

        let outCfg = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: dst.appending(component: "config.json"))) as? [String: Any])
        #expect(outCfg["raon_global_scaled_linears"] == nil)
        let outQ = try #require(outCfg["quantization"] as? [String: Any])
        let outEmbedQ = try #require(outQ["model.embed_tokens"] as? [String: Any])
        #expect(outEmbedQ["mode"] as? String == "affine" && outEmbedQ["group_size"] as? Int == 32)
    }

    @Test("Raon1RDAKernel matches reference at production Dk=128 (bf16/f16, masked/unmasked) with cached CustomFunction",
          arguments: [DType.bfloat16, DType.float16])
    func rdaKernelProductionDk128Parity(dtype: DType) throws {
        let (batch, steps, hk, hv, dk) = (1, 6, 2, 2, 128)
        let (q, k, v, g, beta, state0, mask) = withRandomState(MLXRandom.RandomState(seed: 10966)) {
            (
                MLXRandom.normal([batch, steps, hk, dk]).asType(dtype) * 0.25,
                MLXRandom.normal([batch, steps, hk, dk]).asType(dtype) * 0.25,
                MLXRandom.normal([batch, steps, hv, dk]).asType(dtype) * 0.25,
                sigmoid(MLXRandom.normal([batch, steps, hv, dk])).asType(.float32),
                sigmoid(MLXRandom.normal([batch, steps, hv])).asType(.float32),
                MLXRandom.normal([batch, hv, dk, dk]).asType(.float32) * 0.1,
                MLXArray([true, true, false, true, false, true], [batch, steps])
            )
        }
        let inputs = Raon1RDAInputs(q: q, k: k, v: v, g: g, beta: beta)
        let (uOut, uSt) = Raon1RDAKernel.run(inputs, state: state0, mask: nil)
        let (uRefOut, uRefSt) = Raon1RDAKernel.recurrentStepReference(inputs, state: state0, mask: nil)
        #expect(Raon1ParitySupport.maxAbsDiff(uOut, uRefOut) < 2e-2 && Raon1ParitySupport.maxAbsDiff(uSt, uRefSt) < 2e-2)

        let (mOut, mSt) = Raon1RDAKernel.run(inputs, state: state0, mask: mask)
        let (mRefOut, mRefSt) = Raon1RDAKernel.recurrentStepReference(inputs, state: state0, mask: mask)
        #expect(Raon1ParitySupport.maxAbsDiff(mOut, mRefOut) < 2e-2 && Raon1ParitySupport.maxAbsDiff(mSt, mRefSt) < 2e-2)

        let smallIn = Raon1RDAInputs(
            q: q[0..., 0..<2, 0..., 0..<32].asType(.float32), k: k[0..., 0..<2, 0..., 0..<32].asType(.float32),
            v: v[0..., 0..<2, 0..., 0..<32].asType(.float32), g: g[0..., 0..<2, 0..., 0..<32], beta: beta[0..., 0..<2, 0...])
        let (sOut, _) = Raon1RDAKernel.run(smallIn, state: nil, mask: nil)
        let (sRef, _) = Raon1RDAKernel.recurrentStepReference(smallIn, state: nil, mask: nil)
        #expect(Raon1ParitySupport.maxAbsDiff(sOut, sRef) < 1e-4)
    }
}

extension Raon1GuardAndCoverageTests {
    @Test("Raon1NanoModel.prepare chunks prefill (1D & 2D), compacted setEffortAlpha is safe, stackHFMXFP8 is atomic, legacy high resolves max")
    func nanoPrepareEffortAlphaSanitizeAndLegacySteering() throws {
        let nano = try #require(try TinyModel.make(.raon1Nano) as? Raon1NanoModel)
        let tokens = MLXArray((0 ..< 10).map { Int32(($0 * 5 + 1) % 256) })
        let fullCache = try nano.newCache(parameters: nil)
        let fullLast = nano(tokens[.newAxis], cache: fullCache)[0..., 9 ..< 10, 0...]

        var lastPrefill = PrefillParameters(stepSize: 4, chunking: .remainder)
        lastPrefill.lastRowLogitsOnly = true
        for batchInput in [LMInput(tokens: tokens), LMInput(tokens: tokens[.newAxis])] {
            let chunkCache = try nano.newCache(parameters: nil)
            let prepared = try nano.prepare(batchInput, cache: chunkCache, prefill: lastPrefill)
            guard case .logits(let output) = prepared else {
                Issue.record("Expected chunked prepare to return last-row logits")
                return
            }
            #expect(output.logits.shape == [1, 1, 256])
            #expect(Raon1ParitySupport.maxAbsDiff(output.logits, fullLast) < 1e-4)
        }

        let mini = try #require(try TinyModel.make(.raon1Mini) as? Raon1MiniModel)
        let linearIdx = try #require(mini.model.firstLinearIndex)
        let compactCache = try mini.newCache(parameters: nil)
        let compactRDA = try #require(compactCache[linearIdx] as? ArraysCache)
        compactRDA.state = [MLXArray([Float(0.05)])]
        mini.setEffortAlpha(0.3, cache: compactCache)
        #expect(abs((compactRDA[0]?.item(Float.self) ?? -1) - 0.3) < 1e-6)

        var badWeights: [String: MLXArray] = [:]
        for idx in 0 ..< 4 {
            badWeights["model.layers.1.moe.experts.\(idx).gate_proj.weight"] = MLXArray.zeros([8, 32], dtype: .uint8)
            let rows = idx == 1 ? 2 : 8
            badWeights["model.layers.1.moe.experts.\(idx).gate_proj.weight_scale_inv"] = MLXArray([UInt8](repeating: 127, count: rows), [rows, 1])
        }
        badWeights = mini.configuration.sanitize(weights: badWeights)
        #expect(badWeights["model.layers.1.moe.experts.0.gate_proj.weight"] != nil)
        #expect(badWeights["model.layers.1.moe.experts.gate_proj.weight"] == nil)

        let legacyJSON = #"{"alpha":{"low":0.3,"medium":0.1,"high":0.0},"default":"medium","layers":[2]}"#
        let legacy = try JSONDecoder().decode(Raon1SteeringConfiguration.self, from: Data(legacyJSON.utf8))
        #expect(legacy.defaultEffort == "medium")
        #expect(legacy.resolveAlpha(enableThinking: true, reasoningEffort: "high") == 0.0)
        #expect(legacy.resolveAlpha(enableThinking: true, reasoningEffort: nil) == 0.1)
    }

    @Test("Gate 5 coverage: exportHFMXFP8Shards, MACaQShardTeacherReader split experts, and PVTuner continuousExecutionPlan")
    func hfMXFP8ShardsTeacherSplitExpertsAndPVWindowPlan() throws {
        let dir = try makeTempDir("gate5")
        defer { try? FileManager.default.removeItem(at: dir) }
        let src = dir.appending(component: "hf_src")
        let dst = dir.appending(component: "hf_dst")
        try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)

        let w = MLXArray(Array(repeating: UInt8(0x38), count: 4 * 64), [4, 64])
        let sInv = MLXArray(Array(repeating: UInt8(128), count: 4 * 2), [4, 2])
        let normW = MLXArray.ones([64], dtype: .float32) * 2.0
        try MLX.save(arrays: ["model.layers.0.mlp.down_proj.weight": w, "model.norm.weight": normW], url: src.appending(component: "model-00001-of-00002.safetensors"))
        try MLX.save(arrays: ["model.layers.0.mlp.down_proj.weight_scale_inv": sInv], url: src.appending(component: "model-00002-of-00002.safetensors"))
        try writeJSON([
            "model_type": "raon1_mini",
            "quantization_config": ["quant_method": "mxfp8", "weight_block_size": [1, 32]],
        ], to: src.appending(component: "config.json"))

        let summary = try UniversalSourceReader.exportHFMXFP8Shards(from: src, to: dst, blockSize: (1, 32), dtype: .bfloat16)
        #expect(summary.outputTensors == 2)
        let decoded = try ModelOptImporter.loadShards(in: dst)
        #expect(decoded["model.layers.0.mlp.down_proj.weight_scale_inv"] == nil)
        let expected = try UniversalSourceReader.dequantizeHFMXFP8(w, scaleInv: sInv, blockSize: (1, 32), dtype: .bfloat16)
        #expect(Raon1ParitySupport.maxAbsDiff(try #require(decoded["model.layers.0.mlp.down_proj.weight"]), expected) < 1e-4)

        let teacherDir = dir.appending(component: "teacher")
        try FileManager.default.createDirectory(at: teacherDir, withIntermediateDirectories: true)
        let e0 = MLXArray.ones([8, 16], dtype: .float32)
        let e1 = MLXArray.ones([8, 16], dtype: .float32) * 3.0
        try MLX.save(arrays: [
            "model.layers.0.moe.experts.0.gate_proj.weight": e0,
            "model.layers.0.moe.experts.1.gate_proj.weight": e1,
        ], url: teacherDir.appending(component: "model.safetensors"))
        try writeJSON(["model_type": "raon1_mini"], to: teacherDir.appending(component: "config.json"))
        let reader = try MACaQShardTeacherReader(directory: teacherDir)
        let stackedWeight = try #require(try reader.denseWeight(for: "model.layers.0.moe.experts.gate_proj"))
        #expect(stackedWeight.shape == [2, 8, 16])
        #expect(Raon1ParitySupport.maxAbsDiff(stackedWeight[1], e1) < 1e-5)

        let host = GuardModelHost()
        var tightCfg = PVTuneConfig().withMaxContinuousSwitchExperts(32)
        tightCfg.maxActiveElements = 10
        tightCfg.continuousWindowStride = 1
        let tightPlan = PVTuner.continuousExecutionPlan(root: host, blocks: [0, 1], config: tightCfg)
        #expect(tightPlan.windows.count == 2 && tightPlan.switchExpertCap == PVTuneConfig.defaultMaxContinuousSwitchExperts)

        var roomyCfg = PVTuneConfig().withMaxContinuousSwitchExperts(32)
        roomyCfg.continuousWindowStride = 1
        let roomyPlan = PVTuner.continuousExecutionPlan(root: host, blocks: [0, 1], config: roomyCfg)
        #expect(roomyPlan.windows.count == 2 && roomyPlan.switchExpertCap == 32)
    }
}

extension Raon1GuardAndCoverageTests {
    private func verifyCausalSweepWithGlobalScaledHead() throws {
        let mini = try #require(try TinyModel.make(.raon1Mini) as? Raon1MiniModel)
        let lmHead = try #require(mini.lmHead)
        let encodeGS = MLXArray(Float(0.25))
        let gs = MLXArray(Float(0.25 / Float(448 * 6)))
        let (wq, scales, _) = MLX.quantized(lmHead.weight.asType(.float32), groupSize: 16, bits: 4, mode: .nvfp4, globalScale: encodeGS)
        let rgsHead = Raon1GlobalScaledLinear(weight: wq, scales: scales, globalScale: gs, bias: lmHead.bias)
        FlintModel.applyLeafModuleUpdates([("lm_head", rgsHead)], in: mini)
        eval(mini)
        let clean = MLXArray([Int32(12), 45, 78, 91, 64]).reshaped(1, -1)
        let corrupted = MLXArray([Int32(12), 99, 33, 21, 88]).reshaped(1, -1)
        let logits = mini(clean, cache: nil)[0, clean.dim(1) - 1].asType(.float32)
        eval(logits)
        let values = logits.asArray(Float.self)
        let target = values.indices.max { values[$0] < values[$1] } ?? 0
        let foil = values.indices.min { values[$0] < values[$1] } ?? 1
        let report = try MLXInferenceEngine.runCausalSweep(
            model: mini, cleanTokens: clean, corruptedTokens: corrupted,
            targetTokenID: target, foilTokenID: foil)
        #expect(report.conservationError < 1e-3)
    }

    private func makeTempDir(_ tag: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(component: "basalt-raon1-guard-\(tag)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func writeJSON(_ object: [String: Any], to url: URL) throws {
        try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]).write(to: url)
    }
}
