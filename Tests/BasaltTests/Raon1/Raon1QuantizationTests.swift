import Foundation
import Testing
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
@testable import BasaltCore
@testable import BasaltInference

private final class MockRouterLeaf: Module {
    @ModuleInfo(key: "proj") var proj: Linear

    override init() {
        self._proj.wrappedValue = Linear(64, 4, bias: false)
        super.init()
    }
}

private final class MockMoESubBlock: Module {
    @ModuleInfo(key: "gate") var gate: Linear
    @ModuleInfo(key: "experts") var experts: SwitchLinear

    override init() {
        self._gate.wrappedValue = Linear(64, 4, bias: false)
        self._experts.wrappedValue = SwitchLinear(inputDims: 64, outputDims: 64, numExperts: 4, bias: false)
        super.init()
    }
}

private final class MockMixerSubBlock: Module {
    @ModuleInfo(key: "gate") var gate: Linear
    @ModuleInfo(key: "router") var router: Linear

    override init() {
        self._gate.wrappedValue = Linear(64, 4, bias: false)
        self._router.wrappedValue = Linear(64, 4, bias: false)
        super.init()
    }
}

private final class MockAttnSubBlock: Module {
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "q_b_proj") var qBProj: Linear
    @ModuleInfo(key: "kv_b_proj") var kvBProj: Linear
    @ModuleInfo(key: "b_proj") var bProj: Linear
    @ModuleInfo(key: "rda_w_proj") var rdaWProj: Linear

    override init() {
        self._qProj.wrappedValue = Linear(64, 64, bias: false)
        self._qBProj.wrappedValue = Linear(64, 64, bias: false)
        self._kvBProj.wrappedValue = Linear(64, 64, bias: false)
        self._bProj.wrappedValue = Linear(64, 4, bias: false)
        self._rdaWProj.wrappedValue = Linear(64, 4, bias: false)
        super.init()
    }
}

private final class MockDecoderLayer: Module {
    @ModuleInfo(key: "self_attn") var selfAttn: MockAttnSubBlock
    @ModuleInfo(key: "moe") var moe: MockMoESubBlock
    @ModuleInfo(key: "mixer") var mixer: MockMixerSubBlock
    @ModuleInfo(key: "router") var router: MockRouterLeaf
    @ModuleInfo(key: "small_lin") var smallLin: Linear
    @ModuleInfo(key: "q_small") var qSmall: QuantizedLinear
    @ModuleInfo(key: "q_ok") var qOK: QuantizedLinear
    @ModuleInfo(key: "small_switch") var smallSwitch: QuantizedSwitchLinear

    override init() {
        self._selfAttn.wrappedValue = MockAttnSubBlock()
        self._moe.wrappedValue = MockMoESubBlock()
        self._mixer.wrappedValue = MockMixerSubBlock()
        self._router.wrappedValue = MockRouterLeaf()
        self._smallLin.wrappedValue = Linear(64, 16, bias: false)
        self._qSmall.wrappedValue = QuantizedLinear(Linear(64, 32, bias: false), groupSize: 64, bits: 4, mode: .affine)
        self._qOK.wrappedValue = QuantizedLinear(Linear(64, 64, bias: false), groupSize: 64, bits: 4, mode: .affine)
        let rawSmallSw = SwitchLinear(inputDims: 64, outputDims: 32, numExperts: 4, bias: false)
        self._smallSwitch.wrappedValue = QuantizedSwitchLinear(rawSmallSw, groupSize: 64, bits: 4, mode: .affine)
        super.init()
    }
}

private final class MockModelRoot: Module {
    @ModuleInfo(key: "layers") var layers: [MockDecoderLayer]

    override init() {
        self._layers.wrappedValue = [MockDecoderLayer()]
        super.init()
    }
}

private final class MockInstallHost: Module {
    @ModuleInfo(key: "model") var model: MockModelRoot
    @ModuleInfo(key: "norm") var norm: RMSNorm

    override init() {
        self._model.wrappedValue = MockModelRoot()
        self._norm.wrappedValue = RMSNorm(dimensions: 64)
        super.init()
    }
}

private enum Raon1QuantFixtures {
    static func tempDir(_ tag: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(component: "basalt-raon1-quant-\(tag)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func writeJSON(_ object: [String: Any], to url: URL) throws {
        let data = try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
        try data.write(to: url)
    }
}

@Suite("Raon-1 quantization: global-scaled NVFP4, MLA multi-linear, HF MXFP8, teacher reader, MoE routers, and preflight", .serialized)
struct Raon1QuantizationTests {
    @Test("Raon1GlobalScaledLinear multiplies global_scale directly, squeezes [1] update, guards empty input, and installs by path")
    func globalScaledLinearBehavior() throws {
        let dense = withRandomState(MLXRandom.RandomState(seed: 10601)) {
            MLXRandom.normal([16, 32]).asType(.float32) * 0.25
        }
        let encodeGS = MLXArray(Float(0.25))
        let gs = MLXArray(Float(0.25 / Float(448 * 6)))
        let (wq, scales, _) = MLX.quantized(dense, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: encodeGS)
        let rgs = Raon1GlobalScaledLinear(weight: wq, scales: scales, globalScale: gs, bias: nil)
        let x = withRandomState(MLXRandom.RandomState(seed: 10602)) {
            MLXRandom.normal([2, 3, 32]).asType(.float32)
        }
        let y = rgs(x)
        let qmm = quantizedMM(x, wq, scales: scales, biases: nil, transpose: true, groupSize: 16, bits: 4, mode: .nvfp4)
        #expect(Raon1ParitySupport.maxAbsDiff(y, qmm * gs) < 1e-5)
        #expect(Raon1ParitySupport.maxAbsDiff(y, qmm * (gs / Float(448 * 6))) > 1e-3)

        var handled: Set<String> = []
        let decoded = UniversalSourceReader.decodeRaonGlobalScaledLinear(rgs, prefix: "p.", dtype: .float32, handledKeys: &handled)
        #expect(handled == Set(["p.weight", "p.scales", "p.global_scale"]))
        let refMatmul = matmul(x, try #require(decoded["p.weight"]).T)
        #expect(Raon1ParitySupport.maxAbsDiff(y, refMatmul) < 1e-4)

        try rgs.update(parameters: ModuleParameters.unflattened([("global_scale", MLXArray([Float(0.75)], [1]))]), verify: [.noUnusedKeys, .shapeMismatch])
        #expect(rgs.globalScale.ndim == 0 && abs(rgs.globalScale.item(Float.self) - 0.75) < 1e-6)
        #expect(rgs(MLXArray.zeros([1, 0, 32])).shape == [1, 0, 16])

        let biased = Raon1GlobalScaledLinear(weight: wq, scales: scales, globalScale: gs, bias: MLXArray.ones([16]))
        let emptyBiased = biased(MLXArray.zeros([1, 0, 32]))
        #expect(emptyBiased.shape == [1, 0, 16])

        let host = MockInstallHost()
        Raon1GlobalScaledLinear.install(
            in: host,
            paths: ["model.layers.0.self_attn.q_proj", "layers.0.self_attn.q_b_proj", "norm", "missing.path"]
        )
        #expect(host.model.layers[0].selfAttn.qProj is Raon1GlobalScaledLinear)
        #expect(host.model.layers[0].selfAttn.qBProj is Raon1GlobalScaledLinear)
    }

    @Test("Raon1QuantizedMultiLinear applies global_scale/(448*6) for scalar and per-head [H] scales and decodes cleanly")
    func multiLinearGlobalScaleAndDecode() throws {
        let dense = withRandomState(MLXRandom.RandomState(seed: 10603)) {
            MLXRandom.normal([2, 16, 32]).asType(.float32) * 0.25
        }
        let x = withRandomState(MLXRandom.RandomState(seed: 10604)) {
            MLXRandom.normal([1, 2, 3, 32]).asType(.float32)
        }
        let perHead = MLXArray([Float(1.5), 3.0], [2])
        let rmHead = Raon1QuantizedMultiLinear(weight: dense, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: perHead)
        let outHead = rmHead(x, transpose: true)
        let decHead = UniversalSourceReader.decodeRaonMultiLinear(rmHead, prefix: "m.", dtype: .float32)
        let decW = try #require(decHead["m.weight"])
        #expect(Raon1ParitySupport.maxAbsDiff(outHead, matmul(x, decW.swappedAxes(-1, -2))) < 1e-4)
        #expect(Raon1ParitySupport.maxAbsDiff(outHead, matmul(x, dense.swappedAxes(-1, -2))) < 0.50)

        let scalar = MLXArray(Float(2.0))
        let rmScalar = Raon1QuantizedMultiLinear(weight: dense, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: scalar)
        let decScalar = UniversalSourceReader.decodeRaonMultiLinear(rmScalar, prefix: "s.", dtype: .float32)
        #expect(Raon1ParitySupport.maxAbsDiff(rmScalar(x, transpose: true), matmul(x, try #require(decScalar["s.weight"]).swappedAxes(-1, -2))) < 1e-4)
    }

    @Test("UniversalSourceReader.dequantizeHFMXFP8 covers fast path, padded path, 0xFF NaN sentinel, and invalid shapes")
    func hfMXFP8DequantizationAndErrors() throws {
        let fastW = MLXArray.full([1, 32], values: MLXArray(UInt8(0x38)))
        let fastScale = MLXArray.full([1, 1], values: MLXArray(UInt8(128)))
        let fastOut = try UniversalSourceReader.dequantizeHFMXFP8(fastW, scaleInv: fastScale, blockSize: (1, 32), dtype: .float32)
        #expect(Raon1ParitySupport.maxAbsDiff(fastOut, MLXArray.full([1, 32], values: MLXArray(Float(2.0)))) < 1e-5)

        let padW = MLXArray.ones([3, 40], dtype: .float32)
        let padScale = MLXArray([Float(1.0), 2.0, 3.0, 4.0], [2, 2])
        let padOut = try UniversalSourceReader.dequantizeHFMXFP8(padW, scaleInv: padScale, blockSize: (2, 24), dtype: .float32)
        let padVals = padOut.asArray(Float.self)
        #expect(padOut.shape == [3, 40] && padVals[0] == 1.0 && padVals[24] == 2.0 && padVals[2 * 40] == 3.0 && padVals[2 * 40 + 24] == 4.0)

        let nanOut = try UniversalSourceReader.dequantizeHFMXFP8(
            fastW, scaleInv: MLXArray.full([1, 1], values: MLXArray(UInt8(255))), blockSize: (1, 32), dtype: .float32
        )
        #expect(nanOut.asArray(Float.self).allSatisfy { $0.isNaN })

        #expect(throws: BasaltError.self) {
            _ = try UniversalSourceReader.dequantizeHFMXFP8(MLXArray.ones([32]), scaleInv: fastScale)
        }
        #expect(throws: BasaltError.self) {
            _ = try UniversalSourceReader.dequantizeHFMXFP8(MLXArray.ones([2, 1, 32]), scaleInv: MLXArray.ones([1, 1, 1]))
        }
        #expect(throws: BasaltError.self) {
            _ = try UniversalSourceReader.dequantizeHFMXFP8(MLXArray.ones([3, 32]), scaleInv: MLXArray.ones([2, 1]), blockSize: (1, 32))
        }
        #expect(throws: BasaltError.self) {
            _ = try UniversalSourceReader.dequantizeHFMXFP8(MLXArray.ones([1, 64]), scaleInv: MLXArray.ones([1, 1]), blockSize: (1, 32))
        }
    }
}

extension Raon1QuantizationTests {
    @Test("UniversalSourceReader detect classifies hf:mxfp8 vs nvfp4+global and dequantizes switch global_scale variants")
    func sourceDetectionAndSwitchDecode() throws {
        let mxfp8Dir = try Raon1QuantFixtures.tempDir("hf-mxfp8")
        defer { try? FileManager.default.removeItem(at: mxfp8Dir) }
        try Raon1QuantFixtures.writeJSON(
            ["model_type": "raon1_mini", "quantization_config": ["quant_method": "mxfp8", "weight_block_size": [1, 32]]],
            to: mxfp8Dir.appending(component: "config.json")
        )
        try MLX.save(
            arrays: ["w.weight": MLXArray.zeros([1, 32], dtype: .uint8), "w.weight_scale_inv": MLXArray.zeros([1, 1], dtype: .uint8)],
            url: mxfp8Dir.appending(component: "model.safetensors")
        )
        #expect(try UniversalSourceReader.detect(at: mxfp8Dir).format == "hf:mxfp8")

        let nvfp4Dir = try Raon1QuantFixtures.tempDir("nvfp4-global")
        defer { try? FileManager.default.removeItem(at: nvfp4Dir) }
        try Raon1QuantFixtures.writeJSON(
            ["model_type": "raon1_mini", "quantization": ["mode": "nvfp4", "bits": 4, "group_size": 16]],
            to: nvfp4Dir.appending(component: "config.json")
        )
        try MLX.save(
            arrays: ["w.global_scale": MLXArray(Float(1.0))],
            url: nvfp4Dir.appending(component: "model.safetensors")
        )
        #expect(try UniversalSourceReader.detect(at: nvfp4Dir).format == "nvfp4+global")

        let (denseSw, denseSwWeight) = withRandomState(MLXRandom.RandomState(seed: 10605)) {
            let sw = SwitchLinear(inputDims: 32, outputDims: 16, numExperts: 3, bias: false)
            let w = MLXRandom.normal([3, 16, 32]) * 0.25
            sw.update(parameters: ModuleParameters.unflattened([("weight", w)]))
            return (sw, w)
        }
        let expertScales = MLXArray([Float(0.75), 1.5, 2.25], [3])
        let qswPerExpert = QuantizedSwitchLinear(denseSw, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: expertScales)
        let p = Dictionary(uniqueKeysWithValues: qswPerExpert.parameters().flattened())
        let wPacked = try #require(p["weight"])
        let sPacked = try #require(p["scales"])
        let swOut = UniversalSourceReader.dequantizeSwitchLinear(qswPerExpert, weight: wPacked, scales: sPacked, biases: nil, dtype: .float32)
        #expect(Raon1ParitySupport.maxAbsDiff(swOut, denseSwWeight) < 0.2)

        let quant = BaseConfiguration.Quantization(groupSize: 16, bits: 4, mode: .nvfp4)
        for gsVariant in [MLXArray(Float(1.2)), MLXArray([Float(1.2)], [1]), expertScales, expertScales.reshaped([3, 1])] {
            let out = UniversalSourceReader.dequantizeWithGlobalScale(
                wPacked, scales: sPacked, biases: nil, globalScale: gsVariant, quantization: quant, dtype: .float32
            )
            #expect(out.shape == [3, 16, 32] && out.asArray(Float.self).allSatisfy(\.isFinite))
        }
    }

    @Test("MACaQShardTeacherReader handles .experts./.switch_mlp., language_model. prefix, nvfp4+global, gate_up, and hf:mxfp8")
    func teacherReaderMappingsAndDecode() throws {
        let dir = try Raon1QuantFixtures.tempDir("teacher")
        defer { try? FileManager.default.removeItem(at: dir) }
        try Raon1QuantFixtures.writeJSON(
            [
                "model_type": "raon1_mini",
                "quantization": ["mode": "nvfp4", "bits": 4, "group_size": 16, "weight_block_size": [1, 32]],
                "raon_global_scaled_linears": ["model.layers.0.mlp.experts.up_proj"],
            ],
            to: dir.appending(component: "config.json")
        )
        let upW = withRandomState(MLXRandom.RandomState(seed: 10606)) { MLXRandom.normal([2, 16, 32]) * 0.25 }
        let gateW = withRandomState(MLXRandom.RandomState(seed: 10607)) { MLXRandom.normal([2, 16, 32]) * 0.25 }
        let directGS = MLXArray(Float(0.25))
        let (qUp, sUp, _) = MLX.quantized(upW, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: directGS)
        let (qGate, sGate, gsGate) = WeightConverter.quantizedNVFP4(gateW)
        try MLX.save(
            arrays: [
                "language_model.model.layers.0.mlp.experts.up_proj.weight": qUp,
                "language_model.model.layers.0.mlp.experts.up_proj.scales": sUp,
                "language_model.model.layers.0.mlp.experts.up_proj.global_scale": directGS,
                "language_model.model.layers.0.mlp.experts.gate_proj.weight": qGate,
                "language_model.model.layers.0.mlp.experts.gate_proj.scales": sGate,
                "language_model.model.layers.0.mlp.experts.gate_proj.global_scale": gsGate,
                "model.layers.0.mlp.switch_mlp.down_proj.weight": MLXArray.full([2, 16, 32], values: MLXArray(UInt8(0x38))),
                "model.layers.0.mlp.switch_mlp.down_proj.weight_scale_inv": MLXArray.full([2, 16, 1], values: MLXArray(UInt8(127))),
            ],
            url: dir.appending(component: "model.safetensors")
        )
        let reader = try MACaQShardTeacherReader(directory: dir)
        let readUp = try #require(try reader.denseWeight(for: "model.layers.0.mlp.switch_mlp.up_proj"))
        #expect(readUp.shape == [2, 16, 32])
        let readGateUp = try #require(try reader.denseWeight(for: "model.layers.0.mlp.switch_mlp.gate_up"))
        #expect(readGateUp.shape == [2, 32, 32])
        let readDown = try #require(try reader.denseWeight(for: "language_model.model.layers.0.mlp.experts.down_proj"))
        #expect(Raon1ParitySupport.maxAbsDiff(readDown, MLXArray.ones([2, 16, 32])) < 1e-4)
    }
}

extension Raon1QuantizationTests {
    @Test("MoERWPipeline.isRouterPath, MACaQRefiner exclusions/routerWeight, and candidate input-alignment selection")
    func routerExclusionsAndTargetThresholds() {
        #expect(MoERWPipeline.isRouterPath("model.layers.0.moe.gate"))
        #expect(MoERWPipeline.isRouterPath("model.layers.0.mixer.gate"))
        #expect(MoERWPipeline.isRouterPath("model.layers.0.mixer.router"))
        #expect(MoERWPipeline.isRouterPath("model.layers.0.router.proj"))
        #expect(!MoERWPipeline.isRouterPath("model.layers.0.self_attn.q_proj"))

        #expect(MACaQRefiner.isExcludedTargetPath("model.layers.0.self_attn.b_proj"))
        #expect(MACaQRefiner.isExcludedTargetPath("b_proj"))
        #expect(MACaQRefiner.isExcludedTargetPath("model.layers.0.self_attn.rda_w_proj"))
        #expect(MACaQRefiner.isExcludedTargetPath("model.layers.0.mixer.gate"))
        #expect(!MACaQRefiner.isExcludedTargetPath("model.layers.0.self_attn.q_b_proj"))
        #expect(!MACaQRefiner.isExcludedTargetPath("model.layers.0.self_attn.kv_b_proj"))

        let host = MockInstallHost()
        #expect(MACaQRefiner.routerWeight(in: host, for: "model.layers.0.moe.experts")?.shape == [4, 64])
        #expect(MACaQRefiner.routerWeight(in: host, for: "model.layers.0.mixer.experts")?.shape == [4, 64])
        #expect(MACaQRefiner.routerWeight(in: host, for: "model.layers.0.experts") == nil)

        let targets = MoERWPipeline.collectCandidateTargets(host, blocks: [0])
        let linearPaths = Set(targets.linears.map(\.path))
        let switchPaths = Set(targets.switches.map(\.path))
        #expect(linearPaths.contains("model.layers.0.self_attn.q_proj"))
        #expect(linearPaths.contains("model.layers.0.self_attn.q_b_proj"))
        #expect(linearPaths.contains("model.layers.0.self_attn.kv_b_proj"))
        #expect(linearPaths.contains("model.layers.0.q_ok"))
        #expect(linearPaths.contains("model.layers.0.small_lin"))
        #expect(linearPaths.contains("model.layers.0.q_small"))
        #expect(!linearPaths.contains("model.layers.0.self_attn.b_proj"))
        #expect(!linearPaths.contains("model.layers.0.self_attn.rda_w_proj"))
        #expect(!linearPaths.contains("model.layers.0.mixer.gate"))
        #expect(!linearPaths.contains("model.layers.0.router.proj"))
        #expect(switchPaths == Set(["model.layers.0.moe.experts", "model.layers.0.small_switch"]))
    }

    @Test("UniversalModelConverter.assessConversionReadiness and PVTuneConfig enforce >=50 GB and MoE limits")
    func conversionPreflightAndPVTuneLimits() {
        #expect(UniversalModelConverter.largeDenseBF16ThresholdBytes == 50_000_000_000)
        let largeDense = DetectedSourceCheckpoint(format: "dense:bf16", effectiveBPW: 16.0, totalBytes: 60_000_000_000, requiresCanonicalDecode: false)
        let direct = UniversalModelConverter.assessConversionReadiness(
            detected: largeDense, target: .mxfp4, freeDiskBytes: 20_000_000_000, totalRAMBytes: 32_000_000_000
        )
        #expect(direct.mode == .directRequantize && direct.isLargeDenseBF16 && direct.stagingBlocker == nil && direct.advisoryNote != nil)

        let resident = UniversalModelConverter.assessConversionReadiness(
            detected: largeDense, target: .macaqMoEBudget(bpw: 4.5), freeDiskBytes: 80_000_000_000, totalRAMBytes: 32_000_000_000
        )
        #expect(resident.mode == .residentQuantization && resident.isLargeDenseBF16 && resident.advisoryNote != nil)

        let mxfp8Source = DetectedSourceCheckpoint(format: "hf:mxfp8", effectiveBPW: 8.25, totalBytes: 30_000_000_000, requiresCanonicalDecode: true)
        let streamRTN = UniversalModelConverter.assessConversionReadiness(
            detected: mxfp8Source, target: .mxfp4, freeDiskBytes: 80_000_000_000, totalRAMBytes: 32_000_000_000
        )
        #expect(streamRTN.mode == .streamingCanonicalDecode && streamRTN.isLargeDenseBF16 && streamRTN.stagingBlocker == nil)

        let streamBlockedDisk = UniversalModelConverter.assessConversionReadiness(
            detected: mxfp8Source, target: .mxfp4, freeDiskBytes: 20_000_000_000, totalRAMBytes: 32_000_000_000
        )
        #expect(streamBlockedDisk.stagingBlocker != nil)

        let streamResidentLowRAM = UniversalModelConverter.assessConversionReadiness(
            detected: mxfp8Source, target: .macaqMoEBudget(bpw: 4.5), freeDiskBytes: 80_000_000_000, totalRAMBytes: 32_000_000_000
        )
        let streamResidentHighRAM = UniversalModelConverter.assessConversionReadiness(
            detected: mxfp8Source, target: .macaqMoEBudget(bpw: 4.5), freeDiskBytes: 80_000_000_000, totalRAMBytes: 128_000_000_000
        )
        #expect(streamResidentLowRAM.stagingBlocker != nil && streamResidentHighRAM.stagingBlocker == nil)

        #expect(PVTuneConfig.largeMoEMaxContinuousSwitchExperts == 128)
        #expect(PVTuneConfig.largeMoEContinuousWindowStride == 2)
        #expect(PVTuneConfig.defaultMaxContinuousSwitchExperts == 16)
        let cfg = PVTuneConfig()
        #expect(cfg.continuousWindowStride == 2)
        #expect(cfg.withMaxContinuousSwitchExperts(64).maxContinuousSwitchExperts == 64)
    }
}

extension Raon1QuantizationTests {
    private func sparseLayerMiniConfigJSON() -> String {
        """
        {
            "model_type": "raon1_mini", "vocab_size": 64, "hidden_size": 64, "num_hidden_layers": 2,
            "num_attention_heads": 4, "head_dim": 16, "intermediate_size": 128,
            "hidden_act": "situ", "activation_situ_beta": 4.0, "activation_situ_linear_beta": 25.0,
            "rms_norm_eps": 1e-5, "mla_latent_norm_eps": 1e-6, "first_k_dense_replace": 1,
            "moe_layer_freq": 1, "num_experts": 2, "num_experts_per_token": 1,
            "moe_intermediate_size": 32, "num_shared_experts": 1, "moe_router_activation_func": "sigmoid",
            "moe_renormalize": true, "routed_scaling_factor": 1.0, "q_lora_rank": 32, "kv_lora_rank": 16,
            "qk_nope_head_dim": 16, "qk_rope_head_dim": 8, "v_head_dim": 16,
            "mla_use_nope": true, "mla_use_output_gate": true, "raon_mhc_streams": 4,
            "rda_decay_rank": 16, "tie_word_embeddings": false,
            "rda_config": {"num_heads": 2, "head_dim": 32, "conv_kernel_size": 4, "full_rank_gate": true, "gate_lower_bound": -5.0, "rda_layers": [1], "mla_layers": [2]},
            "raon_global_scaled_linears": [
                "model.layers.0.mlp.gate_proj", "model.layers.0.mlp.up_proj", "model.layers.0.mlp.down_proj",
                "model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.k_proj", "model.layers.0.self_attn.v_proj",
                "model.layers.0.self_attn.g_proj", "model.layers.0.self_attn.o_proj", "model.layers.0.self_attn.b_proj",
                "model.layers.0.self_attn.rda_w_proj", "model.layers.0.self_attn.f_a_proj", "model.layers.0.self_attn.f_b_proj"
            ]
        }
        """
    }

    private func injectPackedMoEAndHeadWeights(into weights: inout [String: MLXArray]) throws {
        weights.removeValue(forKey: "model.layers.1.moe.experts.up_proj.weight")
        weights.removeValue(forKey: "model.layers.1.moe.experts.gate_proj.weight")
        weights.removeValue(forKey: "model.layers.1.moe.experts.down_proj.weight")
        let expScale = MLXArray([Float(0.5), 0.75])
        for (name, inDims, outDims) in [("up_proj", 64, 32), ("gate_proj", 64, 32), ("down_proj", 32, 64)] {
            let sw = SwitchLinear(inputDims: inDims, outputDims: outDims, numExperts: 2, bias: false)
            let qsw = QuantizedSwitchLinear(sw, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: expScale)
            let qp = Dictionary(uniqueKeysWithValues: qsw.parameters().flattened())
            let w = try #require(qp["weight"])
            let s = try #require(qp["scales"])
            weights["model.layers.1.moe.switch_mlp.\(name).weight"] = w
            weights["model.layers.1.moe.switch_mlp.\(name).scales"] = s
            weights["model.layers.1.moe.switch_mlp.\(name).global_scale"] = expScale
        }
        let lmDense = withRandomState(MLXRandom.RandomState(seed: 10614)) { MLXRandom.normal([64, 64], dtype: .float32) * 0.1 }
        let (qlm, slm, _) = MLX.quantized(lmDense, groupSize: 32, bits: 8, mode: .mxfp8)
        weights["lm_head.weight"] = qlm
        weights["lm_head.scales"] = slm
    }

    @Test("Raon1MiniModel.sanitize upgrades MoE SwitchLinear and lm_head cleanly when layer 0 has no remaining non-quantized linears")
    func sparseLayerQuantizationUpdateDoesNotTrap() throws {
        let model = try Raon1MiniModel(configurationData: Data(sparseLayerMiniConfigJSON().utf8))
        var weights = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try injectPackedMoEAndHeadWeights(into: &weights)

        let sanitized = model.sanitize(weights: weights)
        try model.update(parameters: ModuleParameters.unflattened(sanitized), verify: .all)
        let leaves = Dictionary(uniqueKeysWithValues: model.leafModules().flattened())
        #expect(leaves["model.layers.0.mlp.gate_proj"] is Raon1GlobalScaledLinear)
        let upProj = try #require(leaves["model.layers.1.moe.experts.up_proj"] as? QuantizedSwitchLinear)
        let gateProj = try #require(leaves["model.layers.1.moe.experts.gate_proj"] as? QuantizedSwitchLinear)
        let downProj = try #require(leaves["model.layers.1.moe.experts.down_proj"] as? QuantizedSwitchLinear)
        let lmHead = try #require(leaves["lm_head"] as? QuantizedLinear)
        #expect(upProj.mode == .nvfp4 && upProj.globalScale?.shape == [2])
        #expect(gateProj.mode == .nvfp4 && gateProj.globalScale?.shape == [2])
        #expect(downProj.mode == .nvfp4 && downProj.globalScale?.shape == [2])
        #expect(lmHead.mode == .mxfp8)

        let mergedModel = try Raon1MiniModel(configurationData: Data(sparseLayerMiniConfigJSON().utf8))
        var mergedWeights = Dictionary(uniqueKeysWithValues: mergedModel.parameters().flattened())
        try injectPackedMoEAndHeadWeights(into: &mergedWeights)
        let upWRaw = mergedWeights.removeValue(forKey: "model.layers.1.moe.switch_mlp.up_proj.weight")
        let upSRaw = mergedWeights.removeValue(forKey: "model.layers.1.moe.switch_mlp.up_proj.scales")
        let gateWRaw = mergedWeights.removeValue(forKey: "model.layers.1.moe.switch_mlp.gate_proj.weight")
        let gateSRaw = mergedWeights.removeValue(forKey: "model.layers.1.moe.switch_mlp.gate_proj.scales")
        let upW = try #require(upWRaw)
        let upS = try #require(upSRaw)
        let gateW = try #require(gateWRaw)
        let gateS = try #require(gateSRaw)
        mergedWeights.removeValue(forKey: "model.layers.1.moe.switch_mlp.up_proj.global_scale")
        mergedWeights.removeValue(forKey: "model.layers.1.moe.switch_mlp.gate_proj.global_scale")
        mergedWeights["model.layers.1.moe.switch_mlp.gate_up.weight"] = concatenated([upW, gateW], axis: 1)
        mergedWeights["model.layers.1.moe.switch_mlp.gate_up.scales"] = concatenated([upS, gateS], axis: 1)
        mergedWeights["model.layers.1.moe.switch_mlp.gate_up.global_scale"] = MLXArray(Float(0.6))
        mergedWeights["model.layers.1.moe.switch_mlp.down_proj.global_scale"] = MLXArray(Float(0.6))
        let mergedSanitized = mergedModel.sanitize(weights: mergedWeights)
        try mergedModel.update(parameters: ModuleParameters.unflattened(mergedSanitized), verify: .all)
        let mergedLogits = mergedModel(MLXArray([Int32(1), 2, 3])[.newAxis], cache: nil)
        eval(mergedLogits)
        #expect(mergedLogits.shape == [1, 3, 64] && mergedLogits.asArray(Float.self).allSatisfy(\.isFinite))

        let logits = model(MLXArray([Int32(1), 2, 3])[.newAxis], cache: nil)
        eval(logits)
        #expect(logits.shape == [1, 3, 64] && logits.asArray(Float.self).allSatisfy(\.isFinite))
    }

    @Test("NVFP4 conversion excludes PLE embedding table, reloads Raon1Nano with verify .all, and adapter paths reject Raon1GlobalScaledLinear")
    func nvfp4PLENanoRoundTripAndAdapterGuards() async throws {
        #expect(!WeightConverter.isLinearPath("model.per_layer_inputs.table.weight"))
        #expect(WeightConverter.isLinearPath("model.layers.0.per_layer_input_gate.projection.weight"))

        let root = try Raon1QuantFixtures.tempDir("nano-nvfp4")
        defer { try? FileManager.default.removeItem(at: root) }
        let src = root.appending(component: "src")
        let dst = root.appending(component: "nvfp4")
        try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)
        let nano = try TinyModel.make(.raon1Nano)
        let flat = Dictionary(uniqueKeysWithValues: nano.parameters().flattened())
        try MLX.save(arrays: flat, url: src.appending(component: "model.safetensors"))
        try Data(TinyModel.Family.raon1Nano.config.utf8).write(to: src.appending(component: "config.json"))

        let req = ModelConversionRequest(source: src.path, outputId: "local/raon1-nano-nvfp4", target: .nvfp4, stream: false)
        _ = try await UniversalModelConverter.convertToDirectory(request: req, sourceURL: src, outputURL: dst) { _ in }
        let converted = try ModelOptImporter.loadShards(in: dst)
        #expect(converted["model.per_layer_inputs.table.global_scale"] == nil)
        let cfgData = try Data(contentsOf: dst.appending(component: "config.json"))
        let base = try JSONDecoder.json5().decode(BaseConfiguration.self, from: cfgData)
        await MLXInferenceEngine.registerAliases()
        let reloaded = try await LLMTypeRegistry.shared.createModel(configuration: cfgData, modelType: base.modelType)
        let sanitized = reloaded.sanitize(weights: converted)
        if let q = base.perLayerQuantization {
            ModelDeepCheck.quantizeLikeLoader(reloaded, weights: sanitized, quantization: q)
        }
        try reloaded.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.all])
        let out = reloaded(MLXArray([Int32(1), 2, 3])[.newAxis], cache: nil)
        eval(out)
        #expect(out.shape == [1, 3, 256] && out.asArray(Float.self).allSatisfy(\.isFinite))

        let dense = MLXArray.ones([16, 16], dtype: .float32) * 0.25
        let (wq, scales, gs) = WeightConverter.quantizedNVFP4(dense)
        let rgs = Raon1GlobalScaledLinear(weight: wq, scales: scales, globalScale: gs, bias: nil)
        #expect(!MLXInferenceEngine.restorable(rgs))
        #expect(throws: BasaltError.self) { _ = try PHMLinear.from(linear: rgs, hypercomplexDim: 4) }
        #expect(throws: BasaltError.self) { _ = try OFTLinear.from(linear: rgs, blockSize: 4) }
    }
}
