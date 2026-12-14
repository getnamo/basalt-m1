import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum Qwen4ExpStandinFixture {
    struct TensorSpec: Sendable {
        let name: String
        let dtype: String
        let shape: [Int]
        let byteLength: Int
    }

    static func writeSyntheticSafetensors(_ specs: [TensorSpec], to url: URL) throws {
        var header: [String: Any] = [:]
        var cursor = 0
        for spec in specs {
            header[spec.name] = [
                "dtype": spec.dtype,
                "shape": spec.shape,
                "data_offsets": [cursor, cursor + spec.byteLength],
            ]
            cursor += spec.byteLength
        }
        let headerBytes = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        var lengthLE = UInt64(headerBytes.count).littleEndian
        var blob = withUnsafeBytes(of: &lengthLE) { Data($0) }
        blob.append(headerBytes)
        blob.append(Data(repeating: 0, count: cursor))
        try blob.write(to: url)
    }

    static func macaqModulesDict(routedBits: Int, hadamardKey: String = "hadamard_block") -> [String: [String: Any]] {
        var modules: [String: [String: Any]] = [:]
        let denseSpec: [String: Any] = [
            "bits": 4,
            "group_size": 64,
            "mode": "affine",
            hadamardKey: 64,
            "scale_dtype": "bfloat16",
            "has_bias": false,
        ]
        let routedSpec: [String: Any] = [
            "bits": routedBits,
            "group_size": 64,
            "mode": "affine",
            hadamardKey: 64,
            "per_expert_pre_scale": true,
            "scale_dtype": "bfloat16",
            "has_bias": false,
        ]
        for layer in 0 ..< 4 {
            let prefix = "model.layers.\(layer)"
            let denseLeaves = layer == 3
                ? ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"]
                : ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj"]
            for leaf in denseLeaves {
                modules["\(prefix).\(leaf)"] = denseSpec
            }
            for leaf in [
                "hc_attn.phi_proj", "hc_mlp.phi_proj",
                "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj",
            ] {
                modules["\(prefix).\(leaf)"] = denseSpec
            }
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                modules["\(prefix).mlp.switch_mlp.\(proj)"] = routedSpec
            }
        }
        return modules
    }

    static func configJSON(
        routedBits: Int,
        hadamardKey: String = "hadamard_block",
        manifestVersion: Int = 1
    ) throws -> Data {
        var quant: [String: Any] = [
            "bits": 4,
            "group_size": 64,
            "mode": "affine",
            "model.embed_tokens": ["bits": 6, "group_size": 64, "mode": "affine"],
            "lm_head": ["bits": 6, "group_size": 64, "mode": "affine"],
        ]
        for shard in 0 ..< 4 {
            quant["model.ple.ple_embedding.ngram_embedding.shards.\(shard)"] = [
                "bits": 4,
                "group_size": 32,
                "mode": "affine",
            ]
        }
        let cfg: [String: Any] = [
            "model_type": "qwen4_exp",
            "hidden_size": 128,
            "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 128,
            "num_hidden_layers": 4,
            "num_experts": 8,
            "vocab_size": 256,
            "torch_dtype": "bfloat16",
            "quantization": quant,
            "mlx_lm_extra_tensors": ["mtp_file": "mtp.safetensors"],
            MACaQNativeLoader.configKey: [
                "version": manifestVersion,
                "alpha": 0.75,
                "moe_bpw": 3.49,
                "bits": routedBits,
                "group_size": 64,
                hadamardKey: 64,
                "per_expert_pre_scale": true,
                "modules": macaqModulesDict(routedBits: routedBits, hadamardKey: hadamardKey),
            ],
        ]
        return try JSONSerialization.data(withJSONObject: cfg, options: [.sortedKeys])
    }

    static func denseLayerSpecs(layer: Int, fullAttn: Bool) -> [TensorSpec] {
        let p = "model.layers.\(layer)"
        var specs: [TensorSpec] = [
            TensorSpec(name: "\(p).input_layernorm.weight", dtype: "BF16", shape: [128], byteLength: 256),
            TensorSpec(name: "\(p).post_attention_layernorm.weight", dtype: "BF16", shape: [128], byteLength: 256),
            TensorSpec(name: "\(p).hc_attn.phi_proj.weight", dtype: "BF16", shape: [16, 256], byteLength: 16 * 256 * 2),
            TensorSpec(name: "\(p).hc_mlp.phi_proj.weight", dtype: "BF16", shape: [16, 256], byteLength: 16 * 256 * 2),
            TensorSpec(name: "\(p).mlp.gate.weight", dtype: "BF16", shape: [8, 128], byteLength: 8 * 128 * 2),
            TensorSpec(name: "\(p).mlp.switch_mlp.gate_proj.weight", dtype: "BF16", shape: [8, 64, 128], byteLength: 8 * 64 * 128 * 2),
            TensorSpec(name: "\(p).mlp.switch_mlp.up_proj.weight", dtype: "BF16", shape: [8, 64, 128], byteLength: 8 * 64 * 128 * 2),
            TensorSpec(name: "\(p).mlp.switch_mlp.down_proj.weight", dtype: "BF16", shape: [8, 128, 64], byteLength: 8 * 128 * 64 * 2),
            TensorSpec(name: "\(p).mlp.shared_expert.gate_proj.weight", dtype: "BF16", shape: [128, 128], byteLength: 128 * 128 * 2),
            TensorSpec(name: "\(p).mlp.shared_expert.up_proj.weight", dtype: "BF16", shape: [128, 128], byteLength: 128 * 128 * 2),
            TensorSpec(name: "\(p).mlp.shared_expert.down_proj.weight", dtype: "BF16", shape: [128, 128], byteLength: 128 * 128 * 2),
            TensorSpec(name: "\(p).mlp.shared_expert_gate.weight", dtype: "BF16", shape: [1, 128], byteLength: 128 * 2),
        ]
        if fullAttn {
            specs.append(TensorSpec(name: "\(p).self_attn.q_proj.weight", dtype: "BF16", shape: [128, 128], byteLength: 128 * 128 * 2))
            specs.append(TensorSpec(name: "\(p).self_attn.o_proj.weight", dtype: "BF16", shape: [128, 128], byteLength: 128 * 128 * 2))
        } else {
            specs.append(TensorSpec(name: "\(p).linear_attn.in_proj_qkv.weight", dtype: "BF16", shape: [384, 128], byteLength: 384 * 128 * 2))
            specs.append(TensorSpec(name: "\(p).linear_attn.out_proj.weight", dtype: "BF16", shape: [128, 128], byteLength: 128 * 128 * 2))
            specs.append(TensorSpec(name: "\(p).linear_attn.A_log", dtype: "BF16", shape: [4], byteLength: 8))
            specs.append(TensorSpec(name: "\(p).linear_attn.dt_bias", dtype: "BF16", shape: [4], byteLength: 8))
        }
        return specs
    }
}

private final class TinySwitchHost: Module {
    @ModuleInfo(key: "gate_proj") var gateProj: SwitchLinear

    init(experts: Int, outputs: Int, inputs: Int) {
        self._gateProj.wrappedValue = SwitchLinear(
            inputDims: inputs, outputDims: outputs, numExperts: experts, bias: false
        )
        super.init()
    }
}

@Suite("Qwen4Exp MACaQ manifest decoding and typo rejection (#640)")
struct Qwen4ExpMACaQManifestTests {
    @Test("Decodes exact qwen4_exp macaq_quantization manifest through MACaQNativeLoader, BaseConfiguration, and UniversalSourceReader", arguments: [2, 3, 4])
    func decodesValidQwen4ExpManifest(routedBits: Int) throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "qwen4exp-macaq-cfg-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)

        let data = try Qwen4ExpStandinFixture.configJSON(routedBits: routedBits)
        try data.write(to: dir.appending(component: "config.json"))

        let manifest = try #require(try MACaQNativeLoader.manifest(in: dir))
        #expect(manifest.version == 1)
        #expect(manifest.alpha == 0.75)
        #expect(manifest.moeBPW == 3.49)
        #expect(manifest.modules.count == 45)

        let routedSpec = try #require(manifest.modules["model.layers.0.mlp.switch_mlp.gate_proj"])
        #expect(routedSpec.bits == routedBits)
        #expect(routedSpec.groupSize == 64)
        #expect(routedSpec.hadamardBlock == 64)
        #expect(routedSpec.perExpertPreScale == true)
        #expect(routedSpec.quantizationMode == .affine)
        #expect(routedSpec.resolvedScaleDType == .bfloat16)

        let denseSpec = try #require(manifest.modules["model.layers.3.self_attn.q_proj"])
        #expect(denseSpec.bits == 4)
        #expect(denseSpec.groupSize == 64)
        #expect(denseSpec.hadamardBlock == 64)
        #expect(denseSpec.perExpertPreScale == nil)

        let hcSpec = try #require(manifest.modules["model.layers.0.hc_attn.phi_proj"])
        #expect(hcSpec.bits == 4 && hcSpec.hadamardBlock == 64)

        let base = try JSONDecoder.json5().decode(BaseConfiguration.self, from: data)
        let perLayer = try #require(base.perLayerQuantization)
        let embedQuant = try #require(perLayer.quantization(layer: "model.embed_tokens"))
        #expect(embedQuant.bits == 6 && embedQuant.groupSize == 64 && embedQuant.mode == .affine)
        let headQuant = try #require(perLayer.quantization(layer: "lm_head"))
        #expect(headQuant.bits == 6 && headQuant.groupSize == 64)
        let ngramQuant = try #require(perLayer.quantization(layer: "model.ple.ple_embedding.ngram_embedding.shards.0"))
        #expect(ngramQuant.bits == 4 && ngramQuant.groupSize == 32 && ngramQuant.mode == .affine)

        let detected = try UniversalSourceReader.detect(at: dir)
        #expect(detected.requiresCanonicalDecode)
        #expect(detected.effectiveBPW == 3.49)
    }

    @Test("Rejects historical hadamard_block_size typo and unsupported manifest version")
    func rejectsHadamardBlockSizeTypoAndUnsupportedVersion() throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "qwen4exp-macaq-typo-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }

        let typoDir = root.appending(component: "typo")
        try FileManager.default.createDirectory(at: typoDir, withIntermediateDirectories: true)
        let typoData = try Qwen4ExpStandinFixture.configJSON(routedBits: 2, hadamardKey: "hadamard_block_size")
        try typoData.write(to: typoDir.appending(component: "config.json"))
        #expect(throws: BasaltError.self) {
            _ = try MACaQNativeLoader.manifest(in: typoDir)
        }

        let badVersionDir = root.appending(component: "bad-version")
        try FileManager.default.createDirectory(at: badVersionDir, withIntermediateDirectories: true)
        let badVerData = try Qwen4ExpStandinFixture.configJSON(routedBits: 2, manifestVersion: 2)
        try badVerData.write(to: badVersionDir.appending(component: "config.json"))
        #expect(throws: BasaltError.self) {
            _ = try MACaQNativeLoader.manifest(in: badVersionDir)
        }

        let validSpecJSON = Data(#"{"bits":2,"group_size":64,"mode":"affine","hadamard_block":64,"per_expert_pre_scale":true}"#.utf8)
        let decodedSpec = try JSONDecoder().decode(MACaQLayerSpec.self, from: validSpecJSON)
        #expect(decodedSpec.hadamardBlock == 64 && decodedSpec.perExpertPreScale == true)

        let typoSpecJSON = Data(#"{"bits":2,"group_size":64,"mode":"affine","hadamard_block_size":64,"per_expert_pre_scale":true}"#.utf8)
        #expect(throws: DecodingError.self) {
            _ = try JSONDecoder().decode(MACaQLayerSpec.self, from: typoSpecJSON)
        }
    }
}

@Suite("Qwen4Exp 4-layer stand-in layout, ModelFitAnalyzer, NGramRowStore, and MTP sidecar (#640)", .serialized)
struct Qwen4ExpStandinLayoutTests {
    @Test("Four-layer qwen4_exp stand-in tensor naming classifies routed experts, shared experts, and SSD-resident PLE shards")
    func fourLayerStandinModelFitClassification() throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "qwen4exp-standin-fit-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try Qwen4ExpStandinFixture.writeDenseStandinDirectory(at: dir)

        #expect(ModelFitAnalyzer.isSSDResidentPLEKey("model.ple.ple_embedding.ngram_embedding.shards.0.weight"))
        #expect(!ModelFitAnalyzer.isSSDResidentPLEKey("model.layers.0.hc_attn.phi_proj.weight"))
        #expect(ModelFitAnalyzer.isStackedExpertKey("model.layers.0.mlp.switch_mlp.gate_proj.weight"))
        #expect(!ModelFitAnalyzer.isStackedExpertKey("model.layers.0.mlp.shared_expert.gate_proj.weight"))
        #expect(ModelFitAnalyzer.isSharedExpertKey("model.layers.0.mlp.shared_expert.down_proj.weight"))
        #expect(ModelFitAnalyzer.isSharedExpertKey("model.layers.0.mlp.shared_expert_gate.weight"))

        let summary = try #require(ModelFitAnalyzer.stackedExperts(in: dir))
        let pleElements: Int64 = 4 * 16 * 160
        let routedElements: Int64 = 4 * 3 * 8 * 64 * 128
        let sharedPerLayer: Int64 = 3 * 128 * 128 + 128
        let expectedPLE = ByteCount(pleElements * 2)
        let expectedRouted = ByteCount(routedElements * 2)
        let expectedShared = ByteCount(4 * sharedPerLayer * 2)
        #expect(summary.ssdResidentBytes == expectedPLE)
        #expect(summary.expertBytes == expectedRouted)
        #expect(summary.sharedExpertBytes == expectedShared)
        #expect(summary.workingSetShardBytes == summary.totalShardBytes - expectedPLE)
        #expect(ModelFitAnalyzer.ssdResidentBytes(in: dir) == expectedPLE)
    }

    @Test("Quantized 4-bit/g32 n-gram PLE shards preserve NGramRowStore parity alongside MACaQ shards and 8-bit mtp.safetensors")
    func quantizedNGramRowStoreAndMTPSidecarCompatibility() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "qwen4exp-standin-q4-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let (residentNGram, shard0URL) = try Qwen4ExpStandinFixture.writeQuantizedStandinDirectory(at: dir)

        let store = try NGramRowStore(
            directory: dir,
            config: NGramRowStoreConfig(quantization: .affine4g32, maxCachedRows: 8)
        )
        defer { store.close() }
        #expect(store.index.totalRows == 64)
        #expect(store.index.embedDim == 160)
        #expect(store.index.shards.count == 4)

        let ids = [0, 15, 16, 31, 32, 47, 48, 63, 16]
        let fetched = try store.lookup(ids)
        let expected = residentNGram(MLXArray(ids.map(Int32.init)))
        eval(fetched, expected)
        #expect(MLX.arrayEqual(fetched, expected).item(Bool.self))

        let part0 = try #require(ModelFitAnalyzer.inspectShardPartition(at: shard0URL))
        #expect(part0.expertBytes > 0 && part0.ssdResidentBytes > 0 && part0.weightCount == 1)

        let mtpURL = try #require(MTPSidecar.file(in: dir))
        #expect(mtpURL.lastPathComponent == "mtp.safetensors")
        let mtpLoaded = try MLX.loadArrays(url: mtpURL)
        let mtpQuant = try #require(try MTPSidecar.quantization(of: mtpLoaded, hiddenSize: 128))
        #expect(mtpQuant.bits == 8 && mtpQuant.groupSize == 64)

        let report = await ModelInspector().inspect(modelIdOrPath: dir.path)
        #expect(report.intact && report.quantizationMode == "macaq")
    }
}

private extension Qwen4ExpStandinFixture {
    static func writeDenseStandinDirectory(at dir: URL) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try Data(#"{"model_type":"qwen4_exp","num_hidden_layers":4,"num_experts":8}"#.utf8)
            .write(to: dir.appending(component: "config.json"))

        var shard0 = [TensorSpec(name: "model.embed_tokens.weight", dtype: "BF16", shape: [256, 128], byteLength: 256 * 128 * 2)]
        shard0 += denseLayerSpecs(layer: 0, fullAttn: false)
        shard0 += denseLayerSpecs(layer: 1, fullAttn: false)

        var shard1 = denseLayerSpecs(layer: 2, fullAttn: false)
        shard1 += denseLayerSpecs(layer: 3, fullAttn: true)
        shard1.append(TensorSpec(name: "model.norm.weight", dtype: "BF16", shape: [128], byteLength: 256))
        shard1.append(TensorSpec(name: "lm_head.weight", dtype: "BF16", shape: [256, 128], byteLength: 256 * 128 * 2))

        let shard2 = (0 ..< 4).map { idx in
            TensorSpec(
                name: "model.ple.ple_embedding.ngram_embedding.shards.\(idx).weight",
                dtype: "BF16",
                shape: [16, 160],
                byteLength: 16 * 160 * 2
            )
        }
        let shardDefs: [(String, [TensorSpec])] = [
            ("model-00001-of-00003.safetensors", shard0),
            ("model-00002-of-00003.safetensors", shard1),
            ("model-00003-of-00003.safetensors", shard2),
        ]
        var weightMap: [String: String] = [:]
        for (fileName, specs) in shardDefs {
            try writeSyntheticSafetensors(specs, to: dir.appending(component: fileName))
            for spec in specs { weightMap[spec.name] = fileName }
        }
        try JSONSerialization.data(withJSONObject: ["weight_map": weightMap], options: [.sortedKeys])
            .write(to: dir.appending(component: "model.safetensors.index.json"))
    }

    static func writeQuantizedStandinDirectory(at dir: URL) throws -> (QuantizedEmbedding, URL) {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try configJSON(routedBits: 2).write(to: dir.appending(component: "config.json"))

        let rawNGram = withRandomState(MLXRandom.RandomState(seed: 6401)) {
            MLXRandom.normal([64, 160]).asType(.bfloat16)
        }
        let residentNGram = QuantizedEmbedding(weight: rawNGram, groupSize: 32, bits: 4, mode: .affine)
        let ngramBiases = try #require(residentNGram.biases)
        eval(residentNGram.weight, residentNGram.scales, ngramBiases)

        let (routedW, routedS, routedB, routedPre) = try makePackedSwitchSlice(bits: 2, seed: 6402)
        let prefix = "model.ple.ple_embedding.ngram_embedding.shards"
        var shard0: [String: MLXArray] = [
            "model.layers.0.mlp.switch_mlp.gate_proj.weight": routedW,
            "model.layers.0.mlp.switch_mlp.gate_proj.scales": routedS,
            "model.layers.0.mlp.switch_mlp.gate_proj.biases": routedB,
            "model.layers.0.mlp.switch_mlp.gate_proj.pre_scale": routedPre,
            "model.norm.weight": MLXArray.ones([128], dtype: .bfloat16),
        ]
        var shard1: [String: MLXArray] = [:]
        for shardIdx in 0 ..< 4 {
            let range = (shardIdx * 16) ..< ((shardIdx + 1) * 16)
            if shardIdx < 2 {
                shard0["\(prefix).\(shardIdx).weight"] = residentNGram.weight[range]
                shard0["\(prefix).\(shardIdx).scales"] = residentNGram.scales[range]
                shard0["\(prefix).\(shardIdx).biases"] = ngramBiases[range]
            } else {
                shard1["\(prefix).\(shardIdx).weight"] = residentNGram.weight[range]
                shard1["\(prefix).\(shardIdx).scales"] = residentNGram.scales[range]
                shard1["\(prefix).\(shardIdx).biases"] = ngramBiases[range]
            }
        }
        let shard0URL = dir.appending(component: "model-00001-of-00002.safetensors")
        let shard1URL = dir.appending(component: "model-00002-of-00002.safetensors")
        try MLX.save(arrays: shard0, url: shard0URL)
        try MLX.save(arrays: shard1, url: shard1URL)

        var weightMap: [String: String] = [:]
        for k in shard0.keys { weightMap[k] = shard0URL.lastPathComponent }
        for k in shard1.keys { weightMap[k] = shard1URL.lastPathComponent }
        try JSONSerialization.data(withJSONObject: ["weight_map": weightMap], options: [.sortedKeys])
            .write(to: dir.appending(component: "model.safetensors.index.json"))
        try writeQuantizedMTPSidecar(to: dir.appending(component: "mtp.safetensors"))
        return (residentNGram, shard0URL)
    }

    static func makePackedSwitchSlice(
        bits: Int,
        seed: UInt64
    ) throws -> (weight: MLXArray, scales: MLXArray, biases: MLXArray, preScale: MLXArray) {
        let (wRaw, preScale) = withRandomState(MLXRandom.RandomState(seed: seed)) {
            (
                MLXRandom.normal([4, 64, 64]).asType(.bfloat16),
                MLXRandom.uniform(low: 0.5, high: 1.5, [4, 64]).asType(.bfloat16)
            )
        }
        var (wList, sList, bList) = ([MLXArray](), [MLXArray](), [MLXArray]())
        for e in 0 ..< 4 {
            let q = MLX.quantized(wRaw[e], groupSize: 64, bits: bits, mode: .affine)
            wList.append(q.wq)
            sList.append(q.scales)
            bList.append(try #require(q.biases))
        }
        let result = (MLX.stacked(wList), MLX.stacked(sList), MLX.stacked(bList), preScale)
        eval(result.0, result.1, result.2, result.3)
        return result
    }

    static func writeQuantizedMTPSidecar(to url: URL) throws {
        let fcRaw = withRandomState(MLXRandom.RandomState(seed: 6403)) {
            MLXRandom.normal([128, 256]).asType(.bfloat16)
        }
        let q = MLX.quantized(fcRaw, groupSize: 64, bits: 8, mode: .affine)
        let biases = try #require(q.biases)
        let norm = MLXArray.ones([128], dtype: .bfloat16)
        eval(q.wq, q.scales, biases, norm)
        try MLX.save(
            arrays: [
                "mtp.fc.weight": q.wq,
                "mtp.fc.scales": q.scales,
                "mtp.fc.biases": biases,
                "mtp.norm.weight": norm,
            ],
            url: url
        )
    }
}

@Suite("Qwen4Exp MACaQSwitchLinear WHT + per-expert pre_scale forward parity (#640)", .serialized)
struct Qwen4ExpMACaQSwitchParityTests {
    private struct PackedSwitchBundle {
        let packed: MACaQPackedWeights
        let preScale: MLXArray
        let denseRefs: [MLXArray]
        let float32Refs: [MLXArray]
        let spec: MACaQLayerSpec
    }

    private static func buildPackedSwitch(bits: Int, seed: UInt64) throws -> PackedSwitchBundle {
        let (experts, outs, cols) = (4, 64, 64)
        let (wDense, preScale) = withRandomState(MLXRandom.RandomState(seed: seed)) {
            (
                MLXRandom.normal([experts, outs, cols], scale: 0.25).asType(.float32),
                MLXRandom.uniform(low: 0.5, high: 1.8, [experts, cols]).asType(.bfloat16)
            )
        }
        var wList: [MLXArray] = []
        var sList: [MLXArray] = []
        var bList: [MLXArray] = []
        var denseRefs: [MLXArray] = []
        var float32Refs: [MLXArray] = []
        for e in 0 ..< experts {
            let preF = preScale[e].asType(.float32).expandedDimensions(axis: 0)
            let wRot = MACaQMath.rotateBlocks(wDense[e] / preF, blockSize: 64)
            let q = MLX.quantized(wRot.asType(.bfloat16), groupSize: 64, bits: bits, mode: .affine)
            let biases = try #require(q.biases)
            let unpacked = PVCodeGrid.unpackCodes(q.wq, bits: bits)
            let repacked = PVCodeGrid.packCodes(unpacked, bits: bits)
            eval(q.wq, repacked)
            #expect(MLX.arrayEqual(q.wq, repacked).item(Bool.self))
            let wRotDeq = MLX.dequantized(
                repacked, scales: q.scales, biases: biases,
                groupSize: 64, bits: bits, mode: .affine, dtype: .float32
            )
            let wRotDeqF32 = MLX.dequantized(
                repacked, scales: q.scales.asType(.float32), biases: biases.asType(.float32),
                groupSize: 64, bits: bits, mode: .affine, dtype: .float32
            )
            let wDenseRef = MACaQMath.rotateBlocks(wRotDeq, blockSize: 64) * preF
            let wFloat32Ref = MACaQMath.rotateBlocks(wRotDeqF32, blockSize: 64) * preF
            eval(wDenseRef, wFloat32Ref)
            wList.append(repacked)
            sList.append(q.scales)
            bList.append(biases)
            denseRefs.append(wDenseRef)
            float32Refs.append(wFloat32Ref)
        }
        var spec = MACaQLayerSpec(bits: bits, groupSize: 64, mode: .affine, hadamardBlock: 64)
        spec.perExpertPreScale = true
        spec.scaleDType = "bfloat16"
        spec.hasBias = false
        let packed = MACaQPackedWeights(
            weight: MLX.stacked(wList),
            scales: MLX.stacked(sList),
            biases: MLX.stacked(bList)
        )
        return PackedSwitchBundle(packed: packed, preScale: preScale, denseRefs: denseRefs, float32Refs: float32Refs, spec: spec)
    }

    @Test("Tiny [E=4, out=64, in=64] WHT + per-expert pre_scale + affine pack/unpack matches dequantized dense reference within 1e-3", arguments: [2, 3, 4])
    func switchLinearBlock64ForwardParity(bits: Int) throws {
        let bundle = try Self.buildPackedSwitch(bits: bits, seed: UInt64(6410 + bits))
        let sw = MACaQSwitchLinear(
            geometry: MACaQSwitchGeometry(experts: 4, outputs: 64, inputs: 64),
            packed: bundle.packed,
            bias: nil,
            preScale: bundle.preScale,
            spec: bundle.spec
        )
        sw.train(false)

        let x2D = withRandomState(MLXRandom.RandomState(seed: UInt64(6420 + bits))) {
            MLXRandom.normal([3, 64], scale: 0.5).asType(.float32)
        }
        let unsortedIdx = MLXArray([Int32(3), 1, 0, 2, 2, 0]).reshaped(3, 2)
        let sortedIdx = MLXArray([Int32(0), 1, 3])
        let gotUnsorted = sw(MLX.expandedDimensions(x2D, axes: [-2, -3]), unsortedIdx).asType(.float32)
        let gotSorted = sw(MLX.expandedDimensions(x2D, axis: -2), sortedIdx, sortedIndices: true).asType(.float32)
        eval(gotUnsorted, gotSorted)

        let unsortedVals = gotUnsorted.asArray(Float.self)
        let sortedVals = gotSorted.asArray(Float.self)
        #expect(unsortedVals.allSatisfy { $0.isFinite })
        #expect(sortedVals.allSatisfy { $0.isFinite })

        let pairs = [[3, 1], [0, 2], [2, 0]]
        let sortedExperts = [0, 1, 3]
        for token in 0 ..< 3 {
            let xRow = x2D[token].reshaped(1, 64)
            for slot in 0 ..< 2 {
                let ref = MLX.matmul(xRow, bundle.float32Refs[pairs[token][slot]].T)
                let err = MLX.abs(gotUnsorted[token, slot] - ref).max()
                eval(err)
                #expect(err.item(Float.self) <= 1e-3)
            }
            let sRef = MLX.matmul(xRow, bundle.float32Refs[sortedExperts[token]].T)
            let sErr = MLX.abs(gotSorted[token] - sRef).max()
            eval(sErr)
            #expect(sErr.item(Float.self) <= 1e-3)
        }
    }

    @Test("MACaQNativeLoader.install builds per-expert block-64 MACaQSwitchLinear and UniversalSourceReader unrotates back to dense")
    func nativeLoaderInstallAndDecodeParity() throws {
        let bundle = try Self.buildPackedSwitch(bits: 2, seed: 6430)
        let host = TinySwitchHost(experts: 4, outputs: 64, inputs: 64)
        try MACaQNativeLoader.install(["gate_proj": bundle.spec], in: host)

        let installed = try #require(host.namedModules().first(where: { $0.0 == "gate_proj" })?.1 as? MACaQSwitchLinear)
        #expect(installed.hadamardBlock == 64)
        #expect(installed.bits == 2 && installed.groupSize == 64)
        #expect(installed.preScale.shape == [4, 64])

        let biases = try #require(bundle.packed.biases)
        installed.update(parameters: ModuleParameters.unflattened([
            ("weight", bundle.packed.weight),
            ("scales", bundle.packed.scales),
            ("biases", biases),
            ("pre_scale", bundle.preScale),
        ]))

        var handled: Set<String> = []
        let decoded = try #require(
            UniversalSourceReader.decodeModule(path: "gate_proj", module: installed, dtype: .float32, handledKeys: &handled)
        )
        let unrotated = try #require(decoded["gate_proj.weight"])
        let expected = MLX.stacked(bundle.denseRefs)
        let maxDiff = MLX.abs(unrotated - expected).max()
        eval(maxDiff)
        #expect(maxDiff.item(Float.self) <= 1e-4)
        #expect(handled.contains("gate_proj.pre_scale"))
    }
}
