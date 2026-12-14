@testable import BasaltCLI
@testable import BasaltCore
import Darwin
import Foundation
import Testing

private struct StubMemoryQuery: PlatformMemoryQuery {
    let snapshot: PlatformMemorySnapshot

    func queryMemory() -> PlatformMemorySnapshot {
        snapshot
    }
}

private enum RuntimePlanTestFixtures {
    struct TensorEntry {
        let name: String
        let dtype: String
        let shape: [Int]
        let byteLength: Int
    }

    static let gib: Int64 = 1_073_741_824

    static func macM4ProProfile(availableBytes: Int64 = 20 * gib, workingSetBytes: Int64 = 18 * gib) -> HardwareProfile {
        HardwareProfile.current(
            using: StubMemoryQuery(
                snapshot: PlatformMemorySnapshot(
                    platform: .macOS,
                    gpu: UMAGPUInfo(chipModel: "Apple M4 Pro", gpuName: "Apple M4 Pro", gpuArchitecture: "applegpu_g16s", gpuCoreCount: 20),
                    memory: UMAMemoryReading(
                        physicalMemoryBytes: 24 * gib,
                        recommendedWorkingSetBytes: workingSetBytes,
                        availableMemoryBytes: availableBytes
                    )
                )
            )
        )
    }

    static func makeTempDir(_ prefix: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(path: "\(prefix)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func writeSafetensors(to url: URL, entries: [TensorEntry], sparsePayloadBytes: Int64? = nil) throws {
        var root: [String: Any] = ["__metadata__": ["format": "mlx"]]
        var cursor: Int64 = 0
        for entry in entries {
            let end = cursor + Int64(entry.byteLength)
            root[entry.name] = ["dtype": entry.dtype, "shape": entry.shape, "data_offsets": [cursor, end]]
            cursor = end
        }
        let header = try JSONSerialization.data(withJSONObject: root, options: [.sortedKeys])
        var fileData = Data()
        var lenLE = UInt64(header.count).littleEndian
        withUnsafeBytes(of: &lenLE) { fileData.append(contentsOf: $0) }
        fileData.append(header)
        if let sparsePayloadBytes {
            try fileData.write(to: url)
            let fd = Darwin.open(url.path, O_RDWR)
            #expect(fd >= 0)
            defer { if fd >= 0 { _ = Darwin.close(fd) } }
            #expect(Darwin.ftruncate(fd, Int64(fileData.count) + sparsePayloadBytes) == 0)
        } else {
            fileData.append(Data(repeating: 0, count: Int(cursor)))
            try fileData.write(to: url)
        }
    }

    static func writeJSON(_ obj: Any, to url: URL) throws {
        let data = try JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys])
        try data.write(to: url)
    }

    static func hybridMoEMACaQCheckpoint(in dir: URL, sparseBytes: Int64? = nil) throws {
        var entries: [TensorEntry] = [
            TensorEntry(name: "model.embed_tokens.weight", dtype: "BF16", shape: [1024, 128], byteLength: 262_144),
            TensorEntry(name: "model.norm.weight", dtype: "BF16", shape: [128], byteLength: 256),
            TensorEntry(name: "lm_head.weight", dtype: "BF16", shape: [1024, 128], byteLength: 262_144),
            TensorEntry(name: "draft.fc_fuse.weight", dtype: "BF16", shape: [128, 384], byteLength: 98_304),
        ]
        for idx in 0 ..< 4 {
            entries.append(TensorEntry(name: "model.layers.\(idx).input_layernorm.weight", dtype: "BF16", shape: [128], byteLength: 256))
            entries.append(TensorEntry(name: "model.layers.\(idx).post_attention_layernorm.weight", dtype: "BF16", shape: [128], byteLength: 256))
            if idx == 3 {
                entries.append(contentsOf: attentionLayerEntries(layer: idx))
            } else {
                entries.append(contentsOf: gatedDeltaLayerEntries(layer: idx))
            }
            entries.append(contentsOf: moeMACaQLayerEntries(layer: idx))
        }
        try writeSafetensors(to: dir.appending(component: "model.safetensors"), entries: entries, sparsePayloadBytes: sparseBytes)
        try writeJSON([
            "model_type": "qwen3_5_hybrid",
            "hidden_size": 128,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "vocab_size": 1024,
            "max_position_embeddings": 8192,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "quantization": ["bits": 4, "group_size": 64, "quant_method": "macaq"],
        ], to: dir.appending(component: "config.json"))
    }

    private static func attentionLayerEntries(layer idx: Int) -> [TensorEntry] {
        [
            TensorEntry(name: "model.layers.\(idx).self_attn.q_proj.weight", dtype: "U32", shape: [128, 16], byteLength: 8192),
            TensorEntry(name: "model.layers.\(idx).self_attn.q_proj.scales", dtype: "BF16", shape: [128, 2], byteLength: 512),
            TensorEntry(name: "model.layers.\(idx).self_attn.q_proj.biases", dtype: "BF16", shape: [128, 2], byteLength: 512),
            TensorEntry(name: "model.layers.\(idx).self_attn.q_proj.pre_scale", dtype: "BF16", shape: [128], byteLength: 256),
            TensorEntry(name: "model.layers.\(idx).self_attn.k_proj.weight", dtype: "BF16", shape: [64, 128], byteLength: 16_384),
            TensorEntry(name: "model.layers.\(idx).self_attn.v_proj.weight", dtype: "BF16", shape: [64, 128], byteLength: 16_384),
            TensorEntry(name: "model.layers.\(idx).self_attn.o_proj.weight", dtype: "BF16", shape: [128, 128], byteLength: 32_768),
        ]
    }

    private static func gatedDeltaLayerEntries(layer idx: Int) -> [TensorEntry] {
        [
            TensorEntry(name: "model.layers.\(idx).linear_attn.in_proj_qkv.weight", dtype: "BF16", shape: [384, 128], byteLength: 98_304),
            TensorEntry(name: "model.layers.\(idx).linear_attn.in_proj_z.weight", dtype: "BF16", shape: [128, 128], byteLength: 32_768),
            TensorEntry(name: "model.layers.\(idx).linear_attn.in_proj_b.weight", dtype: "BF16", shape: [4, 128], byteLength: 1024),
            TensorEntry(name: "model.layers.\(idx).linear_attn.in_proj_a.weight", dtype: "BF16", shape: [4, 128], byteLength: 1024),
            TensorEntry(name: "model.layers.\(idx).linear_attn.conv1d.weight", dtype: "BF16", shape: [384, 4, 1], byteLength: 3072),
            TensorEntry(name: "model.layers.\(idx).linear_attn.A_log", dtype: "F32", shape: [4], byteLength: 16),
            TensorEntry(name: "model.layers.\(idx).linear_attn.dt_bias", dtype: "F32", shape: [4], byteLength: 16),
            TensorEntry(name: "model.layers.\(idx).linear_attn.norm.weight", dtype: "BF16", shape: [32], byteLength: 64),
            TensorEntry(name: "model.layers.\(idx).linear_attn.out_proj.weight", dtype: "BF16", shape: [128, 128], byteLength: 32_768),
        ]
    }

    private static func moeMACaQLayerEntries(layer idx: Int) -> [TensorEntry] {
        var out = [TensorEntry(name: "model.layers.\(idx).mlp.gate.weight", dtype: "BF16", shape: [4, 128], byteLength: 1024)]
        for e in 0 ..< 4 {
            out.append(contentsOf: [
                TensorEntry(name: "model.layers.\(idx).mlp.experts.\(e).gate_proj.weight", dtype: "U32", shape: [64, 16], byteLength: 4096),
                TensorEntry(name: "model.layers.\(idx).mlp.experts.\(e).gate_proj.scales", dtype: "BF16", shape: [64, 2], byteLength: 256),
                TensorEntry(name: "model.layers.\(idx).mlp.experts.\(e).gate_proj.biases", dtype: "BF16", shape: [64, 2], byteLength: 256),
                TensorEntry(name: "model.layers.\(idx).mlp.experts.\(e).gate_proj.macaq_hadamard", dtype: "BF16", shape: [64], byteLength: 128),
                TensorEntry(name: "model.layers.\(idx).mlp.experts.\(e).up_proj.weight", dtype: "BF16", shape: [64, 128], byteLength: 16_384),
                TensorEntry(name: "model.layers.\(idx).mlp.experts.\(e).down_proj.weight", dtype: "BF16", shape: [128, 64], byteLength: 16_384),
            ])
        }
        return out
    }
}

@Suite("CanonicalManifestDigest determinism and fail-closed validation (#1223)")
struct CanonicalManifestDigestTests {
    private struct NonFinitePayload: Encodable {
        let score: Double
    }

    @Test("Produces sorted keys without escaping slashes and deterministic SHA-256 hex")
    func sortedKeysAndSha256Determinism() throws {
        let first = ["z/path": "one/two", "a/key": "three/four"]
        let second = ["a/key": "three/four", "z/path": "one/two"]
        let d1 = try CanonicalManifestDigest.canonicalJSONData(first)
        let d2 = try CanonicalManifestDigest.canonicalJSONData(second)
        #expect(d1 == d2)
        let text = String(decoding: d1, as: UTF8.self)
        #expect(text == #"{"a/key":"three/four","z/path":"one/two"}"#)
        let hex1 = CanonicalManifestDigest.sha256Hex(of: d1)
        let hex2 = try CanonicalManifestDigest.sha256Hex(of: second)
        #expect(hex1 == hex2)
        #expect(hex1.count == 64)
        #expect(hex1 == hex1.lowercased())
    }

    @Test("Fails closed with BasaltError on NaN and infinity floats", arguments: [Double.nan, Double.infinity, -Double.infinity])
    func rejectsNonFiniteFloats(badValue: Double) {
        #expect(throws: BasaltError.self) {
            _ = try CanonicalManifestDigest.canonicalJSONData(NonFinitePayload(score: badValue))
        }
        #expect(throws: BasaltError.self) {
            _ = try CanonicalManifestDigest.sha256Hex(of: NonFinitePayload(score: badValue))
        }
    }
}

@Suite("ExecutionPlanManifest dry-run inspection, schema, and bounds (#1223)")
struct ExecutionPlanManifestTests {
    @Test("Builds dry-run plan over tiny checkpoint + config + YAML override without materializing weights")
    func dryRunPlanWithYAMLOverrideAndSparseWeights() throws {
        let dir = try RuntimePlanTestFixtures.makeTempDir("explain-plan")
        defer { try? FileManager.default.removeItem(at: dir) }
        try RuntimePlanTestFixtures.hybridMoEMACaQCheckpoint(in: dir, sparseBytes: 2_147_483_648)

        let yaml = """
        max_context_length: 2048
        kv_precision: k8v4
        prompt_tokens: 256
        target_bit_budget: 6.0
        """
        let topology = try TensorTopologyScanner().scan(directory: dir, yamlOverrides: yaml)
        let hw = RuntimePlanTestFixtures.macM4ProProfile()
        let manifest = try ExecutionPlanBuilder.build(
            topology: topology, hardware: hw, yamlProfile: yaml, options: ExecutionPlanOptions(modelIdentifier: "tiny-qwen35")
        )

        #expect(manifest.schemaVersion == "1.0.0")
        #expect(manifest.model.modelIdentifier == "tiny-qwen35")
        #expect(manifest.model.architectureFamily == "qwen3_5_hybrid")
        #expect(manifest.model.layerCount == 4)
        #expect(manifest.model.attentionLayerCount == 1)
        #expect(manifest.model.recurrenceLayerCount == 3)
        #expect(manifest.model.moeExpertCount == 4)
        #expect(manifest.model.moeTopK == 2)
        #expect(manifest.model.unmappedTensorCount == 0)
        #expect(manifest.model.confidence == 1.0)
        #expect(manifest.model.activeParameters < manifest.model.totalParameters)

        #expect(manifest.kernels.gatedDeltaFastPath)
        #expect(manifest.kernels.recurrenceKernel == "GatedDeltaFastPath")
        #expect(manifest.kernels.moeDispatchKernel == "FusedMoERouterKernel")
        #expect(manifest.kernels.macaqDescriptorCount == 17)
        #expect(manifest.kernels.quantizedGemmModes.contains("macaq"))

        #expect(manifest.uma.fits)
        #expect(manifest.uma.fitVerdict == "fits")
        #expect(manifest.uma.maxContextLength == 2048)
        #expect(manifest.uma.gamma == 0.85)
        #expect(manifest.uma.ceilingBytes > 0)
        #expect(manifest.uma.tieredKVL0Bytes > 0)
        #expect(manifest.uma.scratchBytes > 0)

        #expect(manifest.quantization.layers.count == 4)
        #expect(manifest.quantization.bitBudgetCompliant)
        #expect(manifest.quantization.meanEstimatedSQNRDb > 20.0)

        #expect(manifest.speculative.draftHeadDetected)
        #expect(manifest.speculative.detectedDraftKind == "eagle3")
        #expect(manifest.speculative.eagle3Compatible)
        #expect(manifest.speculative.specTrOTCompatible)
        #expect(manifest.speculative.compatibleTapLayers == [1, 2, 3])

        #expect(manifest.performance.promptTokens == 256)
        #expect(manifest.performance.memoryBandwidthGBs == 273.0)
        #expect(manifest.performance.prefillMs > 0 && manifest.performance.prefillMs.isFinite)
        #expect(manifest.performance.itlMsPerToken > 0 && manifest.performance.itlMsPerToken.isFinite)
        #expect(manifest.performance.decodeTokPerSec > 0 && manifest.performance.decodeTokPerSec.isFinite)
    }

    @Test("Produces byte-identical canonical JSON and SHA-256 across repeated builds")
    func repeatedCanonicalJSONAndDigestIdentical() throws {
        let dir = try RuntimePlanTestFixtures.makeTempDir("explain-repeat")
        defer { try? FileManager.default.removeItem(at: dir) }
        try RuntimePlanTestFixtures.hybridMoEMACaQCheckpoint(in: dir)

        let hw = RuntimePlanTestFixtures.macM4ProProfile()
        let topo1 = try TensorTopologyScanner().scan(directory: dir)
        let topo2 = try TensorTopologyScanner().scan(directory: dir)
        let m1 = try ExecutionPlanBuilder.build(topology: topo1, hardware: hw)
        let m2 = try ExecutionPlanBuilder.build(topology: topo2, hardware: hw)

        let bytes1 = try CanonicalManifestDigest.canonicalJSONData(m1)
        let bytes2 = try CanonicalManifestDigest.canonicalJSONData(m2)
        #expect(bytes1 == bytes2)
        #expect(try m1.canonicalJSON() == m2.canonicalJSON())
        #expect(try m1.sha256Digest() == m2.sha256Digest())
        #expect(CanonicalManifestDigest.sha256Hex(of: bytes1) == CanonicalManifestDigest.sha256Hex(of: bytes2))
    }

    @Test("JSON Schema draft 2020-12 declares SemVer 1.0.0 and matches encoded manifest keys")
    func jsonSchemaMatchesManifestContract() throws {
        let schemaStr = ExecutionPlanManifest.jsonSchemaString()
        let schemaObj = try #require(
            try JSONSerialization.jsonObject(with: Data(schemaStr.utf8)) as? [String: Any]
        )
        #expect(schemaObj["$schema"] as? String == "https://json-schema.org/draft/2020-12/schema")
        let props = try #require(schemaObj["properties"] as? [String: Any])
        let versionProp = try #require(props["schema_version"] as? [String: Any])
        #expect(versionProp["const"] as? String == "1.0.0")

        let topRequired = try #require(schemaObj["required"] as? [String])
        let dir = try RuntimePlanTestFixtures.makeTempDir("explain-schema")
        defer { try? FileManager.default.removeItem(at: dir) }
        try RuntimePlanTestFixtures.hybridMoEMACaQCheckpoint(in: dir)
        let manifest = try ExecutionPlanBuilder.build(
            topology: try TensorTopologyScanner().scan(directory: dir),
            hardware: RuntimePlanTestFixtures.macM4ProProfile()
        )
        let jsonData = try CanonicalManifestDigest.canonicalJSONData(manifest)
        let encoded = try #require(try JSONSerialization.jsonObject(with: jsonData) as? [String: Any])
        for key in topRequired {
            #expect(props[key] != nil)
            #expect(encoded[key] != nil)
            if let sectionSchema = props[key] as? [String: Any],
               let sectionReq = sectionSchema["required"] as? [String],
               let encodedSection = encoded[key] as? [String: Any] {
                for field in sectionReq {
                    #expect(encodedSection[field] != nil)
                }
            }
        }
    }

    @Test("Reports UMA ceiling refusal, bit-budget non-compliance, and readable text summary")
    func tightUMARefusalAndTextFormat() throws {
        let dir = try RuntimePlanTestFixtures.makeTempDir("explain-tight")
        defer { try? FileManager.default.removeItem(at: dir) }
        try RuntimePlanTestFixtures.hybridMoEMACaQCheckpoint(in: dir)

        let tightHW = RuntimePlanTestFixtures.macM4ProProfile(availableBytes: 65_536, workingSetBytes: 65_536)
        let manifest = try ExecutionPlanBuilder.build(
            topology: try TensorTopologyScanner().scan(directory: dir),
            hardware: tightHW,
            yamlProfile: "target_bit_budget: 2.0"
        )
        #expect(!manifest.uma.fits)
        #expect(manifest.uma.fitVerdict == "refused")
        #expect(manifest.uma.refusalReason != nil)
        #expect(manifest.uma.headroomBytes < 0)
        #expect(!manifest.quantization.bitBudgetCompliant)

        let text = manifest.formatText()
        #expect(text.contains("schema 1.0.0"))
        #expect(text.contains("GatedDeltaFastPath"))
        #expect(text.contains("UMA [Apple M4 Pro/macos]: refused"))
        #expect(text.contains("Quantization:"))
        #expect(text.contains("Speculative:"))
        #expect(text.contains("TTFT="))
        #expect(text.contains("ITL="))
    }

    @Test("ExplainCommand renders JSON, text, profile overrides, and validates arguments")
    func explainCommandRendering() throws {
        let dir = try RuntimePlanTestFixtures.makeTempDir("explain-cli")
        defer { try? FileManager.default.removeItem(at: dir) }
        try RuntimePlanTestFixtures.hybridMoEMACaQCheckpoint(in: dir)

        let profileURL = dir.appending(component: "profile.yaml")
        try "max_context_length: 1024\nprompt_tokens: 128\n".write(to: profileURL, atomically: true, encoding: .utf8)

        let hw = RuntimePlanTestFixtures.macM4ProProfile()
        let jsonOut = try ExplainCommand.render(model: dir.path, profilePath: profileURL.path, format: .json, hardware: hw)
        let decoded = try JSONDecoder().decode(ExecutionPlanManifest.self, from: Data(jsonOut.utf8))
        #expect(decoded.uma.maxContextLength == 1024)
        #expect(decoded.performance.promptTokens == 128)

        let textOut = try ExplainCommand.render(model: dir.path, profilePath: profileURL.path, format: .text, hardware: hw)
        #expect(textOut.contains("128 tok"))

        #expect(throws: (any Error).self) { _ = try ExplainCommand.parse([]) }

        var schemaCmd = try ExplainCommand.parse(["--schema"])
        try schemaCmd.validate()
    }
}
