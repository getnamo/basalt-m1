@testable import BasaltCore
import Darwin
import Foundation
import Testing

private enum TopologyTestFixtures {
    struct Entry {
        let name: String
        let dtype: String
        let shape: [Int]
        let byteLength: Int
    }

    static func makeTempDir(_ prefix: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(path: "\(prefix)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func writeSafetensors(
        to url: URL,
        entries: [Entry],
        metadata: [String: String] = [:],
        sparseTotalBytes: Int64? = nil
    ) throws {
        var root: [String: Any] = [:]
        if !metadata.isEmpty { root["__metadata__"] = metadata }
        var cursor = 0
        for entry in entries {
            let end = cursor + entry.byteLength
            root[entry.name] = [
                "dtype": entry.dtype,
                "shape": entry.shape,
                "data_offsets": [cursor, end],
            ]
            cursor = end
        }
        let headerData = try JSONSerialization.data(withJSONObject: root, options: [.sortedKeys])
        try writeRawSafetensors(to: url, headerData: headerData, payloadBytes: cursor, sparseTotalBytes: sparseTotalBytes)
    }

    static func writeRawSafetensors(
        to url: URL,
        headerData: Data,
        payloadBytes: Int,
        sparseTotalBytes: Int64? = nil
    ) throws {
        var fileData = Data()
        var lenLE = UInt64(headerData.count).littleEndian
        withUnsafeBytes(of: &lenLE) { fileData.append(contentsOf: $0) }
        fileData.append(headerData)
        if sparseTotalBytes == nil {
            fileData.append(Data(repeating: 0, count: payloadBytes))
        }
        try fileData.write(to: url)
        if let sparseTotalBytes {
            let fd = Darwin.open(url.path, O_RDWR)
            #expect(fd >= 0)
            defer { if fd >= 0 { _ = Darwin.close(fd) } }
            #expect(Darwin.ftruncate(fd, sparseTotalBytes) == 0)
        }
    }

    static func writeJSON(_ object: Any, to url: URL) throws {
        let data = try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
        try data.write(to: url)
    }

    static func residentBytes() -> Int {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let status = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return status == KERN_SUCCESS ? Int(info.resident_size) : 0
    }
}

@Suite("TensorTopologyScanner single-shard, multi-shard, normalization, and partitioning (#1217)")
struct TensorTopologyScannerCoreTests {
    @Test("Scans single shard, normalizes namespaces, partitions tensors, and preserves byte offsets")
    func singleShardScanAndPartitioning() throws {
        let dir = try TopologyTestFixtures.makeTempDir("topo-single")
        defer { try? FileManager.default.removeItem(at: dir) }

        let entries: [TopologyTestFixtures.Entry] = [
            .init(name: "model.embed_tokens.weight", dtype: "BF16", shape: [32, 16], byteLength: 1024),
            .init(name: "language_model.model.layers.0.self_attn.q_proj.weight", dtype: "BF16", shape: [16, 16], byteLength: 512),
            .init(name: "transformer.h.3.mlp.c_fc.weight", dtype: "BF16", shape: [16, 32], byteLength: 1024),
            .init(name: "backbone.layers.5.mixer.in_proj.weight", dtype: "F16", shape: [8, 8], byteLength: 128),
            .init(name: "language_model.lm_head.weight", dtype: "BF16", shape: [32, 16], byteLength: 1024),
            .init(name: "model.vision_tower.vision_model.encoder.layers.0.weight", dtype: "BF16", shape: [8, 8], byteLength: 128),
            .init(name: "model.layers.0.self_attn.rotary_emb.inv_freq", dtype: "F32", shape: [8], byteLength: 32),
            .init(name: "model.norm.weight", dtype: "BF16", shape: [16], byteLength: 32),
        ]
        try TopologyTestFixtures.writeSafetensors(
            to: dir.appending(component: "model.safetensors"),
            entries: entries,
            metadata: ["format": "mlx"]
        )

        let topology = try TensorTopologyScanner().scan(directory: dir)
        #expect(topology.shardNames == ["model.safetensors"])
        #expect(topology.tensorCount == entries.count)
        #expect(topology.metadata["format"] == "mlx")
        #expect(topology.layerIndices == [0, 3, 5])
        #expect(topology.layers[0]?.map(\.normalizedPath) == ["layers.0.self_attn.q_proj.weight"])
        #expect(topology.layers[3]?.map(\.normalizedPath) == ["h.3.mlp.c_fc.weight"])
        #expect(topology.layers[5]?.map(\.normalizedPath) == ["layers.5.mixer.in_proj.weight"])
        #expect(topology.embeddingsAndHeads.map(\.normalizedPath) == ["embed_tokens.weight", "lm_head.weight"])
        #expect(topology.multimodalTowers.map(\.normalizedPath) == ["vision_tower.vision_model.encoder.layers.0.weight"])
        #expect(topology.auxiliaryBuffers.map(\.normalizedPath) == ["layers.0.self_attn.rotary_emb.inv_freq", "norm.weight"])
        #expect(!topology.quantization.isQuantized)

        let embed = try #require(topology.embeddingsAndHeads.first { $0.normalizedPath == "embed_tokens.weight" })
        #expect(embed.byteLength == 1024)
        #expect(embed.byteOffset > 8)
        #expect(embed.shardID == "model.safetensors")

        let encoded = try JSONEncoder().encode(topology)
        let decoded = try JSONDecoder().decode(CheckpointTopology.self, from: encoded)
        #expect(decoded == topology)
    }

    @Test("Scans sharded checkpoint via model.safetensors.index.json and validates tensor placement")
    func multiShardViaIndex() throws {
        let dir = try TopologyTestFixtures.makeTempDir("topo-index")
        defer { try? FileManager.default.removeItem(at: dir) }

        try TopologyTestFixtures.writeSafetensors(
            to: dir.appending(component: "model-00002-of-00002.safetensors"),
            entries: [.init(name: "model.layers.1.mlp.down_proj.weight", dtype: "BF16", shape: [4, 4], byteLength: 32)],
            metadata: ["format": "pt"]
        )
        try TopologyTestFixtures.writeSafetensors(
            to: dir.appending(component: "model-00001-of-00002.safetensors"),
            entries: [.init(name: "model.layers.0.mlp.up_proj.weight", dtype: "BF16", shape: [4, 4], byteLength: 32)]
        )
        try TopologyTestFixtures.writeJSON(
            ["weight_map": [
                "model.layers.0.mlp.up_proj.weight": "model-00001-of-00002.safetensors",
                "model.layers.1.mlp.down_proj.weight": "model-00002-of-00002.safetensors",
            ]],
            to: dir.appending(component: "model.safetensors.index.json")
        )

        let topology = try TensorTopologyScanner().scan(directory: dir)
        #expect(topology.shardNames == ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"])
        #expect(topology.layerIndices == [0, 1])
        #expect(topology.layers[0]?.first?.shardID == "model-00001-of-00002.safetensors")
        #expect(topology.layers[1]?.first?.shardID == "model-00002-of-00002.safetensors")
    }

    @Test("Falls back to lexicographical shard order without index and ignores sidecar safetensors")
    func lexicographicFallbackWithoutIndex() throws {
        let dir = try TopologyTestFixtures.makeTempDir("topo-fallback")
        defer { try? FileManager.default.removeItem(at: dir) }

        try TopologyTestFixtures.writeSafetensors(
            to: dir.appending(component: "b.safetensors"),
            entries: [.init(name: "layers.1.weight", dtype: "BF16", shape: [2, 2], byteLength: 8)]
        )
        try TopologyTestFixtures.writeSafetensors(
            to: dir.appending(component: "a.safetensors"),
            entries: [.init(name: "layers.0.weight", dtype: "BF16", shape: [2, 2], byteLength: 8)]
        )
        try TopologyTestFixtures.writeSafetensors(
            to: dir.appending(component: "mtp.safetensors"),
            entries: [.init(name: "mtp.head.weight", dtype: "BF16", shape: [2, 2], byteLength: 8)]
        )

        let topology = try TensorTopologyScanner().scan(directory: dir)
        #expect(topology.shardNames == ["a.safetensors", "b.safetensors"])
        #expect(topology.tensorCount == 2)
        #expect(topology.layerIndices == [0, 1])
    }
}

@Suite("TensorTopologyScanner quantization detection, YAML overrides, security fuzzing, and 16-shard smoke (#1217)")
struct TensorTopologyQuantAndSecurityTests {
    @Test(
        "Detects quantization schemes from header tensors and config metadata",
        arguments: [
            ("affine", ["model.layers.0.mlp.gate_proj.weight": "U32", "model.layers.0.mlp.gate_proj.scales": "BF16", "model.layers.0.mlp.gate_proj.biases": "BF16"], QuantizationSchemeKind.affine),
            ("qweight", ["model.layers.0.mlp.gate_proj.qweight": "I32", "model.layers.0.mlp.gate_proj.scales": "F16", "model.layers.0.mlp.gate_proj.qzeros": "I32"], QuantizationSchemeKind.qweight),
            ("mxfp4", ["model.layers.0.mlp.gate_proj.weight": "U32", "model.layers.0.mlp.gate_proj.scales": "U8"], QuantizationSchemeKind.mxfp4),
            ("nvfp4", ["model.layers.0.mlp.gate_proj.weight": "U32", "model.layers.0.mlp.gate_proj.scales": "U8", "model.layers.0.mlp.gate_proj.global_scale": "F32"], QuantizationSchemeKind.nvfp4),
            ("macaq", ["model.layers.0.mlp.gate_proj.weight": "U32", "model.layers.0.mlp.gate_proj.scales": "BF16", "model.layers.0.mlp.gate_proj.pre_scale": "BF16"], QuantizationSchemeKind.macaq),
            ("flatquant", ["model.layers.0.mlp.gate_proj.weight": "U32", "model.layers.0.mlp.gate_proj.scales": "BF16", "model.layers.0.mlp.gate_proj.p1": "BF16", "model.layers.0.mlp.gate_proj.p2": "BF16"], QuantizationSchemeKind.flatquant),
            ("lirquant", ["model.layers.0.mlp.gate_proj.weight": "U32", "model.layers.0.mlp.gate_proj.scales": "BF16", "model.layers.0.mlp.gate_proj.perm": "I32", "model.layers.0.mlp.gate_proj.givens_pairs": "I32", "model.layers.0.mlp.gate_proj.givens_angles": "BF16", "model.layers.0.mlp.gate_proj.diag_scale": "BF16"], QuantizationSchemeKind.lirquant),
        ]
    )
    func quantizationSchemeDetection(label: String, tensorDTypes: [String: String], expected: QuantizationSchemeKind) throws {
        let dir = try TopologyTestFixtures.makeTempDir("topo-quant-\(label)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let entries = tensorDTypes.sorted { $0.key < $1.key }.map {
            TopologyTestFixtures.Entry(name: $0.key, dtype: $0.value, shape: [4], byteLength: 16)
        }
        try TopologyTestFixtures.writeSafetensors(to: dir.appending(component: "model.safetensors"), entries: entries)
        let topology = try TensorTopologyScanner().scan(directory: dir)
        #expect(topology.quantization.primaryScheme == expected)
        #expect(topology.quantization.isQuantized)
        #expect(topology.quantization.quantizedBaseCount == 1)
    }

    @Test("Merges config.json with declarative YAML overrides and rejects invalid YAML")
    func configSnapshotAndYAMLOverrides() throws {
        let dir = try TopologyTestFixtures.makeTempDir("topo-config")
        defer { try? FileManager.default.removeItem(at: dir) }

        try TopologyTestFixtures.writeSafetensors(
            to: dir.appending(component: "model.safetensors"),
            entries: [.init(name: "embed_tokens.weight", dtype: "BF16", shape: [8, 8], byteLength: 128)]
        )
        try TopologyTestFixtures.writeJSON([
            "model_type": "qwen3", "hidden_size": 1024, "num_hidden_layers": 24,
            "tie_word_embeddings": true, "text_config": ["vocab_size": 32000],
        ], to: dir.appending(component: "config.json"))
        let yaml = """
        # Declarative override
        max_position_embeddings: 65536
        tie_word_embeddings: false
        text_config:
          hidden_size: 2048
        experimental:
          paged_kv: true
          modes: [fast, safe]
        """
        let topology = try TensorTopologyScanner().scan(directory: dir, yamlOverrides: yaml)
        let cfg = try #require(topology.config)
        #expect(cfg.modelType == "qwen3")
        #expect(cfg.hiddenSize == 1024)
        #expect(cfg.rawFields["text_config"]?.objectValue?["hidden_size"]?.intValue == 2048)
        #expect(cfg.rawFields["text_config"]?.objectValue?["vocab_size"]?.intValue == 32000)
        #expect(cfg.maxPositionEmbeddings == 65536)
        #expect(cfg.tieWordEmbeddings == false)
        #expect(cfg.appliedOverrides["experimental"]?.objectValue?["modes"]?.arrayValue?.compactMap(\.stringValue) == ["fast", "safe"])

        #expect(throws: BasaltError.self) { try TensorTopologyScanner.parseYAMLOverrides("\tbad: 1") }
        #expect(throws: BasaltError.self) { try TensorTopologyScanner.parseYAMLOverrides("ratio: .nan") }
    }

    @Test("Rejects truncated, corrupt, deeply nested, overlapping, and out-of-bounds safetensors headers")
    func corruptHeaderAndOffsetCases() throws {
        let dir = try TopologyTestFixtures.makeTempDir("topo-fuzz-header")
        defer { try? FileManager.default.removeItem(at: dir) }
        let scanner = TensorTopologyScanner()

        try Data([1, 2, 3, 4]).write(to: dir.appending(component: "tiny.safetensors"))
        #expect(throws: BasaltError.self) { try scanner.scanShard(at: dir.appending(component: "tiny.safetensors")) }

        var hugeLen = UInt64(200_000_000).littleEndian
        try Data(bytes: &hugeLen, count: 8).write(to: dir.appending(component: "huge.safetensors"))
        #expect(throws: BasaltError.self) { try scanner.scanShard(at: dir.appending(component: "huge.safetensors")) }

        let badHeaders: [(String, Data, Int)] = [
            ("badjson.safetensors", Data("{corrupt".utf8), 0),
            ("deep.safetensors", Data((String(repeating: "{\"a\":", count: 40) + "1" + String(repeating: "}", count: 40)).utf8), 0),
            ("overlap.safetensors", try JSONSerialization.data(withJSONObject: [
                "a": ["dtype": "F32", "shape": [2], "data_offsets": [0, 8]],
                "b": ["dtype": "F32", "shape": [2], "data_offsets": [4, 12]],
            ]), 16),
            ("oob.safetensors", try JSONSerialization.data(withJSONObject: [
                "a": ["dtype": "F32", "shape": [4], "data_offsets": [0, 1024]],
            ]), 16),
        ]
        for (name, header, payload) in badHeaders {
            let fileURL = dir.appending(component: name)
            try TopologyTestFixtures.writeRawSafetensors(to: fileURL, headerData: header, payloadBytes: payload)
            #expect(throws: BasaltError.self) { try scanner.scanShard(at: fileURL) }
        }
    }

    @Test("Rejects symlinks, FIFOs, and path traversal in index and checkpoint directory")
    func symlinkFifoAndTraversalCases() throws {
        let dir = try TopologyTestFixtures.makeTempDir("topo-fuzz-fs")
        defer { try? FileManager.default.removeItem(at: dir) }
        let scanner = TensorTopologyScanner()

        try TopologyTestFixtures.writeSafetensors(
            to: dir.appending(component: "real.safetensors"),
            entries: [.init(name: "x.weight", dtype: "BF16", shape: [2, 2], byteLength: 8)]
        )
        let symShard = dir.appending(component: "link.safetensors")
        try FileManager.default.createSymbolicLink(at: symShard, withDestinationURL: dir.appending(component: "real.safetensors"))
        #expect(throws: BasaltError.self) { try scanner.scanShard(at: symShard) }

        let fifoURL = dir.appending(component: "fifo.safetensors")
        #expect(Darwin.mkfifo(fifoURL.path, 0o600) == 0)
        #expect(throws: BasaltError.self) { try scanner.scanShard(at: fifoURL) }

        let travDir = try TopologyTestFixtures.makeTempDir("topo-trav")
        defer { try? FileManager.default.removeItem(at: travDir) }
        try TopologyTestFixtures.writeJSON(
            ["weight_map": ["x.weight": "../real.safetensors"]],
            to: travDir.appending(component: "model.safetensors.index.json")
        )
        #expect(throws: BasaltError.self) { try scanner.scan(directory: travDir) }
        #expect(throws: BasaltError.self) { try scanner.scan(directory: travDir.appending(component: "..")) }
    }

    @Test("Scans 16-shard 4 GiB sparse checkpoint without touching weight pages and within low RSS delta")
    func multiShardSparseZeroCopySmoke() throws {
        let dir = try TopologyTestFixtures.makeTempDir("topo-16shard")
        defer { try? FileManager.default.removeItem(at: dir) }

        let shardBytes: Int64 = 256 * 1024 * 1024
        var weightMap: [String: String] = [:]
        for shardIdx in 1 ... 16 {
            let name = String(format: "model-%05d-of-00016.safetensors", shardIdx)
            var entries: [TopologyTestFixtures.Entry] = []
            for layerOffset in 0 ..< 5 {
                let layer = (shardIdx - 1) * 5 + layerOffset
                let key = "model.layers.\(layer).mlp.gate_proj.weight"
                entries.append(.init(name: key, dtype: "BF16", shape: [4096, 4096], byteLength: 32 * 1024 * 1024))
                weightMap[key] = name
            }
            try TopologyTestFixtures.writeSafetensors(
                to: dir.appending(component: name),
                entries: entries,
                sparseTotalBytes: shardBytes
            )
        }
        try TopologyTestFixtures.writeJSON(["weight_map": weightMap], to: dir.appending(component: "model.safetensors.index.json"))

        let rssBefore = TopologyTestFixtures.residentBytes()
        let start = ContinuousClock.now
        let topology = try TensorTopologyScanner().scan(directory: dir)
        let elapsed = ContinuousClock.now - start
        let rssDelta = max(0, TopologyTestFixtures.residentBytes() - rssBefore)

        #expect(topology.shardNames.count == 16)
        #expect(topology.tensorCount == 80)
        #expect(topology.totalFileBytes == 16 * shardBytes)
        #expect(elapsed < .seconds(2))
        #expect(rssDelta <= 16 * 1024 * 1024)
    }
}
