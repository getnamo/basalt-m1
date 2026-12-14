import Foundation
import Testing
import MLX
import MLXNN
import MLXLMCommon
@testable import BasaltCore
@testable import BasaltInference

extension DiskEmbeddingTests {
    static func macaqCheckpoint(family: TinyModel.Family) throws -> URL {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("macaq-ple-\(UUID().uuidString)")
        let src = root.appending(component: "src")
        let out = root.appending(component: "out")
        try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)
        var config = try #require(try JSONSerialization.jsonObject(with: Data(family.config.utf8)) as? [String: Any])
        let model = try TinyModel.make(family)
        if family == .gemma4 {
            let tablePath = "model.\(DiskEmbeddingLoader.tableName)"
            config["quantization"] = [
                "group_size": 32,
                "bits": 8,
                "mode": "affine",
                tablePath: ["group_size": 32, "bits": 4, "mode": "affine"],
            ]
            quantize(model: model, groupSize: 32, bits: 4, filter: { path, _ in path == tablePath })
        }
        try JSONSerialization.data(withJSONObject: config, options: [.sortedKeys]).write(to: src.appending(component: "config.json"))
        try Data("{}".utf8).write(to: src.appending(component: "tokenizer_config.json"))
        var macaqConfig = MACaQConfig()
        macaqConfig.hadamardBlock = 32
        macaqConfig.maxFlipIterations = 4
        let batches: [[Int32]] = [(0 ..< 16).map { Int32(($0 * 7 + 3) % 180) }]
        let (_, manifest) = try MACaQRefiner.quantizeModel(
            model, targetMode: .affine(bits: 3, groupSize: 32), calibrationTokenBatches: batches, config: macaqConfig)
        _ = try MACaQRefiner.writeMACaQDirectory(
            model: model as Module, manifest: manifest, alpha: macaqConfig.alpha, source: src, output: out)
        for url in try ExpertStreamingLoader.shardURLs(in: out) {
            try FileManager.default.setAttributes([.posixPermissions: 0o444], ofItemAtPath: url.path)
        }
        return out
    }

    @Test("MACaQ native loader keeps Gemma 4's affine per-layer table on disk with --experimental-ple-on-disk, matches resident logits bitwise, and leaves MACaQ layers intact (#994)")
    func macaqPerLayerTableOnDiskParity() async throws {
        let directory = try Self.macaqCheckpoint(family: .gemma4)
        defer { try? FileManager.default.removeItem(at: directory.deletingLastPathComponent()) }
        let residentContainer = try #require(try await MACaQNativeLoader.loadContainer(
            from: directory, tokenizerLoader: ByteTokenizerLoader(), pleOnDisk: false))
        let diskContainer = try #require(try await MACaQNativeLoader.loadContainer(
            from: directory, tokenizerLoader: ByteTokenizerLoader(), pleOnDisk: true))
        let resident = try await ExpertStreamingParityTests.outputs(residentContainer)
        let disk = try await ExpertStreamingParityTests.outputs(diskContainer)
        #expect(disk.tokens == resident.tokens)
        #expect(disk.logits == resident.logits)
        let inspection = try await diskContainer.perform { (context: ModelContext) throws -> ([String: [Int]], NGramQuantization?, Bool, NGramRowCacheStats, Int) in
            let shapes = Dictionary(uniqueKeysWithValues: context.model.parameters().flattened()
                .filter { $0.0.contains(DiskEmbeddingLoader.tableName) }.map { ($0.0, $0.1.shape) })
            let store = try #require(Self.store(in: context.model))
            let hasMACaQ = context.model.namedModules().contains { $0.1 is MACaQQuantizedLinear }
            store.resetStats()
            _ = context.model(MLXArray([Int32(7), 3, 7, 200, 3]).reshaped(1, -1), cache: try context.model.newCache(parameters: nil))
            return (shapes, store.index.quantization, hasMACaQ, store.stats, store.index.rowTotalBytes)
        }
        #expect(inspection.0 == ["model.\(DiskEmbeddingLoader.tableName).weight": [1]])
        #expect(inspection.1 == NGramQuantization(groupSize: 32, bits: 4, mode: .affine))
        #expect(inspection.2)
        #expect(inspection.3.misses == 3 && inspection.3.hits == 2)
        #expect(inspection.3.bytesRead == ByteCount(Int64(3 * inspection.4)))
    }

    @Test("MACaQ native loader with pleOnDisk on a model without a per-layer table loads resident as usual (#994)")
    func macaqWithoutPerLayerTableLoadsNormally() async throws {
        let directory = try Self.macaqCheckpoint(family: .qwen35)
        defer { try? FileManager.default.removeItem(at: directory.deletingLastPathComponent()) }
        let container = try #require(try await MACaQNativeLoader.loadContainer(
            from: directory, tokenizerLoader: ByteTokenizerLoader(), pleOnDisk: true))
        let installed = await container.perform { DiskEmbeddingLoader.isInstalled(in: $0.model) }
        #expect(!installed)
    }
}
