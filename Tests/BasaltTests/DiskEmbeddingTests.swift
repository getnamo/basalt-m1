import Foundation
import Testing
import MLX
import MLXNN
import MLXLMCommon
@testable import BasaltCore
@testable import BasaltInference

@Suite("Gemma 4's per-layer token table stays in its safetensors and each forward reads only its tokens' rows behind --experimental-ple-on-disk (#940)", .serialized)
struct DiskEmbeddingTests {
    static func checkpoint(quantized: Bool, family: TinyModel.Family = .gemma4) throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("ple-on-disk-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        var config = try #require(try JSONSerialization.jsonObject(with: Data(family.config.utf8)) as? [String: Any])
        let model = try TinyModel.make(family)
        if quantized {
            config["quantization"] = ["group_size": 32, "bits": 4]
            quantize(model: model, groupSize: 32, bits: 4, filter: { path, _ in path.hasSuffix(DiskEmbeddingLoader.tableName) })
        }
        try JSONSerialization.data(withJSONObject: config).write(to: directory.appendingPathComponent("config.json"))
        try save(arrays: Dictionary(uniqueKeysWithValues: model.parameters().flattened()), url: directory.appendingPathComponent("model.safetensors"))
        return directory
    }

    static func onDisk(_ directory: URL) async throws -> ModelContainer {
        try #require(try await DiskEmbeddingLoader.loadContainer(from: directory, tokenizerLoader: ByteTokenizerLoader()))
    }

    static func store(in model: Module) -> NGramRowStore? {
        model.namedModules().lazy.compactMap { ($0.1 as? DiskEmbedding)?.store }.first
    }

    @Test("Logits are bitwise equal and 16 greedy tokens identical with the table read from disk, unquantized and affine 4-bit", arguments: [false, true])
    func parity(quantized: Bool) async throws {
        let directory = try Self.checkpoint(quantized: quantized)
        defer { try? FileManager.default.removeItem(at: directory) }
        let resident = try await ExpertStreamingParityTests.outputs(try await loadModelContainer(from: directory, using: ByteTokenizerLoader()))
        let container = try await Self.onDisk(directory)
        let disk = try await ExpertStreamingParityTests.outputs(container)
        #expect(disk.tokens == resident.tokens)
        #expect(disk.logits == resident.logits)
        let quantization = await container.perform { Self.store(in: $0.model)?.index.quantization }
        #expect(quantization == (quantized ? NGramQuantization(groupSize: 32, bits: 4) : nil))
    }

    @Test("The loaded model keeps a one-element placeholder for the table, reads distinct rows on cold miss, and hits the bounded LRU on repeat")
    func readsOnlyRequestedRows() async throws {
        let directory = try Self.checkpoint(quantized: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let container = try await Self.onDisk(directory)
        let tokens: [Int32] = [7, 3, 7, 200, 3]
        let (shapes, first, second, rowBytes) = try await container.perform { (context: ModelContext) throws -> ([String: [Int]], NGramRowCacheStats, NGramRowCacheStats, Int) in
            let shapes = Dictionary(uniqueKeysWithValues: context.model.parameters().flattened()
                .filter { $0.0.contains(DiskEmbeddingLoader.tableName) }.map { ($0.0, $0.1.shape) })
            let store = try #require(Self.store(in: context.model))
            store.resetStats()
            let batch = MLXArray(tokens).reshaped(1, -1)
            let cold = context.model(batch, cache: try context.model.newCache(parameters: nil)).asArray(Float.self)
            let firstStats = store.stats
            let warm = context.model(batch, cache: try context.model.newCache(parameters: nil)).asArray(Float.self)
            #expect(cold == warm)
            return (shapes, firstStats, store.stats, store.index.rowTotalBytes)
        }
        #expect(shapes == ["model.\(DiskEmbeddingLoader.tableName).weight": [1]])
        #expect(first.misses == 3 && first.hits == 2)
        #expect(first.bytesRead == ByteCount(Int64(3 * rowBytes)))
        #expect(first.cachedRows == 3 && first.capacityRows > 0)
        #expect(Int64(first.capacityRows) <= max(1, DiskEmbeddingLoader.defaultRowCacheBytes.rawValue / Int64(rowBytes)))
        #expect(second.misses == 3 && second.hits == 7)
        #expect(second.bytesRead == ByteCount(Int64(3 * rowBytes)))
    }

    @Test("NGramRowStoreConfig defaults to F_NOCACHE while DiskEmbeddingLoader enables bounded OS page-cache reads")
    func defaultOSPageCacheConfig() throws {
        #expect(NGramRowStoreConfig().bypassOSPageCache)
        let custom = NGramRowStoreConfig(maxCacheBytes: DiskEmbeddingLoader.defaultRowCacheBytes, bypassOSPageCache: false)
        #expect(!custom.bypassOSPageCache)
        #expect(custom.maxCacheBytes == DiskEmbeddingLoader.defaultRowCacheBytes)
    }

    @Test("A model without a per-layer table is not taken over, so the engine loads it as usual")
    func modelWithoutTable() async throws {
        let qwen3 = ExpertStreamingParityTests.fixtures.appendingPathComponent("qwen3")
        #expect(try await DiskEmbeddingLoader.loadContainer(from: qwen3, tokenizerLoader: ByteTokenizerLoader()) == nil)
    }

    @Test("With the table on disk the fit analyzer counts its weight, scales and biases as SSD-resident, and without it counts nothing")
    func fitStopsCountingTable() throws {
        let directory = try Self.checkpoint(quantized: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let (rows, columns, groupSize, bits, float32) = (256, 4 * 16, 32, 4, 4)
        let packed = rows * (columns * bits / 32) * 4
        let groups = rows * (columns / groupSize) * float32
        #expect(ModelFitAnalyzer.ssdResidentBytes(in: directory) == .zero)
        #expect(ModelFitAnalyzer.ssdResidentBytes(in: directory, perLayerTableOnDisk: true) == ByteCount(Int64(packed + 2 * groups)))
    }

    @Test("With the flag on, a MoE that has a per-layer table still streams its experts, and a model with no routed experts falls back to the table on disk (#951)")
    func expertStreamingComesFirst() async throws {
        var configuration = EngineConfiguration()
        configuration.pleOnDisk = true
        configuration.expertStreaming = ExpertStreaming()
        let engine = MLXInferenceEngine(configuration)
        let moe = try Self.checkpoint(quantized: false, family: .gemma4Moe)
        defer { try? FileManager.default.removeItem(at: moe) }
        let dense = try Self.checkpoint(quantized: false)
        defer { try? FileManager.default.removeItem(at: dense) }
        for directory in [moe, dense] {
            try Data(RWKVWorldTokenizerTests.vocabulary.utf8).write(to: directory.appending(component: RWKVWorldVocabulary.fileName))
        }
        let streamed = try await engine.loadContainer(from: moe)
        let streamedKinds = await streamed.perform { (ExpertStreamingLoader.store(in: $0.model) != nil, Self.store(in: $0.model) != nil) }
        #expect(streamedKinds.0 && !streamedKinds.1)
        let onDisk = try await engine.loadContainer(from: dense)
        let onDiskKinds = await onDisk.perform { (ExpertStreamingLoader.store(in: $0.model) != nil, Self.store(in: $0.model) != nil) }
        #expect(!onDiskKinds.0 && onDiskKinds.1)
    }

    @Test("A plain table key (prefix.weight with scales and biases) indexes as one logical shard beside the sharded n-gram layout")
    func plainTableIndexes() throws {
        let directory = try Self.checkpoint(quantized: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = try NGramRowStore(directory: directory, config: NGramRowStoreConfig(
            tablePrefix: "model.\(DiskEmbeddingLoader.tableName)", quantization: NGramQuantization(groupSize: 32, bits: 4), maxCachedRows: 0))
        #expect(store.index.totalRows == 256 && store.index.embedDim == 64 && store.index.shards.count == 1)
    }
}
