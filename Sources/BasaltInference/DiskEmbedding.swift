import Foundation
import MLX
import MLXNN
import MLXLMCommon
import BasaltCore

final class DiskEmbedding: Embedding, UntracedModule {
    let store: NGramRowStore

    init(store: NGramRowStore) {
        self.store = store
        super.init(weight: MLXArray.zeros([1], dtype: store.index.weightDType))
        freeze()
    }

    override var shape: (Int, Int) { (store.index.totalRows, store.index.embedDim) }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        do {
            return try store.lookup(clip(x, min: 0, max: store.index.totalRows - 1))
        } catch {
            preconditionFailure("disk embedding: \(error)")
        }
    }
}

extension ExpertPlan {
    init(placeholders: [Int: [String: Int]], dropped: [Int: Set<String>]) {
        self.placeholders = placeholders
        self.dropped = dropped
    }
}

enum DiskEmbeddingLoader {
    static let tableName = "embed_tokens_per_layer"
    static let defaultRowCacheBytes = ByteCount(32 * 1_048_576)

    static func loadContainer(from directory: URL, tokenizerLoader: any TokenizerLoader) async throws -> ModelContainer? {
        await MLXInferenceEngine.registerAliases()
        let configuration = try Data(contentsOf: directory.appending(component: "config.json"))
        let base = try JSONDecoder.json5().decode(BaseConfiguration.self, from: configuration)
        var failure: (any Error)?
        for family in ExpertStreamingLoader.families where await family.types.contains(base.modelType) {
            do {
                return try await load(directory, family: family, base: base, configuration: configuration, tokenizerLoader: tokenizerLoader)
            } catch {
                failure = error
            }
        }
        if let failure { throw failure }
        return nil
    }

    static func load(
        _ directory: URL, family: ExpertStreamingLoader.Family, base: BaseConfiguration, configuration: Data,
        tokenizerLoader: any TokenizerLoader
    ) async throws -> ModelContainer? {
        let model = try await family.types.createModel(configuration: configuration, modelType: base.modelType)
        guard let view = try prepare(for: model, in: directory, base: base) else { return nil }
        defer { try? FileManager.default.removeItem(at: view) }
        try InjectedBiasLoader.installIfPresent(in: directory, model: model)
        let headerSummary = BaseConfiguration.PerLayerQuantization.safetensorsHeaderSummary(in: directory)
        try base.perLayerQuantization?.installUntouchedQuantized(
            in: model,
            scaleKeys: headerSummary.scaleKeys,
            globalScaleKeys: headerSummary.globalScaleKeys,
            skipSSDResidentPLE: true,
            onlyPrefixMismatched: !headerSummary.needsVLMQwen35SanitizeWithMLXFormat)
        let request = ModelContainerLoadRequest(
            weightDirectory: view,
            configDirectory: directory,
            base: base,
            modelType: base.modelType,
            headerSummary: headerSummary,
            quantizationForSanitized: nil)
        return try await request.finalize(model: model, family: family, tokenizerLoader: tokenizerLoader)
    }

    static func prepare(
        for model: any LanguageModel, in directory: URL, base: BaseConfiguration
    ) throws -> URL? {
        guard let path = tablePath(in: model) else { return nil }
        let urls = try ExpertStreamingLoader.shardURLs(in: directory)
        let shards = try urls.map { try SafetensorsShard(url: $0) }
        let source = try sourceTable(of: path, model: model, shards: shards)
        let quant = try quantization(base, path: path, sourcePrefix: source.prefix, quantized: source.quantized)
        let store = try NGramRowStore(shards: urls, config: NGramRowStoreConfig(
            tablePrefix: source.prefix, quantization: quant,
            maxCacheBytes: defaultRowCacheBytes, bypassOSPageCache: false))
        try install(DiskEmbedding(store: store), at: path, in: model)
        let plan = residentPlan(prefix: source.prefix, shards: shards, itemSize: store.index.weightDType.size)
        return try ExpertStreamingLoader.residentView(of: directory, shards: shards, plan: plan)
    }

    static func isInstalled(in model: any LanguageModel) -> Bool {
        model.namedModules().contains { $0.1 is DiskEmbedding }
    }

    static func tablePath(in model: any LanguageModel) -> String? {
        model.namedModules().first { ($0.0 == tableName || $0.0.hasSuffix("." + tableName)) && $0.1 is Embedding }?.0
    }

    static func sourceTable(of path: String, model: any LanguageModel, shards: [SafetensorsShard]) throws -> (prefix: String, quantized: Bool) {
        var sources: [ObjectIdentifier: String] = [:]
        var weights: [String: MLXArray] = [:]
        var metadata: [String: String] = [:]
        for shard in shards {
            let (arrays, shardMetadata) = try loadArraysAndMetadata(url: shard.url)
            for (key, array) in arrays { sources[ObjectIdentifier(array)] = key }
            weights.merge(arrays) { _, new in new }
            if metadata.isEmpty { metadata = shardMetadata }
        }
        let sanitized = model.sanitize(weights: weights, metadata: metadata)
        guard let table = sanitized["\(path).weight"], let key = sources[ObjectIdentifier(table)], key.hasSuffix(".weight") else {
            throw BasaltError.inferenceError("disk per-layer table: \(path).weight is missing from the checkpoint or rewritten by the model's sanitize, so it cannot be read in place")
        }
        return (String(key.dropLast(".weight".count)), sanitized["\(path).scales"] != nil)
    }

    static func quantization(
        _ base: BaseConfiguration, path: String, sourcePrefix: String? = nil, quantized: Bool
    ) throws -> NGramQuantization? {
        guard quantized else { return nil }
        let resolved = base.perLayerQuantization?.resolvedQuantization(
            layer: path, extraCandidates: sourcePrefix.map { [$0] } ?? [])
        guard let (groupSize, bits, mode) = resolved?.asTuple, mode == .affine else {
            throw BasaltError.inferenceError("--experimental-ple-on-disk: \(path) is quantized without an affine quantization config; only unquantized and affine tables are read from disk — drop --experimental-ple-on-disk to load resident")
        }
        return NGramQuantization(groupSize: groupSize, bits: bits, mode: mode)
    }

    static func install(_ embedding: DiskEmbedding, at path: String, in model: any LanguageModel) throws {
        let modules = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        var parts = path.split(separator: ".").map(String.init)
        guard let key = parts.popLast(), let parent = modules[parts.joined(separator: ".")] else {
            throw BasaltError.inferenceError("disk per-layer table: \(path) has no parent module")
        }
        try parent.update(modules: ModuleChildren.unflattened([(key, embedding)]), verify: .noUnusedKeys)
        model.invalidateCompiledTraces()
    }

    static func residentPlan(prefix: String, shards: [SafetensorsShard], itemSize: Int) -> ExpertPlan {
        var placeholders: [Int: [String: Int]] = [:]
        var dropped: [Int: Set<String>] = [:]
        for (index, shard) in shards.enumerated() {
            if shard.entries["\(prefix).weight"] != nil { placeholders[index] = ["\(prefix).weight": itemSize] }
            let quantization = Set(["scales", "biases"].map { "\(prefix).\($0)" }.filter { shard.entries[$0] != nil })
            if !quantization.isEmpty { dropped[index] = quantization }
        }
        return ExpertPlan(placeholders: placeholders, dropped: dropped)
    }
}
