import Foundation
import MLX
import MLXLMCommon

struct PackedWeight {
    var scales: MLXArray
    var biases: MLXArray?
    var globalScale: MLXArray? = nil
    var directGlobalScale: Bool = false
    var quantization: BaseConfiguration.Quantization

    func arrays(_ base: String, weight: MLXArray) -> [String: MLXArray] {
        var arrays = [base + ".weight": weight, base + ".scales": scales]
        arrays[base + ".biases"] = biases
        arrays[base + ".global_scale"] = globalScale
        return arrays
    }
}

struct SourceLayout {
    let shards: [URL]
    let shardOf: [String: URL]
    let quantization: BaseConfiguration.PerLayerQuantization?
    let allowsBareStackedExperts: Bool
    let globalScaledLinears: Set<String>

    init(directory: URL, config: [String: Any], configData: Data) throws {
        let index = (try? Data(contentsOf: directory.appending(component: "model.safetensors.index.json")))
            .flatMap { (try? JSONSerialization.jsonObject(with: $0)) as? [String: Any] }
        let files = Set(try FileManager.default.contentsOfDirectory(atPath: directory.path))
        shards = ModelDeepCheck.weightFiles(in: files, prefix: "", weightMap: index?["weight_map"] as? [String: String])
            .map { directory.appending(component: $0) }
        guard !shards.isEmpty else { throw WeightConverter.Failure.malformed("no .safetensors weights in \(directory.path)") }
        var shardOf: [String: URL] = [:]
        for shard in shards {
            for key in try loadArrays(url: shard).keys { shardOf[key] = shard }
        }
        self.shardOf = shardOf
        let modelType = (config["model_type"] as? String)
            ?? ((config["text_config"] as? [String: Any])?["model_type"] as? String)
        let bareExpertModelTypes = Set(AliceAIModel.supportedModelTypes + Qwen4ExpModel.supportedModelTypes)
        allowsBareStackedExperts = modelType.map { bareExpertModelTypes.contains($0.lowercased()) } ?? false
        globalScaledLinears = Self.directGlobalScaledLayers(in: config)
        quantization = (config["quantization"] == nil && config["quantization_config"] == nil)
            ? nil : try JSONDecoder.json5().decode(BaseConfiguration.self, from: configData).perLayerQuantization
        for key in shardOf.keys where key.hasSuffix(".scales") {
            let base = String(key.dropLast(".scales".count))
            if shardOf[base + ".weight"] != nil, quantization?.resolvedQuantization(layer: base) == nil {
                throw WeightConverter.Failure.malformed("\(base) is quantized but config.json has no quantization for it")
            }
        }
    }

    static func directGlobalScaledLayers(in config: [String: Any]) -> Set<String> {
        let entries = (config["raon_global_scaled_linears"] as? [String]) ?? []
        var out: Set<String> = []
        for entry in entries {
            out.insert(entry)
            out.insert(entry.hasPrefix("model.") ? String(entry.dropFirst("model.".count)) : "model.\(entry)")
        }
        return out
    }

    func isCompanion(_ key: String) -> Bool {
        let base: String
        if key.hasSuffix(".scales") { base = String(key.dropLast(".scales".count)) }
        else if key.hasSuffix(".biases") { base = String(key.dropLast(".biases".count)) }
        else if key.hasSuffix(".global_scale") { base = String(key.dropLast(".global_scale".count)) }
        else { return false }
        return shardOf[base + ".weight"] != nil && shardOf[base + ".scales"] != nil
    }

    func packed(_ key: String, taking arrays: inout [String: MLXArray]) throws -> PackedWeight? {
        guard key.hasSuffix(".weight") else { return nil }
        let base = String(key.dropLast(".weight".count))
        guard shardOf[base + ".scales"] != nil, let quantization = quantization?.resolvedQuantization(layer: base) else { return nil }
        func take(_ name: String) throws -> MLXArray? {
            guard let shard = shardOf[name] else { return nil }
            return try arrays.removeValue(forKey: name) ?? loadArrays(url: shard)[name]
        }
        guard let scales = try take(base + ".scales") else { return nil }
        return PackedWeight(
            scales: scales, biases: try take(base + ".biases"),
            globalScale: try take(base + ".global_scale"),
            directGlobalScale: globalScaledLinears.contains(base),
            quantization: quantization)
    }
}

struct ShardWriter {
    let directory: URL
    let maxBytes: Int
    let metadata: [String: String]
    private var pending: [String: MLXArray] = [:]
    private var pendingBytes = 0
    private var written: [[String]] = []
    private var totalBytes = 0

    init(directory: URL, maxBytes: Int, metadata: [String: String]) {
        self.directory = directory
        self.maxBytes = maxBytes
        self.metadata = metadata
    }

    mutating func add(_ arrays: [String: MLXArray]) throws {
        let bytes = arrays.values.reduce(0) { $0 + $1.nbytes }
        if !pending.isEmpty, pendingBytes + bytes > maxBytes { try flush() }
        eval(Array(arrays.values))
        pending.merge(arrays) { _, new in new }
        pendingBytes += bytes
    }

    mutating func finish() throws -> Int {
        if !pending.isEmpty { try flush() }
        var weightMap: [String: String] = [:]
        for (index, keys) in written.enumerated() {
            let name = written.count == 1
                ? "model.safetensors" : String(format: "model-%05d-of-%05d.safetensors", index + 1, written.count)
            try FileManager.default.moveItem(at: part(index), to: directory.appending(component: name))
            for key in keys { weightMap[key] = name }
        }
        let index: [String: Any] = ["metadata": ["total_size": totalBytes], "weight_map": weightMap]
        try JSONSerialization.data(withJSONObject: index, options: [.prettyPrinted, .sortedKeys])
            .write(to: directory.appending(component: "model.safetensors.index.json"))
        return written.count
    }

    private mutating func flush() throws {
        try save(arrays: pending, metadata: metadata, url: part(written.count))
        written.append(Array(pending.keys))
        totalBytes += pendingBytes
        pending = [:]
        pendingBytes = 0
        Memory.clearCache()
    }

    private func part(_ index: Int) -> URL {
        directory.appending(component: "part-\(index).safetensors")
    }
}
