import BasaltCore
import Foundation
import MLX

extension UniversalModelConverter {
    static func tryDirectGGUFQ4Repack(
        request: ModelConversionRequest,
        detected: DetectedSourceCheckpoint,
        sourceURL: URL,
        outputURL: URL,
        onProgress: @escaping @Sendable (ModelConversionProgress) -> Void
    ) throws -> ModelConversionResult? {
        guard let (entries, configJSON) = directGGUFQ4Inputs(request: request, detected: detected, sourceURL: sourceURL) else {
            return nil
        }
        var json = configJSON
        onProgress(ModelConversionProgress(phase: "quantizing", completed: 1, total: 2, message: "Repacking GGUF Q4_0 weights to MLX affine:4:32"))
        try FileManager.default.createDirectory(at: outputURL, withIntermediateDirectories: true)
        json["gguf_quantization"] = nil
        let block: [String: Any] = ["bits": GGUFQ4Repacker.bits, "group_size": GGUFQ4Repacker.groupSize, "mode": "affine"]
        json["quantization"] = block
        json["quantization_config"] = block
        try copySidecarsForGGUFRepack(from: sourceURL, to: outputURL)
        try JSONSerialization.data(withJSONObject: json, options: [.prettyPrinted, .sortedKeys])
            .write(to: outputURL.appending(component: "config.json"))
        let shards = try FileManager.default.contentsOfDirectory(atPath: sourceURL.path)
            .filter { $0.hasSuffix(".safetensors") && !$0.hasPrefix(".") }
            .sorted()
        var writer = ShardWriter(directory: outputURL, maxBytes: 5 << 30, metadata: ["format": "mlx"])
        var bytesAfter: Int64 = 0
        for name in shards {
            let arrays = try loadArrays(url: sourceURL.appending(component: name))
            for key in arrays.keys.sorted() {
                guard let tensor = arrays[key] else { continue }
                let outArrays = try repackOrPassThrough(key: key, tensor: tensor, entries: entries)
                for (_, arr) in outArrays {
                    eval(arr)
                    bytesAfter += Int64(arr.nbytes)
                }
                try writer.add(outArrays)
            }
        }
        let shardCount = try writer.finish()
        onProgress(ModelConversionProgress(phase: "writing", completed: 2, total: 2, message: "Finished \(request.outputId)"))
        return ModelConversionResult(outputId: request.outputId, bytesBefore: detected.totalBytes, bytesAfter: bytesAfter, shards: shardCount)
    }

    private static func directGGUFQ4Inputs(
        request: ModelConversionRequest,
        detected: DetectedSourceCheckpoint,
        sourceURL: URL
    ) -> (entries: [String: GGUFNativeLoader.Entry], json: [String: Any])? {
        guard detected.format == "gguf-native",
              request.target == .affine(bits: GGUFQ4Repacker.bits, groupSize: GGUFQ4Repacker.groupSize),
              !request.pvTune,
              !request.macaqRefine,
              !request.qatRefine,
              request.adapter == nil,
              (request.recipe ?? "rtn").lowercased() == "rtn",
              let entries = GGUFNativeLoader.entries(in: sourceURL),
              !entries.isEmpty else {
            return nil
        }
        for entry in entries.values {
            guard entry.type == GGMLType.q4_0.name, entry.inputOrder != true,
                  entry.hadamardBlock == nil, entry.preScale != true else {
                return nil
            }
        }
        let cfgURL = sourceURL.appending(component: "config.json")
        guard let rawCfg = try? Data(contentsOf: cfgURL),
              let json = (try? JSONSerialization.jsonObject(with: rawCfg)) as? [String: Any],
              json["quantization"] == nil, json["quantization_config"] == nil else {
            return nil
        }
        return (entries, json)
    }

    private static func repackOrPassThrough(
        key: String,
        tensor: MLXArray,
        entries: [String: GGUFNativeLoader.Entry]
    ) throws -> [String: MLXArray] {
        guard key.hasSuffix(".weight") else { return [key: tensor] }
        let base = String(key.dropLast(".weight".count))
        guard entries[base] != nil else { return [key: tensor] }
        guard tensor.ndim == 2, tensor.dtype == .uint8,
              tensor.dim(1) > 0, tensor.dim(1).isMultiple(of: GGUFQ4Repacker.blockBytes) else {
            throw BasaltError.invalidRequestStructure(details: "Q4_0 repack expected 2D uint8 tensor with row bytes multiple of 18 for \(key)")
        }
        let rows = tensor.dim(0)
        let columns = (tensor.dim(1) / GGUFQ4Repacker.blockBytes) * GGUFQ4Repacker.groupSize
        let raw = tensor.asArray(UInt8.self)
        let repacked = try GGUFQ4Repacker.repack(raw.span.bytes, rows: rows, columns: columns)
        let w = MLXArray(repacked.weights, [rows, columns / 8])
        let s = MLXArray(repacked.scales, [rows, columns / GGUFQ4Repacker.groupSize])
        let b = MLXArray(repacked.biases, [rows, columns / GGUFQ4Repacker.groupSize])
        return [key: w, base + ".scales": s, base + ".biases": b]
    }

    private static func copySidecarsForGGUFRepack(from source: URL, to output: URL) throws {
        let fm = FileManager.default
        for name in try fm.contentsOfDirectory(atPath: source.path) where !name.hasPrefix(".") {
            let lower = name.lowercased()
            guard lower != "config.json",
                  !lower.hasSuffix(".safetensors"),
                  !lower.hasSuffix(".safetensors.index.json") else { continue }
            let file = source.appending(component: name).resolvingSymlinksInPath()
            guard (try? file.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true else { continue }
            try fm.copyItem(at: file, to: output.appending(component: name))
        }
    }
}
