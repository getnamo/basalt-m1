import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package enum MediaDiTStrictLoader {
    private struct SafetensorsIndex: Decodable {
        let weightMap: [String: String]

        enum CodingKeys: String, CodingKey {
            case weightMap = "weight_map"
        }
    }

    package static func resolveTransformerWeightDir(in directory: URL) -> URL {
        let tfSub = directory.appending(component: "transformer")
        return hasCheckpointFiles(in: tfSub) ? tfSub : directory
    }

    package static func safetensorsFiles(in directory: URL) -> [URL] {
        let names = (try? FileManager.default.contentsOfDirectory(atPath: directory.path)) ?? []
        return names
            .filter { $0.hasSuffix(".safetensors") && !$0.hasPrefix(".") }
            .sorted()
            .map { directory.appending(component: $0) }
    }

    package static func hasCheckpointFiles(in directory: URL) -> Bool {
        for idxName in ["model.safetensors.index.json", "diffusion_pytorch_model.safetensors.index.json"] {
            if ImageStrictWeightLoader.isRegularFile(directory.appending(component: idxName)) {
                return true
            }
        }
        return safetensorsFiles(in: directory).contains { ImageStrictWeightLoader.isRegularFile($0) }
    }

    package static func loadDirectoryTensors(
        in directory: URL,
        tag: String
    ) throws(BasaltError) -> (tensors: [String: MLXArray], sourcePath: String) {
        for indexName in ["model.safetensors.index.json", "diffusion_pytorch_model.safetensors.index.json"] {
            let indexURL = directory.appending(component: indexName)
            if ImageStrictWeightLoader.isRegularFile(indexURL) {
                let tensors = try loadShardedIndex(at: indexURL, in: directory, tag: tag)
                return (tensors, indexURL.path)
            }
        }
        let shards = safetensorsFiles(in: directory).filter { ImageStrictWeightLoader.isRegularFile($0) }
        guard !shards.isEmpty else {
            throw .weightsCorrupted(path: directory.path, reason: "\(tag): missing safetensors checkpoint")
        }
        let combined = try mergeShardFiles(shards, tag: tag)
        return (combined, shards.count == 1 ? shards[0].path : directory.path)
    }

    private static func loadShardedIndex(
        at indexURL: URL,
        in directory: URL,
        tag: String
    ) throws(BasaltError) -> [String: MLXArray] {
        let decoded: SafetensorsIndex
        do {
            let data = try Data(contentsOf: indexURL.resolvingSymlinksInPath())
            decoded = try JSONDecoder().decode(SafetensorsIndex.self, from: data)
        } catch {
            throw .weightsCorrupted(path: indexURL.path, reason: "\(tag): invalid index: \(error.localizedDescription)")
        }
        let shardNames = Array(Set(decoded.weightMap.values)).sorted()
        guard !shardNames.isEmpty else {
            throw .weightsCorrupted(path: indexURL.path, reason: "\(tag): empty weight_map")
        }
        var shardURLs: [URL] = []
        shardURLs.reserveCapacity(shardNames.count)
        for name in shardNames {
            guard !name.isEmpty, !name.contains("/"), !name.contains("\\"), !name.contains("..") else {
                throw .weightsCorrupted(path: indexURL.path, reason: "\(tag): invalid shard filename '\(name)'")
            }
            let shardURL = directory.appending(component: name)
            guard ImageStrictWeightLoader.isRegularFile(shardURL) else {
                throw .weightsCorrupted(path: shardURL.path, reason: "\(tag): missing shard '\(name)'")
            }
            shardURLs.append(shardURL)
        }
        return try mergeShardFiles(shardURLs, tag: tag)
    }

    private static func mergeShardFiles(_ shards: [URL], tag: String) throws(BasaltError) -> [String: MLXArray] {
        var combined: [String: MLXArray] = [:]
        for shard in shards {
            do {
                let arrays = try MLX.loadArrays(url: shard)
                for (key, value) in arrays {
                    guard combined[key] == nil else {
                        throw BasaltError.weightsCorrupted(path: shard.path, reason: "\(tag): duplicate key '\(key)'")
                    }
                    combined[key] = value
                }
            } catch let error as BasaltError {
                throw error
            } catch {
                throw .weightsCorrupted(path: shard.path, reason: error.localizedDescription)
            }
        }
        return combined
    }

    package static func installQuantizationIfPresent(
        in directories: [URL],
        model: Module,
        scaleKeys: Set<String>
    ) throws(BasaltError) {
        for dir in directories {
            if let manifest = try MACaQNativeLoader.manifest(in: dir) {
                try MACaQNativeLoader.install(manifest.modules, in: model)
                return
            }
        }
        for dir in directories {
            let cfgURL = dir.appending(component: "config.json")
            guard ImageStrictWeightLoader.isRegularFile(cfgURL),
                  let data = try? Data(contentsOf: cfgURL.resolvingSymlinksInPath()),
                  let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
                  json["quantization"] != nil || json["quantization_config"] != nil,
                  let base = try? JSONDecoder.json5().decode(BaseConfiguration.self, from: data),
                  let perLayer = base.perLayerQuantization else {
                continue
            }
            try MACaQNativeLoader.installUntouchedQuantized(perLayer: perLayer, scaleKeys: scaleKeys, in: model)
            return
        }
    }

    package static func applyStrictUpdate(
        expected: [String: MLXArray],
        sanitized: [String: MLXArray],
        into model: Module,
        path: String,
        tag: String
    ) throws(BasaltError) {
        let expectedKeys = Set(expected.keys)
        let mappedKeys = Set(sanitized.keys)
        let missing = expectedKeys.subtracting(mappedKeys)
        let extra = mappedKeys.subtracting(expectedKeys)
        guard missing.isEmpty && extra.isEmpty else {
            let missingList = missing.sorted().prefix(6).joined(separator: ", ")
            let extraList = extra.sorted().prefix(6).joined(separator: ", ")
            throw .weightsCorrupted(
                path: path,
                reason: "\(tag): strict parameter mismatch: missing=\(missing.count) [\(missingList)], extra=\(extra.count) [\(extraList)]"
            )
        }
        var updates: [(String, MLXArray)] = []
        updates.reserveCapacity(expected.count)
        for key in expectedKeys.sorted() {
            guard let target = expected[key], let source = sanitized[key] else { continue }
            guard target.shape == source.shape else {
                throw .weightsCorrupted(
                    path: path,
                    reason: "\(tag): shape mismatch for '\(key)': expected \(target.shape), got \(source.shape)"
                )
            }
            updates.append((key, source))
        }
        do {
            try model.update(parameters: ModuleParameters.unflattened(updates), verify: .all)
        } catch {
            throw .weightsCorrupted(path: path, reason: "\(tag): parameter update failed: \(error.localizedDescription)")
        }
        eval(model)
    }
}
