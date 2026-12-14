import Foundation
import MLX
import MLXNN
import BasaltCore

package struct ImageStrictLoadReport: Sendable, Equatable {
    package let checkpointKeyCount: Int
    package let modelParameterCount: Int
    package let loadedParameterCount: Int
    package let transposedConv2dCount: Int
    package let componentPaths: [String]

    package var zeroRandomParameters: Bool {
        modelParameterCount > 0 && loadedParameterCount == modelParameterCount
    }
}

package enum ImageStrictWeightLoader {
    private struct SafetensorsIndex: Decodable {
        let weightMap: [String: String]

        enum CodingKeys: String, CodingKey {
            case weightMap = "weight_map"
        }
    }

    struct ComponentBatch {
        let label: String
        let path: String
        var tensors: [String: MLXArray]
    }

    package static func loadStrict(
        directory: URL,
        into module: Module,
        vaeModule: Module? = nil,
        externalDecoderDirectory: URL? = nil,
        family: String
    ) throws(BasaltError) -> ImageStrictLoadReport {
        let (batches, sourcePaths) = try collectComponentBatches(
            directory: directory,
            externalDecoderDirectory: externalDecoderDirectory,
            family: family
        )
        let scaleModulePaths = collectScaleModulePaths(batches: batches)
        try installQuantizationIfPresent(
            directory: directory,
            into: module,
            vaeModule: vaeModule,
            externalDecoderDirectory: externalDecoderDirectory,
            scaleModulePaths: scaleModulePaths
        )
        let expectedAll = Dictionary(uniqueKeysWithValues: module.parameters().flattened())
        let (mapped, rawCount, transposedCount) = try remapAndValidate(
            batches: batches,
            expected: expectedAll,
            family: family
        )
        try applyVerifiedParameters(
            expected: expectedAll,
            mapped: mapped,
            into: module,
            family: family,
            path: directory.path
        )
        return ImageStrictLoadReport(
            checkpointKeyCount: rawCount,
            modelParameterCount: expectedAll.count,
            loadedParameterCount: mapped.count,
            transposedConv2dCount: transposedCount,
            componentPaths: sourcePaths
        )
    }

    private static func collectComponentBatches(
        directory: URL,
        externalDecoderDirectory: URL?,
        family: String
    ) throws(BasaltError) -> (batches: [ComponentBatch], paths: [String]) {
        var batches: [ComponentBatch] = []
        var paths: [String] = []
        var seenKeys: Set<String> = []
        if hasCheckpointFiles(in: directory) {
            let (rootTensors, rootPath) = try loadDirectoryTensors(in: directory, family: family)
            let prefixed = try prefixWithoutDuplicates(rootTensors, prefix: "", seen: &seenKeys, family: family, sourcePath: rootPath)
            batches.append(ComponentBatch(label: "root", path: rootPath, tensors: prefixed))
            paths.append(rootPath)
        }
        let componentDirs: [(subpath: String, prefix: String)] = [
            ("transformer", ""),
            ("text_encoder", "text_enc."),
            ("text_encoder_2", "text_enc.t5."),
            ("vae", "vae."),
        ]
        for (subpath, prefix) in componentDirs {
            if subpath == "vae" && externalDecoderDirectory != nil { continue }
            let compDir = directory.appending(component: subpath)
            guard hasCheckpointFiles(in: compDir) else { continue }
            let (compTensors, compPath) = try loadDirectoryTensors(in: compDir, family: family)
            let effectivePrefix = resolveComponentPrefix(subpath: subpath, defaultPrefix: prefix, keys: compTensors.keys)
            let prefixed = try prefixWithoutDuplicates(compTensors, prefix: effectivePrefix, seen: &seenKeys, family: family, sourcePath: compPath)
            batches.append(ComponentBatch(label: subpath, path: compPath, tensors: prefixed))
            paths.append(compPath)
        }
        if let externalDecoderDirectory {
            let extBatch = try loadExternalVAEBatch(
                externalDecoderDirectory: externalDecoderDirectory,
                batches: &batches,
                seen: &seenKeys,
                family: family
            )
            batches.append(extBatch)
            paths.append(extBatch.path)
        }
        guard batches.contains(where: { !$0.tensors.isEmpty }) else {
            throw .weightsCorrupted(
                path: directory.path,
                reason: "\(family): missing safetensors checkpoint (refusing random initialization)"
            )
        }
        return (batches, paths)
    }

    private static func loadExternalVAEBatch(
        externalDecoderDirectory: URL,
        batches: inout [ComponentBatch],
        seen: inout Set<String>,
        family: String
    ) throws(BasaltError) -> ComponentBatch {
        let vaeDir = hasCheckpointFiles(in: externalDecoderDirectory.appending(component: "vae"))
            ? externalDecoderDirectory.appending(component: "vae")
            : externalDecoderDirectory
        let (vaeTensors, vaePath) = try loadDirectoryTensors(in: vaeDir, family: "\(family).vae")
        for idx in batches.indices {
            for key in Array(batches[idx].tensors.keys) where key.hasPrefix("vae.") {
                batches[idx].tensors.removeValue(forKey: key)
                seen.remove(key)
            }
        }
        let vaePrefix = vaeTensors.keys.allSatisfy({ $0.hasPrefix("vae.") }) ? "" : "vae."
        let prefixed = try prefixWithoutDuplicates(vaeTensors, prefix: vaePrefix, seen: &seen, family: "\(family).vae", sourcePath: vaePath)
        return ComponentBatch(label: "external_vae", path: vaePath, tensors: prefixed)
    }

    private static func resolveComponentPrefix<C: Collection>(
        subpath: String,
        defaultPrefix: String,
        keys: C
    ) -> String where C.Element == String {
        guard !defaultPrefix.isEmpty else { return "" }
        if keys.allSatisfy({ $0.hasPrefix(defaultPrefix) }) {
            return ""
        }
        if subpath == "text_encoder", keys.contains(where: { $0.hasPrefix("token_embedding.") || $0.hasPrefix("text_model.") }) {
            return "text_enc.clip."
        }
        if subpath == "text_encoder_2", keys.allSatisfy({ $0.hasPrefix("t5.") }) {
            return "text_enc."
        }
        return defaultPrefix
    }

    private static func prefixWithoutDuplicates(
        _ incoming: [String: MLXArray],
        prefix: String,
        seen: inout Set<String>,
        family: String,
        sourcePath: String
    ) throws(BasaltError) -> [String: MLXArray] {
        var prefixed: [String: MLXArray] = [:]
        prefixed.reserveCapacity(incoming.count)
        for (rawKey, tensor) in incoming {
            let fullKey = prefix.isEmpty ? rawKey : (prefix + rawKey)
            guard seen.insert(fullKey).inserted else {
                throw .weightsCorrupted(
                    path: sourcePath,
                    reason: "\(family): duplicate tensor key '\(fullKey)' across checkpoint shards"
                )
            }
            prefixed[fullKey] = tensor
        }
        return prefixed
    }

    private static func mergeWithoutDuplicates(
        _ incoming: [String: MLXArray],
        prefix: String,
        into combined: inout [String: MLXArray],
        family: String,
        sourcePath: String
    ) throws(BasaltError) {
        for (rawKey, tensor) in incoming {
            let fullKey = prefix.isEmpty ? rawKey : (prefix + rawKey)
            guard combined[fullKey] == nil else {
                throw .weightsCorrupted(
                    path: sourcePath,
                    reason: "\(family): duplicate tensor key '\(fullKey)' across checkpoint shards"
                )
            }
            combined[fullKey] = tensor
        }
    }
}

extension ImageStrictWeightLoader {
    package static func isRegularFile(_ url: URL) -> Bool {
        let resolved = url.resolvingSymlinksInPath()
        guard let values = try? resolved.resourceValues(forKeys: [.isRegularFileKey]) else {
            return false
        }
        return values.isRegularFile == true
    }

    private static func hasCheckpointFiles(in directory: URL) -> Bool {
        var isDir: ObjCBool = false
        guard FileManager.default.fileExists(atPath: directory.path, isDirectory: &isDir), isDir.boolValue else {
            return false
        }
        for idxName in ["model.safetensors.index.json", "diffusion_pytorch_model.safetensors.index.json"] {
            if isRegularFile(directory.appending(component: idxName)) {
                return true
            }
        }
        let entries = (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? []
        return entries.contains { $0.pathExtension.lowercased() == "safetensors" && isRegularFile($0) }
    }

    private static func loadDirectoryTensors(
        in directory: URL,
        family: String
    ) throws(BasaltError) -> (tensors: [String: MLXArray], sourcePath: String) {
        for indexName in ["model.safetensors.index.json", "diffusion_pytorch_model.safetensors.index.json"] {
            let indexURL = directory.appending(component: indexName)
            if isRegularFile(indexURL) {
                let tensors = try loadShardedIndex(at: indexURL, in: directory, family: family)
                return (tensors, indexURL.path)
            }
        }
        let entries = (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? []
        let shards = entries
            .filter { $0.pathExtension.lowercased() == "safetensors" && isRegularFile($0) }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        guard !shards.isEmpty else {
            throw .weightsCorrupted(
                path: directory.path,
                reason: "\(family): missing safetensors checkpoint (refusing random initialization)"
            )
        }
        var combined: [String: MLXArray] = [:]
        for shard in shards {
            let loaded = try loadSafetensorsFile(at: shard, family: family)
            try mergeWithoutDuplicates(loaded, prefix: "", into: &combined, family: family, sourcePath: shard.path)
        }
        return (combined, shards.count == 1 ? shards[0].path : directory.path)
    }

    private static func loadShardedIndex(
        at indexURL: URL,
        in directory: URL,
        family: String
    ) throws(BasaltError) -> [String: MLXArray] {
        let decoded: SafetensorsIndex
        do {
            let data = try Data(contentsOf: indexURL.resolvingSymlinksInPath())
            decoded = try JSONDecoder().decode(SafetensorsIndex.self, from: data)
        } catch {
            throw .weightsCorrupted(path: indexURL.path, reason: "\(family): invalid safetensors index: \(error.localizedDescription)")
        }
        let shardNames = Array(Set(decoded.weightMap.values)).sorted()
        guard !shardNames.isEmpty else {
            throw .weightsCorrupted(path: indexURL.path, reason: "\(family): safetensors index has empty weight_map")
        }
        for name in shardNames {
            guard !name.isEmpty, !name.contains("/"), !name.contains("\\"), !name.contains("..") else {
                throw .weightsCorrupted(path: indexURL.path, reason: "\(family): invalid shard filename '\(name)'")
            }
        }
        var combined: [String: MLXArray] = [:]
        for name in shardNames {
            let shardURL = directory.appending(component: name)
            let loaded = try loadSafetensorsFile(at: shardURL, family: family)
            try mergeWithoutDuplicates(loaded, prefix: "", into: &combined, family: family, sourcePath: indexURL.path)
        }
        return combined
    }

    private static func loadSafetensorsFile(
        at fileURL: URL,
        family: String
    ) throws(BasaltError) -> [String: MLXArray] {
        guard isRegularFile(fileURL) else {
            throw .weightsCorrupted(path: fileURL.path, reason: "\(family): missing safetensors file '\(fileURL.lastPathComponent)'")
        }
        do {
            return try MLX.loadArrays(url: fileURL)
        } catch {
            throw .weightsCorrupted(path: fileURL.path, reason: "\(family): failed to read safetensors: \(error.localizedDescription)")
        }
    }
}

extension ImageStrictWeightLoader {
    private static func remapAndValidate(
        batches: [ComponentBatch],
        expected: [String: MLXArray],
        family: String
    ) throws(BasaltError) -> (mapped: [String: MLXArray], rawCount: Int, transposedConv2dCount: Int) {
        var mapped: [String: MLXArray] = [:]
        mapped.reserveCapacity(expected.count)
        var rawCount = 0
        var transposedCount = 0
        for batch in batches {
            rawCount += batch.tensors.count
            var entries: [(key: String, tensor: MLXArray)] = []
            entries.reserveCapacity(batch.tensors.count)
            var batchKeys: Set<String> = []
            for key in batch.tensors.keys.sorted() {
                if isIgnoredMetadataKey(key) { continue }
                guard let source = batch.tensors[key] else { continue }
                let targetKey = expected[key] != nil ? key : remapDiffusersKey(key)
                guard mapped[targetKey] == nil && batchKeys.insert(targetKey).inserted else {
                    throw .weightsCorrupted(path: batch.path, reason: "\(family): duplicate mapped tensor '\(targetKey)'")
                }
                entries.append((targetKey, source))
            }
            let transposeConv2d = try inferConv2dShouldTranspose(
                entries: entries,
                expected: expected,
                family: family,
                path: batch.path
            )
            for entry in entries {
                if let target = expected[entry.key],
                   transposeConv2d,
                   shouldTransposeConv2d(entry.tensor, targetShape: target.shape, key: entry.key) {
                    mapped[entry.key] = entry.tensor.transposed(0, 2, 3, 1)
                    transposedCount += 1
                } else {
                    mapped[entry.key] = entry.tensor
                }
            }
        }
        return (mapped, rawCount, transposedCount)
    }

    private static func inferConv2dShouldTranspose(
        entries: [(key: String, tensor: MLXArray)],
        expected: [String: MLXArray],
        family: String,
        path: String
    ) throws(BasaltError) -> Bool {
        var sawOHWI = false
        var sawNCHW = false
        for entry in entries {
            guard entry.key.hasSuffix(".weight"),
                  entry.tensor.ndim == 4,
                  let target = expected[entry.key],
                  target.ndim == 4 else {
                continue
            }
            let matchesOHWI = entry.tensor.shape == target.shape
            let matchesNCHW = [entry.tensor.dim(0), entry.tensor.dim(2), entry.tensor.dim(3), entry.tensor.dim(1)] == target.shape
            if matchesOHWI && !matchesNCHW { sawOHWI = true }
            if matchesNCHW && !matchesOHWI { sawNCHW = true }
        }
        if sawOHWI && sawNCHW {
            throw .weightsCorrupted(
                path: path,
                reason: "\(family): mixed Conv2d layouts (both OHWI and NCHW) in checkpoint"
            )
        }
        return sawNCHW
    }

    private static func shouldTransposeConv2d(
        _ tensor: MLXArray,
        targetShape: [Int],
        key: String
    ) -> Bool {
        guard key.hasSuffix(".weight"), tensor.ndim == 4, targetShape.count == 4 else {
            return false
        }
        return [tensor.dim(0), tensor.dim(2), tensor.dim(3), tensor.dim(1)] == targetShape
    }

    private static func applyVerifiedParameters(
        expected: [String: MLXArray],
        mapped: [String: MLXArray],
        into module: Module,
        family: String,
        path: String
    ) throws(BasaltError) {
        guard !expected.isEmpty else {
            throw .weightsCorrupted(path: path, reason: "\(family): model has zero parameters")
        }
        let expectedKeys = Set(expected.keys)
        let mappedKeys = Set(mapped.keys)
        let missing = expectedKeys.subtracting(mappedKeys)
        let extra = mappedKeys.subtracting(expectedKeys)
        guard missing.isEmpty && extra.isEmpty else {
            let missingList = missing.sorted().prefix(6).joined(separator: ", ")
            let extraList = extra.sorted().prefix(6).joined(separator: ", ")
            let detail = "missing=\(missing.count) [\(missingList)], extra=\(extra.count) [\(extraList)]"
            throw .weightsCorrupted(path: path, reason: "\(family): strict parameter mismatch: \(detail)")
        }
        var updates: [(String, MLXArray)] = []
        updates.reserveCapacity(expected.count)
        for key in expectedKeys.sorted() {
            guard let target = expected[key], let source = mapped[key] else { continue }
            guard target.shape == source.shape else {
                throw .weightsCorrupted(
                    path: path,
                    reason: "\(family): shape mismatch for '\(key)': expected \(target.shape), got \(source.shape)"
                )
            }
            let converted = try castPreservingQuantized(source, targetDtype: target.dtype, key: key, family: family, path: path)
            updates.append((key, converted))
        }
        do {
            try module.update(parameters: ModuleParameters.unflattened(updates), verify: .all)
        } catch {
            throw .weightsCorrupted(path: path, reason: "\(family): strict parameter update failed: \(error.localizedDescription)")
        }
        eval(module)
    }

    private static func castPreservingQuantized(
        _ source: MLXArray,
        targetDtype: DType,
        key: String,
        family: String,
        path: String
    ) throws(BasaltError) -> MLXArray {
        if source.dtype == targetDtype { return source }
        if targetDtype.isFloatingPoint && source.dtype.isFloatingPoint {
            return source
        }
        throw .weightsCorrupted(
            path: path,
            reason: "\(family): dtype mismatch for '\(key)': expected \(targetDtype), got \(source.dtype)"
        )
    }
}
