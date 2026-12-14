import Foundation

extension ArchitectureIntrospector {
    func classifyAutoencoderTensor(
        _ tensor: TensorDescriptor,
        base: String,
        into buckets: inout PartitionedBuckets
    ) -> Bool {
        let stripped = stripLeafSuffix(base)
        let parts = stripped.base.split(separator: ".").map { $0.lowercased() }
        guard parts.first == "autoencoder", parts.count >= 3 else { return false }
        if parts.count >= 6,
           parts[1] == "encoder" || parts[1] == "decoder",
           parts[2] == "transformer",
           parts[3] == "transformer",
           let rawIdx = Int(parts[4]),
           rawIdx >= 0 {
            let layerIdx = parts[1] == "decoder" ? (1000 + rawIdx) : rawIdx
            let sub = parts.dropFirst(5).joined(separator: ".")
            let entry = IndexedLayerEntry(descriptor: tensor, basePath: stripped.base, leafName: stripped.leaf, subpath: sub)
            buckets.layerEntries[layerIdx, default: []].append(entry)
            return true
        }
        let entry = IndexedLayerEntry(descriptor: tensor, basePath: stripped.base, leafName: stripped.leaf, subpath: stripped.base)
        if isRecognizedAutoencoderTopLevel(stripped.base) {
            buckets.topLevelEntries.append(entry)
        } else {
            buckets.unclassifiedTensors.append(tensor)
        }
        return true
    }

    func isRecognizedAutoencoderTopLevel(_ basePath: String) -> Bool {
        let parts = basePath.split(separator: ".").map { $0.lowercased() }
        guard parts.first == "autoencoder", parts.count >= 2 else { return false }
        if ArchKeyCatalog.weightSpaceTopLeaves.contains(parts[1]) { return true }
        if parts.count >= 3, ArchKeyCatalog.weightSpaceTopLeaves.contains(parts[2]) { return true }
        if parts.count >= 4, parts[2] == "transformer", ArchKeyCatalog.weightSpaceTopLeaves.contains(parts[3]) { return true }
        return false
    }

    static func resolveThetaShardDirectory(dirURL: URL, config: ConfigSnapshot?) -> URL {
        guard config?.modelType?.lowercased() == ThetaConfiguration.modelType else { return dirURL }
        let rootFiles = (try? FileManager.default.contentsOfDirectory(atPath: dirURL.path)) ?? []
        if rootFiles.contains(where: { $0.hasSuffix(".safetensors") }) { return dirURL }
        let modelSub = dirURL.appending(component: "model")
        return FileManager.default.fileExists(atPath: modelSub.path) ? modelSub : dirURL
    }
}
