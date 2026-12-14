import Foundation

extension ArchitectureIntrospector {
    private static let universalBrainSpaceLeaves: Set<String> = [
        "frequencies", "unknown", "sensor_proj", "region_embed", "type_embed",
    ]
    private static let universalBrainProjLeaves: Set<String> = [
        "proj", "up", "down",
    ]

    func classifyUniversalBrainTensor(
        _ tensor: TensorDescriptor,
        base: String,
        into buckets: inout PartitionedBuckets
    ) -> Bool {
        let stripped = stripLeafSuffix(base)
        let parts = stripped.base.split(separator: ".").map { $0.lowercased() }
        guard let first = parts.first else { return false }
        if first == "encoder", parts.count >= 4, parts[1] == "layers", let idx = Int(parts[2]), idx >= 0 {
            let sub = parts.dropFirst(3).joined(separator: ".")
            let entry = IndexedLayerEntry(descriptor: tensor, basePath: stripped.base, leafName: stripped.leaf, subpath: sub)
            buckets.layerEntries[idx, default: []].append(entry)
            return true
        }
        if stripped.base == "encoder.norm" {
            let entry = IndexedLayerEntry(descriptor: tensor, basePath: "norm", leafName: stripped.leaf, subpath: "norm")
            buckets.topLevelEntries.append(entry)
            return true
        }
        let entry = IndexedLayerEntry(descriptor: tensor, basePath: stripped.base, leafName: stripped.leaf, subpath: stripped.base)
        if isRecognizedUniversalBrainTopLevel(stripped.base) {
            buckets.topLevelEntries.append(entry)
        } else {
            buckets.unclassifiedTensors.append(tensor)
        }
        return true
    }

    func isRecognizedUniversalBrainTopLevel(_ basePath: String) -> Bool {
        let parts = basePath.split(separator: ".").map { $0.lowercased() }
        guard let first = parts.first else { return false }
        if first == "register_tokens", parts.count == 1 { return true }
        if first == "mask_tokens", parts.count == 2, UniversalBrainDeviceKind(rawValue: parts[1]) != nil { return true }
        guard first == "tokenizers", parts.count >= 3, UniversalBrainDeviceKind(rawValue: parts[1]) != nil else {
            return false
        }
        let stem = parts[2]
        if stem == "encoder_modality_embed" || stem == "decoder_modality_embed" {
            return parts.count == 3
        }
        if stem == "encoder_pos_embeds" || stem == "decoder_pos_embeds" {
            return isRecognizedUniversalBrainPosEmbed(Array(parts.dropFirst(3)))
        }
        if stem == "input_proj" || stem == "output_proj" {
            return isRecognizedUniversalBrainProj(Array(parts.dropFirst(3)))
        }
        return false
    }

    private func isRecognizedUniversalBrainPosEmbed(_ sub: [String]) -> Bool {
        guard sub.count >= 2 else { return false }
        if sub[0] == "time" { return sub.count == 2 && sub[1] == "omega" }
        guard sub[0] == "space" else { return false }
        if sub.count == 2 { return Self.universalBrainSpaceLeaves.contains(sub[1]) }
        if sub.count == 3, sub[1] == "positions" { return sub[2] == "frequencies" || sub[2] == "unknown" }
        return false
    }

    private func isRecognizedUniversalBrainProj(_ sub: [String]) -> Bool {
        guard let head = sub.first, head == "module" else { return false }
        if sub.count == 1 { return true }
        if sub.count == 2 { return Self.universalBrainProjLeaves.contains(sub[1]) }
        if sub.count == 3, sub[1] == "layers", Int(sub[2]) != nil { return true }
        return false
    }
}
