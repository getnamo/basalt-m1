import Foundation

private enum MagentaTopologyMaps {
    static let encoderDuplexLeaves: Set<String> = [
        "mulan_dequantizer", "mulan_adapter", "regular_embedding", "final_norm",
    ]
    static let depthDuplexLeaves: Set<String> = [
        "depth_input_adapter", "final_norm", "to_logits",
    ]
    static let codecDuplexLeaves: Set<String> = ["quantizer", "encoder", "decoder"]
    static let upstreamDuplexPrefixes: [String] = [
        "encoder/body/layers_1/branched_mulan_embedder/",
        "encoder/body/layers_1/branched_regular_embedder/",
        "encoder/body/encoder_ln/",
        "decoder/decoder_embedding/",
        "decoder/depth_body/depth_input_adapter/",
        "decoder/depth_body/final_ln/",
        "decoder/depth_body/to_logits/",
    ]
    static let attentionTailMap: [String: String] = [
        "pre_norm/scale": "pre_norm",
        "post_norm/scale": "post_norm",
        "attention/query_projection/kernel": "q_proj",
        "attention/key_projection/kernel": "k_proj",
        "attention/value_projection/kernel": "v_proj",
        "attention/sink_scalars": "sink_scalars",
        "output_projection/kernel": "o_proj",
    ]
    static let ffnTailMap: [String: String] = [
        "pre_norm/scale": "pre_ffn_norm",
        "post_norm/scale": "post_ffn_norm",
        "ffn_layer1/kernel": "ffn.fc1",
        "ffn_layer1/bias": "ffn.fc1",
        "ffn_layer2/kernel": "ffn.fc2",
        "ffn_layer2/bias": "ffn.fc2",
    ]

    static func isRecognizedMLXDuplexKey(parts: [String]) -> Bool {
        guard parts.count >= 2 else { return false }
        switch parts[0] {
        case "encoder": return encoderDuplexLeaves.contains(parts[1])
        case "temporal_decoder": return parts[1] == "embedding"
        case "depth_decoder": return depthDuplexLeaves.contains(parts[1])
        case "codec": return codecDuplexLeaves.contains(parts[1])
        default: return false
        }
    }

    static func isRecognizedUpstreamDuplex(parts: [String]) -> Bool {
        if parts.first == "soundstream" {
            return parts.count >= 2 && codecDuplexLeaves.contains(parts[1])
        }
        guard parts.first == "depthformer", parts.count >= 3 else { return false }
        let joined = parts.dropFirst().joined(separator: "/")
        return upstreamDuplexPrefixes.contains { joined.hasPrefix($0) }
    }

    static func mapUpstreamLayer(
        parts: [String],
        descriptor: TensorDescriptor
    ) -> (index: Int, entry: IndexedLayerEntry)? {
        guard parts.first == "depthformer",
              let xIdx = parts.firstIndex(where: { $0.hasPrefix("x_layers_") }),
              let rawIdx = Int(parts[xIdx].dropFirst("x_layers_".count)),
              rawIdx >= 0,
              xIdx + 2 < parts.count else {
            return nil
        }
        let offset = parts.contains("temporal_body") ? 1000 : (parts.contains("depth_body") ? 2000 : (parts.contains("encoder") ? 0 : -1))
        guard offset >= 0, let mapped = mapUpstreamLayerSubpath(Array(parts.dropFirst(xIdx + 1))) else {
            return nil
        }
        let entry = IndexedLayerEntry(descriptor: descriptor, basePath: mapped.base, leafName: mapped.leaf, subpath: mapped.subpath)
        return (offset + rawIdx, entry)
    }

    private static func mapUpstreamLayerSubpath(_ tail: [String]) -> (base: String, leaf: String?, subpath: String)? {
        guard let block = tail.first else { return nil }
        let key = tail.dropFirst().joined(separator: "/")
        let leaf = tail.last
        let mappedLeaf = (leaf == "scale" || leaf == "kernel") ? "weight" : leaf
        if block == "self_attention" || block == "cross_attention" {
            guard let mapped = attentionTailMap[key] else { return nil }
            let prefix = block == "cross_attention" ? "cross_attn." : "self_attn."
            let sub = mapped.hasSuffix("_norm") ? mapped : prefix + mapped
            return (sub, mappedLeaf, sub)
        }
        if block == "ffn", let sub = ffnTailMap[key] {
            return (sub, mappedLeaf, sub)
        }
        return nil
    }
}

extension ArchitectureIntrospector {
    static func resolveMagentaShardDirectory(dirURL: URL, config: ConfigSnapshot?) -> URL {
        let modelType = config?.modelType?.lowercased()
        let isMagenta = modelType == MagentaRealtime3Configuration.modelType
            || modelType == MagentaRealtime3Configuration.aliasModelType
        let rootFiles = (try? FileManager.default.contentsOfDirectory(atPath: dirURL.path)) ?? []
        if rootFiles.contains(where: { $0.hasSuffix(".safetensors") }) { return dirURL }
        let checkpointsSub = dirURL.appending(component: "checkpoints")
        if isMagenta || FileManager.default.fileExists(atPath: checkpointsSub.appending(component: "mrt3_base.safetensors").path) {
            return FileManager.default.fileExists(atPath: checkpointsSub.path) ? checkpointsSub : dirURL
        }
        return dirURL
    }

    static func hasMagentaRealtime3Roots(in tensors: [TensorDescriptor]) -> Bool {
        tensors.contains { descriptor in
            let path = descriptor.normalizedPath.lowercased()
            return path.hasPrefix("temporal_decoder.")
                || path.hasPrefix("depth_decoder.")
                || path.hasPrefix("params/depthformer/")
                || path.hasPrefix("depthformer/")
                || path.hasPrefix("params/soundstream/")
        }
    }

    func classifyMagentaRealtime3Tensor(
        _ tensor: TensorDescriptor,
        base: String,
        hasMagentaRoots: Bool,
        into buckets: inout PartitionedBuckets
    ) -> Bool {
        let low = base.lowercased()
        if low.hasPrefix("params/") || low.hasPrefix("depthformer/") || low.hasPrefix("soundstream/") {
            let trimmed = low.hasPrefix("params/") ? String(low.dropFirst("params/".count)) : low
            let parts = trimmed.split(separator: "/").map(String.init)
            if let layer = MagentaTopologyMaps.mapUpstreamLayer(parts: parts, descriptor: tensor) {
                buckets.layerEntries[layer.index, default: []].append(layer.entry)
            } else if MagentaTopologyMaps.isRecognizedUpstreamDuplex(parts: parts) {
                buckets.duplexSpeechTensors.append(IndexedLayerEntry(descriptor: tensor, basePath: trimmed, leafName: parts.last, subpath: trimmed))
            } else {
                buckets.unclassifiedTensors.append(tensor)
            }
            return true
        }
        guard hasMagentaRoots else { return false }
        let stripped = stripLeafSuffix(base)
        let parts = stripped.base.split(separator: ".").map { $0.lowercased() }
        guard let first = parts.first,
              ["encoder", "temporal_decoder", "depth_decoder", "codec"].contains(first) else {
            return false
        }
        if parts.count >= 4, parts[1] == "layers", let rawIdx = Int(parts[2]), rawIdx >= 0 {
            let offset = first == "temporal_decoder" ? 1000 : (first == "depth_decoder" ? 2000 : 0)
            let sub = parts.dropFirst(3).joined(separator: ".")
            buckets.layerEntries[offset + rawIdx, default: []].append(
                IndexedLayerEntry(descriptor: tensor, basePath: stripped.base, leafName: stripped.leaf, subpath: sub)
            )
        } else if MagentaTopologyMaps.isRecognizedMLXDuplexKey(parts: parts) {
            buckets.duplexSpeechTensors.append(
                IndexedLayerEntry(descriptor: tensor, basePath: stripped.base, leafName: stripped.leaf, subpath: stripped.base)
            )
        } else {
            buckets.unclassifiedTensors.append(tensor)
        }
        return true
    }

    func detectMagentaDuplexTower(
        entries: [IndexedLayerEntry],
        layerResults: [LayerInspectionResult]
    ) -> (tower: MultimodalTowerSpec?, unmapped: [String]) {
        let hasDepth = entries.contains {
            let low = $0.basePath.lowercased()
            return low.hasPrefix("depth_decoder.") || low.contains("depth_body/")
        } || layerResults.contains { $0.layerIndex >= 2000 }
        let hasCodec = entries.contains {
            let low = $0.basePath.lowercased()
            return low.hasPrefix("codec.") || low.hasPrefix("soundstream/")
        }
        let codebooks = entries.first {
            let low = $0.basePath.lowercased()
            return low == "codec.quantizer" || low == "soundstream/quantizer/embedding"
        }?.descriptor.shape.first ?? 12
        let caps = DuplexSpeechCapabilities(numAudioCodebooks: codebooks, hasDepthTransformer: hasDepth, hasAudioCodec: hasCodec)
        let tower = MultimodalTowerSpec(
            modality: .duplexSpeech,
            prefix: MagentaRealtime3Configuration.modelType,
            layerCount: layerResults.count,
            hiddenSize: nil,
            hasProjector: hasDepth,
            details: .duplexSpeech(caps)
        )
        return (tower, [])
    }
}
