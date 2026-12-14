import Foundation

extension ArchitectureIntrospector {
    static func hasMediaDiTRootTokens(_ tensors: [TensorDescriptor]) -> Bool {
        tensors.contains { tensor in
            let first = tensor.normalizedPath.split(separator: ".").first.map { $0.lowercased() } ?? ""
            return ArchKeyCatalog.mediaDiTTopLeaves.contains(first)
                || ["mode_blocks", "txt_mode_blocks", "single_transformer_blocks", "visual_transformer_blocks"].contains(first)
        }
    }

    func classifyMediaDiTTensor(
        _ tensor: TensorDescriptor,
        base: String,
        hasMediaDiTRoots: Bool,
        into buckets: inout PartitionedBuckets
    ) -> Bool {
        let stripped = stripLeafSuffix(base)
        let parts = stripped.base.split(separator: ".").map { $0.lowercased() }
        guard let first = parts.first else { return false }
        if let mapped = extractMediaDiTLayer(parts: parts, base: stripped.base, leaf: stripped.leaf, descriptor: tensor) {
            buckets.layerEntries[mapped.index, default: []].append(mapped.entry)
            return true
        }
        if ArchKeyCatalog.mediaDiTTopLeaves.contains(first) || (hasMediaDiTRoots && first == "proj_out") {
            let entry = IndexedLayerEntry(descriptor: tensor, basePath: stripped.base, leafName: stripped.leaf, subpath: stripped.base)
            buckets.topLevelEntries.append(entry)
            return true
        }
        return false
    }

    private func extractMediaDiTLayer(
        parts: [String],
        base: String,
        leaf: String?,
        descriptor: TensorDescriptor
    ) -> (index: Int, entry: IndexedLayerEntry)? {
        guard let first = parts.first else { return nil }
        if first == "mode_blocks", parts.count >= 4, let idx = Int(parts[2]), idx >= 0 {
            let offset = parts[1] == "image_cond" ? 100 : 0
            let sub = parts.dropFirst(3).joined(separator: ".")
            return (offset + idx, IndexedLayerEntry(descriptor: descriptor, basePath: base, leafName: leaf, subpath: sub))
        }
        let simplePrefixes: [(String, Int)] = [
            ("txt_mode_blocks", 200),
            ("single_transformer_blocks", 300),
            ("visual_transformer_blocks", 0),
        ]
        for (prefix, offset) in simplePrefixes where first == prefix && parts.count >= 3 {
            if let idx = Int(parts[1]), idx >= 0 {
                let sub = parts.dropFirst(2).joined(separator: ".")
                return (offset + idx, IndexedLayerEntry(descriptor: descriptor, basePath: base, leafName: leaf, subpath: sub))
            }
        }
        return nil
    }

    func isRecognizedMediaDiTTopLevel(_ basePath: String) -> Bool {
        let first = basePath.split(separator: ".").first.map { $0.lowercased() } ?? ""
        return ArchKeyCatalog.mediaDiTTopLeaves.contains(first) || first == "proj_out"
    }

    func applyMediaDiTTopFlags(
        _ first: String,
        hasEmb: inout Bool,
        hasHead: inout Bool,
        hasNorm: inout Bool
    ) {
        if first == "proj_out" || first == "out_layer" { hasHead = true }
        if first == "x_embedders" || first == "visual_embeddings" { hasEmb = true }
        if first == "norm_out" { hasNorm = true }
    }

    func isRecognizedMediaDiTSubpath(_ sub: String) -> Bool {
        let exact: Set<String> = [
            "visual_modulation_table", "xattn_bias_table",
            "visual_modulation.in_layer", "visual_modulation.out_layer",
            "self_attention_norm", "feed_forward_norm",
            "norm1.norm", "norm2.norm", "norm1.linear", "norm2.linear",
            "proj_mlp", "proj_out",
            "ff.net.0.proj", "ff.net.2", "ff.linear_in", "ff.linear_out",
            "attn.to_out.0",
        ]
        if exact.contains(sub) { return true }
        return sub.hasPrefix("self_attention.") && (ArchKeyCatalog.attnLeaves.contains(String(sub.dropFirst("self_attention.".count))))
    }

    func inferMediaDiTDModel(buckets: PartitionedBuckets, config: ConfigSnapshot?, quant: QuantizationMetadataHint) -> Int {
        if let modelDim = IntrospectorConfigReader.int(forKeys: ["model_dim"], in: config), modelDim > 0 {
            return modelDim
        }
        if let heads = IntrospectorConfigReader.int(forKeys: ["num_attention_heads"], in: config),
           let headDim = IntrospectorConfigReader.int(forKeys: ["attention_head_dim"], in: config),
           heads > 0, headDim > 0 {
            return heads * headDim
        }
        let embBases: Set<String> = ["x_embedders.image", "visual_embeddings.in_layer"]
        for entry in buckets.topLevelEntries where embBases.contains(entry.basePath.lowercased()) {
            if let out = inferLinearShape(entry, quant: quant, byBase: buckets.tensorMapByBase)?.out {
                return out
            }
        }
        return 0
    }

    static func resolveMediaDiTShardDirectory(dirURL: URL, config: ConfigSnapshot?) -> URL {
        let thetaResolved = resolveThetaShardDirectory(dirURL: dirURL, config: config)
        if thetaResolved != dirURL { return thetaResolved }
        let rootFiles = (try? FileManager.default.contentsOfDirectory(atPath: dirURL.path)) ?? []
        if rootFiles.contains(where: { $0.hasSuffix(".safetensors") || $0.hasSuffix(".safetensors.index.json") }) {
            return dirURL
        }
        let transformerSub = dirURL.appending(component: "transformer")
        let subFiles = (try? FileManager.default.contentsOfDirectory(atPath: transformerSub.path)) ?? []
        if subFiles.contains(where: { $0.hasSuffix(".safetensors") || $0.hasSuffix(".safetensors.index.json") }) {
            return transformerSub
        }
        return dirURL
    }
}
