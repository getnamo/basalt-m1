import Foundation

extension ArchitectureIntrospector {
    private static let videoDiTAttnRoots: Set<String> = [
        "attn1", "attn2", "audio_attn1", "audio_attn2", "audio_to_video_attn", "video_to_audio_attn",
    ]
    private static let videoDiTMLPRoots: Set<String> = ["a_mlp", "c_mlp", "ff"]
    private static let videoDiTAdaLNRoots: Set<String> = [
        "a_adamod", "c_adamod", "scale_shift_table", "audio_scale_shift_table", "adaln_proj", "adaln_modulation",
    ]
    private static let videoDiTTopRoots: Set<String> = [
        "patch_embed", "a_embed", "c_embed", "timestep_embed", "final_layer", "t_embedding",
        "adaln_single", "audio_adaln_single", "caption_projection", "audio_caption_projection",
        "patchify_proj", "audio_patchify_proj", "proj_out", "audio_proj_out", "duration_head",
        "x_embedder", "context_embedder", "time_text_embed", "norm_out", "input_proj", "ref_latent_proj",
        "llm_cond_proj", "llm_cond_norm", "embed_image_indicator", "reference_latent_indicator",
    ]

    func isRecognizedVideoDiTSubpath(_ sub: String, adaLN: inout Bool) -> Bool {
        let parts = sub.split(separator: ".").map(String.init)
        guard let first = parts.first else { return false }
        if Self.videoDiTAdaLNRoots.contains(first) {
            adaLN = true
            return true
        }
        if Self.videoDiTAttnRoots.contains(first) || (first == "self_attention" && parts.count == 2) {
            let leaf = parts.last ?? ""
            return ArchKeyCatalog.attnLeaves.contains(leaf) || parts.contains("to_out")
        }
        if Self.videoDiTMLPRoots.contains(first) {
            let leaf = parts.last ?? ""
            return ArchKeyCatalog.denseMLPLeaves.contains(leaf) || ["0", "2", "proj"].contains(leaf)
        }
        return false
    }

    func isRecognizedVideoDiTTopEntry(_ basePath: String) -> Bool {
        let parts = basePath.split(separator: ".").map { $0.lowercased() }
        guard let first = parts.first else { return false }
        if parts.count == 1 { return true }
        return Self.videoDiTTopRoots.contains(first)
    }

    func mediaDiTVectorHasAudio(roots: Set<String>, topEntries: [IndexedLayerEntry]) -> Bool {
        if !roots.isDisjoint(with: ["audio_head", "audio_in", "audio_out", "audio_patchify_proj", "audio_proj_out", "audio_adaln_single", "a_embed"]) {
            return true
        }
        return topEntries.contains { $0.basePath.lowercased().contains("audio") }
    }

    func mediaDiTVectorHasTemporal(roots: Set<String>) -> Bool {
        !roots.isDisjoint(with: ["temporal_mix", "time_proj", "timestep_embed", "adaln_single", "time_text_embed", "t_embedding"])
    }

    func inferVideoDiTVectorDModel(buckets: PartitionedBuckets, quant: QuantizationMetadataHint) -> Int {
        let projSuffixes: Set<String> = ["a_proj", "c_proj", "out_proj", "linear_fc2", "mlp_out", "to_out.0"]
        for index in buckets.layerEntries.keys.sorted() {
            for entry in buckets.layerEntries[index] ?? [] {
                let sub = entry.subpath.lowercased()
                if projSuffixes.contains(where: { sub.hasSuffix($0) }),
                   let out = inferLinearShape(entry, quant: quant, byBase: buckets.tensorMapByBase)?.out,
                   out > 0 {
                    return out
                }
            }
        }
        let topProj: Set<String> = ["patch_embed.0", "patchify_proj", "video_in", "x_embedder", "input_proj"]
        for entry in buckets.videoDiTTopTensors where topProj.contains(entry.basePath.lowercased()) {
            if let out = inferLinearShape(entry, quant: quant, byBase: buckets.tensorMapByBase)?.out, out > 0 {
                return out
            }
        }
        return 0
    }
}
