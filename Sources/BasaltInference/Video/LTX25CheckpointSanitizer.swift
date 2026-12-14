import BasaltCore
import Foundation
import MLX
import MLXNN

package struct LTX25ComponentLayout: Sendable, Equatable {
    package var transformerFiles: [URL]
    package var textEncoderFiles: [URL]
    package var videoVAEFiles: [URL]
    package var audioVAEFiles: [URL]
    package var spatialUpscalerFiles: [URL]
    package var temporalUpscalerFiles: [URL]
    package var durationHeadFiles: [URL]
    package var loraFiles: [URL]

    package var isLTX25Layout: Bool {
        let hasDiffusionDir = transformerFiles.contains { $0.path.contains("/diffusion_models/") }
        let hasLTXName = transformerFiles.contains { $0.lastPathComponent.lowercased().contains("ltx-2.5") }
        return !transformerFiles.isEmpty && (hasDiffusionDir || hasLTXName || !videoVAEFiles.isEmpty || !audioVAEFiles.isEmpty)
    }

    package var componentSummary: [String: [String]] {
        var out: [String: [String]] = [:]
        if !transformerFiles.isEmpty { out["transformer"] = transformerFiles.map(\.lastPathComponent) }
        if !textEncoderFiles.isEmpty { out["text_encoder"] = textEncoderFiles.map(\.lastPathComponent) }
        if !videoVAEFiles.isEmpty { out["video_vae"] = videoVAEFiles.map(\.lastPathComponent) }
        if !audioVAEFiles.isEmpty { out["audio_vae"] = audioVAEFiles.map(\.lastPathComponent) }
        if !spatialUpscalerFiles.isEmpty { out["spatial_upscaler"] = spatialUpscalerFiles.map(\.lastPathComponent) }
        if !temporalUpscalerFiles.isEmpty { out["temporal_upscaler"] = temporalUpscalerFiles.map(\.lastPathComponent) }
        if !durationHeadFiles.isEmpty { out["duration_head"] = durationHeadFiles.map(\.lastPathComponent) }
        if !loraFiles.isEmpty { out["lora"] = loraFiles.map(\.lastPathComponent) }
        return out
    }

    package static func discover(in directory: URL) -> LTX25ComponentLayout {
        let diffusionFiles = safetensors(in: directory.appending(component: "diffusion_models"))
        let transformerSubFiles = safetensors(in: directory.appending(component: "transformer"))
        let rootFiles = safetensors(in: directory)
        let primaryTransformer = !diffusionFiles.isEmpty ? diffusionFiles : (!transformerSubFiles.isEmpty ? transformerSubFiles : rootFiles)
        let vaeAll = safetensors(in: directory.appending(component: "vae"))
        let videoVAE = vaeAll.filter { !$0.lastPathComponent.lowercased().contains("audio") }
        let audioVAESub = safetensors(in: directory.appending(component: "audio_vae"))
        let audioVAE = !audioVAESub.isEmpty
            ? audioVAESub
            : vaeAll.filter { $0.lastPathComponent.lowercased().contains("audio") }
        let upscalers = safetensors(in: directory.appending(component: "latent_upscale_models"))
        let diffusersUpscaler = safetensors(in: directory.appending(component: "latent_upsampler"))
        let spatialUpscalers = !diffusersUpscaler.isEmpty
            ? diffusersUpscaler
            : upscalers.filter { $0.lastPathComponent.lowercased().contains("spatial") }
        let textEncodersComfy = safetensors(in: directory.appending(component: "text_encoders"))
        let textEncodersDiff = safetensors(in: directory.appending(component: "text_encoder"))
        let durationPatches = safetensors(in: directory.appending(component: "model_patches"))
        let durationDiff = safetensors(in: directory.appending(component: "duration_head"))
        return LTX25ComponentLayout(
            transformerFiles: primaryTransformer,
            textEncoderFiles: !textEncodersComfy.isEmpty ? textEncodersComfy : textEncodersDiff,
            videoVAEFiles: videoVAE,
            audioVAEFiles: audioVAE,
            spatialUpscalerFiles: spatialUpscalers,
            temporalUpscalerFiles: upscalers.filter { $0.lastPathComponent.lowercased().contains("temporal") },
            durationHeadFiles: !durationPatches.isEmpty ? durationPatches : durationDiff,
            loraFiles: safetensors(in: directory.appending(component: "loras"))
        )
    }

    private static func safetensors(in directory: URL) -> [URL] {
        ((try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? [])
            .filter { $0.pathExtension.lowercased() == "safetensors" && !$0.lastPathComponent.hasPrefix(".") }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
    }
}

package enum LTX25CheckpointSanitizer {
    private static let containerPrefixes = [
        "model.diffusion_model.",
        "diffusion_model.",
        "transformer.",
        "dit.",
        "av_dit.",
    ]
    private static let paramSuffixes = [
        ".weight", ".bias", ".scales", ".biases", ".global_scale", ".pre_scale", ".row_scales",
    ]

    package static func sanitizeForAVDiT(
        _ weights: [String: MLXArray],
        expected: [String: MLXArray]
    ) -> [String: MLXArray] {
        sanitize(weights: weights, expected: expected, blockMapper: mapAVDiTBase)
    }

    package static func sanitizeForCausalVideoDiT(
        _ weights: [String: MLXArray],
        expected: [String: MLXArray]
    ) -> [String: MLXArray] {
        sanitize(weights: weights, expected: expected, blockMapper: mapCausalBase)
    }

    package static func readSafetensorsConfigMetadata(at fileURL: URL) -> [String: Any]? {
        guard let (_, meta, _) = try? TensorTopologyScanner().scanShard(at: fileURL) else { return nil }
        if let rawConfig = meta["config"], let data = rawConfig.data(using: .utf8),
           let parsed = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            return parsed
        }
        return nil
    }

    package static func installStandardQuantizedIfPresent(in directories: [URL], module: Module) {
        let quant: [String: Any]? = directories.lazy.compactMap { dir in
            guard let data = try? Data(contentsOf: dir.appending(component: "config.json")),
                  let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else {
                return nil
            }
            return (json["quantization"] as? [String: Any]) ?? (json["quantization_config"] as? [String: Any])
        }.first
        guard let quant else { return }
        let bits = (quant["bits"] as? Int) ?? 4
        let groupSize = (quant["group_size"] as? Int) ?? 64
        let rawMode = (quant["mode"] as? String)?.lowercased() ?? "affine"
        let mode: QuantizationMode = switch rawMode {
        case "mxfp4": .mxfp4
        case "nvfp4": .nvfp4
        default: .affine
        }
        quantize(model: module, groupSize: groupSize, bits: bits, mode: mode) { _, mod in
            guard let lin = mod as? Linear else { return false }
            return lin.weight.dim(-1).isMultiple(of: groupSize)
        }
    }

    private static func sanitize(
        weights: [String: MLXArray],
        expected: [String: MLXArray],
        blockMapper: (String) -> String
    ) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        var qkvBuckets: [String: [String: MLXArray]] = [:]
        for rawKey in weights.keys.sorted() {
            guard let tensor = weights[rawKey] else { continue }
            if let target = expected[rawKey], target.shape == tensor.shape {
                out[rawKey] = castIfNeeded(tensor, to: target)
                continue
            }
            let stripped = stripContainerPrefix(rawKey)
            let (base, suffix) = splitSuffix(stripped)
            if let qkvInfo = extractSplitQKVInfo(base: base) {
                qkvBuckets[qkvInfo.blockPrefix + "|" + suffix, default: [:]][qkvInfo.slot] = tensor
                continue
            }
            let mappedKey = blockMapper(base) + suffix
            if let target = expected[mappedKey], target.shape == tensor.shape {
                out[mappedKey] = isQuantCompanion(suffix) ? tensor : castIfNeeded(tensor, to: target)
            }
        }
        fuseSplitQKV(buckets: qkvBuckets, expected: expected, into: &out)
        return out
    }

    private static func fuseSplitQKV(
        buckets: [String: [String: MLXArray]],
        expected: [String: MLXArray],
        into out: inout [String: MLXArray]
    ) {
        for (bucketKey, parts) in buckets {
            let comps = bucketKey.split(separator: "|", maxSplits: 1, omittingEmptySubsequences: false)
            guard comps.count == 2 else { continue }
            let blockPrefix = String(comps[0])
            let suffix = String(comps[1])
            let fusedKey = "\(blockPrefix).qkv\(suffix)"
            guard out[fusedKey] == nil,
                  let q = parts["q"], let k = parts["k"], let v = parts["v"] else { continue }
            let fused = concatenated([q, k, v], axis: 0)
            if let target = expected[fusedKey], target.shape == fused.shape {
                out[fusedKey] = castIfNeeded(fused, to: target)
            }
        }
    }

    private static func mapAVDiTBase(_ base: String) -> String {
        var cur = base
        if cur.hasPrefix("transformer_blocks.") {
            cur = "blocks." + cur.dropFirst("transformer_blocks.".count)
        }
        let topMap: [String: String] = [
            "patchify_proj": "video_in", "patch_in": "video_in", "video_patch_in": "video_in", "proj_in": "video_in",
            "audio_patchify_proj": "audio_in", "audio_patch_in": "audio_in", "audio_proj_in": "audio_in",
            "time_embed": "time_proj", "adaln_single.emb.timestep_embedder.linear_1": "time_proj",
            "final_layer_norm": "final_norm", "norm_out": "final_norm", "norm": "final_norm",
            "proj_out": "video_out", "video_proj_out": "video_out", "audio_proj_out": "audio_out",
        ]
        if let hit = topMap[cur] { return hit }
        return remapBlockSubpath(cur)
    }

    private static func mapCausalBase(_ base: String) -> String {
        var cur = base
        if cur.hasPrefix("transformer_blocks.") {
            cur = "blocks." + cur.dropFirst("transformer_blocks.".count)
        }
        let topMap: [String: String] = [
            "patchify_proj": "patch_in", "video_in": "patch_in", "proj_in": "patch_in",
            "caption_projection": "cond_in", "text_proj": "cond_in",
            "proj_out": "proj_out", "video_out": "proj_out",
            "audio_proj_out": "audio_head", "audio_out": "audio_head",
        ]
        if let hit = topMap[cur] { return hit }
        return remapBlockSubpath(cur).replacingOccurrences(of: ".adaln.", with: ".ada_ln.")
    }

    private static func remapBlockSubpath(_ key: String) -> String {
        let rules: [(String, String)] = [
            (".attn1.to_out.0", ".out_proj"),
            (".attn1.to_out", ".out_proj"),
            (".self_attn.o_proj", ".out_proj"),
            (".attn1.qkv", ".qkv"),
            (".self_attn.qkv", ".qkv"),
            (".ff.net.0.proj", ".mlp_in"),
            (".mlp.fc1", ".mlp_in"),
            (".ffn.fc1", ".mlp_in"),
            (".ff.net.2", ".mlp_out"),
            (".mlp.fc2", ".mlp_out"),
            (".ffn.fc2", ".mlp_out"),
            (".attn1.norm", ".norm1"),
            (".ff.norm", ".norm2"),
        ]
        var cur = key
        for (from, to) in rules where cur.contains(from) {
            cur = cur.replacingOccurrences(of: from, with: to)
        }
        return cur
    }

    private static func extractSplitQKVInfo(base: String) -> (blockPrefix: String, slot: String)? {
        let suffixes: [(String, String)] = [
            (".attn1.to_q", "q"), (".attn1.to_k", "k"), (".attn1.to_v", "v"),
            (".self_attn.q_proj", "q"), (".self_attn.k_proj", "k"), (".self_attn.v_proj", "v"),
            (".q_proj", "q"), (".k_proj", "k"), (".v_proj", "v"),
        ]
        for (suffix, slot) in suffixes where base.hasSuffix(suffix) {
            var blockPrefix = String(base.dropLast(suffix.count))
            if blockPrefix.hasPrefix("transformer_blocks.") {
                blockPrefix = "blocks." + blockPrefix.dropFirst("transformer_blocks.".count)
            }
            return (blockPrefix, slot)
        }
        return nil
    }

    private static func stripContainerPrefix(_ key: String) -> String {
        var cur = key
        for prefix in containerPrefixes where cur.hasPrefix(prefix) {
            cur = String(cur.dropFirst(prefix.count))
        }
        return cur
    }

    private static func splitSuffix(_ key: String) -> (base: String, suffix: String) {
        for suffix in paramSuffixes where key.hasSuffix(suffix) {
            return (String(key.dropLast(suffix.count)), suffix)
        }
        return (key, "")
    }

    private static func isQuantCompanion(_ suffix: String) -> Bool {
        [".scales", ".biases", ".global_scale", ".pre_scale", ".row_scales"].contains(suffix)
    }
}

extension LTX25CheckpointSanitizer {
    package static func mapAVDiTModulePath(_ rawPath: String) -> String {
        mapAVDiTBase(stripContainerPrefix(rawPath))
    }

    package static func mapCausalModulePath(_ rawPath: String) -> String {
        mapCausalBase(stripContainerPrefix(rawPath))
    }

    private static func castIfNeeded(_ tensor: MLXArray, to target: MLXArray) -> MLXArray {
        guard tensor.dtype != target.dtype, tensor.dtype.isFloatingPoint, target.dtype.isFloatingPoint else {
            return tensor
        }
        return tensor.asType(target.dtype)
    }
}
