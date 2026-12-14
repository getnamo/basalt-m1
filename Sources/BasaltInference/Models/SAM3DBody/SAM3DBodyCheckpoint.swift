import BasaltCore
import Foundation
import MLX

enum SAM3DBodyCheckpoint {
    private static let ignoredSubstrings = [
        "rope_embeddings.",
        "embeddings.mask_token",
        "hand_pose_comps",
        "hand_pose_comps_ori",
        "image_mean",
        "image_std",
    ]

    static func sanitize(
        _ weights: [String: MLXArray],
        config: SAM3DBodyConfiguration,
        metadata: [String: String] = [:],
        expectedKeys: Set<String>,
        expectedShapes: [String: [Int]] = [:]
    ) -> [String: MLXArray] {
        let isMLXFormat = metadata["format"] == "mlx"
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for rawKey in weights.keys.sorted() {
            guard let value = weights[rawKey] else { continue }
            if ignoredSubstrings.contains(where: { rawKey.contains($0) }) { continue }
            let mapped = mapKey(rawKey)
            if mapped.hasSuffix(".qkv.weight") || mapped.hasSuffix(".qkv.bias"),
               mapped.hasPrefix("backbone.encoder.") || mapped.hasPrefix("decoder.") {
                insertSplitQKV(mapped: mapped, value: value, expectedKeys: expectedKeys, into: &out)
                continue
            }
            guard expectedKeys.contains(mapped) else { continue }
            out[mapped] = convertTensor(
                value,
                key: mapped,
                config: config,
                isMLXFormat: isMLXFormat,
                expectedShape: expectedShapes[mapped]
            )
        }
        return out
    }

    static func mapKey(_ rawKey: String) -> String {
        var key = rawKey
        for prefix in ["state_dict.", "model."] where key.hasPrefix(prefix) {
            key = String(key.dropFirst(prefix.count))
        }
        if key.hasPrefix("backbone.") && !key.hasPrefix("backbone.encoder.") {
            key = "backbone.encoder." + key.dropFirst("backbone.".count)
        }
        var s = key + "."
        if s.hasPrefix("backbone.encoder.") {
            s = mapBackboneKey(s)
        } else if s.hasPrefix("decoder.") || s.hasPrefix("decoder_hand.") {
            s = mapDecoderKey(s)
        } else {
            s = s.replacingOccurrences(of: ".proj.layers.0.0.", with: ".proj.layers.0.")
            s = s.replacingOccurrences(of: ".pe_layer.positional_encoding_gaussian_matrix.", with: ".pe_layer.positional_embedding.")
        }
        var mapped = String(s.dropLast())
        if ["init_pose", "init_camera", "keypoint_embedding", "hand_box_embedding"].contains(mapped) {
            mapped += ".weight"
        }
        return mapped
    }

    private static func mapBackboneKey(_ key: String) -> String {
        var mapped = key
        mapped = mapped.replacingOccurrences(of: "backbone.encoder.blocks.", with: "backbone.encoder.layer.")
        mapped = mapped.replacingOccurrences(of: "backbone.encoder.patch_embed.projection.", with: "backbone.encoder.embeddings.patch_embeddings.")
        mapped = mapped.replacingOccurrences(of: "backbone.encoder.patch_embed.proj.", with: "backbone.encoder.embeddings.patch_embeddings.")
        mapped = mapped.replacingOccurrences(of: "backbone.encoder.cls_token.", with: "backbone.encoder.embeddings.cls_token.")
        mapped = mapped.replacingOccurrences(of: "backbone.encoder.storage_tokens.", with: "backbone.encoder.embeddings.register_tokens.")
        mapped = mapped.replacingOccurrences(of: "backbone.encoder.register_tokens.", with: "backbone.encoder.embeddings.register_tokens.")
        mapped = mapped.replacingOccurrences(of: ".attn.q_proj.", with: ".attention.q_proj.")
        mapped = mapped.replacingOccurrences(of: ".attn.k_proj.", with: ".attention.k_proj.")
        mapped = mapped.replacingOccurrences(of: ".attn.v_proj.", with: ".attention.v_proj.")
        mapped = mapped.replacingOccurrences(of: ".attn.proj.", with: ".attention.o_proj.")
        mapped = mapped.replacingOccurrences(of: ".ls1.gamma.", with: ".layer_scale1.lambda1.")
        mapped = mapped.replacingOccurrences(of: ".ls2.gamma.", with: ".layer_scale2.lambda1.")
        mapped = mapped.replacingOccurrences(of: ".mlp.fc1.", with: ".mlp.up_proj.")
        mapped = mapped.replacingOccurrences(of: ".mlp.fc2.", with: ".mlp.down_proj.")
        mapped = mapped.replacingOccurrences(of: ".mlp.w12.", with: ".mlp.gate_proj.")
        mapped = mapped.replacingOccurrences(of: ".mlp.w1.", with: ".mlp.gate_proj.")
        mapped = mapped.replacingOccurrences(of: ".mlp.w2.", with: ".mlp.up_proj.")
        mapped = mapped.replacingOccurrences(of: ".mlp.w3.", with: ".mlp.down_proj.")
        return mapped
    }

    private static func mapDecoderKey(_ key: String) -> String {
        var mapped = key
        mapped = mapped.replacingOccurrences(of: ".ffn.layers.0.0.", with: ".ffn.layers.0.")
        mapped = mapped.replacingOccurrences(of: "attn.q_proj.", with: "attn.to_q.")
        mapped = mapped.replacingOccurrences(of: "attn.k_proj.", with: "attn.to_k.")
        mapped = mapped.replacingOccurrences(of: "attn.v_proj.", with: "attn.to_v.")
        mapped = mapped.replacingOccurrences(of: "attn.o_proj.", with: "attn.proj.")
        return mapped
    }

    private static func insertSplitQKV(
        mapped: String,
        value: MLXArray,
        expectedKeys: Set<String>,
        into out: inout [String: MLXArray]
    ) {
        let isWeight = mapped.hasSuffix(".qkv.weight")
        let suffix = isWeight ? ".qkv.weight" : ".qkv.bias"
        let leaf = isWeight ? "weight" : "bias"
        let stem = String(mapped.dropLast(suffix.count))
        let parts = value.split(parts: 3, axis: 0)
        guard parts.count == 3 else { return }
        if stem.hasPrefix("backbone.encoder.") {
            let attnStem = stem.replacingOccurrences(of: ".attn", with: ".attention")
            let targets = ["\(attnStem).q_proj.\(leaf)", "\(attnStem).k_proj.\(leaf)", "\(attnStem).v_proj.\(leaf)"]
            for (k, v) in zip(targets, parts) where expectedKeys.contains(k) { out[k] = v }
        } else {
            let targets = ["\(stem).to_q.\(leaf)", "\(stem).to_k.\(leaf)", "\(stem).to_v.\(leaf)"]
            for (k, v) in zip(targets, parts) where expectedKeys.contains(k) { out[k] = v }
        }
    }

    private static func convertTensor(
        _ value: MLXArray,
        key: String,
        config: SAM3DBodyConfiguration,
        isMLXFormat: Bool,
        expectedShape: [Int]?
    ) -> MLXArray {
        guard value.ndim == 4, key.hasSuffix(".weight"), value.dtype.isFloatingPoint else { return value }
        if let expectedShape, expectedShape.count == 4 {
            return SAM3Checkpoint.convertConvToExpected(value, expectedShape: expectedShape, isMLXFormat: isMLXFormat)
        }
        if key.hasSuffix("embeddings.patch_embeddings.weight") {
            return SAM3Checkpoint.convertPatchEmbedding(value, patch: config.backboneConfig.patchSize, isMLXFormat: isMLXFormat)
        }
        return SAM3Checkpoint.convertSquareConv(value, kernelSizes: [1, 2, 4], isMLXFormat: isMLXFormat)
    }
}
