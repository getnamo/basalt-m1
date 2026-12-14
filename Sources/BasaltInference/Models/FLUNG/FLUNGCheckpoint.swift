import BasaltCore
import Foundation
import MLX

enum FLUNGCheckpoint {
    private static let outerPrefixes = ["language_model.", "flung.", "model."]

    private static let topLevelPrefixes: [(String, String)] = [
        ("transformer.wte.", "embed_table."),
        ("embed_tokens.", "embed_table."),
        ("embeddings.", "embed_table."),
        ("lm_head.", "output_head.proj."),
        ("t_embed.linear_1.", "time_embed.mlp.in_layer."),
        ("t_embed.linear_2.", "time_embed.mlp.out_layer."),
        ("t_embed.fc1.", "time_embed.mlp.in_layer."),
        ("t_embed.fc2.", "time_embed.mlp.out_layer."),
        ("t_embed.mlp.0.", "time_embed.mlp.in_layer."),
        ("t_embed.mlp.2.", "time_embed.mlp.out_layer."),
        ("time_embed.mlp.0.", "time_embed.mlp.in_layer."),
        ("time_embed.mlp.2.", "time_embed.mlp.out_layer."),
        ("transformer.h.", "blocks."),
        ("layers.", "blocks."),
    ]

    private static let innerReplacements: [(String, String)] = [
        (".self_attn.", ".attn."),
        (".attn.o_proj.", ".attn.proj."),
        (".attn.out_proj.", ".attn.proj."),
        (".attn.attn_out.", ".attn.proj."),
        (".attn.q_norm.", ".attn.norm.query_norm."),
        (".attn.k_norm.", ".attn.norm.key_norm."),
        (".mlp.down_proj.", ".mlp.2."),
        (".mlp.w2.", ".mlp.2."),
        (".mlp.ff_out.", ".mlp.2."),
    ]

    static func sanitize(_ weights: [String: MLXArray], config: FLUNGConfiguration) -> [String: MLXArray] {
        var mapped: [String: MLXArray] = [:]
        mapped.reserveCapacity(weights.count)
        for (rawKey, rawValue) in weights {
            let key = canonicalKey(rawKey)
            guard !shouldDrop(key, config: config) else { continue }
            mapped[key] = rawValue
        }
        fuseSplitProjections(in: &mapped, layers: config.numHiddenLayers)
        return mapped
    }

    private static func canonicalKey(_ raw: String) -> String {
        var key = raw
        var stripped = true
        while stripped {
            stripped = false
            for prefix in outerPrefixes where key.hasPrefix(prefix) {
                key = String(key.dropFirst(prefix.count))
                stripped = true
                break
            }
        }
        for (from, to) in topLevelPrefixes where key.hasPrefix(from) {
            key = to + key.dropFirst(from.count)
            break
        }
        for (from, to) in innerReplacements {
            key = key.replacingOccurrences(of: from, with: to)
        }
        return key
    }

    private static func fuseSplitProjections(in weights: inout [String: MLXArray], layers: Int) {
        let suffixes = ["weight", "bias", "scales", "biases"]
        for layer in 0 ..< layers {
            let attnPrefix = "blocks.\(layer).attn"
            let mlpPrefix = "blocks.\(layer).mlp"
            for suffix in suffixes {
                fuseGroup(
                    sources: ["\(attnPrefix).q_proj.\(suffix)", "\(attnPrefix).k_proj.\(suffix)", "\(attnPrefix).v_proj.\(suffix)"],
                    target: "\(attnPrefix).qkv.\(suffix)",
                    in: &weights
                )
                fuseGroup(
                    sources: ["\(mlpPrefix).gate_proj.\(suffix)", "\(mlpPrefix).up_proj.\(suffix)"],
                    target: "\(mlpPrefix).0.\(suffix)",
                    in: &weights
                )
                fuseGroup(
                    sources: ["\(mlpPrefix).w1.\(suffix)", "\(mlpPrefix).w3.\(suffix)"],
                    target: "\(mlpPrefix).0.\(suffix)",
                    in: &weights
                )
                if weights["\(mlpPrefix).0.\(suffix)"] == nil,
                   let ffProj = weights.removeValue(forKey: "\(mlpPrefix).ff_proj.\(suffix)") {
                    weights["\(mlpPrefix).0.\(suffix)"] = ffProj
                }
            }
        }
    }

    private static func fuseGroup(sources: [String], target: String, in weights: inout [String: MLXArray]) {
        guard weights[target] == nil, sources.allSatisfy({ weights[$0] != nil }) else { return }
        let parts = sources.compactMap { weights.removeValue(forKey: $0) }
        guard parts.count == sources.count else { return }
        weights[target] = concatenated(parts, axis: 0)
    }

    private static func shouldDrop(_ key: String, config: FLUNGConfiguration) -> Bool {
        if isNonWeightBuffer(key) || isLegacyUnusedNorm(key) || isDisabledFeatureKey(key, config: config) {
            return true
        }
        let parts = key.split(separator: ".", maxSplits: 3)
        return parts.count >= 2 && parts[0] == "blocks" && (Int(parts[1]) ?? -1) >= config.numHiddenLayers
    }

    private static func isNonWeightBuffer(_ key: String) -> Bool {
        key.contains("rotary_emb.inv_freq") || key.hasSuffix(".rotary_emb") || key.contains("freqs_cis")
    }

    private static func isDisabledFeatureKey(_ key: String, config: FLUNGConfiguration) -> Bool {
        let rules: [(Bool, [String])] = [
            (config.tieWordEmbeddings, ["output_head."]),
            (!config.flowMap, ["flow_velocity_head.", "ref_time_embed."]),
            (!config.selfConditioning, ["self_cond_proj."]),
            (config.inputDim == config.hiddenSize, ["input_head."]),
            (config.inputNorm != "rmsnorm", ["input_norm."]),
            (config.repMode != "embedding", ["embed_table."]),
        ]
        if config.tieWordEmbeddings && key == "output_head" { return true }
        return rules.contains { disabled, prefixes in disabled && prefixes.contains { key.hasPrefix($0) } }
    }

    private static func isLegacyUnusedNorm(_ key: String) -> Bool {
        let topPrefixes = ["transformer.ln_f.", "ln_f.", "norm."]
        if topPrefixes.contains(where: { key.hasPrefix($0) }) { return true }
        let blockNorms = [
            ".input_layernorm.", ".post_attention_layernorm.",
            ".attn_norm.", ".ff_norm.", ".mlp_norm.",
            ".norm_1.", ".norm_2.", ".norm1.", ".norm2.",
        ]
        return blockNorms.contains(where: { key.contains($0) })
    }
}
