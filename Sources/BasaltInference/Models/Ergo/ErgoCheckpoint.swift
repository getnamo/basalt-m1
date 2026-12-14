import BasaltCore
import Foundation
import MLX

enum ErgoCheckpoint {
    private static let quantSuffixes = ["weight", "scales", "biases", "bias", "global_scale"]

    static func sanitize(_ weights: [String: MLXArray], config: ErgoConfiguration) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for (rawKey, value) in weights {
            guard !isIgnoredKey(rawKey) else { continue }
            let key = canonicalizePrefix(rawKey)
            guard !(config.tieWordEmbeddings && key.hasPrefix("lm_head.")) else { continue }
            if let (mappedKey, mappedValue) = mapRawErgoEntry(key: key, value: value) {
                out[mappedKey] = mappedValue
            } else {
                out[key] = value
            }
        }
        canonicalizeTransformersExperts(&out)
        return out
    }

    static func rawExpertKeys(forSwitchModulePath path: String) -> [String] {
        let parts = path.split(separator: ".")
        guard parts.count == 6, parts[0] == "model", parts[1] == "layers",
              let layerIdx = Int(parts[2]), parts[3] == "mlp", parts[4] == "switch_mlp",
              parts[5] == "up_proj" || parts[5] == "down_proj" else {
            return []
        }
        let stem = "layers.\(layerIdx).feed_forward.\(parts[5])"
        return [stem, "model.\(stem)", "language_model.\(stem)", "language_model.model.\(stem)"]
    }

    private static func isIgnoredKey(_ key: String) -> Bool {
        key.contains("rotary_emb.inv_freq")
            || key.hasPrefix("vision_tower.")
            || key.contains(".vision_tower.")
            || key.hasPrefix("visual.")
            || key.contains(".visual.")
    }

    private static func canonicalizePrefix(_ rawKey: String) -> String {
        var key = rawKey
        if key.hasPrefix("language_model.lm_head.") {
            key = "lm_head." + key.dropFirst("language_model.lm_head.".count)
        } else if key.hasPrefix("language_model.model.") {
            key = "model." + key.dropFirst("language_model.model.".count)
        } else if key.hasPrefix("language_model.") {
            key = "model." + key.dropFirst("language_model.".count)
        }
        if key.hasPrefix("tok_embeddings.") {
            key = "model.embed_tokens." + key.dropFirst("tok_embeddings.".count)
        } else if key.hasPrefix("norm.") {
            key = "model.norm." + key.dropFirst("norm.".count)
        } else if key.hasPrefix("output.") {
            key = "lm_head." + key.dropFirst("output.".count)
        } else if !key.hasPrefix("model."), !key.hasPrefix("lm_head.") {
            key = "model." + key
        }
        return rewriteCommonSubpaths(key)
    }

    private static func rewriteCommonSubpaths(_ key: String) -> String {
        key.replacingOccurrences(of: ".attention_norm.", with: ".input_layernorm.")
            .replacingOccurrences(of: ".post_attention_norm.", with: ".post_attention_layernorm.")
            .replacingOccurrences(of: ".ffn_norm.", with: ".pre_feedforward_layernorm.")
            .replacingOccurrences(of: ".post_ffn_norm.", with: ".post_feedforward_layernorm.")
            .replacingOccurrences(of: ".post_attention_residual.scale", with: ".attention_residual_gate.weight")
            .replacingOccurrences(of: ".post_ffn_residual.scale", with: ".feedforward_residual_gate.weight")
            .replacingOccurrences(of: ".attention.wqkv.", with: ".self_attn.qkv_proj.")
            .replacingOccurrences(of: ".attention.wo.", with: ".self_attn.o_proj.")
            .replacingOccurrences(of: ".attention.q_norm.", with: ".self_attn.q_norm.")
            .replacingOccurrences(of: ".attention.k_norm.", with: ".self_attn.k_norm.")
            .replacingOccurrences(of: ".feed_forward.up.", with: ".mlp.up_proj.")
            .replacingOccurrences(of: ".feed_forward.down.", with: ".mlp.down_proj.")
            .replacingOccurrences(of: ".feed_forward.router_bias", with: ".mlp.gate.e_score_correction_bias")
            .replacingOccurrences(of: ".feed_forward.expert_output_norm.scale", with: ".mlp.switch_mlp.post_expert_norm.weight")
            .replacingOccurrences(of: ".feed_forward.shared_expert_output_norm.scale", with: ".mlp.shared_experts.norm.weight")
            .replacingOccurrences(of: ".mlp.experts.post_expert_norm.weight", with: ".mlp.switch_mlp.post_expert_norm.weight")
    }

    private static func mapRawErgoEntry(key: String, value: MLXArray) -> (String, MLXArray)? {
        if key.hasSuffix(".feed_forward.gate_kernel") {
            let mapped = key.replacingOccurrences(of: ".feed_forward.gate_kernel", with: ".mlp.gate.linear.weight")
            return (mapped, value.ndim == 2 ? value.transposed(1, 0) : value)
        }
        if key.hasSuffix(".feed_forward.shared_up_proj") {
            let mapped = key.replacingOccurrences(of: ".feed_forward.shared_up_proj", with: ".mlp.shared_experts.up_proj.weight")
            return (mapped, value.ndim == 2 ? value.transposed(1, 0) : value)
        }
        if key.hasSuffix(".feed_forward.shared_down_proj") {
            let mapped = key.replacingOccurrences(of: ".feed_forward.shared_down_proj", with: ".mlp.shared_experts.down_proj.weight")
            return (mapped, value.ndim == 2 ? value.transposed(1, 0) : value)
        }
        if key.hasSuffix(".feed_forward.up_proj_scale") {
            let mapped = key.replacingOccurrences(of: ".feed_forward.up_proj_scale", with: ".mlp.switch_mlp.up_proj.scales")
            return (mapped, value)
        }
        if key.hasSuffix(".feed_forward.down_proj_scale") {
            let mapped = key.replacingOccurrences(of: ".feed_forward.down_proj_scale", with: ".mlp.switch_mlp.down_proj.scales")
            return (mapped, value)
        }
        if key.hasSuffix(".feed_forward.up_proj") {
            let mapped = key.replacingOccurrences(of: ".feed_forward.up_proj", with: ".mlp.switch_mlp.up_proj.weight")
            return (mapped, formatRawExpertWeight(value))
        }
        if key.hasSuffix(".feed_forward.down_proj") {
            let mapped = key.replacingOccurrences(of: ".feed_forward.down_proj", with: ".mlp.switch_mlp.down_proj.weight")
            return (mapped, formatRawExpertWeight(value))
        }
        return nil
    }

    private static func formatRawExpertWeight(_ value: MLXArray) -> MLXArray {
        if value.dtype == .uint8 {
            if value.ndim == 3, value.dim(-1).isMultiple(of: 4) {
                return value.view(dtype: .uint32)
            }
            return value
        }
        if value.dtype.isFloatingPoint, value.ndim == 3 {
            return value.transposed(0, 2, 1)
        }
        return value
    }

    private static func canonicalizeTransformersExperts(_ out: inout [String: MLXArray]) {
        for key in Array(out.keys) {
            for proj in ["up_proj", "down_proj"] {
                let bareSuffix = ".mlp.experts.\(proj)"
                if key.hasSuffix(bareSuffix), let arr = out.removeValue(forKey: key) {
                    let prefix = String(key.dropLast(bareSuffix.count))
                    out["\(prefix).mlp.switch_mlp.\(proj).weight"] = formatRawExpertWeight(arr)
                    continue
                }
                for part in quantSuffixes {
                    let suffix = ".mlp.experts.\(proj).\(part)"
                    if key.hasSuffix(suffix), let arr = out.removeValue(forKey: key) {
                        let prefix = String(key.dropLast(suffix.count))
                        out["\(prefix).mlp.switch_mlp.\(proj).\(part)"] = arr
                    }
                }
            }
        }
    }
}
