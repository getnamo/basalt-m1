import Foundation
import MLX

enum Inkling2Checkpoint {
    static let text = "model.language_model."
    static let quantParts = ["weight", "scales", "biases", "global_scale"]
    static let messageGates = ["q", "k", "v", "mlp"]

    static func sanitized(_ weights: [String: MLXArray], config: Inkling2Configuration) -> [String: MLXArray] {
        var dropped = weights.filter { key, _ in !(key.hasPrefix("vision_tower.") || key.hasPrefix("model.vision_tower.") || key.hasPrefix("mtp.")) }
        dequantizeHFMXFP8(in: &dropped)
        var mapped = dropped.keys.contains(where: { $0.hasPrefix("model.layers.") }) ? fromOQ(dropped, config: config) : dropped
        normalizeExperts(in: &mapped, expertCount: config.experts)
        return mapped
    }

    static func fromOQ(_ weights: [String: MLXArray], config: Inkling2Configuration) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        var messageQueries: [Int: MLXArray] = [:]
        let renames = ["model.embed.": text + "embed_tokens.", "model.embed_norm.": text + "embed_norm.", "model.norm.": text + "norm.", "model.final_input.": text + "final_input."]
        for (key, value) in weights {
            if let (from, to) = renames.first(where: { key.hasPrefix($0.key) }) {
                out[to + key.dropFirst(from.count)] = value
            } else if key.hasPrefix("model.layers.") {
                let parts = key.split(separator: ".", maxSplits: 3).map(String.init)
                guard parts.count == 4, let index = Int(parts[2]) else { continue }
                if parts[3] == "loop_message.query" { messageQueries[index] = value; continue }
                layer(parts[3], value, index: index, config: config, into: &out)
            } else {
                out[key] = value
            }
        }
        if let loop = config.loop, !messageQueries.isEmpty {
            let rows = (loop.coreStart ..< loop.coreEnd).compactMap { messageQueries[$0] }
            if rows.count == loop.coreEnd - loop.coreStart { out[text + "message_input.query"] = stacked(rows) }
        }
        return out
    }

    static func layer(_ name: String, _ value: MLXArray, index: Int, config: Inkling2Configuration, into out: inout [String: MLXArray]) {
        let pre = text + "layers.\(index)."
        let attention = pre + "self_attn."
        let (q, kv, r) = (config.heads * config.headDim, config.kvHeads * config.headDim, config.heads * config.relativeDim)
        let dynamicTaps = config.kvHeads * config.shortConvKernel
        let simple: [String: String] = [
            "attn_input.query": pre + "attention_input.query", "mlp_input.query": pre + "mlp_input.query",
            "attn_norm.weight": pre + "input_layernorm.weight", "mlp_norm.weight": pre + "post_attention_layernorm.weight",
            "q_input_norm.weight": pre + "q_input_layernorm.weight", "k_input_norm.weight": pre + "k_input_layernorm.weight",
            "v_input_norm.weight": pre + "v_input_layernorm.weight", "attn.q_scale": attention + "q_l2_clip.scale",
            "attn.r_scale": attention + "rel_l2_clip.scale", "attn.rel_proj": attention + "rel_logits_proj.proj",
            "attn.k_static": attention + "k_sconv.static_weight", "attn.v_static": attention + "v_sconv.static_weight",
            "mlp.router_weight": pre + "mlp.gate.weight", "mlp.router_bias": pre + "mlp.gate.e_score_correction_bias",
        ]
        if let target = simple[name] { out[target] = value; return }
        let convs = ["attn_conv": pre + "post_attention_convolution.conv1d.weight", "mlp_conv": pre + "post_mlp_convolution.conv1d.weight",
                     "attn.k_conv": attention + "k_sconv.conv1d.weight", "attn.v_conv": attention + "v_sconv.conv1d.weight"]
        if let target = convs[name] { out[target] = value.expandedDimensions(axis: -1); return }
        let (stem, part) = splitPart(name)
        switch stem {
        case "attn.o_proj": out[attention + "o_proj." + part] = value
        case "mlp.experts.w13": out[pre + "mlp.experts.gate_up_proj." + part] = value
        case "mlp.experts.w2": out[pre + "mlp.experts.down_proj." + part] = value
        case "attn.in_proj": rows(value, part, [("q_proj", q), ("k_proj", kv), ("v_proj", kv), ("r_proj", r), ("gate_proj", q), ("sink_proj", config.heads)], prefix: attention, into: &out)
        case "attn.q_proj": rows(value, part, [("q_proj", q), ("r_proj", r), ("gate_proj", q), ("sink_proj", config.heads)], prefix: attention, into: &out)
        case "attn.k_proj": rows(value, part, [("k_proj", kv), ("k_sconv.weight_proj", dynamicTaps)], prefix: attention, into: &out)
        case "attn.v_proj": rows(value, part, [("v_proj", kv), ("v_sconv.weight_proj", dynamicTaps)], prefix: attention, into: &out)
        case "loop_down": loopDown(value, prefix: pre, into: &out)
        case "loop_gain_forget": loopGainForget(value, prefix: pre, into: &out)
        default: out[pre + name] = value
        }
    }

    static func splitPart(_ name: String) -> (String, String) {
        guard let dot = name.lastIndex(of: "."), quantParts.contains(String(name[name.index(after: dot)...])) else { return (name, "weight") }
        return (String(name[..<dot]), String(name[name.index(after: dot)...]))
    }

    static func rows(_ value: MLXArray, _ part: String, _ pieces: [(String, Int)], prefix: String, into out: inout [String: MLXArray]) {
        if part == "global_scale", value.ndim == 0 || value.size == 1 {
            let scalar = value.reshaped([])
            for (name, _) in pieces { out[prefix + name + "." + part] = scalar }
            return
        }
        var start = 0
        for (name, count) in pieces {
            out[prefix + name + "." + part] = value[start ..< (start + count)]
            start += count
        }
    }

    static func loopDown(_ value: MLXArray, prefix: String, into out: inout [String: MLXArray]) {
        let rank = value.dim(-1)
        for (slot, gate) in messageGates.enumerated() {
            out[prefix + gate + "_message_gate.down_proj.weight"] = value[slot].transposed(2, 0, 1).reshaped(rank, -1)
        }
    }

    static func loopGainForget(_ value: MLXArray, prefix: String, into out: inout [String: MLXArray]) {
        let dims = value.dim(-1) / 2
        for (slot, gate) in messageGates.enumerated() {
            out[prefix + gate + "_message_gate.message_gate_proj.weight"] = value[slot][0..., ..<dims].transposed()
            out[prefix + gate + "_message_gate.forget_gate_proj.weight"] = value[slot][0..., dims...].transposed()
        }
    }

    static func dequantizeHFMXFP8(in out: inout [String: MLXArray]) {
        let dtype = preferredFloatDType(in: out)
        for key in Array(out.keys) where key.hasSuffix(".weight_scale_inv") {
            guard let scaleInv = out.removeValue(forKey: key) else { continue }
            let weightKey = String(key.dropLast(".weight_scale_inv".count)) + ".weight"
            if let weight = out[weightKey],
               let decoded = try? UniversalSourceReader.dequantizeHFMXFP8(weight, scaleInv: scaleInv, dtype: dtype) {
                out[weightKey] = decoded
            }
        }
    }

    private static func preferredFloatDType(in weights: [String: MLXArray]) -> DType {
        for key in ["model.embed.weight", text + "embed_tokens.weight"] {
            if let embed = weights[key], embed.dtype.isFloatingPoint { return embed.dtype }
        }
        return weights.values.first(where: { $0.dtype.isFloatingPoint })?.dtype ?? .bfloat16
    }

    static func normalizeExperts(in out: inout [String: MLXArray], expertCount: Int) {
        stackUnstackedExperts(in: &out, expertCount: expertCount)
        for key in Array(out.keys) where key.hasSuffix(".global_scale") {
            if let value = out[key], value.ndim == 2, value.dim(1) == 1 {
                out[key] = value.squeezed(axis: 1)
            }
        }
    }

    private static func stackUnstackedExperts(in out: inout [String: MLXArray], expertCount: Int) {
        guard expertCount > 0 else { return }
        var groups: Set<String> = []
        for key in out.keys {
            if let match = key.firstMatch(of: /^(.+\.mlp\.experts)\.\d+\.(w13|w2|gate_up_proj|down_proj)\./) {
                groups.insert("\(match.1)|\(match.2)")
            }
        }
        for group in groups {
            let split = group.split(separator: "|", maxSplits: 1).map(String.init)
            guard split.count == 2 else { continue }
            let (base, proj) = (split[0], split[1])
            let targetProj = proj == "w13" ? "gate_up_proj" : (proj == "w2" ? "down_proj" : proj)
            for part in quantParts {
                let keys = (0 ..< expertCount).map { "\(base).\($0).\(proj).\(part)" }
                guard keys.allSatisfy({ out[$0] != nil }) else { continue }
                let raw = keys.compactMap { out.removeValue(forKey: $0) }
                let slices = part == "global_scale" ? raw.map { $0.ndim == 1 && $0.dim(0) == 1 ? $0.squeezed(axis: 0) : $0 } : raw
                out["\(base).\(targetProj).\(part)"] = stacked(slices)
            }
        }
    }
}
