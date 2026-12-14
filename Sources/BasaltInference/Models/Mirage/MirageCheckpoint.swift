import BasaltCore
import Foundation
import MLX

enum MirageCheckpoint {
    private static let conv4DWNames: Set<String> = [
        "stem/w0", "stem/dw_1", "stem/dw_2", "stem/dw_3", "stem/dw_4",
        "mix/dw_gate", "mix/dw_value", "mix/dw_down",
        "dense/dw_0", "dense/dw_1", "dense/dw_2", "dense/neck_dw",
        "dense/proto_dw_0", "dense/proto_dw_1", "dense/coef_dw_0", "dense/coef_dw_1",
        "reader/w0", "reader/dw_0", "reader/dw_1", "reader/dw_2",
        "reader/mix_0", "reader/mix_1", "reader/mix_2", "reader/mix_3",
    ]

    static func sanitize(_ weights: [String: MLXArray], config: MirageConfiguration) -> [String: MLXArray] {
        guard weights.keys.contains(where: { $0.contains("/") }) else {
            return weights
        }
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count + config.architecture.decLayers * 40)
        for (key, value) in weights {
            if key.hasPrefix("stack/layers/block/") {
                unstackDecoderBlock(key: key, value: value, decLayers: config.architecture.decLayers, into: &out)
            } else if key.hasPrefix("stack/mhc_") {
                unstackMHC(key: key, value: value, decLayers: config.architecture.decLayers, into: &out)
            } else if let (mappedKey, mappedValue) = mapSingleTensor(key: key, value: value) {
                out[mappedKey] = mappedValue
            }
        }
        return out
    }

    private static func unstackDecoderBlock(
        key: String, value: MLXArray, decLayers: Int, into out: inout [String: MLXArray]
    ) {
        let sub = String(key.dropFirst("stack/layers/block/".count))
        let count = min(decLayers, value.dim(0))
        if sub.hasSuffix("/kernel") {
            let dotSub = String(sub.dropLast("/kernel".count)).replacingOccurrences(of: "/", with: ".")
            for i in 0 ..< count {
                let slice = value[i]
                out["decoder.layers.\(i).block.\(dotSub).weight"] = slice.ndim == 2 ? slice.transposed(1, 0) : slice
            }
        } else {
            let dotSub = sub.replacingOccurrences(of: "/", with: ".")
            let keepOneDim = dotSub == "attn_gate" || dotSub == "cross_gate"
            for i in 0 ..< count {
                out["decoder.layers.\(i).block.\(dotSub)"] = keepOneDim ? value[i ..< (i + 1)] : value[i]
            }
        }
    }

    private static func unstackMHC(
        key: String, value: MLXArray, decLayers: Int, into out: inout [String: MLXArray]
    ) {
        let sub = String(key.dropFirst("stack/".count))
        let count = min(decLayers, value.dim(0))
        let keepOneDim = sub == "mhc_a_pre" || sub == "mhc_a_post" || sub == "mhc_a_res"
        for i in 0 ..< count {
            out["decoder.layers.\(i).\(sub)"] = keepOneDim ? value[i ..< (i + 1)] : value[i]
        }
    }

    private static func mapSingleTensor(key: String, value: MLXArray) -> (String, MLXArray)? {
        if key == "embedding/embedding" { return ("embedding.weight", value) }
        if key == "registers" || key == "level_gates" { return ("vision_encoder.\(key)", value) }
        if key == "enc_norm/scale" { return ("vision_encoder.enc_norm.scale", value) }
        if key == "stack/final_norm/scale" { return ("decoder.final_norm.scale", value) }
        if key.hasPrefix("level_norm_") {
            let rem = String(key.dropFirst("level_norm_".count)).replacingOccurrences(of: "/", with: ".")
            return ("vision_encoder.level_norm.\(rem)", value)
        }
        if key.hasPrefix("stem/") || key.hasPrefix("body_") || key.hasPrefix("top_") {
            return mapVisionTensor(key: key, value: value)
        }
        if key.hasPrefix("engrams_") {
            let rem = String(key.dropFirst("engrams_".count))
            return mapStandardLeaf(prefix: "engrams.", rest: rem, value: value)
        }
        return mapStandardLeaf(prefix: "", rest: key, value: value)
    }

    private static func mapVisionTensor(key: String, value: MLXArray) -> (String, MLXArray) {
        if key.hasPrefix("stem/") {
            return mapStandardLeaf(prefix: "vision_encoder.", rest: key, value: value)
        }
        if key.hasPrefix("body_") {
            let rem = String(key.dropFirst("body_".count))
            if let slash = rem.firstIndex(of: "/") {
                let idx = rem[..<slash]
                let tail = String(rem[rem.index(after: slash)...])
                return mapStandardLeaf(prefix: "vision_encoder.body.\(idx).", rest: tail, value: value)
            }
        }
        if key.hasPrefix("top_") {
            let rem = String(key.dropFirst("top_".count))
            if let slash = rem.firstIndex(of: "/") {
                let idx = rem[..<slash]
                let tail = String(rem[rem.index(after: slash)...])
                return mapStandardLeaf(prefix: "vision_encoder.top.\(idx).", rest: tail, value: value)
            }
        }
        return (key.replacingOccurrences(of: "/", with: "."), value)
    }

    private static func mapStandardLeaf(prefix: String, rest: String, value: MLXArray) -> (String, MLXArray) {
        if rest.hasSuffix("/kernel") {
            let base = String(rest.dropLast("/kernel".count)).replacingOccurrences(of: "/", with: ".")
            let transposed = value.ndim == 2 ? value.transposed(1, 0) : value
            return (prefix + base + ".weight", transposed)
        }
        if conv4DWNames.contains(rest) {
            let base = rest.replacingOccurrences(of: "/", with: ".")
            let ohwi = value.ndim == 4 ? value.transposed(3, 0, 1, 2) : value
            return (prefix + base + ".weight", ohwi)
        }
        return (prefix + rest.replacingOccurrences(of: "/", with: "."), value)
    }
}
