import Foundation
import MLX
import MLXNN
import BasaltCore

enum MagentaRealtime3WeightSanitizer {
    static func sanitize(
        _ weights: [String: MLXArray],
        config: MagentaRealtime3Configuration,
        model: MagentaRealtime3Model
    ) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        let expected = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        for (rawKey, value) in weights {
            if rawKey.contains("/") {
                mapJAXTensor(rawKey, value: value, into: &out)
            } else {
                let normalized = rawKey.hasPrefix("model.") ? String(rawKey.dropFirst("model.".count)) : rawKey
                if expected[normalized] != nil || isQuantAuxKey(normalized) {
                    out[normalized] = value
                }
            }
        }
        FlintModel.quantizeModulesMatchingPackedWeights(in: model, weights: out)
        return out
    }

    private static func isQuantAuxKey(_ key: String) -> Bool {
        key.hasSuffix(".scales") || key.hasSuffix(".biases") || key.hasSuffix(".global_scale")
    }

    private static func mapJAXTensor(_ rawKey: String, value: MLXArray, into out: inout [String: MLXArray]) {
        let stripped = rawKey.hasPrefix("params/") ? String(rawKey.dropFirst("params/".count)) : rawKey
        if stripped.hasPrefix("depthformer/") {
            mapDepthformer(String(stripped.dropFirst("depthformer/".count)), value: value, into: &out)
        } else if stripped.hasPrefix("soundstream/") {
            mapSoundstream(String(stripped.dropFirst("soundstream/".count)), value: value, into: &out)
        } else if stripped.hasPrefix("encoder/") || stripped.hasPrefix("decoder/") || stripped.hasPrefix("quantizer/") {
            mapSoundstream(stripped, value: value, into: &out)
        }
    }

    private static func mapDepthformer(_ key: String, value: MLXArray, into out: inout [String: MLXArray]) {
        if key.hasPrefix("encoder/body/") {
            mapEncoderBody(String(key.dropFirst("encoder/body/".count)), value: value, into: &out)
        } else if key.hasPrefix("decoder/") {
            mapDecoder(String(key.dropFirst("decoder/".count)), value: value, into: &out)
        }
    }

    private static func mapEncoderBody(_ key: String, value: MLXArray, into out: inout [String: MLXArray]) {
        switch key {
        case "layers_1/branched_mulan_embedder/mulan_embedder/mulan_dequantizer/embedding":
            out["encoder.mulan_dequantizer.weight"] = value
        case "layers_1/branched_mulan_embedder/mulan_embedder/depth_input_adapter/kernel":
            out["encoder.mulan_adapter.weight"] = transpose2D(value)
        case "layers_1/branched_regular_embedder/regular_embedder/embedding":
            out["encoder.regular_embedding.weight"] = value
        case "encoder_ln/scale":
            out["encoder.final_norm.weight"] = value
        case "encoder_ln/bias":
            out["encoder.final_norm.bias"] = value
        default:
            if key.hasPrefix("transformer/") {
                mapTransformer(String(key.dropFirst("transformer/".count)), prefix: "encoder.layers.", value: value, into: &out)
            }
        }
    }

    private static func mapDecoder(_ key: String, value: MLXArray, into out: inout [String: MLXArray]) {
        if key == "decoder_embedding/embedding/embedding" {
            out["temporal_decoder.embedding.weight"] = value
        } else if key.hasPrefix("temporal_body/transformer/") {
            let tail = String(key.dropFirst("temporal_body/transformer/".count))
            mapTransformer(tail, prefix: "temporal_decoder.layers.", value: value, into: &out)
        } else if key.hasPrefix("depth_body/") {
            mapDepthBody(String(key.dropFirst("depth_body/".count)), value: value, into: &out)
        }
    }

    private static func mapDepthBody(_ key: String, value: MLXArray, into out: inout [String: MLXArray]) {
        switch key {
        case "depth_input_adapter/kernel":
            out["depth_decoder.depth_input_adapter.weight"] = transpose2D(value)
        case "final_ln/scale":
            out["depth_decoder.final_norm.weight"] = value
        case "final_ln/bias":
            out["depth_decoder.final_norm.bias"] = value
        case "to_logits/kernel":
            out["depth_decoder.to_logits.weight"] = transpose2D(value)
        case "to_logits/bias":
            out["depth_decoder.to_logits.bias"] = value
        default:
            if key.hasPrefix("transformer/") {
                let tail = String(key.dropFirst("transformer/".count))
                mapTransformer(tail, prefix: "depth_decoder.layers.", value: value, into: &out)
            }
        }
    }
}

private extension MagentaRealtime3WeightSanitizer {
    static func mapTransformer(_ key: String, prefix: String, value: MLXArray, into out: inout [String: MLXArray]) {
        let parts = key.split(separator: "/", maxSplits: 2)
        guard parts.count >= 2, parts[0].hasPrefix("x_layers_") else { return }
        let idx = String(parts[0].dropFirst("x_layers_".count))
        let layerPrefix = "\(prefix)\(idx)."
        let tail = parts.dropFirst().joined(separator: "/")
        if tail.hasPrefix("self_attention/") {
            mapAttentionBlock(String(tail.dropFirst("self_attention/".count)), prefix: layerPrefix + "self_attn.", value: value, into: &out)
        } else if tail.hasPrefix("cross_attention/") {
            mapAttentionBlock(String(tail.dropFirst("cross_attention/".count)), prefix: layerPrefix + "cross_attn.", value: value, into: &out)
        } else if tail.hasPrefix("ffn/") {
            mapFFNBlock(String(tail.dropFirst("ffn/".count)), prefix: layerPrefix + "ffn.", value: value, into: &out)
        }
    }

    static func mapAttentionBlock(_ tail: String, prefix: String, value: MLXArray, into out: inout [String: MLXArray]) {
        switch tail {
        case "pre_norm/scale": out[prefix + "pre_norm.weight"] = value
        case "post_norm/scale": out[prefix + "post_norm.weight"] = value
        case "attention/query_projection/kernel": out[prefix + "q_proj.weight"] = reshapeInProj(value)
        case "attention/key_projection/kernel": out[prefix + "k_proj.weight"] = reshapeInProj(value)
        case "attention/value_projection/kernel": out[prefix + "v_proj.weight"] = reshapeInProj(value)
        case "attention/sink_scalars": out[prefix + "sink_scalars"] = value
        case "output_projection/kernel": out[prefix + "o_proj.weight"] = reshapeOutProj(value)
        default: break
        }
    }

    static func mapFFNBlock(_ tail: String, prefix: String, value: MLXArray, into out: inout [String: MLXArray]) {
        switch tail {
        case "pre_norm/scale": out[prefix + "pre_norm.weight"] = value
        case "post_norm/scale": out[prefix + "post_norm.weight"] = value
        case "ffn_layer1/kernel": out[prefix + "fc1.weight"] = transpose2D(value)
        case "ffn_layer1/bias": out[prefix + "fc1.bias"] = value
        case "ffn_layer2/kernel": out[prefix + "fc2.weight"] = transpose2D(value)
        case "ffn_layer2/bias": out[prefix + "fc2.bias"] = value
        default: break
        }
    }

    static func mapSoundstream(_ key: String, value: MLXArray, into out: inout [String: MLXArray]) {
        if key == "quantizer/embedding" {
            out["codec.quantizer"] = value
        } else if key.hasPrefix("encoder/") {
            mapCodecEncoder(String(key.dropFirst("encoder/".count)), value: value, into: &out)
        } else if key.hasPrefix("decoder/") {
            mapCodecDecoder(String(key.dropFirst("decoder/".count)), value: value, into: &out)
        }
    }

    static func mapCodecEncoder(_ key: String, value: MLXArray, into out: inout [String: MLXArray]) {
        switch key {
        case "base_conv_first/conv/kernel": out["codec.encoder.base_conv_first.weight"] = transposeConv2D(value)
        case "base_conv_first/conv/bias": out["codec.encoder.base_conv_first.bias"] = value
        case "output_convs/conv1x1_last/conv/kernel": out["codec.encoder.output_conv_last.weight"] = transposeConv2D(value)
        case "output_convs/conv1x1_last/conv/bias": out["codec.encoder.output_conv_last.bias"] = value
        case "output_convs/shortcut_layer/conv1x1_b1/conv/kernel": out["codec.encoder.output_shortcut_b1.weight"] = transposeConv2D(value)
        case "output_convs/shortcut_layer/conv1x1_b1/conv/bias": out["codec.encoder.output_shortcut_b1.bias"] = value
        case "output_convs/shortcut_layer/conv1x1_b2/conv/kernel": out["codec.encoder.output_shortcut_b2.weight"] = transposeConv2D(value)
        case "output_convs/shortcut_layer/conv1x1_b2/conv/bias": out["codec.encoder.output_shortcut_b2.bias"] = value
        default:
            mapCodecEncoderBlock(key, value: value, into: &out)
        }
    }

    static func mapCodecEncoderBlock(_ key: String, value: MLXArray, into out: inout [String: MLXArray]) {
        let comps = key.split(separator: "/").map(String.init)
        guard comps.count == 4, comps[2] == "conv" else {
            if comps.count == 5, comps[1] == "shortcut_layer", comps[3] == "conv", comps[0].hasPrefix("encoder_") {
                let idx = String(comps[0].dropFirst("encoder_".count))
                assignConvParam(prefix: "codec.encoder.blocks.\(idx).shortcut_conv.", leaf: comps[4], value: value, transposeOut: false, into: &out)
            }
            return
        }
        let targetPrefix: String
        if comps[0] == "bottleneck" {
            targetPrefix = "codec.encoder.bottleneck."
        } else if comps[0].hasPrefix("encoder_") {
            targetPrefix = "codec.encoder.blocks.\(comps[0].dropFirst("encoder_".count))."
        } else {
            return
        }
        let sub = comps[1] == "conv2d_3x3" ? "conv_3x3." : (comps[1].hasSuffix("_a") ? "conv_resample." : "")
        guard !sub.isEmpty else { return }
        assignConvParam(prefix: targetPrefix + sub, leaf: comps[3], value: value, transposeOut: false, into: &out)
    }

    static func mapCodecDecoder(_ key: String, value: MLXArray, into out: inout [String: MLXArray]) {
        switch key {
        case "input_layer/conv1x1_first/conv/kernel": out["codec.decoder.input_conv_first.weight"] = transposeConv2D(value)
        case "input_layer/conv1x1_first/conv/bias": out["codec.decoder.input_conv_first.bias"] = value
        case "input_layer/shortcut_layer/conv1x1_b1/conv/kernel": out["codec.decoder.input_shortcut_b1.weight"] = transposeConv2D(value)
        case "input_layer/shortcut_layer/conv1x1_b1/conv/bias": out["codec.decoder.input_shortcut_b1.bias"] = value
        case "input_layer/shortcut_layer/conv1x1_b2/conv/kernel": out["codec.decoder.input_shortcut_b2.weight"] = transposeConv2D(value)
        case "input_layer/shortcut_layer/conv1x1_b2/conv/bias": out["codec.decoder.input_shortcut_b2.bias"] = value
        case "output_layer/base_conv_last/conv/kernel": out["codec.decoder.output_conv_last.weight"] = transposeConv2D(value)
        case "output_layer/base_conv_last/conv/bias": out["codec.decoder.output_conv_last.bias"] = value
        default:
            mapCodecDecoderBlock(key, value: value, into: &out)
        }
    }

    static func mapCodecDecoderBlock(_ key: String, value: MLXArray, into out: inout [String: MLXArray]) {
        let comps = key.split(separator: "/").map(String.init)
        if comps.count == 5, comps[1] == "shortcut_layer", comps[3] == "conv", comps[0].hasPrefix("decoder_") {
            let idx = String(comps[0].dropFirst("decoder_".count))
            assignConvParam(prefix: "codec.decoder.blocks.\(idx).shortcut_conv.", leaf: comps[4], value: value, transposeOut: false, into: &out)
            return
        }
        guard comps.count == 4, comps[2] == "conv" else { return }
        let targetPrefix: String
        if comps[0] == "input_layers_residual_unit" {
            targetPrefix = "codec.decoder.input_residual."
        } else if comps[0].hasPrefix("decoder_") {
            targetPrefix = "codec.decoder.blocks.\(comps[0].dropFirst("decoder_".count))."
        } else {
            return
        }
        if comps[1].hasPrefix("conv2dtranspose_") {
            assignConvParam(prefix: targetPrefix + "conv_transpose.", leaf: comps[3], value: value, transposeOut: true, into: &out)
        } else if comps[1] == "conv2d_3x3_a" {
            assignConvParam(prefix: targetPrefix + "conv_resample.", leaf: comps[3], value: value, transposeOut: false, into: &out)
        } else if comps[1] == "conv2d_3x3" {
            assignConvParam(prefix: targetPrefix + "conv_3x3.", leaf: comps[3], value: value, transposeOut: false, into: &out)
        }
    }

    static func assignConvParam(prefix: String, leaf: String, value: MLXArray, transposeOut: Bool, into out: inout [String: MLXArray]) {
        if leaf == "kernel" {
            out[prefix + "weight"] = transposeOut ? flipAndTransposeConv2D(value) : transposeConv2D(value)
        } else if leaf == "bias" {
            out[prefix + "bias"] = value
        }
    }

    static func transpose2D(_ x: MLXArray) -> MLXArray {
        x.ndim == 2 ? x.transposed(1, 0) : x
    }

    static func reshapeInProj(_ x: MLXArray) -> MLXArray {
        x.ndim == 3 ? x.reshaped(x.dim(0), x.dim(1) * x.dim(2)).transposed(1, 0) : transpose2D(x)
    }

    static func reshapeOutProj(_ x: MLXArray) -> MLXArray {
        x.ndim == 3 ? x.reshaped(x.dim(0), x.dim(1) * x.dim(2)) : x
    }

    static func transposeConv2D(_ x: MLXArray) -> MLXArray {
        x.ndim == 4 ? x.transposed(3, 0, 1, 2) : x
    }

    static func flipAndTransposeConv2D(_ x: MLXArray) -> MLXArray {
        guard x.ndim == 4 else { return x }
        let kh = x.dim(0)
        let kw = x.dim(1)
        let revH = MLXArray(Array((0 ..< kh).reversed()).map(Int32.init))
        let revW = MLXArray(Array((0 ..< kw).reversed()).map(Int32.init))
        let flipped = x[revH, 0..., 0..., 0...][0..., revW, 0..., 0...]
        return flipped.transposed(3, 0, 1, 2)
    }
}
