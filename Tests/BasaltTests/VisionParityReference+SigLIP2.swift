import Foundation
import MLX
import BasaltCore
@testable import BasaltInference

private struct WeightAccumulator {
    var seed: Int
    var raw: [String: [Float]] = [:]
    var arrays: [String: MLXArray] = [:]

    mutating func add(_ key: String, _ shape: [Int], ones: Bool = false, scale: Float = 0.2) {
        seed += 1
        let values = ones
            ? [Float](repeating: 1.0, count: shape.reduce(1, *))
            : VisionParityReference.deterministicArray(shape, seed: seed, scale: scale)
        raw[key] = values
        arrays[key] = MLXArray(values, shape)
    }
}

struct SigLIP2ParityFixture {
    let directory: URL
    let naFlex: Bool
    let hiddenSize = 16
    let intermediateSize = 32
    let numLayers = 2
    let numHeads = 4
    let imageSize = 8
    let patchSize = 4
    let vocabSize = 16
    let maxPos = 8
    let padTokenId: Int
    let eosTokenId = 1
    let raw: [String: [Float]]

    static func create(at directory: URL, naFlex: Bool) throws -> SigLIP2ParityFixture {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try writeConfigs(at: directory, naFlex: naFlex)
        var acc = WeightAccumulator(seed: naFlex ? 500 : 300)
        populateVisionWeights(naFlex: naFlex, acc: &acc)
        populateTextWeights(vocabSize: 16, maxPos: 8, acc: &acc)
        acc.add("logit_scale", [1], scale: 1.0)
        acc.add("logit_bias", [1], scale: 0.5)
        try save(arrays: acc.arrays, url: directory.appending(component: "model.safetensors"))
        return SigLIP2ParityFixture(directory: directory, naFlex: naFlex, padTokenId: naFlex ? 0 : 1, raw: acc.raw)
    }

    private static func writeConfigs(at directory: URL, naFlex: Bool) throws {
        var visionConfig: [String: Any] = [
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_channels": 3,
            "image_size": 8,
            "patch_size": 4,
            "hidden_act": "gelu_pytorch_tanh",
            "layer_norm_eps": 1e-6,
        ]
        if naFlex { visionConfig["num_patches"] = 4 }
        let textConfig: [String: Any] = [
            "vocab_size": 16,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "max_position_embeddings": 8,
            "hidden_act": "gelu_pytorch_tanh",
            "layer_norm_eps": 1e-6,
            "projection_size": 16,
            "pad_token_id": naFlex ? 0 : 1,
            "eos_token_id": 1,
        ]
        let root: [String: Any] = [
            "model_type": naFlex ? "siglip2" : "siglip",
            "vision_config": visionConfig,
            "text_config": textConfig,
        ]
        try JSONSerialization.data(withJSONObject: root).write(to: directory.appending(component: "config.json"))
        let preproc: [String: Any] = naFlex
            ? ["image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "patch_size": 4, "max_num_patches": 6, "resample": 2]
            : ["image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "size": ["height": 8, "width": 8], "resample": 2]
        try JSONSerialization.data(withJSONObject: preproc).write(to: directory.appending(component: "preprocessor_config.json"))
        try Data(#"{"tokenizer_class": "LlamaTokenizerFast", "legacy": false}"#.utf8)
            .write(to: directory.appending(component: "tokenizer_config.json"))
        let vocab = #"{"<pad>": 0, "<eos>": 1, "a": 2, "b": 3, "ab": 4, "c": 5, " ": 6}"#
        try Data(#"{"model": {"type": "BPE", "vocab": \#(vocab), "merges": ["a b"], "unk_token": "<pad>"}, "added_tokens": []}"#.utf8)
            .write(to: directory.appending(component: "tokenizer.json"))
    }

    private static func populateVisionWeights(naFlex: Bool, acc: inout WeightAccumulator) {
        let d = 16
        let inter = 32
        let patchDim = 3 * 4 * 4
        if naFlex {
            acc.add("vision_model.embeddings.patch_embedding.weight", [d, patchDim])
        } else {
            acc.add("vision_model.embeddings.patch_embedding.weight", [d, 3, 4, 4])
        }
        acc.add("vision_model.embeddings.patch_embedding.bias", [d])
        acc.add("vision_model.embeddings.position_embedding.weight", [4, d])
        acc.arrays["vision_model.embeddings.position_ids"] = MLXArray([Int32(0), 1, 2, 3], [1, 4])
        for layer in 0 ..< 2 {
            addEncoderLayer(prefix: "vision_model.encoder.layers.\(layer)", d: d, inter: inter, acc: &acc)
        }
        acc.add("vision_model.post_layernorm.weight", [d], ones: true)
        acc.add("vision_model.post_layernorm.bias", [d])
        acc.add("vision_model.head.probe", [1, 1, d])
        if naFlex {
            acc.add("vision_model.head.attention.q_proj.weight", [d, d])
            acc.add("vision_model.head.attention.k_proj.weight", [d, d])
            acc.add("vision_model.head.attention.v_proj.weight", [d, d])
            acc.add("vision_model.head.attention.q_proj.bias", [d])
            acc.add("vision_model.head.attention.k_proj.bias", [d])
            acc.add("vision_model.head.attention.v_proj.bias", [d])
        } else {
            let inW = VisionParityReference.deterministicArray([3 * d, d], seed: 910)
            let inB = VisionParityReference.deterministicArray([3 * d], seed: 911)
            acc.raw["vision_model.head.attention.q_proj.weight"] = Array(inW[0 ..< d * d])
            acc.raw["vision_model.head.attention.k_proj.weight"] = Array(inW[d * d ..< 2 * d * d])
            acc.raw["vision_model.head.attention.v_proj.weight"] = Array(inW[2 * d * d ..< 3 * d * d])
            acc.raw["vision_model.head.attention.q_proj.bias"] = Array(inB[0 ..< d])
            acc.raw["vision_model.head.attention.k_proj.bias"] = Array(inB[d ..< 2 * d])
            acc.raw["vision_model.head.attention.v_proj.bias"] = Array(inB[2 * d ..< 3 * d])
            acc.arrays["vision_model.head.attention.in_proj_weight"] = MLXArray(inW, [3 * d, d])
            acc.arrays["vision_model.head.attention.in_proj_bias"] = MLXArray(inB, [3 * d])
        }
        acc.add("vision_model.head.attention.out_proj.weight", [d, d])
        acc.add("vision_model.head.attention.out_proj.bias", [d])
        acc.add("vision_model.head.layernorm.weight", [d], ones: true)
        acc.add("vision_model.head.layernorm.bias", [d])
        acc.add("vision_model.head.mlp.fc1.weight", [inter, d])
        acc.add("vision_model.head.mlp.fc1.bias", [inter])
        acc.add("vision_model.head.mlp.fc2.weight", [d, inter])
        acc.add("vision_model.head.mlp.fc2.bias", [d])
    }

    private static func populateTextWeights(vocabSize: Int, maxPos: Int, acc: inout WeightAccumulator) {
        let d = 16
        let inter = 32
        acc.add("text_model.embeddings.token_embedding.weight", [vocabSize, d])
        acc.add("text_model.embeddings.position_embedding.weight", [maxPos, d])
        acc.arrays["text_model.embeddings.position_ids"] = MLXArray((0 ..< maxPos).map(Int32.init), [1, maxPos])
        for layer in 0 ..< 2 {
            addEncoderLayer(prefix: "text_model.encoder.layers.\(layer)", d: d, inter: inter, acc: &acc)
        }
        acc.add("text_model.final_layer_norm.weight", [d], ones: true)
        acc.add("text_model.final_layer_norm.bias", [d])
        acc.add("text_model.head.weight", [d, d])
        acc.add("text_model.head.bias", [d])
    }

    private static func addEncoderLayer(prefix: String, d: Int, inter: Int, acc: inout WeightAccumulator) {
        acc.add("\(prefix).layer_norm1.weight", [d], ones: true)
        acc.add("\(prefix).layer_norm1.bias", [d])
        acc.add("\(prefix).self_attn.q_proj.weight", [d, d])
        acc.add("\(prefix).self_attn.k_proj.weight", [d, d])
        acc.add("\(prefix).self_attn.v_proj.weight", [d, d])
        acc.add("\(prefix).self_attn.out_proj.weight", [d, d])
        acc.add("\(prefix).self_attn.q_proj.bias", [d])
        acc.add("\(prefix).self_attn.k_proj.bias", [d])
        acc.add("\(prefix).self_attn.v_proj.bias", [d])
        acc.add("\(prefix).self_attn.out_proj.bias", [d])
        acc.add("\(prefix).layer_norm2.weight", [d], ones: true)
        acc.add("\(prefix).layer_norm2.bias", [d])
        acc.add("\(prefix).mlp.fc1.weight", [inter, d])
        acc.add("\(prefix).mlp.fc1.bias", [inter])
        acc.add("\(prefix).mlp.fc2.weight", [d, inter])
        acc.add("\(prefix).mlp.fc2.bias", [d])
    }
}

extension SigLIP2ParityFixture {
    func referenceImageEmbedding(imageData: Data) throws -> [Float] {
        let decoded = try ImagePNGCodec.decodePixels(imageData)
        let posWeight = raw["vision_model.embeddings.position_embedding.weight"] ?? []
        var hidden = patchEmbed8x8(decoded: decoded).enumerated().map { idx, vec in
            let base = idx * hiddenSize
            return vec.indices.map { vec[$0] + posWeight[base + $0] }
        }
        for layer in 0 ..< numLayers {
            hidden = encodeLayer(prefix: "vision_model.encoder.layers.\(layer)", hidden: hidden, keyMask: nil)
        }
        let post = hidden.map {
            VisionParityReference.layerNorm($0, weight: raw["vision_model.post_layernorm.weight"] ?? [], bias: raw["vision_model.post_layernorm.bias"] ?? [], eps: 1e-6)
        }
        let probe = [raw["vision_model.head.probe"] ?? []]
        let q = probe.map { VisionParityReference.linear($0, weight: raw["vision_model.head.attention.q_proj.weight"] ?? [], bias: raw["vision_model.head.attention.q_proj.bias"], inDim: hiddenSize, outDim: hiddenSize) }
        let k = post.map { VisionParityReference.linear($0, weight: raw["vision_model.head.attention.k_proj.weight"] ?? [], bias: raw["vision_model.head.attention.k_proj.bias"], inDim: hiddenSize, outDim: hiddenSize) }
        let v = post.map { VisionParityReference.linear($0, weight: raw["vision_model.head.attention.v_proj.weight"] ?? [], bias: raw["vision_model.head.attention.v_proj.bias"], inDim: hiddenSize, outDim: hiddenSize) }
        let attn = VisionParityReference.attention(queries: q, keys: k, values: v, numHeads: numHeads, keyMask: nil)
        let residual = VisionParityReference.linear(attn[0], weight: raw["vision_model.head.attention.out_proj.weight"] ?? [], bias: raw["vision_model.head.attention.out_proj.bias"], inDim: hiddenSize, outDim: hiddenSize)
        let headNorm = VisionParityReference.layerNorm(residual, weight: raw["vision_model.head.layernorm.weight"] ?? [], bias: raw["vision_model.head.layernorm.bias"] ?? [], eps: 1e-6)
        let fc1 = VisionParityReference.linear(headNorm, weight: raw["vision_model.head.mlp.fc1.weight"] ?? [], bias: raw["vision_model.head.mlp.fc1.bias"], inDim: hiddenSize, outDim: intermediateSize).map(VisionParityReference.geluTanh)
        let fc2 = VisionParityReference.linear(fc1, weight: raw["vision_model.head.mlp.fc2.weight"] ?? [], bias: raw["vision_model.head.mlp.fc2.bias"], inDim: intermediateSize, outDim: hiddenSize)
        return EmbeddingMath.l2Normalized(zip(residual, fc2).map(+))
    }

    func referenceTextEmbedding(tokens: [Int]) -> [Float] {
        let padded = tokens + Array(repeating: padTokenId, count: maxPos - tokens.count)
        let keyMask: [Bool]? = nil
        let tokW = raw["text_model.embeddings.token_embedding.weight"] ?? []
        let posW = raw["text_model.embeddings.position_embedding.weight"] ?? []
        var hidden = padded.enumerated().map { pos, tok -> [Float] in
            let tb = tok * hiddenSize
            let pb = pos * hiddenSize
            return (0 ..< hiddenSize).map { tokW[tb + $0] + posW[pb + $0] }
        }
        for layer in 0 ..< numLayers {
            hidden = encodeLayer(prefix: "text_model.encoder.layers.\(layer)", hidden: hidden, keyMask: keyMask)
        }
        let finalNorm = VisionParityReference.layerNorm(
            hidden[maxPos - 1],
            weight: raw["text_model.final_layer_norm.weight"] ?? [],
            bias: raw["text_model.final_layer_norm.bias"] ?? [],
            eps: 1e-6)
        let projected = VisionParityReference.linear(
            finalNorm,
            weight: raw["text_model.head.weight"] ?? [],
            bias: raw["text_model.head.bias"],
            inDim: hiddenSize,
            outDim: hiddenSize)
        return EmbeddingMath.l2Normalized(projected)
    }

    private func patchEmbed8x8(decoded: DecodedImageBuffer) -> [[Float]] {
        let w = raw["vision_model.embeddings.patch_embedding.weight"] ?? []
        let b = raw["vision_model.embeddings.patch_embedding.bias"] ?? []
        var out: [[Float]] = []
        for py in 0 ..< 2 {
            for px in 0 ..< 2 {
                let row = (0 ..< hiddenSize).map { d in
                    var acc = Double(b[d])
                    for c in 0 ..< 3 {
                        for dy in 0 ..< patchSize {
                            for dx in 0 ..< patchSize {
                                let pixel = decoded.pixels[((py * patchSize + dy) * decoded.width + (px * patchSize + dx)) * decoded.channels + c]
                                let normed = (pixel - 0.5) / 0.5
                                let wIdx = naFlex
                                    ? d * (3 * patchSize * patchSize) + (dy * patchSize + dx) * 3 + c
                                    : ((d * 3 + c) * patchSize + dy) * patchSize + dx
                                acc += Double(w[wIdx]) * Double(normed)
                            }
                        }
                    }
                    return Float(acc)
                }
                out.append(row)
            }
        }
        return out
    }

    private func encodeLayer(prefix p: String, hidden: [[Float]], keyMask: [Bool]?) -> [[Float]] {
        let norm1 = hidden.map { VisionParityReference.layerNorm($0, weight: raw["\(p).layer_norm1.weight"] ?? [], bias: raw["\(p).layer_norm1.bias"] ?? [], eps: 1e-6) }
        let q = norm1.map { VisionParityReference.linear($0, weight: raw["\(p).self_attn.q_proj.weight"] ?? [], bias: raw["\(p).self_attn.q_proj.bias"], inDim: hiddenSize, outDim: hiddenSize) }
        let k = norm1.map { VisionParityReference.linear($0, weight: raw["\(p).self_attn.k_proj.weight"] ?? [], bias: raw["\(p).self_attn.k_proj.bias"], inDim: hiddenSize, outDim: hiddenSize) }
        let v = norm1.map { VisionParityReference.linear($0, weight: raw["\(p).self_attn.v_proj.weight"] ?? [], bias: raw["\(p).self_attn.v_proj.bias"], inDim: hiddenSize, outDim: hiddenSize) }
        let attn = VisionParityReference.attention(queries: q, keys: k, values: v, numHeads: numHeads, keyMask: keyMask)
        let proj = attn.map { VisionParityReference.linear($0, weight: raw["\(p).self_attn.out_proj.weight"] ?? [], bias: raw["\(p).self_attn.out_proj.bias"], inDim: hiddenSize, outDim: hiddenSize) }
        let mid = zip(hidden, proj).map { row, delta in zip(row, delta).map(+) }
        let norm2 = mid.map { VisionParityReference.layerNorm($0, weight: raw["\(p).layer_norm2.weight"] ?? [], bias: raw["\(p).layer_norm2.bias"] ?? [], eps: 1e-6) }
        return zip(mid, norm2).map { row, n in
            let h1 = VisionParityReference.linear(n, weight: raw["\(p).mlp.fc1.weight"] ?? [], bias: raw["\(p).mlp.fc1.bias"], inDim: hiddenSize, outDim: intermediateSize).map(VisionParityReference.geluTanh)
            let h2 = VisionParityReference.linear(h1, weight: raw["\(p).mlp.fc2.weight"] ?? [], bias: raw["\(p).mlp.fc2.bias"], inDim: intermediateSize, outDim: hiddenSize)
            return zip(row, h2).map(+)
        }
    }
}
