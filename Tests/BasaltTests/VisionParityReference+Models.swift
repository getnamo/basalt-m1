import Foundation
import MLX
import BasaltCore
@testable import BasaltInference

struct DINOv3ParityFixture {
    let directory: URL
    let hiddenSize = 16
    let intermediateSize = 32
    let numLayers = 2
    let numHeads = 2
    let imageSize = 8
    let patchSize = 4
    let numRegisterTokens: Int
    let useGatedMlp: Bool
    let mean: [Float] = [0.485, 0.456, 0.406]
    let std: [Float] = [0.229, 0.224, 0.225]
    let raw: [String: [Float]]

    static func create(at directory: URL, numRegisterTokens: Int, useGatedMlp: Bool) throws -> DINOv3ParityFixture {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try writeConfigs(at: directory, numRegisterTokens: numRegisterTokens, useGatedMlp: useGatedMlp)
        let d = 16
        let inter = 32
        let p = 4
        var raw: [String: [Float]] = [:]
        var arrays: [String: MLXArray] = [:]
        var seed = 100
        func add(_ key: String, _ shape: [Int], ones: Bool = false) {
            seed += 1
            let values = ones ? [Float](repeating: 1.0, count: shape.reduce(1, *)) : VisionParityReference.deterministicArray(shape, seed: seed)
            raw[key] = values
            arrays[key] = MLXArray(values, shape)
        }
        add("embeddings.cls_token", [1, 1, d])
        if numRegisterTokens > 0 { add("embeddings.register_tokens", [1, numRegisterTokens, d]) }
        add("embeddings.patch_embeddings.weight", [d, 3, p, p])
        add("embeddings.patch_embeddings.bias", [d])
        arrays["embeddings.mask_token"] = zeros([1, 1, d])
        arrays["rope_embeddings.inv_freq"] = MLXArray([Float(1.0), Float(0.1)], [2])
        for layer in 0 ..< 2 {
            let prefix = "layer.\(layer)"
            add("\(prefix).norm1.weight", [d], ones: true)
            add("\(prefix).norm1.bias", [d])
            add("\(prefix).attention.q_proj.weight", [d, d])
            add("\(prefix).attention.q_proj.bias", [d])
            add("\(prefix).attention.k_proj.weight", [d, d])
            add("\(prefix).attention.v_proj.weight", [d, d])
            add("\(prefix).attention.v_proj.bias", [d])
            add("\(prefix).attention.o_proj.weight", [d, d])
            add("\(prefix).attention.o_proj.bias", [d])
            add("\(prefix).layer_scale1.lambda1", [d])
            add("\(prefix).norm2.weight", [d], ones: true)
            add("\(prefix).norm2.bias", [d])
            if useGatedMlp {
                add("\(prefix).mlp.gate_proj.weight", [inter, d])
                add("\(prefix).mlp.gate_proj.bias", [inter])
            }
            add("\(prefix).mlp.up_proj.weight", [inter, d])
            add("\(prefix).mlp.up_proj.bias", [inter])
            add("\(prefix).mlp.down_proj.weight", [d, inter])
            add("\(prefix).mlp.down_proj.bias", [d])
            add("\(prefix).layer_scale2.lambda1", [d])
        }
        add("norm.weight", [d], ones: true)
        add("norm.bias", [d])
        try save(arrays: arrays, url: directory.appending(component: "model.safetensors"))
        return DINOv3ParityFixture(
            directory: directory,
            numRegisterTokens: numRegisterTokens,
            useGatedMlp: useGatedMlp,
            raw: raw)
    }

    private static func writeConfigs(at directory: URL, numRegisterTokens: Int, useGatedMlp: Bool) throws {
        let configObj: [String: Any] = [
            "model_type": "dinov3_vit",
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_channels": 3,
            "image_size": 8,
            "patch_size": 4,
            "hidden_act": "gelu",
            "layer_norm_eps": 1e-5,
            "layerscale_value": 0.25,
            "num_register_tokens": numRegisterTokens,
            "rope_theta": 100.0,
            "query_bias": true,
            "key_bias": false,
            "value_bias": true,
            "proj_bias": true,
            "mlp_bias": true,
            "use_gated_mlp": useGatedMlp,
        ]
        try JSONSerialization.data(withJSONObject: configObj).write(to: directory.appending(component: "config.json"))
        let preproc: [String: Any] = [
            "image_mean": [0.485, 0.456, 0.406],
            "image_std": [0.229, 0.224, 0.225],
            "size": ["height": 8, "width": 8],
            "do_rescale": true,
            "do_normalize": true,
            "resample": 3,
        ]
        try JSONSerialization.data(withJSONObject: preproc).write(to: directory.appending(component: "preprocessor_config.json"))
    }
}

extension DINOv3ParityFixture {
    func referenceForward(imageData: Data) throws -> [Float] {
        let decoded = try ImagePNGCodec.decodePixels(imageData)
        let patches = convPatchesOIHW(decoded: decoded)
        let cls = raw["embeddings.cls_token"] ?? []
        var tokens: [[Float]] = [cls]
        if numRegisterTokens > 0 {
            let regs = raw["embeddings.register_tokens"] ?? []
            for r in 0 ..< numRegisterTokens {
                tokens.append(Array(regs[r * hiddenSize ..< (r + 1) * hiddenSize]))
            }
        }
        tokens.append(contentsOf: patches)
        let rope = VisionParityReference.dinoRopeSinCos(
            gridH: imageSize / patchSize,
            gridW: imageSize / patchSize,
            headDim: hiddenSize / numHeads,
            theta: 100.0)
        for layer in 0 ..< numLayers {
            tokens = forwardLayer(layer, tokens: tokens, rope: rope)
        }
        let normed = tokens.map {
            VisionParityReference.layerNorm($0, weight: raw["norm.weight"] ?? [], bias: raw["norm.bias"] ?? [], eps: 1e-5)
        }
        return EmbeddingMath.l2Normalized(normed[0])
    }

    private func convPatchesOIHW(decoded: DecodedImageBuffer) -> [[Float]] {
        let weight = raw["embeddings.patch_embeddings.weight"] ?? []
        let bias = raw["embeddings.patch_embeddings.bias"] ?? []
        let gh = imageSize / patchSize
        let gw = imageSize / patchSize
        var patches: [[Float]] = []
        for py in 0 ..< gh {
            for px in 0 ..< gw {
                patches.append(singlePatch(decoded: decoded, py: py, px: px, weight: weight, bias: bias))
            }
        }
        return patches
    }

    private func singlePatch(decoded: DecodedImageBuffer, py: Int, px: Int, weight: [Float], bias: [Float]) -> [Float] {
        (0 ..< hiddenSize).map { outChannel in
            var acc = Double(bias[outChannel])
            for c in 0 ..< 3 {
                for dy in 0 ..< patchSize {
                    for dx in 0 ..< patchSize {
                        let y = py * patchSize + dy
                        let x = px * patchSize + dx
                        let pixel = decoded.pixels[(y * decoded.width + x) * decoded.channels + c]
                        let normed = (pixel - mean[c]) / std[c]
                        let wIdx = ((outChannel * 3 + c) * patchSize + dy) * patchSize + dx
                        acc += Double(weight[wIdx]) * Double(normed)
                    }
                }
            }
            return Float(acc)
        }
    }

    private func forwardLayer(
        _ index: Int,
        tokens: [[Float]],
        rope: (cos: [[Float]], sin: [[Float]])
    ) -> [[Float]] {
        let p = "layer.\(index)"
        let normed1 = tokens.map {
            VisionParityReference.layerNorm($0, weight: raw["\(p).norm1.weight"] ?? [], bias: raw["\(p).norm1.bias"] ?? [], eps: 1e-5)
        }
        let q = normed1.map { VisionParityReference.linear($0, weight: raw["\(p).attention.q_proj.weight"] ?? [], bias: raw["\(p).attention.q_proj.bias"], inDim: hiddenSize, outDim: hiddenSize) }
        let k = normed1.map { VisionParityReference.linear($0, weight: raw["\(p).attention.k_proj.weight"] ?? [], bias: nil, inDim: hiddenSize, outDim: hiddenSize) }
        let v = normed1.map { VisionParityReference.linear($0, weight: raw["\(p).attention.v_proj.weight"] ?? [], bias: raw["\(p).attention.v_proj.bias"], inDim: hiddenSize, outDim: hiddenSize) }
        let attn = VisionParityReference.attention(
            queries: q,
            keys: k,
            values: v,
            numHeads: numHeads,
            keyMask: nil,
            rope: .init(cos: rope.cos, sin: rope.sin, prefixCount: 1 + numRegisterTokens))
        let proj = attn.map { VisionParityReference.linear($0, weight: raw["\(p).attention.o_proj.weight"] ?? [], bias: raw["\(p).attention.o_proj.bias"], inDim: hiddenSize, outDim: hiddenSize) }
        let ls1 = raw["\(p).layer_scale1.lambda1"] ?? []
        let mid = tokens.indices.map { idx in
            tokens[idx].indices.map { tokens[idx][$0] + proj[idx][$0] * ls1[$0] }
        }
        let normed2 = mid.map {
            VisionParityReference.layerNorm($0, weight: raw["\(p).norm2.weight"] ?? [], bias: raw["\(p).norm2.bias"] ?? [], eps: 1e-5)
        }
        let ls2 = raw["\(p).layer_scale2.lambda1"] ?? []
        return mid.indices.map { idx in
            let mlpOut = forwardMLP(prefix: p, row: normed2[idx])
            return mid[idx].indices.map { mid[idx][$0] + mlpOut[$0] * ls2[$0] }
        }
    }

    private func forwardMLP(prefix p: String, row: [Float]) -> [Float] {
        let up = VisionParityReference.linear(row, weight: raw["\(p).mlp.up_proj.weight"] ?? [], bias: raw["\(p).mlp.up_proj.bias"], inDim: hiddenSize, outDim: intermediateSize)
        let activated: [Float]
        if useGatedMlp {
            let gate = VisionParityReference.linear(row, weight: raw["\(p).mlp.gate_proj.weight"] ?? [], bias: raw["\(p).mlp.gate_proj.bias"], inDim: hiddenSize, outDim: intermediateSize)
            activated = zip(gate, up).map { VisionParityReference.gelu($0) * $1 }
        } else {
            activated = up.map(VisionParityReference.gelu)
        }
        return VisionParityReference.linear(activated, weight: raw["\(p).mlp.down_proj.weight"] ?? [], bias: raw["\(p).mlp.down_proj.bias"], inDim: intermediateSize, outDim: hiddenSize)
    }
}
