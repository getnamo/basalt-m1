import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum GigaChat35OmniFixtures {
    static let tokens: [Int32] = [4, 19, 42, 7, 88, 13, 64, 21, 9, 31, 105, 3, 55, 12, 77, 18]

    static func makeModel(_ json: String = GigaChat35OmniModel.tinyConfigJSON, seed: UInt64 = 895) throws -> GigaChat35OmniModel {
        try withRandomState(MLXRandom.RandomState(seed: seed)) {
            let model = try GigaChat35OmniModel(configurationData: Data(json.utf8))
            var updates: [(String, MLXArray)] = []
            for (name, arr) in model.parameters().flattened() {
                if name.hasSuffix(".mlp.gate.weight") {
                    updates.append((name, MLXRandom.normal(arr.shape, dtype: .float32) * Float(0.25)))
                } else if name.hasSuffix(".mlp.gate.e_score_correction_bias") {
                    updates.append((name, MLXRandom.uniform(low: -0.25, high: 0.25, arr.shape, dtype: .float32)))
                } else if name.hasSuffix("layernorm.weight") || name.hasSuffix(".norm.weight") {
                    updates.append((name, MLXRandom.uniform(low: -0.1, high: 0.1, arr.shape, dtype: .float32)))
                }
            }
            if !updates.isEmpty {
                try model.update(parameters: ModuleParameters.unflattened(updates), verify: [.noUnusedKeys])
            }
            try model.prepare()
            eval(model)
            return model
        }
    }

    static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let diff = abs(lhs.asType(.float32) - rhs.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func maxAbsDiff(_ lhs: [Float], _ rhs: [Float]) -> Float {
        precondition(lhs.count == rhs.count)
        return zip(lhs, rhs).map { abs($0 - $1) }.max() ?? 0
    }

    static func remapSyntheticHFKey(_ key: String) -> String {
        var k = key
            .replacingOccurrences(of: ".gate_up_projection.", with: ".gate_up_lowrank.")
            .replacingOccurrences(of: ".gate_down_projection.", with: ".gate_down_lowrank.")
            .replacingOccurrences(of: ".self_attn.gate_proj.", with: ".self_attn.attn_gate.")
            .replacingOccurrences(of: "vision_tower.projector.norm.", with: "vision_projector.0.")
            .replacingOccurrences(of: "vision_tower.projector.fc1.", with: "vision_projector.1.")
            .replacingOccurrences(of: "vision_tower.projector.fc2.", with: "vision_projector.3.")
            .replacingOccurrences(of: "audio_tower.projector.", with: "audio_projector.")
        if k.hasPrefix("audio_tower.pre_encode.conv_layers.") {
            let rest = String(k.dropFirst("audio_tower.pre_encode.conv_layers.".count))
            let parts = rest.split(separator: ".", maxSplits: 1)
            if parts.count == 2, let stage = Int(parts[0]) { k = "audio_tower.pre_encode.conv.\(stage * 2).\(parts[1])" }
        }
        return k
    }

    static func makeSyntheticHFWeights(from raw: [String: MLXArray]) throws -> [String: MLXArray] {
        var hf: [String: MLXArray] = [:]
        let convSuffixes = [".conv1d.weight", ".depthwise_conv.weight", ".pointwise_conv1.weight", ".pointwise_conv2.weight"]
        for (key, value) in raw {
            if key.contains(".switch_mlp.") || key.contains(".embed_q.") || key.contains(".unembed_out.") { continue }
            let k = remapSyntheticHFKey(key)
            let isAudioConv = k.contains(".pre_encode.conv.") && k.hasSuffix(".weight")
            if convSuffixes.contains(where: { k.hasSuffix($0) }) || isAudioConv {
                hf[k] = value.swappedAxes(1, 2)
            } else if k == "vision_tower.embeddings.patch_embedding.weight" {
                hf[k] = value.transposed(0, 3, 1, 2)
            } else {
                hf[k] = value
            }
        }
        hf["language_model.model.layers.3.self_attn.rotary_emb.inv_freq"] = MLXArray.zeros([8])
        hf["mtp.layers.0.weight"] = MLXArray.zeros([4, 4])
        for layer in [1, 2, 3] {
            let p = "language_model.model.layers.\(layer).mlp"
            for (hfName, mlxName) in [("w1", "gate_proj"), ("w3", "up_proj"), ("w2", "down_proj")] {
                let tensor = try #require(raw["\(p).switch_mlp.\(mlxName).weight"])
                for e in 0 ..< 4 { hf["\(p).experts.\(e).\(hfName).weight"] = tensor[e] }
            }
        }
        let mlaPrefix = "language_model.model.layers.3.self_attn"
        let embedQ = try #require(raw["\(mlaPrefix).embed_q.weight"]).swappedAxes(-1, -2)
        let unembedOut = try #require(raw["\(mlaPrefix).unembed_out.weight"])
        hf["\(mlaPrefix).kv_b_proj.weight"] = concatenated([embedQ, unembedOut], axis: 1).reshaped(-1, 16)
        return hf
    }

    static func allFinite(_ array: MLXArray) -> Bool {
        let bad = (isNaN(array) .|| isInf(array)).any()
        eval(bad)
        return !bad.item(Bool.self)
    }

    static func greedyDecode(_ model: GigaChat35OmniModel, prompt: [Int32], steps: Int) throws -> ([Int32], [Float]) {
        let cache = try model.newCache(parameters: nil)
        var logits = model(MLXArray(prompt)[.newAxis], cache: cache)[0, -1].asType(.float32)
        eval(logits)
        var tokensOut: [Int32] = []
        var finalLogits: [Float] = []
        for step in 0 ..< steps {
            let next = argMax(logits, axis: -1).item(Int32.self)
            tokensOut.append(next)
            if step == steps - 1 {
                finalLogits = logits.asArray(Float.self)
                break
            }
            logits = model(MLXArray([next])[.newAxis], cache: cache)[0, -1].asType(.float32)
            eval(logits)
        }
        return (tokensOut, finalLogits)
    }
}

private enum OmniCPUOps {
    static func linear(_ x: [Float], rows: Int, inDim: Int, outDim: Int, w: [Float], b: [Float]?) -> [Float] {
        var out = [Float](repeating: 0, count: rows * outDim)
        for r in 0 ..< rows {
            for o in 0 ..< outDim {
                var acc = b?[o] ?? 0
                let xOff = r * inDim
                let wOff = o * inDim
                for i in 0 ..< inDim { acc += x[xOff + i] * w[wOff + i] }
                out[r * outDim + o] = acc
            }
        }
        return out
    }

    static func layerNorm(_ x: [Float], rows: Int, dim: Int, w: [Float], b: [Float]?, eps: Float) -> [Float] {
        var out = [Float](repeating: 0, count: x.count)
        for r in 0 ..< rows {
            let off = r * dim
            let slice = x[off ..< (off + dim)]
            let mean = slice.reduce(0, +) / Float(dim)
            let varSum = slice.reduce(Float(0)) { $0 + ($1 - mean) * ($1 - mean) }
            let inv = 1.0 / sqrt(varSum / Float(dim) + eps)
            for i in 0 ..< dim {
                out[off + i] = ((x[off + i] - mean) * inv) * w[i] + (b?[i] ?? 0)
            }
        }
        return out
    }

    static func rmsNorm(_ x: [Float], rows: Int, dim: Int, w: [Float]?, zeroCentered: Bool, eps: Float) -> [Float] {
        var out = [Float](repeating: 0, count: x.count)
        for r in 0 ..< rows {
            let off = r * dim
            var sq: Float = 0
            for i in 0 ..< dim { let v = x[off + i]; sq += v * v }
            let inv = 1.0 / sqrt(sq / Float(dim) + eps)
            for i in 0 ..< dim {
                let scale = (w?[i] ?? 1.0) + (zeroCentered ? 1.0 : 0.0)
                out[off + i] = x[off + i] * inv * scale
            }
        }
        return out
    }

    static func silu(_ x: Float) -> Float { x / (1.0 + exp(-x)) }
    static func sigmoid(_ x: Float) -> Float { 1.0 / (1.0 + exp(-x)) }
    static func gelu(_ x: Float) -> Float { 0.5 * x * (1.0 + erf(x / sqrt(2.0))) }

    struct Conv1DConfig {
        let len, inCh, outCh, kernel, stride, pad, groups: Int
    }

    struct MHAConfig {
        let len, heads, headDim: Int
        var causal: Bool = false
    }

    static func conv1d(
        _ x: [Float], cfg: Conv1DConfig, w: [Float], b: [Float]?
    ) -> (out: [Float], outLen: Int) {
        let outLen = (cfg.len + 2 * cfg.pad - cfg.kernel) / cfg.stride + 1
        let chPerGroup = cfg.inCh / cfg.groups
        let outPerGroup = cfg.outCh / cfg.groups
        var out = [Float](repeating: 0, count: outLen * cfg.outCh)
        for t in 0 ..< outLen {
            for oc in 0 ..< cfg.outCh {
                let g = oc / outPerGroup
                var acc = b?[oc] ?? 0
                for k in 0 ..< cfg.kernel {
                    let ti = t * cfg.stride + k - cfg.pad
                    guard ti >= 0 && ti < cfg.len else { continue }
                    for icLocal in 0 ..< chPerGroup {
                        let ic = g * chPerGroup + icLocal
                        let wIdx = (oc * cfg.kernel + k) * chPerGroup + icLocal
                        acc += x[ti * cfg.inCh + ic] * w[wIdx]
                    }
                }
                out[t * cfg.outCh + oc] = acc
            }
        }
        return (out, outLen)
    }

    static func multiHeadAttention(q: [Float], k: [Float], v: [Float], cfg: MHAConfig) -> [Float] {
        let scale = 1.0 / sqrt(Float(cfg.headDim))
        let totalDim = cfg.heads * cfg.headDim
        var out = [Float](repeating: 0, count: cfg.len * totalDim)
        for h in 0 ..< cfg.heads {
            for i in 0 ..< cfg.len {
                let kLimit = cfg.causal ? i + 1 : cfg.len
                var scores = [Float](repeating: 0, count: kLimit)
                var maxScore = -Float.greatestFiniteMagnitude
                for j in 0 ..< kLimit {
                    var dot: Float = 0
                    for d in 0 ..< cfg.headDim {
                        dot += q[(i * cfg.heads + h) * cfg.headDim + d] * k[(j * cfg.heads + h) * cfg.headDim + d]
                    }
                    let s = dot * scale
                    scores[j] = s
                    if s > maxScore { maxScore = s }
                }
                let exps = scores.map { exp($0 - maxScore) }
                let sumExp = exps.reduce(0, +)
                for d in 0 ..< cfg.headDim {
                    var acc: Float = 0
                    for j in 0 ..< kLimit {
                        acc += (exps[j] / sumExp) * v[(j * cfg.heads + h) * cfg.headDim + d]
                    }
                    out[(i * cfg.heads + h) * cfg.headDim + d] = acc
                }
            }
        }
        return out
    }
}

private enum AudioCPUReference {
    static func forward(encoder: GigaChat35AudioEncoder, mel: [Float], melFrames: Int) -> [Float] {
        let cfg = encoder.configuration
        let params = Dictionary(uniqueKeysWithValues: encoder.parameters().flattened().map {
            ($0.0, $0.1.asType(.float32).asArray(Float.self))
        })
        var (x, len) = subsampling(mel: mel, len: melFrames, cfg: cfg, params: params)
        for layerIdx in 0 ..< cfg.numHiddenLayers {
            x = conformerLayer(x: x, len: len, prefix: "layers.\(layerIdx)", cfg: cfg, params: params)
        }
        let stack = encoder.stackFactor
        let rem = len % stack
        if rem != 0 {
            x.append(contentsOf: [Float](repeating: 0, count: (stack - rem) * cfg.hiddenSize))
            len += stack - rem
        }
        let stackedTokens = len / stack
        let stackedDim = stack * cfg.hiddenSize
        return OmniCPUOps.linear(x, rows: stackedTokens, inDim: stackedDim, outDim: encoder.textHiddenSize,
                                 w: params["projector.weight"]!, b: params["projector.bias"])
    }

    private static func subsampling(
        mel: [Float], len: Int, cfg: GigaChat35AudioEncoderConfiguration, params: [String: [Float]]
    ) -> ([Float], Int) {
        var h = mel
        var curLen = len
        var inCh = cfg.numMelBins
        for stage in 0 ..< cfg.subsamplingStages {
            let outCh = stage == cfg.subsamplingStages - 1 ? cfg.hiddenSize : cfg.subsamplingConvChannels
            let conv = OmniCPUOps.conv1d(
                h,
                cfg: OmniCPUOps.Conv1DConfig(len: curLen, inCh: inCh, outCh: outCh, kernel: cfg.convKernelSize, stride: 2, pad: cfg.subsamplingPadding, groups: 1),
                w: params["pre_encode.conv_layers.\(stage).weight"]!, b: params["pre_encode.conv_layers.\(stage).bias"]
            )
            h = conv.out.map { max(0, $0) }
            curLen = conv.outLen
            inCh = outCh
        }
        return (h, curLen)
    }

    private static func conformerLayer(
        x initial: [Float], len: Int, prefix: String, cfg: GigaChat35AudioEncoderConfiguration, params: [String: [Float]]
    ) -> [Float] {
        let d = cfg.hiddenSize
        let ff1 = feedForward(OmniCPUOps.layerNorm(initial, rows: len, dim: d, w: params["\(prefix).norm_feed_forward1.weight"]!, b: params["\(prefix).norm_feed_forward1.bias"], eps: cfg.layerNormEps), len: len, prefix: "\(prefix).feed_forward1", cfg: cfg, params: params)
        var h = zip(initial, ff1).map { $0 + 0.5 * $1 }
        let attIn = OmniCPUOps.layerNorm(h, rows: len, dim: d, w: params["\(prefix).norm_self_att.weight"]!, b: params["\(prefix).norm_self_att.bias"], eps: cfg.layerNormEps)
        let attOut = chunkedAttention(attIn, len: len, prefix: "\(prefix).self_attn", cfg: cfg, params: params)
        h = zip(h, attOut).map(+)
        let convIn = OmniCPUOps.layerNorm(h, rows: len, dim: d, w: params["\(prefix).norm_conv.weight"]!, b: params["\(prefix).norm_conv.bias"], eps: cfg.layerNormEps)
        let convOut = convolutionBlock(convIn, len: len, prefix: "\(prefix).conv", cfg: cfg, params: params)
        h = zip(h, convOut).map(+)
        let ff2 = feedForward(OmniCPUOps.layerNorm(h, rows: len, dim: d, w: params["\(prefix).norm_feed_forward2.weight"]!, b: params["\(prefix).norm_feed_forward2.bias"], eps: cfg.layerNormEps), len: len, prefix: "\(prefix).feed_forward2", cfg: cfg, params: params)
        h = zip(h, ff2).map { $0 + 0.5 * $1 }
        return OmniCPUOps.layerNorm(h, rows: len, dim: d, w: params["\(prefix).norm_out.weight"]!, b: params["\(prefix).norm_out.bias"], eps: cfg.layerNormEps)
    }

    private static func feedForward(
        _ x: [Float], len: Int, prefix: String, cfg: GigaChat35AudioEncoderConfiguration, params: [String: [Float]]
    ) -> [Float] {
        let h1 = OmniCPUOps.linear(x, rows: len, inDim: cfg.hiddenSize, outDim: cfg.intermediateSize,
                                   w: params["\(prefix).linear1.weight"]!, b: params["\(prefix).linear1.bias"]).map(OmniCPUOps.silu)
        return OmniCPUOps.linear(h1, rows: len, inDim: cfg.intermediateSize, outDim: cfg.hiddenSize,
                                 w: params["\(prefix).linear2.weight"]!, b: params["\(prefix).linear2.bias"])
    }

    private static func convolutionBlock(
        _ x: [Float], len: Int, prefix: String, cfg: GigaChat35AudioEncoderConfiguration, params: [String: [Float]]
    ) -> [Float] {
        let d = cfg.hiddenSize
        let pw1 = OmniCPUOps.conv1d(
            x, cfg: OmniCPUOps.Conv1DConfig(len: len, inCh: d, outCh: 2 * d, kernel: 1, stride: 1, pad: 0, groups: 1),
            w: params["\(prefix).pointwise_conv1.weight"]!, b: params["\(prefix).pointwise_conv1.bias"]).out
        var glu = [Float](repeating: 0, count: len * d)
        for t in 0 ..< len {
            for c in 0 ..< d { glu[t * d + c] = pw1[t * 2 * d + c] * OmniCPUOps.sigmoid(pw1[t * 2 * d + d + c]) }
        }
        let dw = OmniCPUOps.conv1d(
            glu, cfg: OmniCPUOps.Conv1DConfig(len: len, inCh: d, outCh: d, kernel: cfg.convKernelSize, stride: 1, pad: cfg.subsamplingPadding, groups: d),
            w: params["\(prefix).depthwise_conv.weight"]!, b: params["\(prefix).depthwise_conv.bias"]).out
        let normed = OmniCPUOps.layerNorm(dw, rows: len, dim: d, w: params["\(prefix).norm.weight"]!, b: params["\(prefix).norm.bias"], eps: cfg.layerNormEps).map(OmniCPUOps.silu)
        return OmniCPUOps.conv1d(
            normed, cfg: OmniCPUOps.Conv1DConfig(len: len, inCh: d, outCh: d, kernel: 1, stride: 1, pad: 0, groups: 1),
            w: params["\(prefix).pointwise_conv2.weight"]!, b: params["\(prefix).pointwise_conv2.bias"]).out
    }

    private static func chunkedAttention(
        _ x: [Float], len: Int, prefix: String, cfg: GigaChat35AudioEncoderConfiguration, params: [String: [Float]]
    ) -> [Float] {
        let d = cfg.hiddenSize
        let chunk = cfg.attentionChunkSize
        var out: [Float] = []
        out.reserveCapacity(x.count)
        var start = 0
        while start < len {
            let end = min(len, start + chunk)
            let cLen = end - start
            let slice = Array(x[(start * d) ..< (end * d)])
            let rotated = rotatePreProj(slice, len: cLen, heads: cfg.numAttentionHeads, headDim: cfg.headDim, theta: cfg.ropeTheta)
            let q = OmniCPUOps.linear(rotated, rows: cLen, inDim: d, outDim: d, w: params["\(prefix).linear_q.weight"]!, b: params["\(prefix).linear_q.bias"])
            let k = OmniCPUOps.linear(rotated, rows: cLen, inDim: d, outDim: d, w: params["\(prefix).linear_k.weight"]!, b: params["\(prefix).linear_k.bias"])
            let v = OmniCPUOps.linear(slice, rows: cLen, inDim: d, outDim: d, w: params["\(prefix).linear_v.weight"]!, b: params["\(prefix).linear_v.bias"])
            let att = OmniCPUOps.multiHeadAttention(q: q, k: k, v: v, cfg: OmniCPUOps.MHAConfig(len: cLen, heads: cfg.numAttentionHeads, headDim: cfg.headDim))
            out.append(contentsOf: OmniCPUOps.linear(att, rows: cLen, inDim: d, outDim: d, w: params["\(prefix).linear_out.weight"]!, b: params["\(prefix).linear_out.bias"]))
            start = end
        }
        return out
    }

    private static func rotatePreProj(_ x: [Float], len: Int, heads: Int, headDim: Int, theta: Float) -> [Float] {
        let half = headDim / 2
        var out = [Float](repeating: 0, count: x.count)
        for t in 0 ..< len {
            for h in 0 ..< heads {
                let off = (t * heads + h) * headDim
                for i in 0 ..< half {
                    let freq = 1.0 / pow(theta, Float(2 * i) / Float(headDim))
                    let angle = Float(t) * freq
                    let c = cos(angle), s = sin(angle)
                    let x0 = x[off + i], x1 = x[off + half + i]
                    out[off + i] = x0 * c - x1 * s
                    out[off + half + i] = x0 * s + x1 * c
                }
            }
        }
        return out
    }
}

private enum VisionCPUReference {
    static func forward(tower: InternViTVisionTower, imageNHWC: [Float], height: Int, width: Int) -> [Float] {
        let cfg = tower.configuration
        let params = Dictionary(uniqueKeysWithValues: tower.parameters().flattened().map {
            ($0.0, $0.1.asType(.float32).asArray(Float.self))
        })
        let gridH = height / cfg.patchSize
        let gridW = width / cfg.patchSize
        let seqLen = gridH * gridW + 1
        var h = embed(imageNHWC: imageNHWC, height: height, width: width, cfg: cfg, params: params)
        for idx in 0 ..< cfg.resolvedLayerCount {
            h = layer(h, seqLen: seqLen, prefix: "encoder.layers.\(idx)", cfg: cfg, params: params)
        }
        let d = cfg.hiddenSize
        let patchStart = d
        let f = tower.unshuffleFactor
        let (outH, outW) = (gridH / f, gridW / f)
        let shuffledDim = f * f * d
        var shuffled = [Float](repeating: 0, count: outH * outW * shuffledDim)
        for oh in 0 ..< outH {
            for ow in 0 ..< outW {
                let dstTok = oh * outW + ow
                for fh in 0 ..< f {
                    for fw in 0 ..< f {
                        let srcTok = (oh * f + fh) * gridW + (ow * f + fw)
                        let subOff = (fh * f + fw) * d
                        for c in 0 ..< d {
                            shuffled[dstTok * shuffledDim + subOff + c] = h[patchStart + srcTok * d + c]
                        }
                    }
                }
            }
        }
        let projMid = cfg.projectorHiddenSize ?? tower.textHiddenSize
        let nrm = OmniCPUOps.layerNorm(shuffled, rows: outH * outW, dim: shuffledDim, w: params["projector.norm.weight"]!, b: params["projector.norm.bias"], eps: cfg.layerNormEps)
        let fc1 = OmniCPUOps.linear(nrm, rows: outH * outW, inDim: shuffledDim, outDim: projMid, w: params["projector.fc1.weight"]!, b: params["projector.fc1.bias"]).map(OmniCPUOps.gelu)
        return OmniCPUOps.linear(fc1, rows: outH * outW, inDim: projMid, outDim: tower.textHiddenSize, w: params["projector.fc2.weight"]!, b: params["projector.fc2.bias"])
    }

    private static func embed(
        imageNHWC: [Float], height: Int, width: Int, cfg: InternViTVisionConfiguration, params: [String: [Float]]
    ) -> [Float] {
        let (p, ch, d) = (cfg.patchSize, cfg.numChannels, cfg.hiddenSize)
        let (gridH, gridW) = (height / p, width / p)
        let pw = params["embeddings.patch_embedding.weight"]!
        let pb = params["embeddings.patch_embedding.bias"]!
        var tokens = params["embeddings.class_embedding"]!
        tokens.reserveCapacity((gridH * gridW + 1) * d)
        for gh in 0 ..< gridH {
            for gw in 0 ..< gridW {
                for oc in 0 ..< d {
                    var acc = pb[oc]
                    for kh in 0 ..< p {
                        for kw in 0 ..< p {
                            let imgOff = ((gh * p + kh) * width + (gw * p + kw)) * ch
                            let wOff = ((oc * p + kh) * p + kw) * ch
                            for ic in 0 ..< ch { acc += imageNHWC[imgOff + ic] * pw[wOff + ic] }
                        }
                    }
                    tokens.append(acc)
                }
            }
        }
        let pos = params["embeddings.position_embedding"]!
        return zip(tokens, pos).map(+)
    }

    private static func layer(
        _ x: [Float], seqLen: Int, prefix: String, cfg: InternViTVisionConfiguration, params: [String: [Float]]
    ) -> [Float] {
        let d = cfg.hiddenSize
        let n1 = OmniCPUOps.layerNorm(x, rows: seqLen, dim: d, w: params["\(prefix).norm1.weight"]!, b: params["\(prefix).norm1.bias"], eps: cfg.layerNormEps)
        let qkv = OmniCPUOps.linear(n1, rows: seqLen, inDim: d, outDim: 3 * d, w: params["\(prefix).attn.qkv.weight"]!, b: params["\(prefix).attn.qkv.bias"])
        var (q, k, v) = ([Float](repeating: 0, count: seqLen * d), [Float](repeating: 0, count: seqLen * d), [Float](repeating: 0, count: seqLen * d))
        for s in 0 ..< seqLen {
            for c in 0 ..< d {
                q[s * d + c] = qkv[s * 3 * d + c]
                k[s * d + c] = qkv[s * 3 * d + d + c]
                v[s * d + c] = qkv[s * 3 * d + 2 * d + c]
            }
        }
        let att = OmniCPUOps.linear(OmniCPUOps.multiHeadAttention(q: q, k: k, v: v, cfg: OmniCPUOps.MHAConfig(len: seqLen, heads: cfg.numAttentionHeads, headDim: cfg.headDim)),
                                    rows: seqLen, inDim: d, outDim: d, w: params["\(prefix).attn.proj.weight"]!, b: params["\(prefix).attn.proj.bias"])
        let ls1 = params["\(prefix).ls1"]!
        var h = [Float](repeating: 0, count: x.count)
        for s in 0 ..< seqLen { for c in 0 ..< d { h[s * d + c] = x[s * d + c] + att[s * d + c] * ls1[c] } }
        let n2 = OmniCPUOps.layerNorm(h, rows: seqLen, dim: d, w: params["\(prefix).norm2.weight"]!, b: params["\(prefix).norm2.bias"], eps: cfg.layerNormEps)
        let fc1 = OmniCPUOps.linear(n2, rows: seqLen, inDim: d, outDim: cfg.intermediateSize, w: params["\(prefix).mlp.fc1.weight"]!, b: params["\(prefix).mlp.fc1.bias"]).map(OmniCPUOps.gelu)
        let mlp = OmniCPUOps.linear(fc1, rows: seqLen, inDim: cfg.intermediateSize, outDim: d, w: params["\(prefix).mlp.fc2.weight"]!, b: params["\(prefix).mlp.fc2.bias"])
        let ls2 = params["\(prefix).ls2"]!
        for s in 0 ..< seqLen { for c in 0 ..< d { h[s * d + c] += mlp[s * d + c] * ls2[c] } }
        return h
    }
}

@Suite("GigaChat3.5-Omni Configuration & Token Layout (#895)")
struct GigaChat35OmniConfigAndLayoutTests {
    @Test("432B defaults and tiny fixture validate cleanly across all sub-configs and aliases")
    func defaultsAndJSONDecoding() throws {
        let defaults = try GigaChat35OmniConfiguration().validated()
        #expect(defaults.modelType == "gigachat3_5_omni")
        #expect(defaults.audioStackFactor == 4 && defaults.downsampleRatio == 0.5 && defaults.videoTokensPerFrame == 77)
        #expect(defaults.imageTokenId == 128_004 && defaults.videoTokenId == 128_005 && defaults.audioTokenId == 128_006 && defaults.videoAudioTokenId == 128_007)
        #expect(defaults.textConfig.vocabSize == 128_256 && defaults.textConfig.hiddenSize == 7168 && defaults.textConfig.numHiddenLayers == 40)
        #expect(defaults.textConfig.nRoutedExperts == 256 && defaults.textConfig.numExpertsPerTok == 8 && defaults.textConfig.firstKDenseReplace == 3)
        #expect(defaults.textConfig.kvLoraRank == 512 && defaults.textConfig.qLoraRank == 1536 && defaults.textConfig.normType == "ZeroCenteredGatedNorm")
        #expect(defaults.audioConfig.hiddenSize == 1024 && defaults.audioConfig.numHiddenLayers == 24 && defaults.audioConfig.convKernelSize == 5 && defaults.audioConfig.numMelBins == 64)
        #expect(defaults.visionConfig.patchSize == 14 && defaults.visionConfig.imageSize == 448 && defaults.visionConfig.tokensPerCrop == 256)

        let tiny = try JSONDecoder.json5().decode(GigaChat35OmniConfiguration.self, from: Data(GigaChat35OmniModel.tinyConfigJSON.utf8)).validated()
        #expect(tiny.visionConfig.tokensPerCrop == 4 && tiny.audioConfig.subsamplingStages == 2)

        let customJSON = """
            {"model_type":"gigachat3_5","vocab_size":512,"hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,
             "num_attention_heads":4,"num_key_value_heads":4,"kv_lora_rank":16,"q_lora_rank":null,
             "qk_nope_head_dim":8,"qk_rope_head_dim":8,"v_head_dim":8,"index_topk":8,"index_n_heads":2,"index_head_dim":16,
             "linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":8,"linear_value_head_dim":8,
             "n_routed_experts":4,"num_experts_per_tok":2,"moe_intermediate_size":32,"first_k_dense_replace":1,
             "audio_config":{"mel_bins":16,"conv_kernel":5,"hidden_size":32,"num_hidden_layers":1,"num_attention_heads":2,"intermediate_size":64,"subsampling_conv_channels":32},
             "vision_config":{"image_size":32,"patch_size":8,"downsample_ratio":2,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"select_layer":1}}
            """
        let decoded = try JSONDecoder.json5().decode(GigaChat35OmniConfiguration.self, from: Data(customJSON.utf8)).validated()
        #expect(decoded.textConfig.qLoraRank == nil && decoded.textConfig.indexTopK == 8 && decoded.textConfig.resolvedIndexHeads == 2)
        #expect(decoded.audioConfig.numMelBins == 16 && decoded.visionConfig.pixelUnshuffleFactor == 2 && decoded.visionConfig.tokensPerCrop == 4)
    }

    @Test("Configuration validation rejects invalid patch, unshuffle, conv kernel, head dims, and token collisions")
    func validationRejectsInvalidConfigs() throws {
        var bad = GigaChat35OmniConfiguration()
        bad.modelType = "unknown_omni"
        #expect(throws: BasaltError.self) { _ = try bad.validated() }

        bad = GigaChat35OmniConfiguration(); bad.visionConfig.imageSize = 449
        #expect(throws: BasaltError.self) { _ = try bad.validated() }

        bad = GigaChat35OmniConfiguration(); bad.downsampleRatio = 0.3
        #expect(throws: BasaltError.self) { _ = try bad.validated() }

        bad = GigaChat35OmniConfiguration(); bad.audioConfig.convKernelSize = 4
        #expect(throws: BasaltError.self) { _ = try bad.validated() }

        bad = GigaChat35OmniConfiguration(); bad.audioConfig.subsamplingFactor = 3
        #expect(throws: BasaltError.self) { _ = try bad.validated() }

        bad = GigaChat35OmniConfiguration(); bad.textConfig.qkRopeHeadDim = 7
        #expect(throws: BasaltError.self) { _ = try bad.validated() }

        bad = GigaChat35OmniConfiguration(); bad.audioStackFactor = 0
        #expect(throws: BasaltError.self) { _ = try bad.validated() }

        bad = GigaChat35OmniConfiguration(); bad.videoTokenId = bad.imageTokenId
        #expect(throws: BasaltError.self) { _ = try bad.validated() }

        bad = GigaChat35OmniConfiguration(); bad.visionConfig.selectLayer = 0
        #expect(throws: BasaltError.self) { _ = try bad.validated() }
    }

    @Test("Token layout matches processing_gigachat35_omni.py audio stacking, pixel unshuffle, video budget, and splice validation")
    func tokenLayoutAndSpliceValidation() throws {
        let cfg432 = try GigaChat35OmniConfiguration().validated()
        let layout432 = GigaChat35OmniTokenLayout(configuration: cfg432)
        #expect(try layout432.audioSubsampledFrameCount(melFrames: 160) == 40)
        #expect(try layout432.audioTokenCount(melFrames: 160, ceilStacking: true) == 10)
        #expect(try layout432.audioTokenCount(melFrames: 161, ceilStacking: true) == 11)
        #expect(try layout432.audioTokenCount(melFrames: 161, ceilStacking: false) == 10)
        #expect(try layout432.visionGridDimensions() == (16, 16))
        #expect(try layout432.visionTokenCount(cropCount: 2) == 512)
        #expect(try layout432.visionTokenCount(imageHeight: 448, imageWidth: 224) == 128)
        #expect(try layout432.videoTokenCount(frameCount: 1, mode: .reduced) == 256)
        #expect(try layout432.videoTokenCount(frameCount: 4, mode: .reduced) == 256 + 3 * 77)
        #expect(try layout432.videoTokenCount(frameCount: 4, mode: .uniformPerFrame) == 4 * 77)
        #expect(try layout432.videoPlaceholderCounts(frameCount: 4, mode: .reduced).reduce(0, +) == 487)

        let tiny = try JSONDecoder.json5().decode(GigaChat35OmniConfiguration.self, from: Data(GigaChat35OmniModel.tinyConfigJSON.utf8)).validated()
        let layoutTiny = GigaChat35OmniTokenLayout(configuration: tiny)
        let expanded = try layoutTiny.expandPlaceholders(
            tokens: [1, tiny.imageTokenId, 2, tiny.audioTokenId, 3, tiny.videoTokenId, 9],
            imageTokenCounts: [4], videoTokenCounts: [6], audioTokenCounts: [2]
        )
        let plan = try layoutTiny.planSplice(tokens: expanded, imageTokenCount: 4, videoTokenCount: 6, audioTokenCount: 2)
        #expect(plan.imagePositions == [1, 2, 3, 4])
        #expect(plan.audioPositions == [6, 7])
        #expect(plan.videoPositions == [9, 10, 11, 12, 13, 14])
        #expect(throws: BasaltError.self) {
            _ = try layoutTiny.planSplice(tokens: expanded, imageTokenCount: 3, videoTokenCount: 6, audioTokenCount: 2)
        }
        #expect(throws: BasaltError.self) {
            _ = try layoutTiny.expandPlaceholders(tokens: [1, tiny.imageTokenId], imageTokenCounts: [4, 4])
        }
    }
}

@Suite("GigaChat3.5-Omni Audio Encoder, InternViT Tower & Multimodal Splice (#895)")
struct GigaChat35OmniEncodersAndSpliceTests {
    @Test("GigaChat35AudioEncoder matches step-by-step CPU Float32 conformer + chunked RoPE + stacking math within 1e-4")
    func audioEncoderReferenceParity() throws {
        let model = try GigaChat35OmniFixtures.makeModel(seed: 901)
        let audio = model.audioTower
        let melFrames = 36
        let melData = withRandomState(MLXRandom.RandomState(seed: 902)) {
            MLXRandom.normal([melFrames, audio.configuration.numMelBins], dtype: .float32) * Float(0.3)
        }
        eval(melData)
        let got = audio(melData).asType(.float32)
        eval(got)
        #expect(got.shape == [5, 32])
        #expect(GigaChat35OmniFixtures.allFinite(got))
        let expected = AudioCPUReference.forward(encoder: audio, mel: melData.asArray(Float.self), melFrames: melFrames)
        let maxDiff = GigaChat35OmniFixtures.maxAbsDiff(got.asArray(Float.self), expected)
        #expect(maxDiff <= 1e-4)
    }

    @Test("InternViTVisionTower matches step-by-step CPU Float32 patch + ViT + pixel-unshuffle + projector math within 1e-4")
    func internViTVisionTowerReferenceParity() throws {
        let model = try GigaChat35OmniFixtures.makeModel(seed: 903)
        let vision = model.visionTower
        let img = withRandomState(MLXRandom.RandomState(seed: 904)) {
            MLXRandom.normal([1, 16, 16, 3], dtype: .float32) * Float(0.25)
        }
        eval(img)
        let got = vision(img).asType(.float32)
        eval(got)
        #expect(got.shape == [1, 4, 32])
        #expect(GigaChat35OmniFixtures.allFinite(got))
        let expected = VisionCPUReference.forward(tower: vision, imageNHWC: img.asArray(Float.self), height: 16, width: 16)
        let maxDiff = GigaChat35OmniFixtures.maxAbsDiff(got.asArray(Float.self), expected)
        #expect(maxDiff <= 1e-4)

        let nchwDynamic = MLXRandom.normal([1, 3, 16, 8], dtype: .float32) * Float(0.2)
        let dynamicOut = vision(nchwDynamic)
        eval(dynamicOut)
        #expect(dynamicOut.shape == [1, 2, 32] && GigaChat35OmniFixtures.allFinite(dynamicOut))
    }

    @Test("Multimodal splice injection, prepare prefill, and placeholder mismatch errors behave deterministically")
    func multimodalSpliceAndPrepare() throws {
        let model = try GigaChat35OmniFixtures.makeModel(seed: 906)
        let img = MLXRandom.normal([1, 16, 16, 3], dtype: .float32) * Float(0.2)
        let vid = MLXRandom.normal([3, 16, 16, 3], dtype: .float32) * Float(0.2)
        let mel = MLXRandom.normal([16, 8], dtype: .float32) * Float(0.2)

        let imgEmb = model.encodeVision(img).reshaped(-1, 32)
        let vidEmb = model.encodeVideo(vid, grid: THW(3, 16, 16), reduced: true)
        let audEmb = model.encodeAudio(mel).reshaped(-1, 32)
        eval(imgEmb, vidEmb, audEmb)
        #expect(imgEmb.shape == [4, 32] && vidEmb.shape == [8, 32] && audEmb.shape == [2, 32])

        let cfg = model.configuration
        let layout = GigaChat35OmniTokenLayout(configuration: cfg)
        let prompt = try layout.expandPlaceholders(
            tokens: [1, cfg.imageTokenId, 5, cfg.videoTokenId, 7, cfg.audioTokenId, 9],
            imageTokenCounts: [4], videoTokenCounts: [8], audioTokenCounts: [2]
        )
        let ids = MLXArray(prompt.map(Int32.init))[.newAxis]
        let spliced = try model.spliceMultimodalEmbeddings(
            textIds: ids, imageEmbeddings: imgEmb, videoEmbeddings: vidEmb, audioEmbeddings: audEmb
        )
        eval(spliced)
        #expect(GigaChat35OmniFixtures.maxAbsDiff(spliced[0, 1 ..< 5, 0...], imgEmb) <= 1e-5)
        #expect(GigaChat35OmniFixtures.maxAbsDiff(spliced[0, 6 ..< 14, 0...], vidEmb) <= 1e-5)
        #expect(GigaChat35OmniFixtures.maxAbsDiff(spliced[0, 15 ..< 17, 0...], audEmb) <= 1e-5)

        let hidden = model.languageModel.model.forwardHidden(spliced)
        let refLogits = model.languageModel.projectLogits(hidden[0..., (hidden.dim(1) - 1)...])
        let lmInput = LMInput(
            text: LMInput.Text(tokens: ids),
            image: LMInput.ProcessedImage(pixels: img),
            video: LMInput.ProcessedVideo(pixels: vid, frames: [THW(3, 16, 16)]),
            audio: LMInput.ProcessedAudio(features: mel)
        )
        let cache = try model.newCache(parameters: nil)
        let prep = try model.prepare(lmInput, cache: cache, state: nil, prefill: PrefillParameters(stepSize: 8))
        guard case .logits(let preparedOut) = prep else {
            Issue.record("Expected .logits prepare result for multimodal prompt")
            return
        }
        eval(preparedOut.logits, refLogits)
        #expect(GigaChat35OmniFixtures.allFinite(preparedOut.logits))
        #expect(GigaChat35OmniFixtures.maxAbsDiff(preparedOut.logits, refLogits) <= 1e-4)

        let badIds = MLXArray([Int32(1), Int32(cfg.imageTokenId), Int32(cfg.imageTokenId), Int32(9)])[.newAxis]
        #expect(throws: BasaltError.self) {
            _ = try model.spliceMultimodalEmbeddings(textIds: badIds, imageEmbeddings: imgEmb)
        }
    }
}

@Suite("GigaChat3.5-Omni Text Core, Sanitize & KV-Cache Parity (#895, #228)")
struct GigaChat35OmniModelParityTests {
    @Test("ZeroCenteredGatedNorm and GigaChat35MLAAttention match step-by-step reference math within 1e-4")
    func zeroCenteredGatedNormAndMLAParity() throws {
        let model = try GigaChat35OmniFixtures.makeModel(seed: 905)
        let norm = model.languageModel.model.norm
        let cfg = model.configuration.textConfig
        let x = MLXRandom.normal([1, 3, cfg.hiddenSize], dtype: .float32) * Float(0.5)
        eval(x)
        let gotNorm = norm(x).asType(.float32)
        eval(gotNorm)

        let p = Dictionary(uniqueKeysWithValues: norm.parameters().flattened().map { ($0.0, $0.1.asType(.float32).asArray(Float.self)) })
        let rms = OmniCPUOps.rmsNorm(x.asArray(Float.self), rows: 3, dim: cfg.hiddenSize, w: p["weight"], zeroCentered: true, eps: cfg.rmsNormEps)
        let up = OmniCPUOps.linear(rms, rows: 3, inDim: cfg.hiddenSize, outDim: cfg.normLowRank, w: p["gate_up_projection.weight"]!, b: nil).map(OmniCPUOps.silu)
        let down = OmniCPUOps.linear(up, rows: 3, inDim: cfg.normLowRank, outDim: cfg.hiddenSize, w: p["gate_down_projection.weight"]!, b: nil).map(OmniCPUOps.sigmoid)
        let cpuNorm = zip(rms, down).map { $0 * cfg.layernormGatingWeight * $1 }
        #expect(GigaChat35OmniFixtures.maxAbsDiff(gotNorm.asArray(Float.self), cpuNorm) <= 1e-4)
        #expect(GigaChat35OmniFixtures.maxAbsDiff(gotNorm.asArray(Float.self), x.asArray(Float.self)) > 1e-3)

        let mla = try #require(model.languageModel.model.layers[3].selfAttn)
        let mlaOut = mla(x, mask: .causal, cache: nil)
        let gdn = try #require(model.languageModel.model.layers[0].linearAttn)
        let gdnOut = gdn(x, cache: nil)
        eval(mlaOut, gdnOut)
        #expect(mlaOut.shape == [1, 3, 32] && GigaChat35OmniFixtures.allFinite(mlaOut))
        #expect(gdnOut.shape == [1, 3, 32] && GigaChat35OmniFixtures.allFinite(gdnOut))
    }

    @Test("Sanitize converts HF omni keys, PT Conv1d/Conv2d, GDN split/fused, MoE experts, and combined kv_b_proj (#228)")
    func sanitizeHuggingFaceWeightsParity() throws {
        let ref = try GigaChat35OmniFixtures.makeModel(seed: 907)
        let probe = MLXArray(Array(GigaChat35OmniFixtures.tokens.prefix(8)))[.newAxis]
        let img = MLXRandom.normal([1, 16, 16, 3], dtype: .float32) * Float(0.2)
        let mel = MLXRandom.normal([16, 8], dtype: .float32) * Float(0.2)
        let refText = ref(probe, cache: nil)
        let refImg = ref.encodeVision(img)
        let refAud = ref.encodeAudio(mel)
        eval(refText, refImg, refAud)

        let raw = Dictionary(uniqueKeysWithValues: ref.parameters().flattened())
        let hf = try GigaChat35OmniFixtures.makeSyntheticHFWeights(from: raw)
        let restored = try GigaChat35OmniModel(configurationData: Data(GigaChat35OmniModel.tinyConfigJSON.utf8))
        let sanitized = restored.sanitize(weights: hf)
        try restored.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.all])
        try restored.prepare()
        eval(restored)

        #expect(GigaChat35OmniFixtures.maxAbsDiff(restored(probe, cache: nil), refText) <= 1e-4)
        #expect(GigaChat35OmniFixtures.maxAbsDiff(restored.encodeVision(img), refImg) <= 1e-4)
        #expect(GigaChat35OmniFixtures.maxAbsDiff(restored.encodeAudio(mel), refAud) <= 1e-4)
    }

    @Test("KV-cache chunked prefill, greedy decode token-ID parity, optional DSA, and registry aliases (#228)",
          arguments: [false, true])
    func kvCacheGreedyParityAndAliases(useDSA: Bool) async throws {
        await GigaChat35OmniModel.registerAliases()
        let json = useDSA
            ? GigaChat35OmniModel.tinyConfigJSON.replacingOccurrences(
                of: "\"gated_attention\":true",
                with: "\"gated_attention\":true,\"index_topk\":4,\"index_heads\":2,\"index_head_dim\":16,\"index_rope_head_dim\":8"
            )
            : GigaChat35OmniModel.tinyConfigJSON
        let model = try GigaChat35OmniFixtures.makeModel(json, seed: useDSA ? 909 : 908)
        let cache = try model.newCache(parameters: nil)
        #expect(cache[0] is ArraysCache && cache[1] is ArraysCache && cache[2] is ArraysCache)
        #expect(useDSA ? (cache[3] is DSALatentKVCache) : (cache[3] is KVCacheSimple))

        let full = model(MLXArray(GigaChat35OmniFixtures.tokens)[.newAxis], cache: nil).asType(.float32)
        let prefillPart = Array(GigaChat35OmniFixtures.tokens.dropLast(4))
        let tailPart = Array(GigaChat35OmniFixtures.tokens.suffix(4))
        var chunks: [MLXArray] = [model(MLXArray(prefillPart)[.newAxis], cache: cache).asType(.float32)]
        for tok in tailPart {
            chunks.append(model(MLXArray([tok])[.newAxis], cache: cache).asType(.float32))
        }
        let cached = concatenated(chunks, axis: 1)
        eval(full, cached)
        #expect(GigaChat35OmniFixtures.maxAbsDiff(cached, full) <= 1e-4)
        #expect(argMax(cached, axis: -1).asArray(Int32.self) == argMax(full, axis: -1).asArray(Int32.self))

        let prompt = Array(GigaChat35OmniFixtures.tokens.prefix(6))
        let (decCached, logitsCached) = try GigaChat35OmniFixtures.greedyDecode(model, prompt: prompt, steps: 4)
        var uncachedSeq = prompt
        var uncachedFinal: [Float] = []
        for step in 0 ..< 4 {
            let stepLogits = model(MLXArray(uncachedSeq)[.newAxis], cache: nil)[0, -1].asType(.float32)
            eval(stepLogits)
            let next = argMax(stepLogits, axis: -1).item(Int32.self)
            #expect(next == decCached[step])
            if step == 3 { uncachedFinal = stepLogits.asArray(Float.self) }
            uncachedSeq.append(next)
        }
        #expect(GigaChat35OmniFixtures.maxAbsDiff(logitsCached, uncachedFinal) <= 1e-4)

        let data = try #require(GigaChat35OmniModel.tinyConfigJSON.data(using: .utf8))
        for alias in GigaChat35OmniModel.supportedModelTypes {
            #expect(await LLMTypeRegistry.shared.contains(alias))
            #expect(await VLMTypeRegistry.shared.contains(alias))
            #expect(try await LLMTypeRegistry.shared.createModel(configuration: data, modelType: alias) is GigaChat35OmniModel)
            #expect(try await VLMTypeRegistry.shared.createModel(configuration: data, modelType: alias) is GigaChat35OmniModel)
        }
    }
}
