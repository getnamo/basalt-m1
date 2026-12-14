import BasaltCore
import Foundation
import MLX
import MLXNN

package struct LTX25RealConfig: Sendable, Equatable {
    package var numLayers: Int = 48
    package var numAttentionHeads: Int = 32
    package var attentionHeadDim: Int = 128
    package var inChannels: Int = 128
    package var outChannels: Int = 128
    package var crossAttentionDim: Int = 4096
    package var ffBias: Bool = false
    package var audioNumAttentionHeads: Int = 32
    package var audioAttentionHeadDim: Int = 64
    package var audioInChannels: Int = 128
    package var audioOutChannels: Int = 128
    package var audioCrossAttentionDim: Int = 2048
    package var audioFFBias: Bool = true
    package var normEps: Float = 1e-6
    package var ropeTheta: Float = 10_000.0
    package var posEmbedMaxPos: Int = 20
    package var audioPosEmbedMaxPos: Int = 20
    package var timestepScaleMultiplier: Float = 1000.0
    package var vaeScaleFactors: [Int] = [8, 32, 32]
    package var baseHeight: Int = 2048
    package var baseWidth: Int = 2048
    package var gatedAttn: Bool = true
    package var audioGatedAttn: Bool = true
    package var crossAttnMod: Bool = true
    package var audioCrossAttnMod: Bool = true
    package var usePromptAdaLNSingle: Bool = true

    package var videoDim: Int { numAttentionHeads * attentionHeadDim }
    package var audioDim: Int { audioNumAttentionHeads * audioAttentionHeadDim }
    package var videoFFDim: Int { videoDim * 4 }
    package var audioFFDim: Int { audioDim * 4 }

    package static func tiny() -> LTX25RealConfig {
        var c = LTX25RealConfig()
        c.numLayers = 2
        c.numAttentionHeads = 4
        c.attentionHeadDim = 16
        c.inChannels = 16
        c.outChannels = 16
        c.crossAttentionDim = 64
        c.audioNumAttentionHeads = 4
        c.audioAttentionHeadDim = 8
        c.audioInChannels = 16
        c.audioOutChannels = 16
        c.audioCrossAttentionDim = 32
        return c
    }

    package static func load(from directory: URL) throws(BasaltError) -> LTX25RealConfig {
        let candidates = [
            directory.appending(path: "transformer/config.json"),
            directory.appending(component: "config.json"),
        ]
        guard let cfgURL = candidates.first(where: { FileManager.default.fileExists(atPath: $0.path) }) else {
            throw .modelConfigurationInvalid(path: directory.path, reason: "missing LTX-2.5 config.json")
        }
        let data: Data
        do {
            data = try Data(contentsOf: cfgURL.resolvingSymlinksInPath())
        } catch {
            throw .modelConfigurationInvalid(path: cfgURL.path, reason: error.localizedDescription)
        }
        guard let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else {
            throw .modelConfigurationInvalid(path: cfgURL.path, reason: "invalid JSON in LTX-2.5 config.json")
        }
        return parse(json)
    }

    package static func parse(_ json: [String: Any]) -> LTX25RealConfig {
        var c = LTX25RealConfig()
        applyVideoFields(json, into: &c)
        applyAudioFields(json, into: &c)
        applySharedFields(json, into: &c)
        return c
    }

    private static func applyVideoFields(_ json: [String: Any], into c: inout LTX25RealConfig) {
        if let v = intVal(json, "num_layers") { c.numLayers = max(1, v) }
        if let v = intVal(json, "num_attention_heads") { c.numAttentionHeads = max(1, v) }
        if let v = intVal(json, "attention_head_dim") { c.attentionHeadDim = max(4, v) }
        if let v = intVal(json, "in_channels") { c.inChannels = max(4, v) }
        if let v = intVal(json, "out_channels") { c.outChannels = max(4, v) }
        if let v = intVal(json, "cross_attention_dim") { c.crossAttentionDim = max(4, v) }
        if let v = json["ff_bias"] as? Bool { c.ffBias = v }
        if let v = intVal(json, "pos_embed_max_pos") { c.posEmbedMaxPos = max(1, v) }
        if let v = intVal(json, "base_height") { c.baseHeight = max(32, v) }
        if let v = intVal(json, "base_width") { c.baseWidth = max(32, v) }
    }

    private static func applyAudioFields(_ json: [String: Any], into c: inout LTX25RealConfig) {
        if let v = intVal(json, "audio_num_attention_heads") { c.audioNumAttentionHeads = max(1, v) }
        if let v = intVal(json, "audio_attention_head_dim") { c.audioAttentionHeadDim = max(4, v) }
        if let v = intVal(json, "audio_in_channels") { c.audioInChannels = max(4, v) }
        if let v = intVal(json, "audio_out_channels") { c.audioOutChannels = max(4, v) }
        if let v = intVal(json, "audio_cross_attention_dim") { c.audioCrossAttentionDim = max(4, v) }
        if let v = json["audio_ff_bias"] as? Bool { c.audioFFBias = v }
        if let v = intVal(json, "audio_pos_embed_max_pos") { c.audioPosEmbedMaxPos = max(1, v) }
    }

    private static func applySharedFields(_ json: [String: Any], into c: inout LTX25RealConfig) {
        if let v = floatVal(json, "norm_eps"), v > 0 { c.normEps = v }
        if let v = floatVal(json, "rope_theta"), v > 1 { c.ropeTheta = v }
        if let v = floatVal(json, "timestep_scale_multiplier"), v > 0 { c.timestepScaleMultiplier = v }
        if let arr = json["vae_scale_factors"] as? [Int], arr.count == 3 { c.vaeScaleFactors = arr }
        if let v = json["gated_attn"] as? Bool { c.gatedAttn = v }
        if let v = json["audio_gated_attn"] as? Bool { c.audioGatedAttn = v }
        if let v = json["cross_attn_mod"] as? Bool { c.crossAttnMod = v }
        if let v = json["audio_cross_attn_mod"] as? Bool { c.audioCrossAttnMod = v }
        if let v = json["use_prompt_adaln_single"] as? Bool { c.usePromptAdaLNSingle = v }
    }

    private static func intVal(_ dict: [String: Any], _ key: String) -> Int? {
        (dict[key] as? NSNumber)?.intValue
    }

    private static func floatVal(_ dict: [String: Any], _ key: String) -> Float? {
        (dict[key] as? NSNumber)?.floatValue
    }
}

package enum LTX25RoPE {
    package static func sinusoidalTimestep(_ t: MLXArray, dim: Int = 256) -> MLXArray {
        let half = max(1, dim / 2)
        let logPeriod = log(Double(10_000.0))
        var freqs: [Float] = []
        freqs.reserveCapacity(half)
        for i in 0 ..< half {
            freqs.append(Float(exp(-logPeriod * Double(i) / Double(half))))
        }
        let args = t.asType(.float32).reshaped(-1, 1) * MLXArray(freqs).reshaped(1, half)
        return concatenated([MLX.cos(args), MLX.sin(args)], axis: -1)
    }

    package static func video3D(
        frames: Int,
        height: Int,
        width: Int,
        config: LTX25RealConfig
    ) -> (cos: MLXArray, sin: MLXArray) {
        let halfDim = max(1, config.videoDim / 2)
        let perAxis = max(1, halfDim / 3)
        let freqs = logspaceFreqs(count: perAxis, theta: config.ropeTheta)
        let sT = max(1, config.vaeScaleFactors.first ?? 8)
        let sH = max(1, config.vaeScaleFactors.count > 1 ? config.vaeScaleFactors[1] : 32)
        let sW = max(1, config.vaeScaleFactors.last ?? 32)
        let maxT = Float(max(1, config.posEmbedMaxPos)) * 24.0
        let maxH = Float(max(32, config.baseHeight))
        let maxW = Float(max(32, config.baseWidth))
        let total = frames * height * width
        var tCoords = [Float](repeating: 0, count: total)
        var hCoords = [Float](repeating: 0, count: total)
        var wCoords = [Float](repeating: 0, count: total)
        var idx = 0
        for f in 0 ..< frames {
            let fv = 2.0 * (Float(max(0, f * sT - (sT - 1))) / maxT) - 1.0
            for r in 0 ..< height {
                let rv = 2.0 * (Float(r * sH) / maxH) - 1.0
                for c in 0 ..< width {
                    tCoords[idx] = fv
                    hCoords[idx] = rv
                    wCoords[idx] = 2.0 * (Float(c * sW) / maxW) - 1.0
                    idx += 1
                }
            }
        }
        let fArr = MLXArray(freqs).reshaped(1, perAxis)
        let angT = MLXArray(tCoords).reshaped(total, 1) * fArr
        let angH = MLXArray(hCoords).reshaped(total, 1) * fArr
        let angW = MLXArray(wCoords).reshaped(total, 1) * fArr
        var angles = concatenated([angT, angH, angW], axis: -1)
        if angles.dim(-1) < halfDim {
            angles = concatenated([MLXArray.zeros([total, halfDim - angles.dim(-1)], dtype: .float32), angles], axis: -1)
        } else if angles.dim(-1) > halfDim {
            angles = angles[0..., ..<halfDim]
        }
        return (MLX.cos(angles), MLX.sin(angles))
    }

    package static func audio1D(length: Int, dim: Int, theta: Float, maxPos: Int) -> (cos: MLXArray, sin: MLXArray) {
        let halfDim = max(1, dim / 2)
        let freqs = logspaceFreqs(count: halfDim, theta: theta)
        let invScale = Float(max(1, maxPos))
        let pos = (0 ..< max(1, length)).map { 2.0 * (Float($0) / invScale) - 1.0 }
        let angles = MLXArray(pos).reshaped(pos.count, 1) * MLXArray(freqs).reshaped(1, halfDim)
        return (MLX.cos(angles), MLX.sin(angles))
    }

    package static func applySplit(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let h = x.dim(1)
        let l = x.dim(2)
        let d = x.dim(3)
        let half = d / 2
        let xf = x.asType(.float32)
        let x1 = xf[0..., 0..., 0..., ..<half]
        let x2 = xf[0..., 0..., 0..., half...]
        let c = cos.asType(.float32).reshaped(1, l, h, half).transposed(0, 2, 1, 3)
        let s = sin.asType(.float32).reshaped(1, l, h, half).transposed(0, 2, 1, 3)
        return concatenated([x1 * c - x2 * s, x2 * c + x1 * s], axis: -1).asType(x.dtype)
    }

    private static func logspaceFreqs(count: Int, theta: Float) -> [Float] {
        guard count > 1 else { return [1.0] }
        let base = Double(max(2.0, theta))
        let logBase = log(base)
        return (0 ..< count).map { i in
            let expVal = Double(i) / Double(count - 1)
            return Float(exp(logBase * expVal) * Double.pi * 0.5)
        }
    }
}

final class LTX25TimestepEmbedder: Module {
    @ModuleInfo(key: "linear_1") var linear1: Linear
    @ModuleInfo(key: "linear_2") var linear2: Linear

    init(inDim: Int = 256, outDim: Int) {
        self._linear1.wrappedValue = Linear(inDim, outDim, bias: true)
        self._linear2.wrappedValue = Linear(outDim, outDim, bias: true)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        linear2(MLXNN.silu(linear1(x)))
    }
}

final class LTX25TimestepEmbContainer: Module {
    @ModuleInfo(key: "timestep_embedder") var timestepEmbedder: LTX25TimestepEmbedder

    init(outDim: Int) {
        self._timestepEmbedder.wrappedValue = LTX25TimestepEmbedder(inDim: 256, outDim: outDim)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        timestepEmbedder(x)
    }
}

final class LTX25AdaLNSingle: Module {
    @ModuleInfo(key: "emb") var emb: LTX25TimestepEmbContainer
    @ModuleInfo(key: "linear") var linear: Linear

    init(dim: Int, coefficientCount: Int) {
        self._emb.wrappedValue = LTX25TimestepEmbContainer(outDim: dim)
        self._linear.wrappedValue = Linear(dim, dim * coefficientCount, bias: true)
        super.init()
    }

    func callAsFunction(_ sinT: MLXArray) -> (mod: MLXArray, embedded: MLXArray) {
        let embedded = emb(sinT)
        let mod = linear(MLXNN.silu(embedded))
        return (mod, embedded)
    }
}

final class LTX25Attention: Module {
    let heads: Int
    let headDim: Int
    let innerDim: Int
    let scale: Float

    @ModuleInfo(key: "norm_q") var normQ: RMSNorm
    @ModuleInfo(key: "norm_k") var normK: RMSNorm
    @ModuleInfo(key: "to_q") var toQ: Linear
    @ModuleInfo(key: "to_k") var toK: Linear
    @ModuleInfo(key: "to_v") var toV: Linear
    @ModuleInfo(key: "to_out") var toOut: [Linear]
    @ModuleInfo(key: "to_gate_logits") var toGateLogits: Linear?

    init(
        queryDim: Int,
        contextDim: Int,
        heads: Int,
        headDim: Int,
        normEps: Float,
        gated: Bool
    ) {
        let inner = heads * headDim
        self.heads = heads
        self.headDim = headDim
        self.innerDim = inner
        self.scale = 1.0 / Float(headDim).squareRoot()
        self._normQ.wrappedValue = RMSNorm(dimensions: inner, eps: normEps)
        self._normK.wrappedValue = RMSNorm(dimensions: inner, eps: normEps)
        self._toQ.wrappedValue = Linear(queryDim, inner, bias: true)
        self._toK.wrappedValue = Linear(contextDim, inner, bias: true)
        self._toV.wrappedValue = Linear(contextDim, inner, bias: true)
        self._toOut.wrappedValue = [Linear(inner, queryDim, bias: true)]
        self._toGateLogits.wrappedValue = gated ? Linear(queryDim, heads, bias: true) : nil
        super.init()
    }

    func callAsFunction(
        _ hiddenStates: MLXArray,
        context: MLXArray? = nil,
        qRoPE: (cos: MLXArray, sin: MLXArray)? = nil,
        kRoPE: (cos: MLXArray, sin: MLXArray)? = nil
    ) -> MLXArray {
        let kvSrc = context ?? hiddenStates
        let b = hiddenStates.dim(0)
        let qLen = hiddenStates.dim(1)
        let kLen = kvSrc.dim(1)
        var q = normQ(toQ(hiddenStates)).reshaped(b, qLen, heads, headDim).transposed(0, 2, 1, 3)
        var k = normK(toK(kvSrc)).reshaped(b, kLen, heads, headDim).transposed(0, 2, 1, 3)
        let v = toV(kvSrc).reshaped(b, kLen, heads, headDim).transposed(0, 2, 1, 3)
        if let qRoPE { q = LTX25RoPE.applySplit(q, cos: qRoPE.cos, sin: qRoPE.sin) }
        if let kRoPE { k = LTX25RoPE.applySplit(k, cos: kRoPE.cos, sin: kRoPE.sin) }
        var attended = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: .none)
        if let gateProj = toGateLogits {
            let gates = (Float(2.0) * sigmoid(gateProj(hiddenStates).asType(.float32)))
                .asType(attended.dtype)
                .transposed(0, 2, 1)
                .expandedDimensions(axis: -1)
            attended = attended * gates
        }
        return toOut[0](attended.transposed(0, 2, 1, 3).reshaped(b, qLen, innerDim))
    }
}

final class LTX25GELUProj: Module {
    @ModuleInfo(key: "proj") var proj: Linear

    init(inDim: Int, outDim: Int, bias: Bool) {
        self._proj.wrappedValue = Linear(inDim, outDim, bias: bias)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        geluApproximate(proj(x))
    }
}

final class LTX25FeedForward: Module {
    @ModuleInfo(key: "net") var net: [Module]

    init(dim: Int, innerDim: Int, bias: Bool) {
        self._net.wrappedValue = [
            LTX25GELUProj(inDim: dim, outDim: innerDim, bias: bias),
            Identity(),
            Linear(innerDim, dim, bias: bias),
        ]
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard let first = net[0] as? LTX25GELUProj, let second = net[2] as? Linear else { return x }
        return second(first(x))
    }
}
