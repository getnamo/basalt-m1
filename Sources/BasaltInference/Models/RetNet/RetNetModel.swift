import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

public struct RetNetConfiguration: Decodable, Sendable {
    public let vocabSize: Int
    public let hiddenSize: Int
    public let numHiddenLayers: Int
    public let numHeads: Int
    public let keyDim: Int
    public let valueDim: Int
    public let intermediateSize: Int
    public let normEps: Float
    public let tieWordEmbeddings: Bool

    public var headKDim: Int { keyDim / numHeads }
    public var headVDim: Int { valueDim / numHeads }

    static let maxWidth = 1 << 17

    enum CodingKeys: String, CodingKey {
        case vocabSize = "vocab_size", hiddenSize = "hidden_size", numHiddenLayers = "num_hidden_layers"
        case numHeads = "num_heads", numKVHeads = "num_kv_heads", expandK = "expand_k", expandV = "expand_v"
        case hiddenRatio = "hidden_ratio", intermediateSize = "intermediate_size"
        case normEps = "norm_eps", rmsNormEps = "rms_norm_eps", tieWordEmbeddings = "tie_word_embeddings"
        case hiddenAct = "hidden_act", useOutputGate = "use_output_gate", useShortConv = "use_short_conv"
        case featureMap = "feature_map", elementwiseAffine = "elementwise_affine", attn
        case attnresBlockSize = "attnres_block_size"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        vocabSize = try c.decode(Int.self, forKey: .vocabSize)
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 2048
        numHiddenLayers = try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? 24
        numHeads = try c.decodeIfPresent(Int.self, forKey: .numHeads) ?? 8
        (keyDim, valueDim, intermediateSize) = try Self.widths(c, hiddenSize: hiddenSize)
        normEps = try c.decodeIfPresent(Float.self, forKey: .normEps) ?? c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-6
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false
        try validate(in: c)
        try Self.refuseUnsupported(c, numHeads: numHeads)
    }

    private static func widths(_ c: KeyedDecodingContainer<CodingKeys>, hiddenSize: Int) throws -> (Int, Int, Int) {
        let expandK = try c.decodeIfPresent(Double.self, forKey: .expandK) ?? 1
        let expandV = try c.decodeIfPresent(Double.self, forKey: .expandV) ?? 2
        let ratio = try c.contains(.hiddenRatio) ? (c.decodeIfPresent(Double.self, forKey: .hiddenRatio) ?? 4) : 2
        let scaled = [expandK, expandV, ratio].map { Double(hiddenSize) * $0 }
        let inRange = (1 ... maxWidth).contains(hiddenSize) && scaled.allSatisfy { $0.isFinite && $0 >= 1 && $0 <= Double(maxWidth) }
        guard inRange, scaled[0] == scaled[0].rounded(), scaled[1] == scaled[1].rounded() else {
            throw DecodingError.dataCorruptedError(
                forKey: .expandK, in: c,
                debugDescription: "retnet requires hidden_size in 1...\(maxWidth) and integral hidden_size * expand_k, hidden_size * expand_v within it")
        }
        let width = Int(scaled[2] * 2 / 3)
        let intermediate = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 256 * ((width + 255) / 256)
        return (Int(scaled[0]), Int(scaled[1]), intermediate)
    }

    private func validate(in c: KeyedDecodingContainer<CodingKeys>) throws {
        let headsValid = numHeads >= 1 && keyDim.isMultiple(of: numHeads) && valueDim.isMultiple(of: numHeads)
            && (keyDim / numHeads).isMultiple(of: 2)
        let checks: [(Bool, CodingKeys, String)] = [
            (vocabSize >= 1, .vocabSize, "retnet requires vocab_size >= 1"),
            (numHiddenLayers >= 1, .numHiddenLayers, "retnet requires num_hidden_layers >= 1"),
            (headsValid, .numHeads, "retnet requires num_heads >= 1 splitting the key and value widths, with an even head_k_dim"),
            (intermediateSize >= 1, .intermediateSize, "retnet requires intermediate_size >= 1"),
            (normEps > 0, .normEps, "retnet requires norm_eps > 0"),
        ]
        for (valid, key, message) in checks where !valid {
            throw DecodingError.dataCorruptedError(forKey: key, in: c, debugDescription: message)
        }
    }

    private static func refuseUnsupported(_ c: KeyedDecodingContainer<CodingKeys>, numHeads: Int) throws {
        let kvHeads = try c.decodeIfPresent(Int.self, forKey: .numKVHeads) ?? numHeads
        let activation = try c.decodeIfPresent(String.self, forKey: .hiddenAct) ?? "swish"
        let outputGate = try c.decodeIfPresent(Bool.self, forKey: .useOutputGate) ?? true
        let shortConv = try c.decodeIfPresent(Bool.self, forKey: .useShortConv) ?? false
        let affine = try c.decodeIfPresent(Bool.self, forKey: .elementwiseAffine) ?? true
        let featureMap = try c.decodeIfPresent(String.self, forKey: .featureMap)
        let hybridAttention = try c.contains(.attn) && !c.decodeNil(forKey: .attn)
        let attnres = try c.contains(.attnresBlockSize) && !c.decodeNil(forKey: .attnresBlockSize)
        let refusals: [(Bool, CodingKeys, String)] = [
            (kvHeads != numHeads, .numKVHeads, "retnet with grouped key/value heads (num_kv_heads) is not supported"),
            (activation != "swish", .hiddenAct, "retnet supports only hidden_act swish"),
            (!outputGate, .useOutputGate, "retnet without the output gate is not supported"),
            (shortConv, .useShortConv, "retnet with use_short_conv is not supported"),
            (!affine, .elementwiseAffine, "retnet without elementwise_affine norms is not supported"),
            (featureMap != nil, .featureMap, "retnet with a feature_map is not supported"),
            (hybridAttention, .attn, "retnet with interleaved softmax attention layers (attn) is not supported"),
            (attnres, .attnresBlockSize, "retnet with attention residuals (attnres_block_size) is not supported"),
        ]
        for (refused, key, message) in refusals where refused {
            throw DecodingError.dataCorruptedError(forKey: key, in: c, debugDescription: message)
        }
    }
}

enum RetNetOps {
    static let chunkSize = 64

    static func logDecay(heads: Int) -> MLXArray {
        MLXArray((0 ..< heads).map { Float(Foundation.log1p(-Foundation.pow(2.0, -5.0 - Double($0)))) })
    }

    static func retention(q: MLXArray, k: MLXArray, v: MLXArray, state: MLXArray?, logDecay: MLXArray) -> (output: MLXArray, state: MLXArray) {
        let (b, h, l) = (q.dim(0), q.dim(1), q.dim(2))
        let initial = state ?? MLXArray.zeros([b, h, q.dim(3), v.dim(3)], dtype: .float32)
        guard l > 0 else { return (MLXArray.zeros([b, h, 0, v.dim(3)], dtype: .float32), initial) }
        if l == 1 { return step(q: q, k: k, v: v, state: initial, logDecay: logDecay) }
        var outputs: [MLXArray] = []
        var carried = initial
        for start in stride(from: 0, to: l, by: chunkSize) {
            let end = min(start + chunkSize, l)
            let piece = chunk(
                q: q[0..., 0..., start ..< end], k: k[0..., 0..., start ..< end], v: v[0..., 0..., start ..< end],
                state: carried, logDecay: logDecay)
            outputs.append(piece.output)
            carried = piece.state
        }
        return (outputs.count == 1 ? outputs[0] : concatenated(outputs, axis: 2), carried)
    }

    static func step(q: MLXArray, k: MLXArray, v: MLXArray, state: MLXArray, logDecay: MLXArray) -> (output: MLXArray, state: MLXArray) {
        let next = state * exp(logDecay).reshaped(1, -1, 1, 1) + matmul(k.swappedAxes(-1, -2), v)
        return (matmul(q, next), next)
    }

    static func chunk(q: MLXArray, k: MLXArray, v: MLXArray, state: MLXArray, logDecay: MLXArray) -> (output: MLXArray, state: MLXArray) {
        let l = q.dim(2)
        let decay = logDecay.reshaped(1, -1, 1, 1)
        let position = MLXArray((0 ..< l).map { Float($0) })
        let distance = position.reshaped(l, 1) - position.reshaped(1, l)
        let mask = which(distance .>= Float(0), exp(decay * MLX.maximum(distance, MLXArray(Float(0)))), MLXArray(Float(0)))
        let intra = matmul(matmul(q, k.swappedAxes(-1, -2)) * mask, v)
        let inter = matmul(q * exp(decay * (position + 1).reshaped(1, 1, l, 1)), state)
        let keyWeight = exp(decay * (Float(l - 1) - position).reshaped(1, 1, l, 1))
        let next = state * exp(decay * Float(l)) + matmul((k * keyWeight).swappedAxes(-1, -2), v)
        return (intra + inter, next)
    }
}

final class RetNetRetention: Module {
    let numHeads: Int
    let headKDim: Int
    let headVDim: Int
    let scale: Float
    let rope: RoPE

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "g_proj") var gProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "g_norm_swish_gate") var gNorm: RMSNorm

    init(_ config: RetNetConfiguration) {
        (numHeads, headKDim, headVDim) = (config.numHeads, config.headKDim, config.headVDim)
        scale = 1 / Float(config.headKDim).squareRoot()
        rope = RoPE(dimensions: config.headKDim, traditional: false, base: 10_000)
        let c = config.hiddenSize
        _qProj.wrappedValue = Linear(c, config.keyDim, bias: false)
        _kProj.wrappedValue = Linear(c, config.keyDim, bias: false)
        _vProj.wrappedValue = Linear(c, config.valueDim, bias: false)
        _gProj.wrappedValue = Linear(c, config.valueDim, bias: false)
        _oProj.wrappedValue = Linear(config.valueDim, c, bias: false)
        _gNorm.wrappedValue = RMSNorm(dimensions: config.headVDim, eps: config.normEps)
    }

    func callAsFunction(_ x: MLXArray, cache: RWKV7LayerCache?) -> MLXArray {
        let (b, l) = (x.dim(0), x.dim(1))
        let offset = cache?.offset ?? 0
        let q = rope(heads(qProj(x), headKDim), offset: offset) * scale
        let k = rope(heads(kProj(x), headKDim), offset: offset)
        let (o, state) = RetNetOps.retention(
            q: q, k: k, v: heads(vProj(x), headVDim), state: cache?.stateMatrix, logDecay: RetNetOps.logDecay(heads: numHeads))
        cache?.stateMatrix = state
        cache?.advance(by: l)
        let g = gProj(x).reshaped(b, l, numHeads, headVDim).asType(.float32)
        let normed = MLXFast.rmsNorm(o.transposed(0, 2, 1, 3), weight: gNorm.weight.asType(.float32), eps: gNorm.eps)
        return oProj((normed * silu(g)).reshaped(b, l, numHeads * headVDim).asType(x.dtype))
    }

    private func heads(_ x: MLXArray, _ dim: Int) -> MLXArray {
        x.reshaped(x.dim(0), x.dim(1), numHeads, dim).transposed(0, 2, 1, 3).asType(.float32)
    }
}

final class RetNetBlock: Module {
    @ModuleInfo(key: "attn_norm") var attnNorm: RMSNorm
    @ModuleInfo(key: "attn") var attn: RetNetRetention
    @ModuleInfo(key: "mlp_norm") var mlpNorm: RMSNorm
    @ModuleInfo(key: "mlp") var mlp: Mamba3GatedMLP

    init(_ config: RetNetConfiguration) {
        _attnNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.normEps)
        _attn.wrappedValue = RetNetRetention(config)
        _mlpNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.normEps)
        _mlp.wrappedValue = Mamba3GatedMLP(hiddenSize: config.hiddenSize, intermediateSize: config.intermediateSize)
    }

    func callAsFunction(_ x: MLXArray, cache: RWKV7LayerCache?) -> MLXArray {
        let h = x + attn(attnNorm(x), cache: cache)
        return h + mlp(mlpNorm(h))
    }
}

final class RetNetModelInner: Module {
    @ModuleInfo(key: "embeddings") var embeddings: Embedding
    @ModuleInfo(key: "layers") var layers: [RetNetBlock]
    @ModuleInfo(key: "norm") var norm: RMSNorm

    init(_ config: RetNetConfiguration) {
        _embeddings.wrappedValue = Embedding(embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
        _layers.wrappedValue = (0 ..< config.numHiddenLayers).map { _ in RetNetBlock(config) }
        _norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.normEps)
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        var h = embeddings(inputs)
        for (index, layer) in layers.enumerated() {
            h = layer(h, cache: cache.flatMap { index < $0.count ? ($0[index] as? RWKV7LayerCache) : nil })
        }
        return norm(h)
    }
}

public final class RetNetModel: Module, LLMModel {
    public static let modelType = "retnet"
    public let vocabularySize: Int
    public let configuration: RetNetConfiguration
    @ModuleInfo(key: "model") var model: RetNetModelInner
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ config: RetNetConfiguration) {
        (self.configuration, self.vocabularySize) = (config, config.vocabSize)
        _model.wrappedValue = RetNetModelInner(config)
        if !config.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabSize, bias: false)
        }
    }

    public convenience init(configurationData data: Data) throws {
        self.init(try JSONDecoder.json5().decode(RetNetConfiguration.self, from: data))
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let hidden = model(inputs, cache: cache)
        return lmHead.map { $0(hidden) } ?? model.embeddings.asLinear(hidden)
    }

    public var loraLayers: [Module] { model.layers }

    public func newCache(parameters: GenerateParameters?) -> [any KVCache] {
        (0 ..< configuration.numHiddenLayers).map { _ in RWKV7LayerCache() }
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for (key, value) in weights where !(configuration.tieWordEmbeddings && key.hasPrefix("lm_head.")) {
            out[key.replacingOccurrences(of: ".attn.g_norm.", with: ".attn.g_norm_swish_gate.")] = value
        }
        return out
    }
}
