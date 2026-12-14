import Foundation
import MLX
import MLXLMCommon
import MLXNN

struct CohereAsrV2CrossKV {
    let keys: MLXArray
    let values: MLXArray
}

final class CohereAsrV2FeedForward: Module {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(hiddenSize: Int, intermediateSize: Int, bias: Bool) {
        _gateProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: bias)
        _upProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: bias)
        _downProj.wrappedValue = Linear(intermediateSize, hiddenSize, bias: bias)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(silu(gateProj(x)) * upProj(x))
    }
}

struct CohereAsrV2AttentionSpec: Sendable {
    let hiddenSize: Int
    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let bias: Bool
    let outputBias: Bool
    let eps: Float
    let ropeTheta: Float?
}

final class CohereAsrV2Attention: Module {
    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let scale: Float
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm
    let rope: RoPE?

    init(_ spec: CohereAsrV2AttentionSpec) {
        self.heads = spec.heads
        self.kvHeads = spec.kvHeads
        self.headDim = spec.headDim
        self.scale = pow(Float(spec.headDim), -0.5)
        _qProj.wrappedValue = Linear(spec.hiddenSize, spec.heads * spec.headDim, bias: spec.bias)
        _kProj.wrappedValue = Linear(spec.hiddenSize, spec.kvHeads * spec.headDim, bias: spec.bias)
        _vProj.wrappedValue = Linear(spec.hiddenSize, spec.kvHeads * spec.headDim, bias: spec.bias)
        _oProj.wrappedValue = Linear(spec.heads * spec.headDim, spec.hiddenSize, bias: spec.outputBias)
        _qNorm.wrappedValue = RMSNorm(dimensions: spec.headDim, eps: spec.eps)
        _kNorm.wrappedValue = RMSNorm(dimensions: spec.headDim, eps: spec.eps)
        self.rope = spec.ropeTheta.map { RoPE(dimensions: spec.headDim, traditional: false, base: $0) }
    }

    func crossKeysValues(_ memory: MLXArray) -> CohereAsrV2CrossKV {
        let (b, s) = (memory.dim(0), memory.dim(1))
        let k = kNorm(kProj(memory).reshaped(b, s, kvHeads, headDim)).transposed(0, 2, 1, 3)
        let v = vProj(memory).reshaped(b, s, kvHeads, headDim).transposed(0, 2, 1, 3)
        return CohereAsrV2CrossKV(keys: k, values: v)
    }

    func callAsFunction(_ x: MLXArray, cross: CohereAsrV2CrossKV) -> MLXArray {
        let (b, t) = (x.dim(0), x.dim(1))
        let q = qNorm(qProj(x).reshaped(b, t, heads, headDim)).transposed(0, 2, 1, 3)
        let out = MLXFast.scaledDotProductAttention(queries: q, keys: cross.keys, values: cross.values, scale: scale, mask: .none)
        return oProj(out.transposed(0, 2, 1, 3).reshaped(b, t, -1))
    }

    func callAsFunction(_ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?) -> MLXArray {
        let (b, t) = (x.dim(0), x.dim(1))
        var q = qNorm(qProj(x).reshaped(b, t, heads, headDim)).transposed(0, 2, 1, 3)
        var k = kNorm(kProj(x).reshaped(b, t, kvHeads, headDim)).transposed(0, 2, 1, 3)
        let v = vProj(x).reshaped(b, t, kvHeads, headDim).transposed(0, 2, 1, 3)
        if let rope {
            let offset = cache?.offset ?? 0
            q = rope(q, offset: offset)
            k = rope(k, offset: offset)
        }
        let out = cache == nil
            ? MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: mask)
            : attentionWithCacheUpdate(queries: q, keys: k, values: v, cache: cache, scale: scale, mask: mask)
        return oProj(out.transposed(0, 2, 1, 3).reshaped(b, t, -1))
    }
}

final class CohereAsrV2Convolution: Module {
    @ModuleInfo(key: "pointwise_conv1") var pointwise1: Conv1d
    @ModuleInfo(key: "depthwise_conv") var depthwise: Conv1d
    @ModuleInfo(key: "norm") var norm: BatchNorm
    @ModuleInfo(key: "pointwise_conv2") var pointwise2: Conv1d

    init(_ config: CohereAsrV2Configuration.Encoder) {
        let d = config.hiddenSize
        let k = config.convKernelSize
        let bias = config.convolutionBias
        _pointwise1.wrappedValue = Conv1d(inputChannels: d, outputChannels: 2 * d, kernelSize: 1, bias: bias)
        _depthwise.wrappedValue = Conv1d(inputChannels: d, outputChannels: d, kernelSize: k, padding: k / 2, groups: d, bias: bias)
        _norm.wrappedValue = BatchNorm(featureCount: d, eps: 1e-5)
        _pointwise2.wrappedValue = Conv1d(inputChannels: d, outputChannels: d, kernelSize: 1, bias: bias)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        pointwise2(silu(norm(depthwise(glu(pointwise1(x), axis: -1)))))
    }
}

final class CohereAsrV2Subsampler: Module {
    @ModuleInfo(key: "layers") var layers: [Module]
    @ModuleInfo(key: "linear") var linear: Linear

    init(_ config: CohereAsrV2Configuration.Encoder) {
        let k = config.subsamplingConvKernelSize
        let s = config.subsamplingConvStride
        let c = config.subsamplingConvChannels
        let pad = k / 2
        var modules: [Module] = [Conv2d(inputChannels: 1, outputChannels: c, kernelSize: IntOrPair(k), stride: IntOrPair(s), padding: IntOrPair(pad)), SiLU()]
        for _ in 1 ..< config.subsamplingStages {
            modules += [
                Conv2d(inputChannels: c, outputChannels: c, kernelSize: IntOrPair(k), stride: IntOrPair(s), padding: IntOrPair(pad), groups: c),
                Conv2d(inputChannels: c, outputChannels: c, kernelSize: IntOrPair(1)),
                SiLU(),
            ]
        }
        let frequencies = (0 ..< config.subsamplingStages).reduce(config.numMelBins) { size, _ in
            (size + 2 * pad - k) / s + 1
        }
        _layers.wrappedValue = modules
        _linear.wrappedValue = Linear(c * frequencies, config.hiddenSize)
    }

    func callAsFunction(_ mel: MLXArray) -> MLXArray {
        var x = mel.expandedDimensions(axis: -1)
        for case let layer as any UnaryLayer in layers {
            x = layer(x)
        }
        return linear(x.transposed(0, 1, 3, 2).reshaped(x.dim(0), x.dim(1), -1))
    }
}

final class CohereAsrV2EncoderLayer: Module {
    let ffScale: Float
    @ModuleInfo(key: "norm_feed_forward1") var normFF1: RMSNorm
    @ModuleInfo(key: "feed_forward1") var ff1: CohereAsrV2FeedForward
    @ModuleInfo(key: "norm_self_att") var normAttn: RMSNorm
    @ModuleInfo(key: "self_attn") var selfAttn: CohereAsrV2Attention
    @ModuleInfo(key: "norm_conv") var normConv: RMSNorm
    @ModuleInfo(key: "conv") var conv: CohereAsrV2Convolution
    @ModuleInfo(key: "norm_feed_forward2") var normFF2: RMSNorm
    @ModuleInfo(key: "feed_forward2") var ff2: CohereAsrV2FeedForward

    init(_ config: CohereAsrV2Configuration.Encoder) {
        let d = config.hiddenSize
        ffScale = config.feedForwardResidualScale
        _normFF1.wrappedValue = RMSNorm(dimensions: d, eps: config.rmsNormEps)
        _ff1.wrappedValue = CohereAsrV2FeedForward(hiddenSize: d, intermediateSize: config.intermediateSize, bias: config.mlpBias)
        _normAttn.wrappedValue = RMSNorm(dimensions: d, eps: config.rmsNormEps)
        _selfAttn.wrappedValue = CohereAsrV2Attention(CohereAsrV2AttentionSpec(
            hiddenSize: d, heads: config.numAttentionHeads, kvHeads: config.numAttentionHeads, headDim: config.headDim,
            bias: config.attentionBias, outputBias: config.attentionOutputBias, eps: config.rmsNormEps, ropeTheta: config.ropeTheta))
        _normConv.wrappedValue = RMSNorm(dimensions: d, eps: config.rmsNormEps)
        _conv.wrappedValue = CohereAsrV2Convolution(config)
        _normFF2.wrappedValue = RMSNorm(dimensions: d, eps: config.rmsNormEps)
        _ff2.wrappedValue = CohereAsrV2FeedForward(hiddenSize: d, intermediateSize: config.intermediateSize, bias: config.mlpBias)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = x + ffScale * ff1(normFF1(x))
        h = h + selfAttn(normAttn(h), mask: .none, cache: nil)
        h = h + conv(normConv(h))
        return h + ffScale * ff2(normFF2(h))
    }
}

final class CohereAsrV2Encoder: Module {
    @ModuleInfo(key: "subsampler") var subsampler: CohereAsrV2Subsampler
    @ModuleInfo(key: "layers") var layers: [CohereAsrV2EncoderLayer]
    @ModuleInfo(key: "out_norm") var outNorm: RMSNorm

    init(_ config: CohereAsrV2Configuration.Encoder) {
        _subsampler.wrappedValue = CohereAsrV2Subsampler(config)
        _layers.wrappedValue = (0 ..< config.numHiddenLayers).map { _ in CohereAsrV2EncoderLayer(config) }
        _outNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
    }

    var inputDType: DType {
        (subsampler.layers.first as? Conv2d)?.weight.dtype ?? .float32
    }

    func callAsFunction(_ mel: MLXArray) -> MLXArray {
        var x = subsampler(mel.asType(inputDType))
        for layer in layers {
            x = layer(x)
        }
        return outNorm(x)
    }
}

final class CohereAsrV2DecoderLayer: Module {
    @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm
    @ModuleInfo(key: "self_attn") var selfAttn: CohereAsrV2Attention
    @ModuleInfo(key: "post_attention_layernorm") var crossNorm: RMSNorm
    @ModuleInfo(key: "encoder_attn") var encoderAttn: CohereAsrV2Attention
    @ModuleInfo(key: "final_layernorm") var finalNorm: RMSNorm
    @ModuleInfo(key: "mlp") var mlp: CohereAsrV2FeedForward

    init(_ config: CohereAsrV2Configuration.Decoder) {
        let d = config.hiddenSize
        _inputNorm.wrappedValue = RMSNorm(dimensions: d, eps: config.rmsNormEps)
        _selfAttn.wrappedValue = CohereAsrV2Attention(CohereAsrV2AttentionSpec(
            hiddenSize: d, heads: config.numAttentionHeads, kvHeads: config.numKeyValueHeads, headDim: config.headDim,
            bias: config.attentionBias, outputBias: config.attentionBias, eps: config.rmsNormEps, ropeTheta: config.ropeTheta))
        _crossNorm.wrappedValue = RMSNorm(dimensions: d, eps: config.rmsNormEps)
        _encoderAttn.wrappedValue = CohereAsrV2Attention(CohereAsrV2AttentionSpec(
            hiddenSize: d, heads: config.numAttentionHeads, kvHeads: config.numAttentionHeads, headDim: config.headDim,
            bias: config.attentionBias, outputBias: config.attentionBias, eps: config.rmsNormEps, ropeTheta: nil))
        _finalNorm.wrappedValue = RMSNorm(dimensions: d, eps: config.rmsNormEps)
        _mlp.wrappedValue = CohereAsrV2FeedForward(hiddenSize: d, intermediateSize: config.intermediateSize, bias: config.mlpBias)
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?, cross: CohereAsrV2CrossKV?
    ) -> MLXArray {
        var h = x + selfAttn(inputNorm(x), mask: mask, cache: cache)
        if let cross {
            h = h + encoderAttn(crossNorm(h), cross: cross)
        }
        return h + mlp(finalNorm(h))
    }
}

final class CohereAsrV2Decoder: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [CohereAsrV2DecoderLayer]
    @ModuleInfo(key: "norm") var norm: RMSNorm
    @ModuleInfo(key: "proj") var proj: Linear

    init(_ config: CohereAsrV2Configuration.Decoder, encoderHiddenSize: Int) {
        _embedTokens.wrappedValue = Embedding(embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
        _layers.wrappedValue = (0 ..< config.numHiddenLayers).map { _ in CohereAsrV2DecoderLayer(config) }
        _norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        _proj.wrappedValue = Linear(config.encoderHiddenSize ?? encoderHiddenSize, config.hiddenSize, bias: false)
    }

    func crossKeysValues(_ encoded: MLXArray) -> [CohereAsrV2CrossKV] {
        let memory = proj(encoded)
        return layers.map { $0.encoderAttn.crossKeysValues(memory) }
    }

    func callAsFunction(_ tokens: MLXArray, cross: [CohereAsrV2CrossKV]?, cache: [KVCache]?) -> MLXArray {
        var x = embedTokens(tokens)
        let mask: MLXFast.ScaledDotProductAttentionMaskMode = tokens.dim(1) > 1 ? .causal : .none
        for (index, layer) in layers.enumerated() {
            x = layer(x, mask: mask, cache: cache?[index], cross: cross?[index])
        }
        return norm(x)
    }
}
