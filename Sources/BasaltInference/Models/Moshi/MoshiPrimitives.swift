import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct MoshiStepSampling: Sendable, Equatable {
    public var temperature: Float
    public var topK: Int
    public var seed: UInt64

    public static let greedy = MoshiStepSampling(temperature: 0, topK: 0, seed: 0)

    public init(temperature: Float = 0, topK: Int = 0, seed: UInt64 = 0) {
        self.temperature = max(0, temperature)
        self.topK = max(0, topK)
        self.seed = seed
    }

    func sample(_ logits: MLXArray, stepOffset: Int) -> MLXArray {
        if temperature <= 1e-5 {
            return argMax(logits, axis: -1).asType(.int32)
        }
        var scaled = logits.asType(.float32) / temperature
        if topK > 0 && topK < logits.dim(-1) {
            let sorted = MLX.sorted(scaled, axis: -1)
            let cutoff = sorted[0..., (logits.dim(-1) - topK) ..< (logits.dim(-1) - topK + 1)]
            scaled = which(scaled .>= cutoff, scaled, MLXArray(-Float.infinity))
        }
        return withRandomState(MLXRandom.RandomState(seed: seed &+ UInt64(max(0, stepOffset)))) {
            MLXRandom.categorical(scaled, axis: -1).asType(.int32)
        }
    }
}

final class MoshiSwiGLUMLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(hiddenSize: Int, intermediateSize: Int) {
        self._gateProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: false)
        self._upProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: false)
        self._downProj.wrappedValue = Linear(intermediateSize, hiddenSize, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(silu(gateProj(x)) * upProj(x))
    }
}

final class MoshiAttention: Module {
    let numHeads: Int
    let numKVHeads: Int
    let headDim: Int
    let scale: Float
    let rope: RoPE?
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear

    init(hiddenSize: Int, numHeads: Int, numKVHeads: Int, headDim: Int, ropeTheta: Float?) {
        self.numHeads = numHeads
        self.numKVHeads = numKVHeads
        self.headDim = headDim
        self.scale = 1.0 / Float(headDim).squareRoot()
        self.rope = ropeTheta.map { RoPE(dimensions: headDim, traditional: false, base: $0) }
        self._qProj.wrappedValue = Linear(hiddenSize, numHeads * headDim, bias: false)
        self._kProj.wrappedValue = Linear(hiddenSize, numKVHeads * headDim, bias: false)
        self._vProj.wrappedValue = Linear(hiddenSize, numKVHeads * headDim, bias: false)
        self._oProj.wrappedValue = Linear(numHeads * headDim, hiddenSize, bias: false)
        super.init()
    }

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?
    ) -> MLXArray {
        let b = x.dim(0), l = x.dim(1)
        var q = qProj(x).reshaped(b, l, numHeads, headDim).transposed(0, 2, 1, 3)
        var k = kProj(x).reshaped(b, l, numKVHeads, headDim).transposed(0, 2, 1, 3)
        let v = vProj(x).reshaped(b, l, numKVHeads, headDim).transposed(0, 2, 1, 3)
        if let rope {
            let offset = cache?.offset ?? 0
            q = rope(q, offset: offset)
            k = rope(k, offset: offset)
        }
        let out = attend(queries: q, keys: k, values: v, mask: mask, cache: cache)
        return oProj(out.transposed(0, 2, 1, 3).reshaped(b, l, -1))
    }

    private func attend(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?
    ) -> MLXArray {
        guard let cache else {
            return MLXFast.scaledDotProductAttention(queries: queries, keys: keys, values: values, scale: scale, mask: mask)
        }
        if let qcache = cache as? QuantizedKVCacheProtocol {
            let (qk, qv) = qcache.updateQuantized(keys: keys, values: values)
            return quantizedScaledDotProductAttention(
                queries: queries,
                quantizedKeys: qk,
                quantizedValues: qv,
                scale: scale,
                mask: mask,
                groupSize: qcache.groupSize,
                bits: qcache.bits,
                mode: qcache.mode
            )
        }
        if let attnCache = cache as? KVCacheAttentionProtocol {
            return attnCache.updateAndAttend(queries: queries, keys: keys, values: values, scale: scale, mask: mask)
        }
        let (ck, cv) = cache.update(keys: keys, values: values)
        return MLXFast.scaledDotProductAttention(queries: queries, keys: ck, values: cv, scale: scale, mask: mask)
    }
}

final class MoshiTemporalLayer: Module {
    @ModuleInfo(key: "input_layernorm") var inputLayernorm: RMSNorm
    @ModuleInfo(key: "self_attn") var selfAttn: MoshiAttention
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayernorm: RMSNorm
    @ModuleInfo(key: "mlp") var mlp: MoshiSwiGLUMLP

    init(_ config: MoshiConfiguration) {
        self._inputLayernorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._selfAttn.wrappedValue = MoshiAttention(
            hiddenSize: config.hiddenSize,
            numHeads: config.numAttentionHeads,
            numKVHeads: config.numKeyValueHeads,
            headDim: config.headDim,
            ropeTheta: config.ropeTheta
        )
        self._postAttentionLayernorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._mlp.wrappedValue = MoshiSwiGLUMLP(hiddenSize: config.hiddenSize, intermediateSize: config.intermediateSize)
        super.init()
    }

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?
    ) -> MLXArray {
        let h = x + selfAttn(inputLayernorm(x), mask: mask, cache: cache)
        return h + mlp(postAttentionLayernorm(h))
    }
}

final class MoshiDepthStepBlock: Module {
    @ModuleInfo(key: "input_layernorm") var inputLayernorm: RMSNorm
    @ModuleInfo(key: "self_attn") var selfAttn: MoshiAttention
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayernorm: RMSNorm
    @ModuleInfo(key: "mlp") var mlp: MoshiSwiGLUMLP

    init(_ config: MoshiDepformerConfiguration, eps: Float) {
        self._inputLayernorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: eps)
        self._selfAttn.wrappedValue = MoshiAttention(
            hiddenSize: config.hiddenSize,
            numHeads: config.numAttentionHeads,
            numKVHeads: config.numKeyValueHeads,
            headDim: config.headDim,
            ropeTheta: nil
        )
        self._postAttentionLayernorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: eps)
        self._mlp.wrappedValue = MoshiSwiGLUMLP(hiddenSize: config.hiddenSize, intermediateSize: config.intermediateSize)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, cache: KVCache?) -> MLXArray {
        let h = x + selfAttn(inputLayernorm(x), mask: .none, cache: cache)
        return h + mlp(postAttentionLayernorm(h))
    }
}

final class MoshiDepthLayer: Module {
    @ModuleInfo(key: "steps") var steps: [MoshiDepthStepBlock]

    init(_ config: MoshiDepformerConfiguration, numSteps: Int, eps: Float) {
        let count = config.weightsPerStep ? max(1, numSteps) : 1
        self._steps.wrappedValue = (0 ..< count).map { _ in MoshiDepthStepBlock(config, eps: eps) }
        super.init()
    }

    func callAsFunction(_ x: MLXArray, stepIndex: Int, cache: KVCache?) -> MLXArray {
        let block = stepIndex < steps.count ? steps[stepIndex] : steps[0]
        return block(x, cache: cache)
    }
}

final class MoshiDepthTransformer: Module {
    let numCodebooks: Int
    @ModuleInfo(key: "depformer_in") var depformerIn: [Linear]
    @ModuleInfo(key: "depformer_text_emb") var depformerTextEmb: Embedding
    @ModuleInfo(key: "depformer_emb") var depformerEmb: [Embedding]
    @ModuleInfo(key: "layers") var layers: [MoshiDepthLayer]
    @ModuleInfo(key: "out_norm") var outNorm: RMSNorm?
    @ModuleInfo(key: "linears") var linears: [Linear]

    init(_ config: MoshiConfiguration) {
        let dep = config.depformer
        let q = config.numAgentCodebooks
        self.numCodebooks = q
        self._depformerIn.wrappedValue = (0 ..< q).map { _ in
            Linear(config.hiddenSize, dep.hiddenSize, bias: false)
        }
        self._depformerTextEmb.wrappedValue = Embedding(
            embeddingCount: config.textVocabSize,
            dimensions: dep.hiddenSize
        )
        self._depformerEmb.wrappedValue = (0 ..< max(0, q - 1)).map { _ in
            Embedding(embeddingCount: config.audioEmbeddingVocabSize, dimensions: dep.hiddenSize)
        }
        self._layers.wrappedValue = (0 ..< dep.numHiddenLayers).map { _ in
            MoshiDepthLayer(dep, numSteps: q, eps: config.rmsNormEps)
        }
        self._outNorm.wrappedValue = nil
        self._linears.wrappedValue = (0 ..< q).map { _ in
            Linear(dep.hiddenSize, config.audioVocabSize, bias: false)
        }
        super.init()
    }

    func generate(
        temporalHidden: MLXArray,
        textToken: MLXArray,
        sampling: MoshiStepSampling,
        stepOffsetBase: Int = 1
    ) -> (codes: MLXArray, logits: MLXArray) {
        let cache = layers.map { _ in KVCacheSimple() }
        var generatedCodes: [MLXArray] = []
        var stepLogits: [MLXArray] = []
        generatedCodes.reserveCapacity(numCodebooks)
        stepLogits.reserveCapacity(numCodebooks)
        let maxText = Int32(depformerTextEmb.weight.dim(0) - 1)

        for s in 0 ..< numCodebooks {
            let tokenEmbed: MLXArray = if s == 0 {
                depformerTextEmb(clip(textToken, min: 0, max: maxText))
            } else {
                depformerEmb[s - 1](clip(generatedCodes[s - 1], min: 0, max: Int32(depformerEmb[s - 1].weight.dim(0) - 1)))
            }
            var h = (depformerIn[s](temporalHidden) + tokenEmbed).expandedDimensions(axis: 1)
            for (layerIdx, layer) in layers.enumerated() {
                h = layer(h, stepIndex: s, cache: cache[layerIdx])
            }
            let normed = outNorm.map { $0(h) } ?? h
            let logits = linears[s](normed.squeezed(axis: 1))
            let code = sampling.sample(logits, stepOffset: stepOffsetBase + s)
            generatedCodes.append(code)
            stepLogits.append(logits)
        }
        return (stacked(generatedCodes, axis: -1), stacked(stepLogits, axis: 1))
    }
}
