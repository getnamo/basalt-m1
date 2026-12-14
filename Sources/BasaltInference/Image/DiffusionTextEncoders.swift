import Foundation
import MLX
import MLXNN
import BasaltCore

package struct Qwen3TextEncoderConfig: Sendable, Codable, Equatable {
    package var vocabSize: Int
    package var hiddenSize: Int
    package var intermediateSize: Int
    package var numHiddenLayers: Int
    package var numAttentionHeads: Int
    package var numKeyValueHeads: Int
    package var headDim: Int?
    package var rmsNormEps: Float
    package var ropeTheta: Float
    package var maxSequenceLength: Int

    package var resolvedHeadDim: Int {
        if let headDim, headDim >= 4 {
            return ((headDim + 1) / 2) * 2
        }
        return max(4, ((max(4, hiddenSize / max(1, numAttentionHeads)) + 1) / 2) * 2)
    }

    package init(
        vocabSize: Int = 320,
        hiddenSize: Int = 64,
        intermediateSize: Int = 128,
        numHiddenLayers: Int = 2,
        numAttentionHeads: Int = 4,
        numKeyValueHeads: Int = 4
    ) {
        let heads = max(1, numAttentionHeads)
        let kvHeads = max(1, min(heads, numKeyValueHeads))
        self.vocabSize = max(16, vocabSize)
        self.numAttentionHeads = heads
        self.numKeyValueHeads = heads.isMultiple(of: kvHeads) ? kvHeads : heads
        self.hiddenSize = max(4, hiddenSize)
        self.headDim = nil
        self.intermediateSize = max(16, intermediateSize)
        self.numHiddenLayers = max(1, numHiddenLayers)
        self.rmsNormEps = 1e-6
        self.ropeTheta = 1_000_000.0
        self.maxSequenceLength = 32
    }

    package static func tiny(hiddenSize: Int = 64, numHeads: Int = 4) -> Qwen3TextEncoderConfig {
        Qwen3TextEncoderConfig(
            vocabSize: 320,
            hiddenSize: hiddenSize,
            intermediateSize: hiddenSize * 2,
            numHiddenLayers: 1,
            numAttentionHeads: numHeads,
            numKeyValueHeads: numHeads
        )
    }
}

package struct CLIPTextEncoderConfig: Sendable, Codable, Equatable {
    package var vocabSize: Int
    package var hiddenSize: Int
    package var intermediateSize: Int
    package var numHiddenLayers: Int
    package var numAttentionHeads: Int
    package var maxPositionEmbeddings: Int

    package init(
        vocabSize: Int = 320,
        hiddenSize: Int = 64,
        intermediateSize: Int = 128,
        numHiddenLayers: Int = 1,
        numAttentionHeads: Int = 4,
        maxPositionEmbeddings: Int = 77
    ) {
        let heads = max(1, numAttentionHeads)
        let alignedHead = max(4, hiddenSize / heads)
        self.vocabSize = max(16, vocabSize)
        self.numAttentionHeads = heads
        self.hiddenSize = heads * alignedHead
        self.intermediateSize = max(16, intermediateSize)
        self.numHiddenLayers = max(1, numHiddenLayers)
        self.maxPositionEmbeddings = max(8, maxPositionEmbeddings)
    }

    package static func tiny(hiddenSize: Int = 64, numHeads: Int = 4) -> CLIPTextEncoderConfig {
        CLIPTextEncoderConfig(
            vocabSize: 320,
            hiddenSize: hiddenSize,
            intermediateSize: hiddenSize * 2,
            numHiddenLayers: 1,
            numAttentionHeads: numHeads,
            maxPositionEmbeddings: 77
        )
    }
}

package struct T5TextEncoderConfig: Sendable, Codable, Equatable {
    package var vocabSize: Int
    package var dModel: Int
    package var dFF: Int
    package var numLayers: Int
    package var numHeads: Int
    package var relativeAttentionNumBuckets: Int
    package var maxSequenceLength: Int

    package init(
        vocabSize: Int = 320,
        dModel: Int = 64,
        dFF: Int = 128,
        numLayers: Int = 1,
        numHeads: Int = 4,
        relativeAttentionNumBuckets: Int = 32
    ) {
        let heads = max(1, numHeads)
        let alignedHead = max(4, dModel / heads)
        self.vocabSize = max(16, vocabSize)
        self.numHeads = heads
        self.dModel = heads * alignedHead
        self.dFF = max(16, dFF)
        self.numLayers = max(1, numLayers)
        self.relativeAttentionNumBuckets = max(4, relativeAttentionNumBuckets)
        self.maxSequenceLength = 32
    }

    package static func tiny(hiddenSize: Int = 64, numHeads: Int = 4) -> T5TextEncoderConfig {
        T5TextEncoderConfig(
            vocabSize: 320,
            dModel: hiddenSize,
            dFF: hiddenSize * 2,
            numLayers: 1,
            numHeads: numHeads,
            relativeAttentionNumBuckets: 16
        )
    }
}

final class Qwen3TextTransformerLayer: Module {
    let numHeads: Int
    let numKVHeads: Int
    let headDim: Int
    let scale: Float
    let rope: RoPE
    @ModuleInfo(key: "input_layernorm") var inputLayernorm: RMSNorm
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayernorm: RMSNorm
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(_ config: Qwen3TextEncoderConfig) {
        let d = config.hiddenSize
        let h = config.numAttentionHeads
        let kvh = config.numKeyValueHeads
        let hd = config.resolvedHeadDim
        self.numHeads = h
        self.numKVHeads = kvh
        self.headDim = hd
        self.scale = 1.0 / Float(hd).squareRoot()
        self.rope = RoPE(dimensions: hd, traditional: false, base: config.ropeTheta)
        self._inputLayernorm.wrappedValue = RMSNorm(dimensions: d, eps: config.rmsNormEps)
        self._qProj.wrappedValue = Linear(d, h * hd, bias: false)
        self._kProj.wrappedValue = Linear(d, kvh * hd, bias: false)
        self._vProj.wrappedValue = Linear(d, kvh * hd, bias: false)
        self._oProj.wrappedValue = Linear(h * hd, d, bias: false)
        self._qNorm.wrappedValue = RMSNorm(dimensions: hd, eps: config.rmsNormEps)
        self._kNorm.wrappedValue = RMSNorm(dimensions: hd, eps: config.rmsNormEps)
        self._postAttentionLayernorm.wrappedValue = RMSNorm(dimensions: d, eps: config.rmsNormEps)
        self._gateProj.wrappedValue = Linear(d, config.intermediateSize, bias: false)
        self._upProj.wrappedValue = Linear(d, config.intermediateSize, bias: false)
        self._downProj.wrappedValue = Linear(config.intermediateSize, d, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, mask: MLXArray) -> MLXArray {
        let b = x.dim(0)
        let seqLen = x.dim(1)
        let normed = inputLayernorm(x)
        var q = qProj(normed).reshaped(b, seqLen, numHeads, headDim)
        var k = kProj(normed).reshaped(b, seqLen, numKVHeads, headDim)
        let v = vProj(normed).reshaped(b, seqLen, numKVHeads, headDim).transposed(0, 2, 1, 3)
        q = rope(qNorm(q).transposed(0, 2, 1, 3))
        k = rope(kNorm(k).transposed(0, 2, 1, 3))
        let attended = MLXFast.scaledDotProductAttention(
            queries: q,
            keys: k,
            values: v,
            scale: scale,
            mask: .array(mask.asType(q.dtype))
        ).transposed(0, 2, 1, 3).reshaped(b, seqLen, numHeads * headDim)
        let h = x + oProj(attended)
        let mlpIn = postAttentionLayernorm(h)
        return h + downProj(MLXNN.silu(gateProj(mlpIn)) * upProj(mlpIn))
    }
}

package final class Qwen3TextEncoderModule: Module {
    package let config: Qwen3TextEncoderConfig
    package let outputDim: Int
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [Qwen3TextTransformerLayer]
    @ModuleInfo(key: "norm") var norm: RMSNorm
    @ModuleInfo(key: "cap_norm") var capNorm: RMSNorm
    @ModuleInfo(key: "cap_proj") var capProj: Linear

    package init(config: Qwen3TextEncoderConfig, outputDim: Int) {
        self.config = config
        self.outputDim = max(16, outputDim)
        self._embedTokens.wrappedValue = Embedding(embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
        self._layers.wrappedValue = (0 ..< config.numHiddenLayers).map { _ in Qwen3TextTransformerLayer(config) }
        self._norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._capNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._capProj.wrappedValue = Linear(config.hiddenSize, self.outputDim)
        super.init()
    }

    package func encode(_ tokenized: TokenizedPrompt) -> (tokens: MLXArray, pooled: MLXArray) {
        let clampedIDs = tokenized.ids.map { min(Int32(config.vocabSize - 1), max(Int32(0), $0)) }
        let seqLen = clampedIDs.count
        let idArray = MLXArray(clampedIDs).reshaped(1, seqLen)
        let causalMask = Self.buildCausalPaddingMask(attentionMask: tokenized.attentionMask)
        var h = embedTokens(idArray)
        for layer in layers {
            h = layer(h, mask: causalMask)
        }
        let hidden = norm(h)
        let projected = capProj(capNorm(hidden))
        let maskArr = MLXArray(tokenized.attentionMask).reshaped(1, seqLen, 1)
        let activeCount = maximum(sum(maskArr, axis: 1), MLXArray(Float(1.0)))
        let pooled = (sum(projected.asType(.float32) * maskArr, axis: 1) / activeCount).asType(projected.dtype)
        return (projected, pooled)
    }

    static func buildCausalPaddingMask(attentionMask: [Float]) -> MLXArray {
        let n = attentionMask.count
        var mask = [Float](repeating: 0.0, count: n * n)
        for row in 0 ..< n {
            for col in 0 ..< n {
                if col > row {
                    mask[row * n + col] = -1e9
                } else if col != row && attentionMask[col] <= 0.0 {
                    mask[row * n + col] = -1e9
                }
            }
        }
        return MLXArray(mask, [1, 1, n, n])
    }
}

final class CLIPTextEncoderLayer: Module {
    let numHeads: Int
    let headDim: Int
    let scale: Float
    @ModuleInfo(key: "layer_norm1") var layerNorm1: LayerNorm
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "out_proj") var outProj: Linear
    @ModuleInfo(key: "layer_norm2") var layerNorm2: LayerNorm
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear

    init(_ config: CLIPTextEncoderConfig) {
        let d = config.hiddenSize
        let h = config.numAttentionHeads
        let hd = d / h
        self.numHeads = h
        self.headDim = hd
        self.scale = 1.0 / Float(hd).squareRoot()
        self._layerNorm1.wrappedValue = LayerNorm(dimensions: d, eps: 1e-5)
        self._qProj.wrappedValue = Linear(d, d)
        self._kProj.wrappedValue = Linear(d, d)
        self._vProj.wrappedValue = Linear(d, d)
        self._outProj.wrappedValue = Linear(d, d)
        self._layerNorm2.wrappedValue = LayerNorm(dimensions: d, eps: 1e-5)
        self._fc1.wrappedValue = Linear(d, config.intermediateSize)
        self._fc2.wrappedValue = Linear(config.intermediateSize, d)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let b = x.dim(0)
        let seqLen = x.dim(1)
        let n1 = layerNorm1(x)
        let q = qProj(n1).reshaped(b, seqLen, numHeads, headDim).transposed(0, 2, 1, 3)
        let k = kProj(n1).reshaped(b, seqLen, numHeads, headDim).transposed(0, 2, 1, 3)
        let v = vProj(n1).reshaped(b, seqLen, numHeads, headDim).transposed(0, 2, 1, 3)
        let attn = MLXFast.scaledDotProductAttention(
            queries: q,
            keys: k,
            values: v,
            scale: scale,
            mask: .causal
        ).transposed(0, 2, 1, 3).reshaped(b, seqLen, numHeads * headDim)
        let h = x + outProj(attn)
        let mlp = fc1(layerNorm2(h))
        let quickGELU = mlp * sigmoid(mlp * Float(1.702))
        return h + fc2(quickGELU)
    }
}

package final class CLIPTextEncoderModule: Module {
    package let config: CLIPTextEncoderConfig
    @ModuleInfo(key: "token_embedding") var tokenEmbedding: Embedding
    @ModuleInfo(key: "position_embedding") var positionEmbedding: Embedding
    @ModuleInfo(key: "layers") var layers: [CLIPTextEncoderLayer]
    @ModuleInfo(key: "final_layer_norm") var finalLayerNorm: LayerNorm

    package init(_ config: CLIPTextEncoderConfig) {
        self.config = config
        self._tokenEmbedding.wrappedValue = Embedding(embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
        self._positionEmbedding.wrappedValue = Embedding(embeddingCount: config.maxPositionEmbeddings, dimensions: config.hiddenSize)
        self._layers.wrappedValue = (0 ..< config.numHiddenLayers).map { _ in CLIPTextEncoderLayer(config) }
        self._finalLayerNorm.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: 1e-5)
        super.init()
    }

    package func encodePooled(_ tokenized: TokenizedPrompt) -> MLXArray {
        let seqLen = min(tokenized.ids.count, config.maxPositionEmbeddings)
        let clampedIDs = tokenized.ids.prefix(seqLen).map { min(Int32(config.vocabSize - 1), max(Int32(0), $0)) }
        let positions = (0 ..< seqLen).map(Int32.init)
        var h = tokenEmbedding(MLXArray(clampedIDs).reshaped(1, seqLen))
            + positionEmbedding(MLXArray(positions).reshaped(1, seqLen))
        for layer in layers {
            h = layer(h)
        }
        let finalHidden = finalLayerNorm(h)
        let eosPos = min(seqLen - 1, max(0, tokenized.eosIndex))
        return finalHidden[0..., eosPos, 0...]
    }
}

final class T5EncoderBlock: Module {
    let numHeads: Int
    let headDim: Int
    let scale: Float
    let numBuckets: Int
    @ModuleInfo(key: "attn_norm") var attnNorm: RMSNorm
    @ModuleInfo(key: "q") var qProj: Linear
    @ModuleInfo(key: "k") var kProj: Linear
    @ModuleInfo(key: "v") var vProj: Linear
    @ModuleInfo(key: "o") var oProj: Linear
    @ModuleInfo(key: "relative_attention_bias") var relativeAttentionBias: Embedding?
    @ModuleInfo(key: "ff_norm") var ffNorm: RMSNorm
    @ModuleInfo(key: "wi_0") var wi0: Linear
    @ModuleInfo(key: "wi_1") var wi1: Linear
    @ModuleInfo(key: "wo") var wo: Linear

    init(_ config: T5TextEncoderConfig, hasRelativeBias: Bool) {
        let d = config.dModel
        let h = config.numHeads
        let hd = d / h
        self.numHeads = h
        self.headDim = hd
        self.scale = 1.0
        self.numBuckets = config.relativeAttentionNumBuckets
        self._attnNorm.wrappedValue = RMSNorm(dimensions: d, eps: 1e-6)
        self._qProj.wrappedValue = Linear(d, d, bias: false)
        self._kProj.wrappedValue = Linear(d, d, bias: false)
        self._vProj.wrappedValue = Linear(d, d, bias: false)
        self._oProj.wrappedValue = Linear(d, d, bias: false)
        self._relativeAttentionBias.wrappedValue = hasRelativeBias
            ? Embedding(embeddingCount: config.relativeAttentionNumBuckets, dimensions: h)
            : nil
        self._ffNorm.wrappedValue = RMSNorm(dimensions: d, eps: 1e-6)
        self._wi0.wrappedValue = Linear(d, config.dFF, bias: false)
        self._wi1.wrappedValue = Linear(d, config.dFF, bias: false)
        self._wo.wrappedValue = Linear(config.dFF, d, bias: false)
        super.init()
    }

    func computePositionBias(seqLen: Int) -> MLXArray? {
        guard let relEmb = relativeAttentionBias else { return nil }
        let buckets = Self.relativeBucketIndices(seqLen: seqLen, numBuckets: numBuckets)
        return relEmb(buckets).transposed(2, 0, 1).expandedDimensions(axis: 0)
    }

    func callAsFunction(_ x: MLXArray, biasMask: MLXArray) -> MLXArray {
        let b = x.dim(0)
        let seqLen = x.dim(1)
        let n1 = attnNorm(x)
        let q = qProj(n1).reshaped(b, seqLen, numHeads, headDim).transposed(0, 2, 1, 3)
        let k = kProj(n1).reshaped(b, seqLen, numHeads, headDim).transposed(0, 2, 1, 3)
        let v = vProj(n1).reshaped(b, seqLen, numHeads, headDim).transposed(0, 2, 1, 3)
        let attn = MLXFast.scaledDotProductAttention(
            queries: q,
            keys: k,
            values: v,
            scale: scale,
            mask: .array(biasMask.asType(q.dtype))
        ).transposed(0, 2, 1, 3).reshaped(b, seqLen, numHeads * headDim)
        let h = x + oProj(attn)
        let ffnIn = ffNorm(h)
        let gated = geluApproximate(wi0(ffnIn)) * wi1(ffnIn)
        return h + wo(gated)
    }

    private static func relativeBucketIndices(seqLen: Int, numBuckets: Int) -> MLXArray {
        let halfBuckets = max(1, numBuckets / 2)
        let maxExact = max(1, halfBuckets / 2)
        var table = [Int32](repeating: 0, count: seqLen * seqLen)
        for qPos in 0 ..< seqLen {
            for kPos in 0 ..< seqLen {
                let rel = kPos - qPos
                let offset = rel > 0 ? halfBuckets : 0
                let dist = abs(rel)
                let bucket: Int
                if dist < maxExact {
                    bucket = offset + dist
                } else {
                    let ratio = log(Double(dist) / Double(maxExact)) / log(128.0 / Double(maxExact))
                    let scaled = maxExact + Int(ratio * Double(halfBuckets - maxExact))
                    bucket = offset + min(halfBuckets - 1, max(maxExact, scaled))
                }
                table[qPos * seqLen + kPos] = Int32(min(numBuckets - 1, max(0, bucket)))
            }
        }
        return MLXArray(table, [seqLen, seqLen])
    }
}

package final class T5TextEncoderModule: Module {
    package let config: T5TextEncoderConfig
    @ModuleInfo(key: "shared") var shared: Embedding
    @ModuleInfo(key: "blocks") var blocks: [T5EncoderBlock]
    @ModuleInfo(key: "final_layer_norm") var finalLayerNorm: RMSNorm

    package init(_ config: T5TextEncoderConfig) {
        self.config = config
        self._shared.wrappedValue = Embedding(embeddingCount: config.vocabSize, dimensions: config.dModel)
        self._blocks.wrappedValue = (0 ..< config.numLayers).map { idx in
            T5EncoderBlock(config, hasRelativeBias: idx == 0)
        }
        self._finalLayerNorm.wrappedValue = RMSNorm(dimensions: config.dModel, eps: 1e-6)
        super.init()
    }

    package func encodeSequence(_ tokenized: TokenizedPrompt) -> MLXArray {
        let clampedIDs = tokenized.ids.map { min(Int32(config.vocabSize - 1), max(Int32(0), $0)) }
        let seqLen = clampedIDs.count
        var h = shared(MLXArray(clampedIDs).reshaped(1, seqLen))
        let padMask = Self.buildBidirectionalPaddingMask(attentionMask: tokenized.attentionMask)
        let relBias = blocks.first?.computePositionBias(seqLen: seqLen)
        let combinedMask = relBias.map { $0 + padMask } ?? padMask
        for block in blocks {
            h = block(h, biasMask: combinedMask)
        }
        return finalLayerNorm(h)
    }

    private static func buildBidirectionalPaddingMask(attentionMask: [Float]) -> MLXArray {
        let n = attentionMask.count
        var mask = [Float](repeating: 0.0, count: n * n)
        for row in 0 ..< n {
            for col in 0 ..< n where col != row && attentionMask[col] <= 0.0 {
                mask[row * n + col] = -1e9
            }
        }
        return MLXArray(mask, [1, 1, n, n])
    }
}

package final class FluxDualTextEncoderModule: Module {
    package let outputDim: Int
    @ModuleInfo(key: "clip") var clip: CLIPTextEncoderModule
    @ModuleInfo(key: "t5") var t5: T5TextEncoderModule
    @ModuleInfo(key: "txt_in") var txtIn: Linear
    @ModuleInfo(key: "vector_in_fc1") var vectorInFC1: Linear
    @ModuleInfo(key: "vector_in_fc2") var vectorInFC2: Linear

    package init(
        clipConfig: CLIPTextEncoderConfig,
        t5Config: T5TextEncoderConfig,
        outputDim: Int
    ) {
        let out = max(16, outputDim)
        self.outputDim = out
        self._clip.wrappedValue = CLIPTextEncoderModule(clipConfig)
        self._t5.wrappedValue = T5TextEncoderModule(t5Config)
        self._txtIn.wrappedValue = Linear(t5Config.dModel, out)
        self._vectorInFC1.wrappedValue = Linear(clipConfig.hiddenSize, out)
        self._vectorInFC2.wrappedValue = Linear(out, out)
        super.init()
    }

    package func encode(
        clipTokens: TokenizedPrompt,
        t5Tokens: TokenizedPrompt
    ) -> (tokens: MLXArray, pooled: MLXArray) {
        let clipPooled = clip.encodePooled(clipTokens)
        let t5Hidden = t5.encodeSequence(t5Tokens)
        let condTokens = txtIn(t5Hidden)
        let condVec = vectorInFC2(MLXNN.silu(vectorInFC1(clipPooled)))
        return (condTokens, condVec)
    }
}
