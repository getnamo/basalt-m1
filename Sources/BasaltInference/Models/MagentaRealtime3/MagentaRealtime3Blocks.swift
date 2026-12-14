import Foundation
import MLX
import MLXLMCommon
import MLXNN
import BasaltCore

final class MagentaRealtime3EncoderLayer: Module {
    @ModuleInfo(key: "self_attn") var selfAttn: MagentaRealtime3Attention
    @ModuleInfo(key: "ffn") var ffn: MagentaRealtime3FFN

    init(_ config: MagentaRealtime3TransformerConfig) {
        self._selfAttn.wrappedValue = MagentaRealtime3Attention(config)
        self._ffn.wrappedValue = MagentaRealtime3FFN(config)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, cache: KVCache?) -> MLXArray {
        ffn(selfAttn(x, cache: cache))
    }
}

final class MagentaRealtime3TemporalLayer: Module {
    @ModuleInfo(key: "self_attn") var selfAttn: MagentaRealtime3Attention
    @ModuleInfo(key: "cross_attn") var crossAttn: MagentaRealtime3Attention
    @ModuleInfo(key: "ffn") var ffn: MagentaRealtime3FFN

    init(_ config: MagentaRealtime3TransformerConfig) {
        self._selfAttn.wrappedValue = MagentaRealtime3Attention(config, useDistanceAwareDropout: true)
        self._crossAttn.wrappedValue = MagentaRealtime3Attention(config)
        self._ffn.wrappedValue = MagentaRealtime3FFN(config)
        super.init()
    }

    func callAsFunction(
        _ x: MLXArray,
        encoderMemory: MLXArray,
        selfCache: KVCache?,
        crossCache: KVCache?
    ) -> MLXArray {
        let afterSelf = selfAttn(x, cache: selfCache)
        let afterCross = crossAttn(afterSelf, memory: encoderMemory, cache: crossCache)
        return ffn(afterCross)
    }
}

final class MagentaRealtime3DepthLayer: Module {
    @ModuleInfo(key: "self_attn") var selfAttn: MagentaRealtime3Attention
    @ModuleInfo(key: "ffn") var ffn: MagentaRealtime3FFN

    init(_ config: MagentaRealtime3TransformerConfig) {
        self._selfAttn.wrappedValue = MagentaRealtime3Attention(config)
        self._ffn.wrappedValue = MagentaRealtime3FFN(config)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, cache: KVCache?) -> MLXArray {
        ffn(selfAttn(x, cache: cache))
    }
}

final class MagentaRealtime3Encoder: Module {
    let styleNumLevels: Int
    let stylePerRVQVocabSize: Int
    let regularOffsets: [Int32]

    @ModuleInfo(key: "mulan_dequantizer") var mulanDequantizer: Embedding
    @ModuleInfo(key: "mulan_adapter") var mulanAdapter: Linear
    @ModuleInfo(key: "regular_embedding") var regularEmbedding: Embedding
    @ModuleInfo(key: "layers") var layers: [MagentaRealtime3EncoderLayer]
    @ModuleInfo(key: "final_norm") var finalNorm: LayerNorm

    init(_ config: MagentaRealtime3Configuration) {
        self.styleNumLevels = config.styleNumLevels
        self.stylePerRVQVocabSize = config.stylePerRVQVocabSize
        self.regularOffsets = config.regularChannelOffsets.map(Int32.init)
        self._mulanDequantizer.wrappedValue = Embedding(
            embeddingCount: config.styleEmbeddingCount,
            dimensions: config.styleEmbeddingDim
        )
        self._mulanAdapter.wrappedValue = Linear(config.styleEmbeddingDim, config.encoder.hiddenSize, bias: false)
        self._regularEmbedding.wrappedValue = Embedding(
            embeddingCount: config.regularEmbeddingCount,
            dimensions: config.encoder.hiddenSize
        )
        self._layers.wrappedValue = (0 ..< config.encoder.numLayers).map { _ in
            MagentaRealtime3EncoderLayer(config.encoder)
        }
        self._finalNorm.wrappedValue = LayerNorm(dimensions: config.encoder.hiddenSize, eps: config.encoder.rmsNormEps)
        super.init()
    }

    func embedConditioning(_ tokens: MLXArray) -> MLXArray {
        let styleSlice = tokens[0..., 0..., 0 ..< styleNumLevels].asType(.int32)
        let styleOffsets = (MLXArray(Int32(0) ..< Int32(styleNumLevels)) * Int32(stylePerRVQVocabSize))
            .reshaped(1, 1, styleNumLevels)
        let maxStyleIdx = Int32(mulanDequantizer.weight.dim(0) - 1)
        let styleIndices = clip(styleSlice + styleOffsets, min: Int32(0), max: maxStyleIdx)
        let styleSum = mulanDequantizer(styleIndices).asType(.float32).sum(axis: -2)
        let mulanHidden = mulanAdapter(styleSum.asType(mulanAdapter.weight.dtype)).asType(.float32)

        let regCount = regularOffsets.count
        let regSlice = tokens[0..., 0..., styleNumLevels ..< (styleNumLevels + regCount)].asType(.int32)
        let regOffsetArr = MLXArray(regularOffsets).reshaped(1, 1, regCount)
        let maxRegIdx = Int32(regularEmbedding.weight.dim(0) - 1)
        let regIndices = clip(regSlice + regOffsetArr, min: Int32(0), max: maxRegIdx)
        let regMean = regularEmbedding(regIndices).asType(.float32).mean(axis: -2)
        return ((mulanHidden + regMean) * Float(0.5)).asType(mulanAdapter.weight.dtype)
    }

    func callAsFunction(_ conditioningTokens: MLXArray, cache: [KVCache]?) -> MLXArray {
        var h = embedConditioning(conditioningTokens)
        for (idx, layer) in layers.enumerated() {
            let layerCache = cache.flatMap { idx < $0.count ? $0[idx] : nil }
            h = layer(h, cache: layerCache)
        }
        let normed = finalNorm(h.asType(.float32))
        return normed.asType(h.dtype)
    }
}

final class MagentaRealtime3TemporalDecoder: Module {
    let embedScale: Float
    let numCodebooks: Int

    @ModuleInfo(key: "embedding") var embedding: Embedding
    @ModuleInfo(key: "layers") var layers: [MagentaRealtime3TemporalLayer]

    init(_ config: MagentaRealtime3Configuration) {
        self.embedScale = Float(config.temporalDecoder.hiddenSize).squareRoot()
        self.numCodebooks = config.targetNumCodebooks
        self._embedding.wrappedValue = Embedding(
            embeddingCount: config.targetVocabSize,
            dimensions: config.temporalDecoder.hiddenSize
        )
        self._layers.wrappedValue = (0 ..< config.temporalDecoder.numLayers).map { _ in
            MagentaRealtime3TemporalLayer(config.temporalDecoder)
        }
        super.init()
    }

    func embedTokens(_ tokens: MLXArray) -> MLXArray {
        let maxIdx = Int32(embedding.weight.dim(0) - 1)
        let clamped = clip(tokens.asType(.int32), min: Int32(0), max: maxIdx)
        return embedding(clamped) * embedScale
    }

    func callAsFunction(
        _ frameTokens: MLXArray,
        encoderMemory: MLXArray,
        selfCaches: [KVCache]?,
        crossCaches: [KVCache]?
    ) -> MLXArray {
        let embedded = embedTokens(frameTokens)
        var h = embedded.asType(.float32).mean(axis: -2).asType(embedded.dtype)
        for (idx, layer) in layers.enumerated() {
            let sCache = selfCaches.flatMap { idx < $0.count ? $0[idx] : nil }
            let cCache = crossCaches.flatMap { idx < $0.count ? $0[idx] : nil }
            h = layer(h, encoderMemory: encoderMemory, selfCache: sCache, crossCache: cCache)
        }
        return h
    }
}

final class MagentaRealtime3DepthDecoder: Module {
    let softCapLogits: Float?
    let numExtraTokens: Int
    let codebookSize: Int
    let numCodebooks: Int

    @ModuleInfo(key: "depth_input_adapter") var depthInputAdapter: Linear?
    @ModuleInfo(key: "layers") var layers: [MagentaRealtime3DepthLayer]
    @ModuleInfo(key: "final_norm") var finalNorm: LayerNorm
    @ModuleInfo(key: "to_logits") var toLogits: Linear

    init(_ config: MagentaRealtime3Configuration) {
        self.softCapLogits = config.softCapLogits
        self.numExtraTokens = config.numExtraTokens
        self.codebookSize = config.targetCodebookSize
        self.numCodebooks = config.targetNumCodebooks
        if config.temporalDecoder.hiddenSize != config.depthDecoder.hiddenSize {
            self._depthInputAdapter.wrappedValue = Linear(
                config.temporalDecoder.hiddenSize,
                config.depthDecoder.hiddenSize,
                bias: false
            )
        } else {
            self._depthInputAdapter.wrappedValue = nil
        }
        self._layers.wrappedValue = (0 ..< config.depthDecoder.numLayers).map { _ in
            MagentaRealtime3DepthLayer(config.depthDecoder)
        }
        self._finalNorm.wrappedValue = LayerNorm(dimensions: config.depthDecoder.hiddenSize, eps: config.depthDecoder.rmsNormEps)
        self._toLogits.wrappedValue = Linear(config.depthDecoder.hiddenSize, config.targetVocabSize, bias: true)
        super.init()
    }

    func forwardLogits(_ depthInputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        var h = depthInputAdapter?(depthInputs) ?? depthInputs
        for (idx, layer) in layers.enumerated() {
            let layerCache = cache.flatMap { idx < $0.count ? $0[idx] : nil }
            h = layer(h, cache: layerCache)
        }
        let normed = finalNorm(h.asType(.float32)).asType(h.dtype)
        var logits = toLogits(normed)
        if let cap = softCapLogits, cap > 0 {
            logits = tanh(logits / cap) * cap
        }
        return logits
    }

    func generateFrame(
        temporalHidden: MLXArray,
        embedToken: (MLXArray) -> MLXArray,
        sampling: MagentaRealtime3Sampling,
        stepOffsetBase: Int = 0
    ) -> (vocabCodes: MLXArray, codebookCodes: MLXArray, logits: MLXArray) {
        let caches = layers.map { _ in KVCacheSimple() }
        var stepInput = temporalHidden.dim(1) == 1 && temporalHidden.ndim == 3
            ? temporalHidden
            : temporalHidden.expandedDimensions(axis: 1)
        var vocabSamples: [MLXArray] = []
        var cbSamples: [MLXArray] = []
        var stepLogits: [MLXArray] = []
        vocabSamples.reserveCapacity(numCodebooks)
        cbSamples.reserveCapacity(numCodebooks)
        stepLogits.reserveCapacity(numCodebooks)

        for q in 0 ..< numCodebooks {
            let logits = forwardLogits(stepInput, cache: caches).squeezed(axis: 1)
            let lo = numExtraTokens + q * codebookSize
            let hi = lo + codebookSize
            let vocabTok = sampling.sample(logits, validRange: lo ..< hi, stepOffset: stepOffsetBase + q)
            let cbTok = vocabTok - Int32(lo)
            vocabSamples.append(vocabTok)
            cbSamples.append(cbTok)
            stepLogits.append(logits)
            stepInput = embedToken(vocabTok.expandedDimensions(axis: 1))
        }
        return (
            stacked(vocabSamples, axis: -1),
            stacked(cbSamples, axis: -1),
            stacked(stepLogits, axis: 1)
        )
    }
}
