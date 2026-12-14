import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

package final class Raon1NanoDecoderLayer: Module {
    package let isLinear: Bool

    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm
    @ModuleInfo(key: "self_attn") var selfAttn: Module
    @ModuleInfo(key: "self_attn_raon_mhc") var selfAttnMHC: Raon1HelmertMHC
    @ModuleInfo(key: "mlp_raon_mhc") var mlpMHC: Raon1HelmertMHC
    @ModuleInfo(key: "mlp") var mlp: Raon1DenseMLP
    @ModuleInfo(key: "per_layer_input_gate") var perLayerInputGate: Raon1PerLayerInputGate?

    package init(_ config: Raon1Configuration, layerIdx: Int) {
        self.isLinear = config.isRDALayer(layerIdx)
        self._inputLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._postAttentionLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        if self.isLinear {
            self._selfAttn.wrappedValue = Raon1RDA(Raon1RDAInitSpec(config))
        } else {
            self._selfAttn.wrappedValue = Raon1MLA(config)
        }
        self._selfAttnMHC.wrappedValue = Raon1HelmertMHC(config)
        self._mlpMHC.wrappedValue = Raon1HelmertMHC(config)
        self._mlp.wrappedValue = Raon1DenseMLP(
            hiddenSize: config.hiddenSize,
            intermediateSize: config.intermediateSize,
            useSiTU: false
        )
        if let pleDim = config.perLayerEmbeddingDim, pleDim > 0 {
            self._perLayerInputGate.wrappedValue = Raon1PerLayerInputGate(
                hiddenSize: config.hiddenSize,
                pleDim: pleDim,
                rmsNormEps: config.rmsNormEps,
                eager: config.pleNormBackend == "eager"
            )
        }
    }

    package func callAsFunction(
        _ streams: MLXArray,
        perLayerToken: MLXArray?,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?
    ) -> MLXArray {
        let attnStage = selfAttnMHC.preNorm(streams, norm: inputLayerNorm)
        let attnOut = applyAttention(attnStage.normInput, mask: mask, cache: cache)
        let afterAttn = selfAttnMHC.combine(streams, update: attnOut, hRes: attnStage.hRes, hPost: attnStage.hPost)
        let mlpStage = mlpMHC.preNorm(afterAttn, norm: postAttentionLayerNorm)
        let mlpOut = mlp(mlpStage.normInput)
        let afterMLP = mlpMHC.combine(afterAttn, update: mlpOut, hRes: mlpStage.hRes, hPost: mlpStage.hPost)
        guard let perLayerInputGate, let perLayerToken else {
            return afterMLP
        }
        return perLayerInputGate(afterMLP, perLayerToken: perLayerToken)
    }

    private func applyAttention(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?
    ) -> MLXArray {
        if let mla = selfAttn as? Raon1MLA {
            return mla(x, mask: mask, cache: cache)
        }
        if let rda = selfAttn as? Raon1RDA {
            return rda(x, mask: nil, cache: cache as? ArraysCache)
        }
        preconditionFailure("Unexpected attention module in Raon1NanoDecoderLayer")
    }
}

public final class Raon1NanoInnerModel: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [Raon1NanoDecoderLayer]
    @ModuleInfo(key: "norm") var norm: RMSNorm
    @ModuleInfo(key: "per_layer_inputs") var perLayerInputs: Raon1PerLayerInputs?

    let streamsCount: Int
    let firstMLAIndex: Int?

    public init(_ config: Raon1Configuration) {
        self.streamsCount = config.raonMhcStreams
        self._embedTokens.wrappedValue = Embedding(
            embeddingCount: config.vocabSize,
            dimensions: config.hiddenSize
        )
        let builtLayers = (0 ..< config.numHiddenLayers).map { index in
            Raon1NanoDecoderLayer(config, layerIdx: index)
        }
        self._layers.wrappedValue = builtLayers
        self._norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        if let pleDim = config.perLayerEmbeddingDim, pleDim > 0 {
            self._perLayerInputs.wrappedValue = Raon1PerLayerInputs(
                vocabSize: config.vocabSize,
                hiddenSize: config.hiddenSize,
                numLayers: config.numHiddenLayers,
                pleDim: pleDim,
                rmsNormEps: config.rmsNormEps,
                eager: config.pleNormBackend == "eager"
            )
        }
        self.firstMLAIndex = builtLayers.firstIndex { !$0.isLinear }
    }

    public func callAsFunction(
        _ inputs: MLXArray,
        cache: [KVCache]? = nil,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        let embeddings = embedTokens(inputs)
        let perLayer = perLayerInputs.map { $0(inputs, embeddings: embeddings) }
        let mlaCache = firstMLAIndex.flatMap { slot in
            cache.flatMap { slot < $0.count ? $0[slot] : nil }
        }
        let mlaMask = createAttentionMask(h: embeddings, cache: mlaCache)
        var streams = broadcast(
            embeddings.expandedDimensions(axis: 2),
            to: [embeddings.dim(0), embeddings.dim(1), streamsCount, embeddings.dim(2)]
        )
        for (index, layer) in layers.enumerated() {
            let layerCache = cache.flatMap { index < $0.count ? $0[index] : nil }
            let layerMask: MLXFast.ScaledDotProductAttentionMaskMode = layer.isLinear ? .none : mlaMask
            let perLayerToken = perLayer.map { $0[0..., 0..., index, 0...] }
            streams = layer(streams, perLayerToken: perLayerToken, mask: layerMask, cache: layerCache)
            streams = Raon1HelmertMHC.applyResidualProbe(probe, layer: index, streams: streams, dtype: embeddings.dtype)
        }
        return norm(Raon1HelmertMHC.collapseStreams(streams, dtype: embeddings.dtype))
    }
}

public final class Raon1NanoModel: Module, LLMModel, KVCacheDimensionProvider, LoRAModel, BasaltProbableModel {
    public static let modelType = Raon1Configuration.nanoModelType

    public let vocabularySize: Int
    public let kvHeads: [Int]
    public let configuration: Raon1Configuration

    @ModuleInfo(key: "model") public var model: Raon1NanoInnerModel
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ config: Raon1Configuration) {
        self.configuration = config
        self.vocabularySize = config.vocabSize
        self.kvHeads = (0 ..< config.numHiddenLayers).map {
            config.isMLALayer($0) ? 1 : config.rdaNumHeads
        }
        self._model.wrappedValue = Raon1NanoInnerModel(config)
        if !config.tieWordEmbeddings {
            self._lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabSize, bias: false)
        }
        super.init()
        Raon1GlobalScaledLinear.install(in: self, paths: config.raonGlobalScaledLinears)
    }

    public convenience init(configurationData data: Data) throws {
        let config = try JSONDecoder.json5().decode(Raon1Configuration.self, from: data).validated()
        self.init(config)
    }

    public var loraLayers: [Module] {
        model.layers
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        forwardWithProbe(inputs, cache: cache, probe: nil)
    }

    package func forwardWithProbe(_ inputs: MLXArray, cache: [KVCache]?, probe: (any ForwardProbe)?) -> MLXArray {
        projectLogits(model(inputs, cache: cache, probe: probe))
    }

    private func projectLogits(_ hidden: MLXArray) -> MLXArray {
        if let lmHead {
            return lmHead(hidden)
        }
        return model.embedTokens.asLinear(hidden)
    }

    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        try model.layers.map { layer in
            guard !layer.isLinear else { return ArraysCache(size: 2) }
            return try makeAttentionKVCache(parameters: parameters)
        }
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let mapped = configuration.sanitize(weights: weights)
        FlintModel.quantizeModulesMatchingPackedWeights(in: self, weights: mapped)
        return mapped
    }
}

extension Raon1NanoModel {
    public func prepare(
        _ input: LMInput,
        cache: [KVCache],
        state _: LMOutput.State? = nil,
        prefill: PrefillParameters = .init()
    ) throws -> PrepareResult {
        try Raon1MiniModel.prepareChunked(
            input,
            cache: cache,
            prefill: prefill,
            forwardHidden: { model($0, cache: $1) },
            projectLogits: projectLogits
        )
    }
}
