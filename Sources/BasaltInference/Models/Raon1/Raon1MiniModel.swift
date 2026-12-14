import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

package final class Raon1MiniDecoderLayer: Module {
    package let isLinear: Bool
    package let isMoE: Bool
    package let steered: Bool

    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm
    @ModuleInfo(key: "self_attn") var selfAttn: Module
    @ModuleInfo(key: "self_attn_raon_mhc") var selfAttnMHC: Raon1HelmertMHC
    @ModuleInfo(key: "mlp_raon_mhc") var mlpMHC: Raon1HelmertMHC
    @ModuleInfo(key: "moe") var moe: Raon1MoEBlock?
    @ModuleInfo(key: "mlp") var mlp: Raon1DenseMLP?

    package init(_ config: Raon1Configuration, layerIdx: Int) {
        self.isLinear = config.isRDALayer(layerIdx)
        self.isMoE = config.isMoELayer(layerIdx)
        self.steered = config.isSteeringLayer(layerIdx)
        self._inputLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._postAttentionLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        if self.isLinear {
            self._selfAttn.wrappedValue = Raon1RDA(Raon1RDAInitSpec(config))
        } else {
            self._selfAttn.wrappedValue = Raon1MLA(config)
        }
        self._selfAttnMHC.wrappedValue = Raon1HelmertMHC(config)
        self._mlpMHC.wrappedValue = Raon1HelmertMHC(config)
        let situ = Raon1SiTU(
            gateBeta: config.activationSituBeta,
            upBeta: config.activationSituLinearBeta
        )
        if self.isMoE {
            let moeSpec = Raon1MoESpec(
                hiddenSize: config.hiddenSize,
                moeIntermediateSize: config.moeIntermediateSize,
                numExperts: config.numExperts ?? 0,
                numExpertsPerToken: config.numExpertsPerToken,
                numSharedExperts: config.numSharedExperts,
                routedScalingFactor: config.routedScalingFactor
            ).with(renormalize: config.moeRenormalize, isSteeringLayer: self.steered, situ: situ)
            self._moe.wrappedValue = Raon1MoEBlock(moeSpec, layerIdx: layerIdx)
        } else {
            self._mlp.wrappedValue = Raon1DenseMLP(
                hiddenSize: config.hiddenSize,
                intermediateSize: config.intermediateSize,
                useSiTU: true,
                situ: situ
            )
        }
    }

    package func callAsFunction(
        _ streams: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?,
        effortAlpha: MLXArray?,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        let attnStage = selfAttnMHC.preNorm(streams, norm: inputLayerNorm)
        let attnOut = applyAttention(attnStage.normInput, mask: mask, cache: cache)
        let afterAttn = selfAttnMHC.combine(streams, update: attnOut, hRes: attnStage.hRes, hPost: attnStage.hPost)
        let mlpStage = mlpMHC.preNorm(afterAttn, norm: postAttentionLayerNorm)
        let mlpOut = applyMLP(mlpStage.normInput, effortAlpha: effortAlpha, probe: probe)
        return mlpMHC.combine(afterAttn, update: mlpOut, hRes: mlpStage.hRes, hPost: mlpStage.hPost)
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
        preconditionFailure("Unexpected attention module in Raon1MiniDecoderLayer")
    }

    private func applyMLP(_ x: MLXArray, effortAlpha: MLXArray?, probe: (any ForwardProbe)?) -> MLXArray {
        if let moe {
            return moe(x, alpha: steered ? effortAlpha : nil, probe: probe)
        }
        if let mlp {
            return mlp(x)
        }
        preconditionFailure("Unexpected MLP module in Raon1MiniDecoderLayer")
    }
}

public final class Raon1MiniInnerModel: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [Raon1MiniDecoderLayer]
    @ModuleInfo(key: "norm") var norm: RMSNorm

    let streamsCount: Int
    package let firstLinearIndex: Int?
    package let firstFullIndex: Int?

    public init(_ config: Raon1Configuration) {
        self.streamsCount = config.raonMhcStreams
        self._embedTokens.wrappedValue = Embedding(
            embeddingCount: config.vocabSize,
            dimensions: config.hiddenSize
        )
        let builtLayers = (0 ..< config.numHiddenLayers).map { index in
            Raon1MiniDecoderLayer(config, layerIdx: index)
        }
        self._layers.wrappedValue = builtLayers
        self._norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self.firstLinearIndex = builtLayers.firstIndex(where: \.isLinear)
        self.firstFullIndex = builtLayers.firstIndex { !$0.isLinear }
    }

    public func callAsFunction(
        _ inputs: MLXArray,
        cache: [KVCache]? = nil,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        let embeddings = embedTokens(inputs)
        let fullCache = firstFullIndex.flatMap { slot in
            cache.flatMap { slot < $0.count ? $0[slot] : nil }
        }
        let mlaMask = createAttentionMask(h: embeddings, cache: fullCache)
        let alpha = Self.extractEffortAlpha(cache, linearIndex: firstLinearIndex)
        var streams = broadcast(
            embeddings.expandedDimensions(axis: 2),
            to: [embeddings.dim(0), embeddings.dim(1), streamsCount, embeddings.dim(2)]
        )
        for (index, layer) in layers.enumerated() {
            let layerCache = cache.flatMap { index < $0.count ? $0[index] : nil }
            let layerMask: MLXFast.ScaledDotProductAttentionMaskMode = layer.isLinear ? .none : mlaMask
            streams = layer(streams, mask: layerMask, cache: layerCache, effortAlpha: alpha, probe: probe)
            streams = Raon1HelmertMHC.applyResidualProbe(probe, layer: index, streams: streams, dtype: embeddings.dtype)
        }
        return norm(Raon1HelmertMHC.collapseStreams(streams, dtype: embeddings.dtype))
    }

    private static func extractEffortAlpha(_ cache: [KVCache]?, linearIndex: Int?) -> MLXArray? {
        guard let linearIndex,
              let cache,
              linearIndex < cache.count,
              let rdaCache = cache[linearIndex] as? ArraysCache,
              let tail = rdaCache.state.last,
              tail.ndim == 1
        else {
            return nil
        }
        return tail.asType(.float32)
    }
}

public final class Raon1MiniModel: Module, LLMModel, KVCacheDimensionProvider, LoRAModel, BasaltProbableModel {
    public static let modelType = Raon1Configuration.miniModelType
    private static let maxPrefillChunkSize = 128

    public let vocabularySize: Int
    public let kvHeads: [Int]
    public let configuration: Raon1Configuration
    private var steeringMissing = false

    @ModuleInfo(key: "model") public var model: Raon1MiniInnerModel
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ config: Raon1Configuration) {
        self.configuration = config
        self.vocabularySize = config.vocabSize
        self.kvHeads = (0 ..< config.numHiddenLayers).map {
            config.isMLALayer($0) ? 1 : config.rdaNumHeads
        }
        self._model.wrappedValue = Raon1MiniInnerModel(config)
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

    public var reasoningEffortEnabled: Bool {
        configuration.reasoningEffortSteering != nil && !steeringMissing
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        forwardWithProbe(inputs, cache: cache, probe: nil)
    }

    package func forwardWithProbe(_ inputs: MLXArray, cache: [KVCache]?, probe: (any ForwardProbe)?) -> MLXArray {
        projectLogits(model(inputs, cache: cache, probe: probe))
    }

    public func prepare(
        _ input: LMInput,
        cache: [KVCache],
        state _: LMOutput.State? = nil,
        prefill: PrefillParameters = .init()
    ) throws -> PrepareResult {
        try Self.prepareChunked(
            input,
            cache: cache,
            prefill: prefill,
            forwardHidden: { model($0, cache: $1) },
            projectLogits: projectLogits
        )
    }

    private func projectLogits(_ hidden: MLXArray) -> MLXArray {
        if let lmHead {
            return lmHead(hidden)
        }
        return model.embedTokens.asLinear(hidden)
    }

    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        let steeringActive = reasoningEffortEnabled
        let defaultAlpha = steeringActive ? configuration.resolveEffortAlpha() : 0.0
        return try model.layers.enumerated().map { index, layer in
            guard layer.isLinear else {
                return try makeAttentionKVCache(parameters: parameters)
            }
            if steeringActive && index == model.firstLinearIndex {
                let cache = ArraysCache(size: 3)
                cache[2] = MLXArray([defaultAlpha])
                return cache
            }
            return ArraysCache(size: 2)
        }
    }

    public func setReasoningEffort(
        _ reasoningEffort: String? = nil,
        enableThinking: Bool? = nil,
        cache: [KVCache]
    ) {
        let alpha = configuration.resolveEffortAlpha(
            enableThinking: enableThinking,
            reasoningEffort: reasoningEffort
        )
        setEffortAlpha(alpha, cache: cache)
    }

    public func setEffortAlpha(_ alpha: Float, cache: [KVCache]) {
        guard let linearIndex = model.firstLinearIndex,
              linearIndex < cache.count,
              let rdaCache = cache[linearIndex] as? ArraysCache
        else {
            return
        }
        let current = rdaCache.state
        let existingSlot2: MLXArray? = if current.count >= 3 {
            current[2]
        } else if current.count == 1 && current[0].ndim == 1 {
            current[0]
        } else {
            nil
        }
        if rdaCache.offset > 0 {
            guard let existingSlot2, abs(existingSlot2.item(Float.self) - alpha) <= 1e-6 else {
                return
            }
        }
        let vector = MLXArray([alpha])
        if current.count >= 3 {
            rdaCache[2] = vector
        } else if existingSlot2 != nil {
            if rdaCache[0] != nil {
                rdaCache[0] = vector
            } else if rdaCache[1] != nil {
                rdaCache[1] = vector
            } else {
                rdaCache[2] = vector
            }
        } else if current.count == 2 && current[0].ndim >= 3 {
            rdaCache.state = current + [vector]
        }
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var out = configuration.sanitize(weights: weights)
        var missingSteering = false
        for layerIdx in 0 ..< configuration.numHiddenLayers where configuration.isSteeringLayer(layerIdx) {
            let key = "model.layers.\(layerIdx).moe.reasoning_effort_steering"
            if out[key] == nil {
                missingSteering = true
                out[key] = MLXArray.zeros([configuration.hiddenSize], dtype: .float32)
            }
        }
        steeringMissing = missingSteering
        FlintModel.quantizeModulesMatchingPackedWeights(in: self, weights: out)
        return out
    }
}

extension Raon1MiniModel {
    package static func prepareChunked(
        _ input: LMInput,
        cache: [KVCache],
        prefill: PrefillParameters,
        forwardHidden: (MLXArray, [KVCache]?) -> MLXArray,
        projectLogits: (MLXArray) -> MLXArray
    ) throws -> PrepareResult {
        let text = input.text
        let total = text.tokens.ndim > 0 ? text.tokens.dim(-1) : 0
        guard total > 0 else { return .tokens(text) }
        let activeCache: [KVCache]? = cache.isEmpty ? nil : cache
        let stepSize = prefill.resolvedStepSize(
            defaultStepSize: maxPrefillChunkSize,
            maximumStepSize: maxPrefillChunkSize
        )
        var processed = 0
        if total > stepSize, !cache.isEmpty {
            processed = try withPreparedCache(cache, lengths: text.sequenceLengths) {
                try prefill.forEachChunk(
                    total: total,
                    reserving: prefill.chunking == .remainder ? stepSize : 1,
                    defaultStepSize: maxPrefillChunkSize,
                    maximumStepSize: maxPrefillChunkSize
                ) { range in
                    let chunk = text[.ellipsis, range].tokens
                    let chunkBatch = chunk.ndim == 1 ? chunk[.newAxis] : chunk
                    _ = forwardHidden(chunkBatch, activeCache)
                    eval(cache.flatMap { $0.innerState() })
                }
            }
        }
        let tail = text[.ellipsis, processed...]
        let tailLength = tail.tokens.ndim > 0 ? tail.tokens.dim(-1) : 0
        guard prefill.lastRowLogitsOnly, tailLength > 1 else {
            return .tokens(tail)
        }
        let logits = withPreparedCache(cache, lengths: tail.sequenceLengths) {
            let tailBatch = tail.tokens.ndim == 1 ? tail.tokens[.newAxis] : tail.tokens
            let hidden = forwardHidden(tailBatch, activeCache)
            return projectLogits(hidden[.ellipsis, (-1)..., 0...])
        }
        prefill.progress?(total, total)
        return .logits(LMOutput(logits: logits))
    }
}
