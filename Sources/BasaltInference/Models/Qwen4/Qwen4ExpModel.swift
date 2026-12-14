import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

package final class Qwen4ExpSparseMoeBlock: Module, UnaryLayer {
    let topK: Int
    let normTopkProb: Bool

    @ModuleInfo(key: "gate") var gate: Linear
    @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchGLU
    @ModuleInfo(key: "shared_expert") var sharedExpert: Qwen4MLP?
    @ModuleInfo(key: "shared_expert_gate") var sharedExpertGate: Linear?

    package init(_ config: Qwen4ExpConfiguration) {
        let hidden = config.base.hiddenSize
        self.topK = config.numExpertsPerToken
        self.normTopkProb = config.normTopkProb
        self._gate.wrappedValue = Linear(hidden, config.numExperts, bias: false)
        self._switchMLP.wrappedValue = SwitchGLU(
            inputDims: hidden,
            hiddenDims: config.moeIntermediateSize,
            numExperts: config.numExperts
        )
        if config.sharedExpertIntermediateSize > 0 {
            self._sharedExpert.wrappedValue = Qwen4MLP(
                hiddenSize: hidden,
                intermediateSize: config.sharedExpertIntermediateSize
            )
            self._sharedExpertGate.wrappedValue = Linear(hidden, 1, bias: false)
        } else {
            self._sharedExpert.wrappedValue = nil
            self._sharedExpertGate.wrappedValue = nil
        }
        super.init()
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        forward(x, layerIdx: 0, probe: nil)
    }

    package func forward(_ x: MLXArray, layerIdx: Int, probe: (any ForwardProbe)?) -> MLXArray {
        let rawLogits = gate(x)
        let (logits, masked) = probe.map { Qwen4ForwardProbe.maskRouterLogits(rawLogits, layerIdx: layerIdx, probe: $0) } ?? (rawLogits, false)
        let (indices, weights): (MLXArray, MLXArray)
        if !training, !masked, FusedMoERouterKernel.supports(logits, k: topK) {
            let r = FusedMoERouterKernel.route(logits, k: topK, normTopkProb: normTopkProb, softmaxBeforeTopK: true, weightDType: .float32)
            (indices, weights) = (r.indices, r.weights)
        } else {
            let r = LatentMoEReduction.routeSoftmax(logits: logits, topK: topK, normTopkProb: normTopkProb)
            (indices, weights) = (r.indices, r.weights)
        }
        probe?.routerTopK(layer: layerIdx, indices: indices, gates: weights)
        let expertOut = switchMLP(x, indices)
        let sharedOut = sharedExpert?(x)
        let sharedGateLogit = sharedOut != nil ? sharedExpertGate?(x) : nil
        if !training,
           let fused = Qwen4FusedOps.moeReduceAddSharedGPU(
               expertOut: expertOut, weights: weights, sharedOut: sharedOut, sharedGate: sharedGateLogit
           ) {
            return fused
        }
        let out = (expertOut.asType(.float32) * weights.expandedDimensions(axis: -1)).sum(axis: -2).asType(x.dtype)
        guard let sharedOut else { return out }
        if let sharedGateLogit {
            return out + sigmoid(sharedGateLogit.asType(.float32)).asType(sharedOut.dtype) * sharedOut
        }
        return out + sharedOut
    }
}

package final class Qwen4ExpDecoderLayer: Module {
    let layerIdx: Int
    let isLinear: Bool
    let hcCount: Int
    let hasEngramPLE: Bool

    @ModuleInfo(key: "linear_attn") var linearAttn: Qwen4GatedDeltaNet?
    @ModuleInfo(key: "self_attn") var selfAttn: Qwen4Attention?
    @ModuleInfo(key: "mlp") var mlp: Module
    @ModuleInfo(key: "attn_hyper_connection") var attnHyperConnection: Qwen4GatedResidual
    @ModuleInfo(key: "mlp_hyper_connection") var mlpHyperConnection: Qwen4GatedResidual
    @ModuleInfo(key: "ple") var ple: Module?

    package init(_ config: Qwen4ExpConfiguration, layerIdx: Int) {
        self.layerIdx = layerIdx
        self.isLinear = config.base.isLinearLayer(layerIdx)
        self.hcCount = config.base.hcCount
        if isLinear {
            self._linearAttn.wrappedValue = Qwen4GatedDeltaNet(config.base)
        } else {
            self._selfAttn.wrappedValue = Qwen4Attention(config.base)
        }
        self._mlp.wrappedValue = Self.makeMLP(config, layerIdx: layerIdx)
        self._attnHyperConnection.wrappedValue = Qwen4GatedResidual(config.base)
        self._mlpHyperConnection.wrappedValue = Qwen4GatedResidual(config.base)
        if let pleOrderIdx = config.engramPLEOrderIndex(for: layerIdx) {
            self._ple.wrappedValue = Qwen4MoePLEBlock(config, pleLayerIndex: pleOrderIdx)
            self.hasEngramPLE = true
        } else if config.hasPLE(at: layerIdx) {
            self._ple.wrappedValue = Qwen4ExpPLEBlock(config)
            self.hasEngramPLE = false
        } else {
            self._ple.wrappedValue = nil
            self.hasEngramPLE = false
        }
        super.init()
    }

    private static func makeMLP(_ config: Qwen4ExpConfiguration, layerIdx: Int) -> Module {
        guard config.isMoELayer(layerIdx) else { return Qwen4MLP(config.base) }
        guard let latentSize = config.latentSize else { return Qwen4ExpSparseMoeBlock(config) }
        return GroupLatentMoEMixer(
            config: GroupLatentMoEConfig(
                dimensions: .init(
                    hiddenSize: config.base.hiddenSize,
                    latentSize: latentSize,
                    moeIntermediateSize: config.moeIntermediateSize,
                    sharedExpertIntermediateSize: config.sharedExpertIntermediateSize
                ),
                routing: .init(
                    numExperts: config.numExperts,
                    numGroups: config.latentGroups,
                    topK: config.numExpertsPerToken,
                    normTopkProb: config.normTopkProb
                )
            ),
            expertLabels: config.expertLabels
        )
    }

    package func callAsFunction(
        _ hyperStates: MLXArray,
        cos: MLXArray,
        sin: MLXArray,
        tokenIds: MLXArray?,
        cache: KVCache?,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        if let engramPLE = ple as? Qwen4MoePLEBlock,
           let tokenIds,
           let gdnCache = cache as? Qwen4GDNCache,
           !gdnCache.suppressMultiStepCheckpoints,
           let linearAttn,
           hyperStates.dim(1) > 1,
           hyperStates.dim(1) <= Qwen4GDNCache.maximumRewind,
           gdnCache.offset > 0
        {
            return forwardMultiStepEngram(
                hyperStates, engramPLE: engramPLE, tokenIds: tokenIds,
                linearAttn: linearAttn, gdnCache: gdnCache, probe: probe
            )
        }
        let current = applyPLE(hyperStates, tokenIds: tokenIds, dtype: hyperStates.dtype, cache: cache)
        let attnMix = attnHyperConnection.mix(current)
        let attnOut: MLXArray
        if let linearAttn {
            attnOut = linearAttn(attnMix.mixed, cache: cache, layerIdx: layerIdx, probe: probe)
        } else if let selfAttn {
            attnOut = selfAttn(attnMix.mixed, cos: cos, sin: sin, cache: cache, layerIdx: layerIdx, probe: probe)
        } else {
            preconditionFailure("Qwen4ExpDecoderLayer missing attention module")
        }
        let afterAttn = Qwen4GatedResidual.combine(
            hyperInput: current,
            sublayerOutput: attnOut,
            injectionWeights: attnMix.injectionWeights!
        )
        return applyMLP(afterAttn, probe: probe)
    }

    private func applyPLE(_ hyperStates: MLXArray, tokenIds: MLXArray?, dtype: DType, cache: KVCache?) -> MLXArray {
        if let engramPLE = ple as? Qwen4MoePLEBlock, let tokenIds {
            prepareSingleOrPrefillCheckpoint(steps: hyperStates.dim(1), cache: cache)
            return hyperStates + engramPLE(hyperStates, tokenIds: tokenIds, cache: cache)
        }
        if let legacyPLE = ple as? Qwen4ExpPLEBlock, let tokenIds {
            let previousTokens = (cache as? any Qwen4PLEHistoryCache)?.pleHistory.rows ?? []
            let pleOut = legacyPLE(tokenIds, previousTokens: previousTokens, dtype: dtype)
            return hyperStates + MLX.tiled(pleOut, repetitions: [1, 1, hcCount])
        }
        return hyperStates
    }

    private func applyMLP(_ afterAttn: MLXArray, probe: (any ForwardProbe)?) -> MLXArray {
        let mlpMix = mlpHyperConnection.mix(afterAttn)
        let mlpOut = Qwen4ForwardProbe.forwardMLP(mlp, input: mlpMix.mixed, layerIdx: layerIdx, probe: probe)
        return Qwen4GatedResidual.combine(
            hyperInput: afterAttn,
            sublayerOutput: mlpOut,
            injectionWeights: mlpMix.injectionWeights!
        )
    }

    private func prepareSingleOrPrefillCheckpoint(steps: Int, cache: KVCache?) {
        guard let gdnCache = cache as? Qwen4GDNCache else { return }
        if steps == 1 {
            if !gdnCache.hasCheckpoints {
                gdnCache.resetCheckpoints(savingCurrent: true)
            }
        } else {
            gdnCache.resetCheckpoints(savingCurrent: false)
        }
    }

    private func forwardMultiStepEngram(
        _ hyperStates: MLXArray,
        engramPLE: Qwen4MoePLEBlock,
        tokenIds: MLXArray,
        linearAttn: Qwen4GatedDeltaNet,
        gdnCache: Qwen4GDNCache,
        probe: (any ForwardProbe)?
    ) -> MLXArray {
        let steps = hyperStates.dim(1)
        gdnCache.resetCheckpoints(savingCurrent: true)
        var afterAttnPieces: [MLXArray] = []
        afterAttnPieces.reserveCapacity(steps)
        for idx in 0 ..< steps {
            let hSlice = hyperStates[0..., idx ..< (idx + 1), 0...]
            let tSlice = tokenIds[0..., idx ..< (idx + 1)]
            let hWithPLE = hSlice + engramPLE(hSlice, tokenIds: tSlice, cache: gdnCache)
            let attnMix = attnHyperConnection.mix(hWithPLE)
            let attnOut = linearAttn.forwardStep(attnMix.mixed, cache: gdnCache, mask: nil, useKernel: nil)
            afterAttnPieces.append(
                Qwen4GatedResidual.combine(
                    hyperInput: hWithPLE,
                    sublayerOutput: attnOut,
                    injectionWeights: attnMix.injectionWeights!
                )
            )
            gdnCache.pushCheckpoint()
        }
        let afterAttn = concatenated(afterAttnPieces, axis: 1)
        return applyMLP(afterAttn, probe: probe)
    }
}

public final class Qwen4ExpTextModel: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [Qwen4ExpDecoderLayer]
    @ModuleInfo(key: "hyper_connection_mixer") var hyperConnectionMixer: Qwen4GatedResidual

    let configuration: Qwen4ExpConfiguration
    let rotaryEmb: Qwen4RotaryEmbedding
    let hcCount: Int
    private let firstIndexedIndex: Int?
    private var attachedRowStoreLayers: Set<Int> = []
    package var loopBridge: Qwen4LoopBridge? = nil

    package var hasAttachedNGramRowStore: Bool { !attachedRowStoreLayers.isEmpty }

    public init(_ config: Qwen4ExpConfiguration) {
        self.configuration = config
        self.hcCount = config.base.hcCount
        self.rotaryEmb = Qwen4RotaryEmbedding(config.base)
        self._embedTokens.wrappedValue = Embedding(
            embeddingCount: config.base.vocabSize,
            dimensions: config.base.hiddenSize
        )
        let built = (0 ..< config.base.numHiddenLayers).map { Qwen4ExpDecoderLayer(config, layerIdx: $0) }
        self._layers.wrappedValue = built
        self._hyperConnectionMixer.wrappedValue = Qwen4GatedResidual(config.base, useCombine: false)
        self.firstIndexedIndex = built.firstIndex { !$0.isLinear }
        super.init()
    }

    public func callAsFunction(
        _ inputs: MLXArray,
        cache: [KVCache]? = nil,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        let normalized = inputs.ndim == 1 ? inputs.reshaped(1, -1) : inputs
        return forward(
            embeds: embedTokens(normalized),
            pleInputIds: normalized,
            positionIds: nil,
            cache: cache,
            probe: probe
        )
    }

    public func callAsFunction(
        inputsEmbeds: MLXArray,
        pleInputIds: MLXArray?,
        positionIds: MLXArray? = nil,
        cache: [KVCache]? = nil,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        let normalizedIds = pleInputIds.map { $0.ndim == 1 ? $0.reshaped(1, -1) : $0 }
        return forward(
            embeds: inputsEmbeds,
            pleInputIds: normalizedIds,
            positionIds: positionIds,
            cache: cache,
            probe: probe
        )
    }

    private func forward(
        embeds: MLXArray,
        pleInputIds: MLXArray?,
        positionIds: MLXArray?,
        cache: [KVCache]?,
        probe: (any ForwardProbe)?
    ) -> MLXArray {
        let legacyPLECache = prepareLegacyPLE(tokenIds: pleInputIds, cache: cache)
        let b = embeds.dim(0)
        let s = embeds.dim(1)
        let pastOffset = firstIndexedIndex.flatMap { idx in
            let slot = firstPassCacheIndex(forLayer: idx)
            return cache.flatMap { slot < $0.count ? $0[slot].offset : nil }
        } ?? 0
        let pos = positionIds ?? broadcast(
            MLXArray(Int32(pastOffset) ..< Int32(pastOffset + s)).reshaped(1, s),
            to: [b, s]
        )
        let (cos, sin) = rotaryEmb.cosSin(positions: pos, dtype: embeds.dtype)

        var hyper = MLX.tiled(embeds, repetitions: [1, 1, hcCount])
        if let loopBridge, loopBridge.config.numPasses > 1 {
            hyper = forwardLooped(
                loopBridge,
                initialHyper: hyper,
                inputs: LoopedForwardInputs(
                    cos: cos,
                    sin: sin,
                    tokenIds: pleInputIds,
                    dtype: embeds.dtype,
                    cache: cache,
                    probe: probe
                )
            )
        } else {
            for (index, layer) in layers.enumerated() {
                let layerCache = cache.flatMap { index < $0.count ? $0[index] : nil }
                hyper = layer(hyper, cos: cos, sin: sin, tokenIds: pleInputIds, cache: layerCache, probe: probe)
                if let probe {
                    hyper = probe.residual(layer: index, hyper)
                }
            }
        }
        if let legacyPLECache, let pleInputIds, configuration.pleNGramSize > 1 {
            let limit = configuration.pleNGramSize - 1 + Qwen4GDNCache.maximumRewind
            legacyPLECache.pleHistory.append(pleInputIds, limit: limit)
        }
        return hyperConnectionMixer.mix(hyper).mixed
    }

    private func prepareLegacyPLE(tokenIds: MLXArray?, cache: [KVCache]?) -> (any Qwen4PLEHistoryCache)? {
        guard configuration.pleMode == .legacySharded, let tokenIds else { return nil }
        let pleIndex = configuration.pleLayerIdx
        guard pleIndex >= 0, pleIndex < layers.count, let legacyPLE = layers[pleIndex].ple as? Qwen4ExpPLEBlock else {
            return nil
        }
        let pleCache = cache.flatMap { pleIndex < $0.count ? $0[pleIndex] : nil } as? any Qwen4PLEHistoryCache
        let previousTokens = pleCache?.pleHistory.rows ?? []
        legacyPLE.beginStepPrefetch(tokenIds: tokenIds, previousTokens: previousTokens)
        return pleCache
    }

    package func attachNGramRowStore(_ store: NGramRowStore?, layerIdx: Int? = nil) {
        if let layerIdx {
            attachRowStore(store, atLayerIdx: layerIdx)
            return
        }
        if configuration.pleMode == .engramMultiHead {
            let indices = configuration.engramPLELayerIndices
            if store == nil {
                for idx in indices { attachRowStore(nil, atLayerIdx: idx) }
                return
            }
            precondition(
                indices.count <= 1,
                "Qwen4ExpTextModel.attachNGramRowStore requires an explicit layerIdx when pleLayerIds has \(indices.count) layers"
            )
            if let idx = indices.first {
                attachRowStore(store, atLayerIdx: idx)
            }
            return
        }
        attachRowStore(store, atLayerIdx: configuration.pleLayerIdx)
    }

    private func attachRowStore(_ store: NGramRowStore?, atLayerIdx targetIdx: Int) {
        guard targetIdx >= 0, targetIdx < layers.count else { return }
        if let engram = layers[targetIdx].ple as? Qwen4MoePLEBlock {
            engram.attachRowStore(store)
        } else if let legacy = layers[targetIdx].ple as? Qwen4ExpPLEBlock {
            legacy.attachRowStore(store)
        } else {
            return
        }
        if store != nil {
            attachedRowStoreLayers.insert(targetIdx)
        } else {
            attachedRowStoreLayers.remove(targetIdx)
        }
    }

    package func newLayerCaches() -> [any KVCache] {
        if let loopBridge, loopBridge.config.numPasses > 1 {
            return loopedLayerCaches(bridge: loopBridge)
        }
        return layers.map { layer in
            if layer.isLinear {
                return Qwen4GDNCache()
            }
            return Qwen4QSACache(compressRatio: configuration.base.indexerCompressRatio)
        }
    }
}

public final class Qwen4ExpModel: Module, LLMModel, KVCacheDimensionProvider, LoRAModel, BasaltProbableModel, Qwen4PLEHost {
    public static let modelType = "qwen4_exp"
    public static let latentModelType = "qwen4_exp_latent"
    public static let edgeModelType = "qwen4_edge"
    public static let moeModelType = "qwen4_moe"
    public static let moeTextModelType = "qwen4_moe_text"
    public static let supportedModelTypes = [modelType, latentModelType, edgeModelType, moeModelType, moeTextModelType]

    public let vocabularySize: Int
    public let kvHeads: [Int]
    public let configuration: Qwen4ExpConfiguration

    @ModuleInfo(key: "model") public var model: Qwen4ExpTextModel
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ config: Qwen4ExpConfiguration) {
        self.configuration = config
        self.vocabularySize = config.base.vocabSize
        self.kvHeads = (0 ..< config.base.numHiddenLayers).map { index in
            config.base.isLinearLayer(index) ? config.base.linearNumValueHeads : config.base.numKeyValueHeads
        }
        self._model.wrappedValue = Qwen4ExpTextModel(config)
        if !config.base.tieWordEmbeddings {
            self._lmHead.wrappedValue = Linear(config.base.hiddenSize, config.base.vocabSize, bias: false)
        }
        super.init()
    }

    public convenience init(configurationData data: Data) throws {
        let config = try JSONDecoder.json5().decode(Qwen4ExpConfiguration.self, from: data).validated()
        self.init(config)
    }

    public var loraLayers: [Module] { model.layers }
    package var pleConfiguration: Qwen4ExpConfiguration { configuration }

    package func attachNGramRowStore(_ store: NGramRowStore?) {
        model.attachNGramRowStore(store, layerIdx: nil)
    }

    package func attachNGramRowStore(_ store: NGramRowStore?, layerIdx: Int?) {
        model.attachNGramRowStore(store, layerIdx: layerIdx)
    }

    package func prefetchPLE(tokenIds: MLXArray, previousToken: Int32 = 0, cache: [KVCache]? = nil) {
        let layerIdx = configuration.pleLayerIdx
        guard layerIdx >= 0, layerIdx < model.layers.count,
              let legacy = model.layers[layerIdx].ple as? Qwen4ExpPLEBlock else { return }
        let prev = (cache.flatMap { layerIdx < $0.count ? $0[layerIdx] : nil } as? any Qwen4PLEHistoryCache)?.pleHistory.rows ?? []
        legacy.beginStepPrefetch(tokenIds: tokenIds, previousToken: previousToken, previousTokens: prev)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        forwardWithProbe(inputs, cache: cache, probe: currentBasaltForwardProbe)
    }

    public func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
        let hidden = model(input.tokens, cache: cache, probe: currentBasaltForwardProbe)
        let logits = projectLogits(hidden)
        guard state?[mtpEmitFlagKey] ?? false else { return LMOutput(logits: logits) }
        var outState = state ?? LMOutput.State()
        outState[mtpLastHiddenStatesKey] = hidden
        outState[mtpSharedKVStatesKey] = [:]
        outState[mtpSharedKVOffsetsKey] = [:]
        outState[mtpSharedKVSourceIndicesKey] = [:]
        return LMOutput(logits: logits, state: outState)
    }

    package func projectLogits(_ hidden: MLXArray) -> MLXArray {
        if let lmHead {
            return lmHead(hidden)
        }
        return model.embedTokens.asLinear(hidden)
    }

    package func forwardWithProbe(_ inputs: MLXArray, cache: [KVCache]?, probe: (any ForwardProbe)?) -> MLXArray {
        projectLogits(model(inputs, cache: cache, probe: probe ?? currentBasaltForwardProbe))
    }

    public func newCache(parameters _: GenerateParameters?) throws -> [any KVCache] {
        model.newLayerCaches()
    }

    public func prepare(
        _ input: LMInput,
        cache: [any KVCache],
        state: LMOutput.State?,
        prefill: PrefillParameters
    ) throws -> PrepareResult {
        if state?[mtpEmitFlagKey] == true {
            return try Qwen4Model.prepareTextInput(model: self, input: input, cache: cache, state: state, prefill: prefill)
        }
        return try Qwen4Model.withPrefillGDNMode(cache) {
            try runPrefillPrepare(input: input, cache: cache, state: state, prefill: prefill)
        }
    }

    private func runPrefillPrepare(
        input: LMInput,
        cache: [any KVCache],
        state: LMOutput.State?,
        prefill: PrefillParameters
    ) throws -> PrepareResult {
        let stepSize = prefill.resolvedStepSize()
        let y = input.text
        let singleRow = y.tokens.ndim <= 1 || (y.tokens.ndim == 2 && y.tokens.dim(0) == 1)
        let flatTokens = y.tokens.ndim == 2 && singleRow ? y.tokens[0] : y.tokens
        let flatMask = y.mask.map { $0.ndim >= 2 && singleRow ? $0[0] : $0 }
        let total = flatTokens.ndim == 0 ? 0 : flatTokens.dim(-1)
        let activeCache = cache.isEmpty ? nil : cache
        var processed = 0
        if total > stepSize {
            let reserved = prefill.chunking == .remainder ? stepSize : 1
            processed = try withPreparedCache(cache, lengths: y.sequenceLengths) {
                try prefill.forEachChunk(total: total, reserving: reserved) { range in
                    let chunk = Qwen4Model.slicedTextInput(tokens: flatTokens, mask: flatMask, singleRow: singleRow, range: range).batchedForForward
                    _ = model(chunk.tokens, cache: activeCache, probe: currentBasaltForwardProbe)
                    asyncEval(cache)
                }
            }
            if processed > 0 { eval(cache) }
        }
        let tail = processed > 0
            ? Qwen4Model.slicedTextSuffix(tokens: flatTokens, mask: flatMask, singleRow: singleRow, from: processed)
            : LMInput.Text(tokens: flatTokens, mask: flatMask)
        let tailLength = tail.tokens.ndim > 0 ? tail.tokens.dim(-1) : 0
        guard prefill.lastRowLogitsOnly, tailLength > 1 else {
            return .tokens(tail)
        }
        let logits = withPreparedCache(cache, lengths: tail.sequenceLengths) {
            let hidden = model(tail.batchedForForward.tokens, cache: activeCache, probe: currentBasaltForwardProbe)
            return projectLogits(hidden[.ellipsis, (-1)..., 0...])
        }
        prefill.progress?(total, total)
        return .logits(LMOutput(logits: logits, state: state))
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var mapped = Qwen4Checkpoint.sanitizeText(
            weights,
            config: configuration.base,
            pleConvKernelSize: configuration.pleConvKernelSize
        )
        Qwen4Checkpoint.dequantizeBlockFP8(&mapped, configuredBlockSize: configuration.fp8BlockSize)
        Qwen4Checkpoint.sanitizeMoEAndPLE(&mapped, config: configuration, textPrefix: "model")
        FlintModel.quantizeModulesMatchingPackedWeights(in: self, weights: mapped)
        return mapped
    }
}

extension Qwen4ExpModel: Qwen4LoopedBridgeHost {
    package var loopBaseConfiguration: Qwen4ExpConfiguration { configuration }

    package func setLoopBridge(_ bridge: Qwen4LoopBridge?) throws(BasaltError) {
        if let bridge {
            try bridge.config.validated(
                numLayers: configuration.base.numHiddenLayers,
                modelHCCount: configuration.base.hcCount,
                modelHiddenSize: configuration.base.hiddenSize,
                pleLayerIndices: configuration.pleMode == .engramMultiHead
                    ? configuration.engramPLELayerIndices
                    : (configuration.pleMode == .legacySharded ? [configuration.pleLayerIdx] : [])
            )
        }
        model.loopBridge = bridge
    }
}

extension Qwen4ExpModel: SpeculativeCacheRewindModel {
    public var maximumNativeTargetCacheRewind: Int {
        min(Qwen4GDNCache.maximumRewind, Qwen4QSACache.maximumRewind)
    }
}

extension Qwen4PLEHost {
    var hasAttachedNGramRowStore: Bool {
        if let textHost = self as? Qwen4ExpModel {
            return textHost.model.hasAttachedNGramRowStore
        }
        if let vlHost = self as? Qwen4MoeVLModel {
            return vlHost.model.languageModel.hasAttachedNGramRowStore
        }
        return false
    }
}
