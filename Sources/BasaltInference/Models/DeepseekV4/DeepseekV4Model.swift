import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

package final class DeepseekV4MLP: Module, UnaryLayer {
    let swigluLimit: Float?
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    package init(hiddenSize: Int, intermediateSize: Int, swigluLimit: Float? = nil, bias: Bool = false) {
        self.swigluLimit = swigluLimit
        self._gateProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: bias)
        self._upProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: bias)
        self._downProj.wrappedValue = Linear(intermediateSize, hiddenSize, bias: bias)
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(DeepseekV4Activation.swiglu(gate: gateProj(x), up: upProj(x), limit: swigluLimit))
    }
}

package final class DeepseekV4SwitchGLU: Module {
    let swigluLimit: Float?
    @ModuleInfo(key: "gate_proj") var gateProj: SwitchLinear
    @ModuleInfo(key: "up_proj") var upProj: SwitchLinear
    @ModuleInfo(key: "down_proj") var downProj: SwitchLinear

    package init(inputDims: Int, hiddenDims: Int, numExperts: Int, swigluLimit: Float? = nil, expertDType: DType? = nil) {
        self.swigluLimit = swigluLimit
        self._gateProj.wrappedValue = Self.makeSwitchLinear(
            inputDims: inputDims, outputDims: hiddenDims, numExperts: numExperts, expertDType: expertDType)
        self._upProj.wrappedValue = Self.makeSwitchLinear(
            inputDims: inputDims, outputDims: hiddenDims, numExperts: numExperts, expertDType: expertDType)
        self._downProj.wrappedValue = Self.makeSwitchLinear(
            inputDims: hiddenDims, outputDims: inputDims, numExperts: numExperts, expertDType: expertDType)
    }

    private static func makeSwitchLinear(
        inputDims: Int, outputDims: Int, numExperts: Int, expertDType: DType?
    ) -> SwitchLinear {
        guard let expertDType, expertDType.isFloatingPoint else {
            return SwitchLinear(inputDims: inputDims, outputDims: outputDims, numExperts: numExperts, bias: false)
        }
        let scale = sqrt(1.0 / Float(inputDims))
        let weight = MLXRandom.uniform(low: -scale, high: scale, [numExperts, outputDims, inputDims]).asType(expertDType)
        return SwitchLinear(inputDims: inputDims, outputDims: outputDims, numExperts: numExperts, weight: weight)
    }

    package func callAsFunction(_ x: MLXArray, _ indices: MLXArray) -> MLXArray {
        let origDType = x.dtype
        var input = x
        if !(gateProj is any Quantized),
           let wDType = gateProj.parameters().flattened().first(where: { $0.0 == "weight" })?.1.dtype,
           wDType.isFloatingPoint, input.dtype != wDType {
            input = input.asType(wDType)
        }
        var expanded = MLX.expandedDimensions(input, axes: [-2, -3])
        let doSort = indices.size >= 64
        var idx = indices
        var inverseOrder = MLXArray()
        if doSort { (expanded, idx, inverseOrder) = gatherSort(x: expanded, indices: indices) }
        let activated = DeepseekV4Activation.swiglu(
            gate: gateProj(expanded, idx, sortedIndices: doSort),
            up: upProj(expanded, idx, sortedIndices: doSort),
            limit: swigluLimit
        )
        var out = downProj(activated, idx, sortedIndices: doSort)
        if doSort { out = scatterUnsort(x: out, invOrder: inverseOrder, shape: indices.shape) }
        return out.squeezed(axis: -2).asType(origDType)
    }
}

package enum DeepseekV4Router {
    package static func route(
        logits: MLXArray,
        expertBias: MLXArray?,
        config: DeepseekV4Configuration,
        expertMask: MLXArray? = nil
    ) -> FusedMoERouterOutput {
        let k = min(max(1, config.numExpertsPerTok), max(1, logits.dim(-1)))
        let z = logits.asType(.float32)
        var safeZ = MLX.where(isNaN(z), MLXArray(-Float.infinity, dtype: .float32), z)
        let scores: MLXArray
        if config.scoringFunc == "softmax" {
            if let expertMask { safeZ = MLX.where(expertMask .> 0, safeZ, MLXArray(-Float.infinity, dtype: .float32)) }
            scores = FusedMoERouterKernel.safeSoftmax(safeZ)
        } else {
            scores = sigmoid(safeZ)
        }
        return selectTopK(scores: scores, expertBias: expertBias, config: config, k: k, expertMask: expertMask)
    }

    private static func selectTopK(
        scores rawScores: MLXArray, expertBias: MLXArray?, config: DeepseekV4Configuration, k: Int, expertMask: MLXArray?
    ) -> FusedMoERouterOutput {
        var (scores, choice) = (rawScores, expertBias.map { rawScores + MLX.where(isFinite($0.asType(.float32)), $0.asType(.float32), MLXArray(Float(0))) } ?? rawScores)
        if let expertMask {
            let keep = expertMask .> 0
            (scores, choice) = (MLX.where(keep, scores, MLXArray(Float(0), dtype: .float32)), MLX.where(keep, choice, MLXArray(-Float.infinity, dtype: .float32)))
        }
        if let nGroup = config.nGroup, let topkGroup = config.topkGroup, nGroup > 1, nGroup > topkGroup {
            choice = maskInactiveGroups(choice, nGroup: nGroup, topkGroup: topkGroup)
        }
        let indices = stopGradient(argSort(-choice, axis: -1)[.ellipsis, ..<k]).asType(.int32)
        var selected = takeAlong(scores, indices, axis: -1)
        if config.normTopkProb { selected = selected / (selected.sum(axis: -1, keepDims: true) + MLXArray(Float(1e-20), dtype: .float32)) }
        let weighted = config.routedScalingFactor == 1.0 ? selected : (selected * config.routedScalingFactor)
        return FusedMoERouterOutput(indices: indices, weights: weighted)
    }

    private static func maskInactiveGroups(_ choice: MLXArray, nGroup: Int, topkGroup: Int) -> MLXArray {
        let perGroup = choice.dim(-1) / max(1, nGroup)
        let prefix = Array(choice.shape.dropLast())
        let grouped = choice.reshaped(prefix + [nGroup, perGroup])
        let groupScores = MLX.top(grouped, k: min(2, perGroup), axis: -1).sum(axis: -1, keepDims: true)
        let dropCount = nGroup - topkGroup
        let dropIdx = stopGradient(argPartition(groupScores, kth: dropCount - 1, axis: -2)[.ellipsis, ..<dropCount, 0...])
        return putAlong(grouped, broadcast(dropIdx, to: prefix + [dropCount, perGroup]), values: MLXArray(-Float.infinity, dtype: grouped.dtype), axis: -2).reshaped(choice.shape)
    }
}

package final class DeepseekV4MoEGate: Module {
    let config: DeepseekV4Configuration
    @ParameterInfo(key: "weight") var weight: MLXArray
    @ParameterInfo(key: "e_score_correction_bias") var eScoreCorrectionBias: MLXArray?

    package init(_ config: DeepseekV4Configuration) {
        self.config = config
        self._weight.wrappedValue = MLXRandom.normal([config.nRoutedExperts, config.hiddenSize], dtype: .float32) * Float(0.02)
        if config.usesExpertBias { self._eScoreCorrectionBias.wrappedValue = MLXArray.zeros([config.nRoutedExperts], dtype: .float32) }
    }

    package func callAsFunction(_ x: MLXArray, layerIdx: Int, probe: (any ForwardProbe)?) -> FusedMoERouterOutput {
        let logits = matmul(x.asType(.float32), weight.asType(.float32).T)
        probe?.routerLogits(layer: layerIdx, logits)
        let routed = DeepseekV4Router.route(logits: logits, expertBias: eScoreCorrectionBias, config: config, expertMask: probe?.expertMask(layer: layerIdx))
        probe?.routerTopK(layer: layerIdx, indices: routed.indices, gates: routed.weights)
        return routed
    }
}

package final class DeepseekV4SparseMoE: Module, UnaryLayer {
    let layerIdx: Int
    let isHashRouted: Bool
    let numExperts: Int
    let topK: Int
    let normTopkProb: Bool
    let routedScalingFactor: Float
    @ModuleInfo(key: "gate") var gate: DeepseekV4MoEGate?
    @ModuleInfo(key: "switch_mlp") var switchMLP: DeepseekV4SwitchGLU
    @ModuleInfo(key: "shared_experts") var sharedExperts: DeepseekV4MLP?

    package init(_ config: DeepseekV4Configuration, layerIdx: Int) {
        self.layerIdx = layerIdx
        self.isHashRouted = config.isHashRoutedLayer(layerIdx)
        self.numExperts = config.nRoutedExperts
        self.topK = min(config.numExpertsPerTok, max(1, config.nRoutedExperts))
        self.normTopkProb = config.normTopkProb
        self.routedScalingFactor = config.routedScalingFactor
        if !self.isHashRouted { self._gate.wrappedValue = DeepseekV4MoEGate(config) }
        self._switchMLP.wrappedValue = DeepseekV4SwitchGLU(
            inputDims: config.hiddenSize, hiddenDims: config.moeIntermediateSize, numExperts: config.nRoutedExperts,
            swigluLimit: config.swigluLimit, expertDType: DeepseekV4Activation.resolveDType(config.expertDType)
        )
        if config.nSharedExperts > 0 {
            self._sharedExperts.wrappedValue = DeepseekV4MLP(
                hiddenSize: config.hiddenSize, intermediateSize: config.resolvedSharedExpertIntermediateSize, swigluLimit: config.swigluLimit
            )
        }
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray { callAsFunction(x, tokenIDs: nil, probe: nil) }

    package func callAsFunction(_ x: MLXArray, tokenIDs: MLXArray?, probe: (any ForwardProbe)?) -> MLXArray {
        let routed = isHashRouted ? hashRoute(x: x, tokenIDs: tokenIDs, probe: probe) : (gate?(x, layerIdx: layerIdx, probe: probe) ?? hashRoute(x: x, tokenIDs: tokenIDs, probe: probe))
        var out = (switchMLP(x, routed.indices).asType(.float32) * routed.weights.expandedDimensions(axis: -1)).sum(axis: -2).asType(x.dtype)
        if let sharedExperts { out = out + sharedExperts(x) }
        return out
    }

    private func hashRoute(x: MLXArray, tokenIDs: MLXArray?, probe: (any ForwardProbe)?) -> FusedMoERouterOutput {
        let prefix = Array(x.shape.dropLast())
        let count = prefix.reduce(1, *)
        let k = min(max(1, topK), max(1, numExperts))
        let flatIndices = (tokenIDs.map { $0.size == count } ?? false) ? hashTokenIndices(tokenIDs!, count: count, k: k) : hashHiddenIndices(x, count: count, k: k)
        let indices = MLXArray(flatIndices, prefix + [k])
        let baseWeight = (normTopkProb ? (1.0 / Float(k)) : 1.0) * routedScalingFactor
        var weights = MLXArray.full(prefix + [k], values: MLXArray(baseWeight, dtype: .float32))
        if let mask = probe?.expertMask(layer: layerIdx) {
            let keep = takeAlong(broadcast(mask.asType(.float32), to: prefix + [numExperts]), indices, axis: -1) .> 0
            weights = MLX.where(keep, weights, MLXArray(Float(0), dtype: .float32))
        }
        probe?.routerTopK(layer: layerIdx, indices: indices, gates: weights)
        return FusedMoERouterOutput(indices: indices, weights: weights)
    }

    private func hashTokenIndices(_ tokenIDs: MLXArray, count: Int, k: Int) -> [Int32] {
        let idTensor = tokenIDs.asType(.int32).reshaped(count)
        eval(idTensor)
        return idTensor.asArray(Int32.self).flatMap { tok in
            SinkhornHyperConnectionCore.hashRouteExpertIndices(tokenID: Int(tok), layerIdx: layerIdx, expertCount: numExperts, topK: k).map(Int32.init)
        }
    }

    private func hashHiddenIndices(_ x: MLXArray, count: Int, k: Int) -> [Int32] {
        let d = x.dim(-1)
        let flatX = x.asType(.float32).reshaped(count, d)
        eval(flatX)
        let scalars = flatX.asArray(Float.self)
        return (0 ..< count).flatMap { t in
            SinkhornHyperConnectionCore.hashRouteHiddenBuckets(
                hidden: Array(scalars[(t * d) ..< ((t + 1) * d)]), layerIdx: layerIdx, expertCount: numExperts, topK: k
            ).map(Int32.init)
        }
    }
}

package struct DeepseekV4LayerContext {
    let mask: MLXFast.ScaledDotProductAttentionMaskMode
    let cache: KVCache?
    let tokenIDs: MLXArray?
    let probe: (any ForwardProbe)?
}

package final class DeepseekV4DecoderLayer: Module {
    let layerIdx: Int
    let isSliding: Bool
    @ModuleInfo(key: "self_attn") public var selfAttn: DeepseekV4MQA512Attention
    @ModuleInfo(key: "mlp") public var mlp: Module
    @ModuleInfo(key: "input_layernorm") public var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") public var postAttentionLayerNorm: RMSNorm
    @ModuleInfo(key: "hc_attn") public var hcAttn: DeepseekV4HyperConnection
    @ModuleInfo(key: "hc_mlp") public var hcMlp: DeepseekV4HyperConnection

    package init(_ config: DeepseekV4Configuration, layerIdx: Int) {
        self.layerIdx = layerIdx
        self.isSliding = config.usesSlidingWindow(layer: layerIdx)
        self._selfAttn.wrappedValue = DeepseekV4MQA512Attention(config, layerIdx: layerIdx)
        self._mlp.wrappedValue = config.isMoELayer(layerIdx)
            ? DeepseekV4SparseMoE(config, layerIdx: layerIdx)
            : DeepseekV4MLP(hiddenSize: config.hiddenSize, intermediateSize: config.intermediateSize, swigluLimit: config.swigluLimit)
        self._inputLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._postAttentionLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._hcAttn.wrappedValue = DeepseekV4HyperConnection(
            hiddenSize: config.hiddenSize, hcMult: config.hcMult, sinkhornIters: config.hcSinkhornIters, hcEps: config.hcEps, rmsNormEps: config.rmsNormEps
        )
        self._hcMlp.wrappedValue = DeepseekV4HyperConnection(
            hiddenSize: config.hiddenSize, hcMult: config.hcMult, sinkhornIters: config.hcSinkhornIters, hcEps: config.hcEps, rmsNormEps: config.rmsNormEps
        )
    }

    package func callAsFunction(_ streams: MLXArray, computeDType: DType, context: DeepseekV4LayerContext) -> MLXArray {
        let afterAttn = hcAttn(streams, computeDType: computeDType) { hIn in
            selfAttn(inputLayerNorm(hIn), mask: context.mask, cache: context.cache, probe: context.probe)
        }
        return hcMlp(afterAttn, computeDType: computeDType) { hIn in
            let normed = postAttentionLayerNorm(hIn)
            if let moe = mlp as? DeepseekV4SparseMoE { return moe(normed, tokenIDs: context.tokenIDs, probe: context.probe) }
            if let dense = mlp as? DeepseekV4MLP { return dense(normed) }
            preconditionFailure("DeepseekV4DecoderLayer missing MLP module")
        }
    }
}

public final class DeepseekV4MTPPredictor: Module {
    let hcMult: Int
    @ModuleInfo(key: "enorm") var enorm: RMSNorm
    @ModuleInfo(key: "hnorm") var hnorm: RMSNorm
    @ModuleInfo(key: "eh_proj") var ehProj: Linear
    @ModuleInfo(key: "layers") var layers: [DeepseekV4DecoderLayer]
    @ModuleInfo(key: "norm") var norm: RMSNorm

    public init(_ config: DeepseekV4Configuration) {
        self.hcMult = config.hcMult
        self._enorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._hnorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._ehProj.wrappedValue = Linear(config.hiddenSize * 2, config.hiddenSize, bias: false)
        self._layers.wrappedValue = (0 ..< max(1, config.numNextnPredictLayers)).map { DeepseekV4DecoderLayer(config, layerIdx: config.numHiddenLayers + $0) }
        self._norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
    }

    public func callAsFunction(
        inputsEmbeds: MLXArray, hiddenStates: MLXArray, cache: [any KVCache]? = nil, tokenIDs: MLXArray? = nil
    ) -> MLXArray {
        let computeDType = inputsEmbeds.dtype
        let fused = concatenated([enorm(inputsEmbeds), hnorm(hiddenStates)], axis: -1)
        var streams = DeepseekV4HyperConnection.expandStreams(ehProj(fused), rate: hcMult)
        for (idx, layer) in layers.enumerated() {
            let layerCache = cache.flatMap { idx < $0.count ? $0[idx] : nil }
            let mask = makeAttentionMask(n: fused.dim(1), cache: layerCache, windowSize: layer.selfAttn.slidingWindow)
            streams = layer(streams, computeDType: computeDType, context: DeepseekV4LayerContext(
                mask: mask, cache: layerCache, tokenIDs: tokenIDs, probe: nil
            ))
        }
        return norm(DeepseekV4HyperConnection.collapseStreams(streams).asType(computeDType))
    }
}

public final class DeepseekV4ModelInner: Module {
    public let configuration: DeepseekV4Configuration
    let firstFullIndex: Int?
    let firstSlidingIndex: Int?

    @ModuleInfo(key: "embed_tokens") public var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [DeepseekV4DecoderLayer]
    @ModuleInfo(key: "norm") var norm: RMSNorm

    public init(_ config: DeepseekV4Configuration) {
        self.configuration = config
        self._embedTokens.wrappedValue = Embedding(embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
        let built = (0 ..< config.numHiddenLayers).map { DeepseekV4DecoderLayer(config, layerIdx: $0) }
        self._layers.wrappedValue = built
        self._norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self.firstFullIndex = built.firstIndex { !$0.isSliding }
        self.firstSlidingIndex = built.firstIndex { $0.isSliding }
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]? = nil, probe: (any ForwardProbe)? = nil) -> MLXArray {
        let embedded = embedTokens(inputs)
        let computeDType = embedded.dtype
        let seqLen = embedded.dim(1)
        let fullMask = firstFullIndex.map { idx in
            makeAttentionMask(n: seqLen, cache: cache.flatMap { caches in idx < caches.count ? caches[idx] : nil }, windowSize: nil)
        }
        let slidingMask = firstSlidingIndex.map { idx in
            makeAttentionMask(n: seqLen, cache: cache.flatMap { caches in idx < caches.count ? caches[idx] : nil }, windowSize: configuration.slidingWindow)
        }
        var streams = DeepseekV4HyperConnection.expandStreams(embedded, rate: configuration.hcMult)
        for (idx, layer) in layers.enumerated() {
            let layerCache = cache.flatMap { idx < $0.count ? $0[idx] : nil }
            let layerMask = (layer.isSliding ? slidingMask : fullMask) ?? .causal
            streams = layer(streams, computeDType: computeDType, context: DeepseekV4LayerContext(
                mask: layerMask, cache: layerCache, tokenIDs: inputs, probe: probe
            ))
            if let probe {
                let collapsed = DeepseekV4HyperConnection.collapseStreams(streams).asType(computeDType)
                streams = DeepseekV4HyperConnection.distributeProbeDelta(
                    streams: streams, collapsed: collapsed, edited: probe.residual(layer: idx, collapsed)
                )
            }
        }
        return norm(DeepseekV4HyperConnection.collapseStreams(streams).asType(computeDType))
    }
}

public final class DeepseekV4Model: Module, LLMModel, KVCacheDimensionProvider, LoRAModel, BasaltProbableModel {
    public static let modelType = DeepseekV4Configuration.modelType
    public static let supportedModelTypes = DeepseekV4Configuration.supportedModelTypes

    public let vocabularySize: Int
    public let kvHeads: [Int]
    public let configuration: DeepseekV4Configuration

    @ModuleInfo(key: "model") public var model: DeepseekV4ModelInner
    @ModuleInfo(key: "lm_head") var lmHead: Linear?
    @ModuleInfo(key: "mtp") public var mtp: DeepseekV4MTPPredictor?

    public init(_ config: DeepseekV4Configuration) {
        self.configuration = config
        self.vocabularySize = config.vocabSize
        self.kvHeads = Array(repeating: config.numKeyValueHeads, count: config.numHiddenLayers)
        self._model.wrappedValue = DeepseekV4ModelInner(config)
        if !config.tieWordEmbeddings { self._lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabSize, bias: false) }
        if config.numNextnPredictLayers > 0 { self._mtp.wrappedValue = DeepseekV4MTPPredictor(config) }
    }

    public var loraLayers: [Module] { model.layers }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        forwardWithProbe(inputs, cache: cache, probe: currentBasaltForwardProbe)
    }

    public func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
        let ids = input.tokens.ndim == 1 ? input.tokens[.newAxis] : input.tokens
        return LMOutput(logits: forwardWithProbe(ids, cache: cache, probe: currentBasaltForwardProbe), state: state)
    }

    package func forwardWithProbe(_ inputs: MLXArray, cache: [KVCache]?, probe: (any ForwardProbe)?) -> MLXArray {
        let ids = inputs.ndim == 1 ? inputs[.newAxis] : inputs
        return projectLogits(model(ids, cache: cache, probe: probe ?? currentBasaltForwardProbe))
    }

    public func forwardHiddenAndLogits(_ inputs: MLXArray, cache: [KVCache]? = nil) -> (hidden: MLXArray, logits: MLXArray) {
        let ids = inputs.ndim == 1 ? inputs[.newAxis] : inputs
        let hidden = model(ids, cache: cache, probe: currentBasaltForwardProbe)
        return (hidden, projectLogits(hidden))
    }

    public func forwardMTP(nextTokens: MLXArray, hiddenStates: MLXArray, cache: [any KVCache]? = nil) -> MLXArray? {
        guard let mtp else { return nil }
        let ids = nextTokens.ndim == 1 ? nextTokens[.newAxis] : nextTokens
        return projectLogits(mtp(inputsEmbeds: model.embedTokens(ids), hiddenStates: hiddenStates, cache: cache, tokenIDs: ids))
    }

    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        try (0 ..< configuration.numHiddenLayers).map { idx in
            try makeHybridAttentionKVCache(
                parameters: parameters, slidingWindow: configuration.slidingWindow, usesSlidingWindow: configuration.usesSlidingWindow(layer: idx)
            )
        }
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let mapped = DeepseekV4Checkpoint.sanitize(weights, config: configuration)
        FlintModel.quantizeModulesMatchingPackedWeights(in: self, weights: mapped)
        return mapped
    }

    public func setForcePureMLX(_ force: Bool) {
        for layer in model.layers {
            layer.hcAttn.forcePureMLX = force
            layer.hcMlp.forcePureMLX = force
            layer.selfAttn.indexer?.forcePureMLX = force
        }
    }

    public static func isProtectedFromQuantization(_ path: String) -> Bool {
        if path == "lm_head" || path.hasPrefix("lm_head.") || path.contains(".hc_") || path.contains(".indexer.k_norm") { return true }
        return !WeightConverter.isLinearPath(path + ".weight")
    }

    private func projectLogits(_ hidden: MLXArray) -> MLXArray {
        lmHead?(hidden) ?? model.embedTokens.asLinear(hidden)
    }
}

extension DeepseekV4Model {
    public convenience init(configurationData data: Data) throws {
        self.init(try JSONDecoder.json5().decode(DeepseekV4Configuration.self, from: data).validated())
    }

    public static func registerAliases() async {
        for type in supportedModelTypes {
            await LLMTypeRegistry.shared.registerModelType(type) { data in try DeepseekV4Model(configurationData: data) }
        }
    }

    public static let tinyConfigJSON = """
        {"model_type": "deepseek_v4", "vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 4,
         "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": 32,
         "q_lora_rank": 32, "o_lora_rank": 32, "o_groups": 2,
         "sliding_window": 8, "sliding_window_pattern": 2,
         "index_topk": 6, "index_n_heads": 2, "index_head_dim": 16,
         "hc_mult": 4, "hc_sinkhorn_iters": 20, "hc_eps": 1e-6,
         "num_hash_layers": 1, "swiglu_limit": 7.0, "routed_scaling_factor": 2.5,
         "n_routed_experts": 8, "num_experts_per_tok": 2, "n_shared_experts": 1, "moe_intermediate_size": 32,
         "first_k_dense_replace": 0, "moe_layer_freq": 1, "n_group": 2, "topk_group": 1,
         "scoring_func": "sigmoid", "norm_topk_prob": true, "num_nextn_predict_layers": 1,
         "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "max_position_embeddings": 1024, "tie_word_embeddings": false}
        """
}

enum DeepseekV4Checkpoint {
    private static let quantParts = ["weight", "scales", "biases", "bias", "global_scale"]
    private static let expertAliases: [(raw: String, target: String)] = [
        ("gate_proj", "gate_proj"), ("up_proj", "up_proj"), ("down_proj", "down_proj"),
        ("w1", "gate_proj"), ("w3", "up_proj"), ("w2", "down_proj"),
    ]

    static func sanitize(_ weights: [String: MLXArray], config: DeepseekV4Configuration) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for (rawKey, value) in weights {
            guard !isIgnoredRawKey(rawKey, config: config) else { continue }
            let key = canonicalizeKey(rawKey, config: config)
            guard !shouldDropCanonical(key, config: config) else { continue }
            out[key] = value
        }
        for idx in 0 ..< config.numHiddenLayers where config.isMoELayer(idx) {
            canonicalizeMoE(&out, mlpPrefix: "model.layers.\(idx).mlp", layerIdx: idx, config: config)
        }
        for idx in 0 ..< config.numNextnPredictLayers where config.isMoELayer(config.numHiddenLayers + idx) {
            canonicalizeMoE(&out, mlpPrefix: "mtp.layers.\(idx).mlp", layerIdx: config.numHiddenLayers + idx, config: config)
        }
        return out
    }

    private static func isIgnoredRawKey(_ key: String, config: DeepseekV4Configuration) -> Bool {
        if key.contains("rotary_emb.inv_freq") || key.hasPrefix("vision_tower.")
            || key.contains(".vision_tower.") || key.hasPrefix("visual.") || key.contains(".visual.") {
            return true
        }
        return config.numNextnPredictLayers == 0 && (key.hasPrefix("mtp.") || key.contains(".mtp.") || key.contains("nextn_predict"))
    }

    private static func canonicalizeKey(_ rawKey: String, config: DeepseekV4Configuration) -> String {
        var key = rawKey
        if key.hasPrefix("language_model.lm_head.") {
            key = "lm_head." + key.dropFirst("language_model.lm_head.".count)
        } else if key.hasPrefix("language_model.model.") {
            key = "model." + key.dropFirst("language_model.model.".count)
        } else if key.hasPrefix("language_model.") {
            key = "model." + key.dropFirst("language_model.".count)
        } else if !key.hasPrefix("model."), !key.hasPrefix("lm_head."), !key.hasPrefix("mtp.") {
            key = "model." + key
        }
        key = key.replacingOccurrences(of: "model.word_embeddings.", with: "model.embed_tokens.")
            .replacingOccurrences(of: ".mlp.shared_expert.", with: ".mlp.shared_experts.")
            .replacingOccurrences(of: ".mlp.gate.expert_bias", with: ".mlp.gate.e_score_correction_bias")
            .replacingOccurrences(of: ".mlp.expert_bias", with: ".mlp.gate.e_score_correction_bias")
        return remapMTPKey(key, config: config)
    }

    private static func remapMTPKey(_ key: String, config: DeepseekV4Configuration) -> String {
        var out = key
        if out.hasPrefix("mtp.") {
            out = out.replacingOccurrences(of: "mtp.pre_fc_norm_embedding.", with: "mtp.enorm.")
                .replacingOccurrences(of: "mtp.pre_fc_norm_hidden.", with: "mtp.hnorm.")
                .replacingOccurrences(of: "mtp.fc.", with: "mtp.eh_proj.")
                .replacingOccurrences(of: "mtp.shared_head.norm.", with: "mtp.norm.")
        }
        let parts = out.split(separator: ".", maxSplits: 3)
        guard parts.count == 4, parts[0] == "model", parts[1] == "layers", let idx = Int(parts[2]),
              idx >= config.numHiddenLayers, idx < config.numHiddenLayers + config.numNextnPredictLayers else { return out }
        return "mtp.layers.\(idx - config.numHiddenLayers).\(parts[3])"
    }

    private static func shouldDropCanonical(_ key: String, config: DeepseekV4Configuration) -> Bool {
        if config.tieWordEmbeddings && key.hasPrefix("lm_head.") { return true }
        if !config.usesExpertBias && key.hasSuffix(".mlp.gate.e_score_correction_bias") { return true }
        let parts = key.split(separator: ".", maxSplits: 3)
        if parts.count >= 3, parts[0] == "model", parts[1] == "layers", let idx = Int(parts[2]) {
            if idx >= config.numHiddenLayers { return true }
            if config.isHashRoutedLayer(idx) && key.contains(".mlp.gate.") { return true }
        }
        return false
    }

    private static func canonicalizeMoE(_ out: inout [String: MLXArray], mlpPrefix: String, layerIdx: Int, config: DeepseekV4Configuration) {
        let experts = "\(mlpPrefix).experts"
        let sw = "\(mlpPrefix).switch_mlp"
        splitFusedExperts(&out, expertsPrefix: experts, switchPrefix: sw)
        moveOrStackExperts(&out, expertsPrefix: experts, switchPrefix: sw, count: config.nRoutedExperts)
        if !config.isHashRoutedLayer(layerIdx), config.usesExpertBias,
           out["\(mlpPrefix).gate.weight"] != nil, out["\(mlpPrefix).gate.e_score_correction_bias"] == nil {
            out["\(mlpPrefix).gate.e_score_correction_bias"] = MLXArray.zeros([config.nRoutedExperts], dtype: .float32)
        }
    }

    private static func splitFusedExperts(_ out: inout [String: MLXArray], expertsPrefix: String, switchPrefix: String) {
        for key in ["gate_up_proj", "down_proj"] {
            if let bare = out.removeValue(forKey: "\(expertsPrefix).\(key)") {
                assignFusedExpert(bare, key: key, part: "weight", switchPrefix: switchPrefix, into: &out)
            }
            for part in quantParts {
                if let packed = out.removeValue(forKey: "\(expertsPrefix).\(key).\(part)") {
                    assignFusedExpert(packed, key: key, part: part, switchPrefix: switchPrefix, into: &out)
                }
            }
        }
    }

    private static func assignFusedExpert(_ arr: MLXArray, key: String, part: String, switchPrefix: String, into out: inout [String: MLXArray]) {
        if key == "down_proj" {
            out["\(switchPrefix).down_proj.\(part)"] = arr
            return
        }
        if part == "global_scale" && arr.ndim < 3 {
            out["\(switchPrefix).gate_proj.\(part)"] = arr
            out["\(switchPrefix).up_proj.\(part)"] = arr
        } else {
            let mid = arr.dim(-2) / 2
            out["\(switchPrefix).gate_proj.\(part)"] = arr[.ellipsis, ..<mid, 0...]
            out["\(switchPrefix).up_proj.\(part)"] = arr[.ellipsis, mid..., 0...]
        }
    }

    private static func moveOrStackExperts(_ out: inout [String: MLXArray], expertsPrefix: String, switchPrefix: String, count: Int) {
        for (rawProj, targetProj) in expertAliases {
            for part in quantParts {
                if let stacked = out.removeValue(forKey: "\(expertsPrefix).\(rawProj).\(part)") {
                    out["\(switchPrefix).\(targetProj).\(part)"] = stacked
                } else if count > 0, out["\(expertsPrefix).0.\(rawProj).\(part)"] != nil {
                    let keys = (0 ..< count).map { "\(expertsPrefix).\($0).\(rawProj).\(part)" }
                    if keys.allSatisfy({ out[$0] != nil }) {
                        out["\(switchPrefix).\(targetProj).\(part)"] = MLX.stacked(keys.compactMap { out.removeValue(forKey: $0) })
                    }
                }
            }
        }
    }
}
