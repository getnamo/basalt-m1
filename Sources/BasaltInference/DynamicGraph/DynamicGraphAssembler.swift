import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

public final class DynamicAttentionBlock: Module {
    public let variant: AttentionVariant
    public let layout: AttentionProjectionLayout
    public let nHeads: Int
    public let nKV: Int
    public let headDim: Int
    public let scale: Float
    public let hasOutputGate: Bool
    public let isSlidingWindow: Bool
    public let windowSize: Int?

    @ModuleInfo(key: "q_proj") public var qProj: Linear?
    @ModuleInfo(key: "k_proj") public var kProj: Linear?
    @ModuleInfo(key: "v_proj") public var vProj: Linear?
    @ModuleInfo(key: "qkv_proj") public var qkvProj: Linear?
    @ModuleInfo(key: "o_proj") public var oProj: Linear
    @ModuleInfo(key: "q_norm") public var qNorm: Module?
    @ModuleInfo(key: "k_norm") public var kNorm: Module?

    @ModuleInfo(key: "q_a_proj") public var qAProj: Linear?
    @ModuleInfo(key: "q_a_layernorm") public var qALayerNorm: Module?
    @ModuleInfo(key: "q_b_proj") public var qBProj: Linear?
    @ModuleInfo(key: "kv_a_proj_with_mqa") public var kvAProjWithMqa: Linear?
    @ModuleInfo(key: "kv_a_layernorm") public var kvALayerNorm: Module?
    @ModuleInfo(key: "kv_b_proj") public var kvBProj: Linear?

    public let rope: RoPELayer
    public let mlaConfig: MLAConfig?

    public init(layerPlan: DynamicLayerPlan, spec: AttentionSpec, modelPlan: DynamicGraphPlan) {
        let dModel = modelPlan.dModel
        let headDim = layerPlan.effectiveHeadDim
        (self.variant, self.layout, self.nHeads, self.nKV) = (spec.variant, spec.projectionLayout, spec.nHeads, spec.nKV)
        (self.headDim, self.hasOutputGate, self.isSlidingWindow) = (headDim, spec.hasOutputGate, layerPlan.isSlidingWindow)
        self.windowSize = spec.slidingWindow?.windowSize
        self.scale = pow(modelPlan.hints.queryPreAttnScalar ?? Float(headDim), -0.5)
        let oInputDim = (spec.variant == .mla ? (spec.mlaDims?.vHeadDim ?? headDim) : headDim) * spec.nHeads
        self._oProj.wrappedValue = Linear(oInputDim, dModel, bias: spec.hasAttentionBias)
        let ropeSetup = Self.buildRopeAndMLA(spec: spec, headDim: headDim, layerPlan: layerPlan, modelPlan: modelPlan)
        (self.rope, self.mlaConfig) = (ropeSetup.rope, ropeSetup.mla)
        super.init()
        configureProjections(spec: spec, dModel: dModel, headDim: headDim, normEps: layerPlan.normEps, normKind: layerPlan.normKind)
    }

    public func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?,
        positionOffset: Int? = nil
    ) -> MLXArray {
        if let mlaConfig, layout == .latentMLA {
            return forwardMLA(x, mla: mlaConfig, mask: mask, cache: cache, positionOffset: positionOffset)
        }
        let (batch, seqLen) = (x.dim(0), x.dim(1))
        let (rawQ, gate, rawK, rawV) = projectQKV(x, batch: batch, seqLen: seqLen)
        var queries = rawQ
        var keys = rawK
        if let qNorm { queries = DynamicNormFactory.apply(qNorm, to: queries) }
        if let kNorm { keys = DynamicNormFactory.apply(kNorm, to: keys) }
        queries = queries.transposed(0, 2, 1, 3)
        keys = keys.transposed(0, 2, 1, 3)
        let values = rawV.transposed(0, 2, 1, 3)
        let offset = positionOffset.map(RoPEOffset.scalar) ?? cache?.ropeOffset
        queries = applyRotaryPosition(rope, to: queries, offset: offset)
        keys = applyRotaryPosition(rope, to: keys, offset: offset)
        let attnOut = attentionWithCacheUpdate(
            queries: queries, keys: keys, values: values, cache: cache, scale: scale, mask: mask
        ).transposed(0, 2, 1, 3).reshaped(batch, seqLen, -1)
        return gate.map { oProj(attnOut * sigmoid($0)) } ?? oProj(attnOut)
    }
}

extension DynamicAttentionBlock {
    private static func buildRopeAndMLA(
        spec: AttentionSpec,
        headDim: Int,
        layerPlan: DynamicLayerPlan,
        modelPlan: DynamicGraphPlan
    ) -> (rope: RoPELayer, mla: MLAConfig?) {
        let baseTheta = Float(spec.positionalEncoding.ropeTheta ?? 10_000.0)
        let localTheta = modelPlan.hints.ropeLocalBaseFreq
            ?? ((layerPlan.isSlidingWindow && modelPlan.spec.norms.hasZeroCenteredNorm && baseTheta > 100_000.0) ? 10_000.0 : baseTheta)
        let theta = layerPlan.isSlidingWindow ? localTheta : baseTheta
        let ropeScaling = layerPlan.isSlidingWindow ? nil : modelPlan.hints.ropeScaling
        let maxPos = modelPlan.spec.dimensions.maxPositionEmbeddings
        if spec.variant == .mla, let dims = spec.mlaDims {
            let kvLora = dims.kvLoraRank ?? max(1, headDim)
            let qkNope = dims.qkNopeHeadDim ?? max(2, headDim / 2)
            let qkRope = dims.qkRopeHeadDim ?? max(2, headDim / 2)
            let mla = MLAConfig(
                heads: spec.nHeads, kvLoraRank: kvLora, qkNopeHeadDim: qkNope,
                qkRopeHeadDim: qkRope, vHeadDim: dims.vHeadDim ?? qkNope, ropeScaling: ropeScaling
            )
            let r = initializeRope(dims: qkRope, base: theta, traditional: true, scalingConfig: ropeScaling, maxPositionEmbeddings: maxPos)
            return (r, mla)
        }
        let partial = Float(spec.positionalEncoding.partialRotaryFactor ?? 1.0)
        let ropeDims = partial < 1.0 ? max(1, Int(Float(headDim) * partial)) : headDim
        let r = initializeRope(dims: ropeDims, base: theta, traditional: false, scalingConfig: ropeScaling, maxPositionEmbeddings: maxPos)
        return (r, nil)
    }

    private func configureProjections(
        spec: AttentionSpec,
        dModel: Int,
        headDim: Int,
        normEps: Float,
        normKind: NormKind
    ) {
        let bias = spec.hasAttentionBias
        if let mlaConfig, spec.projectionLayout == .latentMLA {
            let qOut = mlaConfig.heads * mlaConfig.qkHeadDim
            if let qLora = spec.mlaDims?.qLoraRank {
                self._qAProj.wrappedValue = Linear(dModel, qLora, bias: bias)
                self._qALayerNorm.wrappedValue = RMSNorm(dimensions: qLora, eps: normEps)
                self._qBProj.wrappedValue = Linear(qLora, qOut, bias: false)
            } else {
                self._qProj.wrappedValue = Linear(dModel, qOut, bias: false)
            }
            self._kvAProjWithMqa.wrappedValue = Linear(dModel, mlaConfig.kvLoraRank + mlaConfig.qkRopeHeadDim, bias: bias)
            self._kvALayerNorm.wrappedValue = RMSNorm(dimensions: mlaConfig.kvLoraRank, eps: normEps)
            self._kvBProj.wrappedValue = Linear(mlaConfig.kvLoraRank, mlaConfig.heads * (mlaConfig.qkNopeHeadDim + mlaConfig.vHeadDim), bias: false)
            return
        }
        let qWidth = spec.nHeads * headDim * (spec.hasOutputGate ? 2 : 1)
        let kvWidth = spec.nKV * headDim
        if spec.projectionLayout == .fusedQKV {
            self._qkvProj.wrappedValue = Linear(dModel, qWidth + 2 * kvWidth, bias: bias)
        } else {
            self._qProj.wrappedValue = Linear(dModel, qWidth, bias: bias)
            if spec.projectionLayout != .kvSharedQueryOnly {
                self._kProj.wrappedValue = Linear(dModel, kvWidth, bias: bias)
                self._vProj.wrappedValue = Linear(dModel, kvWidth, bias: bias)
            }
        }
        let qkNormKind: NormKind = (normKind == .zeroCenteredRMSNorm) ? .zeroCenteredRMSNorm : (spec.qkNorm.normKind ?? .rmsNorm)
        if spec.qkNorm.hasQNorm { self._qNorm.wrappedValue = DynamicNormFactory.makeNorm(kind: qkNormKind, dimensions: headDim, eps: normEps) }
        if spec.qkNorm.hasKNorm { self._kNorm.wrappedValue = DynamicNormFactory.makeNorm(kind: qkNormKind, dimensions: headDim, eps: normEps) }
    }

    private func projectQKV(_ x: MLXArray, batch: Int, seqLen: Int) -> (q: MLXArray, gate: MLXArray?, k: MLXArray, v: MLXArray) {
        if layout == .fusedQKV, let qkvProj {
            let qWidth = nHeads * headDim * (hasOutputGate ? 2 : 1)
            let kvWidth = nKV * headDim
            let parts = split(qkvProj(x), indices: [qWidth, qWidth + kvWidth], axis: -1)
            let (q, gate) = splitQueryAndGate(parts[0], batch: batch, seqLen: seqLen)
            return (q, gate, parts[1].reshaped(batch, seqLen, nKV, headDim), parts[2].reshaped(batch, seqLen, nKV, headDim))
        }
        let (q, gate) = splitQueryAndGate(qProj?(x) ?? x, batch: batch, seqLen: seqLen)
        let kvCount = max(1, nKV)
        let k = (kProj?(x) ?? MLXArray.zeros([batch, seqLen, kvCount * headDim], dtype: x.dtype)).reshaped(batch, seqLen, kvCount, headDim)
        let v = (vProj?(x) ?? MLXArray.zeros([batch, seqLen, kvCount * headDim], dtype: x.dtype)).reshaped(batch, seqLen, kvCount, headDim)
        return (q, gate, k, v)
    }

    private func splitQueryAndGate(_ rawQ: MLXArray, batch: Int, seqLen: Int) -> (q: MLXArray, gate: MLXArray?) {
        guard hasOutputGate else { return (rawQ.reshaped(batch, seqLen, nHeads, headDim), nil) }
        let parts = rawQ.reshaped(batch, seqLen, nHeads, 2 * headDim).split(parts: 2, axis: -1)
        return (parts[0], parts[1].reshaped(batch, seqLen, nHeads * headDim))
    }

    private func forwardMLA(
        _ x: MLXArray,
        mla: MLAConfig,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?,
        positionOffset: Int?
    ) -> MLXArray {
        let (batch, seqLen) = (x.dim(0), x.dim(1))
        let qRaw: MLXArray
        if let qAProj, let qALayerNorm, let qBProj {
            qRaw = qBProj(DynamicNormFactory.apply(qALayerNorm, to: qAProj(x)))
        } else if let qProj {
            qRaw = qProj(x)
        } else {
            return x
        }
        let q = qRaw.reshaped(batch, seqLen, mla.heads, mla.qkHeadDim).transposed(0, 2, 1, 3)
        let splitQ = split(q, indices: [mla.qkNopeHeadDim], axis: -1)
        guard let kvAProjWithMqa, let kvALayerNorm, let kvBProj else { return x }
        let splitKV = split(kvAProjWithMqa(x), indices: [mla.kvLoraRank], axis: -1)
        let kvLatent = expandedDimensions(DynamicNormFactory.apply(kvALayerNorm, to: splitKV[0]), axis: 1)
        let offset = positionOffset.map(RoPEOffset.scalar) ?? cache?.ropeOffset
        let qPe = applyRotaryPosition(rope, to: splitQ[1], offset: offset)
        let kPe = applyRotaryPosition(rope, to: splitKV[1].reshaped(batch, seqLen, 1, mla.qkRopeHeadDim).transposed(0, 2, 1, 3), offset: offset)
        let (latent, pe) = cache?.update(keys: kvLatent, values: kPe) ?? (kvLatent, kPe)
        let out = mla.attention(qNope: splitQ[0], qPe: qPe, latent: latent, pe: pe, mask: mask, projections: .combined(kvBProj))
        return oProj(out.transposed(0, 2, 1, 3).reshaped(batch, seqLen, -1))
    }
}

public final class DynamicDecoderLayer: Module {
    public let layerIndex: Int
    public let mixerKind: LayerMixerKind
    public let isSlidingWindow: Bool
    public let usesFourNormBlock: Bool
    public let usesClippedResidual: Bool

    @ModuleInfo(key: "self_attn") public var selfAttn: DynamicAttentionBlock?
    @ModuleInfo(key: "linear_attn") public var linearAttn: DynamicGatedDeltaBlock?
    @ModuleInfo(key: "input_layernorm") public var inputLayerNorm: Module
    @ModuleInfo(key: "post_attention_layernorm") public var postAttentionLayerNorm: Module
    @ModuleInfo(key: "pre_feedforward_layernorm") public var preFeedforwardLayerNorm: Module?
    @ModuleInfo(key: "post_feedforward_layernorm") public var postFeedforwardLayerNorm: Module?
    @ModuleInfo(key: "mlp") public var mlp: Module

    public init(plan: DynamicLayerPlan, modelPlan: DynamicGraphPlan) {
        let (dModel, eps) = (modelPlan.dModel, plan.normEps)
        (self.layerIndex, self.mixerKind, self.isSlidingWindow) = (plan.layerIndex, plan.architecture.mixerKind, plan.isSlidingWindow)
        self.usesFourNormBlock = plan.normSites.contains(.preFeedforward)
        self.usesClippedResidual = plan.normKind == .zeroCenteredRMSNorm
        self._inputLayerNorm.wrappedValue = DynamicNormFactory.makeNorm(kind: plan.normKind, dimensions: dModel, eps: eps)
        self._postAttentionLayerNorm.wrappedValue = DynamicNormFactory.makeNorm(kind: plan.normKind, dimensions: dModel, eps: eps)
        self._preFeedforwardLayerNorm.wrappedValue = self.usesFourNormBlock ? DynamicNormFactory.makeNorm(kind: plan.normKind, dimensions: dModel, eps: eps) : nil
        self._postFeedforwardLayerNorm.wrappedValue = self.usesFourNormBlock ? DynamicNormFactory.makeNorm(kind: plan.normKind, dimensions: dModel, eps: eps) : nil
        self._selfAttn.wrappedValue = plan.attention.map { DynamicAttentionBlock(layerPlan: plan, spec: $0, modelPlan: modelPlan) }
        self._linearAttn.wrappedValue = plan.recurrence.map { DynamicGatedDeltaBlock(dModel: dModel, spec: $0, eps: eps) }
        self._mlp.wrappedValue = Self.buildFeedForward(plan: plan, modelPlan: modelPlan)
        super.init()
    }
}

extension DynamicDecoderLayer {
    public func callAsFunction(
        _ x: MLXArray,
        attentionMask: MLXFast.ScaledDotProductAttentionMaskMode,
        ssmMask: MLXArray?,
        cache: KVCache?,
        positionOffset: Int? = nil
    ) -> MLXArray {
        let normedIn = DynamicNormFactory.apply(inputLayerNorm, to: x)
        var mixed: MLXArray = MLXArray.zeros(like: x)
        var hasMixed = false
        if let selfAttn {
            mixed = selfAttn(normedIn, mask: attentionMask, cache: cache, positionOffset: positionOffset)
            hasMixed = true
        }
        if let linearAttn {
            let recOut = linearAttn(normedIn, mask: ssmMask, cache: cache as? MambaCache)
            mixed = hasMixed ? (mixed + recOut) : recOut
        }
        if usesFourNormBlock {
            let h = addResidual(x, DynamicNormFactory.apply(postAttentionLayerNorm, to: mixed))
            let preMLP = preFeedforwardLayerNorm.map { DynamicNormFactory.apply($0, to: h) } ?? h
            let ffOut = (mlp as? UnaryLayer)?(preMLP) ?? preMLP
            let postFF = postFeedforwardLayerNorm.map { DynamicNormFactory.apply($0, to: ffOut) } ?? ffOut
            return addResidual(h, postFF)
        }
        let h = addResidual(x, mixed)
        let ffOut = (mlp as? UnaryLayer)?(DynamicNormFactory.apply(postAttentionLayerNorm, to: h)) ?? h
        return addResidual(h, ffOut)
    }

    private func addResidual(_ lhs: MLXArray, _ rhs: MLXArray) -> MLXArray {
        usesClippedResidual ? Gemma.clipResidual(lhs, rhs) : (lhs + rhs)
    }

    private static func buildFeedForward(plan: DynamicLayerPlan, modelPlan: DynamicGraphPlan) -> Module {
        let mlpVariant = plan.architecture.mlpVariant ?? modelPlan.spec.mlp?.variant ?? .swiglu
        if let moeSpec = plan.moe {
            return DynamicMoEBlock(dModel: modelPlan.dModel, spec: moeSpec, mlpVariant: mlpVariant, hints: modelPlan.hints)
        }
        let layout = plan.mlp?.layout ?? modelPlan.spec.mlp?.layout ?? .splitGateUpDown
        return DynamicMLPBlock(
            dModel: modelPlan.dModel, intermediateSize: plan.effectiveIntermediateSize,
            variant: mlpVariant, layout: layout, bias: plan.mlp?.hasBias ?? false
        )
    }
}

public final class DynamicGraphInnerModel: Module {
    @ModuleInfo(key: "embed_tokens") public var embedTokens: Embedding
    public let layers: [DynamicDecoderLayer]
    public let norm: Module
    public let embedScale: Float?
    public let slidingWindow: Int?

    public init(plan: DynamicGraphPlan) {
        self._embedTokens.wrappedValue = Embedding(embeddingCount: plan.vocabSize, dimensions: plan.dModel)
        self.layers = plan.layers.map { DynamicDecoderLayer(plan: $0, modelPlan: plan) }
        let finalKind = plan.spec.embeddingsAndHead.finalNormKind ?? plan.spec.norms.primaryNorm
        self.norm = DynamicNormFactory.makeNorm(kind: finalKind, dimensions: plan.dModel, eps: Float(plan.spec.norms.eps ?? 1e-5))
        self.embedScale = plan.embedScale
        self.slidingWindow = plan.spec.attention?.slidingWindow?.windowSize
        super.init()
    }

    public func callAsFunction(
        _ inputs: MLXArray,
        cache: [KVCache]? = nil,
        positionOffset: Int? = nil,
        tap: (any HiddenStateTap)? = nil
    ) -> MLXArray {
        var h = embedTokens(inputs)
        if let embedScale {
            h = h * MLXArray(embedScale, dtype: .bfloat16).asType(h.dtype)
        }
        let firstAttn = layers.firstIndex { !$0.isSlidingWindow && $0.mixerKind != .recurrence } ?? 0
        let firstSliding = layers.firstIndex { $0.isSlidingWindow && $0.mixerKind != .recurrence }
        let firstLinear = layers.firstIndex { $0.mixerKind == .recurrence }
        let globalMask = createAttentionMask(h: h, cache: Self.cacheAt(cache, firstAttn))
        let slidingMask: MLXFast.ScaledDotProductAttentionMaskMode = if let firstSliding, let slidingWindow {
            createAttentionMask(h: h, cache: Self.cacheAt(cache, firstSliding), windowSize: slidingWindow)
        } else {
            globalMask
        }
        let ssmMask = firstLinear.flatMap { createSSMMask(h: h, cache: Self.cacheAt(cache, $0) as? MambaCache) }
        for (idx, layer) in layers.enumerated() {
            let layerMask = layer.isSlidingWindow ? slidingMask : globalMask
            h = layer(h, attentionMask: layerMask, ssmMask: ssmMask, cache: Self.cacheAt(cache, idx), positionOffset: positionOffset)
            tap?.didProduceHiddenState(h, layerIndex: layer.layerIndex)
        }
        let finalHidden = DynamicNormFactory.apply(norm, to: h)
        tap?.didProduceFinalHiddenState(finalHidden)
        return finalHidden
    }

    private static func cacheAt(_ cache: [KVCache]?, _ index: Int) -> KVCache? {
        guard let cache, cache.indices.contains(index) else { return nil }
        return cache[index]
    }
}

public final class DynamicGraphModel: Module, LLMModel, KVCacheDimensionProvider {
    public static let positionOffsetKey = LMOutput.Key<Int>("dynamic_graph.position_offset")
    public static let recurrentStepsKey = LMOutput.Key<Int>("dynamic_graph.recurrent_steps")

    public let plan: DynamicGraphPlan
    public let vocabularySize: Int
    public let kvHeads: [Int]
    public var hiddenStateTap: (any HiddenStateTap)?
    public var draftHeadBinding: (any DraftHeadBinding)?
    public var lastCapturedTap: BufferedHiddenStateTap?

    @ModuleInfo(key: "model") public var model: DynamicGraphInnerModel
    @ModuleInfo(key: "lm_head") public var lmHead: Linear?

    public init(plan: DynamicGraphPlan) {
        self.plan = plan
        self.vocabularySize = plan.vocabSize
        let nKV = plan.spec.attention?.nKV ?? 1
        self.kvHeads = plan.layers.map { _ in nKV }
        self._model.wrappedValue = DynamicGraphInnerModel(plan: plan)
        self._lmHead.wrappedValue = plan.tieWordEmbeddings ? nil : Linear(plan.dModel, plan.vocabSize, bias: false)
        super.init()
    }
}

extension DynamicGraphModel {
    public func attachHiddenStateTap(_ tap: (any HiddenStateTap)?) { self.hiddenStateTap = tap }
    public func attachDraftHead(_ binding: (any DraftHeadBinding)?) { self.draftHeadBinding = binding }

    public func draftCandidatesFromLastForward(k: Int) throws(BasaltError) -> (tokens: MLXArray, logits: MLXArray)? {
        guard let draftHeadBinding, let tap = lastCapturedTap, let finalHidden = tap.finalHiddenState else { return nil }
        return try draftHeadBinding.draftTopKCandidates(hiddenStates: tap.layerStates, finalHiddenState: finalHidden, k: k)
    }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try plan.layers.map { layerPlan in
            if layerPlan.architecture.mixerKind == .recurrence { return MambaCache() }
            if layerPlan.isSlidingWindow, let window = plan.spec.attention?.slidingWindow?.windowSize {
                return try makeSlidingWindowKVCache(parameters: parameters, window: window)
            }
            return try makeAttentionKVCache(parameters: parameters)
        }
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        callAsFunction(LMInput.Text(tokens: inputs), cache: cache, state: nil).logits
    }

    public func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
        let tap = buildCompositeTap()
        let positionOffset = state?[Self.positionOffsetKey]
        let hidden = model(input.tokens, cache: cache, positionOffset: positionOffset, tap: tap)
        var logits = lmHead.map { $0(hidden) } ?? model.embedTokens.asLinear(hidden)
        if let softcap = plan.finalLogitSoftcapping, softcap > 0 { logits = tanh(logits / softcap) * softcap }
        var outState = state ?? LMOutput.State()
        if state?[mtpEmitFlagKey] == true { outState[mtpLastHiddenStatesKey] = hidden }
        if plan.layers.contains(where: { $0.architecture.mixerKind == .recurrence }) {
            outState[Self.recurrentStepsKey] = (outState[Self.recurrentStepsKey] ?? 0) + input.tokens.dim(-1)
        }
        if let currentOffset = positionOffset {
            outState[Self.positionOffsetKey] = currentOffset + input.tokens.dim(-1)
        }
        return LMOutput(logits: logits, state: outState)
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let ignored: Set<String> = [
            "inv_freq", "cos_cached", "sin_cached", "causal_mask", "attention_mask",
            "running_mean", "running_var", "num_batches_tracked", "freqs_cis", "position_ids", "alignment_heads",
        ]
        var sanitized: [String: MLXArray] = [:]
        for (rawKey, rawValue) in weights {
            let normPath = TensorTopologyScanner.normalizePath(rawKey)
            let parts = normPath.split(separator: ".").map { $0.lowercased() }
            if !ignored.isDisjoint(with: parts) { continue }
            if LazyWeightStore.isInactiveTowerTensor(normPath, inactiveTowers: plan.inactiveTowers) { continue }
            let key = normalizeKeyForGraph(rawKey)
            var value = rawValue
            if key.contains("conv1d.weight"), value.ndim == 3, value.dim(-1) != 1 {
                value = value.movedAxis(source: 2, destination: 1)
            }
            sanitized[key] = value
        }
        if plan.tieWordEmbeddings {
            sanitized = sanitized.filter { !$0.key.hasPrefix("lm_head.") }
        }
        return sanitized
    }

    private func buildCompositeTap() -> (any HiddenStateTap)? {
        if let draftHeadBinding {
            let buffered = BufferedHiddenStateTap(
                tappedLayerIndices: draftHeadBinding.requiredTapLayers.union(hiddenStateTap?.tappedLayerIndices ?? []),
                capturesAllLayers: hiddenStateTap?.capturesAllLayers ?? false
            )
            self.lastCapturedTap = buffered
            return CompositeHiddenStateTap(primary: buffered, secondary: hiddenStateTap)
        }
        if let buffered = hiddenStateTap as? BufferedHiddenStateTap { self.lastCapturedTap = buffered }
        return hiddenStateTap
    }

    private func normalizeKeyForGraph(_ rawKey: String) -> String {
        var key = rawKey
        if key.hasPrefix("model.language_model.") { key = "model." + key.dropFirst("model.language_model.".count) }
        else if key.hasPrefix("language_model.") { key = String(key.dropFirst("language_model.".count)) }
        if !key.hasPrefix("model.") && !key.hasPrefix("lm_head.") { key = "model." + key }
        return key
    }

    public var loraLayers: [Module] { model.layers }
}

private final class CompositeHiddenStateTap: HiddenStateTap {
    let primary: BufferedHiddenStateTap
    let secondary: (any HiddenStateTap)?

    init(primary: BufferedHiddenStateTap, secondary: (any HiddenStateTap)?) {
        (self.primary, self.secondary) = (primary, secondary)
    }

    var tappedLayerIndices: Set<Int> { primary.tappedLayerIndices }
    var capturesAllLayers: Bool { primary.capturesAllLayers || (secondary?.capturesAllLayers ?? false) }

    func didProduceHiddenState(_ hiddenStates: MLXArray, layerIndex: Int) {
        primary.didProduceHiddenState(hiddenStates, layerIndex: layerIndex)
        secondary?.didProduceHiddenState(hiddenStates, layerIndex: layerIndex)
    }

    func didProduceFinalHiddenState(_ hiddenStates: MLXArray) {
        primary.didProduceFinalHiddenState(hiddenStates)
        secondary?.didProduceFinalHiddenState(hiddenStates)
    }
}

public enum DynamicGraphAssembler {
    public static func compile(
        spec: InferredModelSpec,
        config: ConfigSnapshot? = nil,
        options: DynamicKernelBindingOptions = .default,
        descriptors: [TensorDescriptor] = [],
        sourcePath: String = "<inferred>"
    ) throws(BasaltError) -> (
        model: DynamicGraphModel,
        plan: DynamicGraphPlan,
        report: DynamicKernelBindingReport,
        timing: DynamicDispatchTiming
    ) {
        let clock = ContinuousClock()
        let startCompile = clock.now
        let plan = try DynamicGraphPlan.compile(
            from: spec, config: config, activeTowers: options.activeTowers, sourcePath: sourcePath
        )
        let model = DynamicGraphModel(plan: plan)
        let compileEnd = clock.now
        let report = try DynamicGraphKernelBinder.bind(
            model: model, plan: plan, descriptors: descriptors, options: options
        )
        let bindEnd = clock.now
        let compileNs = durationNanoseconds(startCompile.duration(to: compileEnd))
        let bindNs = durationNanoseconds(compileEnd.duration(to: bindEnd))
        return (model, plan, report, DynamicDispatchTiming(compileDurationNs: compileNs, bindDurationNs: bindNs, totalAssemblyNs: compileNs + bindNs))
    }

    public static func assemble(
        from directory: URL,
        yamlOverrides: String? = nil,
        options: DynamicKernelBindingOptions = .default
    ) async throws(BasaltError) -> (
        model: DynamicGraphModel,
        store: LazyWeightStore,
        plan: DynamicGraphPlan,
        report: DynamicKernelBindingReport,
        timing: DynamicDispatchTiming
    ) {
        let topology = try TensorTopologyScanner().scan(directory: directory, yamlOverrides: yamlOverrides)
        let spec = try ArchitectureIntrospector().validateFailClosed(topology)
        let compiled = try compile(
            spec: spec, config: topology.config, options: options,
            descriptors: topology.allTensors, sourcePath: directory.path
        )
        let store = try LazyWeightStore(directory: directory, topology: topology)
        let snapshots = try await store.loadNonColdTensors(plan: compiled.plan, options: options)
        var rawWeights: [String: MLXArray] = [:]
        rawWeights.reserveCapacity(snapshots.count)
        for (name, snap) in snapshots { rawWeights[name] = snap.storage }
        let sanitized = compiled.model.sanitize(weights: rawWeights)
        do {
            try compiled.model.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.noUnusedKeys])
        } catch {
            await store.close()
            throw .weightsCorrupted(path: directory.path, reason: "parameter load mismatch: \(error.localizedDescription)")
        }
        eval(compiled.model)
        return (compiled.model, store, compiled.plan, compiled.report, compiled.timing)
    }

    public static func hydrateIndexedExpert(
        layerIndex: Int,
        expertIndex: Int,
        into model: DynamicGraphModel,
        from store: LazyWeightStore
    ) async throws(BasaltError) {
        guard layerIndex >= 0, layerIndex < model.model.layers.count else {
            throw .invalidRequestStructure(details: "layerIndex \(layerIndex) out of bounds")
        }
        guard let moe = model.model.layers[layerIndex].mlp as? DynamicMoEBlock else {
            throw .invalidRequestStructure(details: "layer \(layerIndex) is not a MoE block")
        }
        guard expertIndex >= 0, expertIndex < moe.indexedExperts.count else {
            throw .invalidRequestStructure(details: "expertIndex \(expertIndex) out of bounds")
        }
        let prefix = "layers.\(layerIndex).mlp.experts.\(expertIndex)."
        var updates: [(String, MLXArray)] = []
        for suffix in ["gate_proj.weight", "up_proj.weight", "down_proj.weight"] {
            let snap = try await store.loadTensor(prefix + suffix)
            updates.append((suffix, snap.storage))
        }
        do {
            try moe.indexedExperts[expertIndex].update(parameters: ModuleParameters.unflattened(updates), verify: [.all])
        } catch {
            throw .weightsCorrupted(path: prefix, reason: "expert hydration failed: \(error.localizedDescription)")
        }
        eval(moe.indexedExperts[expertIndex])
    }

    private static func durationNanoseconds(_ duration: Duration) -> UInt64 {
        let (sec, atto) = duration.components
        return UInt64(max(0, sec)) * 1_000_000_000 + UInt64(max(0, atto)) / 1_000_000_000
    }
}
