import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM

package final class GigaChat35Norm: Module {
    let eps: Float
    let zeroCentered: Bool
    let gatingWeight: Float
    let scale: Float

    @ParameterInfo(key: "weight") var weight: MLXArray
    @ModuleInfo(key: "gate_up_projection") var gateUp: Linear?
    @ModuleInfo(key: "gate_down_projection") var gateDown: Linear?

    package init(dimensions: Int, config: GigaChat35TextConfiguration, scale: Float = 1.0) {
        let isZC = config.normType == "ZeroCenteredGatedNorm" || config.normType == "ZeroCenteredRMSNorm"
        let isGated = config.normType == "ZeroCenteredGatedNorm" || config.normType == "GatedNorm"
        self.eps = config.rmsNormEps
        self.zeroCentered = isZC
        self.gatingWeight = config.layernormGatingWeight
        self.scale = scale
        self._weight.wrappedValue = isZC ? MLXArray.zeros([dimensions]) : MLXArray.ones([dimensions])
        if isGated {
            self._gateUp.wrappedValue = Linear(dimensions, config.normLowRank, bias: false)
            self._gateDown.wrappedValue = Linear(config.normLowRank, dimensions, bias: false)
        }
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        let f = x.asType(.float32)
        let invRms = rsqrt(mean(f * f, axis: -1, keepDims: true) + eps)
        let w = zeroCentered ? (Float(1.0) + weight.asType(.float32)) : weight.asType(.float32)
        var out = (f * invRms * w).asType(x.dtype)
        if let gateUp, let gateDown {
            let g = sigmoid(gateDown(silu(gateUp(out).asType(.float32)).asType(out.dtype)).asType(.float32))
            out = (out.asType(.float32) * gatingWeight * g).asType(x.dtype)
        }
        return scale == 1.0 ? out : (out.asType(.float32) * scale).asType(x.dtype)
    }
}

package final class GigaChat35RMSNormGated: Module {
    let eps: Float
    let zeroCentered: Bool
    let gateScale: Float
    let useSigmoidGate: Bool

    @ParameterInfo(key: "weight") var weight: MLXArray

    package init(dimensions: Int, config: GigaChat35TextConfiguration) {
        self.eps = config.linearAttnONormEps
        self.zeroCentered = config.usesLinearZeroCenteredNorm
        self.gateScale = config.linearSigmoidGateScale
        self.useSigmoidGate = config.usesLinearSigmoidGate
        self._weight.wrappedValue = self.zeroCentered ? MLXArray.zeros([dimensions]) : MLXArray.ones([dimensions])
        super.init()
    }

    package func callAsFunction(_ hiddenStates: MLXArray, gate: MLXArray) -> MLXArray {
        let f = hiddenStates.asType(.float32)
        let invRms = rsqrt(mean(f * f, axis: -1, keepDims: true) + eps)
        let w = (zeroCentered ? (Float(1.0) + weight.asType(.float32)) : weight.asType(.float32)) * gateScale
        let gf = useSigmoidGate ? sigmoid(gate.asType(.float32)) : silu(gate.asType(.float32))
        return (f * invRms * w * gf).asType(hiddenStates.dtype)
    }
}

package final class GigaChat35MLAAttention: Module {
    let layerIdx: Int
    let mla: MLAConfig
    let numHeads: Int
    let kvLoraRank: Int
    let qkNopeHeadDim: Int
    let qkRopeHeadDim: Int
    let vHeadDim: Int
    let qHeadDim: Int
    let rope: any RoPELayer
    private weak var validatedKvBProj: Linear?

    @ModuleInfo(key: "q_proj") var qProj: Linear?
    @ModuleInfo(key: "q_a_proj") var qAProj: Linear?
    @ModuleInfo(key: "q_a_layernorm") var qALayerNorm: GigaChat35Norm?
    @ModuleInfo(key: "q_b_proj") var qBProj: Linear?
    @ModuleInfo(key: "kv_a_proj_with_mqa") var kvAProjWithMqa: Linear
    @ModuleInfo(key: "kv_a_layernorm") var kvALayerNorm: GigaChat35Norm
    @ModuleInfo(key: "embed_q") var embedQ: Module?
    @ModuleInfo(key: "unembed_out") var unembedOut: Module?
    @ModuleInfo(key: "kv_b_proj") var kvBProj: Linear?
    @ModuleInfo(key: "gate_proj") var gateProj: Linear?
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "indexer") var indexer: DSALightningIndexer?

    package init(_ config: GigaChat35TextConfiguration, layerIdx: Int) {
        self.layerIdx = layerIdx
        self.numHeads = config.numAttentionHeads; self.kvLoraRank = config.kvLoraRank
        self.qkNopeHeadDim = config.qkNopeHeadDim; self.qkRopeHeadDim = config.qkRopeHeadDim
        self.vHeadDim = config.vHeadDim; self.qHeadDim = config.qkHeadDim
        let ropeScaling = Self.mlxRoPEScaling(config.ropeScaling)
        self.mla = MLAConfig(
            heads: numHeads, kvLoraRank: kvLoraRank, qkNopeHeadDim: qkNopeHeadDim,
            qkRopeHeadDim: qkRopeHeadDim, vHeadDim: vHeadDim, ropeScaling: ropeScaling
        )
        let (hidden, bias) = (config.hiddenSize, config.attentionBias)
        if let qRank = config.qLoraRank {
            self._qAProj.wrappedValue = Linear(hidden, qRank, bias: bias)
            self._qALayerNorm.wrappedValue = GigaChat35Norm(dimensions: qRank, config: config, scale: config.alphaQ)
            self._qBProj.wrappedValue = Linear(qRank, numHeads * qHeadDim, bias: false)
        } else {
            self._qProj.wrappedValue = Linear(hidden, numHeads * qHeadDim, bias: bias)
        }
        self._kvAProjWithMqa.wrappedValue = Linear(hidden, kvLoraRank + qkRopeHeadDim, bias: bias)
        self._kvALayerNorm.wrappedValue = GigaChat35Norm(dimensions: kvLoraRank, config: config, scale: config.alphaKV)
        self._embedQ.wrappedValue = MultiLinear(inputDims: qkNopeHeadDim, outputDims: kvLoraRank, numHeads: numHeads)
        self._unembedOut.wrappedValue = MultiLinear(inputDims: kvLoraRank, outputDims: vHeadDim, numHeads: numHeads)
        if config.gatedAttention { self._gateProj.wrappedValue = Linear(hidden, numHeads * vHeadDim, bias: false) }
        self._oProj.wrappedValue = Linear(numHeads * vHeadDim, hidden, bias: bias)
        if let topK = config.indexTopK {
            var idxCfg = DSALightningIndexer.Config(
                indexHeads: config.resolvedIndexHeads, indexHeadDim: config.resolvedIndexHeadDim,
                topK: topK, ropeHeadDim: config.resolvedIndexRopeHeadDim, useMetal: true
            )
            idxCfg.ropeTheta = config.ropeTheta; idxCfg.ropeInterleave = config.ropeInterleave; idxCfg.rmsNormEps = config.rmsNormEps
            self._indexer.wrappedValue = DSALightningIndexer(hiddenSize: hidden, qInputDim: config.qLoraRank, config: idxCfg)
        }
        self.rope = initializeRope(
            dims: qkRopeHeadDim, base: config.ropeTheta, traditional: config.ropeInterleave,
            scalingConfig: ropeScaling, maxPositionEmbeddings: config.maxPositionEmbeddings
        )
    }

    package var projections: MLAProjections {
        if let kvBProj { return .combined(kvBProj) }
        guard let embedQ, let unembedOut else { preconditionFailure("GigaChat35MLAAttention missing MLA output projections") }
        return .perHead(embedQ: embedQ, unembedOut: unembedOut)
    }

    package func useCombinedProjection() {
        guard kvBProj == nil else { return }
        update(modules: ModuleChildren(values: [
            "embed_q": .none, "unembed_out": .none,
            "kv_b_proj": .value(Linear(kvLoraRank, numHeads * (qkNopeHeadDim + vHeadDim), bias: false)),
        ]))
    }

    package func callAsFunction(_ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?, probe: (any ForwardProbe)? = nil) -> MLXArray {
        let (batch, length) = (x.dim(0), x.dim(1))
        let prevOffset = cache?.offset ?? 0
        let ropeOffset = cache?.ropeOffset
        let (qNope, qPe, qLatent) = projectQuery(x, batch: batch, length: length, offset: ropeOffset)
        let (kvLatent, kPe) = projectLatentKV(x, batch: batch, length: length, offset: ropeOffset)
        let currentProj = checkedProjections()
        var attended = attend(MLAAttendContext(
            qNope: qNope, qPe: qPe, qLatent: qLatent, kvLatent: kvLatent, kPe: kPe,
            x: x, mask: mask, prevOffset: prevOffset, cache: cache, projections: currentProj
        ))
        attended = GigaChat4ProbeHelper.applyHeadProbe(attended, layerIdx: layerIdx, heads: numHeads, probe: probe)
        var merged = attended.transposed(0, 2, 1, 3).reshaped(batch, length, -1)
        if let gateProj { merged = merged * sigmoid(gateProj(x).asType(.float32)).asType(merged.dtype) }
        return oProj(merged)
    }

    private func attend(_ ctx: MLAAttendContext) -> MLXArray {
        if let indexer {
            let isCausal: Bool = if case .causal = ctx.mask { true } else { false }
            let topIdx = indexer.selectTopK(x: ctx.x, qInput: ctx.qLatent, cache: ctx.cache as? DSALatentKVCache, causal: isCausal, qOffset: ctx.prevOffset).indices
            let (latent, pe) = ctx.cache?.update(keys: ctx.kvLatent, values: ctx.kPe) ?? (ctx.kvLatent, ctx.kPe)
            let latentOut = DSALightningIndexerMetal.sparseLatentAttention(
                DSALightningIndexerMetal.SparseLatentInputs(qAbsorbed: ctx.projections.absorbQuery(ctx.qNope, mla), qPe: ctx.qPe, cKV: latent, kPe: pe, topIndices: topIdx, valueHeadGate: nil),
                options: DSALightningIndexerMetal.SparseLatentOptions(scale: mla.scale, causal: isCausal, qOffset: ctx.prevOffset, useMetal: indexer.config.useMetal && !training)
            )
            return ctx.projections.unembed(latentOut, mla)
        }
        let (latent, pe) = ctx.cache?.update(keys: ctx.kvLatent, values: ctx.kPe) ?? (ctx.kvLatent, ctx.kPe)
        return mla.attention(qNope: ctx.qNope, qPe: ctx.qPe, latent: latent, pe: pe, mask: ctx.mask, projections: ctx.projections)
    }

    private func projectQuery(_ x: MLXArray, batch: Int, length: Int, offset: RoPEOffset?) -> (MLXArray, MLXArray, MLXArray?) {
        let qLatent: MLXArray?
        let qRaw: MLXArray
        if let qAProj, let qALayerNorm, let qBProj {
            let latent = qALayerNorm(qAProj(x)); qLatent = latent; qRaw = qBProj(latent)
        } else if let qProj {
            qLatent = nil; qRaw = qProj(x)
        } else { preconditionFailure("GigaChat35MLAAttention missing query projection") }
        let parts = split(qRaw.reshaped(batch, length, numHeads, qHeadDim).transposed(0, 2, 1, 3), indices: [qkNopeHeadDim], axis: -1)
        return (parts[0], applyRotaryPosition(rope, to: parts[1], offset: offset), qLatent)
    }

    private func projectLatentKV(_ x: MLXArray, batch: Int, length: Int, offset: RoPEOffset?) -> (MLXArray, MLXArray) {
        let splitKV = split(kvAProjWithMqa(x), indices: [kvLoraRank], axis: -1)
        let kvLatent = expandedDimensions(kvALayerNorm(splitKV[0]), axis: 1)
        let kPeRaw = splitKV[1].reshaped(batch, length, 1, qkRopeHeadDim).transposed(0, 2, 1, 3)
        return (kvLatent, applyRotaryPosition(rope, to: kPeRaw, offset: offset))
    }

    private func checkedProjections() -> MLAProjections {
        let current = projections
        if let kvBProj, validatedKvBProj === kvBProj { return current }
        do { try current.validate(mla, context: "gigachat3_5") } catch { preconditionFailure("\(error)") }
        validatedKvBProj = kvBProj
        return current
    }

    private static func mlxRoPEScaling(_ raw: [String: GigaChat4ConfigScalar]?) -> [String: StringOrNumber]? {
        raw?.mapValues {
            switch $0 {
            case .bool(let v): .bool(v); case .int(let v): .int(v); case .float(let v): .float(v)
            case .ints(let v): .ints(v); case .floats(let v): .floats(v); case .string(let v): .string(v)
            }
        }
    }
}

private struct MLAAttendContext {
    let qNope: MLXArray
    let qPe: MLXArray
    let qLatent: MLXArray?
    let kvLatent: MLXArray
    let kPe: MLXArray
    let x: MLXArray
    let mask: MLXFast.ScaledDotProductAttentionMaskMode
    let prevOffset: Int
    let cache: KVCache?
    let projections: MLAProjections
}

package final class GigaChat35LinearAttention: Module {
    let layerIdx, hiddenSize, numKHeads, numVHeads, headKDim, headVDim, keyDim, valueDim, convKernelSize, convDim: Int

    @ModuleInfo(key: "conv1d") var conv1d: Conv1d
    @ModuleInfo(key: "in_proj_qkvz") var inProjQKVZ: Linear
    @ModuleInfo(key: "in_proj_ba") var inProjBA: Linear
    @ParameterInfo(key: "dt_bias") var dtBias: MLXArray
    @ParameterInfo(key: "A_log") var aLog: MLXArray
    @ModuleInfo(key: "norm") var norm: GigaChat35RMSNormGated
    @ModuleInfo(key: "out_proj") var outProj: Linear

    package init(_ config: GigaChat35TextConfiguration, layerIdx: Int) {
        self.layerIdx = layerIdx; self.hiddenSize = config.hiddenSize
        self.numKHeads = config.linearNumKeyHeads; self.numVHeads = config.linearNumValueHeads
        self.headKDim = config.linearKeyHeadDim; self.headVDim = config.linearValueHeadDim
        self.keyDim = numKHeads * headKDim; self.valueDim = numVHeads * headVDim
        self.convKernelSize = config.linearConvKernelDim; self.convDim = keyDim * 2 + valueDim
        self._conv1d.wrappedValue = Conv1d(
            inputChannels: convDim, outputChannels: convDim, kernelSize: convKernelSize,
            stride: 1, padding: 0, dilation: 1, groups: convDim, bias: false
        )
        self._inProjQKVZ.wrappedValue = Linear(hiddenSize, convDim + valueDim, bias: false)
        self._inProjBA.wrappedValue = Linear(hiddenSize, 2 * numVHeads, bias: false)
        self._dtBias.wrappedValue = MLXArray.ones([numVHeads], dtype: .float32)
        self._aLog.wrappedValue = log(MLXRandom.uniform(low: 0.01, high: 16, [numVHeads], dtype: .float32))
        self._norm.wrappedValue = GigaChat35RMSNormGated(dimensions: headVDim, config: config)
        self._outProj.wrappedValue = Linear(valueDim, hiddenSize, bias: false)
    }

    package func callAsFunction(_ x: MLXArray, cache: ArraysCache? = nil, probe: (any ForwardProbe)? = nil) -> MLXArray {
        let (batch, steps) = (x.dim(0), x.dim(1))
        guard steps > 0 else { return MLXArray.zeros([batch, 0, hiddenSize], dtype: x.dtype) }
        let ssmMask = cache?.makeMask(N: steps)
        let (qRaw, kRaw, vRaw, z, b, a) = splitQKVZBA(x, batch: batch, steps: steps)
        var mixedQKV = concatenated([qRaw, kRaw, vRaw], axis: -1)
        if let ssmMask { mixedQKV = MLX.where(ssmMask[.ellipsis, .newAxis], mixedQKV, 0) }
        let history = max(convKernelSize - 1, 0)
        let prevConv = cache?[0] ?? MLXArray.zeros([batch, history, convDim], dtype: mixedQKV.dtype)
        let convInput = concatenated([prevConv, mixedQKV], axis: 1)
        let newConvState = history == 0 ? MLXArray.zeros([batch, 0, convDim], dtype: mixedQKV.dtype) : contiguous(convInput[0..., (convInput.dim(1) - history)..., 0...])
        let (qNormed, kNormed, v) = normalizeConvOut(silu(conv1d(convInput)), batch: batch, steps: steps)
        let (out, newRecState) = gatedDeltaUpdate(q: qNormed, k: kNormed, v: v, a: a, b: b, aLog: aLog, dtBias: dtBias, state: cache?[1], mask: ssmMask, useKernel: !training)
        if let cache { cache[0] = newConvState; cache[1] = newRecState; cache.advance(steps) }
        var gated = norm(out, gate: z)
        if let probe {
            gated = GigaChat4ProbeHelper.applyHeadProbe(gated.transposed(0, 2, 1, 3), layerIdx: layerIdx, heads: numVHeads, probe: probe).transposed(0, 2, 1, 3)
        }
        return outProj(gated.reshaped(batch, steps, -1))
    }

    private func splitQKVZBA(_ x: MLXArray, batch: Int, steps: Int) -> (MLXArray, MLXArray, MLXArray, MLXArray, MLXArray, MLXArray) {
        let vPerK = numVHeads / max(1, numKHeads)
        let parts = MLX.split(inProjQKVZ(x).reshaped(batch, steps, numKHeads, -1), indices: [headKDim, 2 * headKDim, 2 * headKDim + vPerK * headVDim], axis: -1)
        let ba = MLX.split(inProjBA(x).reshaped(batch, steps, numKHeads, -1), indices: [vPerK], axis: -1)
        return (parts[0].reshaped(batch, steps, keyDim), parts[1].reshaped(batch, steps, keyDim), parts[2].reshaped(batch, steps, valueDim), parts[3].reshaped(batch, steps, numVHeads, headVDim), ba[0].reshaped(batch, steps, numVHeads), ba[1].reshaped(batch, steps, numVHeads))
    }

    private func normalizeConvOut(_ convOut: MLXArray, batch: Int, steps: Int) -> (MLXArray, MLXArray, MLXArray) {
        let parts = MLX.split(convOut, indices: [keyDim, 2 * keyDim], axis: -1)
        let (q, k, v) = (parts[0].reshaped(batch, steps, numKHeads, headKDim), parts[1].reshaped(batch, steps, numKHeads, headKDim), parts[2].reshaped(batch, steps, numVHeads, headVDim))
        let invScale = pow(Float(headKDim), -0.5)
        return (MLXArray(invScale * invScale).asType(q.dtype) * MLXFast.rmsNorm(q, weight: MLXArray.mlxNone, eps: 1e-6), MLXArray(invScale).asType(k.dtype) * MLXFast.rmsNorm(k, weight: MLXArray.mlxNone, eps: 1e-6), v)
    }
}

package final class GigaChat35DecoderLayer: Module {
    let isFullAttention, usePre, usePost: Bool

    @ModuleInfo(key: "self_attn") var selfAttn: GigaChat35MLAAttention?
    @ModuleInfo(key: "linear_attn") var linearAttn: GigaChat35LinearAttention?
    @ModuleInfo(key: "mlp") var mlp: Module
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: GigaChat35Norm
    @ModuleInfo(key: "post_self_attn_layernorm") var postSelfAttnLayerNorm: GigaChat35Norm?
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: GigaChat35Norm
    @ModuleInfo(key: "post_feedforward_layernorm") var postFeedforwardLayerNorm: GigaChat35Norm?

    package init(_ config: GigaChat35TextConfiguration, layerIdx: Int) {
        let full = config.layerKind(at: layerIdx) == .fullAttention
        self.isFullAttention = full
        self.usePre = config.layernormType == "pre" || config.layernormType == "pre_post"
        self.usePost = config.layernormType == "post" || config.layernormType == "pre_post"
        if full { self._selfAttn.wrappedValue = GigaChat35MLAAttention(config, layerIdx: layerIdx) }
        else { self._linearAttn.wrappedValue = GigaChat35LinearAttention(config, layerIdx: layerIdx) }
        self._mlp.wrappedValue = config.isMoELayer(layerIdx) ? GigaChat4SparseMoE(config.asGigaChat4Configuration(), layerIdx: layerIdx) : GigaChat4MLP(hiddenSize: config.hiddenSize, intermediateSize: config.intermediateSize)
        self._inputLayerNorm.wrappedValue = GigaChat35Norm(dimensions: config.hiddenSize, config: config)
        self._postAttentionLayerNorm.wrappedValue = GigaChat35Norm(dimensions: config.hiddenSize, config: config)
        if usePost {
            self._postSelfAttnLayerNorm.wrappedValue = GigaChat35Norm(dimensions: config.hiddenSize, config: config)
            self._postFeedforwardLayerNorm.wrappedValue = GigaChat35Norm(dimensions: config.hiddenSize, config: config)
        }
    }

    package func callAsFunction(_ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?, probe: (any ForwardProbe)? = nil) -> MLXArray {
        let attnIn = usePre ? inputLayerNorm(x) : x
        var attnOut: MLXArray
        if let selfAttn { attnOut = selfAttn(attnIn, mask: mask, cache: cache, probe: probe) }
        else if let linearAttn { attnOut = linearAttn(attnIn, cache: cache as? ArraysCache, probe: probe) }
        else { preconditionFailure("GigaChat35DecoderLayer missing attention module") }
        if let postSelfAttnLayerNorm { attnOut = postSelfAttnLayerNorm(attnOut) }
        var hidden = x + attnOut
        if !usePre { hidden = inputLayerNorm(hidden) }
        let mlpIn = usePre ? postAttentionLayerNorm(hidden) : hidden
        var mlpOut: MLXArray
        if let moe = mlp as? GigaChat4SparseMoE { mlpOut = moe(mlpIn, probe: probe) }
        else if let dense = mlp as? GigaChat4MLP { mlpOut = dense(mlpIn) }
        else { preconditionFailure("GigaChat35DecoderLayer missing MLP module") }
        if let postFeedforwardLayerNorm { mlpOut = postFeedforwardLayerNorm(mlpOut) }
        var out = hidden + mlpOut
        if !usePre { out = postAttentionLayerNorm(out) }
        return out
    }
}

public final class GigaChat35LanguageModel: Module {
    @ModuleInfo(key: "embed_tokens") public var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [GigaChat35DecoderLayer]
    @ModuleInfo(key: "norm") var norm: GigaChat35Norm
    let firstFullAttentionIndex: Int?

    public init(_ config: GigaChat35TextConfiguration) {
        self._embedTokens.wrappedValue = Embedding(embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
        let built = (0 ..< config.numHiddenLayers).map { GigaChat35DecoderLayer(config, layerIdx: $0) }
        self._layers.wrappedValue = built
        self._norm.wrappedValue = GigaChat35Norm(dimensions: config.hiddenSize, config: config)
        self.firstFullAttentionIndex = built.firstIndex(where: \.isFullAttention)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]? = nil, probe: (any ForwardProbe)? = nil) -> MLXArray {
        forwardHidden(embedTokens(inputs), cache: cache, probe: probe)
    }

    public func forwardHidden(_ hiddenStates: MLXArray, cache: [KVCache]? = nil, probe: (any ForwardProbe)? = nil) -> MLXArray {
        var hidden = hiddenStates
        let attnCache = firstFullAttentionIndex.flatMap { slot in cache.flatMap { slot < $0.count ? $0[slot] : nil } }
        let attentionMask = createAttentionMask(h: hidden, cache: attnCache)
        for (index, layer) in layers.enumerated() {
            let layerCache = cache.flatMap { index < $0.count ? $0[index] : nil }
            hidden = layer(hidden, mask: layer.isFullAttention ? attentionMask : .none, cache: layerCache, probe: probe)
            if let probe { hidden = probe.residual(layer: index, hidden) }
        }
        return norm(hidden)
    }
}

public final class GigaChat35CausalLM: Module {
    @ModuleInfo(key: "model") public var model: GigaChat35LanguageModel
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ config: GigaChat35TextConfiguration) {
        self._model.wrappedValue = GigaChat35LanguageModel(config)
        if !config.tieWordEmbeddings { self._lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabSize, bias: false) }
    }

    public func projectLogits(_ hidden: MLXArray) -> MLXArray {
        lmHead.map { $0(hidden) } ?? model.embedTokens.asLinear(hidden)
    }
}

public final class GigaChat35OmniModel: Module, LLMModel, VLMModel, KVCacheDimensionProvider, BasaltProbableModel {
    public static let modelType = GigaChat35OmniConfiguration.modelType
    public static let supportedModelTypes = GigaChat35OmniConfiguration.supportedModelTypes
    public let vocabularySize: Int
    public let kvHeads: [Int]
    public let configuration: GigaChat35OmniConfiguration

    @ModuleInfo(key: "language_model") public var languageModel: GigaChat35CausalLM
    @ModuleInfo(key: "vision_tower") public var visionTower: InternViTVisionTower
    @ModuleInfo(key: "audio_tower") public var audioTower: GigaChat35AudioEncoder

    public var loraLayers: [Module] { languageModel.model.layers }

    public init(_ config: GigaChat35OmniConfiguration) {
        self.configuration = config; self.vocabularySize = config.textConfig.vocabSize
        self.kvHeads = (0 ..< config.textConfig.numHiddenLayers).map { config.textConfig.layerKind(at: $0) == .fullAttention ? 1 : config.textConfig.linearNumValueHeads }
        self._languageModel.wrappedValue = GigaChat35CausalLM(config.textConfig)
        self._visionTower.wrappedValue = InternViTVisionTower(config.visionConfig, textHiddenSize: config.textConfig.hiddenSize, downsampleRatio: config.downsampleRatio)
        self._audioTower.wrappedValue = GigaChat35AudioEncoder(config.audioConfig, textHiddenSize: config.textConfig.hiddenSize, stackFactor: config.audioStackFactor)
    }

    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        try languageModel.model.layers.map { layer in
            if !layer.isFullAttention { return ArraysCache(size: 2) }
            if configuration.textConfig.indexTopK != nil { return DSALatentKVCache() }
            return try makeAttentionKVCache(parameters: parameters)
        }
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray { forwardWithProbe(inputs, cache: cache, probe: currentBasaltForwardProbe) }

    public func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
        LMOutput(logits: forwardWithProbe(input.tokens, cache: cache, probe: currentBasaltForwardProbe), state: state)
    }

    package func forwardWithProbe(_ inputs: MLXArray, cache: [KVCache]?, probe: (any ForwardProbe)?) -> MLXArray {
        let ids = inputs.ndim == 1 ? inputs[.newAxis] : inputs
        return languageModel.projectLogits(languageModel.model(ids, cache: cache, probe: probe ?? currentBasaltForwardProbe))
    }

    public func prepare(_ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters) throws -> PrepareResult {
        if input.image == nil && input.video == nil && input.audio == nil {
            return .tokens(try prefillAllButTail(input, cache: cache, state: state, prefill: prefill))
        }
        let ids = input.text.tokens.ndim == 1 ? input.text.tokens[.newAxis] : input.text.tokens
        let imageFeatures = input.image.map { $0.pixels.ndim == 2 ? $0.pixels : encodeVision($0.pixels).reshaped(-1, configuration.textConfig.hiddenSize) }
        let videoFeatures = input.video.map { $0.pixels.ndim == 2 ? $0.pixels : encodeVideo($0.pixels, grid: $0.frames?.first) }
        let audioFeatures = input.audio.map { encodeAudio($0.features).reshaped(-1, configuration.textConfig.hiddenSize) }
        let merged = try spliceMultimodalEmbeddings(textIds: ids, imageEmbeddings: imageFeatures, videoEmbeddings: videoFeatures, audioEmbeddings: audioFeatures)
        guard merged.dim(1) > 0 else { throw BasaltError.invalidRequestStructure(details: "gigachat3_5_omni input prompt is empty") }
        let processed = try prefill.forEachChunk(total: merged.dim(1)) { range in
            _ = languageModel.model.forwardHidden(merged[0..., range], cache: cache, probe: nil); asyncEval(cache)
        }
        if processed > 0 { eval(cache) }
        let hidden = languageModel.model.forwardHidden(merged[0..., processed...], cache: cache, probe: currentBasaltForwardProbe)
        prefill.progress?(merged.dim(1), merged.dim(1))
        return .logits(LMOutput(logits: languageModel.projectLogits(hidden[0..., (hidden.dim(1) - 1)...]), state: state))
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let mapped = GigaChat35OmniCheckpoint.sanitize(weights, config: configuration)
        for index in 0 ..< configuration.textConfig.numHiddenLayers where mapped["language_model.model.layers.\(index).self_attn.kv_b_proj.weight"] != nil {
            languageModel.model.layers[index].selfAttn?.useCombinedProjection()
        }
        FlintModel.quantizeModulesMatchingPackedWeights(in: self, weights: mapped)
        return mapped
    }

    public static func isProtectedFromQuantization(_ path: String) -> Bool {
        let protectedPrefixes = ["vision_tower.", "audio_tower.", "vision_projector.", "audio_projector.", "language_model.lm_head"]
        if protectedPrefixes.contains(where: { path.hasPrefix($0) }) || path == "lm_head" || path.contains(".conv1d") { return true }
        if path.contains(".gate_up_projection") || path.contains(".gate_down_projection") { return true }
        return !WeightConverter.isLinearPath(path + ".weight")
    }
}

extension GigaChat35OmniModel {
    public convenience init(configurationData data: Data) throws {
        self.init(try JSONDecoder.json5().decode(GigaChat35OmniConfiguration.self, from: data).validated())
    }

    public static func registerAliases() async {
        for type in supportedModelTypes {
            await LLMTypeRegistry.shared.registerModelType(type) { data in try GigaChat35OmniModel(configurationData: data) }
            await VLMTypeRegistry.shared.registerModelType(type) { data in try GigaChat35OmniModel(configurationData: data) }
        }
    }

    public func encodeAudio(_ mel: MLXArray) -> MLXArray { audioTower(mel) }
    public func encodeVision(_ pixelValues: MLXArray) -> MLXArray { visionTower(pixelValues) }

    public func encodeVideo(_ pixelValues: MLXArray, grid: THW? = nil, reduced: Bool = true) -> MLXArray {
        let frameEmbeds = encodeVision(pixelValues)
        let (frameCount, frameTokens) = (grid?.t ?? frameEmbeds.dim(0), frameEmbeds.dim(1))
        let flat = frameEmbeds.reshaped(-1, configuration.textConfig.hiddenSize)
        guard reduced, frameCount > 1 else { return flat }
        let keptCount = min(frameTokens * frameCount, frameTokens + configuration.videoTokensPerFrame * (frameCount - 1))
        let diffs = abs(frameEmbeds[1..., 0..., 0...] - frameEmbeds[..<(frameCount - 1), 0..., 0...]).mean(axis: -1)
        let firstScores = MLXArray.full([1, frameTokens], values: MLXArray(Float.infinity, dtype: .float32))
        let order = stopGradient(argSort(-concatenated([firstScores, diffs.asType(.float32)], axis: 0).reshaped(-1), axis: 0))[..<keptCount]
        return flat.take(MLX.sorted(order, axis: 0), axis: 0)
    }

    public func spliceMultimodalEmbeddings(
        textIds: MLXArray, imageEmbeddings: MLXArray? = nil, videoEmbeddings: MLXArray? = nil, audioEmbeddings: MLXArray? = nil
    ) throws -> MLXArray {
        let ids = textIds.ndim == 1 ? textIds[.newAxis] : textIds
        let (imageMask, videoMask, audioMask) = (ids .== configuration.imageTokenId, ids .== configuration.videoTokenId, ids .== configuration.audioTokenId)
        var hidden = languageModel.model.embedTokens(MLX.where(imageMask .|| videoMask .|| audioMask, Int32(0), ids))
        hidden = try applySplice(hidden, mask: imageMask, features: imageEmbeddings, name: "image")
        hidden = try applySplice(hidden, mask: videoMask, features: videoEmbeddings, name: "video")
        return try applySplice(hidden, mask: audioMask, features: audioEmbeddings, name: "audio")
    }

    private func applySplice(_ hidden: MLXArray, mask: MLXArray, features: MLXArray?, name: String) throws -> MLXArray {
        let count = mask.asType(.int32).sum().item(Int.self)
        let flat = features.map { $0.ndim > 2 ? $0.reshaped(-1, configuration.textConfig.hiddenSize) : $0 }
        let featCount = flat?.dim(0) ?? 0
        guard count == featCount else { throw BasaltError.invalidRequestStructure(details: "gigachat3_5_omni \(name) placeholder count (\(count)) != feature tokens (\(featCount))") }
        guard count > 0, let flat else { return hidden }
        let idx = maximum(cumsum(mask.reshaped(-1).asType(.int32), axis: 0) - 1, 0).reshaped(mask.shape)
        return which(mask[.ellipsis, .newAxis], flat.take(idx, axis: 0).asType(hidden.dtype), hidden)
    }

    public static let tinyConfigJSON = """
        {"model_type":"gigachat3_5_omni","audio_stack_factor":2,"downsample_ratio":0.5,"video_tokens_per_frame":2,
         "image_token_id":250,"video_token_id":251,"audio_token_id":252,"video_audio_token_id":253,"tie_word_embeddings":false,
         "text_config":{"model_type":"gigachat3_5","vocab_size":256,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":4,
          "num_attention_heads":4,"num_key_value_heads":4,"kv_lora_rank":16,"q_lora_rank":16,"qk_nope_head_dim":8,"qk_rope_head_dim":8,"v_head_dim":8,
          "use_mla_scaling_factor":true,"gated_attention":true,"linear_attention_type":"gated_delta",
          "linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":8,"linear_value_head_dim":8,"linear_conv_kernel_dim":4,
          "full_attention_layers":[3],"norm_type":"ZeroCenteredGatedNorm","layernorm_type":"pre_post","layernorm_gating_weight":2.0,"norm_low_rank":16,
          "n_routed_experts":4,"num_experts_per_tok":2,"n_shared_experts":1,"moe_intermediate_size":32,"first_k_dense_replace":1,
          "scoring_func":"sigmoid","norm_topk_prob":true,"routed_scaling_factor":2.5,"router_expert_bias":true,"n_group":1,"topk_group":1,
          "rms_norm_eps":1e-6,"rope_theta":100000.0,"rope_interleave":true,"max_position_embeddings":512,"tie_word_embeddings":false},
         "audio_config":{"hidden_size":16,"num_hidden_layers":2,"num_attention_heads":2,"intermediate_size":32,"conv_kernel_size":5,
          "num_mel_bins":8,"subsampling_factor":4,"subsampling_conv_channels":16,"attention_chunk_size":8,"rope_theta":5000.0,"layer_norm_eps":1e-5,"audio_stack_factor":2},
         "vision_config":{"image_size":16,"patch_size":4,"num_channels":3,"hidden_size":16,"intermediate_size":32,"num_hidden_layers":2,
          "num_attention_heads":2,"qkv_bias":true,"qk_normalization":false,"hidden_act":"gelu","layer_norm_eps":1e-6,"norm_type":"layer_norm",
          "downsample_ratio":0.5,"video_tokens_per_frame":2,"select_layer":-1}}
        """
}

enum GigaChat35OmniCheckpoint {
    private static let quantParts = ["weight", "scales", "biases", "bias", "global_scale"]
    private static let expertAliases: [(raw: String, target: String)] = [
        ("gate_proj", "gate_proj"), ("up_proj", "up_proj"), ("down_proj", "down_proj"),
        ("w1", "gate_proj"), ("w3", "up_proj"), ("w2", "down_proj"),
    ]

    static func sanitize(_ weights: [String: MLXArray], config: GigaChat35OmniConfiguration) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for (rawKey, value) in weights {
            if let key = GigaChat35OmniKeyMap.canonicalize(rawKey, config: config) { out[key] = value }
        }
        GigaChat35AudioEncoder.normalizeConvWeights(&out, config: config.audioConfig)
        InternViTVisionTower.normalizeConvWeights(&out, config: config.visionConfig)
        for idx in 0 ..< config.textConfig.numHiddenLayers {
            if config.textConfig.layerKind(at: idx) == .linearAttention { normalizeLinearLayer(&out, layerIdx: idx, config: config.textConfig) }
            if config.textConfig.isMoELayer(idx) { canonicalizeMoELayer(&out, layerIdx: idx, config: config.textConfig) }
        }
        return out
    }

    private static func normalizeLinearLayer(_ out: inout [String: MLXArray], layerIdx: Int, config: GigaChat35TextConfiguration) {
        let prefix = "language_model.model.layers.\(layerIdx).linear_attn"
        let convKey = "\(prefix).conv1d.weight"
        if let w = out[convKey] {
            if w.ndim == 2 { out[convKey] = w.expandedDimensions(axis: -1) }
            else if w.ndim == 3, w.dim(1) == 1, w.dim(2) == config.linearConvKernelDim, config.linearConvKernelDim != 1 { out[convKey] = w.swappedAxes(1, 2) }
        }
        guard out["\(prefix).in_proj_qkvz.weight"] == nil,
              let qkv = out.removeValue(forKey: "\(prefix).in_proj_qkv.weight"), let z = out.removeValue(forKey: "\(prefix).in_proj_z.weight"),
              let b = out.removeValue(forKey: "\(prefix).in_proj_b.weight"), let a = out.removeValue(forKey: "\(prefix).in_proj_a.weight") else { return }
        let (hidden, nk, dk, vPerK, dv) = (config.hiddenSize, config.linearNumKeyHeads, config.linearKeyHeadDim, config.linearNumValueHeads / max(1, config.linearNumKeyHeads), config.linearValueHeadDim)
        let qk = MLX.split(qkv, indices: [nk * dk, 2 * nk * dk], axis: 0)
        out["\(prefix).in_proj_qkvz.weight"] = concatenated([qk[0].reshaped(nk, dk, hidden), qk[1].reshaped(nk, dk, hidden), qk[2].reshaped(nk, vPerK * dv, hidden), z.reshaped(nk, vPerK * dv, hidden)], axis: 1).reshaped(-1, hidden)
        out["\(prefix).in_proj_ba.weight"] = concatenated([b.reshaped(nk, vPerK, hidden), a.reshaped(nk, vPerK, hidden)], axis: 1).reshaped(-1, hidden)
    }

    private static func canonicalizeMoELayer(_ out: inout [String: MLXArray], layerIdx: Int, config: GigaChat35TextConfiguration) {
        let (mlpPrefix, expertsPrefix, switchPrefix) = ("language_model.model.layers.\(layerIdx).mlp", "language_model.model.layers.\(layerIdx).mlp.experts", "language_model.model.layers.\(layerIdx).mlp.switch_mlp")
        for part in quantParts {
            var gateUp = out.removeValue(forKey: "\(expertsPrefix).gate_up_proj.\(part)")
            if gateUp == nil, part == "weight" { gateUp = out.removeValue(forKey: "\(expertsPrefix).gate_up_proj") }
            if let gateUp {
                let mid = gateUp.dim(-2) / 2
                out["\(switchPrefix).gate_proj.\(part)"] = gateUp[.ellipsis, ..<mid, 0...]
                out["\(switchPrefix).up_proj.\(part)"] = gateUp[.ellipsis, mid..., 0...]
            }
            var down = out.removeValue(forKey: "\(expertsPrefix).down_proj.\(part)")
            if down == nil, part == "weight" { down = out.removeValue(forKey: "\(expertsPrefix).down_proj") }
            if let down { out["\(switchPrefix).down_proj.\(part)"] = down }
            for alias in expertAliases {
                if let stacked = out.removeValue(forKey: "\(expertsPrefix).\(alias.raw).\(part)") { out["\(switchPrefix).\(alias.target).\(part)"] = stacked }
            }
        }
        for alias in expertAliases where out["\(expertsPrefix).0.\(alias.raw).weight"] != nil {
            for part in quantParts where out["\(expertsPrefix).0.\(alias.raw).\(part)"] != nil {
                let slices = (0 ..< config.nRoutedExperts).compactMap { out.removeValue(forKey: "\(expertsPrefix).\($0).\(alias.raw).\(part)") }
                if slices.count == config.nRoutedExperts { out["\(switchPrefix).\(alias.target).\(part)"] = stacked(slices, axis: 0) }
            }
        }
        if config.usesExpertBias, out["\(mlpPrefix).gate.weight"] != nil, out["\(mlpPrefix).gate.e_score_correction_bias"] == nil {
            out["\(mlpPrefix).gate.e_score_correction_bias"] = MLXArray.zeros([config.nRoutedExperts], dtype: .float32)
        }
    }
}
