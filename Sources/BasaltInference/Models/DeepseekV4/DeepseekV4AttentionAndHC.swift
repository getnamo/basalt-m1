import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package enum DeepseekV4Activation {
    package static func swiglu(gate: MLXArray, up: MLXArray, limit: Float?) -> MLXArray {
        let product = silu(gate) * up
        guard let limit else { return product }
        return clip(product, min: -limit, max: limit)
    }

    package static func resolveDType(_ name: String?) -> DType? {
        switch name?.lowercased() {
        case "bfloat16", "bf16": .bfloat16
        case "float16", "fp16": .float16
        case "float32", "fp32": .float32
        default: nil
        }
    }
}

public struct DeepseekV4HyperConnectionGates {
    public let hPre: MLXArray
    public let hPost: MLXArray
    public let hRes: MLXArray

    public init(hPre: MLXArray, hPost: MLXArray, hRes: MLXArray) {
        self.hPre = hPre
        self.hPost = hPost
        self.hRes = hRes
    }
}

public final class DeepseekV4HyperConnection: Module {
    public let hiddenSize: Int
    public let hcMult: Int
    public let sinkhornIters: Int
    public let hcEps: Float
    public let rmsNormEps: Float
    public var forcePureMLX: Bool = false

    @ParameterInfo(key: "phi_weight") public var phiWeight: MLXArray
    @ParameterInfo(key: "alpha_pre") public var alphaPre: MLXArray
    @ParameterInfo(key: "alpha_post") public var alphaPost: MLXArray
    @ParameterInfo(key: "alpha_res") public var alphaRes: MLXArray
    @ParameterInfo(key: "bias_pre") public var biasPre: MLXArray
    @ParameterInfo(key: "bias_post") public var biasPost: MLXArray
    @ParameterInfo(key: "bias_res") public var biasRes: MLXArray

    public init(
        hiddenSize: Int,
        hcMult: Int,
        sinkhornIters: Int = 20,
        hcEps: Float = 1e-6,
        rmsNormEps: Float = 1e-6,
        alphaInit: Float = 0.01
    ) {
        let rate = max(hcMult, 1)
        let projDim = 2 * rate + rate * rate
        self.hiddenSize = hiddenSize
        self.hcMult = rate
        self.sinkhornIters = max(sinkhornIters, 1)
        self.hcEps = hcEps
        self.rmsNormEps = rmsNormEps
        self._phiWeight.wrappedValue = MLXArray.zeros([rate * hiddenSize, projDim], dtype: .float32)
        self._alphaPre.wrappedValue = MLXArray([alphaInit])
        self._alphaPost.wrappedValue = MLXArray([alphaInit])
        self._alphaRes.wrappedValue = MLXArray([alphaInit])
        self._biasPre.wrappedValue = MLXArray.zeros([rate], dtype: .float32)
        self._biasPost.wrappedValue = MLXArray.zeros([rate], dtype: .float32)
        self._biasRes.wrappedValue = MLXArray.eye(rate, dtype: .float32) * Float(2.0)
        super.init()
        train(false)
    }
}

extension DeepseekV4HyperConnection {
    public func computeGates(_ streams: MLXArray) -> DeepseekV4HyperConnectionGates {
        let x = streams.dtype == .float32 ? streams : streams.asType(.float32)
        let (b, l, n, d) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
        let flat = x.reshaped(b, l, n * d)
        let invRms = rsqrt((flat * flat).mean(axis: -1, keepDims: true) + rmsNormEps)
        let projected = matmul(flat, phiWeight.asType(.float32)) * invRms
        let preRaw = projected[0..., 0..., 0 ..< n] * alphaPre.asType(.float32) + biasPre.asType(.float32)
        let postRaw = projected[0..., 0..., n ..< (2 * n)] * alphaPost.asType(.float32) + biasPost.asType(.float32)
        let resRaw = projected[0..., 0..., (2 * n) ..< (2 * n + n * n)].reshaped(b, l, n, n)
            * alphaRes.asType(.float32) + biasRes.asType(.float32)
        let hPre = sigmoid(preRaw)
        let hPost = sigmoid(postRaw) * Float(2.0)
        let hRes = HyperConnectionSinkhornKernel.project(
            logits: resRaw,
            iterations: sinkhornIters,
            eps: hcEps,
            useMetal: !training && !forcePureMLX
        )
        return DeepseekV4HyperConnectionGates(hPre: hPre, hPost: hPost, hRes: hRes)
    }

    public func preRead(_ streams: MLXArray, gates: DeepseekV4HyperConnectionGates) -> MLXArray {
        let x = streams.dtype == .float32 ? streams : streams.asType(.float32)
        return (x * gates.hPre.expandedDimensions(axis: -1)).sum(axis: -2)
    }

    public func mix(
        _ streams: MLXArray,
        sublayerOutput: MLXArray,
        gates: DeepseekV4HyperConnectionGates
    ) -> MLXArray {
        let x = streams.dtype == .float32 ? streams : streams.asType(.float32)
        let writeTerm = gates.hPost.expandedDimensions(axis: -1)
            * sublayerOutput.asType(.float32).expandedDimensions(axis: -2)
        return matmul(gates.hRes, x) + writeTerm
    }

    public func callAsFunction(
        _ streams: MLXArray,
        computeDType: DType,
        body: (MLXArray) -> MLXArray
    ) -> MLXArray {
        let gates = computeGates(streams)
        let branchIn = preRead(streams, gates: gates).asType(computeDType)
        return mix(streams, sublayerOutput: body(branchIn), gates: gates)
    }
}

extension DeepseekV4HyperConnection {
    public static func expandStreams(_ x: MLXArray, rate: Int) -> MLXArray {
        HyperConnectionSublayer.expandStreams(x, rate: rate)
    }

    public static func collapseStreams(_ streams: MLXArray) -> MLXArray {
        HyperConnectionSublayer.collapseStreams(streams, mode: .mean)
    }

    public static func distributeProbeDelta(
        streams: MLXArray,
        collapsed: MLXArray,
        edited: MLXArray
    ) -> MLXArray {
        HyperConnectionSublayer.distributeProbeDelta(streams: streams, collapsed: collapsed, edited: edited, mode: .mean)
    }
}

public final class DeepseekV4SparseIndexer: Module {
    public struct Config: Sendable, Equatable {
        public let hiddenSize: Int
        public let qInputDim: Int
        public let keyInputDim: Int
        public let indexHeads: Int
        public let indexHeadDim: Int
        public let topK: Int
        public let eps: Float

        public init(
            hiddenSize: Int,
            qInputDim: Int,
            keyInputDim: Int,
            indexHeads: Int,
            indexHeadDim: Int,
            topK: Int
        ) {
            self.hiddenSize = hiddenSize
            self.qInputDim = qInputDim
            self.keyInputDim = keyInputDim
            self.indexHeads = max(1, indexHeads)
            self.indexHeadDim = max(1, indexHeadDim)
            self.topK = max(1, topK)
            self.eps = 1e-6
        }
    }

    public let indexHeads: Int
    public let indexHeadDim: Int
    public let topK: Int
    public let weightScale: Float
    public var forcePureMLX: Bool = false

    @ModuleInfo(key: "wq_b") public var wqB: Linear
    @ModuleInfo(key: "wk") public var wk: Linear
    @ModuleInfo(key: "k_norm") public var kNorm: LayerNorm
    @ModuleInfo(key: "weights_proj") public var weightsProj: Linear

    public init(_ config: Config, eps: Float = 1e-6) {
        self.indexHeads = config.indexHeads
        self.indexHeadDim = config.indexHeadDim
        self.topK = config.topK
        self.weightScale = 1.0 / Float(config.indexHeadDim).squareRoot()
        self._wqB.wrappedValue = Linear(config.qInputDim, config.indexHeads * config.indexHeadDim, bias: false)
        self._wk.wrappedValue = Linear(config.keyInputDim, config.indexHeadDim, bias: false)
        self._kNorm.wrappedValue = LayerNorm(dimensions: config.indexHeadDim, eps: eps)
        self._weightsProj.wrappedValue = Linear(config.hiddenSize, config.indexHeads, bias: false)
        super.init()
    }

    public func scoreAndSelectTopK(
        x: MLXArray,
        qInput: MLXArray?,
        cachedKeys: MLXArray,
        allowedMask: MLXArray?,
        useMetal: Bool
    ) -> (indices: MLXArray, scores: MLXArray) {
        let batch = x.dim(0)
        let lQ = x.dim(1)
        let lK = cachedKeys.dim(2)
        guard batch > 0, lQ > 0, lK > 0 else {
            return (MLXArray.zeros([batch, lQ, 0], type: Int32.self), MLXArray.zeros([batch, lQ, 0], dtype: .float32))
        }
        let qIndex = wqB(qInput ?? x).reshaped(batch, lQ, indexHeads, indexHeadDim)
        let keySrc = cachedKeys.dim(1) == 1 ? cachedKeys.squeezed(axis: 1) : cachedKeys.mean(axis: 1)
        let kIndex = kNorm(wk(keySrc)).asType(qIndex.dtype)
        let weights = weightsProj(x).asType(.float32) * weightScale
        let rawScores = DSALightningIndexerMetal.score(
            q: qIndex,
            k: kIndex,
            weights: weights,
            options: DSALightningIndexerMetal.ScoreOptions(causal: false, qOffset: nil, useMetal: useMetal && !forcePureMLX)
        )
        let maskedScores = allowedMask.map { MLX.where($0, rawScores, MLXArray(-Float.infinity)) } ?? rawScores
        let kSel = min(topK, lK)
        let picked = BlockSparseRoutingMetal.deterministicTopIndices(maskedScores, k: kSel)
        let pickedScores = takeAlong(maskedScores, picked, axis: -1)
        let validIndices = MLX.where(pickedScores .> MLXArray(-Float.infinity), picked, MLXArray(Int32(-1)))
        return (validIndices, maskedScores)
    }
}

public final class DeepseekV4MQA512Attention: Module {
    public let layerIdx: Int
    public let numHeads: Int
    public let numKVHeads: Int
    public let headDim: Int
    public let qLoraRank: Int?
    public let oLoraRank: Int?
    public let oGroups: Int
    public let slidingWindow: Int?
    public let scale: Float
    let rope: any RoPELayer

    @ModuleInfo(key: "q_proj") public var qProj: Linear?
    @ModuleInfo(key: "q_a_proj") public var qAProj: Linear?
    @ModuleInfo(key: "q_a_layernorm") public var qALayerNorm: RMSNorm?
    @ModuleInfo(key: "q_b_proj") public var qBProj: Linear?
    @ModuleInfo(key: "k_proj") public var kProj: Linear
    @ModuleInfo(key: "v_proj") public var vProj: Linear
    @ModuleInfo(key: "o_a_proj") public var oAProj: Module?
    @ModuleInfo(key: "o_b_proj") public var oBProj: Linear?
    @ModuleInfo(key: "o_proj") public var oProj: Linear?
    @ModuleInfo(key: "indexer") public var indexer: DeepseekV4SparseIndexer?

    public init(_ config: DeepseekV4Configuration, layerIdx: Int) {
        self.layerIdx = layerIdx
        self.numHeads = config.numAttentionHeads
        self.numKVHeads = config.numKeyValueHeads
        self.headDim = config.headDim
        self.qLoraRank = config.qLoraRank
        self.oLoraRank = config.oLoraRank
        self.oGroups = config.oGroups
        self.slidingWindow = config.usesSlidingWindow(layer: layerIdx) ? config.slidingWindow : nil
        let mlxScaling = Self.mlxRoPEScaling(config.ropeScaling)
        self.scale = MLAConfig.softmaxScale(qkHeadDim: config.headDim, ropeScaling: mlxScaling)
        self.rope = initializeRope(
            dims: config.rotaryDim,
            base: config.ropeTheta,
            traditional: config.ropeInterleave,
            scalingConfig: mlxScaling,
            maxPositionEmbeddings: config.maxPositionEmbeddings
        )
        self._kProj.wrappedValue = Linear(config.hiddenSize, config.numKeyValueHeads * config.headDim, bias: config.attentionBias)
        self._vProj.wrappedValue = Linear(config.hiddenSize, config.numKeyValueHeads * config.headDim, bias: config.attentionBias)
        super.init()
        configureQueryAndOutput(config)
    }

    public func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        let batch = x.dim(0)
        let length = x.dim(1)
        let resolvedMask = resolveEffectiveMask(mask, length: length, cache: cache)
        let offset = cache?.ropeOffset
        let (queries, qLatent) = projectQueries(x, batch: batch, length: length, offset: offset)
        let rawKeys = kProj(x).reshaped(batch, length, numKVHeads, headDim).transposed(0, 2, 1, 3)
        let keys = applyRotaryPosition(rope, to: rawKeys, offset: offset)
        let values = vProj(x).reshaped(batch, length, numKVHeads, headDim).transposed(0, 2, 1, 3)
        let attended = attend(AttendInputs(
            x: x, qLatent: qLatent, queries: queries, keys: keys,
            values: values, mask: resolvedMask, cache: cache, probe: probe
        ))
        let probed = GigaChat4ProbeHelper.applyHeadProbe(attended, layerIdx: layerIdx, heads: numHeads, probe: probe)
        return projectOutput(probed, batch: batch, length: length)
    }
}

extension DeepseekV4MQA512Attention {
    private struct AttendInputs {
        let x: MLXArray
        let qLatent: MLXArray?
        let queries: MLXArray
        let keys: MLXArray
        let values: MLXArray
        let mask: MLXFast.ScaledDotProductAttentionMaskMode
        let cache: KVCache?
        let probe: (any ForwardProbe)?
    }

    private func configureQueryAndOutput(_ config: DeepseekV4Configuration) {
        let hidden = config.hiddenSize
        let bias = config.attentionBias
        if let qLoraRank = config.qLoraRank {
            self._qAProj.wrappedValue = Linear(hidden, qLoraRank, bias: bias)
            self._qALayerNorm.wrappedValue = RMSNorm(dimensions: qLoraRank, eps: config.rmsNormEps)
            self._qBProj.wrappedValue = Linear(qLoraRank, config.numAttentionHeads * config.headDim, bias: false)
        } else {
            self._qProj.wrappedValue = Linear(hidden, config.numAttentionHeads * config.headDim, bias: bias)
        }
        if let oLoraRank = config.oLoraRank {
            let groupIn = (config.numAttentionHeads / config.oGroups) * config.headDim
            self._oAProj.wrappedValue = MultiLinear(inputDims: groupIn, outputDims: oLoraRank / config.oGroups, numHeads: config.oGroups)
            self._oBProj.wrappedValue = Linear(oLoraRank, hidden, bias: bias)
        } else {
            self._oProj.wrappedValue = Linear(config.numAttentionHeads * config.headDim, hidden, bias: bias)
        }
        self._indexer.wrappedValue = config.indexTopK.map { topK in
            DeepseekV4SparseIndexer(DeepseekV4SparseIndexer.Config(
                hiddenSize: hidden, qInputDim: config.qLoraRank ?? hidden, keyInputDim: config.headDim,
                indexHeads: config.indexNHeads, indexHeadDim: config.indexHeadDim, topK: topK
            ), eps: config.rmsNormEps)
        }
    }

    private func projectQueries(
        _ x: MLXArray,
        batch: Int,
        length: Int,
        offset: RoPEOffset?
    ) -> (queries: MLXArray, qLatent: MLXArray?) {
        let rawQ: MLXArray
        let qLatent: MLXArray?
        if let qAProj, let qALayerNorm, let qBProj {
            let compressed = qALayerNorm(qAProj(x))
            qLatent = compressed
            rawQ = qBProj(compressed)
        } else if let qProj {
            qLatent = nil
            rawQ = qProj(x)
        } else {
            preconditionFailure("DeepseekV4MQA512Attention missing query projection")
        }
        let shaped = rawQ.reshaped(batch, length, numHeads, headDim).transposed(0, 2, 1, 3)
        return (applyRotaryPosition(rope, to: shaped, offset: offset), qLatent)
    }

    private func projectOutput(_ attended: MLXArray, batch: Int, length: Int) -> MLXArray {
        let merged = attended.transposed(0, 2, 1, 3)
        if let oAProj, let oBProj, let oLoraRank {
            let groupIn = (numHeads / oGroups) * headDim
            let grouped = merged.reshaped(batch, length, oGroups, groupIn).transposed(0, 2, 1, 3)
            let compressed = callMultiLinear(oAProj, grouped).transposed(0, 2, 1, 3).reshaped(batch, length, oLoraRank)
            return oBProj(compressed)
        }
        guard let oProj else {
            preconditionFailure("DeepseekV4MQA512Attention missing output projection")
        }
        return oProj(merged.reshaped(batch, length, -1))
    }

    private func resolveEffectiveMask(
        _ mask: MLXFast.ScaledDotProductAttentionMaskMode,
        length: Int,
        cache: KVCache?
    ) -> MLXFast.ScaledDotProductAttentionMaskMode {
        guard let slidingWindow else { return mask }
        if case .array = mask { return mask }
        if let cache { return makeAttentionMask(n: length, cache: cache, windowSize: slidingWindow) }
        if case .causal = mask, length > slidingWindow {
            return .array(createCausalMask(n: length, offset: 0, windowSize: slidingWindow))
        }
        return mask
    }

    private func attend(_ inputs: AttendInputs) -> MLXArray {
        if indexer == nil, let qcache = inputs.cache as? QuantizedKVCacheProtocol {
            return attendQuantized(inputs, qcache: qcache)
        }
        let (cachedK, cachedV) = inputs.cache?.update(keys: inputs.keys, values: inputs.values) ?? (inputs.keys, inputs.values)
        let lQ = inputs.queries.dim(2)
        let lK = cachedK.dim(2)
        let enforceNonRotatingWindow = inputs.cache == nil || !(inputs.cache is RotatingKVCache)
        let allowed = Self.buildAllowedMask(
            mask: inputs.mask,
            lQ: lQ,
            lK: lK,
            slidingWindow: enforceNonRotatingWindow ? slidingWindow : nil
        )
        if let indexer {
            let topIndices = indexer.scoreAndSelectTopK(
                x: inputs.x,
                qInput: inputs.qLatent,
                cachedKeys: cachedK,
                allowedMask: allowed,
                useMetal: !training
            ).indices
            return sparseAttention(queries: inputs.queries, keys: cachedK, values: cachedV, topIndices: topIndices, probe: inputs.probe)
        }
        return denseAttention(queries: inputs.queries, keys: cachedK, values: cachedV, mask: inputs.mask, probe: inputs.probe)
    }

    private func attendQuantized(_ inputs: AttendInputs, qcache: any QuantizedKVCacheProtocol) -> MLXArray {
        let (qKeys, qValues) = qcache.updateQuantized(keys: inputs.keys, values: inputs.values)
        if inputs.probe?.wantsAttention(layer: layerIdx) != true {
            return quantizedScaledDotProductAttention(
                queries: inputs.queries, quantizedKeys: qKeys, quantizedValues: qValues, scale: scale,
                mask: inputs.mask, groupSize: qcache.groupSize, bits: qcache.bits, mode: qcache.mode
            )
        }
        let dK = dequantized(qKeys.0, scales: qKeys.1, biases: qKeys.2, groupSize: qcache.groupSize, bits: qcache.bits, mode: qcache.mode).asType(inputs.queries.dtype)
        let dV = dequantized(qValues.0, scales: qValues.1, biases: qValues.2, groupSize: qcache.groupSize, bits: qcache.bits, mode: qcache.mode).asType(inputs.queries.dtype)
        return denseAttention(queries: inputs.queries, keys: dK, values: dV, mask: inputs.mask, probe: inputs.probe)
    }
}

extension DeepseekV4MQA512Attention {
    private func denseAttention(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        probe: (any ForwardProbe)?
    ) -> MLXArray {
        guard probe?.wantsAttention(layer: layerIdx) == true else {
            return MLXFast.scaledDotProductAttention(queries: queries, keys: keys, values: values, scale: scale, mask: mask)
        }
        let (b, _, lQ, d) = (queries.dim(0), queries.dim(1), queries.dim(2), queries.dim(3))
        let lK = keys.dim(2)
        let kExp = broadcastKV(keys, batch: b, length: lK, dim: d)
        let vExp = broadcastKV(values, batch: b, length: lK, dim: d)
        var scores = matmul(queries.asType(.float32), kExp.asType(.float32).swappedAxes(-1, -2)) * scale
        if let allowed = Self.buildAllowedMask(mask: mask, lQ: lQ, lK: lK, slidingWindow: nil) {
            scores = MLX.where(allowed.expandedDimensions(axis: 1), scores, MLXArray(-Float.infinity))
        }
        let probs = softmax(scores, axis: -1, precise: true)
        probe?.attentionWeights(layer: layerIdx, probs)
        return matmul(probs, vExp.asType(.float32)).asType(queries.dtype)
    }

    private func sparseAttention(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        topIndices: MLXArray,
        probe: (any ForwardProbe)?
    ) -> MLXArray {
        let (b, h, lQ, d) = (queries.dim(0), queries.dim(1), queries.dim(2), queries.dim(3))
        let lK = keys.dim(2)
        let kSel = topIndices.dim(-1)
        guard kSel > 0, lK > 0 else { return MLXArray.zeros(queries.shape, dtype: queries.dtype) }
        let idx = topIndices.asType(.int32)
        let valid = (idx .>= Int32(0)) .&& (idx .< Int32(lK))
        let safeIdx = MLX.where(valid, idx, MLXArray(Int32(0)))
        let gatherIdx = stopGradient(safeIdx.reshaped(b, 1, lQ * kSel, 1))
        let kSelT = broadcastKV5D(takeAlong(keys, gatherIdx, axis: 2).reshaped(b, numKVHeads, lQ, kSel, d), batch: b, lQ: lQ, kSel: kSel, dim: d)
        let vSelT = broadcastKV5D(takeAlong(values, gatherIdx, axis: 2).reshaped(b, numKVHeads, lQ, kSel, d), batch: b, lQ: lQ, kSel: kSel, dim: d)
        let logits = matmul(queries.asType(.float32).expandedDimensions(axis: -2), kSelT.asType(.float32).swappedAxes(-1, -2))
            .squeezed(axis: -2) * scale
        let activeValid = valid.expandedDimensions(axis: 1) .&& (logits .!= MLXArray(-Float.infinity))
        let anyValid = activeValid.any(axis: -1, keepDims: true)
        let masked = MLX.where(activeValid, logits, MLXArray(-Float.infinity))
        let probs = MLX.where(anyValid, softmax(MLX.where(anyValid, masked, MLXArray(Float(0))), axis: -1), MLXArray(Float(0)))
        if probe?.wantsAttention(layer: layerIdx) == true {
            let denseProbs = MLXArray.zeros([b, h, lQ, lK], dtype: .float32)
            let scatterIdx = broadcast(safeIdx.expandedDimensions(axis: 1), to: [b, h, lQ, kSel])
            probe?.attentionWeights(layer: layerIdx, putAlong(denseProbs, scatterIdx, values: probs, axis: -1))
        }
        return matmul(probs.expandedDimensions(axis: -2), vSelT.asType(.float32)).squeezed(axis: -2).asType(queries.dtype)
    }

    private func broadcastKV(_ arr: MLXArray, batch: Int, length: Int, dim: Int) -> MLXArray {
        if numKVHeads == 1 || numKVHeads == numHeads { return arr }
        let g = numHeads / numKVHeads
        return broadcast(arr.expandedDimensions(axis: 2), to: [batch, numKVHeads, g, length, dim]).reshaped(batch, numHeads, length, dim)
    }

    private func broadcastKV5D(_ arr: MLXArray, batch: Int, lQ: Int, kSel: Int, dim: Int) -> MLXArray {
        if numKVHeads == 1 || numKVHeads == numHeads { return arr }
        let g = numHeads / numKVHeads
        return broadcast(arr.expandedDimensions(axis: 2), to: [batch, numKVHeads, g, lQ, kSel, dim]).reshaped(batch, numHeads, lQ, kSel, dim)
    }

    private static func buildAllowedMask(
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        lQ: Int,
        lK: Int,
        slidingWindow: Int?
    ) -> MLXArray? {
        var allowed: MLXArray?
        switch mask {
        case .none:
            allowed = nil
        case .causal:
            if lQ > 1 {
                let qOff = max(0, lK - lQ)
                let qPos = MLXArray(Int32(qOff) ..< Int32(qOff + lQ)).reshaped(1, lQ, 1)
                let kPos = MLXArray(Int32(0) ..< Int32(lK)).reshaped(1, 1, lK)
                allowed = kPos .<= qPos
            }
        case .array(let arr):
            allowed = normalizeArrayMask(arr, lQ: lQ, lK: lK)
        case .arrays(let arrs):
            allowed = arrs.first.map { normalizeArrayMask($0, lQ: lQ, lK: lK) }
        }
        if let slidingWindow, lK > slidingWindow {
            let qOff = max(0, lK - lQ)
            let qPos = MLXArray(Int32(qOff) ..< Int32(qOff + lQ)).reshaped(1, lQ, 1)
            let kPos = MLXArray(Int32(0) ..< Int32(lK)).reshaped(1, 1, lK)
            let windowAllowed = (kPos .<= qPos) .&& (kPos .> (qPos - Int32(slidingWindow)))
            allowed = allowed.map { $0 .&& windowAllowed } ?? windowAllowed
        }
        return allowed
    }

    private static func normalizeArrayMask(_ arr: MLXArray, lQ: Int, lK: Int) -> MLXArray {
        let boolArr = arr.dtype == .bool ? arr : (arr .> MLXArray(Float(-1e9)))
        if boolArr.ndim == 1 { return boolArr.reshaped(1, 1, boolArr.dim(0)) }
        if boolArr.ndim == 2 { return boolArr.reshaped(1, boolArr.dim(0), boolArr.dim(1)) }
        if boolArr.ndim == 3 { return boolArr }
        return boolArr[0..., 0, 0..., 0...].reshaped(-1, lQ, lK)
    }

    private static func mlxRoPEScaling(_ raw: [String: DeepseekV4ConfigScalar]?) -> [String: StringOrNumber]? {
        raw?.mapValues { scalar in
            switch scalar {
            case .bool(let v): .bool(v)
            case .int(let v): .int(v)
            case .float(let v): .float(v)
            case .ints(let v): .ints(v)
            case .floats(let v): .floats(v)
            case .string(let v): .string(v)
            }
        }
    }
}
