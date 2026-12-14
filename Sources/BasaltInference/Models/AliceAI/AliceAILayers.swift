import Foundation
import MLX
import MLXLMCommon
import MLXNN

package final class AliceAIZeroCenteredRMSNorm: Module, UnaryLayer {
    let eps: Float
    var weight: MLXArray

    package init(dimensions: Int, eps: Float = 1e-6) {
        self.eps = eps
        self.weight = MLXArray.zeros([dimensions], dtype: .float32)
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        let scale = MLXArray(Float(1), dtype: .float32) + weight.asType(.float32)
        return MLXFast.rmsNorm(x.asType(.float32), weight: scale, eps: eps).asType(x.dtype)
    }
}

package enum AliceAIBlockAttnRes {
    package static func mix(
        completed: [MLXArray],
        partial: MLXArray?,
        projection: Linear,
        normWeight: MLXArray,
        eps: Float
    ) -> MLXArray {
        let sources = partial.map { completed + [$0] } ?? completed
        let stacked = MLX.stacked(sources, axis: 0)
        let keys = MLXFast.rmsNorm(
            stacked.asType(.float32),
            weight: normWeight.asType(.float32),
            eps: eps
        )
        let scores: MLXArray
        if let quantized = projection as? QuantizedLinear {
            let inputDType = quantized.scales.dtype.isFloatingPoint ? quantized.scales.dtype : .float32
            scores = projection(keys.asType(inputDType)).asType(.float32).squeezed(axis: -1)
        } else if type(of: projection) == Linear.self {
            scores = matmul(keys, projection.weight.asType(.float32).T).squeezed(axis: -1)
        } else {
            let inputDType = projection.weight.dtype.isFloatingPoint ? projection.weight.dtype : .float32
            scores = projection(keys.asType(inputDType)).asType(.float32).squeezed(axis: -1)
        }
        let weights = softmax(scores, axis: 0, precise: true).asType(stacked.dtype)
        return (stacked * weights.expandedDimensions(axis: -1)).sum(axis: 0)
    }
}

package final class AliceAIFinalBlockAttnRes: Module {
    let rmsNormEps: Float

    @ModuleInfo(key: "res_proj") var resProj: Linear
    @ParameterInfo(key: "res_norm_weight") var resNormWeight: MLXArray

    package init(_ config: AliceAIConfiguration) {
        self.rmsNormEps = config.rmsNormEps
        self._resProj.wrappedValue = Linear(config.hiddenSize, 1, bias: false)
        self._resNormWeight.wrappedValue = MLXArray.ones([config.hiddenSize], dtype: .float32)
    }

    package func callAsFunction(completed: [MLXArray], partial: MLXArray?) -> MLXArray {
        AliceAIBlockAttnRes.mix(
            completed: completed,
            partial: partial,
            projection: resProj,
            normWeight: resNormWeight,
            eps: rmsNormEps
        )
    }
}

package final class AliceAILinearAttention: Module {
    let layerIdx: Int
    let numHeads: Int
    let kvHeads: Int
    let headDim: Int
    let headVDim: Int
    let convKernelSize: Int
    let allowNegativeEigenvalues: Bool
    let scale: Float

    @ModuleInfo(key: "q_conv1d") var qConv1d: Conv1d
    @ModuleInfo(key: "k_conv1d") var kConv1d: Conv1d
    @ModuleInfo(key: "v_conv1d") var vConv1d: Conv1d
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "f_a_proj") var fAProj: Linear
    @ModuleInfo(key: "f_b_proj") var fBProj: Linear
    @ModuleInfo(key: "b_proj") var bProj: Linear
    @ModuleInfo(key: "g_a_proj") var gAProj: Linear
    @ModuleInfo(key: "g_b_proj") var gBProj: Linear
    @ModuleInfo(key: "o_norm") var oNorm: RMSNorm
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ParameterInfo(key: "a_log_bias") var aLogBias: MLXArray
    @ParameterInfo(key: "dt_bias") var dtBias: MLXArray

    package init(_ config: AliceAIConfiguration, layerIdx: Int) {
        self.layerIdx = layerIdx
        self.numHeads = config.linearNumValueHeads
        self.kvHeads = config.linearNumKeyHeads
        self.headDim = config.linearKeyHeadDim
        self.headVDim = config.linearValueHeadDim
        self.convKernelSize = config.linearConvKernelDim
        self.allowNegativeEigenvalues = config.kdaAllowNegativeEigenvalues
        self.scale = pow(Float(config.linearKeyHeadDim), -0.5)

        let hidden = config.hiddenSize
        let keyDim = kvHeads * headDim
        let valueDim = numHeads * headVDim
        self._qConv1d.wrappedValue = Self.makeDepthwiseConv(channels: keyDim, kernelSize: convKernelSize)
        self._kConv1d.wrappedValue = Self.makeDepthwiseConv(channels: keyDim, kernelSize: convKernelSize)
        self._vConv1d.wrappedValue = Self.makeDepthwiseConv(channels: valueDim, kernelSize: convKernelSize)
        self._qProj.wrappedValue = Linear(hidden, keyDim, bias: false)
        self._kProj.wrappedValue = Linear(hidden, keyDim, bias: false)
        self._vProj.wrappedValue = Linear(hidden, valueDim, bias: false)
        self._fAProj.wrappedValue = Linear(hidden, headVDim, bias: false)
        self._fBProj.wrappedValue = Linear(headVDim, keyDim, bias: false)
        self._bProj.wrappedValue = Linear(hidden, kvHeads, bias: false)
        self._gAProj.wrappedValue = Linear(hidden, headVDim, bias: false)
        self._gBProj.wrappedValue = Linear(headVDim, valueDim, bias: false)
        self._oNorm.wrappedValue = RMSNorm(dimensions: headVDim, eps: config.rmsNormEps)
        self._oProj.wrappedValue = Linear(valueDim, hidden, bias: false)
        self._aLogBias.wrappedValue = MLXArray.zeros([kvHeads], dtype: .float32)
        self._dtBias.wrappedValue = MLXArray.zeros([keyDim], dtype: .float32)
    }

    package func callAsFunction(
        _ x: MLXArray,
        cache: (any KVCache)?,
        probe: (any ForwardProbe)? = nil,
        useKernel: Bool? = nil
    ) -> MLXArray {
        let steps = x.dim(1)
        guard let kdaCache = cache as? AliceAIKDACache else {
            return forwardChunk(x, cache: cache, probe: probe, useKernel: useKernel)
        }
        if steps > 1, steps <= AliceAIKDACache.maximumRewind {
            kdaCache.resetCheckpoints(savingCurrent: true)
            var pieces: [MLXArray] = []
            pieces.reserveCapacity(steps)
            for idx in 0 ..< steps {
                let slice = x[0..., idx ..< (idx + 1), 0...]
                pieces.append(forwardChunk(slice, cache: cache, probe: probe, useKernel: useKernel))
                kdaCache.pushCheckpoint()
            }
            return concatenated(pieces, axis: 1)
        }
        if steps == 1 {
            if !kdaCache.hasCheckpoints {
                kdaCache.resetCheckpoints(savingCurrent: true)
            }
            let out = forwardChunk(x, cache: cache, probe: probe, useKernel: useKernel)
            kdaCache.pushCheckpoint()
            return out
        }
        kdaCache.resetCheckpoints(savingCurrent: false)
        let out = forwardChunk(x, cache: cache, probe: probe, useKernel: useKernel)
        if steps > 0 {
            kdaCache.resetCheckpoints(savingCurrent: true)
        }
        return out
    }

    private func forwardChunk(
        _ x: MLXArray,
        cache: (any KVCache)?,
        probe: (any ForwardProbe)?,
        useKernel: Bool?
    ) -> MLXArray {
        let batch = x.dim(0)
        let steps = x.dim(1)
        let dtype = x.dtype
        let arraysCache = cache as? ArraysCache
        let kdaCache = cache as? AliceAIKDACache
        let ssmMask = arraysCache?.makeMask(N: steps)

        let (qConv, kConv, vConv) = convolveQKV(x, arraysCache: arraysCache, kdaCache: kdaCache, mask: ssmMask)
        let q = Self.l2Normalize(qConv.reshaped(batch, steps, kvHeads, headDim)) * scale
        let k = Self.l2Normalize(kConv.reshaped(batch, steps, kvHeads, headDim))
        let v = vConv.reshaped(batch, steps, numHeads, headVDim).asType(.float32)
        let (decay, beta) = computeDecayAndBeta(x, batch: batch, steps: steps)

        let prevState = kdaCache?[3] ?? arraysCache?[3]
        let inputs = BailingHybridKDAInputs(q: q, k: k, v: v, decay: decay, beta: beta)
        let (recurrenceOut, nextState) = BailingHybridKDAOps.recurrentUpdate(
            inputs,
            state: prevState,
            mask: ssmMask,
            useKernel: useKernel ?? !training
        )
        if let kdaCache {
            kdaCache[3] = nextState
            kdaCache.advance(steps)
        } else if let arraysCache {
            arraysCache[3] = nextState
            arraysCache.advance(steps)
        }

        let gateRaw = gBProj(gAProj(x)).reshaped(batch, steps, numHeads, headVDim)
        let gate = sigmoid(gateRaw.asType(.float32)).asType(dtype)
        var gated = oNorm(recurrenceOut.asType(dtype)) * gate
        if let probe {
            gated = applyHeadProbe(gated, probe: probe)
        }
        return oProj(gated.reshaped(batch, steps, -1))
    }
}

extension AliceAILinearAttention {
    package static func l2Normalize(_ x: MLXArray) -> MLXArray {
        let xf = x.asType(.float32)
        let norm = sqrt((xf * xf).sum(axis: -1, keepDims: true))
        return xf / maximum(norm, MLXArray(Float(1e-12), dtype: .float32))
    }

    private func computeDecayAndBeta(_ x: MLXArray, batch: Int, steps: Int) -> (MLXArray, MLXArray) {
        let alpha = fBProj(fAProj(x)).reshaped(batch, steps, kvHeads, headDim)
        let gLog = BailingHybridKDAOps.decayLogGate(
            f: alpha,
            aLog: aLogBias,
            dtBias: dtBias.reshaped(kvHeads, headDim),
            safeGate: false,
            lowerBound: 0
        )
        var decay = exp(gLog)
        var beta = sigmoid(bProj(x).asType(.float32))
        if allowNegativeEigenvalues {
            beta = beta * Float(2)
        }
        if numHeads != kvHeads {
            let repeatFactor = numHeads / kvHeads
            decay = repeated(decay, count: repeatFactor, axis: 2)
            beta = repeated(beta, count: repeatFactor, axis: 2)
        }
        return (decay, beta)
    }

    private func convolveQKV(
        _ x: MLXArray,
        arraysCache: ArraysCache?,
        kdaCache: AliceAIKDACache?,
        mask: MLXArray?
    ) -> (MLXArray, MLXArray, MLXArray) {
        var qIn = qProj(x)
        var kIn = kProj(x)
        var vIn = vProj(x)
        if let mask {
            let expanded = mask.expandedDimensions(axis: -1)
            qIn = MLX.where(expanded, qIn, MLXArray.zeros(like: qIn))
            kIn = MLX.where(expanded, kIn, MLXArray.zeros(like: kIn))
            vIn = MLX.where(expanded, vIn, MLXArray.zeros(like: vIn))
        }
        let (qOut, qState) = causalConv(qIn, conv: qConv1d, state: kdaCache?[0] ?? arraysCache?[0])
        let (kOut, kState) = causalConv(kIn, conv: kConv1d, state: kdaCache?[1] ?? arraysCache?[1])
        let (vOut, vState) = causalConv(vIn, conv: vConv1d, state: kdaCache?[2] ?? arraysCache?[2])
        if let kdaCache {
            kdaCache[0] = qState
            kdaCache[1] = kState
            kdaCache[2] = vState
        } else if let arraysCache {
            arraysCache[0] = qState
            arraysCache[1] = kState
            arraysCache[2] = vState
        }
        return (qOut, kOut, vOut)
    }

    private func causalConv(_ x: MLXArray, conv: Conv1d, state: MLXArray?) -> (MLXArray, MLXArray) {
        let batch = x.dim(0)
        let steps = x.dim(1)
        let channels = x.dim(2)
        let history = max(convKernelSize - 1, 0)
        let previous = state ?? MLXArray.zeros([batch, history, channels], dtype: x.dtype)
        guard steps > 0 else {
            return (MLXArray.zeros([batch, 0, channels], dtype: x.dtype), previous)
        }
        let convInput = concatenated([previous, x], axis: 1)
        let out = silu(conv(convInput))
        let total = convInput.dim(1)
        let newState = history == 0
            ? MLXArray.zeros([batch, 0, channels], dtype: x.dtype)
            : contiguous(convInput[0..., (total - history)..., 0...])
        return (out, newState)
    }

    private func applyHeadProbe(_ gated: MLXArray, probe: any ForwardProbe) -> MLXArray {
        var perHead = gated.transposed(0, 2, 1, 3)
        if let headMask = probe.headMask(layer: layerIdx) {
            perHead = perHead * headMask.reshaped(1, numHeads, 1, 1).asType(perHead.dtype)
        }
        probe.headOutputs(layer: layerIdx, perHead)
        return perHead.transposed(0, 2, 1, 3)
    }

    private static func makeDepthwiseConv(channels: Int, kernelSize: Int) -> Conv1d {
        Conv1d(
            inputChannels: channels,
            outputChannels: channels,
            kernelSize: kernelSize,
            stride: 1,
            padding: 0,
            dilation: 1,
            groups: channels,
            bias: false
        )
    }
}

package final class AliceAIAttention: Module {
    let layerIdx: Int
    let numHeads: Int
    let kvHeads: Int
    let headDim: Int
    let scale: Float
    let rope: (any RoPELayer)?

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: AliceAIZeroCenteredRMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: AliceAIZeroCenteredRMSNorm

    package init(_ config: AliceAIConfiguration, layerIdx: Int) {
        self.layerIdx = layerIdx
        self.numHeads = config.numAttentionHeads
        self.kvHeads = config.numKeyValueHeads
        self.headDim = config.headDim
        self.scale = pow(Float(config.headDim), -0.5)
        self.rope = config.rotaryDim > 0
            ? initializeRope(
                dims: config.rotaryDim,
                base: config.ropeTheta,
                traditional: false,
                scalingConfig: config.ropeScaling,
                maxPositionEmbeddings: config.maxPositionEmbeddings
            )
            : nil

        let hidden = config.hiddenSize
        self._qProj.wrappedValue = Linear(hidden, 2 * numHeads * headDim, bias: false)
        self._kProj.wrappedValue = Linear(hidden, kvHeads * headDim, bias: false)
        self._vProj.wrappedValue = Linear(hidden, kvHeads * headDim, bias: false)
        self._oProj.wrappedValue = Linear(numHeads * headDim, hidden, bias: false)
        self._qNorm.wrappedValue = AliceAIZeroCenteredRMSNorm(dimensions: headDim, eps: config.rmsNormEps)
        self._kNorm.wrappedValue = AliceAIZeroCenteredRMSNorm(dimensions: headDim, eps: config.rmsNormEps)
    }

    package func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        let batch = x.dim(0)
        let steps = x.dim(1)
        let qAndGate = split(qProj(x).reshaped(batch, steps, numHeads, 2 * headDim), parts: 2, axis: -1)
        var queries = qNorm(qAndGate[0]).transposed(0, 2, 1, 3)
        let outputGate = qAndGate[1].reshaped(batch, steps, numHeads * headDim)
        var keys = kNorm(kProj(x).reshaped(batch, steps, kvHeads, headDim)).transposed(0, 2, 1, 3)
        let values = vProj(x).reshaped(batch, steps, kvHeads, headDim).transposed(0, 2, 1, 3)

        if let rope {
            let offset = cache?.ropeOffset
            queries = applyRotaryPosition(rope, to: queries, offset: offset)
            keys = applyRotaryPosition(rope, to: keys, offset: offset)
        }

        var attended = attentionWithCacheUpdate(
            queries: queries,
            keys: keys,
            values: values,
            cache: cache,
            scale: scale,
            mask: mask
        )
        if let probe {
            if let headMask = probe.headMask(layer: layerIdx) {
                attended = attended * headMask.reshaped(1, numHeads, 1, 1).asType(attended.dtype)
            }
            probe.headOutputs(layer: layerIdx, attended)
        }
        let flat = attended.transposed(0, 2, 1, 3).reshaped(batch, steps, numHeads * headDim)
        let gate = sigmoid(outputGate.asType(.float32)).asType(flat.dtype)
        return oProj(flat * gate)
    }
}

package final class AliceAIGate: Module {
    let topK: Int
    let routerBiasCorrection: Bool

    @ParameterInfo(key: "weight") var weight: MLXArray
    @ParameterInfo(key: "e_score_correction_bias") var eScoreCorrectionBias: MLXArray?

    package init(_ config: AliceAIConfiguration) {
        self.topK = config.numExpertsPerTok
        self.routerBiasCorrection = config.routerBiasCorrection
        self._weight.wrappedValue = MLXArray.zeros([config.numExperts, config.hiddenSize], dtype: .float32)
        if config.routerBiasCorrection {
            self._eScoreCorrectionBias.wrappedValue = MLXArray.zeros([config.numExperts], dtype: .float32)
        }
    }

    package func callAsFunction(
        _ x: MLXArray,
        layerIdx: Int = 0,
        probe: (any ForwardProbe)? = nil
    ) -> (indices: MLXArray, weights: MLXArray) {
        let logits = matmul(x.asType(.float32), weight.asType(.float32).T)
        probe?.routerLogits(layer: layerIdx, logits)
        var scores = sigmoid(logits)
        var selection = routerBiasCorrection
            ? (eScoreCorrectionBias.map { scores + $0.asType(.float32) } ?? scores)
            : scores
        if let expertMask = probe?.expertMask(layer: layerIdx) {
            let keep = expertMask .> 0
            scores = MLX.where(keep, scores, MLXArray(Float(0), dtype: scores.dtype))
            selection = MLX.where(keep, selection, MLXArray(-Float.infinity, dtype: selection.dtype))
        }
        let indices = stopGradient(argSort(-selection, axis: -1)[.ellipsis, ..<topK]).asType(.int32)
        let selected = takeAlong(scores, indices, axis: -1)
        let denom = maximum(selected.sum(axis: -1, keepDims: true), MLXArray(Float(1e-20), dtype: .float32))
        let weights = selected / denom
        probe?.routerTopK(layer: layerIdx, indices: indices, gates: weights)
        return (indices, weights)
    }
}

package final class AliceAIExperts: Module {
    @ModuleInfo(key: "gate_up_proj") var gateUpProj: SwitchLinear
    @ModuleInfo(key: "down_proj") var downProj: SwitchLinear

    package init(_ config: AliceAIConfiguration) {
        self._gateUpProj.wrappedValue = SwitchLinear(
            inputDims: config.hiddenSize,
            outputDims: 2 * config.moeIntermediateSize,
            numExperts: config.numExperts,
            bias: false
        )
        self._downProj.wrappedValue = SwitchLinear(
            inputDims: config.moeIntermediateSize,
            outputDims: config.hiddenSize,
            numExperts: config.numExperts,
            bias: false
        )
    }

    package func callAsFunction(_ x: MLXArray, indices: MLXArray) -> MLXArray {
        var input = expandedDimensions(x, axes: [-2, -3])
        let sorts = indices.size >= 64
        var order = indices
        var inverse: MLXArray?
        if sorts {
            (input, order, inverse) = gatherSort(x: input, indices: indices)
        }
        let gateUp = gateUpProj(input, order, sortedIndices: sorts)
        let halves = split(gateUp, parts: 2, axis: -1)
        var out = downProj(silu(halves[0]) * halves[1], order, sortedIndices: sorts)
        if let inverse {
            out = scatterUnsort(x: out, invOrder: inverse, shape: indices.shape)
        }
        return out.squeezed(axis: -2)
    }
}

package final class AliceAISparseMoE: Module, UnaryLayer {
    let layerIdx: Int

    @ModuleInfo(key: "gate") var gate: AliceAIGate
    @ModuleInfo(key: "experts") var experts: AliceAIExperts
    @ModuleInfo(key: "shared_expert") var sharedExpert: BailingHybridMLP
    @ModuleInfo(key: "shared_expert_gate") var sharedExpertGate: Linear

    package init(_ config: AliceAIConfiguration, layerIdx: Int = 0) {
        self.layerIdx = layerIdx
        self._gate.wrappedValue = AliceAIGate(config)
        self._experts.wrappedValue = AliceAIExperts(config)
        self._sharedExpert.wrappedValue = BailingHybridMLP(
            hiddenSize: config.hiddenSize,
            intermediateSize: config.sharedExpertIntermediateSize,
            bias: false
        )
        self._sharedExpertGate.wrappedValue = Linear(config.hiddenSize, 1, bias: false)
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        callAsFunction(x, probe: nil)
    }

    package func callAsFunction(_ x: MLXArray, probe: (any ForwardProbe)?) -> MLXArray {
        let (indices, weights) = gate(x, layerIdx: layerIdx, probe: probe)
        let routed = (experts(x, indices: indices).asType(.float32) * weights.expandedDimensions(axis: -1))
            .sum(axis: -2)
            .asType(x.dtype)
        let sharedGate = sigmoid(sharedExpertGate(x).asType(.float32)).asType(x.dtype)
        return routed + sharedGate * sharedExpert(x)
    }
}
