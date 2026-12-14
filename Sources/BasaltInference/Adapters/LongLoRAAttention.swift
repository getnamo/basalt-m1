import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

package enum CoDesignArchitectureKind {
    case standard
    case gemma3
    case gemma4
}

package enum CoDesignLayerKVState {
    case regular(keys: MLXArray, values: MLXArray)
    case quantized(keys: (MLXArray, MLXArray, MLXArray?), values: (MLXArray, MLXArray, MLXArray?), groupSize: Int, bits: Int, mode: QuantizationMode)
}

package struct CoDesignPLEContext {
    package let embedPerLayer: Embedding
    package let modelProjection: UnaryLayer
    package let projectionNorm: UnaryLayer
    package let hiddenDim: Int
    package let layerCount: Int
    package let perLayerDim: Int

    package func project(_ tokens: MLXArray, hidden: MLXArray) -> MLXArray {
        let valid = logicalAnd(tokens .>= 0, tokens .< embedPerLayer.weight.dim(0))
        let safeTokens = MLX.where(valid, tokens, MLXArray.zeros(like: tokens))
        let tokScale = Float(perLayerDim).squareRoot()
        let tokPLE = (embedPerLayer(safeTokens) * MLXArray(tokScale, dtype: .float32)).asType(hidden.dtype)
            .reshaped(Array(tokens.shape) + [layerCount, perLayerDim])
        let projScale = pow(Float(hiddenDim), -0.5)
        let modPLE = (modelProjection(hidden) * MLXArray(projScale, dtype: .float32)).asType(hidden.dtype)
            .reshaped(Array(tokens.shape) + [layerCount, perLayerDim])
        let normed = projectionNorm(modPLE)
        let scale = pow(Float(2.0), -0.5)
        return ((normed + tokPLE) * MLXArray(scale, dtype: .float32)).asType(hidden.dtype)
    }
}

package struct CoDesignStepContext {
    package var prefixKeys: MLXArray? = nil
    package var prefixValues: MLXArray? = nil
    package var offset: Int = 0
    package var sparseGroupSize: Int? = nil
    package var patchResidual: PatchKVLowRankResidual? = nil
    package var cache: KVCache? = nil
    package var cacheMask: MLXFast.ScaledDotProductAttentionMaskMode? = nil
    package var perLayerInput: MLXArray? = nil
    package var sharedKV: CoDesignLayerKVState? = nil

    package init() {}
}

package struct CoDesignAttentionLayer {
    package let index: Int
    package let cacheIndex: Int?
    package let kvSourceLayerIndex: Int?
    package let prefix: String
    package let architecture: CoDesignArchitectureKind
    package let inputNorm: UnaryLayer
    package let postNorm: UnaryLayer
    package let preFeedforwardNorm: UnaryLayer?
    package let postFeedforwardNorm: UnaryLayer?
    package let q: UnaryLayer
    package let k: UnaryLayer?
    package let v: UnaryLayer?
    package let o: UnaryLayer
    package let qNorm: UnaryLayer?
    package let kNorm: UnaryLayer?
    package let vNorm: UnaryLayer?
    package let hasVNorm: Bool
    package let rmsNormEps: Float
    package let kEqV: Bool
    package let mlp: UnaryLayer?
    package let mlpGate: UnaryLayer?
    package let mlpUp: UnaryLayer?
    package let mlpDown: UnaryLayer?
    package let perLayerGate: UnaryLayer?
    package let perLayerProj: UnaryLayer?
    package let postPerLayerNorm: UnaryLayer?
    package let layerScalar: MLXArray?
    package let rope: any RoPELayer
    package let attentionHeads: Int
    package let kvHeads: Int
    package let headDim: Int
    package let attentionScale: Float
    package let isSliding: Bool
    package let slidingWindow: Int?

    package func causalLayerAttention(
        hidden: MLXArray,
        context: CoDesignStepContext = CoDesignStepContext()
    ) -> (hiddenOut: MLXArray, layerKeys: MLXArray, layerValues: MLXArray, kvState: CoDesignLayerKVState) {
        let (batch, seqLen) = (hidden.dim(0), hidden.dim(1))
        let xNorm = inputNorm(hidden)
        var queries = q(xNorm).reshaped(batch, seqLen, attentionHeads, headDim)
        if let qNorm { queries = qNorm(queries) }
        let ropeOffset = context.cache?.offset ?? context.offset
        let cacheMask = context.cacheMask ?? context.cache.map {
            $0.makeMask(n: seqLen, windowSize: isSliding ? slidingWindow : nil, returnArray: false)
        }
        queries = rope(queries.transposed(0, 2, 1, 3), offset: ropeOffset)
        let (stepKeys, stepValues, kvState) = resolveKV(
            xNorm: xNorm, prefixKeys: context.prefixKeys, prefixValues: context.prefixValues,
            ropeOffset: ropeOffset, cache: context.cache, sharedKV: context.sharedKV)
        let attended = attend(
            queries: queries, kvState: kvState, seqLen: seqLen, cacheMask: cacheMask,
            sparseGroupSize: isSliding ? nil : context.sparseGroupSize)
        let attnOut = o(attended.transposed(0, 2, 1, 3).reshaped(batch, seqLen, -1))
        let out = finishLayer(
            hidden: hidden, attnOut: attnOut, patchResidual: context.patchResidual, perLayerInput: context.perLayerInput)
        return (out, stepKeys, stepValues, kvState)
    }

    private func resolveKV(
        xNorm: MLXArray, prefixKeys: MLXArray?, prefixValues: MLXArray?,
        ropeOffset: Int, cache: KVCache?, sharedKV: CoDesignLayerKVState?
    ) -> (MLXArray, MLXArray, CoDesignLayerKVState) {
        if let sharedKV {
            let empty = MLXArray.zeros([1, kvHeads, 0, headDim], dtype: xNorm.dtype)
            return (empty, empty, sharedKV)
        }
        let (batch, seqLen) = (xNorm.dim(0), xNorm.dim(1))
        guard let kProj = k else {
            let empty = MLXArray.zeros([1, kvHeads, 0, headDim], dtype: xNorm.dtype)
            return (empty, empty, .regular(keys: prefixKeys ?? empty, values: prefixValues ?? empty))
        }
        let kRaw = kProj(xNorm).reshaped(batch, seqLen, kvHeads, headDim)
        let kNormed = (kNorm?(kRaw) ?? kRaw).transposed(0, 2, 1, 3)
        let rotK = rope(kNormed, offset: ropeOffset)
        let rawV: MLXArray
        if kEqV {
            rawV = applyVNorm(kRaw).transposed(0, 2, 1, 3)
        } else if let vProj = v {
            let vProjected = vProj(xNorm).reshaped(batch, seqLen, kvHeads, headDim)
            rawV = applyVNorm(vProjected).transposed(0, 2, 1, 3)
        } else {
            rawV = rotK
        }
        let stepState: CoDesignLayerKVState
        if let qCache = cache as? QuantizedKVCacheProtocol {
            let (qk, qv) = qCache.updateQuantized(keys: rotK, values: rawV)
            stepState = .quantized(keys: qk, values: qv, groupSize: qCache.groupSize, bits: qCache.bits, mode: qCache.mode)
        } else if let cache {
            let (updatedK, updatedV) = cache.update(keys: rotK, values: rawV)
            stepState = .regular(keys: updatedK, values: updatedV)
        } else {
            let allK = prefixKeys.map { concatenated([$0, rotK], axis: 2) } ?? rotK
            let allV = prefixValues.map { concatenated([$0, rawV], axis: 2) } ?? rawV
            stepState = .regular(keys: allK, values: allV)
        }
        return (rotK, rawV, stepState)
    }

    private func attend(
        queries: MLXArray, kvState: CoDesignLayerKVState, seqLen: Int,
        cacheMask: MLXFast.ScaledDotProductAttentionMaskMode?, sparseGroupSize: Int?
    ) -> MLXArray {
        switch kvState {
        case .quantized(let qk, let qv, let groupSize, let bits, let mode):
            let mask = clipMask(cacheMask ?? attentionMaskMode(seqLen: seqLen, keyLen: qk.0.dim(-2), cache: nil), keyLen: qk.0.dim(-2))
            return quantizedScaledDotProductAttention(
                queries: queries, quantizedKeys: qk, quantizedValues: qv,
                scale: attentionScale, mask: mask, groupSize: groupSize, bits: bits, mode: mode)
        case .regular(let allKeys, let allValues):
            if let sparseGroupSize, cacheMask == nil {
                return ShiftedSparseAttention.attend(
                    queries: queries, keys: allKeys, values: allValues, scale: attentionScale, groupSize: sparseGroupSize)
            }
            let mask = clipMask(cacheMask ?? attentionMaskMode(seqLen: seqLen, keyLen: allKeys.dim(2), cache: nil), keyLen: allKeys.dim(2))
            return MLXFast.scaledDotProductAttention(
                queries: queries, keys: allKeys, values: allValues, scale: attentionScale, mask: mask)
        }
    }

    private func clipMask(_ mask: MLXFast.ScaledDotProductAttentionMaskMode, keyLen: Int) -> MLXFast.ScaledDotProductAttentionMaskMode {
        guard case .array(let maskArray) = mask, maskArray.dim(-1) > keyLen else { return mask }
        return .array(maskArray[.ellipsis, 0 ..< keyLen])
    }

    package func attentionMaskMode(
        seqLen: Int, keyLen: Int, cache: KVCache? = nil
    ) -> MLXFast.ScaledDotProductAttentionMaskMode {
        guard seqLen > 1 else { return .none }
        let window = isSliding ? slidingWindow : nil
        if let cache {
            return cache.makeMask(n: seqLen, windowSize: window, returnArray: false)
        }
        if let window, keyLen > window {
            let offset = max(0, keyLen - seqLen)
            let mask = createCausalMask(n: seqLen, offset: offset, windowSize: window)
            return mask.dim(-1) > keyLen ? .array(mask[.ellipsis, (mask.dim(-1) - keyLen)...]) : .array(mask)
        }
        return .causal
    }

    package func finishLayer(
        hidden: MLXArray, attnOut: MLXArray, patchResidual: PatchKVLowRankResidual?, perLayerInput: MLXArray?
    ) -> MLXArray {
        var mid: MLXArray
        if architecture == .standard {
            mid = hidden + attnOut
            let postNormH = postNorm(mid)
            var out = mid + applyMLP(postNormH, patchResidual: patchResidual)
            if let layerScalar { out = out * layerScalar.asType(out.dtype) }
            return out
        }
        mid = hidden + postNorm(attnOut)
        let mlpInput = (preFeedforwardNorm ?? postNorm)(mid)
        let mlpOut = applyMLP(mlpInput, patchResidual: patchResidual)
        var out = mid + (postFeedforwardNorm?(mlpOut) ?? mlpOut)
        if let gate = perLayerGate, let proj = perLayerProj, let norm = postPerLayerNorm, let perLayerInput {
            let gated = geluApproximate(gate(out)) * perLayerInput
            out = out + norm(proj(gated))
        }
        if let layerScalar { out = out * layerScalar.asType(out.dtype) }
        return out
    }

    package func applyVNorm(_ tensor: MLXArray) -> MLXArray {
        if let vNorm { return vNorm(tensor) }
        if hasVNorm { return MLXFast.rmsNorm(tensor, weight: MLXArray.mlxNone, eps: rmsNormEps) }
        return tensor
    }

    package func applyMLP(_ normH: MLXArray, patchResidual: PatchKVLowRankResidual?) -> MLXArray {
        if let patchResidual, let z = mlpActivationInput(normH), let mlpDown {
            return mlpDown(z) + patchResidual.apply(to: z)
        }
        if let mlp { return mlp(normH) }
        if let z = mlpActivationInput(normH), let mlpDown { return mlpDown(z) }
        return normH
    }

    package func mlpActivationInput(_ normH: MLXArray) -> MLXArray? {
        guard let mlpGate, let mlpUp else { return nil }
        let gated = architecture == .standard ? silu(mlpGate(normH)) : geluApproximate(mlpGate(normH))
        return gated * mlpUp(normH)
    }
}

extension CoDesignAttentionLayer {
    package func prefillSnapshot(
        hidden: MLXArray, seqLen: Int, perLayerInput: MLXArray? = nil, sharedKV: (keys: MLXArray, values: MLXArray)? = nil
    ) -> CoDesignLayerPrefillStep {
        let xNorm = inputNorm(hidden)
        var queries = q(xNorm).reshaped(1, seqLen, attentionHeads, headDim)
        if let qNorm { queries = qNorm(queries) }
        queries = rope(queries.transposed(0, 2, 1, 3), offset: 0)
        let preNormK: MLXArray
        let rotK: MLXArray
        let rawValues: MLXArray
        let normedValues: MLXArray
        if let kProj = k {
            let kHeads = kProj(xNorm).reshaped(1, seqLen, kvHeads, headDim)
            preNormK = kHeads.transposed(0, 2, 1, 3)
            let kNormed = (kNorm?(kHeads) ?? kHeads).transposed(0, 2, 1, 3)
            rotK = rope(kNormed, offset: 0)
            if kEqV {
                rawValues = preNormK
                normedValues = applyVNorm(kHeads).transposed(0, 2, 1, 3)
            } else if let vProj = v {
                let vHeads = vProj(xNorm).reshaped(1, seqLen, kvHeads, headDim)
                rawValues = vHeads.transposed(0, 2, 1, 3)
                normedValues = applyVNorm(vHeads).transposed(0, 2, 1, 3)
            } else {
                rawValues = rotK
                normedValues = rotK
            }
        } else {
            let reused = sharedKV ?? (
                MLXArray.zeros([1, kvHeads, seqLen, headDim], dtype: xNorm.dtype),
                MLXArray.zeros([1, kvHeads, seqLen, headDim], dtype: xNorm.dtype))
            (preNormK, rotK, rawValues, normedValues) = (reused.keys, reused.keys, reused.values, reused.values)
        }
        let mask = attentionMaskMode(seqLen: seqLen, keyLen: rotK.dim(2))
        let attended = MLXFast.scaledDotProductAttention(
            queries: queries, keys: rotK, values: normedValues, scale: attentionScale, mask: mask)
        let attnOut = o(attended.transposed(0, 2, 1, 3).reshaped(1, seqLen, -1))
        let mid = architecture == .standard ? (hidden + attnOut) : (hidden + postNorm(attnOut))
        let postNormH = architecture == .standard ? postNorm(mid) : (preFeedforwardNorm ?? postNorm)(mid)
        let hiddenOut = finishLayer(hidden: hidden, attnOut: attnOut, patchResidual: nil, perLayerInput: perLayerInput)
        return CoDesignLayerPrefillStep(
            hiddenOut: hiddenOut, xNorm: xNorm, preNormK: preNormK, rotatedK: rotK, values: rawValues, postNormH: postNormH)
    }
}

package struct CoDesignLayerPrefillStep {
    package let hiddenOut: MLXArray
    package let xNorm: MLXArray
    package let preNormK: MLXArray
    package let rotatedK: MLXArray
    package let values: MLXArray
    package let postNormH: MLXArray
}

package struct CoDesignModelGraph {
    package let embed: Embedding
    package let layers: [CoDesignAttentionLayer]
    package let norm: UnaryLayer
    package let lmHead: UnaryLayer?
    package let hiddenDim: Int
    package let architecture: CoDesignArchitectureKind
    package let embedScale: Float
    package let finalLogitSoftcap: Float?
    package let ple: CoDesignPLEContext?

    package func embedInput(_ tokens: MLXArray) -> MLXArray {
        let embedded = embed(tokens)
        guard embedScale != 1.0 else { return embedded }
        if architecture == .gemma3 {
            let scaled = MLXArray(embedScale, dtype: .bfloat16)
            return embedded * scaled.asType(embedded.dtype)
        }
        return (embedded * MLXArray(embedScale, dtype: .float32)).asType(embedded.dtype)
    }

    package func projectPerLayerInputs(_ tokens: MLXArray, hidden: MLXArray) -> MLXArray? {
        ple?.project(tokens, hidden: hidden)
    }

    package func projectLogits(_ hidden: MLXArray) -> MLXArray {
        let normalized = norm(hidden)
        var logits = lmHead?(normalized) ?? embed.asLinear(normalized)
        if let cap = finalLogitSoftcap, cap > 0 {
            logits = tanh(logits / cap) * cap
        }
        return logits
    }

    package func forward(
        tokens: MLXArray,
        cache: [any KVCache]? = nil,
        sparseGroupSize: Int? = nil,
        patchResiduals: [Int: PatchKVLowRankResidual] = [:]
    ) -> MLXArray {
        var hidden = embedInput(tokens)
        let perLayer = projectPerLayerInputs(tokens, hidden: hidden)
        var sharedKV: [Int: CoDesignLayerKVState] = [:]
        var sharedOffsets: [Int: Int] = [:]
        var sharedMasks: [Int: MLXFast.ScaledDotProductAttentionMaskMode] = [:]
        let seqLen = tokens.dim(1)
        for idx in layers.indices {
            let layer = layers[idx]
            var stepCtx = CoDesignStepContext()
            stepCtx.sparseGroupSize = sparseGroupSize
            stepCtx.patchResidual = patchResiduals[layer.index]
            let layerCache = layer.cacheIndex.flatMap { cache != nil && $0 < cache!.count ? cache![$0] : nil }
            stepCtx.cache = layerCache
            stepCtx.perLayerInput = perLayer.map { $0[0..., 0..., idx, 0...] }
            if let srcIdx = layer.kvSourceLayerIndex {
                stepCtx.sharedKV = sharedKV[srcIdx]
                stepCtx.offset = sharedOffsets[srcIdx] ?? 0
                stepCtx.cacheMask = sharedMasks[srcIdx]
            } else if let layerCache {
                let preOffset = layerCache.offset
                let preMask = layerCache.makeMask(
                    n: seqLen, windowSize: layer.isSliding ? layer.slidingWindow : nil, returnArray: false)
                sharedOffsets[idx] = preOffset
                sharedMasks[idx] = preMask
                stepCtx.cacheMask = preMask
            }
            let step = layer.causalLayerAttention(hidden: hidden, context: stepCtx)
            sharedKV[idx] = step.kvState
            hidden = step.hiddenOut
        }
        return projectLogits(hidden)
    }

    package func forwardPrefix(
        tokens: MLXArray,
        throughLayer maxLayerIndex: Int
    ) -> [Int: MLXArray] {
        var hidden = embedInput(tokens)
        let perLayer = projectPerLayerInputs(tokens, hidden: hidden)
        var sharedKV: [Int: CoDesignLayerKVState] = [:]
        var captured: [Int: MLXArray] = [:]
        let limit = Swift.min(maxLayerIndex, layers.count - 1)
        guard limit >= 0 else { return captured }
        for idx in 0 ... limit {
            let layer = layers[idx]
            var stepCtx = CoDesignStepContext()
            stepCtx.perLayerInput = perLayer.map { $0[0..., 0..., idx, 0...] }
            if let srcIdx = layer.kvSourceLayerIndex {
                stepCtx.sharedKV = sharedKV[srcIdx]
            }
            let step = layer.causalLayerAttention(hidden: hidden, context: stepCtx)
            sharedKV[idx] = step.kvState
            hidden = step.hiddenOut
            captured[idx] = hidden
        }
        return captured
    }
}

public enum ShiftedSparseAttention {
    public static func shiftHalfHeads(_ tensor: MLXArray, groupSize: Int) -> MLXArray {
        let headCount = tensor.dim(1)
        let seqLen = tensor.dim(2)
        guard groupSize >= 2, headCount >= 2, seqLen > groupSize else { return tensor }
        let halfH = headCount / 2
        let shift = max(1, (groupSize / 2) % seqLen)
        let unshifted = tensor[0..., ..<halfH, 0..., 0...]
        let tail = tensor[0..., halfH..., 0..., 0...]
        let shifted = concatenated([tail[0..., 0..., shift..., 0...], tail[0..., 0..., ..<shift, 0...]], axis: 2)
        return concatenated([unshifted, shifted], axis: 1)
    }

    public static func expandKVHeads(_ tensor: MLXArray, attentionHeads: Int) -> MLXArray {
        let kvHeads = tensor.dim(1)
        guard kvHeads != attentionHeads, kvHeads > 0, attentionHeads % kvHeads == 0 else { return tensor }
        let batch = tensor.dim(0)
        let seqLen = tensor.dim(2)
        let headDim = tensor.dim(3)
        let repeats = attentionHeads / kvHeads
        return broadcast(
            tensor.expandedDimensions(axis: 2),
            to: [batch, kvHeads, repeats, seqLen, headDim]
        ).reshaped(batch, attentionHeads, seqLen, headDim)
    }

    public static func attend(
        queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float, groupSize: Int
    ) -> MLXArray {
        let headCount = queries.dim(1)
        let seqLen = queries.dim(2)
        let fullKeys = expandKVHeads(keys, attentionHeads: headCount)
        let fullValues = expandKVHeads(values, attentionHeads: headCount)
        guard groupSize >= 2, headCount >= 2, seqLen > groupSize else {
            return MLXFast.scaledDotProductAttention(
                queries: queries, keys: fullKeys, values: fullValues, scale: scale, mask: .causal)
        }
        let halfH = headCount / 2
        let shift = max(1, groupSize / 2)
        let unshiftedOut = localGroupCausalAttention(
            queries: queries[0..., ..<halfH, 0..., 0...],
            keys: fullKeys[0..., ..<halfH, 0..., 0...],
            values: fullValues[0..., ..<halfH, 0..., 0...],
            spec: GroupWindowSpec(padLeft: 0, seqLen: seqLen, groupSize: groupSize, scale: scale))
        let shiftedOut = localGroupCausalAttention(
            queries: queries[0..., halfH..., 0..., 0...],
            keys: fullKeys[0..., halfH..., 0..., 0...],
            values: fullValues[0..., halfH..., 0..., 0...],
            spec: GroupWindowSpec(padLeft: groupSize - shift, seqLen: seqLen, groupSize: groupSize, scale: scale))
        return concatenated([unshiftedOut, shiftedOut], axis: 1)
    }

    private struct GroupWindowSpec {
        let padLeft: Int
        let seqLen: Int
        let groupSize: Int
        let scale: Float
    }

    private static func localGroupCausalAttention(
        queries: MLXArray, keys: MLXArray, values: MLXArray, spec: GroupWindowSpec
    ) -> MLXArray {
        let batch = queries.dim(0)
        let heads = queries.dim(1)
        let headDim = queries.dim(3)
        let tail = (spec.padLeft + spec.seqLen) % spec.groupSize
        let padRight = tail == 0 ? 0 : (spec.groupSize - tail)
        let totalLen = spec.padLeft + spec.seqLen + padRight
        let groups = totalLen / spec.groupSize
        let paddedQ = padSequence(queries, padLeft: spec.padLeft, padRight: padRight)
        let paddedK = padSequence(keys, padLeft: spec.padLeft, padRight: padRight)
        let paddedV = padSequence(values, padLeft: spec.padLeft, padRight: padRight)
        let groupedQ = paddedQ.reshaped(batch, heads, groups, spec.groupSize, headDim).transposed(0, 2, 1, 3, 4).reshaped(batch * groups, heads, spec.groupSize, headDim)
        let groupedK = paddedK.reshaped(batch, heads, groups, spec.groupSize, headDim).transposed(0, 2, 1, 3, 4).reshaped(batch * groups, heads, spec.groupSize, headDim)
        let groupedV = paddedV.reshaped(batch, heads, groups, spec.groupSize, headDim).transposed(0, 2, 1, 3, 4).reshaped(batch * groups, heads, spec.groupSize, headDim)
        let mask = groupMask(batch: batch, groups: groups, spec: spec, dtype: queries.dtype)
        let out = MLXFast.scaledDotProductAttention(queries: groupedQ, keys: groupedK, values: groupedV, scale: spec.scale, mask: .array(mask))
        let restored = out.reshaped(batch, groups, heads, spec.groupSize, headDim).transposed(0, 2, 1, 3, 4).reshaped(batch, heads, totalLen, headDim)
        return restored[0..., 0..., spec.padLeft ..< (spec.padLeft + spec.seqLen), 0...]
    }

    private static func padSequence(_ x: MLXArray, padLeft: Int, padRight: Int) -> MLXArray {
        guard padLeft > 0 || padRight > 0 else { return x }
        return padded(x, widths: [.init(0), .init(0), .init((padLeft, padRight)), .init(0)])
    }

    private static func groupMask(
        batch: Int, groups: Int, spec: GroupWindowSpec, dtype: DType
    ) -> MLXArray {
        let local = MLXArray(Int32(0) ..< Int32(spec.groupSize))
        let rowLocal = local.expandedDimensions(axis: 1)
        let colLocal = local.expandedDimensions(axis: 0)
        let groupBase = (MLXArray(Int32(0) ..< Int32(groups)) * Int32(spec.groupSize)).reshaped(groups, 1, 1)
        let keyGlobal = groupBase + colLocal.expandedDimensions(axis: 0)
        let keyValid = (keyGlobal .>= Int32(spec.padLeft)) .&& (keyGlobal .< Int32(spec.padLeft + spec.seqLen))
        let diagonal = (rowLocal .== colLocal).expandedDimensions(axis: 0)
        let strictCausal = (rowLocal .> colLocal).expandedDimensions(axis: 0)
        let allow = diagonal .|| (strictCausal .&& keyValid)
        let additive = MLX.where(allow, MLXArray(Float(0)), MLXArray(Float(-1e9))).asType(dtype).expandedDimensions(axis: 1)
        guard batch > 1 else { return additive }
        return broadcast(additive.expandedDimensions(axis: 0), to: [batch, groups, 1, spec.groupSize, spec.groupSize])
            .reshaped(batch * groups, 1, spec.groupSize, spec.groupSize)
    }
}
