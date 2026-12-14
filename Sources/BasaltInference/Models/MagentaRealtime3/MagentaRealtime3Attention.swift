import Foundation
import MLX
import MLXLMCommon
import MLXNN
import BasaltCore

final class MagentaSlidingKVCache: KVCache {
    let limit: Int
    var offset: Int = 0
    private var keys: MLXArray?
    private var values: MLXArray?

    init(maxSize: Int) {
        self.limit = max(1, maxSize)
    }

    var maxSize: Int? { limit }
    var isTrimmable: Bool { true }
    func isTrimmable(after positions: Int) -> Bool { positions >= 0 }

    var state: [MLXArray] {
        get {
            guard let keys, let values else { return [] }
            return [keys, values]
        }
        set {
            if newValue.count >= 2 {
                keys = newValue[0]
                values = newValue[1]
            } else {
                keys = nil
                values = nil
            }
        }
    }

    var metaState: [String] {
        get { [String(offset)] }
        set { offset = newValue.first.flatMap(Int.init) ?? 0 }
    }

    func innerState() -> [MLXArray] { state }

    func update(keys newKeys: MLXArray, values newValues: MLXArray) -> (MLXArray, MLXArray) {
        let mergedK = keys.map { concatenated([$0, newKeys], axis: 2) } ?? newKeys
        let mergedV = values.map { concatenated([$0, newValues], axis: 2) } ?? newValues
        let total = mergedK.dim(2)
        let keptK: MLXArray
        let keptV: MLXArray
        if total > limit {
            let start = total - limit
            keptK = mergedK[0..., 0..., start..., 0...]
            keptV = mergedV[0..., 0..., start..., 0...]
        } else {
            keptK = mergedK
            keptV = mergedV
        }
        keys = keptK
        values = keptV
        offset += newKeys.dim(2)
        return (keptK, keptV)
    }

    func trim(_ n: Int) -> Int {
        guard let k = keys, let v = values, n > 0 else { return 0 }
        let kept = max(0, k.dim(2) - n)
        let removed = k.dim(2) - kept
        if kept == 0 {
            keys = nil
            values = nil
        } else {
            keys = k[0..., 0..., ..<kept, 0...]
            values = v[0..., 0..., ..<kept, 0...]
        }
        offset = max(0, offset - removed)
        return removed
    }

    func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
        n > 1 ? .causal : .none
    }

    func copy() -> any KVCache {
        let clone = MagentaSlidingKVCache(maxSize: limit)
        clone.offset = offset
        clone.keys = keys
        clone.values = values
        return clone
    }
}

public struct MagentaRealtime3Sampling: Sendable, Equatable {
    public var temperature: Float
    public var topK: Int
    public var seed: UInt64

    public static let greedy = MagentaRealtime3Sampling(temperature: 0, topK: 0, seed: 0)
    public static let recommendedA2A = MagentaRealtime3Sampling(temperature: 1.0, topK: 30, seed: 42)

    public init(temperature: Float = 0, topK: Int = 0, seed: UInt64 = 0) {
        self.temperature = max(0, temperature)
        self.topK = max(0, topK)
        self.seed = seed
    }

    public func sample(_ logits: MLXArray, validRange: Range<Int>? = nil, stepOffset: Int = 0) -> MLXArray {
        var masked = logits.asType(.float32)
        if let validRange {
            let vocab = masked.dim(-1)
            let lo = max(0, validRange.lowerBound)
            let hi = min(vocab, validRange.upperBound)
            let indices = MLXArray(Int32(0) ..< Int32(vocab)).reshaped(1, vocab)
            let allowed = (indices .>= Int32(lo)) .&& (indices .< Int32(hi))
            masked = which(allowed, masked, MLXArray(-Float.infinity))
        }
        if temperature <= 1e-5 {
            return argMax(masked, axis: -1).asType(.int32)
        }
        var scaled = masked / temperature
        if topK > 0, topK < scaled.dim(-1) {
            let sorted = MLX.sorted(scaled, axis: -1)
            let cutoff = sorted[0..., (scaled.dim(-1) - topK) ..< (scaled.dim(-1) - topK + 1)]
            scaled = which(scaled .>= cutoff, scaled, MLXArray(-Float.infinity))
        }
        return withRandomState(MLXRandom.RandomState(seed: seed &+ UInt64(max(0, stepOffset)))) {
            MLXRandom.categorical(scaled, axis: -1).asType(.int32)
        }
    }
}

final class MagentaRealtime3FFN: Module {
    @ModuleInfo(key: "pre_norm") var preNorm: RMSNorm
    @ModuleInfo(key: "post_norm") var postNorm: RMSNorm
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear

    init(_ config: MagentaRealtime3TransformerConfig) {
        self._preNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._postNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._fc1.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: true)
        self._fc2.wrappedValue = Linear(config.intermediateSize, config.hiddenSize, bias: true)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h = fc2(geluApproximate(fc1(preNorm(x))))
        return x + postNorm(h)
    }
}

final class MagentaRealtime3Attention: Module {
    let numHeads: Int
    let headDim: Int
    let scale: Float
    let maxPastHorizon: Int
    let dropoutRate: Float
    let dropoutAlpha: Float
    let rope: RoPE?

    @ModuleInfo(key: "pre_norm") var preNorm: RMSNorm
    @ModuleInfo(key: "post_norm") var postNorm: RMSNorm
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ParameterInfo(key: "sink_scalars") var sinkScalars: MLXArray?

    init(_ config: MagentaRealtime3TransformerConfig, useDistanceAwareDropout: Bool = false) {
        self.numHeads = config.numAttentionHeads
        self.headDim = config.headDim
        self.scale = 1.0 / Float(config.headDim).squareRoot()
        self.maxPastHorizon = config.maxPastHorizon
        self.dropoutRate = useDistanceAwareDropout ? config.distanceAwareDropoutRate : 0.0
        self.dropoutAlpha = config.distanceAwareDropoutAlpha
        self.rope = config.useRope ? RoPE(dimensions: config.headDim, traditional: false, base: config.ropeTheta) : nil
        self._preNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._postNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._qProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: false)
        self._kProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: false)
        self._vProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: false)
        self._oProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: false)
        self._sinkScalars.wrappedValue = config.useSinkScalars ? MLXArray.zeros([config.numAttentionHeads], dtype: .float32) : nil
        super.init()
    }

    func callAsFunction(_ x: MLXArray, memory: MLXArray? = nil, cache: KVCache?) -> MLXArray {
        let b = x.dim(0)
        let qLen = x.dim(1)
        let kvSource = memory ?? x
        let kInput = memory == nil ? preNorm(kvSource) : kvSource
        let qNorm = preNorm(x)
        var q = qProj(qNorm).reshaped(b, qLen, numHeads, headDim).transposed(0, 2, 1, 3)
        let kvLen = kInput.dim(1)
        var k = kProj(kInput).reshaped(b, kvLen, numHeads, headDim).transposed(0, 2, 1, 3)
        let v = vProj(kInput).reshaped(b, kvLen, numHeads, headDim).transposed(0, 2, 1, 3)

        if let rope {
            let offset = cache?.offset ?? 0
            q = rope(q, offset: offset)
            k = rope(k, offset: offset)
        }
        let keys: MLXArray
        let values: MLXArray
        if let cache {
            (keys, values) = cache.update(keys: k, values: v)
        } else {
            (keys, values) = (k, v)
        }
        let totalK = keys.dim(2)
        let out = attend(queries: q, keys: keys, values: values, qLen: qLen, totalK: totalK)
        let projected = oProj(out.transposed(0, 2, 1, 3).reshaped(b, qLen, numHeads * headDim))
        return x + postNorm(projected)
    }

    private func attend(queries: MLXArray, keys: MLXArray, values: MLXArray, qLen: Int, totalK: Int) -> MLXArray {
        let maskMode = slidingCausalMask(qLen: qLen, kLen: totalK, dtype: queries.dtype)
        if dropoutRate <= 0 {
            let sinks = sinkScalars?.asType(queries.dtype)
            return MLXFast.scaledDotProductAttention(
                queries: queries,
                keys: keys,
                values: values,
                scale: scale,
                mask: maskMode,
                sinks: sinks
            )
        }
        return attendWithDistanceAwareDropout(queries: queries, keys: keys, values: values, qLen: qLen, totalK: totalK)
    }

    private func attendWithDistanceAwareDropout(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        qLen: Int,
        totalK: Int
    ) -> MLXArray {
        let qF = queries.asType(.float32)
        let kF = keys.asType(.float32)
        let vF = values.asType(.float32)
        var scores = matmul(qF, kF.transposed(0, 1, 3, 2)) * scale
        if let allowed = causalWindowBooleanMask(qLen: qLen, kLen: totalK) {
            scores = which(allowed, scores, MLXArray(-Float.infinity))
        }
        let probs: MLXArray
        if let sinkScalars {
            let b = scores.dim(0)
            let sinkCol = MLX.broadcast(
                sinkScalars.asType(.float32).reshaped(1, numHeads, 1, 1),
                to: [b, numHeads, qLen, 1]
            )
            let combined = concatenated([scores, sinkCol], axis: -1)
            probs = softmax(combined, axis: -1)[0..., 0..., 0..., 0 ..< totalK]
        } else {
            probs = softmax(scores, axis: -1)
        }
        let kqDelta = totalK - qLen
        let qPos = MLXArray(Int32(0) ..< Int32(qLen)).reshaped(1, 1, qLen, 1).asType(.float32)
        let kPos = MLXArray(Int32(0) ..< Int32(totalK)).reshaped(1, 1, 1, totalK).asType(.float32)
        let distance = abs(qPos - (kPos - Float(kqDelta)))
        let dropRate = Float(dropoutRate) - pow(MLXArray(dropoutAlpha), distance)
        let keepProb = Float(1.0) - maximum(MLXArray(Float(0.0)), dropRate)
        let weighted = probs * keepProb
        return matmul(weighted, vF).asType(queries.dtype)
    }

    private func slidingCausalMask(qLen: Int, kLen: Int, dtype: DType) -> MLXFast.ScaledDotProductAttentionMaskMode {
        guard qLen > 1 || (maxPastHorizon > 0 && kLen > maxPastHorizon + 1) else {
            return .none
        }
        if maxPastHorizon <= 0 || kLen <= maxPastHorizon + 1, qLen == kLen {
            return .causal
        }
        guard let allowed = causalWindowBooleanMask(qLen: qLen, kLen: kLen) else {
            return .none
        }
        let zero = MLXArray(Float(0)).asType(dtype)
        let negInf = MLXArray(-Float.infinity).asType(dtype)
        return .array(which(allowed, zero, negInf))
    }

    private func causalWindowBooleanMask(qLen: Int, kLen: Int) -> MLXArray? {
        guard qLen > 1 || (maxPastHorizon > 0 && kLen > maxPastHorizon + 1) else {
            return nil
        }
        let offset = kLen - qLen
        let qPos = MLXArray(Int32(0) ..< Int32(qLen)).reshaped(qLen, 1) + Int32(offset)
        let kPos = MLXArray(Int32(0) ..< Int32(kLen)).reshaped(1, kLen)
        var allowed = kPos .<= qPos
        if maxPastHorizon > 0 {
            allowed = allowed .&& ((qPos - kPos) .<= Int32(maxPastHorizon))
        }
        return allowed.reshaped(1, 1, qLen, kLen)
    }
}
