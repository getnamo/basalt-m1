import BasaltCore
import Foundation
import MLX
import MLXNN

public final class UniversalBrainAttention: Module {
    public let heads: Int
    public let headDim: Int
    public let scale: Float
    public let causal: Bool

    @ModuleInfo(key: "wq") public var wq: Linear
    @ModuleInfo(key: "wk") public var wk: Linear
    @ModuleInfo(key: "wv") public var wv: Linear
    @ModuleInfo(key: "wo") public var wo: Linear

    public init(dim: Int, heads: Int, causal: Bool) {
        self.heads = heads
        self.headDim = max(1, dim / max(1, heads))
        self.scale = 1.0 / Float(self.headDim).squareRoot()
        self.causal = causal
        self._wq.wrappedValue = Linear(dim, dim, bias: false)
        self._wk.wrappedValue = Linear(dim, dim, bias: false)
        self._wv.wrappedValue = Linear(dim, dim, bias: false)
        self._wo.wrappedValue = Linear(dim, dim, bias: false)
    }

    public func callAsFunction(_ x: MLXArray, maskMode: MLXFast.ScaledDotProductAttentionMaskMode = .none) -> MLXArray {
        let batch = x.dim(0)
        let seqLen = x.dim(1)
        let q = wq(x).reshaped(batch, seqLen, heads, headDim).transposed(0, 2, 1, 3)
        let k = wk(x).reshaped(batch, seqLen, heads, headDim).transposed(0, 2, 1, 3)
        let v = wv(x).reshaped(batch, seqLen, heads, headDim).transposed(0, 2, 1, 3)
        let effectiveMask: MLXFast.ScaledDotProductAttentionMaskMode = if case .none = maskMode, causal {
            .causal
        } else {
            maskMode
        }
        let out = MLXFast.scaledDotProductAttention(
            queries: q,
            keys: k,
            values: v,
            scale: scale,
            mask: effectiveMask
        )
        return wo(out.transposed(0, 2, 1, 3).reshaped(batch, seqLen, heads * headDim))
    }
}

public final class UniversalBrainFeedForward: Module {
    @ModuleInfo(key: "w1") public var w1: Linear
    @ModuleInfo(key: "w2") public var w2: Linear
    @ModuleInfo(key: "w3") public var w3: Linear

    public init(dim: Int, intermediateSize: Int) {
        self._w1.wrappedValue = Linear(dim, intermediateSize, bias: false)
        self._w2.wrappedValue = Linear(intermediateSize, dim, bias: false)
        self._w3.wrappedValue = Linear(dim, intermediateSize, bias: false)
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        w2(silu(w1(x)) * w3(x))
    }
}

public final class UniversalBrainTransformerBlock: Module {
    @ModuleInfo(key: "attention_norm") public var attentionNorm: RMSNorm
    @ModuleInfo(key: "attention") public var attention: UniversalBrainAttention
    @ModuleInfo(key: "ffn_norm") public var ffnNorm: RMSNorm
    @ModuleInfo(key: "feed_forward") public var feedForward: UniversalBrainFeedForward

    public init(dim: Int, heads: Int, intermediateSize: Int, normEps: Float, causal: Bool) {
        self._attentionNorm.wrappedValue = RMSNorm(dimensions: dim, eps: normEps)
        self._attention.wrappedValue = UniversalBrainAttention(dim: dim, heads: heads, causal: causal)
        self._ffnNorm.wrappedValue = RMSNorm(dimensions: dim, eps: normEps)
        self._feedForward.wrappedValue = UniversalBrainFeedForward(dim: dim, intermediateSize: intermediateSize)
    }

    public func callAsFunction(_ x: MLXArray, maskMode: MLXFast.ScaledDotProductAttentionMaskMode = .none) -> MLXArray {
        let h = x + attention(attentionNorm(x), maskMode: maskMode)
        return h + feedForward(ffnNorm(h))
    }
}

public final class UniversalBrainTitanEncoder: Module {
    public let causal: Bool
    @ModuleInfo(key: "layers") public var layers: [UniversalBrainTransformerBlock]
    @ModuleInfo(key: "norm") public var norm: RMSNorm

    public init(configuration: UniversalBrainBaseConfiguration) {
        let dim = configuration.encoderDim
        let inter = configuration.intermediateSize
        let heads = configuration.encoder.heads
        let eps = configuration.encoder.normEps
        let causal = configuration.encoder.causal
        self.causal = causal
        self._layers.wrappedValue = (0 ..< configuration.encoder.depth).map { _ in
            UniversalBrainTransformerBlock(dim: dim, heads: heads, intermediateSize: inter, normEps: eps, causal: causal)
        }
        self._norm.wrappedValue = RMSNorm(dimensions: dim, eps: eps)
    }

    public func callAsFunction(_ x: MLXArray, validMask: MLXArray? = nil) -> MLXArray {
        let maskMode = buildAttentionMaskMode(seqLen: x.dim(1), validMask: validMask, dtype: x.dtype)
        var h = x
        for layer in layers {
            h = layer(h, maskMode: maskMode)
        }
        let normed = norm(h).asType(x.dtype)
        guard let validMask else { return normed }
        return MLX.where(validMask.expandedDimensions(axis: -1), normed, MLXArray(Float(0), dtype: x.dtype))
    }

    private func buildAttentionMaskMode(
        seqLen: Int,
        validMask: MLXArray?,
        dtype: DType
    ) -> MLXFast.ScaledDotProductAttentionMaskMode {
        guard let validMask else {
            return causal ? .causal : .none
        }
        let batch = validMask.dim(0)
        var additive = MLX.where(
            validMask.reshaped(batch, 1, 1, seqLen),
            MLXArray(Float(0), dtype: dtype),
            MLXArray(-Float.infinity, dtype: dtype)
        )
        if causal {
            let tri = MLXArray(0 ..< seqLen).expandedDimensions(axis: 1) .>= MLXArray(0 ..< seqLen).expandedDimensions(axis: 0)
            let causalMask = MLX.where(
                tri.reshaped(1, 1, seqLen, seqLen),
                MLXArray(Float(0), dtype: dtype),
                MLXArray(-Float.infinity, dtype: dtype)
            )
            additive = additive + causalMask
        }
        return .array(additive)
    }
}
