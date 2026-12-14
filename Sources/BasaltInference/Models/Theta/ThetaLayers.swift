import BasaltCore
import Foundation
import MLX
import MLXNN

public final class ThetaRMSNorm: Module {
    public let eps: Float
    @ParameterInfo(key: "weight") public var weight: MLXArray

    public init(dimensions: Int, eps: Float = 1e-6) {
        self.eps = eps
        self._weight.wrappedValue = MLXArray.ones([dimensions], dtype: .float32)
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let x32 = x.asType(.float32)
        let denom = rsqrt(mean(x32 * x32, axis: -1, keepDims: true) + eps)
        return (x32 * denom * weight.asType(.float32)).asType(x.dtype)
    }
}

public final class ThetaSelfAttention: Module {
    public let numHeads: Int
    public let headDim: Int
    public let dModel: Int
    public let scale: Float

    @ModuleInfo(key: "c_attn") public var cAttn: Linear
    @ModuleInfo(key: "c_proj") public var cProj: Linear
    @ModuleInfo(key: "q_norm") public var qNorm: ThetaRMSNorm
    @ModuleInfo(key: "k_norm") public var kNorm: ThetaRMSNorm

    public init(dModel: Int, numHeads: Int) {
        self.dModel = dModel
        self.numHeads = numHeads
        self.headDim = max(1, dModel / max(1, numHeads))
        self.scale = 1.0 / Float(self.headDim).squareRoot()
        self._cAttn.wrappedValue = Linear(dModel, 3 * dModel, bias: false)
        self._cProj.wrappedValue = Linear(dModel, dModel, bias: false)
        self._qNorm.wrappedValue = ThetaRMSNorm(dimensions: self.headDim, eps: 1e-6)
        self._kNorm.wrappedValue = ThetaRMSNorm(dimensions: self.headDim, eps: 1e-6)
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let batch = x.dim(0)
        let seqLen = x.dim(1)
        let qkv = cAttn(x).split(parts: 3, axis: -1)
        let q = qNorm(qkv[0].reshaped(batch, seqLen, numHeads, headDim).transposed(0, 2, 1, 3))
        let k = kNorm(qkv[1].reshaped(batch, seqLen, numHeads, headDim).transposed(0, 2, 1, 3))
        let v = qkv[2].reshaped(batch, seqLen, numHeads, headDim).transposed(0, 2, 1, 3)
        let attnOut = MLXFast.scaledDotProductAttention(
            queries: q,
            keys: k,
            values: v,
            scale: scale,
            mask: .none
        )
        return cProj(attnOut.transposed(0, 2, 1, 3).reshaped(batch, seqLen, dModel))
    }
}

public final class ThetaMLP: Module {
    @ModuleInfo(key: "c_fc") public var cFc: Linear
    @ModuleInfo(key: "c_proj") public var cProj: Linear

    public init(dModel: Int) {
        self._cFc.wrappedValue = Linear(dModel, 4 * dModel, bias: false)
        self._cProj.wrappedValue = Linear(4 * dModel, dModel, bias: false)
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        cProj(gelu(cFc(x)))
    }
}

public final class ThetaAdaLNHead: Module {
    public let chunks: Int
    @ModuleInfo(key: "linear") public var linear: Linear

    public init(conditionDim: Int, dModel: Int, chunks: Int) {
        self.chunks = chunks
        self._linear.wrappedValue = Linear(conditionDim, chunks * dModel, bias: true)
        self._linear.wrappedValue.update(parameters: ModuleParameters.unflattened([
            ("weight", MLXArray.zeros([chunks * dModel, conditionDim], dtype: .float32)),
            ("bias", MLXArray.zeros([chunks * dModel], dtype: .float32)),
        ]))
    }

    public func callAsFunction(_ condition: MLXArray) -> [MLXArray] {
        linear(silu(condition)).split(parts: chunks, axis: -1)
    }
}

public final class ThetaBlock: Module {
    @ModuleInfo(key: "ln_1") public var ln1: LayerNorm
    @ModuleInfo(key: "attn") public var attn: ThetaSelfAttention
    @ModuleInfo(key: "ln_2") public var ln2: LayerNorm
    @ModuleInfo(key: "mlp") public var mlp: ThetaMLP
    @ModuleInfo(key: "adaln") public var adaln: ThetaAdaLNHead?

    public init(dModel: Int, numHeads: Int, conditionDim: Int?) {
        let conditioned = conditionDim != nil
        self._ln1.wrappedValue = LayerNorm(
            dimensions: dModel, eps: conditioned ? 1e-6 : 1e-5, affine: !conditioned, bias: false)
        self._attn.wrappedValue = ThetaSelfAttention(dModel: dModel, numHeads: numHeads)
        self._ln2.wrappedValue = LayerNorm(
            dimensions: dModel, eps: conditioned ? 1e-6 : 1e-5, affine: !conditioned, bias: false)
        self._mlp.wrappedValue = ThetaMLP(dModel: dModel)
        self._adaln.wrappedValue = conditionDim.map { ThetaAdaLNHead(conditionDim: $0, dModel: dModel, chunks: 6) }
    }

    public func callAsFunction(_ x: MLXArray, condition: MLXArray? = nil) -> MLXArray {
        guard let adaln, let condition else {
            let h = x + attn(ln1(x))
            return h + mlp(ln2(h))
        }
        let mod = adaln(condition)
        let one = MLXArray(Float(1), dtype: mod[1].dtype)
        let h1 = ln1(x) * (one + mod[1]) + mod[0]
        let afterAttn = x + mod[2] * attn(h1)
        let h2 = ln2(afterAttn) * (one + mod[4]) + mod[3]
        return afterAttn + mod[5] * mlp(h2)
    }
}

public final class ThetaGPTTransformer: Module {
    @ModuleInfo(key: "transformer") public var transformer: [ThetaBlock]
    @ModuleInfo(key: "final_adaln") public var finalAdaLN: ThetaAdaLNHead?
    public let lnF: LayerNorm?

    public init(numLayers: Int, numHeads: Int, dModel: Int, conditionDim: Int?) {
        let conditioned = conditionDim != nil
        self._transformer.wrappedValue = (0 ..< numLayers).map { _ in
            ThetaBlock(dModel: dModel, numHeads: numHeads, conditionDim: conditionDim)
        }
        self.lnF = conditioned ? LayerNorm(dimensions: dModel, eps: 1e-6, affine: false, bias: false) : nil
        self._finalAdaLN.wrappedValue = conditionDim.map { ThetaAdaLNHead(conditionDim: $0, dModel: dModel, chunks: 2) }
    }

    public func callAsFunction(_ x: MLXArray, condition: MLXArray? = nil) -> MLXArray {
        var h = x
        for block in transformer {
            h = block(h, condition: condition)
        }
        guard let lnF else { return h }
        guard let finalAdaLN, let condition else {
            return lnF(h)
        }
        let mod = finalAdaLN(condition)
        let one = MLXArray(Float(1), dtype: mod[1].dtype)
        return lnF(h) * (one + mod[1]) + mod[0]
    }
}

public final class ThetaPositionEmbedding: Module {
    public let embeddingDim: Int
    public let posColumns: [Int]
    public let extraDim: Int

    @ParameterInfo(key: "div_term") public var divTerm: MLXArray
    @ModuleInfo(key: "mix") public var mix: Linear

    public init(embeddingDim: Int, posColumns: [Int], extraDim: Int = 0) {
        self.embeddingDim = embeddingDim
        self.posColumns = posColumns
        self.extraDim = extraDim
        let inDim = posColumns.count * embeddingDim + extraDim
        self._mix.wrappedValue = Linear(inDim, embeddingDim, bias: true)
        let indices = MLXArray(stride(from: 0, to: embeddingDim, by: 2).map(Float.init))
        let scale = Float(-Foundation.log(10_000.0) / Double(embeddingDim))
        self._divTerm.wrappedValue = exp(indices * scale)
    }

    public func callAsFunction(_ x: MLXArray, positions: MLXArray, extra: [MLXArray] = []) -> MLXArray {
        let batch = positions.dim(0)
        let seqLen = positions.dim(1)
        let colIndices = MLXArray(posColumns.map(Int32.init))
        let selected = positions.take(colIndices, axis: -1).asType(.float32)
        let angles = selected.expandedDimensions(axis: -1) * divTerm.asType(.float32)
        let posEmb = stacked([sin(angles), cos(angles)], axis: -1)
            .reshaped(batch, seqLen, -1)
            .asType(x.dtype)
        let parts = extra.map { item -> MLXArray in
            let typed = item.asType(x.dtype)
            return typed.dim(1) == 1 && seqLen > 1
                ? repeated(typed, count: seqLen, axis: 1)
                : typed
        }
        let combined = concatenated(parts + [posEmb], axis: -1)
        return x + mix(combined)
    }
}
