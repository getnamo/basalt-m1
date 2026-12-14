import Foundation
import MLX
import MLXLMCommon
import MLXNN

final class MimiTransformerAttention: Module {
    let numHeads: Int
    let headDim: Int
    let context: Int
    let rope: RoPE
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear

    init(dim: Int, heads: Int, context: Int, ropeTheta: Float) {
        self.numHeads = max(1, heads)
        self.headDim = max(2, dim / self.numHeads)
        self.context = max(1, context)
        self.rope = RoPE(dimensions: self.headDim, traditional: false, base: ropeTheta)
        self._qProj.wrappedValue = Linear(dim, dim, bias: false)
        self._kProj.wrappedValue = Linear(dim, dim, bias: false)
        self._vProj.wrappedValue = Linear(dim, dim, bias: false)
        self._oProj.wrappedValue = Linear(dim, dim, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, cache: KVCache? = nil) -> MLXArray {
        let x32 = x.asType(.float32)
        let b = x32.dim(0), t = x32.dim(1), d = x32.dim(2)
        let qOffset = cache?.offset ?? 0
        let q = rope(qProj(x32).reshaped(b, t, numHeads, headDim).transposed(0, 2, 1, 3), offset: qOffset)
        let kRaw = rope(kProj(x32).reshaped(b, t, numHeads, headDim).transposed(0, 2, 1, 3), offset: qOffset)
        let vRaw = vProj(x32).reshaped(b, t, numHeads, headDim).transposed(0, 2, 1, 3)
        let (k, v) = cache.map { $0.update(keys: kRaw, values: vRaw) } ?? (kRaw, vRaw)
        let maskMode = Self.attentionMask(qLen: t, kLen: k.dim(2), qStart: qOffset, context: context)
        let scale = 1.0 / Float(headDim).squareRoot()
        let out = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: maskMode)
        return oProj(out.transposed(0, 2, 1, 3).reshaped(b, t, d)).asType(.float32)
    }

    private static func attentionMask(
        qLen: Int,
        kLen: Int,
        qStart: Int,
        context: Int
    ) -> MLXFast.ScaledDotProductAttentionMaskMode {
        if qLen == 1 && kLen <= context {
            return .none
        }
        let kStart = max(0, qStart + qLen - kLen)
        let qIdx = MLXArray((qStart ..< (qStart + qLen)).map(Int32.init)).reshaped(qLen, 1)
        let kIdx = MLXArray((kStart ..< (kStart + kLen)).map(Int32.init)).reshaped(1, kLen)
        let delta = qIdx - kIdx
        let allowed = (delta .>= Int32(0)) .&& (delta .< Int32(context))
        let mask = which(allowed, MLXArray(Float(0)), MLXArray(-Float.infinity))
        return .array(mask.reshaped(1, 1, qLen, kLen))
    }
}

final class MimiTransformerLayer: Module {
    @ModuleInfo(key: "input_layernorm") var inputLayernorm: LayerNorm
    @ModuleInfo(key: "self_attn") var selfAttn: MimiTransformerAttention
    @ParameterInfo(key: "self_attn_layer_scale") var selfAttnScale: MLXArray
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayernorm: LayerNorm
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear
    @ParameterInfo(key: "mlp_layer_scale") var mlpScale: MLXArray

    init(_ config: MimiCodecConfig) {
        let dim = config.latentDim
        let arch = config.architecture
        let mlpDim = config.resolvedMLPDim
        self._inputLayernorm.wrappedValue = LayerNorm(dimensions: dim, eps: 1e-5)
        self._selfAttn.wrappedValue = MimiTransformerAttention(
            dim: dim,
            heads: arch.transformerHeads,
            context: arch.transformerContext,
            ropeTheta: arch.ropeTheta
        )
        self._selfAttnScale.wrappedValue = MLXArray.full([dim], values: MLXArray(arch.layerScaleInit), dtype: .float32)
        self._postAttentionLayernorm.wrappedValue = LayerNorm(dimensions: dim, eps: 1e-5)
        self._fc1.wrappedValue = Linear(dim, mlpDim, bias: false)
        self._fc2.wrappedValue = Linear(mlpDim, dim, bias: false)
        self._mlpScale.wrappedValue = MLXArray.full([dim], values: MLXArray(arch.layerScaleInit), dtype: .float32)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, cache: KVCache? = nil) -> MLXArray {
        let x32 = x.asType(.float32)
        let h1 = x32 + selfAttn(inputLayernorm(x32), cache: cache) * selfAttnScale.asType(.float32)
        let mlpOut = fc2(MLXNN.gelu(fc1(postAttentionLayernorm(h1))))
        return h1 + mlpOut * mlpScale.asType(.float32)
    }
}

final class MimiProjectedTransformer: Module {
    let context: Int
    @ModuleInfo(key: "layers") var layers: [MimiTransformerLayer]

    init(_ config: MimiCodecConfig) {
        self.context = config.architecture.transformerContext
        self._layers.wrappedValue = (0 ..< max(0, config.architecture.transformerLayers)).map { _ in
            MimiTransformerLayer(config)
        }
        super.init()
    }

    func newCache() -> [KVCache] {
        layers.map { _ in RotatingKVCache(maxSize: max(1, context), keep: 0) }
    }

    func callAsFunction(_ x: MLXArray, cache: [KVCache]? = nil) -> MLXArray {
        guard !layers.isEmpty else { return x.asType(.float32) }
        var h = x.asType(.float32)
        for (idx, layer) in layers.enumerated() {
            let layerCache = cache.flatMap { idx < $0.count ? $0[idx] : nil }
            h = layer(h, cache: layerCache)
        }
        return h
    }
}

final class MimiResidualVQ: Module {
    let codebookSize: Int
    let codebookDim: Int
    @ModuleInfo(key: "input_proj") var inputProj: Linear?
    @ModuleInfo(key: "output_proj") var outputProj: Linear?
    @ModuleInfo(key: "codebooks") var codebooks: [Embedding]

    init(numCodebooks: Int, codebookSize: Int, latentDim: Int, codebookDim: Int) {
        self.codebookSize = codebookSize
        self.codebookDim = codebookDim
        if codebookDim != latentDim {
            self._inputProj.wrappedValue = Linear(latentDim, codebookDim, bias: false)
            self._outputProj.wrappedValue = Linear(codebookDim, latentDim, bias: false)
        }
        self._codebooks.wrappedValue = (0 ..< numCodebooks).map { _ in
            Embedding(embeddingCount: codebookSize, dimensions: codebookDim)
        }
        super.init()
    }

    func encode(_ x: MLXArray) -> MLXArray {
        var residual = inputProj.map { $0(x.asType(.float32)) } ?? x.asType(.float32)
        var frameCodes: [MLXArray] = []
        frameCodes.reserveCapacity(codebooks.count)
        for book in codebooks {
            let (codes, quantized) = RVQQuantizerMath.quantize(residual, table: book)
            frameCodes.append(codes)
            residual = residual - quantized.asType(.float32)
        }
        return stacked(frameCodes, axis: -1)
    }

    func decode(_ codes: MLXArray) -> MLXArray {
        let b = codes.dim(0), t = codes.dim(1)
        let qCount = min(codebooks.count, codes.dim(2))
        var latent = MLXArray.zeros([b, t, codebookDim], dtype: .float32)
        for q in 0 ..< qCount {
            let clamped = clip(codes[0..., 0..., q], min: 0, max: codebookSize - 1)
            latent = latent + codebooks[q](clamped).asType(.float32)
        }
        return outputProj.map { $0(latent).asType(.float32) } ?? latent
    }
}

final class MimiSplitRVQ: Module {
    let semanticCount: Int
    let acousticCount: Int
    @ModuleInfo(key: "semantic") var semantic: MimiResidualVQ?
    @ModuleInfo(key: "acoustic") var acoustic: MimiResidualVQ?

    init(_ config: MimiCodecConfig) {
        let sem = config.semanticCodebooks
        let ac = config.acousticCodebooks
        self.semanticCount = sem
        self.acousticCount = ac
        let cbDim = config.resolvedCodebookDim
        if sem > 0 {
            self._semantic.wrappedValue = MimiResidualVQ(
                numCodebooks: sem,
                codebookSize: config.codebookSize,
                latentDim: config.latentDim,
                codebookDim: cbDim
            )
        }
        if ac > 0 {
            self._acoustic.wrappedValue = MimiResidualVQ(
                numCodebooks: ac,
                codebookSize: config.codebookSize,
                latentDim: config.latentDim,
                codebookDim: cbDim
            )
        }
        super.init()
    }

    func encode(_ x: MLXArray) -> MLXArray {
        var parts: [MLXArray] = []
        if let semantic { parts.append(semantic.encode(x)) }
        if let acoustic { parts.append(acoustic.encode(x)) }
        return parts.count == 1 ? parts[0] : concatenated(parts, axis: -1)
    }

    func decode(_ codes: MLXArray) -> MLXArray {
        var sum: MLXArray?
        if let semantic {
            sum = semantic.decode(codes[0..., 0..., ..<semanticCount])
        }
        if let acoustic {
            let acOut = acoustic.decode(codes[0..., 0..., semanticCount...])
            sum = sum.map { $0 + acOut } ?? acOut
        }
        return sum ?? MLXArray.zeros([codes.dim(0), codes.dim(1), 1], dtype: .float32)
    }
}
