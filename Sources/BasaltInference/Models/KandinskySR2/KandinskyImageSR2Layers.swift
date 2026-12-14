import BasaltCore
import Foundation
import MLX
import MLXNN

package enum Kandinsky5RoPE3D {
    package static func frequencies(
        duration: Int,
        height: Int,
        width: Int,
        axesDims: [Int],
        scaleFactor: [Double] = [1.0, 1.0, 1.0]
    ) -> (cos: MLXArray, sin: MLXArray) {
        let tCount = max(1, duration)
        let hCount = max(1, height)
        let wCount = max(1, width)
        let fT = axisAngles(count: tCount, dim: axesDims[0], scale: scaleFactor.first ?? 1.0)
            .reshaped(1, tCount, 1, 1, -1)
        let fH = axisAngles(count: hCount, dim: axesDims[1], scale: scaleFactor.count > 1 ? scaleFactor[1] : 1.0)
            .reshaped(1, 1, hCount, 1, -1)
        let fW = axisAngles(count: wCount, dim: axesDims[2], scale: scaleFactor.count > 2 ? scaleFactor[2] : 1.0)
            .reshaped(1, 1, 1, wCount, -1)
        let bT = broadcast(fT, to: [1, tCount, hCount, wCount, fT.dim(-1)])
        let bH = broadcast(fH, to: [1, tCount, hCount, wCount, fH.dim(-1)])
        let bW = broadcast(fW, to: [1, tCount, hCount, wCount, fW.dim(-1)])
        let angles = concatenated([bT, bH, bW], axis: -1)
            .reshaped(1, 1, tCount * hCount * wCount, -1)
        return (MLX.cos(angles), MLX.sin(angles))
    }

    package static func apply(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let batch = x.dim(0)
        let heads = x.dim(1)
        let seqLen = x.dim(2)
        let headDim = x.dim(3)
        let pairs = x.asType(.float32).reshaped(batch, heads, seqLen, headDim / 2, 2)
        let x0 = pairs[0..., 0..., 0..., 0..., 0]
        let x1 = pairs[0..., 0..., 0..., 0..., 1]
        let c = cos.asType(.float32)
        let s = sin.asType(.float32)
        let rotated = stacked([c * x0 - s * x1, s * x0 + c * x1], axis: -1)
        return rotated.reshaped(batch, heads, seqLen, headDim).asType(x.dtype)
    }

    private static func axisAngles(count: Int, dim: Int, scale: Double) -> MLXArray {
        let half = max(1, dim / 2)
        let logPeriod = log(Double(10_000.0))
        let denom = max(1, half)
        var freqs: [Float] = []
        freqs.reserveCapacity(half)
        for idx in 0 ..< half {
            freqs.append(Float(exp(-logPeriod * Double(idx) / Double(denom))))
        }
        let positions = MLXArray(0 ..< count).asType(.float32).reshaped(count, 1)
        let invScale = Float(1.0 / max(1e-6, scale))
        return (positions * MLXArray(freqs).reshaped(1, half)) * invScale
    }
}

final class Kandinsky5VisualEmbeddings: Module {
    let patchSize: [Int]
    @ModuleInfo(key: "in_layer") var inLayer: Linear

    init(visualDim: Int, modelDim: Int, patchSize: [Int]) {
        self.patchSize = patchSize
        let patchProd = patchSize.reduce(1, *)
        self._inLayer.wrappedValue = Linear(patchProd * visualDim, modelDim, bias: true)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let b = x.dim(0)
        let t = x.dim(1)
        let h = x.dim(2)
        let w = x.dim(3)
        let c = x.dim(4)
        let pt = patchSize[0]
        let ph = patchSize[1]
        let pw = patchSize[2]
        let patched = x
            .reshaped(b, t / pt, pt, h / ph, ph, w / pw, pw, c)
            .transposed(0, 1, 3, 5, 2, 4, 6, 7)
            .reshaped(b, t / pt, h / ph, w / pw, pt * ph * pw * c)
        return inLayer(patched)
    }
}

final class Kandinsky5Attention: Module {
    let numHeads: Int
    let headDim: Int
    let scale: Float
    @ModuleInfo(key: "to_query") var toQuery: Linear
    @ModuleInfo(key: "to_key") var toKey: Linear
    @ModuleInfo(key: "to_value") var toValue: Linear
    @ModuleInfo(key: "query_norm") var queryNorm: RMSNorm
    @ModuleInfo(key: "key_norm") var keyNorm: RMSNorm
    @ModuleInfo(key: "out_layer") var outLayer: Linear

    init(modelDim: Int, headDim: Int) {
        let heads = max(1, modelDim / max(1, headDim))
        self.numHeads = heads
        self.headDim = headDim
        self.scale = 1.0 / Float(headDim).squareRoot()
        self._toQuery.wrappedValue = Linear(modelDim, modelDim, bias: true)
        self._toKey.wrappedValue = Linear(modelDim, modelDim, bias: true)
        self._toValue.wrappedValue = Linear(modelDim, modelDim, bias: true)
        self._queryNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: 1e-6)
        self._keyNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: 1e-6)
        self._outLayer.wrappedValue = Linear(modelDim, modelDim, bias: true)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, ropeCos: MLXArray, ropeSin: MLXArray) -> MLXArray {
        let batch = x.dim(0)
        let seqLen = x.dim(1)
        let qRaw = toQuery(x).reshaped(batch, seqLen, numHeads, headDim).transposed(0, 2, 1, 3)
        let kRaw = toKey(x).reshaped(batch, seqLen, numHeads, headDim).transposed(0, 2, 1, 3)
        let v = toValue(x).reshaped(batch, seqLen, numHeads, headDim).transposed(0, 2, 1, 3)
        let qNormed = queryNorm(qRaw.asType(.float32))
        let kNormed = keyNorm(kRaw.asType(.float32))
        let q = Kandinsky5RoPE3D.apply(qNormed, cos: ropeCos, sin: ropeSin).asType(v.dtype)
        let k = Kandinsky5RoPE3D.apply(kNormed, cos: ropeCos, sin: ropeSin).asType(v.dtype)
        let attended = MLXFast.scaledDotProductAttention(
            queries: q, keys: k, values: v, scale: scale, mask: .none
        ).transposed(0, 2, 1, 3).reshaped(batch, seqLen, numHeads * headDim)
        return outLayer(attended)
    }
}

final class Kandinsky5FeedForward: Module {
    @ModuleInfo(key: "in_layer") var inLayer: Linear
    @ModuleInfo(key: "out_layer") var outLayer: Linear

    init(modelDim: Int, ffDim: Int) {
        self._inLayer.wrappedValue = Linear(modelDim, ffDim, bias: false)
        self._outLayer.wrappedValue = Linear(ffDim, modelDim, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        outLayer(MLXNN.gelu(inLayer(x)))
    }
}

final class Kandinsky5Modulation: Module {
    @ModuleInfo(key: "out_layer") var outLayer: Linear

    init(timeDim: Int, modelDim: Int, numParams: Int) {
        self._outLayer.wrappedValue = Linear(timeDim, numParams * modelDim, bias: true)
        super.init()
    }

    func callAsFunction(_ timeEmbed: MLXArray) -> MLXArray {
        outLayer(MLXNN.silu(timeEmbed))
    }
}

package final class KandinskyImageSRBakedBlock: Module {
    let modelDim: Int
    let selfAttentionNorm: LayerNorm
    let feedForwardNorm: LayerNorm
    @ModuleInfo(key: "visual_modulation") var visualModulation: Kandinsky5Modulation?
    @ParameterInfo(key: "visual_modulation_table") var visualModulationTable: MLXArray?
    @ParameterInfo(key: "xattn_bias_table") var xattnBiasTable: MLXArray
    @ModuleInfo(key: "self_attention") var selfAttention: Kandinsky5Attention
    @ModuleInfo(key: "feed_forward") var feedForward: Kandinsky5FeedForward

    init(
        modelDim: Int,
        timeDim: Int,
        ffDim: Int,
        headDim: Int,
        numTimesteps: Int,
        bakedVisualModulation: Bool
    ) {
        self.modelDim = modelDim
        self.selfAttentionNorm = LayerNorm(dimensions: modelDim, eps: 1e-5, affine: false)
        self.feedForwardNorm = LayerNorm(dimensions: modelDim, eps: 1e-5, affine: false)
        self._visualModulation.wrappedValue = bakedVisualModulation
            ? nil
            : Kandinsky5Modulation(timeDim: timeDim, modelDim: modelDim, numParams: 9)
        self._visualModulationTable.wrappedValue = bakedVisualModulation
            ? MLXArray.zeros([numTimesteps, 6 * modelDim], dtype: .bfloat16)
            : nil
        self._xattnBiasTable.wrappedValue = MLXArray.zeros([numTimesteps, modelDim], dtype: .float32)
        self._selfAttention.wrappedValue = Kandinsky5Attention(modelDim: modelDim, headDim: headDim)
        self._feedForward.wrappedValue = Kandinsky5FeedForward(modelDim: modelDim, ffDim: ffDim)
        super.init()
    }

    func callAsFunction(
        _ visualEmbed: MLXArray,
        timeEmbed: MLXArray,
        ropeCos: MLXArray,
        ropeSin: MLXArray,
        timestepIndex: Int
    ) -> MLXArray {
        let (attnParams, ffParams) = resolveModulation(timeEmbed: timeEmbed, timestepIndex: timestepIndex)
        let attnParts = attnParams.split(parts: 3, axis: -1)
        let normed1 = selfAttentionNorm(visualEmbed.asType(.float32))
        let mod1 = (normed1 * (attnParts[1].asType(.float32) + 1.0) + attnParts[0].asType(.float32))
            .asType(visualEmbed.dtype)
        let attnOut = selfAttention(mod1, ropeCos: ropeCos, ropeSin: ropeSin)
        var residual = visualEmbed.asType(.float32) + attnParts[2].asType(.float32) * attnOut.asType(.float32)
        let xattnBias = xattnBiasTable[timestepIndex].asType(.float32).reshaped(1, 1, modelDim)
        residual = residual + xattnBias

        let ffParts = ffParams.split(parts: 3, axis: -1)
        let normed2 = feedForwardNorm(residual)
        let mod2 = (normed2 * (ffParts[1].asType(.float32) + 1.0) + ffParts[0].asType(.float32))
            .asType(visualEmbed.dtype)
        let ffOut = feedForward(mod2)
        return (residual + ffParts[2].asType(.float32) * ffOut.asType(.float32)).asType(visualEmbed.dtype)
    }

    private func resolveModulation(timeEmbed: MLXArray, timestepIndex: Int) -> (MLXArray, MLXArray) {
        if let table = visualModulationTable {
            let row = table[timestepIndex].reshaped(1, 1, 6 * modelDim)
            let chunks = row.split(parts: 2, axis: -1)
            return (chunks[0], chunks[1])
        }
        guard let mod = visualModulation else {
            let zeros = MLXArray.zeros([1, 1, 3 * modelDim], dtype: .float32)
            return (zeros, zeros)
        }
        let chunks = mod(timeEmbed).expandedDimensions(axis: 1).split(parts: 3, axis: -1)
        return (chunks[0], chunks[2])
    }
}

final class Kandinsky5OutLayer: Module {
    let patchSize: [Int]
    let norm: LayerNorm
    @ModuleInfo(key: "modulation") var modulation: Kandinsky5Modulation
    @ModuleInfo(key: "out_layer") var outLayer: Linear

    init(modelDim: Int, timeDim: Int, outVisualDim: Int, patchSize: [Int]) {
        self.patchSize = patchSize
        self.norm = LayerNorm(dimensions: modelDim, eps: 1e-5, affine: false)
        self._modulation.wrappedValue = Kandinsky5Modulation(timeDim: timeDim, modelDim: modelDim, numParams: 2)
        self._outLayer.wrappedValue = Linear(modelDim, patchSize.reduce(1, *) * outVisualDim, bias: true)
        super.init()
    }

    func callAsFunction(_ visualEmbed: MLXArray, timeEmbed: MLXArray) -> MLXArray {
        let mod = modulation(timeEmbed).expandedDimensions(axis: 1)
        let parts = mod.split(parts: 2, axis: -1)
        let shift = parts[0].asType(.float32).reshaped(-1, 1, 1, 1, visualEmbed.dim(-1))
        let scale = parts[1].asType(.float32).reshaped(-1, 1, 1, 1, visualEmbed.dim(-1))
        let normed = (norm(visualEmbed.asType(.float32)) * (scale + 1.0) + shift).asType(visualEmbed.dtype)
        let projected = outLayer(normed)
        let b = projected.dim(0)
        let t = projected.dim(1)
        let h = projected.dim(2)
        let w = projected.dim(3)
        let pt = patchSize[0]
        let ph = patchSize[1]
        let pw = patchSize[2]
        let outCh = projected.dim(4) / (pt * ph * pw)
        return projected
            .reshaped(b, t, h, w, pt, ph, pw, outCh)
            .transposed(0, 1, 4, 2, 5, 3, 6, 7)
            .reshaped(b, t * pt, h * ph, w * pw, outCh)
    }
}
