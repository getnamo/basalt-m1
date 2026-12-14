import BasaltCore
import Foundation
import MLX
import MLXNN

public struct Ideogram46ForwardRequest {
    public let hiddenStates: MLXArray
    public let textFeatures: MLXArray
    public var precomputedTextHidden: MLXArray?
    public let timestep: MLXArray
    public let referenceLatents: MLXArray?
    public var referenceGrids: [(height: Int, width: Int)]
    public let gridHeight: Int
    public let gridWidth: Int

    public init(
        hiddenStates: MLXArray,
        textFeatures: MLXArray,
        timestep: MLXArray,
        referenceLatents: MLXArray? = nil,
        gridHeight: Int = 1,
        gridWidth: Int? = nil
    ) {
        self.hiddenStates = hiddenStates
        self.textFeatures = textFeatures
        self.precomputedTextHidden = nil
        self.timestep = timestep
        self.referenceLatents = referenceLatents
        self.referenceGrids = []
        let seqLen = max(1, hiddenStates.dim(1))
        let h = max(1, gridHeight)
        self.gridHeight = h
        self.gridWidth = max(1, gridWidth ?? (seqLen / h))
    }

    public func withConditioning(
        precomputedTextHidden: MLXArray? = nil,
        referenceGrids: [(height: Int, width: Int)] = []
    ) -> Ideogram46ForwardRequest {
        var copy = self
        copy.precomputedTextHidden = precomputedTextHidden
        copy.referenceGrids = referenceGrids
        return copy
    }
}

package enum Ideogram46RoPE {
    package static let imagePositionOffset: Float = 65_536.0

    package struct SequenceLayout {
        package let textLen: Int
        package let gridH: Int
        package let gridW: Int
        package let refLen: Int
        package let refGrids: [(height: Int, width: Int)]

        package init(
            textLen: Int,
            gridH: Int,
            gridW: Int,
            refLen: Int,
            refGrids: [(height: Int, width: Int)] = []
        ) {
            self.textLen = textLen
            self.gridH = gridH
            self.gridW = gridW
            self.refLen = refLen
            self.refGrids = refGrids
        }
    }

    package static func timestepSinusoidal(_ timestep: MLXArray, dim: Int, dtype: DType) -> MLXArray {
        let half = max(1, dim / 2)
        let denom = max(1, half - 1)
        let logPeriod = log(Double(10_000.0))
        var freqs: [Float] = []
        freqs.reserveCapacity(half)
        for idx in 0 ..< half {
            freqs.append(Float(exp(-logPeriod * Double(idx) / Double(denom))))
        }
        let t = timestep.asType(.float32).reshaped(-1, 1) * Float(10_000.0)
        let args = t * MLXArray(freqs).reshaped(1, half)
        let emb = concatenated([MLX.sin(args), MLX.cos(args)], axis: -1)
        if emb.dim(-1) == dim { return emb.asType(dtype) }
        return emb[0..., ..<dim].asType(dtype)
    }

    package static func buildFrequencies(
        layout: SequenceLayout,
        headDim: Int,
        mropeSection: [Int],
        theta: Float
    ) -> (cos: MLXArray, sin: MLXArray) {
        let halfDim = max(1, headDim / 2)
        let pos3 = build3DPositions(layout: layout)
        let baseTheta = Double(max(1.0, theta))
        var invFreqs: [Float] = []
        invFreqs.reserveCapacity(halfDim)
        for idx in 0 ..< halfDim {
            let exponent = Double(2 * idx) / Double(max(1, headDim))
            invFreqs.append(Float(1.0 / pow(baseTheta, exponent)))
        }
        let invArr = MLXArray(invFreqs).reshaped(1, halfDim)
        let freqsT = pos3[0..., 0 ..< 1] * invArr
        let freqsH = pos3[0..., 1 ..< 2] * invArr
        let freqsW = pos3[0..., 2 ..< 3] * invArr
        let (maskH, maskW) = interleavedAxisMasks(mropeSection: mropeSection, halfDim: halfDim)
        let angles = which(maskW, freqsW, which(maskH, freqsH, freqsT))
        return (MLX.cos(angles), MLX.sin(angles))
    }

    package static func apply(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let n = x.dim(2)
        let d = x.dim(3)
        let half = d / 2
        let xf = x.asType(.float32)
        let x1 = xf[0..., 0..., 0..., ..<half]
        let x2 = xf[0..., 0..., 0..., half...]
        let c = cos.asType(.float32).reshaped(1, 1, n, half)
        let s = sin.asType(.float32).reshaped(1, 1, n, half)
        let out = concatenated([x1 * c - x2 * s, x2 * c + x1 * s], axis: -1)
        return out.asType(x.dtype)
    }

    private static func build3DPositions(layout: SequenceLayout) -> MLXArray {
        var rows: [Float] = []
        let total = layout.textLen + layout.refLen + layout.gridH * layout.gridW
        rows.reserveCapacity(total * 3)
        for idx in 0 ..< layout.textLen {
            let p = Float(idx)
            rows.append(p)
            rows.append(p)
            rows.append(p)
        }
        appendReferencePositions(layout: layout, into: &rows)
        let baseImg = imagePositionOffset
        for r in 0 ..< layout.gridH {
            for c in 0 ..< layout.gridW {
                rows.append(baseImg)
                rows.append(baseImg + Float(r))
                rows.append(baseImg + Float(c))
            }
        }
        return MLXArray(rows, [total, 3])
    }

    private static func appendReferencePositions(layout: SequenceLayout, into rows: inout [Float]) {
        guard layout.refLen > 0 else { return }
        let grids = resolvedReferenceGrids(layout: layout)
        var nextOffset = Float(layout.textLen)
        var written = 0
        for grid in grids where written < layout.refLen {
            let gh = max(1, grid.height)
            let gw = max(1, grid.width)
            for r in 0 ..< gh where written < layout.refLen {
                for c in 0 ..< gw where written < layout.refLen {
                    rows.append(nextOffset)
                    rows.append(nextOffset + Float(r))
                    rows.append(nextOffset + Float(c))
                    written += 1
                }
            }
            nextOffset += Float(max(gh, gw) + 1)
        }
        while written < layout.refLen {
            let r = written / max(1, layout.gridW)
            let c = written % max(1, layout.gridW)
            rows.append(nextOffset)
            rows.append(nextOffset + Float(r))
            rows.append(nextOffset + Float(c))
            written += 1
        }
    }

    private static func resolvedReferenceGrids(layout: SequenceLayout) -> [(height: Int, width: Int)] {
        if !layout.refGrids.isEmpty {
            return layout.refGrids
        }
        let side = max(1, Int(Double(layout.refLen).squareRoot()))
        if side * side == layout.refLen {
            return [(side, side)]
        }
        let gw = max(1, min(layout.refLen, layout.gridW))
        let gh = max(1, (layout.refLen + gw - 1) / gw)
        return [(gh, gw)]
    }

    private static func interleavedAxisMasks(mropeSection: [Int], halfDim: Int) -> (MLXArray, MLXArray) {
        var isH = [Bool](repeating: false, count: halfDim)
        var isW = [Bool](repeating: false, count: halfDim)
        let hCount = mropeSection.count >= 2 ? max(0, mropeSection[1]) : halfDim / 3
        let wCount = mropeSection.count >= 3 ? max(0, mropeSection[2]) : halfDim / 3
        for idx in 0 ..< hCount {
            let slot = 3 * idx + 1
            if slot < halfDim { isH[slot] = true }
        }
        for idx in 0 ..< wCount {
            let slot = 3 * idx + 2
            if slot < halfDim { isW[slot] = true }
        }
        return (MLXArray(isH).reshaped(1, halfDim), MLXArray(isW).reshaped(1, halfDim))
    }
}

final class Ideogram46TimestepEmbedding: Module {
    @ModuleInfo(key: "mlp_in") var mlpIn: Linear
    @ModuleInfo(key: "mlp_out") var mlpOut: Linear

    init(dim: Int) {
        self._mlpIn.wrappedValue = Linear(dim, dim, bias: true)
        self._mlpOut.wrappedValue = Linear(dim, dim, bias: true)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        mlpOut(MLXNN.silu(mlpIn(x)))
    }
}

final class Ideogram46Attention: Module {
    let heads: Int
    let headDim: Int
    let scale: Float
    @ModuleInfo(key: "norm_q") var normQ: RMSNorm
    @ModuleInfo(key: "norm_k") var normK: RMSNorm
    @ModuleInfo(key: "to_q") var toQ: Linear
    @ModuleInfo(key: "to_k") var toK: Linear
    @ModuleInfo(key: "to_v") var toV: Linear
    @ModuleInfo(key: "to_out") var toOut: [Linear]

    init(hiddenSize: Int, heads: Int, headDim: Int, normEps: Float) {
        self.heads = heads
        self.headDim = headDim
        self.scale = 1.0 / Float(headDim).squareRoot()
        let inner = heads * headDim
        self._normQ.wrappedValue = RMSNorm(dimensions: headDim, eps: normEps)
        self._normK.wrappedValue = RMSNorm(dimensions: headDim, eps: normEps)
        self._toQ.wrappedValue = Linear(hiddenSize, inner, bias: false)
        self._toK.wrappedValue = Linear(hiddenSize, inner, bias: false)
        self._toV.wrappedValue = Linear(hiddenSize, inner, bias: false)
        self._toOut.wrappedValue = [Linear(inner, hiddenSize, bias: false)]
        super.init()
    }

    func callAsFunction(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let b = x.dim(0)
        let n = x.dim(1)
        let qRaw = toQ(x).reshaped(b, n, heads, headDim).transposed(0, 2, 1, 3)
        let kRaw = toK(x).reshaped(b, n, heads, headDim).transposed(0, 2, 1, 3)
        let v = toV(x).reshaped(b, n, heads, headDim).transposed(0, 2, 1, 3)
        let q = Ideogram46RoPE.apply(normQ(qRaw), cos: cos, sin: sin)
        let k = Ideogram46RoPE.apply(normK(kRaw), cos: cos, sin: sin)
        let attended = MLXFast.scaledDotProductAttention(
            queries: q, keys: k, values: v, scale: scale, mask: .none
        ).transposed(0, 2, 1, 3).reshaped(b, n, heads * headDim)
        return toOut[0](attended)
    }
}

final class Ideogram46FeedForward: Module {
    @ModuleInfo(key: "w1") var w1: Linear
    @ModuleInfo(key: "w2") var w2: Linear
    @ModuleInfo(key: "w3") var w3: Linear

    init(hiddenSize: Int, intermediateSize: Int) {
        self._w1.wrappedValue = Linear(hiddenSize, intermediateSize, bias: false)
        self._w2.wrappedValue = Linear(intermediateSize, hiddenSize, bias: false)
        self._w3.wrappedValue = Linear(hiddenSize, intermediateSize, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        w2(MLXNN.silu(w1(x)) * w3(x))
    }
}

final class Ideogram46TransformerBlock: Module {
    @ModuleInfo(key: "adaln_modulation") var adalnModulation: Linear
    @ModuleInfo(key: "attention_norm1") var attentionNorm1: RMSNorm
    @ModuleInfo(key: "attention") var attention: Ideogram46Attention
    @ModuleInfo(key: "attention_norm2") var attentionNorm2: RMSNorm
    @ModuleInfo(key: "ffn_norm1") var ffnNorm1: RMSNorm
    @ModuleInfo(key: "feed_forward") var feedForward: Ideogram46FeedForward
    @ModuleInfo(key: "ffn_norm2") var ffnNorm2: RMSNorm

    init(config: Ideogram46Configuration) {
        let d = config.hiddenSize
        self._adalnModulation.wrappedValue = Linear(config.adalnDim, d * 4, bias: true)
        self._attentionNorm1.wrappedValue = RMSNorm(dimensions: d, eps: config.normEps)
        self._attention.wrappedValue = Ideogram46Attention(
            hiddenSize: d, heads: config.numAttentionHeads, headDim: config.attentionHeadDim, normEps: config.normEps
        )
        self._attentionNorm2.wrappedValue = RMSNorm(dimensions: d, eps: config.normEps)
        self._ffnNorm1.wrappedValue = RMSNorm(dimensions: d, eps: config.normEps)
        self._feedForward.wrappedValue = Ideogram46FeedForward(hiddenSize: d, intermediateSize: config.intermediateSize)
        self._ffnNorm2.wrappedValue = RMSNorm(dimensions: d, eps: config.normEps)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, adalnEmb: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let chunks = adalnModulation(adalnEmb).expandedDimensions(axis: 1).split(parts: 4, axis: -1)
        let scaleMSA = 1.0 + chunks[0]
        let gateMSA = tanh(chunks[1])
        let scaleMLP = 1.0 + chunks[2]
        let gateMLP = tanh(chunks[3])
        let attnIn = attentionNorm1(x) * scaleMSA
        let h = x + gateMSA * attentionNorm2(attention(attnIn, cos: cos, sin: sin))
        let ffnIn = ffnNorm1(h) * scaleMLP
        return h + gateMLP * ffnNorm2(feedForward(ffnIn))
    }
}

final class Ideogram46FinalLayer: Module {
    let norm: LayerNorm
    @ModuleInfo(key: "adaln_modulation") var adalnModulation: Linear
    @ModuleInfo(key: "linear") var linear: Linear

    init(hiddenSize: Int, adalnDim: Int, outChannels: Int, normEps: Float) {
        self.norm = LayerNorm(dimensions: hiddenSize, eps: 1e-6, affine: false)
        self._adalnModulation.wrappedValue = Linear(adalnDim, hiddenSize, bias: true)
        self._linear.wrappedValue = Linear(hiddenSize, outChannels, bias: true)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, adalnEmb: MLXArray) -> MLXArray {
        let scale = (1.0 + adalnModulation(MLXNN.silu(adalnEmb))).expandedDimensions(axis: 1)
        let normed = norm(x.asType(.float32)).asType(x.dtype) * scale
        return linear(normed)
    }
}
