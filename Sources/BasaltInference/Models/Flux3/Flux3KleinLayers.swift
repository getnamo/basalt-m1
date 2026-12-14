import BasaltCore
import Foundation
import MLX
import MLXNN

package struct Flux3FlowMapScheduler: Sendable {
    package let steps: Int
    package let alpha: Float
    package let timesteps: [Float]

    package init(steps: Int = 16, alpha: Float = 6.93) {
        let count = max(1, steps)
        let resolvedAlpha = max(1e-4, alpha)
        self.steps = count
        self.alpha = resolvedAlpha
        var mapped: [Float] = []
        mapped.reserveCapacity(count + 1)
        for idx in 0 ... count {
            let t = 1.0 - Float(idx) / Float(count)
            mapped.append(resolvedAlpha * t / (1.0 + (resolvedAlpha - 1.0) * t))
        }
        self.timesteps = mapped
    }

    package func step(latents: MLXArray, velocity: MLXArray, stepIndex: Int) -> MLXArray {
        let cur = timesteps[min(stepIndex, timesteps.count - 1)]
        let next = timesteps[min(stepIndex + 1, timesteps.count - 1)]
        let dt = next - cur
        return (latents.asType(.float32) + dt * velocity.asType(.float32)).asType(latents.dtype)
    }
}

package enum Flux3PosEmbed {
    package static func frequencies(
        ids: MLXArray,
        axesDims: [Int],
        theta: Float
    ) -> (cos: MLXArray, sin: MLXArray) {
        let pos = ids.asType(.float32)
        let baseTheta = Double(max(1.0, theta))
        var cosParts: [MLXArray] = []
        var sinParts: [MLXArray] = []
        cosParts.reserveCapacity(axesDims.count)
        sinParts.reserveCapacity(axesDims.count)
        for (axis, dim) in axesDims.enumerated() {
            let half = max(1, dim / 2)
            var omegas: [Float] = []
            omegas.reserveCapacity(half)
            for k in 0 ..< half {
                let exponent = Double(2 * k) / Double(max(1, dim))
                omegas.append(Float(1.0 / pow(baseTheta, exponent)))
            }
            let omegaArr = MLXArray(omegas).reshaped(1, half)
            let axisPos = pos[0..., axis ..< (axis + 1)]
            let angles = axisPos * omegaArr
            cosParts.append(MLX.cos(angles))
            sinParts.append(MLX.sin(angles))
        }
        return (concatenated(cosParts, axis: -1), concatenated(sinParts, axis: -1))
    }

    package static func applyRoPE(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let batch = x.dim(0)
        let heads = x.dim(1)
        let length = x.dim(2)
        let dim = x.dim(3)
        let pairs = x.asType(.float32).reshaped(batch, heads, length, dim / 2, 2)
        let x0 = pairs[0..., 0..., 0..., 0..., 0]
        let x1 = pairs[0..., 0..., 0..., 0..., 1]
        let c = cos.asType(.float32).reshaped(1, 1, length, dim / 2)
        let s = sin.asType(.float32).reshaped(1, 1, length, dim / 2)
        let rotated = stacked([c * x0 - s * x1, s * x0 + c * x1], axis: -1)
        return rotated.reshaped(batch, heads, length, dim).asType(x.dtype)
    }

    package static func buildImageIDs(height: Int, width: Int, streamIndex: Int32 = 0) -> MLXArray {
        let h = max(1, height)
        let w = max(1, width)
        var rows: [Int32] = []
        rows.reserveCapacity(h * w * 4)
        for r in 0 ..< h {
            for c in 0 ..< w {
                rows.append(streamIndex)
                rows.append(Int32(r))
                rows.append(Int32(c))
                rows.append(0)
            }
        }
        return MLXArray(rows, [h * w, 4])
    }

    package static func buildTextIDs(length: Int) -> MLXArray {
        let count = max(1, length)
        var rows: [Int32] = []
        rows.reserveCapacity(count * 4)
        for idx in 0 ..< count {
            rows.append(0)
            rows.append(0)
            rows.append(0)
            rows.append(Int32(idx))
        }
        return MLXArray(rows, [count, 4])
    }
}

final class Flux3TimestepEmbedder: Module {
    let inChannels: Int
    @ModuleInfo(key: "linear_1") var linear1: Linear
    @ModuleInfo(key: "linear_2") var linear2: Linear

    init(inChannels: Int, embeddingDim: Int) {
        self.inChannels = max(2, inChannels)
        self._linear1.wrappedValue = Linear(self.inChannels, embeddingDim, bias: false)
        self._linear2.wrappedValue = Linear(embeddingDim, embeddingDim, bias: false)
        super.init()
    }

    func callAsFunction(_ timestep: MLXArray) -> MLXArray {
        let half = inChannels / 2
        let targetDType = linear1.weight.dtype
        let t = timestep.asType(.float32) * Float(1000.0)
        var freqs: [Float] = []
        freqs.reserveCapacity(half)
        let logPeriod = log(Double(10_000.0))
        for k in 0 ..< half {
            freqs.append(Float(exp(-logPeriod * Double(k) / Double(half))))
        }
        let args = t.reshaped(-1, 1) * MLXArray(freqs).reshaped(1, half)
        let emb = concatenated([MLX.cos(args), MLX.sin(args)], axis: -1).asType(targetDType)
        return linear2(MLXNN.silu(linear1(emb)))
    }
}

final class Flux3Modulation: Module {
    @ModuleInfo(key: "linear") var linear: Linear

    init(dim: Int) {
        self._linear.wrappedValue = Linear(dim, dim * 3, bias: false)
        super.init()
    }

    func callAsFunction(_ vec: MLXArray) -> (shift: MLXArray, scale: MLXArray, gate: MLXArray) {
        let mod = linear(MLXNN.silu(vec)).expandedDimensions(axis: 1)
        let parts = mod.split(parts: 3, axis: -1)
        return (parts[0], parts[1], parts[2])
    }
}

final class Flux3ModulationModes: Module {
    @ModuleInfo(key: "image") var image: Flux3Modulation
    @ModuleInfo(key: "image_cond") var imageCond: Flux3Modulation
    @ModuleInfo(key: "txt") var txt: Flux3Modulation

    init(dim: Int) {
        self._image.wrappedValue = Flux3Modulation(dim: dim)
        self._imageCond.wrappedValue = Flux3Modulation(dim: dim)
        self._txt.wrappedValue = Flux3Modulation(dim: dim)
        super.init()
    }
}

final class Flux3XEmbedders: Module {
    @ModuleInfo(key: "image") var image: Linear
    @ModuleInfo(key: "image_cond") var imageCond: Linear

    init(inChannels: Int, condInChannels: Int, innerDim: Int) {
        self._image.wrappedValue = Linear(inChannels, innerDim, bias: false)
        self._imageCond.wrappedValue = Linear(condInChannels, innerDim, bias: false)
        super.init()
    }
}

final class Flux3ModeBlocks: Module {
    @ModuleInfo(key: "image") var image: [Flux3Block]
    @ModuleInfo(key: "image_cond") var imageCond: [Flux3Block]

    init(count: Int, dim: Int, heads: Int, headDim: Int, mlpRatio: Float) {
        self._image.wrappedValue = (0 ..< count).map { _ in
            Flux3Block(dim: dim, heads: heads, headDim: headDim, mlpRatio: mlpRatio)
        }
        self._imageCond.wrappedValue = (0 ..< count).map { _ in
            Flux3Block(dim: dim, heads: heads, headDim: headDim, mlpRatio: mlpRatio)
        }
        super.init()
    }
}

final class Flux3Attention: Module {
    let heads: Int
    let dimHead: Int
    let scale: Float
    @ModuleInfo(key: "to_q") var toQ: Linear
    @ModuleInfo(key: "to_k") var toK: Linear
    @ModuleInfo(key: "to_v") var toV: Linear
    @ModuleInfo(key: "norm_q") var normQ: RMSNorm
    @ModuleInfo(key: "norm_k") var normK: RMSNorm
    @ModuleInfo(key: "to_out") var toOut: Linear

    init(dim: Int, heads: Int, dimHead: Int) {
        self.heads = heads
        self.dimHead = dimHead
        self.scale = 1.0 / Float(dimHead).squareRoot()
        let inner = heads * dimHead
        self._toQ.wrappedValue = Linear(dim, inner, bias: false)
        self._toK.wrappedValue = Linear(dim, inner, bias: false)
        self._toV.wrappedValue = Linear(dim, inner, bias: false)
        self._normQ.wrappedValue = RMSNorm(dimensions: dimHead, eps: 1e-6)
        self._normK.wrappedValue = RMSNorm(dimensions: dimHead, eps: 1e-6)
        self._toOut.wrappedValue = Linear(inner, dim, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let batch = x.dim(0)
        let length = x.dim(1)
        let qRaw = toQ(x).reshaped(batch, length, heads, dimHead).transposed(0, 2, 1, 3)
        let kRaw = toK(x).reshaped(batch, length, heads, dimHead).transposed(0, 2, 1, 3)
        let v = toV(x).reshaped(batch, length, heads, dimHead).transposed(0, 2, 1, 3)
        let qNormed = normQ(qRaw.asType(.float32))
        let kNormed = normK(kRaw.asType(.float32))
        let q = Flux3PosEmbed.applyRoPE(qNormed, cos: cos, sin: sin).asType(v.dtype)
        let k = Flux3PosEmbed.applyRoPE(kNormed, cos: cos, sin: sin).asType(v.dtype)
        let attended = MLXFast.scaledDotProductAttention(
            queries: q, keys: k, values: v, scale: scale, mask: .none
        ).transposed(0, 2, 1, 3).reshaped(batch, length, heads * dimHead)
        return toOut(attended)
    }
}

final class Flux3FeedForward: Module {
    @ModuleInfo(key: "linear_in") var linearIn: Linear
    @ModuleInfo(key: "linear_out") var linearOut: Linear

    init(dim: Int, mlpRatio: Float) {
        let hidden = max(1, Int((Float(dim) * mlpRatio).rounded()))
        self._linearIn.wrappedValue = Linear(dim, hidden * 2, bias: false)
        self._linearOut.wrappedValue = Linear(hidden, dim, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let parts = linearIn(x).split(parts: 2, axis: -1)
        let hidden = MLXNN.silu(parts[0]) * parts[1]
        return linearOut(hidden)
    }
}

package final class Flux3Block: Module {
    let norm: LayerNorm
    @ModuleInfo(key: "attn") var attn: Flux3Attention
    @ModuleInfo(key: "ff") var ff: Flux3FeedForward

    init(dim: Int, heads: Int, headDim: Int, mlpRatio: Float) {
        self.norm = LayerNorm(dimensions: dim, eps: 1e-6, affine: false)
        self._attn.wrappedValue = Flux3Attention(dim: dim, heads: heads, dimHead: headDim)
        self._ff.wrappedValue = Flux3FeedForward(dim: dim, mlpRatio: mlpRatio)
        super.init()
    }

    func callAsFunction(
        _ x: MLXArray,
        cos: MLXArray,
        sin: MLXArray,
        shift: MLXArray,
        scale: MLXArray,
        gate: MLXArray
    ) -> MLXArray {
        let normed = norm(x.asType(.float32)).asType(x.dtype)
        let xMod = (1.0 + scale) * normed + shift
        let delta = attn(xMod, cos: cos, sin: sin) + ff(xMod)
        return x + gate * delta
    }
}

final class Flux3NormOut: Module {
    let norm: LayerNorm
    @ModuleInfo(key: "linear") var linear: Linear

    init(dim: Int) {
        self.norm = LayerNorm(dimensions: dim, eps: 1e-6, affine: false)
        self._linear.wrappedValue = Linear(dim, dim * 2, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, conditioning: MLXArray) -> MLXArray {
        let emb = linear(MLXNN.silu(conditioning)).expandedDimensions(axis: 1)
        let parts = emb.split(parts: 2, axis: -1)
        let normed = norm(x.asType(.float32)).asType(x.dtype)
        return normed * (1.0 + parts[0]) + parts[1]
    }
}
