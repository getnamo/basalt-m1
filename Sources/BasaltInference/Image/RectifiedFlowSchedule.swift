import Foundation
import MLX

package enum RectifiedFlowSchedule: Sendable {
    package static func zImageSigmas(steps: Int, shift: Float = 3.0) -> [Float] {
        let count = max(1, steps)
        let effectiveShift = shift.isFinite && shift > 0 ? shift : 1.0
        var sigmas: [Float] = []
        sigmas.reserveCapacity(count + 1)
        for idx in 0 ..< count {
            let linearT = Float(count - idx) / Float(count)
            let shifted = applyLinearShift(t: linearT, shift: effectiveShift)
            sigmas.append(shifted)
        }
        sigmas.append(0.0)
        return sigmas
    }

    package static func fluxMu(
        imageSeqLen: Int,
        baseSeqLen: Int = 256,
        maxSeqLen: Int = 4_096,
        baseShift: Float = 0.5,
        maxShift: Float = 1.15
    ) -> Float {
        let span = max(1, maxSeqLen - baseSeqLen)
        let slope = (maxShift - baseShift) / Float(span)
        let intercept = baseShift - slope * Float(baseSeqLen)
        let raw = Float(max(1, imageSeqLen)) * slope + intercept
        return max(0.0, raw)
    }

    package static func fluxSigmas(
        steps: Int,
        imageSeqLen: Int,
        baseShift: Float = 0.5,
        maxShift: Float = 1.15
    ) -> [Float] {
        let count = max(1, steps)
        let mu = fluxMu(
            imageSeqLen: imageSeqLen,
            baseShift: baseShift,
            maxShift: maxShift
        )
        var sigmas: [Float] = []
        sigmas.reserveCapacity(count + 1)
        for idx in 0 ..< count {
            let linearT = Float(count - idx) / Float(count)
            let shifted = applyExponentialTimeShift(t: linearT, mu: mu)
            sigmas.append(shifted)
        }
        sigmas.append(0.0)
        return sigmas
    }

    package static func eulerStep(
        latent: MLXArray,
        velocity: MLXArray,
        sigma: Float,
        sigmaNext: Float
    ) -> MLXArray {
        let dt = sigmaNext - sigma
        return latent + dt * velocity
    }

    private static func applyLinearShift(t: Float, shift: Float) -> Float {
        if t <= 0 { return 0.0 }
        if t >= 1 { return 1.0 }
        let denom = 1.0 + (shift - 1.0) * t
        guard denom > 0 else { return t }
        return (shift * t) / denom
    }

    private static func applyExponentialTimeShift(t: Float, mu: Float) -> Float {
        if t <= 0 { return 0.0 }
        if t >= 1 { return 1.0 }
        let expMu = exp(mu)
        let ratio = (1.0 / t) - 1.0
        return expMu / (expMu + ratio)
    }

    package static func applySharedVectorBias(_ condVec: MLXArray, sharedVector: [Float]?) -> MLXArray {
        guard let sharedVector, !sharedVector.isEmpty else { return condVec }
        let dim = condVec.dim(-1)
        guard dim > 0 else { return condVec }
        var folded = [Float](repeating: 0, count: dim)
        for (idx, val) in sharedVector.enumerated() where val.isFinite {
            folded[idx % dim] += val
        }
        var normSq = 0.0
        for v in folded { normSq += Double(v) * Double(v) }
        if normSq > 1e-12 {
            let inv = Float(1.0 / normSq.squareRoot())
            for i in folded.indices { folded[i] *= inv }
        }
        return condVec + Float(0.2) * MLXArray(folded, [1, dim]).asType(condVec.dtype)
    }

    package static func scoreConditionedPixels(
        pixels: [Float],
        width: Int,
        height: Int,
        channels: Int,
        condVec: MLXArray
    ) -> Float {
        let vec = condVec.asType(.float32).reshaped(-1)
        eval(vec)
        let target = vec.asArray(Float.self)
        guard !pixels.isEmpty, !target.isEmpty, channels >= 3 else { return 0 }
        let dim = target.count
        var stats = [Float](repeating: 0, count: dim)
        let totalPixels = min(pixels.count / channels, width * height)
        let step = max(1, totalPixels / 256)
        var sampleIdx = 0
        var pixelIdx = 0
        while pixelIdx < totalPixels {
            let base = pixelIdx * channels
            let r = pixels[base]
            let g = pixels[base + 1]
            let b = pixels[base + 2]
            stats[(sampleIdx * 3) % dim] += (0.299 * r + 0.587 * g + 0.114 * b) - 0.5
            stats[(sampleIdx * 3 + 1) % dim] += r - g
            stats[(sampleIdx * 3 + 2) % dim] += 0.5 * (r + g) - b
            sampleIdx += 1
            pixelIdx += step
        }
        var sNorm = 0.0
        var tNorm = 0.0
        var dot = 0.0
        for idx in 0 ..< dim {
            let sv = Double(stats[idx])
            let tv = Double(target[idx])
            if sv.isFinite && tv.isFinite {
                sNorm += sv * sv
                tNorm += tv * tv
                dot += sv * tv
            }
        }
        let denom = (sNorm * tNorm).squareRoot()
        return denom > 1e-12 ? Float(dot / denom) : 0
    }
}
