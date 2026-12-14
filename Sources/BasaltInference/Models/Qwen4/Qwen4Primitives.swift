import Foundation
import MLX
import MLXNN

package final class Qwen4RMSNorm: Module, UnaryLayer {
    @ParameterInfo(key: "weight") var weight: MLXArray
    let eps: Float
    let groupSize: Int?

    package init(dimensions: Int, groupSize: Int? = nil, eps: Float = 1e-6) {
        self.eps = eps
        self.groupSize = groupSize
        self._weight.wrappedValue = MLXArray.zeros([dimensions])
        super.init()
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        Qwen4FusedOps.rmsNormGPU(x, weight: weight, groupSize: groupSize, eps: eps) ?? referenceForward(x)
    }

    package func referenceForward(_ x: MLXArray) -> MLXArray {
        var fp = x.asType(.float32)
        if let groupSize {
            let prefix = Array(fp.shape.dropLast())
            let groups = fp.dim(-1) / groupSize
            fp = fp.reshaped(prefix + [groups, groupSize])
            let inv = rsqrt((fp * fp).mean(axis: -1, keepDims: true) + eps)
            fp = (fp * inv).reshaped(x.shape)
        } else {
            let inv = rsqrt((fp * fp).mean(axis: -1, keepDims: true) + eps)
            fp = fp * inv
        }
        let scaled = fp * (1.0 + weight.asType(.float32))
        return scaled.asType(x.dtype)
    }
}

package final class Qwen4RMSNormGated: Module {
    @ParameterInfo(key: "weight") var weight: MLXArray
    let eps: Float
    let useSigmoid: Bool

    package init(dimensions: Int, eps: Float = 1e-6, activation: String = "silu") {
        self.eps = eps
        self.useSigmoid = activation == "sigmoid"
        self._weight.wrappedValue = MLXArray.ones([dimensions])
        super.init()
    }

    package func callAsFunction(_ x: MLXArray, gate: MLXArray) -> MLXArray {
        Qwen4FusedOps.rmsNormGatedGPU(x, gate: gate, weight: weight, eps: eps, useSigmoid: useSigmoid)
            ?? referenceForward(x, gate: gate)
    }

    package func referenceForward(_ x: MLXArray, gate: MLXArray) -> MLXArray {
        let fp = x.asType(.float32)
        let inv = rsqrt((fp * fp).mean(axis: -1, keepDims: true) + eps)
        let normed = (fp * inv).asType(x.dtype) * weight
        let gateFP = gate.asType(.float32)
        let activated = useSigmoid ? sigmoid(gateFP) : silu(gateFP)
        return (normed.asType(.float32) * activated).asType(x.dtype)
    }
}

package final class Qwen4GatedResidual: Module {
    let hcCount: Int
    let hiddenSize: Int

    @ModuleInfo(key: "hc_norm") var hcNorm: Qwen4RMSNorm
    @ModuleInfo(key: "input_mix_weight_down") var inputMixWeightDown: Linear
    @ModuleInfo(key: "input_mix_weight_up") var inputMixWeightUp: Linear
    @ModuleInfo(key: "block_inject_weight") var blockInjectWeight: Linear?

    package init(_ config: Qwen4Configuration, useCombine: Bool = true) {
        self.hcCount = config.hcCount
        self.hiddenSize = config.hiddenSize
        let hcHidden = hcCount * hiddenSize
        self._hcNorm.wrappedValue = Qwen4RMSNorm(
            dimensions: hcHidden,
            groupSize: hiddenSize,
            eps: config.rmsNormEps
        )
        self._inputMixWeightDown.wrappedValue = Linear(hcHidden, config.hcLowrank, bias: false)
        self._inputMixWeightUp.wrappedValue = Linear(config.hcLowrank, hcHidden, bias: false)
        if useCombine {
            self._blockInjectWeight.wrappedValue = Linear(hcHidden, hcCount, bias: false)
        }
        super.init()
    }

    package func mix(_ hyperInput: MLXArray) -> (mixed: MLXArray, injectionWeights: MLXArray?) {
        if Qwen4DecodeMetal.enabled, let result = decodeMix(hyperInput) { return result }
        let b = hyperInput.dim(0)
        let s = hyperInput.dim(1)
        let normed = hcNorm(hyperInput)
        let scale = 1.0 / Float(hcCount)
        let downIn = inputMixWeightDown(normed)
        let down = Qwen4FusedOps.siluScaleGPU(downIn, scale: scale) ?? silu(downIn * scale)
        let upRaw = inputMixWeightUp(down)
        let mixed = Qwen4FusedOps.hcMixReduceGPU(upRaw: upRaw, normed: normed, hcCount: hcCount, hiddenSize: hiddenSize)
            ?? (sigmoid(upRaw).reshaped(b, s, hcCount, hiddenSize) * normed.reshaped(b, s, hcCount, hiddenSize)).mean(axis: -2)
        let injection = blockInjectWeight.map {
            let injIn = $0(normed)
            return Qwen4FusedOps.scaledTwoSigmoidGPU(injIn, scale: scale) ?? (2.0 * sigmoid(injIn * scale))
        }
        return (mixed, injection)
    }

    package static func combine(
        hyperInput: MLXArray,
        sublayerOutput: MLXArray,
        injectionWeights: MLXArray
    ) -> MLXArray {
        if let fused = Qwen4FusedOps.hcCombineGPU(
            hyperInput: hyperInput, sublayerOutput: sublayerOutput, injectionWeights: injectionWeights
        ) {
            return fused
        }
        let b = sublayerOutput.dim(0)
        let s = sublayerOutput.dim(1)
        let n = injectionWeights.dim(2)
        let h = sublayerOutput.dim(2)
        let injected = sublayerOutput.expandedDimensions(axis: -2) * injectionWeights.expandedDimensions(axis: -1)
        return hyperInput + injected.reshaped(b, s, n * h)
    }
}

package final class Qwen4MLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    package init(hiddenSize: Int, intermediateSize: Int) {
        self._gateProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: false)
        self._upProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: false)
        self._downProj.wrappedValue = Linear(intermediateSize, hiddenSize, bias: false)
        super.init()
    }

    package convenience init(_ config: Qwen4Configuration) {
        self.init(hiddenSize: config.hiddenSize, intermediateSize: config.intermediateSize)
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(silu(gateProj(x)) * upProj(x))
    }
}

package struct Qwen4RotaryEmbedding: Sendable {
    let rotaryDim: Int
    let base: Float
    let mropeSection: [Int]
    let mropeInterleaved: Bool
    private let invFreqValues: [Float]

    package init(_ config: Qwen4Configuration) {
        self.rotaryDim = config.rotaryDim
        self.base = config.ropeParameters.ropeTheta
        self.mropeSection = config.ropeParameters.mropeSection
        self.mropeInterleaved = config.ropeParameters.mropeInterleaved
        let dim = Float(rotaryDim)
        let theta = Double(config.ropeParameters.ropeTheta)
        self.invFreqValues = stride(from: 0, to: rotaryDim, by: 2).map { i in
            Float(1.0 / pow(theta, Double(i) / Double(dim)))
        }
    }

    package func cosSin(positions: MLXArray, dtype: DType) -> (cos: MLXArray, sin: MLXArray) {
        let invFreq = MLXArray(invFreqValues)
        if positions.ndim <= 2 {
            let pos2 = positions.ndim == 1 ? positions.reshaped(1, positions.dim(0)) : positions
            let freqs = pos2.expandedDimensions(axis: -1).asType(.float32) * invFreq
            let cosFlat = MLX.cos(freqs)
            let sinFlat = MLX.sin(freqs)
            return (
                concatenated([cosFlat, cosFlat], axis: -1).asType(dtype),
                concatenated([sinFlat, sinFlat], axis: -1).asType(dtype)
            )
        }
        let pos3 = normalizePositions(positions)
        let freqs = pos3.expandedDimensions(axis: -1).asType(.float32) * invFreq
        let cosVal = recompose(MLX.cos(freqs))
        let sinVal = recompose(MLX.sin(freqs))
        return (cosVal.asType(dtype), sinVal.asType(dtype))
    }

    package static func apply(to x: MLXArray, cos: MLXArray, sin: MLXArray, unsqueezeAxis: Int) -> MLXArray {
        let c = cos.expandedDimensions(axis: unsqueezeAxis)
        let s = sin.expandedDimensions(axis: unsqueezeAxis)
        let dim = c.dim(-1)
        let xRope = x[.ellipsis, ..<dim]
        let rotated = (xRope * c) + (rotateHalf(xRope) * s)
        if dim >= x.dim(-1) {
            return rotated
        }
        return concatenated([rotated, x[.ellipsis, dim...]], axis: -1)
    }

    package static func rotateHalf(_ x: MLXArray) -> MLXArray {
        let half = x.dim(-1) / 2
        return concatenated([-x[.ellipsis, half...], x[.ellipsis, ..<half]], axis: -1)
    }

    private func normalizePositions(_ positions: MLXArray) -> MLXArray {
        if positions.ndim == 1 {
            return broadcast(positions.reshaped(1, 1, positions.dim(0)), to: [3, 1, positions.dim(0)])
        }
        if positions.ndim == 2 {
            return broadcast(positions.expandedDimensions(axis: 0), to: [3, positions.dim(0), positions.dim(1)])
        }
        if positions.dim(0) == 1 {
            return broadcast(positions, to: [3, positions.dim(1), positions.dim(2)])
        }
        return positions
    }

    private func recompose(_ gridFreqs: MLXArray) -> MLXArray {
        let tFreq = gridFreqs[0]
        let hFreq = gridFreqs[1]
        let wFreq = gridFreqs[2]
        let halfDim = tFreq.dim(-1)
        guard mropeSection.count >= 3, mropeInterleaved else {
            return concatenated([tFreq, tFreq], axis: -1)
        }
        let hLen = min(mropeSection[1] * 3, halfDim)
        let wLen = min(mropeSection[2] * 3, halfDim)
        var cols: [MLXArray] = []
        cols.reserveCapacity(halfDim)
        for i in 0 ..< halfDim {
            let source: MLXArray
            if i < hLen && i % 3 == 1 {
                source = hFreq[.ellipsis, i ..< (i + 1)]
            } else if i < wLen && i % 3 == 2 {
                source = wFreq[.ellipsis, i ..< (i + 1)]
            } else {
                source = tFreq[.ellipsis, i ..< (i + 1)]
            }
            cols.append(source)
        }
        let merged = cols.count == 1 ? cols[0] : concatenated(cols, axis: -1)
        return concatenated([merged, merged], axis: -1)
    }
}
