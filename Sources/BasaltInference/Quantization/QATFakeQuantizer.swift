import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public enum QATFakeQuantizer {
    private static let nvfp4Quant = BaseConfiguration.Quantization(groupSize: 16, bits: 4, mode: .nvfp4)

    public static func fakeQuantize(
        _ weight: MLXArray,
        bits: Int = 4,
        groupSize: Int = 64
    ) -> MLXArray {
        let clampedBits = [2, 3, 4, 8].contains(bits) ? bits : 4
        let wf = weight.asType(.float32)
        let dequant = fakeQuantizeUniform(stopGradient(wf), bits: clampedBits, groupSize: groupSize)
        return (wf + stopGradient(dequant - wf)).asType(weight.dtype)
    }

    public static func fakeQuantize(
        _ weight: MLXArray,
        grid: QATGridSpec,
        preScale: MLXArray? = nil,
        levels: MLXArray? = nil,
        alreadyRotated: Bool = false,
        scaleDType: DType = .float32
    ) -> MLXArray {
        let isMACaQ = grid.kind == .macaqAffine || grid.kind == .macaqMXFP4 || grid.kind == .macaqLearnedLevels
        let workDType: DType = (!isMACaQ && weight.dtype == .bfloat16) ? .bfloat16 : .float32
        let wf = weight.dtype == workDType ? weight : weight.asType(workDType)
        let detached = stopGradient(wf)
        let dequant = quantizeDequantize(
            detached,
            grid: grid,
            preScale: preScale,
            levels: levels,
            alreadyRotated: alreadyRotated,
            scaleDType: scaleDType
        )
        let dq = dequant.dtype == workDType ? dequant : dequant.asType(workDType)
        return (wf + stopGradient(dq - wf)).asType(weight.dtype)
    }

    public static func fakeQuantizeActivation(_ x: MLXArray, mode: QATActivationMode) -> MLXArray {
        switch mode {
        case .w4a16:
            return x
        case .w4a8:
            guard x.ndim >= 1, x.size > 0, x.dim(-1).isMultiple(of: 32) else { return x }
            let xf = x.asType(.float32)
            let dq = fp8E4M3Block32(stopGradient(xf))
            return (xf + stopGradient(dq - xf)).asType(x.dtype)
        case .w4a4:
            guard x.ndim >= 1, x.size > 0, x.dim(-1).isMultiple(of: 32) else { return x }
            let xf = x.asType(.float32)
            let flat = stopGradient(xf).reshaped(-1, xf.dim(-1))
            let (wq, scales, _) = MLX.quantized(flat, groupSize: 32, bits: 4, mode: .mxfp4)
            let dq = dequantized(wq, scales: scales, biases: nil, groupSize: 32, bits: 4, mode: .mxfp4, dtype: .float32)
                .reshaped(xf.shape)
            return (xf + stopGradient(dq - xf)).asType(x.dtype)
        }
    }

    public static func quantizationSQNRdB(original: MLXArray, quantized: MLXArray) -> Float {
        let orig = original.asType(.float32)
        let diff = orig - quantized.asType(.float32)
        let sig = mean(orig * orig)
        let noise = mean(diff * diff)
        eval(sig, noise)
        let s = sig.item(Float.self)
        let n = max(noise.item(Float.self), Float(1e-12))
        guard s.isFinite, s > 0 else { return 0.0 }
        return 10.0 * Foundation::log10(s / n)
    }

    public static func qatStep(
        weight: MLXArray,
        input: MLXArray,
        target: MLXArray,
        bits: Int = 4,
        groupSize: Int = 64,
        learningRate: Float = 1e-3
    ) -> (updatedWeight: MLXArray, loss: Float) {
        let grid = QATGridSpec(kind: .affine, bits: bits, groupSize: groupSize)
        return qatStep(weight: weight, input: input, target: target, grid: grid, learningRate: learningRate)
    }

    public static func qatStep(
        weight: MLXArray,
        input: MLXArray,
        target: MLXArray,
        grid: QATGridSpec,
        learningRate: Float = 1e-3
    ) -> (updatedWeight: MLXArray, loss: Float) {
        let xF = input.asType(.float32)
        let yF = target.asType(.float32)
        let lossAndGrad = valueAndGrad { (arrays: [MLXArray]) -> [MLXArray] in
            let wHat = fakeQuantize(arrays[0], grid: grid)
            let pred = matmul(xF, wHat.transposed())
            let err = pred - yF
            return [mean(err * err)]
        }
        let (losses, grads) = lossAndGrad([weight.asType(.float32)])
        let updated = (weight.asType(.float32) - MLXArray(learningRate) * grads[0]).asType(weight.dtype)
        eval(losses[0], updated)
        return (updated, losses[0].item(Float.self))
    }
}

extension QATFakeQuantizer {
    private static func quantizeDequantize(
        _ w: MLXArray,
        grid: QATGridSpec,
        preScale: MLXArray?,
        levels: MLXArray?,
        alreadyRotated: Bool,
        scaleDType: DType
    ) -> MLXArray {
        switch grid.kind {
        case .affine:
            return quantizeDequantizeAffine(w, bits: grid.bits, groupSize: grid.groupSize, scaleDType: scaleDType)
        case .mxfp4:
            return quantizeDequantizeMXFP4(w)
        case .nvfp4:
            return quantizeDequantizeNVFP4(w)
        case .nf4:
            return quantizeDequantizeNF4(w, groupSize: grid.groupSize)
        case .macaqAffine, .macaqMXFP4, .macaqLearnedLevels:
            return quantizeDequantizeMACaQ(
                w, grid: grid, preScale: preScale, levels: levels, alreadyRotated: alreadyRotated, scaleDType: scaleDType)
        }
    }

    private static func quantizeDequantizeAffine(
        _ w: MLXArray,
        bits: Int,
        groupSize: Int,
        scaleDType: DType = .float32
    ) -> MLXArray {
        if w.ndim >= 2, w.dim(-1).isMultiple(of: groupSize), [2, 3, 4, 6, 8].contains(bits) {
            let src = scaleDType.isFloatingPoint ? w.asType(scaleDType) : w
            let outDT: DType = w.dtype == .bfloat16 ? .bfloat16 : .float32
            let (wq, scales, biases) = MLX.quantized(src, groupSize: groupSize, bits: bits, mode: .affine)
            return dequantized(wq, scales: scales, biases: biases, groupSize: groupSize, bits: bits, mode: .affine, dtype: outDT)
        }
        return fakeQuantizeUniform(w, bits: bits, groupSize: groupSize)
    }

    private static func quantizeDequantizeMXFP4(_ w: MLXArray) -> MLXArray {
        guard w.ndim >= 2, w.dim(-1).isMultiple(of: 32) else {
            return fakeQuantizeUniform(w, bits: 4, groupSize: 32)
        }
        let outDT: DType = w.dtype == .bfloat16 ? .bfloat16 : .float32
        let (wq, scales, _) = MLX.quantized(w, groupSize: 32, bits: 4, mode: .mxfp4)
        return dequantized(wq, scales: scales, biases: nil, groupSize: 32, bits: 4, mode: .mxfp4, dtype: outDT)
    }

    private static func quantizeDequantizeNVFP4(_ w: MLXArray) -> MLXArray {
        guard w.ndim >= 2, w.dim(-1).isMultiple(of: 16) else {
            return fakeQuantizeUniform(w, bits: 4, groupSize: 16)
        }
        let outDT: DType = w.dtype == .bfloat16 ? .bfloat16 : .float32
        let (wq, scales, global) = WeightConverter.quantizedNVFP4(w)
        return UniversalSourceReader.dequantizeWithGlobalScale(
            wq, scales: scales, biases: nil, globalScale: global, quantization: nvfp4Quant, dtype: outDT)
    }

    private static func quantizeDequantizeNF4(_ w: MLXArray, groupSize: Int) -> MLXArray {
        guard w.ndim >= 2, w.dim(-1).isMultiple(of: groupSize), NF4Metal.groupSizes.contains(groupSize) else {
            return fakeQuantizeUniform(w, bits: 4, groupSize: groupSize)
        }
        let outDT: DType = w.dtype == .bfloat16 ? .bfloat16 : .float32
        let (wq, scales) = NF4Metal.quantized(w, groupSize: groupSize)
        return NF4Metal.dequantized(wq, scales: scales, groupSize: groupSize, dtype: outDT)
    }

    private static func quantizeDequantizeMACaQ(
        _ w: MLXArray,
        grid: QATGridSpec,
        preScale: MLXArray?,
        levels: MLXArray?,
        alreadyRotated: Bool,
        scaleDType: DType = .float32
    ) -> MLXArray {
        let block = grid.hadamardBlock ?? 64
        guard w.ndim >= 2, w.dim(-1).isMultiple(of: max(block, grid.groupSize)) else {
            return quantizeDequantizeAffine(w, bits: grid.bits, groupSize: grid.groupSize)
        }
        let invScale = preScale.map { MLXArray(Float(1.0)) / clip($0.asType(.float32), min: Float(1e-4), max: Float(1e4)) }
        let wRot: MLXArray = if alreadyRotated {
            w
        } else {
            MACaQFusedKernels.differentiableBlockHadamard(
                w, scaleVector: invScale ?? MLXArray.ones([w.dim(-1)], dtype: .float32), blockSize: block)
        }
        let qRot: MLXArray
        switch grid.kind {
        case .macaqMXFP4:
            qRot = quantizeDequantizeMXFP4(wRot)
        case .macaqLearnedLevels:
            let table = levels ?? LearnedLevelsMetal.fitLevels(wRot, groupSize: grid.groupSize)
            let packed = LearnedLevelsMetal.quantized(wRot, levels: table, groupSize: grid.groupSize)
            qRot = LearnedLevelsMetal.dequantized(packed, dtype: .float32)
        default:
            qRot = quantizeDequantizeAffine(wRot, bits: grid.bits, groupSize: grid.groupSize, scaleDType: scaleDType)
        }
        if alreadyRotated { return qRot }
        let fwdScale = preScale.map { clip($0.asType(.float32), min: Float(1e-4), max: Float(1e4)) }
            ?? MLXArray.ones([w.dim(-1)], dtype: .float32)
        let unrotated = MACaQFusedKernels.differentiableBlockHadamard(
            qRot, scaleVector: MLXArray.ones([w.dim(-1)], dtype: .float32), blockSize: block)
        return unrotated * fwdScale
    }

    private static func fakeQuantizeUniform(_ wf: MLXArray, bits: Int, groupSize: Int) -> MLXArray {
        let cols = max(1, wf.dim(-1))
        let effectiveGroup = (groupSize > 0 && cols.isMultiple(of: groupSize)) ? groupSize : cols
        let origShape = wf.shape
        let groups = cols / max(1, effectiveGroup)
        let reshaped = wf.reshaped([-1, groups, effectiveGroup])
        let minVal = reshaped.min(axis: -1, keepDims: true)
        let maxVal = reshaped.max(axis: -1, keepDims: true)
        let levels = Float((1 << bits) - 1)
        let span = maximum(maxVal - minVal, MLXArray(Float(1e-7)))
        let scale = span / MLXArray(levels)
        let codes = clip(round((reshaped - minVal) / scale), min: Float(0.0), max: levels)
        return (codes * scale + minVal).reshaped(origShape)
    }

    private static func fp8E4M3Block32(_ xf: MLXArray) -> MLXArray {
        let origShape = xf.shape
        let cols = xf.dim(-1)
        let blocks = cols / 32
        let grouped = xf.reshaped([-1, blocks, 32])
        let maxAbs = abs(grouped).max(axis: -1, keepDims: true)
        let scale = maximum(maxAbs / Float(448.0), Float(1e-12))
        let sv = clip(grouped / scale, min: Float(-448.0), max: Float(448.0))
        let a = abs(sv)
        let expVal = clip(floor(log2(maximum(a, Float(1e-12)))), min: Float(-6.0), max: Float(8.0))
        let step = pow(MLXArray(Float(2.0)), expVal - Float(3.0))
        let q = round(a / step) * step
        let qClamped = which(a .<= Float(0.0009765625), Float(0.0), minimum(q, Float(448.0)))
        let sgn = which(sv .< Float(0.0), Float(-1.0), Float(1.0))
        let out = which(maxAbs .> Float(0.0), sgn * qClamped * scale, Float(0.0))
        return out.reshaped(origShape)
    }
}

package enum QADLossMath {
    package static func loss(
        _ model: any LanguageModel,
        inputs: MLXArray,
        ids: MLXArray,
        tLogp: MLXArray,
        kind: QADLossKind
    ) -> MLXArray {
        let logits = model(LMInput.Text(tokens: inputs), cache: nil, state: nil).logits[0].asType(.float32)
        return lossFromLogits(logits, ids: ids, tLogp: tLogp, kind: kind)
    }

    package static func lossFromLogits(
        _ logits: MLXArray,
        ids: MLXArray,
        tLogp: MLXArray,
        kind: QADLossKind
    ) -> MLXArray {
        let lse = logSumExp(logits, axis: -1, keepDims: true)
        let sTop = takeAlong(logits, ids, axis: -1) - lse
        let forward = forwardKL(sTop: sTop, tLogp: tLogp)
        switch kind {
        case .forwardKL:
            return forward
        case .reverseKL:
            return reverseKL(sTop: sTop, tLogp: tLogp)
        case .jsd:
            return Float(0.5) * (forward + reverseKL(sTop: sTop, tLogp: tLogp))
        }
    }

    package static func meanLoss(
        _ model: any LanguageModel,
        batches: [PVTeacherBatch],
        kind: QADLossKind
    ) -> Float {
        guard !batches.isEmpty else { return 0 }
        let root = model as Module
        root.train(false)
        root.invalidateCompiledTraces()
        var total: Float = 0
        for batch in batches {
            let inputs = MLXArray(batch.tokens)[.newAxis]
            let ids = MLXArray(batch.topIDs).reshaped(batch.seqLen, batch.topK)
            let tLogp = MLXArray(batch.topLogprobs).reshaped(batch.seqLen, batch.topK)
            let l = loss(model, inputs: inputs, ids: ids, tLogp: tLogp, kind: kind)
            eval(l)
            total += l.item(Float.self)
        }
        return total / Float(batches.count)
    }

    private static func forwardKL(sTop: MLXArray, tLogp: MLXArray) -> MLXArray {
        let pTop = exp(tLogp)
        let pTail = maximum(Float(0), Float(1) - pTop.sum(axis: -1))
        let qTail = maximum(Float(1e-7), Float(1) - exp(sTop).sum(axis: -1))
        let topKL = (pTop * (tLogp - sTop)).sum(axis: -1)
        let tailKL = which(pTail .> Float(1e-7), pTail * (log(maximum(pTail, Float(1e-7))) - log(qTail)), Float(0))
        return (topKL + tailKL).mean()
    }

    private static func reverseKL(sTop: MLXArray, tLogp: MLXArray) -> MLXArray {
        let sNorm = sTop - logSumExp(sTop, axis: -1, keepDims: true)
        let tNorm = tLogp - logSumExp(tLogp, axis: -1, keepDims: true)
        let qNorm = exp(sNorm)
        return (qNorm * (sNorm - tNorm)).sum(axis: -1).mean()
    }
}
