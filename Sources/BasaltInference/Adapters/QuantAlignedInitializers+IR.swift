import BasaltCore
import Foundation
import MLX
import MLXLMCommon

public enum IRQLoRAInitializer: Sendable {
    public static func elasticQuantize(
        weight: MLXArray,
        format: QuantAlignedTargetFormat,
        config: IRQLoRAConfig = IRQLoRAConfig(),
        dtype: DType = .bfloat16,
        directGlobalScale: Bool = false
    ) throws(BasaltError) -> QuantizedTensorPack {
        try config.validate(prefix: "ir_qlora")
        guard weight.ndim == 2 else {
            throw .invalidRequestStructure(details: "ir_qlora: expected 2D weight matrix, got \(weight.shape)")
        }
        let w = weight.asType(.float32)
        guard w.dim(1).isMultiple(of: format.groupSize) else {
            throw .invalidRequestStructure(details: "ir_qlora: inputDim \(w.dim(1)) must be divisible by groupSize \(format.groupSize)")
        }
        switch format {
        case .nf4(let groupSize):
            return elasticNF4(w, groupSize: groupSize, config: config)
        case .affine(let bits, let groupSize):
            return elasticAffine(w, bits: bits, groupSize: groupSize, config: config, dtype: dtype)
        case .mxfp4, .nvfp4:
            return elasticMicroscaled(w, format: format, config: config, dtype: dtype, directGlobalScale: directGlobalScale)
        }
    }

    public static func codeEntropy(codes: MLXArray, numBins: Int) -> MLXArray {
        let clampedBins = max(2, min(16, numBins))
        var entropy = MLXArray.zeros(Array(codes.shape.dropLast()), dtype: .float32)
        for bin in 0 ..< clampedBins {
            let p = mean((codes .== UInt32(bin)).asType(.float32), axis: -1)
            let logP = log2(maximum(p, MLXArray(Float(1e-12))))
            entropy = entropy - which(p .> Float(0), p * logP, Float(0))
        }
        return entropy
    }

    private static func elasticNF4(
        _ w: MLXArray,
        groupSize: Int,
        config: IRQLoRAConfig
    ) -> QuantizedTensorPack {
        let (outDims, inDims) = (w.dim(0), w.dim(1))
        let groups = inDims / groupSize
        let wGroups = w.reshaped([outDims, groups, groupSize])
        let rtnScale = minimum(abs(wGroups).max(axis: -1, keepDims: true), Float(Float16.greatestFiniteMagnitude))
        let alphas: [Float] = [1.0, 0.90, 0.95, 1.05, 1.10]
        let shifts = MLXArray((0 ..< 8).map { UInt32(1) << UInt32(4 * $0) })
        let wordsPerGroup = groupSize / 8
        var bestCodes: MLXArray?
        var bestScales: MLXArray?
        var rtnMSE: MLXArray?
        var bestScore: MLXArray?
        var bestMSE: MLXArray?

        for (idx, alpha) in alphas.enumerated() {
            let s16 = minimum(rtnScale * alpha, Float(Float16.greatestFiniteMagnitude)).asType(.float16)
            let s32 = s16.asType(.float32)
            let norm = wGroups / which(s32 .> 0, s32, Float(1))
            var codes = MLXArray.zeros(norm.shape, dtype: .uint32)
            for mid in NF4Metal.midpoints {
                codes = codes + (norm .> mid).asType(.uint32)
            }
            let recon = MLXArray(NF4Metal.codebook).take(codes.asType(.int32)) * s32
            let mse = mean(square(wGroups - recon), axis: -1)
            let entropy = codeEntropy(codes: codes, numBins: 16)
            let packed = (codes.reshaped([outDims, groups, wordsPerGroup, 8]) * shifts).sum(axis: -1).asType(.uint32)
            let score = entropy * config.entropyWeight - mse * Float(1e-4)
            if idx == 0 {
                rtnMSE = mse
                bestCodes = packed
                bestScales = s16.reshaped([outDims, groups])
                bestScore = score
                bestMSE = mse
            } else if let ref = rtnMSE, let prevScore = bestScore, let prevMSE = bestMSE,
                      let prevCodes = bestCodes, let prevScales = bestScales {
                let valid = (mse .<= (ref * config.distortionCap + Float(1e-12)))
                let better = valid .&& ((score .> prevScore) .|| ((abs(score - prevScore) .< Float(1e-6)) .&& (mse .< prevMSE)))
                bestCodes = which(better.expandedDimensions(axis: -1), packed, prevCodes)
                bestScales = which(better, s16.reshaped([outDims, groups]), prevScales)
                bestScore = which(better, score, prevScore)
                bestMSE = which(better, mse, prevMSE)
            }
        }
        let finalWQ = bestCodes!.reshaped([outDims, inDims / 8])
        let finalScales = bestScales!
        eval(finalWQ, finalScales)
        return QuantizedTensorPack(wq: finalWQ, scales: finalScales, biases: nil, globalScale: nil, format: .nf4(groupSize: groupSize), directGlobalScale: false)
    }

    private static func elasticAffine(
        _ w: MLXArray,
        bits: Int,
        groupSize: Int,
        config: IRQLoRAConfig,
        dtype: DType
    ) -> QuantizedTensorPack {
        let (outDims, inDims) = (w.dim(0), w.dim(1))
        let groups = inDims / groupSize
        let wordsPerGroup = (groupSize * bits) / 32
        let wGroups = w.reshaped([outDims, groups, groupSize])
        let wMin = wGroups.min(axis: -1, keepDims: true)
        let wMax = wGroups.max(axis: -1, keepDims: true)
        let center0 = Float(0.5) * (wMin + wMax)
        let halfSpan = Float(0.5) * (wMax - wMin)
        let mu = mean(wGroups, axis: -1, keepDims: true)
        let candidates: [(clip: Float, shift: Float)] = [
            (1.0, 0.0), (0.98, 0.0), (0.94, 0.0), (0.90, 0.0),
            (0.98, 0.5), (0.94, 0.5), (0.90, 0.5),
        ]
        var best = ElasticSearchState()
        let binCount = min(16, 1 << bits)
        let binShift = max(0, bits - 4)
        for (idx, cand) in candidates.enumerated() {
            let tau = center0 + cand.shift * (mu - center0)
            let lo = maximum(wMin, tau - cand.clip * halfSpan)
            let hi = minimum(wMax, tau + cand.clip * halfSpan)
            let clipped = clip(wGroups, min: lo, max: hi).reshaped([outDims, inDims]).asType(dtype)
            let (wq, scales, biasesOpt) = MLX.quantized(clipped, groupSize: groupSize, bits: bits, mode: .affine)
            guard let biases = biasesOpt else { continue }
            let deq = dequantized(wq, scales: scales, biases: biases, groupSize: groupSize, bits: bits, mode: .affine, dtype: .float32)
            let deqGroups = deq.reshaped([outDims, groups, groupSize])
            let mse = mean(square(wGroups - deqGroups), axis: -1)
            let sSafe = which(scales.asType(.float32) .> Float(1e-12), scales.asType(.float32), Float(1))
            let rawCodes = round((deqGroups - biases.asType(.float32).expandedDimensions(axis: -1)) / sSafe.expandedDimensions(axis: -1))
            let clamped = clip(rawCodes, min: Float(0), max: Float((1 << bits) - 1)).asType(.uint32)
            let entropy = codeEntropy(codes: binShift > 0 ? (clamped >> UInt32(binShift)) : clamped, numBins: binCount)
            best.update(
                isBase: idx == 0,
                wqGrouped: wq.reshaped([outDims, groups, wordsPerGroup]),
                scales: scales,
                biases: biases,
                metrics: ElasticMetrics(mse: mse, score: entropy * config.entropyWeight - mse * Float(1e-4), distortionCap: config.distortionCap)
            )
        }
        let finalWQ = best.wq!.reshaped([outDims, (inDims * bits) / 32])
        eval(finalWQ, best.scales!, best.biases!)
        return QuantizedTensorPack(wq: finalWQ, scales: best.scales!, biases: best.biases!, globalScale: nil, format: .affine(bits: bits, groupSize: groupSize), directGlobalScale: false)
    }

    private struct ElasticMetrics {
        let mse: MLXArray
        let score: MLXArray
        let distortionCap: Float
    }

    private struct ElasticSearchState {
        var wq: MLXArray?
        var scales: MLXArray?
        var biases: MLXArray?
        var rtnMSE: MLXArray?
        var score: MLXArray?

        mutating func update(
            isBase: Bool,
            wqGrouped: MLXArray,
            scales nextScales: MLXArray,
            biases nextBiases: MLXArray?,
            metrics: ElasticMetrics
        ) {
            if isBase {
                rtnMSE = metrics.mse
                wq = wqGrouped
                scales = nextScales
                biases = nextBiases
                score = metrics.score
                return
            }
            guard let ref = rtnMSE, let prevScore = score, let prevWQ = wq, let prevS = scales else { return }
            let better = (metrics.mse .<= (ref * metrics.distortionCap + Float(1e-12))) .&& (metrics.score .> prevScore)
            wq = which(better.expandedDimensions(axis: -1), wqGrouped, prevWQ)
            scales = which(better, nextScales, prevS)
            if let nextBiases, let prevB = biases {
                biases = which(better, nextBiases, prevB)
            }
            score = which(better, metrics.score, prevScore)
        }
    }
}

extension IRQLoRAInitializer {
    private static func elasticMicroscaled(
        _ w: MLXArray,
        format: QuantAlignedTargetFormat,
        config: IRQLoRAConfig,
        dtype: DType,
        directGlobalScale: Bool
    ) -> QuantizedTensorPack {
        let groupSize = format.groupSize
        let (outDims, inDims) = (w.dim(0), w.dim(1))
        let groups = inDims / groupSize
        let wGroups = w.reshaped([outDims, groups, groupSize])
        let wMin = wGroups.min(axis: -1, keepDims: true)
        let wMax = wGroups.max(axis: -1, keepDims: true)
        let center0 = Float(0.5) * (wMin + wMax)
        let halfSpan = Float(0.5) * (wMax - wMin)
        let shifts = MLXArray((0 ..< 8).map { UInt32(4 * $0) })
        let basePack = QuantAlignedQuantizer.quantize(w, format: format, dtype: dtype, directGlobalScale: directGlobalScale)
        var best = ElasticSearchState()
        for (idx, clipFrac) in [Float(1.0), 0.96, 0.92].enumerated() {
            let clipped = clip(wGroups, min: center0 - clipFrac * halfSpan, max: center0 + clipFrac * halfSpan).reshaped([outDims, inDims])
            let pair = microscaledCandidate(clipped, idx: idx, basePack: basePack, dtype: dtype, directGlobalScale: directGlobalScale)
            let pack = QuantizedTensorPack(wq: pair.wq, scales: pair.scales, biases: nil, globalScale: basePack.globalScale, format: format, directGlobalScale: directGlobalScale)
            let mse = mean(square(wGroups - pack.dequantizeToFloat32().reshaped([outDims, groups, groupSize])), axis: -1)
            let wqGrouped = pair.wq.reshaped([outDims, groups, (groupSize * 4) / 32])
            let codes = ((wqGrouped.expandedDimensions(axis: -1) >> shifts) & UInt32(15)).reshaped([outDims, groups, groupSize])
            let entropy = codeEntropy(codes: codes, numBins: 16)
            best.update(
                isBase: idx == 0,
                wqGrouped: wqGrouped,
                scales: pair.scales,
                biases: nil,
                metrics: ElasticMetrics(mse: mse, score: entropy * config.entropyWeight - mse * Float(1e-4), distortionCap: config.distortionCap)
            )
        }
        let finalWQ = best.wq!.reshaped([outDims, inDims / 8])
        eval(finalWQ, best.scales!)
        return QuantizedTensorPack(wq: finalWQ, scales: best.scales!, biases: nil, globalScale: basePack.globalScale, format: format, directGlobalScale: directGlobalScale)
    }
}

extension IRQLoRAInitializer {
    private static func microscaledCandidate(
        _ clipped: MLXArray,
        idx: Int,
        basePack: QuantizedTensorPack,
        dtype: DType,
        directGlobalScale: Bool
    ) -> (wq: MLXArray, scales: MLXArray) {
        if idx == 0 { return (basePack.wq, basePack.scales) }
        let mode: QuantizationMode = basePack.format == .nvfp4 ? .nvfp4 : .mxfp4
        let fixedGS: MLXArray? = (basePack.format == .nvfp4 && !directGlobalScale) ? basePack.globalScale : nil
        let quantInput = directGlobalScale
            ? (clipped / maximum(basePack.globalScale ?? MLXArray(Float(1.0)), MLXArray(Float(1e-12)))).asType(dtype)
            : clipped.asType(dtype)
        let (wq, scales, _) = MLX.quantized(quantInput, groupSize: basePack.format.groupSize, bits: 4, mode: mode, globalScale: fixedGS)
        return (wq, scales)
    }
}
