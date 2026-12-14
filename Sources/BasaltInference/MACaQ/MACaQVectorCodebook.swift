import BasaltCore
import Foundation
import MLX

extension VectorCodebookMetal {
    public static func fitCodebook(
        _ weight: MLXArray,
        groupSize: Int = 64,
        codebookSize: Int = defaultCodebookSize,
        maxSamples: Int = 262_144,
        seed: UInt64 = 0
    ) -> MLXArray {
        let clampedK = min(max(1, codebookSize), maxCodebookSize)
        guard groupSize > 0, weight.size > 0, weight.size.isMultiple(of: groupSize) else {
            return MLXArray.zeros([1, vectorDim], dtype: .bfloat16)
        }
        let rawGroups = weight.asType(.float32).reshaped(-1, groupSize)
        let groups = which(isFinite(rawGroups), rawGroups, MLXArray(Float(0)))
        let rms = sqrt(mean(groups * groups, axis: -1, keepDims: true))
        let safeScale = maximum(rms, MLXArray(Float(1e-6)))
        let vecs = (groups / safeScale).reshaped(-1, vectorDim)
        let total = vecs.dim(0)
        guard total > 0 else {
            return MLXArray.zeros([1, vectorDim], dtype: .bfloat16)
        }
        let targetK = min(clampedK, total)
        if total <= targetK {
            let clean = which(isFinite(vecs), vecs, MLXArray(Float(0)))
            eval(clean)
            return clean.asType(.bfloat16)
        }
        let sampleCap = max(targetK, maxSamples)
        let samples: MLXArray
        if total > sampleCap {
            var rng = SplitMix64(seed: seed)
            let picks = EMeansCore.sampleUniqueIndices(count: total, k: sampleCap, rng: &rng)
            samples = vecs.take(MLXArray(picks), axis: 0)
        } else {
            samples = vecs
        }
        eval(samples)
        var config = EMeansConfig(
            clusters: targetK,
            epochs: targetK >= 16_384 ? 2.0 : 2.5,
            finalizer: .lastEpochMean,
            seed: seed
        )
        if samples.dim(0) < targetK * 2 {
            config.revivalInterval = 0
        }
        guard let result = try? EMeans.fit(samples, config: config) else {
            return fallbackSampledCodebook(vecs, count: targetK, seed: seed)
        }
        let centroids = result.centroids.asType(.float32)
        eval(centroids)
        return which(isFinite(centroids), centroids, MLXArray(Float(0))).asType(.bfloat16)
    }

    public static func pvPolish(
        _ weight: MLXArray,
        initial: VectorCodebookWeights,
        steps: Int = 2
    ) -> VectorCodebookWeights {
        guard steps > 0, weight.ndim == 2, weight.size > 0,
              initial.codebook.ndim == 2, initial.codebook.dim(0) > 0 else { return initial }
        let wF32 = weight.asType(.float32)
        var best = initial
        var bestMSE = reconstructionMSE(best, target: wF32)
        guard bestMSE.isFinite else { return initial }
        for _ in 0 ..< steps {
            let candidate = pvPolishStep(weight: wF32, current: best)
            let candMSE = reconstructionMSE(candidate, target: wF32)
            if candMSE.isFinite, candMSE <= bestMSE * 1.00001 + 1e-10 {
                best = candidate
                bestMSE = candMSE
            } else {
                break
            }
        }
        return best
    }

    package static func quantizeWithPVPolish(
        frame: (weight: MLXArray, hessian: MLXArray),
        groupSize: Int,
        codebookSize: Int,
        pvPolishSteps: Int = 2,
        seed: UInt64 = 0
    ) -> (packed: MACaQPackedWeights, res: MACaQFlipResult) {
        let cb = fitCodebook(frame.weight, groupSize: groupSize, codebookSize: codebookSize, seed: seed)
        let initQ = quantized(frame.weight, codebook: cb, groupSize: groupSize)
        let lossBefore = MACaQMath.hessianLoss(
            values: dequantized(initQ, dtype: .float32), target: frame.weight, hessian: frame.hessian)
        var finalQ = initQ
        var lossAfter = lossBefore
        var flips = 0
        if pvPolishSteps > 0 {
            let polished = pvPolish(frame.weight, initial: initQ, steps: pvPolishSteps)
            let candLoss = MACaQMath.hessianLoss(
                values: dequantized(polished, dtype: .float32), target: frame.weight, hessian: frame.hessian)
            if candLoss.isFinite, candLoss <= lossBefore * 1.00001 + 1e-10 {
                let changed = (unpackCodes(polished.codes) .!= unpackCodes(initQ.codes)).asType(.int32).sum()
                eval(changed)
                flips = Int(changed.item(Int32.self))
                finalQ = polished
                lossAfter = candLoss
            }
        }
        let packed = MACaQPackedWeights(
            weight: finalQ.codes, scales: finalQ.scales, biases: nil, levels: nil, codebook: finalQ.codebook)
        let res = MACaQFlipResult(flips: flips, sweeps: pvPolishSteps, lossBefore: lossBefore, lossAfter: lossAfter)
        return (packed, res)
    }
}

extension VectorCodebookMetal {
    package static func quantizeSwitchExperts(
        frames: [(weight: MLXArray, hessian: MLXArray)],
        groupSize: Int,
        codebookSize: Int,
        pvPolishSteps: Int = 2,
        seed: UInt64 = 0
    ) -> (codes: MLXArray, scales: MLXArray, codebook: MLXArray, flips: Int, lossBefore: Float, lossAfter: Float) {
        let stackedW = stacked(frames.map(\.weight), axis: 0)
        let sharedCB = fitCodebook(stackedW, groupSize: groupSize, codebookSize: codebookSize, seed: seed)
        var wList: [MLXArray] = []
        var sList: [MLXArray] = []
        var (flipsSum, beforeSum, afterSum) = (0, Float(0), Float(0))
        for frame in frames {
            let initQ = quantized(frame.weight, codebook: sharedCB, groupSize: groupSize)
            let loss0 = MACaQMath.hessianLoss(
                values: dequantized(initQ, dtype: .float32), target: frame.weight, hessian: frame.hessian)
            var chosen = initQ
            var loss1 = loss0
            if pvPolishSteps > 0 {
                let cand = polishFixedCodebook(weight: frame.weight.asType(.float32), current: initQ, steps: pvPolishSteps)
                let candLoss = MACaQMath.hessianLoss(
                    values: dequantized(cand, dtype: .float32), target: frame.weight, hessian: frame.hessian)
                if candLoss.isFinite, candLoss <= loss0 * 1.00001 + 1e-10 {
                    let changed = (unpackCodes(cand.codes) .!= unpackCodes(initQ.codes)).asType(.int32).sum()
                    eval(changed)
                    flipsSum += Int(changed.item(Int32.self))
                    chosen = cand
                    loss1 = candLoss
                }
            }
            wList.append(chosen.codes)
            sList.append(chosen.scales)
            beforeSum += loss0
            afterSum += loss1
        }
        return (stacked(wList, axis: 0), stacked(sList, axis: 0), sharedCB, flipsSum, beforeSum, afterSum)
    }

    static func buildSwitchLayer(
        item: MACaQRefiner.SwitchEntry,
        frames: [(weight: MLXArray, hessian: MLXArray)],
        preList: [MLXArray],
        bias: MLXArray?,
        vqSpec: (codebookSize: Int, groupSize: Int, hadamardBlock: Int),
        pvPolishSteps: Int
    ) -> (layer: MACaQSwitchLinear, spec: MACaQLayerSpec, flips: Int, ratio: Float) {
        let enc = quantizeSwitchExperts(
            frames: frames, groupSize: vqSpec.groupSize, codebookSize: vqSpec.codebookSize, pvPolishSteps: pvPolishSteps)
        var spec = MACaQLayerSpec(bits: 4, groupSize: vqSpec.groupSize, mode: .affine, hadamardBlock: vqSpec.hadamardBlock)
        spec.perExpertPreScale = true
        spec.scaleDType = "\(enc.scales.dtype)"
        spec.hasBias = bias != nil
        spec.codebookSize = enc.codebook.dim(0)
        let packed = MACaQPackedWeights(weight: enc.codes, scales: enc.scales, codebook: enc.codebook)
        let layer = MACaQSwitchLinear(
            geometry: .init(experts: item.numExperts, outputs: item.outFeatures, inputs: item.inFeatures),
            packed: packed, bias: bias, preScale: stacked(preList, axis: 0), spec: spec)
        eval(layer)
        let ratio = enc.lossBefore > 0 ? (enc.lossAfter / enc.lossBefore) : 1.0
        return (layer, spec, enc.flips, ratio)
    }
}

private extension VectorCodebookMetal {
    static func pvPolishStep(weight: MLXArray, current: VectorCodebookWeights) -> VectorCodebookWeights {
        let groupSize = current.groupSize
        let vecsPerGroup = groupSize / vectorDim
        let maxCode = Int32(max(0, current.codebook.dim(0) - 1))
        let codes16 = minimum(unpackCodes(current.codes).asType(.int32), maxCode)
        let refitCB = refitCodebook(
            weight: weight, codes16: codes16, scales: current.scales,
            oldCodebook: current.codebook, vecsPerGroup: vecsPerGroup)
        let newScales = refitGroupScales(
            weight: weight, codes16: codes16, codebook: refitCB,
            oldScales: current.scales, groupSize: groupSize)
        let wGroups = weight.reshaped(-1, groupSize)
        let scaleF = newScales.asType(.float32).reshaped(-1, 1)
        let safeScale = which(abs(scaleF) .> Float(1e-12), scaleF, Float(1))
        let normVecs = (wGroups / safeScale).reshaped(-1, vectorDim)
        let reassigned = assignNearestVectors(normVecs, codebook: refitCB)
        let packed = packCodes(reassigned.reshaped(codes16.shape))
        eval(packed, newScales, refitCB)
        return VectorCodebookWeights(codes: packed, scales: newScales, codebook: refitCB, groupSize: groupSize)
    }

    static func polishFixedCodebook(
        weight: MLXArray,
        current: VectorCodebookWeights,
        steps: Int
    ) -> VectorCodebookWeights {
        var best = current
        var bestMSE = reconstructionMSE(best, target: weight)
        guard bestMSE.isFinite, best.codebook.dim(0) > 0 else { return current }
        let groupSize = current.groupSize
        let maxCode = Int32(max(0, best.codebook.dim(0) - 1))
        for _ in 0 ..< steps {
            let codes16 = minimum(unpackCodes(best.codes).asType(.int32), maxCode)
            let newScales = refitGroupScales(
                weight: weight, codes16: codes16, codebook: best.codebook,
                oldScales: best.scales, groupSize: groupSize)
            let wGroups = weight.reshaped(-1, groupSize)
            let scaleF = newScales.asType(.float32).reshaped(-1, 1)
            let safeScale = which(abs(scaleF) .> Float(1e-12), scaleF, Float(1))
            let reassigned = assignNearestVectors((wGroups / safeScale).reshaped(-1, vectorDim), codebook: best.codebook)
            let packed = packCodes(reassigned.reshaped(codes16.shape))
            eval(packed, newScales)
            let cand = VectorCodebookWeights(codes: packed, scales: newScales, codebook: best.codebook, groupSize: groupSize)
            let candMSE = reconstructionMSE(cand, target: weight)
            if candMSE.isFinite, candMSE <= bestMSE * 1.00001 + 1e-10 {
                best = cand
                bestMSE = candMSE
            } else {
                break
            }
        }
        return best
    }

    static func refitCodebook(
        weight: MLXArray,
        codes16: MLXArray,
        scales: MLXArray,
        oldCodebook: MLXArray,
        vecsPerGroup: Int
    ) -> MLXArray {
        let k = oldCodebook.dim(0)
        let codesFlat = codes16.reshaped(-1)
        let scaleVec = repeated(scales.asType(.float32), count: vecsPerGroup, axis: -1).reshaped(-1, 1)
        let wVecs = weight.reshaped(-1, vectorDim)
        let numer = MLXArray.zeros([k, vectorDim], dtype: .float32).at[codesFlat].add(wVecs * scaleVec)
        let denom = MLXArray.zeros([k], dtype: .float32).at[codesFlat].add((scaleVec * scaleVec).squeezed(axis: -1))
        let denom2D = denom.expandedDimensions(axis: -1)
        let oldF = oldCodebook.asType(.float32)
        let updated = which(denom2D .> Float(1e-12), numer / maximum(denom2D, Float(1e-12)), oldF)
        let clean = which(isFinite(updated), updated, oldF)
        eval(clean)
        return clean.asType(.bfloat16)
    }

    static func refitGroupScales(
        weight: MLXArray,
        codes16: MLXArray,
        codebook: MLXArray,
        oldScales: MLXArray,
        groupSize: Int
    ) -> MLXArray {
        let cbF = codebook.asType(.float32)
        let gathered = cbF.take(codes16, axis: 0).reshaped(-1, groupSize)
        let wGroups = weight.reshaped(-1, groupSize)
        let uu = (gathered * gathered).sum(axis: -1, keepDims: true)
        let wu = (wGroups * gathered).sum(axis: -1, keepDims: true)
        let limit = Float(Float16.greatestFiniteMagnitude)
        let candS = clip(wu / maximum(uu, Float(1e-12)), min: -limit, max: limit)
        let oldS = oldScales.asType(.float32).reshaped(-1, 1)
        return which(uu .> Float(1e-12), candS, oldS)
            .reshaped(oldScales.shape)
            .asType(oldScales.dtype)
    }

    static func fallbackSampledCodebook(_ vecs: MLXArray, count: Int, seed: UInt64) -> MLXArray {
        var rng = SplitMix64(seed: seed)
        let picks = EMeansCore.sampleUniqueIndices(count: vecs.dim(0), k: count, rng: &rng)
        let picked = vecs.take(MLXArray(picks), axis: 0)
        return which(isFinite(picked), picked, MLXArray(Float(0))).asType(.bfloat16)
    }

    static func reconstructionMSE(_ weights: VectorCodebookWeights, target: MLXArray) -> Float {
        let diff = dequantized(weights, dtype: .float32) - target
        let mse = mean(diff * diff)
        eval(mse)
        return mse.item(Float.self)
    }
}
