import BasaltCore
import Foundation
import MLX

extension LearnedLevelsMetal {
    public static func fitLevels(
        _ weight: MLXArray,
        groupSize: Int = 64,
        maxSamples: Int = 65_536,
        seed: UInt64 = 0
    ) -> MLXArray {
        guard groupSize > 0, weight.size > 0, weight.size.isMultiple(of: groupSize) else {
            return uniformLevels()
        }
        let rawGroups = weight.asType(.float32).reshaped(-1, groupSize)
        let groups = which(isFinite(rawGroups), rawGroups, MLXArray(Float(0)))
        let gMin = groups.min(axis: -1, keepDims: true)
        let gMax = groups.max(axis: -1, keepDims: true)
        let halfSpan = maximum((gMax - gMin) * Float(0.5), MLXArray(Float(1e-6)))
        let mid = (gMax + gMin) * Float(0.5)
        let flat = ((groups - mid) / halfSpan).reshaped(-1)
        let total = flat.dim(0)
        guard total >= levelCount else {
            return uniformLevels()
        }
        let samples: MLXArray
        if total > maxSamples {
            var rng = SplitMix64(seed: seed)
            let picks = EMeansCore.sampleUniqueIndices(count: total, k: maxSamples, rng: &rng)
            samples = flat.take(MLXArray(picks), axis: 0).reshaped(maxSamples, 1)
        } else {
            samples = flat.reshaped(total, 1)
        }
        eval(samples)
        var config = EMeansConfig(clusters: levelCount, epochs: 2.5, finalizer: .lastEpochMean, seed: seed)
        config.revivalInterval = 0
        guard let result = try? EMeans.fit(samples, config: config) else {
            return uniformLevels()
        }
        let values = result.centroids.reshaped(levelCount).asArray(Float.self).sorted()
        guard values.count == levelCount, values.allSatisfy(\.isFinite), (values.last! - values.first!) > 1e-5 else {
            return uniformLevels()
        }
        return MLXArray(values).asType(.bfloat16)
    }

    public static func pvPolish(
        _ weight: MLXArray,
        initial: LearnedLevelsWeights,
        steps: Int = 2
    ) -> LearnedLevelsWeights {
        guard steps > 0, weight.ndim == 2, weight.size > 0, initial.levels.ndim == 1 else { return initial }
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

    package static func quantizeWithFlipRefine(
        frame: (weight: MLXArray, hessian: MLXArray),
        groupSize: Int,
        maxIters: Int,
        pvPolishSteps: Int = 2,
        seed: UInt64 = 0
    ) -> (packed: MACaQPackedWeights, res: MACaQFlipResult) {
        let levels = fitLevels(frame.weight, groupSize: groupSize, seed: seed)
        let initQ = quantized(frame.weight, levels: levels, groupSize: groupSize)
        let q = pvPolishSteps > 0 ? pvPolish(frame.weight, initial: initQ, steps: pvPolishSteps) : initQ
        let scaleElem = repeated(q.scales.asType(.float32), count: groupSize, axis: -1)
        let biasElem = q.biases.map { repeated($0.asType(.float32), count: groupSize, axis: -1) }
        let shifts = MLXArray((0 ..< 8).map { UInt32(4 * $0) }).reshaped(1, 1, 8)
        let initCodes = ((q.codes.expandedDimensions(axis: -1) >> shifts) & UInt32(15))
            .reshaped(frame.weight.shape)
            .asType(.int32)
        var grid = MACaQGridState(
            codes: initCodes,
            scaleElem: scaleElem,
            biasElem: biasElem,
            levelTable: q.levels.asType(.float32),
            maxLevel: Int32(levelCount - 1))
        let res = MACaQMath.flipRefine(
            state: &grid,
            targetWeight: frame.weight,
            hessian: frame.hessian,
            maxIterations: maxIters)
        let ok = res.lossAfter.isFinite && res.lossAfter <= res.lossBefore * 1.00001 + 1e-10
        let finalCodes = ok ? PVCodeGrid.packCodes(grid.codes.asType(.uint8), bits: 4) : q.codes
        let packed = MACaQPackedWeights(weight: finalCodes, scales: q.scales, biases: q.biases, levels: q.levels)
        let finalRes = ok ? res : MACaQFlipResult(flips: 0, sweeps: res.sweeps, lossBefore: res.lossBefore, lossAfter: res.lossBefore)
        return (packed, finalRes)
    }
}

private extension LearnedLevelsMetal {
    static func pvPolishStep(weight: MLXArray, current: LearnedLevelsWeights) -> LearnedLevelsWeights {
        let groupSize = current.groupSize
        let shifts = MLXArray((0 ..< 8).map { UInt32(4 * $0) }).reshaped(1, 1, 8)
        let curCodes = ((current.codes.expandedDimensions(axis: -1) >> shifts) & UInt32(15))
            .reshaped(weight.shape)
            .asType(.int32)
        let scaleElem = repeated(current.scales.asType(.float32), count: groupSize, axis: -1)
        let biasElem = current.biases.map { repeated($0.asType(.float32), count: groupSize, axis: -1) }
            ?? MLXArray.zeros(weight.shape, dtype: .float32)
        let refitLevels = refitLevelTable(
            weight: weight, codes: curCodes, scaleElem: scaleElem, biasElem: biasElem, oldLevels: current.levels)
        let wGroups = weight.reshaped(-1, groupSize)
        let reassigned1 = assignCodes(
            groups: wGroups, scales: current.scales, biases: current.biases, levels: refitLevels)
        let (newScales, newBiases) = refitGroupAffine(
            groups: wGroups, codes: reassigned1, levels: refitLevels,
            oldScales: current.scales, oldBiases: current.biases)
        let reassigned2 = assignCodes(
            groups: wGroups, scales: newScales, biases: newBiases, levels: refitLevels)
        let packShifts = MLXArray((0 ..< 8).map { UInt32(1) << UInt32(4 * $0) })
        let packed = (reassigned2.asType(.uint32).reshaped(-1, 8) * packShifts)
            .sum(axis: -1)
            .asType(.uint32)
            .reshaped(current.codes.shape)
        eval(packed, newScales, refitLevels)
        if let newBiases { eval(newBiases) }
        return LearnedLevelsWeights(
            codes: packed, scales: newScales, biases: newBiases, levels: refitLevels, groupSize: groupSize)
    }

    static func refitLevelTable(
        weight: MLXArray,
        codes: MLXArray,
        scaleElem: MLXArray,
        biasElem: MLXArray,
        oldLevels: MLXArray
    ) -> MLXArray {
        let codesFlat = codes.reshaped(-1)
        let sFlat = scaleElem.reshaped(-1)
        let resFlat = (weight - biasElem).reshaped(-1)
        let numer = MLXArray.zeros([levelCount], dtype: .float32).at[codesFlat].add(sFlat * resFlat)
        let denom = MLXArray.zeros([levelCount], dtype: .float32).at[codesFlat].add(sFlat * sFlat)
        let oldF = oldLevels.asType(.float32)
        let updated = which(denom .> Float(1e-12), numer / maximum(denom, Float(1e-12)), oldF)
        eval(updated)
        let values = updated.asArray(Float.self).sorted()
        guard values.count == levelCount, values.allSatisfy(\.isFinite), (values.last! - values.first!) > 1e-5 else {
            return oldLevels
        }
        return MLXArray(values).asType(.bfloat16)
    }

    static func refitGroupAffine(
        groups: MLXArray,
        codes: MLXArray,
        levels: MLXArray,
        oldScales: MLXArray,
        oldBiases: MLXArray?
    ) -> (scales: MLXArray, biases: MLXArray?) {
        let u = levels.asType(.float32).take(codes)
        let oldS = oldScales.asType(.float32).reshaped(-1, 1)
        guard let oldBiases else {
            let uu = (u * u).sum(axis: -1, keepDims: true)
            let wu = (groups * u).sum(axis: -1, keepDims: true)
            let candS = clip(wu / maximum(uu, Float(1e-12)), min: Float(0), max: Float(Float16.greatestFiniteMagnitude))
            let newS = which(uu .> Float(1e-12), candS, oldS).reshaped(oldScales.shape).asType(oldScales.dtype)
            return (newS, nil)
        }
        let oldB = oldBiases.asType(.float32).reshaped(-1, 1)
        let uMean = mean(u, axis: -1, keepDims: true)
        let wMean = mean(groups, axis: -1, keepDims: true)
        let du = u - uMean
        let dw = groups - wMean
        let uVar = mean(du * du, axis: -1, keepDims: true)
        let cov = mean(du * dw, axis: -1, keepDims: true)
        let candS = clip(cov / maximum(uVar, Float(1e-12)), min: Float(0), max: Float(Float16.greatestFiniteMagnitude))
        let newS = which(uVar .> Float(1e-12), candS, oldS)
        let newB = which(uVar .> Float(1e-12), wMean - newS * uMean, oldB)
        return (
            newS.reshaped(oldScales.shape).asType(oldScales.dtype),
            newB.reshaped(oldBiases.shape).asType(oldBiases.dtype)
        )
    }

    static func assignCodes(
        groups: MLXArray,
        scales: MLXArray,
        biases: MLXArray?,
        levels: MLXArray
    ) -> MLXArray {
        let scaleF = scales.asType(.float32).reshaped(-1, 1)
        let biasF = biases?.asType(.float32).reshaped(-1, 1) ?? MLXArray(Float(0))
        let safeScale = which(scaleF .> Float(1e-12), scaleF, Float(1))
        let normalized = (groups - biasF) / safeScale
        let lvTable = levels.asType(.float32).reshaped(1, 1, levelCount)
        let totalGroups = groups.dim(0)
        guard totalGroups > 0 else { return MLXArray.zeros(groups.shape, dtype: .int32) }
        let chunkGroups = 2048
        var chunks: [MLXArray] = []
        chunks.reserveCapacity((totalGroups + chunkGroups - 1) / chunkGroups)
        for start in stride(from: 0, to: totalGroups, by: chunkGroups) {
            let end = min(totalGroups, start + chunkGroups)
            let diff = abs(normalized[start ..< end].expandedDimensions(axis: -1) - lvTable)
            chunks.append(argMin(diff, axis: -1).asType(.int32))
        }
        return chunks.count == 1 ? chunks[0] : concatenated(chunks, axis: 0)
    }

    static func reconstructionMSE(_ weights: LearnedLevelsWeights, target: MLXArray) -> Float {
        let diff = dequantized(weights, dtype: .float32) - target
        let mse = mean(diff * diff)
        eval(mse)
        return mse.item(Float.self)
    }

    static func uniformLevels() -> MLXArray {
        let values = (0 ..< levelCount).map { i in -1.0 + 2.0 * Float(i) / Float(levelCount - 1) }
        return MLXArray(values).asType(.bfloat16)
    }
}
