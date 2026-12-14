import Foundation
import MLX
import MLXNN
import BasaltCore

package enum ActivationStats {
    case covariance(MLXArray, tokenCount: Int)
    case samples(MLXArray, tokenCount: Int)
}

package struct EVASpectrum {
    package let rightVectors: MLXArray
    package let explainedVariances: [Float]
}

extension SpectralInitMath {
    package static func evaSpectrum(
        stats: ActivationStats,
        maxRank: Int,
        seed: UInt64 = 42
    ) -> EVASpectrum {
        switch stats {
        case .covariance(let cov, _):
            let sym = 0.5 * (cov.asType(.float32) + cov.asType(.float32).T)
            let dim = sym.dim(0)
            let r = min(maxRank, dim)
            if dim > 256 && r < dim / 2 {
                let diagSum = MLX.diagonal(sym).sum()
                eval(diagSum)
                let total = max(diagSum.item(Float.self), 1e-12)
                let svd = RandomizedSVD.decompose(sym, rank: r, oversampling: 8, powerIterations: 4, seed: seed)
                let ratios = svd.s.asArray(Float.self).map { max(0, $0) / total }
                let right = svd.vt.transposed()
                eval(right)
                return EVASpectrum(rightVectors: right, explainedVariances: ratios)
            }
            let (eigVals, eigVecs) = MLXLinalg.eigh(sym, stream: .cpu)
            eval(eigVals, eigVecs)
            let hostVals = eigVals.asArray(Float.self).map { max(0, $0) }
            let total = max(hostVals.reduce(0, +), 1e-12)
            let descIndices = Array((0 ..< hostVals.count).reversed().prefix(r))
            let vecs = eigVecs[0..., descIndices.first! ..< descIndices.first! + 1]
            let gathered = descIndices.count == 1 ? vecs : MLX.take(eigVecs, MLXArray(descIndices.map(Int32.init)), axis: 1)
            let ratios = descIndices.map { hostVals[$0] / total }
            eval(gathered)
            return EVASpectrum(rightVectors: gathered, explainedVariances: ratios)
        case .samples(let x, _):
            let x32 = x.asType(.float32)
            let r = min(maxRank, min(x32.dim(0), x32.dim(1)))
            let svd = RandomizedSVD.decompose(x32, rank: r, oversampling: 8, powerIterations: 4, seed: seed)
            let totalEnergy = max((x32 * x32).sum().item(Float.self), 1e-12)
            let sHost = svd.s.asArray(Float.self)
            let ratios = sHost.map { ($0 * $0) / totalEnergy }
            let right = svd.vt.transposed()
            eval(right)
            return EVASpectrum(rightVectors: right, explainedVariances: ratios)
        }
    }

    package static func decomposeEVA(
        outDims: Int,
        inDims: Int,
        rank: Int,
        spectrum: EVASpectrum
    ) -> SpectralDecomposition {
        let activeRank = min(rank, min(inDims, spectrum.rightVectors.dim(1)))
        let aCore = spectrum.rightVectors[0..., ..<activeRank]
        let bCore = MLXArray.zeros([activeRank, outDims], dtype: .float32)
        let (a, b) = paddedFactors(aCore: aCore, bCore: bCore, inDims: inDims, outDims: outDims, targetRank: rank)
        eval(a, b)
        return SpectralDecomposition(residual: MLXArray.zeros([0], dtype: .float32), a: a, b: b)
    }

    package static func allocateEVARanks(
        spectra: [(path: String, outputs: Int, inputs: Int, explainedVariances: [Float])],
        baseRank: Int,
        maxRank: Int
    ) -> [String: Int] {
        guard !spectra.isEmpty else { return [:] }
        let cappedMax = max(1, min(AdapterMethod.allowedRanks.upperBound, maxRank))
        let totalBudget = spectra.count * max(1, min(cappedMax, baseRank))
        var ranks: [String: Int] = [:]
        var used = 0
        var candidates: [(path: String, ratio: Float)] = []
        for item in spectra {
            let kMax = min(cappedMax, min(item.outputs, item.inputs))
            ranks[item.path] = 1
            used += 1
            if 1 < min(kMax, item.explainedVariances.count) {
                for rIdx in 1 ..< min(kMax, item.explainedVariances.count) {
                    candidates.append((item.path, item.explainedVariances[rIdx]))
                }
            }
        }
        candidates.sort { $0.ratio > $1.ratio }
        for cand in candidates {
            guard used < totalBudget else { break }
            let current = ranks[cand.path, default: 1]
            let limit = spectra.first { $0.path == cand.path }.map { min(cappedMax, min($0.outputs, $0.inputs)) } ?? cappedMax
            guard current < limit else { continue }
            ranks[cand.path] = current + 1
            used += 1
        }
        return ranks
    }

    package static func decomposeCorDA(
        weight: MLXArray,
        stats: ActivationStats,
        rank: Int,
        scale: Float,
        mode: AdapterInitMethod,
        options: SpectralInitOptions = SpectralInitOptions()
    ) throws(BasaltError) -> SpectralDecomposition {
        try CorDAWhitening.decompose(
            weight: weight,
            stats: stats,
            rank: rank,
            scale: scale,
            mode: mode,
            options: options
        )
    }
}

private enum CorDAWhitening {
    static func decompose(
        weight: MLXArray,
        stats: ActivationStats,
        rank: Int,
        scale: Float,
        mode: AdapterInitMethod,
        options: SpectralInitOptions
    ) throws(BasaltError) -> SpectralDecomposition {
        let w0 = weight.asType(.float32)
        let activeRank = min(rank, min(w0.dim(0), w0.dim(1)))
        let (wS, applySInv) = whitenedTarget(w0: w0, stats: stats)
        let (uR, sR, vtR) = extractTriplets(wS: wS, activeRank: activeRank, mode: mode, options: options)
        let invRootScale = Float(1.0) / scale.squareRoot()
        let rootS = sqrt(maximum(sR, MLXArray(Float(0)))) * invRootScale
        let bCore = (uR * rootS.expandedDimensions(axis: 0)).transposed()
        let vtWhitened = applySInv(vtR)
        let aCore = (rootS.expandedDimensions(axis: 1) * vtWhitened).transposed()
        return SpectralInitMath.finalized(w0: w0, aCore: aCore, bCore: bCore, targetRank: rank, scale: scale)
    }

    private static func whitenedTarget(
        w0: MLXArray,
        stats: ActivationStats
    ) -> (MLXArray, (MLXArray) -> MLXArray) {
        switch stats {
        case .covariance(let cov, _):
            let (s, sInv) = InputWhitenedSVD.computeWhiteningPair(hessian: cov, epsilonFloor: 1e-6)
            let wS = matmul(w0, s)
            eval(wS)
            return (wS, { vt in matmul(vt, sInv) })
        case .samples(let x, let tokenCount):
            let rawNorm = x.asType(.float32) / Float(max(1, tokenCount)).squareRoot()
            let xNorm: MLXArray
            if rawNorm.dim(0) > 1024 && rawNorm.dim(0) > rawNorm.dim(1) {
                let (_, rFactor) = MLXLinalg.qr(rawNorm, stream: .cpu)
                eval(rFactor)
                xNorm = rFactor
            } else {
                xNorm = rawNorm
            }
            let gram = matmul(xNorm, xNorm.T)
            let (eigVals, eigVecs) = MLXLinalg.eigh(0.5 * (gram + gram.T), stream: .cpu)
            eval(eigVals, eigVecs)
            let valsHost = eigVals.asArray(Float.self)
            let lambdaMax = max(valsHost.max() ?? 1.0, 1e-12)
            let eps = max(1e-6 * lambdaMax, 1e-18)
            let activeIdx = valsHost.indices.filter { valsHost[$0] > eps }
            guard !activeIdx.isEmpty else {
                return (w0, { $0 })
            }
            let idxArr = MLXArray(activeIdx.map(Int32.init))
            let uSub = MLX.take(eigVecs, idxArr, axis: 1)
            let sigSub = sqrt(MLXArray(activeIdx.map { valsHost[$0] }))
            let vtSub = (uSub.T / sigSub.reshaped([-1, 1])).matmul(xNorm)
            let vSub = vtSub.T
            let rootEps = eps.squareRoot()
            let invRootEps = 1.0 / rootEps
            let eigPlusEps = MLXArray(activeIdx.map { valsHost[$0] + eps })
            let dScale = (sqrt(eigPlusEps) - rootEps).reshaped([1, -1])
            let dInvScale = ((1.0 / sqrt(eigPlusEps)) - invRootEps).reshaped([1, -1])
            let wS = rootEps * w0 + matmul(matmul(w0, vSub) * dScale, vtSub)
            eval(wS, vSub, vtSub, dInvScale)
            return (wS, { vt in invRootEps * vt + matmul(matmul(vt, vSub) * dInvScale, vtSub) })
        }
    }

    private static func extractTriplets(
        wS: MLXArray,
        activeRank: Int,
        mode: AdapterInitMethod,
        options: SpectralInitOptions
    ) -> (u: MLXArray, s: MLXArray, vt: MLXArray) {
        if mode == .cordaIPM {
            let svd = RandomizedSVD.decompose(wS, rank: activeRank, oversampling: 8, powerIterations: options.svdNiter, seed: options.seed)
            return (svd.u, svd.s, svd.vt)
        }
        let (rows, cols) = (wS.dim(0), wS.dim(1))
        let kMax = min(rows, cols)
        let blockBudget = activeRank + min(8, max(2, activeRank))
        if kMax > 256 && activeRank < kMax / 2 && blockBudget * 3 < kMax {
            return smallestSingularTriplets(wS: wS, activeRank: activeRank, seed: options.seed)
        }
        if max(rows, cols) <= 256 {
            let (u, s, vt) = MLXLinalg.svd(wS, stream: .cpu)
            let start = max(0, kMax - activeRank)
            return (u[0..., start ..< kMax], s[start ..< kMax], vt[start ..< kMax, 0...])
        }
        if rows <= cols {
            let gram = matmul(wS, wS.T)
            let (vals, vecs) = MLXLinalg.eigh(0.5 * (gram + gram.T), stream: .cpu)
            let uR = vecs[0..., ..<activeRank]
            let sR = sqrt(maximum(vals[..<activeRank], MLXArray(Float(1e-12))))
            let vtR = matmul(uR.T, wS) / sR.reshaped([-1, 1])
            eval(uR, sR, vtR)
            return (uR, sR, vtR)
        }
        let gram = matmul(wS.T, wS)
        let (vals, vecs) = MLXLinalg.eigh(0.5 * (gram + gram.T), stream: .cpu)
        let vR = vecs[0..., ..<activeRank]
        let sR = sqrt(maximum(vals[..<activeRank], MLXArray(Float(1e-12))))
        let uR = matmul(wS, vR) / sR.reshaped([1, -1])
        eval(uR, sR, vR)
        return (uR, sR, vR.T)
    }

    private static func smallestSingularTriplets(
        wS: MLXArray,
        activeRank: Int,
        seed: UInt64
    ) -> (u: MLXArray, s: MLXArray, vt: MLXArray) {
        let (rows, cols) = (wS.dim(0), wS.dim(1))
        let smallerLeft = rows <= cols
        let dim = min(rows, cols)
        let blockSize = min(dim, activeRank + min(8, max(2, activeRank)))
        let applyGram: (MLXArray) -> MLXArray = smallerLeft
            ? { x in matmul(wS, matmul(wS.T, x)) }
            : { x in matmul(wS.T, matmul(wS, x)) }
        let initial = withRandomState(MLXRandom.RandomState(seed: seed)) {
            MLXRandom.normal([dim, blockSize], dtype: .float32)
        }
        var (x, _) = MLXLinalg.qr(initial, stream: .cpu)
        eval(x)
        var pUnit: MLXArray? = nil
        for _ in 0 ..< 14 {
            guard let step = lobpcgStep(x: x, pUnit: pUnit, blockSize: blockSize, applyGram: applyGram) else { break }
            (x, pUnit) = step
        }
        let gx = applyGram(x)
        let sym = 0.5 * (matmul(x.T, gx) + matmul(x.T, gx).T)
        let (vals, vecs) = MLXLinalg.eigh(sym, stream: .cpu)
        let basis = matmul(x, vecs[0..., ..<activeRank])
        let sR = sqrt(maximum(vals[..<activeRank], MLXArray(Float(1e-12))))
        if smallerLeft {
            let vtR = matmul(basis.T, wS) / sR.reshaped([-1, 1])
            eval(basis, sR, vtR)
            return (basis, sR, vtR)
        }
        let uR = matmul(wS, basis) / sR.reshaped([1, -1])
        eval(uR, sR, basis)
        return (uR, sR, basis.T)
    }

    private static func lobpcgStep(
        x: MLXArray,
        pUnit: MLXArray?,
        blockSize: Int,
        applyGram: (MLXArray) -> MLXArray
    ) -> (MLXArray, MLXArray?)? {
        let gx = applyGram(x)
        let rRaw = gx - matmul(x, matmul(x.T, gx))
        guard let rUnit = normalizedColumns(rRaw) else { return nil }
        let search = pUnit.map { concatenated([x, rUnit, $0], axis: 1) } ?? concatenated([x, rUnit], axis: 1)
        let (sBasis, _) = MLXLinalg.qr(search, stream: .cpu)
        guard sBasis.dim(1) > blockSize else { return nil }
        let gs = applyGram(sBasis)
        let hRaw = matmul(sBasis.T, gs)
        let (_, eigVecs) = MLXLinalg.eigh(0.5 * (hRaw + hRaw.T), stream: .cpu)
        let cx = eigVecs[0..., ..<blockSize]
        let (xNext, _) = MLXLinalg.qr(matmul(sBasis, cx), stream: .cpu)
        let pNext = normalizedColumns(matmul(sBasis[0..., blockSize...], cx[blockSize..., 0...]))
        eval(xNext)
        if let pNext { eval(pNext) }
        return (xNext, pNext)
    }

    private static func normalizedColumns(_ matrix: MLXArray) -> MLXArray? {
        let norms = sqrt(maximum((matrix * matrix).sum(axis: 0), MLXArray(Float(0))))
        eval(norms)
        let hostNorms = norms.asArray(Float.self)
        let keep = hostNorms.indices.filter { hostNorms[$0] > 1e-8 }
        guard !keep.isEmpty else { return nil }
        let filtered = keep.count == matrix.dim(1) ? matrix : MLX.take(matrix, MLXArray(keep.map(Int32.init)), axis: 1)
        let denom = MLXArray(keep.map { hostNorms[$0] }).reshaped([1, -1])
        return filtered / denom
    }
}
