import Foundation
import MLX
import MLXNN
import BasaltCore

package struct SpectralDecomposition {
    package let residual: MLXArray
    package let a: MLXArray
    package let b: MLXArray
}

package enum SpectralInitMath: Sendable {
    package static func decompose(
        weight: MLXArray,
        rank: Int,
        scale: Float,
        method: AdapterInitMethod,
        options: SpectralInitOptions = SpectralInitOptions()
    ) throws(BasaltError) -> SpectralDecomposition {
        try method.validate(prefix: "spectral_lora")
        try options.validate(prefix: "spectral_lora")
        guard rank > 0 else {
            throw .invalidRequestStructure(details: "spectral_lora: rank must be positive, got \(rank)")
        }
        guard scale.isFinite, scale > 0 else {
            throw .invalidRequestStructure(details: "spectral_lora: scale must be finite and positive")
        }
        guard weight.ndim == 2 else {
            throw .invalidRequestStructure(details: "spectral_lora: expected 2D weight matrix, got \(weight.shape)")
        }
        let w0 = weight.asType(.float32)
        eval(w0)
        switch method {
        case .standard, .irQLoRA:
            return decomposeStandard(w0: w0, rank: rank, seed: options.seed)
        case .pissa, .qpissa, .loftq:
            return decomposePiSSA(w0: w0, rank: rank, scale: scale, options: options)
        case .olora:
            return decomposeOLoRA(w0: w0, rank: rank, scale: scale)
        case .loram:
            return decomposeLoRAM(w0: w0, rank: rank, scale: scale, energySelect: options.loramEnergySelect)
        case .eva, .cordaIPM, .cordaKPM:
            throw .invalidRequestStructure(details: "spectral_lora: \(method.rawValue) requires activation calibration statistics")
        }
    }

    private static func decomposeStandard(w0: MLXArray, rank: Int, seed: UInt64) -> SpectralDecomposition {
        let (outDims, inDims) = (w0.dim(0), w0.dim(1))
        let bound = Float(1.0) / Float(max(1, inDims)).squareRoot()
        let a = withRandomState(MLXRandom.RandomState(seed: seed)) {
            MLXRandom.uniform(low: -bound, high: bound, [inDims, rank], dtype: .float32)
        }
        let b = MLXArray.zeros([rank, outDims], dtype: .float32)
        return SpectralDecomposition(residual: w0, a: a, b: b)
    }

    private static func decomposePiSSA(
        w0: MLXArray,
        rank: Int,
        scale: Float,
        options: SpectralInitOptions
    ) -> SpectralDecomposition {
        let (outDims, inDims) = (w0.dim(0), w0.dim(1))
        let activeRank = min(rank, min(outDims, inDims))
        let svd = RandomizedSVD.decompose(
            w0,
            rank: activeRank,
            oversampling: 8,
            powerIterations: options.svdNiter,
            seed: options.seed
        )
        let invRootScale = Float(1.0) / scale.squareRoot()
        let rootS = sqrt(maximum(svd.s, MLXArray(Float(0)))) * invRootScale
        let bCore = (svd.u * rootS.expandedDimensions(axis: 0)).transposed()
        let aCore = (rootS.expandedDimensions(axis: 1) * svd.vt).transposed()
        return finalized(w0: w0, aCore: aCore, bCore: bCore, targetRank: rank, scale: scale)
    }

    private static func decomposeOLoRA(w0: MLXArray, rank: Int, scale: Float) -> SpectralDecomposition {
        let (outDims, inDims) = (w0.dim(0), w0.dim(1))
        let activeRank = min(rank, min(outDims, inDims))
        let (q, r) = MLXLinalg.qr(w0, stream: .cpu)
        let bCore = q[0..., ..<activeRank].transposed()
        let aCore = (r[..<activeRank, 0...] / MLXArray(scale)).transposed()
        return finalized(w0: w0, aCore: aCore, bCore: bCore, targetRank: rank, scale: scale)
    }

    package static func dstBasis(indices: [Int], cols: Int) -> MLXArray {
        guard !indices.isEmpty, cols > 0 else { return MLXArray.zeros([0, max(1, cols)], dtype: .float32) }
        let kArray = MLXArray(indices.map { Float($0 + 1) }, [indices.count, 1])
        let jArray = MLXArray((0 ..< cols).map { Float($0) + 0.5 }, [1, cols])
        let scaleFactor = Float(2.0 / Double(cols)).squareRoot()
        let angles = (kArray * jArray) * (Float.pi / Float(cols))
        var rows = sin(angles) * scaleFactor
        if let lastPos = indices.firstIndex(of: cols - 1) {
            let weights = indices.indices.map { $0 == lastPos ? Float(1.0 / Double(2.0).squareRoot()) : Float(1.0) }
            rows = rows * MLXArray(weights, [indices.count, 1])
        }
        eval(rows)
        return rows
    }

    private static func decomposeLoRAM(
        w0: MLXArray,
        rank: Int,
        scale: Float,
        energySelect: Bool
    ) -> SpectralDecomposition {
        let inDims = w0.dim(1)
        let activeRank = min(rank, inDims)
        let selectedIndices = energySelect
            ? topDSTIndices(w0: w0, inDims: inDims, activeRank: activeRank)
            : Array(0 ..< activeRank)
        let basis = dstBasis(indices: selectedIndices, cols: inDims)
        let invRootScale = Float(1.0) / scale.squareRoot()
        let aCore = basis.transposed() * invRootScale
        let bCore = matmul(basis, w0.transposed()) * invRootScale
        return finalized(w0: w0, aCore: aCore, bCore: bCore, targetRank: rank, scale: scale)
    }

    private static func topDSTIndices(w0: MLXArray, inDims: Int, activeRank: Int) -> [Int] {
        let chunk = 256
        var scored: [(index: Int, energy: Float)] = []
        scored.reserveCapacity(inDims)
        for start in stride(from: 0, to: inDims, by: chunk) {
            let end = min(inDims, start + chunk)
            let batch = Array(start ..< end)
            let basis = dstBasis(indices: batch, cols: inDims)
            let proj = matmul(w0, basis.transposed())
            let energies = (proj * proj).sum(axis: 0)
            eval(energies)
            let host = energies.asArray(Float.self)
            for (offset, val) in host.enumerated() {
                scored.append((start + offset, val))
            }
        }
        scored.sort { lhs, rhs in lhs.energy == rhs.energy ? lhs.index < rhs.index : lhs.energy > rhs.energy }
        return scored.prefix(activeRank).map(\.index).sorted()
    }

    package static func finalized(
        w0: MLXArray,
        aCore: MLXArray,
        bCore: MLXArray,
        targetRank: Int,
        scale: Float
    ) -> SpectralDecomposition {
        let (outDims, inDims) = (w0.dim(0), w0.dim(1))
        let (a, b) = paddedFactors(aCore: aCore, bCore: bCore, inDims: inDims, outDims: outDims, targetRank: targetRank)
        let residual = w0 - SpectralLoRAMath.factorProduct(a: a, b: b, scale: scale)
        eval(residual, a, b)
        return SpectralDecomposition(residual: residual, a: a, b: b)
    }

    package static func paddedFactors(
        aCore: MLXArray,
        bCore: MLXArray,
        inDims: Int,
        outDims: Int,
        targetRank: Int
    ) -> (MLXArray, MLXArray) {
        let activeRank = aCore.dim(1)
        guard targetRank > activeRank else { return (aCore, bCore) }
        let extra = targetRank - activeRank
        let aPad = concatenated([aCore, MLXArray.zeros([inDims, extra], dtype: .float32)], axis: 1)
        let bPad = concatenated([bCore, MLXArray.zeros([extra, outDims], dtype: .float32)], axis: 0)
        return (aPad, bPad)
    }

    package static func svdCompressDelta(
        a: MLXArray,
        b: MLXArray,
        a0: MLXArray,
        b0: MLXArray,
        targetRank: Int
    ) -> (a: MLXArray, b: MLXArray) {
        let aCat = concatenated([a.asType(.float32), a0.asType(.float32)], axis: 1)
        let bCat = concatenated([b.asType(.float32), -b0.asType(.float32)], axis: 0)
        let (qA, rA) = MLXLinalg.qr(aCat, stream: .cpu)
        let (qB, rB) = MLXLinalg.qr(bCat.transposed(), stream: .cpu)
        let (u, s, vt) = MLXLinalg.svd(matmul(rA, rB.transposed()), stream: .cpu)
        let r = min(targetRank, min(s.dim(0), min(a.dim(0), b.dim(1))))
        let rootS = sqrt(maximum(s[..<r], MLXArray(Float(0))))
        let aCore = matmul(qA, u[0..., ..<r]) * rootS.reshaped([1, r])
        let bCore = rootS.reshaped([r, 1]) * matmul(vt[..<r, 0...], qB.transposed())
        let out = paddedFactors(aCore: aCore, bCore: bCore, inDims: a.dim(0), outDims: b.dim(1), targetRank: targetRank)
        eval(out.0, out.1)
        return out
    }
}
