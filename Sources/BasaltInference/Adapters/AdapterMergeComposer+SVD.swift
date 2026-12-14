import Foundation
import MLX
import MLXNN
import BasaltCore

extension AdapterMergeComposer {
    static let randomizedOversampling = 8
    static let randomizedPowerIterations = 2
    static let exactSVDThreshold = 64

    public static func factorizeDeltaToLoRA(
        _ delta: MLXArray,
        rank: Int,
        seed: UInt64 = 42
    ) throws(BasaltError) -> (a: MLXArray, b: MLXArray) {
        guard rank > 0 else {
            throw .invalidRequestStructure(details: "merge: target svdRank must be positive, got \(rank)")
        }
        guard delta.ndim == 2 else {
            throw .invalidRequestStructure(details: "merge: expected 2D [inputs, outputs] delta matrix, got shape \(delta.shape)")
        }
        let (inputs, outputs) = (delta.dim(0), delta.dim(1))
        let delta32 = delta.asType(.float32)
        if inputs < outputs {
            let (bT, aT) = try factorizeTallDelta(delta32.transposed(), rank: rank, seed: seed)
            return (aT.transposed(), bT.transposed())
        }
        return try factorizeTallDelta(delta32, rank: rank, seed: seed)
    }

    private static func factorizeTallDelta(
        _ delta32: MLXArray,
        rank: Int,
        seed: UInt64
    ) throws(BasaltError) -> (a: MLXArray, b: MLXArray) {
        let (rows, cols) = (delta32.dim(0), delta32.dim(1))
        let activeRank = min(rank, min(rows, cols))
        let sketchRank = min(cols, activeRank + randomizedOversampling)
        let (u, sigma, vt): (MLXArray, MLXArray, MLXArray)
        if cols <= max(exactSVDThreshold, 2 * sketchRank) {
            eval(delta32)
            if rows > cols {
                let (q, r) = MLXLinalg.qr(delta32, stream: .cpu)
                let (uR, sR, vtR) = MLXLinalg.svd(r, stream: .cpu)
                (u, sigma, vt) = (matmul(q, uR), sR, vtR)
            } else {
                (u, sigma, vt) = MLXLinalg.svd(delta32, stream: .cpu)
            }
        } else {
            (u, sigma, vt) = randomizedSVD(delta32, sketchRank: sketchRank, seed: seed)
        }
        let rootSigma = sqrt(maximum(sigma[..<activeRank], MLXArray(Float(0))))
        let aCore = u[0..., ..<activeRank] * rootSigma.expandedDimensions(axis: 0)
        let bCore = rootSigma.expandedDimensions(axis: 1) * vt[..<activeRank, 0...]
        guard rank > activeRank else {
            return (aCore, bCore)
        }
        let padCols = rank - activeRank
        let aPadded = concatenated([aCore, MLXArray.zeros([rows, padCols], dtype: .float32)], axis: 1)
        let bPadded = concatenated([bCore, MLXArray.zeros([padCols, cols], dtype: .float32)], axis: 0)
        return (aPadded, bPadded)
    }

    static func randomizedSVD(
        _ matrix: MLXArray,
        sketchRank: Int,
        seed: UInt64
    ) -> (u: MLXArray, sigma: MLXArray, vt: MLXArray) {
        let cols = matrix.dim(1)
        let omega = withRandomState(MLXRandom.RandomState(seed: seed)) {
            MLXRandom.normal([cols, sketchRank], dtype: .float32)
        }
        var y = matmul(matrix, omega)
        eval(y)
        var (q, _) = MLXLinalg.qr(y, stream: .cpu)
        for _ in 0 ..< randomizedPowerIterations {
            let z = matmul(matrix.transposed(), q)
            eval(z)
            let (qz, _) = MLXLinalg.qr(z, stream: .cpu)
            y = matmul(matrix, qz)
            eval(y)
            (q, _) = MLXLinalg.qr(y, stream: .cpu)
        }
        let small = matmul(q.transposed(), matrix)
        eval(small)
        let (qB, rB) = MLXLinalg.qr(small.transposed(), stream: .cpu)
        let (uSmall, sigma, vtSmall) = MLXLinalg.svd(rB.transposed(), stream: .cpu)
        let u = matmul(q, uSmall)
        let vt = matmul(vtSmall, qB.transposed())
        return (u, sigma, vt)
    }
}
