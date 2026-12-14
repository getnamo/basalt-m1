import BasaltCore
import Foundation
import MLX

public struct RandomizedSVDResult {
    public let u: MLXArray
    public let s: MLXArray
    public let vt: MLXArray
}

public enum RandomizedSVD: Sendable {
    public static let exactSVDThreshold = 256

    public static func decompose(
        _ matrix: MLXArray,
        rank: Int,
        oversampling: Int = 8,
        powerIterations: Int = 4,
        seed: UInt64 = 42
    ) -> RandomizedSVDResult {
        let m32 = matrix.asType(.float32)
        eval(m32)
        let rows = m32.dim(0)
        let cols = m32.dim(1)
        let kMax = min(rows, cols)
        let r = min(max(1, rank), kMax)
        let p = min(max(0, oversampling), max(0, kMax - r))
        let q = min(r + p, kMax)
        if kMax <= exactSVDThreshold || q >= kMax {
            let (u, s, vt) = MLXLinalg.svd(m32, stream: .cpu)
            let ur = u[0..., ..<r]
            let sr = s[..<r]
            let vtr = vt[..<r, 0...]
            eval(ur, sr, vtr)
            return RandomizedSVDResult(u: ur, s: sr, vt: vtr)
        }
        let transposed = rows < cols
        let work = transposed ? m32.T : m32
        let res = subspaceIteration(m32: work, rank: r, sketchDim: q, powerIterations: powerIterations, seed: seed)
        guard transposed else { return res }
        let outU = res.vt.T
        let outVt = res.u.T
        eval(outU, outVt)
        return RandomizedSVDResult(u: outU, s: res.s, vt: outVt)
    }

    private static func subspaceIteration(
        m32: MLXArray,
        rank r: Int,
        sketchDim q: Int,
        powerIterations: Int,
        seed: UInt64
    ) -> RandomizedSVDResult {
        let cols = m32.dim(1)
        let omega = withRandomState(MLXRandom.RandomState(seed: seed)) {
            MLXRandom.normal([cols, q], dtype: .float32)
        }
        var y = matmul(m32, omega)
        eval(y)
        for _ in 0 ..< powerIterations {
            let (qY, _) = MLXLinalg.qr(y, stream: .cpu)
            let z = matmul(m32.T, qY)
            eval(z)
            let (qZ, _) = MLXLinalg.qr(z, stream: .cpu)
            y = matmul(m32, qZ)
            eval(y)
        }
        let (qFinal, _) = MLXLinalg.qr(y, stream: .cpu)
        let projected = matmul(qFinal.T, m32)
        eval(projected)
        let (qB, rB) = MLXLinalg.qr(projected.T, stream: .cpu)
        let (uHat, sFull, vtTiny) = MLXLinalg.svd(rB.T, stream: .cpu)
        let ur = matmul(qFinal, uHat[0..., ..<r])
        let sr = sFull[..<r]
        let vtr = matmul(vtTiny[..<r, 0...], qB.T)
        eval(ur, sr, vtr)
        return RandomizedSVDResult(u: ur, s: sr, vt: vtr)
    }
}
