import BasaltCore
import Foundation
import MLX

package struct RealTuckerResult {
    package let core: MLXArray
    package let u0: MLXArray
    package let u1: MLXArray
    package let u2: MLXArray

    package func reconstruct() -> MLXArray {
        let m0 = Tucker3DMath.mode0Product(core, matrix: u0)
        let m1 = Tucker3DMath.mode1Product(m0, matrix: u1)
        return Tucker3DMath.mode2Product(m1, matrix: u2)
    }
}

package struct ComplexGaugeTuckerResult {
    package let coreRe: MLXArray
    package let coreIm: MLXArray
    package let uHRe: MLXArray
    package let uHIm: MLXArray
    package let uIn: MLXArray
    package let keptPairIndices: [Int]
    package let invFreqSubset: [Float]

    package func reconstructKeptPairs() -> MLXArray {
        let rH = coreRe.dim(0)
        let rF = coreRe.dim(1)
        let rIn = coreRe.dim(2)
        let kvHeads = uHRe.dim(0)
        let dIn = uIn.dim(0)

        let cRe = coreRe.reshaped([rH, rF * rIn])
        let cIm = coreIm.reshaped([rH, rF * rIn])
        let (hRe, hIm) = Tucker3DMath.complexMatmul(uHRe, uHIm, cRe, cIm)

        let mRe = matmul(hRe.reshaped([kvHeads * rF, rIn]), uIn.T).reshaped([kvHeads, rF, dIn])
        let mIm = matmul(hIm.reshaped([kvHeads * rF, rIn]), uIn.T).reshaped([kvHeads, rF, dIn])
        return concatenated([mRe, mIm], axis: 1)
    }
}

package enum Tucker3DMath {
    package static func mode0Unfold(_ t: MLXArray) -> MLXArray {
        t.reshaped([t.dim(0), t.dim(1) * t.dim(2)])
    }

    package static func mode1Unfold(_ t: MLXArray) -> MLXArray {
        t.transposed(1, 0, 2).reshaped([t.dim(1), t.dim(0) * t.dim(2)])
    }

    package static func mode2Unfold(_ t: MLXArray) -> MLXArray {
        t.transposed(2, 0, 1).reshaped([t.dim(2), t.dim(0) * t.dim(1)])
    }

    package static func mode0Product(_ t: MLXArray, matrix: MLXArray) -> MLXArray {
        let (d0, d1, d2) = (t.dim(0), t.dim(1), t.dim(2))
        return matmul(matrix, t.reshaped([d0, d1 * d2])).reshaped([matrix.dim(0), d1, d2])
    }

    package static func mode1Product(_ t: MLXArray, matrix: MLXArray) -> MLXArray {
        let (d0, d1, d2) = (t.dim(0), t.dim(1), t.dim(2))
        let unfolded = t.transposed(1, 0, 2).reshaped([d1, d0 * d2])
        return matmul(matrix, unfolded).reshaped([matrix.dim(0), d0, d2]).transposed(1, 0, 2)
    }

    package static func mode2Product(_ t: MLXArray, matrix: MLXArray) -> MLXArray {
        let (d0, d1, d2) = (t.dim(0), t.dim(1), t.dim(2))
        return matmul(t.reshaped([d0 * d1, d2]), matrix.T).reshaped([d0, d1, matrix.dim(0)])
    }

    package static func complexMatmul(
        _ aRe: MLXArray,
        _ aIm: MLXArray,
        _ bRe: MLXArray,
        _ bIm: MLXArray
    ) -> (re: MLXArray, im: MLXArray) {
        let re = matmul(aRe, bRe) - matmul(aIm, bIm)
        let im = matmul(aRe, bIm) + matmul(aIm, bRe)
        return (re, im)
    }

    package static func complexHermitianMatmul(
        _ aRe: MLXArray,
        _ aIm: MLXArray,
        _ bRe: MLXArray,
        _ bIm: MLXArray
    ) -> (re: MLXArray, im: MLXArray) {
        let re = matmul(aRe.T, bRe) + matmul(aIm.T, bIm)
        let im = matmul(aRe.T, bIm) - matmul(aIm.T, bRe)
        return (re, im)
    }

    package static func selectRoPEPairs(
        whitenedKey: MLXArray,
        whitenedQuery: MLXArray?,
        rotaryDims: Int,
        keepPairs: Int,
        ropeBase: Float
    ) -> (indices: [Int], invFreqSubset: [Float]) {
        let half = rotaryDims / 2
        let rF = min(max(1, keepPairs), half)
        let kRe = whitenedKey[0..., 0 ..< half, 0...].asType(.float32)
        let kIm = whitenedKey[0..., half ..< rotaryDims, 0...].asType(.float32)
        let kEnergy = MLX.sum(MLX.square(kRe) + MLX.square(kIm), axes: [0, 2])
        let scores: MLXArray
        if let wq = whitenedQuery {
            let qRe = wq[0..., 0 ..< half, 0...].asType(.float32)
            let qIm = wq[0..., half ..< rotaryDims, 0...].asType(.float32)
            let qEnergy = MLX.mean(MLX.sum(MLX.square(qRe) + MLX.square(qIm), axis: 2), axis: 0)
            scores = kEnergy * MLX.maximum(qEnergy, Float(1e-12))
        } else {
            scores = kEnergy
        }
        eval(scores)
        let host = scores.asArray(Float.self)
        let ranked = (0 ..< half).sorted {
            let lhs = host[$0].isFinite ? host[$0] : -Float.infinity
            let rhs = host[$1].isFinite ? host[$1] : -Float.infinity
            return lhs == rhs ? $0 < $1 : lhs > rhs
        }
        let kept = Array(ranked.prefix(rF)).sorted()
        let invFreq = kept.map { pairIdx in
            Float(exp(-2.0 * Double(pairIdx) * log(Double(ropeBase)) / Double(rotaryDims)))
        }
        return (kept, invFreq)
    }

    package static func restoreOutputProjection(
        originalWeight: MLXArray,
        latentOutputs: MLXArray,
        referenceOutputs: MLXArray,
        ridge: Float = 1e-4
    ) -> MLXArray {
        let wOrig = originalWeight.asType(.float32)
        let oLat = latentOutputs.asType(.float32)
        let yRef = referenceOutputs.asType(.float32)
        let cols = oLat.dim(1)
        guard oLat.dim(0) > 0, cols == wOrig.dim(1), yRef.dim(0) == oLat.dim(0), yRef.dim(1) == wOrig.dim(0) else {
            return wOrig
        }
        let gram = matmul(oLat.T, oLat)
        let trace = gram.diagonal().sum().item(Float.self)
        let regScale = max(ridge * max(trace / Float(max(1, cols)), 1e-8), 1e-8)
        let reg = gram + MLXArray.eye(cols, dtype: .float32) * regScale
        let rhs = matmul(oLat.T, yRef)
        let solvedT = MLXLinalg.solve(reg, rhs, stream: .cpu)
        let candidate = solvedT.T
        let errBefore = MLX.sum(MLX.square(yRef - matmul(oLat, wOrig.T)))
        let errAfter = MLX.sum(MLX.square(yRef - matmul(oLat, candidate.T)))
        eval(candidate, errBefore, errAfter)
        let beforeVal = errBefore.item(Float.self)
        let afterVal = errAfter.item(Float.self)
        guard all(isFinite(candidate)).item(Bool.self),
              afterVal.isFinite, beforeVal.isFinite, afterVal <= beforeVal else {
            return wOrig
        }
        return candidate
    }
}
