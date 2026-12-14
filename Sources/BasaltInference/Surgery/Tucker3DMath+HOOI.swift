import Foundation
import MLX

extension Tucker3DMath {
    package static func realHOOI(
        tensor: MLXArray,
        ranks: (Int, Int, Int),
        iterations: Int = 6
    ) -> RealTuckerResult {
        let w = tensor.asType(.float32)
        let (d0, d1, d2) = (w.dim(0), w.dim(1), w.dim(2))
        let r0 = min(max(1, ranks.0), d0)
        let r1 = min(max(1, ranks.1), d1)
        let r2 = min(max(1, ranks.2), d2)

        var u0 = topLeftSingularVectors(matrix: mode0Unfold(w), rank: r0)
        var u1 = topLeftSingularVectors(matrix: mode1Unfold(w), rank: r1)
        var u2 = topLeftSingularVectors(matrix: mode2Unfold(w), rank: r2)

        let iters = max(1, iterations)
        for _ in 0 ..< iters {
            let y0 = mode2Product(mode1Product(w, matrix: u1.T), matrix: u2.T)
            u0 = topLeftSingularVectors(matrix: mode0Unfold(y0), rank: r0)

            let y1 = mode2Product(mode0Product(w, matrix: u0.T), matrix: u2.T)
            u1 = topLeftSingularVectors(matrix: mode1Unfold(y1), rank: r1)

            let y2 = mode1Product(mode0Product(w, matrix: u0.T), matrix: u1.T)
            u2 = topLeftSingularVectors(matrix: mode2Unfold(y2), rank: r2)
        }

        let core = mode2Product(mode1Product(mode0Product(w, matrix: u0.T), matrix: u1.T), matrix: u2.T)
        eval(core, u0, u1, u2)
        return RealTuckerResult(core: core, u0: u0, u1: u1, u2: u2)
    }

    package static func complexGaugeHOOI(
        whitenedKey: MLXArray,
        whitenedQuery: MLXArray?,
        rotaryDims: Int,
        ropeBase: Float,
        ranks: (rH: Int, rR: Int, rIn: Int),
        iterations: Int = 6
    ) -> ComplexGaugeTuckerResult {
        let half = rotaryDims / 2
        let (kvHeads, _, dIn) = (whitenedKey.dim(0), whitenedKey.dim(1), whitenedKey.dim(2))
        let rH = min(max(1, ranks.rH), kvHeads)
        let rF = min(max(1, ranks.rR / 2), half)
        let rIn = min(max(1, ranks.rIn), dIn)

        let selection = selectRoPEPairs(
            whitenedKey: whitenedKey,
            whitenedQuery: whitenedQuery,
            rotaryDims: rotaryDims,
            keepPairs: rF,
            ropeBase: ropeBase
        )
        let pairIdx = MLXArray(selection.indices.map(Int32.init))
        let zRe = whitenedKey[0..., 0 ..< half, 0...].take(pairIdx, axis: 1).asType(.float32)
        let zIm = whitenedKey[0..., half ..< rotaryDims, 0...].take(pairIdx, axis: 1).asType(.float32)

        var (uHRe, uHIm) = topComplexLeftSingularVectors(
            re: zRe.reshaped([kvHeads, rF * dIn]),
            im: zIm.reshaped([kvHeads, rF * dIn]),
            rank: rH
        )
        let m2Init = concatenated([
            zRe.transposed(2, 0, 1).reshaped([dIn, kvHeads * rF]),
            zIm.transposed(2, 0, 1).reshaped([dIn, kvHeads * rF]),
        ], axis: 1)
        var uIn = topLeftSingularVectors(matrix: m2Init, rank: rIn)

        let iters = max(1, iterations)
        for _ in 0 ..< iters {
            let y0Re = matmul(zRe.reshaped([kvHeads * rF, dIn]), uIn).reshaped([kvHeads, rF * rIn])
            let y0Im = matmul(zIm.reshaped([kvHeads * rF, dIn]), uIn).reshaped([kvHeads, rF * rIn])
            (uHRe, uHIm) = topComplexLeftSingularVectors(re: y0Re, im: y0Im, rank: rH)

            let (y2Re, y2Im) = complexHermitianMatmul(
                uHRe, uHIm,
                zRe.reshaped([kvHeads, rF * dIn]),
                zIm.reshaped([kvHeads, rF * dIn])
            )
            let y2Unfold = concatenated([
                y2Re.reshaped([rH * rF, dIn]).T,
                y2Im.reshaped([rH * rF, dIn]).T,
            ], axis: 1)
            uIn = topLeftSingularVectors(matrix: y2Unfold, rank: rIn)
        }

        let (projHRe, projHIm) = complexHermitianMatmul(
            uHRe, uHIm,
            zRe.reshaped([kvHeads, rF * dIn]),
            zIm.reshaped([kvHeads, rF * dIn])
        )
        let coreRe = matmul(projHRe.reshaped([rH * rF, dIn]), uIn).reshaped([rH, rF, rIn])
        let coreIm = matmul(projHIm.reshaped([rH * rF, dIn]), uIn).reshaped([rH, rF, rIn])
        eval(coreRe, coreIm, uHRe, uHIm, uIn)
        return ComplexGaugeTuckerResult(
            coreRe: coreRe,
            coreIm: coreIm,
            uHRe: uHRe,
            uHIm: uHIm,
            uIn: uIn,
            keptPairIndices: selection.indices,
            invFreqSubset: selection.invFreqSubset
        )
    }
}

extension Tucker3DMath {
    package static func topLeftSingularVectors(matrix: MLXArray, rank: Int) -> MLXArray {
        let m = matrix.asType(.float32)
        let (rows, cols) = (m.dim(0), m.dim(1))
        let r = min(max(1, rank), rows)
        if rows > 512 && cols < rows && r <= cols {
            let small = matmul(m.T, m)
            let sym = 0.5 * (small + small.T)
            let (vals, vecs) = MLXLinalg.eigh(sym, stream: .cpu)
            eval(vals, vecs)
            let hostVals = vals.asArray(Float.self)
            let maxLam = max(hostVals.max() ?? 0, 1e-12)
            let posIndices = (0 ..< cols).reversed().filter { hostVals[$0] > 1e-10 * maxLam }
            let takeCount = min(r, posIndices.count)
            if takeCount == r {
                let idxArr = MLXArray(Array(posIndices.prefix(r)).map(Int32.init))
                let vR = vecs.take(idxArr, axis: 1)
                let invSqrt = MLX.reciprocal(MLX.sqrt(vals.take(idxArr, axis: 0))).reshaped([1, r])
                let uR = matmul(m, vR) * invSqrt
                eval(uR)
                return uR
            }
        }
        let gram = matmul(m, m.T)
        let sym = 0.5 * (gram + gram.T)
        let (_, eigVecs) = MLXLinalg.eigh(sym, stream: .cpu)
        let picked = (0 ..< r).map { rows - 1 - $0 }
        let out = eigVecs.take(MLXArray(picked.map(Int32.init)), axis: 1)
        eval(out)
        return out
    }

    package static func topComplexLeftSingularVectors(
        re: MLXArray,
        im: MLXArray,
        rank: Int
    ) -> (re: MLXArray, im: MLXArray) {
        let rows = re.dim(0)
        let r = min(max(1, rank), rows)
        let gReRaw = matmul(re, re.T) + matmul(im, im.T)
        let gImRaw = matmul(im, re.T) - matmul(re, im.T)
        let gRe = 0.5 * (gReRaw + gReRaw.T)
        let gIm = 0.5 * (gImRaw - gImRaw.T)
        let top = concatenated([gRe, -gIm], axis: 1)
        let bot = concatenated([gIm, gRe], axis: 1)
        let realSym = concatenated([top, bot], axis: 0)
        let (_, eigVecs) = MLXLinalg.eigh(0.5 * (realSym + realSym.T), stream: .cpu)
        eval(eigVecs)
        let host = eigVecs.asArray(Float.self)
        let total = 2 * rows
        var colsRe: [[Double]] = []
        var colsIm: [[Double]] = []
        for col in stride(from: total - 1, through: 0, by: -1) where colsRe.count < r {
            let a = (0 ..< rows).map { Double(host[$0 * total + col]) }
            let b = (0 ..< rows).map { Double(host[(rows + $0) * total + col]) }
            appendComplexOrthonormalColumn(candRe: a, candIm: b, colsRe: &colsRe, colsIm: &colsIm)
        }
        for fallback in 0 ..< rows where colsRe.count < r {
            var e = [Double](repeating: 0, count: rows)
            e[fallback] = 1
            appendComplexOrthonormalColumn(candRe: e, candIm: [Double](repeating: 0, count: rows), colsRe: &colsRe, colsIm: &colsIm)
        }
        return stackComplexColumns(colsRe: colsRe, colsIm: colsIm, rows: rows, rank: r)
    }

    private static func appendComplexOrthonormalColumn(
        candRe: [Double],
        candIm: [Double],
        colsRe: inout [[Double]],
        colsIm: inout [[Double]]
    ) {
        var vRe = candRe
        var vIm = candIm
        let n = vRe.count
        let initNormSq = zip(vRe, vIm).reduce(0.0) { $0 + $1.0 * $1.0 + $1.1 * $1.1 }
        guard initNormSq > 1e-14 else { return }
        for _ in 0 ..< 2 {
            for idx in 0 ..< colsRe.count {
                let uRe = colsRe[idx]
                let uIm = colsIm[idx]
                var dotRe = 0.0
                var dotIm = 0.0
                for j in 0 ..< n {
                    dotRe += uRe[j] * vRe[j] + uIm[j] * vIm[j]
                    dotIm += uRe[j] * vIm[j] - uIm[j] * vRe[j]
                }
                for j in 0 ..< n {
                    vRe[j] -= dotRe * uRe[j] - dotIm * uIm[j]
                    vIm[j] -= dotRe * uIm[j] + dotIm * uRe[j]
                }
            }
        }
        let normSq = zip(vRe, vIm).reduce(0.0) { $0 + $1.0 * $1.0 + $1.1 * $1.1 }
        guard normSq > max(1e-6 * initNormSq, 1e-12) else { return }
        let inv = 1.0 / normSq.squareRoot()
        colsRe.append(vRe.map { $0 * inv })
        colsIm.append(vIm.map { $0 * inv })
    }

    private static func stackComplexColumns(
        colsRe: [[Double]],
        colsIm: [[Double]],
        rows: Int,
        rank: Int
    ) -> (re: MLXArray, im: MLXArray) {
        var flatRe = [Float](repeating: 0, count: rows * rank)
        var flatIm = [Float](repeating: 0, count: rows * rank)
        for col in 0 ..< rank {
            for row in 0 ..< rows {
                flatRe[row * rank + col] = Float(colsRe[col][row])
                flatIm[row * rank + col] = Float(colsIm[col][row])
            }
        }
        return (MLXArray(flatRe, [rows, rank]), MLXArray(flatIm, [rows, rank]))
    }
}
