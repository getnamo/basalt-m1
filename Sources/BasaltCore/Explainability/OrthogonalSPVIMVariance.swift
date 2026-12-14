import Foundation

package struct SPVIMWLSInput {
    package let design: [[Double]]
    package let targets: [Double]
    package let weights: [Double]
    package let interiorIndices: [Int]
}

package struct OrthogonalSPVIMContext {
    package let featureCount: Int
    package let plan: CoalitionSamplingPlan
    package let wlsInput: SPVIMWLSInput
    package let phi: [Double]
    package let ridge: Double
    package let boundaryIndices: (empty: Int, full: Int)
    package let boundaryDiff: Double
}

package enum OrthogonalSPVIMVariance {
    package static func compute(
        context ctx: OrthogonalSPVIMContext,
        perSampleValues: [[Double]]?
    ) throws(BasaltError) -> [Double] {
        let d = ctx.featureCount
        let needCoalVar = !ctx.plan.isExact && ctx.wlsInput.design.count > d
        let needDataVar = perSampleValues != nil && (perSampleValues?.count ?? 0) >= 2
        guard needCoalVar || needDataVar else {
            return Array(repeating: 0.0, count: d)
        }
        guard !ctx.wlsInput.design.isEmpty else {
            return Array(repeating: 0.0, count: d)
        }
        let hInv = try orthogonalHessianInverse(
            design: ctx.wlsInput.design,
            weights: ctx.wlsInput.weights,
            featureCount: d,
            ridge: ctx.ridge
        )
        var vars = Array(repeating: 0.0, count: d)
        if needCoalVar {
            let coalVar = coalitionSandwichDiagonal(ctx: ctx, hInv: hInv)
            for j in 0 ..< d { vars[j] += coalVar[j] }
        }
        if let matrix = perSampleValues, matrix.count >= 2 {
            let dataVar = dataInfluenceDiagonal(ctx: ctx, matrix: matrix, hInv: hInv)
            for j in 0 ..< d { vars[j] += dataVar[j] }
        }
        return vars.map { Foundation.sqrt(max(0.0, $0)) }
    }

    private static func helmertBasis(dim d: Int) -> [Double] {
        let cols = d - 1
        var q = Array(repeating: 0.0, count: d * cols)
        for c in 0 ..< cols {
            let denom = Foundation.sqrt(Double((c + 1) * (c + 2)))
            let pos = 1.0 / denom
            for r in 0 ... c {
                q[r * cols + c] = pos
            }
            q[(c + 1) * cols + c] = -Double(c + 1) / denom
        }
        return q
    }

    private static func orthogonalHessianInverse(
        design: [[Double]],
        weights: [Double],
        featureCount d: Int,
        ridge: Double
    ) throws(BasaltError) -> [Double] {
        let cols = d - 1
        let q = helmertBasis(dim: d)
        var projected = Array(repeating: 0.0, count: cols * cols)
        for (row, w) in zip(design, weights) where w > 0.0 {
            var qx = Array(repeating: 0.0, count: cols)
            for j in 0 ..< d where row[j] != 0.0 {
                let rBase = j * cols
                for c in 0 ..< cols { qx[c] += q[rBase + c] * row[j] }
            }
            for a in 0 ..< cols {
                for b in 0 ... a {
                    projected[a * cols + b] += w * qx[a] * qx[b]
                }
            }
        }
        let effRidge = max(ridge, 1e-10)
        for a in 0 ..< cols { projected[a * cols + a] += effRidge }
        let l = try choleskyFactor(lowerSymmetric: projected, size: cols)
        let mInv = invertFromCholesky(l: l, size: cols)
        return liftSymmetric(q: q, core: mInv, rows: d, cols: cols)
    }

    private static func choleskyFactor(lowerSymmetric a: [Double], size n: Int) throws(BasaltError) -> [Double] {
        var l = Array(repeating: 0.0, count: n * n)
        for i in 0 ..< n {
            for j in 0 ... i {
                var sum = a[i * n + j]
                for k in 0 ..< j { sum -= l[i * n + k] * l[j * n + k] }
                if i == j {
                    guard sum > 0.0, sum.isFinite else {
                        throw .inferenceError("global_importance: SPVIM orthogonalized Hessian is singular")
                    }
                    l[i * n + i] = Foundation.sqrt(sum)
                } else {
                    l[i * n + j] = sum / l[j * n + j]
                }
            }
        }
        return l
    }

    private static func invertFromCholesky(l: [Double], size n: Int) -> [Double] {
        var inv = Array(repeating: 0.0, count: n * n)
        for col in 0 ..< n {
            var y = Array(repeating: 0.0, count: n)
            for i in col ..< n {
                var sum = (i == col) ? 1.0 : 0.0
                for k in col ..< i { sum -= l[i * n + k] * y[k] }
                y[i] = sum / l[i * n + i]
            }
            for i in stride(from: n - 1, through: 0, by: -1) {
                var sum = y[i]
                for k in (i + 1) ..< n { sum -= l[k * n + i] * inv[k * n + col] }
                inv[i * n + col] = sum / l[i * n + i]
            }
        }
        return inv
    }

    private static func liftSymmetric(q: [Double], core: [Double], rows d: Int, cols c: Int) -> [Double] {
        var tmp = Array(repeating: 0.0, count: d * c)
        for i in 0 ..< d {
            for j in 0 ..< c {
                var sum = 0.0
                for k in 0 ..< c { sum += q[i * c + k] * core[k * c + j] }
                tmp[i * c + j] = sum
            }
        }
        var out = Array(repeating: 0.0, count: d * d)
        for i in 0 ..< d {
            for j in 0 ..< d {
                var sum = 0.0
                for k in 0 ..< c { sum += tmp[i * c + k] * q[j * c + k] }
                out[i * d + j] = sum
            }
        }
        return out
    }

    private static func coalitionSandwichDiagonal(ctx: OrthogonalSPVIMContext, hInv: [Double]) -> [Double] {
        let d = ctx.featureCount
        var meat = Array(repeating: 0.0, count: d * d)
        for rIdx in 0 ..< ctx.wlsInput.design.count {
            let row = ctx.wlsInput.design[rIdx]
            let w = ctx.wlsInput.weights[rIdx]
            var pred = 0.0
            for j in 0 ..< d { pred += row[j] * ctx.phi[j] }
            let resid = ctx.wlsInput.targets[rIdx] - pred
            let factor = w * resid * resid
            for i in 0 ..< d where row[i] != 0.0 {
                for j in 0 ... i where row[j] != 0.0 {
                    meat[i * d + j] += factor
                    if i != j { meat[j * d + i] += factor }
                }
            }
        }
        var diag = Array(repeating: 0.0, count: d)
        for j in 0 ..< d {
            var acc = 0.0
            for a in 0 ..< d {
                let ha = hInv[j * d + a]
                var inner = 0.0
                for b in 0 ..< d { inner += meat[a * d + b] * hInv[b * d + j] }
                acc += ha * inner
            }
            diag[j] = max(0.0, acc)
        }
        return diag
    }

    private static func dataInfluenceDiagonal(
        ctx: OrthogonalSPVIMContext,
        matrix: [[Double]],
        hInv: [Double]
    ) -> [Double] {
        let d = ctx.featureCount
        let n = matrix.count
        var eifMatrix = Array(repeating: 0.0, count: n * d)
        var meanEIF = Array(repeating: 0.0, count: d)
        for i in 0 ..< n {
            let sampleRow = matrix[i]
            let vEmptyI = sampleRow[ctx.boundaryIndices.empty]
            let vFullI = sampleRow[ctx.boundaryIndices.full]
            var grad = Array(repeating: 0.0, count: d)
            for (rIdx, coalIdx) in ctx.wlsInput.interiorIndices.enumerated() {
                let row = ctx.wlsInput.design[rIdx]
                let w = ctx.wlsInput.weights[rIdx]
                var pred = 0.0
                for j in 0 ..< d { pred += row[j] * ctx.phi[j] }
                let score = w * ((sampleRow[coalIdx] - vEmptyI) - pred)
                for j in 0 ..< d where row[j] != 0.0 { grad[j] += score }
            }
            let boundaryShift = ((vFullI - vEmptyI) - ctx.boundaryDiff) / Double(d)
            for j in 0 ..< d {
                var eif = boundaryShift
                for k in 0 ..< d { eif += hInv[j * d + k] * grad[k] }
                eifMatrix[i * d + j] = eif
                meanEIF[j] += eif
            }
        }
        let invN = 1.0 / Double(n)
        for j in 0 ..< d { meanEIF[j] *= invN }
        var diag = Array(repeating: 0.0, count: d)
        for j in 0 ..< d {
            var ss = 0.0
            for i in 0 ..< n {
                let delta = eifMatrix[i * d + j] - meanEIF[j]
                ss += delta * delta
            }
            diag[j] = max(0.0, ss / Double(n * (n - 1)))
        }
        return diag
    }
}
