import Foundation
import MLX
import MLXNN
import MLXOptimizers
import BasaltCore

extension GaLoreOptimizer {
    public func applySingle(
        gradient: MLXArray,
        parameter: MLXArray,
        state: State?
    ) -> (MLXArray, State) {
        let g32 = gradient.asType(.float32)
        let p32 = parameter.asType(.float32)
        var next = state ?? newState(parameter: parameter)
        let orientation = GaLoreMath.orientation(rows: p32.dim(0), cols: p32.dim(1))
        let gCanon = orientation == .right ? g32.transposed(1, 0) : g32
        let stepIndex = next.cachedStep
        if stepIndex % config.updateProjGap == 0 || next.projector == nil {
            refreshProjector(&next, gradient: gCanon)
        }
        let projector = next.projector ?? GaLoreQuantizedCodec.packProjector(
            MLXArray.eye(next.rows, dtype: .float32)[0..., 0 ..< next.cachedRank],
            bits: config.projectorBits
        )
        let pMat = GaLoreQuantizedCodec.unpackProjector(projector)
        let projectedGrad = matmul(pMat.transposed(1, 0), gCanon)
        let nextStep = stepIndex + 1
        next.cachedStep = nextStep
        next.step = MLXArray(Int32(nextStep))
        let normed = stepProjectedMoments(&next, projectedGrad: projectedGrad, step: nextStep)
        let projectedUpdate = config.scale * matmul(pMat, normed)
        let delta = orientation == .right ? projectedUpdate.transposed(1, 0) : projectedUpdate
        let decayed = weightDecay != 0 ? p32 * (1 - learningRate * weightDecay) : p32
        let updated = (decayed - learningRate * delta).asType(parameter.dtype)
        return (updated, next)
    }

    static func leftSingularBasis(_ gradient: MLXArray) -> (u: MLXArray, s: MLXArray) {
        let mEff = gradient.dim(0)
        let nEff = gradient.dim(1)
        guard nEff > max(mEff, 256) else {
            let (u, s, _) = MLX.svd(gradient, stream: .cpu)
            eval(u, s)
            return (u, s)
        }
        let maxAbsArray = MLX.abs(gradient).max().asType(.float32)
        eval(maxAbsArray)
        let scale = maxAbsArray.item(Float.self)
        guard scale.isFinite && scale > 0 else {
            return (MLXArray.eye(mEff, dtype: .float32), MLXArray.zeros([mEff], dtype: .float32))
        }
        let scaled = gradient / MLXArray(scale)
        let gram = matmul(scaled, scaled.transposed(1, 0))
        let sym = Float(0.5) * (gram + gram.transposed(1, 0))
        let (eigvals, eigvecs) = MLXLinalg.eigh(sym, stream: .cpu)
        let order = argSort(-eigvals, axis: 0)
        let orderedVecs = take(eigvecs, order, axis: 1)
        let orderedVals = take(eigvals, order, axis: 0)
        let s = MLX.sqrt(MLX.maximum(orderedVals, MLXArray(Float(0)))) * MLXArray(scale)
        eval(orderedVecs, s)
        return (orderedVecs, s)
    }

    private func refreshProjector(_ entry: inout State, gradient: MLXArray) {
        let (u, s) = Self.leftSingularBasis(gradient)
        let mEff = entry.rows
        let maxRank = min(config.rank, mEff)
        let targetRank: Int
        if config.adaptiveRank {
            let sHost = s.asType(.float32).asArray(Float.self)
            targetRank = GaLoreMath.adaptedRank(
                singularValues: sHost,
                currentRank: entry.cachedRank,
                minRank: config.effectiveMinRank(maxRank: maxRank),
                maxRank: maxRank
            )
        } else {
            targetRank = maxRank
        }
        if targetRank != entry.cachedRank {
            entry.m = GaLoreQuantizedCodec.resizeMoment(entry.m, newRows: targetRank, isSigned: true)
            entry.v = GaLoreQuantizedCodec.resizeMoment(entry.v, newRows: targetRank, isSigned: false)
            entry.cachedRank = targetRank
            entry.dims = MLXArray([Int32(mEff), Int32(entry.cols), Int32(targetRank)])
        }
        let rawBasis = u[0..., 0 ..< targetRank]
        let canonical = SOAPOptimizer.canonicalizeColumns(rawBasis)
        let packed = GaLoreQuantizedCodec.packProjector(canonical, bits: config.projectorBits)
        eval(packed.innerState())
        entry.projector = packed
    }

    private func stepProjectedMoments(
        _ entry: inout State,
        projectedGrad: MLXArray,
        step: Int
    ) -> MLXArray {
        let prevM = GaLoreQuantizedCodec.dequantizeMoment(entry.m)
        let prevV = GaLoreQuantizedCodec.dequantizeMoment(entry.v)
        let mNew = config.beta1 * prevM + (1 - config.beta1) * projectedGrad
        let vNew = config.beta2 * prevV + (1 - config.beta2) * (projectedGrad * projectedGrad)
        entry.m = GaLoreQuantizedCodec.quantizeMoment(mNew, bits: config.stateBits, isSigned: true)
        entry.v = GaLoreQuantizedCodec.quantizeMoment(vNew, bits: config.stateBits, isSigned: false)
        let bc1 = biasCorrection ? Float(1.0 - Foundation.pow(Double(config.beta1), Double(step))) : 1.0
        let bc2 = biasCorrection ? Float(1.0 - Foundation.pow(Double(config.beta2), Double(step))) : 1.0
        let mHat = mNew / max(bc1, Float(1e-12))
        let vHat = vNew / max(bc2, Float(1e-12))
        return mHat / (MLX.sqrt(vHat) + config.eps)
    }
}
