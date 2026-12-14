import BasaltSolver
import Foundation
import MLX
import MLXNN

public enum SolverRegularizerKind: String, Sendable, Equatable, CaseIterable {
    case vicreg
    case sigreg
}

public struct SolverLossBreakdown {
    public let total: MLXArray
    public let pred: MLXArray
    public let reg: MLXArray
    public let act: MLXArray
    public let prior: MLXArray
    public let turn: MLXArray
    public let goal: MLXArray
}

public struct SolverLossWeights: Sendable, Equatable {
    public var lambdaReg: Float = 0.04
    public var lambdaAct: Float = 0.25
    public var lambdaPrior: Float = 0.5
    public var lambdaTurn: Float = 0.1
    public var lambdaGoal: Float = 0.5
    public var lambdaMean: Float = 25.0
    public var gammaRollout: Float = 0.85
    public var betaCommit: Float = 0.25
    public var goalMargin: Float = 0.02
    public var sideMargin: Float = 0.2
    public var lostMargin: Float = 0.5
    public var regularizer: SolverRegularizerKind = .vicreg

    public init() {}
}

public enum SolverLosses {
    public static func maskedMean(_ values: MLXArray, mask: MLXArray) -> MLXArray {
        let w = mask.asType(.float32)
        let sumW = MLX.sum(w)
        let active = sumW .> MLXArray(Float(0))
        let ratio = MLX.sum(values.asType(.float32) * w) / MLX.maximum(sumW, MLXArray(Float(1.0)))
        return MLX.where(active, ratio, MLXArray(Float(0)))
    }

    public static func vicRegLoss(_ z: MLXArray, lambdaMean: Float = 25.0) -> MLXArray {
        let f = z.asType(.float32)
        let n = max(2, f.dim(0))
        let d = max(2, f.dim(1))
        let meanVec = MLX.mean(f, axis: 0, keepDims: true)
        let meanPenalty = MLXArray(lambdaMean) * MLX.mean(meanVec * meanVec)
        let centered = f - meanVec
        let variance = MLX.sum(centered * centered, axis: 0) / MLXArray(Float(n - 1))
        let std = MLX.sqrt(variance + MLXArray(Float(1e-4)))
        let varLoss = MLXArray(Float(25.0)) * MLX.mean(MLX.maximum(MLXArray(Float(0)), MLXArray(Float(1)) - std))
        let cov = matmul(centered.swappedAxes(-1, -2), centered) / MLXArray(Float(n - 1))
        let eye = MLXArray.identity(d, type: Float.self)
        let offDiag = cov * (MLXArray(Float(1)) - eye)
        let covLoss = MLX.sum(offDiag * offDiag) / MLXArray(Float(d * (d - 1)))
        return varLoss + covLoss + meanPenalty
    }

    public static func sigRegLoss(_ z: MLXArray, sliceCount: Int = 256, knotCount: Int = 17, maxKnot: Float = 3.0, seed: UInt64 = 42) -> MLXArray {
        let f = z.asType(.float32)
        let d = f.dim(1)
        let raw = MLXRandom.normal([d, sliceCount], dtype: .float32, key: MLXRandom.key(seed))
        let u = raw / MLX.maximum(MLX.sqrt(MLX.sum(raw * raw, axis: 0, keepDims: true)), MLXArray(Float(1e-9)))
        let proj = matmul(f, u)
        let step = maxKnot / Float(knotCount - 1)
        let knots = (0 ..< knotCount).map { Float($0) * step }
        let weights = (0 ..< knotCount).map { idx -> Float in
            let trap: Float = (idx == 0 || idx == knotCount - 1) ? 1.0 : 2.0
            let t = knots[idx]
            return trap * step * exp(-t * t / 2.0)
        }
        let tArr = MLXArray(knots).reshaped(1, 1, knotCount)
        let wArr = MLXArray(weights).reshaped(1, knotCount)
        let targetCF = MLX.exp(MLXArray(Float(-0.5)) * tArr * tArr).squeezed(axis: 0)
        let angles = proj.expandedDimensions(axes: [-1]) * tArr
        let cosMean = MLX.mean(MLX.cos(angles), axis: 0)
        let sinMean = MLX.mean(MLX.sin(angles), axis: 0)
        let sqDist = (cosMean - targetCF).square() + sinMean.square()
        return MLX.mean(MLX.sum(sqDist * wArr, axis: -1))
    }

    public static func coordinateMSE(_ a: MLXArray, _ b: MLXArray) -> MLXArray {
        MLX.mean((a.asType(.float32) - b.asType(.float32)).square(), axis: -1)
    }

    public static func predictionLoss(
        model: SolverDualLatentModel,
        zOnlineSeq: [MLXArray],
        zBarSeq: [MLXArray],
        batch: DualLatentBatchTensors,
        rolloutHorizon: Int,
        gamma: Float
    ) -> MLXArray {
        let z0 = zOnlineSeq[0]
        let u1 = model.inverseModel(zStart: z0, zEnd: zBarSeq[1], horizon: 1)
        let pred1 = model.predictor.step(z: z0, operatorVector: u1)
        let teacherLoss = maskedMean(coordinateMSE(pred1, zBarSeq[1]), mask: batch.validTransition[0..., 0])

        var openNum = MLXArray(Float(0))
        var openDenom = MLXArray(Float(0))
        var zRoll = z0
        let kLimit = min(rolloutHorizon, zBarSeq.count - 1)
        var weight: Float = 1.0
        for k in 1 ... kLimit {
            let aIdx = batch.actions[0..., k - 1]
            let uHatStop = stopGradient(model.actionEncoder.encodeSingle(z: stopGradient(zRoll), actions: aIdx))
            zRoll = model.predictor.step(z: zRoll, operatorVector: uHatStop)
            let wMask = batch.validTransition[0..., k - 1] * MLXArray(weight)
            openNum = openNum + MLX.sum(coordinateMSE(zRoll, zBarSeq[k]) * wMask)
            openDenom = openDenom + MLX.sum(wMask)
            weight *= gamma
        }
        let openLoss = MLX.where(openDenom .> MLXArray(Float(0)), openNum / MLX.maximum(openDenom, MLXArray(Float(1e-6))), MLXArray(Float(0)))

        var macroSum = MLXArray(Float(0))
        for (slot, m) in PhaseOneBatch.macroHorizons.enumerated() where m < zBarSeq.count {
            let uMac = model.inverseModel(zStart: z0, zEnd: zBarSeq[m], horizon: m)
            let uHatMac = stopGradient(model.actionEncoder.encodeMacro(z: stopGradient(z0), actionSequence: batch.actions[0..., 0 ..< m], horizon: m))
            let errInv = coordinateMSE(model.predictor.macroStep(z: z0, operatorVector: uMac, horizon: m), zBarSeq[m])
            let errOpen = coordinateMSE(model.predictor.macroStep(z: z0, operatorVector: uHatMac, horizon: m), zBarSeq[m])
            let pairErr = MLXArray(Float(0.5)) * (errInv + errOpen)
            macroSum = macroSum + maskedMean(pairErr, mask: batch.validMacro[0..., slot])
        }
        let macroLoss = macroSum / MLXArray(Float(PhaseOneBatch.macroHorizons.count))
        return teacherLoss + openLoss + macroLoss
    }

    public static func priorAndActionLoss(
        model: SolverDualLatentModel,
        zOnlineSeq: [MLXArray],
        zBarSeq: [MLXArray],
        batch: DualLatentBatchTensors,
        betaCommit: Float
    ) -> (prior: MLXArray, action: MLXArray, u1: MLXArray, uHat1: MLXArray) {
        let z0 = zOnlineSeq[0]
        let u1 = model.inverseModel(zStart: z0, zEnd: zBarSeq[1], horizon: 1)
        let uHat1 = model.actionEncoder.encodeSingle(z: stopGradient(z0), actions: batch.actions[0..., 0])
        let m1Mask = batch.validTransition[0..., 0]
        let p1 = MLX.sum((stopGradient(u1) - uHat1).square(), axis: -1)
            + MLXArray(betaCommit) * MLX.sum((u1 - stopGradient(uHat1)).square(), axis: -1)
        var priorSum = maskedMean(p1, mask: m1Mask)

        for (slot, m) in PhaseOneBatch.macroHorizons.enumerated() where m < zBarSeq.count {
            let uM = model.inverseModel(zStart: z0, zEnd: zBarSeq[m], horizon: m)
            let uHatM = model.actionEncoder.encodeMacro(z: stopGradient(z0), actionSequence: batch.actions[0..., 0 ..< m], horizon: m)
            let pm = MLX.sum((stopGradient(uM) - uHatM).square(), axis: -1)
                + MLXArray(betaCommit) * MLX.sum((uM - stopGradient(uHatM)).square(), axis: -1)
            priorSum = priorSum + maskedMean(pm, mask: batch.validMacro[0..., slot])
        }
        let logits = model.actionClassifier(u1)
        let ce = crossEntropy(logits: logits, targets: batch.actions[0..., 0], reduction: .none)
        let actLoss = maskedMean(ce, mask: m1Mask)
        return (priorSum / MLXArray(Float(4)), actLoss, u1, uHat1)
    }

    public static func turnLoss(
        model: SolverDualLatentModel,
        z0: MLXArray,
        uHat1: MLXArray,
        batch: DualLatentBatchTensors,
        lambdaTurn: Float
    ) -> MLXArray {
        guard lambdaTurn > 0 else { return MLXArray(Float(0)) }
        let logit = model.turnPredictor.logits(z: stopGradient(z0), uHat: uHat1)
        let sameSideTarget = MLXArray(Float(1)) - batch.turnChanged[0..., 0]
        let bce = binaryCrossEntropy(logits: logit, targets: sameSideTarget, withLogits: true, reduction: .none)
        let rareWeight = MLXArray(Float(1)) + MLXArray(Float(25)) * sameSideTarget
        return maskedMean(bce * rareWeight, mask: batch.validTransition[0..., 0])
    }
}
