import BasaltEnvs
import BasaltSolver
import Foundation
import MLX
import MLXNN
import MLXOptimizers

public enum SolverDecodeError: Error, Sendable, Equatable {
    case emptyLegalMask
    case batchSizeMismatch
}

public struct SystemTwoInput {
    public let zCond: MLXArray
    public let zSub: MLXArray
    public let z0Goal: MLXArray
    public let motivation: MLXArray

    public init(zCond: MLXArray, zSub: MLXArray, z0Goal: MLXArray, motivation: MLXArray) {
        self.zCond = zCond
        self.zSub = zSub
        self.z0Goal = z0Goal
        self.motivation = motivation
    }
}

public struct SystemTwoForwardOutput {
    public let zTildeCond: MLXArray
    public let zTildeSub: MLXArray
    public let delta: MLXArray
    public let operatorVector: MLXArray
    public let expertOutputsNormalized: MLXArray
    public let router: RouterOutput
    public let value: MLXArray
    public let dWin: MLXArray
    public let dLoss: MLXArray
    public let updatedSubgoal: MLXArray
}

public final class SolverSystemTwoModel: Module {
    @ModuleInfo(key: "phase1") public var phase1: SolverDualLatentModel
    @ModuleInfo(key: "router") public var router: CognitiveRouter
    @ModuleInfo(key: "tactical_experts") public var tacticalExperts: [TacticalExpert]
    @ModuleInfo(key: "structural_experts") public var structuralExperts: [StructuralExpert]
    @ModuleInfo(key: "subgoal_expert") public var subgoalExpert: SubgoalExpertModule
    @ModuleInfo(key: "verifier") public var verifier: VerifierModule
    @ModuleInfo(key: "goal_projector") public var goalProjector: Linear

    public var freezeActionHead: Bool {
        didSet {
            if freezeActionHead { phase1.actionClassifier.freeze() } else { phase1.actionClassifier.unfreeze() }
        }
    }

    public init(
        phase1: SolverDualLatentModel,
        routerConfig: SystemTwoRouterConfig = SystemTwoRouterConfig(),
        freezeActionHead: Bool = true
    ) {
        let cfg = phase1.config
        let d = cfg.latentDimensions
        self.freezeActionHead = freezeActionHead
        _phase1.wrappedValue = phase1
        _router.wrappedValue = CognitiveRouter(config: cfg, routerConfig: routerConfig)
        _tacticalExperts.wrappedValue = (0 ..< routerConfig.tacticalCount).map { _ in TacticalExpert(config: cfg) }
        _structuralExperts.wrappedValue = (0 ..< routerConfig.structuralCount).map { _ in StructuralExpert(config: cfg) }
        _subgoalExpert.wrappedValue = SubgoalExpertModule(config: cfg)
        _verifier.wrappedValue = VerifierModule(config: cfg)
        _goalProjector.wrappedValue = Linear(d, d)
        super.init()
        if freezeActionHead { phase1.actionClassifier.freeze() }
    }

    public func projectGoalToConditionSpace(_ zGoal: MLXArray) -> MLXArray {
        SolverMath.rmsNorm0(goalProjector(zGoal.asType(.float32)))
    }

    public func freezePhaseOneBackbone(unfreezeCrossSynth: Bool = true) {
        phase1.condEncoder.freeze()
        phase1.emaCondEncoder.freeze()
        phase1.goalEncoder.freeze()
        phase1.inverseModel.freeze()
        phase1.actionEncoder.freeze()
        phase1.turnPredictor.freeze()
        phase1.predictor.freeze()
        if unfreezeCrossSynth { phase1.crossSynth.unfreeze() } else { phase1.crossSynth.freeze() }
        if freezeActionHead { phase1.actionClassifier.freeze() } else { phase1.actionClassifier.unfreeze() }
    }

    public func forward(
        input: SystemTwoInput,
        bankS: OnlineSphericalEMeansBank,
        bankO: OnlineSphericalEMeansBank
    ) -> SystemTwoForwardOutput {
        let shiftCol = input.motivation.asType(.float32)[0..., 2]
        let hasShift = (shiftCol .> MLXArray(Float(0.5))).any().item(Bool.self)
        return forwardStep(input: input, bankS: bankS, bankO: bankO, subgoalActive: hasShift)
    }

    public func forwardStep(
        input: SystemTwoInput,
        bankS: OnlineSphericalEMeansBank,
        bankO: OnlineSphericalEMeansBank,
        subgoalActive: Bool
    ) -> SystemTwoForwardOutput {
        let zc = input.zCond.asType(.float32)
        let zs = input.zSub.asType(.float32)
        let cross = phase1.crossSynth(zCond: zc, hSubTemplate: zs.expandedDimensions(axis: 1))
        let zTildeC = cross.zTildeCond
        let zTildeS = cross.zTildeSub
        let delta = cross.delta

        let qS = bankS.assign(delta).soft.asType(.float32)
        let mot = input.motivation.asType(.float32)
        let routerIn = concatenated([zTildeC, zTildeS, delta, qS, mot], axis: -1)
        let rOut = router(routerIn, focus: mot[0..., 0])

        let bankCentroids = bankO.isInitialized ? bankO.centroids() : SolverMath.l2Normalize(MLXArray.ones([bankO.config.clusters, phase1.config.operatorDimensions], dtype: .float32))
        var normExperts: [MLXArray] = []
        normExperts.reserveCapacity(router.expertCount)
        for expert in tacticalExperts {
            normExperts.append(SolverMath.l2Normalize(expert(zTildeCond: zTildeC, delta: delta)))
        }
        for expert in structuralExperts {
            normExperts.append(SolverMath.l2Normalize(expert(zTildeCond: zTildeC, delta: delta, bankCentroids: bankCentroids)))
        }
        let stacked = concatenated(normExperts.map { $0.expandedDimensions(axis: 1) }, axis: 1)
        let oVec = Self.assembleOperator(
            normalizedExperts: stacked,
            selectedIndices: rOut.selectedIndices,
            mixtureWeights: rOut.mixtureWeights)

        let valOut = verifier(zTildeCond: zTildeC, zTildeSub: zTildeS, delta: delta)
        let nextSub: MLXArray
        if subgoalActive {
            let projectedGoal = projectGoalToConditionSpace(input.z0Goal)
            let zGoalCond = projectedGoal.dim(0) == zc.dim(0)
                ? projectedGoal
                : MLX.broadcast(projectedGoal, to: [zc.dim(0), zc.dim(1)])
            let proposed = subgoalExpert(zCond: zc, zSub: zs, zGoalCond: zGoalCond)
            let maskCol = (mot[0..., 2] .> MLXArray(Float(0.5))).expandedDimensions(axis: -1)
            nextSub = MLX.where(maskCol, proposed, zs)
        } else {
            nextSub = zs
        }

        return SystemTwoForwardOutput(
            zTildeCond: zTildeC, zTildeSub: zTildeS, delta: delta,
            operatorVector: oVec, expertOutputsNormalized: stacked,
            router: rOut, value: valOut.value, dWin: valOut.dWin, dLoss: valOut.dLoss,
            updatedSubgoal: nextSub
        )
    }

    public static func assembleOperator(
        normalizedExperts: MLXArray,
        selectedIndices: MLXArray,
        mixtureWeights: MLXArray
    ) -> MLXArray {
        let picked = takeAlong(normalizedExperts, stopGradient(selectedIndices).expandedDimensions(axis: -1), axis: 1)
        let raw = MLX.sum(picked * mixtureWeights.expandedDimensions(axis: -1), axis: 1)
        let rawNorm = MLX.sqrt(MLX.sum(raw * raw, axis: -1, keepDims: true))
        let bestPos = stopGradient(argMax(mixtureWeights, axis: -1)).expandedDimensions(axis: -1).expandedDimensions(axis: -1)
        let bestVec = takeAlong(picked, bestPos, axis: 1).squeezed(axis: 1)
        let safeNormed = raw / MLX.maximum(rawNorm, MLXArray(Float(1e-12)))
        return MLX.where(rawNorm .>= MLXArray(Float(1e-6)), safeNormed, bestVec)
    }

    public func decodePolicy(operatorVector: MLXArray, legalMasks: [ActionMask]) throws -> (logits: MLXArray, probs: MLXArray) {
        let b = operatorVector.dim(0)
        guard legalMasks.count == b else { throw SolverDecodeError.batchSizeMismatch }
        let actionCount = phase1.config.actionCount
        var maskArray = [Bool](repeating: false, count: b * actionCount)
        for (row, mask) in legalMasks.enumerated() {
            guard !mask.isEmpty else { throw SolverDecodeError.emptyLegalMask }
            mask.forEach { act in
                if act >= 0, act < actionCount { maskArray[row * actionCount + act] = true }
            }
        }
        let rawLogits = phase1.actionClassifier(operatorVector).asType(.float32)
        let boolTensor = MLXArray(maskArray).reshaped(b, actionCount)
        let masked = MLX.where(boolTensor, rawLogits, MLXArray(-Float.infinity, dtype: .float32))
        return (masked, softmax(masked, axis: -1))
    }
}
