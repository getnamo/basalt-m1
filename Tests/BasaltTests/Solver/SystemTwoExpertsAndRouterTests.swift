import BasaltCore
import BasaltEnvs
import BasaltSolver
@testable import BasaltSolverMLX
import Foundation
import MLX
import MLXNN
import MLXOptimizers
import Testing

@Suite("TS-04 Cognitive Router, Heterogeneous Experts, Load Balancing, and Decoder")
struct SystemTwoExpertsAndRouterTests {
    static func tinySetup(tacCount: Int = 2, refCount: Int = 2) -> (SolverSystemTwoModel, OnlineSphericalEMeansBank, OnlineSphericalEMeansBank) {
        var cfg = SolverModelConfig(spec: Checkers.spec)
        cfg.latentDimensions = 32
        cfg.operatorDimensions = 16
        cfg.attentionHeads = 4
        let p1 = SolverDualLatentModel(config: cfg, condLayers: 1, goalLayers: 1)
        let bankS = OnlineSphericalEMeansBank(config: SphericalEMeansConfig(clusters: 8, dimensions: 32, totalSteps: 20))
        let bankO = OnlineSphericalEMeansBank(config: SphericalEMeansConfig(clusters: 8, dimensions: 16, totalSteps: 20))
        bankS.update(MLXRandom.normal([32, 32], dtype: .float32, key: MLXRandom.key(1)))
        bankO.update(MLXRandom.normal([32, 16], dtype: .float32, key: MLXRandom.key(2)))
        eval(bankS.sums, bankS.weights, bankO.sums, bankO.weights)
        let sys2 = SolverSystemTwoModel(
            phase1: p1,
            routerConfig: SystemTwoRouterConfig(ksClusters: 8, tacticalCount: tacCount, structuralCount: refCount))
        sys2.freezePhaseOneBackbone(unfreezeCrossSynth: true)
        return (sys2, bankS, bankO)
    }

    @Test("Float32 log-space TopK avoids 0/0 NaNs at logit gap >= 105, and b^load shifts selection without mutating s_t or H^route")
    func routerLogSpaceTopKAndBiasIsolation() {
        let (sys2, _, _) = Self.tinySetup()
        let x = MLXRandom.normal([4, sys2.router.inputDimensions], dtype: .float32, key: MLXRandom.key(3))
        let focus = MLXArray([Float(0.95), 0.95, 0.95, 0.95])
        let w = sys2.router.proj2.weight
        var extremeW = [Float](repeating: 0, count: 4 * w.dim(1))
        for j in 0 ..< w.dim(1) {
            extremeW[0 * w.dim(1) + j] = 40.0
            extremeW[1 * w.dim(1) + j] = 40.0
            extremeW[2 * w.dim(1) + j] = -40.0
            extremeW[3 * w.dim(1) + j] = -40.0
        }
        sys2.router.update(parameters: ModuleParameters.unflattened([("proj2.weight", MLXArray(extremeW).reshaped(4, w.dim(1)))]))
        let outBase = sys2.router(x, focus: focus)
        let sumP = MLX.sum(outBase.mixtureWeights, axis: -1).asArray(Float.self)
        #expect(sumP.allSatisfy { abs($0 - 1.0) < 1e-5 && $0.isFinite })

        let neutral = SolverSystemTwoModel(
            phase1: sys2.phase1,
            routerConfig: SystemTwoRouterConfig(ksClusters: 8, tacticalCount: 2, structuralCount: 2)).router
        let out0 = neutral(x, focus: MLXArray([Float(0.5), 0.5, 0.5, 0.5]))
        neutral.loadBias = [-0.25, -0.25, 0.25, 0.25]
        let outBiased = neutral(x, focus: MLXArray([Float(0.5), 0.5, 0.5, 0.5]))
        #expect(MLX.max(MLX.abs(out0.cleanScores - outBiased.cleanScores)).item(Float.self) < 1e-6)
        #expect(MLX.max(MLX.abs(out0.entropy - outBiased.entropy)).item(Float.self) < 1e-6)
        #expect(out0.selectedIndices.asArray(Int32.self) != outBiased.selectedIndices.asArray(Int32.self))
    }

    @Test("Antipodal expert outputs trigger fallback cleanly, all norms are unit, and intra-family b^load stays zero-mean & converges")
    func antipodalFallbackAndIntraFamilyLoadBalance() {
        let e0 = MLXArray([Float(1), 0, 0, 0]).reshaped(1, 1, 4)
        let e1 = MLXArray([Float(-1), 0, 0, 0]).reshaped(1, 1, 4)
        let stacked = concatenated([e0, e1], axis: 1)
        let idx = MLXArray([Int32(0), 1]).reshaped(1, 2)
        let w = MLXArray([Float(0.5001), 0.4999]).reshaped(1, 2)
        let oVec = SolverSystemTwoModel.assembleOperator(normalizedExperts: stacked, selectedIndices: idx, mixtureWeights: w)
        let norm = MLX.sqrt(MLX.sum(oVec * oVec, axis: -1)).item(Float.self)
        #expect(abs(norm - 1.0) < 1e-5)

        let cfg = SolverDualLatentModel(config: SolverModelConfig(spec: RubikCube.spec), condLayers: 1, goalLayers: 1)
        let router = CognitiveRouter(config: cfg.config, routerConfig: SystemTwoRouterConfig(ksClusters: 8, tacticalCount: 4, structuralCount: 2))
        for _ in 0 ..< 40 {
            let simulated = [Float(0.8), 0.1, 0.02, 0.08, 0.9, 0.1]
            router.updateLoadBias(usageFractions: simulated, stepRate: 0.1)
        }
        let tacMean = router.loadBias[0 ..< 4].reduce(0, +) / 4.0
        let refMean = router.loadBias[4 ..< 6].reduce(0, +) / 2.0
        #expect(abs(tacMean) < 1e-5 && abs(refMean) < 1e-5)
        #expect(router.loadBias.allSatisfy { abs($0) <= CognitiveRouter.maxLoadBias + 1e-6 })
    }

    @Test("Householder reflections preserve norm & orthogonality, handle zero vectors safely, and receive non-zero grads; M^sub dormant at m=[0.5,0,0]")
    func structuralReflectionsAndSubgoalInvariants() {
        let (sys2, bankS, bankO) = Self.tinySetup()
        let ref = sys2.structuralExperts[0]
        let z = MLXRandom.normal([8, 32], dtype: .float32, key: MLXRandom.key(7))
        let delta = MLXRandom.normal([8, 32], dtype: .float32, key: MLXRandom.key(8))
        let proto = ref.selectPrototype(zTildeCond: z, delta: delta, centroids: bankO.centroids())
        let vecs = ref.reflectionVectors(from: proto)
        let zRot = StructuralExpert.applyHouseholderReflections(vecs, to: z)
        let diffNorm = MLX.max(MLX.abs(MLX.sqrt(MLX.sum(zRot * zRot, axis: -1)) - MLX.sqrt(MLX.sum(z * z, axis: -1)))).item(Float.self)
        #expect(diffNorm < 1e-4)

        let zeroZRot = StructuralExpert.applyHouseholderReflections([MLXArray.zeros([8, 32], dtype: .float32)], to: z)
        #expect(MLX.max(MLX.abs(zeroZRot - z)).item(Float.self) < 1e-6)

        let motNeutral = MLXArray([Float(0.5), 0, 0, 0.5, 0, 0]).reshaped(2, 3)
        let z2 = MLXRandom.normal([2, 32], dtype: .float32, key: MLXRandom.key(9))
        let zGoal = SolverMath.rmsNorm0(MLXRandom.normal([1, 32], dtype: .float32, key: MLXRandom.key(10)))
        let subInit = sys2.projectGoalToConditionSpace(zGoal)
        let zSub2 = concatenated([subInit, subInit], axis: 0)
        _ = sys2.forward(input: SystemTwoInput(zCond: z2, zSub: zSub2, z0Goal: zGoal, motivation: motNeutral), bankS: bankS, bankO: bankO)
        #expect(sys2.subgoalExpert.callCount == 0)

        let motShift = MLXArray([Float(0.5), 0, 1, 0.5, 0, 1]).reshaped(2, 3)
        let outShift = sys2.forward(input: SystemTwoInput(zCond: z2, zSub: zSub2, z0Goal: zGoal, motivation: motShift), bankS: bankS, bankO: bankO)
        #expect(sys2.subgoalExpert.callCount == 1)
        let subRMS = MLX.sqrt(MLX.mean(outShift.updatedSubgoal.square(), axis: -1)).asArray(Float.self)
        #expect(subRMS.allSatisfy { abs($0 - 1.0) < 1e-3 })

        let outB = sys2.forward(input: SystemTwoInput(zCond: z2 * MLXArray(Float(-1)), zSub: zSub2, z0Goal: zGoal, motivation: motNeutral), bankS: bankS, bankO: bankO)
        let opDiff = MLX.max(MLX.abs(outShift.operatorVector - outB.operatorVector)).item(Float.self)
        #expect(opDiff > 1e-4)
    }

    @Test("Decoder assigns zero probability to illegal actions, errors on terminal mask, and L2 smoke run updates every component while keeping g_nu frozen")
    func decoderSafetyAndPhaseTwoSmokeRun() throws {
        let (sys2, bankS, bankO) = Self.tinySetup()
        let oVec = SolverMath.l2Normalize(MLXRandom.normal([2, 16], dtype: .float32, key: MLXRandom.key(15)))
        let mask1 = Checkers().legalMask
        let decoded = try sys2.decodePolicy(operatorVector: oVec, legalMasks: [mask1, mask1])
        let probsHost = decoded.probs[0].asArray(Float.self)
        for a in 0 ..< Checkers.spec.actionCount where !mask1.contains(a) {
            #expect(probsHost[a] == 0)
        }
        #expect(throws: SolverDecodeError.emptyLegalMask) {
            _ = try sys2.decodePolicy(operatorVector: oVec, legalMasks: [ActionMask(), mask1])
        }

        let gNuBefore = sys2.phase1.actionClassifier.parameters().flattened().map { ($0.0, $0.1.asArray(Float.self)) }
        let opt = AdamW(learningRate: 1e-3)
        var lossHistory: [Float] = []
        let zCond = SolverMath.rmsNorm0(MLXRandom.normal([16, 32], dtype: .float32, key: MLXRandom.key(21)))
        let zGoal = SolverMath.rmsNorm0(MLXRandom.normal([16, 32], dtype: .float32, key: MLXRandom.key(22)))
        let zTargetSub = SolverMath.rmsNorm0(MLXRandom.normal([16, 32], dtype: .float32, key: MLXRandom.key(23)))
        let mot = MLXArray((0 ..< 16).flatMap { i -> [Float] in [0.5, 0.1, i % 2 == 0 ? 1.0 : 0.0] }).reshaped(16, 3)
        let targetAct = MLXArray((0 ..< 16).map { _ in Int32(mask1.action(atRank: 0) ?? 0) })
        var gradNorms: [String: Float] = [:]
        for _ in 0 ..< 8 {
            let vg = valueAndGrad(model: sys2) { m, arrays -> [MLXArray] in
                let subIn = m.projectGoalToConditionSpace(arrays[1])
                let out = m.forwardStep(
                    input: SystemTwoInput(zCond: arrays[0], zSub: subIn, z0Goal: arrays[1], motivation: arrays[2]),
                    bankS: bankS, bankO: bankO, subgoalActive: true)
                let logits = m.phase1.actionClassifier(out.operatorVector)
                let ce = crossEntropy(logits: logits, targets: targetAct, reduction: .mean)
                let vLoss = MLX.mean((out.value - MLXArray(Float(1))).square())
                let dLoss = MLX.mean((out.dWin - MLXArray(Float(2))).square())
                let subCos = MLX.mean((MLXArray(Float(1)) - MLX.sum(SolverMath.l2Normalize(out.updatedSubgoal) * SolverMath.l2Normalize(zTargetSub), axis: -1)) * arrays[2][0..., 2])
                return [ce + vLoss + dLoss + subCos]
            }
            let (vals, grads) = vg(sys2, [zCond, zGoal, mot])
            for (k, g) in grads.flattened() {
                gradNorms[k, default: 0] += MLX.max(MLX.abs(g)).item(Float.self)
            }
            opt.update(model: sys2, gradients: grads)
            eval(vals, sys2.parameters())
            lossHistory.append(vals[0].item(Float.self))
        }
        #expect((lossHistory.last ?? .infinity) < (lossHistory.first ?? -.infinity))
        for prefix in ["router.", "verifier.", "subgoal_expert.gate.", "goal_projector.", "tactical_experts.", "structural_experts.0.selector_proj.", "structural_experts.0.reflectors.", "structural_experts.0.out_proj."] {
            let total = gradNorms.filter { $0.key.hasPrefix(prefix) }.values.reduce(0, +)
            #expect(total > 0)
        }
        let gNuAfter = Dictionary(uniqueKeysWithValues: sys2.phase1.actionClassifier.parameters().flattened().map { ($0.0, $0.1.asArray(Float.self)) })
        for (k, before) in gNuBefore {
            #expect(gNuAfter[k] == before)
        }
    }
}
