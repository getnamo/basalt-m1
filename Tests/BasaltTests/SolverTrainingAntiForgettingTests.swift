import BasaltEnvs
import BasaltSolver
@testable import BasaltSolverMLX
import Foundation
import MLX
import MLXNN
import MLXOptimizers
import Testing

@Suite("Solver Anti-Forgetting, Warm-Start Schedule, Replay Policy, DoRA/rsLoRA/LoRA+ & Phase 2 Trainer", .serialized)
struct SolverTrainingAntiForgettingTests {
    static func buildTinySystemTwo(seed: UInt64 = 1, isTwoPlayer: Bool = true) -> (
        model: SolverSystemTwoModel,
        bankS: OnlineSphericalEMeansBank,
        bankO: OnlineSphericalEMeansBank
    ) {
        var cfg = SolverModelConfig(spec: isTwoPlayer ? Checkers.spec : RubikCube.spec)
        cfg.latentDimensions = 32
        cfg.operatorDimensions = 16
        cfg.attentionHeads = 4
        let p1 = SolverDualLatentModel(config: cfg, condLayers: 1, goalLayers: 1, seed: seed)
        let bankS = OnlineSphericalEMeansBank(config: SphericalEMeansConfig(clusters: 8, dimensions: 32, totalSteps: 20))
        let bankO = OnlineSphericalEMeansBank(config: SphericalEMeansConfig(clusters: 8, dimensions: 16, totalSteps: 20))
        bankS.update(MLXRandom.normal([32, 32], dtype: .float32, key: MLXRandom.key(seed + 10)))
        bankO.update(MLXRandom.normal([32, 16], dtype: .float32, key: MLXRandom.key(seed + 20)))
        eval(bankS.sums, bankS.weights, bankO.sums, bankO.weights)
        let sys2 = SolverSystemTwoModel(
            phase1: p1,
            routerConfig: SystemTwoRouterConfig(ksClusters: 8, tacticalCount: 2, structuralCount: 2)
        )
        return (sys2, bankS, bankO)
    }

    static func makeTinyBatch(
        spec: EnvSpec,
        batchSize: Int = 4,
        metadata: PhaseTwoBatchMetadata = PhaseTwoBatchMetadata()
    ) -> PhaseTwoBatch {
        var maskData = [Bool](repeating: false, count: batchSize * spec.actionCount)
        var piData = [Float](repeating: 0, count: batchSize * spec.actionCount)
        for row in 0 ..< batchSize {
            maskData[row * spec.actionCount + 0] = true
            maskData[row * spec.actionCount + 1] = true
            piData[row * spec.actionCount + 0] = 0.75
            piData[row * spec.actionCount + 1] = 0.25
        }
        let obs = MLXArray.zeros([batchSize, spec.observationLength], dtype: .int32)
        let goalTokens = spec.isTwoPlayer
            ? Checkers().goalTokens(solverToMove: true)
            : RubikCube().goalTokens(solverToMove: true)
        let goal = MLXArray(goalTokens.map(Int32.init)).reshaped(1, goalTokens.count)
        let vals = MLXArray((0 ..< batchSize).map { Float($0 % 2 == 0 ? 0.6 : -0.4) })
        let dWin = MLXArray((0 ..< batchSize).map { Float(2 + $0) })
        let dLoss = MLXArray((0 ..< batchSize).map { Float(5 + $0) })
        let hs = MLXArray((0 ..< batchSize).map { $0 % 2 == 0 })
        let shift = MLXArray((0 ..< batchSize).map { Float($0 % 2 == 0 ? 1.0 : 0.0) })
        let mot = MLXArray((0 ..< batchSize).flatMap { i -> [Float] in [0.5, 0.2, i % 2 == 0 ? 1.0 : 0.0] })
            .reshaped(batchSize, 3)
        return PhaseTwoBatch(
            observations: PhaseTwoObservations(obsTokens: obs, hindsightTokens: obs, goalTokens: goal),
            legalMaskTensor: MLXArray(maskData).reshaped(batchSize, spec.actionCount),
            policyTargets: MLXArray(piData).reshaped(batchSize, spec.actionCount),
            targets: PhaseTwoTargets(value: vals, dWin: dWin, dLoss: dLoss),
            masks: PhaseTwoMasks(hindsightActive: hs, shiftMask: shift, motivation: mot),
            metadata: metadata
        )
    }

    @Test("SolverLoRADoRALinear detaches norm gradient matching canonical DoRA and differs from un-detached norm")
    func doraNormGradientIsDetached() throws {
        let base = Linear(4, 4, bias: false)
        base.update(parameters: ModuleParameters.unflattened([
            ("weight", MLXRandom.normal([4, 4], dtype: .float32, key: MLXRandom.key(11)))
        ]))
        let dora = SolverLoRADoRALinear(base: base, variant: .dora, rank: 8, alpha: 16.0)
        let bInit = MLXRandom.normal([4, 8], dtype: .float32, key: MLXRandom.key(12)) * MLXArray(Float(0.25))
        dora.loraB.update(parameters: ModuleParameters.unflattened([("weight", bInit)]))
        eval(dora.parameters())

        let x = MLXRandom.normal([3, 4], dtype: .float32, key: MLXRandom.key(13))
        let (_, gradsActual) = valueAndGrad(model: dora) { mod, _ -> [MLXArray] in
            [MLX.sum(mod(x).square())]
        }(dora, [])
        eval(gradsActual)

        let combinedSnapshot = stopGradient(
            dora.baseWeight + matmul(dora.loraB.weight, dora.loraA.weight) * MLXArray(dora.scale))
        let detachedNormRef = stopGradient(
            MLX.sqrt(MLX.maximum(MLX.sum(combinedSnapshot * combinedSnapshot, axis: -1, keepDims: true), MLXArray(Float(1e-12)))))

        let (_, gradsDetachedRef) = valueAndGrad(model: dora) { mod, _ -> [MLXArray] in
            let combined = mod.baseWeight + matmul(mod.loraB.weight, mod.loraA.weight) * MLXArray(mod.scale)
            let directed = (combined / detachedNormRef) * mod.doraMagnitude.expandedDimensions(axis: -1)
            return [MLX.sum(matmul(x, directed.swappedAxes(-1, -2)).square())]
        }(dora, [])
        let (_, gradsUnDetachedRef) = valueAndGrad(model: dora) { mod, _ -> [MLXArray] in
            let combined = mod.baseWeight + matmul(mod.loraB.weight, mod.loraA.weight) * MLXArray(mod.scale)
            let liveNorms = MLX.sqrt(MLX.maximum(MLX.sum(combined * combined, axis: -1, keepDims: true), MLXArray(Float(1e-12))))
            let directed = (combined / liveNorms) * mod.doraMagnitude.expandedDimensions(axis: -1)
            return [MLX.sum(matmul(x, directed.swappedAxes(-1, -2)).square())]
        }(dora, [])
        eval(gradsDetachedRef, gradsUnDetachedRef)

        let actualFlat = Dictionary(uniqueKeysWithValues: gradsActual.flattened())
        let refFlat = Dictionary(uniqueKeysWithValues: gradsDetachedRef.flattened())
        let unDetachedFlat = Dictionary(uniqueKeysWithValues: gradsUnDetachedRef.flattened())
        for key in ["lora_a.weight", "lora_b.weight", "dora_m"] {
            let gA = try #require(actualFlat[key])
            let gR = try #require(refFlat[key])
            let diff = MLX.max(MLX.abs(gA - gR)).item(Float.self)
            #expect(diff < 1e-5)
        }
        let gBActual = try #require(actualFlat["lora_b.weight"])
        let gBUnDetached = try #require(unDetachedFlat["lora_b.weight"])
        #expect(MLX.max(MLX.abs(gBActual - gBUnDetached)).item(Float.self) > 1e-4)
    }

    @Test("rsLoRA scales by alpha/sqrt(rank) and LoRA+ scales lora_b gradients without altering lora_a or dora_m")
    func rsLoRAAndLoRAPlusScaling() throws {
        let baseCfg = SolverAdapterConfig(gameId: "chess", variant: .lora, rank: 8, alpha: 16.0, localActionCount: 12)
        #expect(abs(baseCfg.scale - 2.0) < 1e-6)
        let rsCfg = baseCfg.withScaling(SolverAdapterScaling(useRsLoRA: true, loraPlusRatio: 4.0))
        let expectedRsScale: Float = 16.0 / sqrt(8.0)
        #expect(abs(rsCfg.scale - expectedRsScale) < 1e-5)
        #expect(rsCfg.loraPlusRatio == 4.0)

        let base = Linear(4, 4, bias: false)
        let rsLinear = SolverLoRADoRALinear(base: base, variant: .lora, rank: 8, alpha: 16.0, useRsLoRA: true)
        #expect(abs(rsLinear.scale - expectedRsScale) < 1e-5)

        let rawGrads = ModuleParameters.unflattened([
            ("trunk_adapter.lora_a.weight", MLXArray.ones([8, 4], dtype: .float32)),
            ("trunk_adapter.lora_b.weight", MLXArray.ones([4, 8], dtype: .float32) * MLXArray(Float(0.5))),
            ("trunk_adapter.dora_m", MLXArray.ones([4], dtype: .float32) * MLXArray(Float(2.0))),
        ])
        let scaled = FrozenBackboneGameAdapter.scaleLoRAPlusGradients(gradients: rawGrads, ratio: 4.0)
        eval(scaled)
        let flat = Dictionary(uniqueKeysWithValues: scaled.flattened())
        #expect(abs(try #require(flat["trunk_adapter.lora_a.weight"]).max().item(Float.self) - 1.0) < 1e-6)
        #expect(abs(try #require(flat["trunk_adapter.lora_b.weight"]).max().item(Float.self) - 2.0) < 1e-6)
        #expect(abs(try #require(flat["trunk_adapter.dora_m"]).max().item(Float.self) - 2.0) < 1e-6)

        let bundle = Self.buildTinySystemTwo(seed: 31)
        let backboneWeightBefore = bundle.model.goalProjector.weight.asArray(Float.self)
        let adapter = FrozenBackboneGameAdapter(backbone: bundle.model, config: rsCfg)
        let loss = adapter.trainAdaptationStep(
            latentGoal: MLXRandom.normal([2, 32], dtype: .float32, key: MLXRandom.key(32)),
            operatorVector: MLXRandom.normal([2, 16], dtype: .float32, key: MLXRandom.key(33)),
            legalLocalActions: [0, 1, 2, 3],
            targetLocalActions: MLXArray([Int32(0), 1]),
            optimizer: AdamW(learningRate: 1e-3)
        )
        #expect(loss.isFinite)
        #expect(bundle.model.goalProjector.weight.asArray(Float.self) == backboneWeightBefore)
    }

    @Test("Soft MultiPV targets and KL anchor against base logits prevent logit over-sharpening")
    func softMultiPVTargetsAndKLAnchorPreventOverSharpening() {
        let cfg = SolverAdapterConfig(gameId: "chess", variant: .lora, rank: 8, alpha: 16.0, localActionCount: 4)
        let unanchored = GameActionMaskAdapter(operatorDimensions: 16, config: cfg)
        let anchored = GameActionMaskAdapter(operatorDimensions: 16, config: cfg)
        anchored.update(parameters: unanchored.parameters())
        eval(unanchored.parameters(), anchored.parameters())

        let opVec = MLXRandom.normal([4, 16], dtype: .float32, key: MLXRandom.key(41))
        let legal = [0, 1, 2, 3]
        let targets = MLXArray([Int32(0), 0, 0, 0])
        let softProbs = MLXArray([Float](repeating: 0, count: 16).enumerated().map { idx, _ -> Float in
            [0.60, 0.30, 0.08, 0.02][idx % 4]
        }).reshaped(4, 4)
        let baseLogits = MLXArray.zeros([4, 4], dtype: .float32)

        let optA = AdamW(learningRate: 0.05)
        let optB = AdamW(learningRate: 0.05)
        let optsNoKL = SolverAdapterPolicyLossOptions(softTargetProbs: softProbs, basePolicyLogits: baseLogits, policyKLAnchorWeight: 0.0)
        let optsWithKL = SolverAdapterPolicyLossOptions(softTargetProbs: softProbs, basePolicyLogits: baseLogits, policyKLAnchorWeight: 2.0)

        for _ in 0 ..< 15 {
            let lA = unanchored.trainStep(operatorVector: opVec, legalLocalActions: legal, targetLocalActions: targets, optimizer: optA, policyOptions: optsNoKL)
            let lB = anchored.trainStep(operatorVector: opVec, legalLocalActions: legal, targetLocalActions: targets, optimizer: optB, policyOptions: optsWithKL)
            #expect(lA.isFinite && lB.isFinite)
        }

        let logitsA = unanchored.localLogits(operatorVector: opVec, legalLocalActions: legal)
        let logitsB = anchored.localLogits(operatorVector: opVec, legalLocalActions: legal)
        let mask = unanchored.legalMaskTensor(batchSize: 4, legalLocalActions: legal)
        let klA = SolverPhaseTwoTrainer.maskedPolicyKL(studentLogits: logitsA, teacherLogits: baseLogits, legalBoolMask: mask).item(Float.self)
        let klB = SolverPhaseTwoTrainer.maskedPolicyKL(studentLogits: logitsB, teacherLogits: baseLogits, legalBoolMask: mask).item(Float.self)
        let probsA = softmax(logitsA, axis: -1)
        let probsB = softmax(logitsB, axis: -1)
        let entropyA = MLX.mean(-MLX.sum(probsA * MLX.log(MLX.maximum(probsA, MLXArray(Float(1e-8)))), axis: -1)).item(Float.self)
        let entropyB = MLX.mean(-MLX.sum(probsB * MLX.log(MLX.maximum(probsB, MLXArray(Float(1e-8)))), axis: -1)).item(Float.self)
        #expect(klB < klA)
        #expect(entropyB > entropyA)
    }
}

extension SolverTrainingAntiForgettingTests {
    @Test("NNUEChessDatasetFilter retains 20% tactical quota as tacticalPolicyValue and rejects >= 5000 cp known wins")
    func nnueFilterRetainsTacticalQuotaAndRejectsKnownWin() {
        let startFen = Chess().fen
        var records: [ChessPositionRecord] = []
        for idx in 0 ..< 80 {
            records.append(ChessPositionRecord(
                fen: startFen, evalCentipawns: Float(idx * 2), qSearchCentipawns: Float(idx * 2) + 20.0,
                outcomeZ: 0.5, pieceCount: 24))
        }
        for idx in 0 ..< 30 {
            records.append(ChessPositionRecord(
                fen: startFen, evalCentipawns: 150.0, qSearchCentipawns: 350.0 + Float(idx),
                outcomeZ: 1.0, pieceCount: 22))
        }
        for cp in [Float(5000.0), -5000.0, 10000.0, -10000.0, 5250.0] {
            records.append(ChessPositionRecord(
                fen: startFen, evalCentipawns: cp, qSearchCentipawns: cp,
                outcomeZ: cp > 0 ? 1.0 : 0.0, pieceCount: 10))
        }
        for idx in 0 ..< 30 {
            records.append(ChessPositionRecord(
                fen: "8/8/8/8/8/4k3/4P3/4K3 w - - 0 1", evalCentipawns: 300.0, qSearchCentipawns: 300.0,
                outcomeZ: 1.0, pieceCount: 3, tags: ChessPositionTags(naturalEndgameDistance: 10 + idx)))
        }

        let cfg = QuietFilterConfig()
        #expect(cfg.tacticalQuotaFraction == 0.20)
        #expect(cfg.maxQuietAbsEvalCp == 5000.0)
        #expect(cfg.maxEndgameMLHFraction == 0.15)

        let res = NNUEChessDatasetFilter.filter(records, config: cfg)
        #expect(res.valueWDLCount == 80)
        #expect(res.retainedTactical == 20)
        #expect(res.rejectedNoisyCount == 10)
        #expect(res.rejectedKnownWin == 5)
        #expect(res.endgameFraction <= 0.15 + 1e-9)

        let tacticalSamples = res.samples.filter { $0.isTactical }
        #expect(tacticalSamples.count == 20)
        #expect(tacticalSamples.allSatisfy {
            $0.role == .tacticalPolicyValue && $0.role.isTactical && $0.valueWeight == 1.0 && $0.mlhWeight == 0.0
        })
    }

    @Test("PhaseTwoTrainConfig warmStartFineTune, hasDist masking, and 2p distance scaling work deterministically")
    func phaseTwoWarmStartPresetAndDistanceMasking() {
        let preset = PhaseTwoTrainingConfig.warmStartFineTune()
        #expect(preset.learningRate == 2.5e-5)
        #expect(preset.backboneLRScale == 0.25)
        #expect(preset.emaAnchorWeight == 0.45)
        #expect(preset.maxGradNorm == 5.0)
        #expect(preset.nnueValueBlend == 0.35)
        #expect(preset.twoPlayerDistWeight == 0.02)
        #expect(preset.distLossWeight == 0.20)

        let (model, bankS, bankO) = Self.buildTinySystemTwo(seed: 51)
        let noDistBatch = Self.makeTinyBatch(
            spec: Checkers.spec,
            metadata: PhaseTwoBatchMetadata(hasDist: [false, false, false, false])
        )
        let noDistReport = SolverPhaseTwoTrainer.trainStep(
            model: model, optimizer: SolverPhaseTwoTrainer.makeOptimizer(config: preset),
            bankS: bankS, bankO: bankO, batch: noDistBatch, config: preset
        )
        #expect(noDistReport.distanceLoss == 0.0 && noDistReport.totalLoss.isFinite)

        let (modelA, bankSA, bankOA) = Self.buildTinySystemTwo(seed: 52, isTwoPlayer: true)
        let (modelB, bankSB, bankOB) = Self.buildTinySystemTwo(seed: 52, isTwoPlayer: true)
        modelB.update(parameters: modelA.parameters())
        eval(modelA.parameters(), modelB.parameters())
        let mixedDistBatch = Self.makeTinyBatch(
            spec: Checkers.spec,
            metadata: PhaseTwoBatchMetadata(hasDist: [true, true, true, true], isTwoPlayer: [false, true, true, false])
        )
        var cfgFull2P = PhaseTwoTrainConfig(teacherMode: .oracle)
        cfgFull2P.twoPlayerDistWeight = 1.0
        var cfgScaled2P = PhaseTwoTrainConfig(teacherMode: .oracle)
        cfgScaled2P.twoPlayerDistWeight = 0.02
        let repFull = SolverPhaseTwoTrainer.trainStep(
            model: modelA, optimizer: AdamW(learningRate: 1e-4), bankS: bankSA, bankO: bankOA, batch: mixedDistBatch, config: cfgFull2P)
        let repScaled = SolverPhaseTwoTrainer.trainStep(
            model: modelB, optimizer: AdamW(learningRate: 1e-4), bankS: bankSB, bankO: bankOB, batch: mixedDistBatch, config: cfgScaled2P)
        #expect(repScaled.distanceLoss < repFull.distanceLoss)
    }

    @Test("PhaseTwoTrainer blends NNUE combined loss with MSE on quiet NNUE rows")
    func phaseTwoNNUEValueBlend() {
        let (modelC, bankSC, bankOC) = Self.buildTinySystemTwo(seed: 53, isTwoPlayer: true)
        let (modelD, bankSD, bankOD) = Self.buildTinySystemTwo(seed: 53, isTwoPlayer: true)
        modelD.update(parameters: modelC.parameters())
        eval(modelC.parameters(), modelD.parameters())
        let nnueBatch = Self.makeTinyBatch(
            spec: Checkers.spec,
            metadata: PhaseTwoBatchMetadata(
                isQuietNNUE: [true, true, false, false],
                teacherEvalCp: [120.0, -250.0, 0.0, 0.0],
                outcomeZ: [1.0, 0.0, 0.5, 0.5],
                sampleWeights: [1.0, 1.0, 1.0, 1.0]
            )
        )
        var cfgMSEOnly = PhaseTwoTrainConfig(teacherMode: .oracle)
        cfgMSEOnly.nnueValueBlend = 0.0
        var cfgBlended = PhaseTwoTrainConfig(teacherMode: .oracle)
        cfgBlended.nnueValueBlend = 0.35
        let repMSE = SolverPhaseTwoTrainer.trainStep(
            model: modelC, optimizer: AdamW(learningRate: 1e-4), bankS: bankSC, bankO: bankOC, batch: nnueBatch, config: cfgMSEOnly)
        let repBlended = SolverPhaseTwoTrainer.trainStep(
            model: modelD, optimizer: AdamW(learningRate: 1e-4), bankS: bankSD, bankO: bankOD, batch: nnueBatch, config: cfgBlended)
        #expect(abs(repBlended.valueLoss - repMSE.valueLoss) > 1e-4)
    }

    @Test("Frozen anchorModel and anchorBanks stay uncorrupted by live bank updates and enforce KL + 0.5*v_mse")
    func frozenAnchorKLAndGradientClipping() {
        let live = Self.buildTinySystemTwo(seed: 61)
        let anchorBundle = Self.buildTinySystemTwo(seed: 61)
        anchorBundle.model.update(parameters: live.model.parameters())
        eval(live.model.parameters(), anchorBundle.model.parameters())
        let anchorSumsBefore = anchorBundle.bankS.sums.asArray(Float.self)
        let anchorOSumsBefore = anchorBundle.bankO.sums.asArray(Float.self)

        let batch = Self.makeTinyBatch(spec: Checkers.spec)
        var cfg = PhaseTwoTrainingConfig.warmStartFineTune()
        cfg.maxGradNorm = 0.0
        let anchorState = PhaseTwoAnchorState(model: anchorBundle.model, bankS: anchorBundle.bankS, bankO: anchorBundle.bankO)
        let step0 = SolverPhaseTwoTrainer.trainStep(
            model: live.model,
            optimizer: SolverPhaseTwoTrainer.makeOptimizer(config: cfg),
            banks: PhaseTwoBankPair(bankS: live.bankS, bankO: live.bankO),
            batch: batch,
            config: cfg,
            anchor: anchorState
        )
        #expect(step0.anchorLoss < 1e-5)

        live.bankS.update(MLXRandom.normal([16, 32], dtype: .float32, key: MLXRandom.key(99)), stepOverride: 0.5)
        eval(live.bankS.sums, live.bankS.weights)
        #expect(anchorBundle.bankS.sums.asArray(Float.self) == anchorSumsBefore)
        #expect(anchorBundle.bankO.sums.asArray(Float.self) == anchorOSumsBefore)

        cfg.maxGradNorm = 5.0
        let step1 = SolverPhaseTwoTrainer.trainStep(
            model: live.model,
            optimizer: SolverPhaseTwoTrainer.makeOptimizer(config: cfg),
            banks: PhaseTwoBankPair(bankS: live.bankS, bankO: live.bankO),
            batch: batch,
            config: cfg,
            anchor: anchorState
        )
        #expect(step1.anchorLoss > 1e-6 && step1.anchorLoss.isFinite)
    }
}

@Suite("PhaseOneSchedule Warm-Start & ReplaySamplingPolicy")
struct PhaseOneScheduleAndReplayPolicyTests {
    @Test("PhaseOneSchedule warm-start helpers preserve resume momentum, stage 4 access, and cadence 8")
    func phaseOneScheduleWarmStartHelpers() {
        #expect(abs(PhaseOneSchedule.targetMomentum(step: 0, totalSteps: 100, isWarmStart: true) - 0.996) < 1e-12)
        #expect(abs(PhaseOneSchedule.targetMomentum(step: 100, totalSteps: 100, isWarmStart: true) - 0.9985) < 1e-12)
        #expect(abs(PhaseOneSchedule.targetMomentum(step: 0, totalSteps: 100, isWarmStart: false) - 0.99) < 1e-12)
        #expect(abs(PhaseOneSchedule.targetMomentum(step: 100, totalSteps: 100, isWarmStart: false) - 0.999) < 1e-12)

        #expect(PhaseOneSchedule.curriculumMaxStage(step: 0, totalSteps: 100, isWarmStart: true, maxStage: 4) == 4)
        #expect(PhaseOneSchedule.curriculumMaxStage(step: 0, totalSteps: 100, isWarmStart: false, maxStage: 4) == 1)
        #expect(PhaseOneSchedule.curriculumMaxStage(step: 90, totalSteps: 100, isWarmStart: false, maxStage: 4) == 4)

        #expect(PhaseOneSchedule.phaseOneCadence(isWarmStart: true) == 8)
        #expect(PhaseOneSchedule.phaseOneCadence(isWarmStart: false) == 2)
    }

    @Test("ReplaySamplingPolicy enforces 10% solved replay floor, 50/50 DAgger drop quotas, and 0.60/2.5x anchor weights")
    func replaySamplingPolicyBehavior() {
        let policy = ReplaySamplingPolicy()
        #expect(policy.solvedBucketReplayFloor == 0.10)
        #expect(policy.warmStartAnchorFloorFraction == 0.60)
        #expect(policy.warmStartBoostMultiplier == 2.5)

        let solveRates = [0.99, 0.96, 0.40, 0.15]
        let weights = policy.samplingWeights(
            solveRates: solveRates,
            baselineSolveRates: solveRates,
            baseWeights: [0.01, 0.01, 0.49, 0.49]
        )
        #expect(abs(weights.reduce(0, +) - 1.0) < 1e-9)
        #expect(weights[0] >= 0.10 - 1e-9)
        #expect(weights[1] >= 0.10 - 1e-9)

        let droppedRates = [0.98, 0.65, 0.85, 0.20]
        let baselineRates = [0.98, 0.95, 0.85, 0.20]
        let quotas = policy.daggerQuotas(
            totalSamples: 100,
            solveRates: droppedRates,
            baselineSolveRates: baselineRates,
            baseQuotas: [25, 25, 25, 25]
        )
        #expect(quotas.reduce(0, +) == 100)
        #expect(quotas[0] >= 10)
        #expect(quotas[1] > quotas[2] && quotas[1] > quotas[3])

        let anchors = policy.warmStartAnchorWeights(
            baseWeights: [1.0, 1.0, 2.0, 1.0],
            solveRates: droppedRates,
            baselineSolveRates: baselineRates,
            isWarmStart: true
        )
        #expect(abs(anchors[0] - 2.5) < 1e-9)
        #expect(abs(anchors[1] - 2.5) < 1e-9)
        #expect(abs(anchors[2] - 1.70) < 1e-9)
        #expect(abs(anchors[3] - 0.60) < 1e-9)
    }
}
