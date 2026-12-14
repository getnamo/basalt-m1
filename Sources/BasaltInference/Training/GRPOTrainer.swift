import Foundation
import MLX
import MLXNN
import MLXLMCommon
import MLXOptimizers
import BasaltCore

struct GRPORollout: Sendable {
    let responseIds: [Int]
    let text: String
    let reward: Float
}

struct PreparedGRPORollout: Sendable {
    let responseIds: [Int]
    let oldLogProbs: [Float]
    let refLogProbs: [Float]
    let advantage: Float
}

struct PreparedGRPOGroup: Sendable {
    let promptIds: [Int]
    let rollouts: [PreparedGRPORollout]
}

struct GRPORolloutInput {
    let promptIds: [Int]
    let rollout: PreparedGRPORollout
    let weight: Float
    var chunkedPlan: ChunkedVarlenTrainingSupport.ValidatedChunkedPlan? = nil
}

struct GRPOTaskSlot: Sendable {
    let task: TrainingTask
    let promptIds: [Int]
    let round: Int
    let taskIndex: Int
}

struct GRPOReferenceSnapshot {
    let weights: [(String, MLXArray)]
}

struct GRPORoundsOutcome: Sendable {
    let losses: [Float]
    let meanRewards: [Float]
    let meanKL: Float
    let updatesApplied: Int
    let skippedGroups: Int
    let dynamicResamples: Int
    let uniquePromptsEvaluated: Int
    let stabilitySummary: TrainingStabilitySummary?
}

public enum GRPOTrainer {
    typealias Scorer = (TrainingTask, String) -> Float

    static func makeOptimizer(_ kind: TrainingOptimizerKind = .adamw, learningRate: Float, weightDecay: Float) -> any Optimizer {
        TrainingOptimizerFactory.make(kind, learningRate: learningRate, weightDecay: weightDecay)
    }

    static func makeOptimizer(_ options: TrainingOptimizerOptions, learningRate: Float) -> TrainingOptimizer {
        TrainingOptimizerFactory.make(options: options, learningRate: learningRate)
    }

    static func defaultScore(_ task: TrainingTask, _ output: String) -> Float {
        task.accepts(output) ? 1.0 : 0.0
    }

    public static func surrogateLoss(
        logPolicy: MLXArray,
        logOld: MLXArray,
        logReference: MLXArray,
        advantage: Float,
        clipEpsilon: Float,
        betaKL: Float
    ) -> (loss: MLXArray, kl: MLXArray) {
        let terms = surrogateTerms(
            logPolicy: logPolicy,
            logOld: logOld,
            logReference: logReference,
            advantage: advantage,
            clipBounds: GRPOClipBounds(low: clipEpsilon, high: clipEpsilon),
            betaKL: betaKL
        )
        return (terms.unreducedLoss.mean(), stopGradient(terms.klPerToken.mean()))
    }

    public static func surrogateTerms(
        logPolicy: MLXArray,
        logOld: MLXArray,
        logReference: MLXArray?,
        advantage: Float,
        clipBounds: GRPOClipBounds,
        betaKL: Float
    ) -> (unreducedLoss: MLXArray, klPerToken: MLXArray) {
        let logRatio = clip(logPolicy - stopGradient(logOld), min: Float(-20.0), max: Float(20.0))
        let ratio = exp(logRatio)
        let adv = MLXArray(advantage)
        let clippedRatio = clip(ratio, min: Float(1.0) - clipBounds.low, max: Float(1.0) + clipBounds.high)
        let surrogate = minimum(ratio * adv, clippedRatio * adv)
        guard let logReference else {
            return (-surrogate, MLXArray.zeros(like: logPolicy))
        }
        let klDiff = clip(stopGradient(logReference) - logPolicy, min: Float(-20.0), max: Float(20.0))
        let klPerToken = maximum(exp(klDiff) - klDiff - MLXArray(Float(1.0)), MLXArray(Float(0.0)))
        let loss = betaKL > 0 ? (-surrogate + MLXArray(betaKL) * klPerToken) : -surrogate
        return (loss, klPerToken)
    }

    static func train(
        tasks: [TrainingTask],
        config: GRPOConfig,
        directory: URL,
        family: String?,
        context: ModelContext,
        scorer: Scorer? = nil
    ) throws -> GRPOReport {
        let rlvrTasks = tasks.map { RLVRTask(prompt: $0.prompt, answer: $0.answer) }
        let rlvrScorer: SyncScorer? = scorer.map { scoreFn in
            { task, output in
                let value = scoreFn(TrainingTask(prompt: task.prompt, answer: task.answer), output)
                return RLVRScore(
                    scalar: value,
                    channels: [RLVRRewardChannel(name: "correctness", value: value, weight: 1.0)],
                    passed: value > 0
                )
            }
        }
        return try trainRLVR(tasks: rlvrTasks, config: config, directory: directory, family: family, context: context, scorer: rlvrScorer)
    }
}

extension GRPOTrainer {
    static func rolloutSeed(base: UInt64, round: Int, taskIndex: Int, slot: Int) -> UInt64 {
        let mixed = base
            ^ (UInt64(bitPattern: Int64(round)) &* 0x9E37_79B9_7F4A_7C15)
            ^ (UInt64(bitPattern: Int64(taskIndex)) &* 0xBF58_476D_1CE4_E5B9)
            ^ (UInt64(bitPattern: Int64(slot)) &* 0x94D0_49BB_1331_11EB)
        var rng = SplitMix64(seed: mixed)
        return rng.next()
    }

    static func sampleGroup(
        _ slot: GRPOTaskSlot,
        config: GRPOConfig,
        stops: Set<Int>,
        context: ModelContext,
        score: Scorer,
        attempt: Int = 0
    ) throws -> [GRPORollout] {
        var rollouts: [GRPORollout] = []
        rollouts.reserveCapacity(config.groupSize)
        for index in 0 ..< config.groupSize {
            try Task.checkCancellation()
            let slotIndex = attempt * config.groupSize + index
            let seed = rolloutSeed(base: config.seed, round: slot.round, taskIndex: slot.taskIndex, slot: slotIndex)
            let sample = try sampleOne(promptIds: slot.promptIds, seed: seed, config: config, stops: stops, context: context)
            let reward = score(slot.task, sample.text)
            rollouts.append(GRPORollout(responseIds: sample.tokenIds, text: sample.text, reward: reward))
        }
        return rollouts
    }

    static func sampleOne(
        promptIds: [Int],
        seed: UInt64,
        config: GRPOConfig,
        stops: Set<Int>,
        context: ModelContext
    ) throws -> (tokenIds: [Int], text: String) {
        let (generated, stopped) = try withRandomState(MLXRandom.RandomState(seed: seed)) {
            let params = GenerateParameters(maxTokens: config.maxTokens, temperature: config.temperature, seed: seed)
            var iterator = try TokenIterator(
                input: LMInput(tokens: MLXArray(promptIds.map(Int32.init))),
                model: context.model,
                parameters: params
            )
            var out: [Int] = []
            var stopId: Int?
            while let token = iterator.next() {
                if stops.contains(token) {
                    stopId = token
                    break
                }
                out.append(token)
            }
            return (out, stopId)
        }
        let text = context.tokenizer.decode(tokenIds: generated, skipSpecialTokens: true)
        let vocab = MLXInferenceEngine.vocabularySize(context.model)
        let rawIds = generated.isEmpty ? (stopped.map { [$0] } ?? []) : generated
        let validIds = rawIds.filter { $0 >= 0 && $0 < vocab }
        return (validIds, text)
    }

    struct GroupPrepOptions {
        var computeRef: Bool = true
        var reference: GRPOReferenceSnapshot? = nil
        var chunkedPlan: ChunkedVarlenTrainingSupport.ValidatedChunkedPlan? = nil
    }

    static func prepareGroup(
        promptIds: [Int],
        rollouts: [GRPORollout],
        advantages: [Float],
        model: any LanguageModel,
        computeRef: Bool = true,
        reference: GRPOReferenceSnapshot? = nil
    ) -> PreparedGRPOGroup {
        prepareGroupPlanned(
            promptIds: promptIds,
            rollouts: rollouts,
            advantages: advantages,
            model: model,
            options: GroupPrepOptions(computeRef: computeRef, reference: reference, chunkedPlan: nil)
        )
    }

    static func prepareGroupPlanned(
        promptIds: [Int],
        rollouts: [GRPORollout],
        advantages: [Float],
        model: any LanguageModel,
        options: GroupPrepOptions
    ) -> PreparedGRPOGroup {
        let active = zip(rollouts, advantages).filter { !$0.0.responseIds.isEmpty }
        guard !active.isEmpty else {
            return PreparedGRPOGroup(promptIds: promptIds, rollouts: [])
        }
        let activeRollouts = active.map(\.0)
        let oldList = rolloutSequenceLogProbs(
            promptIds: promptIds, rollouts: activeRollouts, model: model, plan: options.chunkedPlan
        )
        let refList: [[Float]]
        if options.computeRef {
            let compute: () -> [[Float]] = {
                rolloutSequenceLogProbs(
                    promptIds: promptIds, rollouts: activeRollouts, model: model, plan: options.chunkedPlan
                )
            }
            if let reference = options.reference {
                refList = ADPOTrainer.withTrainableWeights(reference.weights, in: model, compute)
            } else {
                refList = ADPOTrainer.withReferencePolicy(in: model, compute)
            }
        } else {
            refList = active.map { rollout, _ in Array(repeating: Float(0), count: rollout.responseIds.count) }
        }
        var prepared: [PreparedGRPORollout] = []
        prepared.reserveCapacity(active.count)
        for idx in active.indices {
            prepared.append(PreparedGRPORollout(
                responseIds: active[idx].0.responseIds,
                oldLogProbs: oldList[idx],
                refLogProbs: refList[idx],
                advantage: active[idx].1
            ))
        }
        return PreparedGRPOGroup(promptIds: promptIds, rollouts: prepared)
    }
}

extension GRPOTrainer {
    static func stepGroup(
        _ group: PreparedGRPOGroup,
        config: GRPOConfig,
        optimizer: any Optimizer,
        model: any LanguageModel,
        monitor: TrainingStabilityMonitor = TrainingStabilityMonitor(),
        stepIndex: Int = 0
    ) throws -> (loss: Float, kl: Float, updates: Int, clippedTokens: Int, totalTokens: Int, telemetry: TrainingStepTelemetry?) {
        if let trainingOpt = optimizer as? TrainingOptimizer, trainingOpt.usesQKClip {
            try QKClipController.validateTrainableSupport(for: model, prefix: "grpo")
        }
        let wasTraining = model.training
        model.train(true)
        defer { model.train(wasTraining) }
        eval(model as Module)
        let epochs = max(1, config.ppoEpochs)
        let trackClip = monitor.isEnabled
        let chunkedPlan = try ChunkedVarlenTrainingSupport.preparePlan(for: model, options: config.chunked, prefix: "grpo")
        try validateVarlenGroup(group, plan: chunkedPlan)
        let singleStepFn: (Module, GRPORolloutInput) -> ([MLXArray], ModuleParameters) = valueAndGrad(model: model as Module) { (_: Module, item: GRPORolloutInput) -> [MLXArray] in
            let (outputs, aux) = MoELoRAMath.withLoadBalanceCapture(in: model) {
                var plannedItem = item
                plannedItem.chunkedPlan = chunkedPlan
                return rolloutObjective(model: model, item: plannedItem, config: config, trackClip: trackClip)
            }
            guard !outputs.isEmpty else { return outputs }
            var adjusted = outputs
            adjusted[0] = DiffPruningMath.applyingL0(to: adjusted[0] + aux, in: model)
            return adjusted
        }
        var (lastLoss, lastKL, clippedTotal, tokenTotal) = (Float(0), Float(0), 0, 0)
        var stepTelemetry: TrainingStepTelemetry?
        let groupTokens = group.rollouts.reduce(0) { $0 + $1.responseIds.count }
        for epoch in 0 ..< epochs {
            try Task.checkCancellation()
            let sampleNow = epoch == 0 && monitor.shouldSample(step: stepIndex)
            let before = sampleNow ? TrainingStabilityMonitor.snapshotWeights(model.trainableParameters()) : [:]
            let epochCtx = EpochAccumulationContext(model: model, group: group, config: config, chunkedPlan: chunkedPlan)
            let accum = try runEpochAccumulation(epochCtx, singleStepFn: singleStepFn, trackClip: trackClip)
            let (clipped, _) = clipGradNorm(gradients: accum.gradients, maxNorm: config.maxGradNorm)
            optimizer.update(model: model as Module, gradients: clipped)
            eval(model as Module, optimizer)
            Memory.clearCache()
            if trackClip { (clippedTotal, tokenTotal) = (clippedTotal + accum.clipped, tokenTotal + groupTokens) }
            clipEpochLogitsIfNeeded(optimizer: optimizer, model: model, group: group)
            if sampleNow {
                stepTelemetry = TrainingStabilityMonitor.computeStepTelemetry(
                    step: stepIndex, before: before, after: model.trainableParameters(), gradients: accum.gradients, topK: monitor.topK)
            }
            (lastLoss, lastKL) = (accum.loss, accum.kl)
        }
        return (lastLoss, lastKL, epochs, clippedTotal, tokenTotal, stepTelemetry)
    }

    private struct EpochAccumulationContext {
        let model: any LanguageModel
        let group: PreparedGRPOGroup
        let config: GRPOConfig
        let chunkedPlan: ChunkedVarlenTrainingSupport.ValidatedChunkedPlan?
    }

    private static func runEpochAccumulation(
        _ ctx: EpochAccumulationContext,
        singleStepFn: (Module, GRPORolloutInput) -> ([MLXArray], ModuleParameters),
        trackClip: Bool
    ) throws -> (gradients: ModuleParameters, loss: Float, kl: Float, clipped: Int) {
        if let plan = ctx.chunkedPlan, plan.options.packVarlen {
            return try packedEpochStep(model: ctx.model, group: ctx.group, config: ctx.config, plan: plan, trackClip: trackClip)
        }
        return try accumulateEpochGradients(
            model: ctx.model, group: ctx.group, config: ctx.config, singleStepFn: singleStepFn, trackClip: trackClip
        )
    }

    private static func accumulateEpochGradients(
        model: any LanguageModel,
        group: PreparedGRPOGroup,
        config: GRPOConfig,
        singleStepFn: (Module, GRPORolloutInput) -> ([MLXArray], ModuleParameters),
        trackClip: Bool
    ) throws -> (gradients: ModuleParameters, loss: Float, kl: Float, clipped: Int) {
        var accum: [String: MLXArray] = [:]
        var (lossSum, klSum, clippedSum) = (Float(0), Float(0), 0)
        let totalTokens = max(1, group.rollouts.reduce(0) { $0 + $1.responseIds.count })
        let groupCount = max(1, group.rollouts.count)
        for item in group.rollouts {
            try Task.checkCancellation()
            let weight: Float = config.lossType == .dapo
                ? (1.0 / Float(totalTokens))
                : (1.0 / Float(groupCount * max(1, item.responseIds.count)))
            let input = GRPORolloutInput(promptIds: group.promptIds, rollout: item, weight: weight)
            let (values, grads) = singleStepFn(model as Module, input)
            for (key, grad) in grads.flattened() {
                accum[key] = accum[key].map { $0 + grad } ?? grad
            }
            eval(Array(accum.values) + values)
            let (loss, kl) = (values[0].item(Float.self), values[1].item(Float.self))
            guard loss.isFinite, kl.isFinite else {
                throw BasaltError.inferenceError("grpo: policy gradient loss or KL became non-finite")
            }
            lossSum += loss
            klSum += kl
            if trackClip && values.count > 2 {
                clippedSum += Int(values[2].item(Float.self).rounded())
            }
            Memory.clearCache()
        }
        return (ModuleParameters.unflattened(accum.map { ($0.key, $0.value) }), lossSum, klSum, clippedSum)
    }
}

extension GRPOTrainer {
    static func rolloutObjective(
        model: any LanguageModel,
        item: GRPORolloutInput,
        config: GRPOConfig,
        trackClip: Bool = false
    ) -> [MLXArray] {
        let clipBounds = config.clipBounds
        let logPi: MLXArray
        if let plan = item.chunkedPlan, plan.options.packVarlen {
            guard let packed = try? ChunkedVarlenTrainingSupport.packedTokenLogProbs(
                model: model, sequences: [(item.promptIds, item.rollout.responseIds)], options: plan.options, isTraining: true
            ), let first = packed.first else {
                let nan = MLXArray(Float.nan)
                return trackClip ? [nan, nan, nan] : [nan, nan]
            }
            logPi = first
        } else {
            logPi = ChunkedVarlenTrainingSupport.prevalidatedTokenLogProbs(
                model: model, plan: item.chunkedPlan, promptIds: item.promptIds, responseIds: item.rollout.responseIds
            )
        }
        let logOld = MLXArray(item.rollout.oldLogProbs)
        let itemTerms = surrogateTerms(
            logPolicy: logPi,
            logOld: logOld,
            logReference: config.betaKL > 0 ? MLXArray(item.rollout.refLogProbs) : nil,
            advantage: item.rollout.advantage,
            clipBounds: clipBounds,
            betaKL: config.betaKL
        )
        let loss = itemTerms.unreducedLoss.sum() * item.weight
        let kl = stopGradient(itemTerms.klPerToken.sum()) * item.weight
        if trackClip {
            let clipped = TrainingStabilityMonitor.grpoClippedTokenCount(
                logPolicy: logPi,
                logOld: logOld,
                advantage: item.rollout.advantage,
                clipEpsilon: clipBounds.low,
                clipEpsilonHigh: clipBounds.high
            ).clipped
            return [loss, kl, clipped]
        }
        return [loss, kl]
    }
}

extension GRPOTrainer {
    static func resolveGroupRollouts(
        _ slot: GRPOTaskSlot,
        config: GRPOConfig,
        stops: Set<Int>,
        context: ModelContext,
        score: Scorer
    ) throws -> (rollouts: [GRPORollout], rewards: [Float], resamples: Int) {
        var attempt = 0
        while true {
            let rollouts = try sampleGroup(slot, config: config, stops: stops, context: context, score: score, attempt: attempt)
            let shaped = GRPOAdvantage.applyOverlongShaping(
                rewards: rollouts.map(\.reward),
                lengths: rollouts.map { $0.responseIds.count },
                maxLength: config.effectiveOverlongMaxLength,
                cacheLength: config.overlongCacheLength
            )
            if !config.dynamicSampling || GRPOAdvantage.hasNonZeroVariance(rewards: shaped) || attempt >= config.maxDynamicResampleAttempts {
                return (rollouts, shaped, attempt)
            }
            attempt += 1
        }
    }

    static func aggregateGroupObjective(
        terms: [(loss: MLXArray, kl: MLXArray, count: Int)],
        lossType: GRPOLossType,
        clipped: [MLXArray],
        trackClip: Bool
    ) -> [MLXArray] {
        let totalLoss: MLXArray
        let totalKL: MLXArray
        switch lossType {
        case .grpo:
            totalLoss = stacked(terms.map { $0.loss.mean() }).mean()
            totalKL = stacked(terms.map { stopGradient($0.kl.mean()) }).mean()
        case .dapo:
            let tokenCount = Float(max(1, terms.reduce(0) { $0 + $1.count }))
            totalLoss = stacked(terms.map { $0.loss.sum() }).sum() / tokenCount
            totalKL = stacked(terms.map { stopGradient($0.kl.sum()) }).sum() / tokenCount
        }
        if trackClip {
            return [totalLoss, totalKL, stacked(clipped).sum()]
        }
        return [totalLoss, totalKL]
    }
}

extension GRPOTrainer {
    private static func validateVarlenGroup(
        _ group: PreparedGRPOGroup,
        plan: ChunkedVarlenTrainingSupport.ValidatedChunkedPlan?
    ) throws {
        guard let plan, plan.options.packVarlen else { return }
        guard !group.promptIds.isEmpty, group.rollouts.allSatisfy({ !$0.responseIds.isEmpty }) else {
            throw BasaltError.invalidRequestStructure(details: "grpo: packVarlen requires non-empty prompt and response tokens")
        }
    }

    private static func clipEpochLogitsIfNeeded(
        optimizer: any Optimizer,
        model: any LanguageModel,
        group: PreparedGRPOGroup
    ) {
        guard let trainingOpt = optimizer as? TrainingOptimizer, trainingOpt.usesQKClip else { return }
        let seqs = group.rollouts.compactMap { rollout -> MLXArray? in
            let ids = group.promptIds + rollout.responseIds
            return ids.count > 1 ? MLXArray(ids.dropLast().map(Int32.init)).reshaped([1, ids.count - 1]) : nil
        }
        QKClipController.measureAndClipSequences(model: model, sequences: seqs, options: trainingOpt.options)
    }

    private static func rolloutSequenceLogProbs(
        promptIds: [Int],
        rollouts: [GRPORollout],
        model: any LanguageModel,
        plan: ChunkedVarlenTrainingSupport.ValidatedChunkedPlan?
    ) -> [[Float]] {
        let logProbs: [MLXArray]
        if let plan, plan.options.packVarlen,
           let packed = try? ChunkedVarlenTrainingSupport.packedTokenLogProbs(
               model: model, sequences: rollouts.map { (promptIds, $0.responseIds) }, options: plan.options, isTraining: false
           ), packed.count == rollouts.count {
            logProbs = packed
        } else {
            logProbs = rollouts.map {
                ChunkedVarlenTrainingSupport.prevalidatedTokenLogProbs(
                    model: model, plan: plan, promptIds: promptIds, responseIds: $0.responseIds, isTraining: false
                )
            }
        }
        return logProbs.map { lp in
            eval(lp)
            let vals = lp.asArray(Float.self)
            Memory.clearCache()
            return vals
        }
    }

    private static func packedEpochStep(
        model: any LanguageModel,
        group: PreparedGRPOGroup,
        config: GRPOConfig,
        plan: ChunkedVarlenTrainingSupport.ValidatedChunkedPlan,
        trackClip: Bool
    ) throws -> (gradients: ModuleParameters, loss: Float, kl: Float, clipped: Int) {
        guard !group.rollouts.isEmpty else { return (ModuleParameters(), 0, 0, 0) }
        let stepFn = valueAndGrad(model: model as Module) { _, _ in
            let (outputs, aux) = MoELoRAMath.withLoadBalanceCapture(in: model) {
                packedGroupObjective(model: model, group: group, config: config, plan: plan, trackClip: trackClip)
            }
            guard !outputs.isEmpty else { return outputs }
            var adjusted = outputs
            adjusted[0] = DiffPruningMath.applyingL0(to: adjusted[0] + aux, in: model)
            return adjusted
        }
        let (values, grads) = stepFn(model as Module, [])
        eval(Array(grads.flattened().map(\.1)) + values)
        let (loss, kl) = (values[0].item(Float.self), values[1].item(Float.self))
        guard loss.isFinite, kl.isFinite else {
            throw BasaltError.inferenceError("grpo: policy gradient loss or KL became non-finite")
        }
        let clipped = (trackClip && values.count > 2) ? Int(values[2].item(Float.self).rounded()) : 0
        return (grads, loss, kl, clipped)
    }

    private static func packedGroupObjective(
        model: any LanguageModel,
        group: PreparedGRPOGroup,
        config: GRPOConfig,
        plan: ChunkedVarlenTrainingSupport.ValidatedChunkedPlan,
        trackClip: Bool
    ) -> [MLXArray] {
        let sequences = group.rollouts.map { (promptIds: group.promptIds, responseIds: $0.responseIds) }
        guard let logPis = try? ChunkedVarlenTrainingSupport.packedTokenLogProbs(
            model: model, sequences: sequences, options: plan.options, isTraining: true
        ), logPis.count == group.rollouts.count else {
            let nan = MLXArray(Float.nan)
            return trackClip ? [nan, nan, nan] : [nan, nan]
        }
        let totalTokens = max(1, group.rollouts.reduce(0) { $0 + $1.responseIds.count })
        let groupCount = max(1, group.rollouts.count)
        let clipBounds = config.clipBounds
        var totalLoss = MLXArray(Float(0), dtype: .float32)
        var totalKL = MLXArray(Float(0), dtype: .float32)
        var totalClipped = MLXArray(Float(0), dtype: .float32)
        for (idx, item) in group.rollouts.enumerated() {
            let weight: Float = config.lossType == .dapo
                ? (1.0 / Float(totalTokens))
                : (1.0 / Float(groupCount * max(1, item.responseIds.count)))
            let logOld = MLXArray(item.oldLogProbs)
            let itemTerms = surrogateTerms(
                logPolicy: logPis[idx],
                logOld: logOld,
                logReference: config.betaKL > 0 ? MLXArray(item.refLogProbs) : nil,
                advantage: item.advantage,
                clipBounds: clipBounds,
                betaKL: config.betaKL
            )
            totalLoss = totalLoss + itemTerms.unreducedLoss.sum() * weight
            totalKL = totalKL + stopGradient(itemTerms.klPerToken.sum()) * weight
            if trackClip {
                totalClipped = totalClipped + TrainingStabilityMonitor.grpoClippedTokenCount(
                    logPolicy: logPis[idx], logOld: logOld, advantage: item.advantage,
                    clipEpsilon: clipBounds.low, clipEpsilonHigh: clipBounds.high
                ).clipped
            }
        }
        return trackClip ? [totalLoss, totalKL, totalClipped] : [totalLoss, totalKL]
    }
}
