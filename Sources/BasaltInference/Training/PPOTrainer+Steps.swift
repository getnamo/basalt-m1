import Foundation
import MLX
import MLXNN
import MLXLMCommon
import MLXOptimizers
import BasaltCore

private struct PPOLossInputs {
    let promptIds: [Int]
    let responseIds: [Int]
    let oldLogProbs: [Float]
    let advantages: [Float]
    let returns: [Float]
    let oldValues: [Float]
    let scale: Float
}

private struct PPOUpdateContext {
    let actorCritic: PPOActorCritic
    let norm: any UnaryLayer
    let policyOptimizer: TrainingOptimizer
    let valueOptimizer: AdamW
    let config: PPOConfig
    let model: any LanguageModel
}

extension PPOTrainer {
    static func runPPORounds(
        env: PPOEnvironment,
        config: PPOConfig,
        context: ModelContext
    ) throws -> (stats: PPORoundStats, valueHead: ScalarProjectionHead) {
        let stops = MLXInferenceEngine.stopTokenIds(context)
        let valueHead = withRandomState(MLXRandom.RandomState(seed: config.seed &+ 1)) {
            ScalarProjectionHead(inputDim: env.hiddenDim, hiddenDim: nil)
        }
        let actorCritic = PPOActorCritic(backbone: context.model as Module, valueHead: valueHead)
        let policyOptimizer = TrainingOptimizerFactory.make(options: config.effectiveOptimizerOptions, learningRate: config.learningRate)
        if policyOptimizer.usesQKClip {
            try QKClipController.validateTrainableSupport(for: context.model, prefix: "ppo")
        }
        let valueOptimizer = AdamW(learningRate: config.valueLearningRate, weightDecay: config.weightDecay)
        let updateCtx = PPOUpdateContext(
            actorCritic: actorCritic,
            norm: env.norm,
            policyOptimizer: policyOptimizer,
            valueOptimizer: valueOptimizer,
            config: config,
            model: context.model
        )
        var stats = PPORoundStats()
        for round in 0 ..< config.rounds {
            try Task.checkCancellation()
            let rollouts = try collectRoundRollouts(
                round: round,
                env: env,
                valueHead: valueHead,
                stops: stops,
                config: config,
                context: context
            )
            guard !rollouts.isEmpty else { continue }
            stats.meanRewards.append(rollouts.map(\.reward).reduce(Float(0), +) / Float(rollouts.count))
            for item in rollouts {
                stats.klSum += item.kl
                stats.klCount += 1
            }
            try applyPPOEpochs(round: round, rollouts: rollouts, ptxRows: env.ptxRows, updateCtx: updateCtx, stats: &stats)
        }
        return (stats, valueHead)
    }

    private static func applyPPOEpochs(
        round: Int,
        rollouts: [PPORollout],
        ptxRows: [DistillRow],
        updateCtx: PPOUpdateContext,
        stats: inout PPORoundStats
    ) throws {
        let config = updateCtx.config
        let wasTraining = updateCtx.model.training
        updateCtx.model.train(true)
        defer { updateCtx.model.train(wasTraining) }
        let stepFn = valueAndGrad(model: updateCtx.actorCritic) { (_, item: PPOLossInputs) in
            let (logPi, values) = policyLogProbsAndValues(
                model: updateCtx.model,
                valueHead: updateCtx.actorCritic.valueHead,
                norm: updateCtx.norm,
                promptIds: item.promptIds,
                responseIds: item.responseIds
            )
            let pLoss = clippedSurrogateLoss(
                logPolicy: logPi,
                logOld: MLXArray(item.oldLogProbs),
                advantages: MLXArray(item.advantages),
                clipEpsilon: config.clipEpsilon
            )
            let vLoss = valueCriticLoss(
                predicted: values,
                returns: MLXArray(item.returns),
                oldValues: MLXArray(item.oldValues),
                clipEpsilon: config.valueClipEpsilon
            )
            let base = (pLoss + MLXArray(config.valueLossCoeff) * vLoss) * item.scale
            let total = DiffPruningMath.applyingL0(to: base, in: updateCtx.model)
            return [total, stopGradient(pLoss), stopGradient(vLoss)]
        }
        for epoch in 0 ..< config.ppoEpochs {
            try Task.checkCancellation()
            var accum = try accumulateRollouts(rollouts: rollouts, stepFn: stepFn, actorCritic: updateCtx.actorCritic)
            var lossSum = accum.lossSum
            var ptxLossValue: Float = 0
            if config.ptxWeight > 0, !ptxRows.isEmpty {
                ptxLossValue = accumulatePTXGradients(
                    round: round, epoch: epoch, ptxRows: ptxRows, ptxWeight: config.ptxWeight, model: updateCtx.model, accum: &accum.grads
                )
                lossSum += config.ptxWeight * ptxLossValue
            }
            guard lossSum.isFinite else {
                throw BasaltError.inferenceError("ppo: loss became non-finite at round \(round)")
            }
            let (clipped, _) = clipGradNorm(
                gradients: ModuleParameters.unflattened(accum.grads.map { ($0.key, $0.value) }),
                maxNorm: config.maxGradNorm
            )
            applySplitGradients(clipped: clipped, updateCtx: updateCtx, rollouts: rollouts)
            stats.losses.append(lossSum)
            stats.policyLosses.append(accum.policySum)
            stats.valueLosses.append(accum.valueSum)
            if config.ptxWeight > 0 { stats.ptxLosses.append(ptxLossValue) }
        }
    }
}

extension PPOTrainer {
    private static func accumulateRollouts(
        rollouts: [PPORollout],
        stepFn: (PPOActorCritic, PPOLossInputs) -> ([MLXArray], ModuleParameters),
        actorCritic: PPOActorCritic
    ) throws -> (grads: [String: MLXArray], lossSum: Float, policySum: Float, valueSum: Float) {
        let scale = Float(1.0) / Float(max(1, rollouts.count))
        var accum: [String: MLXArray] = [:]
        var (lossSum, pSum, vSum) = (Float(0), Float(0), Float(0))
        for item in rollouts {
            try Task.checkCancellation()
            let input = PPOLossInputs(
                promptIds: item.promptIds,
                responseIds: item.responseIds,
                oldLogProbs: item.oldLogProbs,
                advantages: item.advantages,
                returns: item.returns,
                oldValues: item.oldValues,
                scale: scale
            )
            let (vals, grads) = stepFn(actorCritic, input)
            for (k, g) in grads.flattened() {
                accum[k] = accum[k].map { $0 + g } ?? g
            }
            eval(Array(accum.values) + vals)
            guard vals.count >= 3 else {
                throw BasaltError.inferenceError("ppo: objective returned no loss tensors")
            }
            lossSum += vals[0].item(Float.self)
            pSum += vals[1].item(Float.self) * scale
            vSum += vals[2].item(Float.self) * scale
            Memory.clearCache()
        }
        return (accum, lossSum, pSum, vSum)
    }

    private static func accumulatePTXGradients(
        round: Int,
        epoch: Int,
        ptxRows: [DistillRow],
        ptxWeight: Float,
        model: any LanguageModel,
        accum: inout [String: MLXArray]
    ) -> Float {
        let batchCount = min(2, ptxRows.count)
        let start = (round + epoch) % ptxRows.count
        let rows = (0 ..< batchCount).map { ptxRows[(start + $0) % ptxRows.count] }
        let (inputs, targets, mask) = MLXInferenceEngine.distillBatch(rows)
        let ptxStep = valueAndGrad(model: model as Module) { _, arrays in
            [DiffPruningMath.applyingL0(
                to: MLXInferenceEngine.maskedLoss(model, arrays[0], arrays[1], arrays[2]),
                in: model
            )]
        }
        let (vals, grads) = ptxStep(model as Module, [inputs, targets, mask])
        let weightArr = MLXArray(ptxWeight)
        for (key, grad) in grads.flattened() {
            let fullKey = "backbone.\(key)"
            let scaled = grad * weightArr
            accum[fullKey] = accum[fullKey].map { $0 + scaled } ?? scaled
        }
        eval(Array(accum.values) + vals)
        Memory.clearCache()
        return vals.first?.item(Float.self) ?? .nan
    }

    private static func applySplitGradients(
        clipped: ModuleParameters,
        updateCtx: PPOUpdateContext,
        rollouts: [PPORollout]
    ) {
        var policyList: [(String, MLXArray)] = []
        var valueList: [(String, MLXArray)] = []
        for (key, grad) in clipped.flattened() {
            if key.hasPrefix("backbone.") {
                policyList.append((String(key.dropFirst("backbone.".count)), grad))
            } else if key.hasPrefix("value_head.") {
                valueList.append((String(key.dropFirst("value_head.".count)), grad))
            }
        }
        if !policyList.isEmpty {
            updateCtx.policyOptimizer.update(model: updateCtx.model as Module, gradients: ModuleParameters.unflattened(policyList))
        }
        if !valueList.isEmpty {
            updateCtx.valueOptimizer.update(model: updateCtx.actorCritic.valueHead, gradients: ModuleParameters.unflattened(valueList))
        }
        eval(updateCtx.model as Module, updateCtx.actorCritic.valueHead, updateCtx.policyOptimizer, updateCtx.valueOptimizer)
        Memory.clearCache()
        if updateCtx.policyOptimizer.usesQKClip {
            let seqs = rollouts.compactMap { item -> MLXArray? in
                let ids = item.promptIds + item.responseIds
                return ids.count > 1 ? MLXArray(ids.dropLast().map(Int32.init)).reshaped([1, ids.count - 1]) : nil
            }
            QKClipController.measureAndClipSequences(model: updateCtx.model, sequences: seqs, options: updateCtx.policyOptimizer.options)
        }
    }
}
