import Foundation
import MLX
import MLXNN
import MLXLMCommon
import MLXOptimizers
import BasaltCore

private struct SARMEvalMetrics: Sendable {
    let accuracy: Float
    let meanMargin: Float
    let meanActiveFeatures: Double
    let deadFeatureFraction: Double
    let reconstructionMSE: Double
}

public enum SARMTrainer {
    static func train(
        pairs: [PreferencePair],
        config: SARMTrainConfig,
        directory: URL?,
        context: ModelContext
    ) throws -> (head: SARMRewardHead, report: SARMTrainReport) {
        try config.validate(prefix: "sarm")
        let (norm, hiddenDim) = try ForwardHiddenExtractor.validateSupport(model: context.model, prefix: "sarm")
        let tokenized = try OfflineDPOTrainer.tokenize(pairs, maxSeqLen: config.maxSeqLen, context: context)
        guard !tokenized.isEmpty else {
            throw BasaltError.invalidRequestStructure(
                details: "sarm: no valid tokenized preference pairs within maxSeqLen \(config.maxSeqLen)"
            )
        }
        let cached = try RewardHeadTrainer.extractHiddenPairs(tokenized: tokenized, model: context.model, norm: norm)
        return try trainOnCachedHidden(cached: cached, hiddenDim: hiddenDim, config: config, directory: directory)
    }

    static func trainOnCachedHidden(
        cached: [CachedHiddenPair],
        hiddenDim: Int,
        config: SARMTrainConfig,
        directory: URL?
    ) throws -> (head: SARMRewardHead, report: SARMTrainReport) {
        try config.validate(prefix: "sarm")
        guard !cached.isEmpty else {
            throw BasaltError.invalidRequestStructure(details: "sarm: cached hidden pairs cannot be empty")
        }
        let head = withRandomState(MLXRandom.RandomState(seed: config.seed)) {
            SARMRewardHead(config: config.headConfig(inputDim: hiddenDim))
        }
        eval(head)
        let before = try evaluate(head: head, cached: cached, hiddenDim: hiddenDim)
        let wasTraining = head.training
        head.train(true)
        defer {
            head.sae.unfreeze()
            head.rewardProj.unfreeze()
            head.train(wasTraining)
        }
        let (saeLosses, rewardLosses): ([Float], [Float])
        switch config.stage {
        case .twoStage:
            saeLosses = try optimizeSAEStage(head: head, cached: cached, hiddenDim: hiddenDim, config: config)
            rewardLosses = try optimizeRewardStage(head: head, cached: cached, hiddenDim: hiddenDim, config: config)
        case .joint:
            saeLosses = []
            rewardLosses = try optimizeJointStage(head: head, cached: cached, hiddenDim: hiddenDim, config: config)
        }
        head.train(false)
        let after = try evaluate(head: head, cached: cached, hiddenDim: hiddenDim)
        if let directory {
            try head.save(to: directory, prefix: "sarm_head")
        }
        var report = SARMTrainReport(stage: config.stage, saeDim: config.saeDim, outputPath: directory?.path ?? "")
        report.saeLosses = saeLosses
        report.rewardLosses = rewardLosses
        report.accuracyBefore = before.accuracy
        report.accuracyAfter = after.accuracy
        report.meanMarginBefore = before.meanMargin
        report.meanMarginAfter = after.meanMargin
        report.meanActiveFeatures = after.meanActiveFeatures
        report.deadFeatureFraction = after.deadFeatureFraction
        report.reconstructionMSE = after.reconstructionMSE
        return (head, report)
    }
}

private extension SARMTrainer {
    static func optimizeSAEStage(
        head: SARMRewardHead,
        cached: [CachedHiddenPair],
        hiddenDim: Int,
        config: SARMTrainConfig
    ) throws -> [Float] {
        head.rewardProj.freeze()
        head.sae.unfreeze()
        defer { head.rewardProj.unfreeze() }
        let optimizer = AdamW(learningRate: config.learningRate, weightDecay: config.weightDecay)
        let reconW = config.reconWeight
        let l1W = config.l1Weight
        let stepFn = valueAndGrad(model: head.sae) { sae, arrays in
            let x = arrays[0]
            let (z, xHat) = sae(x)
            let recon = mean(square(xHat - x))
            let l1 = mean(abs(z))
            return [MLXArray(reconW) * recon + MLXArray(l1W) * l1]
        }
        var rng = SplitMix64(seed: config.seed)
        var order: [Int] = []
        var cursor = 0
        var losses: [Float] = []
        losses.reserveCapacity(config.saeIterations)
        for step in 0 ..< config.saeIterations {
            try Task.checkCancellation()
            let batch = OfflineDPOTrainer.nextBatch(from: cached, batchSize: config.batchSize, order: &order, cursor: &cursor, rng: &rng)
            let stackedHidden = MLXArray(batch.flatMap { $0.chosen + $0.rejected }).reshaped([batch.count * 2, hiddenDim])
            let (values, grads) = stepFn(head.sae, [stackedHidden])
            let (clipped, _) = clipGradNorm(gradients: grads, maxNorm: config.maxGradNorm)
            optimizer.update(model: head.sae, gradients: clipped)
            head.sae.projectDecoderColumnsToUnitNorm()
            eval(head.sae, optimizer, values)
            let loss = values[0].item(Float.self)
            guard loss.isFinite else {
                throw BasaltError.inferenceError("sarm: SAE loss became non-finite at step \(step)")
            }
            losses.append(loss)
        }
        return losses
    }

    static func optimizeRewardStage(
        head: SARMRewardHead,
        cached: [CachedHiddenPair],
        hiddenDim: Int,
        config: SARMTrainConfig
    ) throws -> [Float] {
        head.sae.freeze()
        head.rewardProj.unfreeze()
        defer { head.sae.unfreeze() }
        let optimizer = AdamW(learningRate: config.learningRate, weightDecay: config.weightDecay)
        let stepFn = valueAndGrad(model: head.rewardProj) { proj, arrays in
            let rW = proj(arrays[0]).asType(.float32).squeezed(axis: -1)
            let rL = proj(arrays[1]).asType(.float32).squeezed(axis: -1)
            return [RewardHeadTrainer.bradleyTerryLoss(chosenScores: rW, rejectedScores: rL)]
        }
        var rng = SplitMix64(seed: config.seed ^ 0x9E37_79B9_7F4A_7C15)
        var order: [Int] = []
        var cursor = 0
        var losses: [Float] = []
        losses.reserveCapacity(config.iterations)
        for step in 0 ..< config.iterations {
            try Task.checkCancellation()
            let batch = OfflineDPOTrainer.nextBatch(from: cached, batchSize: config.batchSize, order: &order, cursor: &cursor, rng: &rng)
            let chosenArr = MLXArray(batch.flatMap(\.chosen)).reshaped([batch.count, hiddenDim])
            let rejectedArr = MLXArray(batch.flatMap(\.rejected)).reshaped([batch.count, hiddenDim])
            let zW = stopGradient(head.sae.encode(chosenArr))
            let zL = stopGradient(head.sae.encode(rejectedArr))
            let (values, grads) = stepFn(head.rewardProj, [zW, zL])
            let (clipped, _) = clipGradNorm(gradients: grads, maxNorm: config.maxGradNorm)
            optimizer.update(model: head.rewardProj, gradients: clipped)
            eval(head.rewardProj, optimizer, values)
            let loss = values[0].item(Float.self)
            guard loss.isFinite else {
                throw BasaltError.inferenceError("sarm: reward stage loss became non-finite at step \(step)")
            }
            losses.append(loss)
        }
        return losses
    }

    static func optimizeJointStage(
        head: SARMRewardHead,
        cached: [CachedHiddenPair],
        hiddenDim: Int,
        config: SARMTrainConfig
    ) throws -> [Float] {
        head.sae.unfreeze()
        head.rewardProj.unfreeze()
        let optimizer = AdamW(learningRate: config.learningRate, weightDecay: config.weightDecay)
        let reconW = config.reconWeight
        let l1W = config.l1Weight
        let stepFn = valueAndGrad(model: head) { model, arrays in
            let (rW, zW, recW) = model.forwardWithLatents(arrays[0])
            let (rL, zL, recL) = model.forwardWithLatents(arrays[1])
            let bt = RewardHeadTrainer.bradleyTerryLoss(chosenScores: rW, rejectedScores: rL)
            let recon = MLXArray(Float(0.5)) * (mean(square(recW - arrays[0])) + mean(square(recL - arrays[1])))
            let l1 = MLXArray(Float(0.5)) * (mean(abs(zW)) + mean(abs(zL)))
            return [bt + MLXArray(reconW) * recon + MLXArray(l1W) * l1]
        }
        var rng = SplitMix64(seed: config.seed)
        var order: [Int] = []
        var cursor = 0
        var losses: [Float] = []
        losses.reserveCapacity(config.iterations)
        for step in 0 ..< config.iterations {
            try Task.checkCancellation()
            let batch = OfflineDPOTrainer.nextBatch(from: cached, batchSize: config.batchSize, order: &order, cursor: &cursor, rng: &rng)
            let chosenArr = MLXArray(batch.flatMap(\.chosen)).reshaped([batch.count, hiddenDim])
            let rejectedArr = MLXArray(batch.flatMap(\.rejected)).reshaped([batch.count, hiddenDim])
            let (values, grads) = stepFn(head, [chosenArr, rejectedArr])
            let (clipped, _) = clipGradNorm(gradients: grads, maxNorm: config.maxGradNorm)
            optimizer.update(model: head, gradients: clipped)
            head.sae.projectDecoderColumnsToUnitNorm()
            eval(head, optimizer, values)
            let loss = values[0].item(Float.self)
            guard loss.isFinite else {
                throw BasaltError.inferenceError("sarm: joint training loss became non-finite at step \(step)")
            }
            losses.append(loss)
        }
        return losses
    }
}

private extension SARMTrainer {
    static func evaluate(
        head: SARMRewardHead,
        cached: [CachedHiddenPair],
        hiddenDim: Int
    ) throws -> SARMEvalMetrics {
        let chosenArr = MLXArray(cached.flatMap(\.chosen)).reshaped([cached.count, hiddenDim])
        let rejectedArr = MLXArray(cached.flatMap(\.rejected)).reshaped([cached.count, hiddenDim])
        let (rW, zW, recW) = head.forwardWithLatents(chosenArr)
        let (rL, zL, recL) = head.forwardWithLatents(rejectedArr)
        let margins = rW - rL
        let mseArr = MLXArray(Float(0.5)) * (mean(square(recW - chosenArr)) + mean(square(recL - rejectedArr)))
        let allZ = concatenated([zW, zL], axis: 0)
        let activePerFeature = sum((abs(allZ) .> Float(0)).asType(.int32), axis: 0)
        let activePerSample = sum((abs(allZ) .> Float(0)).asType(.int32), axis: -1)
        eval(margins, mseArr, activePerFeature, activePerSample)
        let marginVals = margins.asArray(Float.self)
        guard marginVals.allSatisfy(\.isFinite) else {
            throw BasaltError.inferenceError("sarm: non-finite evaluation margin")
        }
        let mse = Double(mseArr.item(Float.self))
        guard mse.isFinite else {
            throw BasaltError.inferenceError("sarm: non-finite reconstruction MSE")
        }
        let correct = marginVals.count { $0 > 0 }
        let meanMargin = marginVals.reduce(Float(0), +) / Float(max(1, marginVals.count))
        let featureCounts = activePerFeature.asArray(Int32.self).map(Int.init)
        let sampleCounts = activePerSample.asArray(Int32.self).map(Int.init)
        let stepCount = sampleCounts.count
        let dead = SARMAttributionMath.deadFeatureMetrics(activationCounts: featureCounts, totalSamples: stepCount)
        return SARMEvalMetrics(
            accuracy: Float(correct) / Float(max(1, marginVals.count)),
            meanMargin: meanMargin,
            meanActiveFeatures: SARMAttributionMath.meanL0(activeCounts: sampleCounts),
            deadFeatureFraction: dead.deadFraction,
            reconstructionMSE: mse
        )
    }
}
