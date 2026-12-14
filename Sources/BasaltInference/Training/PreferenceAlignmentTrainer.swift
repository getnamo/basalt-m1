import Foundation
import MLX
import MLXNN
import MLXLMCommon
import MLXOptimizers
import BasaltCore

protocol PreferenceSequenceSample {
    var promptIds: [Int] { get }
    var primaryResponseIds: [Int] { get }
}

extension CachedDPOPair: PreferenceSequenceSample {
    var promptIds: [Int] { pair.promptIds }
    var primaryResponseIds: [Int] { pair.chosenIds }
}

struct CachedKTOExample: Sendable, PreferenceSequenceSample {
    let promptIds: [Int]
    let completionIds: [Int]
    let desirable: Bool
    let refLogp: Float

    var primaryResponseIds: [Int] { completionIds }
}

private final class KTOZ0State {
    var value: Float = 0
}

private struct KTOFinalizeInput {
    let cached: [CachedKTOExample]
    let evalSubset: [TokenizedPreferencePair]
    let entropyBefore: Float
    let before: DPOEvalMetrics
    let losses: [Float]
    let stabilitySummary: TrainingStabilitySummary?
    let configuration: ConfiguredAdapter
    let config: OfflineDPOConfig
    let directory: URL
    let family: String?
    let rubricSummary: RubricKTOFilterSummary?
}

public enum KTOTrainer {
    public static func batchLoss(
        policyLogProbs: [MLXArray],
        refLogps: [Float],
        desirable: [Bool],
        beta: Float,
        weights: KTOWeights = KTOWeights(),
        z0Override: MLXArray? = nil
    ) -> MLXArray {
        let count = min(policyLogProbs.count, min(refLogps.count, desirable.count))
        guard count > 0 else { return MLXArray(Float(0)) }
        let logRatios = (0 ..< count).map { policyLogProbs[$0].sum() - MLXArray(refLogps[$0]) }
        let z0: MLXArray
        if let z0Override {
            z0 = z0Override
        } else if count >= 2 {
            z0 = maximum(MLXArray(Float(0)), stopGradient(stacked(logRatios).mean()))
        } else {
            z0 = MLXArray(Float(0))
        }
        let betaArr = MLXArray(beta)
        var losses: [MLXArray] = []
        losses.reserveCapacity(count)
        for index in 0 ..< count {
            let signed = desirable[index]
                ? betaArr * (logRatios[index] - z0)
                : betaArr * (z0 - logRatios[index])
            let weight = desirable[index] ? weights.desirable : weights.undesirable
            losses.append(MLXArray(weight) * sigmoid(-signed))
        }
        return stacked(losses).mean()
    }

    static func batchLossWithMeanRatio(
        policyLogProbs: [MLXArray],
        refLogps: [Float],
        desirable: [Bool],
        config: OfflineDPOConfig,
        previousZ0: Float
    ) -> (loss: MLXArray, meanLogRatio: MLXArray) {
        let count = min(policyLogProbs.count, min(refLogps.count, desirable.count))
        guard count > 0 else { return (MLXArray(Float(0)), MLXArray(Float(0))) }
        let logRatios = (0 ..< count).map { policyLogProbs[$0].sum() - MLXArray(refLogps[$0]) }
        let meanRatio = stopGradient(stacked(logRatios).mean())
        let z0Override: MLXArray? = config.ktoZ0EMADecay.map { decay in
            let current = maximum(MLXArray(Float(0)), meanRatio)
            return MLXArray(decay * max(0, previousZ0)) + MLXArray(1.0 - decay) * current
        }
        let loss = batchLoss(
            policyLogProbs: policyLogProbs,
            refLogps: refLogps,
            desirable: desirable,
            beta: config.beta,
            weights: KTOWeights(desirable: config.ktoDesirableWeight, undesirable: config.ktoUndesirableWeight),
            z0Override: z0Override
        )
        return (loss, meanRatio)
    }

    static func train(
        examples: [BinaryFeedbackExample],
        config: OfflineDPOConfig,
        directory: URL,
        family: String?,
        context: ModelContext,
        baseContext: PEFTBaseContext = PEFTBaseContext()
    ) throws -> OfflineDPOReport {
        try config.effectiveOptimizerOptions.validateAdapterCompatible(prefix: "kto")
        let (effectiveExamples, rubricSummary) = try applyRubricFilter(examples: examples, config: config, context: context)
        let tokenized = try tokenize(effectiveExamples, maxSeqLen: config.maxSeqLen, context: context)
        guard !tokenized.isEmpty else {
            throw BasaltError.invalidRequestStructure(details: "kto: no valid tokenized examples within maxSeqLen \(config.maxSeqLen)")
        }
        let usesQKClip = config.effectiveOptimizerOptions.kind == .muonclip
        if usesQKClip { try QKClipController.validateModelSupport(for: context.model, prefix: "kto") }
        var qkRestore: QKClipTrainableRestore?
        defer {
            withTaskCancellationShield {
                qkRestore?.restore()
                _ = PHMAdapterApplicator.revert(in: context.model)
            }
        }
        let (configuration, cached) = try attachAndCacheReference(
            tokenized: tokenized, config: config, model: context.model, baseContext: baseContext
        )
        if let qat = config.qat {
            _ = try QATAdapterApplicator.apply(
                to: context.model, config: qat, adapterScale: QATAdapterApplicator.scale(for: configuration)
            )
        }
        if usesQKClip { qkRestore = try QKClipController.prepareTrainableTargets(in: context.model, prefix: "kto") }
        let evalSubset = Array(tokenized.prefix(min(4, tokenized.count)).map {
            TokenizedPreferencePair(promptIds: $0.promptIds, chosenIds: $0.completionIds, rejectedIds: $0.completionIds)
        })
        let (entropyBefore, before) = QATAdapterApplicator.withCachedInference(in: context.model) {
            (ADPOTrainer.policyEntropy(model: context.model, pairs: evalSubset), evaluate(model: context.model, cached: cached))
        }
        let (losses, stabilitySummary) = try optimizeKTO(
            cached: cached, evalSubset: evalSubset, entropyBefore: entropyBefore, config: config, model: context.model
        )
        return try finalizeReport(
            context: context,
            input: KTOFinalizeInput(
                cached: cached,
                evalSubset: evalSubset,
                entropyBefore: entropyBefore,
                before: before,
                losses: losses,
                stabilitySummary: stabilitySummary,
                configuration: configuration,
                config: config,
                directory: directory,
                family: family,
                rubricSummary: rubricSummary
            )
        )
    }

    private static func optimizeKTO(
        cached: [CachedKTOExample],
        evalSubset: [TokenizedPreferencePair],
        entropyBefore: Float,
        config: OfflineDPOConfig,
        model: any LanguageModel
    ) throws -> (losses: [Float], stabilitySummary: TrainingStabilitySummary?) {
        let z0State = KTOZ0State()
        return try OfflineDPOTrainer.optimizeLoop(
            items: cached,
            evalContext: EntropyGuardContext(subset: evalSubset, entropyBefore: entropyBefore),
            config: config,
            model: model,
            onStepValues: { values in
                guard let decay = config.ktoZ0EMADecay, values.count > 1 else { return }
                z0State.value = KTOMath.emaKLBaseline(
                    previousZ0: z0State.value,
                    logRatios: [values[1].item(Float.self)],
                    decay: decay
                )
            }
        ) { batch in
            let logProbs = batch.map { item in
                ADPOTrainer.tokenLogProbs(model: model, promptIds: item.promptIds, responseIds: item.completionIds)
            }
            let out = batchLossWithMeanRatio(
                policyLogProbs: logProbs,
                refLogps: batch.map(\.refLogp),
                desirable: batch.map(\.desirable),
                config: config,
                previousZ0: z0State.value
            )
            return [out.loss, out.meanLogRatio]
        }
    }

    private static func finalizeReport(context: ModelContext, input: KTOFinalizeInput) throws -> OfflineDPOReport {
        let (entropyAfter, after) = QATAdapterApplicator.withCachedInference(in: context.model) {
            (ADPOTrainer.policyEntropy(model: context.model, pairs: input.evalSubset), evaluate(model: context.model, cached: input.cached))
        }
        let gatePassed: Bool? = try input.config.gate.map { gate in
            try QATAdapterApplicator.withCachedInference(in: context.model) {
                try MLXInferenceEngine.gate(gate, context: context, live: [:], family: input.family).passed
            }
        }
        try MLXInferenceEngine.saveConfiguredAdapter(input.configuration, model: context.model, to: input.directory)
        var report = OfflineDPOReport(outputPath: input.directory.path)
        report.losses = input.losses
        report.meanMarginBefore = input.before.meanMargin
        report.meanMarginAfter = after.meanMargin
        report.preferenceAccuracyBefore = input.before.accuracy
        report.preferenceAccuracyAfter = after.accuracy
        report.klDivergence = after.klDivergence
        report.gatePassed = gatePassed
        report.stabilitySummary = input.stabilitySummary
        report.entropyBefore = input.entropyBefore
        report.entropyAfter = entropyAfter
        report.sharpeningTax = ADPOMetrics.sharpeningTax(before: input.entropyBefore, after: entropyAfter)
        report.rubricFilteredPairs = input.rubricSummary?.filteredCount
        report.rubricMeanMargin = input.rubricSummary?.meanSignedScore
        return report
    }
}

extension KTOTrainer {
    private static func applyRubricFilter(
        examples: [BinaryFeedbackExample],
        config: OfflineDPOConfig,
        context: ModelContext
    ) throws -> ([BinaryFeedbackExample], RubricKTOFilterSummary?) {
        let activeRubric: RubricDefinition?
        if let inline = config.rubric {
            try inline.validate(prefix: "kto")
            activeRubric = inline
        } else if let path = config.rubricPath {
            activeRubric = try RubricDefinition.load(from: path, prefix: "kto")
        } else {
            activeRubric = nil
        }
        guard let activeRubric else { return (examples, nil) }
        let judge = activeRubric.containsJudgeCriterion ? AutoRubricSynthesizer.makeSyncModelJudge(context: context) : nil
        let summary = AutoRubricSynthesizer.filterAndScoreKTOExamplesSync(
            examples,
            rubric: activeRubric,
            minMargin: config.minRubricMargin ?? 0.0,
            judge: judge
        )
        guard !summary.kept.isEmpty else {
            throw BasaltError.invalidRequestStructure(details: "kto: rubric filtered out all \(examples.count) examples")
        }
        return (summary.kept, summary)
    }
    static func tokenize(
        _ examples: [BinaryFeedbackExample],
        maxSeqLen: Int,
        context: ModelContext
    ) throws -> [(promptIds: [Int], completionIds: [Int], desirable: Bool)] {
        let vocab = MLXInferenceEngine.vocabularySize(context.model)
        let eos = context.tokenizer.eosTokenId.map { [$0] } ?? []
        var tokenized: [(promptIds: [Int], completionIds: [Int], desirable: Bool)] = []
        tokenized.reserveCapacity(examples.count)
        for example in examples {
            try Task.checkCancellation()
            let promptIds = try MLXInferenceEngine.labPrompt(example.prompt, context)
            guard promptIds.count < maxSeqLen, OfflineDPOTrainer.isValidTokens(promptIds, vocab: vocab) else { continue }
            let budget = maxSeqLen - promptIds.count
            let completionIds = Array((context.tokenizer.encode(text: example.completion, addSpecialTokens: false) + eos).prefix(budget))
            guard OfflineDPOTrainer.isValidTokens(completionIds, vocab: vocab) else { continue }
            tokenized.append((promptIds: promptIds, completionIds: completionIds, desirable: example.desirable))
        }
        return tokenized
    }

    static func attachAndCacheReference(
        tokenized: [(promptIds: [Int], completionIds: [Int], desirable: Bool)],
        config: OfflineDPOConfig,
        model: any LanguageModel,
        baseContext: PEFTBaseContext = PEFTBaseContext()
    ) throws -> (ConfiguredAdapter, [CachedKTOExample]) {
        if let initPath = config.initialAdapterPath {
            let initURL = URL(fileURLWithPath: (initPath as NSString).expandingTildeInPath)
            let resolved = OfflineDPOTrainer.resolveBaseContext(
                modelDirectory: nil,
                initialAdapterURL: initURL,
                assumeResidualBase: config.assumeResidualBase
            )
            let effectiveBase = PEFTBaseContext(
                quantAlignedInit: baseContext.quantAlignedInit ?? resolved.quantAlignedInit,
                assumeResidualBase: baseContext.assumeResidualBase || resolved.assumeResidualBase,
                recomputeSpectralResidual: baseContext.recomputeSpectralResidual || resolved.recomputeSpectralResidual
            )
            let configuration = try OfflineDPOTrainer.attachInitialAdapter(at: initURL, to: model, baseContext: effectiveBase)
            let cached = try cacheReference(tokenized, model: model)
            return (configuration, cached)
        }
        let cached = try cacheReference(tokenized, model: model)
        let method = MLXInferenceEngine.configuredMethod(explicit: config.method, fallbackRank: config.rank)
        let keys = QKClipController.targetKeysIfNeeded(for: model, usesQKClip: config.effectiveOptimizerOptions.kind == .muonclip)
        let configuration = try withRandomState(MLXRandom.RandomState(seed: config.seed)) {
            try MLXInferenceEngine.attachConfiguredAdapter(to: model, layers: config.layers, method: method, keys: keys)
        }
        return (configuration, cached)
    }

    private static func cacheReference(
        _ examples: [(promptIds: [Int], completionIds: [Int], desirable: Bool)],
        model: any LanguageModel
    ) throws -> [CachedKTOExample] {
        var cached: [CachedKTOExample] = []
        cached.reserveCapacity(examples.count)
        for item in examples {
            try Task.checkCancellation()
            let lp = ADPOTrainer.tokenLogProbs(model: model, promptIds: item.promptIds, responseIds: item.completionIds).sum()
            eval(lp)
            cached.append(CachedKTOExample(
                promptIds: item.promptIds,
                completionIds: item.completionIds,
                desirable: item.desirable,
                refLogp: lp.item(Float.self)
            ))
        }
        return cached
    }

    static func evaluate(model: any LanguageModel, cached: [CachedKTOExample]) -> DPOEvalMetrics {
        guard !cached.isEmpty else { return DPOEvalMetrics(meanMargin: 0, accuracy: 0, klDivergence: 0) }
        var rewards: [Float] = []
        var desirableRewards: [Float] = []
        var undesirableRewards: [Float] = []
        var klSum: Float = 0
        rewards.reserveCapacity(cached.count)
        for item in cached {
            let lp = ADPOTrainer.tokenLogProbs(model: model, promptIds: item.promptIds, responseIds: item.completionIds).sum()
            eval(lp)
            let pi = lp.item(Float.self)
            let reward = pi - item.refLogp
            rewards.append(reward)
            if item.desirable { desirableRewards.append(reward) } else { undesirableRewards.append(reward) }
            let n = Float(max(1, item.completionIds.count))
            klSum += DPOMath.schulmanKL(logPolicy: pi / n, logReference: item.refLogp / n)
        }
        let z0 = KTOMath.referenceKLBaseline(logRatios: rewards)
        let correct = zip(cached, rewards).filter { $0.0.desirable ? ($0.1 > z0) : ($0.1 < z0) }.count
        return DPOEvalMetrics(
            meanMargin: ktoMargin(desirable: desirableRewards, undesirable: undesirableRewards),
            accuracy: Float(correct) / Float(cached.count),
            klDivergence: klSum / Float(cached.count)
        )
    }

    private static func ktoMargin(desirable: [Float], undesirable: [Float]) -> Float {
        let posMean = desirable.isEmpty ? Float(0) : desirable.reduce(Float(0), +) / Float(desirable.count)
        let negMean = undesirable.isEmpty ? Float(0) : undesirable.reduce(Float(0), +) / Float(undesirable.count)
        if !desirable.isEmpty && !undesirable.isEmpty { return posMean - negMean }
        return desirable.isEmpty ? -negMean : posMean
    }
}
