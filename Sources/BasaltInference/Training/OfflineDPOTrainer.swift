import Foundation
import MLX
import MLXNN
import MLXLMCommon
import MLXOptimizers
import BasaltCore

struct CachedDPOPair: Sendable {
    let pair: TokenizedPreferencePair
    let refChosenLogp: Float
    let refRejectedLogp: Float
}

struct DPOEvalMetrics: Sendable {
    let meanMargin: Float
    let accuracy: Float
    let klDivergence: Float
}

struct DPOEvalRunInput {
    let tokenized: [TokenizedPreferencePair]
    let cached: [CachedDPOPair]
    let configuration: ConfiguredAdapter
    let directory: URL
    let family: String?
    let rubricSummary: RubricPairFilterSummary?
    var chunkedPlan: ChunkedVarlenTrainingSupport.ValidatedChunkedPlan? = nil
}

struct DPOReportContext: Sendable {
    let directory: URL
    let losses: [Float]
    let before: DPOEvalMetrics
    let after: DPOEvalMetrics
    let entropyBefore: Float
    let entropyAfter: Float
    let gatePassed: Bool?
    let stabilitySummary: TrainingStabilitySummary?
    let rubricSummary: RubricPairFilterSummary?
}

struct EntropyGuardContext: Sendable {
    let subset: [TokenizedPreferencePair]
    let entropyBefore: Float
}

public enum OfflineDPOTrainer {
    static func makeOptimizer(_ kind: TrainingOptimizerKind = .adamw, learningRate: Float, weightDecay: Float) -> any Optimizer {
        TrainingOptimizerFactory.make(kind, learningRate: learningRate, weightDecay: weightDecay)
    }

    static func makeOptimizer(_ options: TrainingOptimizerOptions, learningRate: Float) -> TrainingOptimizer {
        TrainingOptimizerFactory.make(options: options, learningRate: learningRate)
    }

    public static func pairLoss(
        chosenLogProbs: MLXArray,
        rejectedLogProbs: MLXArray,
        refChosenLogp: Float,
        refRejectedLogp: Float,
        beta: Float,
        labelSmoothing: Float
    ) -> (loss: MLXArray, margin: MLXArray) {
        let deltaW = chosenLogProbs.sum() - MLXArray(refChosenLogp)
        let deltaL = rejectedLogProbs.sum() - MLXArray(refRejectedLogp)
        let margin = MLXArray(beta) * (deltaW - deltaL)
        return (smoothSigmoidLoss(margin: margin, labelSmoothing: labelSmoothing), margin)
    }

    public static func orpoLoss(
        chosenLogProbs: MLXArray,
        rejectedLogProbs: MLXArray,
        lambda: Float
    ) -> (loss: MLXArray, margin: MLXArray) {
        let meanW = chosenLogProbs.mean()
        let meanL = rejectedLogProbs.mean()
        let logOR = orpoLogOdds(meanW) - orpoLogOdds(meanL)
        let sftLoss = -meanW
        let loss = sftLoss + MLXArray(lambda) * ADPOTrainer.negLogSigmoid(logOR)
        return (loss, logOR)
    }

    public static func simpoLoss(
        chosenLogProbs: MLXArray,
        rejectedLogProbs: MLXArray,
        beta: Float,
        gamma: Float,
        labelSmoothing: Float = 0.0
    ) -> (loss: MLXArray, margin: MLXArray) {
        let margin = MLXArray(beta) * (chosenLogProbs.mean() - rejectedLogProbs.mean())
        let scaled = margin - MLXArray(gamma)
        return (smoothSigmoidLoss(margin: scaled, labelSmoothing: labelSmoothing), margin)
    }

    private static func orpoLogOdds(_ meanLogProb: MLXArray) -> MLXArray {
        let safeLogProb = minimum(meanLogProb, MLXArray(Float(-1e-6)))
        let oneMinusP = maximum(MLXArray(Float(1)) - exp(safeLogProb), MLXArray(Float(1e-6)))
        return meanLogProb - log(oneMinusP)
    }

    private static func smoothSigmoidLoss(margin: MLXArray, labelSmoothing: Float) -> MLXArray {
        let primary = ADPOTrainer.negLogSigmoid(margin)
        guard labelSmoothing > 0 else { return primary }
        let smooth = ADPOTrainer.negLogSigmoid(-margin)
        let eps = MLXArray(labelSmoothing)
        return (MLXArray(Float(1)) - eps) * primary + eps * smooth
    }

    static func train(
        pairs: [PreferencePair],
        config: OfflineDPOConfig,
        directory: URL,
        family: String?,
        context: ModelContext,
        baseContext: PEFTBaseContext = PEFTBaseContext()
    ) throws -> OfflineDPOReport {
        let prefix = config.algorithm.rawValue
        try config.effectiveOptimizerOptions.validateAdapterCompatible(prefix: prefix)
        if config.qat != nil {
            try QATAdapterApplicator.validateCompatibility(method: config.method, prefix: prefix)
        }
        let (effectivePairs, rubricSummary) = try applyRubricFilter(pairs: pairs, config: config, context: context, prefix: prefix)
        let tokenized = try tokenize(effectivePairs, maxSeqLen: config.maxSeqLen, context: context)
        guard !tokenized.isEmpty else {
            throw BasaltError.invalidRequestStructure(details: "\(prefix): no valid tokenized preference pairs within maxSeqLen \(config.maxSeqLen)")
        }
        let usesQKClip = config.effectiveOptimizerOptions.kind == .muonclip
        if usesQKClip { try QKClipController.validateModelSupport(for: context.model, prefix: prefix) }
        var qkRestore: QKClipTrainableRestore?
        defer {
            withTaskCancellationShield {
                qkRestore?.restore()
                _ = PHMAdapterApplicator.revert(in: context.model)
            }
        }
        let chunkedPlan = try ChunkedVarlenTrainingSupport.preparePlan(for: context.model, options: config.chunked, prefix: prefix)
        let (configuration, cached) = try attachAndCacheReference(
            tokenized: tokenized, config: config, model: context.model, baseContext: baseContext, plan: chunkedPlan
        )
        if let qat = config.qat {
            _ = try QATAdapterApplicator.apply(
                to: context.model, config: qat, adapterScale: QATAdapterApplicator.scale(for: configuration))
        }
        if usesQKClip { qkRestore = try QKClipController.prepareTrainableTargets(in: context.model, prefix: prefix) }
        return try runEvaluatedDPO(
            DPOEvalRunInput(tokenized: tokenized, cached: cached, configuration: configuration, directory: directory, family: family, rubricSummary: rubricSummary, chunkedPlan: chunkedPlan),
            config: config,
            model: context
        )
    }

    private static func runEvaluatedDPO(
        _ input: DPOEvalRunInput,
        config: OfflineDPOConfig,
        model context: ModelContext
    ) throws -> OfflineDPOReport {
        let evalSubset = Array(input.tokenized.prefix(min(4, input.tokenized.count)))
        let (entropyBefore, before) = try QATAdapterApplicator.withCachedInference(in: context.model) {
            (ADPOTrainer.policyEntropy(model: context.model, pairs: evalSubset), try evaluate(model: context.model, cached: input.cached, config: config, plan: input.chunkedPlan))
        }
        let (losses, stabilitySummary) = try optimizeLoop(
            items: input.cached,
            evalContext: EntropyGuardContext(subset: evalSubset, entropyBefore: entropyBefore),
            config: config,
            model: context.model
        ) { batch in batchObjective(model: context.model, batch: batch, config: config, plan: input.chunkedPlan) }
        let (entropyAfter, after) = try QATAdapterApplicator.withCachedInference(in: context.model) {
            (ADPOTrainer.policyEntropy(model: context.model, pairs: evalSubset), try evaluate(model: context.model, cached: input.cached, config: config, plan: input.chunkedPlan))
        }
        let gatePassed: Bool? = try config.gate.map { g in
            try QATAdapterApplicator.withCachedInference(in: context.model) { try MLXInferenceEngine.gate(g, context: context, live: [:], family: input.family).passed }
        }
        try MLXInferenceEngine.saveConfiguredAdapter(input.configuration, model: context.model, to: input.directory)
        return buildDPOReport(DPOReportContext(directory: input.directory, losses: losses, before: before, after: after, entropyBefore: entropyBefore, entropyAfter: entropyAfter, gatePassed: gatePassed, stabilitySummary: stabilitySummary, rubricSummary: input.rubricSummary))
    }

    private static func buildDPOReport(_ ctx: DPOReportContext) -> OfflineDPOReport {
        var report = OfflineDPOReport(outputPath: ctx.directory.path)
        (report.losses, report.meanMarginBefore, report.meanMarginAfter) = (ctx.losses, ctx.before.meanMargin, ctx.after.meanMargin)
        (report.preferenceAccuracyBefore, report.preferenceAccuracyAfter, report.klDivergence) = (ctx.before.accuracy, ctx.after.accuracy, ctx.after.klDivergence)
        (report.gatePassed, report.stabilitySummary) = (ctx.gatePassed, ctx.stabilitySummary)
        (report.entropyBefore, report.entropyAfter) = (ctx.entropyBefore, ctx.entropyAfter)
        report.sharpeningTax = ADPOMetrics.sharpeningTax(before: ctx.entropyBefore, after: ctx.entropyAfter)
        report.rubricFilteredPairs = ctx.rubricSummary?.filteredCount
        report.rubricMeanMargin = ctx.rubricSummary?.meanMargin
        return report
    }

    private static func applyRubricFilter(
        pairs: [PreferencePair],
        config: OfflineDPOConfig,
        context: ModelContext,
        prefix: String
    ) throws -> ([PreferencePair], RubricPairFilterSummary?) {
        let activeRubric: RubricDefinition?
        if let inline = config.rubric {
            try inline.validate(prefix: prefix)
            activeRubric = inline
        } else if let path = config.rubricPath {
            activeRubric = try RubricDefinition.load(from: path, prefix: prefix)
        } else {
            activeRubric = nil
        }
        guard let activeRubric else { return (pairs, nil) }
        let judge = activeRubric.containsJudgeCriterion ? AutoRubricSynthesizer.makeSyncModelJudge(context: context) : nil
        let summary = AutoRubricSynthesizer.filterAndScorePairsSync(
            pairs,
            rubric: activeRubric,
            minMargin: config.minRubricMargin ?? 0.0,
            judge: judge
        )
        guard !summary.kept.isEmpty else {
            throw BasaltError.invalidRequestStructure(details: "\(prefix): rubric filtered out all \(pairs.count) preference pairs")
        }
        return (summary.kept, summary)
    }
}

extension OfflineDPOTrainer {
    static func tokenize(
        _ pairs: [PreferencePair],
        maxSeqLen: Int,
        context: ModelContext
    ) throws -> [TokenizedPreferencePair] {
        let vocab = MLXInferenceEngine.vocabularySize(context.model)
        let eos = context.tokenizer.eosTokenId.map { [$0] } ?? []
        var tokenized: [TokenizedPreferencePair] = []
        tokenized.reserveCapacity(pairs.count)
        for pair in pairs {
            try Task.checkCancellation()
            let promptIds = try MLXInferenceEngine.labPrompt(pair.prompt, context)
            guard promptIds.count < maxSeqLen, isValidTokens(promptIds, vocab: vocab) else { continue }
            let budget = maxSeqLen - promptIds.count
            let chosenIds = Array((context.tokenizer.encode(text: pair.chosen, addSpecialTokens: false) + eos).prefix(budget))
            let rejectedIds = Array((context.tokenizer.encode(text: pair.rejected, addSpecialTokens: false) + eos).prefix(budget))
            guard chosenIds != rejectedIds,
                  isValidTokens(chosenIds, vocab: vocab),
                  isValidTokens(rejectedIds, vocab: vocab) else {
                continue
            }
            tokenized.append(TokenizedPreferencePair(promptIds: promptIds, chosenIds: chosenIds, rejectedIds: rejectedIds))
        }
        return tokenized
    }

    static func isValidTokens(_ ids: [Int], vocab: Int) -> Bool {
        !ids.isEmpty && ids.allSatisfy { $0 >= 0 && $0 < vocab }
    }

    static func attachAndCacheReference(
        tokenized: [TokenizedPreferencePair],
        config: OfflineDPOConfig,
        model: any LanguageModel,
        baseContext: PEFTBaseContext = PEFTBaseContext(),
        plan: ChunkedVarlenTrainingSupport.ValidatedChunkedPlan? = nil
    ) throws -> (ConfiguredAdapter, [CachedDPOPair]) {
        let skipRef = config.effectiveReferenceFree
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
            let configuration = try attachInitialAdapter(at: initURL, to: model, baseContext: effectiveBase)
            let cached = try cacheReference(tokenized, referenceFree: skipRef, model: model, plan: plan)
            return (configuration, cached)
        }
        let cached = try cacheReference(tokenized, referenceFree: skipRef, model: model, plan: plan)
        let method = MLXInferenceEngine.configuredMethod(explicit: config.method, fallbackRank: config.rank)
        let keys = QKClipController.targetKeysIfNeeded(for: model, usesQKClip: config.effectiveOptimizerOptions.kind == .muonclip)
        let configuration = try withRandomState(MLXRandom.RandomState(seed: config.seed)) {
            try MLXInferenceEngine.attachConfiguredAdapter(to: model, layers: config.layers, method: method, keys: keys)
        }
        return (configuration, cached)
    }

    static func resolveBaseContext(
        modelDirectory: URL?,
        initialAdapterURL: URL,
        assumeResidualBase: Bool?
    ) -> PEFTBaseContext {
        let primary = PEFTBaseContext.fromModelDirectory(
            modelDirectory ?? initialAdapterURL.deletingLastPathComponent(),
            assumeResidualBase: assumeResidualBase ?? false
        )
        return primary
    }

    static func attachInitialAdapter(
        at directory: URL,
        to model: any LanguageModel,
        baseContext: PEFTBaseContext = PEFTBaseContext()
    ) throws -> ConfiguredAdapter {
        func refused(_ reason: String) -> BasaltError {
            .invalidRequestStructure(details: "dpo: initial adapter \(directory.path): \(reason)")
        }
        switch MLXInferenceEngine.probeFineTuneType(directory) {
        case "qalora":
            let container = try QALoRAAdapterContainer.from(directory: directory)
            try container.load(into: model)
            return .qalora(container.configuration)
        case "ir_qlora":
            let container = try IRQLoRAAdapterContainer.from(directory: directory)
            try container.load(into: model)
            return .irQLoRA(container.configuration)
        case "adalora":
            let container = try AdaLoRAAdapterContainer.from(directory: directory)
            try container.load(into: model)
            return .adalora(container.configuration)
        case "phm":
            let container = try PHMAdapterContainer.from(directory: directory)
            try container.load(into: model)
            return .phm(container.configuration)
        case "oft":
            let container = try OFTAdapterContainer.from(directory: directory)
            try container.load(into: model)
            return .oft(container.configuration)
        case "moe_lora":
            let container = try MoELoRAAdapterContainer.from(directory: directory)
            try container.load(into: model)
            return .moeLoRA(container.configuration)
        default:
            let container = try MLXInferenceEngine.loraContainer(at: directory, for: model, baseContext: baseContext, refused)
            model.freeze()
            _ = try MLXInferenceEngine.attachContainer(container, to: model, refused)
            let trainable = model.trainableParameters().flattened()
            guard !trainable.isEmpty else { throw refused("loaded adapter exposes no trainable parameters") }
            eval(trainable.map(\.1))
            return .lora(container.configuration)
        }
    }

    static func cacheReference(
        _ pairs: [TokenizedPreferencePair],
        referenceFree: Bool,
        model: any LanguageModel,
        plan: ChunkedVarlenTrainingSupport.ValidatedChunkedPlan? = nil
    ) throws -> [CachedDPOPair] {
        if referenceFree {
            return pairs.map { CachedDPOPair(pair: $0, refChosenLogp: 0, refRejectedLogp: 0) }
        }
        let pairLogProbs = try ChunkedVarlenTrainingSupport.pairLogProbs(
            model: model,
            pairs: pairs.map { .init(promptIds: $0.promptIds, chosenIds: $0.chosenIds, rejectedIds: $0.rejectedIds) },
            plan: plan,
            isTraining: false
        )
        var cached: [CachedDPOPair] = []
        cached.reserveCapacity(pairs.count)
        for (pair, lp) in zip(pairs, pairLogProbs) {
            try Task.checkCancellation()
            let (cw, cl) = (lp.chosen.sum(), lp.rejected.sum())
            eval(cw, cl)
            cached.append(CachedDPOPair(pair: pair, refChosenLogp: cw.item(Float.self), refRejectedLogp: cl.item(Float.self)))
        }
        return cached
    }
}

extension OfflineDPOTrainer {
    static func evaluate(
        model: any LanguageModel,
        cached: [CachedDPOPair],
        config: OfflineDPOConfig,
        plan: ChunkedVarlenTrainingSupport.ValidatedChunkedPlan? = nil
    ) throws -> DPOEvalMetrics {
        guard !cached.isEmpty else { return DPOEvalMetrics(meanMargin: 0, accuracy: 0, klDivergence: 0) }
        let pairLogProbs = try ChunkedVarlenTrainingSupport.pairLogProbs(
            model: model,
            pairs: cached.map { .init(promptIds: $0.pair.promptIds, chosenIds: $0.pair.chosenIds, rejectedIds: $0.pair.rejectedIds) },
            plan: plan, isTraining: false, chunkSize: max(1, config.batchSize)
        )
        var (marginSum, correct, klSum): (Float, Int, Float) = (0, 0, 0)
        for (item, lp) in zip(cached, pairLogProbs) {
            let (cw, cl) = (lp.chosen.sum(), lp.rejected.sum())
            eval(cw, cl)
            let metrics = evaluatePair(item, piW: cw.item(Float.self), piL: cl.item(Float.self), config: config)
            marginSum += metrics.margin
            if metrics.margin > 0 { correct += 1 }
            klSum += metrics.kl
        }
        let denom = Float(cached.count)
        return DPOEvalMetrics(
            meanMargin: marginSum / denom,
            accuracy: Float(correct) / denom,
            klDivergence: klSum / denom
        )
    }

    private static func evaluatePair(
        _ item: CachedDPOPair,
        piW: Float,
        piL: Float,
        config: OfflineDPOConfig
    ) -> (margin: Float, kl: Float) {
        let nW = Float(max(1, item.pair.chosenIds.count))
        let nL = Float(max(1, item.pair.rejectedIds.count))
        switch config.algorithm {
        case .orpo:
            let stats = ORPOMath.loss(policyChosenMeanLogp: piW / nW, policyRejectedMeanLogp: piL / nL, lambda: config.beta)
            return (stats.logOddsRatio, 0)
        case .simpo:
            let stats = SimPOMath.loss(
                policyChosenMeanLogp: piW / nW, policyRejectedMeanLogp: piL / nL,
                beta: config.beta, gamma: config.simpoGamma, labelSmoothing: config.labelSmoothing
            )
            return (stats.margin, 0)
        case .dpo, .kto:
            let stats = DPOMath.loss(
                policyChosenLogp: piW, policyRejectedLogp: piL,
                refChosenLogp: item.refChosenLogp, refRejectedLogp: item.refRejectedLogp,
                beta: config.beta, labelSmoothing: config.labelSmoothing
            )
            let kl = config.effectiveReferenceFree ? 0 : DPOMath.schulmanKL(logPolicy: piW / nW, logReference: item.refChosenLogp / nW)
            return (stats.margin, kl)
        }
    }

    static func batchObjective(
        model: any LanguageModel,
        batch: [CachedDPOPair],
        config: OfflineDPOConfig,
        plan: ChunkedVarlenTrainingSupport.ValidatedChunkedPlan? = nil
    ) -> [MLXArray] {
        guard !batch.isEmpty else { return [MLXArray(Float(0))] }
        guard let pairLogProbs = try? ChunkedVarlenTrainingSupport.pairLogProbs(
            model: model,
            pairs: batch.map { .init(promptIds: $0.pair.promptIds, chosenIds: $0.pair.chosenIds, rejectedIds: $0.pair.rejectedIds) },
            plan: plan, isTraining: true, chunkSize: batch.count
        ) else { return [MLXArray(Float.nan)] }
        var pairLosses: [MLXArray] = []
        pairLosses.reserveCapacity(batch.count)
        for (item, lp) in zip(batch, pairLogProbs) {
            let (loss, _) = pairLossForAlgorithm(chosenLogProbs: lp.chosen, rejectedLogProbs: lp.rejected, item: item, config: config)
            pairLosses.append(loss)
        }
        let baseLoss = stacked(pairLosses).mean()
        guard !AdaLoRAMath.modulePaths(in: model).isEmpty else { return [baseLoss] }
        let orthWeight = config.adaLoRASchedule?.orthRegWeight ?? AdaLoRAMath.defaultOrthRegWeight
        return [baseLoss + MLXArray(orthWeight) * AdaLoRAMath.orthogonalityLoss(in: model)]
    }

    private static func pairLossForAlgorithm(
        chosenLogProbs: MLXArray,
        rejectedLogProbs: MLXArray,
        item: CachedDPOPair,
        config: OfflineDPOConfig
    ) -> (loss: MLXArray, margin: MLXArray) {
        switch config.algorithm {
        case .orpo:
            return orpoLoss(chosenLogProbs: chosenLogProbs, rejectedLogProbs: rejectedLogProbs, lambda: config.beta)
        case .simpo:
            return simpoLoss(
                chosenLogProbs: chosenLogProbs, rejectedLogProbs: rejectedLogProbs,
                beta: config.beta, gamma: config.simpoGamma, labelSmoothing: config.labelSmoothing
            )
        case .dpo, .kto:
            return pairLoss(
                chosenLogProbs: chosenLogProbs, rejectedLogProbs: rejectedLogProbs,
                refChosenLogp: item.refChosenLogp, refRejectedLogp: item.refRejectedLogp,
                beta: config.beta, labelSmoothing: config.labelSmoothing
            )
        }
    }
}

extension OfflineDPOTrainer {
    static func optimizeLoop<Item: PreferenceSequenceSample>(
        items: [Item],
        evalContext: EntropyGuardContext,
        config: OfflineDPOConfig,
        model: any LanguageModel,
        onStepValues: (([MLXArray]) -> Void)? = nil,
        batchObjective: @escaping ([Item]) -> [MLXArray]
    ) throws -> (losses: [Float], stabilitySummary: TrainingStabilitySummary?) {
        let prefix = config.algorithm.rawValue
        let optimizer = makeOptimizer(config.effectiveOptimizerOptions, learningRate: config.learningRate)
        if optimizer.usesQKClip {
            try QKClipController.validateTrainableSupport(for: model, prefix: prefix)
        }
        let wasTraining = model.training
        model.train(true)
        defer { model.train(wasTraining) }
        eval(model as Module)
        let stepFn = valueAndGrad(model: model as Module) { _, batch in
            let (outputs, aux) = MoELoRAMath.withLoadBalanceCapture(in: model) {
                batchObjective(batch)
            }
            guard !outputs.isEmpty else { return outputs }
            var adjusted = outputs
            adjusted[0] = DiffPruningMath.applyingL0(to: adjusted[0] + aux, in: model)
            return adjusted
        }
        let monitor = TrainingStabilityMonitor(sampleEvery: config.stabilityTelemetryEvery ?? 0)
        var stability = TrainingStabilityAccumulator()
        var rng = SplitMix64(seed: config.seed)
        var order: [Int] = []
        var cursor = 0
        var losses: [Float] = []
        losses.reserveCapacity(config.iterations)
        let checkEvery = max(1, config.entropyCheckEvery)
        var adaLoRA = try AdaLoRALoopSupport.makeRunner(
            method: config.method, override: config.adaLoRASchedule, model: model, totalSteps: config.iterations
        )
        for step in 0 ..< config.iterations {
            try Task.checkCancellation()
            let batch = nextBatch(from: items, batchSize: config.batchSize, order: &order, cursor: &cursor, rng: &rng)
            let before = monitor.snapshotWeights(model.trainableParameters(), step: step)
            let (values, gradients) = stepFn(model as Module, batch)
            let (clipped, _) = clipGradNorm(gradients: gradients, maxNorm: config.maxGradNorm)
            optimizer.update(model: model as Module, gradients: clipped)
            eval(model as Module, optimizer, values)
            guard let firstValue = values.first else {
                throw BasaltError.inferenceError("\(prefix): objective returned no loss tensor at step \(step)")
            }
            let loss = firstValue.item(Float.self)
            guard loss.isFinite else {
                throw BasaltError.inferenceError("\(prefix): loss became non-finite at step \(step)")
            }
            onStepValues?(values)
            try adaLoRA?.step(model: model, gradients: gradients, completedStep: step + 1)
            if optimizer.usesQKClip {
                let seqs = batch.compactMap { item -> MLXArray? in
                    let ids = item.promptIds + item.primaryResponseIds
                    return ids.count > 1 ? MLXArray(ids.dropLast().map(Int32.init)).reshaped([1, ids.count - 1]) : nil
                }
                QKClipController.measureAndClipSequences(model: model, sequences: seqs, options: optimizer.options)
            }
            monitor.recordStep(step: step, before: before, after: model.trainableParameters(), gradients: gradients, into: &stability)
            losses.append(loss)
            if (step + 1).isMultiple(of: checkEvery) || step + 1 == config.iterations {
                try checkEntropyGuard(
                    model: model,
                    evalSubset: evalContext.subset,
                    entropyBefore: evalContext.entropyBefore,
                    step: step,
                    config: config
                )
            }
        }
        return (losses, monitor.isEnabled ? stability.finalize() : nil)
    }

    static func nextBatch<Item>(
        from items: [Item],
        batchSize: Int,
        order: inout [Int],
        cursor: inout Int,
        rng: inout SplitMix64
    ) -> [Item] {
        let count = min(batchSize, items.count)
        var batch: [Item] = []
        batch.reserveCapacity(count)
        for _ in 0 ..< count {
            if cursor >= order.count {
                order = Array(items.indices)
                order.shuffle(using: &rng)
                cursor = 0
            }
            batch.append(items[order[cursor]])
            cursor += 1
        }
        return batch
    }
}

extension OfflineDPOTrainer {
    static func checkEntropyGuard(
        model: any LanguageModel,
        evalSubset: [TokenizedPreferencePair],
        entropyBefore: Float,
        step: Int,
        config: OfflineDPOConfig
    ) throws {
        var guardConfig = config.sharpeningGuardConfig
        if entropyBefore.isFinite, entropyBefore < guardConfig.minEntropy {
            guardConfig.minEntropy = 0
        }
        let currentEntropy = ADPOTrainer.policyEntropy(model: model, pairs: evalSubset)
        guard !ADPOMetrics.isEntropyCollapsed(before: entropyBefore, current: currentEntropy, config: guardConfig) else {
            let tax = ADPOMetrics.sharpeningTax(before: entropyBefore, after: currentEntropy)
            throw BasaltError.inferenceError(
                "dpo: sharpening-tax/entropy guard stopped training at step \(step + 1) "
                + "(entropy \(String(format: "%.4f", currentEntropy)), minEntropy \(guardConfig.minEntropy), "
                + "sharpeningTax \(String(format: "%.4f", tax)), maxSharpeningTax \(guardConfig.maxSharpeningTax))"
            )
        }
    }
}
