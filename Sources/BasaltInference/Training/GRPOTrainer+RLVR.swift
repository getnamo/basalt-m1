import Foundation
import MLX
import MLXNN
import MLXLMCommon
import MLXOptimizers
import BasaltCore

struct RLVRRawSample: Sendable {
    let tokenIds: [Int]
    let text: String
}

struct RLVRSamplingData: Sendable {
    let stops: Set<Int>
    let vocab: Int
    let promptCache: [[Int]]
    let heldOutBeforeTexts: [String]
}

struct RLVRRolloutBatch: Sendable {
    let promptIds: [Int]
    let samples: [RLVRRawSample]
    let computed: (advantages: [Float], effectiveRewards: [Float])
    let stepIndex: Int
}

struct RLVRStepResult: Sendable {
    let loss: Float
    let kl: Float
    let updates: Int
    let clippedTokens: Int
    let totalTokens: Int
    let telemetry: TrainingStepTelemetry?
}

struct RLVRRoundTracker: Sendable {
    var losses: [Float] = []
    var meanRewards: [Float] = []
    var allRewards: [Double] = []
    var klSum: Float = 0
    var klCount = 0
    var updatesApplied = 0
    var clippedTokens = 0
    var totalTokens = 0
    var stability = TrainingStabilityAccumulator()

    private var activeRound = 0
    private var roundRewardSum: Float = 0
    private var roundRewardCount = 0

    init(rounds: Int) {
        meanRewards.reserveCapacity(rounds)
    }

    mutating func recordRewards(_ rewards: [Float], round: Int, trackAll: Bool) {
        flushRounds(upTo: round)
        if trackAll { allRewards.append(contentsOf: rewards.map(Double.init)) }
        roundRewardSum += rewards.reduce(Float(0), +)
        roundRewardCount += rewards.count
    }

    mutating func recordStep(
        loss: Float,
        kl: Float,
        updates: Int,
        clipped: Int,
        tokens: Int,
        telemetry: TrainingStepTelemetry?
    ) {
        if let telemetry { stability.record(telemetry) }
        clippedTokens += clipped
        totalTokens += tokens
        losses.append(loss)
        klSum += max(0, kl)
        klCount += 1
        updatesApplied += updates
    }

    mutating func finalize(
        totalRounds: Int,
        pool: DynamicPromptPool,
        monitor: TrainingStabilityMonitor
    ) -> GRPORoundsOutcome {
        flushRounds(upTo: totalRounds)
        let meanKL = klCount > 0 ? klSum / Float(klCount) : 0
        if monitor.isEnabled {
            stability.setGRPO(TrainingStabilityMath.grpoMetrics(
                updatesApplied: klCount,
                skippedGroups: pool.skippedGroups,
                clippedTokenCount: clippedTokens,
                totalTokenCount: totalTokens,
                meanKL: Double(meanKL),
                rewards: allRewards
            ))
        }
        return GRPORoundsOutcome(
            losses: losses,
            meanRewards: meanRewards,
            meanKL: meanKL,
            updatesApplied: updatesApplied,
            skippedGroups: pool.skippedGroups,
            dynamicResamples: pool.dynamicResamples,
            uniquePromptsEvaluated: pool.uniquePromptsEvaluated,
            stabilitySummary: monitor.isEnabled ? stability.finalize() : nil
        )
    }

    private mutating func flushRounds(upTo targetRound: Int) {
        while activeRound < targetRound {
            meanRewards.append(roundRewardCount > 0 ? roundRewardSum / Float(roundRewardCount) : 0)
            roundRewardSum = 0
            roundRewardCount = 0
            activeRound += 1
        }
    }
}

extension GRPOTrainer {
    public typealias RLVRScorer = @Sendable (RLVRTask, String) -> RLVRScore
    public typealias AsyncRLVRScorer = @Sendable (RLVRTask, String) async -> RLVRScore
    typealias SyncScorer = (RLVRTask, String) -> RLVRScore

    static func defaultRLVRScorer(for config: GRPOConfig) -> RLVRScorer {
        if config.verifier == .rubric, let rubric = try? AutoRubricSynthesizer.resolveGRPORubric(for: config) {
            let formatWeight = config.formatRewardWeight
            return { task, output in
                RubricEvaluator(rubric: rubric, formatWeight: formatWeight).scoreSync(task: task, response: output)
            }
        }
        if let builtIn = RLVRCoreVerifiers.builtIn(for: config.verifier, formatWeight: config.formatRewardWeight) {
            return { task, output in builtIn.scoreSync(task: task, response: output) }
        }
        let fallback = ArithmeticRLVRVerifier(formatWeight: config.formatRewardWeight)
        return { task, output in fallback.scoreSync(task: task, response: output) }
    }

    static func trainRLVR(
        tasks: [RLVRTask],
        config: GRPOConfig,
        directory: URL,
        family: String?,
        context: ModelContext,
        scorer: SyncScorer? = nil
    ) throws -> GRPOReport {
        let score: SyncScorer = if let scorer {
            scorer
        } else if config.verifier == .rubric {
            try AutoRubricSynthesizer.makeGRPOSyncScorer(config: config, tasks: tasks, context: context)
        } else {
            defaultRLVRScorer(for: config)
        }
        try config.effectiveOptimizerOptions.validateAdapterCompatible(prefix: "grpo")
        if config.qat != nil {
            try QATAdapterApplicator.validateCompatibility(method: config.method, prefix: "grpo")
        }
        let usesQKClip = config.effectiveOptimizerOptions.kind == .muonclip
        if usesQKClip { try QKClipController.validateModelSupport(for: context.model, prefix: "grpo") }
        let heldOut = Array(tasks.suffix(max(1, tasks.count / 5)))
        let practice = Array(tasks.dropLast(heldOut.count))
        var qkRestore: QKClipTrainableRestore?
        defer {
            withTaskCancellationShield {
                qkRestore?.restore()
                _ = PHMAdapterApplicator.revert(in: context.model)
            }
        }
        let configuration = try attachGRPOAdapter(config: config, usesQKClip: usesQKClip, model: context.model)
        if let qat = config.qat {
            _ = try QATAdapterApplicator.apply(
                to: context.model, config: qat, adapterScale: QATAdapterApplicator.scale(for: configuration))
        }
        if usesQKClip { qkRestore = try QKClipController.prepareTrainableTargets(in: context.model, prefix: "grpo") }
        let initialRef = config.initialAdapterPath != nil ? GRPOReferenceSnapshot(weights: ADPOTrainer.cloneTrainable(context.model)) : nil
        let accuracyBefore = try QATAdapterApplicator.withCachedInference(in: context.model) {
            try evaluateHeldOutRLVR(heldOut, config: config, context: context, score: score)
        }
        let optimizer = makeOptimizer(config.effectiveOptimizerOptions, learningRate: config.learningRate)
        let outcome = try runRoundsRLVR(
            practice: practice, config: config, optimizer: optimizer, context: context, score: score, reference: initialRef
        )
        let (accuracyAfter, gatePassed) = try QATAdapterApplicator.withCachedInference(in: context.model) {
            let acc = try evaluateHeldOutRLVR(heldOut, config: config, context: context, score: score)
            let passed = config.applyOverlay ? false : try MLXInferenceEngine.gate(config.gate, context: context, live: [:], family: family).passed
            return (acc, passed)
        }
        try MLXInferenceEngine.saveConfiguredAdapter(configuration, model: context.model, to: directory)
        return buildReport(directory: directory, outcome: outcome, accuracyBefore: accuracyBefore, accuracyAfter: accuracyAfter, gatePassed: gatePassed)
    }

    private static func attachGRPOAdapter(
        config: GRPOConfig,
        usesQKClip: Bool,
        model: any LanguageModel
    ) throws -> ConfiguredAdapter {
        if let initPath = config.initialAdapterPath {
            let initURL = URL(fileURLWithPath: (initPath as NSString).expandingTildeInPath)
            let baseContext = OfflineDPOTrainer.resolveBaseContext(
                modelDirectory: nil, initialAdapterURL: initURL, assumeResidualBase: config.assumeResidualBase
            )
            return try OfflineDPOTrainer.attachInitialAdapter(at: initURL, to: model, baseContext: baseContext)
        }
        let method = MLXInferenceEngine.configuredMethod(explicit: config.method, fallbackRank: config.rank)
        let keys = QKClipController.targetKeysIfNeeded(for: model, usesQKClip: usesQKClip)
        return try withRandomState(MLXRandom.RandomState(seed: config.seed)) {
            try MLXInferenceEngine.attachConfiguredAdapter(to: model, layers: config.layers, method: method, keys: keys)
        }
    }

    static func buildReport(
        directory: URL,
        outcome: GRPORoundsOutcome,
        accuracyBefore: Float,
        accuracyAfter: Float,
        gatePassed: Bool
    ) -> GRPOReport {
        var report = GRPOReport(outputPath: directory.path)
        report.losses = outcome.losses
        report.meanRewards = outcome.meanRewards
        report.accuracyBefore = accuracyBefore
        report.accuracyAfter = accuracyAfter
        report.meanKL = outcome.meanKL
        report.updatesApplied = outcome.updatesApplied
        report.skippedGroups = outcome.skippedGroups
        report.dynamicResamples = outcome.dynamicResamples
        report.uniquePromptsEvaluated = outcome.uniquePromptsEvaluated
        report.gatePassed = gatePassed
        report.stabilitySummary = outcome.stabilitySummary
        return report
    }
}

extension GRPOTrainer {
    static func runRoundsRLVR(
        practice: [RLVRTask],
        config: GRPOConfig,
        optimizer: any Optimizer,
        context: ModelContext,
        score: SyncScorer,
        reference: GRPOReferenceSnapshot? = nil
    ) throws -> GRPORoundsOutcome {
        let stops = MLXInferenceEngine.stopTokenIds(context)
        let vocab = MLXInferenceEngine.vocabularySize(context.model)
        let promptCache = try practice.map { try MLXInferenceEngine.labPrompt($0.prompt, context, thinking: config.enableThinking) }
        let monitor = TrainingStabilityMonitor(sampleEvery: config.stabilityTelemetryEvery ?? 0)
        var pool = makePromptPool(taskCount: practice.count, config: config)
        var tracker = RLVRRoundTracker(rounds: config.rounds)
        while let draw = pool.nextDraw() {
            try Task.checkCancellation()
            let promptIds = promptCache[draw.taskIndex]
            guard !promptIds.isEmpty, promptIds.allSatisfy({ $0 >= 0 && $0 < vocab }) else {
                pool.recordOutcome(draw: draw, hadVariance: false)
                continue
            }
            let rawSamples = try QATAdapterApplicator.withCachedInference(in: context.model) { try sampleRawGroup(promptIds: promptIds, draw: draw, config: config, stops: stops, context: context) }
            let scores = rawSamples.map { score(practice[draw.taskIndex], $0.text) }
            let computed = computeAdvantages(scores: scores, samples: rawSamples, config: config)
            tracker.recordRewards(computed.effectiveRewards, round: draw.round, trackAll: monitor.isEnabled)
            let hasSignal = computed.advantages.contains { $0 != 0 } && rawSamples.contains { !$0.tokenIds.isEmpty }
            pool.recordOutcome(draw: draw, hadVariance: hasSignal)
            guard hasSignal else { continue }
            let batch = RLVRRolloutBatch(promptIds: promptIds, samples: rawSamples, computed: computed, stepIndex: tracker.klCount)
            if let step = try applyGroupStep(
                batch,
                config: config,
                optimizer: optimizer,
                context: context,
                monitor: monitor,
                reference: reference
            ) {
                tracker.recordStep(
                    loss: step.loss,
                    kl: step.kl,
                    updates: step.updates,
                    clipped: step.clippedTokens,
                    tokens: step.totalTokens,
                    telemetry: step.telemetry
                )
            }
        }
        return tracker.finalize(totalRounds: config.rounds, pool: pool, monitor: monitor)
    }

    static func makePromptPool(taskCount: Int, config: GRPOConfig) -> DynamicPromptPool {
        DynamicPromptPool(
            taskCount: taskCount,
            rounds: config.rounds,
            options: DynamicPromptPool.Options(
                maxDynamicResampleAttempts: config.maxDynamicResampleAttempts,
                samePromptRetries: config.samePromptRetries,
                dynamicSampling: config.dynamicSampling,
                seed: config.seed
            )
        )
    }

    static func computeAdvantages(
        scores: [RLVRScore],
        samples: [RLVRRawSample],
        config: GRPOConfig
    ) -> (advantages: [Float], effectiveRewards: [Float]) {
        RLVRAdvantageMath.compute(
            estimator: config.advantageEstimator,
            scores: scores,
            lengths: samples.map { $0.tokenIds.count },
            overlongMax: config.effectiveOverlongMaxLength,
            overlongCache: config.overlongCacheLength
        )
    }

    static func applyGroupStep(
        _ batch: RLVRRolloutBatch,
        config: GRPOConfig,
        optimizer: any Optimizer,
        context: ModelContext,
        monitor: TrainingStabilityMonitor,
        reference: GRPOReferenceSnapshot? = nil
    ) throws -> RLVRStepResult? {
        let rollouts = zip(batch.samples, batch.computed.effectiveRewards).map { sample, reward in
            GRPORollout(responseIds: sample.tokenIds, text: sample.text, reward: reward)
        }
        let chunkedPlan = try ChunkedVarlenTrainingSupport.preparePlan(for: context.model, options: config.chunked, prefix: "grpo")
        let group = QATAdapterApplicator.withCachedInference(in: context.model) {
            prepareGroupPlanned(
                promptIds: batch.promptIds,
                rollouts: rollouts,
                advantages: batch.computed.advantages,
                model: context.model,
                options: GroupPrepOptions(computeRef: config.betaKL > 0, reference: reference, chunkedPlan: chunkedPlan)
            )
        }
        guard !group.rollouts.isEmpty else { return nil }
        let step = try stepGroup(group, config: config, optimizer: optimizer, model: context.model, monitor: monitor, stepIndex: batch.stepIndex)
        return RLVRStepResult(
            loss: step.loss,
            kl: step.kl,
            updates: step.updates,
            clippedTokens: step.clippedTokens,
            totalTokens: step.totalTokens,
            telemetry: step.telemetry
        )
    }

    static func sampleRawGroup(
        promptIds: [Int],
        draw: DynamicPromptPool.Draw,
        config: GRPOConfig,
        stops: Set<Int>,
        context: ModelContext
    ) throws -> [RLVRRawSample] {
        var samples: [RLVRRawSample] = []
        samples.reserveCapacity(config.groupSize)
        for index in 0 ..< config.groupSize {
            try Task.checkCancellation()
            let slotIndex = draw.attempt * config.groupSize + index
            let seed = rolloutSeed(base: config.seed, round: draw.round, taskIndex: draw.taskIndex, slot: slotIndex)
            let one = try sampleOne(promptIds: promptIds, seed: seed, config: config, stops: stops, context: context)
            samples.append(RLVRRawSample(tokenIds: one.tokenIds, text: one.text))
            Memory.clearCache()
        }
        return samples
    }
}

extension GRPOTrainer {
    static func generateHeldOutTexts(
        _ tasks: [RLVRTask],
        config: GRPOConfig,
        context: ModelContext
    ) throws -> [String] {
        let stops = MLXInferenceEngine.stopTokenIds(context)
        return try tasks.map { task in
            try Task.checkCancellation()
            let promptIds = try MLXInferenceEngine.labPrompt(task.prompt, context, thinking: config.enableThinking)
            let tokens = try MLXInferenceEngine.greedy(promptIds, context: context, probe: nil, maxTokens: config.maxTokens, stops: stops)
            return context.tokenizer.decode(tokenIds: tokens.filter { !stops.contains($0) }, skipSpecialTokens: true)
        }
    }

    static func evaluateHeldOutRLVR(
        _ tasks: [RLVRTask],
        config: GRPOConfig,
        context: ModelContext,
        score: SyncScorer
    ) throws -> Float {
        guard !tasks.isEmpty else { return 0 }
        let answers = try generateHeldOutTexts(tasks, config: config, context: context)
        let hits = zip(tasks, answers).reduce(Float(0)) { acc, pair in
            acc + (score(pair.0, pair.1).passed ? 1 : 0)
        }
        return hits / Float(tasks.count)
    }
}
