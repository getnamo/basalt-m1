import Foundation
import MLX
import MLXLMCommon
import BasaltCore

extension MLXInferenceEngine {
    public func trainOfflineDPO(_ config: OfflineDPOConfig) async throws(BasaltError) -> OfflineDPOReport {
        guard let container else { throw .modelNotLoaded }
        let prefix = config.algorithm.rawValue
        guard !modelModified else {
            throw .invalidRequestStructure(details: "\(prefix): an overlay or weights delta changes the live model; undo it before training on the base weights")
        }
        try config.validate(prefix: prefix)
        if let gate = config.gate { try Self.validate(gate) }
        let directory = try adapterDirectory(config.output)
        let epoch = modelEpoch
        let family = trainingModelFamily()
        let baseContext = PEFTBaseContext.fromModelDirectory(
            modelDescription.isEmpty ? nil : URL(fileURLWithPath: modelDescription),
            assumeResidualBase: config.assumeResidualBase ?? false
        )
        var adjustedConfig = config
        if config.applyOverlay { adjustedConfig.gate = nil }
        let trainConfig = adjustedConfig
        var report: OfflineDPOReport
        if config.algorithm == .kto {
            let examples = try BinaryFeedbackLoader.load(from: config.pairsPath)
            report = try await Self.labRun(container, "KTO training") { context in
                try KTOTrainer.train(
                    examples: examples, config: trainConfig, directory: directory, family: family, context: context, baseContext: baseContext
                )
            }
        } else {
            let pairs = try PreferencePairsLoader.load(from: config.pairsPath)
            report = try await Self.labRun(container, "offline \(prefix.uppercased()) training") { context in
                try OfflineDPOTrainer.train(
                    pairs: pairs, config: trainConfig, directory: directory, family: family, context: context, baseContext: baseContext
                )
            }
        }
        guard self.container === container, modelEpoch == epoch else {
            throw .inferenceError("\(prefix): the model changed during training; the adapter in \(directory.path) was not applied")
        }
        if config.applyOverlay {
            let verdict = try await applyAdapter(.directory(directory.path), gate: config.gate)
            report.gatePassed = verdict.report?.passed ?? (verdict.overlay != nil)
        }
        return report
    }

    public func trainGRPO(_ config: GRPOConfig) async throws(BasaltError) -> GRPOReport {
        try await trainGRPO(config, tasks: nil, scorer: nil, asyncScorer: nil)
    }

    public func trainGRPO(
        _ config: GRPOConfig,
        tasks explicitTasks: [RLVRTask]? = nil,
        scorer: GRPOTrainer.RLVRScorer? = nil,
        asyncScorer: GRPOTrainer.AsyncRLVRScorer? = nil
    ) async throws(BasaltError) -> GRPOReport {
        guard let container else { throw .modelNotLoaded }
        guard !modelModified else {
            throw .invalidRequestStructure(details: "grpo: an overlay or weights delta changes the live model; undo it before training on the base weights")
        }
        try config.validate(prefix: "grpo")
        try Self.validate(config.gate)
        let tasks: [RLVRTask] = if let explicitTasks {
            explicitTasks
        } else {
            try RLVRTask.load(config.tasks)
        }
        guard RLVRTask.counts.contains(tasks.count) else {
            throw .invalidRequestStructure(details: "train: \(tasks.count) tasks; give \(RLVRTask.counts.lowerBound)...\(RLVRTask.counts.upperBound)")
        }
        var asyncMode: AsyncGRPOScorerMode? = asyncScorer.map(AsyncGRPOScorerMode.custom)
        if asyncMode == nil, scorer == nil, config.verifier == .rubric {
            let resolved = try AutoRubricSynthesizer.resolveGRPORubrics(for: config, tasks: tasks)
            if resolved.hasCodeCriterion {
                asyncMode = .rubric(resolved)
            }
        }
        let directory = try adapterDirectory(config.output)
        let epoch = modelEpoch
        let family = trainingModelFamily()
        var report: GRPOReport
        if let asyncMode {
            report = try await runAsyncGRPO(tasks: tasks, config: config, directory: directory, family: family, scorerMode: asyncMode)
        } else {
            report = try await Self.labRun(container, "GRPO training") { context in
                try GRPOTrainer.trainRLVR(tasks: tasks, config: config, directory: directory, family: family, context: context, scorer: scorer)
            }
        }
        guard self.container === container, modelEpoch == epoch else {
            throw .inferenceError("grpo: the model changed during training; the adapter in \(directory.path) was not applied")
        }
        if config.applyOverlay {
            let verdict = try await applyAdapter(.directory(directory.path), gate: config.gate)
            report.gatePassed = verdict.report?.passed ?? (verdict.overlay != nil)
        }
        return report
    }

    private func trainingModelFamily() -> String? {
        (modelDescription.isEmpty ? nil : URL(fileURLWithPath: modelDescription))
            .flatMap(ModelCache.config(at:))?["model_type"] as? String
    }
}

private enum AsyncGRPOScorerMode: Sendable {
    case custom(GRPOTrainer.AsyncRLVRScorer)
    case rubric(ResolvedGRPORubrics)
}

extension MLXInferenceEngine {
    private func runAsyncGRPO(
        tasks: [RLVRTask],
        config: GRPOConfig,
        directory: URL,
        family: String?,
        scorerMode: AsyncGRPOScorerMode
    ) async throws(BasaltError) -> GRPOReport {
        try config.effectiveOptimizerOptions.validateAdapterCompatible(prefix: "grpo")
        if config.qat != nil {
            try QATAdapterApplicator.validateCompatibility(method: config.method, prefix: "grpo")
        }
        let method = Self.configuredMethod(explicit: config.method, fallbackRank: config.rank)
        let initialAdapter = config.initialAdapterPath.map { URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath) }
        let baseContext = PEFTBaseContext.fromModelDirectory(
            modelDescription.isEmpty ? nil : URL(fileURLWithPath: modelDescription),
            assumeResidualBase: config.assumeResidualBase ?? false
        )
        let steps = try adapterSteps(
            layers: config.layers,
            method: method,
            lease: nil,
            what: "grpo",
            initial: AdapterInitialSource(url: initialAdapter, baseContext: baseContext)
        ).withQAT(config.qat)
        let heldOut = Array(tasks.suffix(max(1, tasks.count / 5)))
        let practice = Array(tasks.dropLast(heldOut.count))
        var state = AdapterState(optimizer: GRPOTrainer.makeOptimizer(config.effectiveOptimizerOptions, learningRate: config.learningRate))
        let setup = try await prepareAsyncGRPO(practice: practice, heldOut: heldOut, config: config, steps: steps, state: &state)
        let accuracyBefore = try await scoreHeldOutAsync(heldOut, texts: setup.heldOutBeforeTexts, mode: scorerMode, config: config, steps: steps, state: &state)
        let outcome = try await runAsyncGRPORounds(practice: practice, setup: setup, config: config, steps: steps, state: &state, scorerMode: scorerMode)
        let (afterTexts, gatePassed) = try await steps.trainedAdapter(&state) { context, _, configuration in
            let (texts, passed) = try QATAdapterApplicator.withCachedInference(in: context.model) {
                let gen = try GRPOTrainer.generateHeldOutTexts(heldOut, config: config, context: context)
                let ok = config.applyOverlay ? false : try MLXInferenceEngine.gate(config.gate, context: context, live: [:], family: family).passed
                return (gen, ok)
            }
            try MLXInferenceEngine.saveConfiguredAdapter(configuration, model: context.model, to: directory)
            return (texts, passed)
        }
        let accuracyAfter = try await scoreHeldOutAsync(heldOut, texts: afterTexts, mode: scorerMode, config: config, steps: steps, state: &state)
        return GRPOTrainer.buildReport(directory: directory, outcome: outcome, accuracyBefore: accuracyBefore, accuracyAfter: accuracyAfter, gatePassed: gatePassed)
    }

    private func prepareAsyncGRPO(
        practice: [RLVRTask],
        heldOut: [RLVRTask],
        config: GRPOConfig,
        steps: AdapterSteps,
        state: inout sending AdapterState
    ) async throws(BasaltError) -> RLVRSamplingData {
        try await steps.section(&state) { context, activeState in
            if config.effectiveOptimizerOptions.kind == .muonclip {
                try QKClipController.validateModelSupport(for: context.model, prefix: "grpo")
            }
            return try withRandomState(MLXRandom.RandomState(seed: config.seed)) {
                var capturedRef: GRPOReferenceSnapshot?
                let data = try steps.withAdapter(&activeState, context: context) { context, _, _ in
                    if config.initialAdapterPath != nil {
                        capturedRef = GRPOReferenceSnapshot(weights: ADPOTrainer.cloneTrainable(context.model))
                    }
                    let stops = MLXInferenceEngine.stopTokenIds(context)
                    let vocab = MLXInferenceEngine.vocabularySize(context.model)
                    let promptCache = try practice.map { try MLXInferenceEngine.labPrompt($0.prompt, context, thinking: config.enableThinking) }
                    let beforeTexts = try QATAdapterApplicator.withCachedInference(in: context.model) {
                        try GRPOTrainer.generateHeldOutTexts(heldOut, config: config, context: context)
                    }
                    return RLVRSamplingData(stops: stops, vocab: vocab, promptCache: promptCache, heldOutBeforeTexts: beforeTexts)
                }
                activeState.referenceSnapshot = capturedRef
                return data
            }
        }
    }

    private func runAsyncGRPORounds(
        practice: [RLVRTask],
        setup: RLVRSamplingData,
        config: GRPOConfig,
        steps: AdapterSteps,
        state: inout sending AdapterState,
        scorerMode: AsyncGRPOScorerMode
    ) async throws(BasaltError) -> GRPORoundsOutcome {
        let monitor = TrainingStabilityMonitor(sampleEvery: config.stabilityTelemetryEvery ?? 0)
        var pool = GRPOTrainer.makePromptPool(taskCount: practice.count, config: config)
        var tracker = RLVRRoundTracker(rounds: config.rounds)
        while let draw = pool.nextDraw() {
            if Task.isCancelled { throw .inferenceError("grpo: training was cancelled; the model is unchanged") }
            let promptIds = setup.promptCache[draw.taskIndex]
            guard !promptIds.isEmpty, promptIds.allSatisfy({ $0 >= 0 && $0 < setup.vocab }) else {
                pool.recordOutcome(draw: draw, hadVariance: false)
                continue
            }
            let samples = try await steps.trainedAdapter(&state) { context, _, _ in
                try QATAdapterApplicator.withCachedInference(in: context.model) {
                    try GRPOTrainer.sampleRawGroup(promptIds: promptIds, draw: draw, config: config, stops: setup.stops, context: context)
                }
            }
            let pairs = samples.map { (task: practice[draw.taskIndex], response: $0.text) }
            let scores = try await scorePairsAsync(pairs, mode: scorerMode, config: config, steps: steps, state: &state)
            let computed = GRPOTrainer.computeAdvantages(scores: scores, samples: samples, config: config)
            tracker.recordRewards(computed.effectiveRewards, round: draw.round, trackAll: monitor.isEnabled)
            let hasSignal = computed.advantages.contains { $0 != 0 } && samples.contains { !$0.tokenIds.isEmpty }
            pool.recordOutcome(draw: draw, hadVariance: hasSignal)
            guard hasSignal else { continue }
            let batch = RLVRRolloutBatch(promptIds: promptIds, samples: samples, computed: computed, stepIndex: tracker.klCount)
            if let step = try await steps.section(&state, { context, activeState in
                let initialRef = activeState.referenceSnapshot
                return try steps.withAdapter(&activeState, context: context) { context, optimizer, _ in
                    try GRPOTrainer.applyGroupStep(batch, config: config, optimizer: optimizer, context: context, monitor: monitor, reference: initialRef)
                }
            }) {
                tracker.recordStep(loss: step.loss, kl: step.kl, updates: step.updates, clipped: step.clippedTokens, tokens: step.totalTokens, telemetry: step.telemetry)
            }
        }
        return tracker.finalize(totalRounds: config.rounds, pool: pool, monitor: monitor)
    }
}

private extension MLXInferenceEngine {
    func scorePairsAsync(
        _ pairs: [(task: RLVRTask, response: String)],
        mode: AsyncGRPOScorerMode,
        config: GRPOConfig,
        steps: AdapterSteps,
        state: inout sending AdapterState
    ) async throws(BasaltError) -> [RLVRScore] {
        switch mode {
        case .custom(let scorer):
            var out: [RLVRScore] = []
            out.reserveCapacity(pairs.count)
            for pair in pairs {
                out.append(await scorer(pair.task, pair.response))
            }
            return out
        case .rubric(let resolved):
            let judgeLogits: [[String: RubricJudgeLogits]] = if resolved.hasJudgeCriterion {
                try await steps.trainedAdapter(&state) { context, _, _ in
                    QATAdapterApplicator.withCachedInference(in: context.model) {
                        AutoRubricSynthesizer.precomputeJudgeLogits(pairs: pairs, resolved: resolved, context: context)
                    }
                }
            } else {
                Array(repeating: [:], count: pairs.count)
            }
            var out: [RLVRScore] = []
            out.reserveCapacity(pairs.count)
            for (idx, pair) in pairs.enumerated() {
                guard let rawRubric = resolved.rubric(for: pair.task) else {
                    out.append(RLVRScore(scalar: 0, channels: [], passed: false))
                    continue
                }
                let rubric = AutoRubricSynthesizer.applyingSandboxImage(config.sandboxImage, to: rawRubric)
                let logitsMap = idx < judgeLogits.count ? judgeLogits[idx] : [:]
                let evaluator = RubricEvaluator(
                    rubric: rubric,
                    formatWeight: config.formatRewardWeight,
                    allowCodeSandbox: config.allowCodeSandbox,
                    syncJudge: { _, _, c in logitsMap[c.id] }
                )
                out.append(await evaluator.score(task: pair.task, response: pair.response))
            }
            return out
        }
    }

    func scoreHeldOutAsync(
        _ tasks: [RLVRTask],
        texts: [String],
        mode: AsyncGRPOScorerMode,
        config: GRPOConfig,
        steps: AdapterSteps,
        state: inout sending AdapterState
    ) async throws(BasaltError) -> Float {
        guard !tasks.isEmpty else { return 0 }
        let pairs = Array(zip(tasks, texts)).map { (task: $0.0, response: $0.1) }
        let scores = try await scorePairsAsync(pairs, mode: mode, config: config, steps: steps, state: &state)
        let hits = scores.filter(\.passed).count
        return Float(hits) / Float(tasks.count)
    }
}

extension MLXInferenceEngine {
    public func trainRewardHead(_ config: RewardHeadConfig) async throws(BasaltError) -> RewardHeadReport {
        guard let container else { throw .modelNotLoaded }
        guard !modelModified else {
            throw .invalidRequestStructure(details: "rm: an overlay or weights delta changes the live model; undo it before training")
        }
        try config.validate(prefix: "rm")
        let directory = try adapterDirectory(config.output)
        let pairs = try PreferencePairsLoader.load(from: config.pairsPath)
        let epoch = modelEpoch
        let report = try await Self.labRun(container, "reward head training") { context in
            try RewardHeadTrainer.train(pairs: pairs, config: config, directory: directory, context: context).report
        }
        guard self.container === container, modelEpoch == epoch else {
            throw .inferenceError("rm: the model changed during training; the reward head in \(directory.path) belongs to the previous model")
        }
        return report
    }

    public func trainPPO(_ config: PPOConfig) async throws(BasaltError) -> PPOReport {
        guard let container else { throw .modelNotLoaded }
        guard !modelModified else {
            throw .invalidRequestStructure(details: "ppo: an overlay or weights delta changes the live model; undo it before training on the base weights")
        }
        try config.validate(prefix: "ppo")
        if let gate = config.gate { try Self.validate(gate) }
        let directory = try adapterDirectory(config.output)
        let epoch = modelEpoch
        let family = trainingModelFamily()
        var report = try await Self.labRun(container, "PPO training") { context in
            try PPOTrainer.train(config: config, directory: directory, family: family, context: context)
        }
        guard self.container === container, modelEpoch == epoch else {
            throw .inferenceError("ppo: the model changed during training; the adapter in \(directory.path) was not applied")
        }
        if config.applyOverlay {
            let verdict = try await applyAdapter(.directory(directory.path), gate: config.gate)
            report.gatePassed = verdict.report?.passed ?? (verdict.overlay != nil)
        }
        return report
    }
}
