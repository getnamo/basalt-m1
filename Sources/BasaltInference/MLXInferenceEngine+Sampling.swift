import Foundation
import MLX
import MLXLMCommon
import BasaltCore

extension MLXInferenceEngine {
    static let presenceContextSize = 1024

    func penalizes(_ request: GenerationRequest) -> Bool {
        let repetition = request.repetitionPenalty.map(Float.init) ?? configuration.repetitionPenalty
            ?? samplingDefaults.repetitionPenalty.map(Float.init)
        let intraReasoning = request.reasoningRepetitionPenalty ?? configuration.reasoningRepetitionPenalty
        let shaping = BaseSamplingStages(request: request, breakers: [])
        return ![nil, 0, 1].contains(repetition)
            || intraReasoning.map(ReasoningTelemetryMath.isValidReasoningRepetitionPenalty) == true
            || shaping?.presence != nil || shaping?.dryMultiplier != nil
    }

    func sampling(for request: GenerationRequest, breakers: Set<Int> = []) -> (
        GenerateParameters, GenerationComponents, shaping: (@Sendable () -> EntropyDynamicTemperature)?,
        exclusion: (@Sendable () -> ExcludeTopChoices)?
    ) {
        let temperature = Float(request.temperature ?? samplingDefaults.temperature ?? 0.7)
        var params = GenerateParameters(
            maxTokens: request.maxTokens ?? 1024,
            temperature: temperature,
            topP: Float(request.topP ?? samplingDefaults.topP ?? 0.9)
        )
        params.kvBits = modelFacts.capabilities.kvBits(request.kvPrecision ?? configuration.kvPrecision)
        params.kvScheme = modelFacts.capabilities.kvScheme(request.kvPrecision ?? configuration.kvPrecision)
        params.quantizedKVStart = configuration.quantizedKVStart
        params.repetitionPenalty = request.repetitionPenalty.map(Float.init) ?? configuration.repetitionPenalty
            ?? samplingDefaults.repetitionPenalty.map(Float.init)
        if let topK = request.topK ?? configuration.topK ?? samplingDefaults.topK { params.topK = topK }
        if let effectiveMinP = request.minP.map(Float.init) ?? configuration.minP ?? profile.defaultMinP {
            params.minP = effectiveMinP
        }
        let effectiveSeed = request.seed ?? configuration.seed
        params.seed = effectiveSeed

        let components = BaseSamplingStages(request: request, breakers: breakers).map { stages in
            GenerationComponents(logitProcessorFactory: { stages.build() })
        } ?? GenerationComponents()

        var exclusion: (@Sendable () -> ExcludeTopChoices)?
        if let probability = request.xtcProbability.map(Float.init), probability > 0, temperature > 0 {
            let threshold = request.xtcThreshold.map(Float.init) ?? ExcludeTopChoices.defaultThreshold
            let seed = effectiveSeed
            exclusion = { ExcludeTopChoices(threshold: threshold, probability: probability, seed: seed) }
        }
        var shaping: (@Sendable () -> EntropyDynamicTemperature)?
        if request.dynamicTemperature == true, temperature > 0 {
            let (topP, minP) = (params.topP, params.minP)
            shaping = { EntropyDynamicTemperature(baseTemperature: temperature, topP: topP, minP: minP) }
            params.topP = 1
            params.minP = 0
        }
        return (params, components, shaping, exclusion)
    }

    func attachConfidenceProbe(
        to components: GenerationComponents, for request: GenerationRequest
    ) -> (GenerationComponents, ConfidenceProbe?) {
        guard request.recordConfidence || configuration.recordConfidence else { return (components, nil) }
        let probe = ConfidenceProbe()
        return (components.appendingBasaltProcessor { ConfidenceProbeRecorder(probe: probe) }, probe)
    }

    static func applyingReasoningLoopGuard(
        threshold: Double?,
        to components: GenerationComponents,
        reasoning: ReasoningConfig?,
        tokenizer: any MLXLMCommon.Tokenizer,
        profile: any ModelProfile,
        closingTurn: Bool = true
    ) -> GenerationComponents {
        applyingReasoningLoopControls(
            ReasoningLoopSettings(threshold: threshold),
            to: components,
            reasoning: reasoning,
            tokenizer: tokenizer,
            profile: profile,
            closingTurn: closingTurn
        )
    }

    static func applyingReasoningLoopControls(
        _ settings: ReasoningLoopSettings,
        to components: GenerationComponents,
        reasoning: ReasoningConfig?,
        tokenizer: any MLXLMCommon.Tokenizer,
        profile: any ModelProfile,
        closingTurn: Bool = true
    ) -> GenerationComponents {
        guard settings.isEnabled else { return components }
        guard let reasoning = reasoning ?? reasoningProtocol(for: profile) else { return components }
        let transition = settings.isLoopEnabled ? budgetTransition(for: reasoning, profile: profile) : nil
        let effectiveThreshold = settings.isLoopEnabled && transition != nil ? (settings.threshold ?? 0) : 0
        let detector = ReasoningLoopDetector(threshold: effectiveThreshold)
        guard let spec = ReasoningLoopTransitionProcessor.makeSpec(
            detector: detector,
            reasoning: reasoning,
            transition: transition,
            tokenizer: tokenizer,
            repetitionPenalty: settings.repetitionPenalty
        ) else { return components }
        let guarded = components.appendingBasaltProcessor { ReasoningLoopTransitionProcessor(spec) }
        return (closingTurn && effectiveThreshold > 0) ? guarded.closingThinkingForTheTurn(reasoning, tokenizer: tokenizer) : guarded
    }

    static func applyingReasoningControls(
        _ request: GenerationRequest,
        loopSettings: ReasoningLoopSettings,
        to components: GenerationComponents,
        parameters: GenerateParameters,
        context: ModelContext,
        profile: any ModelProfile
    ) throws(BasaltError) -> (components: GenerationComponents, closesThinking: Bool) {
        let reasoning = context.configuration.reasoningConfig
        let resolved = reasoning ?? reasoningProtocol(for: profile)
        let hasTransition = resolved.flatMap { budgetTransition(for: $0, profile: profile) } != nil
        let hasBudget = request.effectiveThinkingBudget != nil
        var current = components
        if hasBudget {
            current = try applyingThinkingBudget(
                request, to: current, parameters: parameters,
                reasoning: reasoning, tokenizer: context.tokenizer, profile: profile)
        }
        let guarded = applyingReasoningLoopControls(
            loopSettings, to: current,
            reasoning: reasoning, tokenizer: context.tokenizer, profile: profile,
            closingTurn: !hasBudget)
        let closesThinking = hasTransition && (hasBudget || loopSettings.isLoopEnabled)
        return (guarded, closesThinking)
    }

    func sequenceBreakerIds(for request: GenerationRequest) async -> Set<Int> {
        guard (request.dryMultiplier ?? 0) > 0, let container else { return [] }
        let strings = request.drySequenceBreakers ?? DRYPenalty.defaultSequenceBreakers
        if let sequenceBreakers, sequenceBreakers.strings == strings { return sequenceBreakers.ids }
        let epoch = modelEpoch
        let ids = await container.perform { DRYPenalty.breakerIds(strings, tokenizer: $0.tokenizer) }
        if epoch == modelEpoch { sequenceBreakers = (strings, ids) }
        return ids
    }
}

private struct BaseSamplingStages: Sendable {
    let presence: Float?
    let dryMultiplier: Float?
    let dryBase: Float
    let dryAllowedLength: Int
    let breakers: Set<Int>
    let probe: LogitProbe?

    init?(request: GenerationRequest, breakers: Set<Int>) {
        let presence = request.presencePenalty.map { Float($0) }
        self.presence = presence != 0 ? presence : nil
        let multiplier = request.dryMultiplier.map { Float($0) }
        self.dryMultiplier = (multiplier ?? 0) > 0 ? multiplier : nil
        self.dryBase = request.dryBase.map { Float($0) } ?? DRYPenalty.defaultBase
        self.dryAllowedLength = request.dryAllowedLength ?? DRYPenalty.defaultAllowedLength
        self.breakers = breakers
        self.probe = request.logitProbe
        if self.presence == nil, self.dryMultiplier == nil, self.probe == nil { return nil }
    }

    func build() -> any LogitProcessor {
        var chain = LogitProcessorChain(capacity: 3)
        if let presence {
            chain.appendStage(.presence(GeneratedTokensPresencePenalty(penalty: presence, window: MLXInferenceEngine.presenceContextSize)))
        }
        if let dryMultiplier {
            chain.appendStage(.dry(DRYPenalty(multiplier: dryMultiplier, base: dryBase, allowedLength: dryAllowedLength, breakers: breakers)))
        }
        if let probe {
            chain.appendStage(.logitProbe(LogitProbeRecorder(probe: probe)))
        }
        return chain.stages.count == 1 ? chain.stages[0].erased : chain
    }
}

struct GeneratedTokensPresencePenalty: LogitProcessor {
    var context: PresencePenaltyContext

    init(penalty: Float, window: Int) {
        context = PresencePenaltyContext(presencePenalty: penalty, presenceContextSize: window)
    }

    mutating func prompt(_ prompt: MLXArray) {}

    func process(logits: MLXArray) -> MLXArray {
        context.process(logits: logits)
    }

    mutating func didSample(token: MLXArray) {
        context.didSample(token: token)
    }
}

struct LogitProbeRecorder: LogitProcessor {
    let probe: LogitProbe

    mutating func prompt(_ prompt: MLXArray) {}

    func process(logits: MLXArray) -> MLXArray {
        guard logits.size > 0 else {
            probe.record(ids: [], logprobs: [])
            return logits
        }
        let row = logits.reshaped(-1, logits.dim(-1))[-1].asType(.float32)
        let stats = FusedLogitConfidence.statistics(logits: row)
        let ent = stats.map { Float($0.entropy) }
        let mar = stats.map { Float($0.margin) }
        let count = min(max(0, probe.topK), row.dim(0))
        guard count > 0 else {
            probe.record(ids: [], logprobs: [], entropy: ent, margin: mar)
            return logits
        }
        let logprobs = row - logSumExp(row)
        let ids = argSort(-logprobs)[..<count]
        eval(ids)
        probe.record(
            ids: ids.asArray(Int.self),
            logprobs: logprobs[ids].asArray(Float.self),
            entropy: ent,
            margin: mar
        )
        return logits
    }

    mutating func didSample(token: MLXArray) {
        probe.sampled(token.item(Int.self))
    }
}

struct ConfidenceProbeRecorder: LogitProcessor {
    let probe: ConfidenceProbe

    static func findProbe(in processor: (any LogitProcessor)?) -> ConfidenceProbe? {
        if let recorder = processor as? ConfidenceProbeRecorder { return recorder.probe }
        if let anchored = processor as? PromptAnchoredProcessor { return findProbe(in: anchored.chain) }
        if let chain = processor as? LogitProcessorChain {
            for stage in chain.stages {
                if case .confidence(let recorder) = stage { return recorder.probe }
                if case .other(let nested) = stage, let found = findProbe(in: nested) { return found }
            }
        }
        return nil
    }

    static func recordDraftRound(probe: ConfidenceProbe, accepted: Int, drafted: Int) {
        guard drafted > 0 else { return }
        let clamped = Swift.min(drafted, Swift.max(0, accepted))
        let tested = Swift.min(drafted, clamped + 1)
        probe.recordHighConfidenceDrafts(rejected: clamped < drafted ? 1 : 0, total: tested)
    }

    static func recordDraftRound(through processor: (any LogitProcessor)?, accepted: Int, drafted: Int) {
        guard let probe = findProbe(in: processor) else { return }
        recordDraftRound(probe: probe, accepted: accepted, drafted: drafted)
    }

    static func maxProbability(logits: MLXArray) -> Double? {
        statistics(logits: logits)?.probability
    }

    mutating func prompt(_ prompt: MLXArray) {}

    static func statistics(logits: MLXArray) -> (probability: Double, entropy: Double, margin: Double)? {
        FusedLogitConfidence.statistics(logits: logits)
    }

    static func summarize(logits: MLXArray) -> ResponseConfidence? {
        FusedLogitConfidence.summarize(logits)
    }

    func process(logits: MLXArray) -> MLXArray {
        if let stats = Self.statistics(logits: logits) {
            probe.record(stats.probability, entropy: stats.entropy, margin: stats.margin)
        }
        return logits
    }

    mutating func didSample(token: MLXArray) {}
}

struct PromptAnchoredProcessor: LogitProcessor, ForcedTokenSource, DecodeLogitHook {
    var chain: LogitProcessorChain
    let prompt: MLXArray
    private var promptPrefetched = false
    private var cachedPrefixCount = 0

    init(base: any LogitProcessor, prompt: MLXArray) {
        self.chain = (base as? LogitProcessorChain) ?? LogitProcessorChain(single: base)
        self.prompt = prompt
    }

    init(chain: LogitProcessorChain, prompt: MLXArray) {
        self.chain = chain
        self.prompt = prompt
    }

    var hiddenObserver: (any DecodeHiddenObserver)? { chain.hiddenObservers.first }
    var bypassesStochasticFilters: Bool { chain.bypassesStochasticFilters }
    var isDKEEmitting: Bool { chain.isDKEEmitting }

    func copy() -> PromptAnchoredProcessor {
        var duplicate = PromptAnchoredProcessor(chain: chain.copy(), prompt: prompt)
        duplicate.promptPrefetched = promptPrefetched
        duplicate.cachedPrefixCount = cachedPrefixCount
        return duplicate
    }

    mutating func prompt(_ tail: MLXArray) {
        promptPrefetched = false
        cachedPrefixCount = max(0, prompt.size - tail.size)
        chain.prompt(prompt)
    }

    mutating func prefetchTokens(_ tokens: Span<UInt32>) {
        guard chain.hasDecodeHook else { return }
        if !promptPrefetched {
            promptPrefetched = true
            let full = prompt.asType(.uint32).asArray(UInt32.self)
            chain.prefetchPrompt(fullTokens: full, cachedPrefixCount: cachedPrefixCount)
            return
        }
        chain.prefetchTokens(tokens)
    }

    mutating func prefetchDraftTokens(last: UInt32, draft: Span<UInt32>) {
        guard chain.hasDecodeHook else { return }
        if !promptPrefetched {
            promptPrefetched = true
            let full = prompt.asType(.uint32).asArray(UInt32.self)
            chain.prefetchPrompt(fullTokens: full, cachedPrefixCount: cachedPrefixCount)
        }
        chain.mutateDecodeHooks { hook in
            hook.prefetchDraftTokens(last: last, draft: draft)
        }
    }

    mutating func advanceSpeculativeStep(committedToken: UInt32, position: Int) {
        guard chain.hasDecodeHook else { return }
        chain.mutateDecodeHooks { hook in
            hook.advanceSpeculativeStep(committedToken: committedToken, position: position)
        }
    }

    mutating func prepareSpeculativeReplay() {
        guard chain.hasDecodeHook else { return }
        chain.mutateDecodeHooks { hook in
            hook.prepareSpeculativeReplay()
        }
    }

    mutating func endSpeculativeRound() {
        guard chain.hasDecodeHook else { return }
        chain.mutateDecodeHooks { hook in
            hook.endSpeculativeRound()
        }
    }

    func process(logits: MLXArray) -> MLXArray {
        chain.process(logits: logits)
    }

    mutating func didSample(token: MLXArray) {
        chain.didSample(token: token)
    }

    mutating func takeForcedTokens(limit: Int) -> [Int] {
        chain.takeForcedTokens(limit: limit)
    }

    mutating func takeForcedTokens(limit: Int, grammarJumpForward: Bool) -> [Int] {
        chain.takeForcedTokens(limit: limit, grammarJumpForward: grammarJumpForward)
    }

    mutating func didSampleForced(_ token: MLXArray) {
        chain.didSampleForced(token)
    }
}

extension GenerationComponents {
    func appendingBasaltProcessor<P: LogitStageConvertible & SendableMetatype>(
        _ factory: @escaping @Sendable () -> P
    ) -> GenerationComponents {
        let existingFactory = logitProcessorFactory
        return GenerationComponents(
            logitProcessorFactory: {
                guard let existing = existingFactory?() else { return factory() }
                var chain = (existing as? LogitProcessorChain) ?? LogitProcessorChain(single: existing)
                chain.appendStage(factory().logitStage)
                return chain
            },
            parameterValidator: parameterValidator)
    }

    func appendingBasaltProcessor(
        _ factory: @escaping @Sendable () -> any LogitProcessor
    ) -> GenerationComponents {
        let existingFactory = logitProcessorFactory
        return GenerationComponents(
            logitProcessorFactory: {
                guard let existing = existingFactory?() else { return factory() }
                var chain = (existing as? LogitProcessorChain) ?? LogitProcessorChain(single: existing)
                chain.append(factory())
                return chain
            },
            parameterValidator: parameterValidator)
    }

    func makeProcessor(parameters: GenerateParameters) -> (any LogitProcessor)? {
        switch (parameters.processor(), logitProcessorFactory?()) {
        case (nil, nil):
            return nil
        case (let penalty?, nil):
            return penalty
        case (nil, let custom?):
            return custom
        case (let penalty?, let custom?):
            var chain = (custom as? LogitProcessorChain) ?? LogitProcessorChain(single: custom)
            chain.prepend(penalty)
            return chain
        }
    }
}
