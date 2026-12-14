import MLX
import MLXLMCommon

protocol LogitStageConvertible: LogitProcessor {
    var logitStage: LogitStage { get }
}

extension PenaltyProcessor: LogitStageConvertible {
    var logitStage: LogitStage { .penalty(self) }
}

extension RepetitionContext: LogitStageConvertible {
    var logitStage: LogitStage { .repetition(self) }
}

extension GeneratedTokensPresencePenalty: LogitStageConvertible {
    var logitStage: LogitStage { .presence(self) }
}

extension DRYPenalty: LogitStageConvertible {
    var logitStage: LogitStage { .dry(self) }
}

extension LogitProbeRecorder: LogitStageConvertible {
    var logitStage: LogitStage { .logitProbe(self) }
}

extension NoRepeatNGram: LogitStageConvertible {
    var logitStage: LogitStage { .noRepeatNGram(self) }
}

extension ConfidenceProbeRecorder: LogitStageConvertible {
    var logitStage: LogitStage { .confidence(self) }
}

extension JSONConstraintProcessor: LogitStageConvertible {
    var logitStage: LogitStage { .jsonConstraint(self) }
}

extension ExcludeTopChoices: LogitStageConvertible {
    var logitStage: LogitStage { .excludeTopChoices(self) }
}

extension EntropyDynamicTemperature: LogitStageConvertible {
    var logitStage: LogitStage { .dynamicTemperature(self) }
}

extension NonFiniteLogitGuard: LogitStageConvertible {
    var logitStage: LogitStage { .nonFiniteGuard(self) }
}

extension ReasoningLoopTransitionProcessor: LogitStageConvertible {
    var logitStage: LogitStage { .reasoningLoop(self) }
}

enum LogitStage {
    case penalty(PenaltyProcessor)
    case repetition(RepetitionContext)
    case presence(GeneratedTokensPresencePenalty)
    case dry(DRYPenalty)
    case logitProbe(LogitProbeRecorder)
    case noRepeatNGram(NoRepeatNGram)
    case confidence(ConfidenceProbeRecorder)
    case jsonConstraint(JSONConstraintProcessor)
    case excludeTopChoices(ExcludeTopChoices)
    case dynamicTemperature(EntropyDynamicTemperature)
    case nonFiniteGuard(NonFiniteLogitGuard)
    case reasoningLoop(ReasoningLoopTransitionProcessor)
    case decodeHook(any DecodeLogitHook)
    case other(any LogitProcessor)

    init(_ processor: any LogitProcessor) {
        if let stage = (processor as? any LogitStageConvertible)?.logitStage {
            self = stage
        } else if let hook = processor as? any DecodeLogitHook, !(processor is PromptAnchoredProcessor) {
            self = .decodeHook(hook)
        } else {
            self = .other(processor)
        }
    }

    var carriesForcedTokens: Bool {
        switch self {
        case .jsonConstraint: true
        case .decodeHook(let value): value is any ForcedTokenSource
        case .other(let value): value is any ForcedTokenSource
        case .penalty, .repetition, .presence, .dry, .logitProbe, .noRepeatNGram, .confidence, .excludeTopChoices, .dynamicTemperature, .nonFiniteGuard, .reasoningLoop:
            false
        }
    }

    var erased: any LogitProcessor {
        switch self {
        case .penalty(let value): value
        case .repetition(let value): value
        case .presence(let value): value
        case .dry(let value): value
        case .logitProbe(let value): value
        case .noRepeatNGram(let value): value
        case .confidence(let value): value
        case .jsonConstraint(let value): value
        case .excludeTopChoices(let value): value
        case .dynamicTemperature(let value): value
        case .nonFiniteGuard(let value): value
        case .reasoningLoop(let value): value
        case .decodeHook(let value): value
        case .other(let value): value
        }
    }

    func copied() -> LogitStage {
        switch self {
        case .dry(let value): .dry(value.copy())
        case .noRepeatNGram(let value): .noRepeatNGram(value.copy())
        case .decodeHook(let value): .decodeHook(value.copy())
        case .other(let value): .other(value.copy())
        case .penalty, .repetition, .presence, .logitProbe, .confidence, .jsonConstraint, .excludeTopChoices, .dynamicTemperature, .nonFiniteGuard, .reasoningLoop:
            self
        }
    }

    mutating func prompt(_ tokens: MLXArray) {
        switch self {
        case .penalty(var value):
            value.prompt(tokens)
            self = .penalty(value)
        case .repetition(var value):
            value.prompt(tokens)
            self = .repetition(value)
        case .dry(var value):
            value.prompt(tokens)
            self = .dry(value)
        case .noRepeatNGram(var value):
            value.prompt(tokens)
            self = .noRepeatNGram(value)
        case .reasoningLoop(var value):
            value.prompt(tokens)
            self = .reasoningLoop(value)
        case .decodeHook(var value):
            value.prompt(tokens)
            self = .decodeHook(value)
        case .other(var value):
            value.prompt(tokens)
            self = .other(value)
        case .presence, .logitProbe, .confidence, .jsonConstraint, .excludeTopChoices, .dynamicTemperature, .nonFiniteGuard:
            break
        }
    }

    func process(logits: MLXArray) -> MLXArray {
        switch self {
        case .penalty(let value): value.process(logits: logits)
        case .repetition(let value): value.process(logits: logits)
        case .presence(let value): value.process(logits: logits)
        case .dry(let value): value.process(logits: logits)
        case .logitProbe(let value): value.process(logits: logits)
        case .noRepeatNGram(let value): value.process(logits: logits)
        case .confidence(let value): value.process(logits: logits)
        case .jsonConstraint(let value): value.process(logits: logits)
        case .excludeTopChoices(let value): value.process(logits: logits)
        case .dynamicTemperature(let value): value.process(logits: logits)
        case .nonFiniteGuard(let value): value.process(logits: logits)
        case .reasoningLoop(let value): value.process(logits: logits)
        case .decodeHook(let value): value.process(logits: logits)
        case .other(let value): value.process(logits: logits)
        }
    }

    mutating func didSample(token: MLXArray) {
        switch self {
        case .penalty(var value):
            value.didSample(token: token)
            self = .penalty(value)
        case .repetition(var value):
            value.didSample(token: token)
            self = .repetition(value)
        case .presence(var value):
            value.didSample(token: token)
            self = .presence(value)
        case .dry(var value):
            value.didSample(token: token)
            self = .dry(value)
        case .logitProbe(var value):
            value.didSample(token: token)
            self = .logitProbe(value)
        case .noRepeatNGram(var value):
            value.didSample(token: token)
            self = .noRepeatNGram(value)
        case .jsonConstraint(var value):
            value.didSample(token: token)
            self = .jsonConstraint(value)
        case .dynamicTemperature(var value):
            value.didSample(token: token)
            self = .dynamicTemperature(value)
        case .nonFiniteGuard(var value):
            value.didSample(token: token)
            self = .nonFiniteGuard(value)
        case .reasoningLoop(var value):
            value.didSample(token: token)
            self = .reasoningLoop(value)
        case .decodeHook(var value):
            value.didSample(token: token)
            self = .decodeHook(value)
        case .other(var value):
            value.didSample(token: token)
            self = .other(value)
        case .confidence, .excludeTopChoices:
            break
        }
    }
}

extension LogitStage {
    var orderRank: Int {
        switch self {
        case .decodeHook(let hook):
            switch hook.hookPlacement {
            case .rawLogits: 0
            case .postPenalty: 2
            }
        case .penalty, .repetition, .presence, .dry, .noRepeatNGram:
            1
        case .jsonConstraint:
            3
        case .logitProbe, .confidence:
            4
        case .reasoningLoop, .other:
            5
        case .excludeTopChoices, .dynamicTemperature:
            6
        case .nonFiniteGuard:
            7
        }
    }

    var isStochasticFilter: Bool {
        switch self {
        case .excludeTopChoices, .dynamicTemperature: true
        case .penalty, .repetition, .presence, .dry, .logitProbe, .noRepeatNGram, .confidence, .jsonConstraint, .nonFiniteGuard, .reasoningLoop, .decodeHook, .other:
            false
        }
    }

    var isDecodeHook: Bool {
        if case .decodeHook = self { return true }
        return false
    }

    var isJSONConstraint: Bool {
        if case .jsonConstraint = self { return true }
        return false
    }

    mutating func prefetchTokens(_ tokens: Span<UInt32>) {
        guard case .decodeHook(var value) = self else { return }
        value.prefetchTokens(tokens)
        self = .decodeHook(value)
    }

    mutating func prefetchPrompt(fullTokens: [UInt32], cachedPrefixCount: Int) {
        guard case .decodeHook(var value) = self else { return }
        if var wsc = value as? WSCResidualPrefetchHook {
            wsc.prefetchPrompt(fullTokens: fullTokens, cachedPrefixCount: cachedPrefixCount)
            self = .decodeHook(wsc)
            return
        }
        value.prefetchTokens(fullTokens.span)
        self = .decodeHook(value)
    }

    mutating func mutateDecodeHook(_ body: (inout any DecodeLogitHook) -> Void) {
        guard case .decodeHook(var value) = self else { return }
        body(&value)
        self = .decodeHook(value)
    }

    mutating func takeForcedTokens(
        limit: Int,
        grammarJumpForward: Bool = true,
        allowDKEJumpForward: Bool = true
    ) -> [Int] {
        switch self {
        case .jsonConstraint(var value):
            guard grammarJumpForward else { return [] }
            let tokens = value.takeForcedTokens(limit: limit)
            self = .jsonConstraint(value)
            return tokens
        case .decodeHook(let value):
            let allows = value is DKELogitHook ? allowDKEJumpForward : grammarJumpForward
            guard allows, var source = value as? any ForcedTokenSource else { return [] }
            let tokens = source.takeForcedTokens(limit: limit)
            if let updated = source as? any DecodeLogitHook { self = .decodeHook(updated) }
            return tokens
        case .other(let value):
            guard grammarJumpForward, var source = value as? any ForcedTokenSource else { return [] }
            let tokens = source.takeForcedTokens(limit: limit)
            self = .other(source)
            return tokens
        case .penalty, .repetition, .presence, .dry, .logitProbe, .noRepeatNGram, .confidence, .excludeTopChoices, .dynamicTemperature, .nonFiniteGuard, .reasoningLoop:
            return []
        }
    }

    mutating func didSampleForced(_ token: MLXArray) {
        switch self {
        case .jsonConstraint(var value):
            value.didSampleForced(token)
            self = .jsonConstraint(value)
        case .decodeHook(let value):
            if var source = value as? any ForcedTokenSource {
                source.didSampleForced(token)
                if let updated = source as? any DecodeLogitHook { self = .decodeHook(updated) }
            } else {
                var copy = value
                copy.didSample(token: token)
                self = .decodeHook(copy)
            }
        case .other(let value):
            if var source = value as? any ForcedTokenSource {
                source.didSampleForced(token)
                self = .other(source)
            } else {
                var copy = value
                copy.didSample(token: token)
                self = .other(copy)
            }
        case .penalty, .repetition, .presence, .dry, .logitProbe, .noRepeatNGram, .confidence, .excludeTopChoices, .dynamicTemperature, .nonFiniteGuard, .reasoningLoop:
            didSample(token: token)
        }
    }
}

typealias BasaltChainedLogitProcessor = LogitProcessorChain

struct LogitProcessorChain: LogitProcessor, ForcedTokenSource {
    var stages: ContiguousArray<LogitStage>
    var hasForcedSource = false
    var hasDecodeHook = false

    var processors: [any LogitProcessor] {
        stages.map(\.erased)
    }

    var hiddenObservers: [any DecodeHiddenObserver] {
        guard hasDecodeHook else { return [] }
        var observers: [any DecodeHiddenObserver] = []
        for stage in stages {
            if case .decodeHook(let hook) = stage, let observer = hook.hiddenObserver {
                observers.append(observer)
            }
        }
        return observers
    }

    var bypassesStochasticFilters: Bool {
        guard hasDecodeHook else { return false }
        return stages.contains {
            if case .decodeHook(let hook) = $0 { return hook.bypassesStochasticFilters }
            return false
        }
    }

    var hasPostPenaltyFilterBypass: Bool {
        guard hasDecodeHook else { return false }
        return stages.contains {
            if case .decodeHook(let hook) = $0, hook.hookPlacement == .postPenalty {
                return hook.bypassesStochasticFilters
            }
            return false
        }
    }

    var isDKEEmitting: Bool {
        guard hasDecodeHook else { return false }
        return stages.contains {
            if case .decodeHook(let hook) = $0 { return hook.isDKEEmitting }
            return false
        }
    }

    var hasJSONConstraint: Bool {
        stages.contains(where: \.isJSONConstraint)
    }

    init(capacity: Int = 0) {
        stages = ContiguousArray()
        if capacity > 0 { stages.reserveCapacity(capacity) }
    }

    init(single processor: any LogitProcessor) {
        stages = ContiguousArray()
        stages.reserveCapacity(2)
        append(processor)
    }

    init(processors: [any LogitProcessor]) {
        stages = ContiguousArray()
        stages.reserveCapacity(processors.count)
        for processor in processors { append(processor) }
    }

    private mutating func insertStage(_ stage: LogitStage, atFront: Bool) {
        let rank = stage.orderRank
        let index = stages.firstIndex { atFront ? $0.orderRank >= rank : $0.orderRank > rank } ?? stages.endIndex
        stages.insert(stage, at: index)
        hasForcedSource = hasForcedSource || stage.carriesForcedTokens
        hasDecodeHook = hasDecodeHook || stage.isDecodeHook
    }

    mutating func appendStage(_ stage: LogitStage) {
        insertStage(stage, atFront: false)
    }

    mutating func append(_ processor: any LogitProcessor) {
        if let nested = processor as? LogitProcessorChain {
            for stage in nested.stages { appendStage(stage) }
        } else {
            appendStage(LogitStage(processor))
        }
    }

    mutating func prepend(_ processor: any LogitProcessor) {
        if let nested = processor as? LogitProcessorChain {
            for stage in nested.stages.reversed() { insertStage(stage, atFront: true) }
        } else {
            insertStage(LogitStage(processor), atFront: true)
        }
    }

    func copy() -> LogitProcessorChain {
        var duplicate = LogitProcessorChain(capacity: stages.count)
        for stage in stages { duplicate.stages.append(stage.copied()) }
        duplicate.hasForcedSource = hasForcedSource
        duplicate.hasDecodeHook = hasDecodeHook
        return duplicate
    }

    mutating func prompt(_ prompt: MLXArray) {
        for index in stages.indices { stages[index].prompt(prompt) }
    }

    mutating func prefetchTokens(_ tokens: Span<UInt32>) {
        guard hasDecodeHook else { return }
        for index in stages.indices { stages[index].prefetchTokens(tokens) }
    }

    mutating func prefetchPrompt(fullTokens: [UInt32], cachedPrefixCount: Int) {
        guard hasDecodeHook else { return }
        for index in stages.indices {
            stages[index].prefetchPrompt(fullTokens: fullTokens, cachedPrefixCount: cachedPrefixCount)
        }
    }

    mutating func mutateDecodeHooks(_ body: (inout any DecodeLogitHook) -> Void) {
        guard hasDecodeHook else { return }
        for index in stages.indices { stages[index].mutateDecodeHook(body) }
    }
    func process(logits: MLXArray) -> MLXArray {
        var current = logits
        var bypassStochastic = false
        let dkeEmitting = hasPostPenaltyFilterBypass || isDKEEmitting
        for index in stages.indices {
            let stage = stages[index]
            if bypassStochastic && stage.isStochasticFilter { continue }
            if dkeEmitting, case .decodeHook(let fusion as EntropyGatedFusion) = stage {
                current = fusion.process(logits: current, bypassedByDKE: true)
                continue
            }
            current = stage.process(logits: current)
            if case .decodeHook(let hook) = stage, hook.bypassesStochasticFilters {
                bypassStochastic = true
            }
        }
        return current
    }

    mutating func didSample(token: MLXArray) {
        for index in stages.indices { stages[index].didSample(token: token) }
    }

    mutating func takeForcedTokens(limit: Int) -> [Int] {
        takeForcedTokens(limit: limit, grammarJumpForward: true)
    }

    mutating func takeForcedTokens(limit: Int, grammarJumpForward: Bool) -> [Int] {
        guard hasForcedSource, limit > 0 else { return [] }
        let allowDKE = !hasJSONConstraint
        guard grammarJumpForward || (hasDecodeHook && allowDKE) else { return [] }
        var result: [Int] = []
        for index in stages.indices where result.count < limit {
            result.append(contentsOf: stages[index].takeForcedTokens(
                limit: limit - result.count,
                grammarJumpForward: grammarJumpForward,
                allowDKEJumpForward: allowDKE))
        }
        return result
    }

    mutating func didSampleForced(_ token: MLXArray) {
        for index in stages.indices { stages[index].didSampleForced(token) }
    }
}
