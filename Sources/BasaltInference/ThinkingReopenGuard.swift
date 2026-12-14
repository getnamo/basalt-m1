import BasaltCore
import MLX
import MLXLMCommon

struct ThinkingReopenGuard: LogitProcessor {
    let opener: Int
    let closer: Int
    let initiallyClosed: Bool
    private var closed: MLXArray

    init(opener: Int, closer: Int, initiallyClosed: Bool = false) {
        self.opener = opener
        self.closer = closer
        self.initiallyClosed = initiallyClosed
        self.closed = MLXArray(initiallyClosed)
    }

    mutating func prompt(_ prompt: MLXArray) {
        closed = MLXArray(initiallyClosed)
    }

    func process(logits: MLXArray) -> MLXArray {
        guard opener >= 0, opener < logits.dim(-1) else { return logits }
        let index = MLXArray([Int32(opener)]).reshaped(Array(repeating: 1, count: max(0, logits.ndim - 1)) + [1])
        let blocked = MLX.where(closed, MLXArray(-Float.infinity).asType(logits.dtype), takeAlong(logits, index, axis: -1))
        return putAlong(logits, index, values: blocked, axis: -1)
    }

    mutating func didSample(token: MLXArray) {
        closed = closed .|| (token .== MLXArray(Int32(closer))).any()
    }
}

extension GenerationComponents {
    func closingThinkingForTheTurn(
        _ reasoning: ReasoningConfig,
        tokenizer: any MLXLMCommon.Tokenizer,
        initiallyClosed: Bool = false
    ) -> GenerationComponents {
        withThinkingClosedForTheTurn(reasoning, tokenizer: tokenizer, initiallyClosed: initiallyClosed).components
    }

    func withThinkingClosedForTheTurn(
        _ reasoning: ReasoningConfig,
        tokenizer: any MLXLMCommon.Tokenizer,
        initiallyClosed: Bool = false
    ) -> (components: GenerationComponents, attached: Bool) {
        let opener = tokenizer.encode(text: reasoning.startDelimiter, addSpecialTokens: false)
        let closer = tokenizer.encode(text: reasoning.endDelimiter, addSpecialTokens: false)
        guard opener.count == 1, closer.count == 1 else { return (self, false) }
        let ids = (opener: opener[0], closer: closer[0])
        let updated = appendingBasaltProcessor {
            ThinkingReopenGuard(opener: ids.opener, closer: ids.closer, initiallyClosed: initiallyClosed) as any LogitProcessor
        }
        return (updated, true)
    }
}

extension MLXInferenceEngine {
    static func suppressesUnpromptedThinking(policy: ReasoningPolicy, profile: any ModelProfile) -> Bool {
        guard policy == .disabled || policy == .effort("none") else { return false }
        return reasoningProtocol(for: profile)?.promptStrategy == ReasoningPromptStrategy.none
    }

    static func keepsThinkingCeiling(
        endsWithThinking: Bool,
        policy: ReasoningPolicy,
        reasoning: ReasoningConfig?,
        suppressedFromStart: Bool
    ) -> Bool {
        if endsWithThinking { return true }
        if suppressedFromStart { return false }
        guard let reasoning else { return false }
        let disabled = policy == .disabled || policy == .effort("none")
        switch reasoning.promptStrategy {
        case .alwaysOn, .none: return true
        case .templateFlag(_, let defaultOn): return policy == .modelDefault ? defaultOn : !disabled
        }
    }

    static func effectiveParameters(
        _ params: GenerateParameters,
        request: GenerationRequest,
        endsWithThinking: Bool,
        policy: ReasoningPolicy,
        reasoning: ReasoningConfig?,
        suppressedFromStart: Bool
    ) -> GenerateParameters {
        guard let answerLimit = request.answerTokenLimit,
              !keepsThinkingCeiling(
                  endsWithThinking: endsWithThinking,
                  policy: policy,
                  reasoning: reasoning,
                  suppressedFromStart: suppressedFromStart)
        else { return params }
        var narrowed = params
        narrowed.maxTokens = answerLimit
        return narrowed
    }

    func budgeted(
        _ components: GenerationComponents, _ request: GenerationRequest, _ policy: ReasoningPolicy,
        endsWithThinking: Bool, params: GenerateParameters, container: ModelContainer
    ) async throws -> (components: GenerationComponents, closesThinking: Bool, params: GenerateParameters) {
        let profile = profile
        if Self.suppressesUnpromptedThinking(policy: policy, profile: profile) {
            return await container.perform { context -> (GenerationComponents, Bool, GenerateParameters) in
                let reasoning = context.configuration.reasoningConfig ?? Self.reasoningProtocol(for: profile)
                guard let reasoning else {
                    return (components, false, Self.effectiveParameters(
                        params, request: request, endsWithThinking: endsWithThinking,
                        policy: policy, reasoning: nil, suppressedFromStart: false))
                }
                let result = components.withThinkingClosedForTheTurn(reasoning, tokenizer: context.tokenizer, initiallyClosed: true)
                let adjusted = Self.effectiveParameters(
                    params, request: request, endsWithThinking: endsWithThinking,
                    policy: policy, reasoning: reasoning, suppressedFromStart: result.attached)
                return (result.components, result.attached, adjusted)
            }
        }
        let loopSettings = ReasoningLoopSettings(
            threshold: request.reasoningLoopThreshold ?? configuration.reasoningLoopThreshold,
            repetitionPenalty: request.reasoningRepetitionPenalty ?? configuration.reasoningRepetitionPenalty
        )
        return try await container.perform { context in
            let reasoning = context.configuration.reasoningConfig ?? Self.reasoningProtocol(for: profile)
            let adjusted = Self.effectiveParameters(
                params, request: request, endsWithThinking: endsWithThinking,
                policy: policy, reasoning: reasoning, suppressedFromStart: false)
            let keepsCeiling = Self.keepsThinkingCeiling(
                endsWithThinking: endsWithThinking, policy: policy, reasoning: reasoning, suppressedFromStart: false)
            guard policy != .disabled, keepsCeiling || request.answerTokenLimit == nil,
                  request.effectiveThinkingBudget != nil || loopSettings.isEnabled
            else { return (components, false, adjusted) }
            let (controlled, closes) = try Self.applyingReasoningControls(
                request, loopSettings: loopSettings, to: components, parameters: adjusted, context: context, profile: profile)
            return (controlled, closes, adjusted)
        }
    }
}
