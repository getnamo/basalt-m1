import Foundation
import MLX
import MLXLMCommon
import Tokenizers
import Jinja
import BasaltCore

extension MLXInferenceEngine {
    static let thinkingOpeners = ["<think>", "<|channel>thought", "<|channel|>thought", "[THINK]", "[COT_START]"]
    static let thinkingClosers = ["</think>", "<channel|>", "<|channel|>", "<|turn|>", "[/THINK]", "[COT_END]"]
    static let strayThinkingClosers = ["</think>", "<channel|>", "[/THINK]", "[COT_END]"]
    static let prefillThinkingClosers = ["</think>", "<channel|>", "<|channel|>", "[/THINK]", "[COT_END]"]
    static let thinkingMarkerHoldback = (thinkingOpeners + thinkingClosers).map(\.count).max()! - 1

    static func firstMarker(_ markers: [String], in text: some StringProtocol) -> Range<String.Index>? {
        markers.compactMap { text.range(of: $0) }.min { $0.lowerBound < $1.lowerBound }
    }

    static func specialThinkingClosers(_ tokenizer: any MLXLMCommon.Tokenizer) -> Set<String> {
        Set(thinkingClosers.filter { tokenizer.encode(text: $0, addSpecialTokens: false).count == 1 })
    }

    static func opensThinking(_ prefill: String) -> Bool {
        let start = prefill.drop(while: \.isWhitespace)
        return thinkingOpeners.contains { start.hasPrefix($0) }
    }

    static func endsInsideThinking(_ rendered: String, assistantPrefix: String = "") -> Bool {
        answerAfterThinking(rendered, assistantPrefix: assistantPrefix) == nil
    }

    static func tailOpensThinking(_ rendered: String) -> Bool {
        var tail = Substring(rendered)
        while tail.last?.isWhitespace == true { tail.removeLast() }
        return thinkingOpeners.contains { tail.hasSuffix($0) }
    }

    static func guardedPrefill(_ prefill: String, after renderedTail: String, controlTokens: ControlTokenGuard) -> String {
        var inside = tailOpensThinking(renderedTail)
        var rest = Substring(prefill)
        if inside, let opener = thinkingOpeners.first(where: { rest.drop(while: \.isWhitespace).hasPrefix($0) }) {
            rest = rest.drop(while: \.isWhitespace).dropFirst(opener.count).drop(while: \.isNewline)
        }
        var kept = ""
        while true {
            if inside {
                guard let closer = firstMarker(prefillThinkingClosers, in: rest) else { return kept + controlTokens.neutralize(String(rest)) }
                kept += controlTokens.neutralize(String(rest[..<closer.lowerBound])) + rest[closer]
                rest = rest[closer.upperBound...]
                inside = false
            } else {
                let start = rest.drop(while: \.isWhitespace)
                guard let opener = thinkingOpeners.first(where: { start.hasPrefix($0) }) else { return kept + controlTokens.neutralize(String(rest)) }
                kept += rest[..<start.startIndex] + opener
                rest = start.dropFirst(opener.count)
                inside = true
            }
        }
    }

    static func relayStartsThinking(_ prompt: PromptInput, constrained: Bool, policy: ReasoningPolicy) -> Bool {
        guard prompt.endsWithThinking, constrained else { return prompt.endsWithThinking }
        let phase = constraintPhase(thinkingDisabled: policy == .disabled, endsInsideThinking: true, prefillAnswered: !prompt.prefixAnswer.isEmpty)
        return phase != .constrained
    }

    static func constraintPhase(thinkingDisabled: Bool, endsInsideThinking: Bool, prefillAnswered: Bool) -> JSONConstraintProcessor.Phase {
        thinkingDisabled || prefillAnswered ? .constrained : endsInsideThinking ? .reasoning : .awaitingAnswer
    }

    static func answerAfterThinking(_ rendered: String, assistantPrefix: String = "") -> Substring? {
        var inside = tailOpensThinking(rendered)
        var rest = Substring(assistantPrefix)
        while true {
            if inside {
                guard let closer = firstMarker(thinkingClosers, in: rest) else { return nil }
                rest = rest[closer.upperBound...]
                inside = false
            } else {
                let start = rest.drop(while: \.isWhitespace)
                guard let opener = thinkingOpeners.first(where: { start.hasPrefix($0) }) else { return start }
                rest = start.dropFirst(opener.count)
                inside = true
            }
        }
    }
}

extension MLXInferenceEngine {
    static let budgetTransitionNotice = "\n\nI have to give the answer now, based on the thinking so far.\n"

    static let liquidReasoning = ReasoningConfig(
        startDelimiter: "<think>", endDelimiter: "</think>", promptStrategy: .alwaysOn, isSpecialToken: true,
        implicitEndDelimiters: ["<|tool_call_start|>"], budgetTransition: QwenReasoningProtocol.qwen3.budgetTransition)

    static let gemmaReasoning = ReasoningConfig(
        startDelimiter: "<|channel>", endDelimiter: "<channel|>", promptStrategy: .templateFlag(key: "enable_thinking", defaultOn: false),
        isSpecialToken: true,
        budgetTransition: ReasoningBudgetTransition(beforeEndDelimiter: budgetTransitionNotice))

    static let nemotronReasoning = ReasoningConfig(
        startDelimiter: "<think>", endDelimiter: "</think>", promptStrategy: .templateFlag(key: "enable_thinking", defaultOn: true),
        isSpecialToken: true,
        budgetTransition: ReasoningBudgetTransition(beforeEndDelimiter: budgetTransitionNotice, afterEndDelimiter: "\n\n"))

    static let mistralReasoning = ReasoningConfig(
        startDelimiter: "[THINK]", endDelimiter: "[/THINK]", promptStrategy: .alwaysOn, isSpecialToken: true,
        implicitEndDelimiters: ["[TOOL_CALLS]"],
        budgetTransition: ReasoningBudgetTransition(beforeEndDelimiter: budgetTransitionNotice))

    static let inklingReasoning = ReasoningConfig(
        startDelimiter: "<|content_thinking|>", endDelimiter: "<|end_message|>", promptStrategy: .none, isSpecialToken: true,
        budgetTransition: ReasoningBudgetTransition(
            beforeEndDelimiter: budgetTransitionNotice, afterEndDelimiter: "<|message_model|><|content_text|>"))

    static let aliceAIReasoning = ReasoningConfig(
        startDelimiter: AliceAIProfile.cotStartMarker, endDelimiter: AliceAIProfile.cotEndMarker,
        promptStrategy: .alwaysOn, isSpecialToken: true,
        implicitEndDelimiters: [AliceAIProfile.toolCallStartMarker],
        budgetTransition: ReasoningBudgetTransition(beforeEndDelimiter: budgetTransitionNotice))

    static func reasoningProtocol(for profile: any ModelProfile) -> ReasoningConfig? {
        switch profile {
        case is QwenProfile, is DRTuluProfile: QwenReasoningProtocol.tagged
        case let liquid as LiquidProfile: liquid.switchesThinking ? QwenReasoningProtocol.qwen3 : liquidReasoning
        case is GemmaProfile:    gemmaReasoning
        case is NemotronProfile: nemotronReasoning
        case is MistralProfile:  mistralReasoning
        case is InklingProfile:  inklingReasoning
        case is BailingHybridProfile: QwenReasoningProtocol.qwen3
        case is RaonProfile:          QwenReasoningProtocol.qwen3
        case is AliceAIProfile:  aliceAIReasoning
        default:                 nil
        }
    }

    static func budgetTransition(for reasoning: ReasoningConfig, profile: any ModelProfile) -> ReasoningBudgetTransition? {
        if let declared = reasoning.budgetTransition { return declared }
        if let fallback = reasoningProtocol(for: profile), fallback.endDelimiter == reasoning.endDelimiter {
            return fallback.budgetTransition ?? ((profile is QwenProfile || profile is DRTuluProfile) ? QwenReasoningProtocol.qwen3.budgetTransition : nil)
        }
        guard reasoning.startDelimiter == mistralReasoning.startDelimiter,
              reasoning.endDelimiter == mistralReasoning.endDelimiter else { return nil }
        return mistralReasoning.budgetTransition
    }

    static func budgetClosing(
        _ request: GenerationRequest, profile: any ModelProfile, reasoning: ReasoningConfig? = nil
    ) -> String? {
        guard request.effectiveThinkingBudget != nil else { return nil }
        return (reasoning ?? reasoningProtocol(for: profile))
            .flatMap { budgetTransition(for: $0, profile: profile) }?.beforeEndDelimiter
    }

    static func applyingThinkingBudget(
        _ request: GenerationRequest, to components: GenerationComponents, parameters: GenerateParameters,
        reasoning: ReasoningConfig?, tokenizer: any MLXLMCommon.Tokenizer, profile: any ModelProfile
    ) throws(BasaltError) -> GenerationComponents {
        guard let budget = request.effectiveThinkingBudget else { return components }
        guard let reasoning = reasoning ?? reasoningProtocol(for: profile) else {
            BasaltLogger(module: "MLXInferenceEngine").info("thinking_budget ignored: \(type(of: profile)) has no reasoning protocol")
            return components
        }
        guard let transition = budgetTransition(for: reasoning, profile: profile) else {
            BasaltLogger(module: "MLXInferenceEngine").info(
                "thinking_budget ignored: \(type(of: profile)) declares no budget transition for \(reasoning.endDelimiter)")
            return components
        }
        let limit = parameters.maxTokens ?? 0
        let answerReserve = request.answerTokenLimit.map { min($0, limit) } ?? GenerationRequest.thinkingAnswerReserve(maxTokens: limit)
        func applying(_ budget: Int, _ reserve: Int) throws -> GenerationComponents {
            let budgeted = try components.applyingThinkingBudget(
                ThinkingBudgetConfiguration(
                    maximumTokenCount: budget, minimumAnswerTokenCount: reserve, transitionOverride: transition),
                reasoning: reasoning, tokenizer: tokenizer)
            try budgeted.validate(parameters: parameters)
            return budgeted.closingThinkingForTheTurn(reasoning, tokenizer: tokenizer)
        }
        do {
            do {
                return try applying(budget, answerReserve)
            } catch ThinkingBudgetError.insufficientGenerationTokenLimit(let required, let actual)
                where budget >= required - actual || request.answerTokenLimit != nil {
                let shortfall = required - actual
                let spare = max(0, answerReserve - GenerationRequest.thinkingAnswerReserve(maxTokens: limit))
                let cut = min(budget, max(0, shortfall - spare))
                return try applying(budget - cut, max(0, answerReserve - (shortfall - cut)))
            }
        } catch {
            guard request.thinkingBudget != nil else { return components }
            throw .invalidRequestStructure(details: "thinking_budget: \(error.localizedDescription)")
        }
    }
}
