import Foundation

extension ModelOrchestratorActor {
    static func applyingReasoningMonitor(
        _ response: GenerationResponse, prompt: String, policy: ReasoningMonitorPolicy
    ) -> GenerationResponse {
        guard policy.enabled else { return response }
        let verdict = RuleBasedReasoningMonitor.evaluate(
            reasoning: response.reasoningText ?? "", prompt: prompt, policy: policy)
        return response.withReasoningMonitor(verdict)
    }

    static func processMonitoredChunk(
        _ chunk: StreamChunk,
        prompt: String,
        policy: ReasoningMonitorPolicy,
        tracker: inout ReasoningMonitorStreamTracker,
        finalResult: inout GenerationResponse?
    ) -> StreamChunk? {
        guard policy.enabled else {
            if case .metadata(let metadata) = chunk { finalResult = metadata }
            return chunk
        }
        switch chunk {
        case .reasoning(let piece):
            tracker.ingestReasoning(piece)
            return chunk
        case .text, .toolCall:
            let decision = tracker.evaluateIfNeeded(prompt: prompt, policy: policy)
            return decision.action == .block ? nil : chunk
        case .metadata(let metadata):
            let checked = tracker.finalize(metadata: metadata, prompt: prompt, policy: policy)
            finalResult = checked
            return .metadata(checked)
        }
    }
}
