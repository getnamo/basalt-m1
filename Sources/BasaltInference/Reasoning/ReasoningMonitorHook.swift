import Foundation
import BasaltCore

public struct ReasoningMonitorSpanInspection: Sendable, Equatable {
    public var verdict: ReasoningMonitorVerdict
    public var inspectedBytes: Int
    public var spanCount: Int

    public init(verdict: ReasoningMonitorVerdict, inspectedBytes: Int, spanCount: Int) {
        self.verdict = verdict
        self.inspectedBytes = max(0, inspectedBytes)
        self.spanCount = max(0, spanCount)
    }

    public var shouldWithholdOutput: Bool { verdict.action == .block }
}

public struct ReasoningMonitorHook: Sendable {
    public typealias AsyncEvaluator = @Sendable (_ reasoning: String, _ prompt: String) async -> ReasoningMonitorVerdict

    public let policy: ReasoningMonitorPolicy
    private let evaluator: AsyncEvaluator?

    public static let disabled = ReasoningMonitorHook(policy: ReasoningMonitorPolicy())

    public init(policy: ReasoningMonitorPolicy = ReasoningMonitorPolicy(), evaluator: AsyncEvaluator? = nil) {
        self.policy = policy
        self.evaluator = evaluator
    }

    public var isEnabled: Bool { policy.enabled || evaluator != nil }

    public func inspect(reasoning: String, prompt: String = "") async -> ReasoningMonitorVerdict {
        guard isEnabled else { return ReasoningMonitorVerdict() }
        var merged: ReasoningMonitorVerdict?
        if policy.enabled {
            merged = RuleBasedReasoningMonitor.evaluate(reasoning: reasoning, prompt: prompt, policy: policy)
        }
        if let evaluator {
            let modelVerdict = await evaluator(reasoning, prompt)
            merged = ReasoningMonitorStreamTracker.escalate(existing: merged, candidate: modelVerdict)
        }
        return merged ?? ReasoningMonitorVerdict()
    }

    public func inspectResponse(_ response: GenerationResponse, prompt: String = "") async -> GenerationResponse {
        guard isEnabled else { return response }
        let verdict = await inspect(reasoning: response.reasoningText ?? "", prompt: prompt)
        return response.withReasoningMonitor(verdict)
    }

    public func inspectSeparatedSpans(
        _ spans: [String],
        prompt: String = ""
    ) async -> ReasoningMonitorSpanInspection {
        guard isEnabled else {
            return ReasoningMonitorSpanInspection(verdict: ReasoningMonitorVerdict(), inspectedBytes: 0, spanCount: 0)
        }
        var tracker = ReasoningMonitorStreamTracker()
        var merged: ReasoningMonitorVerdict?
        var nonEmptySpans = 0
        for span in spans where !span.isEmpty {
            nonEmptySpans += 1
            tracker.ingestReasoning(span)
            if policy.enabled {
                let ruleVerdict = tracker.evaluateIfNeeded(prompt: prompt, policy: policy)
                merged = ReasoningMonitorStreamTracker.escalate(existing: merged, candidate: ruleVerdict)
            } else {
                tracker.finishSpan()
            }
        }
        if let evaluator {
            let asyncVerdict = await evaluator(tracker.reasoningText, prompt)
            merged = ReasoningMonitorStreamTracker.escalate(existing: merged, candidate: asyncVerdict)
        }
        return ReasoningMonitorSpanInspection(
            verdict: merged ?? ReasoningMonitorVerdict(),
            inspectedBytes: tracker.reasoningText.utf8.count,
            spanCount: nonEmptySpans
        )
    }

    public func wrap(
        stream: AsyncStream<StreamChunk>,
        prompt: String = "",
        onVerdict: (@Sendable (ReasoningMonitorVerdict) async -> Void)? = nil
    ) -> AsyncStream<StreamChunk> {
        guard isEnabled else { return stream }
        let hook = self
        return AsyncStream<StreamChunk> { continuation in
            let task = Task {
                var tracker = ReasoningMonitorStreamTracker()
                var asyncEvaluatedText: String?
                var escalated: ReasoningMonitorVerdict?
                for await chunk in stream {
                    if Task.isCancelled { break }
                    let outgoing = await hook.step(
                        chunk: chunk,
                        prompt: prompt,
                        tracker: &tracker,
                        asyncEvaluatedText: &asyncEvaluatedText,
                        escalated: &escalated
                    )
                    if Task.isCancelled { break }
                    if let outgoing {
                        if case .terminated = continuation.yield(outgoing) { break }
                    }
                }
                let finalVerdict = await hook.resolveTrailingVerdict(
                    prompt: prompt,
                    cancelled: Task.isCancelled,
                    tracker: &tracker,
                    asyncEvaluatedText: &asyncEvaluatedText,
                    escalated: &escalated
                )
                if let finalVerdict, let onVerdict {
                    await withTaskCancellationShield {
                        await onVerdict(finalVerdict)
                    }
                }
                continuation.finish()
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }
}

extension ReasoningMonitorHook {
    private func resolveTrailingVerdict(
        prompt: String,
        cancelled: Bool,
        tracker: inout ReasoningMonitorStreamTracker,
        asyncEvaluatedText: inout String?,
        escalated: inout ReasoningMonitorVerdict?
    ) async -> ReasoningMonitorVerdict? {
        guard !tracker.reasoningText.isEmpty else { return escalated ?? tracker.verdict }
        if cancelled {
            if policy.enabled, tracker.hasPendingReasoning {
                let ruleVerdict = tracker.evaluateIfNeeded(prompt: prompt, policy: policy)
                escalated = ReasoningMonitorStreamTracker.escalate(existing: escalated, candidate: ruleVerdict)
            }
            return escalated ?? tracker.verdict
        }
        let needsRule = policy.enabled && tracker.hasPendingReasoning
        let needsAsync = evaluator != nil && asyncEvaluatedText != tracker.reasoningText
        if needsRule || needsAsync {
            return await evaluateActive(
                reasoning: tracker.reasoningText,
                prompt: prompt,
                tracker: &tracker,
                asyncEvaluatedText: &asyncEvaluatedText,
                escalated: &escalated
            )
        }
        return escalated ?? tracker.verdict
    }

    private func step(
        chunk: StreamChunk,
        prompt: String,
        tracker: inout ReasoningMonitorStreamTracker,
        asyncEvaluatedText: inout String?,
        escalated: inout ReasoningMonitorVerdict?
    ) async -> StreamChunk? {
        switch chunk {
        case .reasoning(let piece):
            tracker.ingestReasoning(piece)
            return chunk
        case .text, .toolCall:
            let decision = await evaluateActive(
                reasoning: tracker.reasoningText,
                prompt: prompt,
                tracker: &tracker,
                asyncEvaluatedText: &asyncEvaluatedText,
                escalated: &escalated
            )
            return decision.action == .block ? nil : chunk
        case .metadata(let metadata):
            let decision = await evaluateFinal(
                metadata: metadata,
                prompt: prompt,
                tracker: &tracker,
                asyncEvaluatedText: &asyncEvaluatedText,
                escalated: &escalated
            )
            return .metadata(metadata.withReasoningMonitor(decision))
        }
    }

    private func evaluateActive(
        reasoning: String,
        prompt: String,
        tracker: inout ReasoningMonitorStreamTracker,
        asyncEvaluatedText: inout String?,
        escalated: inout ReasoningMonitorVerdict?
    ) async -> ReasoningMonitorVerdict {
        if policy.enabled {
            let ruleVerdict = tracker.evaluateIfNeeded(prompt: prompt, policy: policy)
            escalated = ReasoningMonitorStreamTracker.escalate(existing: escalated, candidate: ruleVerdict)
        }
        if let evaluator, asyncEvaluatedText != reasoning {
            let modelVerdict = await evaluator(reasoning, prompt)
            escalated = ReasoningMonitorStreamTracker.escalate(existing: escalated, candidate: modelVerdict)
            asyncEvaluatedText = reasoning
        }
        return escalated ?? ReasoningMonitorVerdict()
    }

    private func evaluateFinal(
        metadata: GenerationResponse,
        prompt: String,
        tracker: inout ReasoningMonitorStreamTracker,
        asyncEvaluatedText: inout String?,
        escalated: inout ReasoningMonitorVerdict?
    ) async -> ReasoningMonitorVerdict {
        if policy.enabled {
            let checked = tracker.finalize(metadata: metadata, prompt: prompt, policy: policy)
            if let ruleVerdict = checked.reasoningMonitor {
                escalated = ReasoningMonitorStreamTracker.escalate(existing: escalated, candidate: ruleVerdict)
            }
        }
        if let evaluator {
            if !tracker.reasoningText.isEmpty, asyncEvaluatedText != tracker.reasoningText {
                let trackedVerdict = await evaluator(tracker.reasoningText, prompt)
                escalated = ReasoningMonitorStreamTracker.escalate(existing: escalated, candidate: trackedVerdict)
                asyncEvaluatedText = tracker.reasoningText
            }
            if let metaReasoning = metadata.reasoningText,
               !metaReasoning.isEmpty,
               metaReasoning != tracker.reasoningText,
               asyncEvaluatedText != metaReasoning {
                let metaVerdict = await evaluator(metaReasoning, prompt)
                escalated = ReasoningMonitorStreamTracker.escalate(existing: escalated, candidate: metaVerdict)
                asyncEvaluatedText = metaReasoning
            } else if asyncEvaluatedText == nil {
                let fallback = metadata.reasoningText ?? tracker.reasoningText
                let modelVerdict = await evaluator(fallback, prompt)
                escalated = ReasoningMonitorStreamTracker.escalate(existing: escalated, candidate: modelVerdict)
                asyncEvaluatedText = fallback
            }
        }
        return escalated ?? ReasoningMonitorVerdict()
    }
}
