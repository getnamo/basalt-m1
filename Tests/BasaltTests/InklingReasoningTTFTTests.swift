import Foundation
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Inkling / Onyx reasoning-first TTFT invariance across token limits (#901)")
struct InklingReasoningTTFTTests {
    @Test("OnyxReasoningBox captures firstEmittedAt on the first reasoning chunk even when attached to a live emitter")
    func boxCapturesFirstEmittedTimestamp() {
        let box = OnyxReasoningBox()
        let t0 = ContinuousClock.now
        let t1 = t0.advanced(by: .milliseconds(40))
        let t2 = t0.advanced(by: .milliseconds(120))
        let emitted = box.attachInitialEmitter { _ in }
        #expect(!emitted)
        #expect(box.firstEmittedAt == nil)

        box.record(.none, at: t0)
        #expect(box.firstEmittedAt == nil)

        box.record(.reasoningChunk("step 1"), at: t1)
        #expect(box.firstEmittedAt == t1)

        box.record(.reasoningChunk(" step 2"), at: t2)
        #expect(box.firstEmittedAt == t1)
    }

    @Test("resolveTimeToFirstToken stays invariant between reasoning-only (-t 64) and reasoning-then-answer (-t 256) runs")
    func ttftInvariantAcrossTokenLimits() {
        let start = ContinuousClock.now
        let prefill = 0.211
        let firstReasoning = start.advanced(by: .milliseconds(35))
        let firstVisibleAfterThinking = start.advanced(by: .milliseconds(3_460))

        let ttft64 = MLXInferenceEngine.resolveTimeToFirstToken(
            startTime: start,
            firstChunkAt: nil,
            firstReasoningAt: firstReasoning,
            prefillSeconds: prefill
        )
        let ttft256 = MLXInferenceEngine.resolveTimeToFirstToken(
            startTime: start,
            firstChunkAt: firstVisibleAfterThinking,
            firstReasoningAt: firstReasoning,
            prefillSeconds: prefill
        )
        #expect(abs(ttft64 - ttft256) < 1e-9)
        #expect(abs(ttft256 - (prefill + 0.035)) < 1e-6)

        let bufferedBeforeStart = start.advanced(by: .milliseconds(-10))
        let ttftBuffered = MLXInferenceEngine.resolveTimeToFirstToken(
            startTime: start,
            firstChunkAt: firstVisibleAfterThinking,
            firstReasoningAt: bufferedBeforeStart,
            prefillSeconds: prefill
        )
        #expect(abs(ttftBuffered - prefill) < 1e-9)

        let plainText = MLXInferenceEngine.resolveTimeToFirstToken(
            startTime: start,
            firstChunkAt: start.advanced(by: .milliseconds(50)),
            firstReasoningAt: nil,
            prefillSeconds: prefill
        )
        #expect(abs(plainText - (prefill + 0.050)) < 1e-6)
    }
}
