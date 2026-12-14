import Foundation
import Testing
import MLXLMCommon
@testable import BasaltCore
@testable import BasaltInference

@Suite("max_tokens bounds the answer, thinking has its own budget (#908)")
struct ThinkingAnswerBudgetTests {
    typealias Setup = GenerationRelay.Setup

    static func reserved(answer: Int, budget: Int? = nil) -> GenerationRequest {
        GenerationRequest(prompt: "p", maxTokens: answer).with { $0.thinkingBudget = budget }.reservingThinking()
    }

    @Test("Reserving adds the thinking budget and the transition headroom on top of the answer limit, once, and only while thinking is on")
    func reservation() {
        let plain = Self.reserved(answer: 64)
        #expect(plain.answerTokenLimit == 64)
        #expect(plain.maxTokens == 64 + GenerationRequest.defaultThinkingBudget + GenerationRequest.thinkingTransitionHeadroom)
        #expect(plain.effectiveThinkingBudget == GenerationRequest.defaultThinkingBudget)
        #expect(plain.reservingThinking().maxTokens == plain.maxTokens)
        #expect(plain.clientTokenLimit == 64 && GenerationRequest(prompt: "p", maxTokens: 50).clientTokenLimit == 50 && GenerationRequest(prompt: "p").clientTokenLimit == nil)

        let budgeted = Self.reserved(answer: 64, budget: 512)
        #expect(budgeted.maxTokens == 64 + 512 + 64 && budgeted.effectiveThinkingBudget == 512)
        #expect(budgeted.withMaxTokens(300).effectiveThinkingBudget == 300 - 64 - 64)
        #expect(budgeted.withMaxTokens(100).effectiveThinkingBudget == 0)
        #expect((try? Self.reserved(answer: 1, budget: 0).validated()) != nil)

        let legacy = GenerationRequest(prompt: "p", maxTokens: 64).with { $0.thinkingBudget = 7 }
        #expect(legacy.answerTokenLimit == nil && legacy.effectiveThinkingBudget == 7)
        let off = GenerationRequest(prompt: "p", maxTokens: 64).with { $0.enableThinking = false }.reservingThinking()
        #expect(off.answerTokenLimit == 64 && off.maxTokens == plain.maxTokens)
        #expect(GenerationRequest(prompt: "p").reservingThinking().answerTokenLimit == nil)
        #expect(GenerationRequest(prompt: "p", maxTokens: 0).reservingThinking().maxTokens == 0)
    }

    @Test("Answer tokens are counted only after the reasoning frame closes, and the stream stops with length at the answer limit")
    func answerTokensCountAfterTheFrameCloses() {
        let run = GenerationRelayTests.run(
            Setup(request: Self.reserved(answer: 2), startsThinking: true),
            [.chunk("a"), .chunk("b"), .chunk("c"), .chunk("</think>"), .chunk("X"), .chunk("Y"), .chunk("Z")])
        #expect(run.steps == 6)
        #expect(run.transcript == ["reasoning: abc", "text: XY"])
        #expect(run.relay.answerTokenCount == 2)
        #expect(run.metadata.finishReason == .length)
        #expect(run.metadata.completionTokens == 6)
        #expect(!run.relay.reasoningTruncated)
    }

    @Test("A thinking_budget near Int.max or below zero does not overflow the reservation: the total is clamped to the token maximum, and validation still refuses the negative budget")
    func reservationDoesNotOverflow() {
        let huge = Self.reserved(answer: 64, budget: Int.max)
        #expect(huge.maxTokens == GenerationRequest.maximumTokens && huge.answerTokenLimit == 64)
        let negative = Self.reserved(answer: 64, budget: Int.min)
        #expect(negative.maxTokens == 64 + GenerationRequest.thinkingTransitionHeadroom)
        #expect(negative.thinkingBudget == Int.min)
        #expect((try? negative.validated()) == nil)
    }

    @Test("At the max_tokens maximum the thinking budget comes out of the answer share, which keeps at least half the maximum, so the forced close never fires at token 0 (#951)")
    func reservationAtTheMaximumKeepsTheBudget() {
        let cap = GenerationRequest.maximumTokens, headroom = GenerationRequest.thinkingTransitionHeadroom
        let budgeted = Self.reserved(answer: cap, budget: 1024)
        #expect(budgeted.maxTokens == cap && budgeted.answerTokenLimit == cap - 1024 - headroom)
        #expect(budgeted.effectiveThinkingBudget == 1024)
        let unbudgeted = Self.reserved(answer: cap)
        #expect(unbudgeted.effectiveThinkingBudget == GenerationRequest.defaultThinkingBudget)
        let nearCap = Self.reserved(answer: cap - 100, budget: 4096)
        #expect(nearCap.answerTokenLimit == cap - 4096 - headroom && nearCap.effectiveThinkingBudget == 4096)
        let whole = Self.reserved(answer: cap, budget: cap)
        #expect(whole.maxTokens == cap && whole.answerTokenLimit == cap / 2)
        #expect(whole.effectiveThinkingBudget == cap - cap / 2 - headroom)
        let off = GenerationRequest(prompt: "p", maxTokens: cap).with { $0.thinkingBudget = 1024; $0.enableThinking = false }.reservingThinking()
        #expect(off.answerTokenLimit == cap && off.maxTokens == cap)
        #expect((try? budgeted.validated()) != nil)
    }

    @Test("Tokens that show no text do not count against the answer limit: a forced tool call's arguments and tool-call text held by the scanner run past a short max_tokens")
    func toolCallTokensAreNotAnswerTokens() {
        let forced = GenerationRelayTests.run(
            Setup(request: Self.reserved(answer: 2), forcedTool: "lookup"),
            [.chunk("{\"a\":"), .chunk(" 1,"), .chunk(" \"b\":"), .chunk(" 2}")])
        #expect(forced.steps == 4)
        #expect(forced.relay.answerTokenCount == 0)

        let scanned = GenerationRelayTests.run(
            Setup(request: Self.reserved(answer: 2), scansToolCallText: true),
            [.chunk("<TOOLCALL>"), .chunk("[{\"name\": \"lookup\","), .chunk(" \"arguments\":"), .chunk(" {}}]"), .chunk("</TOOLCALL>")])
        #expect(scanned.steps == 5)
        #expect(scanned.relay.answerTokenCount == 0)
    }

    @Test("A request that turns thinking off still keeps its answer when the model thinks anyway (Inkling 2 ignores reasoning_effort none): the reasoning does not count against max_tokens")
    func disabledThinkingStillReservesForAModelThatThinks() {
        let request = GenerationRequest(prompt: "p", maxTokens: 2).with { $0.reasoningEffort = "none" }.reservingThinking()
        let run = GenerationRelayTests.run(
            Setup(request: request, startsThinking: true),
            [.chunk("a"), .chunk("b"), .chunk("c"), .chunk("d"), .chunk("</think>"), .chunk("X"), .chunk("Y"), .chunk("Z")])
        #expect(run.transcript == ["reasoning: abcd", "text: XY"])
        #expect(run.relay.answerTokenCount == 2 && run.metadata.finishReason == .length)
    }

    @Test("A request without an answer limit keeps max_tokens as the bound of thinking and answer together")
    func legacyRequestsAreNotBoundByAnswerTokens() {
        let run = GenerationRelayTests.run(
            Setup(request: GenerationRequest(prompt: "p", maxTokens: 50), startsThinking: true),
            [.chunk("a"), .chunk("</think>"), .chunk("X"), .chunk("Y"), .chunk("Z")])
        #expect(run.steps == 5)
        #expect(run.transcript == ["reasoning: a", "text: XYZ"])
        #expect(run.metadata.finishReason == .stop)
    }

    @Test("A frame closed by the budget transition answers and sets the truncation signal; a frame the model closed does not")
    func forcedCloseSetsTheSignal() {
        let setup = Setup(request: Self.reserved(answer: 8, budget: 2), startsThinking: true, budgetClosing: ThinkingModel.transition)
        let forced = GenerationRelayTests.run(
            setup, [.chunk("step"), .chunk(" one"), .chunk(ThinkingModel.transition), .chunk("</think>"), .chunk("\n\n"), .chunk("42")])
        #expect(forced.relay.reasoningTruncated)
        #expect(forced.transcript.last == "text: 42")
        #expect(forced.metadata.finishReason == .stop)

        let natural = GenerationRelayTests.run(setup, [.chunk("step"), .chunk(" one"), .chunk("</think>"), .chunk("42")])
        #expect(!natural.relay.reasoningTruncated)
        #expect(natural.transcript == ["reasoning: step one", "text: 42"])
    }

    @Test("A frame that never closes stops at the overall ceiling with length and the truncation signal")
    func unclosedFrameStopsAtTheCeiling() throws {
        let request = Self.reserved(answer: 2, budget: 1)
        let ceiling = try #require(request.maxTokens)
        let info = GenerateCompletionInfo(promptTokenCount: 6, generationTokenCount: ceiling, promptTime: 0.1, generationTime: 0.5)
        let run = GenerationRelayTests.run(Setup(request: request, startsThinking: true), [.chunk("plan"), .chunk(" more"), .info(info)])
        #expect(run.transcript == ["reasoning: plan more"])
        #expect(run.metadata.finishReason == .length)
        #expect(run.relay.answerTokenCount == 0)
        #expect(run.relay.reasoningTruncated)
    }

    @Test("An Inkling-style frame cut off at the limit counts as a truncated turn in budget_truncation_rate; one followed by an answer does not")
    func inklingFrameReachesTheTruncationCounter() {
        let info = GenerateCompletionInfo(promptTokenCount: 6, generationTokenCount: 4, promptTime: 0.1, generationTime: 0.5)
        let request = GenerationRequest(prompt: "p", maxTokens: 4)
        let turn = { (script: [Generation]) -> ReasoningTurnRecord? in
            let box = OnyxReasoningBox()
            box.record(.reasoningChunk("pondering"))
            let run = GenerationRelayTests.run(Setup(request: request, onyxReasoning: box), script)
            #expect(run.relay.reasoningText == "pondering")
            return MLXInferenceEngine.buildReasoningTurn(relay: run.relay, thinkingIDs: [1, 2, 3, 4], tokenTelemetry: nil)
        }
        let cut = turn([.info(info)])
        #expect(cut?.hitTokenBudgetBeforeClose == true)
        let answered = turn([.chunk("ok"), .info(info)])
        #expect(answered?.hitTokenBudgetBeforeClose == false)

        var reducer = ThinkingTelemetryReducer(windowCapacity: 4)
        for record in [cut, answered].compactMap({ $0 }) { reducer.record(record) }
        let reducerSnapshot = reducer.snapshot()
        #expect(reducerSnapshot.sampleCount == 2)
        #expect(Swift.abs(reducerSnapshot.budgetTruncationRate - 0.5) < 1e-12)
    }

    @Test("Effective maxTokens drops the thinking reservation when the loaded model will not think, preventing spurious context-overflow warnings at 128K (#672)")
    func effectiveParametersNarrowsWhenThinkingIsOff() {
        let off = GenerationRequest(prompt: "p", maxTokens: 64).with { $0.enableThinking = false }.reservingThinking()
        let on = Self.reserved(answer: 64)
        let inflated = GenerateParameters(maxTokens: on.maxTokens)
        let cases: [(GenerationRequest, Bool, ReasoningPolicy, ReasoningConfig?, Bool, Int?)] = [
            (off, false, .disabled, MLXInferenceEngine.reasoningProtocol(for: BailingHybridProfile()), false, 64),
            (on, true, .modelDefault, MLXInferenceEngine.reasoningProtocol(for: BailingHybridProfile()), false, inflated.maxTokens),
            (on, false, .modelDefault, MLXInferenceEngine.reasoningProtocol(for: GemmaProfile()), false, 64),
            (on, false, .effort("high"), MLXInferenceEngine.reasoningProtocol(for: GemmaProfile()), false, inflated.maxTokens),
            (off, false, .effort("none"), MLXInferenceEngine.reasoningProtocol(for: InklingProfile()), true, 64),
            (off, false, .effort("none"), MLXInferenceEngine.reasoningProtocol(for: InklingProfile()), false, inflated.maxTokens),
            (off, false, .disabled, MLXInferenceEngine.reasoningProtocol(for: MistralProfile()), false, inflated.maxTokens),
            (on, false, .modelDefault, nil, false, 64),
        ]
        for (req, ends, policy, reasoning, suppressed, expected) in cases {
            let effective = MLXInferenceEngine.effectiveParameters(
                inflated, request: req, endsWithThinking: ends, policy: policy, reasoning: reasoning, suppressedFromStart: suppressed)
            #expect(effective.maxTokens == expected)
        }
        let rope = ModelRoPEStatus(factor: nil, nativeContext: 131_072, effectiveContext: 131_072)
        #expect(rope.contextOverflowWarning(promptTokens: 129_586, maxTokens: 64) == nil)
        #expect(rope.contextOverflowWarning(promptTokens: 129_586, maxTokens: inflated.maxTokens ?? 0) != nil)
    }
}

@Suite("Answer limit after a budget-closed frame on a tiny random model (#908)", .serialized)
struct ThinkingAnswerBudgetEngineTests {
    @Test("The budget closes the frame, the answer follows within its own limit, and the turn is marked truncated")
    func budgetClosesTheFrameAndTheAnswerKeepsItsLimit() async throws {
        let engine = try await ThinkingModel.engine()
        let answerLimit = 10
        let request = ThinkingModel.request(budget: 70, maxTokens: answerLimit).reservingThinking()
        let result = try await engine.generate(request: request)

        #expect(result.reasoningText?.hasSuffix(ThinkingModel.transition) == true)
        #expect(!result.generatedText.isEmpty)
        #expect(scalars(result.generatedText).count <= answerLimit)
        #expect(result.completionTokens > answerLimit)
        #expect(result.reasoningTurn?.hitTokenBudgetBeforeClose == true)
    }
}
