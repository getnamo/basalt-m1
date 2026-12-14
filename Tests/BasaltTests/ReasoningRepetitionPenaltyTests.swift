import ArgumentParser
import Foundation
import Testing
import MLX
import MLXLMCommon
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltCLI

private struct PenaltyTestTokenizer: MLXLMCommon.Tokenizer {
    static let endOfTurn = 249
    static let open = 250
    static let close = 251
    static let markers = ["<think>": open, "</think>": close]
    static let names = Dictionary(uniqueKeysWithValues: markers.map { ($0.value, $0.key) })

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        var ids: [Int] = []
        var rest = Substring(text)
        while let first = rest.first {
            if let (marker, id) = Self.markers.first(where: { rest.hasPrefix($0.key) }) {
                ids.append(id)
                rest = rest.dropFirst(marker.count)
            } else {
                ids += String(first).unicodeScalars.map { Int($0.value) % Self.endOfTurn }
                rest = rest.dropFirst()
            }
        }
        return ids
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        tokenIds.map { Self.names[$0] ?? String(UnicodeScalar(UInt8($0))) }.joined()
    }

    func convertTokenToId(_ token: String) -> Int? { Self.markers[token] }
    func convertIdToToken(_ id: Int) -> String? { decode(tokenIds: [id], skipSpecialTokens: false) }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        messages.flatMap { encode(text: $0["content"] as? String ?? "", addSpecialTokens: false) }
            + [Self.endOfTurn, Self.open]
    }
}

private struct PenaltyTestInputProcessor: UserInputProcessor {
    var tokenizer = PenaltyTestTokenizer()

    func prepare(input: UserInput) throws -> LMInput {
        let messages = DefaultMessageGenerator().generate(from: input)
        let tokens = try tokenizer.applyChatTemplate(messages: messages, tools: nil, additionalContext: nil)
        return LMInput(tokens: MLXArray(tokens.map(Int32.init)))
    }
}

private struct ScriptedStreamLogitProcessor: LogitProcessor, Sendable {
    let prefix: [Int]
    private var step = 0

    init(prefix: [Int]) {
        self.prefix = prefix
    }

    mutating func prompt(_ prompt: MLXArray) {
        step = 0
    }

    func process(logits: MLXArray) -> MLXArray {
        guard step < prefix.count else { return logits }
        let target = prefix[step]
        let indexShape = Array(logits.shape.dropLast()) + [1]
        let indices = MLXArray.full(indexShape, values: MLXArray(Int32(target)), dtype: .int32)
        let masked = MLXArray.full(logits.shape, values: MLXArray.maskFill(for: logits.dtype), dtype: logits.dtype)
        let allowed = MLXArray.zeros(indexShape, dtype: logits.dtype)
        return putAlong(masked, indices, values: allowed, axis: -1)
    }

    mutating func didSample(token: MLXArray) {
        step += 1
    }
}

@Suite("IntraReasoningRepetitionPenalty value core (#923)")
struct IntraReasoningRepetitionPenaltyTests {
    @Test("Invalid or neutral penalty values stay disabled and leave logits bit-identical", arguments: [0.0, -1.0, 0.9, 1.0, 2.01, Double.nan, Double.infinity])
    func invalidPenaltiesStayDisabled(value: Double) {
        var penalty = IntraReasoningRepetitionPenalty(penalty: value, windowSize: 16)
        #expect(!penalty.isEnabled)
        penalty.record(10)
        #expect(penalty.trackedTokenCount == 0)
        let logits = MLXArray([Float](repeating: 2.0, count: 32)).reshaped(1, 32)
        #expect(arrayEqual(penalty.apply(to: logits), logits).item(Bool.self))
    }

    @Test("Multiplicative penalty divides positive logits, multiplies negative logits, preserves -inf, shapes and dtypes")
    func multiplicativePenaltyMathShapesAndDtypes() {
        var penalty = IntraReasoningRepetitionPenalty(penalty: 1.25, windowSize: 16, protectedTokenIds: [3])
        penalty.record(1)
        penalty.record(2)
        penalty.record(3)
        penalty.record(4)
        #expect(penalty.penalizedTokenIds(vocabSize: 8) == [1, 2, 4])

        let raw: [Float] = [2.0, 4.0, -4.0, 5.0, -Float.infinity, 1.0, 0.0, -1.0]
        let logits1D = MLXArray(raw)
        let out1D = penalty.apply(to: logits1D).asArray(Float.self)
        #expect(Swift.abs(out1D[0] - 2.0) < 1e-5)
        #expect(Swift.abs(out1D[1] - 3.2) < 1e-5)
        #expect(Swift.abs(out1D[2] - (-5.0)) < 1e-5)
        #expect(Swift.abs(out1D[3] - 5.0) < 1e-5)
        #expect(out1D[4] == -Float.infinity && !out1D[4].isNaN)

        let logits2D = MLXArray(raw + raw).reshaped(2, 8)
        let out2D = penalty.apply(to: logits2D)
        #expect(out2D.shape == [2, 8])
        #expect(Swift.abs(out2D[1, 1].item(Float.self) - 3.2) < 1e-5)
        #expect(Swift.abs(out2D[1, 2].item(Float.self) - (-5.0)) < 1e-5)

        let logitsBF16 = logits1D.reshaped(1, 8).asType(.bfloat16)
        let outBF16 = penalty.apply(to: logitsBF16)
        #expect(outBF16.dtype == .bfloat16)
        #expect(Swift.abs(outBF16[0, 1].asType(.float32).item(Float.self) - 3.2) < 0.05)

        let logitsFP16 = MLXArray([Float](raw.map { $0.isFinite ? $0 : -65504 })).reshaped(1, 8).asType(.float16)
        let outFP16 = penalty.apply(to: logitsFP16)
        #expect(outFP16.dtype == .float16)
        #expect(!isNaN(outFP16).any().item(Bool.self))
    }

    @Test("Sliding window eviction keeps multi-occurrence tokens penalized until their last copy leaves and reset clears state")
    func slidingWindowEvictionAndReset() {
        var penalty = IntraReasoningRepetitionPenalty(penalty: 1.2, windowSize: 3)
        penalty.record(10)
        penalty.record(20)
        penalty.record(10)
        #expect(penalty.trackedTokenCount == 3)
        #expect(penalty.penalizedTokenIds(vocabSize: 64) == [10, 20])

        penalty.record(30)
        #expect(penalty.penalizedTokenIds(vocabSize: 64) == [10, 20, 30])

        penalty.record(40)
        #expect(penalty.penalizedTokenIds(vocabSize: 64) == [10, 30, 40])

        penalty.record(50)
        #expect(penalty.penalizedTokenIds(vocabSize: 64) == [30, 40, 50])

        penalty.reset()
        #expect(penalty.trackedTokenCount == 0)
        #expect(penalty.uniqueTrackedTokenCount == 0)
        #expect(penalty.penalizedTokenIds(vocabSize: 64).isEmpty)
    }
}

@Suite("ReasoningLoopDetector dual-window, hysteresis, recovery and nudging (#923)")
struct ReasoningLoopDetectorRefinementTests {
    @Test("Recent tail window catches a sudden tight loop after a clean 350-token prefix much earlier than the 512-token full window")
    func recentWindowCatchesLateOnsetLoopEarly() throws {
        var detector = ReasoningLoopDetector(threshold: 0.25, minReasoningTokens: 128, windowSize: 512, ngramSize: 4, recentWindowSize: 128, confirmationTokens: 4)
        for token in 0 ..< 350 {
            detector.record(1000 + token)
        }
        #expect(detector.currentLoopRate == 0.0)
        #expect(!detector.shouldTransition)

        var triggerOffset: Int?
        for step in 0 ..< 120 {
            detector.record(step % 16)
            if detector.shouldTransition {
                triggerOffset = step + 1
                break
            }
        }
        let firedAt = try #require(triggerOffset)
        #expect(firedAt <= 70)
        #expect(detector.recentLoopRate >= 0.25)
        #expect(detector.currentLoopRate < 0.25)
    }

    @Test("Stale early repetition followed by productive fresh reasoning recovers without falsely triggering or nudging")
    func staleRepetitionRecoversCleanly() {
        var detector = ReasoningLoopDetector(threshold: 0.25, minReasoningTokens: 128, windowSize: 512, ngramSize: 4, recentWindowSize: 128, confirmationTokens: 4)
        for step in 0 ..< 80 {
            detector.record([1, 2, 3, 4][step % 4])
        }
        for token in 0 ..< 60 {
            detector.record(5000 + token)
        }
        #expect(detector.reasoningTokenCount == 140)
        #expect(detector.currentLoopRate >= 0.25)
        #expect(detector.trailingFreshTokens > ReasoningLoopDetector.defaultMaxTrailingFreshTokens)
        #expect(!detector.isActivelyLooping)
        #expect(!detector.shouldTransition)
        #expect(detector.nudgeProgress == 0.0)
    }

    @Test("Confirmation hysteresis rejects a brief 2-token threshold spike while catching a sustained loop")
    func confirmationHysteresisRejectsBriefSpike() {
        var detector = ReasoningLoopDetector(threshold: 0.20, minReasoningTokens: 16, windowSize: 32, ngramSize: 4, recentWindowSize: 32, confirmationTokens: 4)
        for token in 0 ..< 16 {
            detector.record(100 + token)
        }
        for token in [100, 101, 102, 103, 104, 105, 106, 107] {
            detector.record(token)
        }
        #expect(detector.effectiveLoopRate >= 0.20)
        #expect(detector.consecutiveAboveThreshold < 4)
        #expect(!detector.shouldTransition)

        for token in [200, 201, 202, 203, 204] {
            detector.record(token)
        }
        #expect(!detector.shouldTransition)

        for step in 0 ..< 24 {
            detector.record([10, 20, 30, 40][step % 4])
        }
        #expect(detector.shouldTransition)
    }

    @Test("Productive 260-token math/code reasoning with natural keyword reuse never triggers or nudges")
    func productiveMathCodeStreamNeverTriggers() {
        var detector = ReasoningLoopDetector(threshold: 0.20)
        var token = 100
        for step in 0 ..< 260 {
            let value = (step % 13 == 0) ? 42 : ((step % 17 == 0) ? 43 : token)
            token += 1
            detector.record(value)
            #expect(!detector.shouldTransition)
            #expect(detector.nudgeProgress == 0.0)
        }
        #expect(detector.currentLoopRate < 0.05)
    }

    @Test("nudgeProgress stays zero during warmup, ramps smoothly between 0.5x and 1.0x threshold, and resets cleanly")
    func nudgeProgressRampAndReset() {
        var detector = ReasoningLoopDetector(threshold: 0.40, minReasoningTokens: 20, windowSize: 40, ngramSize: 4, recentWindowSize: 40, confirmationTokens: 4)
        for step in 0 ..< 19 {
            detector.record(step < 10 ? (100 + step) : [1, 2, 3, 4][step % 4])
            #expect(detector.nudgeProgress == 0.0)
        }
        var sawPartialNudge = false
        for step in 0 ..< 16 {
            detector.record([1, 2, 3, 4][step % 4])
            let progress = detector.nudgeProgress
            if progress > 0 && progress < 1.0 { sawPartialNudge = true }
        }
        #expect(sawPartialNudge)
        detector.reset()
        #expect(detector.nudgeProgress == 0.0)
        #expect(detector.consecutiveAboveThreshold == 0)
        #expect(detector.trailingFreshTokens == 0)
    }
}

@Suite("Intra-reasoning penalty boundary reset, closing nudge and TinyModel integration (#923)", .serialized)
struct ReasoningRepetitionIntegrationTests {
    @Test("Intra-reasoning penalty dampens tokens inside <think>, protects </think>, and leaves the very first answer token bit-exact untouched")
    func boundaryResetLeavesFirstAnswerTokenUntouched() {
        let detector = ReasoningLoopDetector(threshold: 0.0)
        let penalty = IntraReasoningRepetitionPenalty(penalty: 1.2, windowSize: 64, protectedTokenIds: [250, 251])
        let spec = ReasoningLoopTransitionProcessor.Spec(
            detector: detector,
            transitionTokenIds: [],
            startTokenIds: [250],
            endTokenSequences: [[251]],
            startsInReasoning: false
        ).withDampening(repetitionPenalty: penalty, closingNudgeMaxBias: 0)
        var processor = ReasoningLoopTransitionProcessor(spec)
        let logits = MLXArray([Float](repeating: 2.0, count: 256)).reshaped(1, 256)

        processor.didSample(token: MLXArray(Int32(10)))
        #expect(processor.phase == .awaitingStart)
        #expect(arrayEqual(processor.process(logits: logits), logits).item(Bool.self))

        processor.didSample(token: MLXArray(Int32(250)))
        #expect(processor.phase == .observingReasoning)
        processor.didSample(token: MLXArray(Int32(42)))
        processor.didSample(token: MLXArray(Int32(43)))
        let inside = processor.process(logits: logits)
        #expect(Swift.abs(inside[0, 42].item(Float.self) - (2.0 / 1.2)) < 1e-4)
        #expect(Swift.abs(inside[0, 43].item(Float.self) - (2.0 / 1.2)) < 1e-4)
        #expect(Swift.abs(inside[0, 251].item(Float.self) - 2.0) < 1e-5)
        #expect(Swift.abs(inside[0, 10].item(Float.self) - 2.0) < 1e-5)

        processor.didSample(token: MLXArray(Int32(251)))
        #expect(processor.phase == .finished)
        #expect(processor.repetitionPenalty.trackedTokenCount == 0)
        let firstAnswer = processor.process(logits: logits)
        #expect(arrayEqual(firstAnswer, logits).item(Bool.self))

        processor.didSample(token: MLXArray(Int32(42)))
        #expect(arrayEqual(processor.process(logits: logits), logits).item(Bool.self))
    }

    @Test("Soft closing nudge boosts only the single-token closer approaching threshold, preserves -inf masks, and disarms after </think>")
    func closingNudgeBoostsOnlyCloserAndPreservesMasks() {
        let detector = ReasoningLoopDetector(threshold: 0.40, minReasoningTokens: 16, windowSize: 32, ngramSize: 4, recentWindowSize: 32, confirmationTokens: 4)
        let spec = ReasoningLoopTransitionProcessor.Spec(
            detector: detector,
            transitionTokenIds: [100, 251],
            startTokenIds: [250],
            endTokenSequences: [[251]],
            startsInReasoning: true
        ).withDampening(repetitionPenalty: .disabled, closingNudgeMaxBias: 3.0)
        var processor = ReasoningLoopTransitionProcessor(spec)
        let base = MLXArray([Float](repeating: 1.0, count: 256)).reshaped(1, 256)

        for token in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6, 7, 8, 9] {
            processor.didSample(token: MLXArray(Int32(token)))
        }
        #expect(processor.phase == .observingReasoning)
        let progress = processor.detector.nudgeProgress
        #expect(progress > 0 && progress < 1.0)

        let nudged = processor.process(logits: base)
        let expectedCloser = 1.0 + 3.0 * Float(progress)
        #expect(Swift.abs(nudged[0, 251].item(Float.self) - expectedCloser) < 1e-4)
        #expect(Swift.abs(nudged[0, 50].item(Float.self) - 1.0) < 1e-5)

        var maskedValues = [Float](repeating: 1.0, count: 256)
        maskedValues[251] = -Float.infinity
        let masked = MLXArray(maskedValues).reshaped(1, 256)
        let nudgedMasked = processor.process(logits: masked)
        #expect(nudgedMasked[0, 251].item(Float.self) == -Float.infinity)

        processor.didSample(token: MLXArray(Int32(251)))
        processor.didSample(token: MLXArray(Int32(99)))
        #expect(processor.phase == .finished)
        #expect(arrayEqual(processor.process(logits: base), base).item(Bool.self))
    }

    @Test("Forced loop transition clears intra-reasoning penalty so transition and answer tokens stay untouched and copy isolates state")
    func forcedTransitionClearsPenaltyAndCopyIsolates() {
        let detector = ReasoningLoopDetector(threshold: 0.25, minReasoningTokens: 12, windowSize: 32, ngramSize: 4, recentWindowSize: 32, confirmationTokens: 4)
        let penalty = IntraReasoningRepetitionPenalty(penalty: 1.25, windowSize: 32, protectedTokenIds: [250, 251])
        let spec = ReasoningLoopTransitionProcessor.Spec(
            detector: detector,
            transitionTokenIds: [100, 251],
            startTokenIds: [250],
            endTokenSequences: [[251]],
            startsInReasoning: true
        ).withDampening(repetitionPenalty: penalty, closingNudgeMaxBias: 2.0)
        let original = ReasoningLoopTransitionProcessor(spec)
        var branch = original.copy()

        for step in 0 ..< 12 {
            branch.didSample(token: MLXArray(Int32([10, 20, 30, 40][step % 4])))
        }
        #expect(branch.phase == .forcing(index: 0))
        #expect(branch.repetitionPenalty.trackedTokenCount == 0)
        #expect(original.phase == .observingReasoning)
        #expect(original.repetitionPenalty.trackedTokenCount == 0)

        let logits = MLXArray([Float](repeating: 1.0, count: 256)).reshaped(1, 256)
        #expect(argMax(branch.process(logits: logits), axis: -1).item(Int.self) == 100)
        branch.didSample(token: MLXArray(Int32(100)))
        #expect(argMax(branch.process(logits: logits), axis: -1).item(Int.self) == 251)
        branch.didSample(token: MLXArray(Int32(251)))
        #expect(branch.phase == .finished)
        #expect(arrayEqual(branch.process(logits: logits), logits).item(Bool.self))
    }

    @Test("GenerationRequest and ServeCommand validate --experimental-reasoning-repetition-penalty in (1, 2] and wire to EngineConfiguration")
    func validationCLIAndEngineConfiguration() async throws {
        var valid = GenerationRequest(prompt: "hi", maxTokens: 64)
        valid.reasoningRepetitionPenalty = 1.1
        #expect(try valid.validated().reasoningRepetitionPenalty == 1.1)

        valid.reasoningRepetitionPenalty = 2.0
        #expect(try valid.validated().reasoningRepetitionPenalty == 2.0)

        for bad in [0.0, -0.5, 1.0, 2.05, Double.nan, Double.infinity] {
            var invalid = GenerationRequest(prompt: "hi", maxTokens: 64)
            invalid.reasoningRepetitionPenalty = bad
            #expect(throws: BasaltError.self) { try invalid.validated() }
        }

        let encoded = try JSONEncoder().encode(valid)
        let decoded = try JSONDecoder().decode(GenerationRequest.self, from: encoded)
        #expect(decoded.reasoningRepetitionPenalty == 2.0)

        let enabled = try ServeCommand.parse(["--experimental-reasoning-repetition-penalty", "1.12"])
        #expect(enabled.experimental.reasoningRepetitionPenalty == 1.12)
        let engine = try enabled.makeEngine()
        #expect(await engine.configuration.reasoningRepetitionPenalty == 1.12)
        #expect(await engine.penalizes(GenerationRequest(prompt: "hi", maxTokens: 32)))

        let plainEngine = MLXInferenceEngine(.standard)
        #expect(await !plainEngine.penalizes(GenerationRequest(prompt: "hi", maxTokens: 32)))
        var reqWithPenalty = GenerationRequest(prompt: "hi", maxTokens: 32)
        reqWithPenalty.reasoningRepetitionPenalty = 1.08
        #expect(await plainEngine.penalizes(reqWithPenalty))

        for bad in ["0", "1", "1.0", "-1.1", "2.1"] {
            #expect(throws: (any Error).self) { try ServeCommand.parse(["--experimental-reasoning-repetition-penalty", bad]) }
        }
    }

    @Test("applyingReasoningLoopControls attaches penalty-only without ThinkingReopenGuard and combined mode with ThinkingReopenGuard")
    func applyingReasoningLoopControlsModes() throws {
        let tokenizer = PenaltyTestTokenizer()
        let base = GenerationComponents()

        let penaltyOnly = MLXInferenceEngine.applyingReasoningLoopControls(
            ReasoningLoopSettings(threshold: nil, repetitionPenalty: 1.1),
            to: base, reasoning: QwenReasoningProtocol.tagged, tokenizer: tokenizer, profile: QwenProfile()
        )
        let onlyProcessor = try #require(penaltyOnly.logitProcessorFactory?() as? ReasoningLoopTransitionProcessor)
        #expect(onlyProcessor.repetitionPenalty.isEnabled)
        #expect(onlyProcessor.transitionTokenIds.isEmpty)
        #expect(onlyProcessor.closingNudgeMaxBias == 0)

        let combined = MLXInferenceEngine.applyingReasoningLoopControls(
            ReasoningLoopSettings(threshold: 0.25, repetitionPenalty: 1.1),
            to: base, reasoning: QwenReasoningProtocol.tagged, tokenizer: tokenizer, profile: QwenProfile()
        )
        let chain = try #require(combined.logitProcessorFactory?() as? LogitProcessorChain)
        #expect(chain.stages.count == 2)
        guard case .reasoningLoop(let combinedProcessor) = chain.stages[0],
              case .other(let reopen) = chain.stages[1],
              reopen is ThinkingReopenGuard else {
            Issue.record("Expected [reasoningLoop, ThinkingReopenGuard] for combined mode")
            return
        }
        #expect(combinedProcessor.repetitionPenalty.isEnabled)
        #expect(!combinedProcessor.transitionTokenIds.isEmpty)
        #expect(combinedProcessor.closingNudgeMaxBias == ReasoningLoopTransitionProcessor.defaultClosingNudgeMaxBias)
    }
}

extension ReasoningRepetitionIntegrationTests {
    @Test("TinyModel qwen35 with intra-reasoning penalty matches baseline bit-for-bit after </think> and ignores penalty when thinking is off")
    func tinyQwen35PostThinkParityAndDisabledThinking() async throws {
        let model = try TinyModel.make(.qwen35)
        let tokenizer = PenaltyTestTokenizer()
        let promptTokens = tokenizer.encode(text: "Compute 2+2", addSpecialTokens: false)
            + [PenaltyTestTokenizer.endOfTurn, PenaltyTestTokenizer.open]
        let scriptedThinking = [65, 66, 67, 68, 65, 66, 67, 68, PenaltyTestTokenizer.close]
        let answerTail = 12
        let total = scriptedThinking.count + answerTail

        let baselineComponents = GenerationComponents(logitProcessorFactory: {
            ScriptedStreamLogitProcessor(prefix: scriptedThinking)
        })
        let penalizedSpec = try #require(ReasoningLoopTransitionProcessor.makeSpec(
            detector: ReasoningLoopDetector(threshold: 0),
            reasoning: QwenReasoningProtocol.tagged,
            transition: nil,
            tokenizer: tokenizer,
            repetitionPenalty: 1.35
        ))
        let penalizedComponents = GenerationComponents(logitProcessorFactory: {
            var chain = LogitProcessorChain(capacity: 2)
            chain.append(ScriptedStreamLogitProcessor(prefix: scriptedThinking))
            chain.appendStage(.reasoningLoop(ReasoningLoopTransitionProcessor(penalizedSpec)))
            return chain
        })

        let baselineTokens = Array(try TokenIterator(
            input: LMInput(tokens: MLXArray(promptTokens.map(Int32.init))),
            model: model,
            parameters: GenerateParameters(maxTokens: total, temperature: 0),
            components: baselineComponents
        ))
        let penalizedTokens = Array(try TokenIterator(
            input: LMInput(tokens: MLXArray(promptTokens.map(Int32.init))),
            model: model,
            parameters: GenerateParameters(maxTokens: total, temperature: 0),
            components: penalizedComponents
        ))
        #expect(baselineTokens == penalizedTokens)

        let engine = MLXInferenceEngine(EngineConfiguration(promptCacheBytes: 1 << 24))
        await engine.attach(ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: "tiny-qwen35-rep", reasoningConfig: QwenReasoningProtocol.tagged),
            model: model,
            processor: PenaltyTestInputProcessor(tokenizer: tokenizer),
            tokenizer: tokenizer
        )), profile: QwenProfile())

        let disabledPenalized = try await engine.generate(request: GenerationRequest(prompt: "Count", maxTokens: 32, temperature: 0).with {
            $0.reasoningEffort = "none"
            $0.reasoningRepetitionPenalty = 1.25
        })
        let disabledPlain = try await engine.generate(request: GenerationRequest(prompt: "Count", maxTokens: 32, temperature: 0).with {
            $0.reasoningEffort = "none"
            $0.reasoningRepetitionPenalty = nil
        })
        #expect(disabledPenalized.generatedText == disabledPlain.generatedText)
    }

    @Test("Threshold-only closing nudge disarms on token 0 of the final answer immediately after </think>")
    func thresholdOnlyClosingNudgeDisarmsImmediatelyOnAnswerTokenZero() {
        let detector = ReasoningLoopDetector(threshold: 0.40, minReasoningTokens: 16, windowSize: 32, ngramSize: 4, recentWindowSize: 32, confirmationTokens: 4)
        let spec = ReasoningLoopTransitionProcessor.Spec(
            detector: detector,
            transitionTokenIds: [100, 251],
            startTokenIds: [250],
            endTokenSequences: [[251]],
            startsInReasoning: true
        ).withDampening(repetitionPenalty: .disabled, closingNudgeMaxBias: 3.0)
        let base = MLXArray([Float](repeating: 1.0, count: 256)).reshaped(1, 256)

        var activeNudge = ReasoningLoopTransitionProcessor(spec)
        for token in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6, 7, 8, 9] {
            activeNudge.didSample(token: MLXArray(Int32(token)))
        }
        #expect(activeNudge.phase == .observingReasoning)
        #expect(activeNudge.detector.nudgeProgress > 0)
        #expect(!arrayEqual(activeNudge.process(logits: base), base).item(Bool.self))

        activeNudge.didSample(token: MLXArray(Int32(251)))
        #expect(activeNudge.phase == .finished)
        #expect(arrayEqual(activeNudge.process(logits: base), base).item(Bool.self))

        var boundaryOnset = ReasoningLoopTransitionProcessor(spec)
        for token in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6] {
            boundaryOnset.didSample(token: MLXArray(Int32(token)))
        }
        #expect(boundaryOnset.phase == .observingReasoning)
        #expect(boundaryOnset.detector.nudgeProgress == 0.0)

        boundaryOnset.didSample(token: MLXArray(Int32(251)))
        #expect(boundaryOnset.phase == .finished)
        #expect(arrayEqual(boundaryOnset.process(logits: base), base).item(Bool.self))
    }

    @Test("Multi-closer matches shorter closing sequence after prefix of longer closer during decode and prompt scanning")
    func multiCloserMatchesShorterSequenceAfterLongerPrefix() {
        let detector = ReasoningLoopDetector(threshold: 0.0)
        let penalty = IntraReasoningRepetitionPenalty(penalty: 1.25, windowSize: 32, protectedTokenIds: [250, 10, 20, 251])
        let spec = ReasoningLoopTransitionProcessor.Spec(
            detector: detector,
            transitionTokenIds: [],
            startTokenIds: [250],
            endTokenSequences: [[10, 20], [251]],
            startsInReasoning: false
        ).withDampening(repetitionPenalty: penalty, closingNudgeMaxBias: 0)
        let logits = MLXArray([Float](repeating: 2.0, count: 256)).reshaped(1, 256)

        var decodeProcessor = ReasoningLoopTransitionProcessor(spec)
        decodeProcessor.didSample(token: MLXArray(Int32(250)))
        decodeProcessor.didSample(token: MLXArray(Int32(42)))
        decodeProcessor.didSample(token: MLXArray(Int32(10)))
        #expect(decodeProcessor.phase == .observingReasoning)
        #expect(decodeProcessor.repetitionPenalty.trackedTokenCount == 1)

        decodeProcessor.didSample(token: MLXArray(Int32(251)))
        #expect(decodeProcessor.phase == .finished)
        #expect(decodeProcessor.repetitionPenalty.trackedTokenCount == 0)
        #expect(arrayEqual(decodeProcessor.process(logits: logits), logits).item(Bool.self))

        var promptProcessor = ReasoningLoopTransitionProcessor(spec)
        promptProcessor.didSample(token: MLXArray(Int32(250)))
        promptProcessor.didSample(token: MLXArray(Int32(42)))
        #expect(promptProcessor.repetitionPenalty.trackedTokenCount == 1)

        promptProcessor.prompt(MLXArray([Int32(250), 42, 10, 251]))
        #expect(promptProcessor.phase == .awaitingStart)
        #expect(promptProcessor.repetitionPenalty.trackedTokenCount == 0)
        #expect(arrayEqual(promptProcessor.process(logits: logits), logits).item(Bool.self))

        promptProcessor.didSample(token: MLXArray(Int32(42)))
        #expect(promptProcessor.phase == .awaitingStart)
        #expect(promptProcessor.repetitionPenalty.trackedTokenCount == 0)
        #expect(arrayEqual(promptProcessor.process(logits: logits), logits).item(Bool.self))
    }
}
