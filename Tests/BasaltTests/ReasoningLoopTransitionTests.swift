import ArgumentParser
import Foundation
import Testing
import MLX
import MLXLMCommon
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltCLI

private struct LoopTestTokenizer: MLXLMCommon.Tokenizer {
    static let endOfTurn = 249
    static let open = 250
    static let close = 251
    static let channel = 252
    static let channelEnd = 253
    static let markers = ["<think>": open, "</think>": close, "<|channel>": channel, "<channel|>": channelEnd]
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

private struct LoopTestInputProcessor: UserInputProcessor {
    var tokenizer = LoopTestTokenizer()

    func prepare(input: UserInput) throws -> LMInput {
        let messages = DefaultMessageGenerator().generate(from: input)
        let tokens = try tokenizer.applyChatTemplate(messages: messages, tools: nil, additionalContext: nil)
        return LMInput(tokens: MLXArray(tokens.map(Int32.init)))
    }
}

private struct LoopInducingLogitProcessor: LogitProcessor, Sendable {
    let cycle: [Int]
    let stopOnToken: Int
    private var step = 0
    private var stopped = false

    init(cycle: [Int], stopOnToken: Int) {
        self.cycle = cycle
        self.stopOnToken = stopOnToken
    }

    mutating func prompt(_ prompt: MLXArray) {
        step = 0
        stopped = false
    }

    func process(logits: MLXArray) -> MLXArray {
        guard !stopped, !cycle.isEmpty else { return logits }
        let target = cycle[step % cycle.count]
        let indexShape = Array(logits.shape.dropLast()) + [1]
        let indices = MLXArray.full(indexShape, values: MLXArray(Int32(target)), dtype: .int32)
        let masked = MLXArray.full(logits.shape, values: MLXArray.maskFill(for: logits.dtype), dtype: logits.dtype)
        let allowed = MLXArray.zeros(indexShape, dtype: logits.dtype)
        return putAlong(masked, indices, values: allowed, axis: -1)
    }

    mutating func didSample(token: MLXArray) {
        guard !stopped, token.size == 1 else { return }
        if token.item(Int.self) == stopOnToken {
            stopped = true
        } else {
            step += 1
        }
    }
}

@Suite("ReasoningLoopDetector value core (#923)")
struct ReasoningLoopDetectorTests {
    @Test("Unique reasoning tokens produce zero loop rate and never trigger a transition")
    func uniqueTokensNeverTrigger() {
        var detector = ReasoningLoopDetector(threshold: 0.25, minReasoningTokens: 16, windowSize: 64, ngramSize: 4)
        for token in 0 ..< 100 {
            detector.record(token)
        }
        #expect(detector.reasoningTokenCount == 100)
        #expect(detector.currentLoopRate == 0.0)
        #expect(!detector.shouldTransition)
    }

    @Test("A repeating 4-gram cycle waits until minReasoningTokens warmup before triggering")
    func repeatingCycleTriggersOnlyAfterWarmup() {
        var detector = ReasoningLoopDetector(threshold: 0.25, minReasoningTokens: 16, windowSize: 64, ngramSize: 4)
        let cycle = [10, 20, 30, 40]
        for index in 0 ..< 15 {
            detector.record(cycle[index % cycle.count])
            #expect(!detector.shouldTransition)
        }
        detector.record(cycle[15 % cycle.count])
        #expect(detector.reasoningTokenCount == 16)
        #expect(detector.currentLoopRate > 0.7)
        #expect(detector.shouldTransition)
    }

    @Test("Fresh tokens evict an older loop from the sliding window and reset restores initial state")
    func slidingWindowAndReset() {
        var detector = ReasoningLoopDetector(threshold: 0.25, minReasoningTokens: 16, windowSize: 20, ngramSize: 4)
        for index in 0 ..< 16 {
            detector.record([1, 2, 3, 4][index % 4])
        }
        #expect(detector.shouldTransition)
        for token in 100 ..< 120 {
            detector.record(token)
        }
        #expect(detector.currentLoopRate == 0.0)
        #expect(!detector.shouldTransition)
        detector.reset()
        #expect(detector.reasoningTokenCount == 0)
        #expect(detector.currentLoopRate == 0.0)
    }

    @Test("Out-of-range and non-finite thresholds never trigger", arguments: [0.0, -0.2, 1.01, Double.nan, Double.infinity])
    func invalidThresholdsNeverTrigger(threshold: Double) {
        var detector = ReasoningLoopDetector(threshold: threshold, minReasoningTokens: 8, windowSize: 16, ngramSize: 4)
        for _ in 0 ..< 20 {
            detector.record(7)
        }
        #expect(!detector.shouldTransition)
    }

    @Test("Default window catches a 200-token reasoning cycle that a 128-token window misses (#993)")
    func defaultWindowCatchesLongReasoningCycle() {
        var detector = ReasoningLoopDetector(threshold: 0.25)
        for index in 0 ..< 420 { detector.record(index % 200) }
        #expect(ReasoningLoopDetector.defaultWindowSize == 512 && detector.shouldTransition)
    }
}

@Suite("ReasoningLoopTransitionProcessor unit behavior (#923)", .serialized)
struct ReasoningLoopTransitionProcessorTests {
    @Test("Looping inside reasoning forces the full transition sequence across 1D, 2D and bf16 logits, then disarms for the answer")
    func forcesTransitionAndDisarmsForAnswer() {
        let detector = ReasoningLoopDetector(threshold: 0.25, minReasoningTokens: 12, windowSize: 32, ngramSize: 4)
        let transition = [100, 101, 251]
        var processor = ReasoningLoopTransitionProcessor(
            detector: detector, transitionTokenIds: transition, startTokenId: 250, endTokenId: 251, startsInReasoning: true
        )
        let logits2D = MLXArray([Float](repeating: 0.25, count: 256)).reshaped(1, 256)
        let logits1D = MLXArray([Float](repeating: 0.25, count: 256))
        let logitsBF16 = logits2D.asType(.bfloat16)

        for index in 0 ..< 12 {
            let untouched = processor.process(logits: logits2D)
            #expect(arrayEqual(untouched, logits2D).item(Bool.self))
            processor.didSample(token: MLXArray(Int32([10, 20, 30, 40][index % 4])))
        }
        #expect(processor.phase == .observingReasoning)
        #expect(processor.detector.reasoningTokenCount == 11)
        processor.didSample(token: MLXArray(Int32(10)))
        #expect(processor.phase == .forcing(index: 0))
        #expect(processor.didTriggerTransition)

        let forced0 = processor.process(logits: logits2D)
        #expect(forced0.shape == [1, 256])
        #expect(argMax(forced0, axis: -1).item(Int.self) == 100)
        processor.didSample(token: MLXArray([Int32(100)]))

        let forced1 = processor.process(logits: logits1D)
        #expect(forced1.shape == [256])
        #expect(argMax(forced1, axis: -1).item(Int.self) == 101)
        processor.didSample(token: MLXArray(Int32(101)))

        let forced2 = processor.process(logits: logitsBF16)
        #expect(forced2.dtype == .bfloat16)
        #expect(argMax(forced2, axis: -1).item(Int.self) == 251)
        processor.didSample(token: MLXArray(Int32(251)))

        #expect(processor.phase == .finished)
        for index in 0 ..< 24 {
            processor.didSample(token: MLXArray(Int32([10, 20, 30, 40][index % 4])))
            #expect(arrayEqual(processor.process(logits: logits2D), logits2D).item(Bool.self))
        }
        #expect(processor.phase == .finished)
    }

    @Test("A natural closing delimiter permanently disarms the guard so repeating answer tokens are untouched")
    func naturalEndDisarmsPermanently() {
        let detector = ReasoningLoopDetector(threshold: 0.25, minReasoningTokens: 12, windowSize: 32, ngramSize: 4)
        var processor = ReasoningLoopTransitionProcessor(
            detector: detector, transitionTokenIds: [100, 251], startTokenId: 250, endTokenId: 251, startsInReasoning: true
        )
        let logits = MLXArray([Float](repeating: 0, count: 256)).reshaped(1, 256)

        for token in [1, 2, 3, 4, 251, 5] {
            processor.didSample(token: MLXArray(Int32(token)))
        }
        #expect(processor.phase == .finished)
        #expect(!processor.didTriggerTransition)

        for index in 0 ..< 24 {
            processor.didSample(token: MLXArray(Int32([5, 6, 7, 8][index % 4])))
            #expect(arrayEqual(processor.process(logits: logits), logits).item(Bool.self))
        }
        #expect(!processor.didTriggerTransition)
    }

    @Test("startsInReasoning false ignores tokens until startTokenId and prompt scanning detects unclosed reasoning")
    func awaitsStartTokenAndScansPrompt() {
        let detector = ReasoningLoopDetector(threshold: 0.25, minReasoningTokens: 12, windowSize: 32, ngramSize: 4)
        var processor = ReasoningLoopTransitionProcessor(
            detector: detector, transitionTokenIds: [100, 251], startTokenId: 250, endTokenId: 251, startsInReasoning: false
        )
        for index in 0 ..< 20 {
            processor.didSample(token: MLXArray(Int32([1, 2, 3, 4][index % 4])))
        }
        #expect(processor.phase == .awaitingStart)
        #expect(processor.detector.reasoningTokenCount == 0)

        processor.didSample(token: MLXArray(Int32(250)))
        for index in 0 ..< 13 {
            processor.didSample(token: MLXArray(Int32([1, 2, 3, 4][index % 4])))
        }
        #expect(processor.phase == .forcing(index: 0))

        processor.prompt(MLXArray([Int32(10), 250, 11, 251, 12]))
        #expect(processor.phase == .awaitingStart)
        #expect(processor.detector.reasoningTokenCount == 0)

        processor.prompt(MLXArray([Int32(10), 250, 11, 251, 12, 250]))
        #expect(processor.phase == .observingReasoning)
    }

    @Test("copy isolates state, multi-token didSample consumes all tokens, and an unexpected token during forcing stands down cleanly")
    func copyIsolationMultiTokenAndStandDown() {
        let detector = ReasoningLoopDetector(threshold: 0.25, minReasoningTokens: 12, windowSize: 32, ngramSize: 4)
        let original = ReasoningLoopTransitionProcessor(
            detector: detector, transitionTokenIds: [100, 101, 251], startTokenId: 250, endTokenId: 251, startsInReasoning: true
        )
        var branch = original.copy()
        branch.didSample(token: MLXArray([Int32(7), 8, 9, 10, 7, 8, 9, 10, 7, 8, 9, 10]))
        branch.didSample(token: MLXArray(Int32(7)))
        #expect(branch.phase == .forcing(index: 0))
        #expect(original.phase == .observingReasoning)
        #expect(original.detector.reasoningTokenCount == 0)

        branch.didSample(token: MLXArray(Int32(42)))
        #expect(branch.phase == .finished)
    }

    @Test("Resumes from matched transition prefix when an upstream processor already started forcing the closing transition")
    func resumesFromMatchedTransitionPrefix() {
        let detector = ReasoningLoopDetector(threshold: 0.25, minReasoningTokens: 12, windowSize: 32, ngramSize: 4)
        var processor = ReasoningLoopTransitionProcessor(
            detector: detector, transitionTokenIds: [100, 101, 102, 251], startTokenId: 250, endTokenId: 251, startsInReasoning: true
        )
        for token in [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3] {
            processor.didSample(token: MLXArray(Int32(token)))
        }
        processor.didSample(token: MLXArray(Int32(100)))
        processor.didSample(token: MLXArray(Int32(101)))
        #expect(processor.phase == .forcing(index: 2))
        #expect(processor.didTriggerTransition)
    }

    @Test("Multi-token start and end delimiters track partial prefixes without miscounting delimiter tokens")
    func multiTokenBoundaryTracking() {
        let detector = ReasoningLoopDetector(threshold: 0.25, minReasoningTokens: 12, windowSize: 32, ngramSize: 4)
        var processor = ReasoningLoopTransitionProcessor(
            detector: detector,
            transitionTokenIds: [100, 242, 243],
            startTokenIds: [240, 241],
            endTokenSequences: [[242, 243]],
            startsInReasoning: false
        )
        processor.didSample(token: MLXArray(Int32(240)))
        processor.didSample(token: MLXArray(Int32(240)))
        #expect(processor.phase == .awaitingStart)
        processor.didSample(token: MLXArray(Int32(241)))
        processor.didSample(token: MLXArray(Int32(242)))
        #expect(processor.phase == .observingReasoning)

        processor.didSample(token: MLXArray(Int32(10)))
        #expect(processor.detector.reasoningTokenCount == 0)
        processor.didSample(token: MLXArray(Int32(242)))
        #expect(processor.detector.reasoningTokenCount == 2)

        processor.didSample(token: MLXArray(Int32(243)))
        processor.didSample(token: MLXArray(Int32(99)))
        #expect(processor.phase == .finished)
    }

    @Test("LogitProcessorChain forwards prompt, process, didSample, didSampleForced and copy through the reasoningLoop stage")
    func logitProcessorChainStageForwarding() {
        let detector = ReasoningLoopDetector(threshold: 0.25, minReasoningTokens: 12, windowSize: 32, ngramSize: 4)
        let guardStage = ReasoningLoopTransitionProcessor(
            detector: detector, transitionTokenIds: [100, 251], startTokenId: 250, endTokenId: 251, startsInReasoning: false
        )
        var chain = LogitProcessorChain(single: guardStage)
        chain.prompt(MLXArray([Int32(1), 2, 250]))
        let snapshot = chain.copy()
        let logits = MLXArray([Float](repeating: 0, count: 256)).reshaped(1, 256)

        for index in 0 ..< 13 {
            chain.didSampleForced(MLXArray(Int32([1, 2, 3, 4][index % 4])))
        }
        #expect(chain.takeForcedTokens(limit: 4).isEmpty)
        #expect(argMax(chain.process(logits: logits), axis: -1).item(Int.self) == 100)
        #expect(arrayEqual(snapshot.process(logits: logits), logits).item(Bool.self))
    }
}

@Suite("Reasoning loop guard validation, CLI and TinyModel qwen35 integration (#923)", .serialized)
struct ReasoningLoopIntegrationTests {
    @Test("GenerationRequest validates reasoningLoopThreshold in (0, 1] and round-trips through JSON")
    func requestValidationAndCodable() throws {
        var valid = GenerationRequest(prompt: "hi", maxTokens: 64)
        valid.reasoningLoopThreshold = 0.25
        #expect(try valid.validated().reasoningLoopThreshold == 0.25)

        valid.reasoningLoopThreshold = 1.0
        #expect(try valid.validated().reasoningLoopThreshold == 1.0)

        for bad in [0.0, -0.1, 1.05, Double.nan, Double.infinity] {
            var invalid = GenerationRequest(prompt: "hi", maxTokens: 64)
            invalid.reasoningLoopThreshold = bad
            #expect(throws: BasaltError.self) { try invalid.validated() }
        }

        let encoded = try JSONEncoder().encode(valid)
        let json = try #require(String(data: encoded, encoding: .utf8))
        #expect(json.contains("\"reasoningLoopThreshold\""))
        let decoded = try JSONDecoder().decode(GenerationRequest.self, from: encoded)
        #expect(decoded.reasoningLoopThreshold == 1.0)
    }

    @Test("ServeCommand parses and validates --experimental-reasoning-loop-threshold and forwards it to EngineConfiguration")
    func cliOptionParsingAndValidation() async throws {
        let defaultServe = try ServeCommand.parse([])
        #expect(defaultServe.experimental.reasoningLoopThreshold == nil)

        let enabled = try ServeCommand.parse(["--experimental-reasoning-loop-threshold", "0.3"])
        #expect(enabled.experimental.reasoningLoopThreshold == 0.3)
        let engine = try enabled.makeEngine()
        #expect(await engine.configuration.reasoningLoopThreshold == 0.3)

        #expect(throws: (any Error).self) { try ServeCommand.parse(["--experimental-reasoning-loop-threshold", "0"]) }
        #expect(throws: (any Error).self) { try ServeCommand.parse(["--experimental-reasoning-loop-threshold", "-0.2"]) }
        #expect(throws: (any Error).self) { try ServeCommand.parse(["--experimental-reasoning-loop-threshold", "1.2"]) }
    }

    @Test("applyingReasoningLoopGuard attaches ThinkingReopenGuard on loop-only turns and chains cleanly with ThinkingBudgetProcessor")
    func applyingReasoningLoopGuardProtocolSelection() throws {
        let tokenizer = LoopTestTokenizer()
        let base = GenerationComponents()

        let disabled = MLXInferenceEngine.applyingReasoningLoopGuard(
            threshold: nil, to: base, reasoning: QwenReasoningProtocol.tagged, tokenizer: tokenizer, profile: QwenProfile()
        )
        #expect(disabled.logitProcessorFactory == nil)

        let unsupported = MLXInferenceEngine.applyingReasoningLoopGuard(
            threshold: 0.25, to: base, reasoning: nil, tokenizer: tokenizer, profile: GenericProfile()
        )
        #expect(unsupported.logitProcessorFactory == nil)

        let qwen = MLXInferenceEngine.applyingReasoningLoopGuard(
            threshold: 0.25, to: base, reasoning: nil, tokenizer: tokenizer, profile: QwenProfile()
        )
        let qwenChain = try #require(qwen.logitProcessorFactory?() as? LogitProcessorChain)
        #expect(qwenChain.stages.count == 2)
        guard case .reasoningLoop = qwenChain.stages[0],
              case .other(let qwenReopen) = qwenChain.stages[1],
              qwenReopen is ThinkingReopenGuard else {
            Issue.record("Expected [reasoningLoop, ThinkingReopenGuard] for loop-only Qwen turn")
            return
        }

        let gemma = MLXInferenceEngine.applyingReasoningLoopGuard(
            threshold: 0.25, to: base, reasoning: nil, tokenizer: tokenizer, profile: GemmaProfile()
        )
        let gemmaChain = try #require(gemma.logitProcessorFactory?() as? LogitProcessorChain)
        #expect(gemmaChain.stages.count == 2)
        guard case .reasoningLoop(let gemmaProcessor) = gemmaChain.stages[0],
              case .other(let gemmaReopen) = gemmaChain.stages[1],
              gemmaReopen is ThinkingReopenGuard else {
            Issue.record("Expected [reasoningLoop, ThinkingReopenGuard] for loop-only Gemma turn")
            return
        }
        #expect(gemmaProcessor.endTokenSequences == [[LoopTestTokenizer.channelEnd]])

        let budgeted = try MLXInferenceEngine.applyingThinkingBudget(
            GenerationRequest(prompt: "hi", maxTokens: 200).with { $0.thinkingBudget = 10 },
            to: base, parameters: GenerateParameters(maxTokens: 200, temperature: 0),
            reasoning: QwenReasoningProtocol.tagged, tokenizer: tokenizer, profile: QwenProfile()
        )
        let chained = MLXInferenceEngine.applyingReasoningLoopGuard(
            threshold: 0.25, to: budgeted, reasoning: QwenReasoningProtocol.tagged, tokenizer: tokenizer, profile: QwenProfile(),
            closingTurn: false
        )
        let chain = try #require(chained.logitProcessorFactory?() as? LogitProcessorChain)
        #expect(chain.stages.count == 3)
        guard case .other(let reopenStage) = chain.stages[1], reopenStage is ThinkingReopenGuard,
              case .reasoningLoop = chain.stages[2] else {
            Issue.record("Expected [ThinkingBudgetProcessor, ThinkingReopenGuard, reasoningLoop] chain")
            return
        }
    }

    @Test("TinyModel qwen35 with a forced reasoning loop triggers early Qwen closing transition and continues generating answer tokens")
    func tinyQwen35ForcedLoopTriggersTransitionAndContinuesAnswer() throws {
        let model = try TinyModel.make(.qwen35)
        let tokenizer = LoopTestTokenizer()
        let transition = try #require(QwenReasoningProtocol.qwen3.budgetTransition)
        let warmup = 16
        let observedBeforeForce = warmup + 1
        let answerTail = 16
        let detector = ReasoningLoopDetector(threshold: 0.25, minReasoningTokens: warmup, windowSize: 32, ngramSize: 4)
        let loopSpec = try #require(ReasoningLoopTransitionProcessor.makeSpec(
            detector: detector, reasoning: QwenReasoningProtocol.tagged, transition: transition, tokenizer: tokenizer
        ))
        let cycle = [65, 66, 67, 68]
        let inducer = LoopInducingLogitProcessor(cycle: cycle, stopOnToken: LoopTestTokenizer.close)
        let components = GenerationComponents(logitProcessorFactory: {
            var chain = LogitProcessorChain(capacity: 2)
            chain.append(inducer)
            chain.appendStage(.reasoningLoop(ReasoningLoopTransitionProcessor(loopSpec)))
            return chain
        })
        let promptTokens = tokenizer.encode(text: "Explain why 2+2=4", addSpecialTokens: false)
            + [LoopTestTokenizer.endOfTurn, LoopTestTokenizer.open]
        let totalTokens = observedBeforeForce + loopSpec.transitionTokenIds.count + answerTail
        let iterator = try TokenIterator(
            input: LMInput(tokens: MLXArray(promptTokens.map(Int32.init))),
            model: model,
            parameters: GenerateParameters(maxTokens: totalTokens, temperature: 0),
            components: components
        )
        let emitted = Array(iterator)

        #expect(emitted.count == totalTokens)
        let expectedWarmup = (0 ..< observedBeforeForce).map { cycle[$0 % cycle.count] }
        #expect(Array(emitted.prefix(observedBeforeForce)) == expectedWarmup)
        #expect(Array(emitted[observedBeforeForce ..< (observedBeforeForce + loopSpec.transitionTokenIds.count)]) == loopSpec.transitionTokenIds)

        let prefixText = tokenizer.decode(
            tokenIds: Array(emitted.prefix(observedBeforeForce + loopSpec.transitionTokenIds.count)),
            skipSpecialTokens: false
        )
        let split = ReasoningTelemetryMath.splitThinkingAndAnswer(text: prefixText)
        #expect(!split.unclosed)
        #expect(split.thinking == "ABCDABCDABCDABCDA" + transition.beforeEndDelimiter)
        #expect(split.answer == transition.afterEndDelimiter)
        #expect(emitted.dropFirst(observedBeforeForce + loopSpec.transitionTokenIds.count).count == answerTail)
    }
}

extension ReasoningLoopIntegrationTests {
    @Test("TinyModel qwen35 with both thinkingBudget and reasoningLoopThreshold active emits the closing transition exactly once without duplication")
    func combinedBudgetAndLoopGuardEmitsTransitionOnce() throws {
        let model = try TinyModel.make(.qwen35)
        let tokenizer = LoopTestTokenizer()
        let transition = try #require(QwenReasoningProtocol.qwen3.budgetTransition)
        let budget = 12
        let loopSpec = try #require(ReasoningLoopTransitionProcessor.makeSpec(
            detector: ReasoningLoopDetector(threshold: 0.25, minReasoningTokens: 14, windowSize: 32, ngramSize: 4),
            reasoning: QwenReasoningProtocol.tagged,
            transition: transition,
            tokenizer: tokenizer
        ))
        let cycle = [65, 66, 67, 68]
        let inducer = LoopInducingLogitProcessor(cycle: cycle, stopOnToken: LoopTestTokenizer.close)
        let base = GenerationComponents(logitProcessorFactory: { inducer })
        let budgeted = try MLXInferenceEngine.applyingThinkingBudget(
            GenerationRequest(prompt: "hi", maxTokens: 200).with { $0.thinkingBudget = budget },
            to: base,
            parameters: GenerateParameters(maxTokens: 200, temperature: 0),
            reasoning: QwenReasoningProtocol.tagged,
            tokenizer: tokenizer,
            profile: QwenProfile()
        )
        let combined = budgeted.appendingBasaltProcessor { ReasoningLoopTransitionProcessor(loopSpec) }
        let promptTokens = tokenizer.encode(text: "Explain why 2+2=4", addSpecialTokens: false)
            + [LoopTestTokenizer.endOfTurn, LoopTestTokenizer.open]
        let totalTokens = max(200, budget + loopSpec.transitionTokenIds.count + 16)
        let iterator = try TokenIterator(
            input: LMInput(tokens: MLXArray(promptTokens.map(Int32.init))),
            model: model,
            parameters: GenerateParameters(maxTokens: totalTokens, temperature: 0),
            components: combined
        )
        let emitted = Array(iterator)
        let decoded = tokenizer.decode(tokenIds: emitted, skipSpecialTokens: false)
        let split = ReasoningTelemetryMath.splitThinkingAndAnswer(text: decoded)

        #expect(!split.unclosed)
        #expect(decoded.components(separatedBy: transition.beforeEndDelimiter).count - 1 == 1, "\(decoded)")
        #expect(decoded.components(separatedBy: "</think>").count - 1 == 1, "\(decoded)")
        #expect(split.thinking == "ABCDABCDABCD" + transition.beforeEndDelimiter)
        #expect(!split.answer.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
    }

    @Test("Loop-only turn with ThinkingReopenGuard prevents a reopen-biased model from reopening <think> in the answer")
    func loopOnlyTurnBlocksReopeningThinking() throws {
        let model = try TinyModel.make(.qwen35)
        let tokenizer = LoopTestTokenizer()
        let transition = try #require(QwenReasoningProtocol.qwen3.budgetTransition)
        let cycle = [65, 66, 67, 68]
        let inducer = LoopInducingLogitProcessor(cycle: cycle, stopOnToken: LoopTestTokenizer.close)
        let reopenBias = ReopenBias(opener: LoopTestTokenizer.open, closer: LoopTestTokenizer.close)
        let biased = GenerationComponents(logitProcessorFactory: {
            var chain = LogitProcessorChain(capacity: 2)
            chain.append(inducer)
            chain.append(reopenBias)
            return chain
        })
        let guarded = MLXInferenceEngine.applyingReasoningLoopGuard(
            threshold: 0.25, to: biased, reasoning: QwenReasoningProtocol.tagged, tokenizer: tokenizer, profile: QwenProfile()
        )
        let promptTokens = tokenizer.encode(text: "Solve it", addSpecialTokens: false)
            + [LoopTestTokenizer.endOfTurn, LoopTestTokenizer.open]
        let transitionLength = tokenizer.encode(text: transition.beforeEndDelimiter + "</think>" + transition.afterEndDelimiter, addSpecialTokens: false).count
        let totalTokens = ReasoningLoopDetector.defaultMinReasoningTokens + 1 + transitionLength + 16
        let iterator = try TokenIterator(
            input: LMInput(tokens: MLXArray(promptTokens.map(Int32.init))), model: model,
            parameters: GenerateParameters(maxTokens: totalTokens, temperature: 0), components: guarded)
        let decoded = tokenizer.decode(tokenIds: Array(iterator), skipSpecialTokens: false)
        let split = ReasoningTelemetryMath.splitThinkingAndAnswer(text: decoded)
        #expect(!split.unclosed && split.thinking.hasSuffix(transition.beforeEndDelimiter))
        #expect(!split.answer.contains("<think>") && !split.answer.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        var relay = GenerationRelay(GenerationRelay.Setup(request: GenerationRequest(prompt: "hi"), startsThinking: true, closesThinking: true))
        let out = ["plan", "</think>", "ans", "<|channel>thought", "tail"].flatMap { relay.step(.chunk($0)).chunks } + relay.finish()
        #expect(out.compactMap { if case .reasoning(let s) = $0 { return s }; return nil }.joined() == "plan")
        #expect(out.compactMap { if case .text(let s) = $0 { return s }; return nil }.joined() == "anstail")
    }

    @Test("MLXInferenceEngine on TinyModel qwen35 ignores reasoningLoopThreshold when thinking is disabled and keeps cached reruns deterministic")
    func engineDisabledThinkingAndPromptCacheDeterminism() async throws {
        let tokenizer = LoopTestTokenizer()
        let plainEngine = MLXInferenceEngine(EngineConfiguration(promptCacheBytes: 1 << 26))
        await plainEngine.attach(ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: "tiny-qwen35-plain", reasoningConfig: QwenReasoningProtocol.tagged),
            model: try TinyModel.make(.qwen35),
            processor: LoopTestInputProcessor(tokenizer: tokenizer),
            tokenizer: tokenizer
        )), profile: QwenProfile())

        let offGuarded = try await plainEngine.generate(request: GenerationRequest(prompt: "Count to three", maxTokens: 40, temperature: 0).with {
            $0.reasoningEffort = "none"
            $0.reasoningLoopThreshold = 0.25
        })
        let offPlain = try await plainEngine.generate(request: GenerationRequest(prompt: "Count to three", maxTokens: 40, temperature: 0).with {
            $0.reasoningEffort = "none"
            $0.reasoningLoopThreshold = nil
        })
        #expect(offGuarded.generatedText == offPlain.generatedText)
        #expect(offGuarded.reasoningText == offPlain.reasoningText)

        let guardedEngine = MLXInferenceEngine(EngineConfiguration(promptCacheBytes: 1 << 26, reasoningLoopThreshold: 0.25))
        await guardedEngine.attach(ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: "tiny-qwen35-guarded", reasoningConfig: QwenReasoningProtocol.tagged),
            model: try TinyModel.make(.qwen35),
            processor: LoopTestInputProcessor(tokenizer: tokenizer),
            tokenizer: tokenizer
        )), profile: QwenProfile())

        let first = try await guardedEngine.generate(request: GenerationRequest(prompt: "Solve the puzzle", maxTokens: 80, temperature: 0).with {
            $0.cacheKey = "loop-guard-qwen35"
        })
        let cached = try await guardedEngine.generate(request: GenerationRequest(prompt: "Solve the puzzle", maxTokens: 80, temperature: 0).with {
            $0.cacheKey = "loop-guard-qwen35"
        })
        #expect(cached.cachedPromptTokens > 0)
        #expect(cached.generatedText == first.generatedText)
        #expect(cached.reasoningText == first.reasoningText)
    }
}
