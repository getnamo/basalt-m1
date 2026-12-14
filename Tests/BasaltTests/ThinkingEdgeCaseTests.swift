import Foundation
import Testing
import MLX
import MLXLMCommon
import MLXGuidedGeneration
@testable import BasaltCore
@testable import BasaltInference

enum ThinkingFamily: String, CaseIterable, Sendable {
    case qwen, gemma

    var tokenizer: ThinkTokenizer { self == .qwen ? ThinkTokenizer() : ThinkingModel.gemmaTokenizer }
    var reasoning: ReasoningConfig { self == .qwen ? QwenReasoningProtocol.tagged : MLXInferenceEngine.gemmaReasoning }
    var profile: any ModelProfile { self == .qwen ? QwenProfile() : GemmaProfile() }
    var budgetTransition: ReasoningBudgetTransition? { MLXInferenceEngine.budgetTransition(for: reasoning, profile: profile) }
    var transition: String { budgetTransition?.beforeEndDelimiter ?? "" }
    var opener: String { reasoning.startDelimiter }
    var closer: String { reasoning.endDelimiter }

    func engine() async throws -> MLXInferenceEngine {
        try await ThinkingModel.engine(reasoning: self == .qwen ? QwenReasoningProtocol.tagged : nil, profile: profile, tokenizer: tokenizer)
    }

    func chunks(_ components: GenerationComponents, maxTokens: Int) async throws -> [String] {
        let tokenizer = self.tokenizer
        let prompt = try tokenizer.applyChatTemplate(
            messages: [["role": "user", "content": ThinkingModel.prompt]], tools: nil, additionalContext: nil)
        let container = ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: "tiny-\(rawValue)"), model: try TinyModel.make(),
            processor: ThinkInputProcessor(tokenizer: tokenizer), tokenizer: tokenizer))
        let stream = try await container.perform { (context: ModelContext) -> AsyncStream<Generation> in
            try MLXLMCommon.generate(
                input: LMInput(tokens: MLXArray(prompt.map(Int32.init))),
                parameters: GenerateParameters(maxTokens: maxTokens, temperature: 0), context: context, components: components)
        }
        var chunks: [String] = []
        for await generation in stream {
            if case .chunk(let text) = generation { chunks.append(text) }
        }
        return chunks
    }

    func answerAfterClose(_ components: GenerationComponents) async throws -> String {
        let text = try await chunks(components, maxTokens: 200).joined()
        let close = try #require(text.range(of: closer), "\(text)")
        return String(text[close.upperBound...])
    }
}

func tokenMask(_ id: Int, like logits: MLXArray) -> MLXArray {
    (MLXArray.arange(logits.dim(-1), dtype: .int32) .== MLXArray(Int32(id))).reshaped(logits.shape)
}

struct ReopenBias: LogitProcessor {
    let opener: Int
    let closer: Int
    var closed = false

    mutating func prompt(_ prompt: MLXArray) { closed = false }

    func process(logits: MLXArray) -> MLXArray {
        guard closed else { return logits }
        return logits + MLX.where(tokenMask(opener, like: logits), MLXArray(Float(1000)), MLXArray(Float(0))).asType(logits.dtype)
    }

    mutating func didSample(token: MLXArray) {
        closed = closed || token.item(Int.self) == closer
    }
}

struct ScriptedLogits: LogitProcessor {
    let script: [Int]
    var step = 0

    mutating func prompt(_ prompt: MLXArray) { step = 0 }

    func process(logits: MLXArray) -> MLXArray {
        guard step < script.count else { return logits }
        return MLX.where(tokenMask(script[step], like: logits), MLXArray(Float(0)), MLXArray(-Float.infinity)).asType(logits.dtype)
    }

    mutating func didSample(token: MLXArray) { step += 1 }
}

struct PrefixBias: LogitProcessor {
    let prefix: [Int]
    var step = 0

    mutating func prompt(_ prompt: MLXArray) { step = 0 }

    func process(logits: MLXArray) -> MLXArray {
        guard step < prefix.count else { return logits }
        return logits + MLX.where(tokenMask(prefix[step], like: logits), MLXArray(Float(1000)), MLXArray(Float(0))).asType(logits.dtype)
    }

    mutating func didSample(token: MLXArray) { step += 1 }
}

struct BudgetCase: Sendable, CustomTestStringConvertible {
    let budget: Int
    let maxTokens: Int?

    var clamped: Bool { maxTokens.map { budget >= $0 } ?? false }
    var testDescription: String { "thinking_budget \(budget), max_tokens \(maxTokens.map(String.init) ?? "unset")" }

    static let all = [
        BudgetCase(budget: 8, maxTokens: 200), BudgetCase(budget: 16, maxTokens: 200), BudgetCase(budget: 8, maxTokens: nil),
        BudgetCase(budget: 200, maxTokens: 200), BudgetCase(budget: 400, maxTokens: 200),
    ]
}

@Suite("Thinking-control edge cases on a tiny random model (#962)", .serialized)
struct ThinkingEdgeCaseTests {

    @Test("After the budget forces the close, a model biased to reopen thinking still answers: the opener is masked for the rest of the turn",
          arguments: ThinkingFamily.allCases)
    func forcedCloseIsNotReopened(_ family: ThinkingFamily) async throws {
        let tokenizer = family.tokenizer
        let opener = try #require(tokenizer.convertTokenToId(family.opener))
        let bias = ReopenBias(opener: opener, closer: try #require(tokenizer.convertTokenToId(family.closer)))
        let biased = GenerationComponents(logitProcessorFactory: { bias })
        let unguarded = try biased.applyingThinkingBudget(
            ThinkingBudgetConfiguration(maximumTokenCount: 6, transitionOverride: family.budgetTransition),
            reasoning: family.reasoning, tokenizer: tokenizer)
        let guarded = try MLXInferenceEngine.applyingThinkingBudget(
            ThinkingModel.request(budget: 6, maxTokens: 200), to: biased, parameters: GenerateParameters(maxTokens: 200, temperature: 0),
            reasoning: family.reasoning, tokenizer: tokenizer, profile: family.profile)

        #expect(try await family.answerAfterClose(unguarded).contains(family.opener))
        let answer = try await family.answerAfterClose(guarded)
        #expect(!answer.contains(family.opener), "\(answer)")
        #expect(!answer.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
    }

    @Test("An end tag spelled with ordinary tokens inside reasoning stays reasoning; only the special token closes it",
          arguments: ThinkingFamily.allCases)
    func literalEndTagStaysReasoning(_ family: ThinkingFamily) async throws {
        let tokenizer = family.tokenizer
        let thought = "quote \(family.closer) here"
        let spelled = { (text: String) in text.unicodeScalars.map { Int($0.value) } }
        let closer = try #require(tokenizer.convertTokenToId(family.closer))
        let script = spelled(thought) + [closer] + spelled("Yes")
        let chunks = try await family.chunks(GenerationComponents(logitProcessorFactory: { ScriptedLogits(script: script) }), maxTokens: script.count)
        var splitter = ThinkingSplitter(startsThinking: true, specialClosers: MLXInferenceEngine.specialThinkingClosers(tokenizer))
        let segments = chunks.flatMap { splitter.feed($0) } + splitter.feed("", final: true)
        #expect(ThinkingSplitterTests.joined(segments) == (thought, "Yes"), "\(chunks)")
    }

    @Test("Only closers the tokenizer spells as one token need the special token; a JSON constraint ignores literal and cross-family closers when special closers exist, and falls back otherwise (#962)")
    func specialClosersFollowTheTokenizer() throws {
        let tokenizer = ThinkTokenizer()
        #expect(MLXInferenceEngine.specialThinkingClosers(tokenizer) == ["</think>", "<channel|>"])
        let markers = ReasoningMarkers(tokenizer: tokenizer)
        #expect(markers.closerTexts.isEmpty)
        #expect(Set(markers.closers) == [[ThinkTokenizer.close], [ThinkTokenizer.channelEnd]])

        let plain = ListTokenizer(pieces: ListTokenizer.bytes([252: "<eos>"]), eosToken: "<eos>")
        #expect(MLXInferenceEngine.specialThinkingClosers(plain).isEmpty)
        let fallback = ReasoningMarkers(tokenizer: plain)
        #expect(fallback.closerTexts.contains(Array("</think>".utf8)))
        #expect(fallback.closerTexts.contains(Array("<|turn|>".utf8)))
    }

    @Test("Budget matrix for Qwen <think> and Gemma 4 <|channel> markers: reasoning ends with the transition at the budget (or closes on its own first), the answer is non-empty and holds no marker, and no request is refused",
          arguments: ThinkingFamily.allCases, BudgetCase.all)
    func budgetMatrix(_ family: ThinkingFamily, _ budgetCase: BudgetCase) async throws {
        let engine = try await family.engine()
        let free = try await engine.generate(request: ThinkingModel.request(budget: nil, maxTokens: 200))
        let request = GenerationRequest(prompt: ThinkingModel.prompt, maxTokens: budgetCase.maxTokens, temperature: 0).with {
            $0.thinkingBudget = budgetCase.budget
        }
        let result = try await engine.generate(request: request)
        let reasoning = try #require(result.reasoningText)
        let thought = scalars(free.reasoningText)
        if budgetCase.clamped {
            #expect(reasoning.hasSuffix(family.transition) || reasoning == free.reasoningText)
        } else {
            let expected = thought.count > budgetCase.budget ? Array(thought.prefix(budgetCase.budget)) + scalars(family.transition) : thought
            #expect(scalars(reasoning) == expected)
        }
        #expect(!result.generatedText.isEmpty)
        #expect(!result.generatedText.contains(family.closer) && !result.generatedText.contains(family.opener))
    }

    @Test("Gemma 4 json_schema with thinking on: reasoning stays free until <channel|>, then the answer is schema-valid JSON")
    func gemmaGrammarStartsAfterTheChannelClose() async throws {
        let engine = MLXInferenceEngine()
        await engine.attach(ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: "tiny-json-gemma"), model: try TinyModel.make(),
            processor: ChannelJSONInputProcessor(), tokenizer: ChannelJSONTokenizer())), profile: GemmaProfile())
        let result = try await engine.generate(request: ConstrainedModel.request(
            format: .jsonSchema(ConstrainedModel.schema), thinking: true, budget: 8, maxTokens: 400))
        let transition = ThinkingFamily.gemma.transition
        let reasoning = try #require(result.reasoningText)
        #expect(reasoning.hasSuffix(transition))
        #expect(try !ConstrainedModel.isValid(String(reasoning.dropLast(transition.count))))
        #expect(try ConstrainedModel.isValid(result.generatedText.trimmingCharacters(in: .whitespacesAndNewlines)), "\(result.generatedText)")
    }
}

@Suite("Thinking-control follow-up edge cases on a tiny random model (#962)", .serialized)
struct ThinkingEdgeCaseFollowUpTests {

    @Test("JSONConstraintProcessor stays in reasoning on literal and cross-family closers when the tokenizer defines a special closer, and closes on the special token ID (#962)")
    func jsonConstraintIgnoresLiteralAndCrossFamilyClosers() throws {
        let schema = try JSONSchemaGate.prepare(ConstrainedModel.schema, strict: true).schema
        let makeProcessor = { (tokenizer: ListTokenizer) throws -> JSONConstraintProcessor in
            let vocabulary = try GrammarVocabulary(context: ModelContext(
                configuration: ModelConfiguration(id: "literal-closer"), model: try TinyModel.make(),
                processor: JSONPieceInputProcessor(opensThinking: false), tokenizer: tokenizer))
            let grammar = try GrammarConstraint(tokenizer: vocabulary.tokenizer, jsonSchema: schema)
            return JSONConstraintProcessor(session: GrammarSession(schema: schema, grammar: grammar), vocabulary: vocabulary, phase: .reasoning)
        }

        let qwen = ListTokenizer(
            pieces: ListTokenizer.bytes([250: "<think>", 251: "</think>", 252: "<eos>"]),
            eosToken: "<eos>", special: [250, 251, 252])
        var qwenProcessor = try makeProcessor(qwen)
        for byte in Array("quote </think> and <channel|> and [/THINK]".utf8) {
            qwenProcessor.didSample(token: MLXArray(Int32(byte)))
        }
        #expect(qwenProcessor.phase == .reasoning)
        qwenProcessor.didSample(token: MLXArray(Int32(251)))
        #expect(qwenProcessor.phase == .constrained)
        #expect(qwenProcessor.allowedTokens()?.allows(Int(UInt8(ascii: "{"))) == true)

        let gemma = ListTokenizer(
            pieces: ListTokenizer.bytes([253: "<|channel>", 254: "<channel|>", 252: "<eos>"]),
            eosToken: "<eos>", special: [253, 254, 252])
        var gemmaProcessor = try makeProcessor(gemma)
        for byte in Array("quote <channel|> and </think> and [/THINK]".utf8) {
            gemmaProcessor.didSample(token: MLXArray(Int32(byte)))
        }
        #expect(gemmaProcessor.phase == .reasoning)
        gemmaProcessor.didSample(token: MLXArray(Int32(254)))
        #expect(gemmaProcessor.phase == .constrained)
        #expect(gemmaProcessor.allowedTokens()?.allows(Int(UInt8(ascii: "{"))) == true)
    }

    @Test("Reserved max_tokens 131072 keeps the full thinking budget on Qwen and Gemma 4 without trimming the budget to zero (#962)",
          arguments: ThinkingFamily.allCases, [8, 16])
    func reservedMaxTokens131072KeepsFullThinkingBudget(_ family: ThinkingFamily, _ budget: Int) throws {
        let tokenizer = family.tokenizer
        let prompt = try tokenizer.applyChatTemplate(
            messages: [["role": "user", "content": ThinkingModel.prompt]], tools: nil, additionalContext: nil)
        let maxCap = GenerationRequest(
            prompt: ThinkingModel.prompt, maxTokens: GenerationRequest.maximumTokens, temperature: 0
        ).with { $0.thinkingBudget = budget }.reservingThinking()
        let baseline = GenerationRequest(
            prompt: ThinkingModel.prompt, maxTokens: 400, temperature: 0
        ).with { $0.thinkingBudget = budget }
        #expect(maxCap.maxTokens == GenerationRequest.maximumTokens && maxCap.effectiveThinkingBudget == budget)

        let maxParams = GenerateParameters(maxTokens: maxCap.maxTokens, temperature: 0)
        let baseParams = GenerateParameters(maxTokens: baseline.maxTokens, temperature: 0)
        let budgetedMax = try MLXInferenceEngine.applyingThinkingBudget(
            maxCap, to: GenerationComponents(), parameters: maxParams,
            reasoning: family.reasoning, tokenizer: tokenizer, profile: family.profile)
        let budgetedBase = try MLXInferenceEngine.applyingThinkingBudget(
            baseline, to: GenerationComponents(), parameters: baseParams,
            reasoning: family.reasoning, tokenizer: tokenizer, profile: family.profile)

        let transitionCount = tokenizer.encode(text: family.transition + family.closer, addSpecialTokens: false).count
        let sampleCount = budget + transitionCount + 16
        let sample = { (params: GenerateParameters, components: GenerationComponents) throws -> [Int] in
            var iterator = try TokenIterator(
                input: LMInput(tokens: MLXArray(prompt.map(Int32.init))), model: try TinyModel.make(),
                parameters: params, components: components)
            var tokens: [Int] = []
            while tokens.count < sampleCount, let token = iterator.next() { tokens.append(token) }
            return tokens
        }
        let tokensMax = try sample(maxParams, budgetedMax)
        let tokensBase = try sample(baseParams, budgetedBase)
        #expect(tokensMax == tokensBase)
        let decoded = tokenizer.decode(tokenIds: tokensMax, skipSpecialTokens: false)
        let close = try #require(decoded.range(of: family.closer), "\(decoded)")
        #expect(!decoded[close.upperBound...].trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
    }

    @Test("Gemma 4 json_schema from awaitingAnswer allows <|channel>, leaves reasoning unconstrained until <channel|>, then constrains the answer to schema-valid JSON (#962)")
    func gemmaGrammarFromAwaitingAnswer() throws {
        let tokenizer = ChannelJSONTokenizer()
        let model = try TinyModel.make()
        let context = ModelContext(
            configuration: ModelConfiguration(id: "tiny-json-gemma-open"), model: model,
            processor: ChannelJSONInputProcessor(), tokenizer: tokenizer)
        let vocabulary = try GrammarVocabulary(context: context)
        let channelId = try #require(tokenizer.convertTokenToId("<|channel>"))
        let closeId = try #require(tokenizer.convertTokenToId("<channel|>"))
        #expect(vocabulary.markers.openers.contains(channelId))

        let schema = try JSONSchemaGate.prepare(ConstrainedModel.schema, strict: false).schema
        let grammar = try GrammarConstraint(tokenizer: vocabulary.tokenizer, jsonSchema: schema)
        let constraint = MLXInferenceEngine.OutputConstraint(
            session: GrammarSession(schema: schema, grammar: grammar), vocabulary: vocabulary, toolName: nil, fastForward: false)
        let phase = MLXInferenceEngine.constraintPhase(thinkingDisabled: false, endsInsideThinking: false, prefillAnswered: false)
        #expect(phase == .awaitingAnswer)

        let prefix = tokenizer.encode(text: "<|channel>thought\n", addSpecialTokens: false)
        let params = GenerateParameters(maxTokens: 400, temperature: 0)
        let request = ConstrainedModel.request(format: .jsonSchema(ConstrainedModel.schema), thinking: true, budget: 16, maxTokens: 400)
        let budgeted = try MLXInferenceEngine.applyingThinkingBudget(
            request, to: GenerationComponents(logitProcessorFactory: { PrefixBias(prefix: prefix) }),
            parameters: params, reasoning: nil, tokenizer: tokenizer, profile: GemmaProfile())
        let constrained = MLXInferenceEngine.constraining(budgeted, with: constraint, phase: phase)
        let prompt = try tokenizer.applyChatTemplate(
            messages: [["role": "user", "content": "Report the mode."]], tools: nil, additionalContext: nil)

        var iterator = try TokenIterator(
            input: LMInput(tokens: MLXArray(prompt.map(Int32.init))), model: model, parameters: params, components: constrained)
        var emitted: [Int] = []
        while let token = iterator.next() {
            emitted.append(token)
            if token == JSONPieceTokenizer.endOfText { break }
        }
        #expect(emitted.first == channelId && emitted.last == JSONPieceTokenizer.endOfText)
        let closeIndex = try #require(emitted.firstIndex(of: closeId))
        #expect(!emitted.dropFirst(closeIndex + 1).contains(channelId))

        var splitter = ThinkingSplitter(
            startsThinking: false, specialClosers: MLXInferenceEngine.specialThinkingClosers(tokenizer), reopens: false)
        let body = emitted.dropLast()
        var segments = body.flatMap { splitter.feed(tokenizer.decode(tokenIds: [$0], skipSpecialTokens: false)) }
        segments += splitter.feed("", final: true)
        let (reasoning, answer) = ThinkingSplitterTests.joined(segments)
        let transition = ThinkingFamily.gemma.transition
        #expect(reasoning.hasSuffix(transition))
        #expect(try !ConstrainedModel.isValid(String(reasoning.dropLast(transition.count))))
        #expect(try ConstrainedModel.isValid(answer.trimmingCharacters(in: .whitespacesAndNewlines)), "\(answer)")
    }
}

@Suite("Small thinking budgets reach the engine unchanged over the wire (#962)")
struct ThinkingBudgetWireTests {
    let base = GenerationSettingsAPITests()

    @Test("Anthropic thinking.budget_tokens 8 and 16 below max_tokens reach the engine as the budget, with Anthropic's total kept", arguments: [8, 16])
    func anthropicSmallBudgets(_ budget: Int) async throws {
        let (app, engine) = try await base.app()
        try await base.post(app, "/v1/messages", #"""
            {"model": "m", "max_tokens": 1024, "thinking": {"type": "enabled", "budget_tokens": \#(budget)},
             "messages": [{"role": "user", "content": "hi"}]}
            """#) { #expect($0.status == .ok) }
        let sent = try #require(await engine.lastRequest)
        #expect(sent.thinkingBudget == budget && sent.maxTokens == 1024 && sent.answerTokenLimit == nil)
        #expect(sent.effectiveThinkingBudget == budget)
    }

    @Test("Chat completions without max_tokens keep a thinking_budget of 8 as the effective budget")
    func chatWithoutMaxTokens() async throws {
        let (app, engine) = try await base.app()
        try await base.post(app, "/v1/chat/completions", #"{"messages": [{"role": "user", "content": "hi"}], "thinking_budget": 8}"#) {
            #expect($0.status == .ok)
        }
        let sent = try #require(await engine.lastRequest)
        #expect(sent.thinkingBudget == 8 && sent.effectiveThinkingBudget == 8)
    }

    @Test("Chat completions at max_tokens 131072 keep the full ceiling when permitted and preserve thinking budgets under the 65536 cap (#962)",
          arguments: [
              (8 as Int?, 8),
              (16 as Int?, 16),
              (nil as Int?, GenerationRequest.defaultThinkingBudget),
              (GenerationRequest.maximumTokens as Int?, GenerationRequest.maximumTokens / 2 - GenerationRequest.thinkingTransitionHeadroom),
          ])
    func chatAtMaximumTokensPreservesBudget(requested: Int?, expected: Int) async throws {
        let headroom = GenerationRequest.thinkingTransitionHeadroom
        let budgetField = requested.map { #", "thinking_budget": \#($0)"# } ?? ""
        let body = #"{"messages": [{"role": "user", "content": "hi"}], "max_tokens": \#(GenerationRequest.maximumTokens)\#(budgetField)}"#

        let (fullApp, fullEngine) = try await base.app(maxTokens: GenerationRequest.maximumTokens)
        try await base.post(fullApp, "/v1/chat/completions", body) { #expect($0.status == .ok) }
        let full = try #require(await fullEngine.lastRequest)
        #expect(full.maxTokens == GenerationRequest.maximumTokens)
        #expect(full.effectiveThinkingBudget == expected)
        #expect(full.answerTokenLimit == GenerationRequest.maximumTokens - expected - headroom)

        let (cappedApp, cappedEngine) = try await base.app()
        try await base.post(cappedApp, "/v1/chat/completions", body) { #expect($0.status == .ok) }
        let capped = try #require(await cappedEngine.lastRequest)
        let cappedExpected = min(expected, 65_536 / 2 - headroom)
        #expect(capped.maxTokens == 65_536)
        #expect(capped.effectiveThinkingBudget == cappedExpected)
        #expect(capped.answerTokenLimit == 65_536 - cappedExpected - headroom)
    }

    @Test("Anthropic /v1/messages at max_tokens 131072 keeps the ceiling and budget_tokens, and refuses budget_tokens >= max_tokens (#962)",
          arguments: [8, 16, 1024])
    func anthropicAtMaximumTokens(_ budget: Int) async throws {
        let (app, engine) = try await base.app(maxTokens: GenerationRequest.maximumTokens)
        try await base.post(app, "/v1/messages", #"""
            {"model": "m", "max_tokens": \#(GenerationRequest.maximumTokens),
             "thinking": {"type": "enabled", "budget_tokens": \#(budget)},
             "messages": [{"role": "user", "content": "hi"}]}
            """#) { #expect($0.status == .ok) }
        let sent = try #require(await engine.lastRequest)
        #expect(sent.maxTokens == GenerationRequest.maximumTokens)
        #expect(sent.thinkingBudget == budget && sent.effectiveThinkingBudget == budget && sent.answerTokenLimit == nil)

        try await base.post(app, "/v1/messages", #"""
            {"model": "m", "max_tokens": 1024,
             "thinking": {"type": "enabled", "budget_tokens": 1024},
             "messages": [{"role": "user", "content": "hi"}]}
            """#) { #expect($0.status == .badRequest) }
    }
}

struct ChannelJSONTokenizer: MLXLMCommon.Tokenizer {
    static let markers = ["<|channel>": 253, "<channel|>": 254]
    static let names = Dictionary(uniqueKeysWithValues: markers.map { ($0.value, $0.key) })
    let base = JSONPieceTokenizer()

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        let found = Self.markers.compactMap { marker in text.range(of: marker.key).map { ($0, marker.value) } }
            .min { $0.0.lowerBound < $1.0.lowerBound }
        guard let (range, id) = found else { return base.encode(text: text, addSpecialTokens: addSpecialTokens) }
        return base.encode(text: String(text[..<range.lowerBound]), addSpecialTokens: false) + [id]
            + encode(text: String(text[range.upperBound...]), addSpecialTokens: false)
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        tokenIds.map { id in
            if let name = Self.names[id] { return skipSpecialTokens ? "" : name }
            return base.decode(tokenIds: [id], skipSpecialTokens: skipSpecialTokens)
        }.joined()
    }

    func convertTokenToId(_ token: String) -> Int? { Self.markers[token] ?? base.convertTokenToId(token) }
    func convertIdToToken(_ id: Int) -> String? { (0..<256).contains(id) ? decode(tokenIds: [id], skipSpecialTokens: false) : nil }
    var bosToken: String? { nil }
    var eosToken: String? { base.eosToken }
    var unknownToken: String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        try base.applyChatTemplate(messages: messages, tools: tools, additionalContext: additionalContext)
    }
}

struct ChannelJSONInputProcessor: UserInputProcessor {
    func prepare(input: UserInput) throws -> LMInput {
        let tokenizer = ChannelJSONTokenizer()
        let messages = DefaultMessageGenerator().generate(from: input)
        let tokens = try tokenizer.applyChatTemplate(messages: messages, tools: nil, additionalContext: nil)
            + tokenizer.encode(text: "<|channel>thought\n", addSpecialTokens: false)
        return LMInput(tokens: MLXArray(tokens.map(Int32.init)))
    }
}
