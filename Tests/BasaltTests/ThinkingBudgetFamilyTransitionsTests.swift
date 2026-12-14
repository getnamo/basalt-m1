import Foundation
import Testing
import MLX
import MLXLMCommon
@testable import BasaltCore
@testable import BasaltInference

private struct PromptTokenProcessor<T: MLXLMCommon.Tokenizer>: UserInputProcessor {
    let tokenizer: T

    func prepare(input: UserInput) throws -> LMInput {
        let messages = DefaultMessageGenerator().generate(from: input)
        let tokens = try tokenizer.applyChatTemplate(messages: messages, tools: nil, additionalContext: nil)
        return LMInput(tokens: MLXArray(tokens.map(Int32.init)))
    }
}

private struct MistralThinkTokenizer: MLXLMCommon.Tokenizer {
    static let endOfTurn = 249
    static let open = 250
    static let close = 251
    static let markers = ["[THINK]": open, "[/THINK]": close]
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

private struct InklingThinkTokenizer: MLXLMCommon.Tokenizer {
    static let messageModel = 144
    static let thinking = 61
    static let endMessage = 202
    static let text = 241
    static let endSampling = 191
    static let toolJSON = 141
    static let markers = [
        "<|message_model|>": messageModel,
        "<|content_thinking|>": thinking,
        "<|end_message|>": endMessage,
        "<|content_text|>": text,
        "<|content_model_end_sampling|>": endSampling,
        "<|content_invoke_tool_json|>": toolJSON,
    ]
    static let names = Dictionary(uniqueKeysWithValues: markers.map { ($0.value, $0.key) })
    static let promptTokens = [
        11, 48, 85, 122, 159, 196, 233, 20, 57, 94, 131, 168, 205, 242, 29, 66, 103, 140, 177, 214,
        1, 38, 75, 112, 149, 186, 223, 10, 47, 84, 121, 158, 195, 232, 19, 56, 93, 130, 167, 204,
    ]

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        var ids: [Int] = []
        var rest = Substring(text)
        while let first = rest.first {
            if let (marker, id) = Self.markers.first(where: { rest.hasPrefix($0.key) }) {
                ids.append(id)
                rest = rest.dropFirst(marker.count)
            } else {
                ids += String(first).unicodeScalars.map { Int($0.value) % 256 }
                rest = rest.dropFirst()
            }
        }
        return ids
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        tokenIds.compactMap { id in
            if let name = Self.names[id] { return skipSpecialTokens ? nil : name }
            return String(UnicodeScalar(UInt8(id)))
        }.joined()
    }

    func convertTokenToId(_ token: String) -> Int? { Self.markers[token] }
    func convertIdToToken(_ id: Int) -> String? { Self.names[id] ?? String(UnicodeScalar(UInt8(id))) }
    var bosToken: String? { nil }
    var eosToken: String? { "<|content_model_end_sampling|>" }
    var unknownToken: String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        Self.promptTokens
    }
}

@Suite("Validated forced-close thinking budget transitions for Nemotron, Mistral, and Inkling 2 (#922)", .serialized)
struct ThinkingBudgetFamilyTransitionsTests {

    private static func engine<T: MLXLMCommon.Tokenizer>(
        id: String,
        family: TinyModel.Family = .qwen3Small,
        reasoning: ReasoningConfig?,
        profile: any ModelProfile,
        tokenizer: T
    ) async throws -> MLXInferenceEngine {
        let engine = MLXInferenceEngine()
        await engine.attach(ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: id, reasoningConfig: reasoning),
            model: try TinyModel.make(family),
            processor: PromptTokenProcessor(tokenizer: tokenizer),
            tokenizer: tokenizer)), profile: profile)
        return engine
    }

    @Test("Nemotron (<think> … </think>) stops thinking at the budget, injects its transition, closes the frame, and answers cleanly")
    func nemotronBudgetForcesTheTransition() async throws {
        let engine = try await ThinkingModel.engine(
            reasoning: nil, profile: NemotronProfile(switchesThinkingInConversation: false))
        let transition = try #require(MLXInferenceEngine.nemotronReasoning.budgetTransition).beforeEndDelimiter
        let budget = 6
        let free = try await engine.generate(request: ThinkingModel.request(budget: nil, maxTokens: 200))
        let budgeted = try await engine.generate(request: ThinkingModel.request(budget: budget, maxTokens: 200))

        #expect(scalars(free.reasoningText).count > budget + 20)
        let reasoning = try #require(budgeted.reasoningText)
        #expect(scalars(reasoning) == Array(scalars(free.reasoningText).prefix(budget)) + scalars(transition))
        #expect(!budgeted.generatedText.isEmpty)
        #expect(!budgeted.generatedText.contains("</think>"))
        #expect(budgeted.generatedText.first?.isNewline == false)
        #expect(budgeted.reasoningTokens == budget + scalars(transition).count)
        #expect(budgeted.reasoningTurn?.hitTokenBudgetBeforeClose == true)
    }

    @Test("Mistral ([THINK] … [/THINK]) enforces the budget both via MistralProfile and via checkpoint reasoning config under GenericProfile")
    func mistralBudgetForcesTheTransition() async throws {
        let transition = try #require(MLXInferenceEngine.mistralReasoning.budgetTransition).beforeEndDelimiter
        let checkpointConfig = ReasoningConfig(
            startDelimiter: "[THINK]", endDelimiter: "[/THINK]", promptStrategy: .alwaysOn, isSpecialToken: true)
        let cases: [(ReasoningConfig?, any ModelProfile)] = [
            (nil, MistralProfile()),
            (checkpointConfig, GenericProfile()),
        ]
        for (reasoningConfig, profile) in cases {
            let engine = try await Self.engine(
                id: "tiny-mistral",
                reasoning: reasoningConfig, profile: profile, tokenizer: MistralThinkTokenizer())
            let budget = 6
            let free = try await engine.generate(request: ThinkingModel.request(budget: nil, maxTokens: 200))
            let budgeted = try await engine.generate(request: ThinkingModel.request(budget: budget, maxTokens: 200))

            #expect(scalars(free.reasoningText).count > budget + 20)
            let reasoning = try #require(budgeted.reasoningText)
            #expect(scalars(reasoning) == Array(scalars(free.reasoningText).prefix(budget)) + scalars(transition))
            #expect(!budgeted.generatedText.isEmpty)
            #expect(!budgeted.generatedText.contains("[/THINK]"))
            #expect(budgeted.reasoningTokens == budget + scalars(transition).count)
            #expect(budgeted.reasoningTurn?.hitTokenBudgetBeforeClose == true)
        }
    }

    @Test("Inkling 2 (<|content_thinking|> … <|end_message|><|message_model|><|content_text|>) closes the frame at the budget and answers")
    func inklingBudgetForcesTheTransition() async throws {
        let engine = try await Self.engine(
            id: "tiny-inkling2", family: .inkling2Loop,
            reasoning: nil, profile: InklingProfile(), tokenizer: InklingThinkTokenizer())
        let transition = try #require(MLXInferenceEngine.inklingReasoning.budgetTransition).beforeEndDelimiter
        let budget = 4
        let free = try await engine.generate(request: ThinkingModel.request(budget: nil, maxTokens: 16))
        let budgeted = try await engine.generate(request: ThinkingModel.request(budget: budget, maxTokens: 120))

        #expect(free.generatedText.isEmpty)
        #expect(scalars(free.reasoningText).count > budget + 4)
        let reasoning = try #require(budgeted.reasoningText)
        #expect(scalars(reasoning) == Array(scalars(free.reasoningText).prefix(budget)) + scalars(transition))
        #expect(!budgeted.generatedText.isEmpty)
        #expect(!budgeted.generatedText.contains("<|end_message|>"))
        #expect(!budgeted.generatedText.contains("<|message_model|>"))
        #expect(!budgeted.generatedText.contains("<|content_model_end_sampling|>"))
        #expect(budgeted.reasoningTokens == budget + scalars(transition).count)
        #expect(budgeted.reasoningTurn?.hitTokenBudgetBeforeClose == true)
    }

    @Test("Profile routing, budgetClosing, and GenericProfile <think> exclusion hold for Nemotron, Mistral, and Inkling 2")
    func protocolSelectionAndClosingInvariants() {
        for modelType in ["mistral", "mistral3", "ministral3"] {
            let profile = ModelProfileRegistry.profile(forModelType: modelType)
            #expect(profile is MistralProfile)
            #expect(profile.thinkingMarkers.open == ["[THINK]"] && profile.thinkingMarkers.close == ["[/THINK]"])
        }
        let budgeted = ThinkingModel.request(budget: 8, maxTokens: 200)
        let unbudgeted = ThinkingModel.request(budget: nil, maxTokens: 200)
        let notice = MLXInferenceEngine.budgetTransitionNotice
        let nemotronV2 = NemotronProfile(switchesThinkingInConversation: true)
        let mistralRaw = ReasoningConfig(
            startDelimiter: "[THINK]", endDelimiter: "[/THINK]", promptStrategy: .alwaysOn, isSpecialToken: true)

        #expect(MLXInferenceEngine.reasoningProtocol(for: nemotronV2)?.endDelimiter == "</think>")
        #expect(MLXInferenceEngine.reasoningProtocol(for: MistralProfile())?.endDelimiter == "[/THINK]")
        #expect(MLXInferenceEngine.reasoningProtocol(for: InklingProfile())?.endDelimiter == "<|end_message|>")
        #expect(MLXInferenceEngine.reasoningProtocol(for: InklingProfile())?.budgetTransition?.afterEndDelimiter
            == "<|message_model|><|content_text|>")

        #expect(MLXInferenceEngine.budgetClosing(budgeted, profile: nemotronV2) == notice)
        #expect(MLXInferenceEngine.budgetClosing(budgeted, profile: MistralProfile()) == notice)
        #expect(MLXInferenceEngine.budgetClosing(budgeted, profile: InklingProfile()) == notice)
        #expect(MLXInferenceEngine.budgetClosing(budgeted, profile: GenericProfile(), reasoning: mistralRaw) == notice)
        #expect(MLXInferenceEngine.budgetClosing(unbudgeted, profile: InklingProfile()) == nil)

        #expect(MLXInferenceEngine.budgetTransition(for: mistralRaw, profile: GenericProfile())?.beforeEndDelimiter == notice)
        #expect(MLXInferenceEngine.budgetTransition(for: QwenReasoningProtocol.tagged, profile: GenericProfile()) == nil)
        #expect(MLXInferenceEngine.budgetClosing(budgeted, profile: GenericProfile(), reasoning: QwenReasoningProtocol.tagged) == nil)
        #expect(MLXInferenceEngine.reasoningProtocol(for: GenericProfile()) == nil)
    }

    private static func tokensAfterClose(
        family: TinyModel.Family = .qwen3Small,
        prompt: [Int],
        components: GenerationComponents,
        closer: Int,
        maxTokens: Int
    ) throws -> [Int] {
        let iterator = try TokenIterator(
            input: LMInput(tokens: MLXArray(prompt.map(Int32.init))),
            model: try TinyModel.make(family),
            parameters: GenerateParameters(maxTokens: maxTokens, temperature: 0),
            components: components)
        let emitted = Array(iterator)
        let index = try #require(emitted.firstIndex(of: closer))
        return Array(emitted.dropFirst(index + 1))
    }

    private static func assertReopenBlocked<T: MLXLMCommon.Tokenizer>(
        family: TinyModel.Family = .qwen3Small,
        budget: Int,
        maxTokens: Int,
        reasoning: ReasoningConfig,
        profile: any ModelProfile,
        tokenizer: T
    ) throws {
        let opener = try #require(tokenizer.convertTokenToId(reasoning.startDelimiter))
        let closer = try #require(tokenizer.convertTokenToId(reasoning.endDelimiter))
        let bias = ReopenBias(opener: opener, closer: closer)
        let biased = GenerationComponents(logitProcessorFactory: { bias })
        let transition = MLXInferenceEngine.budgetTransition(for: reasoning, profile: profile)
        let unguarded = try biased.applyingThinkingBudget(
            ThinkingBudgetConfiguration(maximumTokenCount: budget, transitionOverride: transition),
            reasoning: reasoning, tokenizer: tokenizer)
        let guarded = try MLXInferenceEngine.applyingThinkingBudget(
            ThinkingModel.request(budget: budget, maxTokens: maxTokens), to: biased,
            parameters: GenerateParameters(maxTokens: maxTokens, temperature: 0),
            reasoning: reasoning, tokenizer: tokenizer, profile: profile)
        let prompt = try tokenizer.applyChatTemplate(
            messages: [["role": "user", "content": ThinkingModel.prompt]], tools: nil, additionalContext: nil)

        let unguardedAfter = try tokensAfterClose(
            family: family, prompt: prompt, components: unguarded, closer: closer, maxTokens: maxTokens)
        let guardedAfter = try tokensAfterClose(
            family: family, prompt: prompt, components: guarded, closer: closer, maxTokens: maxTokens)
        #expect(unguardedAfter.contains(opener))
        #expect(!guardedAfter.contains(opener))
        let visible = tokenizer.decode(tokenIds: guardedAfter, skipSpecialTokens: true)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        #expect(!visible.isEmpty)
    }

    @Test("After the budget forces the close, Nemotron, Mistral, and Inkling 2 mask their opener for the rest of the turn (#962)")
    func forcedCloseIsNotReopenedAcrossFamilies() throws {
        try Self.assertReopenBlocked(
            budget: 6, maxTokens: 200,
            reasoning: MLXInferenceEngine.nemotronReasoning,
            profile: NemotronProfile(switchesThinkingInConversation: false),
            tokenizer: ThinkTokenizer())
        try Self.assertReopenBlocked(
            budget: 6, maxTokens: 200,
            reasoning: MLXInferenceEngine.mistralReasoning,
            profile: MistralProfile(),
            tokenizer: MistralThinkTokenizer())
        try Self.assertReopenBlocked(
            family: .inkling2Loop, budget: 4, maxTokens: 160,
            reasoning: MLXInferenceEngine.inklingReasoning,
            profile: InklingProfile(),
            tokenizer: InklingThinkTokenizer())
    }
}

extension ThinkingBudgetFamilyTransitionsTests {
    @Test("Inkling 2 with reasoning_effort=none or enable_thinking=false suppresses <|content_thinking|> from token 0 (#922)")
    func inklingReasoningEffortNoneSuppressesThinking() async throws {
        let engine = try await Self.engine(
            id: "tiny-inkling2-none", family: .inkling2Loop,
            reasoning: nil, profile: InklingProfile(), tokenizer: InklingThinkTokenizer())
        let free = try await engine.generate(request: ThinkingModel.request(budget: nil, maxTokens: 16))
        #expect((free.reasoningTokens ?? 0) > 0)

        var effortNone = ThinkingModel.request(budget: nil, maxTokens: 16)
        effortNone.reasoningEffort = "none"
        let noneResult = try await engine.generate(request: effortNone)
        #expect((noneResult.reasoningTokens ?? 0) == 0)
        #expect(noneResult.reasoningText == nil)

        var disabled = ThinkingModel.request(budget: nil, maxTokens: 16)
        disabled.enableThinking = false
        let disabledResult = try await engine.generate(request: disabled)
        #expect((disabledResult.reasoningTokens ?? 0) == 0)
        #expect(disabledResult.reasoningText == nil)
    }
}
