import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

struct WidthTrace {
    let tokens: [Int]
    let rows: [MLXArray]

    func relativeDrift(from plain: WidthTrace) -> Float {
        zip(rows.prefix(tokens.count), plain.rows).map { row, reference in
            (MLX.abs(row - reference).max() / MLX.abs(reference).max()).item(Float.self)
        }.max() ?? .infinity
    }
}

enum WidthParity {
    static let relativeTolerance: Float = 1e-4
    static let maxTokens = 64
    static let prompts: [(name: String, tokens: [Int])] = [
        ("repeats", LookupFixture.prompt),
        ("code", TinyModel.tokens(LookupFixture.code)),
        ("chat", TinyModel.tokens(Conversation.firstTurn)),
    ]

    static func input(_ prompt: [Int]) -> LMInput {
        LMInput(tokens: MLXArray(prompt.map(Int32.init)))
    }

    static func plain(_ model: any LanguageModel, _ prompt: [Int], _ parameters: GenerateParameters) throws -> WidthTrace {
        let recorder = GreedyMarginRecorder()
        let iterator = try TokenIterator(
            input: input(prompt), model: model, parameters: parameters,
            components: GenerationComponents(logitProcessorFactory: { recorder }))
        return WidthTrace(tokens: Array(iterator), rows: recorder.rows)
    }

    static func expectParity(_ trace: WidthTrace, matches plain: WidthTrace, _ label: String, sourceLocation: SourceLocation = #_sourceLocation) {
        expectTokenSequence(trace.tokens, plain.tokens, sourceLocation: sourceLocation)
        #expect(trace.tokens.count == maxTokens, "\(label)", sourceLocation: sourceLocation)
        #expect(trace.rows.count >= trace.tokens.count && plain.rows.count >= trace.tokens.count, "\(label)", sourceLocation: sourceLocation)
        let drift = trace.relativeDrift(from: plain)
        #expect(drift < relativeTolerance, "\(label): max |Δlogit| / max |logit| at the emitted positions is \(drift)", sourceLocation: sourceLocation)
    }
}

@Suite("Greedy speculative decoding emits the plain decoder's tokens at every draft and verify width, and the logit rows it samples from stay within 1e-4 of plain decoding relative to the row's largest logit (#959, jesdga95/basalt#130/#131)", .serialized)
struct SpeculativeWidthParityTests {
    enum MTPCase: String, CaseIterable, Sendable {
        case qwenHead, qwenOracle, gemmaAssistant, gemmaOracle

        var family: TinyModel.Family { self == .qwenHead || self == .qwenOracle ? .qwen35 : .gemma4Unified }
        var isOracle: Bool { self == .qwenOracle || self == .gemmaOracle }

        func drafter(continuation: [Int], promptLength: Int) throws -> any MTPDrafterModel {
            switch self {
            case .qwenHead:
                return GreedyDraftingMTPDrafter(try MTPPromptCacheTests.head())
            case .gemmaAssistant:
                return GreedySharedKVDrafter(try Gemma4AssistantMTPTests.assistant())
            case .qwenOracle, .gemmaOracle:
                return OracleDrafter(continuation: continuation, promptLength: promptLength, requiresSharedTargetKV: self == .gemmaOracle)
            }
        }
    }

    static func lookup(
        _ model: any LanguageModel, _ prompt: [Int], parameters: GenerateParameters, options: LookupOptions, recorder: GreedyMarginRecorder?
    ) throws -> (trace: WidthTrace, telemetry: SpeculativeDecodingTelemetry?) {
        var iterator = try PromptLookupTokenIterator(
            prompt: PromptLookupTokenIterator.Prompt(input: WidthParity.input(prompt), history: prompt), model: model,
            cache: try model.newCache(parameters: parameters),
            decoding: DecodingSettings(processor: recorder, parameters: parameters), lookup: options)
        var tokens: [Int] = []
        while let token = iterator.next() { tokens.append(token) }
        return (WidthTrace(tokens: tokens, rows: recorder?.rows ?? []), iterator.speculativeDecodingTelemetry)
    }

    static func expectLookupParity(_ model: any LanguageModel, parameters: GenerateParameters, options: LookupOptions, label: String) throws {
        let width = try #require(options.maxDraftTokens)
        for prompt in WidthParity.prompts {
            let named = "\(label) \(prompt.name)"
            let plain = try WidthParity.plain(model, prompt.tokens, parameters)
            let greedy = try lookup(model, prompt.tokens, parameters: parameters, options: options, recorder: nil)
            let recorded = try lookup(model, prompt.tokens, parameters: parameters, options: options, recorder: GreedyMarginRecorder())
            expectTokenSequence(greedy.trace.tokens, plain.tokens)
            WidthParity.expectParity(recorded.trace, matches: plain, named)
            let telemetry = greedy.telemetry
            #expect((telemetry?.draftTokenCount ?? 0) <= width * (telemetry?.roundCount ?? 0), "\(named)")
            if prompt.name == "repeats" {
                #expect((telemetry?.acceptedDraftTokenCount ?? 0) > 0, "\(named): no draft was accepted, so no multi-row verify window was checked")
            }
        }
    }

    @Test("Prompt lookup, alone and with token recycling, capped at 1, 2, 4 and 8 draft tokens emits the plain greedy tokens on attention (Qwen3, sliding-window Gemma 4) and hybrid (Qwen3.5 GDN, LFM2 conv) fixtures, with every sampled logit row within tolerance",
          arguments: [TinyModel.Family.qwen3, .gemma4, .qwen35, .lfm2], [1, 2, 4, 8])
    func promptLookup(family: TinyModel.Family, width: Int) throws {
        let model = try TinyModel.make(family)
        let parameters = GenerateParameters(maxTokens: WidthParity.maxTokens, temperature: 0)
        for recycling in [false, true] {
            try Self.expectLookupParity(
                model, parameters: parameters,
                options: LookupOptions(speculative: true, recycling: recycling, draftConditions: .nominal, maxDraftTokens: width),
                label: "\(family) width \(width) recycling \(recycling)")
        }
    }

    @Test("At --kv-bits 4 from the first token, prompt lookup capped at 1, 2, 4 and 8 draft tokens emits the plain quantized decoder's tokens on an attention and a hybrid fixture, with every sampled logit row within tolerance of the plain quantized decoder",
          arguments: [false, true], [1, 2, 4, 8])
    func quantizedKVLookup(hybrid: Bool, width: Int) throws {
        let model = try PromptLookupQuantizedKVTests.model(hybrid: hybrid)
        let parameters = GenerateParameters(maxTokens: WidthParity.maxTokens, kvBits: 4, quantizedKVStart: 0, temperature: 0)
        try Self.expectLookupParity(
            model, parameters: parameters,
            options: LookupOptions(speculative: true, kvQuantization: parameters, draftConditions: .nominal, maxDraftTokens: width),
            label: "kv4 \(hybrid ? "hybrid" : "attention") width \(width)")
    }

    static func mtp(
        _ model: any LanguageModel, _ drafter: any MTPDrafterModel, _ prompt: [Int], blockSize: Int, recorder: GreedyMarginRecorder?
    ) throws -> (trace: WidthTrace, iterator: MTPSpeculativeTokenIterator) {
        let components = recorder.map { recorder in GenerationComponents(logitProcessorFactory: { recorder }) } ?? GenerationComponents()
        var iterator = try MTPSpeculativeTokenIterator(
            input: WidthParity.input(prompt), mainModel: model, drafter: drafter,
            parameters: GenerateParameters(maxTokens: WidthParity.maxTokens, temperature: 0), blockSize: blockSize, components: components)
        var tokens: [Int] = []
        while let token = iterator.next() { tokens.append(token) }
        return (WidthTrace(tokens: tokens, rows: recorder?.rows ?? []), iterator)
    }

    @Test("MTP verifying blocks of 2, 3 and 4 emits the plain greedy tokens on the Qwen3.5 GDN hybrid with its MTP head and on Gemma 4 with the assistant drafter, and with an oracle drafter whose drafts are all accepted so verify windows widen to the block; every sampled logit row stays within tolerance",
          arguments: MTPCase.allCases, [2, 3, 4])
    func mtpBlocks(mode: MTPCase, blockSize: Int) throws {
        let model = try TinyModel.make(mode.family)
        for prompt in WidthParity.prompts {
            let label = "\(mode) block \(blockSize) \(prompt.name)"
            let plain = try WidthParity.plain(model, prompt.tokens, GenerateParameters(maxTokens: WidthParity.maxTokens, temperature: 0))
            func drafter() throws -> any MTPDrafterModel { try mode.drafter(continuation: plain.tokens, promptLength: prompt.tokens.count) }
            let greedy = try Self.mtp(model, try drafter(), prompt.tokens, blockSize: blockSize, recorder: nil)
            let recorded = try Self.mtp(model, try drafter(), prompt.tokens, blockSize: blockSize, recorder: GreedyMarginRecorder())
            expectTokenSequence(greedy.trace.tokens, plain.tokens)
            WidthParity.expectParity(recorded.trace, matches: plain, label)
            let iterator = greedy.iterator
            #expect(iterator.blockSize == blockSize, "\(label)")
            #expect(iterator.passthroughReason == nil, "\(label)")
            #expect(iterator.proposedCount > 0, "\(label)")
            guard mode.isOracle else { continue }
            #expect(iterator.acceptedCount == iterator.proposedCount, "\(label)")
            let telemetry = try #require(iterator.speculativeDecodingTelemetry)
            #expect(blockSize == 2 || telemetry.draftTokenCount > telemetry.roundCount, "\(label): no round verified more than one draft")
        }
    }
}
