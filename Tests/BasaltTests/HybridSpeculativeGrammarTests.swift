import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

private struct DeterministicGrammarMaskProcessor: ForcedTokenSource {
    let vocabSize: Int
    let allowedPerStep: [[Int]]
    let forcedAtStep: [Int: [Int]]
    var step = 0

    mutating func prompt(_ prompt: MLXArray) {}

    func process(logits: MLXArray) -> MLXArray {
        let allowed = allowedPerStep[step % allowedPerStep.count]
        var mask = Array(repeating: Float(-1e9), count: vocabSize)
        for token in allowed where token >= 0 && token < vocabSize {
            mask[token] = 0
        }
        let bias = MLXArray(mask).reshaped(1, vocabSize).asType(logits.dtype)
        return logits + bias
    }

    mutating func didSample(token: MLXArray) {
        step += 1
    }

    mutating func takeForcedTokens(limit: Int) -> [Int] {
        guard let forced = forcedAtStep[step], !forced.isEmpty, limit > 0 else { return [] }
        return Array(forced.prefix(limit))
    }

    mutating func didSampleForced(_ token: MLXArray) {
        step += 1
    }
}

private struct RecurrentLayerState {
    let conv: MLXArray?
    let ssm: MLXArray?
    let offset: Int
}

private struct HybridRunSnapshot {
    let tokens: [Int]
    let midRecurrent: [RecurrentLayerState]
    let endRecurrent: [RecurrentLayerState]
    let endAttentionOffsets: [Int]
    let drafted: Int
    let accepted: Int
    let replayRounds: Int
    let forcedTokens: Int
}

@Suite("Speculative decoding + structured output preserves recurrent state on Gated DeltaNet and Mamba hybrids (#944)", .serialized)
struct HybridSpeculativeGrammarTests {
    static let promptTokens: [Int] = [
        10, 20, 30, 40, 50, 60, 70, 80,
        10, 20, 30, 40, 51, 61, 71, 81,
        10, 20, 30, 40, 52, 62, 72, 82,
        99,
    ]

    static let allowedSchedule: [[Int]] = [
        [10],
        [20],
        [30],
        [40],
        [53, 54, 55],
        [10],
        [20],
        [30],
        [40],
        [63, 64, 65],
    ]

    static let forcedSchedule: [Int: [Int]] = [
        5: [10, 20, 30, 40],
    ]

    @Test("GenerationPlan refuses MTP when constrained (even with lookup off) and allows speculative lookup on dense hybrids (#944)")
    func generationPlanCompatibilityMatrix() throws {
        for modelType in ["qwen3_5", "nemotron_h"] {
            let caps = try #require(ModelCapabilities.of(modelType: modelType))
            var settings = GenerationPlan.Settings()
            settings.capabilities = caps
            settings.speculativeLookup = true
            let request = GenerationRequest(prompt: "test")

            let constrainedLookup = GenerationPlan.make(
                request, settings,
                GenerationPlan.Facts(promptTokens: 32, constrained: true, hasMTPDrafter: true, modelIsHybrid: true, modelHasRecurrentState: true))
            #expect(!constrainedLookup.drafts, "\(modelType) must disable MTP when constrained")
            #expect(constrainedLookup.speculativeLookup, "\(modelType) allows prompt-lookup under constraints")

            var noLookup = settings
            noLookup.speculativeLookup = false
            let constrainedMTPNoLookup = GenerationPlan.make(
                request, noLookup,
                GenerationPlan.Facts(promptTokens: 32, constrained: true, hasMTPDrafter: true, modelIsHybrid: true, modelHasRecurrentState: true))
            #expect(!constrainedMTPNoLookup.drafts, "\(modelType) must disable MTP when constrained even with lookup off")

            let unconstrainedMTP = GenerationPlan.make(
                request, noLookup,
                GenerationPlan.Facts(promptTokens: 32, constrained: false, hasMTPDrafter: true, modelIsHybrid: true, modelHasRecurrentState: true))
            #expect(unconstrainedMTP.drafts == caps.allows(.mtp))
        }

        var rwkvSettings = GenerationPlan.Settings()
        rwkvSettings.capabilities = try #require(ModelCapabilities.of(modelType: "rwkv7"))
        rwkvSettings.speculativeLookup = true
        let rwkvPlan = GenerationPlan.make(
            GenerationRequest(prompt: "test"), rwkvSettings,
            GenerationPlan.Facts(promptTokens: 32, constrained: true, hasMTPDrafter: false, modelIsHybrid: true, modelHasRecurrentState: true))
        #expect(!rwkvPlan.speculativeLookup && !rwkvPlan.drafts)

        let moeModel = try TinyModel.make(.qwen35Moe)
        let moeCache = try moeModel.newCache(parameters: nil)
        #expect(!PromptLookupTokenIterator.supports(moeCache, routesExperts: PromptLookupTokenIterator.routesExperts(moeModel)))
    }

    @Test("Greedy lookup, recycling, and grammar jump-forward preserve MambaCache recurrent state across forced rejections and match constrained baseline (#944)",
          arguments: [TinyModel.Family.qwen35, .nemotronH])
    func greedySpeculativeGrammarParityAndStateEquality(family: TinyModel.Family) throws {
        let model = try TinyModel.make(family)
        let totalSteps = 14
        let midStep = 6
        let baseline = try Self.runConstrained(
            model: model, totalSteps: totalSteps, midStep: midStep,
            lookup: LookupOptions(speculative: false, recycling: false, jumpForward: false, routesExperts: false),
            withJumpSchedule: false, sampler: ArgMaxSampler())

        let modes: [(label: String, lookup: LookupOptions, jump: Bool)] = [
            ("lookup+mask", LookupOptions(speculative: true, recycling: false, jumpForward: false, routesExperts: false), false),
            ("lookup+recycling+mask", LookupOptions(speculative: true, recycling: true, jumpForward: false, routesExperts: false), false),
            ("lookup+mask+jump", LookupOptions(speculative: true, recycling: false, jumpForward: true, routesExperts: false), true),
            ("lookup+recycling+mask+jump", LookupOptions(speculative: true, recycling: true, jumpForward: true, routesExperts: false), true),
        ]
        for (label, opts, usesJump) in modes {
            let ref = usesJump
                ? try Self.runConstrained(
                    model: model, totalSteps: totalSteps, midStep: midStep,
                    lookup: LookupOptions(speculative: false, recycling: false, jumpForward: true, routesExperts: false),
                    withJumpSchedule: true, sampler: ArgMaxSampler())
                : baseline
            let spec = try Self.runConstrained(
                model: model, totalSteps: totalSteps, midStep: midStep,
                lookup: opts, withJumpSchedule: usesJump, sampler: ArgMaxSampler())
            #expect(spec.tokens == ref.tokens, "\(family) \(label): greedy token mismatch")
            #expect(spec.drafted > 0 && spec.accepted < spec.drafted && spec.replayRounds > 0,
                    "\(family) \(label): expected forced rejection + replay (drafted=\(spec.drafted) accepted=\(spec.accepted) replays=\(spec.replayRounds))")
            if usesJump {
                #expect(spec.forcedTokens > 0, "\(family) \(label): expected grammar jump-forward forced tokens")
            }
            Self.expectRecurrentEqual(spec.midRecurrent, ref.midRecurrent, label: "\(family) \(label) mid@\(midStep)")
            Self.expectRecurrentEqual(spec.endRecurrent, ref.endRecurrent, label: "\(family) \(label) end@\(totalSteps)")
            #expect(spec.endAttentionOffsets == ref.endAttentionOffsets, "\(family) \(label): attention KV offset mismatch")
        }
    }

    @Test("Seeded T > 0 speculative lookup + grammar mask preserves recurrent state after rejections on hybrids (#944)",
          arguments: [TinyModel.Family.qwen35, .nemotronH])
    func temperatureSpeculativeGrammarStateStability(family: TinyModel.Family) throws {
        let model = try TinyModel.make(family)
        let totalSteps = 12
        let midStep = 6
        let spec = try withRandomState(MLXRandom.RandomState(seed: 42)) {
            try Self.runConstrained(
                model: model, totalSteps: totalSteps, midStep: midStep,
                lookup: LookupOptions(speculative: true, recycling: false, jumpForward: false, routesExperts: false),
                withJumpSchedule: false, sampler: CategoricalSampler(temperature: 0.8))
        }
        #expect(spec.tokens.count == totalSteps)
        #expect(spec.drafted > 0 && spec.replayRounds > 0, "\(family) T=0.8 expected rejection + replay")
        let replayRef = try Self.forwardExactSequence(model: model, tokens: Self.promptTokens + spec.tokens)
        Self.expectRecurrentEqual(spec.endRecurrent, replayRef, label: "\(family) T=0.8 vs exact teacher-forced sequence")
    }
}

extension HybridSpeculativeGrammarTests {
    private static func runConstrained(
        model: any LanguageModel,
        totalSteps: Int,
        midStep: Int,
        lookup: LookupOptions,
        withJumpSchedule: Bool,
        sampler: any LogitSampler
    ) throws -> HybridRunSnapshot {
        let input = LMInput(tokens: MLXArray(promptTokens.map(Int32.init)))
        let cache = try model.newCache(parameters: nil)
        let processor = DeterministicGrammarMaskProcessor(
            vocabSize: 256,
            allowedPerStep: allowedSchedule,
            forcedAtStep: withJumpSchedule ? forcedSchedule : [:])
        let decoding = DecodingSettings(
            processor: processor, sampler: sampler, prefill: PrefillParameters(), maxTokens: totalSteps)
        var iter = try PromptLookupTokenIterator(
            prompt: .init(input: input, history: promptTokens),
            model: model, cache: cache, decoding: decoding, lookup: lookup)
        var tokens: [Int] = []
        var midRecurrent: [RecurrentLayerState] = []
        while let tok = iter.next() {
            tokens.append(tok)
            if tokens.count == midStep {
                midRecurrent = snapshotRecurrent(iter.cache)
            }
        }
        let endRecurrent = snapshotRecurrent(iter.cache)
        let attnOffsets = iter.cache.compactMap { ($0 as? MambaCache) == nil ? $0.offset : nil }
        let tel = iter.speculativeDecodingTelemetry
        return HybridRunSnapshot(
            tokens: tokens,
            midRecurrent: midRecurrent,
            endRecurrent: endRecurrent,
            endAttentionOffsets: attnOffsets,
            drafted: tel?.draftTokenCount ?? 0,
            accepted: tel?.acceptedDraftTokenCount ?? 0,
            replayRounds: iter.replayRounds,
            forcedTokens: iter.forcedTokensCount)
    }

    private static func forwardExactSequence(
        model: any LanguageModel,
        tokens: [Int]
    ) throws -> [RecurrentLayerState] {
        let cache = try model.newCache(parameters: nil)
        let input = LMInput.Text(tokens: MLXArray(tokens.dropLast().map(Int32.init)))
        let out = model(input[text: .newAxis], cache: cache, state: nil)
        eval([out.logits] + cache.flatMap { $0.innerState() })
        return snapshotRecurrent(cache)
    }

    private static func snapshotRecurrent(_ cache: [KVCache]) -> [RecurrentLayerState] {
        cache.compactMap { $0 as? MambaCache }.map { layer in
            let conv = layer[0].map { $0 + MLXArray(0, dtype: $0.dtype) }
            let ssm = layer[1].map { $0 + MLXArray(0, dtype: $0.dtype) }
            if let conv { eval(conv) }
            if let ssm { eval(ssm) }
            return RecurrentLayerState(conv: conv, ssm: ssm, offset: layer.offset)
        }
    }

    private static func expectRecurrentEqual(
        _ lhs: [RecurrentLayerState],
        _ rhs: [RecurrentLayerState],
        label: String
    ) {
        #expect(lhs.count == rhs.count && !lhs.isEmpty, "\(label): recurrent layer count mismatch")
        for (idx, (a, b)) in zip(lhs, rhs).enumerated() {
            #expect(a.offset == b.offset, "\(label) layer \(idx): offset \(a.offset) != \(b.offset)")
            if let ac = a.conv, let bc = b.conv {
                let gap = abs(ac.asType(.float32) - bc.asType(.float32)).max().item(Float.self)
                #expect(gap <= 1e-3, "\(label) layer \(idx): conv state gap \(gap)")
            }
            if let asSsm = a.ssm, let bsSsm = b.ssm {
                let gap = abs(asSsm.asType(.float32) - bsSsm.asType(.float32)).max().item(Float.self)
                #expect(gap <= 1e-3, "\(label) layer \(idx): ssm state gap \(gap)")
            }
        }
    }
}
