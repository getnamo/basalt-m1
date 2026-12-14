import Foundation
import Testing
import MLX
import MLXLMCommon
@testable import BasaltCore
@testable import BasaltInference

@Suite("Feature matrix: on every tiny family a feature leaves greedy output unchanged, or reports itself off and falls back (#327)", .serialized)
struct FeatureMatrixTests {
    enum Feature: String, CaseIterable, Sendable {
        case lookup, mtp, cacheBlend, kvZones, headSplit, headSplitZoned, quest, kvSharedRow

        func applies(to family: TinyModel.Family) -> Bool {
            switch self {
            case .lookup: ![.qwen35Moe, .qwen3Next, .lfm2Moe, .sigmoidMoe, .bailingHybrid, .rwkv7, .retnet, .xlstm, .mamba3Siso, .mamba3Mimo, .gdn2, .tttLinear, .tttMlp, .titans, .lact, .aliceAI, .raon1Nano, .raon1Mini, .qwen4, .qwen4Exp, .qwen4ExpLatent].contains(family)
            case .mtp: [.qwen35, .prism, .gemma4Unified, .aliceAI].contains(family)
            case .cacheBlend: [.qwen3, .qwen3HeadDim32].contains(family)
            case .kvZones: [.qwen3HeadDim32, .qwen3Next, .hunyuanV1Dense, .gemma4KEqV, .gemma4KEqV512].contains(family)
            case .headSplit, .headSplitZoned: [.qwen3HeadDim32, .qwen3Next, .hunyuanV1Dense].contains(family)
            case .quest: ![.gemma4, .gemma4Moe, .gemma4Unified, .flint, .inkling2Loop, .bailingHybrid, .rwkv7, .retnet, .xlstm, .mamba3Siso, .mamba3Mimo, .tttLinear, .tttMlp, .titans, .lact, .plt, .deepseekV3, .gigachatAudio, .raon1Nano, .raon1Mini, .qwen4, .qwen4Exp, .qwen4ExpLatent, .mirage].contains(family)
            case .kvSharedRow: [.gemma4KEqV, .gemma4KEqV512].contains(family)
            }
        }

        func makeEngine() -> MLXInferenceEngine {
            let bytes = FeatureMatrixTests.promptCacheBytes
            return switch self {
            case .lookup: MLXInferenceEngine(EngineConfiguration(promptCacheBytes: bytes, speculativeLookup: true))
            case .mtp: MLXInferenceEngine(EngineConfiguration(promptCacheBytes: bytes, mtp: true))
            case .cacheBlend: MLXInferenceEngine(EngineConfiguration(promptCacheBytes: bytes, cacheBlendRatio: 0.15))
            case .kvZones: MLXInferenceEngine(EngineConfiguration(promptCacheBytes: bytes, kvPrecision: .q8, kvZones: .standard))
            case .headSplit: MLXInferenceEngine(EngineConfiguration(promptCacheBytes: bytes, kvHeadSplit: 0.5))
            case .headSplitZoned: MLXInferenceEngine(EngineConfiguration(promptCacheBytes: bytes, kvPrecision: .k8v4, kvZones: .standard, kvHeadSplit: 0.5))
            case .quest: MLXInferenceEngine(EngineConfiguration(promptCacheBytes: bytes, questTopK: 2))
            case .kvSharedRow: MLXInferenceEngine(EngineConfiguration(promptCacheBytes: bytes, kvSharedRow: true))
            }
        }

        func prepare(_ engine: MLXInferenceEngine, _ container: ModelContainer, _ family: TinyModel.Family) async throws {
            switch self {
            case .mtp where family == .gemma4Unified:
                await engine.useMTPDrafter(in: container) { _ in try? Gemma4AssistantMTPTests.drafter() }
            case .mtp where family == .aliceAI:
                await engine.useMTPDrafter(in: container) { ctx in
                    guard let alice = ctx.model as? AliceAIModel else { return nil }
                    return withRandomState(MLXRandom.RandomState(seed: 9824)) {
                        GreedyDraftingMTPDrafter(AliceAIMTPDraftModel(alice.configuration))
                    }
                }
            case .mtp where applies(to: family):
                await engine.useMTPDrafter(in: container) { _ in try? GreedyDraftingMTPDrafter(MTPPromptCacheTests.head()) }
            case .kvZones: await engine.probeKVZones()
            case .headSplit: try await FeatureMatrixTests.probeHeads(engine, storingScores: applies(to: family))
            case .headSplitZoned:
                await engine.probeKVZones()
                try await FeatureMatrixTests.probeHeads(engine, storingScores: applies(to: family))
            case .quest: await engine.probeQuest()
            case .kvSharedRow: await engine.probeKEqVRow(config: try JSONSerialization.jsonObject(with: Data(family.config.utf8)) as? [String: Any])
            case .lookup, .mtp, .cacheBlend: break
            }
        }

        func reportsOn(_ engine: MLXInferenceEngine, _ replies: [GenerationResponse]) async -> Bool {
            switch self {
            case .lookup, .mtp: return replies.contains { $0.draftTokens != nil }
            case .cacheBlend:
                let store = await engine.cacheBlend
                return (store?.chunkCount ?? 0) > 0
            case .kvZones: return await engine.supportsKVZones
            case .headSplit: return await engine.kvHeadMask != nil
            case .headSplitZoned:
                let (mask, zones) = await (engine.kvHeadMask, engine.supportsKVZones)
                return mask != nil && zones
            case .quest: return await engine.questApplies
            case .kvSharedRow:
                let leasedRows = await engine.readPromptCaches { !$0.rowTemplates.isEmpty }
                return await engine.kvSharedRowApplies && leasedRows
            }
        }
    }

    static let promptCacheBytes = 1 << 26
    static let families = TinyModel.Family.allCases.filter { $0 != .qwen3Small && $0.decodesTokenByToken && $0.joinsSweeps }

    static var turns: [GenerationRequest] {
        [greedy(Conversation.firstTurn, key: nil, maxTokens: 16), greedy(Conversation.firstTurn, key: "matrix", maxTokens: 16),
         greedy(Conversation.afterToolCall, key: "matrix")]
    }

    static func run(_ family: TinyModel.Family, _ feature: Feature?) async throws -> (engine: MLXInferenceEngine, replies: [GenerationResponse]) {
        let container = try TinyModel.container(family)
        let engine = feature?.makeEngine() ?? MLXInferenceEngine(EngineConfiguration(promptCacheBytes: promptCacheBytes))
        await engine.attach(container)
        try await feature?.prepare(engine, container, family)
        var replies: [GenerationResponse] = []
        for request in turns { replies.append(try await engine.generate(request: request)) }
        return (engine, replies)
    }

    static func probeHeads(_ engine: MLXInferenceEngine, storingScores: Bool) async throws {
        let directory = FileManager.default.temporaryDirectory.appending(path: "feature-matrix-\(UUID().uuidString)")
        let stored = KVHeadClassifier.storedSelection(for: directory, ratio: 0.5)
        defer { try? FileManager.default.removeItem(at: stored) }
        if storingScores {
            try FileManager.default.createDirectory(at: stored.deletingLastPathComponent(), withIntermediateDirectories: true)
            let selection = KVHeadSelection(mask: KVHeadMask(retrieval: Array(repeating: [0], count: 4)), meanKL: 0, answersKept: true)
            try JSONEncoder().encode(selection).write(to: stored)
        }
        await engine.probeKVHeads(directory: directory)
    }

    @Test("A plain first turn, a cached first turn and a second turn reusing it decode the same greedy text with the feature on; the feature reports itself on exactly where it applies",
          .timeLimit(.minutes(1)), arguments: families, Feature.allCases)
    func featureLeavesGreedyOutputUnchanged(family: TinyModel.Family, feature: Feature) async throws {
        let plain = try await Self.run(family, nil).replies
        let (engine, replies) = try await Self.run(family, feature)
        #expect(replies.map(\.generatedText) == plain.map(\.generatedText))
        let applies = feature.applies(to: family)
        let reported = await feature.reportsOn(engine, replies)
        if feature == .lookup {
            #expect(applies || !reported, "lookup drafted on \(family), which it must decode plainly")
        } else {
            #expect(reported == applies, "\(feature) on \(family) reported \(reported ? "on" : "off")")
        }
        if feature == .cacheBlend || feature == .kvSharedRow || feature == .mtp {
            #expect(replies.map(\.cachedPromptTokens) == plain.map(\.cachedPromptTokens))
        }
    }

    @Test("Four concurrent requests decoded in one batch each get their solo greedy text, sliding-window families included (#319, #255)",
          .timeLimit(.minutes(1)), arguments: families.filter { ![.inkling2Loop, .rwkv7, .retnet, .xlstm, .mamba3Siso, .mamba3Mimo, .tttLinear, .tttMlp, .titans, .lact, .plt, .aliceAI, .raon1Nano, .raon1Mini, .qwen4, .qwen4Exp, .qwen4ExpLatent, .moshi, .mirage].contains($0) })
    func batchedDecodeMatchesSolo(family: TinyModel.Family) async throws {
        let expected = try await BatchedRoutingTests.solo(4, family: family)
        let engine = await BatchFixture.engine(try TinyModel.make(family), id: "tiny-\(family)", batchSlots: 4)
        let orchestrator = ModelOrchestratorActor(engine: engine, telemetry: TelemetryTracker(), gate: GenerationGate(maxConcurrent: 4))
        #expect(try await BatchedRoutingTests.concurrently(orchestrator, count: 4).map(\.text) == expected)
        #expect(await engine.batchedRows == 4)
    }
}
