import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference

final class OracleDrafter: Module, MTPDrafterModel {
    let continuation: [Int]
    let promptLength: Int
    let requiresSharedTargetKV: Bool

    init(continuation: [Int], promptLength: Int, requiresSharedTargetKV: Bool = true) {
        self.continuation = continuation
        self.promptLength = promptLength
        self.requiresSharedTargetKV = requiresSharedTargetKV
        super.init()
    }

    func draftBlock(target _: any LanguageModel, input: MTPDraftInput, sampler _: any LogitSampler) -> MLXArray {
        let start = input.queryOffset - promptLength + 1
        let ids = (start ..< start + input.blockSize - 1).map { continuation.indices.contains($0) ? continuation[$0] : 0 }
        return MLXArray(ids.map(Int32.init)).reshaped([1, ids.count]).asType(input.lastToken.dtype)
    }
}

@Suite("Gemma 4 assistant drafting keeps the prompt cache and accepts drafts that match (#935)", .serialized)
struct Gemma4AssistantMTPDecodeTests {
    @Test("A follow-up turn with --mtp on Gemma 4 leases the stored prefix, prefills only its tail, still drafts and answers like plain decoding",
          arguments: Gemma4AssistantMTPTests.targets)
    func warmTurnReusesPrefix(family: TinyModel.Family) async throws {
        let config = Gemma4AssistantMTPTests.drafterConfig(for: family)
        func run(drafting: Bool) async throws -> [GenerationResponse] {
            let engine = MLXInferenceEngine(EngineConfiguration(promptCacheBytes: 1 << 26, mtp: drafting))
            let container = try TinyModel.container(family)
            await engine.attach(container)
            if drafting {
                await engine.useMTPDrafter(in: container) { _ in try? GreedySharedKVDrafter(Gemma4AssistantMTPTests.assistant(config)) }
            }
            return [
                try await engine.generate(request: greedy(Conversation.firstTurn, key: "ns", maxTokens: 24)),
                try await engine.generate(request: greedy(Conversation.afterToolCall, key: "ns", maxTokens: 24)),
            ]
        }
        let plain = try await run(drafting: false)
        let drafted = try await run(drafting: true)
        #expect(drafted.map(\.generatedText) == plain.map(\.generatedText))
        #expect(drafted.map(\.cachedPromptTokens) == plain.map(\.cachedPromptTokens))
        #expect(drafted.first?.cachedPromptTokens == 0)
        #expect((drafted.last?.cachedPromptTokens ?? 0) > 0)
        #expect(drafted.allSatisfy { ($0.draftTokens ?? 0) > 0 })
    }

    @Test("An oracle that proposes the target's own greedy continuation has every draft accepted, rounds widen past one draft so the sliding window advances several positions per verify, and the tokens equal plain decoding",
          arguments: Gemma4AssistantMTPTests.targets)
    func oracleDraftsAreAllAccepted(family: TinyModel.Family) throws {
        let target = try TinyModel.make(family)
        let (prompt, parameters) = (Gemma4AssistantMTPTests.prompt, Gemma4AssistantMTPTests.parameters(0))
        let expected = Array(IteratorSequence(try TokenIterator(input: prompt, model: target, parameters: parameters)))
        let oracle = OracleDrafter(continuation: expected, promptLength: prompt.text.tokens.dim(-1))
        var iterator = try MTPSpeculativeTokenIterator(input: prompt, mainModel: target, drafter: oracle, parameters: parameters, blockSize: 4)
        var tokens: [Int] = []
        while let token = iterator.next() { tokens.append(token) }
        expectTokenSequence(tokens, expected)
        #expect(iterator.passthroughReason == nil)
        #expect(iterator.acceptedCount == iterator.proposedCount)
        #expect(iterator.proposedCount > tokens.count / 2)
    }
}

@Suite("Gemma 4 assistant selection: the scan runs only for Gemma 4 targets, skips candidates that fail, counts in the fit, and refuses geometry the drafter cannot attend over (#935)", .serialized)
struct Gemma4AssistantMTPLoadTests {
    static func snapshot(_ repo: String, in root: URL) -> URL {
        root.appending(path: "models--\(repo.replacingOccurrences(of: "/", with: "--"))/snapshots/main")
    }

    static func temporaryRoot() -> URL {
        FileManager.default.temporaryDirectory.appending(path: "gemma4-assistant-review-\(UUID().uuidString)")
    }

    static func targetText(_ config: String = TinyModel.Family.gemma4Unified.config) throws -> MLXVLM.Gemma4TextConfiguration {
        try JSONDecoder.json5().decode(Gemma4UnifiedConfiguration.self, from: Data(config.utf8)).textConfiguration
    }

    static func drafter(_ config: String) throws -> Gemma4AssistantConfiguration {
        try JSONDecoder.json5().decode(Gemma4AssistantConfiguration.self, from: Data(config.utf8))
    }

    @Test("Without --mtp-model a candidate whose weights fail to load is skipped and the next fitting one loads")
    func scanSkipsCandidateThatFailsToLoad() throws {
        let root = Self.temporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        try Gemma4AssistantMTPTests.write(Gemma4AssistantMTPTests.drafterConfig, to: Self.snapshot("aaa/no-weights", in: root), weights: false)
        try Gemma4AssistantMTPTests.write(Gemma4AssistantMTPTests.drafterConfig, to: Self.snapshot("zzz/fitting", in: root))
        let found = Gemma4AssistantDrafter.candidates(named: nil, targetPath: "t", root: root)
        #expect(found.count == 2)
        let target = try TinyModel.make(.gemma4Unified)
        let chosen = try #require(try Gemma4AssistantDrafter.load(from: found, strict: false, target: target))
        #expect(chosen.source.path == Self.snapshot("zzz/fitting", in: root).path)
        #expect(throws: (any Error).self) { try Gemma4AssistantDrafter.load(from: found, strict: true, target: target) }
    }

    @Test("The scan runs only for a gemma4 or gemma4_unified target and keeps the assistants that fit it; a named drafter is kept as given; the fit reserves the safetensors bytes of the largest candidate, whichever of them loads")
    func scanScopeAndDrafterBytes() async throws {
        let root = Self.temporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let gemma = Self.snapshot("org/gemma-4-tiny", in: root)
        let qwen = Self.snapshot("org/qwen-tiny", in: root)
        let (fitting, wide) = (Self.snapshot("zzz/fitting", in: root), Self.snapshot("aaa/wide", in: root))
        try Gemma4AssistantMTPTests.write(TinyModel.Family.gemma4Unified.config, to: gemma, weights: false)
        try Gemma4AssistantMTPTests.write(TinyModel.Family.qwen3.config, to: qwen, weights: false)
        try Gemma4AssistantMTPTests.write(Gemma4AssistantMTPTests.drafterConfig, to: fitting)
        try Gemma4AssistantMTPTests.write(Gemma4AssistantMTPTests.otherWidth(Gemma4AssistantMTPTests.drafterConfig), to: wide, weights: false)
        #expect(Gemma4AssistantDrafter.modelTypes == ["gemma4_assistant", "gemma4_unified_assistant"])
        let scanning = MLXInferenceEngine(EngineConfiguration(mtp: true))
        #expect(await scanning.mtpAssistants(target: gemma, modelPath: gemma.path, root: root).map(\.path) == [fitting.path])
        #expect(await scanning.mtpAssistants(target: qwen, modelPath: qwen.path, root: root).isEmpty)
        #expect(await MLXInferenceEngine(EngineConfiguration()).mtpAssistants(target: gemma, modelPath: gemma.path, root: root).isEmpty)
        let named = MLXInferenceEngine(EngineConfiguration(mtp: true, mtpModel: "aaa/wide"))
        #expect(await named.mtpAssistants(target: gemma, modelPath: gemma.path, root: root).map(\.path) == [wide.path])
        #expect(await named.mtpAssistants(target: qwen, modelPath: qwen.path, root: root).isEmpty)
        let size = try #require(try FileManager.default.attributesOfItem(atPath: fitting.appending(component: "model.safetensors").path)[.size] as? Int64)
        #expect(size > 0)
        #expect(MLXInferenceEngine.drafterBytes([fitting]) == ByteCount(size))
        #expect(MLXInferenceEngine.drafterBytes([]) == .zero)
        try Data(count: Int(size) + 64).write(to: wide.appending(component: "model.safetensors"))
        #expect(MLXInferenceEngine.drafterBytes([fitting, wide]) == ByteCount(size + 64))
        #expect(MLXInferenceEngine.drafterBytes([wide, fitting]) == ByteCount(size + 64))
    }

    @Test("Reserving the drafter's bytes turns a MoE that just fits resident with its context floor into an expert-streaming load (#793)")
    func drafterBytesCountInTheFit() throws {
        let moe = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appending(path: "Fixtures/ReferenceLogits/qwen3_moe")
        let geometry = try #require(KVCacheGeometry.load(modelDirectory: moe))
        let weights = try #require(ModelFitAnalyzer.stackedExperts(in: moe)).totalShardBytes
        let floorRoom = geometry.bytes(tokens: TokenCount(ModelFitAnalyzer.residentContextFloor)) * 2
        let roomy = weights + floorRoom + geometry.bytes(tokens: TokenCount(64)) * 2
        let drafter = roomy - (weights + floorRoom / 2)
        #expect(ModelFitAnalyzer.autoExpertStreaming(directory: moe, workingSetBudget: MLXInferenceEngine.fitBudget(roomy, reserving: .zero), environment: [:]) == nil)
        #expect(ModelFitAnalyzer.autoExpertStreaming(
            directory: moe, workingSetBudget: MLXInferenceEngine.fitBudget(roomy, reserving: drafter), environment: [:]) == ExpertStreaming())
        #expect(MLXInferenceEngine.fitBudget(drafter, reserving: roomy) == .zero)
    }

    enum Penalty: CaseIterable, Sendable { case request, server, presence }

    @Test("On Gemma 4 a penalized request does not draft, whether the penalty comes from the request, the server or presence, since the shared-K/V drafting path does not reproduce penalized sampling exactly; it answers like plain decoding and keeps the prompt cache",
          arguments: Gemma4AssistantMTPTests.targets, Penalty.allCases)
    func penalizedRequestsDoNotDraft(family: TinyModel.Family, penalty: Penalty) async throws {
        let config = Gemma4AssistantMTPTests.drafterConfig(for: family)
        func penalized(_ request: GenerationRequest) -> GenerationRequest {
            request.with {
                switch penalty {
                case .request: $0.repetitionPenalty = 1.3
                case .server: break
                case .presence: $0.presencePenalty = 0.8
                }
            }
        }
        func run(drafting: Bool) async throws -> [GenerationResponse] {
            var configuration = EngineConfiguration(promptCacheBytes: 1 << 26, mtp: drafting)
            configuration.repetitionPenalty = penalty == .server ? 1.3 : nil
            let engine = MLXInferenceEngine(configuration)
            let container = try TinyModel.container(family)
            await engine.attach(container)
            if drafting {
                await engine.useMTPDrafter(in: container) { _ in try? GreedySharedKVDrafter(Gemma4AssistantMTPTests.assistant(config)) }
            }
            return [
                try await engine.generate(request: penalized(greedy(Conversation.firstTurn, key: "ns", maxTokens: 24))),
                try await engine.generate(request: penalized(greedy(Conversation.afterToolCall, key: "ns", maxTokens: 24))),
            ]
        }
        let plain = try await run(drafting: false)
        let drafted = try await run(drafting: true)
        #expect(drafted.map(\.generatedText) == plain.map(\.generatedText))
        #expect(drafted.map(\.cachedPromptTokens) == plain.map(\.cachedPromptTokens))
        #expect(drafted.allSatisfy { ($0.draftTokens ?? 0) == 0 })
    }

    @Test("A request counts as penalized by a repetition penalty from the request, the server or the model's defaults other than 0 or 1, by presence, and by DRY")
    func penalizedSources() async {
        let request = GenerationRequest(prompt: "x")
        let plain = MLXInferenceEngine(EngineConfiguration())
        var configuration = EngineConfiguration()
        configuration.repetitionPenalty = 1.2
        #expect(await !plain.penalizes(request))
        #expect(await !plain.penalizes(request.with { $0.repetitionPenalty = 1 }))
        #expect(await plain.penalizes(request.with { $0.repetitionPenalty = 1.1 }))
        #expect(await plain.penalizes(request.with { $0.presencePenalty = 0.5 }))
        #expect(await plain.penalizes(request.with { $0.dryMultiplier = 0.8 }))
        #expect(await MLXInferenceEngine(configuration).penalizes(request))
    }

    @Test("serve refuses --mtp with --experimental-kv-shared-row, whose K=V row drafting requests would silently lose")
    func mtpRefusesKVSharedRow() throws {
        #expect(try ServeCommand.parse(["--mtp"]).speculative.mtp)
        #expect(try ServeCommand.parse(["--experimental-kv-shared-row"]).experimental.kvSharedRow)
        #expect(throws: (any Error).self) { _ = try ServeCommand.parse(["--mtp", "--experimental-kv-shared-row"]) }
        #expect(throws: (any Error).self) { _ = try ServeCommand.parse(["--mtp", "--experimental-kv-unrotated-key"]) }
        #expect(throws: (any Error).self) { _ = try ServeCommand.parse(["--mtp-model", "org/drafter"]) }
        #expect(try ServeCommand.parse(["--mtp", "--mtp-model", "org/drafter"]).speculative.mtpModel == "org/drafter")
    }

    @Test("A drafter whose query heads are not a multiple of the target's K/V heads, or a target without a positive sliding window, is refused")
    func refusesHeadsAndSlidingWindow() throws {
        let config = Gemma4AssistantMTPTests.drafterConfig
        let target = try TinyModel.make(.gemma4Unified)
        let threeHeads = config.replacingOccurrences(of: "\"num_attention_heads\": 4", with: "\"num_attention_heads\": 3")
        let directory = Self.temporaryRoot()
        defer { try? FileManager.default.removeItem(at: directory) }
        try Gemma4AssistantMTPTests.write(threeHeads, to: directory, weights: false)
        #expect(throws: MTPSidecarError.malformed(
            "the drafter's num_attention_heads 3 is not a multiple of the target's num_key_value_heads 2, the K/V heads its sliding_attention layers attend over")) {
            try Gemma4AssistantDrafter.load(directory: directory, target: target)
        }
        let globalThree = TinyModel.Family.gemma4Unified.config.replacingOccurrences(
            of: "\"num_global_key_value_heads\": 2", with: "\"num_global_key_value_heads\": 3")
        #expect(Gemma4AssistantDrafter.mismatch(try Self.drafter(config), text: try Self.targetText(globalThree))
            == "the drafter's num_attention_heads 4 is not a multiple of the target's num_global_key_value_heads 3, the K/V heads its full_attention layers attend over")
        let noWindow = "\"sliding_window\": \(TinyModel.slidingWindow)"
        let unwindowed = try Self.targetText(TinyModel.Family.gemma4Unified.config.replacingOccurrences(of: noWindow, with: "\"sliding_window\": 0"))
        #expect(Gemma4AssistantDrafter.mismatch(try Self.drafter(config.replacingOccurrences(of: noWindow, with: "\"sliding_window\": 0")), text: unwindowed)
            == "the target's sliding_window 0 is not positive, so its sliding layers would hand the drafter more K/V than its window")
        #expect(Gemma4AssistantDrafter.mismatch(try Self.drafter(config), text: try Self.targetText()) == nil)
        #expect(!Gemma4AssistantDrafter.fits(directory, text: try Self.targetText()))
    }
}

@Suite("Gemma 4 assistant TTFT, warm cache prefill, and MoE/streaming admission (#967)", .serialized)
struct Gemma4AssistantTTFTAndAdmissionTests {
    @Test("Loading a Gemma 4 assistant warms its draft path without mutating target weights and resolves the target norm dtype",
          arguments: Gemma4AssistantMTPTests.targets)
    func loadWarmsDrafterWithoutMutatingTarget(family: TinyModel.Family) throws {
        let target = try TinyModel.make(family)
        let beforeTarget = Dictionary(uniqueKeysWithValues: target.parameters().flattened().map {
            ($0.0, ($0.1 + MLXArray(0, dtype: $0.1.dtype)).asType($0.1.dtype))
        })
        eval(Array(beforeTarget.values))
        let config = Gemma4AssistantMTPTests.drafterConfig(for: family)
        let directory = try Gemma4AssistantMTPTests.checkpoint(config)
        defer { try? FileManager.default.removeItem(at: directory) }
        let drafter = try #require(try Gemma4AssistantDrafter.load(directory: directory, target: target) as? GreedySharedKVDrafter)
        let parsed = try JSONDecoder.json5().decode(Gemma4AssistantConfiguration.self, from: Data(config.utf8))
        #expect(Gemma4AssistantDrafter.activationDType(target: target, drafter: drafter) == .float32)
        Gemma4AssistantDrafter.warmUp(drafter.inner, configuration: parsed, target: target)
        Gemma4AssistantDrafter.warmUp(drafter, configuration: parsed, target: try TinyModel.make(.gemma4))
        for (key, value) in target.parameters().flattened() {
            let expected = try #require(beforeTarget[key])
            #expect(abs(value - expected).max().item(Float.self) == 0, "\(key)")
        }
    }

    @Test("HybridPrefixSnapshot.prefillHead and sharedKVMTP use last-row prefill while preserving KV caches, uncached parity, and repeated warm turns",
          arguments: Gemma4AssistantMTPTests.targets)
    func lastRowPrefillAndRepeatedWarmTurnsMatchPlain(family: TinyModel.Family) async throws {
        let model = try TinyModel.make(family)
        let tokens = MLXArray(TinyModel.tokens(Conversation.firstTurn).map(Int32.init))
        let boundary = tokens.dim(-1) - 3
        let headCache = PromptCache(try model.newCache(parameters: nil))
        let head = try HybridPrefixSnapshot.prefillHead(
            tokens, into: headCache, plan: CachedPrompt(boundary: boundary), model: model, prefill: GenerateParameters().prefill)
        let refCache = try model.newCache(parameters: nil)
        _ = try model.prepare(LMInput(tokens: tokens[.ellipsis, ..<boundary]), cache: refCache, state: nil, prefill: GenerateParameters().prefill)
        eval(refCache.flatMap { $0.innerState() })
        #expect(head.start == boundary)
        for (a, b) in zip(headCache.layers, refCache) {
            #expect(a.offset == b.offset)
            for (x, y) in zip(a.state, b.state) {
                #expect(allClose(x, y, rtol: 0, atol: 0).item(Bool.self))
            }
        }
        let config = Gemma4AssistantMTPTests.drafterConfig(for: family)
        func run(cacheBytes: Int, drafting: Bool) async throws -> [GenerationResponse] {
            let engine = MLXInferenceEngine(EngineConfiguration(promptCacheBytes: cacheBytes, mtp: drafting))
            let container = try TinyModel.container(family)
            await engine.attach(container)
            if drafting {
                await engine.useMTPDrafter(in: container) { _ in try? GreedySharedKVDrafter(Gemma4AssistantMTPTests.assistant(config)) }
            }
            let key: String? = cacheBytes > 0 ? "ns" : nil
            return [
                try await engine.generate(request: greedy(Conversation.firstTurn, key: key, maxTokens: 16)),
                try await engine.generate(request: greedy(Conversation.firstTurn, key: key, maxTokens: 16)),
            ]
        }
        let plainUncached = try await run(cacheBytes: 0, drafting: false)
        let draftedUncached = try await run(cacheBytes: 0, drafting: true)
        #expect(draftedUncached.map(\.generatedText) == plainUncached.map(\.generatedText))
        #expect(draftedUncached.allSatisfy { ($0.draftTokens ?? 0) > 0 })
        let plainWarm = try await run(cacheBytes: 1 << 26, drafting: false)
        let draftedWarm = try await run(cacheBytes: 1 << 26, drafting: true)
        #expect(draftedWarm.map(\.generatedText) == plainWarm.map(\.generatedText))
        #expect(draftedWarm.map(\.cachedPromptTokens) == plainWarm.map(\.cachedPromptTokens))
        #expect((draftedWarm.last?.cachedPromptTokens ?? 0) > 0)
        #expect(draftedWarm.allSatisfy { ($0.draftTokens ?? 0) > 0 })
    }

    @Test("Gemma 4 assistant admission refuses transitions into SSD streaming or working-set overflow, skips bare --mtp on MoE, warns on explicit MoE, and admits fitting dense targets")
    func admissionDecisionsAndWarnings() throws {
        let moe = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appending(path: "Fixtures/ReferenceLogits/qwen3_moe")
        let geometry = try #require(KVCacheGeometry.load(modelDirectory: moe))
        let weights = try #require(ModelFitAnalyzer.stackedExperts(in: moe)).totalShardBytes
        let floorRoom = geometry.bytes(tokens: TokenCount(ModelFitAnalyzer.residentContextFloor)) * 2
        let roomy = weights + floorRoom + geometry.bytes(tokens: TokenCount(64)) * 2
        let drafter = roomy - (weights + floorRoom / 2)
        func evalAdmission(
            isMoE: Bool, drafterBytes: ByteCount = drafter, explicitModel: Bool,
            workingSet: ByteCount, explicitStreaming: ExpertStreaming? = nil, disableStreaming: Bool = false
        ) -> Gemma4AssistantAdmission {
            Gemma4AssistantAdmission.evaluate(Gemma4AssistantAdmission.Request(
                directory: moe, isMoE: isMoE, drafterBytes: drafterBytes, explicitModel: explicitModel,
                workingSet: workingSet, kvBytes: .zero, explicitStreaming: explicitStreaming,
                disableStreaming: disableStreaming, environment: [:]))
        }
        let alreadyStreaming = evalAdmission(isMoE: true, explicitModel: true, workingSet: roomy * 4, explicitStreaming: ExpertStreaming())
        #expect(alreadyStreaming == .skipTargetStreamsExperts)
        #expect(!alreadyStreaming.admitsDrafter && alreadyStreaming.reserveBytes == .zero)
        #expect(alreadyStreaming.warning(modelPath: "m")?.contains("streams routed experts") == true)

        let pushedToStreaming = evalAdmission(isMoE: true, explicitModel: true, workingSet: roomy)
        #expect(pushedToStreaming == .skipPushesIntoExpertStreaming(drafterBytes: drafter, workingSet: roomy))
        #expect(!pushedToStreaming.admitsDrafter && pushedToStreaming.reserveBytes == .zero)
        #expect(pushedToStreaming.warning(modelPath: "m")?.contains("SSD expert streaming") == true)

        let exceedsWorkingSet = evalAdmission(isMoE: true, explicitModel: true, workingSet: roomy, disableStreaming: true)
        #expect(exceedsWorkingSet == .skipExceedsWorkingSet(drafterBytes: drafter, workingSet: roomy))
        #expect(!exceedsWorkingSet.admitsDrafter && exceedsWorkingSet.reserveBytes == .zero)
        #expect(exceedsWorkingSet.warning(modelPath: "m")?.contains("resident working set") == true)

        let autoMoE = evalAdmission(isMoE: true, explicitModel: false, workingSet: roomy * 4)
        #expect(autoMoE == .skipMoEAuto)
        #expect(!autoMoE.admitsDrafter && autoMoE.reserveBytes == .zero)
        #expect(autoMoE.warning(modelPath: "m")?.contains("--mtp-model") == true)

        let explicitMoE = evalAdmission(isMoE: true, explicitModel: true, workingSet: roomy * 4)
        #expect(explicitMoE == .admitMoEExplicit(reserving: drafter))
        #expect(explicitMoE.admitsDrafter && explicitMoE.reserveBytes == drafter)
        #expect(explicitMoE.warning(modelPath: "m")?.contains("MoE") == true)

        let dense = evalAdmission(isMoE: false, explicitModel: false, workingSet: roomy * 4)
        #expect(dense == .admit(reserving: drafter))
        #expect(dense.admitsDrafter && dense.reserveBytes == drafter)
        #expect(dense.warning(modelPath: "m") == nil)
    }

    @Test("mtpAssistantPlan skips bare --mtp on Gemma 4 MoE, admits explicit --mtp-model when resident, admits dense Gemma 4, and keeps non-Gemma-4 MTP loading enabled")
    func assistantPlanRouting() async throws {
        let root = Gemma4AssistantMTPLoadTests.temporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let gemmaDense = Gemma4AssistantMTPLoadTests.snapshot("org/gemma-dense", in: root)
        let gemmaMoE = Gemma4AssistantMTPLoadTests.snapshot("org/gemma-moe", in: root)
        let qwen = Gemma4AssistantMTPLoadTests.snapshot("org/qwen", in: root)
        let denseAssistant = Gemma4AssistantMTPLoadTests.snapshot("org/gemma-dense-assistant", in: root)
        let moeAssistant = Gemma4AssistantMTPLoadTests.snapshot("org/gemma-moe-assistant", in: root)
        try Gemma4AssistantMTPTests.write(TinyModel.Family.gemma4Unified.config, to: gemmaDense, weights: false)
        try Gemma4AssistantMTPTests.write(TinyGemma4Unified.visionConfig, to: gemmaMoE, weights: false)
        try Gemma4AssistantMTPTests.write(TinyModel.Family.qwen35.config, to: qwen, weights: false)
        try Gemma4AssistantMTPTests.write(Gemma4AssistantMTPTests.drafterConfig, to: denseAssistant)
        try Gemma4AssistantMTPTests.write(Gemma4AssistantMTPTests.drafterConfig(for: .gemma4Vision), to: moeAssistant)
        let budget = ByteCount(1 << 30)

        let autoEngine = MLXInferenceEngine(EngineConfiguration(mtp: true))
        let densePlan = await autoEngine.mtpAssistantPlan(target: gemmaDense, source: gemmaDense, modelPath: gemmaDense.path, root: root, workingSet: budget)
        #expect(!densePlan.skipDrafterLoad && densePlan.assistants.first?.path == denseAssistant.path && densePlan.reserveBytes > .zero)
        let moeAutoPlan = await autoEngine.mtpAssistantPlan(target: gemmaMoE, source: gemmaMoE, modelPath: gemmaMoE.path, root: root, workingSet: budget)
        #expect(moeAutoPlan.skipDrafterLoad && moeAutoPlan.assistants.isEmpty && moeAutoPlan.reserveBytes == .zero)
        let qwenPlan = await autoEngine.mtpAssistantPlan(target: qwen, source: qwen, modelPath: qwen.path, root: root, workingSet: budget)
        #expect(qwenPlan == .plain)
        let disabledPlan = await MLXInferenceEngine(EngineConfiguration()).mtpAssistantPlan(
            target: gemmaDense, source: gemmaDense, modelPath: gemmaDense.path, root: root, workingSet: budget)
        #expect(disabledPlan == .plain)

        let explicitEngine = MLXInferenceEngine(EngineConfiguration(mtp: true, mtpModel: moeAssistant.path))
        let moeExplicitPlan = await explicitEngine.mtpAssistantPlan(target: gemmaMoE, source: gemmaMoE, modelPath: gemmaMoE.path, root: root, workingSet: budget)
        #expect(!moeExplicitPlan.skipDrafterLoad && moeExplicitPlan.assistants.map(\.path) == [moeAssistant.path] && moeExplicitPlan.reserveBytes > .zero)

        let container = try TinyModel.container(.gemma4Vision)
        await autoEngine.attach(container)
        let skipped = await autoEngine.loadMTPDrafterIfEnabled(
            for: container, directory: gemmaMoE, modelPath: gemmaMoE.path,
            capabilities: ModelCapabilities.of(modelType: "gemma4"), plan: moeAutoPlan)
        #expect(!skipped)
    }
}
