import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference

@Suite("Hy-MT3 bundled Compose translation profiles: 16/24/36 GB tiers, resident 7B vs SSD-streamed 30B-A3B, and ServeCommand lowering (#920)")
struct HyMT3ComposeProfilesTests {
    struct ExpectedProfile: Sendable {
        let id: String
        let pack: String
        let tier: ComposeMemoryTier
        let archetype: ComposeProfileArchetype
        let expectsExpertStreaming: Bool
        let expectedExpertCacheGB: Double?
    }

    static let expectedProfiles: [ExpectedProfile] = [
        ExpectedProfile(
            id: "16gb-translate-hymt3-1.8b",
            pack: ComposeProfileCatalog.hyMT3CompactPack,
            tier: .gb16,
            archetype: .dailyChat,
            expectsExpertStreaming: false,
            expectedExpertCacheGB: nil
        ),
        ExpectedProfile(
            id: "24gb-translate-hymt3-7b",
            pack: ComposeProfileCatalog.hyMT37BPack,
            tier: .gb24,
            archetype: .dailyChat,
            expectsExpertStreaming: false,
            expectedExpertCacheGB: nil
        ),
        ExpectedProfile(
            id: "24gb-translate-hymt3-30b",
            pack: ComposeProfileCatalog.hyMT330BPack,
            tier: .gb24,
            archetype: .moeFrontier,
            expectsExpertStreaming: true,
            expectedExpertCacheGB: 10.5
        ),
        ExpectedProfile(
            id: "36gb-translate-hymt3-30b",
            pack: ComposeProfileCatalog.hyMT330BPack,
            tier: .gb36,
            archetype: .moeFrontier,
            expectsExpertStreaming: false,
            expectedExpertCacheGB: nil
        ),
    ]

    @Test("Each Hy-MT3 Compose profile resolves, fits its tier working set, parses with zero issues, sets expected expert_streaming, and emits valid serve arguments",
          arguments: expectedProfiles)
    func bundledProfilesResolveParseValidateAndLower(expected: ExpectedProfile) throws {
        let profile = try #require(ComposeProfileCatalog.resolve(id: expected.id))
        #expect(profile.primaryModel == expected.pack)
        #expect(profile.tier == expected.tier)
        #expect(profile.archetype == expected.archetype)
        #expect(profile.estimatedResidentGB <= expected.tier.workingSetGB)

        let rawYAML = try #require(ComposeFile.bundled[expected.id])
        let loaded = try ComposeFile.load(expected.id)
        let parsed = try ComposeFile.parse(rawYAML, file: "\(expected.id).yaml")
        #expect(loaded == parsed)
        #expect(loaded.version == 2 && loaded.schemaMinorVersion == 2)
        #expect(loaded.issues.isEmpty, "Profile \(expected.id) had issues: \(loaded.issues)")
        #expect(loaded.local("translator") == expected.pack)
        #expect(loaded.answer == "translator")
        #expect(loaded.documents == [ComposeSpec.appleVision])
        #expect(loaded.experimental.expertStreaming == expected.expectsExpertStreaming)
        #expect(loaded.experimental.expertCacheGB == expected.expectedExpertCacheGB)

        let args = loaded.serveArguments
        #expect(args.starts(with: ["--model", expected.pack]))
        #expect(args.contains("--experimental-expert-streaming") == expected.expectsExpertStreaming)
        let command = try ServeCommand.parse(args)
        #expect(command.model == expected.pack)
        #expect(command.expertStreaming.enabled == expected.expectsExpertStreaming)
        #expect(command.expertStreaming.cacheGB == expected.expectedExpertCacheGB)
    }
}

@Suite("Hunyuan V1 Dense (hunyuan_v1_dense, Hy-MT3-1.8B / 7B architecture) tiny fixture: determinism, finite logits, capabilities, prompt-cache reuse, KV quantization, and speculative prompt-lookup parity (#920, #228)", .serialized)
struct HunyuanV1DenseFixtureTests {
    static let tokens: [Int32] = [5, 19, 42, 7, 88, 13, 64, 21, 9, 31, 200, 3]

    static func model() throws -> HunyuanModel {
        try #require(try TinyModel.make(.hunyuanV1Dense) as? HunyuanModel)
    }

    static func engine(
        promptCacheBytes: Int, quantizedKVStart: Int = KVCacheGeometry.defaultQuantizedKVStart, speculativeLookup: Bool = false
    ) async throws -> MLXInferenceEngine {
        let capabilities = try #require(ModelCapabilities.of(modelType: "hunyuan_v1_dense"))
        let config = EngineConfiguration(
            promptCacheBytes: promptCacheBytes, quantizedKVStart: quantizedKVStart, speculativeLookup: speculativeLookup)
        let engine = MLXInferenceEngine(config)
        await engine.record(.loadStarted(path: "tiny-hunyuanV1Dense"))
        await engine.attach(
            try TinyModel.container(.hunyuanV1Dense), facts: ModelFacts(capabilities: capabilities), epoch: engine.modelEpoch)
        return engine
    }

    static func stepLogits(
        _ model: HunyuanModel, prompt: [Int32], continuation: [Int32], kvBits: Int?
    ) throws -> (logits: [MLXArray], cache: [any KVCache]) {
        var cache = try model.newCache(parameters: nil)
        func quantizeIfNeeded() {
            guard let kvBits else { return }
            maybeQuantizeKVCache(cache: &cache, kvBits: kvBits, kvGroupSize: 32, quantizedKVStart: 0)
        }
        var logits = [model(MLXArray(prompt)[.newAxis], cache: cache)[0, -1].asType(.float32)]
        quantizeIfNeeded()
        for token in continuation {
            logits.append(model(MLXArray([token])[.newAxis], cache: cache)[0, -1].asType(.float32))
            quantizeIfNeeded()
        }
        return (logits, cache)
    }

    static func maxRelativeL2Error(_ actual: [MLXArray], _ reference: [MLXArray]) -> Float {
        zip(actual, reference).map { candidate, target in
            let diff = candidate - target
            let num = MLX.sqrt((diff * diff).sum()).item(Float.self)
            let den = MLX.sqrt((target * target).sum()).item(Float.self)
            return den > 0 ? num / den : num
        }.max() ?? 0
    }

    @Test("TinyModel.make(.hunyuanV1Dense) builds deterministically as HunyuanModel with q/k norms, tied embeddings, 4 KVCacheSimple layers, finite logits, and full attention capabilities")
    func fixtureBuildsDeterministicallyWithFiniteLogitsAndCapabilities() async throws {
        let first = try Self.model()
        let second = try Self.model()
        let shapes = Dictionary(uniqueKeysWithValues: first.parameters().flattened().map { ($0.0, $0.1.shape) })
        let caches = try first.newCache(parameters: nil)
        #expect(caches.count == 4 && caches.allSatisfy { type(of: $0) == KVCacheSimple.self })
        #expect(shapes["model.layers.0.self_attn.q_proj.weight"] == [128, 64])
        #expect(shapes["model.layers.0.self_attn.k_proj.weight"] == [64, 64])
        #expect(shapes["model.layers.0.self_attn.query_layernorm.weight"] == [32])
        #expect(shapes["model.layers.0.self_attn.key_layernorm.weight"] == [32])
        #expect(shapes["lm_head.weight"] == nil)

        let logitsA = first(MLXArray(Self.tokens)[.newAxis], cache: nil).asType(.float32)
        let logitsB = second(MLXArray(Self.tokens)[.newAxis], cache: nil).asType(.float32)
        #expect(logitsA.shape == [1, Self.tokens.count, 256])
        let values = logitsA.asArray(Float.self)
        #expect(!values.isEmpty && values.allSatisfy { $0.isFinite })
        #expect(values == logitsB.asArray(Float.self))

        let llm = LLMTypeRegistry.shared
        #expect(await llm.contains("hunyuan_v1_dense"))
        let created = try await llm.createModel(
            configuration: Data(TinyModel.Family.hunyuanV1Dense.config.utf8), modelType: "hunyuan_v1_dense")
        #expect(created is HunyuanModel)

        let capabilities = try #require(ModelCapabilities.of(modelType: "hunyuan_v1_dense"))
        #expect(capabilities.allows(.promptCacheReuse) && capabilities.allows(.kvQuantization) && capabilities.allows(.speculativeLookup))
        #expect(capabilities.allows(.batchedDecode) && capabilities.allows(.kvZones) && capabilities.allows(.quest) && !capabilities.allows(.mtp))
        #expect(capabilities.kvBits(.q8) == 8 && capabilities.kvBits(.q4) == 4)

        var weights = Dictionary(uniqueKeysWithValues: first.parameters().flattened())
        weights["lm_head.weight"] = MLXArray.zeros([256, 64])
        let sanitized = first.sanitize(weights: weights)
        #expect(sanitized["lm_head.weight"] == nil && sanitized["model.embed_tokens.weight"] != nil)
    }

    @Test("With hunyuan_v1_dense capabilities attached, a second turn extending the first reuses cached prompt tokens and matches uncached greedy output bit-for-bit")
    func promptCacheReuseMatchesUncachedGreedy() async throws {
        let engine = try await Self.engine(promptCacheBytes: 1 << 30)
        let fresh = try await Self.engine(promptCacheBytes: 0)
        let first = try await engine.generate(request: greedy(Conversation.firstTurn, key: "hymt3"))
        let second = try await engine.generate(request: greedy(Conversation.afterToolCall, key: "hymt3"))
        let cold = try await fresh.generate(request: greedy(Conversation.afterToolCall, key: nil))
        #expect(first.cachedPromptTokens == 0)
        #expect(second.cachedPromptTokens == TinyModel.tokens(Conversation.firstTurn).count - 1)
        #expect(second.promptTokens == cold.promptTokens && cold.cachedPromptTokens == 0)
        #expect(!second.generatedText.isEmpty && second.generatedText == cold.generatedText)
        #expect(await engine.checkInvariants(idle: true) == [])
    }

    @Test("KV quantization at kvBits 8 and 4 converts every hunyuan_v1_dense cache layer to QuantizedKVCache, keeps logits finite and close to unquantized reference, with 8-bit closer than 4-bit")
    func kvQuantizationFiniteAndCloseParity() async throws {
        let model = try Self.model()
        let continuation = try LookupFixture.baseline(model, prompt: Self.tokens.map(Int.init), maxTokens: 8).map(Int32.init)
        let reference = try Self.stepLogits(model, prompt: Self.tokens, continuation: continuation, kvBits: nil)
        let q8 = try Self.stepLogits(model, prompt: Self.tokens, continuation: continuation, kvBits: 8)
        let q4 = try Self.stepLogits(model, prompt: Self.tokens, continuation: continuation, kvBits: 4)

        for (bits, run) in [(8, q8), (4, q4)] {
            let quantized = run.cache.compactMap { $0 as? QuantizedKVCache }
            #expect(quantized.count == 4)
            #expect(quantized.allSatisfy { $0.bits == bits && $0.groupSize == 32 && $0.offset == Self.tokens.count + continuation.count })
            let allFinite = run.logits.allSatisfy { row in row.asArray(Float.self).allSatisfy { $0.isFinite } }
            #expect(allFinite)
        }
        let error8 = Self.maxRelativeL2Error(Array(q8.logits.dropFirst()), Array(reference.logits.dropFirst()))
        let error4 = Self.maxRelativeL2Error(Array(q4.logits.dropFirst()), Array(reference.logits.dropFirst()))
        #expect(error8 < 0.05, "8-bit KV relative L2 error \(error8)")
        #expect(error4 < 0.25, "4-bit KV relative L2 error \(error4)")
        #expect(error8 <= error4)

        let engine = try await Self.engine(promptCacheBytes: 0, quantizedKVStart: 0)
        for precision in [KVPrecision.q8, .q4] {
            let reply = try await engine.generate(
                request: GenerationRequest(prompt: LookupFixture.code, maxTokens: 16, temperature: 0).withKVPrecision(precision))
            #expect(!reply.generatedText.isEmpty && reply.completionTokens > 0)
        }
        #expect(await engine.checkInvariants(idle: true) == [])
    }

    @Test("PromptLookupTokenIterator and engine speculativeLookup give exact token-ID parity against plain greedy decode on hunyuan_v1_dense across fp16, 8-bit, and 4-bit KV caches",
          arguments: [nil, 8, 4] as [Int?])
    func speculativePromptLookupParity(kvBits: Int?) async throws {
        let model = try Self.model()
        let prompt = LookupFixture.prompt
        let parameters = GenerateParameters(maxTokens: 48, kvBits: kvBits, quantizedKVStart: 0, temperature: 0)
        let input = LMInput(tokens: MLXArray(prompt.map(Int32.init)))
        let expected = Array(try TokenIterator(input: input, model: model, parameters: parameters))
        var iterator = try PromptLookupTokenIterator(
            prompt: PromptLookupTokenIterator.Prompt(input: input, history: prompt),
            model: model,
            cache: try model.newCache(parameters: parameters),
            decoding: DecodingSettings(processor: nil, parameters: parameters),
            lookup: LookupOptions(
                speculative: true,
                routesExperts: false,
                kvQuantization: kvBits == nil ? nil : parameters,
                draftConditions: .nominal))
        var tokens: [Int] = []
        while let token = iterator.next() { tokens.append(token) }
        expectTokenSequence(tokens, expected)
        if let kvBits {
            let quantized = iterator.cache.compactMap { $0 as? QuantizedKVCache }
            #expect(quantized.count == 4)
            #expect(quantized.allSatisfy { $0.bits == kvBits && $0.offset == prompt.count + tokens.count - 1 })
        }

        let precision: KVPrecision? = kvBits == 8 ? .q8 : kvBits == 4 ? .q4 : nil
        let plain = try await Self.engine(promptCacheBytes: 0, quantizedKVStart: 0, speculativeLookup: false)
        let speculative = try await Self.engine(promptCacheBytes: 0, quantizedKVStart: 0, speculativeLookup: true)
        let request = GenerationRequest(prompt: LookupFixture.code, maxTokens: 32, temperature: 0).withKVPrecision(precision)
        let baseline = try await plain.generate(request: request)
        let actual = try await speculative.generate(request: request)
        #expect(actual.generatedText == baseline.generatedText)
        #expect(baseline.draftTokens == nil)
        #expect(await speculative.checkInvariants(idle: true) == [])
    }

    @Test("On hunyuan_v1_dense, PromptLookupTokenIterator accepts matching drafts and rolls back rejected drafts to the exact cache offset")
    func promptLookupAcceptsAndRollsBackDrafts() throws {
        let model = try Self.model()
        #expect(!PromptLookupTokenIterator.routesExperts(model))
        let unit = LookupFixture.unit
        let matching = (0 ..< 16).map { unit[(4 + $0) % unit.count] }
        let accepted = try LookupFixture.lookup(model, maxTokens: matching.count, sampler: ScriptedSampler(matching))
        expectTokenSequence(accepted.tokens, matching)
        let acceptTelemetry = try #require(accepted.iterator.speculativeDecodingTelemetry)
        #expect(acceptTelemetry.acceptedDraftTokenCount > 0)
        #expect(accepted.cache.allSatisfy { $0.offset == LookupFixture.prompt.count + accepted.tokens.count - 1 })

        let rejecting = Array(unit[4 ..< 8]) + [245] + Array(unit[0 ..< 4]) + [246]
        let rejected = try LookupFixture.lookup(model, maxTokens: rejecting.count, sampler: ScriptedSampler(rejecting))
        expectTokenSequence(rejected.tokens, rejecting)
        let rejectTelemetry = try #require(rejected.iterator.speculativeDecodingTelemetry)
        #expect(rejectTelemetry.rejectedDraftTokenCount > 0)
        #expect(rejected.cache.allSatisfy { $0.offset == LookupFixture.prompt.count + rejected.tokens.count - 1 })
    }
}
