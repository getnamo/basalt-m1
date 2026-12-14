import Foundation
import Testing
import MLX
import MLXNN
import MLXLMCommon
@testable import BasaltCore
@testable import BasaltInference

private enum Raon1PromptCacheFixtures {
    static func fullConfig(nano: Bool) -> [String: Any] {
        let layers = nano ? 24 : 25
        let mlaLayers = nano ? [4, 8, 12, 16, 20, 24] : [4, 8, 12, 16, 20, 24, 25]
        let mlaSet = Set(mlaLayers)
        let rdaLayers = (1 ... layers).filter { !mlaSet.contains($0) }
        return [
            "model_type": nano ? Raon1Configuration.nanoModelType : Raon1Configuration.miniModelType,
            "hidden_size": nano ? 1536 : 2560,
            "num_hidden_layers": layers,
            "num_attention_heads": nano ? 32 : 40,
            "head_dim": 128,
            "vocab_size": 259_840,
            "q_lora_rank": nano ? 512 : 576,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "mla_use_nope": true,
            "mla_use_output_gate": true,
            "rda_config": [
                "num_heads": nano ? 16 : 40,
                "head_dim": 128,
                "conv_kernel_size": 4,
                "full_rank_gate": true,
                "gate_lower_bound": -5.0,
                "rda_layers": rdaLayers,
                "mla_layers": mlaLayers,
            ] as [String: Any],
        ]
    }

    static func populatedCache(
        promptCount: Int, rdaAlpha: Float, sparseAlpha: Float, seed: UInt64 = 1055
    ) -> (cache: PromptCache, conv: MLXArray, state: MLXArray) {
        withRandomState(MLXRandom.RandomState(seed: seed)) {
            let conv = MLXRandom.normal([1, 3, 24]).asType(.float32)
            let state = MLXRandom.normal([1, 2, 16, 16]).asType(.float32)
            let rda = ArraysCache(size: 3)
            rda[0] = conv
            rda[1] = state
            rda[2] = MLXArray([rdaAlpha])
            rda.offset = promptCount
            let mla = KVCacheSimple()
            _ = mla.update(
                keys: MLXRandom.normal([1, 1, promptCount, 16]),
                values: MLXRandom.normal([1, 1, promptCount, 8])
            )
            let sparse = ArraysCache(size: 3)
            sparse[2] = MLXArray([sparseAlpha])
            sparse.offset = promptCount
            eval(conv, state, mla.innerState()[0], mla.innerState()[1])
            return (PromptCache([rda, mla, sparse]), conv, state)
        }
    }

    static func steeringSettings(
        capabilities: ModelCapabilities,
        steering: Raon1SteeringConfiguration?
    ) -> GenerationPlan.Settings {
        var settings = GenerationPlan.Settings()
        settings.capabilities = capabilities
        settings.reasoningEffortSteering = steering
        settings.defaultReasoningEffort = steering?.defaultEffort ?? "high"
        return settings
    }
}

@Suite("Raon-1 576-dim absorbed KV geometry, refusals, slot-2 disk survival, effort namespaces, and live engine wiring", .serialized)
struct Raon1PromptCacheTests {
    @Test("KVCacheGeometry uses 576-dim absorbed MLA latents without 8.9x or 17.8x expanded-head blowup")
    func absorbedKVCacheGeometry576Dim() throws {
        let nanoConfig = Raon1PromptCacheFixtures.fullConfig(nano: true)
        let miniConfig = Raon1PromptCacheFixtures.fullConfig(nano: false)
        let nanoCounts = try #require(KVCacheGeometry.raonLayerCounts(nanoConfig))
        let miniCounts = try #require(KVCacheGeometry.raonLayerCounts(miniConfig))
        #expect(nanoCounts.linear == 18 && nanoCounts.full == 6)
        #expect(miniCounts.linear == 18 && miniCounts.full == 7)

        let nano = try #require(KVCacheGeometry(config: nanoConfig))
        let mini = try #require(KVCacheGeometry(config: miniConfig))
        #expect(nano.elementsPerToken == Double(6 * 576))
        #expect(nano.keyElementsPerToken == Double(6 * 512))
        #expect(nano.bytesPerToken(nil) == 6_912)
        #expect(mini.elementsPerToken == Double(7 * 576))
        #expect(mini.keyElementsPerToken == Double(7 * 512))
        #expect(mini.bytesPerToken(nil) == 8_064)

        let nano128K = nano.bytes(tokens: TokenCount(131_072)).rawValue - nano.fixedStateBytes
        let mini128K = mini.bytes(tokens: TokenCount(131_072)).rawValue - mini.fixedStateBytes
        #expect(nano128K == 905_969_664 && mini128K == 1_056_964_608)

        let naiveNanoHeadExpanded = Double(16 * (128 + 64 + 128)) / 576.0
        let naiveMiniHeadExpanded = Double(40 * (128 + 128)) / 576.0
        #expect(naiveNanoHeadExpanded > 8.8 && naiveMiniHeadExpanded > 17.7)
        #expect(PrefillAttentionScratch.unfused(config: miniConfig, nax: false) == nil)
        #expect(PrefillAttentionScratch.unfused(config: miniConfig, nax: false, raonFusedPrefill: false)?.heads == 40)
        #expect(KEqVRowLayout(config: miniConfig) == nil)
    }

    @Test("ModelCapabilities, RaonProfile, and kv-bits refusal hold for Raon-1 Nano and Mini",
          arguments: [Raon1Configuration.nanoModelType, Raon1Configuration.miniModelType])
    func capabilitiesProfileAndKVBitsRefusal(modelType: String) throws {
        let capabilities = try #require(ModelCapabilities.of(modelType: modelType))
        #expect(capabilities.allows(.promptCacheReuse) && capabilities.allows(.grammarJumpForward))
        #expect(capabilities.allows(.speculativeLookup) && !capabilities.allows(.quest))
        #expect(!capabilities.allows(.kvQuantization) && !capabilities.allows(.batchedDecode))
        #expect(!capabilities.allows(.kvZones) && !capabilities.allows(.kvHeadSplit))
        #expect(!capabilities.allows(.cacheBlend) && !capabilities.allows(.mtp))
        do {
            try ModelCapabilities.refuseUnverifiedKVBits(.q4, modelType: modelType, path: modelType)
            Issue.record("Expected --kv-bits refusal on \(modelType)")
        } catch {
            #expect(error.localizedDescription.contains("absorbed MLA latent"))
        }

        let profile = ModelProfileRegistry.profile(forModelType: modelType)
        #expect(profile.name == "raon1" && profile.defaultMaxTokens == 16_384 && profile.defaultMinP == nil)
        #expect(profile.thinkingMarkers.open == ["<think>"] && profile.thinkingMarkers.close == ["</think>"])
        #expect(profile.templateContext(for: .disabled)["enable_thinking"] as? Bool == false)
        #expect(profile.templateContext(for: .disabled)["reasoning_effort"] == nil)
        #expect(profile.templateContext(for: .effort("high"))["enable_thinking"] as? Bool == true)
        #expect(profile.templateContext(for: .effort("high"))["reasoning_effort"] == nil)
    }

    @Test("ArraysCache(size: 3) slot-2 effort alpha survives PromptCacheDiskStore save and reload, including sparse slots")
    func arraysCacheSlot2EffortAlphaDiskRoundTrip() throws {
        let directory = DiskFixture.directory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let prompt = [10, 20, 30, 40, 50, 60]
        let (cache, conv, state) = Raon1PromptCacheFixtures.populatedCache(promptCount: prompt.count, rdaAlpha: 0.1, sparseAlpha: 0.05)
        var writer = DiskFixture.store(directory)
        #expect(writer.store(fingerprint: "raon1-fp", model: "raon1_mini", namespace: "chat|effort:0.1", tokens: prompt, cache: cache) != nil)

        var reader = DiskFixture.store(directory)
        let layout = cache.layers.map(PromptCacheDiskStore.layoutName)
        let rawHit = reader.longestPrefix(
            fingerprint: "raon1-fp", namespace: "chat|effort:0.1", of: prompt + [70],
            longerThan: 0, maxBytes: ByteCount(1 << 26)
        )
        let hit = try #require(rawHit)
        #expect(hit.usable == prompt.count)
        let loaded = try reader.load(hit.entry, layout: layout)
        #expect(loaded.isSnapshot(of: prompt.count))

        let rdaLoaded = try #require(loaded.layers[0] as? ArraysCache)
        #expect(allClose(try #require(rdaLoaded[0]), conv, rtol: 0, atol: 0).item(Bool.self))
        #expect(allClose(try #require(rdaLoaded[1]), state, rtol: 0, atol: 0).item(Bool.self))
        let rdaSlot2 = try #require(rdaLoaded[2])
        #expect(rdaSlot2.shape == [1] && abs(rdaSlot2.item(Float.self) - 0.1) < 1e-6)

        let sparseLoaded = try #require(loaded.layers[2] as? ArraysCache)
        #expect(sparseLoaded[0] == nil && sparseLoaded[1] == nil)
        let sparseSlot2 = try #require(sparseLoaded[2])
        #expect(sparseSlot2.shape == [1] && abs(sparseSlot2.item(Float.self) - 0.05) < 1e-6)
    }

    @Test("GenerationPlan isolates cacheNamespace across all Raon-1 effort levels and disk cache lookups")
    func effortCacheNamespaceIsolation() throws {
        let caps = try #require(ModelCapabilities.of(modelType: Raon1Configuration.miniModelType))
        let steering = try #require(Raon1ParitySupport.decode(TinyModel.Family.raon1Mini.config).reasoningEffortSteering)
        let settings = Raon1PromptCacheFixtures.steeringSettings(capabilities: caps, steering: steering)

        let expected: [(String, Float)] = [
            ("none", 0.1), ("low", 0.3), ("medium", 0.1), ("high", 0.05), ("xhigh", 0.02), ("max", 0.0), ("auto", 0.05),
        ]
        var namespaces: [String: String] = [:]
        for (effort, alpha) in expected {
            let req = GenerationRequest(prompt: "p").with {
                $0.cacheKey = "conv-1"
                $0.reasoningEffort = effort
            }
            #expect(GenerationPlan.resolvedEffortAlpha(req, steering: steering, defaultReasoningEffort: "high") == alpha)
            let ns = try #require(GenerationPlan.cacheNamespace(req, settings, cacheEnabled: true, media: .text, sameEpoch: true))
            namespaces[effort] = ns
        }
        #expect(Set(namespaces.values).count == 5)
        let reqDisabled = GenerationRequest(prompt: "p").with { $0.cacheKey = "conv-1"; $0.enableThinking = false }
        let reqDefault = GenerationRequest(prompt: "p").with { $0.cacheKey = "conv-1" }
        let nsDisabled = try #require(GenerationPlan.cacheNamespace(reqDisabled, settings, cacheEnabled: true, media: .text, sameEpoch: true))
        let nsDefault = try #require(GenerationPlan.cacheNamespace(reqDefault, settings, cacheEnabled: true, media: .text, sameEpoch: true))
        #expect(namespaces["none"] == nsDisabled && namespaces["high"] == nsDefault && namespaces["auto"] == nsDefault)
        #expect(GenerationPlan.resolvedEffortAlpha(reqDisabled, steering: nil, defaultReasoningEffort: "high") == nil)

        var nonSteering = settings
        nonSteering.reasoningEffortSteering = nil
        #expect(GenerationPlan.cacheNamespace(reqDisabled, nonSteering, cacheEnabled: true, media: .text, sameEpoch: true) == "conv-1")

        let directory = DiskFixture.directory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let prompt = [1, 2, 3, 4]
        let (cache, _, _) = Raon1PromptCacheFixtures.populatedCache(promptCount: prompt.count, rdaAlpha: 0.1, sparseAlpha: 0.1, seed: 1056)
        var writer = DiskFixture.store(directory)
        #expect(writer.store(fingerprint: "fp", model: "raon1_mini", namespace: try #require(namespaces["none"]), tokens: prompt, cache: cache) != nil)
        var reader = DiskFixture.store(directory)
        #expect(reader.longestPrefix(fingerprint: "fp", namespace: try #require(namespaces["max"]), of: prompt, longerThan: 0, maxBytes: ByteCount(1 << 26)) == nil)
        #expect(reader.longestPrefix(fingerprint: "fp", namespace: try #require(namespaces["high"]), of: prompt, longerThan: 0, maxBytes: ByteCount(1 << 26)) == nil)
        #expect(reader.longestPrefix(fingerprint: "fp", namespace: try #require(namespaces["none"]), of: prompt, longerThan: 0, maxBytes: ByteCount(1 << 26)) != nil)
    }
}

extension Raon1PromptCacheTests {
    @Test("Tiny Raon-1 Nano and Mini register hybrid recurrent caches and replay bit-exact logits across PromptCacheDiskStore")
    func tinyRaon1HybridCacheAndDiskRoundTrip() async throws {
        for family in [TinyModel.Family.raon1Nano, .raon1Mini] {
            let engine = try await TinyModel.engine(family)
            let container = try #require(await engine.container)
            let epoch = await engine.modelEpoch
            #expect(await engine.cacheIsHybrid(container, epoch: epoch))
            #expect(await engine.modelHasRecurrentState == true)
        }

        let mini = try #require(try TinyModel.make(.raon1Mini) as? Raon1MiniModel)
        let first = TinyModel.tokens(Conversation.firstTurn)
        let second = TinyModel.tokens(Conversation.afterToolCall)
        let boundary = first.count - 1
        let rawCache = try mini.newCache(parameters: nil)
        let firstLinear = try #require(mini.model.firstLinearIndex)
        #expect((rawCache[firstLinear] as? ArraysCache)?[2]?.item(Float.self) == 0.05)
        mini.setReasoningEffort("none", cache: rawCache)
        #expect((rawCache[firstLinear] as? ArraysCache)?[2]?.item(Float.self) == 0.1)
        let head = try HybridPrefixSnapshot.prefillHead(
            MLXArray(first.map(Int32.init)), into: PromptCache(rawCache),
            plan: CachedPrompt(boundary: boundary), model: mini, prefill: PrefillParameters(stepSize: 16)
        )
        let kept = try #require(head.kept)
        #expect(kept.isHybrid && kept.isSnapshot(of: boundary))

        var tree = PromptCacheTree(byteBudget: ByteCount(1 << 26))
        let prefix = Array(first.prefix(boundary))
        tree.checkedStore("ns|effort:0.1", tokens: prefix, cache: kept)
        let memory = try tree.required("ns|effort:0.1", for: second)

        let directory = DiskFixture.directory()
        defer { try? FileManager.default.removeItem(at: directory) }
        var writer = DiskFixture.store(directory)
        #expect(writer.store(fingerprint: "fp-mini", model: "tiny-mini", namespace: "ns|effort:0.1", tokens: prefix, cache: memory.cache) != nil)
        var reader = DiskFixture.store(directory)
        let layout = try mini.newCache(parameters: nil).map(PromptCacheDiskStore.layoutName)
        let rawHit = reader.longestPrefix(fingerprint: "fp-mini", namespace: "ns|effort:0.1", of: second, longerThan: 0, maxBytes: ByteCount(1 << 26))
        let hit = try #require(rawHit)
        let loaded = try reader.load(hit.entry, layout: layout)
        #expect(loaded.isSnapshot(of: boundary))
        let restoredAlpha = try #require((loaded.layers[firstLinear] as? ArraysCache)?[2])
        #expect(restoredAlpha.shape == [1] && abs(restoredAlpha.item(Float.self) - 0.1) < 1e-6)
        #expect(DiskFixture.identical(DiskFixture.nextLogits(mini, second[boundary], loaded), DiskFixture.nextLogits(mini, second[boundary], memory.cache)))
        _ = consume memory
    }

    @Test("Live MLXInferenceEngine propagates reasoning_effort through GenerationLauncher into disk cache slots and enforces offset > 0 guard")
    func liveEngineReasoningEffortAndOffsetGuard() async throws {
        let mini = try #require(try TinyModel.make(.raon1Mini) as? Raon1MiniModel)
        if let steering = mini.model.layers[2].moe?.steering {
            mini.update(parameters: ModuleParameters.unflattened([("model.layers.2.moe.reasoning_effort_steering", steering * Float(40.0))]))
        }
        let guardedCache = try mini.newCache(parameters: nil)
        let firstLinear = try #require(mini.model.firstLinearIndex)
        mini.setEffortAlpha(0.3, cache: guardedCache)
        #expect(abs(try #require((guardedCache[firstLinear] as? ArraysCache)?[2]).item(Float.self) - 0.3) < 1e-6)
        _ = mini(MLXArray([Int32(1), 2])[.newAxis], cache: guardedCache)
        #expect((guardedCache[firstLinear] as? ArraysCache)?.offset == 2)
        mini.setEffortAlpha(0.05, cache: guardedCache)
        #expect(abs(try #require((guardedCache[firstLinear] as? ArraysCache)?[2]).item(Float.self) - 0.3) < 1e-6)
        mini.setEffortAlpha(0.3, cache: guardedCache)
        #expect(abs(try #require((guardedCache[firstLinear] as? ArraysCache)?[2]).item(Float.self) - 0.3) < 1e-6)

        let directory = DiskFixture.directory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let disk = DiskFixture.store(directory)
        let engine = MLXInferenceEngine(EngineConfiguration(promptCacheBytes: 1 << 26), promptCacheDisk: disk)
        let container = ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: "tiny-raon1-mini"), model: mini,
            processor: ByteInputProcessor(), tokenizer: ByteTokenizer()))
        await engine.attach(
            container, profile: RaonProfile(), fingerprint: "fp-live-effort", modelDescription: "tiny-raon1-mini")
        let layout = try mini.newCache(parameters: nil).map(PromptCacheDiskStore.layoutName)
        var outputs: [String: String] = [:]
        for effort in ["none", "low", "xhigh", "max"] {
            let request = GenerationRequest(prompt: "raon effort steering test", maxTokens: 6, temperature: 0).with {
                $0.cacheKey = "live-conv"
                $0.reasoningEffort = effort
            }
            let response = try await engine.generate(request: request)
            outputs[effort] = response.generatedText
        }
        #expect(outputs["low"] != outputs["max"])
        await engine.persistPromptCache(within: .seconds(5))

        var reader = DiskFixture.store(directory)
        let savedEntries = reader.entries()
        for (effort, expectedAlpha) in [("none", Float(0.1)), ("low", 0.3), ("xhigh", 0.02), ("max", 0.0)] {
            let entry = try #require(
                savedEntries.first {
                    $0.fingerprint == "fp-live-effort" && $0.namespace == "live-conv|effort:\(expectedAlpha)"
                },
                "missing persisted snapshot for effort \(effort)"
            )
            let loaded = try reader.load(entry, layout: layout)
            let slot2 = try #require((loaded.layers[firstLinear] as? ArraysCache)?[2])
            #expect(abs(slot2.item(Float.self) - expectedAlpha) < 1e-6)
        }
    }
}
