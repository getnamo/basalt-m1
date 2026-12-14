import Foundation
import MLX
import MLXLMCommon
import MLXVLM
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("LFM3-Audio and LFM3-Omni: mel-spectrogram AudioPromptLayout, hybrid caches, multimodal parity, and engine audio input (#971 P3)", .serialized)
struct LiquidLFM3AudioOmniTests {

    @Test("lfm3_audio and lfm3_omni resolve to switching LiquidProfile, Qwen3 reasoning protocol, and recurrent ModelCapabilities",
          arguments: ["lfm3_audio", "LFM3_AUDIO", "lfm3-audio", "lfm3_omni", "LFM3_OMNI", "lfm3-omni"])
    func profileCapabilitiesAndReasoning(modelType: String) throws {
        let profile = try #require(ModelProfileRegistry.profile(forModelType: modelType) as? LiquidProfile)
        #expect(profile.switchesThinking)
        #expect(profile.name == "lfm3")
        #expect(profile.templateContext(for: .disabled)["enable_thinking"] as? Bool == false)

        let reasoning = try #require(MLXInferenceEngine.reasoningProtocol(for: profile))
        #expect(reasoning == QwenReasoningProtocol.qwen3)

        let capabilities = try #require(ModelCapabilities.of(modelType: modelType))
        #expect(capabilities.allows(.promptCacheReuse))
        #expect(capabilities.allows(.kvQuantization))
        #expect(capabilities.allows(.batchedDecode))
        #expect(!capabilities.allows(.cacheBlend))
        #expect(!capabilities.allows(.mtp))
    }

    @Test("Tiny LFM3Audio and LFM3Omni build hybrid caches with conv state, full KV, and window-sized rotating KV",
          arguments: [TinyModel.Family.lfm3Audio, .lfm3Omni])
    func cacheLayoutIsHybrid(family: TinyModel.Family) throws {
        let model = try TinyModel.make(family)
        #expect(family == .lfm3Audio ? (model is LFM3Audio) : (model is LFM3Omni))
        let cache = try model.newCache(parameters: nil)
        #expect(cache.map { $0 is MambaCache } == [true, false, true, false, true, false])
        #expect(type(of: cache[1]) == KVCacheSimple.self)
        #expect(type(of: cache[5]) == KVCacheSimple.self)
        #expect((cache[3] as? RotatingKVCache)?.maxSize == TinyModel.slidingWindow)
        #expect(PromptCache(cache).isHybrid)
        #expect(!PromptCache(cache).isSharable)
    }

    @Test("AudioPromptLayout expands LFM3Audio bare and wraps LFM3Omni with vision span tokens, attaches masked mel features, and refuses invalid inputs")
    func audioPromptLayoutExpandsAndValidates() async throws {
        let audioModel = try #require(try TinyModel.make(.lfm3Audio) as? LFM3Audio)
        let omniModel = try #require(try TinyModel.make(.lfm3Omni) as? LFM3Omni)
        let audioLayout = try #require(AudioPromptLayout(audioModel.config, marker: "<|audio|>"))
        let omniLayout = try #require(AudioPromptLayout(omniModel.config, marker: "<|audio|>"))
        #expect(AudioPromptLayout(audioModel.config, marker: nil) == nil)
        #expect(AudioPromptLayout(audioModel.config, marker: "") == nil)
        #expect(AudioPromptLayout(omniModel.config, marker: nil) == nil)
        #expect(AudioPromptLayout(omniModel.config, marker: "") == nil)

        let audioContainer = try TinyModel.container(.lfm3Audio)
        let omniContainer = try TinyModel.container(.lfm3Omni)
        let contextAudio = await audioContainer.perform { AudioPromptLayout.of($0) }
        let contextOmni = await omniContainer.perform { AudioPromptLayout.of($0) }
        #expect(contextAudio?.token == audioModel.config.audioTokenId)
        #expect(contextOmni?.token == omniModel.config.audioTokenId)
        #expect(contextOmni?.begin == omniModel.config.visionStartTokenId)
        #expect(contextOmni?.end == omniModel.config.visionEndTokenId)

        let extractor = LFM3AudioFeatureExtractor(featureSize: audioModel.config.audioEncoderConfiguration.numMelBins)
        #expect(audioLayout.begin == nil && audioLayout.end == nil && audioLayout.maxTokens == AudioPromptLayout.lfm3DefaultMaxTokens)
        #expect(omniLayout.begin == omniModel.config.visionStartTokenId && omniLayout.end == omniModel.config.visionEndTokenId && omniLayout.maxTokens == AudioPromptLayout.lfm3DefaultMaxTokens)
        #expect(audioLayout.token == audioModel.config.audioTokenId)
        #expect(audioLayout.samplesPerToken == extractor.hopLength * extractor.encoderStride)

        let longClip = Self.sine(samples: 3_200, frequency: 440)
        let shortClip = Self.sine(samples: 1_200, frequency: 880)
        let longFrames = extractor.numFrames(for: longClip.count)
        let shortFrames = extractor.numFrames(for: shortClip.count)
        let longTokens = extractor.numEncoderTokens(forFrames: longFrames)
        let shortTokens = extractor.numEncoderTokens(forFrames: shortFrames)

        let attached = try audioLayout.attach([longClip, shortClip], to: Self.prompt([1, 10, 242, 11, 242, 12]))
        let expectedIds = [1, 10] + Array(repeating: 242, count: longTokens) + [11] + Array(repeating: 242, count: shortTokens) + [12]
        #expect(attached.text.tokens.asArray(Int.self) == expectedIds)

        let omniAttached = try omniLayout.attach([longClip], to: Self.prompt([1, 10, 242, 12]))
        let expectedOmniIds = [1, 10, omniModel.config.visionStartTokenId] + Array(repeating: 242, count: longTokens) + [omniModel.config.visionEndTokenId, 12]
        #expect(omniAttached.text.tokens.asArray(Int.self) == expectedOmniIds)

        let processed = try #require(attached.audio)
        let mask = try #require(processed.mask)
        #expect(processed.features.shape == [2, 16, max(longFrames, shortFrames)])
        #expect(mask.shape == [2, max(longFrames, shortFrames)])
        #expect(mask.asType(.int32).sum(axis: -1).asArray(Int.self) == [longFrames, shortFrames])

        let cappedLayout = try #require(AudioPromptLayout(audioModel.config, marker: "<|audio|>", maxTokens: 2))
        #expect(throws: BasaltError.self) { try cappedLayout.attach([longClip], to: Self.prompt([1, 242, 2])) }
        #expect(throws: BasaltError.self) { try audioLayout.attach([[]], to: Self.prompt([1, 242, 2])) }
        #expect(throws: BasaltError.self) { try audioLayout.attach([longClip, shortClip], to: Self.prompt([1, 242, 2])) }
        #expect(throws: BasaltError.self) { try audioLayout.attach([longClip], to: Self.prompt([1, 2, 3])) }
    }

    @Test("Tiny LFM3Audio prefills audio prompts to clip-dependent finite logits and matches chunked prefill and next-token decode")
    func audioPrepareMatchesChunkedPrefill() throws {
        let model = try #require(try TinyModel.make(.lfm3Audio) as? LFM3Audio)
        let layout = try #require(AudioPromptLayout(model.config, marker: "<|audio|>"))
        let base = Self.prompt([1, 10, 242, 12, 13, 14, 15, 16])
        let speechInput = try layout.attach([Self.sine(samples: 3_200, frequency: 440)], to: base)
        let silenceInput = try layout.attach([[Float](repeating: 0, count: 3_200)], to: base)

        let full = try Self.prefill(model, input: speechInput, stepSize: 64)
        let silent = try Self.prefill(model, input: silenceInput, stepSize: 64)
        let spokenValues = full.logits.asType(.float32).asArray(Float.self)
        let silentValues = silent.logits.asType(.float32).asArray(Float.self)
        #expect(spokenValues.count == 256)
        #expect(spokenValues.allSatisfy(\.isFinite) && silentValues.allSatisfy(\.isFinite))
        #expect(spokenValues != silentValues)

        let chunk = try Self.prefill(model, input: speechInput, stepSize: 4)
        #expect(Self.relativeGap(chunk.logits, full.logits) < 1e-4)

        let next = MLXArray([Int32(25)])[.newAxis]
        let stepFull = model(next, cache: full.cache)
        let stepChunk = model(next, cache: chunk.cache)
        #expect(Self.relativeGap(stepChunk, stepFull) < 1e-4)
    }

    @Test("Tiny LFM3Omni prefills simultaneous image and audio prompts to finite logits and matches chunked prefill and next-token decode")
    func omniMultimodalPrepareMatchesChunkedPrefill() throws {
        let model = try #require(try TinyModel.make(.lfm3Omni) as? LFM3Omni)
        let layout = try #require(AudioPromptLayout(model.config, marker: "<|audio|>"))
        let patchDim = 3 * 2 * 4 * 4
        let pixels = MLXRandom.normal([16, patchDim], key: MLXRandom.key(9714))
        let baseTokens: [Int32] = [1, 10, 238, 240, 240, 240, 240, 239, 12, 242, 13, 14, 15, 16]
        let baseInput = LMInput(
            text: .init(tokens: MLXArray(baseTokens)[.newAxis]),
            image: .init(pixels: pixels, frames: [THW(1, 4, 4)])
        )
        let input = try layout.attach([Self.sine(samples: 3_200, frequency: 440)], to: baseInput)
        #expect(model.splitPreparedInput(input, droppingFirst: 2) == nil)

        let full = try Self.prefill(model, input: input, stepSize: 64)
        let fullValues = full.logits.asType(.float32).asArray(Float.self)
        #expect(fullValues.count == 256)
        #expect(fullValues.allSatisfy { $0.isFinite })

        let chunk = try Self.prefill(model, input: input, stepSize: 4)
        #expect(Self.relativeGap(chunk.logits, full.logits) < 1e-4)

        let next = MLXArray([Int32(25)])[.newAxis]
        let stepFull = model(next, cache: full.cache)
        let stepChunk = model(next, cache: chunk.cache)
        #expect(Self.relativeGap(stepChunk, stepFull) < 1e-4)
    }

    @Test("On the engine, LFM3Audio and LFM3Omni follow-up text turns past the sliding window reuse the cached prompt and match a full prefill",
          arguments: [TinyModel.Family.lfm3Audio, .lfm3Omni])
    func engineReusesPromptCachePastSlidingWindow(family: TinyModel.Family) async throws {
        let engine = try await TinyModel.engine(family, promptCacheBytes: 1 << 30)
        let first = TinyModel.tokens(Conversation.firstTurn)
        let second = TinyModel.tokens(Conversation.afterToolCall)
        let key = "lfm3-\(family.rawValue)"

        let turn1 = try await engine.generate(request: greedy(Conversation.firstTurn, key: key))
        #expect(turn1.cachedPromptTokens == 0)

        let turn2 = try await engine.generate(request: greedy(Conversation.afterToolCall, key: key))
        let full2 = try await engine.generate(request: greedy(Conversation.afterToolCall, key: nil))
        #expect(turn2.cachedPromptTokens == first.count - 1)
        #expect(turn2.generatedText == full2.generatedText)

        let turn3 = try await engine.generate(request: greedy(Conversation.afterToolCall, key: key))
        #expect(turn3.cachedPromptTokens == second.count - 1)
        #expect(turn3.generatedText == full2.generatedText)
        #expect(await engine.checkInvariants(idle: true) == [])
    }

    @Test("On the engine, LFM3Audio and LFM3Omni accept input_audio, expand to LFM3 encoder tokens, and keep audio uncacheable",
          arguments: [TinyModel.Family.lfm3Audio, .lfm3Omni])
    func engineGeneratesFromInputAudio(family: TinyModel.Family) async throws {
        let engine = try await TinyModel.engine(family, promptCacheBytes: 1 << 26)
        let wav = AudioFixture.sine(seconds: 0.2, rate: 16_000, channels: 1).base64EncodedString()
        let audio = try AudioInput(base64: wav, format: "wav")
        let extractor = LFM3AudioFeatureExtractor(featureSize: 16)
        let audioTokens = extractor.numEncoderTokens(forFrames: extractor.numFrames(for: audio.samples.count))
        let request = GenerationRequest(
            prompt: "", maxTokens: 4, temperature: 0, messages: [AudioPartFixture.message(audio, text: "say")]
        ).withCacheKey("lfm3-audio")

        let response = try await engine.generate(request: request)
        let spanTokens = family == .lfm3Omni ? 2 : 0
        #expect(response.promptTokens == audioTokens + spanTokens + "say".count + 1)
        #expect(response.completionTokens > 0)
        #expect(response.cachedPromptTokens == 0)
        #expect(await engine.checkInvariants(idle: true) == [])
    }
}

extension LiquidLFM3AudioOmniTests {
    static func sine(samples: Int, frequency: Double) -> [Float] {
        (0 ..< samples).map { Float(0.5 * Foundation.sin(2.0 * Double.pi * frequency * Double($0) / 16_000.0)) }
    }

    static func prompt(_ ids: [Int32]) -> LMInput {
        LMInput(tokens: MLXArray(ids)[.newAxis])
    }

    static func prefill(_ model: any LanguageModel, input: LMInput, stepSize: Int) throws -> (logits: MLXArray, cache: [any KVCache]) {
        let cache = try model.newCache(parameters: nil)
        guard case .logits(let output) = try model.prepare(input, cache: cache, state: nil, prefill: PrefillParameters(stepSize: stepSize)) else {
            throw BasaltError.inferenceError("expected .logits from LFM3 prepare")
        }
        return (output.logits[0, -1], cache)
    }

    static func relativeGap(_ a: MLXArray, _ b: MLXArray) -> Float {
        let af = a.asType(.float32)
        let bf = b.asType(.float32)
        return (abs(af - bf) / maximum(abs(bf), MLXArray(Float(1)))).max().item(Float.self)
    }
}
