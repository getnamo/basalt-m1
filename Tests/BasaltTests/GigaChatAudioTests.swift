import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("GigaChat3.1-Audio: GigaAM conformer, timing-stamped audio prompt layout, deepseek_v3 embedding splice and loader (#897)", .serialized)
struct GigaChatAudioTests {
    static let packAudioConfig = """
        {"model_type": "gigachat_audio", "audio_token_id": 128006, "role_sep_id": 128000, "message_sep_id": 128001,
         "encoder_config": {"use_encoder_sp": true, "attn_chunk_size": 200, "conv_kernel_size": 5, "conv_norm_type": "layer_norm",
          "d_model": 1024, "dropout": 0.1, "feat_in": 64, "feat_out": -1, "ff_expansion_factor": 4, "model_type": "conformer",
          "n_heads": 16, "n_layers": 24, "self_attention_model": "chunk_rotary", "subsampling": "striding_conv1d",
          "subsampling_conv_channels": 1024, "subsampling_factor": 4, "untie_biases": false, "xscaling": false},
         "projector_config": {"model_type": "linear_projector", "encoder_out_size": 4096, "hidden_size": 1536},
         "subsampler_config": {"model_type": "stacking_subsampler", "subsampling_factor": 4},
         "feature_extractor": {"feature_extractor_type": "torchaudio", "sample_rate": 16000, "features": 64,
          "win_length": 320, "hop_length": 160, "n_fft": 320, "center": false},
         "use_inter_timings": true,
         "boundary_timings": {"inter_timings": ["60s"], "add_durations": true, "framerate_ms": 160}}
        """

    static let stampTokens = Array(100 ... 110)
    static let audioToken = TinyModel.Family.gigachatAudioTokenId

    static func pack(_ edit: (String) -> String = { $0 }) throws -> GigaChatAudioConfiguration {
        try JSONDecoder.json5().decode(GigaChatAudioConfiguration.self, from: Data(edit(packAudioConfig).utf8))
    }

    static func layout(_ configuration: GigaChatAudioConfiguration? = nil) throws -> GigaChatAudioPromptLayout {
        try #require(GigaChatAudioPromptLayout(
            try configuration ?? TinyModel.Family.gigachatAudioConfiguration(), marker: "[audio_token]", stampTokens: stampTokens))
    }

    static func model() throws -> GigaChatAudioModel {
        try #require(try TinyModel.make(.gigachatAudio) as? GigaChatAudioModel)
    }

    static func noise(samples: Int, seed: UInt64 = 897) -> [Float] {
        var state = seed
        return (0 ..< samples).map { index in
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            let white = Float(state >> 40) / Float(1 << 24) - 0.5
            return white + 0.3 * Float(Foundation.sin(Double(index) * 0.07))
        }
    }

    static func prompt(_ ids: [Int]) -> LMInput {
        LMInput(tokens: MLXArray(ids.map(Int32.init))[.newAxis])
    }

    static func stamp(_ hours: Int, _ minutes: Int, _ seconds: Int) -> [Int] {
        [hours / 10, hours % 10, 10, minutes / 10, minutes % 10, 10, seconds / 10, seconds % 10].map { stampTokens[$0] }
    }

    @Test("The pack's audio_config.json decodes into the GigaAM shape: 24 × 1024 conformer, 16 heads of 64, two stride-2 convs, rotary base 5000, 4× stacking into 1536")
    func packConfigurationDecodes() throws {
        let audio = try Self.pack().validated()
        #expect(audio.encoder.layers == 24 && audio.encoder.modelSize == 1024 && audio.encoder.headSize == 64)
        #expect(audio.encoder.subsamplingStages == 2 && audio.encoder.subsamplingKernel == 5 && audio.encoder.convChannels == 1024)
        #expect(audio.encoder.base == 5_000 && audio.encoder.chunkSize == 200)
        #expect(audio.projector.encoderOutSize == 4 * 1024 && audio.projector.hiddenSize == 1536)
        #expect(audio.markSeconds == [60] && audio.boundaryTimings.addDurations && audio.audioTokenId == 128006)
        let extractor = GigaAMFeatureExtractor(audio)
        #expect(extractor.fftSize == 400 && extractor.hopLength == 160 && extractor.mels == 64)
    }

    @Test("Configs this port cannot run exactly are refused at load: batch-norm conv modules, a stacking width that misses the projector, an unparsable timing interval",
          arguments: [
              (#""conv_norm_type": "layer_norm""#, #""conv_norm_type": "batch_norm""#),
              (#""encoder_out_size": 4096"#, #""encoder_out_size": 4000"#),
              (#""inter_timings": ["60s"]"#, #""inter_timings": ["60x"]"#),
              (#""n_heads": 16"#, #""n_heads": 24"#),
          ])
    func invalidConfigurationsAreRefused(original: String, replacement: String) throws {
        let audio = try Self.pack { $0.replacingOccurrences(of: original, with: replacement) }
        #expect(throws: BasaltError.self) { try audio.validated() }
    }

    @Test("A clip expands to ceil(conv(conv(1 + samples/160))/4) audio tokens with an HH:MM:SS stamp every 60 s from 0 and a duration stamp, as expand_audio_tokens does",
          arguments: [
              (3_200, 2, [Int](), 10), (16_000, 7, [0], 23), (960_000, 376, [0], 392),
              (976_000, 382, [0, 60], 406), (2_000_000, 782, [0, 60, 120], 814),
          ])
    func tokenExpansionCounts(samples: Int, embeddings: Int, marks: [Int], blockCount: Int) throws {
        let audio = try Self.pack().validated()
        #expect(audio.embeddingCount(samples: samples) == embeddings)
        #expect(audio.timingMarks(embeddings: embeddings).map(\.seconds) == marks)
        #expect(audio.timingMarks(embeddings: embeddings).map(\.position) == marks.map { $0 * 1_000 / 160 })
        let block = try Self.layout(audio).block(samples: samples)
        #expect(block.count == blockCount)
        #expect(block.count { $0 == audio.audioTokenId } == embeddings)
    }

    @Test("A 61 s clip lays out exactly as the reference: 00:00:00, 375 audio tokens, 00:01:00, 7 audio tokens, then the 00:01:01 duration")
    func longClipBlockIsExact() throws {
        let audio = try Self.pack().validated()
        let block = try Self.layout(audio).block(samples: 976_000)
        let token = audio.audioTokenId
        let expected = Self.stamp(0, 0, 0) + Array(repeating: token, count: 375) + Self.stamp(0, 1, 0)
            + Array(repeating: token, count: 7) + Self.stamp(0, 1, 1)
        #expect(block == expected)
    }

    @Test("Each clip is placed as a numbered <|file|> part around the audio marker, slots first and missing clips in front, and typed markers are neutralized")
    func placingWrapsFileParts() throws {
        let layout = try Self.layout()
        let file0 = #"<|file|>{"id": "audio_0", "name": "audio_0", "type": "audio"}[audio_token]<|/file|>"#
        let file1 = #"<|file|>{"id": "audio_1", "name": "audio_1", "type": "audio"}[audio_token]<|/file|>"#
        #expect(layout.file(0) == file0)
        #expect(layout.placing(1, in: "say") == file0 + "say")
        #expect(layout.placing(2, in: "first" + AudioInput.slot + "then") == file0 + "first" + file1 + "then")
        let typed = layout.marked([ChatMessageInput(role: .user, text: "say [audio_token]")])
        #expect(typed.first?.text != "say [audio_token]")
        #expect(GigaChatAudioPromptLayout(try TinyModel.Family.gigachatAudioConfiguration(), marker: nil, stampTokens: Self.stampTokens) == nil)
        #expect(GigaChatAudioPromptLayout(try TinyModel.Family.gigachatAudioConfiguration(), marker: "[a]", stampTokens: [1, 2]) == nil)
    }

    @Test("attach expands every marker into its stamped block, pads the log-mel features of all clips into one masked batch, and refuses short clips and marker mismatches")
    func attachExpandsAndValidates() throws {
        let layout = try Self.layout()
        let short = Self.noise(samples: 3_200)
        let second = Self.noise(samples: 16_000, seed: 2)
        let attached = try layout.attach([short, second], to: Self.prompt([1, 10, Self.audioToken, 11, Self.audioToken, 12]))
        let expected = [1, 10] + layout.block(samples: short.count) + [11] + layout.block(samples: second.count) + [12]
        #expect(attached.text.tokens.asArray(Int.self) == expected)
        let audio = try #require(attached.audio)
        let mask = try #require(audio.mask)
        #expect(audio.features.shape == [2, 101, 16])
        #expect(mask.asType(.int32).sum(axis: -1).asArray(Int.self) == [21, 101])
        #expect(throws: BasaltError.self) { try layout.attach([Self.noise(samples: 150)], to: Self.prompt([1, Self.audioToken])) }
        #expect(throws: BasaltError.self) { try layout.attach([[]], to: Self.prompt([1, Self.audioToken])) }
        #expect(throws: BasaltError.self) { try layout.attach([short, second], to: Self.prompt([1, Self.audioToken])) }
        #expect(throws: BasaltError.self) { try layout.attach([short], to: Self.prompt([1, 2])) }
    }

    @Test("The log-mel front end (reflect pad 200, periodic Hann 400, hop 160, HTK mels, log clamp 1e-9) matches a float64 DFT reference within 1e-4 relative")
    func logMelMatchesReference() throws {
        let extractor = GigaAMFeatureExtractor(try TinyModel.Family.gigachatAudioConfiguration())
        let samples = Self.noise(samples: 1_000)
        let mel = try extractor.logMel(samples)
        #expect(mel.shape == [7, 16])
        #expect(GigaAMReference.relativeError(mel, GigaAMReference.logMel(samples, extractor: extractor)) <= 1e-4)
    }

    @Test("The GigaAM encoder and stacking adapter match a float64 CPU conformer within 1e-4 relative, for a tail-only, a block-plus-tail and a whole-blocks sequence",
          arguments: [5, 41, 61])
    func encoderMatchesCPUReference(melFrames: Int) throws {
        let model = try Self.model()
        let mel = MLXRandom.normal([1, melFrames, 16], key: MLXRandom.key(UInt64(melFrames)))
        let encoded = model.encode(mel)
        let rows = (0 ..< melFrames).map { mel[0, $0].asArray(Float.self).map(Double.init) }
        let expected = GigaAMReference(model).encode(rows)
        let frames = model.audio.encoder.outputFrames(melFrames: melFrames)
        #expect(expected.count == (frames + 3) / 4)
        #expect(encoded.shape == [1, expected.count, 64])
        #expect(GigaAMReference.relativeError(encoded, expected) <= 1e-4)
    }
}

extension GigaChatAudioTests {
    static func greedy(_ model: GigaChatAudioModel, _ input: LMInput, stepSize: Int, count: Int) throws -> (logits: MLXArray, tokens: [Int]) {
        let cache = try model.newCache(parameters: nil)
        guard case .logits(let output) = try model.prepare(input, cache: cache, state: nil, prefill: PrefillParameters(stepSize: stepSize)) else {
            throw BasaltError.inferenceError("an audio prompt must prefill to logits")
        }
        let first = output.logits[0, -1]
        var tokens = [Int(argMax(first, axis: -1).asType(.int32).item(Int32.self))]
        while tokens.count < count {
            let next = model(MLXArray([Int32(tokens[tokens.count - 1])]).reshaped(1, 1), cache: cache)
            tokens.append(Int(argMax(next[0, -1], axis: -1).asType(.int32).item(Int32.self)))
        }
        return (first, tokens)
    }

    @Test("A tiny audio prompt prefills in chunks of 4 to the logits of one pass, decodes the same 8 greedy tokens, and they equal the argmax of one uncached forward over the spliced embeddings")
    func audioGreedyMatchesUncachedForward() throws {
        let model = try Self.model()
        let layout = try Self.layout()
        let input = try layout.attach([Self.noise(samples: 16_000)], to: Self.prompt([1, 10, Self.audioToken, 12, 13]))
        let whole = try Self.greedy(model, input, stepSize: 512, count: 8)
        let chunked = try Self.greedy(model, input, stepSize: 4, count: 8)
        #expect(GigaAMReference.relativeError(chunked.logits, [whole.logits.asType(.float32).asArray(Float.self).map(Double.init)]) <= 1e-4)
        #expect(chunked.tokens == whole.tokens)
        let prompt = input.text.tokens.asArray(Int.self)
        let sequence = MLXArray((prompt + whole.tokens.dropLast()).map(Int32.init)).reshaped(1, -1)
        let embeddings = try model.inputEmbeddings(sequence, audio: try #require(input.audio))
        let logits = model.languageModel(sequence, cache: nil, inputEmbeddings: embeddings)
        let uncached = argMax(logits[0, (prompt.count - 1)...], axis: -1).asType(.int32).asArray(Int32.self).map(Int.init)
        expectTokenSequence(uncached, whole.tokens)
        let silent = try layout.attach([[Float](repeating: 0, count: 16_000)], to: Self.prompt([1, 10, Self.audioToken, 12, 13]))
        let silentLogits = try Self.greedy(model, silent, stepSize: 512, count: 1).logits
        #expect(MLX.abs(silentLogits - whole.logits).max().item(Float.self) > 0)
    }

    @Test("sanitize keeps the encoder and adapter tensors, hands the rest to the deepseek_v3 sanitize (which drops MTP layers) and nests it under language_model")
    func sanitizeSplitsAudioAndText() throws {
        let model = try Self.model()
        let tensor = MLXArray.zeros([2])
        let sanitized = model.sanitize(weights: [
            "encoder.layers.0.norm_out.weight": tensor, "modality_adapter.projector.linear.bias": tensor,
            "model.norm.weight": tensor, "lm_head.weight": tensor, "model.layers.3.input_layernorm.weight": tensor,
        ])
        #expect(Set(sanitized.keys) == [
            "encoder.layers.0.norm_out.weight", "modality_adapter.projector.linear.bias",
            "language_model.model.norm.weight", "language_model.lm_head.weight",
        ])
    }

    static func packDirectory(config: String, audioConfig: String = TinyModel.Family.gigachatAudioConfig) throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appending(path: "gigachat-audio-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try Data(config.utf8).write(to: directory.appending(component: "config.json"))
        try Data(audioConfig.utf8).write(to: directory.appending(component: "audio_config.json"))
        return directory
    }

    @Test("The loader wraps a deepseek_v3 config that names gigachat_audio_mlx files, ignores other configs, and refuses paths outside the pack and other decoders")
    func loaderDetectsPacks() throws {
        let base = TinyModel.Family.deepseekV3.config
        let key = #""gigachat_audio_mlx": {"audio_config": "audio_config.json", "audio_weights": "audio_model.safetensors", "format_version": 1}, "#
        let pack = try Self.packDirectory(config: "{" + key + base.dropFirst())
        let plain = try Self.packDirectory(config: base)
        let escaping = try Self.packDirectory(config: "{" + key.replacingOccurrences(of: "\"audio_config.json\"", with: "\"../audio_config.json\"") + base.dropFirst())
        let other = try Self.packDirectory(config: "{" + key + base.dropFirst().replacingOccurrences(of: "\"deepseek_v3\"", with: "\"qwen3\""))
        defer { for url in [pack, plain, escaping, other] { try? FileManager.default.removeItem(at: url) } }
        let model = try #require(try GigaChatAudioLoader.model(in: pack))
        #expect(model.additionalWeightFiles == ["audio_model.safetensors"])
        #expect(model.audio == (try TinyModel.Family.gigachatAudioConfiguration()))
        #expect(try GigaChatAudioLoader.model(in: plain) == nil)
        #expect(throws: BasaltError.self) { try GigaChatAudioLoader.model(in: escaping) }
        #expect(throws: BasaltError.self) { try GigaChatAudioLoader.model(in: other) }
    }

    @Test("On the engine, the tiny GigaChat audio model accepts input_audio, wraps it in a file part, expands it to stamped audio tokens and keeps the prompt uncacheable")
    func engineGeneratesFromInputAudio() async throws {
        let engine = try await TinyModel.engine(.gigachatAudio, promptCacheBytes: 1 << 26)
        let wav = AudioFixture.sine(seconds: 0.2, rate: 16_000, channels: 1).base64EncodedString()
        let audio = try AudioInput(base64: wav, format: "wav")
        let marker = ByteTokenizer().convertIdToToken(Self.audioToken)
        let layout = try #require(GigaChatAudioPromptLayout(
            try TinyModel.Family.gigachatAudioConfiguration(), marker: marker, stampTokens: Self.stampTokens))
        let rendered = ByteTokenizer().encode(text: layout.placing(1, in: "say"), addSpecialTokens: false)
        let request = GenerationRequest(
            prompt: "", maxTokens: 4, temperature: 0, messages: [AudioPartFixture.message(audio, text: "say")]
        ).withCacheKey("gigachat-audio")
        let response = try await engine.generate(request: request)
        #expect(response.promptTokens == rendered.count + 1 - 1 + layout.block(samples: audio.samples.count).count)
        #expect(response.completionTokens > 0)
        #expect(response.cachedPromptTokens == 0)
        #expect(await engine.checkInvariants(idle: true) == [])
    }
}
