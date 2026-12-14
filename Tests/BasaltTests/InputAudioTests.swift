import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import MLX
import MLXLMCommon
import MLXVLM
import NIOCore
import Testing
@testable import BasaltCloud
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

enum AudioPartFixture {
    static let stereoWAV = AudioFixture.sine(seconds: 0.5, rate: 44_100, channels: 2).base64EncodedString()
    static let shortWAV = AudioFixture.sine(seconds: 0.02, rate: 44_100, channels: 2).base64EncodedString()

    static func part(data: String, format: String) -> String {
        #"{"type":"input_audio","input_audio":{"data":"\#(data)","format":"\#(format)"}}"#
    }

    static func body(_ part: String) -> String {
        #"{"messages":[{"role":"user","content":[{"type":"text","text":"what is said?"},\#(part)]}],"max_tokens":8}"#
    }

    static func message(_ audio: AudioInput, text: String = "what is said?") -> ChatMessageInput {
        ChatMessageInput(role: .user, text: text).withAudios([audio])
    }
}

@Suite("Audio input: OpenAI input_audio parts decode to 16 kHz mono and are validated at the REST boundary (#941)")
struct InputAudioRESTTests {
    static func post(_ body: String) async throws -> (status: HTTPResponse.Status, text: String, request: GenerationRequest?) {
        let engine = MockInferenceEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine, maxTokens: 65_536, telemetry: TelemetryTracker())
        try await orchestrator.loadModel(path: "mock-model")
        let server = RESTServer(orchestrator: orchestrator, config: try ServerConfig(modelPath: "org/mock-model"))
        let response = try await Application(router: server.makeRouter()).test(.router) { client in
            try await client.execute(
                uri: "/v1/chat/completions", method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(string: body))
        }
        return (response.status, String(buffer: response.body), await engine.lastRequest)
    }

    @Test("A 44.1 kHz stereo WAV part reaches the engine as one clip of 16 kHz mono samples next to the text")
    func wavPartReachesEngine() async throws {
        let response = try await Self.post(AudioPartFixture.body(AudioPartFixture.part(data: AudioPartFixture.stereoWAV, format: "wav")))
        #expect(response.status == .ok)
        let message = try #require(response.request?.messages?.last)
        #expect(message.text == "what is said?\n\(AudioInput.slot)")
        let clip = try #require(message.audios.first)
        #expect(message.audios.count == 1)
        #expect(abs(clip.samples.count - 8_000) <= 32)
        #expect(clip.digest.count == 64)
    }

    @Test("A text-only message keeps a pasted U+FFFC object replacement character; only messages that carry audio reserve it as the clip placeholder")
    func placeholderSurvivesWithoutAudio() async throws {
        let body = #"{"messages":[{"role":"user","content":[{"type":"text","text":"pasted \#(AudioInput.slot) object"}]}],"max_tokens":8}"#
        let response = try await Self.post(body)
        #expect(response.status == .ok)
        #expect(response.request?.messages?.last?.text == "pasted \(AudioInput.slot) object")
    }

    @Test("Bad base64, an unknown format, a missing format and empty data are each a 400 that names the problem",
          arguments: [
            (AudioPartFixture.part(data: "%%%not-base64%%%", format: "wav"), "not valid base64"),
            (AudioPartFixture.part(data: AudioPartFixture.stereoWAV, format: "ogg"), "format 'ogg' is not supported"),
            (#"{"type":"input_audio","input_audio":{"data":"AAAA"}}"#, "needs input_audio.data"),
            (#"{"type":"input_audio","input_audio":"AAAA"}"#, "needs input_audio.data"),
            (AudioPartFixture.part(data: "", format: "mp3"), "not valid base64"),
            (AudioPartFixture.part(data: Data("not audio at all".utf8).base64EncodedString(), format: "wav"), "not decodable wav audio"),
          ])
    func malformedPartIsRefused(_ part: String, _ reason: String) async throws {
        let response = try await Self.post(AudioPartFixture.body(part))
        #expect(response.status == .badRequest)
        #expect(response.text.contains(reason))
        #expect(response.request == nil)
    }

    @Test("A clip over the 25 MB attachment limit is refused before its base64 is decoded")
    func oversizeClipIsRefused() {
        let oversize = String(repeating: "A", count: AudioInput.maxEncodedCharacters + 4)
        let error = #expect(throws: BasaltError.self) { try AudioInput(base64: oversize, format: "wav") }
        #expect(error?.httpStatus == 400)
        #expect(error?.localizedDescription.contains("over the limit of 25 MB") == true)
    }

    @Test("The yyjson fast reader and JSONDecoder read an input_audio part to the same chat messages")
    func fastReaderParity() throws {
        let data = Data(AudioPartFixture.body(AudioPartFixture.part(data: AudioPartFixture.shortWAV, format: "WAV")).utf8)
        let fast = try OpenAIController.chatMessages(ChatRequestFastReader.read(data).dto.messages)
        let reference = try OpenAIController.chatMessages(
            JSONDecoder().decode(ChatPipeline.Body<OpenAIController.ChatCompletionRequest>.self, from: data).dto.messages)
        #expect(fast == reference)
        #expect(fast.first?.audios.count == 1)
    }

    @Test("A request with audio never goes to the cloud fallback or the cascade")
    func audioStaysLocal() throws {
        let audio = try AudioInput(base64: AudioPartFixture.shortWAV, format: "wav")
        let request = GenerationRequest(prompt: "", messages: [AudioPartFixture.message(audio)])
        #expect(!ModelRouter.isFallbackEligible(request))
        #expect(!CascadeExecutionMode.isEligible(request))
        #expect(ModelRouter.isFallbackEligible(GenerationRequest(prompt: "", messages: [ChatMessageInput(role: .user, text: "hi")])))
    }

    @Test("A session log keeps each clip's digest and sample count, never the samples")
    func encodingDropsSamples() throws {
        let audio = try AudioInput(base64: AudioPartFixture.shortWAV, format: "wav")
        let json = String(decoding: try JSONEncoder().encode(AudioPartFixture.message(audio)), as: UTF8.self)
        #expect(json.contains(audio.digest))
        #expect(json.contains("\"samples\":\(audio.samples.count)"))
    }
}

@Suite("Audio input in the engine: refusal, cache safety and the Gemma 4 unified raw-sample path (#941)")
struct InputAudioEngineTests {
    static func unified() throws -> (Gemma4Unified, AudioPromptLayout) {
        let model = try #require(try TinyModel.make(.gemma4Unified) as? Gemma4Unified)
        return (model, try #require(AudioPromptLayout(model.config, marker: "<|audio|>")))
    }

    static func prompt(_ ids: [Int]) -> LMInput {
        LMInput(tokens: MLXArray(ids.map(Int32.init))[.newAxis])
    }

    static func lastLogits(_ model: Gemma4Unified, _ input: LMInput) throws -> [Float] {
        guard case .logits(let output) = try model.prepare(input, cache: try model.newCache(parameters: nil), state: nil, prefill: .init()) else {
            Issue.record("an audio prompt must prefill to logits")
            return []
        }
        return output.logits[0, -1].asType(.float32).asArray(Float.self)
    }

    @Test("A text-only model refuses an audio part with a 400 that names the model, never a silent drop")
    func textOnlyModelRefusesAudio() async throws {
        let engine = try await TinyModel.engine(.qwen3Small)
        let audio = try AudioInput(base64: AudioPartFixture.shortWAV, format: "wav")
        let request = GenerationRequest(prompt: "", maxTokens: 4, temperature: 0, messages: [AudioPartFixture.message(audio)])
        let error = await #expect(throws: BasaltError.self) { try await engine.generate(request: request) }
        #expect(error?.httpStatus == 400)
        #expect(error?.localizedDescription.contains("tiny-qwen3Small does not take audio input") == true)
    }

    @Test("A prompt with audio is uncacheable, with or without images, so different clips never share a cached prefix")
    func audioPromptsAreUncacheable() throws {
        let audio = try AudioInput(base64: AudioPartFixture.shortWAV, format: "wav")
        let image = try ImageInput(data: Data("red".utf8), mime: "image/png")
        let tokens = [1, 2, 9, 9, 3]
        let both = [ChatMessageInput(role: .user, text: "what?", images: [image]).withAudios([audio])]
        #expect(PromptMedia.of(both, carriesMoreThanTokens: true, tokens: tokens, imageToken: 9) == .uncacheable)
        #expect(PromptMedia.of([AudioPartFixture.message(audio)], carriesMoreThanTokens: true, tokens: tokens, imageToken: 9) == .uncacheable)
        let imageOnly = [ChatMessageInput(role: .user, text: "what?", images: [image])]
        #expect(PromptMedia.of(imageOnly, carriesMoreThanTokens: true, tokens: tokens, imageToken: 9) == .images(digests: [image.digest], end: 4))
    }

    @Test("Each clip becomes ceil(samples / audio_samples_per_token) audio tokens between begin- and end-of-audio, in zero-padded rows")
    func clipsExpandToAudioTokens() throws {
        let (_, layout) = try Self.unified()
        #expect(layout.samplesPerToken == 8 && layout.token == 254 && layout.begin == 252 && layout.end == 251)
        let exact = (0 ..< 24).map { Float($0 + 1) / 24 }
        let padded = (0 ..< 20).map { -Float($0 + 1) / 20 }
        let input = try layout.attach([exact, padded], to: Self.prompt([2, 254, 40, 254, 41]))
        let ids = input.text.tokens.asArray(Int.self)
        #expect(ids == [2, 252, 254, 254, 254, 251, 40, 252, 254, 254, 254, 251, 41])
        #expect(ids.count { $0 == layout.token } == exact.count / 8 + (padded.count + 7) / 8)
        let features = try #require(input.audio?.features)
        #expect(features.shape == [6, 8])
        #expect(features[2].asArray(Float.self) == Array(exact.suffix(8)))
        #expect(features[5].asArray(Float.self) == Array(padded.suffix(4)) + [0, 0, 0, 0])
    }

    @Test("A marker count that differs from the clip count, or an empty clip, is refused instead of dropping audio")
    func mismatchIsRefused() throws {
        let (_, layout) = try Self.unified()
        let clip = [Float](repeating: 0.1, count: 8)
        #expect(throws: BasaltError.self) { try layout.attach([clip, clip], to: Self.prompt([2, 254, 3])) }
        #expect(throws: BasaltError.self) { try layout.attach([clip], to: Self.prompt([2, 3])) }
        #expect(throws: BasaltError.self) { try layout.attach([[]], to: Self.prompt([2, 254, 3])) }
    }

    @Test("A Gemma 4 unified model without audio_config, or without an audio marker in its tokenizer, takes no audio")
    func layoutNeedsAudioConfig() throws {
        let config = try JSONDecoder.json5().decode(
            Gemma4UnifiedConfiguration.self,
            from: Data(TinyModel.Family.gemma4Unified.config.replacingOccurrences(of: "\"audio_config\": {", with: "\"unused\": {").utf8))
        #expect(AudioPromptLayout(config, marker: "<|audio|>") == nil)
        let (model, _) = try Self.unified()
        #expect(AudioPromptLayout(model.config, marker: nil) == nil)
    }

    @Test("The tiny Gemma 4 unified model prefills an audio prompt to finite logits that depend on the clip")
    func audioPromptPrefillsToFiniteLogits() throws {
        let (model, layout) = try Self.unified()
        let speech = (0 ..< 40).map { Darwin::sin(Float($0) * 0.4) * 0.5 }
        let silence = [Float](repeating: 0, count: 40)
        let ids = [2, 30, 254, 31, 32]
        let spoken = try Self.lastLogits(model, layout.attach([speech], to: Self.prompt(ids)))
        let silent = try Self.lastLogits(model, layout.attach([silence], to: Self.prompt(ids)))
        #expect(spoken.count == 256)
        #expect(spoken.allSatisfy(\.isFinite) && silent.allSatisfy(\.isFinite))
        #expect(spoken != silent)
    }

    @Test("A tiny Gemma 4 unified engine expands the audio marker and generates; prompt tokens grow by samples / audio_samples_per_token")
    func unifiedEngineGeneratesFromAudio() async throws {
        let engine = try await TinyModel.engine(.gemma4Unified)
        let audio = try AudioInput(base64: AudioPartFixture.shortWAV, format: "wav")
        let request = GenerationRequest(prompt: "", maxTokens: 4, temperature: 0, messages: [AudioPartFixture.message(audio, text: "say")])
        let response = try await engine.generate(request: request)
        #expect(response.promptTokens == (audio.samples.count + 7) / 8 + "say".count + 3)
        #expect(response.completionTokens > 0)
        #expect(response.cachedPromptTokens == 0)
    }
}

@Suite("Audio input limits, ordering, routing and cache safety (#941 review round 1)")
struct InputAudioLimitTests {
    static let garbage = AudioPartFixture.part(data: Data("not audio at all".utf8).base64EncodedString(), format: "wav")

    static func block(_ base64: String) -> OpenAIController.MessageContent.ContentBlock {
        .init(type: "input_audio", text: nil, inputAudio: .init(data: base64, format: "wav"))
    }

    static func decode(_ blocks: [OpenAIController.MessageContent.ContentBlock], secondsLeft: Double) throws(BasaltError) -> [AudioInput] {
        var left = secondsLeft
        return try OpenAIController.MessageContent.blocks(blocks).audios(secondsLeft: &left)
    }

    static func body(_ parts: [String]) -> String {
        AudioPartFixture.body(parts.joined(separator: ","))
    }

    @Test("Nine input_audio parts are a 400 on the count before any clip is decoded")
    func clipCountIsCheckedBeforeDecoding() async throws {
        let response = try await InputAudioRESTTests.post(Self.body(Array(repeating: Self.garbage, count: AudioInput.maxCount + 1)))
        #expect(response.status == .badRequest)
        #expect(response.text.contains("over the limit of \(AudioInput.maxCount) per request"))
        #expect(!response.text.contains("not decodable"))
        #expect(response.request == nil)
    }

    @Test("Clips past the 120 s request total are refused on their header, and the next clip is never decoded")
    func totalDurationIsCheckedBeforeDecoding() async throws {
        let full = AudioPartFixture.part(data: AudioFixture.sine(seconds: 29.5, rate: 16_000, channels: 1).base64EncodedString(), format: "wav")
        let second = AudioPartFixture.part(data: AudioFixture.sine(seconds: 3, rate: 16_000, channels: 1).base64EncodedString(), format: "wav")
        let response = try await InputAudioRESTTests.post(Self.body(Array(repeating: full, count: 4) + [second, Self.garbage]))
        #expect(response.status == .badRequest)
        #expect(response.text.contains("over the limit of 120 s together"))
        #expect(!response.text.contains("not decodable"))
        #expect(response.request == nil)
    }

    @Test("The running total refuses the next clip on its header, or before its bytes once nothing is left")
    func runningTotalStopsDecoding() throws {
        let wav = AudioFixture.sine(seconds: 0.02, rate: 16_000, channels: 1).base64EncodedString()
        let one = try AudioInput(base64: wav, format: "wav")
        #expect(one.sampleCount == 320)
        let short = Self.block(wav)
        let undecodable = Self.block(Data("not audio at all".utf8).base64EncodedString())
        let overHeader = #expect(throws: BasaltError.self) { try Self.decode([short, short, undecodable], secondsLeft: one.seconds * 1.5) }
        #expect(overHeader?.localizedDescription.contains("120 s together") == true)
        let nothingLeft = #expect(throws: BasaltError.self) { try Self.decode([short, undecodable], secondsLeft: one.seconds) }
        #expect(nothingLeft?.localizedDescription.contains("120 s together") == true)
        #expect(try Self.decode([short, short], secondsLeft: one.seconds * 2).count == 2)
    }

    @Test("A clip over 30 s is refused from its header with a 400 that names the per-clip limit")
    func longClipIsRefused() {
        let long = AudioFixture.sine(seconds: 31, rate: 8_000, channels: 1).base64EncodedString()
        let error = #expect(throws: BasaltError.self) { try AudioInput(base64: long, format: "wav") }
        #expect(error?.httpStatus == 400)
        #expect(error?.localizedDescription.contains("over the limit of 30 s per clip") == true)
    }

    @Test("GenerationRequest.validated refuses more than 8 clips and clips decoded without samples, on every endpoint")
    func validatedChecksAudio() throws {
        let audio = try AudioInput(base64: AudioPartFixture.shortWAV, format: "wav")
        let many = GenerationRequest(prompt: "", messages: [ChatMessageInput(role: .user, text: "hi").withAudios(Array(repeating: audio, count: 9))])
        let count = #expect(throws: BasaltError.self) { try many.validated() }
        #expect(count?.localizedDescription.contains("over the limit of 8 per request") == true)
        let decoded = try JSONDecoder().decode(
            ChatMessageInput.self, from: Data(#"{"role":"user","text":"hi","audios":[{"sha256":"ab","samples":16000}]}"#.utf8))
        #expect(decoded.audios.count == 1)
        let empty = #expect(throws: BasaltError.self) { try GenerationRequest(prompt: "", messages: [decoded]).validated() }
        #expect(empty?.httpStatus == 400)
        #expect(empty?.localizedDescription.contains("holds no samples") == true)
        #expect(throws: Never.self) { try GenerationRequest(prompt: "", messages: [AudioPartFixture.message(audio)]).validated() }
    }

    @Test("A clip longer than the model's audio_soft_tokens_per_image is a 400 that names the model limit")
    func clipIsCappedAtModelTokens() throws {
        let config = try JSONDecoder.json5().decode(
            Gemma4UnifiedConfiguration.self,
            from: Data(TinyModel.Family.gemma4Unified.config.replacingOccurrences(
                of: "\"boa_token_id\": 252", with: "\"audio_soft_tokens_per_image\": 4, \"boa_token_id\": 252").utf8))
        let layout = try #require(AudioPromptLayout(config, marker: "<|audio|>"))
        #expect(layout.maxTokens == 4)
        let prompt = InputAudioEngineTests.prompt([2, 254, 3])
        #expect(try layout.attach([[Float](repeating: 0.1, count: 32)], to: prompt).text.tokens.dim(-1) == 8)
        let error = #expect(throws: BasaltError.self) { try layout.attach([[Float](repeating: 0.1, count: 40)], to: prompt) }
        #expect(error?.httpStatus == 400)
        #expect(error?.localizedDescription.contains("limit of 4 audio tokens") == true)
    }

    @Test("A cloud route never gets images or audio: it falls back to the local model or is a 400; text still goes to the cloud")
    func cloudTargetKeepsMediaLocal() throws {
        let audio = try AudioInput(base64: AudioPartFixture.shortWAV, format: "wav")
        let media = GenerationRequest(prompt: "", messages: [AudioPartFixture.message(audio)])
        let cloud = ModelRouter.ModelLocation.cloud(provider: .openrouter, models: ["openai/gpt-4o"])
        guard case .local(let path) = try ModelRouter.keepingMedia(media, on: cloud, localFallback: "local-gemma") else {
            Issue.record("audio must stay local when a local fallback exists")
            return
        }
        #expect(path == "local-gemma")
        let error = #expect(throws: BasaltError.self) { try ModelRouter.keepingMedia(media, on: cloud, localFallback: nil) }
        #expect(error?.httpStatus == 400)
        let text = GenerationRequest(prompt: "", messages: [ChatMessageInput(role: .user, text: "hi")])
        guard case .cloud = try ModelRouter.keepingMedia(text, on: cloud, localFallback: nil) else {
            Issue.record("a text request keeps its cloud route")
            return
        }
    }

    @Test("input_audio in a tool result is a 400, never a silent drop")
    func toolAudioIsRefused() async throws {
        let part = AudioPartFixture.part(data: AudioPartFixture.shortWAV, format: "wav")
        let body = #"{"messages":[{"role":"user","content":"hi"},{"role":"tool","tool_call_id":"c1","content":[\#(part)]}],"max_tokens":8}"#
        let response = try await InputAudioRESTTests.post(body)
        #expect(response.status == .badRequest)
        #expect(response.text.contains("tool result cannot carry input_audio"))
        #expect(response.request == nil)
    }

    @Test("input_audio in an assistant message, trailing prefill or earlier turn, is a 400 that says so, not a marker-count mismatch (#951)", arguments: [false, true])
    func assistantAudioIsRefused(trailing: Bool) async throws {
        let part = AudioPartFixture.part(data: AudioPartFixture.shortWAV, format: "wav")
        let assistant = #"{"role":"assistant","content":[{"type":"text","text":"It says"},\#(part)]}"#
        let turns = trailing ? #"{"role":"user","content":"hi"},\#(assistant)"# : #"{"role":"user","content":"hi"},\#(assistant),{"role":"user","content":"again"}"#
        let response = try await InputAudioRESTTests.post(#"{"messages":[\#(turns)],"max_tokens":8}"#)
        #expect(response.status == .badRequest)
        #expect(response.text.contains("an assistant message cannot carry input_audio; send the audio in a user message"))
        #expect(response.request == nil)
    }

    @Test("Two clips interleaved with text keep their places: each marker lands where its part sits")
    func markersFollowPartOrder() throws {
        let part = AudioPartFixture.part(data: AudioPartFixture.shortWAV, format: "wav")
        let content = #"[{"type":"text","text":"first"},\#(part),{"type":"text","text":"then \#(AudioInput.slot)"},\#(part)]"#
        let data = Data(#"{"messages":[{"role":"user","content":\#(content)}],"max_tokens":8}"#.utf8)
        let message = try #require(try OpenAIController.chatMessages(ChatRequestFastReader.read(data).dto.messages).first)
        #expect(message.audios.count == 2)
        #expect(message.text == "first\n\(AudioInput.slot)\nthen \n\(AudioInput.slot)")
        let (_, layout) = try InputAudioEngineTests.unified()
        #expect(layout.marked([message]).first?.text == "first\n<|audio|>\nthen \n<|audio|>")
    }

    @Test("A typed <|audio|> in user text is neutralized and never counts as a clip marker")
    func typedMarkerIsNeutralized() throws {
        let (_, layout) = try InputAudioEngineTests.unified()
        let audio = try AudioInput(base64: AudioPartFixture.shortWAV, format: "wav")
        let marked = layout.marked([
            ChatMessageInput(role: .user, text: "say <|audio|> \(AudioInput.slot)").withAudios([audio]),
            ChatMessageInput(role: .user, text: "plain <|audio|>"),
        ])
        let joined = "<" + ControlTokenGuard.joiner + "|audio|>"
        #expect(marked.map(\.text) == ["say \(joined) <|audio|>", "plain \(joined)"])
        #expect(marked.first?.audios == [audio])
    }

    @Test("The relay's copy of a request keeps each clip's digest and sample count but drops the samples")
    func relayCopyDropsSamples() throws {
        let audio = try AudioInput(base64: AudioPartFixture.shortWAV, format: "wav")
        let stripped = try #require(GenerationRequest(prompt: "", messages: [AudioPartFixture.message(audio)]).withoutAudioSamples.messages?.first?.audios.first)
        #expect(stripped.samples.isEmpty)
        #expect(stripped.sampleCount == audio.samples.count)
        #expect(stripped == audio)
    }

    @Test("Two different clips of the same length under one cache key are each prefilled in full, with different first-token logprobs")
    func sameLengthClipsNeverShareCachedAudio() async throws {
        let engine = try await TinyModel.engine(.gemma4Unified, promptCacheBytes: 1 << 26)
        func run(_ amplitude: Double) async throws -> GenerationResponse {
            let wav = AudioFixture.sine(seconds: 0.02, rate: 16_000, channels: 1, amplitude: amplitude).base64EncodedString()
            var request = GenerationRequest(
                prompt: "", maxTokens: 2, temperature: 0, messages: [AudioPartFixture.message(try AudioInput(base64: wav, format: "wav"), text: "say")]
            ).withCacheKey("ns")
            request.logprobs = true
            return try await engine.generate(request: request)
        }
        let loud = try await run(0.5)
        let quiet = try await run(0.05)
        #expect(loud.promptTokens == quiet.promptTokens)
        #expect(quiet.cachedPromptTokens == 0)
        let loudFirst = try #require(loud.tokenTelemetry?.first).topLogprobs.map(\.logprob)
        let quietFirst = try #require(quiet.tokenTelemetry?.first).topLogprobs.map(\.logprob)
        #expect(loudFirst != quietFirst)
    }
}
