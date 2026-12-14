import Foundation
import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("GigaChat3.1-Audio on real weights: FLEURS ru/en word error rate against the model card, a question about a clip, decode speed and peak memory (#897)", .serialized)
struct GigaChatAudioRealModelTests {
    struct Clip: Decodable {
        let audio: String
        let norm: String
        let lang: String
    }

    static var env: [String: String] { ProcessInfo.processInfo.environment }

    static var modelPath: String? {
        guard env["BASALT_E2E"] == "1", let entry = env["BASALT_E2E_GIGACHAT_AUDIO_MODEL"] else { return nil }
        return GoldenLogitsRealModelTests.path(entry)
    }

    static var clipsDirectory: URL? {
        env["BASALT_E2E_ASR_CLIPS"].map { URL(fileURLWithPath: $0) }
    }

    static let prompts = [
        "ru": "Расшифруй аудиозапись дословно. Выведи только текст речи.",
        "en": "Transcribe the audio verbatim. Output only the spoken text.",
    ]

    static let cardWER = ["ru": 0.044, "en": 0.065]

    static func clips(_ lang: String) throws -> [Clip] {
        let manifest = try #require(clipsDirectory).appendingPathComponent("\(lang).jsonl")
        return try String(contentsOf: manifest, encoding: .utf8)
            .split(separator: "\n")
            .map { try JSONDecoder().decode(Clip.self, from: Data($0.utf8)) }
    }

    static func audio(_ clip: Clip) throws -> AudioInput? {
        let data = try Data(contentsOf: URL(fileURLWithPath: clip.audio))
        return try? AudioInput(base64: data.base64EncodedString(), format: "wav")
    }

    static func folded(_ text: String) -> String {
        text.replacingOccurrences(of: "ё", with: "е").replacingOccurrences(of: "Ё", with: "Е")
    }

    static func request(_ audio: AudioInput, text: String, maxTokens: Int) -> GenerationRequest {
        GenerationRequest(
            prompt: "", maxTokens: maxTokens, temperature: 0, topP: 1,
            messages: [ChatMessageInput(role: .user, text: text).withAudios([audio])])
    }

    static func corpusWER(_ pairs: [(reference: String, hypothesis: String)]) -> Double {
        let words = pairs.map { NemotronTranscribeRealModelTests.normalizeWords(folded($0.reference)).count }
        let errors = zip(pairs, words).map { pair, count in
            NemotronTranscribeRealModelTests.wordErrorRate(reference: folded(pair.reference), hypothesis: folded(pair.hypothesis)) * Double(count)
        }
        return errors.reduce(0, +) / Double(max(1, words.reduce(0, +)))
    }

    @Test("FLEURS ru and en: corpus WER stays within 2.5x of the card (4.4 % / 6.5 %), a question about a Russian clip gets an answer, decode speed and peak memory are logged",
          .enabled(if: modelPath != nil && clipsDirectory != nil,
                   "set BASALT_E2E=1, BASALT_E2E_GIGACHAT_AUDIO_MODEL=<repo or path> and BASALT_E2E_ASR_CLIPS=<dir with ru.jsonl, en.jsonl>"))
    func fleursWordErrorRate() async throws {
        let path = try #require(Self.modelPath)
        let log = try await ModelRunLog("gigachat-audio-asr", modelPath: path)
        defer { log.releaseGPU() }
        let engine = MLXInferenceEngine(EngineConfiguration.standard)
        try await log.step("load") { try await engine.load(modelPath: path) }
        Memory.peakMemory = 0

        for lang in ["ru", "en"] {
            var pairs: [(reference: String, hypothesis: String)] = []
            var speeds: [Double] = []
            var skipped = 0
            for clip in try Self.clips(lang) {
                guard let audio = try Self.audio(clip) else {
                    skipped += 1
                    continue
                }
                let reply = try await engine.generate(request: Self.request(audio, text: Self.prompts[lang, default: ""], maxTokens: 256))
                pairs.append((clip.norm, reply.generatedText))
                speeds.append(reply.tokensPerSecond)
            }
            let wer = Self.corpusWER(pairs)
            let card = try #require(Self.cardWER[lang])
            log.record(
                "fleurs-\(lang)",
                String(format: "clips %d (skipped %d over 30 s), corpus WER %.2f %% (card %.1f %%), decode median %.1f tok/s, peak %d MB",
                       pairs.count, skipped, wer * 100, card * 100, speeds.sorted()[speeds.count / 2], Memory.peakMemory >> 20))
            #expect(pairs.count >= 40)
            #expect(wer <= card * 2.5)
        }

        let clip = try #require(try Self.clips("ru").first)
        let audio = try #require(try Self.audio(clip))
        let answer = try await engine.generate(
            request: Self.request(audio, text: "О чём говорится в этой записи? Ответь одним предложением.", maxTokens: 128))
        log.record("qa-ru", String(format: "decode %.1f tok/s, reference %@, answer %@", answer.tokensPerSecond, clip.norm.debugDescription, answer.generatedText.debugDescription))
        #expect(!answer.generatedText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        #expect(await engine.checkInvariants(idle: true) == [])
    }
}
