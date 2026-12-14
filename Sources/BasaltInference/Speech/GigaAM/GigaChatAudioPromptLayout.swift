import Foundation
import MLX
import MLXLMCommon
import BasaltCore

struct GigaChatAudioPromptLayout: AudioPrompting, Equatable {
    static let stampCharacters = (0 ... 9).map(String.init) + [":"]
    static let maxStampSeconds = 100 * 3_600

    let marker: String
    let token: Int
    let stampTokens: [Int]
    let configuration: GigaChatAudioConfiguration

    init?(_ configuration: GigaChatAudioConfiguration, marker: String?, stampTokens: [Int]) {
        guard let marker, !marker.isEmpty, stampTokens.count == Self.stampCharacters.count else { return nil }
        self.marker = marker
        token = configuration.audioTokenId
        self.stampTokens = stampTokens
        self.configuration = configuration
    }

    static func of(_ context: ModelContext) -> GigaChatAudioPromptLayout? {
        guard let model = context.model as? GigaChatAudioModel else { return nil }
        let encoded = stampCharacters.map { context.tokenizer.encode(text: $0, addSpecialTokens: false) }
        guard encoded.allSatisfy({ $0.count == 1 }) else { return nil }
        return GigaChatAudioPromptLayout(
            model.audio, marker: context.tokenizer.convertIdToToken(model.audio.audioTokenId), stampTokens: encoded.map { $0[0] })
    }

    var extractor: GigaAMFeatureExtractor { GigaAMFeatureExtractor(configuration) }

    func stamp(seconds: Int) -> [Int] {
        let (hours, minutes, rest) = (seconds / 3_600, seconds % 3_600 / 60, seconds % 60)
        return [hours / 10, hours % 10, 10, minutes / 10, minutes % 10, 10, rest / 10, rest % 10].map { stampTokens[$0] }
    }

    func block(samples: Int) -> [Int] {
        let count = configuration.embeddingCount(samples: samples)
        let marks = Dictionary(configuration.timingMarks(embeddings: count).map { ($0.position, $0.seconds) }) { first, _ in first }
        var block: [Int] = []
        block.reserveCapacity(count + 8 * (marks.count + 1))
        for position in 0 ..< count {
            if let seconds = marks[position] { block += stamp(seconds: seconds) }
            block.append(token)
        }
        if configuration.boundaryTimings.addDurations { block += stamp(seconds: samples / extractor.sampleRate) }
        return block
    }

    func blocks(_ clips: [[Float]]) throws(BasaltError) -> [[Int]] {
        var blocks: [[Int]] = []
        for clip in clips {
            guard clip.count > extractor.padding else {
                throw .invalidRequestStructure(
                    details: "an audio clip of \(clip.count) samples is shorter than this model's \(extractor.padding * 1_000 / extractor.sampleRate) ms analysis window")
            }
            guard clip.count / extractor.sampleRate < Self.maxStampSeconds else {
                throw .invalidRequestStructure(details: "an audio clip lasts over the 100 hours its HH:MM:SS timing tokens can name")
            }
            blocks.append(block(samples: clip.count))
        }
        return blocks
    }

    func processedAudio(_ clips: [[Float]]) throws(BasaltError) -> LMInput.ProcessedAudio {
        var mels: [MLXArray] = []
        for clip in clips { mels.append(try extractor.logMel(clip)) }
        let frames = mels.map { $0.dim(0) }
        let longest = frames.max() ?? 0
        let features = stacked(mels.map { padded($0, widths: [.init((0, longest - $0.dim(0))), .init((0, 0))]) })
        let mask = MLXArray(frames.flatMap { count in (0 ..< longest).map { $0 < count } }, [frames.count, longest])
        return LMInput.ProcessedAudio(features: features, mask: mask)
    }

    func placing(_ count: Int, in text: String) -> String {
        let pieces = text.components(separatedBy: AudioInput.slot)
        let missing = max(0, count - pieces.count + 1)
        var placed = (0 ..< missing).map(file).joined()
        for (index, piece) in pieces.enumerated() {
            if index > 0 { placed += file(missing + index - 1) }
            placed += piece
        }
        return placed
    }

    func file(_ index: Int) -> String {
        "<|file|>{\"id\": \"audio_\(index)\", \"name\": \"audio_\(index)\", \"type\": \"audio\"}\(marker)<|/file|>"
    }
}
