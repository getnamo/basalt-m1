import Foundation
import CryptoKit

public struct AudioInput: Sendable, Codable, Equatable {
    public static let formats = ["wav", "mp3"]
    public static let maxEncodedCharacters = (AudioClip.maxBytes + 2) / 3 * 4
    public static let maxCount = 8
    public static let maxClipSeconds = 30.0
    public static let maxSeconds = 120.0
    public static let slot = "\u{FFFC}"

    public let samples: [Float]
    public let sampleCount: Int
    public let digest: String

    private init(samples: [Float], sampleCount: Int, digest: String) {
        self.samples = samples
        self.sampleCount = sampleCount
        self.digest = digest
    }

    public init(base64: some StringProtocol, format: String, secondsLeft: Double = AudioInput.maxSeconds) throws(BasaltError) {
        let format = format.lowercased()
        guard Self.formats.contains(format) else {
            throw .invalidRequestStructure(details: "input_audio format '\(format.prefix(16))' is not supported; send wav or mp3")
        }
        guard secondsLeft > 0 else { throw Self.overTotal }
        guard base64.utf8.count <= Self.maxEncodedCharacters else {
            throw .invalidRequestStructure(details: "an input_audio part is over the limit of \(AudioClip.maxBytes >> 20) MB per clip")
        }
        guard let data = Data(base64Encoded: String(base64)), !data.isEmpty else {
            throw .invalidRequestStructure(details: "the input_audio data is empty or not valid base64")
        }
        let clip = try AudioClip(encoded: data, format: format) { seconds throws(BasaltError) in
            try Self.admit(seconds, secondsLeft: secondsLeft)
        }
        self.init(
            samples: clip.samples, sampleCount: clip.samples.count,
            digest: SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined())
    }

    public var seconds: Double { Double(sampleCount) / AudioClip.sampleRate }

    public var withoutSamples: AudioInput {
        AudioInput(samples: [], sampleCount: sampleCount, digest: digest)
    }

    static var overTotal: BasaltError {
        .invalidRequestStructure(details: "the input_audio clips of a request last over the limit of \(Int(maxSeconds)) s together")
    }

    static func admit(_ seconds: Double, secondsLeft: Double) throws(BasaltError) {
        guard seconds <= maxClipSeconds else {
            throw .invalidRequestStructure(
                details: "an input_audio clip lasts \(Int(seconds.rounded(.up))) s, over the limit of \(Int(maxClipSeconds)) s per clip")
        }
        guard seconds <= secondsLeft else { throw overTotal }
    }

    public static func checkCount(_ count: Int) throws(BasaltError) {
        guard count <= maxCount else {
            throw .invalidRequestStructure(details: "a request carries \(count) input_audio clips, over the limit of \(maxCount) per request")
        }
    }

    public static func checkLimits(_ audios: [AudioInput]) throws(BasaltError) {
        try checkCount(audios.count)
        guard !audios.contains(where: \.samples.isEmpty) else {
            throw .invalidRequestStructure(details: "an audio clip holds no samples; send audio as an input_audio content part")
        }
        var secondsLeft = maxSeconds
        for audio in audios {
            try admit(audio.seconds, secondsLeft: secondsLeft)
            secondsLeft -= audio.seconds
        }
    }

    public static func == (lhs: AudioInput, rhs: AudioInput) -> Bool {
        lhs.digest == rhs.digest && lhs.sampleCount == rhs.sampleCount
    }

    enum CodingKeys: String, CodingKey {
        case sha256, samples
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.init(
            samples: [], sampleCount: try container.decodeIfPresent(Int.self, forKey: .samples) ?? 0,
            digest: try container.decode(String.self, forKey: .sha256))
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(digest, forKey: .sha256)
        try container.encode(sampleCount, forKey: .samples)
    }
}
