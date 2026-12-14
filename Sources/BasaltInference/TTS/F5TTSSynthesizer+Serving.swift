import Foundation
import MLX
import BasaltCore

extension F5TTSSynthesizer {
    package static func estimatedTotalFrames(refFrames: Int, text: String, referenceText: String) -> Int {
        let refChars = max(1, referenceText.utf8.count)
        let genChars = max(1, text.utf8.count)
        let genFrames = max(8, Int((Double(refFrames) * Double(genChars) / Double(refChars)).rounded()))
        return refFrames + genFrames
    }

    package static func defaultVoices(model: String) -> [VoiceSpec] {
        [
            VoiceSpec(id: "clone", name: "Voice Clone (requires reference_audio)", language: "en", model: model, compute: .mlx),
        ]
    }

    nonisolated static func makeSpeechStream(
        owner: F5TTSSynthesizer,
        text: String,
        referenceAudio: [Float],
        referenceText: String,
        expectedEpoch: Int
    ) -> AsyncThrowingStream<AudioChunk, any Error> {
        let rate = SpeechRequest.defaultSampleRate
        return AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    try Task.checkCancellation()
                    let samples = try await owner.runSynthesize(
                        text: text,
                        referenceAudio: referenceAudio,
                        referenceText: referenceText,
                        expectedEpoch: expectedEpoch
                    )
                    let chunkLen = max(1_200, rate / 8)
                    var offset = 0
                    while offset < samples.count {
                        try Task.checkCancellation()
                        let next = min(samples.count, offset + chunkLen)
                        continuation.yield(
                            AudioChunk(samples: Array(samples[offset ..< next]), sampleRate: rate, isFinal: next == samples.count)
                        )
                        offset = next
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    package static func resolveVocosDirectory(for modelDirectory: URL) throws(BasaltError) -> URL {
        let fm = FileManager.default
        let bundled = modelDirectory.appending(component: "vocos")
        if fm.fileExists(atPath: bundled.appending(component: "model.safetensors").path) {
            return bundled
        }
        if let envPath = ProcessInfo.processInfo.environment["BASALT_VOCOS_DIR"], !envPath.isEmpty {
            let envURL = URL(fileURLWithPath: envPath)
            if fm.fileExists(atPath: envURL.appending(component: "model.safetensors").path) {
                return envURL
            }
        }
        let snapshots = fm.homeDirectoryForCurrentUser
            .appending(path: ".cache/huggingface/hub/models--lucasnewman--vocos-mel-24khz/snapshots")
        if let entries = try? fm.contentsOfDirectory(at: snapshots, includingPropertiesForKeys: nil) {
            for candidate in entries.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
                if fm.fileExists(atPath: candidate.appending(component: "model.safetensors").path) {
                    return candidate
                }
            }
        }
        throw .weightsCorrupted(
            path: modelDirectory.path,
            reason: "f5-tts: missing Vocos-24kHz vocoder (expected 'vocos/model.safetensors', BASALT_VOCOS_DIR, or cached lucasnewman/vocos-mel-24khz)"
        )
    }
}
