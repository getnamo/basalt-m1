import Foundation
import MLX
import BasaltCore

struct GigaAMFeatureExtractor: Sendable, Equatable {
    static let logFloor: Float = 1e-9
    static let logCeiling: Float = 1e9

    let sampleRate: Int
    let mels: Int

    init(_ configuration: GigaChatAudioConfiguration) {
        sampleRate = configuration.featureExtractor.sampleRate
        mels = configuration.featureExtractor.features
    }

    var hopLength: Int { sampleRate / 100 }
    var fftSize: Int { sampleRate / 40 }
    var padding: Int { fftSize / 2 }

    func frames(samples: Int) -> Int { 1 + samples / hopLength }

    func logMel(_ samples: [Float]) throws(BasaltError) -> MLXArray {
        guard samples.count > padding else {
            throw .invalidRequestStructure(
                details: "an audio clip of \(samples.count) samples is shorter than this model's \(padding * 1_000 / sampleRate) ms analysis window")
        }
        let count = frames(samples: samples.count)
        let starts = MLXArray(Int32(0) ..< Int32(count)).expandedDimensions(axis: 1) * Int32(hopLength)
        let offsets = MLXArray(Int32(0) ..< Int32(fftSize)).expandedDimensions(axis: 0)
        let windowed = MLXArray(reflectPadded(samples))[starts + offsets] * MLXArray(hannWindow())
        let power = abs(MLXFFT.rfft(windowed, axis: -1)).square()
        let mel = matmul(power, MLXArray(filterBank(), [fftSize / 2 + 1, mels]))
        return log(MLX.clip(mel, min: Self.logFloor, max: Self.logCeiling))
    }

    func reflectPadded(_ samples: [Float]) -> [Float] {
        let left = (1 ... padding).reversed().map { samples[$0] }
        let right = (1 ... padding).map { samples[samples.count - 1 - $0] }
        return left + samples + right
    }

    func hannWindow() -> [Float] {
        (0 ..< fftSize).map { Float(0.5 - 0.5 * Foundation.cos(2 * Double.pi * Double($0) / Double(fftSize))) }
    }

    func filterBank() -> [Float] {
        let bins = fftSize / 2 + 1
        let nyquist = Double(sampleRate) / 2
        let top = Self.hertzToMel(nyquist)
        let edges = (0 ..< mels + 2).map { Self.melToHertz(top * Double($0) / Double(mels + 1)) }
        var weights = [Float](repeating: 0, count: bins * mels)
        for bin in 0 ..< bins {
            let frequency = nyquist * Double(bin) / Double(bins - 1)
            for filter in 0 ..< mels {
                let rising = (frequency - edges[filter]) / (edges[filter + 1] - edges[filter])
                let falling = (edges[filter + 2] - frequency) / (edges[filter + 2] - edges[filter + 1])
                weights[bin * mels + filter] = Float(max(0, min(rising, falling)))
            }
        }
        return weights
    }

    static func hertzToMel(_ hertz: Double) -> Double { 2_595 * Foundation.log10(1 + hertz / 700) }

    static func melToHertz(_ mel: Double) -> Double { 700 * (Foundation.pow(10, mel / 2_595) - 1) }
}
