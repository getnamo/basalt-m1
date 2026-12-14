import Foundation
import MLX

enum CohereAsrV2Audio {
    static let sampleRate = 16_000
    static let nFFT = 512
    static let winLength = 400
    static let hopLength = 160
    static let preemphasis: Float = 0.97
    static let dither: Float = 1e-5
    static let logZeroGuard: Float = 1 / Float(1 << 24)
    static let epsilon: Float = 1e-5
    static let maxChunkSamples = 35 * sampleRate
    static let searchSamples = 5 * sampleRate
    static let energyWindowSamples = 1_600

    static func chunkRanges(for samples: [Float]) -> [Range<Int>] {
        guard !samples.isEmpty else { return [] }
        if samples.count <= maxChunkSamples { return [0 ..< samples.count] }
        var ranges: [Range<Int>] = []
        var position = 0
        while position < samples.count {
            let limit = min(position + maxChunkSamples, samples.count)
            if limit >= samples.count {
                ranges.append(position ..< samples.count)
                break
            }
            let searchStart = max(position, limit - searchSamples)
            let split = quietestBoundary(in: samples, from: searchStart, to: limit)
            let end = max(position + 1, min(split, samples.count))
            ranges.append(position ..< end)
            position = end
        }
        return ranges
    }

    static func quietestBoundary(in samples: [Float], from start: Int, to end: Int) -> Int {
        guard end - start > energyWindowSamples else { return (start + end) / 2 }
        var bestIndex = start
        var bestEnergy = Float.infinity
        let lastStart = end - energyWindowSamples
        for index in stride(from: start, to: lastStart, by: energyWindowSamples) {
            var sumSq: Float = 0
            for offset in 0 ..< energyWindowSamples {
                let v = samples[index + offset]
                sumSq += v * v
            }
            if sumSq < bestEnergy {
                bestEnergy = sumSq
                bestIndex = index
            }
        }
        return bestIndex
    }

    static func logMel(
        _ samples: ArraySlice<Float>,
        filters: MLXArray,
        window: MLXArray,
        dither: Float = CohereAsrV2Audio.dither
    ) -> MLXArray {
        let validFrames = samples.count / hopLength
        guard validFrames > 0 else {
            return MLXArray.zeros([0, filters.dim(0)], dtype: .float32)
        }
        var signal = MLXArray(Array(samples)).asType(.float32)
        if dither > 0 {
            let noise = MLXRandom.normal([samples.count], dtype: .float32, key: MLXRandom.key(UInt64(samples.count)))
            signal = signal + dither * noise
        }
        if preemphasis > 0, samples.count > 1 {
            signal = concatenated(
                [signal[0 ..< 1], signal[1...] - preemphasis * signal[0 ..< (samples.count - 1)]],
                axis: 0)
        }
        let paddedSignal = padded(signal, widths: [IntOrPair((nFFT / 2, nFFT / 2))])
        let starts = MLXArray(Int32(0) ..< Int32(validFrames)).expandedDimensions(axis: 1) * Int32(hopLength)
        let offsets = MLXArray(Int32(0) ..< Int32(nFFT)).expandedDimensions(axis: 0)
        let windowed = paddedSignal[starts + offsets] * window
        let power = abs(MLXFFT.rfft(windowed, axis: -1)).square()
        let mel = log(matmul(power, filters.transposed()) + logZeroGuard)
        return normalize(mel, frames: validFrames)
    }

    static func normalize(_ mel: MLXArray, frames: Int) -> MLXArray {
        let mean = mel.mean(axis: 0, keepDims: true)
        guard frames > 1 else { return (mel - mean) / epsilon }
        let variance = (mel - mean).square().sum(axis: 0, keepDims: true) / Float(frames - 1)
        return (mel - mean) / (sqrt(variance) + epsilon)
    }
}
