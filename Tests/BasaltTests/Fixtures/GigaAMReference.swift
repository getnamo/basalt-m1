import Foundation
import MLX
@testable import BasaltInference

struct GigaAMReference {
    typealias Rows = [[Double]]

    let weights: [String: (values: [Double], shape: [Int])]
    let configuration: GigaChatAudioConfiguration

    init(_ model: GigaChatAudioModel) {
        weights = Dictionary(uniqueKeysWithValues: model.parameters().flattened().map { key, value in
            (key, (values: value.asType(.float32).asArray(Float.self).map(Double.init), shape: value.shape))
        })
        configuration = model.audio
    }

    func values(_ key: String) -> [Double] { weights[key]?.values ?? [] }

    func linear(_ x: Rows, _ prefix: String) -> Rows {
        let (w, b) = (values(prefix + ".weight"), values(prefix + ".bias"))
        let inputs = x.first?.count ?? 0
        let outputs = w.count / max(inputs, 1)
        return x.map { row in
            (0 ..< outputs).map { o in (0 ..< inputs).reduce(b.isEmpty ? 0 : b[o]) { $0 + w[o * inputs + $1] * row[$1] } }
        }
    }

    func layerNorm(_ x: Rows, _ prefix: String) -> Rows {
        let (w, b) = (values(prefix + ".weight"), values(prefix + ".bias"))
        return x.map { row in
            let mean = row.reduce(0, +) / Double(row.count)
            let variance = row.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Double(row.count)
            let scale = 1 / (variance + 1e-5).squareRoot()
            return row.indices.map { (row[$0] - mean) * scale * w[$0] + b[$0] }
        }
    }

    func conv1d(_ x: Rows, _ prefix: String, stride: Int, groups: Int = 1) -> Rows {
        guard let shape = weights[prefix + ".weight"]?.shape else { return [] }
        let (w, b) = (values(prefix + ".weight"), values(prefix + ".bias"))
        let (outputs, kernel, perGroup) = (shape[0], shape[1], shape[2])
        let pad = (kernel - 1) / 2
        let length = (x.count + 2 * pad - kernel) / stride + 1
        let outputsPerGroup = outputs / groups
        return (0 ..< length).map { t in
            (0 ..< outputs).map { o in
                let group = o / outputsPerGroup
                var sum = b[o]
                for k in 0 ..< kernel {
                    let source = t * stride + k - pad
                    guard x.indices.contains(source) else { continue }
                    for c in 0 ..< perGroup { sum += w[(o * kernel + k) * perGroup + c] * x[source][group * perGroup + c] }
                }
                return sum
            }
        }
    }

    static func silu(_ x: Double) -> Double { x / (1 + Foundation.exp(-x)) }

    static func sigmoid(_ x: Double) -> Double { 1 / (1 + Foundation.exp(-x)) }
}

extension GigaAMReference {
    func rotated(_ x: Rows) -> Rows {
        let encoder = configuration.encoder
        let size = encoder.headSize
        let half = size / 2
        return x.enumerated().map { t, row in
            let position = Double(t % encoder.chunkSize)
            var out = row
            for head in 0 ..< encoder.heads {
                for i in 0 ..< half {
                    let angle = position * Foundation.pow(Double(encoder.base), -2 * Double(i) / Double(size))
                    let (a, b) = (row[head * size + i], row[head * size + i + half])
                    out[head * size + i] = a * Foundation.cos(angle) - b * Foundation.sin(angle)
                    out[head * size + i + half] = a * Foundation.sin(angle) + b * Foundation.cos(angle)
                }
            }
            return out
        }
    }

    func attention(_ x: Rows, _ prefix: String) -> Rows {
        let encoder = configuration.encoder
        let rotated = rotated(x)
        let (q, k, v) = (linear(rotated, prefix + ".linear_q"), linear(rotated, prefix + ".linear_k"), linear(x, prefix + ".linear_v"))
        let size = encoder.headSize
        let out: Rows = x.indices.map { t in
            let block = (t / encoder.chunkSize) * encoder.chunkSize
            let keys = Array(block ..< min(block + encoder.chunkSize, x.count))
            return (0 ..< encoder.heads).flatMap { head -> [Double] in
                let range = head * size ..< (head + 1) * size
                let scores = keys.map { s in range.reduce(0) { $0 + q[t][$1] * k[s][$1] } / Double(size).squareRoot() }
                let top = scores.max() ?? 0
                let exps = scores.map { Foundation.exp($0 - top) }
                let total = exps.reduce(0, +)
                return range.map { d in zip(keys, exps).reduce(0) { $0 + $1.1 / total * v[$1.0][d] } }
            }
        }
        return linear(out, prefix + ".linear_out")
    }

    func convolution(_ x: Rows, _ prefix: String) -> Rows {
        let gated = conv1d(x, prefix + ".pointwise_conv1", stride: 1).map { row in
            let half = row.count / 2
            return (0 ..< half).map { row[$0] * Self.sigmoid(row[$0 + half]) }
        }
        let depthwise = conv1d(gated, prefix + ".depthwise_conv", stride: 1, groups: gated.first?.count ?? 1)
        let normed = layerNorm(depthwise, prefix + ".batch_norm").map { $0.map(Self.silu) }
        return conv1d(normed, prefix + ".pointwise_conv2", stride: 1)
    }

    func feedForward(_ x: Rows, _ prefix: String) -> Rows {
        linear(linear(x, prefix + ".linear1").map { $0.map(Self.silu) }, prefix + ".linear2")
    }

    static func add(_ a: Rows, _ b: Rows, scale: Double = 1) -> Rows {
        zip(a, b).map { zip($0, $1).map { $0 + scale * $1 } }
    }

    func layer(_ x: Rows, _ prefix: String) -> Rows {
        var h = Self.add(x, feedForward(layerNorm(x, prefix + ".norm_feed_forward1"), prefix + ".feed_forward1"), scale: 0.5)
        h = Self.add(h, attention(layerNorm(h, prefix + ".norm_self_att"), prefix + ".self_attn"))
        h = Self.add(h, convolution(layerNorm(h, prefix + ".norm_conv"), prefix + ".conv"))
        h = Self.add(h, feedForward(layerNorm(h, prefix + ".norm_feed_forward2"), prefix + ".feed_forward2"), scale: 0.5)
        return layerNorm(h, prefix + ".norm_out")
    }

    func encode(_ mel: Rows) -> Rows {
        let encoder = configuration.encoder
        var x = mel
        for stage in 0 ..< encoder.subsamplingStages {
            x = conv1d(x, "encoder.pre_encode.conv.\(2 * stage)", stride: 2).map { $0.map { max($0, 0) } }
        }
        for index in 0 ..< encoder.layers { x = layer(x, "encoder.layers.\(index)") }
        let factor = configuration.subsampler.factor
        let width = x.first?.count ?? 0
        let padded = x + Array(repeating: [Double](repeating: 0, count: width), count: (factor - x.count % factor) % factor)
        let stacked = stride(from: 0, to: padded.count, by: factor).map { Array(padded[$0 ..< $0 + factor].joined()) }
        return linear(stacked, "modality_adapter.projector.linear")
    }

    static func logMel(_ samples: [Float], extractor: GigaAMFeatureExtractor) -> Rows {
        let signal = extractor.reflectPadded(samples).map(Double.init)
        let window = extractor.hannWindow().map(Double.init)
        let filters = extractor.filterBank().map(Double.init)
        let (size, bins, mels) = (extractor.fftSize, extractor.fftSize / 2 + 1, extractor.mels)
        return (0 ..< extractor.frames(samples: samples.count)).map { frame in
            let start = frame * extractor.hopLength
            let power = (0 ..< bins).map { bin -> Double in
                var (re, im) = (0.0, 0.0)
                for n in 0 ..< size {
                    let angle = -2 * Double.pi * Double(bin * n % size) / Double(size)
                    re += signal[start + n] * window[n] * Foundation.cos(angle)
                    im += signal[start + n] * window[n] * Foundation.sin(angle)
                }
                return re * re + im * im
            }
            return (0 ..< mels).map { m in
                Foundation.log(min(max((0 ..< bins).reduce(0) { $0 + power[$1] * filters[$1 * mels + m] }, 1e-9), 1e9))
            }
        }
    }

    static func relativeError(_ actual: MLXArray, _ reference: Rows) -> Double {
        let flat = actual.asType(.float32).asArray(Float.self).map(Double.init)
        let expected = reference.flatMap { $0 }
        guard flat.count == expected.count else { return .infinity }
        let delta = zip(flat, expected).map { abs($0 - $1) }.max() ?? 0
        return delta / max(expected.map(abs).max() ?? 0, 1)
    }
}
