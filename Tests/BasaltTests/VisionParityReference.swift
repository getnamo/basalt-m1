import Foundation
import MLX
import MLXNN
import BasaltCore
@testable import BasaltInference

enum VisionParityReference {
    static func layerNorm(_ row: [Float], weight: [Float], bias: [Float], eps: Float) -> [Float] {
        let count = Double(row.count)
        let mean = row.reduce(0.0) { $0 + Double($1) } / count
        let variance = row.reduce(0.0) { acc, x in
            let d = Double(x) - mean
            return acc + d * d
        } / count
        let invStd = 1.0 / sqrt(variance + Double(eps))
        return row.indices.map { idx in
            let norm = (Double(row[idx]) - mean) * invStd
            return Float(norm * Double(weight[idx]) + Double(bias[idx]))
        }
    }

    static func gelu(_ x: Float) -> Float {
        let d = Double(x)
        return Float(0.5 * d * (1.0 + erf(d / sqrt(2.0))))
    }

    static func geluTanh(_ x: Float) -> Float {
        let d = Double(x)
        let k = sqrt(2.0 / Double.pi)
        return Float(0.5 * d * (1.0 + tanh(k * (d + 0.044715 * d * d * d))))
    }

    static func linear(_ row: [Float], weight: [Float], bias: [Float]?, inDim: Int, outDim: Int) -> [Float] {
        (0 ..< outDim).map { o in
            var acc = Double(bias?[o] ?? 0)
            let base = o * inDim
            for i in 0 ..< inDim {
                acc += Double(weight[base + i]) * Double(row[i])
            }
            return Float(acc)
        }
    }

    struct RopeSpec {
        let cos: [[Float]]
        let sin: [[Float]]
        let prefixCount: Int
    }

    static func attention(
        queries: [[Float]],
        keys: [[Float]],
        values: [[Float]],
        numHeads: Int,
        keyMask: [Bool]?,
        rope: RopeSpec? = nil
    ) -> [[Float]] {
        let hidden = queries[0].count
        let headDim = hidden / numHeads
        let scale = 1.0 / sqrt(Double(headDim))
        var out = Array(repeating: Array(repeating: Float(0), count: hidden), count: queries.count)
        for h in 0 ..< numHeads {
            let offset = h * headDim
            let qH = sliceHead(queries, offset: offset, headDim: headDim, rope: rope)
            let kH = sliceHead(keys, offset: offset, headDim: headDim, rope: rope)
            let vH = sliceHead(values, offset: offset, headDim: headDim, rope: nil)
            let headOut = attendSingleHead(q: qH, k: kH, v: vH, scale: scale, keyMask: keyMask)
            for qi in headOut.indices {
                for d in 0 ..< headDim {
                    out[qi][offset + d] = headOut[qi][d]
                }
            }
        }
        return out
    }

    private static func sliceHead(
        _ rows: [[Float]],
        offset: Int,
        headDim: Int,
        rope: RopeSpec?
    ) -> [[Float]] {
        rows.indices.map { pos in
            let slice = Array(rows[pos][offset ..< offset + headDim])
            guard let rope, pos >= rope.prefixCount else { return slice }
            return rotate(slice, cos: rope.cos[pos - rope.prefixCount], sin: rope.sin[pos - rope.prefixCount])
        }
    }

    private static func attendSingleHead(
        q: [[Float]],
        k: [[Float]],
        v: [[Float]],
        scale: Double,
        keyMask: [Bool]?
    ) -> [[Float]] {
        let headDim = q[0].count
        return q.indices.map { qi in
            let scores = k.indices.map { ki -> Double in
                if let keyMask, !keyMask[ki] { return -Double.infinity }
                return (0 ..< headDim).reduce(0.0) { $0 + Double(q[qi][$1]) * Double(k[ki][$1]) } * scale
            }
            let maxScore = scores.filter(\.isFinite).max() ?? 0.0
            let weights = scores.map { $0.isFinite ? exp($0 - maxScore) : 0.0 }
            let sumExp = max(1e-12, weights.reduce(0.0, +))
            return (0 ..< headDim).map { d in
                Float(k.indices.reduce(0.0) { $0 + (weights[$1] / sumExp) * Double(v[$1][d]) })
            }
        }
    }

    private static func rotate(_ vec: [Float], cos: [Float], sin: [Float]) -> [Float] {
        let half = vec.count / 2
        return vec.indices.map { i in
            let rot = i < half ? -vec[i + half] : vec[i - half]
            return Float(Double(vec[i]) * Double(cos[i]) + Double(rot) * Double(sin[i]))
        }
    }

    static func dinoRopeSinCos(gridH: Int, gridW: Int, headDim: Int, theta: Float) -> (cos: [[Float]], sin: [[Float]]) {
        let quarter = headDim / 4
        let invFreq = (0 ..< quarter).map { i in
            pow(Double(theta), -4.0 * Double(i) / Double(headDim))
        }
        var cosRows: [[Float]] = []
        var sinRows: [[Float]] = []
        for y in 0 ..< gridH {
            let cy = 2.0 * ((Double(y) + 0.5) / Double(gridH)) - 1.0
            for x in 0 ..< gridW {
                let cx = 2.0 * ((Double(x) + 0.5) / Double(gridW)) - 1.0
                var halfAngles: [Double] = []
                for f in invFreq { halfAngles.append(2.0 * Double.pi * cy * f) }
                for f in invFreq { halfAngles.append(2.0 * Double.pi * cx * f) }
                let full = halfAngles + halfAngles
                cosRows.append(full.map { Float(Foundation.cos($0)) })
                sinRows.append(full.map { Float(Foundation.sin($0)) })
            }
        }
        return (cosRows, sinRows)
    }

    static func deterministicArray(_ shape: [Int], seed: Int, scale: Float = 0.2) -> [Float] {
        let count = shape.reduce(1, *)
        var state = UInt64(bitPattern: Int64(seed)) &* 6364136223846793005 &+ 1442695040888963407
        var values: [Float] = []
        values.reserveCapacity(count)
        for _ in 0 ..< count {
            state = state &* 2862933555777941757 &+ 3037000493
            let unit = Float(Double(state >> 32) / Double(UInt32.max)) * 2.0 - 1.0
            values.append(unit * scale)
        }
        return values
    }

    static func solidPNG(width: Int, height: Int, rgb: (Float, Float, Float)) throws -> (data: Data, url: String) {
        var pixels = [Float]()
        pixels.reserveCapacity(width * height * 3)
        for y in 0 ..< height {
            for x in 0 ..< width {
                let delta = Float(x + y) / Float(max(1, width + height)) * 0.15
                pixels.append(min(1.0, max(0.0, rgb.0 + delta)))
                pixels.append(min(1.0, max(0.0, rgb.1 - delta * 0.5)))
                pixels.append(min(1.0, max(0.0, rgb.2 + delta * 0.25)))
            }
        }
        let encoded = try ImagePNGCodec.encodePixels(
            pixels,
            dimensions: ImageDimensions(width: width, height: height),
            channels: 3,
            format: .png)
        return (encoded.data, "data:image/png;base64,\(encoded.data.base64EncodedString())")
    }
}
