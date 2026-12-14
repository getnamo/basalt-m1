import Foundation
import MLX
import Testing
@testable import BasaltInference

@Suite("Format A learned-levels Metal decode speed vs 4-bit affine g64 on Qwen3.8-27B shapes (#929)", .serialized)
struct LearnedLevelsKernelBenchmarkTests {
    static var enabled: Bool {
        ProcessInfo.processInfo.environment["BASALT_BENCH_LV"] == "1"
    }

    static let shapes: [(name: String, outF: Int, inF: Int)] = [
        ("mlp.gate_up", 17_408, 5_120),
        ("mlp.down", 5_120, 17_408),
        ("attn.qkv", 6_144, 5_120),
        ("attn.o", 5_120, 5_120),
    ]

    @Test("Measures M=1 decode latency (us) with 256 MB cache-busting weight copies vs stock 4-bit affine g64",
          .enabled(if: enabled, "set BASALT_BENCH_LV=1 and run in release mode"))
    func decodeSpeedVsAffine() {
        let levels = MLXArray([
            Float(-1.0), -0.78, -0.61, -0.46, -0.34, -0.23, -0.13, -0.04,
            0.04, 0.13, 0.23, 0.34, 0.46, 0.61, 0.78, 1.0,
        ]).asType(.bfloat16)
        let targetBytes = 256 * 1024 * 1024
        for shape in Self.shapes {
            let bytesPerCopy = (shape.outF * shape.inF) / 2
            let copies = max(2, (targetBytes + bytesPerCopy - 1) / max(1, bytesPerCopy))
            let x = MLXRandom.normal([1, shape.inF]).asType(.bfloat16)
            var affCopies: [(w: MLXArray, s: MLXArray, b: MLXArray?)] = []
            var lvCopies: [LearnedLevelsWeights] = []
            for _ in 0 ..< copies {
                let w = MLXRandom.uniform(low: -0.5, high: 0.5, [shape.outF, shape.inF]).asType(.bfloat16)
                let (wq, s, b) = MLX.quantized(w, groupSize: 64, bits: 4, mode: .affine)
                affCopies.append((wq, s, b))
                lvCopies.append(LearnedLevelsWeights(codes: wq, scales: s, biases: b, levels: levels, groupSize: 64))
            }
            eval(x)
            for c in affCopies { eval(c.w, c.s); if let b = c.b { eval(b) } }
            let affUS = Self.medianMicroseconds(rounds: 3, copies: copies) { i in
                let c = affCopies[i]
                return MLX.quantizedMM(x, c.w, scales: c.s, biases: c.b, transpose: true, groupSize: 64, bits: 4, mode: .affine)
            }
            let lvUS = Self.medianMicroseconds(rounds: 3, copies: copies) { i in
                LearnedLevelsMetal.matmul(x, weights: lvCopies[i], training: false)
            }
            let ratio = lvUS / max(affUS, 1e-6)
            print("LV_BENCH shape=\(shape.name) \(shape.inF)x\(shape.outF) copies=\(copies) affine_us=\(String(format: "%.1f", affUS)) lv_us=\(String(format: "%.1f", lvUS)) ratio=\(String(format: "%.3f", ratio))x")
            #expect(lvUS > 0 && affUS > 0)
        }
    }

    private static func medianMicroseconds(rounds: Int, copies: Int, body: (Int) -> MLXArray) -> Double {
        let warmup = body(0)
        eval(warmup)
        Stream.defaultStream.synchronize()
        var samples: [Double] = []
        let clock = ContinuousClock()
        for _ in 0 ..< rounds {
            var outs: [MLXArray] = []
            outs.reserveCapacity(copies)
            let elapsed = clock.measure {
                for i in 0 ..< copies {
                    outs.append(body(i))
                }
                eval(outs)
                Stream.defaultStream.synchronize()
            }
            let us = (Double(elapsed.components.seconds) * 1e6 + Double(elapsed.components.attoseconds) * 1e-12) / Double(copies)
            samples.append(us)
        }
        return samples.sorted()[samples.count / 2]
    }
}
