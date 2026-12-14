import Foundation
import MLX

enum Qwen4DeltaFusion {
    static func prepare(_ x: MLXArray, _ prior: MLXArray, _ weight: MLXArray) -> [MLXArray] {
        let scale = pow(Float(128), -0.5)
        return convolution(
            [x, prior, weight, MLXArray([scale])], template: [("T", x.dtype)],
            grid: (32, 64, 1), threadGroup: (32, 4, 1),
            outputShapes: [[1, 1, 16, 128], [1, 1, 16, 128], [1, 1, 32, 128], prior.shape],
            outputDTypes: Array(repeating: x.dtype, count: 4))
    }

    static func rotate(_ y: MLXArray, _ gate: MLXArray, _ weight: MLXArray, _ pre: MLXArray) -> MLXArray {
        gatedRotation(
            [y, gate, weight, pre], template: [("T", y.dtype)],
            grid: (32, 32, 1), threadGroup: (32, 4, 1),
            outputShapes: [[1, 1, 4096]], outputDTypes: [y.dtype])[0]
    }

    private static let convolution = MLXFast.metalKernel(
        name: "qwen4_conv_norm", inputNames: ["x", "prior", "w", "scaling"], outputNames: ["q", "k", "v", "next"],
        source: """
            uint head = thread_position_in_grid.y;
            uint i = head * 128 + thread_index_in_simdgroup;
            float a[4];
            float ss = 0;
            for (uint t = 0; t < 4; t++) {
                uint c = i + t * 32;
                float f = 0;
                for (uint j = 0; j < 3; j++) {
                    f = fma(float(prior[j * 8192 + c]), float(w[4 * c + j]), f);
                }
                f = fma(float(x[c]), float(w[4 * c + 3]), f);
                a[t] = float(T(f / (1.0f + exp(-f))));
                ss = fma(a[t], a[t], ss);
                next[c] = prior[8192 + c];
                next[8192 + c] = prior[16384 + c];
                next[16384 + c] = x[c];
            }
            float factor = rsqrt(simd_sum(ss) + 1e-6f) * (head < 16 ? scaling[0] : 1.0f);
            for (uint t = 0; t < 4; t++) {
                uint c = i + t * 32;
                if (head < 16) q[c] = T(a[t] * factor);
                else if (head < 32) k[c - 2048] = T(a[t] * factor);
                else v[c - 4096] = T(a[t]);
            }
            """)

    private static let gatedRotation = MLXFast.metalKernel(
        name: "qwen4_gate_rotate", inputNames: ["y", "gate", "w", "pre"], outputNames: ["out"],
        source: """
            uint lane = thread_index_in_simdgroup;
            uint i = thread_position_in_grid.y * 128 + lane;
            float ss = 0;
            for (uint j = 0; j < 128; j += 32) {
                float v = float(y[i+j]);
                ss = fma(v, v, ss);
            }
            float inv = rsqrt(simd_sum(ss) / 128.0f + 1e-6f);
            float a[4];
            for (uint t = 0; t < 4; t++) {
                uint c = i + t * 32;
                float n = float(T(float(y[c]) * inv)) * float(w[lane + t * 32]);
                float sig = 1.0f / (1.0f + exp(-float(gate[c])));
                a[t] = float(T(n * sig)) * float(pre[c]);
                for (uint h = 1; h < 32; h <<= 1) {
                    a[t] = simd_shuffle_xor(a[t], ushort(h)) + ((lane & h) ? -a[t] : a[t]);
                }
            }
            for (uint t = 0; t < 4; t += 2) {
                out[i + 32*t] = T((a[t] + a[t+1]) * 0.125f);
                out[i + 32*t + 32] = T((a[t] - a[t+1]) * 0.125f);
            }
            """)
}
