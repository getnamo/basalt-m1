import Foundation
import MLX

enum Qwen4DecodeMetal {
    static let enabled = ProcessInfo.processInfo.environment["BASALT_QWEN4_METAL"] == "1"

    private static let transform = """
        inline float butterfly(float v, uint lane) {
            for (uint h = 1; h < 32; h <<= 1) {
                float other = simd_shuffle_xor(v, ushort(h));
                v = other + ((lane & h) ? -v : v);
            }
            return v;
        }
        """

    static let normRotate = MLXFast.metalKernel(
        name: "qwen4_norm_rotate64",
        inputNames: ["x", "w", "pre"],
        outputNames: ["normed", "rotated"],
        source: """
            uint t = thread_index_in_threadgroup;
            uint lane = thread_index_in_simdgroup;
            uint sg = simdgroup_index_in_threadgroup;
            uint base = 2048 * threadgroup_position_in_grid.y;
            float ss = 0;
            for (uint i = t; i < 2048; i += 128) {
                float v = float(x[base + i]);
                ss = fma(v, v, ss);
            }
            ss = simd_sum(ss);
            threadgroup float partial[4];
            if (lane == 0) partial[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                float value = lane < 4 ? partial[lane] : 0.0f;
                float sum = simd_sum(value);
                if (lane == 0) partial[0] = sum;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv = rsqrt(partial[0] / 2048.0f + 1e-6f);
            for (uint i = base + sg * 64 + lane; i < base + 2048; i += 256) {
                T u = T(float(x[i]) * inv * (1.0f + float(w[i])));
                T v = T(float(x[i+32]) * inv * (1.0f + float(w[i+32])));
                normed[i] = u;
                normed[i+32] = v;
                float a = butterfly(float(u) * float(pre[i]), lane);
                float b = butterfly(float(v) * float(pre[i+32]), lane);
                rotated[i] = T((a + b) * 0.125f);
                rotated[i+32] = T((a - b) * 0.125f);
            }
            """, header: transform)

    static let siluRotate = MLXFast.metalKernel(
        name: "qwen4_silu_rotate64",
        inputNames: ["x", "pre"],
        outputNames: ["rotated"],
        source: """
            uint lane = thread_index_in_simdgroup;
            uint i = thread_position_in_grid.y * 64 + lane;
            float u = float(x[i]) * 0.25f;
            float v = float(x[i+32]) * 0.25f;
            T r = T(u / (1.0f + exp(-u)));
            T s = T(v / (1.0f + exp(-v)));
            float a = butterfly(float(r) * float(pre[i]), lane);
            float b = butterfly(float(s) * float(pre[i+32]), lane);
            rotated[i] = T((a + b) * 0.125f);
            rotated[i+32] = T((a - b) * 0.125f);
            """, header: transform)

    static let mix = MLXFast.metalKernel(
        name: "qwen4_mix_affine4",
        inputNames: ["x", "codes", "scales", "biases", "normed"],
        outputNames: ["mixed"],
        source: """
            uint lane = thread_index_in_simdgroup;
            uint col = thread_position_in_grid.y;
            float sum = 0;
            float a[8];
            for (uint j = 0; j < 8; j += 4) {
                uint i = lane * 8 + j;
                sum += float(x[i]) + float(x[i+1]) + float(x[i+2]) + float(x[i+3]);
                a[j] = float(x[i]);
                a[j+1] = float(x[i+1]) * (1.0f/16);
                a[j+2] = float(x[i+2]) * (1.0f/256);
                a[j+3] = float(x[i+3]) * (1.0f/4096);
            }
            float acc = 0;
            for (uint h = 0; h < 4; ++h) {
                uint row = col + h * 2048;
                uint group = row * 4 + lane / 8;
                uint code = codes[row * 32 + lane];
                float dot = 0;
                for (uint j = 0; j < 8; j += 4) {
                    uint p = code >> (4 * j);
                    dot += a[j] * (p & 15) + a[j+1] * (p & 240)
                         + a[j+2] * (p & 3840) + a[j+3] * (p & 61440);
                }
                T u = T(simd_sum(float(scales[group]) * dot + float(biases[group]) * sum));
                float sig = 1.0f / (1.0f + exp(-float(u)));
                acc = fma(sig, float(normed[row]), acc);
            }
            if (lane == 0) mixed[col] = T(acc * 0.25f);
            """)
}

extension Qwen4DecodeMetal {
    private static let experts = MLXFast.metalKernel(
        name: "qwen4_expert_rotate64",
        inputNames: ["x", "ids", "pre"],
        outputNames: ["rotated"],
        source: """
            uint lane = thread_index_in_simdgroup;
            uint task = thread_position_in_grid.z;
            uint i = thread_position_in_grid.y * 64 + lane;
            uint dst = task * K + i;
            uint id = ids[task];
            if (id >= 256) {
                rotated[dst] = T(0);
                rotated[dst+32] = T(0);
                return;
            }
            uint src = BROADCAST ? i : dst;
            uint p = id * K + i;
            float a = butterfly(float(x[src]) * float(pre[p]), lane);
            float b = butterfly(float(x[src+32]) * float(pre[p+32]), lane);
            rotated[dst] = T((a + b) * 0.125f);
            rotated[dst+32] = T((a - b) * 0.125f);
            """, header: transform)

    static func rotate(_ x: MLXArray, ids: MLXArray, pre: MLXArray) -> MLXArray? {
        guard x.ndim == 5 else { return nil }
        let k = x.dim(-1)
        guard k == 2048 || k == 512, Device.defaultDevice() == .gpu,
              x.shape == [1, 1, 1, 1, k] || x.shape == [1, 1, 8, 1, k],
              ids.shape == [1, 1, 8], ids.dtype == .uint32, x.dtype == .bfloat16,
              pre.shape == [256, k], pre.dtype == .bfloat16 else { return nil }
        return experts(
            [x, ids, pre], template: [("T", x.dtype), ("K", k), ("BROADCAST", x.size == k)],
            grid: (32, k / 64, 8), threadGroup: (32, 4, 1),
            outputShapes: [[1, 1, 8, 1, k]], outputDTypes: [x.dtype])[0]
    }
}
