import Foundation
import MLX

enum Qwen4IndexSelection {
    static let enabled = ProcessInfo.processInfo.environment["BASALT_QWEN4_INDEX"] == "1"

    static func select(_ queries: MLXArray, keys: MLXArray, length: Int) -> MLXArray? {
        guard enabled, Qwen4SparseAttention.enabled, Qwen4DecodeMask.enabled,
              Device.defaultDevice() == .gpu, (2052 ... 16384).contains(length),
              queries.dtype == .bfloat16, queries.shape == [1, 1, 4, 128],
              keys.dtype == .bfloat16, keys.shape == [1, length / 4, 128] else { return nil }
        return mask(scores(queries, keys: keys), length: length)
    }

    static func scores(_ queries: MLXArray, keys: MLXArray) -> MLXArray {
        let groups = keys.dim(1)
        let scale = MLXArray(1 / Float(128).squareRoot())
        return kernel(
            [queries, keys, scale], grid: (32, (groups + 7) / 8, 1), threadGroup: (32, 2, 1),
            outputShapes: [[1, 1, groups]], outputDTypes: [.float32])[0]
    }

    static func mask(_ scores: MLXArray, length: Int) -> MLXArray {
        let groups = length / 4
        let rows = groups <= 1024 ? 4 : groups <= 2048 ? 8 : 16
        return choose(
            [scores, MLXArray(Int32(length))], template: [("R", rows)],
            grid: (256, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[1, 1, 1, length]], outputDTypes: [.bool])[0]
    }

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_index_scores", inputNames: ["q", "k", "scale"], outputNames: ["out"],
        source: """
            uint lane = thread_index_in_simdgroup;
            uint n = k_shape[1];
            uint row = (lane / 4 & 4) + ((lane / 2) & 3);
            uint col = (lane / 4 & 2) * 2 + (lane & 1) * 2;
            uint group = thread_position_in_grid.y * 8 + row;
            auto keys = k + min(group, n - 1) * 128 + col;
            auto query = q + (col & 3) * 128 + row;
            simdgroup_float8x8 a, b, acc = make_filled_simdgroup_matrix<float, 8>(0.0f);
            for (uint i = 0; i < 128; i += 8) {
                a.thread_elements()[0] = float(keys[i]);
                a.thread_elements()[1] = float(keys[i + 1]);
                b.thread_elements()[0] = float(query[i]);
                b.thread_elements()[1] = float(query[i + 128]);
                simdgroup_multiply_accumulate(acc, a, b, acc);
            }
            float x = max(acc.thread_elements()[0], 0.0f);
            float y = max(acc.thread_elements()[1], 0.0f);
            float z = simd_shuffle_xor(x, 1);
            float w = simd_shuffle_xor(y, 1);
            float result = ((x + y) + z) + w;
            if (col == 0 && group < n) out[group] = result * scale;
            """)
}

extension Qwen4IndexSelection {
    private static let choose = MLXFast.metalKernel(
        name: "qwen4_top_groups", inputNames: ["scores", "length"], outputNames: ["out"],
        source: """
            uint t = thread_position_in_grid.x;
            uint lane = thread_index_in_simdgroup;
            uint simd = t / 32;
            uint n = uint(length) / 4;
            threadgroup uint counts[8];
            uint keys[R];
            for (uint j = 0; j < R; ++j) {
                uint i = t * R + j;
                uint v = i < n ? as_type<uint>(scores[i]) & 0x7fffffffu : 0xffffffffu;
                keys[j] = v > 0x7f800000u ? uint(i < n) : (v + 2);
            }
            uint low = 0;
            for (uint bit = 1u << 30; bit; bit >>= 1) {
                uint test = low | bit;
                uint num = 0;
                for (uint j = 0; j < R; ++j) num += keys[j] >= test;
                uint total = simd_sum(num);
                if (lane == 0) counts[simd] = total;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint c = simd_sum(lane < 8 ? counts[lane] : 0u);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (c >= 512) low = test;
                if (c == 512) break;
            }
            uint eq = 0;
            for (uint j = 0; j < R; ++j) eq += (keys[j] == low) + 65536u * (keys[j] > low);
            uint total = simd_sum(eq);
            if (lane == 0) counts[simd] = total;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint item = lane < 8 ? counts[lane] : 0u;
            uint rank = (simd_sum(item) >> 16) + ((simd_sum(lane < simd ? item : 0u) + simd_prefix_exclusive_sum(eq)) & 65535);
            for (uint j = 0; j < R; ++j) {
                uint i = t * R + j;
                bool flag = keys[j] > low || (keys[j] == low && rank < 512);
                if (keys[j] == low) ++rank;
                if (i < n) for (uint b = 0; b < 4; ++b) out[4 * i + b] = flag;
            }
            if (t < (uint(length) & 3)) out[4 * n + t] = true;
            """)
}

extension Qwen4IndexSelection {
    static func supportsCompression(_ key: MLXArray, norm: Qwen4RMSNorm) -> Bool {
        enabled && Qwen4SparseAttention.enabled && Qwen4DecodeMask.enabled && Device.defaultDevice() == .gpu &&
            key.shape == [1, 1, 128] && key.dtype == .bfloat16 && norm.eps == 1e-6 && norm.groupSize == nil &&
            norm.weight.shape == [128] && norm.weight.dtype == key.dtype
    }

    static func compress(_ prior: MLXArray, _ last: MLXArray, _ weight: MLXArray, _ cos: MLXArray, _ sin: MLXArray) -> MLXArray {
        pool([prior, last, weight, cos, sin], template: [("T", last.dtype)],
             grid: (32, 1, 1), threadGroup: (32, 1, 1),
             outputShapes: [[1, 1, 128]], outputDTypes: [last.dtype])[0]
    }

    private static let pool = MLXFast.metalKernel(
        name: "qwen4_index_pool", inputNames: ["prior", "last", "w", "cs", "sn"], outputNames: ["out"],
        source: """
            uint lane = thread_index_in_simdgroup;
            float x[4], ss = 0;
            for (uint j = 0; j < 4; ++j) {
                uint i = lane + j * 32;
                float sum = float(prior[i]) + float(prior[i + 128]) + float(prior[i + 256]) + float(last[i]);
                x[j] = float(T(sum == 0 ? 0.0f : sum * 0.25f));
                ss = fma(x[j], x[j], ss);
            }
            float inv = rsqrt(simd_sum(ss) / 128.0f + 1e-6f);
            T a = T(x[0] * inv * (1.0f + float(w[lane])));
            T b = T(x[1] * inv * (1.0f + float(w[lane + 32])));
            out[lane] = T(float(T(a * cs[lane])) + float(T(-b * sn[lane])));
            out[lane + 32] = T(float(T(b * cs[lane + 32])) + float(T(a * sn[lane + 32])));
            out[lane + 64] = T(x[2] * inv * (1.0f + float(w[lane + 64])));
            out[lane + 96] = T(x[3] * inv * (1.0f + float(w[lane + 96])));
            """)
}
