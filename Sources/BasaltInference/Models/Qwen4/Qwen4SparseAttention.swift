import Foundation
import Metal
import MLX

enum Qwen4SparseAttention {
    static let enabled = ProcessInfo.processInfo.environment["BASALT_QWEN4_SPARSE"] == "1"
        && ProcessInfo.processInfo.environment["MLX_SDPA_BLOCKS"] == nil
        && MTLCreateSystemDefaultDevice()?.name == "Apple M1"

    static let paired = ProcessInfo.processInfo.environment["BASALT_QWEN4_PAIR_HEADS"] == "1"

    static func attend(
        _ q: MLXArray, keys: MLXArray, values: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode,
        storage: [MLXArray]
    ) -> MLXArray {
        let length = keys.dim(2)
        guard enabled, Qwen4DecodeMask.enabled, ((paired ? 2052 : 4096) ... 16384).contains(length),
              keys.shape == [1, 2, length, 256], keys.dtype == .bfloat16,
              values.shape == keys.shape, values.dtype == keys.dtype,
              case .array(let selected) = mask, selected.dtype == .bool, selected.shape == [1, 1, 1, length] else {
            return MLXFast.scaledDotProductAttention(queries: q, keys: keys, values: values, scale: 0.0625, mask: mask)
        }
        return run(q, keys: storage[0], values: storage[1], selected: selected)
    }

    static func run(_ q: MLXArray, keys: MLXArray, values: MLXArray, selected: MLXArray) -> MLXArray {
        let heads = paired ? 2 : 1
        let blocks = selected.dim(-1) < 4096 ? 32 : 64
        let parts: DType = blocks == 32 ? .float32 : q.dtype
        let partials = pass(
            [q, keys, values, selected], template: [("T", q.dtype), ("B", blocks), ("P", parts), ("H", heads)],
            grid: (32, 16 / heads, blocks), threadGroup: (32, 4 / heads, 1),
            outputShapes: [[16, blocks, 256], [16, blocks], [16, blocks]],
            outputDTypes: [parts, .float32, .float32])
        return merge(
            partials, template: [("T", q.dtype), ("B", blocks)],
            grid: (32, 32, 16), threadGroup: (32, 4, 1),
            outputShapes: [q.shape], outputDTypes: [q.dtype])[0]
    }

    private static let pass = MLXFast.metalKernel(
        name: "qwen4_sparse_vector",
        inputNames: ["q", "k", "v", "mask"], outputNames: ["partial", "sums", "high"],
        source: """
            uint lane = thread_index_in_simdgroup;
            uint head = thread_position_in_grid.y * H;
            uint stripe = thread_position_in_grid.z;
            uint offset = head * B + stripe;
            uint n = mask_shape[3];
            uint col = lane * 8;
            auto key = k + (head / 8) * k_shape[2] * 256 + col;
            auto value = v + (head / 8) * v_shape[2] * 256 + col;
            float query[H][8], y[H][8] = {}, top[H], sum[H] = {};
            for (uint h = 0; h < H; ++h) {
                top[h] = -FLT_MAX;
                for (uint i = 0; i < 8; ++i) query[h][i] = float(q[(head + h) * 256 + col + i]) * 0.0625f;
            }
            for (uint base = stripe; base < n; base += B * 32) {
                uint pos = base + B * lane;
                uint word = simd_sum((pos < n && mask[pos]) ? (1u << lane) : 0u);
                while (word) {
                    uint token = base + B * ctz(word);
                    word &= word - 1;
                    float score[H] = {};
                    for (uint j = 0; j < 8; ++j) {
                        float x = float(key[token * 256 + j]);
                        for (uint h = 0; h < H; ++h) score[h] += query[h][j] * x;
                    }
                    float a[H], b[H];
                    for (uint h = 0; h < H; ++h) {
                        float logit = simd_sum(score[h]);
                        float peak = max(top[h], logit);
                        a[h] = fast::exp(top[h] - peak);
                        b[h] = fast::exp(logit - peak);
                        sum[h] = sum[h] * a[h] + b[h];
                        top[h] = peak;
                    }
                    for (uint j = 0; j < 8; ++j) {
                        float x = float(value[token * 256 + j]);
                        for (uint h = 0; h < H; ++h) y[h][j] = fma(b[h], x, y[h][j] * a[h]);
                    }
                }
            }
            for (uint h = 0; h < H; ++h) {
                uint dst = offset + h * B;
                if (lane == 0) {
                    high[dst] = top[h];
                    sums[dst] = sum[h];
                }
                for (uint i = 0; i < 8; ++i) partial[dst * 256 + col + i] = P(y[h][i]);
            }
            """)

    private static let merge = MLXFast.metalKernel(
        name: "qwen4_sparse_fold",
        inputNames: ["partial", "sums", "high"], outputNames: ["out"],
        source: """
            uint lane = thread_index_in_simdgroup;
            uint head = thread_position_in_grid.z;
            uint col = thread_position_in_grid.y * 8;
            uint first = head * B + lane;
            float top = -FLT_MAX;
            for (uint i = 0; i < B; i += 32) top = max(top, high[first + i]);
            top = simd_max(top);
            float y[8] = {}, sum = 0;
            for (uint i = 0; i < B; i += 32) {
                float w = fast::exp(high[first + i] - top);
                sum += w * sums[first + i];
                for (uint j = 0; j < 8; ++j) y[j] += w * float(partial[(first + i) * 256 + col + j]);
            }
            sum = simd_sum(sum);
            for (uint j = 0; j < 8; ++j) {
                float r = simd_sum(y[j]);
                if (lane == 0) out[head * 256 + col + j] = T(sum == 0 ? r : fast::divide(r, sum));
            }
            """)
}
