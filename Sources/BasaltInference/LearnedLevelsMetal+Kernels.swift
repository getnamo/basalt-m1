import MLX

enum LearnedLevelsMetalSource {
    static let header = """
        #include <metal_simdgroup>
        template <typename T>
        inline float basalt_lv_dot8(uint32_t word, thread const float* x, const device T* lut) {
            return float(lut[word & 15u]) * x[0]
                + float(lut[(word >> 4) & 15u]) * x[1]
                + float(lut[(word >> 8) & 15u]) * x[2]
                + float(lut[(word >> 12) & 15u]) * x[3]
                + float(lut[(word >> 16) & 15u]) * x[4]
                + float(lut[(word >> 20) & 15u]) * x[5]
                + float(lut[(word >> 24) & 15u]) * x[6]
                + float(lut[word >> 28]) * x[7];
        }
        template <typename T>
        inline void basalt_lv_unpack8(uint32_t word, float scale, const device T* lut, thread float* dst) {
            dst[0] = float(lut[word & 15u]) * scale;
            dst[1] = float(lut[(word >> 4) & 15u]) * scale;
            dst[2] = float(lut[(word >> 8) & 15u]) * scale;
            dst[3] = float(lut[(word >> 12) & 15u]) * scale;
            dst[4] = float(lut[(word >> 16) & 15u]) * scale;
            dst[5] = float(lut[(word >> 20) & 15u]) * scale;
            dst[6] = float(lut[(word >> 24) & 15u]) * scale;
            dst[7] = float(lut[word >> 28]) * scale;
        }
        inline float basalt_lv_dot16(thread const float* w, thread const float* x) {
            float acc = 0.0f;
            for (int j = 0; j < 16; j++) { acc += w[j] * x[j]; }
            return acc;
        }
        """

    static let qmv = """
        constexpr int R = 4;
        const uint lane = uint(thread_index_in_simdgroup);
        const uint n0 = uint(thread_position_in_grid.y) * uint(R);
        const uint N = uint(w_shape[0]);
        const uint KW2 = uint(w_shape[1]) >> 1;
        const uint KG = uint(scales_shape[1]);
        if (n0 >= N) { return; }
        const device uint2* w2ptr = reinterpret_cast<const device uint2*>(w);
        float acc[R] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint k16 = lane; k16 < KW2; k16 += 32u) {
            float xv[16];
            float xsum = 0.0f;
            const size_t xOff = size_t(k16) * 16u;
            for (int j = 0; j < 16; j++) {
                const float v = float(x[xOff + size_t(j)]);
                xv[j] = v;
                xsum += v;
            }
            const uint g = (k16 * 16u) / uint(G);
            for (int r = 0; r < R; r++) {
                const uint n = n0 + uint(r);
                if (n >= N) { break; }
                const uint2 w2 = w2ptr[size_t(n) * size_t(KW2) + size_t(k16)];
                const size_t sgOff = size_t(n) * size_t(KG) + size_t(g);
                const float s = float(scales[sgOff]);
                const float b = HAS_BIAS ? float(biases[sgOff]) : 0.0f;
                const float p = basalt_lv_dot8(w2.x, xv, levels) + basalt_lv_dot8(w2.y, xv + 8, levels);
                acc[r] += HAS_BIAS ? (p * s + xsum * b) : (p * s);
            }
        }
        for (int r = 0; r < R; r++) {
            const uint n = n0 + uint(r);
            if (n >= N) { break; }
            const float sum = simd_sum(acc[r]);
            if (lane == 0u) { out[size_t(n)] = T(sum); }
        }
        """

    static let qmm = """
        constexpr int R = 4;
        constexpr uint BM = 8u;
        const uint lane = uint(thread_index_in_simdgroup);
        const uint n0 = uint(thread_position_in_grid.y) * uint(R);
        const uint m0 = uint(thread_position_in_grid.z) * BM;
        const uint M = uint(x_shape[0]);
        const uint K = uint(x_shape[1]);
        const uint N = uint(w_shape[0]);
        const uint KW2 = uint(w_shape[1]) >> 1;
        const uint KG = uint(scales_shape[1]);
        if (n0 >= N || m0 >= M) { return; }
        const uint mCount = min(BM, M - m0);
        const device uint2* w2ptr = reinterpret_cast<const device uint2*>(w);
        float acc[8][R];
        for (uint m = 0; m < mCount; m++) {
            for (int r = 0; r < R; r++) { acc[m][r] = 0.0f; }
        }
        for (uint k16 = lane; k16 < KW2; k16 += 32u) {
            float xv[8][16];
            float xsum[8];
            for (uint m = 0; m < mCount; m++) {
                const size_t xOff = size_t(m0 + m) * size_t(K) + size_t(k16) * 16u;
                float s16 = 0.0f;
                for (int j = 0; j < 16; j++) {
                    const float v = float(x[xOff + size_t(j)]);
                    xv[m][j] = v;
                    s16 += v;
                }
                xsum[m] = s16;
            }
            const uint g = (k16 * 16u) / uint(G);
            for (int r = 0; r < R; r++) {
                const uint n = n0 + uint(r);
                if (n >= N) { break; }
                const uint2 w2 = w2ptr[size_t(n) * size_t(KW2) + size_t(k16)];
                const size_t sgOff = size_t(n) * size_t(KG) + size_t(g);
                const float s = float(scales[sgOff]);
                const float b = HAS_BIAS ? float(biases[sgOff]) : 0.0f;
                float wv[16];
                basalt_lv_unpack8(w2.x, s, levels, wv);
                basalt_lv_unpack8(w2.y, s, levels, wv + 8);
                for (uint m = 0; m < mCount; m++) {
                    const float p = basalt_lv_dot16(wv, xv[m]);
                    acc[m][r] += HAS_BIAS ? (p + xsum[m] * b) : p;
                }
            }
        }
        for (int r = 0; r < R; r++) {
            const uint n = n0 + uint(r);
            if (n >= N) { break; }
            for (uint m = 0; m < mCount; m++) {
                const float sum = simd_sum(acc[m][r]);
                if (lane == 0u) { out[size_t(m0 + m) * size_t(N) + size_t(n)] = T(sum); }
            }
        }
        """

    static let gatherQmv = """
        constexpr int R = 4;
        const uint lane = uint(thread_index_in_simdgroup);
        const uint n0 = uint(thread_position_in_grid.y) * uint(R);
        const uint bIdx = uint(thread_position_in_grid.z);
        const uint K = uint(x_shape[2]);
        const int64_t E = int64_t(w_shape[0]);
        const uint N = uint(w_shape[1]);
        const uint KW2 = uint(w_shape[2]) >> 1;
        const uint KG = uint(scales_shape[2]);
        if (n0 >= N) { return; }
        const int64_t expert = idx[bIdx];
        if (expert < 0 || expert >= E) {
            if (lane == 0u) {
                for (int r = 0; r < R; r++) {
                    const uint n = n0 + uint(r);
                    if (n >= N) { break; }
                    out[size_t(bIdx) * size_t(N) + size_t(n)] = T(0.0f);
                }
            }
            return;
        }
        const auto lvPtr = levels + (PER_EXPERT_LV ? size_t(expert) * 16u : 0u);
        const device uint2* w2ptr = reinterpret_cast<const device uint2*>(w) + size_t(expert) * size_t(N) * size_t(KW2);
        const size_t sBase = size_t(expert) * size_t(N) * size_t(KG);
        const size_t xBase = size_t(bIdx) * size_t(K);
        float acc[R] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint k16 = lane; k16 < KW2; k16 += 32u) {
            float xv[16];
            float xsum = 0.0f;
            const size_t xOff = xBase + size_t(k16) * 16u;
            for (int j = 0; j < 16; j++) {
                const float v = float(x[xOff + size_t(j)]);
                xv[j] = v;
                xsum += v;
            }
            const uint g = (k16 * 16u) / uint(G);
            for (int r = 0; r < R; r++) {
                const uint n = n0 + uint(r);
                if (n >= N) { break; }
                const uint2 w2 = w2ptr[size_t(n) * size_t(KW2) + size_t(k16)];
                const size_t sgOff = sBase + size_t(n) * size_t(KG) + size_t(g);
                const float s = float(scales[sgOff]);
                const float b = HAS_BIAS ? float(biases[sgOff]) : 0.0f;
                const float p = basalt_lv_dot8(w2.x, xv, lvPtr) + basalt_lv_dot8(w2.y, xv + 8, lvPtr);
                acc[r] += HAS_BIAS ? (p * s + xsum * b) : (p * s);
            }
        }
        for (int r = 0; r < R; r++) {
            const uint n = n0 + uint(r);
            if (n >= N) { break; }
            const float sum = simd_sum(acc[r]);
            if (lane == 0u) { out[size_t(bIdx) * size_t(N) + size_t(n)] = T(sum); }
        }
        """

    static let gatherQmm = """
        constexpr int R = 4;
        constexpr uint BM = 8u;
        const uint lane = uint(thread_index_in_simdgroup);
        const uint n0 = uint(thread_position_in_grid.y) * uint(R);
        const uint M = uint(x_shape[1]);
        const uint K = uint(x_shape[2]);
        const uint mTiles = (M + BM - 1u) / BM;
        const uint z = uint(thread_position_in_grid.z);
        const uint bIdx = z / mTiles;
        const uint m0 = (z % mTiles) * BM;
        const int64_t E = int64_t(w_shape[0]);
        const uint N = uint(w_shape[1]);
        const uint KW2 = uint(w_shape[2]) >> 1;
        const uint KG = uint(scales_shape[2]);
        if (n0 >= N || m0 >= M) { return; }
        const uint mCount = min(BM, M - m0);
        const int64_t expert = idx[bIdx];
        if (expert < 0 || expert >= E) {
            if (lane == 0u) {
                for (int r = 0; r < R; r++) {
                    const uint n = n0 + uint(r);
                    if (n >= N) { break; }
                    for (uint m = 0; m < mCount; m++) {
                        out[(size_t(bIdx) * size_t(M) + size_t(m0 + m)) * size_t(N) + size_t(n)] = T(0.0f);
                    }
                }
            }
            return;
        }
        const auto lvPtr = levels + (PER_EXPERT_LV ? size_t(expert) * 16u : 0u);
        const device uint2* w2ptr = reinterpret_cast<const device uint2*>(w) + size_t(expert) * size_t(N) * size_t(KW2);
        const size_t sBase = size_t(expert) * size_t(N) * size_t(KG);
        const size_t xBase = size_t(bIdx) * size_t(M) * size_t(K);
        float acc[8][R];
        for (uint m = 0; m < mCount; m++) {
            for (int r = 0; r < R; r++) { acc[m][r] = 0.0f; }
        }
        for (uint k16 = lane; k16 < KW2; k16 += 32u) {
            float xv[8][16];
            float xsum[8];
            for (uint m = 0; m < mCount; m++) {
                const size_t xOff = xBase + size_t(m0 + m) * size_t(K) + size_t(k16) * 16u;
                float s16 = 0.0f;
                for (int j = 0; j < 16; j++) {
                    const float v = float(x[xOff + size_t(j)]);
                    xv[m][j] = v;
                    s16 += v;
                }
                xsum[m] = s16;
            }
            const uint g = (k16 * 16u) / uint(G);
            for (int r = 0; r < R; r++) {
                const uint n = n0 + uint(r);
                if (n >= N) { break; }
                const uint2 w2 = w2ptr[size_t(n) * size_t(KW2) + size_t(k16)];
                const size_t sgOff = sBase + size_t(n) * size_t(KG) + size_t(g);
                const float s = float(scales[sgOff]);
                const float b = HAS_BIAS ? float(biases[sgOff]) : 0.0f;
                float wv[16];
                basalt_lv_unpack8(w2.x, s, lvPtr, wv);
                basalt_lv_unpack8(w2.y, s, lvPtr, wv + 8);
                for (uint m = 0; m < mCount; m++) {
                    const float p = basalt_lv_dot16(wv, xv[m]);
                    acc[m][r] += HAS_BIAS ? (p + xsum[m] * b) : p;
                }
            }
        }
        for (int r = 0; r < R; r++) {
            const uint n = n0 + uint(r);
            if (n >= N) { break; }
            for (uint m = 0; m < mCount; m++) {
                const float sum = simd_sum(acc[m][r]);
                if (lane == 0u) {
                    out[(size_t(bIdx) * size_t(M) + size_t(m0 + m)) * size_t(N) + size_t(n)] = T(sum);
                }
            }
        }
        """
}

let learnedLevelsQmvKernel = MLXFast.metalKernel(
    name: "basalt_learned_levels_qmv",
    inputNames: ["x", "w", "scales", "biases", "levels"],
    outputNames: ["out"],
    source: LearnedLevelsMetalSource.qmv,
    header: LearnedLevelsMetalSource.header
)

let learnedLevelsQmmKernel = MLXFast.metalKernel(
    name: "basalt_learned_levels_qmm",
    inputNames: ["x", "w", "scales", "biases", "levels"],
    outputNames: ["out"],
    source: LearnedLevelsMetalSource.qmm,
    header: LearnedLevelsMetalSource.header
)

let learnedLevelsGatherQmvKernel = MLXFast.metalKernel(
    name: "basalt_learned_levels_gather_qmv",
    inputNames: ["x", "w", "scales", "biases", "levels", "idx"],
    outputNames: ["out"],
    source: LearnedLevelsMetalSource.gatherQmv,
    header: LearnedLevelsMetalSource.header
)

let learnedLevelsGatherQmmKernel = MLXFast.metalKernel(
    name: "basalt_learned_levels_gather_qmm",
    inputNames: ["x", "w", "scales", "biases", "levels", "idx"],
    outputNames: ["out"],
    source: LearnedLevelsMetalSource.gatherQmm,
    header: LearnedLevelsMetalSource.header
)
