import MLX

enum VectorCodebookMetalSource {
    static let header = """
        #include <metal_simdgroup>
        template <typename CB>
        inline float basalt_vq_dot4(uint code, uint cbMax, thread const float* x, const device CB* cb) {
            const size_t off = size_t(min(code, cbMax)) * 4u;
            return float(cb[off]) * x[0]
                + float(cb[off + 1u]) * x[1]
                + float(cb[off + 2u]) * x[2]
                + float(cb[off + 3u]) * x[3];
        }
        template <typename CB>
        inline void basalt_vq_unpack4(uint code, uint cbMax, float scale, const device CB* cb, thread float* dst) {
            const size_t off = size_t(min(code, cbMax)) * 4u;
            dst[0] = float(cb[off]) * scale;
            dst[1] = float(cb[off + 1u]) * scale;
            dst[2] = float(cb[off + 2u]) * scale;
            dst[3] = float(cb[off + 3u]) * scale;
        }
        inline float basalt_vq_dot16(thread const float* w, thread const float* x) {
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
        const uint cbSize = uint(codebook_shape[0]);
        const uint cbMax = cbSize > 0u ? (cbSize - 1u) : 0u;
        if (n0 >= N) { return; }
        const device uint2* w2ptr = reinterpret_cast<const device uint2*>(w);
        float acc[R] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint k16 = lane; k16 < KW2; k16 += 32u) {
            float xv[16];
            const size_t xOff = size_t(k16) * 16u;
            for (int j = 0; j < 16; j++) {
                xv[j] = float(x[xOff + size_t(j)]);
            }
            const uint g = (k16 * 16u) / uint(G);
            for (int r = 0; r < R; r++) {
                const uint n = n0 + uint(r);
                if (n >= N) { break; }
                const uint2 w2 = w2ptr[size_t(n) * size_t(KW2) + size_t(k16)];
                const float s = float(scales[size_t(n) * size_t(KG) + size_t(g)]);
                const float p = basalt_vq_dot4(w2.x & 0xFFFFu, cbMax, xv, codebook)
                    + basalt_vq_dot4(w2.x >> 16, cbMax, xv + 4, codebook)
                    + basalt_vq_dot4(w2.y & 0xFFFFu, cbMax, xv + 8, codebook)
                    + basalt_vq_dot4(w2.y >> 16, cbMax, xv + 12, codebook);
                acc[r] += p * s;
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
        const uint cbSize = uint(codebook_shape[0]);
        const uint cbMax = cbSize > 0u ? (cbSize - 1u) : 0u;
        if (n0 >= N || m0 >= M) { return; }
        const uint mCount = min(BM, M - m0);
        const device uint2* w2ptr = reinterpret_cast<const device uint2*>(w);
        float acc[8][R];
        for (uint m = 0; m < mCount; m++) {
            for (int r = 0; r < R; r++) { acc[m][r] = 0.0f; }
        }
        for (uint k16 = lane; k16 < KW2; k16 += 32u) {
            float xv[8][16];
            for (uint m = 0; m < mCount; m++) {
                const size_t xOff = size_t(m0 + m) * size_t(K) + size_t(k16) * 16u;
                for (int j = 0; j < 16; j++) {
                    xv[m][j] = float(x[xOff + size_t(j)]);
                }
            }
            const uint g = (k16 * 16u) / uint(G);
            for (int r = 0; r < R; r++) {
                const uint n = n0 + uint(r);
                if (n >= N) { break; }
                const uint2 w2 = w2ptr[size_t(n) * size_t(KW2) + size_t(k16)];
                const float s = float(scales[size_t(n) * size_t(KG) + size_t(g)]);
                float wv[16];
                basalt_vq_unpack4(w2.x & 0xFFFFu, cbMax, s, codebook, wv);
                basalt_vq_unpack4(w2.x >> 16, cbMax, s, codebook, wv + 4);
                basalt_vq_unpack4(w2.y & 0xFFFFu, cbMax, s, codebook, wv + 8);
                basalt_vq_unpack4(w2.y >> 16, cbMax, s, codebook, wv + 12);
                for (uint m = 0; m < mCount; m++) {
                    acc[m][r] += basalt_vq_dot16(wv, xv[m]);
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
        const uint cbSize = uint(codebook_shape[PER_EXPERT_CB ? 1 : 0]);
        const uint cbMax = cbSize > 0u ? (cbSize - 1u) : 0u;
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
        const auto cbPtr = codebook + (PER_EXPERT_CB ? size_t(expert) * size_t(cbSize) * 4u : 0u);
        const device uint2* w2ptr = reinterpret_cast<const device uint2*>(w) + size_t(expert) * size_t(N) * size_t(KW2);
        const size_t sBase = size_t(expert) * size_t(N) * size_t(KG);
        const size_t xBase = size_t(bIdx) * size_t(K);
        float acc[R] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint k16 = lane; k16 < KW2; k16 += 32u) {
            float xv[16];
            const size_t xOff = xBase + size_t(k16) * 16u;
            for (int j = 0; j < 16; j++) {
                xv[j] = float(x[xOff + size_t(j)]);
            }
            const uint g = (k16 * 16u) / uint(G);
            for (int r = 0; r < R; r++) {
                const uint n = n0 + uint(r);
                if (n >= N) { break; }
                const uint2 w2 = w2ptr[size_t(n) * size_t(KW2) + size_t(k16)];
                const float s = float(scales[sBase + size_t(n) * size_t(KG) + size_t(g)]);
                const float p = basalt_vq_dot4(w2.x & 0xFFFFu, cbMax, xv, cbPtr)
                    + basalt_vq_dot4(w2.x >> 16, cbMax, xv + 4, cbPtr)
                    + basalt_vq_dot4(w2.y & 0xFFFFu, cbMax, xv + 8, cbPtr)
                    + basalt_vq_dot4(w2.y >> 16, cbMax, xv + 12, cbPtr);
                acc[r] += p * s;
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
        const uint cbSize = uint(codebook_shape[PER_EXPERT_CB ? 1 : 0]);
        const uint cbMax = cbSize > 0u ? (cbSize - 1u) : 0u;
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
        const auto cbPtr = codebook + (PER_EXPERT_CB ? size_t(expert) * size_t(cbSize) * 4u : 0u);
        const device uint2* w2ptr = reinterpret_cast<const device uint2*>(w) + size_t(expert) * size_t(N) * size_t(KW2);
        const size_t sBase = size_t(expert) * size_t(N) * size_t(KG);
        const size_t xBase = size_t(bIdx) * size_t(M) * size_t(K);
        float acc[8][R];
        for (uint m = 0; m < mCount; m++) {
            for (int r = 0; r < R; r++) { acc[m][r] = 0.0f; }
        }
        for (uint k16 = lane; k16 < KW2; k16 += 32u) {
            float xv[8][16];
            for (uint m = 0; m < mCount; m++) {
                const size_t xOff = xBase + size_t(m0 + m) * size_t(K) + size_t(k16) * 16u;
                for (int j = 0; j < 16; j++) {
                    xv[m][j] = float(x[xOff + size_t(j)]);
                }
            }
            const uint g = (k16 * 16u) / uint(G);
            for (int r = 0; r < R; r++) {
                const uint n = n0 + uint(r);
                if (n >= N) { break; }
                const uint2 w2 = w2ptr[size_t(n) * size_t(KW2) + size_t(k16)];
                const float s = float(scales[sBase + size_t(n) * size_t(KG) + size_t(g)]);
                float wv[16];
                basalt_vq_unpack4(w2.x & 0xFFFFu, cbMax, s, cbPtr, wv);
                basalt_vq_unpack4(w2.x >> 16, cbMax, s, cbPtr, wv + 4);
                basalt_vq_unpack4(w2.y & 0xFFFFu, cbMax, s, cbPtr, wv + 8);
                basalt_vq_unpack4(w2.y >> 16, cbMax, s, cbPtr, wv + 12);
                for (uint m = 0; m < mCount; m++) {
                    acc[m][r] += basalt_vq_dot16(wv, xv[m]);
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

let vectorCodebookQmvKernel = MLXFast.metalKernel(
    name: "basalt_vector_codebook_qmv",
    inputNames: ["x", "w", "scales", "codebook"],
    outputNames: ["out"],
    source: VectorCodebookMetalSource.qmv,
    header: VectorCodebookMetalSource.header
)

let vectorCodebookQmmKernel = MLXFast.metalKernel(
    name: "basalt_vector_codebook_qmm",
    inputNames: ["x", "w", "scales", "codebook"],
    outputNames: ["out"],
    source: VectorCodebookMetalSource.qmm,
    header: VectorCodebookMetalSource.header
)

let vectorCodebookGatherQmvKernel = MLXFast.metalKernel(
    name: "basalt_vector_codebook_gather_qmv",
    inputNames: ["x", "w", "scales", "codebook", "idx"],
    outputNames: ["out"],
    source: VectorCodebookMetalSource.gatherQmv,
    header: VectorCodebookMetalSource.header
)

let vectorCodebookGatherQmmKernel = MLXFast.metalKernel(
    name: "basalt_vector_codebook_gather_qmm",
    inputNames: ["x", "w", "scales", "codebook", "idx"],
    outputNames: ["out"],
    source: VectorCodebookMetalSource.gatherQmm,
    header: VectorCodebookMetalSource.header
)
