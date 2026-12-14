import Foundation

enum MACaQFusedMatmulMSL {
    static let helpers = """
        inline float macaq_micro_act32(float v, int act_mode) {
            if (act_mode == 0) { return v; }
            if (simd_any(isnan(v))) { return NAN; }
            const float amax = simd_max(fabs(v));
            if (!(amax > 0.0f)) { return 0.0f; }
            if (isinf(amax)) { return isinf(v) ? v : 0.0f; }
            if (act_mode == 1) {
                const float sc = amax / 448.0f;
                if (!(sc > 0.0f)) { return 0.0f; }
                return basalt_quant_dequant_fp8_e4m3(v, sc);
            }
            const uint8_t eb = basalt_compute_e8m0(amax, 6.0f);
            const float sc = basalt_e8m0_scale(eb);
            if (!(sc > 0.0f)) { return 0.0f; }
            const uint nib = basalt_quant_e2m1(v / sc, 1.0f);
            return basalt_e2m1_val(nib) * sc;
        }

        template <int BITS, typename PtrW>
        inline uint macaq_extract_aligned32(PtrW w_row, int wbase, int lane) {
            if (BITS == 4) {
                return (w_row[wbase + (lane >> 3)] >> uint((lane & 7) << 2)) & 0xFu;
            }
            if (BITS == 2) {
                return (w_row[wbase + (lane >> 4)] >> uint((lane & 15) << 1)) & 0x3u;
            }
            if (BITS == 8) {
                return (w_row[wbase + (lane >> 2)] >> uint((lane & 3) << 3)) & 0xFFu;
            }
            const int bit = lane * 3;
            const int wi = bit >> 5;
            const int sh = bit & 31;
            const uint32_t lo = w_row[wbase + wi] >> uint(sh);
            if (sh <= 29) { return lo & 0x7u; }
            const uint32_t hi = w_row[wbase + wi + 1] << uint(32 - sh);
            return (lo | hi) & 0x7u;
        }

        template <int BITS, int G, bool IS_MXFP4, bool HAS_QBIASES, typename PtrW, typename PtrS, typename PtrQB>
        inline void macaq_decode_pair64(
            PtrW w_row,
            PtrS s_row,
            PtrQB b_row,
            int base,
            int lane,
            thread float& wv0,
            thread float& wv1
        ) {
            const int wb0 = (base >> 5) * BITS;
            if (IS_MXFP4) {
                const int gm0 = base >> 5;
                const float sc0 = basalt_e8m0_scale(uint8_t(s_row[gm0]));
                const float sc1 = basalt_e8m0_scale(uint8_t(s_row[gm0 + 1]));
                wv0 = basalt_e2m1_val(macaq_extract_aligned32<4>(w_row, wb0, lane)) * sc0;
                wv1 = basalt_e2m1_val(macaq_extract_aligned32<4>(w_row, wb0 + BITS, lane)) * sc1;
                return;
            }
            const int g0 = (G == 32) ? (base >> 5) : ((G == 64) ? (base >> 6) : (base >> 7));
            const float s0 = float(s_row[g0]);
            const float qb0 = HAS_QBIASES ? float(b_row[g0]) : 0.0f;
            const float s1 = (G == 32) ? float(s_row[g0 + 1]) : s0;
            const float qb1 = (G == 32) ? (HAS_QBIASES ? float(b_row[g0 + 1]) : 0.0f) : qb0;
            const uint q0 = macaq_extract_aligned32<BITS>(w_row, wb0, lane);
            const uint q1 = macaq_extract_aligned32<BITS>(w_row, wb0 + BITS, lane);
            wv0 = fma(float(q0), s0, qb0);
            wv1 = fma(float(q1), s1, qb1);
        }

        template <int BITS, int G, bool IS_MXFP4, bool HAS_QBIASES, typename PtrW, typename PtrS, typename PtrQB>
        inline float macaq_decode_one32(
            PtrW w_row,
            PtrS s_row,
            PtrQB b_row,
            int base,
            int lane
        ) {
            const int wb = (base >> 5) * BITS;
            if (IS_MXFP4) {
                const float sc = basalt_e8m0_scale(uint8_t(s_row[base >> 5]));
                return basalt_e2m1_val(macaq_extract_aligned32<4>(w_row, wb, lane)) * sc;
            }
            const int g = (G == 32) ? (base >> 5) : ((G == 64) ? (base >> 6) : (base >> 7));
            const float qb = HAS_QBIASES ? float(b_row[g]) : 0.0f;
            const uint q = macaq_extract_aligned32<BITS>(w_row, wb, lane);
            return fma(float(q), float(s_row[g]), qb);
        }
        """

    static let linearSource = """
        const int M = int(shapes[0]);
        const int N = int(shapes[1]);
        const int K = int(shapes[2]);
        const int WPR = int(shapes[3]);
        const int lane = int(thread_index_in_simdgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int n0 = (int(threadgroup_position_in_grid.y) * 4 + sg) * 4;
        const int m0 = int(threadgroup_position_in_grid.z) * MTILE;
        if (n0 >= N || m0 >= M) { return; }
        const int last = min(3, N - 1 - n0);
        const int KG = K / G;
        size_t wOff[4];
        size_t sOff[4];
        size_t bOff[4];
        for (int r = 0; r < 4; ++r) {
            const size_t nr = size_t(n0 + min(r, last));
            wOff[r] = nr * size_t(WPR);
            sOff[r] = nr * size_t(KG);
            bOff[r] = (IS_MXFP4 || !HAS_QBIASES) ? size_t(0) : sOff[r];
        }
        float acc[MTILE][4];
        for (int m = 0; m < MTILE; ++m) {
            for (int r = 0; r < 4; ++r) { acc[m][r] = 0.0f; }
        }
        if (B == 32) {
            for (int base = 0; base < K; base += 32) {
                const int col = base + lane;
                const float ps = float(pre_scale[col]);
                float wv[4];
                for (int r = 0; r < 4; ++r) {
                    wv[r] = macaq_decode_one32<BITS, G, IS_MXFP4, HAS_QBIASES>(
                        w + wOff[r], scales + sOff[r], qbiases + bOff[r], base, lane);
                }
                for (int m = 0; m < MTILE; ++m) {
                    const int mr = m0 + m;
                    const float xv = (mr < M) ? (float(x[size_t(mr) * size_t(K) + size_t(col)]) * ps) : 0.0f;
                    const float xr = macaq_micro_act32(basalt_wht32_simd(xv, lane), ACT_MODE);
                    for (int r = 0; r < 4; ++r) { acc[m][r] = fma(xr, wv[r], acc[m][r]); }
                }
            }
        } else {
            for (int base = 0; base < K; base += 64) {
                const int col0 = base + lane;
                const int col1 = col0 + 32;
                const float ps0 = float(pre_scale[col0]);
                const float ps1 = float(pre_scale[col1]);
                float wv0[4];
                float wv1[4];
                for (int r = 0; r < 4; ++r) {
                    macaq_decode_pair64<BITS, G, IS_MXFP4, HAS_QBIASES>(
                        w + wOff[r], scales + sOff[r], qbiases + bOff[r], base, lane, wv0[r], wv1[r]);
                }
                for (int m = 0; m < MTILE; ++m) {
                    const int mr = m0 + m;
                    const float x0 = (mr < M) ? (float(x[size_t(mr) * size_t(K) + size_t(col0)]) * ps0) : 0.0f;
                    const float x1 = (mr < M) ? (float(x[size_t(mr) * size_t(K) + size_t(col1)]) * ps1) : 0.0f;
                    float xr0 = 0.0f;
                    float xr1 = 0.0f;
                    basalt_wht64_simd(x0, x1, lane, xr0, xr1);
                    xr0 = macaq_micro_act32(xr0, ACT_MODE);
                    xr1 = macaq_micro_act32(xr1, ACT_MODE);
                    for (int r = 0; r < 4; ++r) {
                        acc[m][r] = fma(xr1, wv1[r], fma(xr0, wv0[r], acc[m][r]));
                    }
                }
            }
        }
        for (int m = 0; m < MTILE; ++m) {
            const int mr = m0 + m;
            for (int r = 0; r <= last; ++r) {
                const float total = simd_sum(acc[m][r]);
                if (lane == 0 && mr < M) {
                    out[size_t(mr) * size_t(N) + size_t(n0 + r)] = basalt_dual_scale_epilogue<T, HAS_ROW_SCALE, HAS_BIAS>(
                        total, row_scale, bias, n0 + r);
                }
            }
        }
        """

    static let gatherSource = """
        const int R = int(shapes[0]);
        const int E = int(shapes[1]);
        const int N = int(shapes[2]);
        const int K = int(shapes[3]);
        const int WPR = int(shapes[4]);
        const int lane = int(thread_index_in_simdgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int n0 = (int(threadgroup_position_in_grid.y) * 4 + sg) * 4;
        const int task = int(threadgroup_position_in_grid.z);
        if (n0 >= N || task >= R) { return; }
        const int last = min(3, N - 1 - n0);
        const int64_t e = int64_t(rhs_indices[task]);
        if (e < 0 || e >= int64_t(E)) {
            if (lane == 0) {
                for (int r = 0; r <= last; ++r) {
                    out[size_t(task) * size_t(N) + size_t(n0 + r)] = static_cast<T>(0.0f);
                }
            }
            return;
        }
        const int KG = K / G;
        size_t rowIdx[4];
        size_t wOff[4];
        size_t sOff[4];
        size_t bOff[4];
        for (int r = 0; r < 4; ++r) {
            const size_t ri = size_t(e) * size_t(N) + size_t(n0 + min(r, last));
            rowIdx[r] = ri;
            wOff[r] = ri * size_t(WPR);
            sOff[r] = ri * size_t(KG);
            bOff[r] = (IS_MXFP4 || !HAS_QBIASES) ? size_t(0) : sOff[r];
        }
        auto p_row = PER_EXPERT_PRE ? (pre_scale + size_t(e) * size_t(K)) : pre_scale;
        auto x_row = x + size_t(task) * size_t(K);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (B == 32) {
            for (int base = 0; base < K; base += 32) {
                const int col = base + lane;
                const float xr = basalt_wht32_simd(float(x_row[col]) * float(p_row[col]), lane);
                for (int r = 0; r < 4; ++r) {
                    const float wv = macaq_decode_one32<BITS, G, IS_MXFP4, HAS_QBIASES>(
                        w + wOff[r], scales + sOff[r], qbiases + bOff[r], base, lane);
                    acc[r] = fma(xr, wv, acc[r]);
                }
            }
        } else {
            for (int base = 0; base < K; base += 64) {
                const int col0 = base + lane;
                const int col1 = col0 + 32;
                float xr0 = 0.0f;
                float xr1 = 0.0f;
                basalt_wht64_simd(
                    float(x_row[col0]) * float(p_row[col0]),
                    float(x_row[col1]) * float(p_row[col1]),
                    lane, xr0, xr1);
                for (int r = 0; r < 4; ++r) {
                    float wv0 = 0.0f;
                    float wv1 = 0.0f;
                    macaq_decode_pair64<BITS, G, IS_MXFP4, HAS_QBIASES>(
                        w + wOff[r], scales + sOff[r], qbiases + bOff[r], base, lane, wv0, wv1);
                    acc[r] = fma(xr1, wv1, fma(xr0, wv0, acc[r]));
                }
            }
        }
        for (int r = 0; r <= last; ++r) {
            const float total = simd_sum(acc[r]);
            if (lane == 0) {
                float val = total;
                if (HAS_BIAS) { val += float(bias[rowIdx[r]]); }
                out[size_t(task) * size_t(N) + size_t(n0 + r)] = static_cast<T>(val);
            }
        }
        """
}
