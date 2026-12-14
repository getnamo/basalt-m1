import Foundation
import MLX

extension FusedPrefillD512Kernel {
    static let fusedPrefillD512MetalKernel = MLXFast.metalKernel(
        name: "basalt_flash_prefill_d512",
        inputNames: ["q", "k", "v", "mask", "scale_arr", "shapes"],
        outputNames: ["out"],
        source: FusedPrefillD512MSLLoop.source,
        header: FusedPrefillD512MSL.header,
        ensureRowContiguous: false
    )
}

private enum FusedPrefillD512MSL {
    static let header = """
        #include <metal_simdgroup>
        #include <metal_simdgroup_matrix>

        static inline float fused_d512_nan_max(float a, float b) {
            return (isnan(a) || isnan(b)) ? NAN : max(a, b);
        }

        static inline float fused_d512_apply_mask(
            float score,
            float mv,
            bool valid_col,
            bool has_mask,
            bool bool_mask
        ) {
            if (!valid_col) {
                return -INFINITY;
            }
            if (has_mask) {
                if (bool_mask) {
                    return (mv != 0.0f) ? score : -INFINITY;
                }
                return score + mv;
            }
            return score;
        }

        template <typename T>
        struct alignas(sizeof(T) * 2) FusedD512AlignedPair {
            T v[2];
        };

        template <typename T, int ElemBytes>
        struct FusedD512VecIO;

        template <typename T>
        struct FusedD512VecIO<T, 4> {
            static inline void load_kv_contig(threadgroup T* dst, const device T* src) {
                *reinterpret_cast<threadgroup float4*>(dst) =
                    float4(*reinterpret_cast<const device packed_float4*>(src));
            }

            static inline void zero_kv(threadgroup T* dst) {
                *reinterpret_cast<threadgroup float4*>(dst) = float4(0.0f);
            }

            static inline FusedD512AlignedPair<T> load2(const device T* src) {
                const float2 f = float2(*reinterpret_cast<const device packed_float2*>(src));
                FusedD512AlignedPair<T> out_pair;
                *reinterpret_cast<thread float2*>(&out_pair) = f;
                return out_pair;
            }

            static inline void store2(device T* dst, T a, T b) {
                FusedD512AlignedPair<T> out_pair;
                out_pair.v[0] = a;
                out_pair.v[1] = b;
                *reinterpret_cast<device packed_float2*>(dst) =
                    packed_float2(*reinterpret_cast<const thread float2*>(&out_pair));
            }
        };

        template <typename T>
        struct FusedD512VecIO<T, 2> {
            static inline void load_kv_contig(threadgroup T* dst, const device T* src) {
                const ushort4 lo = ushort4(*reinterpret_cast<const device packed_ushort4*>(src));
                const ushort4 hi = ushort4(*reinterpret_cast<const device packed_ushort4*>(src + 4));
                *reinterpret_cast<threadgroup ushort4*>(dst) = lo;
                *reinterpret_cast<threadgroup ushort4*>(dst + 4) = hi;
            }

            static inline void zero_kv(threadgroup T* dst) {
                *reinterpret_cast<threadgroup ushort4*>(dst) = ushort4(0);
                *reinterpret_cast<threadgroup ushort4*>(dst + 4) = ushort4(0);
            }

            static inline FusedD512AlignedPair<T> load2(const device T* src) {
                const ushort2 u = ushort2(*reinterpret_cast<const device packed_ushort2*>(src));
                FusedD512AlignedPair<T> out_pair;
                *reinterpret_cast<thread ushort2*>(&out_pair) = u;
                return out_pair;
            }

            static inline void store2(device T* dst, T a, T b) {
                FusedD512AlignedPair<T> out_pair;
                out_pair.v[0] = a;
                out_pair.v[1] = b;
                *reinterpret_cast<device packed_ushort2*>(dst) =
                    packed_ushort2(*reinterpret_cast<const thread ushort2*>(&out_pair));
            }
        };

        template <typename T, int BK, int LD_KV, int THREADS>
        static inline void fused_d512_load_kv(
            threadgroup T* kv_smem,
            const device T* base_ptr,
            int64_t s2,
            int64_t s3,
            int k_base,
            int N_k,
            int load_row0,
            int load_col,
            bool full_tile
        ) {
            constexpr int VEC = (sizeof(T) == 2) ? 8 : 4;
            constexpr int T_PER_ROW = 512 / VEC;
            constexpr int ROWS_PER_PASS = THREADS / T_PER_ROW;
            constexpr int PASSES = BK / ROWS_PER_PASS;
            const bool contig = (s3 == 1);
            #pragma unroll
            for (int pass = 0; pass < PASSES; ++pass) {
                const int kr = load_row0 + pass * ROWS_PER_PASS;
                const int k_idx = k_base + kr;
                threadgroup T* dst = kv_smem + kr * LD_KV + load_col;
                if (full_tile || k_idx < N_k) {
                    const device T* src = base_ptr + int64_t(k_idx) * s2;
                    if (contig) {
                        FusedD512VecIO<T, sizeof(T)>::load_kv_contig(dst, src + load_col);
                    } else {
                        #pragma unroll
                        for (int j = 0; j < VEC; ++j) {
                            dst[j] = src[int64_t(load_col + j) * s3];
                        }
                    }
                } else {
                    FusedD512VecIO<T, sizeof(T)>::zero_kv(dst);
                }
            }
        }
        """

    static let prologue = """
        constexpr int WN = 4;
        constexpr int BQ = WM * 8;
        constexpr int THREADS = WM * WN * 32;
        constexpr int D = 512;
        constexpr int DH = D / WN;
        constexpr int TDH = DH / 8;
        constexpr int TK = BK / 8;
        constexpr int PAD_KV = (BK == 8) ? 4 : 8;
        constexpr int LD_KV = D + PAD_KV;
        constexpr int KV_VEC = (sizeof(T) == 2) ? 8 : 4;
        constexpr int KV_T_PER_ROW = D / KV_VEC;
        constexpr float kLog2E = 1.4426950408889634f;
        constexpr bool USE_PRE_LOG2 = (!HAS_MASK || BOOL_MASK);

        const int B = shapes[0];
        const int H_q = shapes[1];
        const int H_kv = shapes[2];
        const int N_q = shapes[3];
        const int N_k = shapes[4];
        const int NQ = shapes[5];
        const int gqa = H_q / H_kv;

        const int h_local = int(threadgroup_position_in_grid.x);
        const int tg_q_raw = int(threadgroup_position_in_grid.y);
        const int b_kv = int(threadgroup_position_in_grid.z);
        if (h_local >= gqa || tg_q_raw >= NQ || b_kv >= B * H_kv) { return; }
        const int tg_q = DO_CAUSAL ? (NQ - 1 - tg_q_raw) : tg_q_raw;

        const int b = b_kv / H_kv;
        const int h_kv = b_kv % H_kv;
        const int h_q = h_kv * gqa + h_local;
        const int bh = b * H_q + h_q;

        const int sg = int(simdgroup_index_in_threadgroup);
        const int lane = int(thread_index_in_simdgroup);
        const int lin_tid = int(thread_index_in_threadgroup);
        const int row_group = sg / WN;
        const int d_part = sg % WN;
        const int qid = lane / 4;
        const int sm = (qid & 4) + ((lane / 2) % 4);
        const int sn = (qid & 2) * 2 + (lane % 2) * 2;
        const int load_row0 = lin_tid / KV_T_PER_ROW;
        const int load_col = (lin_tid % KV_T_PER_ROW) * KV_VEC;

        const int q_base = tg_q * BQ + row_group * 8;
        const int q_row = q_base + sm;
        const bool valid_q = (q_row < N_q);

        const int64_t q_head_base = int64_t(b) * q_strides[0] + int64_t(h_q) * q_strides[1];
        const int64_t q_s2 = q_strides[2];
        const int64_t q_s3 = q_strides[3];
        const bool q_contig = (q_s3 == 1);
        const int d_base = d_part * DH;

        simdgroup_matrix<T, 8, 8> q_reg[TDH];
        simdgroup_float8x8 o_acc[TDH];
        #pragma unroll
        for (int dd = 0; dd < TDH; ++dd) {
            o_acc[dd] = simdgroup_float8x8(0.0f);
            if (valid_q) {
                const int d_col = d_base + dd * 8 + sn;
                const int64_t q_off = q_head_base + int64_t(q_row) * q_s2 + int64_t(d_col) * q_s3;
                if (q_contig) {
                    const FusedD512AlignedPair<T> q_pair = FusedD512VecIO<T, sizeof(T)>::load2(q + q_off);
                    q_reg[dd].thread_elements()[0] = q_pair.v[0];
                    q_reg[dd].thread_elements()[1] = q_pair.v[1];
                } else {
                    q_reg[dd].thread_elements()[0] = q[q_off];
                    q_reg[dd].thread_elements()[1] = q[q_off + q_s3];
                }
            } else {
                q_reg[dd].thread_elements()[0] = static_cast<T>(0.0f);
                q_reg[dd].thread_elements()[1] = static_cast<T>(0.0f);
            }
        }

        threadgroup T kv_smem[BK * LD_KV];
        threadgroup float2 s_xchg[WM * TK * WN * 32];

        const float scale = scale_arr[0];
        const float score_scale = USE_PRE_LOG2 ? (scale * kLog2E) : scale;
        float m_run = -INFINITY;
        float l_run = 0.0f;

        const device T* k_head = k + int64_t(b) * k_strides[0] + int64_t(h_kv) * k_strides[1];
        const int64_t k_s2 = k_strides[2];
        const int64_t k_s3 = k_strides[3];
        const device T* v_head = v + int64_t(b) * v_strides[0] + int64_t(h_kv) * v_strides[1];
        const int64_t v_s2 = v_strides[2];
        const int64_t v_s3 = v_strides[3];
        const int64_t mask_row_base = (HAS_MASK && valid_q)
            ? (int64_t(b) * mask_strides[0] + int64_t(h_q) * mask_strides[1] + int64_t(q_row) * mask_strides[2])
            : 0;
        const int64_t mask_s3 = HAS_MASK ? mask_strides[3] : 0;
        const bool mask_contig = (mask_s3 == 1);

        const int tg_q_end = min(N_q - 1, tg_q * BQ + BQ - 1);
        const int tg_k_limit = DO_CAUSAL ? max(0, min(N_k, N_k - N_q + tg_q_end + 1)) : N_k;
        const int tg_k_unmasked_end = DO_CAUSAL ? max(0, min(N_k, N_k - N_q + tg_q * BQ)) : N_k;
        const int k_limit = DO_CAUSAL ? (N_k - N_q + q_row) : (N_k - 1);
        """
}

private enum FusedPrefillD512MSLLoop {
    static let body = """
        for (int k_base = 0; k_base < tg_k_limit; k_base += BK) {
            const bool full_k_tile = (k_base + BK <= N_k);
            fused_d512_load_kv<T, BK, LD_KV, THREADS>(
                kv_smem, k_head, k_s2, k_s3, k_base, N_k, load_row0, load_col, full_k_tile);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 s_mat[TK];
            #pragma unroll
            for (int ik = 0; ik < TK; ++ik) {
                s_mat[ik] = simdgroup_float8x8(0.0f);
            }
            #pragma unroll
            for (int dd = 0; dd < TDH; ++dd) {
                const int d_col = d_base + dd * 8;
                #pragma unroll
                for (int ik = 0; ik < TK; ++ik) {
                    simdgroup_matrix<T, 8, 8> k_mat;
                    simdgroup_load(k_mat, kv_smem + (ik * 8) * LD_KV + d_col, ulong(LD_KV), ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s_mat[ik], q_reg[dd], k_mat, s_mat[ik]);
                }
            }

            #pragma unroll
            for (int ik = 0; ik < TK; ++ik) {
                const int my_slot = ((row_group * TK + ik) * WN + d_part) * 32 + lane;
                s_xchg[my_slot] = float2(
                    s_mat[ik].thread_elements()[0],
                    s_mat[ik].thread_elements()[1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (!K_EQ_V) {
                fused_d512_load_kv<T, BK, LD_KV, THREADS>(
                    kv_smem, v_head, v_s2, v_s3, k_base, N_k, load_row0, load_col, full_k_tile);
            }

            const bool fast_unmasked = (!HAS_MASK) && (k_base + BK <= tg_k_unmasked_end);
            float s_full[TK][2];
            float tile_max = -INFINITY;
            #pragma unroll
            for (int ik = 0; ik < TK; ++ik) {
                const int base = (row_group * TK + ik) * WN * 32 + lane;
                const float2 raw = (s_xchg[base] + s_xchg[base + 32])
                    + (s_xchg[base + 64] + s_xchg[base + 96]);
                float v0;
                float v1;
                if (fast_unmasked) {
                    v0 = valid_q ? (raw.x * score_scale) : -INFINITY;
                    v1 = valid_q ? (raw.y * score_scale) : -INFINITY;
                } else {
                    const int k_col0 = k_base + ik * 8 + sn;
                    const bool valid0 = valid_q && (k_col0 < N_k) && (!DO_CAUSAL || (k_col0 <= k_limit));
                    const bool valid1 = valid_q && ((k_col0 + 1) < N_k) && (!DO_CAUSAL || ((k_col0 + 1) <= k_limit));
                    float mv0 = 0.0f;
                    float mv1 = 0.0f;
                    if (HAS_MASK) {
                        if (mask_contig && valid0 && valid1) {
                            const int64_t m_idx = mask_row_base + int64_t(k_col0);
                            mv0 = float(mask[m_idx]);
                            mv1 = float(mask[m_idx + 1]);
                        } else {
                            mv0 = valid0 ? float(mask[mask_row_base + int64_t(k_col0) * mask_s3]) : 0.0f;
                            mv1 = valid1 ? float(mask[mask_row_base + int64_t(k_col0 + 1) * mask_s3]) : 0.0f;
                        }
                    }
                    v0 = fused_d512_apply_mask(raw.x * score_scale, mv0, valid0, HAS_MASK, BOOL_MASK);
                    v1 = fused_d512_apply_mask(raw.y * score_scale, mv1, valid1, HAS_MASK, BOOL_MASK);
                }
                s_full[ik][0] = v0;
                s_full[ik][1] = v1;
                tile_max = fused_d512_nan_max(tile_max, fused_d512_nan_max(v0, v1));
            }

            tile_max = fused_d512_nan_max(tile_max, simd_shuffle_xor(tile_max, ushort(1)));
            tile_max = fused_d512_nan_max(tile_max, simd_shuffle_xor(tile_max, ushort(8)));
            const float m_new = fused_d512_nan_max(m_run, tile_max);
            const bool bad_row = isnan(m_new);
            const bool active_row = bad_row || (m_new != -INFINITY);
            const float alpha = bad_row
                ? NAN
                : ((m_run != -INFINITY && active_row)
                    ? (USE_PRE_LOG2 ? fast::exp2(m_run - m_new) : fast::exp2((m_run - m_new) * kLog2E))
                    : 0.0f);
            float tile_sum = 0.0f;
            simdgroup_float8x8 p_mat[TK];
            #pragma unroll
            for (int ik = 0; ik < TK; ++ik) {
                const float p0 = bad_row
                    ? NAN
                    : ((active_row && s_full[ik][0] != -INFINITY)
                        ? (USE_PRE_LOG2 ? fast::exp2(s_full[ik][0] - m_new) : fast::exp2((s_full[ik][0] - m_new) * kLog2E))
                        : 0.0f);
                const float p1 = bad_row
                    ? NAN
                    : ((active_row && s_full[ik][1] != -INFINITY)
                        ? (USE_PRE_LOG2 ? fast::exp2(s_full[ik][1] - m_new) : fast::exp2((s_full[ik][1] - m_new) * kLog2E))
                        : 0.0f);
                p_mat[ik].thread_elements()[0] = p0;
                p_mat[ik].thread_elements()[1] = p1;
                tile_sum += p0 + p1;
            }
            tile_sum += simd_shuffle_xor(tile_sum, ushort(1));
            tile_sum += simd_shuffle_xor(tile_sum, ushort(8));
            l_run = l_run * alpha + tile_sum;
            m_run = m_new;
            #pragma unroll
            for (int dd = 0; dd < TDH; ++dd) {
                o_acc[dd].thread_elements()[0] *= alpha;
                o_acc[dd].thread_elements()[1] *= alpha;
            }

            if (!K_EQ_V) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            #pragma unroll
            for (int ik = 0; ik < TK; ++ik) {
                const int v_row_base = (ik * 8) * LD_KV + d_base;
                #pragma unroll
                for (int dd = 0; dd < TDH; ++dd) {
                    simdgroup_matrix<T, 8, 8> v_mat;
                    simdgroup_load(v_mat, kv_smem + v_row_base + dd * 8, ulong(LD_KV), ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(o_acc[dd], p_mat[ik], v_mat, o_acc[dd]);
                }
            }
            if (k_base + BK < tg_k_limit) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (valid_q) {
            const float inv_l = (isnan(l_run) || isnan(m_run)) ? NAN : ((l_run > 0.0f) ? (1.0f / l_run) : 0.0f);
            const size_t o_base = (size_t(bh) * size_t(N_q) + size_t(q_row)) * size_t(D);
            #pragma unroll
            for (int dd = 0; dd < TDH; ++dd) {
                const int d_col = d_base + dd * 8 + sn;
                FusedD512VecIO<T, sizeof(T)>::store2(
                    out + o_base + size_t(d_col),
                    static_cast<T>(o_acc[dd].thread_elements()[0] * inv_l),
                    static_cast<T>(o_acc[dd].thread_elements()[1] * inv_l));
            }
        }
        """

    static let source = FusedPrefillD512MSL.prologue + "\n" + body
}
