import MLX

private let pagedAttnHeader = """
    template <typename T, int VEC_W, int CHUNKS, bool FULL_SIMD, bool K_EQ_V, typename KPtr, typename VPtr>
    static inline void paged_attn_accumulate_block(
        KPtr k_blk,
        VPtr v_blk,
        const int D,
        const int blk_t0,
        const int blk_t1,
        const float attn_scale,
        const int lane,
        const thread float* q_reg,
        thread float* o_acc,
        thread float& m_run,
        thread float& l_run
    ) {
        for (int t = blk_t0; t < blk_t1; ++t) {
            const size_t tok_off = size_t(t) * size_t(D);
            float dot_part = 0.0f;
            float k_tmp[CHUNKS * VEC_W];
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                const int col0 = c * (32 * VEC_W) + lane * VEC_W;
                #pragma unroll
                for (int j = 0; j < VEC_W; ++j) {
                    const int col = col0 + j;
                    const float kv = (FULL_SIMD || col < D) ? float(k_blk[tok_off + size_t(col)]) : 0.0f;
                    if (K_EQ_V) { k_tmp[c * VEC_W + j] = kv; }
                    dot_part = fma(q_reg[c * VEC_W + j], kv, dot_part);
                }
            }
            const float score = simd_sum(dot_part) * attn_scale;
            const bool bad = isnan(score) || isnan(m_run);
            const float m_new = bad ? NAN : max(m_run, score);
            const float alpha = bad ? NAN
                : ((m_new == -INFINITY) ? 0.0f : ((m_run == m_new) ? 1.0f : ((m_run > -INFINITY) ? exp(m_run - m_new) : 0.0f)));
            const float beta = bad ? NAN
                : ((m_new == -INFINITY) ? 0.0f : ((score == m_new) ? 1.0f : ((score > -INFINITY) ? exp(score - m_new) : 0.0f)));
            l_run = l_run * alpha + beta;
            m_run = m_new;
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                const int col0 = c * (32 * VEC_W) + lane * VEC_W;
                #pragma unroll
                for (int j = 0; j < VEC_W; ++j) {
                    const int col = col0 + j;
                    const float vv = K_EQ_V ? k_tmp[c * VEC_W + j]
                        : ((FULL_SIMD || col < D) ? float(v_blk[tok_off + size_t(col)]) : 0.0f);
                    o_acc[c * VEC_W + j] = fma(beta, vv, o_acc[c * VEC_W + j] * alpha);
                }
            }
        }
    }

    template <
        typename T, int VEC_W, int CHUNKS, bool FULL_SIMD, bool HAS_SHARED, bool K_EQ_V,
        typename QPtr, typename PKPtr, typename PVPtr, typename SKPtr, typename SVPtr, typename BTPtr
    >
    static inline void paged_attn_accumulate(
        QPtr q,
        PKPtr pool_k,
        PVPtr pool_v,
        SKPtr shared_k,
        SVPtr shared_v,
        BTPtr block_table,
        const int batch_idx,
        const int h_q,
        const int h_kv,
        const int H_q,
        const int H_kv,
        const int D,
        const int block_tokens,
        const int max_blocks,
        const int shared_len,
        const int t_start,
        const int t_end,
        const float attn_scale,
        const int lane,
        thread float* o_acc,
        thread float& m_run,
        thread float& l_run
    ) {
        const size_t q_base = (size_t(batch_idx) * size_t(H_q) + size_t(h_q)) * size_t(D);
        float q_reg[CHUNKS * VEC_W];
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            const int col0 = c * (32 * VEC_W) + lane * VEC_W;
            #pragma unroll
            for (int j = 0; j < VEC_W; ++j) {
                const int col = col0 + j;
                q_reg[c * VEC_W + j] = (FULL_SIMD || col < D) ? float(q[q_base + size_t(col)]) : 0.0f;
                o_acc[c * VEC_W + j] = 0.0f;
            }
        }
        m_run = -INFINITY;
        l_run = 0.0f;
        if (t_start >= t_end) { return; }

        const int first_blk = t_start / block_tokens;
        const int last_blk = (t_end - 1) / block_tokens;
        const size_t bt_row = size_t(batch_idx) * size_t(max_blocks);

        for (int bi = first_blk; bi <= last_blk; ++bi) {
            const int phys = block_table[bt_row + size_t(bi)];
            const int blk_t0 = (bi == first_blk) ? (t_start - bi * block_tokens) : 0;
            const int blk_t1 = (bi == last_blk) ? (t_end - bi * block_tokens) : block_tokens;

            if (HAS_SHARED && phys < 0) {
                const int shared_blk = (-phys) - 1;
                const size_t s_base = (size_t(h_kv) * size_t(shared_len) + size_t(shared_blk) * size_t(block_tokens)) * size_t(D);
                paged_attn_accumulate_block<T, VEC_W, CHUNKS, FULL_SIMD, K_EQ_V>(
                    shared_k + s_base, shared_v + s_base,
                    D, blk_t0, blk_t1, attn_scale, lane, q_reg, o_acc, m_run, l_run);
            } else {
                const size_t p_base = (size_t(phys) * size_t(H_kv) + size_t(h_kv)) * size_t(block_tokens) * size_t(D);
                paged_attn_accumulate_block<T, VEC_W, CHUNKS, FULL_SIMD, K_EQ_V>(
                    pool_k + p_base, pool_v + p_base,
                    D, blk_t0, blk_t1, attn_scale, lane, q_reg, o_acc, m_run, l_run);
            }
        }
    }
    """

private let pagedDecodeDirectSource = """
    const int B = shapes[0];
    const int H_q = shapes[1];
    const int H_kv = shapes[2];
    const int D = shapes[3];
    const int block_tokens = shapes[4];
    const int max_blocks = shapes[5];
    const int shared_len = shapes[6];
    const int lane = int(thread_position_in_threadgroup.x);
    const int sg = int(thread_position_in_threadgroup.y);
    const int q_group = int(threadgroup_position_in_grid.y);
    const int batch_idx = int(threadgroup_position_in_grid.z);
    const int h_q = q_group * GQA_GROUP + sg;
    if (batch_idx >= B || h_q >= H_q) { return; }
    const int h_kv = h_q / (H_q / H_kv);
    const int seq_len = seq_lens[batch_idx];

    float o_acc[CHUNKS * VEC_W];
    float m_run = -INFINITY;
    float l_run = 0.0f;
    paged_attn_accumulate<T, VEC_W, CHUNKS, FULL_SIMD, HAS_SHARED, K_EQ_V>(
        q, pool_k, pool_v, shared_k, shared_v, block_table,
        batch_idx, h_q, h_kv, H_q, H_kv, D, block_tokens, max_blocks, shared_len,
        0, seq_len, params[0], lane, o_acc, m_run, l_run);

    const float inv_l = (isnan(l_run) || isnan(m_run)) ? NAN : ((l_run > 0.0f) ? (1.0f / l_run) : 0.0f);
    const size_t out_base = (size_t(batch_idx) * size_t(H_q) + size_t(h_q)) * size_t(D);
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        const int col0 = c * (32 * VEC_W) + lane * VEC_W;
        #pragma unroll
        for (int j = 0; j < VEC_W; ++j) {
            const int col = col0 + j;
            if (FULL_SIMD || col < D) {
                out[out_base + size_t(col)] = static_cast<T>(o_acc[c * VEC_W + j] * inv_l);
            }
        }
    }
    """

private let pagedDecodeSplitKSource = """
    const int B = shapes[0];
    const int H_q = shapes[1];
    const int H_kv = shapes[2];
    const int D = shapes[3];
    const int block_tokens = shapes[4];
    const int max_blocks = shapes[5];
    const int shared_len = shapes[6];
    const int num_splits = shapes[7];
    const int lane = int(thread_position_in_threadgroup.x);
    const int sg = int(thread_position_in_threadgroup.y);
    const int split_idx = int(threadgroup_position_in_grid.x);
    const int q_group = int(threadgroup_position_in_grid.y);
    const int batch_idx = int(threadgroup_position_in_grid.z);
    const int h_q = q_group * GQA_GROUP + sg;
    if (batch_idx >= B || h_q >= H_q || split_idx >= num_splits) { return; }
    const int h_kv = h_q / (H_q / H_kv);
    const int seq_len = seq_lens[batch_idx];
    const int tokens_per_split = (seq_len + num_splits - 1) / num_splits;
    const int t_start = split_idx * tokens_per_split;
    const int t_end = min(seq_len, t_start + tokens_per_split);

    float o_acc[CHUNKS * VEC_W];
    float m_run = -INFINITY;
    float l_run = 0.0f;
    paged_attn_accumulate<T, VEC_W, CHUNKS, FULL_SIMD, HAS_SHARED, K_EQ_V>(
        q, pool_k, pool_v, shared_k, shared_v, block_table,
        batch_idx, h_q, h_kv, H_q, H_kv, D, block_tokens, max_blocks, shared_len,
        t_start, t_end, params[0], lane, o_acc, m_run, l_run);

    const size_t split_base = (size_t(batch_idx) * size_t(H_q) + size_t(h_q)) * size_t(num_splits) + size_t(split_idx);
    const size_t out_base = split_base * size_t(D);
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        const int col0 = c * (32 * VEC_W) + lane * VEC_W;
        #pragma unroll
        for (int j = 0; j < VEC_W; ++j) {
            const int col = col0 + j;
            if (FULL_SIMD || col < D) {
                p_out[out_base + size_t(col)] = o_acc[c * VEC_W + j];
            }
        }
    }
    if (lane == 0) {
        p_m[split_base] = m_run;
        p_l[split_base] = l_run;
    }
    """

private let pagedDecodeReduceSource = """
    const int B = shapes[0];
    const int H_q = shapes[1];
    const int D = shapes[3];
    const int num_splits = shapes[7];
    const int lane = int(thread_position_in_threadgroup.x);
    const int h_q = int(threadgroup_position_in_grid.y);
    const int batch_idx = int(threadgroup_position_in_grid.z);
    if (batch_idx >= B || h_q >= H_q) { return; }

    const size_t head_base = (size_t(batch_idx) * size_t(H_q) + size_t(h_q)) * size_t(num_splits);
    float m_global = -INFINITY;
    bool bad = false;
    for (int s = 0; s < num_splits; ++s) {
        const float ms = p_m[head_base + size_t(s)];
        const float ls = p_l[head_base + size_t(s)];
        if (isnan(ms) || isnan(ls)) {
            bad = true;
        } else if (ls > 0.0f) {
            m_global = max(m_global, ms);
        }
    }

    float l_global = 0.0f;
    float o_acc[CHUNKS * VEC_W];
    #pragma unroll
    for (int idx = 0; idx < CHUNKS * VEC_W; ++idx) { o_acc[idx] = 0.0f; }

    if (!bad && m_global > -INFINITY) {
        for (int s = 0; s < num_splits; ++s) {
            const float ls = p_l[head_base + size_t(s)];
            if (ls <= 0.0f) { continue; }
            const float ms = p_m[head_base + size_t(s)];
            const float w = (ms == m_global) ? 1.0f : ((ms > -INFINITY) ? exp(ms - m_global) : 0.0f);
            l_global += ls * w;
            const size_t src_base = (head_base + size_t(s)) * size_t(D);
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                const int col0 = c * (32 * VEC_W) + lane * VEC_W;
                #pragma unroll
                for (int j = 0; j < VEC_W; ++j) {
                    const int col = col0 + j;
                    if (FULL_SIMD || col < D) {
                        o_acc[c * VEC_W + j] = fma(w, p_out[src_base + size_t(col)], o_acc[c * VEC_W + j]);
                    }
                }
            }
        }
    }

    const float inv_l = bad ? NAN : ((l_global > 0.0f) ? (1.0f / l_global) : 0.0f);
    const size_t out_base = (size_t(batch_idx) * size_t(H_q) + size_t(h_q)) * size_t(D);
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        const int col0 = c * (32 * VEC_W) + lane * VEC_W;
        #pragma unroll
        for (int j = 0; j < VEC_W; ++j) {
            const int col = col0 + j;
            if (FULL_SIMD || col < D) {
                out[out_base + size_t(col)] = static_cast<T>(o_acc[c * VEC_W + j] * inv_l);
            }
        }
    }
    """

extension PagedAttentionMetal {
    static let pagedDecodeDirectKernel = MLXFast.metalKernel(
        name: "paged_attn_decode_direct",
        inputNames: ["q", "pool_k", "pool_v", "shared_k", "shared_v", "block_table", "seq_lens", "params", "shapes"],
        outputNames: ["out"],
        source: pagedDecodeDirectSource,
        header: pagedAttnHeader
    )

    static let pagedDecodeSplitKKernel = MLXFast.metalKernel(
        name: "paged_attn_decode_splitk",
        inputNames: ["q", "pool_k", "pool_v", "shared_k", "shared_v", "block_table", "seq_lens", "params", "shapes"],
        outputNames: ["p_out", "p_m", "p_l"],
        source: pagedDecodeSplitKSource,
        header: pagedAttnHeader
    )

    static let pagedDecodeReduceKernel = MLXFast.metalKernel(
        name: "paged_attn_decode_reduce",
        inputNames: ["p_out", "p_m", "p_l", "shapes"],
        outputNames: ["out"],
        source: pagedDecodeReduceSource
    )
}
