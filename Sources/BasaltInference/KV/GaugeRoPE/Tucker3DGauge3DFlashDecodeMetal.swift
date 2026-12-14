import BasaltCore
import Foundation
import MLX

package enum Tucker3DGauge3DFlashDecodeMetal {
    package static let supportedDTypes: Set<DType> = [.bfloat16, .float16, .float32]
    package static let maxKeyDim = 1024
    package static let maxValueDim = 512
    package static let bmHeads = 16
    package static let bnTokens = 32

    package struct Inputs {
        package var qLat: MLXArray
        package var kLat: MLXArray
        package var vLat: MLXArray
        package var scale: Float
        package var activeTokens: Int?

        package init(
            qLat: MLXArray,
            kLat: MLXArray,
            vLat: MLXArray,
            scale: Float,
            activeTokens: Int? = nil
        ) {
            self.qLat = qLat
            self.kLat = kLat
            self.vLat = vLat
            self.scale = scale
            self.activeTokens = activeTokens
        }
    }

    package static func flashDecode(_ inputs: Inputs) -> MLXArray {
        flashDecodeWithLSE(inputs).output
    }

    package static func flashDecodeWithLSE(_ inputs: Inputs) -> (output: MLXArray, lse: MLXArray) {
        let origType = inputs.qLat.dtype
        guard inputs.qLat.ndim == 2, inputs.kLat.ndim == 2, inputs.vLat.ndim == 2 else {
            return (MLXArray.zeros(inputs.qLat.shape, dtype: origType), MLXArray.zeros([0], dtype: .float32))
        }
        let (hQ, dK) = (inputs.qLat.dim(0), inputs.qLat.dim(1))
        let lK = inputs.activeTokens ?? inputs.kLat.dim(0)
        let dV = inputs.vLat.dim(1)
        guard hQ > 0, lK > 0, dK > 0, dV > 0,
              inputs.kLat.dim(1) == dK, inputs.kLat.dim(0) >= lK, inputs.vLat.dim(0) >= lK else {
            return (
                MLXArray.zeros([hQ, dV], dtype: origType),
                MLXArray.full([hQ], values: MLXArray(-Float.infinity), dtype: .float32))
        }
        if Device.defaultDevice() != .gpu
            || !supportedDTypes.contains(origType)
            || !supportedDTypes.contains(inputs.kLat.dtype)
            || !supportedDTypes.contains(inputs.vLat.dtype)
            || dK > maxKeyDim
            || dV > maxValueDim {
            let (hostOut, hostLSE) = cpuFlashDecodeWithLSE(inputs)
            return (MLXArray(hostOut, [hQ, dV]).asType(origType), MLXArray(hostLSE, [hQ]))
        }
        return runMetalFlashDecode(inputs, hQ: hQ, lK: lK, dK: dK, dV: dV, origType: origType)
    }

    private static func runMetalFlashDecode(
        _ inputs: Inputs, hQ: Int, lK: Int, dK: Int, dV: Int, origType: DType
    ) -> (output: MLXArray, lse: MLXArray) {
        let splitK = lK >= 512 ? min(8, (lK + 255) / 256) : 1
        let qBlocks = (hQ + bmHeads - 1) / bmHeads
        let dvTiles = max(1, (dV + 7) / 8)
        let dvTileBucket = ((dvTiles + 3) / 4) * 4
        let params = MLXArray([inputs.scale, 0, 0, 0, 0, 0, 0, 0] as [Float])
        let shapes = MLXArray([
            Int32(hQ), Int32(lK), Int32(dK), Int32(dV),
            Int32(splitK), 0, 0, 0,
        ])
        let qCont = contiguous(inputs.qLat.asType(origType))
        let kCont = contiguous(inputs.kLat[0 ..< lK].asType(origType))
        let vCont = contiguous(inputs.vLat[0 ..< lK].asType(origType))
        let outs = gauge3dFlashDecodeKernel(
            [qCont, kCont, vCont, params, shapes],
            template: [
                ("T", origType),
                ("DV_TILES", dvTileBucket),
            ],
            grid: (32, qBlocks * 2, splitK),
            threadGroup: (32, 2, 1),
            outputShapes: [[splitK, hQ, dV], [splitK, hQ]],
            outputDTypes: [.float32, .float32]
        )
        let oPartials = outs[0]
        let lsePartials = outs[1]
        if splitK == 1 {
            return (oPartials[0].asType(origType), lsePartials[0])
        }
        let maxLSE = lsePartials.max(axis: 0, keepDims: true)
        let expW = MLX.where(lsePartials .> MLXArray(-Float.infinity, dtype: .float32), MLX.exp(lsePartials - maxLSE), Float(0))
        let sumW = expW.sum(axis: 0, keepDims: true)
        let safeW = MLX.where(sumW .> Float(0), expW / sumW, Float(0))
        let merged = (oPartials * safeW.expandedDimensions(axis: -1)).sum(axis: 0)
        let mergedLSE = maxLSE[0] + MLX.log(MLX.maximum(sumW[0], Float(1e-30)))
        let hasFinite = sumW[0] .> Float(0)
        let finalLSE = MLX.where(isNaN(maxLSE[0]), maxLSE[0], MLX.where(hasFinite, mergedLSE, MLXArray(-Float.infinity, dtype: .float32)))
        return (merged.asType(origType), finalLSE)
    }

    package static func cpuFlashDecodeWithLSE(_ inputs: Inputs) -> (output: [Float], lse: [Float]) {
        guard inputs.qLat.ndim == 2, inputs.kLat.ndim == 2, inputs.vLat.ndim == 2 else { return ([], []) }
        let (hQ, dK) = (inputs.qLat.dim(0), inputs.qLat.dim(1))
        let lK = inputs.activeTokens ?? inputs.kLat.dim(0)
        let dV = inputs.vLat.dim(1)
        guard hQ > 0, lK > 0, dK > 0, dV > 0 else {
            return ([Float](repeating: 0, count: max(0, hQ * dV)), [Float](repeating: -.infinity, count: max(0, hQ)))
        }
        let qHost = inputs.qLat.asType(.float32).asArray(Float.self)
        let kHost = inputs.kLat[0 ..< lK].asType(.float32).asArray(Float.self)
        let vHost = inputs.vLat[0 ..< lK].asType(.float32).asArray(Float.self)
        var out = [Float](repeating: 0, count: hQ * dV)
        var lse = [Float](repeating: -.infinity, count: hQ)
        for h in 0 ..< hQ {
            var scores = [Float](repeating: 0, count: lK)
            for tok in 0 ..< lK {
                var dot: Float = 0
                for c in 0 ..< dK { dot += qHost[h * dK + c] * kHost[tok * dK + c] }
                scores[tok] = dot * inputs.scale
            }
            if scores.contains(where: { $0.isNaN || $0 == .infinity }) {
                for c in 0 ..< dV { out[h * dV + c] = .nan }
                lse[h] = .nan
                continue
            }
            let mMax = scores.max() ?? -.infinity
            guard mMax > -.infinity else { continue }
            let weights = scores.map { $0 > -.infinity ? expf($0 - mMax) : Float(0) }
            let wSum = weights.reduce(0, +)
            guard wSum > 0 else { continue }
            lse[h] = mMax + logf(wSum)
            for tok in 0 ..< lK {
                let p = weights[tok] / wSum
                for c in 0 ..< dV { out[h * dV + c] += p * vHost[tok * dV + c] }
            }
        }
        return (out, lse)
    }
}

private let gauge3dFlashDecodeHeader = """
    #include <metal_simdgroup>
    #include <metal_simdgroup_matrix>

    static inline float gauge3d_nan_max(float a, float b) {
        return (isnan(a) || isnan(b)) ? NAN : max(a, b);
    }
    """

private let gauge3dFlashDecodeSource = """
    constexpr int BM = 16;
    constexpr int BN = 32;
    constexpr int TK = BN / 8;
    constexpr int D_CHUNK = 64;
    constexpr float LOG2E = 1.4426950408889634f;

    const int H_q = shapes[0];
    const int L_k = shapes[1];
    const int D_k = shapes[2];
    const int D_v = shapes[3];
    const int SPLIT_K = shapes[4];
    const float attn_scale = params[0];

    const int tg_q = int(threadgroup_position_in_grid.y);
    const int split_id = int(threadgroup_position_in_grid.z);
    const int sg = int(simdgroup_index_in_threadgroup);
    const int lane = int(thread_index_in_simdgroup);

    const int qid = lane / 4;
    const int sm = (qid & 4) + ((lane / 2) % 4);
    const int sn = (qid & 2) * 2 + (lane % 2) * 2;
    const int q_row = tg_q * BM + sg * 8 + sm;
    const bool valid_q = (q_row < H_q);

    const int tokens_per_split = (L_k + SPLIT_K - 1) / SPLIT_K;
    const int tok_start = split_id * tokens_per_split;
    const int tok_end = min(L_k, tok_start + tokens_per_split);

    simdgroup_float8x8 o_acc[DV_TILES];
    for (int dd = 0; dd < DV_TILES; ++dd) {
        o_acc[dd] = simdgroup_float8x8(0.0f);
    }

    if (tok_start >= tok_end) {
        if (valid_q && sn == 0) {
            lse_partial[size_t(split_id) * size_t(H_q) + size_t(q_row)] = -INFINITY;
        }
        return;
    }

    threadgroup float kv_smem[BN * D_CHUNK];

    float m_run = -INFINITY;
    float l_run = 0.0f;
    const size_t q_row_off = size_t(q_row) * size_t(D_k);

    for (int k_base = tok_start; k_base < tok_end; k_base += BN) {
        simdgroup_float8x8 s_mat[TK];
        for (int ik = 0; ik < TK; ++ik) {
            s_mat[ik] = simdgroup_float8x8(0.0f);
        }

        for (int dc = 0; dc < D_k; dc += D_CHUNK) {
            const int chunk_w = min(D_CHUNK, D_k - dc);
            for (int r = sg; r < BN; r += 2) {
                const int tok = k_base + r;
                const int dst_row = r * D_CHUNK;
                if (tok < tok_end) {
                    const size_t src_row = size_t(tok) * size_t(D_k) + size_t(dc);
                    for (int c = lane; c < D_CHUNK; c += 32) {
                        kv_smem[dst_row + c] = (c < chunk_w) ? float(k_lat[src_row + size_t(c)]) : 0.0f;
                    }
                } else {
                    for (int c = lane; c < D_CHUNK; c += 32) {
                        kv_smem[dst_row + c] = 0.0f;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int dt_end = (chunk_w + 7) / 8;
            for (int dd = 0; dd < dt_end; ++dd) {
                const int d_off = dd * 8;
                const int q_col = dc + d_off + sn;
                simdgroup_float8x8 q_mat;
                q_mat.thread_elements()[0] = (valid_q && q_col < D_k) ? float(q_lat[q_row_off + size_t(q_col)]) : 0.0f;
                q_mat.thread_elements()[1] = (valid_q && q_col + 1 < D_k) ? float(q_lat[q_row_off + size_t(q_col + 1)]) : 0.0f;
                const int smem_d = d_off + sm;
                for (int ik = 0; ik < TK; ++ik) {
                    const int k0 = ik * 8 + sn;
                    simdgroup_float8x8 k_mat;
                    k_mat.thread_elements()[0] = kv_smem[k0 * D_CHUNK + smem_d];
                    k_mat.thread_elements()[1] = kv_smem[(k0 + 1) * D_CHUNK + smem_d];
                    simdgroup_multiply_accumulate(s_mat[ik], q_mat, k_mat, s_mat[ik]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float s_vals[TK][2];
        float tile_max = -INFINITY;
        for (int ik = 0; ik < TK; ++ik) {
            const int tok0 = k_base + ik * 8 + sn;
            float v0 = (tok0 < tok_end) ? (s_mat[ik].thread_elements()[0] * attn_scale) : -INFINITY;
            float v1 = (tok0 + 1 < tok_end) ? (s_mat[ik].thread_elements()[1] * attn_scale) : -INFINITY;
            s_vals[ik][0] = v0;
            s_vals[ik][1] = v1;
            tile_max = gauge3d_nan_max(tile_max, gauge3d_nan_max(v0, v1));
        }

        tile_max = gauge3d_nan_max(tile_max, simd_shuffle_xor(tile_max, ushort(1)));
        tile_max = gauge3d_nan_max(tile_max, simd_shuffle_xor(tile_max, ushort(8)));
        const float m_new = gauge3d_nan_max(m_run, tile_max);
        const bool bad_row = isnan(m_new);
        const bool active_row = bad_row || (m_new != -INFINITY);
        const float alpha = bad_row ? NAN : ((m_run != -INFINITY && active_row) ? exp2((m_run - m_new) * LOG2E) : 0.0f);
        float tile_sum = 0.0f;
        simdgroup_float8x8 p_mat[TK];
        for (int ik = 0; ik < TK; ++ik) {
            const float p0 = bad_row ? NAN : ((active_row && s_vals[ik][0] != -INFINITY) ? exp2((s_vals[ik][0] - m_new) * LOG2E) : 0.0f);
            const float p1 = bad_row ? NAN : ((active_row && s_vals[ik][1] != -INFINITY) ? exp2((s_vals[ik][1] - m_new) * LOG2E) : 0.0f);
            p_mat[ik].thread_elements()[0] = p0;
            p_mat[ik].thread_elements()[1] = p1;
            tile_sum += p0 + p1;
        }
        tile_sum += simd_shuffle_xor(tile_sum, ushort(1));
        tile_sum += simd_shuffle_xor(tile_sum, ushort(8));
        l_run = l_run * alpha + tile_sum;
        m_run = m_new;

        for (int dd = 0; dd < DV_TILES; ++dd) {
            o_acc[dd].thread_elements()[0] *= alpha;
            o_acc[dd].thread_elements()[1] *= alpha;
        }

        for (int vc = 0; vc < D_v; vc += D_CHUNK) {
            const int chunk_w = min(D_CHUNK, D_v - vc);
            for (int r = sg; r < BN; r += 2) {
                const int tok = k_base + r;
                const int dst_row = r * D_CHUNK;
                if (tok < tok_end) {
                    const size_t src_row = size_t(tok) * size_t(D_v) + size_t(vc);
                    for (int c = lane; c < D_CHUNK; c += 32) {
                        kv_smem[dst_row + c] = (c < chunk_w) ? float(v_lat[src_row + size_t(c)]) : 0.0f;
                    }
                } else {
                    for (int c = lane; c < D_CHUNK; c += 32) {
                        kv_smem[dst_row + c] = 0.0f;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int vt_end = (chunk_w + 7) / 8;
            const int base_tile = vc / 8;
            for (int ik = 0; ik < TK; ++ik) {
                const int v_row_off = (ik * 8 + sm) * D_CHUNK + sn;
                for (int dd = 0; dd < vt_end; ++dd) {
                    simdgroup_float8x8 v_mat;
                    const int off = v_row_off + dd * 8;
                    v_mat.thread_elements()[0] = kv_smem[off];
                    v_mat.thread_elements()[1] = kv_smem[off + 1];
                    simdgroup_multiply_accumulate(o_acc[base_tile + dd], p_mat[ik], v_mat, o_acc[base_tile + dd]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (valid_q) {
        const float inv_l = (isnan(l_run) || isnan(m_run)) ? NAN : ((l_run > 0.0f) ? (1.0f / l_run) : 0.0f);
        const size_t o_base = (size_t(split_id) * size_t(H_q) + size_t(q_row)) * size_t(D_v);
        for (int dd = 0; dd < DV_TILES; ++dd) {
            const int d_col = dd * 8 + sn;
            if (d_col < D_v) {
                o_partial[o_base + size_t(d_col)] = o_acc[dd].thread_elements()[0] * inv_l;
            }
            if (d_col + 1 < D_v) {
                o_partial[o_base + size_t(d_col + 1)] = o_acc[dd].thread_elements()[1] * inv_l;
            }
        }
        if (sn == 0) {
            lse_partial[size_t(split_id) * size_t(H_q) + size_t(q_row)] =
                (isnan(l_run) || isnan(m_run)) ? NAN : ((l_run > 0.0f) ? (m_run + log(l_run)) : -INFINITY);
        }
    }
    """

private let gauge3dFlashDecodeKernel = MLXFast.metalKernel(
    name: "basalt_gauge3d_flash_decode",
    inputNames: ["q_lat", "k_lat", "v_lat", "params", "shapes"],
    outputNames: ["o_partial", "lse_partial"],
    source: gauge3dFlashDecodeSource,
    header: gauge3dFlashDecodeHeader
)
