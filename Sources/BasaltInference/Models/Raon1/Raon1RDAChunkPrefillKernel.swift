import Foundation
import MLX

package enum Raon1RDAChunkPrefillKernel {
    package static let disableEnvKey = "BASALT_DISABLE_RAON1_RDA_CHUNK_PREFILL"
    package static let chunkSize = 16

    package static var isDisabled: Bool {
        ProcessInfo.processInfo.environment[disableEnvKey] == "1"
    }

    private static let wyChunkKernel = MLXFast.metalKernel(
        name: "raon1_rda_wy_chunk",
        inputNames: ["q", "k", "log_g", "beta", "shapes"],
        outputNames: ["w_out", "p_out", "q_exp", "bk_exp", "k_end", "g_end_exp"],
        source: Raon1RDAChunkMetal.wyChunkSource
    )

    private static let prefillVec4Kernel = MLXFast.metalKernel(
        name: "raon1_rda_prefill_vec4",
        inputNames: ["q", "k", "v", "g", "beta", "state_in"],
        outputNames: ["y", "state_out"],
        source: Raon1RDAChunkMetal.prefillVec4Source
    )

    package static func canUseWY(_ inputs: Raon1RDAInputs, mask: MLXArray?) -> Bool {
        guard !isDisabled,
              mask == nil,
              let logG = inputs.logG,
              Device.defaultDevice() == .gpu
        else {
            return false
        }
        let (batch, steps, hk, dk) = (inputs.q.dim(0), inputs.q.dim(1), inputs.q.dim(2), inputs.q.dim(3))
        let hv = inputs.v.dim(2)
        return steps >= chunkSize
            && dk <= 128
            && dk.isMultiple(of: 32)
            && hv.isMultiple(of: hk)
            && logG.shape == [batch, steps, hv, dk]
            && Raon1RDAKernel.supportedDTypes.contains(logG.dtype)
    }

    package static func runWY(
        _ inputs: Raon1RDAInputs,
        state: MLXArray?
    ) -> (output: MLXArray, state: MLXArray) {
        let (batch, steps, hk, dk) = (inputs.q.dim(0), inputs.q.dim(1), inputs.q.dim(2), inputs.q.dim(3))
        let (hv, dv) = (inputs.v.dim(2), inputs.v.dim(3))
        let inDType = inputs.q.dtype
        let numChunks = (steps + chunkSize - 1) / chunkSize
        let shapes = MLXArray([Int32(batch), Int32(steps), Int32(hk), Int32(hv), Int32(numChunks)])

        let prepared = wyChunkKernel(
            [
                contiguous(inputs.q),
                contiguous(inputs.k.asType(inDType)),
                contiguous((inputs.logG ?? MLX.log(MLX.maximum(inputs.g.asType(.float32), Float(1e-30)))).asType(.float32)),
                contiguous(inputs.beta.asType(.float32)),
                shapes,
            ],
            template: [("InT", inDType), ("Dk", dk)],
            grid: (32, numChunks, batch * hv),
            threadGroup: (32, 1, 1),
            outputShapes: [
                [batch, hv, numChunks, chunkSize, chunkSize],
                [batch, hv, numChunks, chunkSize, chunkSize],
                [batch, hv, steps, dk],
                [batch, hv, steps, dk],
                [batch, hv, steps, dk],
                [batch, hv, numChunks, dk],
            ],
            outputDTypes: [.float32, .float32, .float32, .float32, .float32, .float32]
        )
        let (wAll, pAll, qExp, bkExp, kEnd, gEndExp) = (
            prepared[0], prepared[1], prepared[2], prepared[3], prepared[4], prepared[5]
        )

        var current = (state ?? MLXArray.zeros([batch, hv, dv, dk], dtype: .float32)).asType(.float32)
        let vBeta = inputs.v.transposed(0, 2, 1, 3).asType(.float32)
            * inputs.beta.transposed(0, 2, 1).asType(.float32).expandedDimensions(axis: -1)

        var yChunks: [MLXArray] = []
        yChunks.reserveCapacity(numChunks)
        for chunk in 0 ..< numChunks {
            let start = chunk * chunkSize
            let end = min(steps, start + chunkSize)
            let len = end - start
            let wC = wAll[0..., 0..., chunk, ..<len, ..<len]
            let pC = pAll[0..., 0..., chunk, ..<len, ..<len]
            let qC = qExp[0..., 0..., start ..< end, 0...]
            let bkC = bkExp[0..., 0..., start ..< end, 0...]
            let kEndC = kEnd[0..., 0..., start ..< end, 0...]
            let gEndC = gEndExp[0..., 0..., chunk, 0...]
            let vBetaC = vBeta[0..., 0..., start ..< end, 0...]

            let stateT = current.swappedAxes(-1, -2)
            let delta = matmul(wC, vBetaC - matmul(bkC, stateT))
            yChunks.append(matmul(qC, stateT) + matmul(pC, delta))
            current = current * gEndC.expandedDimensions(axis: -2)
                + matmul(delta.swappedAxes(-1, -2), kEndC)
        }

        let combined = yChunks.count == 1 ? yChunks[0] : concatenated(yChunks, axis: 2)
        return (combined.transposed(0, 2, 1, 3).asType(inDType), contiguous(current))
    }

    package static func runPrefillVec4(
        arrays: [MLXArray],
        inDType: DType
    ) -> [MLXArray] {
        let (batch, steps) = (arrays[0].dim(0), arrays[0].dim(1))
        let (hv, dv) = (arrays[2].dim(2), arrays[2].dim(3))
        let tgY = min(8, dv)
        let paddedDv = ((dv + tgY - 1) / tgY) * tgY
        return prefillVec4Kernel(
            arrays,
            template: [("InT", inDType)],
            grid: (32, paddedDv, batch * hv),
            threadGroup: (32, tgY, 1),
            outputShapes: [[batch, steps, hv, dv], [batch, hv, dv, 128]],
            outputDTypes: [inDType, .float32]
        )
    }
}

private enum Raon1RDAChunkMetal {
    static let wyChunkSetup = """
        const int64_t T = int64_t(shapes[1]);
        const int64_t Hk = int64_t(shapes[2]);
        const int64_t Hv = int64_t(shapes[3]);
        const int64_t num_chunks = int64_t(shapes[4]);
        const int64_t c_idx = int64_t(threadgroup_position_in_grid.y);
        const int64_t n = int64_t(threadgroup_position_in_grid.z);
        const int lane = int(thread_index_in_simdgroup);
        const int64_t b = n / Hv;
        const int64_t hv = n % Hv;
        const int64_t hk = hv / (Hv / Hk);

        constexpr int C = 16;
        constexpr int N_K = Dk / 32;
        const int64_t chunk_start = c_idx * int64_t(C);
        const int chunk_len = int(min(int64_t(C), T - chunk_start));

        const int64_t qk_s1 = Hk * int64_t(Dk);
        const int64_t qk_base = b * T * qk_s1 + hk * int64_t(Dk);
        const int64_t lg_s1 = Hv * int64_t(Dk);
        const int64_t lg_base = b * T * lg_s1 + hv * int64_t(Dk);
        const int64_t beta_base = b * T * Hv + hv;
        const int64_t out_tok_base = n * T * int64_t(Dk);
        const int64_t g_end_base = (n * num_chunks + c_idx) * int64_t(Dk);
        const int64_t mat_base = (n * num_chunks + c_idx) * int64_t(C * C);

        threadgroup float k_sm[C * Dk];
        threadgroup float cum_sm[C * Dk];
        threadgroup float a_mat[C * C];
        threadgroup float w_mat[C * C];

        for (int m = 0; m < N_K; ++m) {
          const int d = lane + m * 32;
          float running = 0.0f;
          for (int t = 0; t < chunk_len; ++t) {
            const int64_t g_step = chunk_start + int64_t(t);
            const float raw_lg = log_g[lg_base + g_step * lg_s1 + int64_t(d)];
            const float lg = isnan(raw_lg) ? raw_lg : metal::clamp(raw_lg, -120.0f, 0.0f);
            running += lg;
            cum_sm[t * Dk + d] = running;
            const float kv = static_cast<float>(k[qk_base + g_step * qk_s1 + int64_t(d)]);
            k_sm[t * Dk + d] = kv;
            const float qv = static_cast<float>(q[qk_base + g_step * qk_s1 + int64_t(d)]);
            const float eg = metal::exp(running);
            const float bt = beta[beta_base + g_step * Hv];
            const int64_t tok_off = out_tok_base + g_step * int64_t(Dk) + int64_t(d);
            q_exp[tok_off] = qv * eg;
            bk_exp[tok_off] = bt * kv * eg;
          }
          const float g_end = running;
          g_end_exp[g_end_base + int64_t(d)] = metal::exp(g_end);
          for (int t = 0; t < chunk_len; ++t) {
            const int64_t g_step = chunk_start + int64_t(t);
            const int64_t tok_off = out_tok_base + g_step * int64_t(Dk) + int64_t(d);
            k_end[tok_off] = k_sm[t * Dk + d] * metal::exp(g_end - cum_sm[t * Dk + d]);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        """

    static let wyChunkSolve = """
        for (int i = 0; i < C; ++i) {
          if (i >= chunk_len) {
            if (lane < C) {
              a_mat[i * C + lane] = 0.0f;
              p_out[mat_base + int64_t(i * C + lane)] = 0.0f;
            }
            continue;
          }
          const int64_t g_i = chunk_start + int64_t(i);
          const float bi = beta[beta_base + g_i * Hv];
          float qi[N_K];
          float ki[N_K];
          float ci[N_K];
          for (int m = 0; m < N_K; ++m) {
            const int d = lane + m * 32;
            qi[m] = static_cast<float>(q[qk_base + g_i * qk_s1 + int64_t(d)]);
            ki[m] = k_sm[i * Dk + d];
            ci[m] = cum_sm[i * Dk + d];
          }
          for (int j = 0; j < C; ++j) {
            if (j > i) {
              if (lane == 0) {
                a_mat[i * C + j] = 0.0f;
                p_out[mat_base + int64_t(i * C + j)] = 0.0f;
              }
              continue;
            }
            float dot_qk = 0.0f;
            float dot_kk = 0.0f;
            for (int m = 0; m < N_K; ++m) {
              const int d = lane + m * 32;
              const float decayed_kj = k_sm[j * Dk + d] * metal::exp(ci[m] - cum_sm[j * Dk + d]);
              dot_qk = fma(qi[m], decayed_kj, dot_qk);
              if (j < i) {
                dot_kk = fma(ki[m], decayed_kj, dot_kk);
              }
            }
            const float p_ij = simd_sum(dot_qk);
            const float a_ij = (j < i) ? (bi * simd_sum(dot_kk)) : 0.0f;
            if (lane == 0) {
              a_mat[i * C + j] = a_ij;
              p_out[mat_base + int64_t(i * C + j)] = p_ij;
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lane < C) {
          const int j = lane;
          for (int i = 0; i < C; ++i) {
            float val = 0.0f;
            if (i == j) {
              val = (i < chunk_len) ? 1.0f : 0.0f;
            } else if (i > j && i < chunk_len) {
              float sum = 0.0f;
              for (int m = j; m < i; ++m) {
                sum = fma(a_mat[i * C + m], w_mat[m * C + j], sum);
              }
              val = -sum;
            }
            w_mat[i * C + j] = val;
            w_out[mat_base + int64_t(i * C + j)] = val;
          }
        }
        """

    static let wyChunkSource = wyChunkSetup + "\n" + wyChunkSolve

    static let prefillVec4Source = """
        const int64_t steps = int64_t(q_shape[1]);
        const int64_t Hk = int64_t(q_shape[2]);
        const int64_t Hv = int64_t(v_shape[2]);
        const int64_t Dv = int64_t(v_shape[3]);
        const int64_t n = int64_t(thread_position_in_grid.z);
        const int64_t b_idx = n / Hv;
        const int64_t hv_idx = n % Hv;
        const int64_t hk_idx = hv_idx / (Hv / Hk);
        const int lane = int(thread_position_in_threadgroup.x);
        const int sg_y = int(thread_position_in_threadgroup.y);
        const int tg_y = int(threads_per_threadgroup.y);
        const int tg_threads = 32 * tg_y;
        const int lin_tid = sg_y * 32 + lane;
        const int64_t dv_idx = int64_t(thread_position_in_grid.y);
        const bool valid_dv = (dv_idx < Dv);

        constexpr int BK = 8;
        threadgroup float4 q_sm[BK * 32];
        threadgroup float4 k_sm[BK * 32];
        threadgroup float4 g_sm[BK * 32];
        threadgroup float beta_sm[BK];

        float4 st_vec = float4(0.0f);
        if (valid_dv) {
          auto si = state_in + (n * Dv + dv_idx) * int64_t(128) + int64_t(lane * 4);
          st_vec = float4(si[0], si[1], si[2], si[3]);
        }

        const int64_t qk_s1 = Hk * int64_t(128);
        const int64_t qk_base = b_idx * steps * qk_s1 + hk_idx * int64_t(128);
        const int64_t g_s1 = Hv * int64_t(128);
        const int64_t g_base = b_idx * steps * g_s1 + hv_idx * int64_t(128);
        const int64_t vy_s1 = Hv * Dv;
        const int64_t vy_base = b_idx * steps * vy_s1 + hv_idx * Dv + dv_idx;
        const int64_t beta_base = b_idx * steps * Hv + hv_idx;

        for (int64_t t_base = 0; t_base < steps; t_base += int64_t(BK)) {
          const int chunk_len = int(min(int64_t(BK), steps - t_base));
          const int total_vecs = chunk_len * 32;
          for (int elem = lin_tid; elem < total_vecs; elem += tg_threads) {
            const int lt = elem >> 5;
            const int v_lane = elem & 31;
            const int64_t gt = t_base + int64_t(lt);
            auto qp = q + qk_base + gt * qk_s1 + int64_t(v_lane * 4);
            auto kp = k + qk_base + gt * qk_s1 + int64_t(v_lane * 4);
            auto gp = g + g_base + gt * g_s1 + int64_t(v_lane * 4);
            q_sm[elem] = float4(float(qp[0]), float(qp[1]), float(qp[2]), float(qp[3]));
            k_sm[elem] = float4(float(kp[0]), float(kp[1]), float(kp[2]), float(kp[3]));
            g_sm[elem] = float4(gp[0], gp[1], gp[2], gp[3]);
          }
          if (lin_tid < chunk_len) {
            beta_sm[lin_tid] = beta[beta_base + (t_base + int64_t(lin_tid)) * Hv];
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);

          if (valid_dv) {
            for (int lt = 0; lt < chunk_len; ++lt) {
              const int off = lt * 32 + lane;
              const float4 st_dec = st_vec * g_sm[off];
              const float4 kv = k_sm[off];
              const float kv_mem = simd_sum(metal::dot(st_dec, kv));
              const int64_t vy_off = vy_base + (t_base + int64_t(lt)) * vy_s1;
              const float delta = (static_cast<float>(v[vy_off]) - kv_mem) * beta_sm[lt];
              st_vec = fma(kv, float4(delta), st_dec);
              const float out_val = simd_sum(metal::dot(st_vec, q_sm[off]));
              if (lane == 0) {
                y[vy_off] = static_cast<InT>(out_val);
              }
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (valid_dv) {
          device float4* so = reinterpret_cast<device float4*>(
            state_out + (n * Dv + dv_idx) * int64_t(128)
          );
          so[lane] = st_vec;
        }
        """
}
