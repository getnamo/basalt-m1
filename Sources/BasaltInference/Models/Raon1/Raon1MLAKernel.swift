import Foundation
import MLX

package enum Raon1MLAKernel {
    package static let disableEnvKey = "BASALT_DISABLE_RAON1_MLA_KERNEL"
    package static let supportedDTypes: Set<DType> = [.float32, .float16, .bfloat16]
    private static let singlePassKernel = makeSinglePassKernel()
    private static let splitPass1Kernel = makeSplitPass1Kernel()
    private static let splitPass2Kernel = makeSplitPass2Kernel()

    package static var isDisabled: Bool {
        ProcessInfo.processInfo.environment[disableEnvKey] == "1"
    }

    package static func supportsDims(dk: Int, dr: Int) -> Bool {
        dk > 0 && dk <= 512 && dr > 0 && dr <= 128
            && (dk <= 32 || dk.isMultiple(of: 32))
            && (dr <= 32 || dr.isMultiple(of: 32))
    }

    package static func canUseKernel(
        qAbs: MLXArray,
        qExtra: MLXArray,
        latent: MLXArray,
        extra: MLXArray
    ) -> Bool {
        guard !isDisabled,
              Device.defaultDevice() == .gpu,
              supportedDTypes.contains(qAbs.dtype),
              qAbs.dtype == qExtra.dtype,
              qAbs.dtype == latent.dtype,
              qAbs.dtype == extra.dtype,
              qAbs.ndim == 4, qExtra.ndim == 4, latent.ndim == 4, extra.ndim == 4,
              qAbs.dim(2) == 1, qExtra.dim(2) == 1,
              latent.dim(1) == 1, extra.dim(1) == 1
        else {
            return false
        }
        let batch = qAbs.dim(0)
        let heads = qAbs.dim(1)
        let dk = qAbs.dim(3)
        let dr = qExtra.dim(3)
        let kvLen = latent.dim(2)
        return batch > 0 && heads > 0 && kvLen > 0
            && supportsDims(dk: dk, dr: dr)
            && qExtra.shape == [batch, heads, 1, dr]
            && latent.shape == [batch, 1, kvLen, dk]
            && extra.shape == [batch, 1, kvLen, dr]
    }

    package static func run(
        qAbs: MLXArray,
        qExtra: MLXArray,
        latent: MLXArray,
        extra: MLXArray,
        scale: Float
    ) -> MLXArray {
        let batch = qAbs.dim(0)
        let heads = qAbs.dim(1)
        let dk = qAbs.dim(3)
        let dr = qExtra.dim(3)
        let kvLen = latent.dim(2)
        let dtype = qAbs.dtype
        let scaleArr = MLXArray([scale])

        if kvLen <= 512 {
            return singlePassKernel(
                [qAbs, qExtra, latent, extra, scaleArr],
                template: [("InT", dtype), ("Dk", dk), ("Dr", dr)],
                grid: (32, 1, batch * heads),
                threadGroup: (32, 1, 1),
                outputShapes: [[batch, heads, 1, dk]],
                outputDTypes: [dtype]
            )[0]
        }

        let numSplits = min(16, (kvLen + 255) / 256)
        let splitsArr = MLXArray([Int32(numSplits)])
        let pass1 = splitPass1Kernel(
            [qAbs, qExtra, latent, extra, scaleArr, splitsArr],
            template: [("InT", dtype), ("Dk", dk), ("Dr", dr)],
            grid: (32, numSplits, batch * heads),
            threadGroup: (32, 1, 1),
            outputShapes: [[batch * heads, numSplits, dk], [batch * heads, numSplits], [batch * heads, numSplits]],
            outputDTypes: [.float32, .float32, .float32]
        )
        return splitPass2Kernel(
            [pass1[0], pass1[1], pass1[2], splitsArr],
            template: [("InT", dtype), ("Dk", dk)],
            grid: (32, 1, batch * heads),
            threadGroup: (32, 1, 1),
            outputShapes: [[batch, heads, 1, dk]],
            outputDTypes: [dtype]
        )[0]
    }
}

extension Raon1MLAKernel {
    private static func makeSinglePassKernel() -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: "raon1_mla_decode_single",
            inputNames: ["q_abs", "q_extra", "latent", "extra", "scale"],
            outputNames: ["out"],
            source: Raon1MLAMetal.singleSource,
            header: Raon1MLAMetal.header,
            ensureRowContiguous: false
        )
    }

    private static func makeSplitPass1Kernel() -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: "raon1_mla_decode_split_p1",
            inputNames: ["q_abs", "q_extra", "latent", "extra", "scale", "num_splits"],
            outputNames: ["part_out", "part_m", "part_l"],
            source: Raon1MLAMetal.splitPass1Source,
            header: Raon1MLAMetal.header,
            ensureRowContiguous: false
        )
    }

    private static func makeSplitPass2Kernel() -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: "raon1_mla_decode_split_p2",
            inputNames: ["part_out", "part_m", "part_l", "num_splits"],
            outputNames: ["out"],
            source: Raon1MLAMetal.splitPass2Source,
            header: Raon1MLAMetal.header
        )
    }
}

private enum Raon1MLAMetal {
    static let header = """
        static inline float raon1_mla_nan_max(float a, float b) {
          return (isnan(a) || isnan(b)) ? NAN : max(a, b);
        }
        """

    static let strideSetup = """
        const int64_t H = int64_t(q_abs_shape[1]);
        const int64_t K = int64_t(latent_shape[2]);
        const int64_t n = int64_t(thread_position_in_grid.z);
        const int64_t b = n / H;
        const int64_t h = n % H;
        const int lane = int(thread_index_in_simdgroup);
        constexpr int N_L = (Dk + 31) / 32;
        constexpr int N_R = (Dr + 31) / 32;
        constexpr float kLog2E = 1.4426950408889634f;

        const int64_t q_l_base = b * q_abs_strides[0] + h * q_abs_strides[1];
        const int64_t q_l_s3 = q_abs_strides[3];
        const int64_t q_r_base = b * q_extra_strides[0] + h * q_extra_strides[1];
        const int64_t q_r_s3 = q_extra_strides[3];
        const int64_t k_l_b_base = b * latent_strides[0];
        const int64_t k_l_s2 = latent_strides[2];
        const int64_t k_l_s3 = latent_strides[3];
        const int64_t k_r_b_base = b * extra_strides[0];
        const int64_t k_r_s2 = extra_strides[2];
        const int64_t k_r_s3 = extra_strides[3];
        """

    static let loadQueriesAndLoop = """
        float q_l[N_L];
        for (int i = 0; i < N_L; ++i) {
          const int idx = lane + i * 32;
          q_l[i] = idx < Dk ? float(q_abs[q_l_base + int64_t(idx) * q_l_s3]) : 0.0f;
        }
        float q_r[N_R];
        for (int i = 0; i < N_R; ++i) {
          const int idx = lane + i * 32;
          q_r[i] = idx < Dr ? float(q_extra[q_r_base + int64_t(idx) * q_r_s3]) : 0.0f;
        }

        float acc[N_L];
        for (int i = 0; i < N_L; ++i) { acc[i] = 0.0f; }
        float m_val = -INFINITY;
        float l_sum = 0.0f;
        const float sc = scale[0];

        for (int64_t t = k_start; t < k_end; ++t) {
          const int64_t kl_row = k_l_b_base + t * k_l_s2;
          const int64_t kr_row = k_r_b_base + t * k_r_s2;
          float s = 0.0f;
          float lv[N_L];
          for (int i = 0; i < N_L; ++i) {
            const int idx = lane + i * 32;
            lv[i] = idx < Dk ? float(latent[kl_row + int64_t(idx) * k_l_s3]) : 0.0f;
            s = fma(q_l[i], lv[i], s);
          }
          for (int i = 0; i < N_R; ++i) {
            const int idx = lane + i * 32;
            if (idx < Dr) {
              s = fma(q_r[i], float(extra[kr_row + int64_t(idx) * k_r_s3]), s);
            }
          }
          const float score = simd_sum(s) * sc;
          const float m_new = raon1_mla_nan_max(m_val, score);
          const bool bad = isnan(m_new);
          const bool active = bad || (m_new != -INFINITY);
          const float alpha = bad ? NAN : ((m_val != -INFINITY && active) ? exp2((m_val - m_new) * kLog2E) : 0.0f);
          const float beta = bad ? NAN : ((active && score != -INFINITY) ? exp2((score - m_new) * kLog2E) : 0.0f);
          l_sum = fma(l_sum, alpha, beta);
          for (int i = 0; i < N_L; ++i) {
            acc[i] = fma(acc[i], alpha, beta * lv[i]);
          }
          m_val = m_new;
        }
        """

    static let singleSource = strideSetup + """
        const int64_t k_start = 0;
        const int64_t k_end = K;
        """ + loadQueriesAndLoop + """
        auto out_ptr = out + n * int64_t(Dk);
        const float inv_l = (isnan(l_sum) || isnan(m_val)) ? NAN : ((l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f);
        for (int i = 0; i < N_L; ++i) {
          const int idx = lane + i * 32;
          if (idx < Dk) { out_ptr[idx] = static_cast<InT>(acc[i] * inv_l); }
        }
        """

    static let splitPass1Source = strideSetup + """
        const int64_t splits = int64_t(num_splits[0]);
        const int64_t split_idx = int64_t(thread_position_in_grid.y);
        const int64_t chunk = (K + splits - 1) / splits;
        const int64_t k_start = min(split_idx * chunk, K);
        const int64_t k_end = min(k_start + chunk, K);
        const int64_t slot = n * splits + split_idx;
        auto p_out = part_out + slot * int64_t(Dk);

        if (k_start >= k_end) {
          if (lane == 0) {
            part_m[slot] = -INFINITY;
            part_l[slot] = 0.0f;
          }
          for (int i = 0; i < N_L; ++i) {
            const int idx = lane + i * 32;
            if (idx < Dk) { p_out[idx] = 0.0f; }
          }
          return;
        }
        """ + loadQueriesAndLoop + """
        if (lane == 0) {
          part_m[slot] = m_val;
          part_l[slot] = l_sum;
        }
        for (int i = 0; i < N_L; ++i) {
          const int idx = lane + i * 32;
          if (idx < Dk) { p_out[idx] = acc[i]; }
        }
        """

    static let splitPass2Source = """
        const int64_t splits = int64_t(num_splits[0]);
        const int64_t n = int64_t(thread_position_in_grid.z);
        const int lane = int(thread_index_in_simdgroup);
        constexpr int N_L = (Dk + 31) / 32;
        constexpr float kLog2E = 1.4426950408889634f;
        const int64_t base = n * splits;

        float m_global = -INFINITY;
        for (int64_t p = 0; p < splits; ++p) {
          const float lp = part_l[base + p];
          const float mp = part_m[base + p];
          if (isnan(lp) || isnan(mp) || lp > 0.0f) {
            m_global = raon1_mla_nan_max(m_global, mp);
          }
        }

        const bool bad = isnan(m_global);
        float acc[N_L];
        for (int i = 0; i < N_L; ++i) { acc[i] = 0.0f; }
        float l_total = 0.0f;

        for (int64_t p = 0; p < splits; ++p) {
          const float lp = part_l[base + p];
          const float mp = part_m[base + p];
          if (bad || lp > 0.0f) {
            const float w = bad ? NAN : ((mp != -INFINITY && m_global != -INFINITY) ? exp2((mp - m_global) * kLog2E) : 0.0f);
            l_total = fma(lp, w, l_total);
            auto p_ptr = part_out + (base + p) * int64_t(Dk);
            for (int i = 0; i < N_L; ++i) {
              const int idx = lane + i * 32;
              if (idx < Dk) { acc[i] = fma(w, p_ptr[idx], acc[i]); }
            }
          }
        }

        auto out_ptr = out + n * int64_t(Dk);
        const float inv_l = (bad || isnan(l_total)) ? NAN : ((l_total > 0.0f) ? (1.0f / l_total) : 0.0f);
        for (int i = 0; i < N_L; ++i) {
          const int idx = lane + i * 32;
          if (idx < Dk) { out_ptr[idx] = static_cast<InT>(acc[i] * inv_l); }
        }
        """
}
