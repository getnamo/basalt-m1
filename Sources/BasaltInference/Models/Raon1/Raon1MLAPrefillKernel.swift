import Foundation
import MLX
import MLXLMCommon

package struct Raon1MLAPrefillInputs {
    package let qAbs: MLXArray
    package let qExtra: MLXArray
    package let latent: MLXArray
    package let extra: MLXArray
    package let scale: Float
    package let mask: MLXFast.ScaledDotProductAttentionMaskMode
    package var forceCausalWithArrayMask: Bool

    package init(
        qAbs: MLXArray,
        qExtra: MLXArray,
        latent: MLXArray,
        extra: MLXArray,
        scale: Float,
        mask: MLXFast.ScaledDotProductAttentionMaskMode = .none
    ) {
        self.qAbs = qAbs
        self.qExtra = qExtra
        self.latent = latent
        self.extra = extra
        self.scale = scale
        self.mask = mask
        self.forceCausalWithArrayMask = false
    }

    package func forcingCausalWithArrayMask(_ enabled: Bool) -> Self {
        var copy = self
        copy.forceCausalWithArrayMask = enabled
        return copy
    }
}

extension Raon1MLAKernel {
    private static let prefillBlockQ = 4
    private static let prefillKernel = MLXFast.metalKernel(
        name: "raon1_mla_prefill",
        inputNames: ["q_abs", "q_extra", "latent", "extra", "mask", "scale_arr", "shapes"],
        outputNames: ["out"],
        source: Raon1MLAPrefillMetal.source,
        header: Raon1MLAPrefillMetal.header,
        ensureRowContiguous: false
    )

    package static func canUsePrefillKernel(
        qShape: [Int],
        qExtraShape: [Int],
        latentShape: [Int],
        extraShape: [Int],
        dtype: DType,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> Bool {
        guard !isDisabled,
              Device.defaultDevice() == .gpu,
              supportedDTypes.contains(dtype),
              qShape.count == 4, qExtraShape.count == 4, latentShape.count == 4, extraShape.count == 4,
              latentShape[1] == 1, extraShape[1] == 1
        else {
            return false
        }
        let batch = qShape[0]
        let heads = qShape[1]
        let qLen = qShape[2]
        let dk = latentShape[3]
        let dr = qExtraShape[3]
        let kvLen = latentShape[2]
        guard batch > 0, heads > 0, qLen > 0, kvLen > 0,
              supportsDims(dk: dk, dr: dr),
              qExtraShape == [batch, heads, qLen, dr],
              latentShape == [batch, 1, kvLen, dk],
              extraShape == [batch, 1, kvLen, dr]
        else {
            return false
        }
        return resolvePrefillMask(
            mask,
            targetShape: [batch, heads, qLen, kvLen],
            forceCausalWithArrayMask: false
        ) != nil
    }

    package static func runPrefill(_ args: Raon1MLAPrefillInputs) -> MLXArray? {
        let (qAbs, qExtra, latent, extra) = (args.qAbs, args.qExtra, args.latent, args.extra)
        guard !isDisabled,
              Device.defaultDevice() == .gpu,
              supportedDTypes.contains(qAbs.dtype),
              qAbs.dtype == qExtra.dtype,
              qAbs.dtype == latent.dtype,
              qAbs.dtype == extra.dtype,
              qAbs.ndim == 4, qExtra.ndim == 4, latent.ndim == 4, extra.ndim == 4,
              latent.dim(1) == 1, extra.dim(1) == 1
        else {
            return nil
        }
        let (batch, heads, qLen, dk) = (qAbs.dim(0), qAbs.dim(1), qAbs.dim(2), qAbs.dim(3))
        let (dr, kvLen) = (qExtra.dim(3), latent.dim(2))
        guard batch > 0, heads > 0, qLen > 0, kvLen > 0,
              supportsDims(dk: dk, dr: dr),
              qExtra.shape == [batch, heads, qLen, dr],
              latent.shape == [batch, 1, kvLen, dk],
              extra.shape == [batch, 1, kvLen, dr]
        else {
            return nil
        }
        guard let resolved = resolvePrefillMask(
            args.mask,
            targetShape: [batch, heads, qLen, kvLen],
            forceCausalWithArrayMask: args.forceCausalWithArrayMask
        ) else {
            return nil
        }
        let nqBlocks = (qLen + prefillBlockQ - 1) / prefillBlockQ
        let shapes = MLXArray([
            Int32(batch), Int32(heads), Int32(qLen), Int32(kvLen), Int32(nqBlocks),
        ])
        let bk = qAbs.dtype == .float32 ? 4 : 8
        let template: [(String, any KernelTemplateArg)] = [
            ("InT", qAbs.dtype),
            ("MaskT", resolved.hasMask ? resolved.array.dtype : .float32),
            ("Dk", dk),
            ("Dr", dr),
            ("BK", bk),
            ("DO_CAUSAL", resolved.doCausal),
            ("HAS_MASK", resolved.hasMask),
            ("BOOL_MASK", resolved.boolMask),
        ]
        return prefillKernel(
            [qAbs, qExtra, latent, extra, resolved.array, MLXArray([args.scale]), shapes],
            template: template,
            grid: (128, nqBlocks, batch * heads),
            threadGroup: (128, 1, 1),
            outputShapes: [[batch, heads, qLen, dk]],
            outputDTypes: [qAbs.dtype]
        )[0]
    }
}

extension Raon1MLAKernel {
    private struct ResolvedPrefillMask {
        let doCausal: Bool
        let hasMask: Bool
        let boolMask: Bool
        let array: MLXArray
    }

    private static func resolvePrefillMask(
        _ mask: MLXFast.ScaledDotProductAttentionMaskMode,
        targetShape: [Int],
        forceCausalWithArrayMask: Bool
    ) -> ResolvedPrefillMask? {
        switch mask {
        case .none:
            return ResolvedPrefillMask(
                doCausal: false,
                hasMask: false,
                boolMask: false,
                array: MLXArray.zeros([1, 1, 1, 1], dtype: .float32)
            )
        case .causal:
            return ResolvedPrefillMask(
                doCausal: true,
                hasMask: false,
                boolMask: false,
                array: MLXArray.zeros([1, 1, 1, 1], dtype: .float32)
            )
        case .array(let arr):
            return resolveArrayMask(arr, targetShape: targetShape, doCausal: forceCausalWithArrayMask)
        case .arrays(let list):
            if list.isEmpty {
                return ResolvedPrefillMask(
                    doCausal: forceCausalWithArrayMask,
                    hasMask: false,
                    boolMask: false,
                    array: MLXArray.zeros([1, 1, 1, 1], dtype: .float32)
                )
            }
            guard list.count == 1 else { return nil }
            return resolveArrayMask(list[0], targetShape: targetShape, doCausal: forceCausalWithArrayMask)
        }
    }

    private static func resolveArrayMask(
        _ arr: MLXArray,
        targetShape: [Int],
        doCausal: Bool
    ) -> ResolvedPrefillMask? {
        let boolMask: Bool
        switch arr.dtype {
        case .bool:
            boolMask = true
        case .float32, .float16, .bfloat16:
            boolMask = false
        default:
            return nil
        }
        guard arr.ndim <= 4 else { return nil }
        let padded = arr.ndim < 4
            ? arr.reshaped([Int](repeating: 1, count: 4 - arr.ndim) + arr.shape)
            : arr
        guard zip(padded.shape, targetShape).allSatisfy({ $0 == 1 || $0 == $1 }) else {
            return nil
        }
        let resolvedArray = targetShape.contains(0)
            ? MLXArray.zeros([1, 1, 1, 1], dtype: arr.dtype)
            : MLX.broadcast(padded, to: targetShape)
        return ResolvedPrefillMask(
            doCausal: doCausal,
            hasMask: true,
            boolMask: boolMask,
            array: resolvedArray
        )
    }
}

private enum Raon1MLAPrefillMetal {
    static let header = """
        static inline float raon1_mla_p_nan_max(float a, float b) {
          return (isnan(a) || isnan(b)) ? NAN : max(a, b);
        }

        static inline float raon1_mla_p_apply_mask(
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
        """

    static let prologue = """
        constexpr int BQ = 4;
        constexpr int N_L = (Dk + 31) / 32;
        constexpr int N_R = (Dr + 31) / 32;
        constexpr int TOTAL_KL = BK * Dk;
        constexpr int TOTAL_KR = BK * Dr;
        constexpr float kLog2E = 1.4426950408889634f;

        const int B = shapes[0];
        const int H = shapes[1];
        const int N_q = shapes[2];
        const int N_k = shapes[3];
        const int NQ = shapes[4];
        const int BH = B * H;

        const int tg_q = int(threadgroup_position_in_grid.y);
        const int bh = int(threadgroup_position_in_grid.z);
        if (tg_q >= NQ || bh >= BH) { return; }

        const int sg = int(simdgroup_index_in_threadgroup);
        const int lane = int(thread_index_in_simdgroup);
        const int lin_tid = int(thread_index_in_threadgroup);
        const int b = bh / H;
        const int h = bh % H;
        const int q_row = tg_q * BQ + sg;
        const bool valid_q = (q_row < N_q);

        const int64_t q_l_row = valid_q
            ? (int64_t(b) * q_abs_strides[0] + int64_t(h) * q_abs_strides[1] + int64_t(q_row) * q_abs_strides[2])
            : 0;
        const int64_t q_l_s3 = q_abs_strides[3];
        const int64_t q_r_row = valid_q
            ? (int64_t(b) * q_extra_strides[0] + int64_t(h) * q_extra_strides[1] + int64_t(q_row) * q_extra_strides[2])
            : 0;
        const int64_t q_r_s3 = q_extra_strides[3];

        float q_l[N_L];
        for (int i = 0; i < N_L; ++i) {
          const int idx = lane + i * 32;
          q_l[i] = (valid_q && idx < Dk) ? float(q_abs[q_l_row + int64_t(idx) * q_l_s3]) : 0.0f;
        }
        float q_r[N_R];
        for (int i = 0; i < N_R; ++i) {
          const int idx = lane + i * 32;
          q_r[i] = (valid_q && idx < Dr) ? float(q_extra[q_r_row + int64_t(idx) * q_r_s3]) : 0.0f;
        }

        threadgroup InT k_l_smem[TOTAL_KL];
        threadgroup InT k_r_smem[TOTAL_KR];

        const int64_t k_l_base = int64_t(b) * latent_strides[0];
        const int64_t k_l_s2 = latent_strides[2];
        const int64_t k_l_s3 = latent_strides[3];
        const int64_t k_r_base = int64_t(b) * extra_strides[0];
        const int64_t k_r_s2 = extra_strides[2];
        const int64_t k_r_s3 = extra_strides[3];
        const int64_t mask_row_base = (HAS_MASK && valid_q)
            ? (int64_t(b) * mask_strides[0] + int64_t(h) * mask_strides[1] + int64_t(q_row) * mask_strides[2])
            : 0;
        const int64_t mask_s3 = HAS_MASK ? mask_strides[3] : 0;

        const float sc = scale_arr[0];
        const int q_offset = max(0, N_k - N_q);
        const int tg_q_end = min(N_q - 1, tg_q * BQ + BQ - 1);
        const int tg_k_limit = DO_CAUSAL ? min(N_k, q_offset + tg_q_end + 1) : N_k;
        const int k_limit = DO_CAUSAL ? (q_offset + q_row) : (N_k - 1);

        float acc[N_L];
        for (int i = 0; i < N_L; ++i) { acc[i] = 0.0f; }
        float m_run = -INFINITY;
        float l_run = 0.0f;
        """

    static let loopAndEpilogue = """
        for (int k_base = 0; k_base < tg_k_limit; k_base += BK) {
          for (int elem = lin_tid; elem < TOTAL_KL; elem += 128) {
            const int kr = elem / Dk;
            const int d = elem - kr * Dk;
            const int k_idx = k_base + kr;
            if (k_idx < N_k) {
              k_l_smem[elem] = latent[k_l_base + int64_t(k_idx) * k_l_s2 + int64_t(d) * k_l_s3];
            } else {
              k_l_smem[elem] = static_cast<InT>(0.0f);
            }
          }
          for (int elem = lin_tid; elem < TOTAL_KR; elem += 128) {
            const int kr = elem / Dr;
            const int d = elem - kr * Dr;
            const int k_idx = k_base + kr;
            if (k_idx < N_k) {
              k_r_smem[elem] = extra[k_r_base + int64_t(k_idx) * k_r_s2 + int64_t(d) * k_r_s3];
            } else {
              k_r_smem[elem] = static_cast<InT>(0.0f);
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);

          float tile_s[BK];
          float tile_max = -INFINITY;
          for (int kr = 0; kr < BK; ++kr) {
            const int k_col = k_base + kr;
            const bool valid_col = valid_q && (k_col < N_k) && (!DO_CAUSAL || (k_col <= k_limit));
            float s = 0.0f;
            const threadgroup InT* kl_row = k_l_smem + kr * Dk;
            const threadgroup InT* kr_row = k_r_smem + kr * Dr;
            for (int i = 0; i < N_L; ++i) {
              const int idx = lane + i * 32;
              if (idx < Dk) { s = fma(q_l[i], float(kl_row[idx]), s); }
            }
            for (int i = 0; i < N_R; ++i) {
              const int idx = lane + i * 32;
              if (idx < Dr) { s = fma(q_r[i], float(kr_row[idx]), s); }
            }
            const float dot_val = simd_sum(s) * sc;
            float mv = 0.0f;
            if (HAS_MASK && valid_col) {
              mv = float(mask[mask_row_base + int64_t(k_col) * mask_s3]);
            }
            const float score = raon1_mla_p_apply_mask(dot_val, mv, valid_col, HAS_MASK, BOOL_MASK);
            tile_s[kr] = score;
            tile_max = raon1_mla_p_nan_max(tile_max, score);
          }

          const float m_new = raon1_mla_p_nan_max(m_run, tile_max);
          const bool bad_row = isnan(m_new);
          const bool active_row = bad_row || (m_new != -INFINITY);
          const float alpha = bad_row ? NAN : ((m_run != -INFINITY && active_row) ? exp2((m_run - m_new) * kLog2E) : 0.0f);
          for (int i = 0; i < N_L; ++i) {
            acc[i] *= alpha;
          }
          float tile_sum = 0.0f;
          for (int kr = 0; kr < BK; ++kr) {
            const float sc_k = tile_s[kr];
            const float p = bad_row ? NAN : ((active_row && sc_k != -INFINITY) ? exp2((sc_k - m_new) * kLog2E) : 0.0f);
            tile_sum += p;
            if (bad_row || p != 0.0f) {
              const threadgroup InT* kl_row = k_l_smem + kr * Dk;
              for (int i = 0; i < N_L; ++i) {
                const int idx = lane + i * 32;
                if (idx < Dk) { acc[i] = fma(p, float(kl_row[idx]), acc[i]); }
              }
            }
          }
          l_run = fma(l_run, alpha, tile_sum);
          m_run = m_new;
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (valid_q) {
          const float inv_l = (isnan(l_run) || isnan(m_run)) ? NAN : ((l_run > 0.0f) ? (1.0f / l_run) : 0.0f);
          const int64_t o_base = (int64_t(bh) * int64_t(N_q) + int64_t(q_row)) * int64_t(Dk);
          for (int i = 0; i < N_L; ++i) {
            const int idx = lane + i * 32;
            if (idx < Dk) { out[o_base + int64_t(idx)] = static_cast<InT>(acc[i] * inv_l); }
          }
        }
        """

    static let source = prologue + "\n" + loopAndEpilogue
}
