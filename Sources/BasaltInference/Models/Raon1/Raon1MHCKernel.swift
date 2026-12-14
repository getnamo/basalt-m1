import Foundation
import MLX

package enum Raon1MHCKernel {
    private static let supportedDTypes: Set<DType> = [.float32, .float16, .bfloat16]

    private static let routePreKernel: MLXFast.MLXFastKernel = MLXFast.metalKernel(
        name: "raon1_mhc_route_pre",
        inputNames: ["rows", "z_raw", "params"],
        outputNames: ["norm_out", "h_res", "h_post"],
        source: Raon1MHCMetal.routePreSource
    )

    private static let routePreNormKernel: MLXFast.MLXFastKernel = MLXFast.metalKernel(
        name: "raon1_mhc_route_pre_norm",
        inputNames: ["rows", "z_raw", "params", "norm_w"],
        outputNames: ["norm_out", "h_res", "h_post"],
        source: Raon1MHCMetal.routePreNormSource
    )

    private static let combineKernel: MLXFast.MLXFastKernel = MLXFast.metalKernel(
        name: "raon1_mhc_combine",
        inputNames: ["rows", "update", "h_res", "h_post"],
        outputNames: ["out"],
        source: Raon1MHCMetal.combineSource
    )

    package static func routePre(
        rows: MLXArray,
        zRaw: MLXArray,
        params: MLXArray
    ) -> (normInput: MLXArray, hRes: MLXArray, hPost: MLXArray) {
        let dtype = rows.dtype
        precondition(supportedDTypes.contains(dtype), "Unsupported dtype \(dtype) for Raon1MHCKernel")
        let nRows = rows.dim(0)
        let h = rows.dim(2)
        let out = routePreKernel(
            [contiguous(rows), contiguous(zRaw.asType(dtype)), contiguous(params.asType(.float32))],
            template: [
                ("InT", dtype),
                ("H", h),
            ],
            grid: (256, nRows, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[nRows, h], [nRows, 4, 4], [nRows, 4]],
            outputDTypes: [dtype, .float32, .float32]
        )
        return (out[0], out[1], out[2])
    }

    package static func routePreNorm(
        rows: MLXArray,
        zRaw: MLXArray,
        params: MLXArray,
        normWeight: MLXArray
    ) -> (normInput: MLXArray, hRes: MLXArray, hPost: MLXArray) {
        let dtype = rows.dtype
        precondition(supportedDTypes.contains(dtype), "Unsupported dtype \(dtype) for Raon1MHCKernel")
        precondition(supportedDTypes.contains(normWeight.dtype), "Unsupported norm dtype \(normWeight.dtype)")
        let nRows = rows.dim(0)
        let h = rows.dim(2)
        precondition(h <= 4096, "Raon1MHCKernel.routePreNorm supports hiddenSize <= 4096")
        let out = routePreNormKernel(
            [
                contiguous(rows),
                contiguous(zRaw.asType(dtype)),
                contiguous(params.asType(.float32)),
                contiguous(normWeight),
            ],
            template: [
                ("InT", dtype),
                ("H", h),
            ],
            grid: (256, nRows, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[nRows, h], [nRows, 4, 4], [nRows, 4]],
            outputDTypes: [dtype, .float32, .float32]
        )
        return (out[0], out[1], out[2])
    }

    package static func combine(
        rows: MLXArray,
        update: MLXArray,
        hRes: MLXArray,
        hPost: MLXArray
    ) -> MLXArray {
        let dtype = rows.dtype
        precondition(supportedDTypes.contains(dtype), "Unsupported dtype \(dtype) for Raon1MHCKernel")
        let nRows = rows.dim(0)
        let h = rows.dim(2)
        return combineKernel(
            [
                contiguous(rows),
                contiguous(update.asType(dtype)),
                contiguous(hRes.asType(.float32)),
                contiguous(hPost.asType(.float32)),
            ],
            template: [
                ("InT", dtype),
                ("H", h),
            ],
            grid: (h, nRows, 1),
            threadGroup: (min(256, h), 1, 1),
            outputShapes: [[nRows, 4, h]],
            outputDTypes: [dtype]
        )[0]
    }
}

private enum Raon1MHCMetal {
    private static let routeSetupHeader = """
        const uint tid = uint(thread_position_in_threadgroup.x);
        const uint n = uint(thread_position_in_grid.y);
        const uint total = uint(4 * H);
        auto row_ptr = rows + size_t(n) * size_t(total);

        float sq = 0.0f;
        for (uint idx = tid; idx < total; idx += 256) {
          float v = static_cast<float>(row_ptr[idx]);
          sq = fma(v, v, sq);
        }
        sq = simd_sum(sq);

        threadgroup float sg_sums[8];
        threadgroup float sh_pre[4];
        const uint sg_id = tid >> 5;
        const uint lane = tid & 31u;
        if (lane == 0) {
          sg_sums[sg_id] = sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
          float sum_sq = 0.0f;
          for (uint i = 0; i < 8; ++i) {
            sum_sq += sg_sums[i];
          }
          const float inv_rms = rsqrt(sum_sq / float(total) + params[22]);
          auto zp = z_raw + size_t(n) * 17u;

          auto sig_fn = [](float x) -> float {
            return (x >= 0.0f) ? (1.0f / (1.0f + metal::exp(-x))) : (metal::exp(x) / (1.0f + metal::exp(x)));
          };

          const float a_pre = params[0];
          const float a_post = params[5];
          const float post_factor = params[21];
          for (int s = 0; s < 4; ++s) {
            float zp_pre = static_cast<float>(zp[s]) * inv_rms;
            sh_pre[s] = sig_fn(a_pre * zp_pre + params[1 + s]);
            float zp_post = static_cast<float>(zp[4 + s]) * inv_rms;
            h_post[size_t(n) * 4u + uint(s)] = post_factor * sig_fn(a_post * zp_post + params[6 + s]);
          }

          const float a_z = params[10];
          float c_mat[3][3];
          for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
              float zval = static_cast<float>(zp[8 + i * 3 + j]) * inv_rms;
              c_mat[i][j] = a_z * zval + params[11 + i * 3 + j];
            }
          }

          constexpr float inv_s2 = 0.7071067811865475f;
          constexpr float inv_s6 = 0.4082482904638630f;
          constexpr float inv_s12 = 0.2886751345948129f;
          const float h_b[4][3] = {
            {  inv_s2,  inv_s6,  inv_s12 },
            { -inv_s2,  inv_s6,  inv_s12 },
            {  0.0f,   -2.0f * inv_s6,  inv_s12 },
            {  0.0f,    0.0f,   -3.0f * inv_s12 }
          };

          float tmp[4][3];
          for (int i = 0; i < 4; ++i) {
            for (int k = 0; k < 3; ++k) {
              tmp[i][k] = h_b[i][0] * c_mat[0][k] + h_b[i][1] * c_mat[1][k] + h_b[i][2] * c_mat[2][k];
            }
          }

          float e_mat[4][4];
          float rho = 0.0f;
          for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
              float eij = tmp[i][0] * h_b[j][0] + tmp[i][1] * h_b[j][1] + tmp[i][2] * h_b[j][2];
              e_mat[i][j] = eij;
              float chart_ij = (i == j) ? 0.625f : 0.125f;
              rho = metal::max(rho, -eij / chart_ij);
            }
          }

          const float inv_one_plus_rho = 1.0f / (1.0f + rho);
          const float gamma = sig_fn(params[20]);
          const float one_minus_gamma = 1.0f - gamma;
          device float* hr_ptr = h_res + size_t(n) * 16u;
          for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
              float chart_ij = (i == j) ? 0.625f : 0.125f;
              float chart_phi = chart_ij + e_mat[i][j] * inv_one_plus_rho;
              float eye_ij = (i == j) ? 1.0f : 0.0f;
              hr_ptr[i * 4 + j] = one_minus_gamma * eye_ij + gamma * chart_phi;
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float w0 = sh_pre[0];
        const float w1 = sh_pre[1];
        const float w2 = sh_pre[2];
        const float w3 = sh_pre[3];
        device InT* out_ptr = norm_out + size_t(n) * size_t(H);
        """

    static let routePreSource = routeSetupHeader + """
        for (uint d = tid; d < uint(H); d += 256) {
          float acc = w0 * static_cast<float>(row_ptr[d])
                    + w1 * static_cast<float>(row_ptr[size_t(H) + d])
                    + w2 * static_cast<float>(row_ptr[size_t(2 * H) + d])
                    + w3 * static_cast<float>(row_ptr[size_t(3 * H) + d]);
          out_ptr[d] = static_cast<InT>(acc);
        }
        """

    static let routePreNormSource = routeSetupHeader + """
        float local_acc[16];
        float norm_sq = 0.0f;
        uint k = 0;
        for (uint d = tid; d < uint(H); d += 256, ++k) {
          float acc = w0 * static_cast<float>(row_ptr[d])
                    + w1 * static_cast<float>(row_ptr[size_t(H) + d])
                    + w2 * static_cast<float>(row_ptr[size_t(2 * H) + d])
                    + w3 * static_cast<float>(row_ptr[size_t(3 * H) + d]);
          local_acc[k] = acc;
          norm_sq = fma(acc, acc, norm_sq);
        }
        norm_sq = simd_sum(norm_sq);
        if (lane == 0) {
          sg_sums[sg_id] = norm_sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float total_norm_sq = 0.0f;
        for (uint i = 0; i < 8; ++i) {
          total_norm_sq += sg_sums[i];
        }
        const float inv_norm = rsqrt(total_norm_sq / float(H) + params[23]);

        k = 0;
        for (uint d = tid; d < uint(H); d += 256, ++k) {
          float y = local_acc[k] * inv_norm * static_cast<float>(norm_w[d]);
          out_ptr[d] = static_cast<InT>(y);
        }
        """

    static let combineSource = """
        const uint d = uint(thread_position_in_grid.x);
        const uint n = uint(thread_position_in_grid.y);
        if (d >= uint(H)) { return; }

        const size_t base = size_t(n) * size_t(4 * H) + d;
        const float r0 = static_cast<float>(rows[base]);
        const float r1 = static_cast<float>(rows[base + size_t(H)]);
        const float r2 = static_cast<float>(rows[base + size_t(2 * H)]);
        const float r3 = static_cast<float>(rows[base + size_t(3 * H)]);
        const float u = static_cast<float>(update[size_t(n) * size_t(H) + d]);
        auto hr = h_res + size_t(n) * 16u;
        auto hp = h_post + size_t(n) * 4u;

        for (uint s = 0; s < 4; ++s) {
          float acc = hr[s * 4u + 0u] * r0
                    + hr[s * 4u + 1u] * r1
                    + hr[s * 4u + 2u] * r2
                    + hr[s * 4u + 3u] * r3
                    + hp[s] * u;
          out[base + size_t(s) * size_t(H)] = static_cast<InT>(acc);
        }
        """
}
