import Foundation
import MLX

package struct Raon1RDADecodePreArgs {
    package let qkvg: MLXArray
    package let prevConv: MLXArray
    package let convWeight: MLXArray
    package let bwfa: MLXArray
    package let fbOut: MLXArray
    package let dtBias: MLXArray
    package let aExp: MLXArray
    package let params: MLXArray
    package let numHeads: Int
    package let updateDType: DType
    package let bounded: Bool
}

package struct Raon1RDADecodePreSeparateArgs {
    package let qIn: MLXArray
    package let kIn: MLXArray
    package let vIn: MLXArray
    package let prevConv: MLXArray
    package let convWeight: MLXArray
    package let betaIn: MLXArray
    package let deltaIn: MLXArray
    package let fbOut: MLXArray
    package let dtBias: MLXArray
    package let aExp: MLXArray
    package let params: MLXArray
    package let numHeads: Int
    package let updateDType: DType
    package let bounded: Bool
}

package enum Raon1RDADecodePreKernel {
    package static let supportedDTypes: Set<DType> = [.float32, .float16, .bfloat16]

    private static let kernel: MLXFast.MLXFastKernel = MLXFast.metalKernel(
        name: "raon1_rda_pre_decode1",
        inputNames: ["qkvg", "prev_conv", "conv_w", "bwfa", "fb_out", "dt_bias", "a_exp", "params"],
        outputNames: ["next_conv", "q_out", "k_out", "v_out", "g_out", "beta_out"],
        source: packedKernelSource
    )

    private static let separateKernel: MLXFast.MLXFastKernel = MLXFast.metalKernel(
        name: "raon1_rda_pre_decode1_sep",
        inputNames: [
            "q_in", "k_in", "v_in", "prev_conv", "conv_w",
            "beta_in", "delta_in", "fb_out", "dt_bias", "a_exp", "params",
        ],
        outputNames: ["next_conv", "q_out", "k_out", "v_out", "g_out", "beta_out"],
        source: separateKernelSource
    )

    package static func run(
        _ args: Raon1RDADecodePreArgs
    ) -> (convState: MLXArray, q: MLXArray, k: MLXArray, v: MLXArray, g: MLXArray, beta: MLXArray) {
        let inDType = args.qkvg.dtype
        let batch = args.qkvg.dim(0)
        let bwfStride = args.bwfa.dim(-1)
        let channels = 3 * args.numHeads * 128
        let out = kernel(
            [
                contiguous(args.qkvg),
                contiguous(args.prevConv.asType(inDType)),
                contiguous(args.convWeight.asType(.float32)),
                contiguous(args.bwfa.asType(inDType)),
                contiguous(args.fbOut.asType(inDType)),
                contiguous(args.dtBias.asType(.float32)),
                contiguous(args.aExp.asType(.float32)),
                contiguous(args.params.asType(.float32)),
            ],
            template: [
                ("InT", inDType),
                ("OutT", args.updateDType),
                ("H", args.numHeads),
                ("BwfStride", bwfStride),
                ("Bounded", args.bounded ? 1 : 0),
            ],
            grid: (128, args.numHeads, batch),
            threadGroup: (128, 1, 1),
            outputShapes: outputShapes(batch: batch, numHeads: args.numHeads, channels: channels),
            outputDTypes: [inDType, args.updateDType, args.updateDType, args.updateDType, .float32, args.updateDType]
        )
        return (out[0], out[1], out[2], out[3], out[4], out[5])
    }

    package static func runSeparate(
        _ args: Raon1RDADecodePreSeparateArgs
    ) -> (convState: MLXArray, q: MLXArray, k: MLXArray, v: MLXArray, g: MLXArray, beta: MLXArray) {
        let inDType = args.qIn.dtype
        let batch = args.qIn.dim(0)
        let channels = 3 * args.numHeads * 128
        let out = separateKernel(
            [
                contiguous(args.qIn),
                contiguous(args.kIn.asType(inDType)),
                contiguous(args.vIn.asType(inDType)),
                contiguous(args.prevConv.asType(inDType)),
                contiguous(args.convWeight.asType(.float32)),
                contiguous(args.betaIn.asType(inDType)),
                contiguous(args.deltaIn.asType(inDType)),
                contiguous(args.fbOut.asType(inDType)),
                contiguous(args.dtBias.asType(.float32)),
                contiguous(args.aExp.asType(.float32)),
                contiguous(args.params.asType(.float32)),
            ],
            template: [
                ("InT", inDType),
                ("OutT", args.updateDType),
                ("H", args.numHeads),
                ("Bounded", args.bounded ? 1 : 0),
            ],
            grid: (128, args.numHeads, batch),
            threadGroup: (128, 1, 1),
            outputShapes: outputShapes(batch: batch, numHeads: args.numHeads, channels: channels),
            outputDTypes: [inDType, args.updateDType, args.updateDType, args.updateDType, .float32, args.updateDType]
        )
        return (out[0], out[1], out[2], out[3], out[4], out[5])
    }

    private static func outputShapes(batch: Int, numHeads: Int, channels: Int) -> [[Int]] {
        [
            [batch, 3, channels],
            [batch, 1, numHeads, 128],
            [batch, 1, numHeads, 128],
            [batch, 1, numHeads, 128],
            [batch, 1, numHeads, 128],
            [batch, 1, numHeads],
        ]
    }

    private static let setupHeaderSource = """
        const uint d = uint(thread_position_in_grid.x);
        const uint h = uint(thread_position_in_grid.y);
        const uint b = uint(thread_position_in_grid.z);
        const uint P = uint(H) * 128u;
        const uint C3 = 3u * P;

        const uint c_q = h * 128u + d;
        const uint c_k = P + c_q;
        const uint c_v = 2u * P + c_q;

        auto sig = [](float z) -> float {
          return (z >= 0.0f) ? (1.0f / (1.0f + metal::exp(-z))) : (metal::exp(z) / (1.0f + metal::exp(z)));
        };
        auto sp = [](float z) -> float {
          return (z > 0.0f) ? (z + metal::log(1.0f + metal::exp(-z))) : metal::log(1.0f + metal::exp(z));
        };
        """

    private static let convAndNormSource = """
        auto pc_b = prev_conv + size_t(b) * 3u * size_t(C3);
        device InT* nc_b = next_conv + size_t(b) * 3u * size_t(C3);

        auto conv_silu = [&](uint c, InT raw_val) -> float {
          const float t0 = static_cast<float>(pc_b[c]);
          const InT it1 = pc_b[size_t(C3) + c];
          const InT it2 = pc_b[2u * size_t(C3) + c];
          nc_b[c] = it1;
          nc_b[size_t(C3) + c] = it2;
          nc_b[2u * size_t(C3) + c] = raw_val;
          auto cw = conv_w + size_t(c) * 4u;
          const float acc = cw[0] * t0
                          + cw[1] * static_cast<float>(it1)
                          + cw[2] * static_cast<float>(it2)
                          + cw[3] * static_cast<float>(raw_val);
          const InT y = static_cast<InT>(acc * sig(acc));
          return static_cast<float>(y);
        };

        const float q_c = conv_silu(c_q, raw_q);
        const float k_c = conv_silu(c_k, raw_k);
        const float v_c = conv_silu(c_v, raw_v);

        const float q_sg_val = simd_sum(q_c * q_c);
        const float k_sg_val = simd_sum(k_c * k_c);
        threadgroup float q_sg[4];
        threadgroup float k_sg[4];
        const uint sg_id = d >> 5;
        const uint lane = d & 31u;
        if (lane == 0u) {
          q_sg[sg_id] = q_sg_val;
          k_sg[sg_id] = k_sg_val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float q_tot = q_sg[0] + q_sg[1] + q_sg[2] + q_sg[3];
        const float k_tot = k_sg[0] + k_sg[1] + k_sg[2] + k_sg[3];
        const size_t out_off = size_t(b) * size_t(P) + size_t(c_q);
        q_out[out_off] = static_cast<OutT>((q_c / metal::max(metal::sqrt(q_tot), 1e-6f)) * params[6]);
        k_out[out_off] = static_cast<OutT>(k_c / metal::max(metal::sqrt(k_tot), 1e-6f));
        """

    private static let tailSource = """
        const float ratio = metal::exp(-sp(-beta_raw - delta_val) + sp(-beta_raw));
        v_out[out_off] = static_cast<OutT>(v_c * ratio);
        if (d == 0u) {
          beta_out[size_t(b) * size_t(H) + h] = static_cast<OutT>(sig(beta_raw));
        }

        const float fb_val = static_cast<float>(fb_out[out_off]) * params[5];
        const float decay = (fb_val + dt_bias[c_q]) * a_exp[h];
        const float g_val = (Bounded != 0)
            ? metal::exp(params[7] * sig(decay))
            : metal::exp(-sp(decay));
        g_out[out_off] = g_val;
        """

    private static let packedKernelSource = setupHeaderSource + """
        auto qkvg_b = qkvg + size_t(b) * size_t(4u * P);
        const InT raw_q = static_cast<InT>(static_cast<float>(qkvg_b[c_q]) * params[0]);
        const InT raw_k = static_cast<InT>(static_cast<float>(qkvg_b[c_k]) * params[1]);
        const InT raw_v = static_cast<InT>(static_cast<float>(qkvg_b[c_v]) * params[2]);
        """ + convAndNormSource + """
        auto bwfa_b = bwfa + size_t(b) * size_t(BwfStride);
        const float beta_raw = static_cast<float>(bwfa_b[h]) * params[3];
        const float delta_val = static_cast<float>(bwfa_b[uint(H) + h]) * params[4];
        """ + tailSource

    private static let separateKernelSource = setupHeaderSource + """
        const size_t p_off = size_t(b) * size_t(P) + size_t(c_q);
        const InT raw_q = static_cast<InT>(static_cast<float>(q_in[p_off]) * params[0]);
        const InT raw_k = static_cast<InT>(static_cast<float>(k_in[p_off]) * params[1]);
        const InT raw_v = static_cast<InT>(static_cast<float>(v_in[p_off]) * params[2]);
        """ + convAndNormSource + """
        const size_t h_off = size_t(b) * size_t(H) + h;
        const float beta_raw = static_cast<float>(beta_in[h_off]) * params[3];
        const float delta_val = static_cast<float>(delta_in[h_off]) * params[4];
        """ + tailSource
}
