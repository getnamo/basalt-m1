import Foundation
import MLX

enum Qwen4FusedOps {
    private static let supported: Set<DType> = [.float32, .float16, .bfloat16]

    static func rmsNormGPU(
        _ x: MLXArray,
        weight: MLXArray,
        groupSize: Int?,
        eps: Float
    ) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              supported.contains(x.dtype),
              supported.contains(weight.dtype),
              x.ndim >= 1,
              x.size > 0
        else { return nil }
        let lastDim = x.dim(-1)
        let groupWidth = groupSize ?? lastDim
        guard groupWidth > 0, lastDim % groupWidth == 0, weight.ndim == 1, weight.dim(0) == lastDim else {
            return nil
        }
        let groups = lastDim / groupWidth
        let totalGroups = (x.size / lastDim) * groups
        guard totalGroups > 0 else { return nil }
        let tgSize = groupWidth <= 256 ? 32 : 128
        let params = MLXArray([Int32(totalGroups), Int32(groups), Int32(groupWidth)])
        let epsBuf = MLXArray([eps])
        let out = qwen4RMSNormKernel(
            [x.reshaped(totalGroups, groupWidth), weight.reshaped(lastDim), params, epsBuf],
            template: [("T", x.dtype), ("TW", weight.dtype), ("TG", tgSize)],
            grid: (tgSize, totalGroups, 1),
            threadGroup: (tgSize, 1, 1),
            outputShapes: [[totalGroups, groupWidth]],
            outputDTypes: [x.dtype]
        )[0]
        return out.reshaped(x.shape)
    }

    static func rmsNormGatedGPU(
        _ x: MLXArray,
        gate: MLXArray,
        weight: MLXArray,
        eps: Float,
        useSigmoid: Bool
    ) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              supported.contains(x.dtype),
              supported.contains(gate.dtype),
              supported.contains(weight.dtype),
              x.ndim >= 1,
              x.shape == gate.shape,
              x.size > 0
        else { return nil }
        let d = x.dim(-1)
        guard d > 0, weight.ndim == 1, weight.dim(0) == d else { return nil }
        let rows = x.size / d
        guard rows > 0 else { return nil }
        let tgSize = d <= 256 ? 32 : 128
        let params = MLXArray([Int32(rows), Int32(d)])
        let epsBuf = MLXArray([eps])
        let out = qwen4RMSNormGatedKernel(
            [x.reshaped(rows, d), gate.reshaped(rows, d), weight.reshaped(d), params, epsBuf],
            template: [("T", x.dtype), ("TGATE", gate.dtype), ("TW", weight.dtype), ("TG", tgSize), ("USE_SIGMOID", useSigmoid)],
            grid: (tgSize, rows, 1),
            threadGroup: (tgSize, 1, 1),
            outputShapes: [[rows, d]],
            outputDTypes: [x.dtype]
        )[0]
        return out.reshaped(x.shape)
    }

    static func hcMixReduceGPU(upRaw: MLXArray, normed: MLXArray, hcCount: Int, hiddenSize: Int) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              supported.contains(upRaw.dtype),
              upRaw.dtype == normed.dtype,
              upRaw.shape == normed.shape,
              upRaw.ndim >= 2,
              upRaw.size > 0,
              hcCount > 0,
              hiddenSize > 0,
              upRaw.dim(-1) == hcCount * hiddenSize
        else { return nil }
        let rows = upRaw.size / (hcCount * hiddenSize)
        guard rows > 0 else { return nil }
        let cols = hiddenSize
        let tgX = min(cols, 256)
        let gridX = ((cols + tgX - 1) / tgX) * tgX
        let params = MLXArray([Int32(rows), Int32(hcCount), Int32(cols)])
        let out = qwen4HCMixReduceKernel(
            [upRaw.reshaped(rows, hcCount * cols), normed.reshaped(rows, hcCount * cols), params],
            template: [("T", upRaw.dtype)],
            grid: (gridX, rows, 1),
            threadGroup: (tgX, 1, 1),
            outputShapes: [[rows, cols]],
            outputDTypes: [upRaw.dtype]
        )[0]
        var outShape = Array(upRaw.shape.dropLast())
        outShape.append(cols)
        return out.reshaped(outShape)
    }

    static func hcCombineGPU(hyperInput: MLXArray, sublayerOutput: MLXArray, injectionWeights: MLXArray) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              supported.contains(hyperInput.dtype),
              supported.contains(sublayerOutput.dtype),
              supported.contains(injectionWeights.dtype),
              hyperInput.ndim == 3,
              sublayerOutput.ndim == 3,
              injectionWeights.ndim == 3,
              hyperInput.size > 0
        else { return nil }
        let (b, s, hcH) = (hyperInput.dim(0), hyperInput.dim(1), hyperInput.dim(2))
        let n = injectionWeights.dim(2)
        let h = sublayerOutput.dim(2)
        guard n > 0, h > 0, n * h == hcH,
              sublayerOutput.dim(0) == b, sublayerOutput.dim(1) == s,
              injectionWeights.dim(0) == b, injectionWeights.dim(1) == s
        else { return nil }
        let rows = b * s
        let tgX = min(hcH, 256)
        let gridX = ((hcH + tgX - 1) / tgX) * tgX
        let params = MLXArray([Int32(rows), Int32(n), Int32(h)])
        let out = qwen4HCCombineKernel(
            [hyperInput.reshaped(rows, hcH), sublayerOutput.reshaped(rows, h), injectionWeights.reshaped(rows, n), params],
            template: [("T", hyperInput.dtype), ("TS", sublayerOutput.dtype), ("TI", injectionWeights.dtype)],
            grid: (gridX, rows, 1),
            threadGroup: (tgX, 1, 1),
            outputShapes: [[rows, hcH]],
            outputDTypes: [hyperInput.dtype]
        )[0]
        return out.reshaped(b, s, hcH)
    }

    static func pleGateGPU(key: MLXArray, query: MLXArray, value: MLXArray, hcCount: Int, hiddenSize: Int) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              supported.contains(key.dtype),
              supported.contains(query.dtype),
              supported.contains(value.dtype),
              key.shape == query.shape,
              key.ndim == 4,
              value.ndim == 3,
              key.dim(2) == hcCount,
              key.dim(3) == hiddenSize,
              value.dim(0) == key.dim(0),
              value.dim(1) == key.dim(1),
              value.dim(2) == hiddenSize,
              key.size > 0
        else { return nil }
        let slices = key.dim(0) * key.dim(1) * hcCount
        let invSqrtH = Float(1.0 / Double(hiddenSize).squareRoot())
        let tgSize = hiddenSize <= 256 ? 32 : 128
        let params = MLXArray([Int32(slices), Int32(hcCount), Int32(hiddenSize)])
        let scaleBuf = MLXArray([invSqrtH])
        let out = qwen4PLEGateKernel(
            [key.reshaped(slices, hiddenSize), query.reshaped(slices, hiddenSize), value.reshaped(key.dim(0) * key.dim(1), hiddenSize), params, scaleBuf],
            template: [("T", key.dtype), ("TG", tgSize)],
            grid: (tgSize, slices, 1),
            threadGroup: (tgSize, 1, 1),
            outputShapes: [[slices, hiddenSize]],
            outputDTypes: [key.dtype]
        )[0]
        return out.reshaped(key.dim(0), key.dim(1), hcCount * hiddenSize)
    }

    static func addSiluGPU(_ a: MLXArray, _ b: MLXArray) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              supported.contains(a.dtype),
              supported.contains(b.dtype),
              a.shape == b.shape,
              a.size > 0
        else { return nil }
        let total = a.size
        let tgX = min(total, 256)
        let gridX = ((total + tgX - 1) / tgX) * tgX
        let params = MLXArray([Int32(total)])
        let out = qwen4AddSiluKernel(
            [a.reshaped(total), b.reshaped(total), params],
            template: [("T", a.dtype), ("TB", b.dtype)],
            grid: (gridX, 1, 1),
            threadGroup: (tgX, 1, 1),
            outputShapes: [[total]],
            outputDTypes: [a.dtype]
        )[0]
        return out.reshaped(a.shape)
    }

    static func l2NormScaledGPU(_ x: MLXArray, scale: Float, outDType: DType) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              supported.contains(x.dtype),
              supported.contains(outDType),
              x.ndim >= 1,
              x.size > 0
        else { return nil }
        let d = x.dim(-1)
        guard d > 0, d <= 1024 else { return nil }
        let rows = x.size / d
        guard rows > 0 else { return nil }
        let params = MLXArray([Int32(rows), Int32(d)])
        let scaleBuf = MLXArray([scale])
        let out = qwen4L2NormKernel(
            [x.reshaped(rows, d), params, scaleBuf],
            template: [("T", x.dtype), ("TOUT", outDType)],
            grid: (32, rows, 1),
            threadGroup: (32, 1, 1),
            outputShapes: [[rows, d]],
            outputDTypes: [outDType]
        )[0]
        return out.reshaped(x.shape)
    }
}

private let qwen4RMSNormKernel = MLXFast.metalKernel(
    name: "qwen4_rmsnorm",
    inputNames: ["x", "w", "params", "eps_buf"],
    outputNames: ["out"],
    source: """
        const int total_groups = int(params[0]);
        const int groups = int(params[1]);
        const int D = int(params[2]);
        const float eps = float(eps_buf[0]);
        const int row = int(threadgroup_position_in_grid.y);
        if (row >= total_groups) { return; }
        const int tid = int(thread_index_in_threadgroup);
        const int g = (groups == 1) ? 0 : (row % groups);
        auto x_row = x + size_t(row) * size_t(D);
        auto w_row = w + size_t(g) * size_t(D);
        auto out_row = out + size_t(row) * size_t(D);
        float ss = 0.0f;
        for (int c = tid; c < D; c += TG) {
            const float v = float(x_row[c]);
            ss = fma(v, v, ss);
        }
        ss = simd_sum(ss);
        if (TG > 32) {
            threadgroup float partial[4];
            const int sg = int(simdgroup_index_in_threadgroup);
            const int lane = int(thread_index_in_simdgroup);
            if (lane == 0) { partial[sg] = ss; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                const float s = (lane < (TG >> 5)) ? partial[lane] : 0.0f;
                partial[0] = simd_sum(s);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ss = partial[0];
        }
        const float inv = rsqrt(ss / float(D) + eps);
        for (int c = tid; c < D; c += TG) {
            out_row[c] = static_cast<T>(float(x_row[c]) * inv * (1.0f + float(w_row[c])));
        }
        """
)

private let qwen4RMSNormGatedKernel = MLXFast.metalKernel(
    name: "qwen4_rmsnorm_gated",
    inputNames: ["x", "gate", "w", "params", "eps_buf"],
    outputNames: ["out"],
    source: """
        const int rows = int(params[0]);
        const int D = int(params[1]);
        const float eps = float(eps_buf[0]);
        const int row = int(threadgroup_position_in_grid.y);
        if (row >= rows) { return; }
        const int tid = int(thread_index_in_threadgroup);
        auto x_row = x + size_t(row) * size_t(D);
        auto g_row = gate + size_t(row) * size_t(D);
        auto out_row = out + size_t(row) * size_t(D);
        float ss = 0.0f;
        for (int c = tid; c < D; c += TG) {
            const float v = float(x_row[c]);
            ss = fma(v, v, ss);
        }
        ss = simd_sum(ss);
        if (TG > 32) {
            threadgroup float partial[4];
            const int sg = int(simdgroup_index_in_threadgroup);
            const int lane = int(thread_index_in_simdgroup);
            if (lane == 0) { partial[sg] = ss; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                const float s = (lane < (TG >> 5)) ? partial[lane] : 0.0f;
                partial[0] = simd_sum(s);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ss = partial[0];
        }
        const float inv = rsqrt(ss / float(D) + eps);
        for (int c = tid; c < D; c += TG) {
            const float normed = float(static_cast<T>(float(x_row[c]) * inv)) * float(w[c]);
            const float gv = float(g_row[c]);
            const float sig = 1.0f / (1.0f + exp(-gv));
            const float act = USE_SIGMOID ? sig : (gv * sig);
            out_row[c] = static_cast<T>(normed * act);
        }
        """
)

private let qwen4HCMixReduceKernel = MLXFast.metalKernel(
    name: "qwen4_hc_mix_reduce",
    inputNames: ["up_raw", "normed", "params"],
    outputNames: ["out"],
    source: """
        const int rows = int(params[0]);
        const int HC = int(params[1]);
        const int D = int(params[2]);
        const int col = int(thread_position_in_grid.x);
        const int row = int(thread_position_in_grid.y);
        if (col >= D || row >= rows) { return; }
        const size_t base = size_t(row) * size_t(HC) * size_t(D) + size_t(col);
        float acc = 0.0f;
        for (int h = 0; h < HC; ++h) {
            const size_t idx = base + size_t(h) * size_t(D);
            const float u = float(up_raw[idx]);
            const float sig = 1.0f / (1.0f + exp(-u));
            acc = fma(sig, float(normed[idx]), acc);
        }
        out[size_t(row) * size_t(D) + size_t(col)] = static_cast<T>(acc / float(HC));
        """
)

private let qwen4HCCombineKernel = MLXFast.metalKernel(
    name: "qwen4_hc_combine",
    inputNames: ["hyper", "sub", "inj", "params"],
    outputNames: ["out"],
    source: """
        const int rows = int(params[0]);
        const int N = int(params[1]);
        const int H = int(params[2]);
        const int col = int(thread_position_in_grid.x);
        const int row = int(thread_position_in_grid.y);
        const int NH = N * H;
        if (col >= NH || row >= rows) { return; }
        const int stream = col / H;
        const int c = col - stream * H;
        const size_t outIdx = size_t(row) * size_t(NH) + size_t(col);
        const float sv = float(sub[size_t(row) * size_t(H) + size_t(c)]);
        const float iw = float(inj[size_t(row) * size_t(N) + size_t(stream)]);
        out[outIdx] = static_cast<T>(fma(sv, iw, float(hyper[outIdx])));
        """
)

private let qwen4PLEGateKernel = MLXFast.metalKernel(
    name: "qwen4_ple_gate",
    inputNames: ["key", "query", "value", "params", "scale_buf"],
    outputNames: ["out"],
    source: """
        const int slices = int(params[0]);
        const int HC = int(params[1]);
        const int D = int(params[2]);
        const float invSqrtH = float(scale_buf[0]);
        const int sIdx = int(threadgroup_position_in_grid.y);
        if (sIdx >= slices) { return; }
        const int tid = int(thread_index_in_threadgroup);
        auto k_row = key + size_t(sIdx) * size_t(D);
        auto q_row = query + size_t(sIdx) * size_t(D);
        auto v_row = value + size_t(sIdx / HC) * size_t(D);
        auto out_row = out + size_t(sIdx) * size_t(D);
        float dot = 0.0f;
        for (int c = tid; c < D; c += TG) {
            dot = fma(float(k_row[c]), float(q_row[c]), dot);
        }
        dot = simd_sum(dot);
        if (TG > 32) {
            threadgroup float partial[4];
            const int sg = int(simdgroup_index_in_threadgroup);
            const int lane = int(thread_index_in_simdgroup);
            if (lane == 0) { partial[sg] = dot; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                const float s = (lane < (TG >> 5)) ? partial[lane] : 0.0f;
                partial[0] = simd_sum(s);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            dot = partial[0];
        }
        const float g = dot * invSqrtH;
        const float sg = (g == 0.0f) ? 0.0f : ((g > 0.0f ? 1.0f : -1.0f) * sqrt(max(fabs(g), 1e-6f)));
        const float alpha = 1.0f / (1.0f + exp(-sg));
        for (int c = tid; c < D; c += TG) {
            out_row[c] = static_cast<T>(alpha * float(v_row[c]));
        }
        """
)

private let qwen4AddSiluKernel = MLXFast.metalKernel(
    name: "qwen4_add_silu",
    inputNames: ["a", "b", "params"],
    outputNames: ["out"],
    source: """
        const int total = int(params[0]);
        const int idx = int(thread_position_in_grid.x);
        if (idx >= total) { return; }
        const float bv = float(b[idx]);
        const float silu_b = bv / (1.0f + exp(-bv));
        out[idx] = static_cast<T>(float(a[idx]) + silu_b);
        """
)

private let qwen4L2NormKernel = MLXFast.metalKernel(
    name: "qwen4_l2_norm",
    inputNames: ["x", "params", "scale_buf"],
    outputNames: ["out"],
    source: """
        const int rows = int(params[0]);
        const int D = int(params[1]);
        const float scale = float(scale_buf[0]);
        const int row = int(threadgroup_position_in_grid.y);
        if (row >= rows) { return; }
        const int lane = int(thread_index_in_simdgroup);
        auto x_row = x + size_t(row) * size_t(D);
        auto out_row = out + size_t(row) * size_t(D);
        float ss = 0.0f;
        for (int c = lane; c < D; c += 32) {
            const float v = float(x_row[c]);
            ss = fma(v, v, ss);
        }
        const float total = simd_sum(ss);
        const float factor = rsqrt(total + 1e-6f) * scale;
        for (int c = lane; c < D; c += 32) {
            out_row[c] = static_cast<TOUT>(float(x_row[c]) * factor);
        }
        """
)
