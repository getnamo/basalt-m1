import Foundation
import MLX

extension Qwen4FusedOps {
    private static let supportedTypes: Set<DType> = [.float32, .float16, .bfloat16]

    static func siluScaleGPU(_ x: MLXArray, scale: Float) -> MLXArray? {
        guard Device.defaultDevice() == .gpu, supportedTypes.contains(x.dtype), x.size > 0 else { return nil }
        let total = x.size
        let tgX = min(total, 256)
        let gridX = ((total + tgX - 1) / tgX) * tgX
        let out = qwen4SiluScaleKernel(
            [x.reshaped(total), MLXArray([Int32(total)]), MLXArray([scale])],
            template: [("T", x.dtype)],
            grid: (gridX, 1, 1),
            threadGroup: (tgX, 1, 1),
            outputShapes: [[total]],
            outputDTypes: [x.dtype]
        )[0]
        return out.reshaped(x.shape)
    }

    static func scaledTwoSigmoidGPU(_ x: MLXArray, scale: Float) -> MLXArray? {
        guard Device.defaultDevice() == .gpu, supportedTypes.contains(x.dtype), x.size > 0 else { return nil }
        let total = x.size
        let tgX = min(total, 256)
        let gridX = ((total + tgX - 1) / tgX) * tgX
        let out = qwen4ScaledTwoSigmoidKernel(
            [x.reshaped(total), MLXArray([Int32(total)]), MLXArray([scale])],
            template: [("T", x.dtype)],
            grid: (gridX, 1, 1),
            threadGroup: (tgX, 1, 1),
            outputShapes: [[total]],
            outputDTypes: [x.dtype]
        )[0]
        return out.reshaped(x.shape)
    }

    static func moeReduceAddSharedGPU(
        expertOut: MLXArray,
        weights: MLXArray,
        sharedOut: MLXArray?,
        sharedGate: MLXArray?
    ) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              supportedTypes.contains(expertOut.dtype),
              supportedTypes.contains(weights.dtype),
              expertOut.ndim >= 2,
              expertOut.size > 0,
              Array(expertOut.shape.dropLast()) == weights.shape
        else { return nil }
        let k = expertOut.dim(-2)
        let d = expertOut.dim(-1)
        let rows = expertOut.size / max(1, k * d)
        guard k > 0, d > 0, rows > 0 else { return nil }
        let outShape = Array(expertOut.shape.dropLast(2)) + [d]
        if let sharedOut {
            guard sharedOut.shape == outShape, sharedOut.dtype == expertOut.dtype else { return nil }
        }
        if let sharedGate {
            guard sharedOut != nil, sharedGate.size == rows, supportedTypes.contains(sharedGate.dtype) else { return nil }
        }
        let dummy = MLXArray.zeros([1], dtype: expertOut.dtype)
        let shArr = sharedOut?.reshaped(rows, d) ?? dummy
        let sgArr = sharedGate?.reshaped(rows) ?? dummy
        let tgX = min(d, 256)
        let gridX = ((d + tgX - 1) / tgX) * tgX
        let out = qwen4MoEReduceAddSharedKernel(
            [expertOut.reshaped(rows, k, d), weights.reshaped(rows, k), shArr, sgArr, MLXArray([Int32(rows), Int32(k), Int32(d)])],
            template: [("T", expertOut.dtype), ("TW", weights.dtype), ("TSG", sgArr.dtype), ("HAS_SHARED", sharedOut != nil), ("HAS_GATE", sharedGate != nil)],
            grid: (gridX, rows, 1),
            threadGroup: (tgX, 1, 1),
            outputShapes: [[rows, d]],
            outputDTypes: [expertOut.dtype]
        )[0]
        return out.reshaped(outShape)
    }

    static func depthwiseConv1dStepGPU(
        prior: MLXArray?,
        stepInput: MLXArray,
        weight: MLXArray,
        kernelSize: Int,
        dilation: Int,
        applySilu: Bool
    ) -> (out: MLXArray, nextState: MLXArray)? {
        guard Device.defaultDevice() == .gpu,
              supportedTypes.contains(stepInput.dtype),
              supportedTypes.contains(weight.dtype),
              stepInput.ndim == 3,
              stepInput.dim(1) == 1,
              kernelSize >= 2,
              dilation >= 1,
              stepInput.size > 0
        else { return nil }
        let (batch, c) = (stepInput.dim(0), stepInput.dim(2))
        let stateLen = (kernelSize - 1) * dilation
        guard batch > 0, c > 0, weight.shape == [c, kernelSize, 1] else { return nil }
        if let prior, prior.shape != [batch, stateLen, c] || prior.dtype != stepInput.dtype {
            return nil
        }
        let dummyPrior = prior ?? MLXArray.zeros([1], dtype: stepInput.dtype)
        let tgX = min(c, 256)
        let gridX = ((c + tgX - 1) / tgX) * tgX
        let outputs = qwen4DepthwiseConv1dStepKernel(
            [dummyPrior.reshaped(dummyPrior.size), stepInput.reshaped(batch, c), weight.reshaped(c, kernelSize), MLXArray([Int32(batch), Int32(c), Int32(stateLen)])],
            template: [("T", stepInput.dtype), ("TW", weight.dtype), ("KS", kernelSize), ("DILATION", dilation), ("HAS_PRIOR", prior != nil), ("APPLY_SILU", applySilu)],
            grid: (gridX, batch, 1),
            threadGroup: (tgX, 1, 1),
            outputShapes: [[batch, 1, c], [batch, stateLen, c]],
            outputDTypes: [stepInput.dtype, stepInput.dtype]
        )
        return (outputs[0], outputs[1])
    }
}

private let qwen4SiluScaleKernel = MLXFast.metalKernel(
    name: "qwen4_silu_scale",
    inputNames: ["x", "params", "scale_buf"],
    outputNames: ["out"],
    source: """
        const int total = int(params[0]);
        const float scale = float(scale_buf[0]);
        const int idx = int(thread_position_in_grid.x);
        if (idx >= total) { return; }
        const float v = float(x[idx]) * scale;
        out[idx] = static_cast<T>(v / (1.0f + exp(-v)));
        """
)

private let qwen4ScaledTwoSigmoidKernel = MLXFast.metalKernel(
    name: "qwen4_scaled_two_sigmoid",
    inputNames: ["x", "params", "scale_buf"],
    outputNames: ["out"],
    source: """
        const int total = int(params[0]);
        const float scale = float(scale_buf[0]);
        const int idx = int(thread_position_in_grid.x);
        if (idx >= total) { return; }
        const float v = float(x[idx]) * scale;
        out[idx] = static_cast<T>(2.0f / (1.0f + exp(-v)));
        """
)

private let qwen4MoEReduceAddSharedKernel = MLXFast.metalKernel(
    name: "qwen4_moe_reduce_add_shared",
    inputNames: ["expert_out", "weights", "shared", "shared_gate", "params"],
    outputNames: ["out"],
    source: """
        const int rows = int(params[0]);
        const int K = int(params[1]);
        const int D = int(params[2]);
        const int col = int(thread_position_in_grid.x);
        const int row = int(thread_position_in_grid.y);
        if (col >= D || row >= rows) { return; }
        const size_t wRow = size_t(row) * size_t(K);
        const size_t eRow = wRow * size_t(D) + size_t(col);
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            acc = fma(float(expert_out[eRow + size_t(k) * size_t(D)]), float(weights[wRow + size_t(k)]), acc);
        }
        if (HAS_SHARED) {
            float sh = float(shared[size_t(row) * size_t(D) + size_t(col)]);
            if (HAS_GATE) {
                const float g = 1.0f / (1.0f + exp(-float(shared_gate[row])));
                sh = float(static_cast<T>(g)) * sh;
            }
            acc += sh;
        }
        out[size_t(row) * size_t(D) + size_t(col)] = static_cast<T>(acc);
        """
)

private let qwen4DepthwiseConv1dStepKernel = MLXFast.metalKernel(
    name: "qwen4_depthwise_conv1d_step",
    inputNames: ["prior", "step_in", "w", "params"],
    outputNames: ["out", "next_state"],
    source: """
        const int B = int(params[0]);
        const int C = int(params[1]);
        const int S = int(params[2]);
        const int c = int(thread_position_in_grid.x);
        const int b = int(thread_position_in_grid.y);
        if (c >= C || b >= B) { return; }
        const size_t wOff = size_t(c) * size_t(KS);
        const size_t priorBase = size_t(b) * size_t(S) * size_t(C) + size_t(c);
        const float xCur = float(step_in[size_t(b) * size_t(C) + size_t(c)]);
        float acc = 0.0f;
        for (int k = 0; k < KS - 1; ++k) {
            const float pv = HAS_PRIOR ? float(prior[priorBase + size_t(k * DILATION) * size_t(C)]) : 0.0f;
            acc = fma(pv, float(w[wOff + size_t(k)]), acc);
        }
        acc = fma(xCur, float(w[wOff + size_t(KS - 1)]), acc);
        if (APPLY_SILU) {
            acc = acc / (1.0f + exp(-acc));
        }
        out[size_t(b) * size_t(C) + size_t(c)] = static_cast<T>(acc);
        for (int t = 0; t < S - 1; ++t) {
            const float nv = HAS_PRIOR ? float(prior[priorBase + size_t(t + 1) * size_t(C)]) : 0.0f;
            next_state[priorBase + size_t(t) * size_t(C)] = static_cast<T>(nv);
        }
        next_state[priorBase + size_t(S - 1) * size_t(C)] = static_cast<T>(xCur);
        """
)
