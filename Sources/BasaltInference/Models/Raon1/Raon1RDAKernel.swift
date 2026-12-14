import MLX

package struct Raon1RDAInputs {
    package let q: MLXArray
    package let k: MLXArray
    package let v: MLXArray
    package let g: MLXArray
    package let beta: MLXArray
    package let logG: MLXArray?

    package init(
        q: MLXArray,
        k: MLXArray,
        v: MLXArray,
        g: MLXArray,
        beta: MLXArray,
        logG: MLXArray? = nil
    ) {
        self.q = q
        self.k = k
        self.v = v
        self.g = g
        self.beta = beta
        self.logG = logG
    }

    func slice(at step: Int) -> Raon1RDAInputs {
        Raon1RDAInputs(
            q: q[0..., step],
            k: k[0..., step],
            v: v[0..., step],
            g: g[0..., step],
            beta: beta[0..., step],
            logG: logG.map { $0[0..., step] }
        )
    }
}

private enum Raon1RDARecompute {
    static let chunkSize = 16
    static let unmasked = makeChunkFunction(masked: false)
    static let masked = makeChunkFunction(masked: true)

    private static func makeChunkFunction(masked: Bool) -> @Sendable ([MLXArray]) -> [MLXArray] {
        CustomFunction {
            Forward { runChunk($0, masked: masked) }
            VJP { primals, cotangents in
                vjp({ runChunk($0, masked: masked) }, primals: primals, cotangents: cotangents).1
            }
        }
    }

    private static func runChunk(_ arrays: [MLXArray], masked: Bool) -> [MLXArray] {
        let chunkInputs = Raon1RDAInputs(q: arrays[0], k: arrays[1], v: arrays[2], g: arrays[3], beta: arrays[4])
        var state = arrays[5]
        let mask = masked ? arrays[6] : nil
        let steps = arrays[0].dim(1)
        var outputs: [MLXArray] = []
        outputs.reserveCapacity(steps)
        for step in 0 ..< steps {
            let stepMask = mask.map { $0[0..., step] }
            let (y, nextState) = Raon1RDAKernel.recurrentStep(chunkInputs.slice(at: step), state: state, mask: stepMask)
            outputs.append(y)
            state = nextState
        }
        return [MLX.stacked(outputs, axis: 1), state]
    }
}

package enum Raon1RDAKernel {
    package static let supportedDTypes: Set<DType> = [.float32, .float16, .bfloat16]
    private static let unmaskedKernel = makeKernel(hasMask: false)
    private static let maskedKernel = makeKernel(hasMask: true)
    private static let decode1Vec4Kernel = MLXFast.metalKernel(
        name: "raon1_rda_decode1_vec4",
        inputNames: ["q", "k", "v", "g", "beta", "state_in"],
        outputNames: ["y", "state_out"],
        source: Raon1RDAMetal.decode1Vec4Source
    )
    private static let metalCustomFunction = CustomFunction {
        Forward { arrays in
            metalDispatch(arrays: arrays, inDType: arrays[0].dtype, dk: arrays[0].dim(3))
        }
        VJP { primals, cotangents in
            vjp({ p in
                let inp = Raon1RDAInputs(q: p[0], k: p[1], v: p[2], g: p[3], beta: p[4])
                let stepMask = p.count > 6 ? stopGradient(p[6]) : nil
                let (out, next) = recurrentStepReference(inp, state: p[5], mask: stepMask)
                return [out, next]
            }, primals: primals, cotangents: cotangents).1
        }
    }

    package static func canUseKernel(
        _ inputs: Raon1RDAInputs,
        state: MLXArray? = nil,
        mask: MLXArray? = nil
    ) -> Bool {
        guard Device.defaultDevice() == .gpu,
              hasSupportedDTypes(inputs, state: state),
              inputs.q.ndim == 4, inputs.k.ndim == 4, inputs.v.ndim == 4,
              inputs.g.ndim == 4, inputs.beta.ndim == 3
        else {
            return false
        }
        return hasValidShapes(inputs, state: state, mask: mask)
    }

    package static func run(
        _ inputs: Raon1RDAInputs,
        state: MLXArray? = nil,
        mask: MLXArray? = nil,
        isTraining: Bool = false
    ) -> (output: MLXArray, state: MLXArray) {
        guard !isTraining, canUseKernel(inputs, state: state, mask: mask), inputs.q.dim(1) > 0 else {
            return recurrentStepReference(inputs, state: state, mask: mask)
        }
        if Raon1RDAChunkPrefillKernel.canUseWY(inputs, mask: mask) {
            return Raon1RDAChunkPrefillKernel.runWY(inputs, state: state)
        }
        let batch = inputs.q.dim(0)
        let dk = inputs.q.dim(3)
        let hv = inputs.v.dim(2)
        let dv = inputs.v.dim(3)
        let stateIn = contiguous(
            (state ?? MLXArray.zeros([batch, hv, dv, dk], dtype: .float32)).asType(.float32)
        )
        var args = [inputs.q, inputs.k, inputs.v, inputs.g, inputs.beta, stateIn]
        if let mask { args.append(mask) }
        let outputs = metalCustomFunction(args)
        return (outputs[0], outputs[1])
    }

    package static func recurrentStepReference(
        _ inputs: Raon1RDAInputs,
        state: MLXArray? = nil,
        mask: MLXArray? = nil
    ) -> (output: MLXArray, state: MLXArray) {
        let arrays: [MLXArray?] = [inputs.q, inputs.k, inputs.v, inputs.g, inputs.beta, state, mask]
        if Device.defaultDevice() == .gpu && arrays.contains(where: { $0?.dtype == .float64 }) {
            return Device.withDefaultDevice(.cpu) {
                recurrentStepReference(inputs, state: state, mask: mask)
            }
        }
        let (batch, steps, hk, dk) = (inputs.q.dim(0), inputs.q.dim(1), inputs.q.dim(2), inputs.q.dim(3))
        let (hv, dv) = (inputs.v.dim(2), inputs.v.dim(3))
        var current = contiguous(
            (state ?? MLXArray.zeros([batch, hv, dv, dk], dtype: .float32)).asType(.float32)
        )
        guard steps > 0 else {
            return (MLXArray.zeros([batch, 0, hv, dv], dtype: inputs.q.dtype), current)
        }
        let repeatFactor = hv / max(hk, 1)
        let effective = repeatFactor > 1
            ? Raon1RDAInputs(
                q: repeated(inputs.q, count: repeatFactor, axis: 2),
                k: repeated(inputs.k, count: repeatFactor, axis: 2),
                v: inputs.v,
                g: inputs.g,
                beta: inputs.beta
            )
            : inputs
        let boolMask = mask?.asType(.bool)
        var chunks: [MLXArray] = []
        chunks.reserveCapacity((steps + Raon1RDARecompute.chunkSize - 1) / Raon1RDARecompute.chunkSize)
        for start in stride(from: 0, to: steps, by: Raon1RDARecompute.chunkSize) {
            let range = start ..< min(start + Raon1RDARecompute.chunkSize, steps)
            var chunkInputs = [
                effective.q[0..., range],
                effective.k[0..., range],
                effective.v[0..., range],
                effective.g[0..., range],
                effective.beta[0..., range],
                current,
            ]
            let run: @Sendable ([MLXArray]) -> [MLXArray]
            if let boolMask {
                chunkInputs.append(boolMask[0..., range])
                run = Raon1RDARecompute.masked
            } else {
                run = Raon1RDARecompute.unmasked
            }
            let result = run(chunkInputs)
            chunks.append(result[0])
            current = result[1]
        }
        let output = chunks.count == 1 ? chunks[0] : MLX.concatenated(chunks, axis: 1)
        return (output.asType(inputs.q.dtype), contiguous(current))
    }
}

extension Raon1RDAKernel {
    private static func hasSupportedDTypes(_ inputs: Raon1RDAInputs, state: MLXArray?) -> Bool {
        let allSupported = [inputs.q.dtype, inputs.k.dtype, inputs.v.dtype, inputs.g.dtype, inputs.beta.dtype]
            .allSatisfy(supportedDTypes.contains)
        let stateOK = state.map { supportedDTypes.contains($0.dtype) } ?? true
        let qkvMatch = inputs.q.dtype == .float32 || (inputs.k.dtype == inputs.q.dtype && inputs.v.dtype == inputs.q.dtype)
        return allSupported && stateOK && qkvMatch
    }

    private static func hasValidShapes(
        _ inputs: Raon1RDAInputs,
        state: MLXArray?,
        mask: MLXArray?
    ) -> Bool {
        let (batch, steps, hk, dk) = (inputs.q.dim(0), inputs.q.dim(1), inputs.q.dim(2), inputs.q.dim(3))
        let (hv, dv) = (inputs.v.dim(2), inputs.v.dim(3))
        guard batch > 0, steps >= 0, steps <= Int(Int32.max), hk > 0, hv > 0, dk > 0, dk <= 512, dv > 0,
              batch * hv <= Int(Int32.max), dk.isMultiple(of: 32), hv.isMultiple(of: hk),
              inputs.k.shape == [batch, steps, hk, dk],
              inputs.v.dim(0) == batch, inputs.v.dim(1) == steps,
              inputs.g.shape == [batch, steps, hv, dk],
              inputs.beta.shape == [batch, steps, hv]
        else {
            return false
        }
        if let state, state.shape != [batch, hv, dv, dk] {
            return false
        }
        if let mask, mask.shape != [batch, steps] || mask.dtype == .float64 || mask.dtype.isComplex {
            return false
        }
        return true
    }

    fileprivate static func recurrentStep(
        _ step: Raon1RDAInputs,
        state: MLXArray,
        mask: MLXArray?
    ) -> (MLXArray, MLXArray) {
        let previous = state
        let decay = (step.g.ndim == 2
            ? step.g.expandedDimensions(axes: [2, 3])
            : step.g.expandedDimensions(axis: -2)).asType(.float32)
        var updated = state * decay
        let kExpanded = step.k.asType(.float32).expandedDimensions(axis: -2)
        let kvMem = (updated * kExpanded).sum(axis: -1)
        let delta = (step.v.asType(.float32) - kvMem) * step.beta.asType(.float32).expandedDimensions(axis: -1)
        updated = updated + kExpanded * delta.expandedDimensions(axis: -1)
        var y = (updated * step.q.asType(.float32).expandedDimensions(axis: -2)).sum(axis: -1)
        if let mask {
            y = MLX.where(mask.expandedDimensions(axes: [1, 2]), y, MLXArray.zeros(like: y))
            updated = MLX.where(mask.expandedDimensions(axes: [1, 2, 3]), updated, previous)
        }
        return (y, updated)
    }

    private static func metalDispatch(
        arrays: [MLXArray],
        inDType: DType,
        dk: Int
    ) -> [MLXArray] {
        let (batch, steps) = (arrays[0].dim(0), arrays[0].dim(1))
        let (hv, dv) = (arrays[2].dim(2), arrays[2].dim(3))
        let q = contiguous(arrays[0])
        let k = contiguous(arrays[1].asType(inDType))
        let v = contiguous(arrays[2].asType(inDType))
        let g = contiguous(arrays[3].asType(.float32))
        let beta = contiguous(arrays[4].asType(.float32))
        let stateIn = contiguous(arrays[5].asType(.float32))

        if steps == 1 && arrays.count == 6 && dk == 128 {
            return decode1Vec4Kernel(
                [q, k, v, g, beta, stateIn],
                template: [("InT", inDType)],
                grid: (32, dv, batch * hv),
                threadGroup: (32, min(8, dv), 1),
                outputShapes: [[batch, 1, hv, dv], [batch, hv, dv, 128]],
                outputDTypes: [inDType, .float32]
            )
        }
        if steps > 1 && arrays.count == 6 && dk == 128 && !Raon1RDAChunkPrefillKernel.isDisabled {
            return Raon1RDAChunkPrefillKernel.runPrefillVec4(
                arrays: [q, k, v, g, beta, stateIn],
                inDType: inDType
            )
        }

        let selected: MLXFast.MLXFastKernel
        var kernelInputs: [MLXArray] = [q, k, v, g, beta, stateIn]
        if arrays.count > 6 {
            selected = maskedKernel
            kernelInputs.append(contiguous(arrays[6].asType(.bool)))
        } else {
            selected = unmaskedKernel
        }

        return selected(
            kernelInputs,
            template: [
                ("InT", inDType),
                ("Dk", dk),
            ],
            grid: (32, dv, batch * hv),
            threadGroup: (32, min(4, dv), 1),
            outputShapes: [[batch, steps, hv, dv], [batch, hv, dv, dk]],
            outputDTypes: [inDType, .float32]
        )
    }

    private static func makeKernel(hasMask: Bool) -> MLXFast.MLXFastKernel {
        let maskExpr = hasMask ? "mask[b_idx * steps + t_step]" : "true"
        let source = Raon1RDAMetal.setupSource + Raon1RDAMetal.loopSource(maskExpr: maskExpr)
        var inputNames = ["q", "k", "v", "g", "beta", "state_in"]
        if hasMask {
            inputNames.append("mask")
        }
        return MLXFast.metalKernel(
            name: hasMask ? "raon1_rda_step_mask" : "raon1_rda_step",
            inputNames: inputNames,
            outputNames: ["y", "state_out"],
            source: source
        )
    }
}

private enum Raon1RDAMetal {
    static let decode1Vec4Source = """
        const size_t Hk = size_t(q_shape[2]);
        const size_t Hv = size_t(v_shape[2]);
        const size_t Dv = size_t(v_shape[3]);
        const size_t n = size_t(thread_position_in_grid.z);
        const size_t b_idx = n / Hv;
        const size_t hv_idx = n % Hv;
        const size_t hk_idx = hv_idx / (Hv / Hk);
        const size_t dk_idx = size_t(thread_position_in_threadgroup.x);
        const size_t dv_idx = size_t(thread_position_in_grid.y);
        if (dv_idx >= Dv) { return; }

        auto qp = q + (b_idx * Hk + hk_idx) * size_t(128) + dk_idx * 4u;
        auto kp = k + (b_idx * Hk + hk_idx) * size_t(128) + dk_idx * 4u;
        auto gp = g + (b_idx * Hv + hv_idx) * size_t(128) + dk_idx * 4u;
        auto si = state_in + (n * Dv + dv_idx) * size_t(128) + dk_idx * 4u;
        device float4* so = reinterpret_cast<device float4*>(
          state_out + (n * Dv + dv_idx) * size_t(128)
        );

        const float4 st_vec = float4(si[0], si[1], si[2], si[3]);
        const float4 g_vec = float4(gp[0], gp[1], gp[2], gp[3]);
        const float4 st_decayed = st_vec * g_vec;
        const float4 kv = float4(
          static_cast<float>(kp[0]),
          static_cast<float>(kp[1]),
          static_cast<float>(kp[2]),
          static_cast<float>(kp[3])
        );
        const float kv_mem = simd_sum(metal::dot(st_decayed, kv));
        const size_t v_off = (b_idx * Hv + hv_idx) * Dv + dv_idx;
        const float delta = (static_cast<float>(v[v_off]) - kv_mem) * beta[b_idx * Hv + hv_idx];
        const float4 st_next = fma(kv, float4(delta), st_decayed);
        so[dk_idx] = st_next;

        const float4 qv = float4(
          static_cast<float>(qp[0]),
          static_cast<float>(qp[1]),
          static_cast<float>(qp[2]),
          static_cast<float>(qp[3])
        );
        const float out_val = simd_sum(metal::dot(st_next, qv));
        if (thread_index_in_simdgroup == 0) {
          y[v_off] = static_cast<InT>(out_val);
        }
        """

    static let setupSource = """
        const size_t steps = size_t(q_shape[1]);
        const size_t Hk = size_t(q_shape[2]);
        const size_t Hv = size_t(v_shape[2]);
        const size_t Dv = size_t(v_shape[3]);
        const size_t n = size_t(thread_position_in_grid.z);
        const size_t b_idx = n / Hv;
        const size_t hv_idx = n % Hv;
        const size_t hk_idx = hv_idx / (Hv / Hk);
        const size_t dk_idx = size_t(thread_position_in_threadgroup.x);
        const size_t dv_idx = size_t(thread_position_in_grid.y);
        if (dv_idx >= Dv) { return; }

        constexpr int n_per_t = Dk / 32;

        auto q_ptr = q + (b_idx * steps * Hk + hk_idx) * size_t(Dk);
        auto k_ptr = k + (b_idx * steps * Hk + hk_idx) * size_t(Dk);
        auto v_ptr = v + (b_idx * steps * Hv + hv_idx) * Dv;
        auto y_ptr = y + (b_idx * steps * Hv + hv_idx) * Dv;
        auto g_ptr = g + (b_idx * steps * Hv + hv_idx) * size_t(Dk);
        auto b_ptr = beta + b_idx * steps * Hv + hv_idx;
        auto i_state = state_in + (n * Dv + dv_idx) * size_t(Dk);
        auto o_state = state_out + (n * Dv + dv_idx) * size_t(Dk);

        float state[n_per_t];
        for (int i = 0; i < n_per_t; ++i) {
          int s_idx = n_per_t * int(dk_idx) + i;
          state[i] = static_cast<float>(i_state[s_idx]);
        }

        """

    private static let kvMemSource = """
            float kv_mem = 0.0f;
            float kv[n_per_t];
            for (int i = 0; i < n_per_t; ++i) {
              int s_idx = n_per_t * int(dk_idx) + i;
              state[i] = state[i] * static_cast<float>(g_ptr[s_idx]);
              kv[i] = static_cast<float>(k_ptr[s_idx]);
              kv_mem = fma(state[i], kv[i], kv_mem);
            }
            kv_mem = simd_sum(kv_mem);
            float delta = (static_cast<float>(v_ptr[dv_idx]) - kv_mem) * static_cast<float>(b_ptr[0]);
        """

    private static let outputStepSource = """
            float out_val = 0.0f;
            for (int i = 0; i < n_per_t; ++i) {
              int s_idx = n_per_t * int(dk_idx) + i;
              state[i] = fma(kv[i], delta, state[i]);
              out_val = fma(state[i], static_cast<float>(q_ptr[s_idx]), out_val);
            }
            out_val = simd_sum(out_val);
            if (thread_index_in_simdgroup == 0) {
              y_ptr[dv_idx] = static_cast<InT>(out_val);
            }
        """

    static func loopSource(maskExpr: String) -> String {
        """
        for (size_t t_step = 0; t_step < steps; ++t_step) {
          if (\(maskExpr)) {
        \(kvMemSource)
        \(outputStepSource)
          } else if (thread_index_in_simdgroup == 0) {
            y_ptr[dv_idx] = static_cast<InT>(0);
          }
          q_ptr += Hk * size_t(Dk);
          k_ptr += Hk * size_t(Dk);
          v_ptr += Hv * Dv;
          y_ptr += Hv * Dv;
          g_ptr += Hv * size_t(Dk);
          b_ptr += Hv;
        }
        for (int i = 0; i < n_per_t; ++i) {
          int s_idx = n_per_t * int(dk_idx) + i;
          o_state[s_idx] = state[i];
        }
        """
    }
}
