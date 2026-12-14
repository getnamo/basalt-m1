import Foundation
import MLX
import MLXLMCommon
import MLXNN

package struct Raon1SiTUExpertScaleArgs {
    package let up: MLXArray
    package let gate: MLXArray
    package let indices: MLXArray
    package let gateScales: MLXArray
    package let upScales: MLXArray
    package let outScales: MLXArray

    package init(
        up: MLXArray,
        gate: MLXArray,
        indices: MLXArray,
        gateScales: MLXArray,
        upScales: MLXArray,
        outScales: MLXArray
    ) {
        self.up = up
        self.gate = gate
        self.indices = indices
        self.gateScales = gateScales
        self.upScales = upScales
        self.outScales = outScales
    }
}

package struct Raon1SwitchQProj {
    let weight: MLXArray
    let scales: MLXArray
    let biases: MLXArray?
    let globalScale: MLXArray?
    let groupSize: Int
    let bits: Int
    let mode: QuantizationMode
}

package struct Raon1SwitchGLUFusedPlan {
    let up: Raon1SwitchQProj
    let gate: Raon1SwitchQProj
    let down: Raon1SwitchQProj?
    let numExperts: Int
    let unitScales: MLXArray
    let foldDown: Bool
}

package enum Raon1SiTUKernel {
    package static let disableEnvKey = "BASALT_DISABLE_RAON1_SITU_KERNEL"
    package static let supportedDTypes: Set<DType> = [.float32, .float16, .bfloat16]

    package static var isDisabled: Bool {
        ProcessInfo.processInfo.environment[disableEnvKey] == "1"
    }

    private static let elemKernel = MLXFast.metalKernel(
        name: "raon1_situ_elem",
        inputNames: ["up", "gate", "params"],
        outputNames: ["out"],
        source: Raon1SiTUMetal.elemSource,
        header: Raon1SiTUMetal.header
    )

    private static let expertKernel = MLXFast.metalKernel(
        name: "raon1_situ_expert_scaled",
        inputNames: ["up", "gate", "indices", "gate_scales", "up_scales", "out_scales", "betas"],
        outputNames: ["out"],
        source: Raon1SiTUMetal.expertSource,
        header: Raon1SiTUMetal.header
    )

    package static func canUse(dtype: DType, upSize: Int) -> Bool {
        !isDisabled && Device.defaultDevice() == .gpu && supportedDTypes.contains(dtype) && upSize > 0
    }

    package static func run(
        up: MLXArray,
        gate: MLXArray,
        gateBeta: Float,
        upBeta: Float?
    ) -> MLXArray {
        let params = MLXArray([gateBeta, upBeta ?? 1.0, Float(1.0), Float(1.0), Float(1.0)])
        return dispatchElem(up: up, gate: gate, params: params, hasUpBeta: upBeta != nil)
    }

    package static func runScaled(
        up: MLXArray,
        gate: MLXArray,
        situ: Raon1SiTU,
        scales: (gate: MLXArray, up: MLXArray, out: MLXArray)
    ) -> MLXArray {
        let params = concatenated([
            MLXArray([situ.gateBeta, situ.upBeta ?? Float(1.0)]),
            scales.gate.asType(.float32).reshaped([1]),
            scales.up.asType(.float32).reshaped([1]),
            scales.out.asType(.float32).reshaped([1]),
        ], axis: 0)
        return dispatchElem(up: up, gate: gate, params: params, hasUpBeta: situ.upBeta != nil)
    }

    package static func runExpertScaled(
        _ args: Raon1SiTUExpertScaleArgs,
        situ: Raon1SiTU
    ) -> MLXArray {
        let dtype = args.up.dtype
        let hiddenDims = args.up.dim(-1)
        let rows = args.up.size / max(hiddenDims, 1)
        let vecCols = (hiddenDims + 3) / 4
        let betas = MLXArray([situ.gateBeta, situ.upBeta ?? Float(1.0)])
        return expertKernel(
            [
                contiguous(args.up).reshaped([rows, hiddenDims]),
                contiguous(args.gate.asType(dtype)).reshaped([rows, hiddenDims]),
                contiguous(args.indices.asType(.int32)).reshaped([rows]),
                contiguous(args.gateScales.asType(.float32)),
                contiguous(args.upScales.asType(.float32)),
                contiguous(args.outScales.asType(.float32)),
                betas,
            ],
            template: [
                ("InT", dtype),
                ("HasUpBeta", situ.upBeta != nil ? 1 : 0),
            ],
            grid: (vecCols, rows, 1),
            threadGroup: (min(256, max(1, vecCols)), 1, 1),
            outputShapes: [args.up.shape],
            outputDTypes: [dtype]
        )[0]
    }

    private static func dispatchElem(
        up: MLXArray,
        gate: MLXArray,
        params: MLXArray,
        hasUpBeta: Bool
    ) -> MLXArray {
        let dtype = up.dtype
        let total = up.size
        let vecCount = (total + 3) / 4
        return elemKernel(
            [
                contiguous(up).reshaped([total]),
                contiguous(gate.asType(dtype)).reshaped([total]),
                contiguous(params),
            ],
            template: [
                ("InT", dtype),
                ("HasUpBeta", hasUpBeta ? 1 : 0),
            ],
            grid: (vecCount, 1, 1),
            threadGroup: (min(256, max(1, vecCount)), 1, 1),
            outputShapes: [up.shape],
            outputDTypes: [dtype]
        )[0]
    }
}

private enum Raon1SiTUMetal {
    static let header = """
        static inline float raon1_safe_tanh(float x) {
          if (x >= 20.0f) { return 1.0f; }
          if (x <= -20.0f) { return -1.0f; }
          return metal::tanh(x);
        }

        static inline float raon1_situ_eval(
          float u,
          float g,
          float gb,
          float ub,
          float gs,
          float us,
          float os,
          int has_up
        ) {
          const float gf = g * gs;
          const float uf = u * us;
          const float sig = (gf >= 0.0f)
            ? (1.0f / (1.0f + metal::exp(-gf)))
            : (metal::exp(gf) / (1.0f + metal::exp(gf)));
          const float act_g = gb * raon1_safe_tanh(gf / gb) * sig;
          const float act_u = (has_up != 0) ? (ub * raon1_safe_tanh(uf / ub)) : uf;
          return act_g * act_u * os;
        }
        """

    static let elemSource = """
        const int64_t base = int64_t(thread_position_in_grid.x) * 4;
        const int64_t total = int64_t(up_shape[0]);
        const float gb = params[0];
        const float ub = params[1];
        const float gs = params[2];
        const float us = params[3];
        const float os = params[4];
        for (int64_t k = 0; k < 4; ++k) {
          const int64_t idx = base + k;
          if (idx < total) {
            const float y = raon1_situ_eval(
              static_cast<float>(up[idx]),
              static_cast<float>(gate[idx]),
              gb, ub, gs, us, os, HasUpBeta
            );
            out[idx] = static_cast<InT>(y);
          }
        }
        """

    static let expertSource = """
        const int64_t col_base = int64_t(thread_position_in_grid.x) * 4;
        const int64_t row = int64_t(thread_position_in_grid.y);
        const int64_t hidden = int64_t(up_shape[1]);
        if (col_base >= hidden) { return; }

        const int32_t expert = indices[row];
        const int32_t num_experts = int32_t(gate_scales_shape[0]);
        if (expert < 0 || expert >= num_experts) { return; }
        const float gb = betas[0];
        const float ub = betas[1];
        const float gs = gate_scales[expert];
        const float us = up_scales[expert];
        const float os = out_scales[expert];
        const int64_t row_base = row * hidden + col_base;

        for (int64_t k = 0; k < 4; ++k) {
          if (col_base + k < hidden) {
            const int64_t idx = row_base + k;
            const float y = raon1_situ_eval(
              static_cast<float>(up[idx]),
              static_cast<float>(gate[idx]),
              gb, ub, gs, us, os, HasUpBeta
            );
            out[idx] = static_cast<InT>(y);
          }
        }
        """
}

extension Raon1SwitchGLU {
    private static func extractQuantizedSwitch(_ module: SwitchLinear) -> Raon1SwitchQProj? {
        guard ObjectIdentifier(type(of: module)) == ObjectIdentifier(QuantizedSwitchLinear.self),
              let qsw = module as? QuantizedSwitchLinear
        else {
            return nil
        }
        let params = Dictionary(uniqueKeysWithValues: qsw.parameters().flattened())
        guard params["bias"] == nil,
              let weight = params["weight"],
              let scales = params["scales"]
        else {
            return nil
        }
        let globalScale = qsw.globalScale ?? params["global_scale"]
        let numExperts = weight.dim(0)
        if let globalScale, globalScale.size != 1 && globalScale.size != numExperts {
            return nil
        }
        return Raon1SwitchQProj(
            weight: weight,
            scales: scales,
            biases: params["biases"],
            globalScale: globalScale,
            groupSize: qsw.groupSize,
            bits: qsw.bits,
            mode: qsw.mode
        )
    }

    private static func expertScaleVector(_ proj: Raon1SwitchQProj, numExperts: Int, unitScales: MLXArray) -> MLXArray {
        guard let gs = proj.globalScale else {
            return unitScales
        }
        let divided = gs.asType(.float32) / Float(448 * 6)
        if divided.size == numExperts {
            return divided.reshaped([numExperts])
        }
        return MLX.broadcast(divided.reshaped([1]), to: [numExperts])
    }

    private func resolvedFusedPlan(dtype: DType) -> Raon1SwitchGLUFusedPlan? {
        let canFoldDown = dtype == .bfloat16 || dtype == .float32
        if expertPlanChecked {
            guard let cached = cachedExpertPlan else { return nil }
            if cached.foldDown == (canFoldDown && cached.down != nil) {
                return cached
            }
        }
        guard let upQ = Self.extractQuantizedSwitch(upProj),
              let gateQ = Self.extractQuantizedSwitch(gateProj)
        else {
            cachedExpertPlan = nil
            expertPlanChecked = true
            return nil
        }
        let downQ = Self.extractQuantizedSwitch(downProj)
        guard upQ.globalScale != nil || gateQ.globalScale != nil || downQ?.globalScale != nil else {
            cachedExpertPlan = nil
            expertPlanChecked = true
            return nil
        }
        let numExperts = upQ.weight.dim(0)
        let foldDown = canFoldDown && downQ != nil
        let built = Raon1SwitchGLUFusedPlan(
            up: upQ,
            gate: gateQ,
            down: downQ,
            numExperts: numExperts,
            unitScales: MLXArray.ones([numExperts], dtype: .float32),
            foldDown: foldDown
        )
        cachedExpertPlan = built
        expertPlanChecked = true
        return built
    }

    func runFusedGlobalScaled(expanded: MLXArray, idx: MLXArray, sorted: Bool) -> MLXArray? {
        guard useFusedExpertScale, !training,
              Raon1SiTUKernel.canUse(dtype: expanded.dtype, upSize: expanded.size),
              let plan = resolvedFusedPlan(dtype: expanded.dtype)
        else {
            return nil
        }
        let upRaw = MLX.gatherQuantizedMM(
            expanded, plan.up.weight, scales: plan.up.scales, biases: plan.up.biases,
            rhsIndices: idx, transpose: true, groupSize: plan.up.groupSize,
            bits: plan.up.bits, mode: plan.up.mode, sortedIndices: sorted
        )
        let gateRaw = MLX.gatherQuantizedMM(
            expanded, plan.gate.weight, scales: plan.gate.scales, biases: plan.gate.biases,
            rhsIndices: idx, transpose: true, groupSize: plan.gate.groupSize,
            bits: plan.gate.bits, mode: plan.gate.mode, sortedIndices: sorted
        )
        let gateScales = Self.expertScaleVector(plan.gate, numExperts: plan.numExperts, unitScales: plan.unitScales)
        let upScales = Self.expertScaleVector(plan.up, numExperts: plan.numExperts, unitScales: plan.unitScales)
        let downScales = (plan.foldDown ? plan.down.map {
            Self.expertScaleVector($0, numExperts: plan.numExperts, unitScales: plan.unitScales)
        } : nil) ?? plan.unitScales
        let activated = Raon1SiTUKernel.runExpertScaled(
            Raon1SiTUExpertScaleArgs(
                up: upRaw, gate: gateRaw, indices: idx,
                gateScales: gateScales, upScales: upScales, outScales: downScales
            ),
            situ: situ
        )
        if plan.foldDown, let downQ = plan.down {
            return MLX.gatherQuantizedMM(
                activated, downQ.weight, scales: downQ.scales, biases: downQ.biases,
                rhsIndices: idx, transpose: true, groupSize: downQ.groupSize,
                bits: downQ.bits, mode: downQ.mode, sortedIndices: sorted
            )
        }
        return downProj(activated, idx, sortedIndices: sorted)
    }
}
