import MLX
import MLXLMCommon
import MLXNN

private let compiledWeightedMoESum: @Sendable (MLXArray, MLXArray) -> MLXArray = MLX.compile(
    shapeless: true
) { routed, weights in
    (routed.asType(.float32) * weights.expandedDimensions(axis: -1))
        .sum(axis: -2)
        .asType(routed.dtype)
}

private let compiledWeightedMoESumWithShared: @Sendable (MLXArray, MLXArray, MLXArray) -> MLXArray = MLX.compile(
    shapeless: true
) { routed, weights, shared in
    let routedSum = (routed.asType(.float32) * weights.expandedDimensions(axis: -1)).sum(axis: -2)
    return (routedSum + shared.asType(.float32)).asType(routed.dtype)
}

private let compiledSwiGLUScaled: @Sendable ([MLXArray]) -> [MLXArray] = MLX.compile(
    shapeless: true
) { args in
    let (gate, up, gScale, uScale, oScale) = (args[0], args[1], args[2], args[3], args[4])
    let g = gate.asType(.float32) * gScale
    let u = up.asType(.float32) * uScale
    return [(silu(g) * u * oScale).asType(up.dtype)]
}

package struct Raon1SiTU: Sendable, Equatable {
    package let gateBeta: Float
    package let upBeta: Float?

    package init(gateBeta: Float = 4.0, upBeta: Float? = 25.0) {
        self.gateBeta = gateBeta
        self.upBeta = upBeta
    }

    package func callAsFunction(up: MLXArray, gate: MLXArray, allowMetalKernel: Bool = true) -> MLXArray {
        if allowMetalKernel && up.shape == gate.shape && Raon1SiTUKernel.canUse(dtype: up.dtype, upSize: up.size) {
            return Raon1SiTUKernel.run(up: up, gate: gate, gateBeta: gateBeta, upBeta: upBeta)
        }
        let dtype = up.dtype
        let g = gate.asType(.float32)
        var u = up.asType(.float32)
        let activatedGate = gateBeta * tanh(g / gateBeta) * sigmoid(g)
        if let upBeta {
            u = upBeta * tanh(u / upBeta)
        }
        return (activatedGate * u).asType(dtype)
    }
}

package final class Raon1DenseMLP: Module, UnaryLayer {
    private let unitScale = Raon1ScalarOne()

    let useSiTU: Bool
    let situ: Raon1SiTU
    package var useFusedProjections: Bool = true

    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear
    private var cachedGateUp: Raon1FusedLinear?
    private var gateUpChecked = false

    package init(
        hiddenSize: Int,
        intermediateSize: Int,
        useSiTU: Bool,
        situ: Raon1SiTU = Raon1SiTU()
    ) {
        self.useSiTU = useSiTU
        self.situ = situ
        self._gateProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: false)
        self._upProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: false)
        self._downProj.wrappedValue = Linear(intermediateSize, hiddenSize, bias: false)
    }

    @discardableResult
    public override func update(
        parameters: ModuleParameters,
        verify: VerifyUpdate,
        path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        cachedGateUp = nil
        gateUpChecked = false
        return try super.update(parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    public override func updateModule(key: String, _ value: Any) throws {
        cachedGateUp = nil
        gateUpChecked = false
        try super.updateModule(key: key, value)
    }

    private func resolvedGateUp() -> Raon1FusedLinear? {
        guard useFusedProjections, !training else { return nil }
        if gateUpChecked { return cachedGateUp }
        cachedGateUp = Raon1FusedLinear.build([gateProj, upProj])
        gateUpChecked = true
        return cachedGateUp
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        if Device.defaultDevice() == .gpu && x.dtype != .float64 && !training,
           let fused = resolvedGateUp() {
            let gateUp = fused.callUnscaled(x)
            let parts = MLX.split(gateUp, parts: 2, axis: -1)
            let (gate, up) = (parts[0], parts[1])
            let foldDown = Raon1GlobalScaledLinear.canFoldOutputScale(downProj, dtype: x.dtype)
            let outScale = foldDown ? (Raon1GlobalScaledLinear.globalScaleArray(for: downProj) ?? unitScale.array) : unitScale.array
            let activated = applyScaledActivation(
                gate: gate,
                up: up,
                gateScale: fused.scale(at: 0),
                upScale: fused.scale(at: 1),
                outScale: outScale
            )
            return foldDown ? (downProj as! Raon1GlobalScaledLinear).callUnscaled(activated) : downProj(activated)
        }
        let gate = gateProj(x)
        let up = upProj(x)
        let activated = useSiTU ? situ(up: up, gate: gate, allowMetalKernel: !training) : (silu(gate) * up)
        return downProj(activated)
    }

    private func applyScaledActivation(
        gate: MLXArray,
        up: MLXArray,
        gateScale: MLXArray,
        upScale: MLXArray,
        outScale: MLXArray
    ) -> MLXArray {
        guard useSiTU else {
            return compiledSwiGLUScaled([gate, up, gateScale, upScale, outScale])[0]
        }
        if Raon1SiTUKernel.canUse(dtype: up.dtype, upSize: up.size) {
            return Raon1SiTUKernel.runScaled(
                up: up,
                gate: gate,
                situ: situ,
                scales: (gate: gateScale, up: upScale, out: outScale)
            )
        }
        let g = (gate.asType(.float32) * gateScale).asType(gate.dtype)
        let u = (up.asType(.float32) * upScale).asType(up.dtype)
        let act = situ(up: u, gate: g, allowMetalKernel: false)
        return (act.asType(.float32) * outScale).asType(up.dtype)
    }
}

package final class Raon1SwitchGLU: Module {
    package let situ: Raon1SiTU
    package var useFusedExpertScale: Bool = true

    @ModuleInfo(key: "up_proj") var upProj: SwitchLinear
    @ModuleInfo(key: "gate_proj") var gateProj: SwitchLinear
    @ModuleInfo(key: "down_proj") var downProj: SwitchLinear
    var cachedExpertPlan: Raon1SwitchGLUFusedPlan?
    var expertPlanChecked = false

    package init(
        inputDims: Int,
        hiddenDims: Int,
        numExperts: Int,
        situ: Raon1SiTU = Raon1SiTU(),
        bias: Bool = false
    ) {
        self.situ = situ
        self._upProj.wrappedValue = SwitchLinear(
            inputDims: inputDims,
            outputDims: hiddenDims,
            numExperts: numExperts,
            bias: bias
        )
        self._gateProj.wrappedValue = SwitchLinear(
            inputDims: inputDims,
            outputDims: hiddenDims,
            numExperts: numExperts,
            bias: bias
        )
        self._downProj.wrappedValue = SwitchLinear(
            inputDims: hiddenDims,
            outputDims: inputDims,
            numExperts: numExperts,
            bias: bias
        )
    }

    @discardableResult
    public override func update(
        parameters: ModuleParameters,
        verify: VerifyUpdate,
        path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        cachedExpertPlan = nil
        expertPlanChecked = false
        return try super.update(parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    public override func updateModule(key: String, _ value: Any) throws {
        cachedExpertPlan = nil
        expertPlanChecked = false
        try super.updateModule(key: key, value)
    }

    package func callAsFunction(_ x: MLXArray, _ indices: MLXArray) -> MLXArray {
        var expanded = MLX.expandedDimensions(x, axes: [-2, -3])
        let doSort = indices.size >= 64
        var idx = indices
        var inverseOrder = MLXArray()
        if doSort {
            (expanded, idx, inverseOrder) = gatherSort(x: expanded, indices: indices)
        }
        var out: MLXArray
        if let fused = runFusedGlobalScaled(expanded: expanded, idx: idx, sorted: doSort) {
            out = fused
        } else {
            let up = upProj(expanded, idx, sortedIndices: doSort)
            let gate = gateProj(expanded, idx, sortedIndices: doSort)
            out = downProj(situ(up: up, gate: gate, allowMetalKernel: !training), idx, sortedIndices: doSort)
        }
        if doSort {
            out = scatterUnsort(x: out, invOrder: inverseOrder, shape: indices.shape)
        }
        return out.squeezed(axis: -2)
    }
}

package final class Raon1SigmoidRouter: Module {
    package let topK: Int
    package let renormalize: Bool
    package let routedScalingFactor: Float
    package var useFusedRouterKernel: Bool = true

    @ParameterInfo(key: "weight") var weight: MLXArray
    @ParameterInfo(key: "e_score_correction_bias") var bias: MLXArray
    private var cachedWeightT: MLXArray?
    private var cachedBiasF32: MLXArray?

    package init(
        hiddenSize: Int,
        numExperts: Int,
        topK: Int = 6,
        renormalize: Bool = true,
        routedScalingFactor: Float = 1.0
    ) {
        self.topK = topK
        self.renormalize = renormalize
        self.routedScalingFactor = routedScalingFactor
        self._weight.wrappedValue = MLXArray.zeros([numExperts, hiddenSize], dtype: .float32)
        self._bias.wrappedValue = MLXArray.zeros([numExperts], dtype: .float32)
    }

    @discardableResult
    public override func update(
        parameters: ModuleParameters,
        verify: VerifyUpdate,
        path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        cachedWeightT = nil
        cachedBiasF32 = nil
        return try super.update(parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    public override func updateModule(key: String, _ value: Any) throws {
        cachedWeightT = nil
        cachedBiasF32 = nil
        try super.updateModule(key: key, value)
    }

    private func resolvedParameters() -> (weightT: MLXArray, biasF32: MLXArray) {
        if !training, let cachedWeightT, let cachedBiasF32 {
            return (cachedWeightT, cachedBiasF32)
        }
        let weightT = weight.asType(.float32).T
        let biasF32 = bias.asType(.float32)
        if !training {
            cachedWeightT = weightT
            cachedBiasF32 = biasF32
        }
        return (weightT, biasF32)
    }

    package func callAsFunction(
        _ x: MLXArray,
        layerIdx: Int = 0,
        probe: (any ForwardProbe)? = nil
    ) -> (indices: MLXArray, weights: MLXArray) {
        let (weightT, biasF32) = resolvedParameters()
        let logits = matmul(x.asType(.float32), weightT)
        let numExperts = biasF32.dim(0)
        let k = min(topK, numExperts)
        let canUseKernel = useFusedRouterKernel
            && probe == nil
            && !training
            && Device.defaultDevice() == .gpu
            && x.size > 0
            && numExperts > 0
            && numExperts <= 256
            && k > 0
            && k <= 16
        if canUseKernel {
            let leading = Array(logits.shape.dropLast())
            let nTokens = logits.size / numExperts
            let out = Raon1MoERouterKernel.run(
                logits: logits.reshaped(nTokens, numExperts),
                bias: biasF32,
                topK: k,
                renormalize: renormalize,
                routedScalingFactor: routedScalingFactor
            )
            return (
                out.indices.reshaped(leading + [k]),
                out.weights.reshaped(leading + [k])
            )
        }
        var scores = sigmoid(logits)
        var ranked = scores + biasF32
        if let probe {
            probe.routerLogits(layer: layerIdx, logits)
            if let mask = probe.expertMask(layer: layerIdx) {
                let active = mask .> 0
                scores = MLX.where(active, scores, MLXArray(Float(0), dtype: .float32))
                ranked = MLX.where(active, ranked, MLXArray(-Float.infinity, dtype: .float32))
            }
        }
        let indices = stopGradient(argSort(-ranked, axis: -1)[.ellipsis, ..<k]).asType(.int32)
        var selected = takeAlong(scores, indices, axis: -1)
        if renormalize {
            let denominator = selected.sum(axis: -1, keepDims: true) + MLXArray(Float(1e-20), dtype: .float32)
            selected = selected / denominator
        }
        let weights = selected * routedScalingFactor
        probe?.routerTopK(layer: layerIdx, indices: indices, gates: weights)
        return (indices, weights)
    }
}

private enum Raon1MoERouterKernel {
    private static let topKKernel = MLXFast.metalKernel(
        name: "raon1_sigmoid_topk",
        inputNames: ["logits", "bias", "scale_arr"],
        outputNames: ["indices", "weights"],
        source: Raon1MoEMetal.topKSource
    )

    static func run(
        logits: MLXArray,
        bias: MLXArray,
        topK: Int,
        renormalize: Bool,
        routedScalingFactor: Float
    ) -> (indices: MLXArray, weights: MLXArray) {
        let nTokens = logits.dim(0)
        let numExperts = logits.dim(1)
        let out = topKKernel(
            [contiguous(logits), contiguous(bias), MLXArray([routedScalingFactor])],
            template: [
                ("E", numExperts),
                ("K", topK),
                ("Renorm", renormalize ? 1 : 0),
            ],
            grid: (32, nTokens, 1),
            threadGroup: (32, 1, 1),
            outputShapes: [[nTokens, topK], [nTokens, topK]],
            outputDTypes: [.int32, .float32]
        )
        return (out[0], out[1])
    }
}

private enum Raon1MoEMetal {
    static let topKSource = """
        const uint lane = uint(thread_index_in_simdgroup);
        const uint tok = uint(thread_position_in_grid.y);
        auto lp = logits + size_t(tok) * size_t(E);

        float my_score[8];
        float my_rank[8];
        uint my_idx[8];
        bool my_avail[8];
        for (int s = 0; s < 8; ++s) {
          uint e = lane + uint(s) * 32u;
          if (e < uint(E)) {
            float x = lp[e];
            float sc = (x >= 0.0f) ? (1.0f / (1.0f + metal::exp(-x))) : (metal::exp(x) / (1.0f + metal::exp(x)));
            my_score[s] = sc;
            my_rank[s] = sc + bias[e];
            my_idx[s] = e;
            my_avail[s] = true;
          } else {
            my_score[s] = 0.0f;
            my_rank[s] = -INFINITY;
            my_idx[s] = 0xFFFFFFFFu;
            my_avail[s] = false;
          }
        }

        float chosen_score[16];
        int chosen_idx[16];
        for (int sel = 0; sel < K; ++sel) {
          float best_val = -INFINITY;
          uint best_i = 0xFFFFFFFFu;
          for (int s = 0; s < 8; ++s) {
            if (my_avail[s] && !isnan(my_rank[s])) {
              if (best_i == 0xFFFFFFFFu || my_rank[s] > best_val) {
                best_val = my_rank[s];
                best_i = my_idx[s];
              }
            }
          }
          const bool has_best = (best_i != 0xFFFFFFFFu);
          const float g_max = simd_max(has_best ? best_val : -INFINITY);
          uint g_idx = simd_min((has_best && best_val == g_max) ? best_i : 0xFFFFFFFFu);
          if (g_idx == 0xFFFFFFFFu) {
            uint fallback_i = 0xFFFFFFFFu;
            for (int s = 0; s < 8; ++s) {
              if (my_avail[s]) {
                fallback_i = my_idx[s];
                break;
              }
            }
            g_idx = simd_min(fallback_i);
          }
          float hit_score = 0.0f;
          for (int s = 0; s < 8; ++s) {
            if (my_avail[s] && my_idx[s] == g_idx) {
              hit_score = my_score[s];
              my_avail[s] = false;
            }
          }
          const float g_score = simd_sum(hit_score);
          if (lane == 0) {
            chosen_idx[sel] = int(g_idx);
            chosen_score[sel] = g_score;
          }
        }

        if (lane == 0) {
          float inv_sum = 1.0f;
          if (Renorm != 0) {
            float denom = 1e-20f;
            for (int sel = 0; sel < K; ++sel) {
              denom += chosen_score[sel];
            }
            inv_sum = 1.0f / denom;
          }
          const float r_scale = scale_arr[0];
          device int* oi = indices + size_t(tok) * size_t(K);
          device float* ow = weights + size_t(tok) * size_t(K);
          for (int sel = 0; sel < K; ++sel) {
            oi[sel] = chosen_idx[sel];
            ow[sel] = chosen_score[sel] * inv_sum * r_scale;
          }
        }
        """
}

package struct Raon1MoESpec: Sendable, Equatable {
    package var hiddenSize: Int
    package var moeIntermediateSize: Int
    package var numExperts: Int
    package var numExpertsPerToken: Int
    package var numSharedExperts: Int
    package var routedScalingFactor: Float
    package var renormalize: Bool
    package var isSteeringLayer: Bool
    package var situ: Raon1SiTU

    package init(
        hiddenSize: Int,
        moeIntermediateSize: Int,
        numExperts: Int,
        numExpertsPerToken: Int = 6,
        numSharedExperts: Int = 1,
        routedScalingFactor: Float = 1.0
    ) {
        self.hiddenSize = hiddenSize
        self.moeIntermediateSize = moeIntermediateSize
        self.numExperts = numExperts
        self.numExpertsPerToken = numExpertsPerToken
        self.numSharedExperts = numSharedExperts
        self.routedScalingFactor = routedScalingFactor
        self.renormalize = true
        self.isSteeringLayer = false
        self.situ = Raon1SiTU()
    }

    package func with(
        renormalize: Bool,
        isSteeringLayer: Bool,
        situ: Raon1SiTU = Raon1SiTU()
    ) -> Self {
        var copy = self
        copy.renormalize = renormalize
        copy.isSteeringLayer = isSteeringLayer
        copy.situ = situ
        return copy
    }
}

package final class Raon1MoEBlock: Module, UnaryLayer {
    package let layerIdx: Int

    @ModuleInfo(key: "gate") var gate: Raon1SigmoidRouter
    @ModuleInfo(key: "experts") var experts: Raon1SwitchGLU
    @ModuleInfo(key: "shared_experts") var sharedExperts: Raon1DenseMLP?
    @ParameterInfo(key: "reasoning_effort_steering") var steering: MLXArray?

    package init(_ spec: Raon1MoESpec, layerIdx: Int = 0) {
        self.layerIdx = layerIdx
        self._gate.wrappedValue = Raon1SigmoidRouter(
            hiddenSize: spec.hiddenSize,
            numExperts: spec.numExperts,
            topK: spec.numExpertsPerToken,
            renormalize: spec.renormalize,
            routedScalingFactor: spec.routedScalingFactor
        )
        self._experts.wrappedValue = Raon1SwitchGLU(
            inputDims: spec.hiddenSize,
            hiddenDims: spec.moeIntermediateSize,
            numExperts: spec.numExperts,
            situ: spec.situ,
            bias: false
        )
        if spec.numSharedExperts > 0 {
            self._sharedExperts.wrappedValue = Raon1DenseMLP(
                hiddenSize: spec.hiddenSize,
                intermediateSize: spec.moeIntermediateSize * spec.numSharedExperts,
                useSiTU: true,
                situ: spec.situ
            )
        }
        if spec.isSteeringLayer {
            self._steering.wrappedValue = MLXArray.zeros([spec.hiddenSize], dtype: .float32)
        }
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        callAsFunction(x, alpha: nil, probe: nil)
    }

    package func callAsFunction(
        _ x: MLXArray,
        alpha: MLXArray?,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        let (indices, weights) = gate(x, layerIdx: layerIdx, probe: probe)
        let routed = experts(x, indices)
        let useGPUCompiled = Device.defaultDevice() == .gpu && routed.dtype != .float64
        var out: MLXArray
        if let sharedExperts {
            let sharedOut = sharedExperts(x)
            out = useGPUCompiled
                ? compiledWeightedMoESumWithShared(routed, weights, sharedOut)
                : ((routed.asType(.float32) * weights.expandedDimensions(axis: -1)).sum(axis: -2) + sharedOut.asType(.float32)).asType(x.dtype)
        } else {
            out = useGPUCompiled
                ? compiledWeightedMoESum(routed, weights)
                : (routed.asType(.float32) * weights.expandedDimensions(axis: -1)).sum(axis: -2).asType(x.dtype)
        }
        guard let alpha, let steering else {
            return out
        }
        let alphaF32 = alpha.asType(.float32)
        let alphaBroadcast: MLXArray = switch alphaF32.ndim {
        case 0, out.ndim:
            alphaF32
        default:
            alphaF32.reshaped([alphaF32.dim(0)] + Array(repeating: 1, count: max(1, out.ndim - 1)))
        }
        let steered = (out.asType(.float32) + alphaBroadcast * steering.asType(.float32)).asType(out.dtype)
        return MLX.where(alphaBroadcast .!= 0, steered, out)
    }
}
