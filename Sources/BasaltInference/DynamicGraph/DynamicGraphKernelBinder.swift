import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public final class DynamicMLPBlock: Module, UnaryLayer {
    public let variant: MLPVariant
    public let layout: MLPProjectionLayout

    @ModuleInfo(key: "gate_proj") public var gateProj: Linear?
    @ModuleInfo(key: "up_proj") public var upProj: Linear?
    @ModuleInfo(key: "down_proj") public var downProj: Linear
    @ModuleInfo(key: "gate_up_proj") public var gateUpProj: Linear?

    public init(dModel: Int, intermediateSize: Int, variant: MLPVariant, layout: MLPProjectionLayout, bias: Bool = false) {
        self.variant = variant
        self.layout = layout
        if layout == .fusedGateUpDown {
            self._gateUpProj.wrappedValue = Linear(dModel, intermediateSize * 2, bias: bias)
        } else if layout == .twoLayerStandard {
            self._upProj.wrappedValue = Linear(dModel, intermediateSize, bias: bias)
        } else {
            self._gateProj.wrappedValue = Linear(dModel, intermediateSize, bias: bias)
            self._upProj.wrappedValue = Linear(dModel, intermediateSize, bias: bias)
        }
        self._downProj.wrappedValue = Linear(intermediateSize, dModel, bias: bias)
        super.init()
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        if layout == .twoLayerStandard, let upProj {
            let activated = variant == .geglu ? geluApproximate(upProj(x)) : silu(upProj(x))
            return downProj(activated)
        }
        let gateVal: MLXArray
        let upVal: MLXArray
        if layout == .fusedGateUpDown, let gateUpProj {
            let parts = gateUpProj(x).split(parts: 2, axis: -1)
            (gateVal, upVal) = (parts[0], parts[1])
        } else if let gateProj, let upProj {
            (gateVal, upVal) = (gateProj(x), upProj(x))
        } else {
            return x
        }
        let activated = variant == .geglu ? geluApproximate(gateVal) : silu(gateVal)
        return downProj(activated * upVal)
    }
}

public final class DynamicGatedDeltaBlock: Module {
    public let hiddenSize: Int
    public let numVHeads: Int
    public let numKHeads: Int
    public let headKDim: Int
    public let headVDim: Int
    public let keyDim: Int
    public let valueDim: Int
    public let convKernelSize: Int
    public let convDim: Int
    public var useFastPathKernel: Bool = true

    @ModuleInfo(key: "conv1d") public var conv1d: Conv1d
    @ModuleInfo(key: "in_proj_qkv") public var inProjQKV: Linear
    @ModuleInfo(key: "in_proj_z") public var inProjZ: Linear
    @ModuleInfo(key: "in_proj_b") public var inProjB: Linear
    @ModuleInfo(key: "in_proj_a") public var inProjA: Linear
    @ParameterInfo(key: "dt_bias") public var dtBias: MLXArray
    @ParameterInfo(key: "A_log") public var aLog: MLXArray
    @ModuleInfo(key: "norm") public var norm: DynamicGatedRMSNorm
    @ModuleInfo(key: "out_proj") public var outProj: Linear

    public init(dModel: Int, spec: RecurrenceSpec, eps: Float) {
        let (hk, dk, dv, convK) = (max(1, spec.numKeyHeads ?? 2), max(1, spec.keyHeadDim ?? 16), max(1, spec.valueHeadDim ?? 16), max(1, spec.convKernelSize ?? 4))
        let hv = max(hk, spec.numValueHeads ?? 4)
        (self.hiddenSize, self.numKHeads, self.numVHeads) = (dModel, hk, hv)
        (self.headKDim, self.headVDim, self.convKernelSize) = (dk, dv, convK)
        (self.keyDim, self.valueDim) = (hk * dk, hv * dv)
        self.convDim = self.keyDim * 2 + self.valueDim
        self._conv1d.wrappedValue = Conv1d(inputChannels: self.convDim, outputChannels: self.convDim, kernelSize: convK, groups: self.convDim, bias: false)
        self._inProjQKV.wrappedValue = Linear(dModel, self.convDim, bias: false)
        self._inProjZ.wrappedValue = Linear(dModel, self.valueDim, bias: false)
        self._inProjB.wrappedValue = Linear(dModel, hv, bias: false)
        self._inProjA.wrappedValue = Linear(dModel, hv, bias: false)
        self._dtBias.wrappedValue = MLXArray.ones([hv])
        self._aLog.wrappedValue = MLXArray.zeros([hv])
        self._norm.wrappedValue = DynamicGatedRMSNorm(dimensions: dv, eps: eps)
        self._outProj.wrappedValue = Linear(self.valueDim, dModel, bias: false)
        super.init()
    }

    public func callAsFunction(_ x: MLXArray, mask: MLXArray? = nil, cache: MambaCache? = nil) -> MLXArray {
        let (batch, steps) = (x.dim(0), x.dim(1))
        var qkv = inProjQKV(x)
        let z = inProjZ(x).reshaped(batch, steps, numVHeads, headVDim)
        let (b, a) = (inProjB(x), inProjA(x))
        if let mask { qkv = MLX.where(mask[.ellipsis, .newAxis], qkv, 0) }
        let convState = cache?[0] ?? MLXArray.zeros([batch, max(0, convKernelSize - 1), convDim], dtype: qkv.dtype)
        let convInput = convKernelSize > 1 ? concatenated([convState, qkv], axis: 1) : qkv
        let convOut = silu(conv1d(convInput))
        let nextConv = convKernelSize > 1 ? contiguous(convInput[0..., (-(convKernelSize - 1))..., 0...]) : convState
        let splitQKV = MLX.split(convOut, indices: [keyDim, 2 * keyDim], axis: -1)
        let q = splitQKV[0].reshaped(batch, steps, numKHeads, headKDim)
        let k = splitQKV[1].reshaped(batch, steps, numKHeads, headKDim)
        let v = splitQKV[2].reshaped(batch, steps, numVHeads, headVDim)
        let invScale = pow(Float(headKDim), -0.5)
        let qNormed = MLXArray(pow(invScale, 2)).asType(q.dtype) * MLXFast.rmsNorm(q, weight: MLXArray.mlxNone, eps: 1e-6)
        let kNormed = MLXArray(invScale).asType(k.dtype) * MLXFast.rmsNorm(k, weight: MLXArray.mlxNone, eps: 1e-6)
        let inputs = GatedDeltaInputs.fromQwen35(
            queries: qNormed, keys: kNormed, values: v,
            gate: Qwen35GatedDeltaGate(a: a, b: b, aLog: aLog, dtBias: dtBias)
        ).withInitialState(cache?[1]).withMask(mask)
        let stepPair = executeStep(inputs)
        if let cache {
            cache[0] = nextConv
            cache[1] = stepPair.state
            cache.advance(steps)
        }
        return outProj(norm(stepPair.output, gate: z).reshaped(batch, steps, -1))
    }

    private func executeStep(_ inputs: GatedDeltaInputs) -> (output: MLXArray, state: MLXArray) {
        if useFastPathKernel, let res = try? GatedDeltaFastPath.update(inputs) { return res }
        if let ref = try? GatedDeltaFastPath.gatedDeltaStepReference(inputs) { return ref }
        return (inputs.values, inputs.initialState ?? MLXArray.zeros([1]))
    }
}

public final class DynamicMoEBlock: Module, UnaryLayer {
    public let numExperts: Int
    public let topK: Int
    public let normTopkProb: Bool
    public let hasRouterCorrectionBias: Bool
    public let routedScalingFactor: Float?
    public var useFusedRouterKernel: Bool = true
    public var lastRouterIndices: MLXArray?
    public var lastRouterWeights: MLXArray?

    @ModuleInfo(key: "gate") public var gate: Linear
    @ParameterInfo(key: "e_score_correction_bias") public var scoreBias: MLXArray?
    @ModuleInfo(key: "switch_mlp") public var switchMLP: SwitchGLU?
    @ModuleInfo(key: "experts") public var indexedExperts: [DynamicMLPBlock]
    @ModuleInfo(key: "shared_expert") public var sharedExpert: DynamicMLPBlock?
    @ModuleInfo(key: "shared_expert_gate") public var sharedExpertGate: Linear?

    public init(dModel: Int, spec: MoESpec, mlpVariant: MLPVariant, hints: DynamicRuntimeHints) {
        let inter = spec.moeIntermediateSize ?? (dModel * 2)
        self.numExperts = max(1, spec.numExperts)
        self.topK = max(1, min(self.numExperts, spec.numExpertsPerToken ?? 2))
        self.normTopkProb = true
        self.hasRouterCorrectionBias = spec.hasRouterCorrectionBias
        self.routedScalingFactor = hints.routedScalingFactor
        self._gate.wrappedValue = Linear(dModel, self.numExperts, bias: false)
        self._scoreBias.wrappedValue = spec.hasRouterCorrectionBias ? MLXArray.zeros([self.numExperts]) : nil
        if spec.expertLayout == .indexedExperts {
            self._switchMLP.wrappedValue = nil
            self._indexedExperts.wrappedValue = (0 ..< self.numExperts).map { _ in
                DynamicMLPBlock(dModel: dModel, intermediateSize: inter, variant: mlpVariant, layout: .splitGateUpDown, bias: false)
            }
        } else {
            self._switchMLP.wrappedValue = SwitchGLU(inputDims: dModel, hiddenDims: inter, numExperts: self.numExperts)
            self._indexedExperts.wrappedValue = []
        }
        if spec.routingKind == .sparsePlusShared, spec.numSharedExperts > 0 {
            self._sharedExpert.wrappedValue = DynamicMLPBlock(
                dModel: dModel, intermediateSize: inter * spec.numSharedExperts,
                variant: mlpVariant, layout: .splitGateUpDown, bias: false
            )
            self._sharedExpertGate.wrappedValue = spec.hasSharedExpertGate ? Linear(dModel, 1, bias: false) : nil
        }
        super.init()
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let routed = routeTokens(logits: gate(x))
        (lastRouterIndices, lastRouterWeights) = (routed.indices, routed.weights)
        var combined = switchMLP.map { weightedExpertSum($0(x, routed.indices), routed.weights) }
            ?? runIndexedExperts(x, indices: routed.indices, weights: routed.weights)
        if let routedScalingFactor { combined = combined * routedScalingFactor }
        if let sharedExpert {
            var sharedOut = sharedExpert(x)
            if let sharedExpertGate { sharedOut = sigmoid(sharedExpertGate(x)) * sharedOut }
            combined = combined + sharedOut
        }
        return combined
    }

    private func routeTokens(logits: MLXArray) -> FusedMoERouterOutput {
        if hasRouterCorrectionBias {
            let (idx, w) = sigmoidBiasRouterTopK(logits, bias: scoreBias, k: topK, normalize: normTopkProb, fused: useFusedRouterKernel)
            return FusedMoERouterOutput(indices: idx, weights: w)
        }
        return useFusedRouterKernel
            ? FusedMoERouterKernel.route(logits, k: topK, normTopkProb: normTopkProb, softmaxBeforeTopK: true)
            : FusedMoERouterKernel.reference(logits, k: topK, normTopkProb: normTopkProb, softmaxBeforeTopK: true)
    }

    private func runIndexedExperts(_ x: MLXArray, indices: MLXArray, weights: MLXArray) -> MLXArray {
        var acc = MLXArray.zeros(like: x)
        let idxFlat = indices.reshaped(-1, topK)
        let wFlat = weights.reshaped(-1, topK)
        let xFlat = x.reshaped(-1, x.dim(-1))
        eval(idxFlat)
        for expertID in Set(idxFlat.asArray(Int32.self).map(Int.init)).sorted() where expertID >= 0 && expertID < indexedExperts.count {
            let expertOut = indexedExperts[expertID](xFlat)
            let tokenWeight = ((idxFlat .== Int32(expertID)).asType(wFlat.dtype) * wFlat).sum(axis: -1, keepDims: true).asType(expertOut.dtype)
            acc = acc + (expertOut * tokenWeight).reshaped(x.shape)
        }
        return acc
    }
}

public enum DynamicGraphKernelBinder {
    public static func bind(
        model: DynamicGraphModel,
        plan: DynamicGraphPlan,
        descriptors: [TensorDescriptor] = [],
        options: DynamicKernelBindingOptions = .default
    ) throws(BasaltError) -> DynamicKernelBindingReport {
        let index = DescriptorIndex.build(from: descriptors)
        var targets: [DynamicKernelBindingTarget] = []
        var coldExpertLayers: [Int] = []
        let updates = try bindLeafModules(model: model, index: index, plan: plan, options: options, targets: &targets)
        if !updates.isEmpty {
            try FlintModel.applyLeafModuleUpdatesChecked(updates, in: model)
            model.invalidateCompiledTraces()
        }
        bindLayerKernels(model: model, options: options, targets: &targets, coldExpertLayers: &coldExpertLayers)
        return DynamicKernelBindingReport(
            targets: targets,
            activeTowers: plan.activeTowers.map(\.modality),
            skippedTowers: plan.inactiveTowers.map(\.modality),
            coldExpertLayers: coldExpertLayers
        )
    }
}

extension DynamicGraphKernelBinder {
    private static func bindLeafModules(
        model: DynamicGraphModel,
        index: DescriptorIndex,
        plan: DynamicGraphPlan,
        options: DynamicKernelBindingOptions,
        targets: inout [DynamicKernelBindingTarget]
    ) throws(BasaltError) -> [(String, Module)] {
        var updates: [(String, Module)] = []
        for (path, leaf) in model.leafModules().flattened().sorted(by: { $0.0 < $1.0 }) {
            let layerIdx = extractLayerIndex(from: path)
            if let linear = leaf as? Linear, !(linear is any Quantized) {
                if let bound = try bindLinear(path: path, linear: linear, index: index, plan: plan, options: options) {
                    updates.append((path, bound.module))
                    targets.append(bound.target)
                } else {
                    targets.append(DynamicKernelBindingTarget(
                        modulePath: path, layerIndex: layerIdx, selectedKernel: .denseLinear, reason: "dense Linear projection"
                    ))
                }
            } else if let sw = leaf as? SwitchLinear, !(sw is any Quantized) {
                if let bound = try bindSwitchLinear(path: path, switchLinear: sw, index: index, plan: plan, options: options) {
                    updates.append((path, bound.module))
                    targets.append(bound.target)
                } else {
                    targets.append(DynamicKernelBindingTarget(
                        modulePath: path, layerIndex: layerIdx, selectedKernel: .denseLinear, reason: "dense SwitchLinear expert projection"
                    ))
                }
            }
        }
        return updates
    }

    private static func bindLayerKernels(
        model: DynamicGraphModel,
        options: DynamicKernelBindingOptions,
        targets: inout [DynamicKernelBindingTarget],
        coldExpertLayers: inout [Int]
    ) {
        for layer in model.model.layers {
            let idx = layer.layerIndex
            if let attn = layer.selfAttn {
                let kind: DynamicKernelKind = attn.layout == .latentMLA ? .mlaLatent : .standardAttention
                targets.append(DynamicKernelBindingTarget(
                    modulePath: "model.layers.\(idx).self_attn", layerIndex: idx, selectedKernel: kind,
                    reason: attn.layout == .latentMLA ? "MLA latent cache attention" : "SDPA attention (\(attn.variant.rawValue))"
                ))
            }
            if let gdn = layer.linearAttn {
                gdn.useFastPathKernel = options.preferGatedDeltaFastPath
                targets.append(DynamicKernelBindingTarget(
                    modulePath: "model.layers.\(idx).linear_attn", layerIndex: idx, selectedKernel: .gatedDeltaFastPath,
                    reason: options.preferGatedDeltaFastPath ? "GatedDeltaFastPath Metal/MLX kernel" : "GatedDelta step reference"
                ))
            }
            if let moe = layer.mlp as? DynamicMoEBlock {
                let useFused = options.preferFusedMoERouter && !moe.hasRouterCorrectionBias
                moe.useFusedRouterKernel = useFused
                targets.append(DynamicKernelBindingTarget(
                    modulePath: "model.layers.\(idx).mlp.router", layerIndex: idx, selectedKernel: .fusedMoERouter,
                    reason: useFused ? "FusedMoERouterKernel top-\(moe.topK) softmax" : "sigmoid-bias MoE router (top-\(moe.topK))"
                ))
                if options.lazyMoEExperts { coldExpertLayers.append(idx) }
            }
        }
    }

    private static func bindLinear(
        path: String,
        linear: Linear,
        index: DescriptorIndex,
        plan: DynamicGraphPlan,
        options: DynamicKernelBindingOptions
    ) throws(BasaltError) -> (module: Module, target: DynamicKernelBindingTarget)? {
        let siblings = index.siblings(for: path)
        let layerIdx = extractLayerIndex(from: path)
        if let macaqSpec = resolveMACaQSpec(path: path, inputs: linear.shape.1, siblings: siblings, plan: plan, options: options) {
            try validateLinearWidth(linear.shape.1, groupSize: macaqSpec.groupSize, extraBlock: macaqSpec.hadamardBlock, path: path)
            let target = DynamicKernelBindingTarget(
                modulePath: path, layerIndex: layerIdx, selectedKernel: .macaq,
                quantization: DynamicBindingQuantization(scheme: .macaq, bits: macaqSpec.bits, groupSize: macaqSpec.groupSize),
                reason: "MACaQ block-Hadamard (\(macaqSpec.hadamardBlock)) quantized linear"
            )
            return (MACaQQuantizedLinear(replacing: linear, spec: macaqSpec), target)
        }
        if let fqSpec = resolveFlatQuantSpec(path: path, linear: linear, siblings: siblings, plan: plan, options: options) {
            try validateLinearWidth(linear.shape.1, groupSize: fqSpec.groupSize, extraBlock: fqSpec.d1 * fqSpec.d2, path: path)
            let target = DynamicKernelBindingTarget(
                modulePath: path, layerIndex: layerIdx, selectedKernel: .flatQuant,
                quantization: DynamicBindingQuantization(scheme: .flatquant, bits: fqSpec.bits, groupSize: fqSpec.groupSize),
                reason: "FlatQuant Kronecker (\(fqSpec.d1)x\(fqSpec.d2)) quantized linear"
            )
            return (FlatQuantLinear.placeholder(replacing: linear, spec: fqSpec), target)
        }
        if let lirSpec = resolveLIRQuantSpec(path: path, linear: linear, siblings: siblings, plan: plan, options: options) {
            try validateLinearWidth(linear.shape.1, groupSize: lirSpec.groupSize, extraBlock: 32, path: path)
            let target = DynamicKernelBindingTarget(
                modulePath: path, layerIndex: layerIdx, selectedKernel: .lirQuant,
                quantization: DynamicBindingQuantization(scheme: .lirquant, bits: lirSpec.bits, groupSize: lirSpec.groupSize),
                reason: "LIRQuant Givens-WHT quantized linear"
            )
            return (LIRQuantLinear.placeholder(replacing: linear, spec: lirSpec), target)
        }
        return try bindStandardQuantizedLinear(path: path, linear: linear, siblings: siblings, plan: plan)
    }

    private static func bindStandardQuantizedLinear(
        path: String,
        linear: Linear,
        siblings: [TensorDescriptor],
        plan: DynamicGraphPlan
    ) throws(BasaltError) -> (module: Module, target: DynamicKernelBindingTarget)? {
        guard let resolved = resolveStandardScheme(siblings: siblings, hint: plan.spec.quantization) else { return nil }
        let (outputs, inputs) = linear.shape
        try validateLinearWidth(inputs, groupSize: resolved.groupSize, extraBlock: 1, path: path)
        let req = QuantizedShellRequest(
            experts: 1, outputs: outputs, inputs: inputs, bias: linear.bias,
            resolved: resolved, hasPrepackedTensors: !siblings.isEmpty
        )
        let module = makeQuantizedLinearShell(req, existingWeight: linear.weight)
        let target = DynamicKernelBindingTarget(
            modulePath: path, layerIndex: extractLayerIndex(from: path), selectedKernel: resolved.kernelKind,
            quantization: DynamicBindingQuantization(scheme: resolved.scheme, bits: resolved.bits, groupSize: resolved.groupSize),
            reason: resolved.reason
        )
        return (module, target)
    }
}

extension DynamicGraphKernelBinder {
    private static func bindSwitchLinear(
        path: String,
        switchLinear: SwitchLinear,
        index: DescriptorIndex,
        plan: DynamicGraphPlan,
        options: DynamicKernelBindingOptions
    ) throws(BasaltError) -> (module: Module, target: DynamicKernelBindingTarget)? {
        let siblings = index.siblings(for: path)
        let layerIdx = extractLayerIndex(from: path)
        let flat = Dictionary(switchLinear.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        guard let wShape = flat["weight"]?.shape, wShape.count == 3 else { return nil }
        let (experts, outputs, inputs) = (wShape[0], wShape[1], wShape[2])
        if let macaqSpec = resolveMACaQSpec(path: path, inputs: inputs, siblings: siblings, plan: plan, options: options) {
            try validateLinearWidth(inputs, groupSize: macaqSpec.groupSize, extraBlock: macaqSpec.hadamardBlock, path: path)
            let target = DynamicKernelBindingTarget(
                modulePath: path, layerIndex: layerIdx, selectedKernel: .macaq,
                quantization: DynamicBindingQuantization(scheme: .macaq, bits: macaqSpec.bits, groupSize: macaqSpec.groupSize),
                reason: "MACaQ SwitchLinear (\(experts) experts)"
            )
            return (MACaQSwitchLinear(replacing: switchLinear, spec: macaqSpec), target)
        }
        guard let resolved = resolveStandardScheme(siblings: siblings, hint: plan.spec.quantization) else { return nil }
        try validateLinearWidth(inputs, groupSize: resolved.groupSize, extraBlock: 1, path: path)
        let req = QuantizedShellRequest(
            experts: experts, outputs: outputs, inputs: inputs, bias: flat["bias"],
            resolved: resolved, hasPrepackedTensors: !siblings.isEmpty
        )
        let module = makeQuantizedSwitchShell(req, existingSwitch: switchLinear)
        let target = DynamicKernelBindingTarget(
            modulePath: path, layerIndex: layerIdx, selectedKernel: resolved.kernelKind,
            quantization: DynamicBindingQuantization(scheme: resolved.scheme, bits: resolved.bits, groupSize: resolved.groupSize),
            reason: "\(resolved.reason) SwitchLinear (\(experts) experts)"
        )
        return (module, target)
    }
}

extension DynamicGraphKernelBinder {
    private struct ResolvedQuantScheme {
        let scheme: QuantizationSchemeKind
        let kernelKind: DynamicKernelKind
        let mode: QuantizationMode
        let bits: Int
        let groupSize: Int
        let reason: String
    }

    private struct QuantizedShellRequest {
        let experts: Int
        let outputs: Int
        let inputs: Int
        let bias: MLXArray?
        let resolved: ResolvedQuantScheme
        let hasPrepackedTensors: Bool
    }

    private struct DescriptorIndex {
        private let byNormalizedBase: [String: [TensorDescriptor]]

        static func build(from descriptors: [TensorDescriptor]) -> DescriptorIndex {
            var map: [String: [TensorDescriptor]] = [:]
            for desc in descriptors {
                let norm = TensorTopologyScanner.normalizePath(desc.name)
                map[stripQuantAndLeaf(norm), default: []].append(desc)
            }
            return DescriptorIndex(byNormalizedBase: map)
        }

        func siblings(for modulePath: String) -> [TensorDescriptor] {
            let norm = TensorTopologyScanner.normalizePath(modulePath)
            if let hit = byNormalizedBase[norm], !hit.isEmpty { return hit }
            return byNormalizedBase[modulePath] ?? []
        }

        private static func stripQuantAndLeaf(_ path: String) -> String {
            let suffixes = [
                ".weight", ".bias", ".qweight", ".scales", ".biases", ".global_scale",
                ".pre_scale", ".row_scale", ".levels", ".codebook", ".macaq_hadamard",
                ".p1", ".p2", ".clip_bounds", ".perm", ".givens_pairs", ".givens_angles", ".diag_scale",
            ]
            for suffix in suffixes where path.hasSuffix(suffix) { return String(path.dropLast(suffix.count)) }
            return path
        }
    }

    private static func resolveMACaQSpec(
        path: String,
        inputs: Int,
        siblings: [TensorDescriptor],
        plan: DynamicGraphPlan,
        options: DynamicKernelBindingOptions
    ) -> MACaQLayerSpec? {
        let norm = TensorTopologyScanner.normalizePath(path)
        if let explicit = options.macaqSpecs[path] ?? options.macaqSpecs[norm] { return explicit }
        let hasMACaQ = siblings.contains {
            let p = $0.normalizedPath
            return p.hasSuffix(".pre_scale") || p.hasSuffix(".levels") || p.hasSuffix(".macaq_hadamard")
        }
        guard hasMACaQ || (siblings.isEmpty && plan.spec.quantization.primaryScheme == .macaq) else { return nil }
        let bits = plan.spec.quantization.bits ?? 4
        let group = plan.spec.quantization.groupSize ?? 64
        let block = [64, 32, 16, 8, 4, 2].first { inputs.isMultiple(of: $0) } ?? 1
        let hasMXFP4 = siblings.contains { $0.normalizedPath.hasSuffix(".scales") && $0.dtype.uppercased() == "U8" }
        var spec = MACaQLayerSpec(bits: bits, groupSize: group, mode: hasMXFP4 ? .mxfp4 : .affine, hadamardBlock: block)
        spec.levels = siblings.contains { $0.normalizedPath.hasSuffix(".levels") }
        return spec
    }

    private static func resolveFlatQuantSpec(
        path: String,
        linear: Linear,
        siblings: [TensorDescriptor],
        plan: DynamicGraphPlan,
        options: DynamicKernelBindingOptions
    ) -> FlatQuantLayerSpec? {
        let norm = TensorTopologyScanner.normalizePath(path)
        if let explicit = options.flatQuantSpecs[path] ?? options.flatQuantSpecs[norm] { return explicit }
        let hasFQ = siblings.contains { $0.normalizedPath.hasSuffix(".p1") || $0.normalizedPath.hasSuffix(".p2") }
        guard hasFQ || (siblings.isEmpty && plan.spec.quantization.primaryScheme == .flatquant) else { return nil }
        let (d1, d2) = FlatQuantKernels.factorizeDimension(linear.shape.1)
        return FlatQuantLayerSpec(
            bits: plan.spec.quantization.bits ?? 4,
            groupSize: plan.spec.quantization.groupSize ?? 32,
            mode: .affine, d1: d1, d2: d2,
            hasClipBounds: siblings.contains { $0.normalizedPath.hasSuffix(".clip_bounds") }
        )
    }

    private static func resolveLIRQuantSpec(
        path: String,
        linear: Linear,
        siblings: [TensorDescriptor],
        plan: DynamicGraphPlan,
        options: DynamicKernelBindingOptions
    ) -> LIRQuantLayerSpec? {
        let norm = TensorTopologyScanner.normalizePath(path)
        if let explicit = options.lirQuantSpecs[path] ?? options.lirQuantSpecs[norm] { return explicit }
        let hasLIR = siblings.contains {
            let p = $0.normalizedPath
            return p.hasSuffix(".perm") || p.hasSuffix(".givens_pairs") || p.hasSuffix(".diag_scale")
        }
        guard hasLIR || (siblings.isEmpty && plan.spec.quantization.primaryScheme == .lirquant) else { return nil }
        return LIRQuantLayerSpec(
            bits: plan.spec.quantization.bits ?? 4,
            groupSize: plan.spec.quantization.groupSize ?? 32,
            mode: .affine, subspaceDim: max(32, linear.shape.1), numLayers: 1, pairsPerLayer: 1
        )
    }
}

extension DynamicGraphKernelBinder {
    private static func resolveStandardScheme(siblings: [TensorDescriptor], hint: QuantizationMetadataHint) -> ResolvedQuantScheme? {
        let hasScales = siblings.contains { $0.normalizedPath.hasSuffix(".scales") }
        let hasBiases = siblings.contains { $0.normalizedPath.hasSuffix(".biases") }
        let hasGlobalScale = siblings.contains { $0.normalizedPath.hasSuffix(".global_scale") }
        let u8Scales = siblings.contains { $0.normalizedPath.hasSuffix(".scales") && $0.dtype.uppercased() == "U8" }
        let hasPackedWeight = siblings.contains { $0.normalizedPath.hasSuffix(".weight") && $0.dtype.uppercased() == "U32" }
        if hasGlobalScale || (!hasScales && hint.primaryScheme == .nvfp4) {
            return ResolvedQuantScheme(scheme: .nvfp4, kernelKind: .nvfp4, mode: .nvfp4, bits: 4, groupSize: 16, reason: "NVFP4 4-bit group-16 with global scale")
        }
        if (u8Scales && !hasBiases) || (!hasScales && hint.primaryScheme == .mxfp4) {
            return ResolvedQuantScheme(scheme: .mxfp4, kernelKind: .mxfp4, mode: .mxfp4, bits: 4, groupSize: 32, reason: "MXFP4 4-bit group-32 micro-scaled")
        }
        if (hasScales && hasPackedWeight) || (!hasScales && hint.primaryScheme == .affine) {
            let (bits, group) = (hint.bits ?? 4, hint.groupSize ?? 64)
            return ResolvedQuantScheme(scheme: .affine, kernelKind: .affineQuantized, mode: .affine, bits: bits, groupSize: group, reason: "Affine \(bits)-bit group-\(group)")
        }
        return nil
    }

    private static func makeQuantizedLinearShell(_ req: QuantizedShellRequest, existingWeight: MLXArray) -> QuantizedLinear {
        let r = req.resolved
        let globalScale: MLXArray? = r.mode == .nvfp4 ? MLXArray(Float(1.0)) : nil
        guard req.hasPrepackedTensors else {
            return QuantizedLinear(weight: existingWeight, bias: req.bias, groupSize: r.groupSize, bits: r.bits, mode: r.mode, globalScale: globalScale)
        }
        let (groups, packedCols) = (req.inputs / r.groupSize, (req.inputs * r.bits) / 32)
        let scaleDType: DType = r.mode == .affine ? .bfloat16 : .uint8
        return QuantizedLinear(
            weight: MLXArray.zeros([req.outputs, packedCols], dtype: .uint32),
            bias: req.bias,
            scales: MLXArray.zeros([req.outputs, groups], dtype: scaleDType),
            biases: r.mode == .affine ? MLXArray.zeros([req.outputs, groups], dtype: scaleDType) : nil,
            groupSize: r.groupSize, bits: r.bits, mode: r.mode, globalScale: globalScale
        )
    }

    private static func makeQuantizedSwitchShell(_ req: QuantizedShellRequest, existingSwitch: SwitchLinear) -> QuantizedSwitchLinear {
        let r = req.resolved
        let globalScale: MLXArray? = r.mode == .nvfp4 ? MLXArray.ones([req.experts], dtype: .float32) : nil
        guard req.hasPrepackedTensors else {
            return QuantizedSwitchLinear(existingSwitch, groupSize: r.groupSize, bits: r.bits, mode: r.mode, globalScale: globalScale)
        }
        let (groups, packedCols) = (req.inputs / r.groupSize, (req.inputs * r.bits) / 32)
        let scaleDType: DType = r.mode == .affine ? .bfloat16 : .uint8
        return QuantizedSwitchLinear(
            weight: MLXArray.zeros([req.experts, req.outputs, packedCols], dtype: .uint32),
            scales: MLXArray.zeros([req.experts, req.outputs, groups], dtype: scaleDType),
            biases: r.mode == .affine ? MLXArray.zeros([req.experts, req.outputs, groups], dtype: scaleDType) : nil,
            bias: req.bias, inputDims: req.inputs, outputDims: req.outputs, numExperts: req.experts,
            groupSize: r.groupSize, bits: r.bits, mode: r.mode, globalScale: globalScale
        )
    }

    private static func validateLinearWidth(_ inputs: Int, groupSize: Int, extraBlock: Int, path: String) throws(BasaltError) {
        guard inputs > 0, groupSize > 0, inputs.isMultiple(of: groupSize), inputs.isMultiple(of: max(1, extraBlock)) else {
            throw .modelConfigurationInvalid(
                path: path, reason: "input dimension \(inputs) incompatible with groupSize \(groupSize) and block \(extraBlock)"
            )
        }
    }

    private static func extractLayerIndex(from path: String) -> Int? {
        let parts = path.split(separator: ".")
        for idx in 0 ..< max(0, parts.count - 1) where parts[idx] == "layers" {
            if let parsed = Int(parts[idx + 1]) { return parsed }
        }
        return nil
    }
}
