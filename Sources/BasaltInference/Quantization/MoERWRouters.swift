import BasaltCore
import MLX
import MLXLMCommon
import MLXNN

extension MoERWPipeline {
    static let routerSuffixes = [
        ".mlp.gate",
        ".mlp.router",
        ".moe.gate",
        ".moe.router",
        ".feed_forward.gate",
        ".feed_forward.router",
        ".mixer.gate",
        ".mixer.router",
        ".router.proj",
    ]

    static func isRouterPath(_ path: String) -> Bool {
        path.contains("router") || routerSuffixes.contains(where: path.hasSuffix)
    }

    static func canWrapGateTap(_ module: Module) -> Bool {
        module is NF4Linear || module is QuantizedLinear || module is Linear
    }

    static func discoverRouters(in root: Module) -> [Int: RouterSite] {
        var out: [Int: RouterSite] = [:]
        let modules = root.namedModules()
        let byPath = Dictionary(modules, uniquingKeysWith: { first, _ in first })
        for (path, mod) in modules {
            guard let bIdx = PVTuner.textBlockIndex(path), out[bIdx] == nil, routerSuffixes.contains(where: path.hasSuffix) else { continue }
            guard let dims = routerModuleDims(mod), dims.out >= 2, dims.inp >= 16 else { continue }
            let parent = path.hasSuffix(".proj") ? byPath[String(path.dropLast(".proj".count))] : nil
            let moeParent = moeBlockPrefix(for: path).flatMap { byPath[$0] }
            let scale = parent.flatMap { Dictionary(uniqueKeysWithValues: $0.parameters().flattened())["per_expert_scale"] }
            let sigmoidScore = usesSigmoidScoring(mod, parent: moeParent ?? parent)
            out[bIdx] = RouterSite(
                block: bIdx, path: path, module: mod, numExperts: dims.out, inFeatures: dims.inp,
                expertScale: scale?.size == dims.out ? scale?.asType(.float32) : nil,
                usesSigmoid: sigmoidScore)
        }
        return out
    }

    private static func routerModuleDims(_ mod: Module) -> (out: Int, inp: Int)? {
        if let nf4 = mod as? NF4Linear { return nf4.shape }
        if let ql = mod as? QuantizedLinear { return (ql.weight.dim(0), (ql.weight.dim(1) * 32) / max(1, ql.bits)) }
        if let lin = mod as? Linear { return lin.shape }
        if let w = Dictionary(uniqueKeysWithValues: mod.parameters().flattened())["weight"], w.ndim == 2 {
            return (w.dim(0), w.dim(1))
        }
        return nil
    }

    private static func moeBlockPrefix(for routerPath: String) -> String? {
        for suffix in [".router.proj", ".gate", ".router"] where routerPath.hasSuffix(suffix) {
            return String(routerPath.dropLast(suffix.count))
        }
        return nil
    }

    private static func usesSigmoidScoring(_ mod: Module, parent: Module?) -> Bool {
        if mod is AliceAIGate { return true }
        let modParams = Dictionary(uniqueKeysWithValues: mod.parameters().flattened())
        if modParams["e_score_correction_bias"] != nil || modParams["expert_bias"] != nil { return true }
        guard let parent else { return false }
        let parentParams = Dictionary(uniqueKeysWithValues: parent.parameters().flattened())
        return parentParams["expert_bias"] != nil || parentParams["e_score_correction_bias"] != nil
    }

    static func routerScores(_ logits: MLXArray, usesSigmoid: Bool) -> MLXArray {
        let z = logits.asType(.float32)
        guard usesSigmoid else { return softmax(z, axis: -1, precise: true) }
        let s = sigmoid(z)
        return s / maximum(sum(s, axis: -1, keepDims: true), Float(1e-12))
    }

    static func topKGating(
        logits: MLXArray, topK: Int, usesSigmoid: Bool
    ) -> (indices: MLXArray, weights: MLXArray, fullProbs: MLXArray) {
        guard usesSigmoid else {
            return MoERouterWeightedHessian.topKGating(logits: logits, topK: topK)
        }
        let numExperts = max(1, logits.dim(-1))
        let rows = max(1, logits.size / numExperts)
        let flat = logits.reshaped(rows, numExperts).asType(.float32)
        let raw = sigmoid(flat)
        let k = min(max(1, topK), numExperts)
        let indices = argSort(-flat, axis: -1)[0..., 0 ..< k].asType(.int32)
        var selected = takeAlong(raw, indices, axis: -1)
        selected = selected / maximum(sum(selected, axis: -1, keepDims: true), Float(1e-12))
        let fullProbs = raw / maximum(sum(raw, axis: -1, keepDims: true), Float(1e-12))
        eval(indices, selected, fullProbs)
        return (indices, selected, fullProbs)
    }

    static func installGateTap(
        site: RouterSite,
        root: Module,
        gateBox: MoERouterGateBox,
        swapped: inout [(String, Module)]
    ) throws {
        if canWrapGateTap(site.module) {
            try PVTuner.swapModule(site.path, with: MoERouterGateTap(wrapping: site.module, box: gateBox), in: root)
            swapped.append((site.path, site.module))
            return
        }
        guard let prefix = moeBlockPrefix(for: site.path) else { return }
        let byPath = Dictionary(root.namedModules(), uniquingKeysWith: { first, _ in first })
        let candidates = [
            "\(prefix).shared_expert_gate",
            "\(prefix).shared_expert.gate_proj",
            "\(prefix).shared_experts.gate_proj",
            "\(prefix).shared_expert.up_proj",
            "\(prefix).shared_experts.up_proj",
        ]
        for cand in candidates {
            guard let mod = byPath[cand], canWrapGateTap(mod),
                  routerModuleDims(mod)?.inp == site.inFeatures
            else { continue }
            try PVTuner.swapModule(cand, with: MoERouterInputTap(wrapping: mod, box: gateBox), in: root)
            swapped.append((cand, mod))
            return
        }
    }
}

extension MoERWPipeline {
    static func extractSwitchDense(_ module: Module) -> MLXArray {
        let p = Dictionary(uniqueKeysWithValues: module.parameters().flattened())
        guard let rawW = p["weight"] else { return MLXArray.zeros([1, 1, 32], dtype: .float32) }
        if let qsw = module as? QuantizedSwitchLinear, let s = p["scales"] {
            return UniversalSourceReader.dequantizeSwitchLinear(qsw, weight: rawW, scales: s, biases: p["biases"], dtype: .float32)
        }
        return rawW.asType(.float32)
    }

    struct SwitchVQSpec {
        let denseAll: MLXArray
        let reservoir: MoERWSwitchReservoir
        let routerW: MLXArray?
        let cbSize: Int
        let groupSize: Int
        let blk: Int
        let bias: MLXArray?
    }

    static func buildVectorCodebookSwitch(
        item: MACaQRefiner.SwitchEntry,
        spec: SwitchVQSpec,
        estimator: MoERouterWeightedHessian,
        config: MACaQConfig
    ) -> (layer: MACaQSwitchLinear, spec: MACaQLayerSpec, flips: Int, ratio: Float)? {
        var frames: [(weight: MLXArray, hessian: MLXArray)] = []
        var preList: [MLXArray] = []
        for e in 0 ..< item.numExperts {
            let hExp = spec.reservoir.expertHessian(expert: e, estimator: estimator, routerWeight: spec.routerW)?.hessian
                ?? eye(item.inFeatures, dtype: .float32)
            let wExp = spec.denseAll[e]
            let pre = MACaQMath.balancePreScale(weight: wExp, meanSquareActivation: diagonal(hExp), alpha: config.alpha).asType(.bfloat16)
            eval(pre)
            preList.append(pre)
            frames.append(MACaQMath.transformFrame(weight: wExp, hessian: hExp, preScale: pre, blockSize: spec.blk, ridge: config.ridge))
        }
        return VectorCodebookMetal.buildSwitchLayer(
            item: item, frames: frames, preList: preList, bias: spec.bias,
            vqSpec: (spec.cbSize, spec.groupSize, spec.blk), pvPolishSteps: config.pvPolishSteps)
    }
}

final class MoERouterInputTap: Linear {
    let wrapped: Module
    let box: MoERouterGateBox

    init(wrapping module: Module, box: MoERouterGateBox) {
        self.wrapped = module
        self.box = box
        super.init(weight: MLXArray.zeros([1, 1], dtype: .float16), bias: nil)
        freeze()
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        box.recordProbeInput(x)
        if let nf4 = wrapped as? NF4Linear { return nf4(x) }
        if let ql = wrapped as? QuantizedLinear { return ql(x) }
        if let lin = wrapped as? Linear { return lin(x) }
        preconditionFailure("Unsupported router input tap module: \(type(of: wrapped))")
    }
}

final class MoERWRouterProbe: ForwardProbe {
    let boxes: [Int: MoERouterGateBox]

    init(boxes: [Int: MoERouterGateBox]) {
        self.boxes = boxes
    }

    func residual(layer: Int, _ hidden: MLXArray) -> MLXArray { hidden }
    func attentionWeights(layer: Int, _ weights: MLXArray) {}
    func wantsAttention(layer: Int) -> Bool { false }
    func headMask(layer: Int) -> MLXArray? { nil }
    func routerLogits(layer: Int, _ logits: MLXArray) {
        if let box = boxes[layer], box.usesProbeLogits {
            box.recordProbeLogits(logits)
        }
    }
    func expertMask(layer: Int) -> MLXArray? { nil }

    func routerTopK(layer: Int, indices: MLXArray, gates: MLXArray) {
        boxes[layer]?.recordRouted(indices: indices, gates: gates)
    }

    static func forward(_ model: any LanguageModel, tokens: [Int32], probe: MoERWRouterProbe) -> MLXArray {
        let input = MLXArray(tokens)[.newAxis]
        if let probable = model as? any BasaltProbableModel {
            return probable.forwardWithProbe(input, cache: nil, probe: probe)
        }
        return withForwardProbe(probe) { model(LMInput.Text(tokens: input), cache: nil, state: nil).logits }
    }
}
