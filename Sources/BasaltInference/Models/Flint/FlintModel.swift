import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

package final class FlintDecoderLayer: Module {
    let layerIdx: Int
    @ModuleInfo(key: "self_attn") var selfAttn: FlintAttention
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm
    @ModuleInfo(key: "mlp") var mlp: UnaryLayer

    package init(_ args: FlintConfiguration, layerIdx: Int) {
        self.layerIdx = layerIdx
        self._selfAttn.wrappedValue = FlintAttention(args, layerIdx: layerIdx)
        self._inputLayerNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        self._postAttentionLayerNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        if args.isSparseMoE(layer: layerIdx) {
            self._mlp.wrappedValue = FlintSparseMoEBlock(args, layerIdx: layerIdx)
        } else {
            self._mlp.wrappedValue = FlintMLP(
                dimensions: args.hiddenSize,
                hiddenDimensions: args.intermediateSize
            )
        }
    }

    package func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        let h = x + selfAttn(inputLayerNorm(x), mask: mask, cache: cache, probe: probe)
        let normed = postAttentionLayerNorm(h)
        if let moe = mlp as? FlintSparseMoEBlock {
            return h + moe(normed, probe: probe)
        }
        return h + mlp(normed)
    }
}

public final class FlintModelInner: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [FlintDecoderLayer]
    @ModuleInfo(key: "norm") var norm: RMSNorm

    let args: FlintConfiguration
    private let firstFullAttentionLayer: Int?
    private let firstSlidingAttentionLayer: Int?

    public init(_ args: FlintConfiguration) {
        self.args = args
        self._embedTokens.wrappedValue = Embedding(
            embeddingCount: args.vocabularySize,
            dimensions: args.hiddenSize
        )
        self._layers.wrappedValue = (0 ..< args.hiddenLayers).map { idx in
            FlintDecoderLayer(args, layerIdx: idx)
        }
        self._norm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        self.firstFullAttentionLayer = (0 ..< args.hiddenLayers).first { !args.usesSlidingWindow(layer: $0) }
        self.firstSlidingAttentionLayer = (0 ..< args.hiddenLayers).first { args.usesSlidingWindow(layer: $0) }
    }

    public func callAsFunction(
        _ inputs: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode? = nil,
        cache: [KVCache]? = nil,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        var h = embedTokens(inputs)
        let seqLen = h.dim(1)
        let windowSize = args.effectiveSlidingWindow
        var fullMask: MLXFast.ScaledDotProductAttentionMaskMode?
        var slidingMask: MLXFast.ScaledDotProductAttentionMaskMode?

        for (idx, layer) in layers.enumerated() {
            let layerMask: MLXFast.ScaledDotProductAttentionMaskMode
            if let mask {
                layerMask = mask
            } else if args.usesSlidingWindow(layer: idx) {
                if slidingMask == nil {
                    let repCache = firstSlidingAttentionLayer.flatMap { slot in
                        cache.flatMap { slot < $0.count ? $0[slot] : nil }
                    }
                    slidingMask = makeAttentionMask(n: seqLen, cache: repCache, windowSize: windowSize)
                }
                layerMask = slidingMask!
            } else {
                if fullMask == nil {
                    let repCache = firstFullAttentionLayer.flatMap { slot in
                        cache.flatMap { slot < $0.count ? $0[slot] : nil }
                    }
                    fullMask = makeAttentionMask(n: seqLen, cache: repCache, windowSize: nil)
                }
                layerMask = fullMask!
            }
            let layerCache = cache.flatMap { idx < $0.count ? $0[idx] : nil }
            h = layer(h, mask: layerMask, cache: layerCache, probe: probe)
            if let probe {
                h = probe.residual(layer: idx, h)
            }
        }
        return norm(h)
    }

    package func forwardPrefix(
        _ inputs: MLXArray,
        throughLayer maxLayerIndex: Int
    ) -> [Int: MLXArray] {
        var h = embedTokens(inputs)
        let seqLen = h.dim(1)
        let windowSize = args.effectiveSlidingWindow
        let fullMask = firstFullAttentionLayer.map { _ in
            makeAttentionMask(n: seqLen, cache: nil, windowSize: nil)
        }
        let slidingMask = firstSlidingAttentionLayer.map { _ in
            makeAttentionMask(n: seqLen, cache: nil, windowSize: windowSize)
        }
        var captured: [Int: MLXArray] = [:]
        let limit = Swift.min(maxLayerIndex, layers.count - 1)
        guard limit >= 0 else { return captured }
        for idx in 0 ... limit {
            let layerMask: MLXFast.ScaledDotProductAttentionMaskMode
            if args.usesSlidingWindow(layer: idx), let slidingMask {
                layerMask = slidingMask
            } else if let fullMask {
                layerMask = fullMask
            } else {
                layerMask = makeAttentionMask(n: seqLen, cache: nil, windowSize: args.usesSlidingWindow(layer: idx) ? windowSize : nil)
            }
            h = layers[idx](h, mask: layerMask, cache: nil, probe: nil)
            captured[idx] = h
        }
        return captured
    }
}

public final class FlintModel: Module, LLMModel, KVCacheDimensionProvider, LoRAModel, BasaltProbableModel, PartialForwardCapable {
    public static let modelType = "flint"
    private static let defaultPrefillChunkSize = 128

    public let vocabularySize: Int
    public let kvHeads: [Int]
    public let configuration: FlintConfiguration

    @ModuleInfo(key: "model") public var model: FlintModelInner
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ args: FlintConfiguration) {
        self.configuration = args
        self.vocabularySize = args.vocabularySize
        self.kvHeads = Array(repeating: args.kvHeads, count: args.hiddenLayers)
        self._model.wrappedValue = FlintModelInner(args)
        if !args.tieWordEmbeddings {
            self._lmHead.wrappedValue = Linear(args.hiddenSize, args.vocabularySize, bias: false)
        } else {
            self._lmHead.wrappedValue = nil
        }
    }

    public var loraLayers: [Module] {
        model.layers
    }

    public var toolCallFormat: ToolCallFormat? {
        .glm4
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        forwardWithProbe(inputs, cache: cache, probe: currentBasaltForwardProbe)
    }

    package func forwardWithProbe(_ inputs: MLXArray, cache: [KVCache]?, probe: (any ForwardProbe)?) -> MLXArray {
        let hidden = model(inputs, cache: cache, probe: probe ?? currentBasaltForwardProbe)
        if let lmHead {
            return lmHead(hidden)
        }
        return model.embedTokens.asLinear(hidden)
    }

    public func partialForwardHiddenStates(
        tokens: MLXArray,
        throughLayer maxLayerIndex: Int
    ) throws -> [Int: MLXArray] {
        guard maxLayerIndex >= 0, maxLayerIndex < model.layers.count else {
            throw BasaltError.invalidRequestStructure(
                details: "FlintModel partialForward: layer \(maxLayerIndex) out of range 0..<\(model.layers.count)")
        }
        let batch = tokens.ndim == 1 ? tokens.reshaped(1, -1) : tokens
        return model.forwardPrefix(batch, throughLayer: maxLayerIndex)
    }

    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        try (0 ..< configuration.hiddenLayers).map { idx in
            if configuration.usesSlidingWindow(layer: idx) {
                return try makeHybridAttentionKVCache(
                    parameters: parameters,
                    slidingWindow: configuration.effectiveSlidingWindow,
                    usesSlidingWindow: true
                )
            }
            let cache = try makeAttentionKVCache(parameters: parameters)
            if let standard = cache as? StandardKVCache {
                standard.step = 1024
            }
            return cache
        }
    }

    public func prepare(
        _ input: LMInput,
        cache: [any KVCache],
        state _: LMOutput.State? = nil,
        prefill: PrefillParameters = .init()
    ) throws -> PrepareResult {
        let tokens = input.text
        guard tokens.tokens.dim(0) > 0 else {
            return .tokens(.init(tokens: MLXArray(Int32(0))[0 ..< 0]))
        }
        let maxChunk = configuration.effectiveSlidingWindow ?? Self.defaultPrefillChunkSize
        let processed = try prefill.forEachChunk(
            total: tokens.tokens.size,
            defaultStepSize: min(Self.defaultPrefillChunkSize, maxChunk),
            maximumStepSize: maxChunk
        ) { range in
            _ = model(tokens[.newAxis, range].tokens, mask: nil, cache: cache, probe: currentBasaltForwardProbe)
            asyncEval(cache)
        }
        return .tokens(tokens[processed...])
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let hasLangPrefix = weights.keys.contains { $0.hasPrefix("language_model.") }
        var out: [String: MLXArray]
        if hasLangPrefix {
            out = Dictionary(minimumCapacity: weights.count)
            for (key, value) in weights {
                let stripped = key.hasPrefix("language_model.")
                    ? String(key.dropFirst("language_model.".count))
                    : key
                out[stripped] = value
            }
        } else {
            out = weights
        }
        dropIgnoredTensors(&out)
        stackUnmergedExpertsIfPresent(&out)
        canonicalizeExpertBias(&out)
        if hasLangPrefix {
            Self.quantizeModulesMatchingPackedWeights(in: self, weights: out)
        }
        return out
    }
}

extension FlintModel {
    private func dropIgnoredTensors(_ out: inout [String: MLXArray]) {
        if configuration.tieWordEmbeddings {
            for key in Array(out.keys) where key.hasPrefix("lm_head.") {
                out.removeValue(forKey: key)
            }
        }
        for key in Array(out.keys)
            where key.contains("rotary_emb.inv_freq")
                || key.hasPrefix("mtp.")
                || key.contains(".mtp.")
                || key.hasPrefix("vision_tower.")
        {
            out.removeValue(forKey: key)
        }
    }

    private func stackUnmergedExpertsIfPresent(_ out: inout [String: MLXArray]) {
        for layerIdx in 0 ..< configuration.hiddenLayers where configuration.isSparseMoE(layer: layerIdx) {
            let prefix = "model.layers.\(layerIdx)"
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                for suffix in ["weight", "scales", "biases"] {
                    guard out["\(prefix).mlp.experts.0.\(proj).\(suffix)"] != nil else { continue }
                    var slices: [MLXArray] = []
                    slices.reserveCapacity(configuration.numExperts)
                    var complete = true
                    for expertIdx in 0 ..< configuration.numExperts {
                        guard let tensor = out.removeValue(forKey: "\(prefix).mlp.experts.\(expertIdx).\(proj).\(suffix)") else {
                            complete = false
                            break
                        }
                        slices.append(tensor)
                    }
                    if complete, slices.count == configuration.numExperts {
                        out["\(prefix).mlp.switch_mlp.\(proj).\(suffix)"] = MLX.stacked(slices)
                    }
                }
            }
        }
    }

    private func canonicalizeExpertBias(_ out: inout [String: MLXArray]) {
        for layerIdx in 0 ..< configuration.hiddenLayers where configuration.isSparseMoE(layer: layerIdx) {
            let prefix = "model.layers.\(layerIdx)"
            if let gateBias = out.removeValue(forKey: "\(prefix).mlp.gate.expert_bias") {
                out["\(prefix).mlp.expert_bias"] = gateBias
            } else if out["\(prefix).mlp.expert_bias"] == nil {
                out["\(prefix).mlp.expert_bias"] = MLXArray.zeros([configuration.numExperts], dtype: .float32)
            }
        }
    }

    static func quantizeModulesMatchingPackedWeights(in root: Module, weights: [String: MLXArray]) {
        var updates: [(String, Module)] = []
        for (path, module) in root.leafModules().flattened() {
            guard !(module is any Quantized),
                  case .value(let unquantizedWeight) = module.parameters()["weight"],
                  let spec = packedQuantSpec(path: path, unquantizedWeight: unquantizedWeight, weights: weights),
                  let quantized = quantizedReplacement(module, unquantizedWeight: unquantizedWeight, spec: spec, globalScale: weights["\(path).global_scale"])
            else { continue }
            updates.append((path, quantized))
        }
        applyLeafModuleUpdates(updates, in: root)
    }

    private static func packedQuantSpec(
        path: String, unquantizedWeight: MLXArray, weights: [String: MLXArray]
    ) -> (groupSize: Int, bits: Int, mode: QuantizationMode)? {
        guard let packedWeight = weights["\(path).weight"],
              let scales = weights["\(path).scales"],
              packedWeight.dtype == .uint32 else { return nil }
        let origInCols = unquantizedWeight.dim(-1)
        let groups = scales.dim(-1)
        let totalBits = packedWeight.dim(-1) * 32
        guard origInCols > 0, groups > 0, origInCols.isMultiple(of: groups), totalBits.isMultiple(of: origInCols) else { return nil }
        let groupSize = origInCols / groups
        let bits = totalBits / origInCols
        guard [2, 3, 4, 5, 6, 8].contains(bits) else { return nil }
        let mode: QuantizationMode? =
            if weights["\(path).biases"] != nil { .affine }
            else if bits == 4 && groupSize == 16 { .nvfp4 }
            else if bits == 4 && groupSize == 32 { .mxfp4 }
            else if bits == 8 && groupSize == 32 { .mxfp8 }
            else { nil }
        return mode.map { (groupSize, bits, $0) }
    }

    private static func quantizedReplacement(
        _ module: Module, unquantizedWeight: MLXArray,
        spec: (groupSize: Int, bits: Int, mode: QuantizationMode), globalScale: MLXArray?
    ) -> Module? {
        if globalScale != nil && spec.mode != .nvfp4 { return nil }
        if let switchLayer = module as? SwitchLinear {
            let placeholder = globalScale.map { MLXArray.ones($0.shape, dtype: .float32) }
            return QuantizedSwitchLinear(switchLayer, groupSize: spec.groupSize, bits: spec.bits, mode: spec.mode, globalScale: placeholder)
        }
        if let linear = module as? Linear, globalScale != nil {
            return QuantizedLinear(weight: linear.weight, bias: linear.bias, groupSize: spec.groupSize, bits: spec.bits, mode: spec.mode, globalScale: MLXArray(Float(1)))
        }
        if let multi = module as? Raon1MultiLinear {
            let placeholder = globalScale.map { MLXArray.ones($0.shape, dtype: .float32) }
            return Raon1QuantizedMultiLinear(
                weight: multi.weight, groupSize: spec.groupSize, bits: spec.bits, mode: spec.mode, globalScale: placeholder
            )
        }
        return quantizeSingle(layer: module, groupSize: spec.groupSize, bits: spec.bits, mode: spec.mode)
    }
}

extension FlintModel {
    package static func applyLeafModuleUpdates(_ updates: [(String, Module)], in root: Module) {
        try? applyLeafModuleUpdatesImpl(updates, in: root, verify: .none)
    }

    package static func applyLeafModuleUpdatesChecked(
        _ updates: [(String, Module)],
        in root: Module
    ) throws(BasaltError) {
        try applyLeafModuleUpdatesImpl(updates, in: root, verify: .noUnusedKeys)
    }

    private struct ArrayGroupKey: Hashable {
        let ownerPath: String
        let arrayKey: String
    }

    private static func applyLeafModuleUpdatesImpl(
        _ updates: [(String, Module)],
        in root: Module,
        verify: Module.VerifyUpdate
    ) throws(BasaltError) {
        guard !updates.isEmpty else { return }
        let named = Dictionary(root.namedModules(), uniquingKeysWith: { first, _ in first })
        var arrayGroups: [ArrayGroupKey: [(Int, Module)]] = [:]
        var arrayGroupOrder: [ArrayGroupKey] = []
        var nested: [(String, Module)] = []

        for (path, replacement) in updates {
            let (parentPath, leafKey) = splitLastComponent(path)
            if let index = Int(leafKey) {
                let (ownerPath, arrayKey) = splitLastComponent(parentPath)
                let key = ArrayGroupKey(ownerPath: ownerPath, arrayKey: arrayKey)
                if arrayGroups[key] == nil { arrayGroupOrder.append(key) }
                arrayGroups[key, default: []].append((index, replacement))
            } else if let parent = parentPath.isEmpty ? root : named[parentPath] {
                try performModuleUpdate(parent, children: ModuleChildren.unflattened([(leafKey, replacement)]), path: path, verify: verify)
            } else if verify == .none {
                nested.append((path, replacement))
            } else {
                throw .inferenceError("missing parent module '\(parentPath)' for \(path)")
            }
        }

        for key in arrayGroupOrder {
            guard let group = arrayGroups[key] else { continue }
            try applyArrayGroup(key, replacements: group, named: named, root: root, verify: verify, fallback: &nested)
        }
        if !nested.isEmpty {
            try performModuleUpdate(root, children: ModuleChildren.unflattened(nested), path: nested[0].0, verify: verify)
        }
        root.invalidateCompiledTraces()
    }

    private static func applyArrayGroup(
        _ key: ArrayGroupKey,
        replacements: [(Int, Module)],
        named: [String: Module],
        root: Module,
        verify: Module.VerifyUpdate,
        fallback: inout [(String, Module)]
    ) throws(BasaltError) {
        let owner = key.ownerPath.isEmpty ? root : named[key.ownerPath]
        if let owner, case .array(let items) = owner.children()[key.arrayKey] {
            var merged: [Module] = []
            merged.reserveCapacity(items.count)
            var valid = true
            for item in items {
                if case .value(let existing) = item {
                    merged.append(existing)
                } else {
                    valid = false
                    break
                }
            }
            if valid, replacements.allSatisfy({ $0.0 >= 0 && $0.0 < merged.count }) {
                for (idx, mod) in replacements {
                    merged[idx] = mod
                }
                let children = ModuleChildren(values: [key.arrayKey: .array(merged.map { .value($0) })])
                let fullPath = key.ownerPath.isEmpty ? key.arrayKey : "\(key.ownerPath).\(key.arrayKey)"
                try performModuleUpdate(owner, children: children, path: fullPath, verify: verify)
                return
            }
        }
        if verify != .none, owner == nil {
            throw .inferenceError("missing parent module '\(key.ownerPath)' for \(key.arrayKey)")
        }
        let prefix = key.ownerPath.isEmpty ? key.arrayKey : "\(key.ownerPath).\(key.arrayKey)"
        for (idx, mod) in replacements {
            fallback.append(("\(prefix).\(idx)", mod))
        }
    }

    private static func splitLastComponent(_ path: String) -> (parent: String, leaf: String) {
        guard let cut = path.lastIndex(of: ".") else { return ("", path) }
        return (String(path[..<cut]), String(path[path.index(after: cut)...]))
    }

    private static func performModuleUpdate(
        _ target: Module,
        children: ModuleChildren,
        path: String,
        verify: Module.VerifyUpdate
    ) throws(BasaltError) {
        do {
            try target.update(modules: children, verify: verify)
        } catch {
            throw .inferenceError("failed swapping \(path): \(error.localizedDescription)")
        }
    }
}
