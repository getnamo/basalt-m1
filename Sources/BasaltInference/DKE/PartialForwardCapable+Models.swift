import Foundation
import MLX
@_spi(GemmaEncoder) import MLXLLM
@_spi(GemmaEncoder) import MLXLMCommon
import MLXNN

extension Qwen35TextModel: PartialForwardCapable {
    public func partialForwardHiddenStates(
        tokens: MLXArray,
        throughLayer maxLayerIndex: Int
    ) throws -> [Int: MLXArray] {
        try Qwen35PartialRunner.forward(
            inner: model,
            layers: loraLayers,
            tokens: tokens,
            maxLayerIndex: maxLayerIndex
        )
    }
}

extension Qwen35Model: PartialForwardCapable {
    public func partialForwardHiddenStates(
        tokens: MLXArray,
        throughLayer maxLayerIndex: Int
    ) throws -> [Int: MLXArray] {
        guard let textModel = PartialForwardReflection.childModule(of: self, key: "language_model") as? Qwen35TextModel else {
            throw WeightCopyError.invalidOperation("Qwen35Model missing language_model child")
        }
        return try textModel.partialForwardHiddenStates(tokens: tokens, throughLayer: maxLayerIndex)
    }
}

extension Gemma4TextModel: PartialForwardCapable {
    public func partialForwardHiddenStates(
        tokens: MLXArray,
        throughLayer maxLayerIndex: Int
    ) throws -> [Int: MLXArray] {
        try Gemma4PartialRunner.forward(
            inner: model,
            tokens: tokens,
            maxLayerIndex: maxLayerIndex
        )
    }
}

extension Gemma4Model: PartialForwardCapable {
    public func partialForwardHiddenStates(
        tokens: MLXArray,
        throughLayer maxLayerIndex: Int
    ) throws -> [Int: MLXArray] {
        try languageModel.partialForwardHiddenStates(tokens: tokens, throughLayer: maxLayerIndex)
    }
}

package final class LayerHiddenSequenceObserver: DecodeHiddenObserver {
    package let observedLayer: Int
    package private(set) var sequence: MLXArray?

    package init(layer: Int) {
        self.observedLayer = layer
    }

    package func observeResidual(_ hidden: MLXArray) {
        if hidden.ndim >= 3 {
            sequence = hidden[0, 0..., 0...].asType(.float32)
        } else {
            sequence = hidden.reshaped(-1, hidden.dim(-1)).asType(.float32)
        }
    }
}

package enum PartialHiddenCapture {
    package static func capture(
        model: any LanguageModel,
        tokens: [Int32],
        layers: Set<Int>?
    ) -> [Int: MLXArray]? {
        guard !tokens.isEmpty else { return [:] }
        let layerCount = LeJEPABackbone.transformerBlocks(of: model).count
        guard layerCount > 0, let partial = model as? any PartialForwardCapable else {
            return nil
        }
        let lStar = WhiteningCalibrator.defaultLayer(layerCount: layerCount)
        let targetLayers = layers ?? Set(0 ..< layerCount)
        if targetLayers.isEmpty {
            return [:]
        }
        guard let maxLayer = targetLayers.max(),
              maxLayer <= lStar,
              targetLayers.allSatisfy({ $0 >= 0 })
        else {
            return nil
        }
        let input = MLXArray(tokens)[.newAxis]
        guard let hiddenByLayer = try? partial.partialForwardHiddenStates(tokens: input, throughLayer: maxLayer) else {
            return nil
        }
        var captures: [Int: MLXArray] = [:]
        for layer in targetLayers.sorted() {
            guard let hidden = hiddenByLayer[layer] else { return nil }
            let observer = LayerHiddenSequenceObserver(layer: layer)
            observer.observeResidual(hidden)
            guard let seq = observer.sequence else { return nil }
            eval(seq)
            captures[layer] = seq
        }
        return captures
    }
}

private enum PartialForwardReflection {
    static func normalizedBatch(_ tokens: MLXArray) throws -> MLXArray {
        let batchTokens = tokens.ndim == 1 ? tokens[.newAxis] : tokens
        guard batchTokens.ndim == 2, batchTokens.dim(0) > 0, batchTokens.dim(1) > 0 else {
            throw WeightCopyError.invalidOperation("partialForwardHiddenStates expects non-empty [T] or [B, T] tokens")
        }
        return batchTokens
    }

    static func childModule(of module: Module, key: String) -> Module? {
        if case .value(let child) = module.children()[key] {
            return child
        }
        return nil
    }

    static func unaryChild(of module: Module, key: String, layer: Int) throws -> UnaryLayer {
        guard let child = childModule(of: module, key: key) as? UnaryLayer else {
            throw WeightCopyError.invalidOperation("missing UnaryLayer '\(key)' at layer \(layer)")
        }
        return child
    }

    static func parameter(_ module: Module, key: String, layer: Int) throws -> MLXArray {
        guard let entry = module.parameters().flattened().first(where: { $0.0 == key }) else {
            throw WeightCopyError.invalidOperation("missing parameter '\(key)' at layer \(layer)")
        }
        return entry.1
    }

    static func storedValue<T>(_ object: Any, name: String, layer: Int) throws -> T {
        var mirror: Mirror? = Mirror(reflecting: object)
        while let current = mirror {
            for child in current.children where child.label == name {
                if let typed = child.value as? T {
                    return typed
                }
            }
            mirror = current.superclassMirror
        }
        throw WeightCopyError.invalidOperation("missing stored field '\(name)' at layer \(layer)")
    }
}

private enum Qwen35PartialRunner {
    static func forward(
        inner: Qwen35TextModelInner,
        layers: [Module],
        tokens: MLXArray,
        maxLayerIndex: Int
    ) throws -> [Int: MLXArray] {
        guard maxLayerIndex >= 0, !layers.isEmpty else { return [:] }
        let batchTokens = try PartialForwardReflection.normalizedBatch(tokens)
        guard let embedTokens = PartialForwardReflection.childModule(of: inner, key: "embed_tokens") as? Embedding else {
            throw WeightCopyError.invalidOperation("Qwen35TextModelInner missing embed_tokens")
        }
        var hiddenStates = embedTokens(batchTokens)
        let faMask = createAttentionMask(h: hiddenStates, cache: nil as KVCache?)
        let ssmMask = createSSMMask(h: hiddenStates, cache: nil)
        let clampedMax = min(maxLayerIndex, layers.count - 1)
        let probe = currentBasaltForwardProbe
        var captured: [Int: MLXArray] = [:]
        for layerIdx in 0 ... clampedMax {
            hiddenStates = try runDecoderLayer(
                layers[layerIdx],
                x: hiddenStates,
                attentionMask: faMask,
                ssmMask: ssmMask,
                probe: probe,
                layerIdx: layerIdx
            )
            if let probe {
                hiddenStates = probe.residual(layer: layerIdx, hiddenStates)
            }
            captured[layerIdx] = hiddenStates
        }
        return captured
    }

    private static func runDecoderLayer(
        _ layer: Module,
        x: MLXArray,
        attentionMask: MLXFast.ScaledDotProductAttentionMaskMode,
        ssmMask: MLXArray?,
        probe: (any ForwardProbe)?,
        layerIdx: Int
    ) throws -> MLXArray {
        let inputLN = try PartialForwardReflection.unaryChild(of: layer, key: "input_layernorm", layer: layerIdx)
        let postLN = try PartialForwardReflection.unaryChild(of: layer, key: "post_attention_layernorm", layer: layerIdx)
        let mlp = try PartialForwardReflection.unaryChild(of: layer, key: "mlp", layer: layerIdx)
        let normed = inputLN(x)
        let r: MLXArray
        if let linearAttn = PartialForwardReflection.childModule(of: layer, key: "linear_attn") {
            r = try runGatedDeltaNet(linearAttn, x: normed, mask: ssmMask, layerIdx: layerIdx)
        } else if let selfAttn = PartialForwardReflection.childModule(of: layer, key: "self_attn") {
            r = try runAttention(selfAttn, x: normed, mask: attentionMask, layerIdx: layerIdx)
        } else {
            throw WeightCopyError.invalidOperation("Qwen35DecoderLayer \(layerIdx) missing linear_attn and self_attn")
        }
        let h = x + r
        return h + mlp(postLN(h))
    }

    private static func runAttention(
        _ selfAttn: Module,
        x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        layerIdx: Int
    ) throws -> MLXArray {
        let attentionHeads: Int = try PartialForwardReflection.storedValue(selfAttn, name: "attentionHeads", layer: layerIdx)
        let kvHeads: Int = try PartialForwardReflection.storedValue(selfAttn, name: "kvHeads", layer: layerIdx)
        let scale: Float = try PartialForwardReflection.storedValue(selfAttn, name: "scale", layer: layerIdx)
        let rope: RoPELayer = try PartialForwardReflection.storedValue(selfAttn, name: "rope", layer: layerIdx)

        let qProj = try PartialForwardReflection.unaryChild(of: selfAttn, key: "q_proj", layer: layerIdx)
        let kProj = try PartialForwardReflection.unaryChild(of: selfAttn, key: "k_proj", layer: layerIdx)
        let vProj = try PartialForwardReflection.unaryChild(of: selfAttn, key: "v_proj", layer: layerIdx)
        let oProj = try PartialForwardReflection.unaryChild(of: selfAttn, key: "o_proj", layer: layerIdx)
        let qNorm = try PartialForwardReflection.unaryChild(of: selfAttn, key: "q_norm", layer: layerIdx)
        let kNorm = try PartialForwardReflection.unaryChild(of: selfAttn, key: "k_norm", layer: layerIdx)

        let batch = x.dim(0)
        let seq = x.dim(1)
        let qSplit = qProj(x).reshaped(batch, seq, attentionHeads, -1).split(parts: 2, axis: -1)
        let queries = applyRotaryPosition(rope, to: qNorm(qSplit[0]).transposed(0, 2, 1, 3), offset: nil)
        let gate = qSplit[1].reshaped(batch, seq, -1)
        let keys = applyRotaryPosition(
            rope,
            to: kNorm(kProj(x).reshaped(batch, seq, kvHeads, -1)).transposed(0, 2, 1, 3),
            offset: nil
        )
        let values = vProj(x).reshaped(batch, seq, kvHeads, -1).transposed(0, 2, 1, 3)

        let output = attentionWithCacheUpdate(
            queries: queries,
            keys: keys,
            values: values,
            cache: nil,
            scale: scale,
            mask: mask
        )
        let merged = output.transposed(0, 2, 1, 3).reshaped(output.dim(0), output.dim(2), -1)
        return oProj(merged * sigmoid(gate))
    }

    private struct GDNInputs {
        let a: MLXArray
        let b: MLXArray
        let mask: MLXArray?
    }

    private struct GDNDims {
        let numKHeads: Int
        let numVHeads: Int
        let headKDim: Int
        let headVDim: Int
        let keyDim: Int
    }

    private static func runGatedDeltaNet(
        _ gdn: Module,
        x: MLXArray,
        mask: MLXArray?,
        layerIdx: Int
    ) throws -> MLXArray {
        let dims = GDNDims(
            numKHeads: try PartialForwardReflection.storedValue(gdn, name: "numKHeads", layer: layerIdx),
            numVHeads: try PartialForwardReflection.storedValue(gdn, name: "numVHeads", layer: layerIdx),
            headKDim: try PartialForwardReflection.storedValue(gdn, name: "headKDim", layer: layerIdx),
            headVDim: try PartialForwardReflection.storedValue(gdn, name: "headVDim", layer: layerIdx),
            keyDim: try PartialForwardReflection.storedValue(gdn, name: "keyDim", layer: layerIdx)
        )
        let convKernelSize: Int = try PartialForwardReflection.storedValue(gdn, name: "convKernelSize", layer: layerIdx)

        let batch = x.dim(0)
        let seq = x.dim(1)
        let inProjQKV = try PartialForwardReflection.unaryChild(of: gdn, key: "in_proj_qkv", layer: layerIdx)
        let inProjZ = try PartialForwardReflection.unaryChild(of: gdn, key: "in_proj_z", layer: layerIdx)
        let inProjB = try PartialForwardReflection.unaryChild(of: gdn, key: "in_proj_b", layer: layerIdx)
        let inProjA = try PartialForwardReflection.unaryChild(of: gdn, key: "in_proj_a", layer: layerIdx)
        var qkv = inProjQKV(x)
        let z = inProjZ(x).reshaped(batch, seq, dims.numVHeads, dims.headVDim)
        let b = inProjB(x)
        let a = inProjA(x)
        if let mask {
            qkv = MLX.where(mask[.ellipsis, .newAxis], qkv, 0)
        }

        let convOut = try runConv1d(
            gdn: gdn,
            qkv: qkv,
            convKernelSize: convKernelSize,
            maskNil: mask == nil,
            layerIdx: layerIdx
        )
        let normModule = PartialForwardReflection.childModule(of: gdn, key: "norm")
        guard let normModule else {
            throw WeightCopyError.invalidOperation("Qwen35GatedDeltaNet missing norm at layer \(layerIdx)")
        }
        let normEps: Float = try PartialForwardReflection.storedValue(normModule, name: "eps", layer: layerIdx)
        let normWeight = try PartialForwardReflection.parameter(normModule, key: "weight", layer: layerIdx)
        let deltaOut = try runGatedDeltaCore(
            gdn: gdn,
            convOut: convOut,
            inputs: GDNInputs(a: a, b: b, mask: mask),
            dims: dims,
            layerIdx: layerIdx
        )
        let normedOut = MLXFast.rmsNorm(deltaOut, weight: normWeight, eps: normEps)
        let gated = (silu(z.asType(.float32)) * normedOut.asType(.float32)).asType(deltaOut.dtype)
        let outProj = try PartialForwardReflection.unaryChild(of: gdn, key: "out_proj", layer: layerIdx)
        return outProj(gated.reshaped(batch, seq, -1))
    }
}

extension Qwen35PartialRunner {
    private static func runGatedDeltaCore(
        gdn: Module,
        convOut: MLXArray,
        inputs: GDNInputs,
        dims: GDNDims,
        layerIdx: Int
    ) throws -> MLXArray {
        let batch = convOut.dim(0)
        let seq = convOut.dim(1)
        let convSplit = MLX.split(convOut, indices: [dims.keyDim, 2 * dims.keyDim], axis: -1)
        let q = convSplit[0].reshaped(batch, seq, dims.numKHeads, dims.headKDim)
        let k = convSplit[1].reshaped(batch, seq, dims.numKHeads, dims.headKDim)
        let v = convSplit[2].reshaped(batch, seq, dims.numVHeads, dims.headVDim)
        let invScale = pow(Float(dims.headKDim), -0.5)
        let qNormed = MLXArray(pow(invScale, 2)).asType(q.dtype) * MLXFast.rmsNorm(q, weight: MLXArray.mlxNone, eps: 1e-6)
        let kNormed = MLXArray(invScale).asType(q.dtype) * MLXFast.rmsNorm(k, weight: MLXArray.mlxNone, eps: 1e-6)
        let aLog = try PartialForwardReflection.parameter(gdn, key: "A_log", layer: layerIdx)
        let dtBias = try PartialForwardReflection.parameter(gdn, key: "dt_bias", layer: layerIdx)
        let (out, _) = gatedDeltaUpdate(
            q: qNormed,
            k: kNormed,
            v: v,
            a: inputs.a,
            b: inputs.b,
            aLog: aLog,
            dtBias: dtBias,
            state: nil,
            mask: inputs.mask,
            useKernel: !gdn.training
        )
        return out
    }

    private static func runConv1d(
        gdn: Module,
        qkv: MLXArray,
        convKernelSize: Int,
        maskNil: Bool,
        layerIdx: Int
    ) throws -> MLXArray {
        guard let conv1d = PartialForwardReflection.childModule(of: gdn, key: "conv1d") as? Conv1d else {
            throw WeightCopyError.invalidOperation("Qwen35GatedDeltaNet missing conv1d at layer \(layerIdx)")
        }
        let batch = qkv.dim(0)
        let seq = qkv.dim(1)
        let convDim = qkv.dim(2)
        let convState = MLXArray.zeros([batch, convKernelSize - 1, convDim], dtype: qkv.dtype)
        let fusedDecode = seq == 1 && maskNil && (qkv.dtype == .float16 || qkv.dtype == .bfloat16)
        let convPre: MLXArray
        if fusedDecode {
            var acc = convState[0..., 0, 0...].asType(.float32) * conv1d.weight[0..., 0, 0].asType(.float32)
            for tap in 1 ..< convKernelSize {
                let row = tap < convKernelSize - 1 ? convState[0..., tap, 0...] : qkv[0..., 0, 0...]
                acc = acc + row.asType(.float32) * conv1d.weight[0..., tap, 0].asType(.float32)
            }
            convPre = acc.asType(qkv.dtype).reshaped(batch, 1, convDim)
        } else {
            convPre = conv1d(concatenated([convState, qkv], axis: 1))
        }
        return silu(convPre)
    }
}

private enum Gemma4PartialRunner {
    private struct ConfigFields: Codable {
        let numHiddenLayers: Int
        let numKvSharedLayers: Int
        let hiddenSize: Int
        let hiddenSizePerLayerInput: Int
        let slidingWindow: Int
        let slidingWindowPattern: Int
        let layerTypes: [String]

        enum CodingKeys: String, CodingKey {
            case numHiddenLayers = "num_hidden_layers"
            case numKvSharedLayers = "num_kv_shared_layers"
            case hiddenSize = "hidden_size"
            case hiddenSizePerLayerInput = "hidden_size_per_layer_input"
            case slidingWindow = "sliding_window"
            case slidingWindowPattern = "sliding_window_pattern"
            case layerTypes = "layer_types"
        }
    }

    static func forward(
        inner: Gemma4TextModelInner,
        tokens: MLXArray,
        maxLayerIndex: Int
    ) throws -> [Int: MLXArray] {
        guard maxLayerIndex >= 0, !inner.layers.isEmpty else { return [:] }
        let batchTokens = try PartialForwardReflection.normalizedBatch(tokens)
        let cfg = try JSONDecoder().decode(ConfigFields.self, from: try JSONEncoder().encode(inner.config))
        let layerTypes = resolvedLayerTypes(cfg: cfg, layerCount: inner.layers.count)
        var h = inner.embedTokens(batchTokens) * inner.embedScale
        let perLayerInputs = computePerLayerInputs(inner: inner, cfg: cfg, batchTokens: batchTokens, hidden: h)
        let clampedMax = min(maxLayerIndex, inner.layers.count - 1)
        let maskByType = buildMasks(h: h, layerTypes: layerTypes, slidingWindow: cfg.slidingWindow, maxLayerIndex: clampedMax)
        let previousKvs = buildPreviousKvMap(layerCount: inner.layers.count, numKvSharedLayers: cfg.numKvSharedLayers, layerTypes: layerTypes)
        var intermediates = [(kv: Gemma4SharedKVState?, positionOffset: RoPEOffset?)](repeating: (nil, nil), count: inner.layers.count)
        let probe = currentBasaltForwardProbe
        var captured: [Int: MLXArray] = [:]
        for idx in 0 ... clampedMax {
            let prevIdx = previousKvs[idx]
            let (out, kvPair, positionOffset) = inner.layers[idx](
                h,
                mask: maskByType[layerTypes[idx]],
                cache: nil,
                perLayerInput: perLayerInputs[idx],
                sharedKV: intermediates[prevIdx].kv,
                positionOffset: intermediates[prevIdx].positionOffset,
                probe: probe
            )
            h = probe?.residual(layer: idx, out) ?? out
            intermediates[idx] = (kvPair, positionOffset)
            captured[idx] = h
        }
        return captured
    }

    private static func resolvedLayerTypes(cfg: ConfigFields, layerCount: Int) -> [String] {
        if cfg.layerTypes.count >= layerCount {
            return cfg.layerTypes
        }
        let patternLen = max(1, cfg.slidingWindowPattern)
        return (0 ..< layerCount).map { idx in
            (idx % patternLen == patternLen - 1) ? "full_attention" : "sliding_attention"
        }
    }

    private static func computePerLayerInputs(
        inner: Gemma4TextModelInner,
        cfg: ConfigFields,
        batchTokens: MLXArray,
        hidden: MLXArray
    ) -> [MLXArray?] {
        guard cfg.hiddenSizePerLayerInput > 0,
              let embedPerLayer = PartialForwardReflection.childModule(of: inner, key: "embed_tokens_per_layer") as? Embedding,
              let modelProj = PartialForwardReflection.childModule(of: inner, key: "per_layer_model_projection") as? UnaryLayer,
              let projNorm = PartialForwardReflection.childModule(of: inner, key: "per_layer_projection_norm") as? UnaryLayer
        else {
            return Array(repeating: nil, count: cfg.numHiddenLayers)
        }
        let tokenPLE = embedPerLayer(batchTokens) * Float(cfg.hiddenSizePerLayerInput).squareRoot()
        let reshapedTokenPLE = tokenPLE.reshaped(
            tokenPLE.dim(0),
            tokenPLE.dim(1),
            cfg.numHiddenLayers,
            cfg.hiddenSizePerLayerInput
        )
        let scale = pow(Float(cfg.hiddenSize), -0.5)
        let modelPLE = (modelProj(hidden) * scale).reshaped(
            hidden.dim(0),
            hidden.dim(1),
            cfg.numHiddenLayers,
            cfg.hiddenSizePerLayerInput
        )
        let combined = (projNorm(modelPLE) + reshapedTokenPLE) * pow(Float(2.0), -0.5)
        return (0 ..< cfg.numHiddenLayers).map { combined[.ellipsis, $0, 0...] }
    }

    private static func buildMasks(
        h: MLXArray,
        layerTypes: [String],
        slidingWindow: Int,
        maxLayerIndex: Int
    ) -> [String: MLXFast.ScaledDotProductAttentionMaskMode] {
        var maskByType: [String: MLXFast.ScaledDotProductAttentionMaskMode] = [:]
        for idx in 0 ... maxLayerIndex {
            let lt = layerTypes[idx]
            if maskByType[lt] == nil {
                if lt == "sliding_attention" {
                    maskByType[lt] = createAttentionMask(h: h, cache: nil as KVCache?, windowSize: slidingWindow)
                } else {
                    maskByType[lt] = createAttentionMask(h: h, cache: nil as KVCache?)
                }
            }
        }
        return maskByType
    }

    private static func buildPreviousKvMap(layerCount: Int, numKvSharedLayers: Int, layerTypes: [String]) -> [Int] {
        let firstShared = layerCount - numKvSharedLayers
        var map = Array(0 ..< layerCount)
        guard numKvSharedLayers > 0, firstShared > 0 else { return map }
        var lastByType: [String: Int] = [:]
        for idx in 0 ..< firstShared {
            lastByType[layerTypes[idx]] = idx
        }
        for idx in firstShared ..< layerCount {
            if let prev = lastByType[layerTypes[idx]] {
                map[idx] = prev
            }
        }
        return map
    }
}
