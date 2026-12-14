import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

package struct CoDesignModelHints: Sendable, Equatable {
    package var layerTypes: [String] = []
    package var slidingWindow: Int?
    package var slidingPattern: Int?
    package var queryPreAttnScalar: Float?
    package var finalSoftcap: Float?
    package var numAttentionHeads: Int?
    package var numKeyValueHeads: Int?
    package var kvSharedCount: Int?
    package var rmsNormEps: Float?

    package init() {}

    package init?(configJSON config: [String: Any]?) {
        guard let config else { return nil }
        let textCfg = (config["text_config"] as? [String: Any]) ?? config
        self.layerTypes = textCfg["layer_types"] as? [String] ?? []
        self.slidingWindow = textCfg["sliding_window"] as? Int
        self.slidingPattern = textCfg["sliding_window_pattern"] as? Int
        self.queryPreAttnScalar = (textCfg["query_pre_attn_scalar"] as? NSNumber)?.floatValue
        let softcapRaw = (textCfg["final_logit_softcapping"] as? NSNumber)?.floatValue
        self.finalSoftcap = softcapRaw.flatMap { $0 > 0 ? $0 : nil }
        self.numAttentionHeads = textCfg["num_attention_heads"] as? Int
        self.numKeyValueHeads = textCfg["num_key_value_heads"] as? Int ?? textCfg["kv_heads"] as? Int
        self.kvSharedCount = textCfg["num_kv_shared_layers"] as? Int
        self.rmsNormEps = (textCfg["rms_norm_eps"] as? NSNumber)?.floatValue
    }

    static func resolveLayerKVHeads(
        model: any LanguageModel,
        modules: [String: Module],
        params: [String: MLXArray],
        modelPrefix: String,
        hiddenProbe: MLXArray,
        hints: CoDesignModelHints
    ) -> [Int] {
        let provided = (model as? KVCacheDimensionProvider)?.kvHeads ?? []
        var heads: [Int] = []
        var idx = 0
        while modules["\(modelPrefix).layers.\(idx).self_attn.q_proj"] != nil {
            let prefix = "\(modelPrefix).layers.\(idx)"
            if let kProj = modules["\(prefix).self_attn.k_proj"] as? UnaryLayer,
               let normW = params["\(prefix).self_attn.q_norm.weight"] ?? params["\(prefix).self_attn.k_norm.weight"] {
                let headDim = normW.dim(0)
                let kOut = kProj(hiddenProbe).dim(-1)
                guard headDim > 0, kOut % headDim == 0 else { return [] }
                heads.append(kOut / headDim)
            } else if provided.indices.contains(idx), provided[idx] > 0 {
                heads.append(provided[idx])
            } else if let explicit = hints.numKeyValueHeads, explicit > 0 {
                heads.append(explicit)
            } else if let prior = heads.last {
                heads.append(prior)
            } else {
                return []
            }
            idx += 1
        }
        return heads
    }
}

private struct CoDesignLayerBuilder {
    let modules: [String: Module]
    let params: [String: MLXArray]
    let modelPrefix: String
    let hiddenProbe: MLXArray
    let architecture: CoDesignArchitectureKind
    let hints: CoDesignModelHints

    func detectArchitecture() -> CoDesignArchitectureKind {
        if modules["\(modelPrefix).layers.0.self_attn.v_norm"] != nil { return .gemma4 }
        if modules["\(modelPrefix).layers.0.pre_feedforward_layernorm"] != nil { return .gemma3 }
        return .standard
    }

    func buildPLE(hiddenDim: Int, layerCount: Int) -> CoDesignPLEContext? {
        guard let embedPLE = modules["\(modelPrefix).embed_tokens_per_layer"] as? Embedding,
              let proj = modules["\(modelPrefix).per_layer_model_projection"] as? UnaryLayer,
              let norm = modules["\(modelPrefix).per_layer_projection_norm"] as? UnaryLayer,
              layerCount > 0 else {
            return nil
        }
        let totalCols = embedPLE(MLXArray([Int32(0)], [1, 1])).dim(-1)
        let perLayerDim = totalCols / layerCount
        guard perLayerDim > 0, perLayerDim * layerCount == totalCols else { return nil }
        return CoDesignPLEContext(
            embedPerLayer: embedPLE, modelProjection: proj, projectionNorm: norm,
            hiddenDim: hiddenDim, layerCount: layerCount, perLayerDim: perLayerDim)
    }

    func buildAll(kvHeads: [Int]) -> [CoDesignAttentionLayer]? {
        var extracted: [CoDesignAttentionLayer] = []
        var nextCacheIdx = 0
        for idx in kvHeads.indices {
            guard let layer = buildLayer(index: idx, kvHeads: kvHeads[idx], previousLayers: extracted, nextCacheIdx: &nextCacheIdx) else {
                return nil
            }
            extracted.append(layer)
        }
        return extracted
    }

    private func unary(_ prefix: String, _ suffix: String) -> UnaryLayer? {
        modules["\(prefix).\(suffix)"] as? UnaryLayer
    }

    private struct LayerBaseParts {
        let inputNorm: UnaryLayer
        let postNorm: UnaryLayer
        let q: UnaryLayer
        let o: UnaryLayer
        let k: UnaryLayer?
        let v: UnaryLayer?
        let vNorm: UnaryLayer?
        let hasVNorm: Bool
        let mlp: UnaryLayer?
        let mlpGate: UnaryLayer?
        let mlpUp: UnaryLayer?
        let mlpDown: UnaryLayer?
        let rope: any RoPELayer
    }

    private func extractBaseParts(prefix: String, kvHeads: Int) -> LayerBaseParts? {
        let mlp = unary(prefix, "mlp")
        let (mlpGate, mlpUp, mlpDown) = (unary(prefix, "mlp.gate_proj"), unary(prefix, "mlp.up_proj"), unary(prefix, "mlp.down_proj"))
        guard modules["\(prefix).router"] == nil, modules["\(prefix).experts"] == nil, kvHeads > 0,
              mlp != nil || (mlpGate != nil && mlpUp != nil && mlpDown != nil),
              let inputNorm = unary(prefix, "input_layernorm"), let postNorm = unary(prefix, "post_attention_layernorm"),
              let q = unary(prefix, "self_attn.q_proj"), let o = unary(prefix, "self_attn.o_proj"),
              let rope = modules["\(prefix).self_attn.rope"] as? any RoPELayer else {
            return nil
        }
        let (k, v, vNorm, hasVNorm) = (unary(prefix, "self_attn.k_proj"), unary(prefix, "self_attn.v_proj"), unary(prefix, "self_attn.v_norm"), modules["\(prefix).self_attn.v_norm"] != nil)
        guard k != nil || architecture == .gemma4, !(v == nil && k != nil && !hasVNorm) else { return nil }
        return LayerBaseParts(
            inputNorm: inputNorm, postNorm: postNorm, q: q, o: o, k: k, v: v, vNorm: vNorm, hasVNorm: hasVNorm,
            mlp: mlp, mlpGate: mlpGate, mlpUp: mlpUp, mlpDown: mlpDown, rope: rope)
    }

    private func buildLayer(
        index: Int, kvHeads: Int, previousLayers: [CoDesignAttentionLayer], nextCacheIdx: inout Int
    ) -> CoDesignAttentionLayer? {
        let prefix = "\(modelPrefix).layers.\(index)"
        guard let parts = extractBaseParts(prefix: prefix, kvHeads: kvHeads) else { return nil }
        let (attnHeads, headDim) = resolveDims(prefix: prefix, k: parts.k, qOutDim: parts.q(hiddenProbe).dim(-1), kvHeads: kvHeads, previousLayers: previousLayers)
        guard headDim > 0, attnHeads > 0 else { return nil }
        let isSliding = resolveIsSliding(index: index, headDim: headDim, previousLayers: previousLayers)
        let sourceIdx = parts.k == nil ? resolveKVSource(isSliding: isSliding, headDim: headDim, previousLayers: previousLayers) : nil
        guard parts.k != nil || sourceIdx != nil else { return nil }
        let assignedCacheIdx: Int? = parts.k != nil ? { defer { nextCacheIdx += 1 }; return nextCacheIdx }() : nil
        let qNorm = unary(prefix, "self_attn.q_norm")
        return CoDesignAttentionLayer(
            index: index, cacheIndex: assignedCacheIdx, kvSourceLayerIndex: sourceIdx, prefix: prefix,
            architecture: architecture, inputNorm: parts.inputNorm, postNorm: parts.postNorm,
            preFeedforwardNorm: unary(prefix, "pre_feedforward_layernorm"), postFeedforwardNorm: unary(prefix, "post_feedforward_layernorm"),
            q: parts.q, k: parts.k, v: parts.v, o: parts.o, qNorm: qNorm, kNorm: unary(prefix, "self_attn.k_norm"),
            vNorm: parts.vNorm, hasVNorm: parts.hasVNorm, rmsNormEps: hints.rmsNormEps ?? (qNorm as? RMSNorm)?.eps ?? 1e-6,
            kEqV: parts.k != nil && parts.v == nil && parts.hasVNorm, mlp: parts.mlp,
            mlpGate: parts.mlpGate, mlpUp: parts.mlpUp, mlpDown: parts.mlpDown,
            perLayerGate: unary(prefix, "per_layer_input_gate"), perLayerProj: unary(prefix, "per_layer_projection"),
            postPerLayerNorm: unary(prefix, "post_per_layer_input_norm"), layerScalar: params["\(prefix).layer_scalar"],
            rope: parts.rope, attentionHeads: attnHeads, kvHeads: kvHeads, headDim: headDim,
            attentionScale: attentionScale(headDim: headDim), isSliding: isSliding, slidingWindow: hints.slidingWindow)
    }

    private func attentionScale(headDim: Int) -> Float {
        switch architecture {
        case .gemma4: 1.0
        case .gemma3: pow(hints.queryPreAttnScalar ?? Float(headDim), -0.5)
        case .standard: pow(Float(headDim), -0.5)
        }
    }

    private func resolveDims(
        prefix: String, k: UnaryLayer?, qOutDim: Int, kvHeads: Int, previousLayers: [CoDesignAttentionLayer]
    ) -> (attentionHeads: Int, headDim: Int) {
        if let normW = params["\(prefix).self_attn.q_norm.weight"] ?? params["\(prefix).self_attn.k_norm.weight"] {
            let headDim = normW.dim(0)
            guard headDim > 0, qOutDim % headDim == 0 else { return (0, 0) }
            return (qOutDim / headDim, headDim)
        }
        if let k {
            let headDim = k(hiddenProbe).dim(-1) / kvHeads
            guard headDim > 0, qOutDim % headDim == 0 else { return (0, 0) }
            return (qOutDim / headDim, headDim)
        }
        let heads = hints.numAttentionHeads ?? previousLayers.first?.attentionHeads ?? 0
        guard heads > 0, qOutDim % heads == 0 else { return (0, 0) }
        return (heads, qOutDim / heads)
    }

    private func resolveIsSliding(
        index: Int, headDim: Int, previousLayers: [CoDesignAttentionLayer]
    ) -> Bool {
        guard architecture != .standard else { return false }
        if hints.layerTypes.indices.contains(index) { return hints.layerTypes[index] == "sliding_attention" }
        if let pattern = hints.slidingPattern, pattern > 1 {
            return architecture == .gemma4 ? (index % pattern != pattern - 1) : ((index + 1) % pattern != 0)
        }
        if architecture == .gemma4, let first = previousLayers.first {
            return headDim <= first.headDim && previousLayers.contains(where: { $0.headDim > headDim })
        }
        return false
    }

    private func resolveKVSource(
        isSliding: Bool, headDim: Int, previousLayers: [CoDesignAttentionLayer]
    ) -> Int? {
        if let match = previousLayers.last(where: { $0.k != nil && $0.isSliding == isSliding }) { return match.index }
        if let match = previousLayers.last(where: { $0.k != nil && $0.headDim == headDim }) { return match.index }
        return previousLayers.last(where: { $0.k != nil })?.index
    }
}

extension CoDesignModelGraph {
    package init?(_ model: any LanguageModel, config: [String: Any]?) {
        self.init(model, hints: CoDesignModelHints(configJSON: config))
    }

    package init?(_ model: any LanguageModel, hints: CoDesignModelHints? = nil) {
        let modules = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        let params = Dictionary(model.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        let rootPrefix = modules["language_model.model.embed_tokens"] != nil ? "language_model." : ""
        let modelPrefix = rootPrefix + "model"
        guard let embed = modules["\(modelPrefix).embed_tokens"] as? Embedding,
              let norm = modules["\(modelPrefix).norm"] as? UnaryLayer else {
            return nil
        }
        let hiddenProbe = embed(MLXArray([Int32(0)], [1, 1]))
        let hiddenDim = hiddenProbe.dim(2)
        let resolvedHints = hints ?? CoDesignModelHints()
        let heads = CoDesignModelHints.resolveLayerKVHeads(
            model: model, modules: modules, params: params,
            modelPrefix: modelPrefix, hiddenProbe: hiddenProbe, hints: resolvedHints)
        guard !heads.isEmpty else { return nil }
        let probeArch: CoDesignArchitectureKind = modules["\(modelPrefix).layers.0.self_attn.v_norm"] != nil
            ? .gemma4 : (modules["\(modelPrefix).layers.0.pre_feedforward_layernorm"] != nil ? .gemma3 : .standard)
        let builder = CoDesignLayerBuilder(
            modules: modules, params: params, modelPrefix: modelPrefix,
            hiddenProbe: hiddenProbe, architecture: probeArch, hints: resolvedHints)
        guard let extracted = builder.buildAll(kvHeads: heads) else { return nil }
        self.embed = embed
        self.layers = extracted
        self.norm = norm
        self.lmHead = modules["\(rootPrefix)lm_head"] as? UnaryLayer
        self.hiddenDim = hiddenDim
        self.architecture = probeArch
        self.embedScale = probeArch == .standard ? 1.0 : Float(hiddenDim).squareRoot()
        self.finalLogitSoftcap = resolvedHints.finalSoftcap ?? (probeArch == .gemma4 ? 30.0 : nil)
        self.ple = builder.buildPLE(hiddenDim: hiddenDim, layerCount: heads.count)
    }
}
