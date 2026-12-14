import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

package final class GigaChat4DecoderLayer: Module {
    let layerIdx: Int
    let isFullAttention: Bool

    @ModuleInfo(key: "self_attn") var selfAttn: GigaChat4MLAAttention?
    @ModuleInfo(key: "linear_attn") var linearAttn: GigaChat4LinearAttention?
    @ModuleInfo(key: "mlp") var mlp: Module
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm

    package init(_ config: GigaChat4Configuration, layerIdx: Int) {
        self.layerIdx = layerIdx
        self.isFullAttention = config.layerKind(at: layerIdx) == .fullAttention
        if isFullAttention {
            self._selfAttn.wrappedValue = GigaChat4MLAAttention(config, layerIdx: layerIdx)
        } else {
            self._linearAttn.wrappedValue = GigaChat4LinearAttention(config, layerIdx: layerIdx)
        }
        if config.isMoELayer(layerIdx) {
            self._mlp.wrappedValue = GigaChat4SparseMoE(config, layerIdx: layerIdx)
        } else {
            self._mlp.wrappedValue = GigaChat4MLP(hiddenSize: config.hiddenSize, intermediateSize: config.intermediateSize)
        }
        self._inputLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._postAttentionLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
    }

    package func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        let normedInput = inputLayerNorm(x)
        let attnOut: MLXArray
        if let selfAttn {
            attnOut = selfAttn(normedInput, mask: mask, cache: cache, probe: probe)
        } else if let linearAttn {
            attnOut = linearAttn(normedInput, cache: cache as? ArraysCache, probe: probe)
        } else {
            preconditionFailure("GigaChat4DecoderLayer missing attention module")
        }
        let hidden = x + attnOut
        let normedPost = postAttentionLayerNorm(hidden)
        let mlpOut: MLXArray
        if let moe = mlp as? GigaChat4SparseMoE {
            mlpOut = moe(normedPost, probe: probe)
        } else if let dense = mlp as? GigaChat4MLP {
            mlpOut = dense(normedPost)
        } else {
            preconditionFailure("GigaChat4DecoderLayer missing MLP module")
        }
        return hidden + mlpOut
    }
}

public final class GigaChat4ModelInner: Module {
    @ModuleInfo(key: "embed_tokens") public var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [GigaChat4DecoderLayer]
    @ModuleInfo(key: "norm") var norm: RMSNorm

    let firstFullAttentionIndex: Int?

    public init(_ config: GigaChat4Configuration) {
        self._embedTokens.wrappedValue = Embedding(embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
        let builtLayers = (0 ..< config.numHiddenLayers).map { GigaChat4DecoderLayer(config, layerIdx: $0) }
        self._layers.wrappedValue = builtLayers
        self._norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self.firstFullAttentionIndex = builtLayers.firstIndex(where: \.isFullAttention)
    }

    public func callAsFunction(
        _ inputs: MLXArray,
        cache: [KVCache]? = nil,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        var hidden = embedTokens(inputs)
        let attnCache = firstFullAttentionIndex.flatMap { slot in
            cache.flatMap { slot < $0.count ? $0[slot] : nil }
        }
        let attentionMask = createAttentionMask(h: hidden, cache: attnCache)
        for (index, layer) in layers.enumerated() {
            let layerCache = cache.flatMap { index < $0.count ? $0[index] : nil }
            let layerMask: MLXFast.ScaledDotProductAttentionMaskMode = layer.isFullAttention ? attentionMask : .none
            hidden = layer(hidden, mask: layerMask, cache: layerCache, probe: probe)
            if let probe {
                hidden = probe.residual(layer: index, hidden)
            }
        }
        return norm(hidden)
    }
}

public final class GigaChat4Model: Module, LLMModel, KVCacheDimensionProvider, BasaltProbableModel {
    public static let modelType = GigaChat4Configuration.modelType
    public static let supportedModelTypes = GigaChat4Configuration.supportedModelTypes

    public let vocabularySize: Int
    public let kvHeads: [Int]
    public let configuration: GigaChat4Configuration

    @ModuleInfo(key: "model") public var model: GigaChat4ModelInner
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ config: GigaChat4Configuration) {
        self.configuration = config
        self.vocabularySize = config.vocabSize
        self.kvHeads = (0 ..< config.numHiddenLayers).map {
            config.layerKind(at: $0) == .fullAttention ? 1 : config.linearNumValueHeads
        }
        self._model.wrappedValue = GigaChat4ModelInner(config)
        if !config.tieWordEmbeddings {
            self._lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabSize, bias: false)
        }
    }

    public var loraLayers: [Module] { model.layers }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        forwardWithProbe(inputs, cache: cache, probe: currentBasaltForwardProbe)
    }

    public func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
        let ids = input.tokens.ndim == 1 ? input.tokens[.newAxis] : input.tokens
        return LMOutput(logits: forwardWithProbe(ids, cache: cache, probe: currentBasaltForwardProbe), state: state)
    }

    package func forwardWithProbe(_ inputs: MLXArray, cache: [KVCache]?, probe: (any ForwardProbe)?) -> MLXArray {
        let ids = inputs.ndim == 1 ? inputs[.newAxis] : inputs
        let hidden = model(ids, cache: cache, probe: probe ?? currentBasaltForwardProbe)
        if let lmHead {
            return lmHead(hidden)
        }
        return model.embedTokens.asLinear(hidden)
    }

    public func prepare() throws {
        for layer in model.layers {
            if let selfAttn = layer.selfAttn {
                try selfAttn.projections.validate(selfAttn.mla, context: "gigachat4")
            }
        }
    }

    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        try model.layers.map { layer in
            layer.isFullAttention ? try makeAttentionKVCache(parameters: parameters) : ArraysCache(size: 2)
        }
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let mapped = GigaChat4Checkpoint.sanitize(weights, config: configuration)
        for index in 0 ..< configuration.numHiddenLayers
        where mapped["model.layers.\(index).self_attn.kv_b_proj.weight"] != nil {
            model.layers[index].selfAttn?.useCombinedProjection()
        }
        FlintModel.quantizeModulesMatchingPackedWeights(in: self, weights: mapped)
        return mapped
    }

    public static func isProtectedFromQuantization(_ path: String) -> Bool {
        if path == "lm_head" || path.hasPrefix("lm_head.") || path.contains(".conv1d") {
            return true
        }
        return !WeightConverter.isLinearPath(path + ".weight")
    }
}

extension GigaChat4Model {
    public convenience init(configurationData data: Data) throws {
        let config = try JSONDecoder.json5().decode(GigaChat4Configuration.self, from: data).validated()
        self.init(config)
    }

    public static func registerAliases() async {
        for type in supportedModelTypes {
            await LLMTypeRegistry.shared.registerModelType(type) { data in
                try GigaChat4Model(configurationData: data)
            }
        }
    }

    public static let tinyFixtureConfig = """
        {"model_type": "gigachat4", "vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 4,
         "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 4,
         "kv_lora_rank": 32, "q_lora_rank": 32, "qk_nope_head_dim": 16, "qk_rope_head_dim": 16, "v_head_dim": 16,
         "linear_attention_type": "gated_delta", "linear_num_key_heads": 2, "linear_num_value_heads": 4,
         "linear_key_head_dim": 16, "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4,
         "full_attention_layers": [3], "attention_gate": true,
         "n_routed_experts": 8, "num_experts_per_tok": 2, "n_shared_experts": 1, "moe_intermediate_size": 64,
         "first_k_dense_replace": 1, "scoring_func": "softmax", "norm_topk_prob": true,
         "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "max_position_embeddings": 1024, "tie_word_embeddings": false}
        """
}

enum GigaChat4Checkpoint {
    private static let quantParts = ["weight", "scales", "biases", "bias", "global_scale"]
    private static let expertAliases: [(raw: String, target: String)] = [
        ("gate_proj", "gate_proj"),
        ("up_proj", "up_proj"),
        ("down_proj", "down_proj"),
        ("w1", "gate_proj"),
        ("w3", "up_proj"),
        ("w2", "down_proj"),
    ]

    static func sanitize(_ weights: [String: MLXArray], config: GigaChat4Configuration) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for (rawKey, value) in weights {
            guard !isIgnoredRawKey(rawKey) else { continue }
            let key = canonicalizeKey(rawKey, config: config)
            guard !shouldDropCanonical(key, config: config) else { continue }
            out[key] = value
        }
        for layerIdx in 0 ..< config.numHiddenLayers {
            if config.layerKind(at: layerIdx) == .linearAttention {
                normalizeConvWeight(&out, layerIdx: layerIdx, kernelSize: config.linearConvKernelDim)
            }
            if config.isMoELayer(layerIdx) {
                canonicalizeMoELayer(&out, layerIdx: layerIdx, config: config)
            }
        }
        return out
    }

    private static func isIgnoredRawKey(_ key: String) -> Bool {
        key.contains("rotary_emb.inv_freq")
            || key.hasPrefix("mtp.") || key.contains(".mtp.")
            || key.hasPrefix("mtp_") || key.contains(".mtp_")
            || key.hasPrefix("dflash.") || key.contains(".dflash.")
            || key.hasPrefix("draft_model.")
            || key.hasPrefix("vision_tower.") || key.contains(".vision_tower.")
            || key.hasPrefix("visual.") || key.contains(".visual.")
    }

    private static func canonicalizeKey(_ rawKey: String, config: GigaChat4Configuration) -> String {
        var key = rawKey
        if key.hasPrefix("language_model.lm_head.") {
            key = "lm_head." + key.dropFirst("language_model.lm_head.".count)
        } else if key.hasPrefix("language_model.model.") {
            key = "model." + key.dropFirst("language_model.model.".count)
        } else if key.hasPrefix("language_model.") {
            key = "model." + key.dropFirst("language_model.".count)
        } else if !key.hasPrefix("model."), !key.hasPrefix("lm_head.") {
            key = "model." + key
        }
        key = key.replacingOccurrences(of: "model.word_embeddings.", with: "model.embed_tokens.")
            .replacingOccurrences(of: ".mlp.shared_expert.", with: ".mlp.shared_experts.")
            .replacingOccurrences(of: ".mlp.gate.expert_bias", with: ".mlp.gate.e_score_correction_bias")
            .replacingOccurrences(of: ".mlp.expert_bias", with: ".mlp.gate.e_score_correction_bias")
        return routeAttentionPrefix(key, config: config)
    }

    private static func routeAttentionPrefix(_ key: String, config: GigaChat4Configuration) -> String {
        let parts = key.split(separator: ".", maxSplits: 4)
        guard parts.count >= 4, parts[0] == "model", parts[1] == "layers", let layerIdx = Int(parts[2]) else {
            return key
        }
        var out = key
        if config.layerKind(at: layerIdx) == .linearAttention {
            out = out.replacingOccurrences(of: ".self_attn.", with: ".linear_attn.")
                .replacingOccurrences(of: ".attention.", with: ".linear_attn.")
        } else {
            out = out.replacingOccurrences(of: ".attention.", with: ".self_attn.")
                .replacingOccurrences(of: ".self_attn.dense.", with: ".self_attn.o_proj.")
        }
        return out
    }

    private static func shouldDropCanonical(_ key: String, config: GigaChat4Configuration) -> Bool {
        if config.tieWordEmbeddings && key.hasPrefix("lm_head.") { return true }
        if !config.usesExpertBias && key.hasSuffix(".mlp.gate.e_score_correction_bias") { return true }
        let parts = key.split(separator: ".", maxSplits: 3)
        if parts.count >= 3, parts[0] == "model", parts[1] == "layers",
           let layerIndex = Int(parts[2]), layerIndex >= config.numHiddenLayers {
            return true
        }
        return false
    }
}

private extension GigaChat4Checkpoint {
    static func normalizeConvWeight(_ out: inout [String: MLXArray], layerIdx: Int, kernelSize: Int) {
        let convKey = "model.layers.\(layerIdx).linear_attn.conv1d.weight"
        guard let weight = out[convKey] else { return }
        if weight.ndim == 2 {
            out[convKey] = weight.expandedDimensions(axis: -1)
        } else if weight.ndim == 3, weight.dim(1) == 1, weight.dim(2) == kernelSize, kernelSize != 1 {
            out[convKey] = weight.swappedAxes(1, 2)
        }
    }

    static func canonicalizeMoELayer(
        _ out: inout [String: MLXArray],
        layerIdx: Int,
        config: GigaChat4Configuration
    ) {
        let mlpPrefix = "model.layers.\(layerIdx).mlp"
        let expertsPrefix = "\(mlpPrefix).experts"
        let switchPrefix = "\(mlpPrefix).switch_mlp"
        splitFusedExperts(&out, expertsPrefix: expertsPrefix, switchPrefix: switchPrefix, config: config)
        moveStackedExperts(&out, expertsPrefix: expertsPrefix, switchPrefix: switchPrefix, config: config)
        stackUnmergedExperts(&out, expertsPrefix: expertsPrefix, switchPrefix: switchPrefix, config: config)
        if config.usesExpertBias,
           out["\(mlpPrefix).gate.weight"] != nil,
           out["\(mlpPrefix).gate.e_score_correction_bias"] == nil {
            out["\(mlpPrefix).gate.e_score_correction_bias"] = MLXArray.zeros([config.nRoutedExperts], dtype: .float32)
        }
    }

    static func splitFusedExperts(
        _ out: inout [String: MLXArray],
        expertsPrefix: String,
        switchPrefix: String,
        config: GigaChat4Configuration
    ) {
        if let bareGateUp = out.removeValue(forKey: "\(expertsPrefix).gate_up_proj") {
            let mid = bareGateUp.dim(-2) / 2
            out["\(switchPrefix).gate_proj.weight"] = orientBank(bareGateUp[.ellipsis, ..<mid, 0...], proj: "gate_proj", part: "weight", config: config)
            out["\(switchPrefix).up_proj.weight"] = orientBank(bareGateUp[.ellipsis, mid..., 0...], proj: "up_proj", part: "weight", config: config)
        }
        if let bareDown = out.removeValue(forKey: "\(expertsPrefix).down_proj") {
            out["\(switchPrefix).down_proj.weight"] = orientBank(bareDown, proj: "down_proj", part: "weight", config: config)
        }
        for part in quantParts {
            if let gateUp = out.removeValue(forKey: "\(expertsPrefix).gate_up_proj.\(part)") {
                if part == "global_scale" && gateUp.ndim < 3 {
                    out["\(switchPrefix).gate_proj.\(part)"] = gateUp
                    out["\(switchPrefix).up_proj.\(part)"] = gateUp
                } else {
                    let mid = gateUp.dim(-2) / 2
                    out["\(switchPrefix).gate_proj.\(part)"] = orientBank(gateUp[.ellipsis, ..<mid, 0...], proj: "gate_proj", part: part, config: config)
                    out["\(switchPrefix).up_proj.\(part)"] = orientBank(gateUp[.ellipsis, mid..., 0...], proj: "up_proj", part: part, config: config)
                }
            }
            if let down = out.removeValue(forKey: "\(expertsPrefix).down_proj.\(part)") {
                out["\(switchPrefix).down_proj.\(part)"] = orientBank(down, proj: "down_proj", part: part, config: config)
            }
        }
    }

    static func moveStackedExperts(
        _ out: inout [String: MLXArray],
        expertsPrefix: String,
        switchPrefix: String,
        config: GigaChat4Configuration
    ) {
        for (rawProj, targetProj) in expertAliases {
            for part in quantParts {
                if let value = out.removeValue(forKey: "\(expertsPrefix).\(rawProj).\(part)") {
                    out["\(switchPrefix).\(targetProj).\(part)"] = orientBank(value, proj: targetProj, part: part, config: config)
                }
            }
        }
    }

    static func stackUnmergedExperts(
        _ out: inout [String: MLXArray],
        expertsPrefix: String,
        switchPrefix: String,
        config: GigaChat4Configuration
    ) {
        let count = config.nRoutedExperts
        guard count > 0 else { return }
        for (rawProj, targetProj) in expertAliases {
            for part in quantParts {
                guard out["\(expertsPrefix).0.\(rawProj).\(part)"] != nil else { continue }
                let keys = (0 ..< count).map { "\(expertsPrefix).\($0).\(rawProj).\(part)" }
                guard keys.allSatisfy({ out[$0] != nil }) else { continue }
                let stacked = MLX.stacked(keys.compactMap { out.removeValue(forKey: $0) })
                out["\(switchPrefix).\(targetProj).\(part)"] = orientBank(stacked, proj: targetProj, part: part, config: config)
            }
        }
    }

    static func orientBank(
        _ bank: MLXArray,
        proj: String,
        part: String,
        config: GigaChat4Configuration
    ) -> MLXArray {
        guard part == "weight", bank.dtype.isFloatingPoint, bank.ndim == 3,
              config.hiddenSize != config.moeIntermediateSize else {
            return bank
        }
        let expectedRows = proj == "down_proj" ? config.hiddenSize : config.moeIntermediateSize
        let expectedCols = proj == "down_proj" ? config.moeIntermediateSize : config.hiddenSize
        if bank.dim(1) == expectedCols && bank.dim(2) == expectedRows {
            return bank.swappedAxes(1, 2)
        }
        return bank
    }
}
