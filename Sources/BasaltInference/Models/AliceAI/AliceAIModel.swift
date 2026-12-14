import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

package struct AliceAIBlockState {
    package let embeddings: MLXArray
    package let completed: [MLXArray]
    package let partial: MLXArray?
}

package final class AliceAIDecoderLayer: Module {
    let layerIdx: Int
    let isLinear: Bool
    let rmsNormEps: Float

    @ModuleInfo(key: "linear_attn") var linearAttn: AliceAILinearAttention?
    @ModuleInfo(key: "self_attn") var selfAttn: AliceAIAttention?
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: AliceAIZeroCenteredRMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: AliceAIZeroCenteredRMSNorm
    @ModuleInfo(key: "mlp") var mlp: AliceAISparseMoE
    @ModuleInfo(key: "attn_res_proj") var attnResProj: Linear?
    @ParameterInfo(key: "attn_res_norm_weight") var attnResNormWeight: MLXArray?
    @ModuleInfo(key: "mlp_res_proj") var mlpResProj: Linear
    @ParameterInfo(key: "mlp_res_norm_weight") var mlpResNormWeight: MLXArray

    package init(_ config: AliceAIConfiguration, layerIdx: Int) {
        self.layerIdx = layerIdx
        self.isLinear = config.isLinearLayer(layerIdx)
        self.rmsNormEps = config.rmsNormEps
        if isLinear {
            self._linearAttn.wrappedValue = AliceAILinearAttention(config, layerIdx: layerIdx)
        } else {
            self._selfAttn.wrappedValue = AliceAIAttention(config, layerIdx: layerIdx)
        }
        self._inputLayerNorm.wrappedValue = AliceAIZeroCenteredRMSNorm(
            dimensions: config.hiddenSize,
            eps: config.rmsNormEps
        )
        self._postAttentionLayerNorm.wrappedValue = AliceAIZeroCenteredRMSNorm(
            dimensions: config.hiddenSize,
            eps: config.rmsNormEps
        )
        self._mlp.wrappedValue = AliceAISparseMoE(config, layerIdx: layerIdx)
        if layerIdx != 0 {
            self._attnResProj.wrappedValue = Linear(config.hiddenSize, 1, bias: false)
            self._attnResNormWeight.wrappedValue = MLXArray.ones([config.hiddenSize], dtype: .float32)
        }
        self._mlpResProj.wrappedValue = Linear(config.hiddenSize, 1, bias: false)
        self._mlpResNormWeight.wrappedValue = MLXArray.ones([config.hiddenSize], dtype: .float32)
    }

    package func callAsFunction(
        _ state: AliceAIBlockState,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?,
        probe: (any ForwardProbe)? = nil,
        useKernel: Bool? = nil
    ) -> MLXArray {
        let attnMixed: MLXArray
        if layerIdx == 0 {
            attnMixed = state.embeddings
        } else if let attnResProj, let attnResNormWeight {
            attnMixed = AliceAIBlockAttnRes.mix(
                completed: state.completed,
                partial: state.partial,
                projection: attnResProj,
                normWeight: attnResNormWeight,
                eps: rmsNormEps
            )
        } else {
            attnMixed = state.partial ?? state.embeddings
        }
        let normedAttn = inputLayerNorm(attnMixed)
        let attnOut: MLXArray
        if let linearAttn {
            attnOut = linearAttn(normedAttn, cache: cache, probe: probe, useKernel: useKernel)
        } else if let selfAttn {
            attnOut = selfAttn(normedAttn, mask: mask, cache: cache, probe: probe)
        } else {
            preconditionFailure("AliceAIDecoderLayer missing attention module")
        }
        let updatedPartial = state.partial.map { $0 + attnOut } ?? attnOut
        let mlpMixed = AliceAIBlockAttnRes.mix(
            completed: state.completed,
            partial: updatedPartial,
            projection: mlpResProj,
            normWeight: mlpResNormWeight,
            eps: rmsNormEps
        )
        let moeOut = mlp(postAttentionLayerNorm(mlpMixed), probe: probe)
        return updatedPartial + moeOut
    }
}

public final class AliceAIModelInner: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [AliceAIDecoderLayer]
    @ModuleInfo(key: "attnres_final") var attnresFinal: AliceAIFinalBlockAttnRes
    @ModuleInfo(key: "norm") var norm: AliceAIZeroCenteredRMSNorm

    let blockAttnResBlockSize: Int
    let firstFullAttentionIndex: Int?

    public init(_ config: AliceAIConfiguration) {
        self.blockAttnResBlockSize = config.blockAttnResBlockSize
        self._embedTokens.wrappedValue = Embedding(
            embeddingCount: config.vocabSize,
            dimensions: config.hiddenSize
        )
        let builtLayers = (0 ..< config.numHiddenLayers).map { AliceAIDecoderLayer(config, layerIdx: $0) }
        self._layers.wrappedValue = builtLayers
        self._attnresFinal.wrappedValue = AliceAIFinalBlockAttnRes(config)
        self._norm.wrappedValue = AliceAIZeroCenteredRMSNorm(
            dimensions: config.hiddenSize,
            eps: config.rmsNormEps
        )
        self.firstFullAttentionIndex = builtLayers.firstIndex { !$0.isLinear }
    }

    public func callAsFunction(
        _ inputs: MLXArray,
        cache: [KVCache]? = nil,
        probe: (any ForwardProbe)? = nil,
        useKernel: Bool? = nil
    ) -> MLXArray {
        let embeddings = embedTokens(inputs)
        let fullCache = firstFullAttentionIndex.flatMap { slot in
            cache.flatMap { slot < $0.count ? $0[slot] : nil }
        }
        let fullMask = createAttentionMask(h: embeddings, cache: fullCache)
        var completed: [MLXArray] = [embeddings]
        var partial: MLXArray? = nil

        for (index, layer) in layers.enumerated() {
            if index > 0 && index.isMultiple(of: blockAttnResBlockSize), let finished = partial {
                completed.append(finished)
                partial = nil
            }
            let layerCache = cache.flatMap { index < $0.count ? $0[index] : nil }
            let layerMask: MLXFast.ScaledDotProductAttentionMaskMode = layer.isLinear ? .none : fullMask
            let state = AliceAIBlockState(embeddings: embeddings, completed: completed, partial: partial)
            var nextPartial = layer(state, mask: layerMask, cache: layerCache, probe: probe, useKernel: useKernel)
            if let probe {
                nextPartial = probe.residual(layer: index, nextPartial)
            }
            partial = nextPartial
        }
        return norm(attnresFinal(completed: completed, partial: partial))
    }
}

public final class AliceAIModel: Module, LLMModel, KVCacheDimensionProvider, LoRAModel, BasaltProbableModel {
    public static let modelType = AliceAIConfiguration.modelType
    public static let supportedModelTypes = AliceAIConfiguration.supportedModelTypes

    public let vocabularySize: Int
    public let kvHeads: [Int]
    public let configuration: AliceAIConfiguration

    @ModuleInfo(key: "model") public var model: AliceAIModelInner
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ config: AliceAIConfiguration) {
        self.configuration = config
        self.vocabularySize = config.vocabSize
        self.kvHeads = (0 ..< config.numHiddenLayers).map { index in
            config.isLinearLayer(index) ? config.linearNumValueHeads : config.numKeyValueHeads
        }
        self._model.wrappedValue = AliceAIModelInner(config)
        if !config.tieWordEmbeddings {
            self._lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabSize, bias: false)
        }
    }

    public convenience init(configurationData data: Data) throws {
        let config = try JSONDecoder.json5().decode(AliceAIConfiguration.self, from: data).validated()
        self.init(config)
    }

    public var loraLayers: [Module] { model.layers }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        forwardWithProbe(inputs, cache: cache, probe: currentBasaltForwardProbe)
    }

    public func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
        let hidden = model(input.tokens, cache: cache, probe: currentBasaltForwardProbe, useKernel: nil)
        let logits = projectLogits(hidden)
        guard state?[mtpEmitFlagKey] ?? false else { return LMOutput(logits: logits) }
        var outState = state ?? LMOutput.State()
        outState[mtpLastHiddenStatesKey] = hidden
        outState[mtpSharedKVStatesKey] = [:]
        outState[mtpSharedKVOffsetsKey] = [:]
        outState[mtpSharedKVSourceIndicesKey] = [:]
        return LMOutput(logits: logits, state: outState)
    }

    package func forwardWithProbe(_ inputs: MLXArray, cache: [KVCache]?, probe: (any ForwardProbe)?) -> MLXArray {
        projectLogits(model(inputs, cache: cache, probe: probe ?? currentBasaltForwardProbe, useKernel: nil))
    }

    package func forward(_ inputs: MLXArray, cache: [KVCache]?, useKernel: Bool) -> MLXArray {
        projectLogits(model(inputs, cache: cache, probe: nil, useKernel: useKernel))
    }

    package func projectLogits(_ hidden: MLXArray) -> MLXArray {
        if let lmHead {
            return lmHead(hidden)
        }
        return model.embedTokens.asLinear(hidden)
    }

    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        try model.layers.map { layer in
            if layer.isLinear {
                return AliceAIKDACache()
            }
            return try makeAttentionKVCache(parameters: parameters)
        }
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let mapped = AliceAICheckpoint.sanitize(weights, config: configuration)
        FlintModel.quantizeModulesMatchingPackedWeights(in: self, weights: mapped)
        return mapped
    }
}

extension AliceAIModel: SpeculativeCacheRewindModel {
    public var maximumNativeTargetCacheRewind: Int {
        AliceAIKDACache.maximumRewind
    }
}

enum AliceAICheckpoint {
    private static let quantParts = ["weight", "scales", "biases", "bias", "global_scale"]

    static func sanitize(_ weights: [String: MLXArray], config: AliceAIConfiguration) -> [String: MLXArray] {
        var out = weights.filter { key, _ in !shouldDrop(key, config: config) }
        canonicalizeBareExperts(&out)
        canonicalizeKDAParameters(&out, config: config)
        for layerIdx in 0 ..< config.numHiddenLayers {
            canonicalizeExpertLayout(&out, prefix: "model.layers.\(layerIdx).mlp", expertCount: config.numExperts)
        }
        canonicalizeShortConvs(&out, kernelSize: config.linearConvKernelDim)
        return out
    }

    private static func shouldDrop(_ key: String, config: AliceAIConfiguration) -> Bool {
        if config.tieWordEmbeddings && key.hasPrefix("lm_head.") {
            return true
        }
        if !config.routerBiasCorrection && key.hasSuffix(".mlp.gate.e_score_correction_bias") {
            return true
        }
        if key.contains("rotary_emb.inv_freq")
            || key.hasPrefix("mtp.")
            || key.contains(".mtp.")
            || key.hasPrefix("mtp_")
            || key.contains(".mtp_")
        {
            return true
        }
        let parts = key.split(separator: ".", maxSplits: 3)
        if parts.count >= 3, parts[0] == "model", parts[1] == "layers",
           let layerIndex = Int(parts[2]), layerIndex >= config.numHiddenLayers
        {
            return true
        }
        return false
    }

    static func canonicalizeBareExperts(_ out: inout [String: MLXArray]) {
        for key in Array(out.keys) {
            if key.hasSuffix(".mlp.experts.gate_up_proj") || key.hasSuffix(".mlp.experts.down_proj"),
               let value = out.removeValue(forKey: key)
            {
                out[key + ".weight"] = value
            }
        }
    }

    private static func canonicalizeKDAParameters(
        _ out: inout [String: MLXArray],
        config: AliceAIConfiguration
    ) {
        let kvHeads = config.linearNumKeyHeads
        let keyDim = kvHeads * config.linearKeyHeadDim
        for key in Array(out.keys) {
            if key.hasSuffix(".linear_attn.A_log") || key.hasSuffix(".linear_attn.a_log") {
                let stem = key.hasSuffix(".A_log") ? ".A_log" : ".a_log"
                let target = String(key.dropLast(stem.count)) + ".a_log_bias"
                if let value = out.removeValue(forKey: key), out[target] == nil {
                    out[target] = value.size == kvHeads && value.ndim != 1 ? value.reshaped([kvHeads]) : value
                }
            } else if key.hasSuffix(".linear_attn.a_log_bias"), let value = out[key],
                      value.size == kvHeads, value.ndim != 1
            {
                out[key] = value.reshaped([kvHeads])
            } else if key.hasSuffix(".linear_attn.dt_bias"), let value = out[key],
                      value.size == keyDim, value.ndim != 1
            {
                out[key] = value.reshaped([keyDim])
            }
        }
    }

    static func canonicalizeExpertLayout(
        _ out: inout [String: MLXArray],
        prefix: String,
        expertCount: Int
    ) {
        let expertsPrefix = "\(prefix).experts"
        let switchPrefix = "\(prefix).switch_mlp"
        for part in quantParts {
            if let fused = out.removeValue(forKey: "\(switchPrefix).gate_up_proj.\(part)") {
                out["\(expertsPrefix).gate_up_proj.\(part)"] = fused
            }
            if let down = out.removeValue(forKey: "\(switchPrefix).down_proj.\(part)") {
                out["\(expertsPrefix).down_proj.\(part)"] = down
            }
            fuseGateAndUp(&out, sourcePrefix: switchPrefix, targetPrefix: expertsPrefix, part: part)
            fuseGateAndUp(&out, sourcePrefix: expertsPrefix, targetPrefix: expertsPrefix, part: part)
            stackDownPart(&out, prefix: expertsPrefix, part: part, count: expertCount)
            stackGateUpPart(&out, prefix: expertsPrefix, part: part, count: expertCount)
        }
    }

    private static func fuseGateAndUp(
        _ out: inout [String: MLXArray],
        sourcePrefix: String,
        targetPrefix: String,
        part: String
    ) {
        let gateKey = "\(sourcePrefix).gate_proj.\(part)"
        let upKey = "\(sourcePrefix).up_proj.\(part)"
        guard out[gateKey] != nil, out[upKey] != nil else { return }
        if let gate = out.removeValue(forKey: gateKey), let up = out.removeValue(forKey: upKey) {
            out["\(targetPrefix).gate_up_proj.\(part)"] = part == "global_scale" && gate.ndim < 2
                ? maximum(gate, up)
                : concatenated([gate, up], axis: 1)
        }
    }

    private static func stackDownPart(
        _ out: inout [String: MLXArray],
        prefix: String,
        part: String,
        count: Int
    ) {
        guard count > 0, out["\(prefix).0.down_proj.\(part)"] != nil else { return }
        let keys = (0 ..< count).map { "\(prefix).\($0).down_proj.\(part)" }
        guard keys.allSatisfy({ out[$0] != nil }) else { return }
        let raw = keys.compactMap { out.removeValue(forKey: $0) }
        let slices = part == "global_scale"
            ? raw.map { $0.size == 1 && $0.ndim > 0 ? $0.reshaped([]) : $0 }
            : raw
        out["\(prefix).down_proj.\(part)"] = MLX.stacked(slices)
    }

    private static func stackGateUpPart(
        _ out: inout [String: MLXArray],
        prefix: String,
        part: String,
        count: Int
    ) {
        guard count > 0, out["\(prefix).0.gate_proj.\(part)"] != nil else { return }
        let gateKeys = (0 ..< count).map { "\(prefix).\($0).gate_proj.\(part)" }
        let upKeys = (0 ..< count).map { "\(prefix).\($0).up_proj.\(part)" }
        guard gateKeys.allSatisfy({ out[$0] != nil }), upKeys.allSatisfy({ out[$0] != nil }) else { return }
        let rawGates = gateKeys.compactMap { out.removeValue(forKey: $0) }
        let rawUps = upKeys.compactMap { out.removeValue(forKey: $0) }
        if part == "global_scale" {
            let gates = MLX.stacked(rawGates.map { $0.size == 1 && $0.ndim > 0 ? $0.reshaped([]) : $0 })
            let ups = MLX.stacked(rawUps.map { $0.size == 1 && $0.ndim > 0 ? $0.reshaped([]) : $0 })
            out["\(prefix).gate_up_proj.\(part)"] = maximum(gates, ups)
            return
        }
        out["\(prefix).gate_up_proj.\(part)"] = concatenated([MLX.stacked(rawGates), MLX.stacked(rawUps)], axis: 1)
    }

    private static func canonicalizeShortConvs(_ out: inout [String: MLXArray], kernelSize: Int) {
        for key in Array(out.keys) {
            if key.hasSuffix("_conv1d.conv.weight"), let weight = out.removeValue(forKey: key) {
                let target = String(key.dropLast(".conv.weight".count)) + ".weight"
                out[target] = normalizeConvWeight(weight, kernelSize: kernelSize)
            } else if key.hasSuffix("_conv1d.weight"), let weight = out[key] {
                out[key] = normalizeConvWeight(weight, kernelSize: kernelSize)
            }
        }
    }

    private static func normalizeConvWeight(_ weight: MLXArray, kernelSize: Int) -> MLXArray {
        if weight.ndim == 2 {
            return weight.expandedDimensions(axis: -1)
        }
        if weight.ndim == 3 && weight.dim(1) == 1 && weight.dim(2) == kernelSize && kernelSize != 1 {
            return weight.swappedAxes(1, 2)
        }
        return weight
    }
}

extension MLXInferenceEngine {
    static func registerAliceAIAliases() async {
        for type in AliceAIModel.supportedModelTypes {
            await LLMTypeRegistry.shared.registerModelType(type) { data in
                try AliceAIModel(configurationData: data)
            }
        }
    }
}
