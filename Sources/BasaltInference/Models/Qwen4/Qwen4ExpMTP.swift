import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

package final class Qwen4ExpMTPLayer: Module {
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: Qwen4RMSNorm
    @ModuleInfo(key: "self_attn") var selfAttn: Qwen4Attention
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: Qwen4RMSNorm
    @ModuleInfo(key: "mlp") var mlp: Module

    package init(_ config: Qwen4ExpConfiguration, layerIdx: Int) {
        self._inputLayerNorm.wrappedValue = Qwen4RMSNorm(dimensions: config.base.hiddenSize, eps: config.base.rmsNormEps)
        self._selfAttn.wrappedValue = Qwen4Attention(config.base)
        self._postAttentionLayerNorm.wrappedValue = Qwen4RMSNorm(dimensions: config.base.hiddenSize, eps: config.base.rmsNormEps)
        if config.numExperts > 0 {
            if let latentSize = config.latentSize {
                self._mlp.wrappedValue = GroupLatentMoEMixer(
                    config: GroupLatentMoEConfig(
                        dimensions: .init(
                            hiddenSize: config.base.hiddenSize,
                            latentSize: latentSize,
                            moeIntermediateSize: config.moeIntermediateSize,
                            sharedExpertIntermediateSize: config.sharedExpertIntermediateSize
                        ),
                        routing: .init(
                            numExperts: config.numExperts,
                            numGroups: config.latentGroups,
                            topK: config.numExpertsPerToken,
                            normTopkProb: config.normTopkProb
                        )
                    ),
                    expertLabels: config.expertLabels
                )
            } else {
                self._mlp.wrappedValue = Qwen4ExpSparseMoeBlock(config)
            }
        } else {
            self._mlp.wrappedValue = Qwen4MLP(config.base)
        }
        _ = layerIdx
        super.init()
    }

    package func callAsFunction(
        _ x: MLXArray,
        cos: MLXArray,
        sin: MLXArray,
        cache: KVCache?
    ) -> MLXArray {
        let h = x + selfAttn(inputLayerNorm(x), cos: cos, sin: sin, cache: cache)
        let ffnIn = postAttentionLayerNorm(h)
        let ffnOut = (mlp as? UnaryLayer)?(ffnIn) ?? ffnIn
        return h + ffnOut
    }
}

package final class Qwen4ExpMTPPredictor: Module {
    @ModuleInfo(key: "pre_fc_norm_embedding") var preFCNormEmbedding: Qwen4RMSNorm
    @ModuleInfo(key: "pre_fc_norm_hidden") var preFCNormHidden: Qwen4RMSNorm
    @ModuleInfo(key: "fc") var fc: Linear
    @ModuleInfo(key: "layers") var layers: [Qwen4ExpMTPLayer]
    @ModuleInfo(key: "norm") var norm: Qwen4RMSNorm

    private let configuration: Qwen4ExpConfiguration
    private let rotaryEmb: Qwen4RotaryEmbedding

    package init(_ config: Qwen4ExpConfiguration, numLayers: Int = 1) {
        self.configuration = config
        self.rotaryEmb = Qwen4RotaryEmbedding(config.base)
        self._preFCNormEmbedding.wrappedValue = Qwen4RMSNorm(dimensions: config.base.hiddenSize, eps: config.base.rmsNormEps)
        self._preFCNormHidden.wrappedValue = Qwen4RMSNorm(dimensions: config.base.hiddenSize, eps: config.base.rmsNormEps)
        self._fc.wrappedValue = Linear(config.base.hiddenSize * 2, config.base.hiddenSize, bias: false)
        self._layers.wrappedValue = (0 ..< max(1, numLayers)).map { Qwen4ExpMTPLayer(config, layerIdx: $0) }
        self._norm.wrappedValue = Qwen4RMSNorm(dimensions: config.base.hiddenSize, eps: config.base.rmsNormEps)
    }

    package func newCache() -> [any KVCache] {
        layers.map { _ in Qwen4QSACache(compressRatio: configuration.base.indexerCompressRatio) }
    }

    package func callAsFunction(inputsEmbeds: MLXArray, hiddenStates: MLXArray, cache: [any KVCache]) -> MLXArray {
        let fused = concatenated([preFCNormEmbedding(inputsEmbeds), preFCNormHidden(hiddenStates)], axis: -1)
        var h = fc(fused)
        let b = h.dim(0)
        let s = h.dim(1)
        let pastOffset = cache.first?.offset ?? 0
        let pos = broadcast(
            MLXArray(Int32(pastOffset) ..< Int32(pastOffset + s)).reshaped(1, s),
            to: [b, s]
        )
        let (cos, sin) = rotaryEmb.cosSin(positions: pos, dtype: h.dtype)
        for (layer, layerCache) in zip(layers, cache) {
            h = layer(h, cos: cos, sin: sin, cache: layerCache)
        }
        return norm(h)
    }
}

public final class Qwen4ExpMTPDraftModel: Module, StatefulMTPDrafterModel {
    public let configuration: Qwen4ExpConfiguration
    public let maximumBlockSize: Int? = 4
    public let requiresSharedTargetKV = false
    public let requiresPromptPrefill = true
    public let requiresGreedySampling = true

    @ModuleInfo(key: "mtp") var mtp: Qwen4ExpMTPPredictor

    public init(_ configuration: Qwen4ExpConfiguration, numLayers: Int = 1) {
        self.configuration = configuration
        self._mtp.wrappedValue = Qwen4ExpMTPPredictor(configuration, numLayers: numLayers)
    }

    public func makeState(parameters _: GenerateParameters?) -> MTPDrafterState {
        MTPDrafterState(cache: mtp.newCache())
    }

    public func prepareDrafterState(
        target: any LanguageModel,
        input: MTPPrefillInput,
        state: inout MTPDrafterState,
        sampler: any LogitSampler
    ) {
        guard let qwen = target as? Qwen4ExpModel else { return }
        let prompt = input.promptTokens.ndim == 1 ? input.promptTokens[.newAxis] : input.promptTokens
        guard prompt.dim(-1) > 0 else { return }
        let rows = input.targetHidden[0..., ..<prompt.dim(-1), 0...]
        let hiddenRows = state.carryHidden.map { concatenated([$0, rows], axis: 1) } ?? rows
        let nextTokens = state.carryHidden == nil ? prompt[0..., 1...] : prompt
        let bonusCol = input.firstBonus.map { $0.reshaped(1, 1) }
        let shifted = bonusCol.map { concatenated([nextTokens, $0], axis: 1) } ?? nextTokens
        state.carryHidden = input.firstBonus == nil ? hiddenRows[0..., (-1)..., 0...] : nil
        guard shifted.dim(1) > 0 else { return }
        let hidden = hiddenRows[0..., ..<shifted.dim(1), 0...]
        let mtpHidden = mtp(inputsEmbeds: qwen.model.embedTokens(shifted), hiddenStates: hidden, cache: state.cache)
        state.nextPosition += shifted.dim(1)
        guard input.firstBonus != nil else { return }
        let seedHidden = mtpHidden[0..., (-1)..., 0...]
        state.seedHidden = seedHidden
        state.seedToken = Self.projectAndSample(seedHidden, qwen: qwen, sampler: sampler)
        state.proposalAppended = 0
    }

    public func draftBlock(
        target: any LanguageModel,
        input: MTPDraftInput,
        sampler: any LogitSampler
    ) -> MLXArray {
        var state = makeState(parameters: nil)
        return draftBlock(target: target, input: input, state: &state, sampler: sampler)
    }

    public func draftBlock(
        target: any LanguageModel,
        input: MTPDraftInput,
        state: inout MTPDrafterState,
        sampler: any LogitSampler
    ) -> MLXArray {
        guard let qwen = target as? Qwen4ExpModel else {
            return MLXArray.zeros([1, max(1, input.blockSize - 1)], type: Int32.self)
        }
        for c in state.cache {
            (c as? Qwen4QSACache)?.resetCheckpoints(savingCurrent: true)
        }
        let targetDrafts = max(1, input.blockSize - 1)
        var drafted: [MLXArray] = []
        drafted.reserveCapacity(targetDrafts)
        var hidden = input.lastHidden
        if let seed = state.seedToken, let seedHidden = state.seedHidden {
            drafted.append(seed.reshaped(1, 1))
            hidden = seedHidden
            state.seedToken = nil
            state.seedHidden = nil
            state.proposalAppended = 0
        }
        var lastToken = drafted.last ?? input.lastToken.reshaped(1, 1)
        while drafted.count < targetDrafts {
            let nextHidden = mtp(inputsEmbeds: qwen.model.embedTokens(lastToken), hiddenStates: hidden, cache: state.cache)
            state.proposalAppended += 1
            state.nextPosition += 1
            let tail = nextHidden[0..., (-1)..., 0...]
            let tok = Self.projectAndSample(tail, qwen: qwen, sampler: sampler)
            drafted.append(tok)
            lastToken = tok
            hidden = tail
        }
        return drafted.count == 1 ? drafted[0] : concatenated(drafted, axis: 1)
    }

    public func commitDrafterState(
        target: any LanguageModel,
        input: MTPCommitInput,
        state: inout MTPDrafterState,
        sampler: any LogitSampler
    ) {
        guard let qwen = target as? Qwen4ExpModel else { return }
        let accepted = input.acceptedCount
        let keep = min(accepted, state.proposalAppended)
        let trim = state.proposalAppended - keep
        if trim > 0 {
            for layerCache in state.cache {
                _ = layerCache.trim(trim)
            }
            state.nextPosition -= trim
        }
        var tokens: [MLXArray] = []
        var hiddens: [MLXArray] = []
        for idx in keep ..< accepted {
            tokens.append(input.draftTokens[0..., idx ..< (idx + 1)])
            hiddens.append(input.targetHidden[0..., idx ..< (idx + 1), 0...])
        }
        tokens.append(input.finalToken.reshaped(1, 1))
        hiddens.append(input.targetHidden[0..., accepted ..< (accepted + 1), 0...])
        let committedTok = concatenated(tokens, axis: 1)
        let committedHid = concatenated(hiddens, axis: 1)
        let mtpHidden = mtp(inputsEmbeds: qwen.model.embedTokens(committedTok), hiddenStates: committedHid, cache: state.cache)
        state.nextPosition += committedTok.dim(1)
        let seedHidden = mtpHidden[0..., (-1)..., 0...]
        state.seedHidden = seedHidden
        state.seedToken = Self.projectAndSample(seedHidden, qwen: qwen, sampler: sampler)
        state.proposalAppended = 0
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var out = weights.filter { $0.key.hasPrefix("mtp.") }
        let count = configuration.numExperts
        guard count > 0 else { return out }
        for layerIdx in 0 ..< mtp.layers.count {
            let prefix = "mtp.layers.\(layerIdx)"
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                for suffix in ["weight", "scales", "biases"] {
                    guard out["\(prefix).mlp.experts.0.\(proj).\(suffix)"] != nil else { continue }
                    var slices: [MLXArray] = []
                    slices.reserveCapacity(count)
                    for expertIdx in 0 ..< count {
                        guard let tensor = out.removeValue(forKey: "\(prefix).mlp.experts.\(expertIdx).\(proj).\(suffix)") else {
                            break
                        }
                        slices.append(tensor)
                    }
                    if slices.count == count {
                        out["\(prefix).mlp.switch_mlp.\(proj).\(suffix)"] = stacked(slices, axis: 0)
                    }
                }
            }
        }
        return out
    }

    private static func projectAndSample(
        _ hidden: MLXArray,
        qwen: Qwen4ExpModel,
        sampler: any LogitSampler
    ) -> MLXArray {
        let logits = qwen.projectLogits(hidden)[0..., -1, 0...]
        return sampler.sample(logits: logits).reshaped(1, 1)
    }
}
