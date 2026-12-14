import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

public final class AliceAIKDACache: KVCache {
    public static let maximumRewind = 16

    private struct Checkpoint {
        let slots: [MLXArray?]
        let offset: Int
    }

    private var slots: [MLXArray?] = [nil, nil, nil, nil]
    private var checkpoints: [Checkpoint] = []
    public var offset: Int = 0
    public var maxSize: Int? { nil }

    public init() {}

    public var isTrimmable: Bool { checkpoints.count > 1 }

    public var hasCheckpoints: Bool { !checkpoints.isEmpty }

    public func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        (keys, values)
    }

    public func isTrimmable(after positions: Int) -> Bool {
        positions >= 0 && positions <= Self.maximumRewind
    }

    public subscript(_ index: Int) -> MLXArray? {
        get { slots[index] }
        set { slots[index] = newValue }
    }

    public func advance(_ steps: Int) {
        offset += steps
    }

    public func resetCheckpoints(savingCurrent: Bool) {
        checkpoints.removeAll(keepingCapacity: true)
        if savingCurrent {
            checkpoints.append(Checkpoint(slots: slots, offset: offset))
        }
    }

    public func pushCheckpoint() {
        checkpoints.append(Checkpoint(slots: slots, offset: offset))
        let limit = Self.maximumRewind + 1
        if checkpoints.count > limit {
            checkpoints.removeFirst(checkpoints.count - limit)
        }
    }

    @discardableResult
    public func trim(_ n: Int) -> Int {
        guard n > 0, checkpoints.count > n else { return 0 }
        checkpoints.removeLast(n)
        guard let restored = checkpoints.last else { return 0 }
        slots = restored.slots
        offset = restored.offset
        return n
    }

    public func innerState() -> [MLXArray] {
        slots.compactMap { $0 }
    }

    public var state: [MLXArray] {
        get { slots.compactMap { $0 } }
        set {
            slots = [nil, nil, nil, nil]
            for index in 0 ..< min(4, newValue.count) {
                slots[index] = newValue[index]
            }
            checkpoints.removeAll()
        }
    }

    public var metaState: [String] {
        get { [String(offset)] }
        set {
            if let first = newValue.first, let parsed = Int(first) {
                offset = parsed
            }
        }
    }

    public func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
        .none
    }

    public func copy() -> any KVCache {
        let copied = AliceAIKDACache()
        copied.slots = slots
        copied.offset = offset
        return copied
    }
}

package final class AliceAIMTPLayer: Module {
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: AliceAIZeroCenteredRMSNorm
    @ModuleInfo(key: "self_attn") var selfAttn: AliceAIAttention
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: AliceAIZeroCenteredRMSNorm
    @ModuleInfo(key: "mlp") var mlp: AliceAISparseMoE

    package init(_ config: AliceAIConfiguration, layerIdx: Int) {
        self._inputLayerNorm.wrappedValue = AliceAIZeroCenteredRMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._selfAttn.wrappedValue = AliceAIAttention(config, layerIdx: layerIdx)
        self._postAttentionLayerNorm.wrappedValue = AliceAIZeroCenteredRMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._mlp.wrappedValue = AliceAISparseMoE(config, layerIdx: layerIdx)
    }

    package func callAsFunction(_ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?) -> MLXArray {
        let h = x + selfAttn(inputLayerNorm(x), mask: mask, cache: cache)
        return h + mlp(postAttentionLayerNorm(h), probe: nil)
    }
}

package final class AliceAIMTPPredictor: Module {
    @ModuleInfo(key: "pre_fc_norm_embedding") var preFCNormEmbedding: AliceAIZeroCenteredRMSNorm
    @ModuleInfo(key: "pre_fc_norm_hidden") var preFCNormHidden: AliceAIZeroCenteredRMSNorm
    @ModuleInfo(key: "fc") var fc: Linear
    @ModuleInfo(key: "layers") var layers: [AliceAIMTPLayer]
    @ModuleInfo(key: "norm") var norm: AliceAIZeroCenteredRMSNorm

    package init(_ config: AliceAIConfiguration, numLayers: Int = 1) {
        self._preFCNormEmbedding.wrappedValue = AliceAIZeroCenteredRMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._preFCNormHidden.wrappedValue = AliceAIZeroCenteredRMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._fc.wrappedValue = Linear(config.hiddenSize * 2, config.hiddenSize, bias: false)
        self._layers.wrappedValue = (0 ..< max(1, numLayers)).map { AliceAIMTPLayer(config, layerIdx: $0) }
        self._norm.wrappedValue = AliceAIZeroCenteredRMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
    }

    package func newCache() -> [any KVCache] {
        layers.map { _ in KVCacheSimple() }
    }

    package func callAsFunction(inputsEmbeds: MLXArray, hiddenStates: MLXArray, cache: [any KVCache]) -> MLXArray {
        let fused = concatenated([preFCNormEmbedding(inputsEmbeds), preFCNormHidden(hiddenStates)], axis: -1)
        var h = fc(fused)
        for (layer, layerCache) in zip(layers, cache) {
            let mask = createAttentionMask(h: h, cache: layerCache)
            h = layer(h, mask: mask, cache: layerCache)
        }
        return norm(h)
    }
}

public final class AliceAIMTPDraftModel: Module, StatefulMTPDrafterModel {
    public let configuration: AliceAIConfiguration
    public let maximumBlockSize: Int? = 4
    public let requiresSharedTargetKV = false
    public let requiresPromptPrefill = true
    public let requiresGreedySampling = true

    @ModuleInfo(key: "mtp") var mtp: AliceAIMTPPredictor

    public init(_ configuration: AliceAIConfiguration, numLayers: Int = 1) {
        self.configuration = configuration
        self._mtp.wrappedValue = AliceAIMTPPredictor(configuration, numLayers: numLayers)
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
        guard let alice = target as? AliceAIModel else { return }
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
        let mtpHidden = mtp(inputsEmbeds: alice.model.embedTokens(shifted), hiddenStates: hidden, cache: state.cache)
        state.nextPosition += shifted.dim(1)
        guard input.firstBonus != nil else { return }
        let seedHidden = mtpHidden[0..., (-1)..., 0...]
        state.seedHidden = seedHidden
        state.seedToken = Self.projectAndSample(seedHidden, alice: alice, sampler: sampler)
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
        guard let alice = target as? AliceAIModel else {
            return MLXArray.zeros([1, max(1, input.blockSize - 1)], type: Int32.self)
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
            let nextHidden = mtp(inputsEmbeds: alice.model.embedTokens(lastToken), hiddenStates: hidden, cache: state.cache)
            state.proposalAppended += 1
            state.nextPosition += 1
            let tail = nextHidden[0..., (-1)..., 0...]
            let tok = Self.projectAndSample(tail, alice: alice, sampler: sampler)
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
        guard let alice = target as? AliceAIModel else { return }
        let accepted = input.acceptedCount
        let keep = min(accepted, state.proposalAppended)
        let trim = state.proposalAppended - keep
        if trim > 0 {
            _ = trimPromptCache(state.cache, numTokens: trim)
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
        let mtpHidden = mtp(inputsEmbeds: alice.model.embedTokens(committedTok), hiddenStates: committedHid, cache: state.cache)
        state.nextPosition += committedTok.dim(1)
        let seedHidden = mtpHidden[0..., (-1)..., 0...]
        state.seedHidden = seedHidden
        state.seedToken = Self.projectAndSample(seedHidden, alice: alice, sampler: sampler)
        state.proposalAppended = 0
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var out = weights.filter { key, _ in
            guard key.hasPrefix("mtp.") else { return false }
            if key.contains("rotary_emb.inv_freq")
                || key.hasPrefix("mtp.embed_tokens.")
                || key.hasPrefix("mtp.lm_head.")
            {
                return false
            }
            if !configuration.routerBiasCorrection && key.hasSuffix(".mlp.gate.e_score_correction_bias") {
                return false
            }
            return true
        }
        AliceAICheckpoint.canonicalizeBareExperts(&out)
        for layerIdx in 0 ..< mtp.layers.count {
            AliceAICheckpoint.canonicalizeExpertLayout(
                &out,
                prefix: "mtp.layers.\(layerIdx).mlp",
                expertCount: configuration.numExperts
            )
        }
        return out
    }

    private static func projectAndSample(
        _ hidden: MLXArray,
        alice: AliceAIModel,
        sampler: any LogitSampler
    ) -> MLXArray {
        let logits = alice.projectLogits(hidden)[0..., -1, 0...]
        return sampler.sample(logits: logits).reshaped(1, 1)
    }
}
