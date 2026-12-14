import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

package final class ErgoDecoderLayer: Module {
    let layerIdx: Int
    let isSliding: Bool

    @ModuleInfo(key: "self_attn") var selfAttn: ErgoAttention
    @ModuleInfo(key: "mlp") var mlp: Module
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: ErgoRMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: ErgoRMSNorm
    @ModuleInfo(key: "pre_feedforward_layernorm") var preFeedforwardLayerNorm: ErgoRMSNorm
    @ModuleInfo(key: "post_feedforward_layernorm") var postFeedforwardLayerNorm: ErgoRMSNorm
    @ModuleInfo(key: "attention_residual_gate") var attentionResidualGate: ErgoResidualGate
    @ModuleInfo(key: "feedforward_residual_gate") var feedforwardResidualGate: ErgoResidualGate

    package init(_ config: ErgoConfiguration, layerIdx: Int) {
        self.layerIdx = layerIdx
        self.isSliding = config.isSlidingLayer(layerIdx)
        self._selfAttn.wrappedValue = ErgoAttention(config, layerIdx: layerIdx)
        self._mlp.wrappedValue = config.isMoELayer(layerIdx)
            ? ErgoMoE(config, layerIdx: layerIdx)
            : ErgoMLP(hiddenSize: config.hiddenSize, intermediateSize: config.firstDenseIntermediateSize)
        self._inputLayerNorm.wrappedValue = ErgoRMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._postAttentionLayerNorm.wrappedValue = ErgoRMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._preFeedforwardLayerNorm.wrappedValue = ErgoRMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._postFeedforwardLayerNorm.wrappedValue = ErgoRMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._attentionResidualGate.wrappedValue = ErgoResidualGate(hiddenSize: config.hiddenSize)
        self._feedforwardResidualGate.wrappedValue = ErgoResidualGate(hiddenSize: config.hiddenSize)
    }

    private var branchDType: DType {
        if !(selfAttn.oProj is any Quantized), selfAttn.oProj.weight.dtype.isFloatingPoint {
            return selfAttn.oProj.weight.dtype
        }
        return .bfloat16
    }

    package func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        let dtype = branchDType
        let attnIn = inputLayerNorm(x)
        let attnOut = selfAttn(
            attnIn.dtype == dtype ? attnIn : attnIn.asType(dtype),
            mask: mask,
            cache: cache,
            probe: probe
        )
        let attnNormed = postAttentionLayerNorm(attnOut.asType(.float32))
        let h = attentionResidualGate(attnNormed, residual: x)

        let ffnIn = preFeedforwardLayerNorm(h)
        let ffnInput = ffnIn.dtype == dtype ? ffnIn : ffnIn.asType(dtype)
        let ffnOut: MLXArray
        if let moe = mlp as? ErgoMoE {
            ffnOut = moe(ffnInput, probe: probe)
        } else if let dense = mlp as? ErgoMLP {
            ffnOut = dense(ffnInput)
        } else {
            preconditionFailure("ErgoDecoderLayer missing MLP module")
        }
        let ffnNormed = postFeedforwardLayerNorm(ffnOut.asType(.float32))
        return feedforwardResidualGate(ffnNormed, residual: h)
    }
}

public final class ErgoModelInner: Module {
    public let configuration: ErgoConfiguration
    let firstFullIndex: Int?
    let firstSlidingIndex: Int?

    @ModuleInfo(key: "embed_tokens") public var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [ErgoDecoderLayer]
    @ModuleInfo(key: "norm") var norm: ErgoRMSNorm

    public init(_ config: ErgoConfiguration) {
        self.configuration = config
        self._embedTokens.wrappedValue = Embedding(embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
        let built = (0 ..< config.numHiddenLayers).map { ErgoDecoderLayer(config, layerIdx: $0) }
        self._layers.wrappedValue = built
        self._norm.wrappedValue = ErgoRMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self.firstFullIndex = built.firstIndex { !$0.isSliding }
        self.firstSlidingIndex = built.firstIndex { $0.isSliding }
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]? = nil, probe: (any ForwardProbe)? = nil) -> MLXArray {
        var h = embedTokens(inputs).asType(.float32)
        let seqLen = h.dim(1)
        let fullMask = firstFullIndex.map { idx in
            makeAttentionMask(n: seqLen, cache: cache.flatMap { idx < $0.count ? $0[idx] : nil }, windowSize: nil)
        }
        let slidingMask = firstSlidingIndex.map { idx in
            makeAttentionMask(n: seqLen, cache: cache.flatMap { idx < $0.count ? $0[idx] : nil }, windowSize: configuration.slidingWindow)
        }
        for (idx, layer) in layers.enumerated() {
            let layerCache = cache.flatMap { idx < $0.count ? $0[idx] : nil }
            let layerMask = (layer.isSliding ? slidingMask : fullMask) ?? .causal
            h = layer(h, mask: layerMask, cache: layerCache, probe: probe)
            if let probe {
                h = probe.residual(layer: idx, h)
            }
        }
        return norm(h)
    }
}

public final class ErgoModel: Module, LLMModel, KVCacheDimensionProvider, LoRAModel, BasaltProbableModel {
    public static let modelType = ErgoConfiguration.modelType
    public static let supportedModelTypes = ErgoConfiguration.supportedModelTypes

    public let vocabularySize: Int
    public let kvHeads: [Int]
    public let configuration: ErgoConfiguration

    @ModuleInfo(key: "model") public var model: ErgoModelInner
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ config: ErgoConfiguration) {
        self.configuration = config
        self.vocabularySize = config.vocabSize
        self.kvHeads = Array(repeating: config.numKeyValueHeads, count: config.numHiddenLayers)
        self._model.wrappedValue = ErgoModelInner(config)
        self._lmHead.wrappedValue = config.tieWordEmbeddings
            ? nil
            : Linear(config.hiddenSize, config.vocabSize, bias: false)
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
        return projectLogits(model(ids, cache: cache, probe: probe ?? currentBasaltForwardProbe))
    }

    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        try (0 ..< configuration.numHiddenLayers).map { idx in
            try makeHybridAttentionKVCache(
                parameters: parameters,
                slidingWindow: configuration.slidingWindow,
                usesSlidingWindow: configuration.isSlidingLayer(idx)
            )
        }
    }

    public func prepare(
        _ input: LMInput,
        cache: [any KVCache],
        state: LMOutput.State?,
        prefill: PrefillParameters
    ) throws -> PrepareResult {
        try Qwen4Model.prepareTextInput(model: self, input: input, cache: cache, state: state, prefill: prefill)
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let mapped = ErgoCheckpoint.sanitize(weights, config: configuration)
        FlintModel.quantizeModulesMatchingPackedWeights(in: self, weights: mapped)
        return mapped
    }

    private func projectLogits(_ hidden: MLXArray) -> MLXArray {
        guard let lmHead else {
            return model.embedTokens.asLinear(hidden).asType(.float32)
        }
        if !(lmHead is any Quantized), lmHead.weight.dtype.isFloatingPoint, hidden.dtype != lmHead.weight.dtype {
            return lmHead(hidden.asType(lmHead.weight.dtype)).asType(.float32)
        }
        return lmHead(hidden).asType(.float32)
    }
}

extension ErgoModel {
    public convenience init(configurationData data: Data) throws {
        self.init(try JSONDecoder.json5().decode(ErgoConfiguration.self, from: data).validated())
    }

    public static func registerAliases() async {
        for type in supportedModelTypes {
            await LLMTypeRegistry.shared.registerModelType(type) { data in
                try ErgoModel(configurationData: data)
            }
        }
    }

    public static let tinyConfigJSON = """
        {"model_type": "ergo", "architectures": ["ErgoForCausalLM"], "vocab_size": 256,
         "hidden_size": 64, "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2,
         "head_dim": 16, "first_dense_intermediate_size": 128, "num_dense_blocks": 1,
         "intermediate_size": 32, "moe_intermediate_size": 32, "shared_intermediate_size": 64,
         "num_experts": 8, "num_experts_per_tok": 2, "moe_expert_output_rms_norm": true,
         "moe_routed_scaling_factor": 2.8284271247461903, "moe_routing_method": "sigmoid_topk",
         "moe_load_balance_strategy": "deepseek", "local_attention_window": 8,
         "global_attention_every_n_layers": 2, "rms_norm_eps": 1e-12, "rope_theta": 1000000.0,
         "max_position_embeddings": 1024, "tie_word_embeddings": false}
        """
}
