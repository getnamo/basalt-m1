import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM

final class GraniteDoclingTextAttention: Module {
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear

    let numHeads: Int
    let numKVHeads: Int
    let headDim: Int
    let scale: Float
    let rope: any RoPELayer

    init(_ config: GraniteDoclingTextConfiguration) {
        self.numHeads = config.numAttentionHeads
        self.numKVHeads = config.numKeyValueHeads
        self.headDim = config.headDim
        self.scale = config.attentionMultiplier
        self._qProj.wrappedValue = Linear(config.hiddenSize, numHeads * headDim, bias: config.attentionBias)
        self._kProj.wrappedValue = Linear(config.hiddenSize, numKVHeads * headDim, bias: config.attentionBias)
        self._vProj.wrappedValue = Linear(config.hiddenSize, numKVHeads * headDim, bias: config.attentionBias)
        self._oProj.wrappedValue = Linear(numHeads * headDim, config.hiddenSize, bias: config.attentionBias)
        self.rope = initializeRope(
            dims: headDim,
            base: config.ropeTheta,
            traditional: false,
            scalingConfig: Self.mlxRoPEScaling(config.ropeScaling),
            maxPositionEmbeddings: config.maxPositionEmbeddings
        )
    }

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?
    ) -> MLXArray {
        let (b, l) = (x.dim(0), x.dim(1))
        var queries = qProj(x).reshaped(b, l, numHeads, headDim).transposed(0, 2, 1, 3)
        var keys = kProj(x).reshaped(b, l, numKVHeads, headDim).transposed(0, 2, 1, 3)
        let values = vProj(x).reshaped(b, l, numKVHeads, headDim).transposed(0, 2, 1, 3)
        let offset = cache?.ropeOffset
        queries = applyRotaryPosition(rope, to: queries, offset: offset)
        keys = applyRotaryPosition(rope, to: keys, offset: offset)
        let attended = attentionWithCacheUpdate(
            queries: queries, keys: keys, values: values,
            cache: cache, scale: scale, mask: mask
        )
        return oProj(attended.transposed(0, 2, 1, 3).reshaped(b, l, numHeads * headDim))
    }

    private static func mlxRoPEScaling(_ raw: [String: GraniteDoclingRopeScalar]?) -> [String: StringOrNumber]? {
        raw?.mapValues { scalar in
            switch scalar {
            case .bool(let v): .bool(v)
            case .int(let v): .int(v)
            case .float(let v): .float(v)
            case .ints(let v): .ints(v)
            case .floats(let v): .floats(v)
            case .string(let v): .string(v)
            }
        }
    }
}

final class GraniteDoclingTextMLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(_ config: GraniteDoclingTextConfiguration) {
        self._gateProj.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: config.mlpBias)
        self._upProj.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: config.mlpBias)
        self._downProj.wrappedValue = Linear(config.intermediateSize, config.hiddenSize, bias: config.mlpBias)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(silu(gateProj(x)) * upProj(x))
    }
}

final class GraniteDoclingDecoderLayer: Module {
    @ModuleInfo(key: "self_attn") var selfAttn: GraniteDoclingTextAttention
    @ModuleInfo var mlp: GraniteDoclingTextMLP
    @ModuleInfo(key: "input_layernorm") var inputLayernorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayernorm: RMSNorm
    let residualMultiplier: Float

    init(_ config: GraniteDoclingTextConfiguration) {
        self._selfAttn.wrappedValue = GraniteDoclingTextAttention(config)
        self._mlp.wrappedValue = GraniteDoclingTextMLP(config)
        self._inputLayernorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._postAttentionLayernorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self.residualMultiplier = config.residualMultiplier
    }

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?
    ) -> MLXArray {
        let h = x + selfAttn(inputLayernorm(x), mask: mask, cache: cache) * residualMultiplier
        return h + mlp(postAttentionLayernorm(h)) * residualMultiplier
    }
}

public final class GraniteDoclingTextBackbone: Module {
    @ModuleInfo(key: "embed_tokens") public var embedTokens: Embedding
    @ModuleInfo var layers: [GraniteDoclingDecoderLayer]
    @ModuleInfo public var norm: RMSNorm
    let embeddingMultiplier: Float

    public init(_ config: GraniteDoclingTextConfiguration) {
        self._embedTokens.wrappedValue = Embedding(embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
        self._layers.wrappedValue = (0 ..< config.numHiddenLayers).map { _ in GraniteDoclingDecoderLayer(config) }
        self._norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self.embeddingMultiplier = config.embeddingMultiplier
    }

    func callAsFunction(
        _ inputsEmbeds: MLXArray,
        cache: [KVCache]? = nil,
        fusionStates: [Int: MLXArray] = [:],
        postFusionStates: [Int: MLXArray] = [:],
        imageMask: MLXArray? = nil,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        var hidden = inputsEmbeds
        let mask = createAttentionMask(h: hidden, cache: cache?.first)
        for (index, layer) in layers.enumerated() {
            if let stage = fusionStates[index], let imageMask {
                hidden = GraniteDoclingCrossLayerFusion.apply(hidden: hidden, visualFeatures: stage, imageMask: imageMask)
            }
            let layerCache = cache.flatMap { index < $0.count ? $0[index] : nil }
            hidden = layer(hidden, mask: mask, cache: layerCache)
            if let postStage = postFusionStates[index], let imageMask {
                hidden = GraniteDoclingCrossLayerFusion.apply(hidden: hidden, visualFeatures: postStage, imageMask: imageMask)
            }
            if let probe {
                hidden = probe.residual(layer: index, hidden)
            }
        }
        return norm(hidden)
    }
}

public final class GraniteDoclingLanguageModel: Module {
    @ModuleInfo public var model: GraniteDoclingTextBackbone
    @ModuleInfo(key: "lm_head") var lmHead: Linear?
    let logitsScaling: Float

    public init(_ config: GraniteDoclingTextConfiguration) {
        self._model.wrappedValue = GraniteDoclingTextBackbone(config)
        if !config.tieWordEmbeddings {
            self._lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabSize, bias: false)
        }
        self.logitsScaling = config.logitsScaling
    }

    func projectLogits(_ hidden: MLXArray) -> MLXArray {
        let raw = lmHead.map { $0(hidden) } ?? model.embedTokens.asLinear(hidden)
        return logitsScaling == 1.0 ? raw : raw / logitsScaling
    }
}

public final class GraniteDoclingModel: Module, VLMModel, KVCacheDimensionProvider, LoRAModel, BasaltProbableModel {
    public static let modelType = GraniteDoclingConfiguration.modelType
    public static let supportedModelTypes = GraniteDoclingConfiguration.supportedModelTypes

    public let configuration: GraniteDoclingConfiguration
    public let vocabularySize: Int
    public let kvHeads: [Int]

    @ModuleInfo(key: "vision_model") public var visionModel: GraniteDoclingVisionEncoder
    @ModuleInfo(key: "vision_connector") public var visionConnector: GraniteDoclingConnector
    @ModuleInfo(key: "vision_fusion") public var visionFusion: GraniteDoclingCrossLayerFusion
    @ModuleInfo(key: "density_router") var densityRouter: GraniteDoclingDensityRouter?
    @ModuleInfo(key: "language_model") public var languageModel: GraniteDoclingLanguageModel

    public var loraLayers: [Module] { languageModel.model.layers }

    public init(_ config: GraniteDoclingConfiguration) {
        self.configuration = config
        self.vocabularySize = config.textConfig.vocabSize
        self.kvHeads = Array(repeating: config.textConfig.numKeyValueHeads, count: config.textConfig.numHiddenLayers)
        self._visionModel.wrappedValue = GraniteDoclingVisionEncoder(config.visionConfig)
        self._visionConnector.wrappedValue = GraniteDoclingConnector(config)
        self._visionFusion.wrappedValue = GraniteDoclingCrossLayerFusion(config)
        if let routerHidden = config.densityRouterHiddenSize {
            self._densityRouter.wrappedValue = GraniteDoclingDensityRouter(
                visionHiddenSize: config.visionConfig.hiddenSize,
                routerHiddenSize: routerHidden
            )
        }
        self._languageModel.wrappedValue = GraniteDoclingLanguageModel(config.textConfig)
    }

    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        try (0 ..< configuration.textConfig.numHiddenLayers).map { _ in
            try makeAttentionKVCache(parameters: parameters)
        }
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        forwardWithProbe(inputs, cache: cache, probe: currentBasaltForwardProbe)
    }

    public func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
        LMOutput(logits: forwardWithProbe(input.tokens, cache: cache, probe: currentBasaltForwardProbe), state: state)
    }

    package func forwardWithProbe(_ inputs: MLXArray, cache: [KVCache]?, probe: (any ForwardProbe)?) -> MLXArray {
        let ids = inputs.ndim == 1 ? inputs[.newAxis] : inputs
        let embeds = scaledTextEmbeddings(ids)
        let hidden = languageModel.model(embeds, cache: cache, probe: probe ?? currentBasaltForwardProbe)
        return languageModel.projectLogits(hidden)
    }

    public func prepare(
        _ input: LMInput,
        cache: [KVCache],
        state: LMOutput.State?,
        prefill: PrefillParameters
    ) throws -> PrepareResult {
        guard let image = input.image else { return .tokens(input.text) }
        guard (cache.first?.offset ?? 0) == 0 else {
            throw BasaltError.invalidRequestStructure(details: "granite_docling reads an image only at the start of a prompt, not after a cached prefix")
        }
        let ids = input.text.tokens.ndim == 1 ? input.text.tokens[.newAxis] : input.text.tokens
        let embeds = scaledTextEmbeddings(ids)
        let encoded = encodeVision(pixels: image.pixels, targetDType: embeds.dtype)
        let mask = ids .== configuration.imageTokenId
        let placeholderCount = mask.asType(.int32).sum().item(Int.self)
        guard placeholderCount == encoded.features.dim(0) else {
            throw BasaltError.invalidRequestStructure(
                details: "granite_docling image placeholder count (\(placeholderCount)) does not match vision tokens (\(encoded.features.dim(0)))"
            )
        }
        let merged = mergeVisualEmbeddings(textEmbeds: embeds, features: encoded.features, imageMask: mask)
        let hidden = try runPrefillChunks(
            merged: merged,
            mask: mask,
            fusionStates: encoded.fusionStates,
            postFusionStates: encoded.postFusionStates,
            cache: cache,
            prefill: prefill
        )
        prefill.progress?(merged.dim(1), merged.dim(1))
        let lastLogits = languageModel.projectLogits(hidden[0..., (hidden.dim(1) - 1)...])
        return .logits(LMOutput(logits: lastLogits, state: state))
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let mapped = GraniteDoclingCheckpoint.sanitize(weights, config: configuration)
        FlintModel.quantizeModulesMatchingPackedWeights(in: self, weights: mapped)
        return mapped
    }

    public static func isProtectedFromQuantization(_ path: String) -> Bool {
        let prefixes = ["vision_model.", "vision_connector.", "vision_fusion.", "density_router."]
        if prefixes.contains(where: { path.hasPrefix($0) }) { return true }
        return !WeightConverter.isLinearPath(path + ".weight")
    }

    public static func extractDocLang(_ raw: String, sortByReadingOrder: Bool = false) -> GraniteDocLang.Document {
        GraniteDocLang.parse(raw, sortByReadingOrder: sortByReadingOrder)
    }
}

extension GraniteDoclingModel {
    public convenience init(configurationData data: Data) throws {
        let config = try JSONDecoder.json5().decode(GraniteDoclingConfiguration.self, from: data).validated()
        self.init(config)
    }

    private static let registerProcessorResolver: Void = {
        VLMProcessorLoadingRegistry.shared.register(
            ModelTypeProcessorResolver(processorTypes: Dictionary(
                uniqueKeysWithValues: GraniteDoclingModel.supportedModelTypes.map {
                    ($0, GraniteDoclingProcessor.processorType)
                }
            ))
        )
    }()

    public static func registerAliases() async {
        _ = registerProcessorResolver
        for type in supportedModelTypes {
            await VLMTypeRegistry.shared.registerModelType(type) { data in
                try GraniteDoclingModel(configurationData: data)
            }
            await LLMTypeRegistry.shared.registerModelType(type) { data in
                try GraniteDoclingModel(configurationData: data)
            }
        }
        await VLMProcessorTypeRegistry.shared.registerProcessorType(GraniteDoclingProcessor.processorType) { data, tokenizer in
            GraniteDoclingProcessor(
                try JSONDecoder.json5().decode(GraniteDoclingProcessorConfiguration.self, from: data),
                tokenizer: tokenizer
            )
        }
    }

    package static var tinyFixtureConfig: String {
        """
        {"model_type": "granite_docling", "vocab_size": 256, "scale_factor": 2, "image_token_id": 250,
         "tie_word_embeddings": false, "intermediate_fusion_layers": {"0": 1, "1": 3},
         "vision_config": {"model_type": "siglip_vision_model", "hidden_size": 32, "intermediate_size": 64,
          "num_hidden_layers": 2, "num_attention_heads": 4, "image_size": 16, "tile_size": 16,
          "patch_size": 4, "num_channels": 3, "layer_norm_eps": 1e-6, "max_tiles": 4, "use_global_thumbnail": true},
         "text_config": {"model_type": "granite", "vocab_size": 256, "hidden_size": 64, "intermediate_size": 128,
          "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
          "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "tie_word_embeddings": false,
          "embedding_multiplier": 2.0, "logits_scaling": 2.0, "residual_multiplier": 0.5, "attention_multiplier": 0.25}}
        """
    }

    private func scaledTextEmbeddings(_ ids: MLXArray) -> MLXArray {
        let embeds = languageModel.model.embedTokens(ids)
        let mult = configuration.textConfig.embeddingMultiplier
        return mult == 1.0 ? embeds : embeds * mult
    }

    private func encodeVision(
        pixels: MLXArray,
        targetDType: DType
    ) -> (features: MLXArray, fusionStates: [Int: MLXArray], postFusionStates: [Int: MLXArray]) {
        if pixels.ndim == 2 {
            return (pixels.asType(targetDType), [:], [:])
        }
        let deepstackIndexes = configuration.visionConfig.deepstackVisualIndexes
        let visionOut = visionModel(pixels, tapLayers: visionFusion.tapLayers.union(deepstackIndexes))
        if configuration.usesDeepStackConnector {
            let deepstackInputs = deepstackIndexes.compactMap { visionOut.intermediateStates[$0] }
            let connected = visionConnector.project(visionOut.finalStates, deepstackStates: deepstackInputs)
            let postFusion = Dictionary(
                uniqueKeysWithValues: connected.deepstackFeatures.enumerated().map {
                    ($0.offset, $0.element.asType(targetDType))
                }
            )
            return (connected.features.asType(targetDType), [:], postFusion)
        }
        let connected = visionConnector(visionOut.finalStates)
            .reshaped(-1, configuration.textConfig.hiddenSize)
            .asType(targetDType)
        let fusion = visionFusion.project(intermediateStates: visionOut.intermediateStates, dtype: targetDType)
        return (connected, fusion, [:])
    }

    private func mergeVisualEmbeddings(
        textEmbeds: MLXArray,
        features: MLXArray,
        imageMask: MLXArray
    ) -> MLXArray {
        guard features.dim(0) > 0 else { return textEmbeds }
        let index = maximum(cumsum(imageMask.asType(.int32), axis: -1) - 1, 0)
        return which(imageMask[.ellipsis, .newAxis], features.take(index, axis: 0).asType(textEmbeds.dtype), textEmbeds)
    }

    private func runPrefillChunks(
        merged: MLXArray,
        mask: MLXArray,
        fusionStates: [Int: MLXArray],
        postFusionStates: [Int: MLXArray],
        cache: [KVCache],
        prefill: PrefillParameters
    ) throws -> MLXArray {
        var visualOffset = 0
        let processed = try prefill.forEachChunk(total: merged.dim(1)) { range in
            let chunkMask = mask[0..., range]
            let count = chunkMask.asType(.int32).sum().item(Int.self)
            let chunkFusion = Self.sliceFusion(fusionStates, offset: visualOffset, count: count)
            let chunkPostFusion = Self.sliceFusion(postFusionStates, offset: visualOffset, count: count)
            visualOffset += count
            _ = languageModel.model(
                merged[0..., range],
                cache: cache,
                fusionStates: chunkFusion,
                postFusionStates: chunkPostFusion,
                imageMask: count > 0 ? chunkMask : nil,
                probe: nil
            )
            asyncEval(cache)
        }
        if processed > 0 { eval(cache) }
        let tailMask = mask[0..., processed...]
        let tailCount = tailMask.asType(.int32).sum().item(Int.self)
        let tailFusion = Self.sliceFusion(fusionStates, offset: visualOffset, count: tailCount)
        let tailPostFusion = Self.sliceFusion(postFusionStates, offset: visualOffset, count: tailCount)
        return languageModel.model(
            merged[0..., processed...],
            cache: cache,
            fusionStates: tailFusion,
            postFusionStates: tailPostFusion,
            imageMask: tailCount > 0 ? tailMask : nil,
            probe: currentBasaltForwardProbe
        )
    }

    private static func sliceFusion(_ fusion: [Int: MLXArray], offset: Int, count: Int) -> [Int: MLXArray] {
        guard count > 0, !fusion.isEmpty else { return [:] }
        return fusion.mapValues { $0[offset ..< (offset + count)] }
    }
}

enum GraniteDoclingCheckpoint {
    static func sanitize(_ weights: [String: MLXArray], config: GraniteDoclingConfiguration) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for (rawKey, rawValue) in weights {
            guard !isIgnored(rawKey, config: config) else { continue }
            let key = canonicalKey(rawKey)
            guard !isIgnored(key, config: config) else { continue }
            out[key] = canonicalTensor(rawValue, key: key, config: config.visionConfig)
        }
        return out
    }

    private static func isIgnored(_ key: String, config: GraniteDoclingConfiguration) -> Bool {
        if key.contains("rotary_emb.inv_freq") || key.contains("position_ids") { return true }
        if key == "mtp" || key.hasPrefix("mtp.") || key.contains(".mtp.") { return true }
        if config.textConfig.tieWordEmbeddings && (key.hasPrefix("lm_head.") || key.hasPrefix("language_model.lm_head.")) {
            return true
        }
        return false
    }

    private static let prefixMap: [(from: String, to: String)] = [
        ("vision_tower.connector.", "vision_connector."),
        ("vision_model.connector.", "vision_connector."),
        ("vision_tower.", "vision_model."),
        ("connector.", "vision_connector."),
        ("multi_modal_projector.", "vision_connector."),
        ("intermediate_fusion.", "vision_fusion."),
        ("cross_layer_fusion.", "vision_fusion."),
        ("text_model.", "language_model.model."),
        ("language_model.text_model.", "language_model.model."),
        ("lm_head.", "language_model.lm_head."),
        ("embed_tokens.", "language_model.model.embed_tokens."),
        ("layers.", "language_model.model.layers."),
        ("norm.", "language_model.model.norm."),
    ]

    private static func canonicalKey(_ rawKey: String) -> String {
        var key = rawKey.hasPrefix("model.") ? String(rawKey.dropFirst("model.".count)) : rawKey
        if let rule = prefixMap.first(where: { key.hasPrefix($0.from) }) {
            key = rule.to + key.dropFirst(rule.from.count)
        }
        if key.hasPrefix("vision_model.encoder.layers.") {
            key = "vision_model.layers." + key.dropFirst("vision_model.encoder.layers.".count)
        }
        if key.hasPrefix("vision_connector.proj.") {
            key = "vision_connector.modality_projection.proj." + key.dropFirst("vision_connector.proj.".count)
        }
        if key.hasPrefix("vision_fusion."), !key.hasPrefix("vision_fusion.projectors.") {
            let tail = String(key.dropFirst("vision_fusion.".count))
            if let dot = tail.firstIndex(of: "."), Int(tail[..<dot]) != nil {
                key = "vision_fusion.projectors." + tail
            }
        }
        return key
    }

    private static func canonicalTensor(
        _ value: MLXArray,
        key: String,
        config: GraniteDoclingVisionConfiguration
    ) -> MLXArray {
        guard key.hasSuffix("patch_embedding.weight"), value.ndim == 4,
              value.dim(1) == config.numChannels,
              value.dim(2) == config.patchSize,
              value.dim(3) == config.patchSize,
              value.dim(1) != value.dim(2) else {
            return value
        }
        return value.transposed(0, 2, 3, 1)
    }
}
