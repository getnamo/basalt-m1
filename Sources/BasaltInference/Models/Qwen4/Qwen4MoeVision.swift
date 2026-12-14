import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

public final class Qwen4MoeMultimodalInnerModel: Module {
    @ModuleInfo(key: "visual") public var visual: Qwen4VisionModel
    @ModuleInfo(key: "language_model") public var languageModel: Qwen4ExpTextModel

    public init(_ config: Qwen4ExpConfiguration) {
        self._visual.wrappedValue = Qwen4VisionModel(config.base.visionConfig ?? Qwen4VisionConfiguration())
        self._languageModel.wrappedValue = Qwen4ExpTextModel(config)
        super.init()
    }
}

public final class Qwen4MoeVLModel: Module, VLMModel, KVCacheDimensionProvider, LoRAModel, BasaltProbableModel, Qwen4PLEHost {
    public let vocabularySize: Int
    public let kvHeads: [Int]
    public let configuration: Qwen4ExpConfiguration

    @ModuleInfo(key: "model") public var model: Qwen4MoeMultimodalInnerModel
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ config: Qwen4ExpConfiguration) {
        self.configuration = config
        self.vocabularySize = config.base.vocabSize
        self.kvHeads = (0 ..< config.base.numHiddenLayers).map { index in
            config.base.isLinearLayer(index) ? config.base.linearNumValueHeads : config.base.numKeyValueHeads
        }
        self._model.wrappedValue = Qwen4MoeMultimodalInnerModel(config)
        if !config.base.tieWordEmbeddings {
            self._lmHead.wrappedValue = Linear(config.base.hiddenSize, config.base.vocabSize, bias: false)
        }
        super.init()
    }

    public convenience init(configurationData data: Data) throws {
        let config = try JSONDecoder.json5().decode(Qwen4ExpConfiguration.self, from: data).validated()
        self.init(config)
    }

    public var loraLayers: [Module] { model.languageModel.layers }
    package var pleConfiguration: Qwen4ExpConfiguration { configuration }

    package func attachNGramRowStore(_ store: NGramRowStore?, layerIdx: Int? = nil) {
        model.languageModel.attachNGramRowStore(store, layerIdx: layerIdx)
    }

    public func newCache(parameters _: GenerateParameters?) throws -> [any KVCache] {
        model.languageModel.newLayerCaches()
    }

    public func prepare(
        _ input: LMInput,
        cache: [any KVCache],
        state _: LMOutput.State?,
        prefill: PrefillParameters
    ) throws -> PrepareResult {
        try Qwen4Model.withPrefillGDNMode(cache) {
            let tokens = input.text.tokens.ndim == 1 ? input.text.tokens.expandedDimensions(axis: 0) : input.text.tokens
            let embeds = try mergedEmbeddings(inputIds: tokens, pixelValues: input.image?.pixels, frames: input.image?.frames ?? [])
            let totalPositions = embeds.dim(1)
            let processed = try prefill.forEachChunk(total: totalPositions) { range in
                _ = model.languageModel(
                    inputsEmbeds: embeds[0..., range, 0...],
                    pleInputIds: tokens[0..., range],
                    cache: cache,
                    probe: currentBasaltForwardProbe
                )
                asyncEval(cache)
            }
            if processed > 0 { eval(cache) }
            let hidden = model.languageModel(
                inputsEmbeds: embeds[0..., processed..., 0...],
                pleInputIds: tokens[0..., processed...],
                cache: cache,
                probe: currentBasaltForwardProbe
            )
            let logits = projectLogits(
                prefill.lastRowLogitsOnly && hidden.dim(1) > 1 ? hidden[.ellipsis, (-1)..., 0...] : hidden
            )
            prefill.progress?(totalPositions, totalPositions)
            return .logits(LMOutput(logits: logits))
        }
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [any KVCache]?) -> MLXArray {
        forwardWithProbe(inputs, cache: cache, probe: currentBasaltForwardProbe)
    }

    package func forwardWithProbe(_ inputs: MLXArray, cache: [KVCache]?, probe: (any ForwardProbe)?) -> MLXArray {
        projectLogits(model.languageModel(inputs, cache: cache, probe: probe ?? currentBasaltForwardProbe))
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var mapped = Qwen4Checkpoint.sanitizeMultimodal(
            weights,
            config: configuration.base,
            pleConvKernelSize: configuration.pleConvKernelSize
        )
        Qwen4Checkpoint.dequantizeBlockFP8(&mapped, configuredBlockSize: configuration.fp8BlockSize)
        Qwen4Checkpoint.sanitizeMoEAndPLE(&mapped, config: configuration, textPrefix: "model.language_model")
        FlintModel.quantizeModulesMatchingPackedWeights(in: self, weights: mapped)
        return mapped
    }

    private func projectLogits(_ hidden: MLXArray) -> MLXArray {
        if let lmHead {
            return lmHead(hidden)
        }
        return model.languageModel.embedTokens.asLinear(hidden)
    }

    private func mergedEmbeddings(inputIds: MLXArray, pixelValues: MLXArray?, frames: [THW]) throws -> MLXArray {
        let embeds = model.languageModel.embedTokens(inputIds)
        guard let pixelValues else { return embeds }
        let visionOut = model.visual(pixelValues, gridTHW: frames).poolerOutput.asType(embeds.dtype)
        let flatIds = inputIds.asArray(Int.self)
        let positions = flatIds.enumerated().compactMap { index, tokenId in
            (tokenId == configuration.base.imageTokenId || tokenId == configuration.base.videoTokenId) ? Int32(index) : nil
        }
        guard positions.count == visionOut.dim(0) else {
            throw VLMError.processing("Qwen4Moe image tokens (\(positions.count)) != vision features (\(visionOut.dim(0)))")
        }
        guard !positions.isEmpty else { return embeds }
        embeds[0..., MLXArray(positions), 0...] = visionOut.expandedDimensions(axis: 0)
        return embeds
    }
}

extension Qwen4MoeVLModel: Qwen4LoopedBridgeHost {
    package var loopBaseConfiguration: Qwen4ExpConfiguration { configuration }

    package func setLoopBridge(_ bridge: Qwen4LoopBridge?) throws(BasaltError) {
        if let bridge {
            try bridge.config.validated(
                numLayers: configuration.base.numHiddenLayers,
                modelHCCount: configuration.base.hcCount,
                modelHiddenSize: configuration.base.hiddenSize,
                pleLayerIndices: configuration.pleMode == .engramMultiHead
                    ? configuration.engramPLELayerIndices
                    : (configuration.pleMode == .legacySharded ? [configuration.pleLayerIdx] : [])
            )
        }
        model.languageModel.loopBridge = bridge
    }
}

package struct Qwen4ProcessorLoadingResolver: VLMProcessorLoadingResolver {
    package static let supportedModelTypes: Set<String> = ["qwen4", "qwen4_moe"]

    private struct FallbackPayload: Encodable {
        let image_mean: [Double]
        let image_std: [Double]
        let min_pixels: Int
        let max_pixels: Int
        let merge_size: Int
        let patch_size: Int
        let temporal_patch_size: Int
        let image_processor_type: String
    }

    package init() {}

    package func fallbackProcessorConfiguration(
        for context: VLMProcessorLoadingContext
    ) throws -> VLMProcessorConfiguration? {
        guard Self.supportedModelTypes.contains(context.modelType.lowercased()) else { return nil }
        let config = try JSONDecoder.json5().decode(Qwen4Configuration.self, from: context.configurationData)
        let vision = config.visionConfig ?? Qwen4VisionConfiguration()
        let payload = FallbackPayload(
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            min_pixels: 65_536,
            max_pixels: 16_777_216,
            merge_size: vision.spatialMergeSize,
            patch_size: vision.patchSize,
            temporal_patch_size: vision.temporalPatchSize,
            image_processor_type: "Qwen2VLImageProcessorFast"
        )
        return VLMProcessorConfiguration(
            data: try JSONEncoder().encode(payload),
            processorType: "Qwen3VLProcessor"
        )
    }

    package func processorType(
        for context: VLMProcessorLoadingContext,
        declaredProcessorType: String?
    ) throws -> String? {
        guard Self.supportedModelTypes.contains(context.modelType.lowercased()) else { return nil }
        if let declaredProcessorType, !declaredProcessorType.isEmpty,
           declaredProcessorType == "Qwen3VLProcessor" {
            return declaredProcessorType
        }
        return "Qwen3VLProcessor"
    }
}
