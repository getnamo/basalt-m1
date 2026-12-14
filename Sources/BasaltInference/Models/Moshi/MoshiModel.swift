import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM
import BasaltCore

public struct MoshiFrameStepResult {
    public let textToken: MLXArray
    public let agentAudioCodes: MLXArray
    public let textLogits: MLXArray
    public let audioLogits: MLXArray
}

public final class MoshiModel: Module, LLMModel, KVCacheDimensionProvider, LoRAModel {
    public static let modelType = "moshi"
    public static let supportedModelTypes = [modelType, "moshi_7b", "moshiko", "moshika", "personaplex"]

    public let configuration: MoshiConfiguration
    public let vocabularySize: Int
    public let kvHeads: [Int]

    @ModuleInfo(key: "text_emb") var textEmb: Embedding
    @ModuleInfo(key: "emb") var audioEmbs: [Embedding]
    @ModuleInfo(key: "transformer") var transformer: [MoshiTemporalLayer]
    @ModuleInfo(key: "out_norm") var outNorm: RMSNorm
    @ModuleInfo(key: "text_linear") var textLinear: Linear?
    @ModuleInfo(key: "depformer") var depformer: MoshiDepthTransformer

    public init(_ config: MoshiConfiguration) {
        self.configuration = config
        self.vocabularySize = config.textVocabSize
        self.kvHeads = Array(repeating: config.numKeyValueHeads, count: config.numHiddenLayers)
        self._textEmb.wrappedValue = Embedding(embeddingCount: config.textVocabSize, dimensions: config.hiddenSize)
        self._audioEmbs.wrappedValue = (0 ..< config.totalCodebooks).map { _ in
            Embedding(embeddingCount: config.audioEmbeddingVocabSize, dimensions: config.hiddenSize)
        }
        self._transformer.wrappedValue = (0 ..< config.numHiddenLayers).map { _ in MoshiTemporalLayer(config) }
        self._outNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        if !config.tieWordEmbeddings {
            self._textLinear.wrappedValue = Linear(config.hiddenSize, config.textVocabSize, bias: false)
        }
        self._depformer.wrappedValue = MoshiDepthTransformer(config)
        super.init()
    }

    public convenience init(configurationData data: Data) throws {
        let config = try JSONDecoder.json5().decode(MoshiConfiguration.self, from: data).validated()
        self.init(config)
    }

    public var loraLayers: [Module] { transformer }

    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        try (0 ..< configuration.numHiddenLayers).map { _ in
            try makeAttentionKVCache(parameters: parameters)
        }
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let maxText = Int32(textEmb.weight.dim(0) - 1)
        let hidden = forwardTemporal(inputsEmbeds: textEmb(clip(inputs, min: 0, max: maxText)), cache: cache)
        return projectTextLogits(hidden)
    }

    public func forwardTemporal(inputsEmbeds: MLXArray, cache: [KVCache]?) -> MLXArray {
        var h = inputsEmbeds
        let mask = createAttentionMask(h: h, cache: cache?.first)
        for (index, layer) in transformer.enumerated() {
            let layerCache = cache.flatMap { index < $0.count ? $0[index] : nil }
            h = layer(h, mask: mask, cache: layerCache)
        }
        return outNorm(h)
    }

    public func projectTextLogits(_ hidden: MLXArray) -> MLXArray {
        textLinear.map { $0(hidden) } ?? textEmb.asLinear(hidden)
    }

    public func stepFrame(
        textToken: MLXArray,
        agentAudioCodes: MLXArray,
        userAudioCodes: MLXArray,
        cache: [KVCache],
        sampling: MoshiStepSampling = .greedy
    ) -> MoshiFrameStepResult {
        let frameIdx = cache.first?.offset ?? 0
        let maxAudio = Int32(configuration.audioEmbeddingVocabSize - 1)
        let maxText = Int32(textEmb.weight.dim(0) - 1)
        var fused = textEmb(clip(textToken, min: 0, max: maxText))
        let agentCount = min(configuration.numAgentCodebooks, agentAudioCodes.dim(-1))
        for q in 0 ..< agentCount {
            let codes = clip(agentAudioCodes[0..., q], min: 0, max: maxAudio)
            fused = fused + audioEmbs[q](codes)
        }
        let userCount = min(configuration.numUserCodebooks, userAudioCodes.dim(-1))
        for q in 0 ..< userCount {
            let codes = clip(userAudioCodes[0..., q], min: 0, max: maxAudio)
            fused = fused + audioEmbs[configuration.numAgentCodebooks + q](codes)
        }
        let temporalHidden = forwardTemporal(inputsEmbeds: fused.expandedDimensions(axis: 1), cache: cache)
            .squeezed(axis: 1)
        let textLogits = projectTextLogits(temporalHidden)
        let baseOffset = frameIdx * (configuration.numAgentCodebooks + 1)
        let nextText = sampling.sample(textLogits, stepOffset: baseOffset)
        let depth = depformer.generate(
            temporalHidden: temporalHidden,
            textToken: nextText,
            sampling: sampling,
            stepOffsetBase: baseOffset + 1
        )
        return MoshiFrameStepResult(
            textToken: nextText,
            agentAudioCodes: depth.codes,
            textLogits: textLogits,
            audioLogits: depth.logits
        )
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        MoshiWeightSanitizer.sanitize(weights, config: configuration, model: self)
    }
}

extension MLXInferenceEngine {
    static func registerMoshiAliases() async {
        for type in MoshiModel.supportedModelTypes {
            await LLMTypeRegistry.shared.registerModelType(type) { data in
                try MoshiModel(configurationData: data)
            }
            await VLMTypeRegistry.shared.registerModelType(type) { data in
                try MoshiModel(configurationData: data)
            }
        }
    }
}
