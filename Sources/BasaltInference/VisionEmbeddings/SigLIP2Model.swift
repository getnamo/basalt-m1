import Foundation
import MLX
import MLXNN
import MLXLMCommon
import BasaltCore

final class SigLIP2TextEmbeddings: Module {
    @ModuleInfo(key: "token_embedding") var tokenEmbedding: Embedding
    @ModuleInfo(key: "position_embedding") var positionEmbedding: Embedding

    init(_ config: SigLIP2TextConfiguration) {
        self._tokenEmbedding.wrappedValue = Embedding(embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
        self._positionEmbedding.wrappedValue = Embedding(embeddingCount: config.maxPositionEmbeddings, dimensions: config.hiddenSize)
    }

    func callAsFunction(_ inputIds: MLXArray) -> MLXArray {
        let seqLength = inputIds.dim(1)
        let positionIds = MLXArray(0 ..< seqLength)[.newAxis, 0...]
        return tokenEmbedding(inputIds) + positionEmbedding(positionIds)
    }
}

final class SigLIP2TextTransformer: Module {
    @ModuleInfo(key: "embeddings") var embeddings: SigLIP2TextEmbeddings
    @ModuleInfo(key: "encoder") var encoder: SigLIPEncoder
    @ModuleInfo(key: "final_layer_norm") var finalLayerNorm: LayerNorm
    @ModuleInfo(key: "head") var head: Linear

    init(_ config: SigLIP2TextConfiguration) {
        self._embeddings.wrappedValue = SigLIP2TextEmbeddings(config)
        self._encoder.wrappedValue = SigLIPEncoder(
            numHiddenLayers: config.numHiddenLayers,
            hiddenSize: config.hiddenSize,
            intermediateSize: config.intermediateSize,
            numAttentionHeads: config.numAttentionHeads,
            layerNormEps: config.layerNormEps,
            activation: config.activation)
        self._finalLayerNorm.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        self._head.wrappedValue = Linear(config.hiddenSize, config.effectiveProjectionSize, bias: true)
    }

    func callAsFunction(inputIds: MLXArray, attentionMask: MLXArray?) -> MLXArray {
        let hidden = embeddings(inputIds)
        let sdpaMask: MLXFast.ScaledDotProductAttentionMaskMode = attentionMask.map {
            .array($0.asType(.bool)[0..., .newAxis, .newAxis, 0...])
        } ?? .none
        let encoded = encoder(hidden, mask: sdpaMask)
        let normed = finalLayerNorm(encoded)
        let pooled = normed[0..., normed.dim(1) - 1, 0...]
        return head(pooled)
    }
}

enum SigLIP2Sanitizer {
    static func sanitize(
        _ weights: [String: MLXArray],
        metadata: [String: String],
        visionOnly: Bool
    ) -> [String: MLXArray] {
        let isMLXFormat = metadata["format"] == "mlx"
        let hasVisionPrefix = weights.keys.contains(where: { $0.hasPrefix("vision_model.") })
        var result: [String: MLXArray] = [:]
        result.reserveCapacity(weights.count)
        for rawKey in weights.keys.sorted() {
            guard let rawValue = weights[rawKey],
                  let key = resolvedKey(rawKey, visionOnly: visionOnly, hasVisionPrefix: hasVisionPrefix) else {
                continue
            }
            if insertSplitAttentionProj(rawKey: rawKey, key: key, value: rawValue, into: &result) {
                continue
            }
            let transformed = transformedWeight(key: key, value: rawValue, isMLXFormat: isMLXFormat)
            insert(key: key, rawKey: rawKey, value: transformed, into: &result)
        }
        return result
    }

    private static func insert(
        key: String,
        rawKey: String,
        value: MLXArray,
        into result: inout [String: MLXArray]
    ) {
        if result[key] != nil {
            result["__collision__.\(rawKey)"] = value
        } else {
            result[key] = value
        }
    }

    private static func resolvedKey(_ rawKey: String, visionOnly: Bool, hasVisionPrefix: Bool) -> String? {
        var key = rawKey
        if visionOnly {
            if !hasVisionPrefix && isUnprefixedVisionKey(key) {
                key = "vision_model." + key
            } else if key.hasPrefix("text_model.") || key == "logit_scale" || key == "logit_bias" {
                return nil
            }
        }
        return key.hasSuffix(".position_ids") ? nil : key
    }

    private static func insertSplitAttentionProj(
        rawKey: String,
        key: String,
        value: MLXArray,
        into result: inout [String: MLXArray]
    ) -> Bool {
        guard value.dim(0) % 3 == 0 else { return false }
        let dim = value.dim(0) / 3
        if key.hasSuffix(".head.attention.in_proj_weight") {
            let prefix = String(key.dropLast("in_proj_weight".count))
            insert(key: prefix + "q_proj.weight", rawKey: rawKey, value: value[0 ..< dim, 0...], into: &result)
            insert(key: prefix + "k_proj.weight", rawKey: rawKey, value: value[dim ..< (2 * dim), 0...], into: &result)
            insert(key: prefix + "v_proj.weight", rawKey: rawKey, value: value[(2 * dim) ..< (3 * dim), 0...], into: &result)
            return true
        }
        if key.hasSuffix(".head.attention.in_proj_bias") {
            let prefix = String(key.dropLast("in_proj_bias".count))
            insert(key: prefix + "q_proj.bias", rawKey: rawKey, value: value[0 ..< dim], into: &result)
            insert(key: prefix + "k_proj.bias", rawKey: rawKey, value: value[dim ..< (2 * dim)], into: &result)
            insert(key: prefix + "v_proj.bias", rawKey: rawKey, value: value[(2 * dim) ..< (3 * dim)], into: &result)
            return true
        }
        return false
    }

    private static func transformedWeight(key: String, value: MLXArray, isMLXFormat: Bool) -> MLXArray {
        if key == "vision_model.embeddings.patch_embedding.weight", value.ndim == 4 {
            let isAlreadyNHWC = isMLXFormat || (value.dim(3) == 3 && value.dim(1) != 3)
            let nhwc = isAlreadyNHWC ? value : value.transposed(0, 2, 3, 1)
            return nhwc.reshaped(nhwc.dim(0), -1)
        }
        if (key == "logit_scale" || key == "logit_bias"), value.ndim == 0 {
            return value.reshaped(1)
        }
        return value
    }

    private static func isUnprefixedVisionKey(_ key: String) -> Bool {
        key.hasPrefix("embeddings.") || key.hasPrefix("encoder.")
            || key.hasPrefix("post_layernorm.") || key.hasPrefix("head.")
    }
}

final class SigLIP2VisionModel: Module, BaseLanguageModel {
    let config: SigLIP2VisionConfiguration

    @ModuleInfo(key: "vision_model") var visionModel: SigLIP2VisionTransformer

    init(_ config: SigLIP2VisionConfiguration) {
        self.config = config
        self._visionModel.wrappedValue = SigLIP2VisionTransformer(config)
    }

    func encodeImages(_ images: [PreparedVisionImage]) -> MLXArray {
        visionModel(images)
    }

    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        SigLIP2Sanitizer.sanitize(weights, metadata: [:], visionOnly: true)
    }

    func sanitize(weights: [String: MLXArray], metadata: [String: String]) -> [String: MLXArray] {
        SigLIP2Sanitizer.sanitize(weights, metadata: metadata, visionOnly: true)
    }
}

final class SigLIP2Model: Module, BaseLanguageModel {
    let visionConfig: SigLIP2VisionConfiguration
    let textConfig: SigLIP2TextConfiguration

    @ModuleInfo(key: "vision_model") var visionModel: SigLIP2VisionTransformer
    @ModuleInfo(key: "text_model") var textModel: SigLIP2TextTransformer
    @ParameterInfo(key: "logit_scale") var logitScale: MLXArray
    @ParameterInfo(key: "logit_bias") var logitBias: MLXArray

    init(vision: SigLIP2VisionConfiguration, text: SigLIP2TextConfiguration) {
        self.visionConfig = vision
        self.textConfig = text
        self._visionModel.wrappedValue = SigLIP2VisionTransformer(vision)
        self._textModel.wrappedValue = SigLIP2TextTransformer(text)
        self._logitScale.wrappedValue = zeros([1])
        self._logitBias.wrappedValue = zeros([1])
    }

    func encodeImages(_ images: [PreparedVisionImage]) -> MLXArray {
        visionModel(images)
    }

    func encodeText(inputIds: MLXArray, attentionMask: MLXArray?) -> MLXArray {
        textModel(inputIds: inputIds, attentionMask: attentionMask)
    }

    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        SigLIP2Sanitizer.sanitize(weights, metadata: [:], visionOnly: false)
    }

    func sanitize(weights: [String: MLXArray], metadata: [String: String]) -> [String: MLXArray] {
        SigLIP2Sanitizer.sanitize(weights, metadata: metadata, visionOnly: false)
    }

    static func scoreSimilarity(
        imageVectors: [[Float]],
        textVectors: [[Float]],
        logitScale: Float,
        logitBias: Float
    ) -> ImageTextSimilarity {
        var cosines: [[Float]] = []
        var logits: [[Float]] = []
        var probabilities: [[Float]] = []
        cosines.reserveCapacity(imageVectors.count)
        logits.reserveCapacity(imageVectors.count)
        probabilities.reserveCapacity(imageVectors.count)
        for imageVector in imageVectors {
            var rowCosines: [Float] = []
            var rowLogits: [Float] = []
            var rowProbs: [Float] = []
            rowCosines.reserveCapacity(textVectors.count)
            rowLogits.reserveCapacity(textVectors.count)
            rowProbs.reserveCapacity(textVectors.count)
            for textVector in textVectors {
                let cos = EmbeddingMath.cosineSimilarity(imageVector, textVector)
                let (logit, prob) = EmbeddingMath.calibratedSimilarity(
                    cosine: cos,
                    logitScale: logitScale,
                    logitBias: logitBias)
                rowCosines.append(cos)
                rowLogits.append(logit)
                rowProbs.append(prob)
            }
            cosines.append(rowCosines)
            logits.append(rowLogits)
            probabilities.append(rowProbs)
        }
        return ImageTextSimilarity(cosines: cosines, logits: logits, probabilities: probabilities)
    }
}
