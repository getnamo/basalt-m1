import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM

public struct SAM3MaskOutput {
    public let masks: MLXArray
    public let iouScores: MLXArray
    public let objectScores: MLXArray
}

public final class SAM3VideoModel: Module, LLMModel, KVCacheDimensionProvider {
    public static let modelType = SAM3Configuration.modelType
    public static let imageModelType = SAM3Configuration.imageModelType
    public static let supportedModelTypes = SAM3Configuration.supportedModelTypes

    public let configuration: SAM3Configuration
    public let vocabularySize: Int
    public let kvHeads: [Int]

    @ModuleInfo(key: "vision_encoder") var visionEncoder: SAM3VisionModel
    @ModuleInfo(key: "tracker_neck") var trackerNeck: SAM3VisionNeck
    @ModuleInfo(key: "shared_image_embedding") var sharedImageEmbedding: SAM3PositionalEmbedding2D
    @ModuleInfo(key: "prompt_encoder") var promptEncoder: SAM3PromptEncoder
    @ModuleInfo(key: "mask_decoder") var maskDecoder: SAM3MaskDecoder
    @ModuleInfo(key: "memory_attention") var memoryAttention: SAM3MemoryAttention
    @ModuleInfo(key: "memory_encoder") var memoryEncoder: SAM3MemoryEncoder
    @ParameterInfo(key: "no_memory_embedding") var noMemoryEmbedding: MLXArray
    @ParameterInfo(key: "no_memory_positional_encoding") var noMemoryPositionalEncoding: MLXArray
    @ParameterInfo(key: "memory_temporal_positional_encoding") var memoryTemporalPositionalEncoding: MLXArray

    public init(_ configuration: SAM3Configuration) {
        self.configuration = configuration
        self.vocabularySize = 256
        let tracker = configuration.trackerConfig
        self.kvHeads = Array(repeating: tracker.memoryAttentionNumAttentionHeads, count: tracker.memoryAttentionNumLayers)
        self._visionEncoder.wrappedValue = SAM3VisionModel(configuration.visionConfig)
        self._trackerNeck.wrappedValue = SAM3VisionNeck(configuration.visionConfig)
        self._sharedImageEmbedding.wrappedValue = SAM3PositionalEmbedding2D(numPosFeats: tracker.maskDecoderConfig.hiddenSize / 2)
        self._promptEncoder.wrappedValue = SAM3PromptEncoder(tracker.promptEncoderConfig)
        self._maskDecoder.wrappedValue = SAM3MaskDecoder(tracker.maskDecoderConfig)
        self._memoryAttention.wrappedValue = SAM3MemoryAttention(tracker)
        self._memoryEncoder.wrappedValue = SAM3MemoryEncoder(tracker)
        let memDim = tracker.memoryAttentionHiddenSize
        let memOut = tracker.memoryEncoderOutputChannels
        self._noMemoryEmbedding.wrappedValue = MLXArray.zeros([1, 1, memDim])
        self._noMemoryPositionalEncoding.wrappedValue = MLXArray.zeros([1, 1, memDim])
        self._memoryTemporalPositionalEncoding.wrappedValue = MLXArray.zeros([tracker.numMaskmem, 1, 1, memOut])
        super.init()
        train(false)
    }

    public convenience init(configurationData data: Data) throws {
        let decoded = try JSONDecoder.json5().decode(SAM3Configuration.self, from: data).validated()
        self.init(decoded)
    }

    public var loraLayers: [Module] {
        visionEncoder.backbone.layers + memoryAttention.layers
    }
}

extension SAM3VideoModel {
    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        []
    }

    public func encodeVision(_ pixelValues: MLXArray) -> (backboneFeatures: MLXArray, fpnFeatures: [MLXArray]) {
        let nhwc = normalizedNHWC(pixelValues)
        let visionOut = visionEncoder(nhwc)
        let trackerFPN = trackerNeck(visionOut.backboneFeatures)
        return (visionOut.backboneFeatures, trackerFPN)
    }

    public func attendMemory(
        visionFeaturesNHWC: MLXArray,
        memoryFeatures: MLXArray?,
        memoryPosEnc: MLXArray?
    ) -> MLXArray {
        let (b, h, w, c) = (visionFeaturesNHWC.dim(0), visionFeaturesNHWC.dim(1), visionFeaturesNHWC.dim(2), visionFeaturesNHWC.dim(3))
        let flat = visionFeaturesNHWC.reshaped(b, h * w, c)
        guard let memoryFeatures, let memoryPosEnc else {
            return (flat + broadcast(noMemoryEmbedding.asType(flat.dtype), to: flat.shape)).reshaped(b, h, w, c)
        }
        let attended = memoryAttention(
            currVisionFeatures: flat,
            memory: memoryFeatures,
            memoryPosEmbed: memoryPosEnc,
            height: h,
            width: w
        )
        return attended.reshaped(b, h, w, c)
    }

    public func decodeMasks(
        imageEmbeddingsNHWC: MLXArray,
        highResFeaturesNHWC: [MLXArray],
        pointCoords: MLXArray? = nil,
        pointLabels: MLXArray? = nil,
        maskInput: MLXArray? = nil,
        multimaskOutput: Bool = true
    ) -> SAM3MaskOutput {
        let (h, w) = (imageEmbeddingsNHWC.dim(1), imageEmbeddingsNHWC.dim(2))
        let imagePE = sharedImageEmbedding.denseGrid(height: h, width: w, dtype: imageEmbeddingsNHWC.dtype).expandedDimensions(axis: 0)
        let prompts = promptEncoder(
            pointCoords: pointCoords,
            pointLabels: pointLabels,
            maskInput: maskInput,
            embedHeight: h,
            embedWidth: w
        )
        let decoded = maskDecoder(
            imageEmbeddingsNHWC: imageEmbeddingsNHWC,
            imagePENHWC: imagePE,
            sparsePromptEmbeddings: prompts.sparse,
            densePromptEmbeddings: prompts.dense,
            highResFeaturesNHWC: highResFeaturesNHWC,
            multimaskOutput: multimaskOutput
        )
        return SAM3MaskOutput(masks: decoded.masks, iouScores: decoded.iouScores, objectScores: decoded.objectScores)
    }

    public func encodeMemory(visionFeaturesNHWC: MLXArray, maskLogits: MLXArray) -> MLXArray {
        let maskNHWC = maskLogits.ndim == 4 ? maskLogits.transposed(0, 2, 3, 1) : maskLogits.expandedDimensions(axis: -1)
        return memoryEncoder(visionFeaturesNHWC: visionFeaturesNHWC, maskNHWC: maskNHWC)
    }
}

extension SAM3VideoModel {
    public func segmentVideo(
        frames: [MLXArray],
        pointCoords: MLXArray? = nil,
        pointLabels: MLXArray? = nil,
        multimaskOutput: Bool = false
    ) -> [SAM3MaskOutput] {
        var outputs: [SAM3MaskOutput] = []
        outputs.reserveCapacity(frames.count)
        var memoryBank: [MLXArray] = []
        var posBank: [MLXArray] = []
        let maxMem = max(1, configuration.trackerConfig.numMaskmem)
        for (idx, frame) in frames.enumerated() {
            let encoded = encodeVision(frame)
            let fpn = encoded.fpnFeatures
            let lowRes = fpn.count >= 3 ? fpn[2] : fpn[fpn.count - 1]
            let highRes = fpn.count >= 2 ? [fpn[0], fpn[1]] : fpn
            let memCat = memoryBank.isEmpty ? nil : concatenated(memoryBank, axis: 1)
            let posCat = posBank.isEmpty ? nil : concatenated(posBank, axis: 1)
            let conditioned = attendMemory(visionFeaturesNHWC: lowRes, memoryFeatures: memCat, memoryPosEnc: posCat)
            let result = decodeMasks(
                imageEmbeddingsNHWC: conditioned,
                highResFeaturesNHWC: highRes,
                pointCoords: idx == 0 ? pointCoords : nil,
                pointLabels: idx == 0 ? pointLabels : nil,
                multimaskOutput: multimaskOutput
            )
            outputs.append(result)
            let bestMask = result.masks[0..., 0 ..< 1, 0..., 0...]
            let memFeat = encodeMemory(visionFeaturesNHWC: lowRes, maskLogits: bestMask)
            let (mb, mh, mw, mc) = (memFeat.dim(0), memFeat.dim(1), memFeat.dim(2), memFeat.dim(3))
            let tempSlot = min(idx, maxMem - 1)
            let tempBias = memoryTemporalPositionalEncoding[tempSlot].asType(memFeat.dtype)
            let spatialPos = sharedImageEmbedding.denseGrid(height: mh, width: mw, dtype: memFeat.dtype)[.newAxis, 0..., 0..., ..<mc]
            memoryBank.append(memFeat.reshaped(mb, mh * mw, mc))
            posBank.append(broadcast(spatialPos + tempBias, to: [mb, mh, mw, mc]).reshaped(mb, mh * mw, mc))
            if memoryBank.count > maxMem {
                memoryBank.removeFirst()
                posBank.removeFirst()
            }
        }
        return outputs
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let vit = configuration.visionConfig.backboneConfig
        let batch = inputs.ndim == 4 ? inputs.dim(0) : 1
        let frames: MLXArray
        if inputs.ndim == 4 {
            frames = inputs
        } else {
            let img = vit.imageSize
            frames = MLXArray.zeros([batch, img, img, vit.numChannels], dtype: .float32)
        }
        let encoded = encodeVision(frames)
        let fpn = encoded.fpnFeatures
        let lowRes = fpn.count >= 3 ? fpn[2] : fpn[fpn.count - 1]
        let highRes = fpn.count >= 2 ? [fpn[0], fpn[1]] : fpn
        let conditioned = attendMemory(visionFeaturesNHWC: lowRes, memoryFeatures: nil, memoryPosEnc: nil)
        let out = decodeMasks(imageEmbeddingsNHWC: conditioned, highResFeaturesNHWC: highRes, multimaskOutput: true)
        return out.masks
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        sanitize(weights: weights, metadata: [:])
    }

    public func sanitize(weights: [String: MLXArray], metadata: [String: String]) -> [String: MLXArray] {
        let expectedShapes = Dictionary(uniqueKeysWithValues: parameters().flattened().map { ($0.0, $0.1.shape) })
        return SAM3Checkpoint.sanitize(
            weights,
            config: configuration,
            metadata: metadata,
            expectedKeys: Set(expectedShapes.keys),
            expectedShapes: expectedShapes
        )
    }

    public static func registerAliases() async {
        for type in supportedModelTypes {
            await LLMTypeRegistry.shared.registerModelType(type) { data in
                try SAM3VideoModel(configurationData: data)
            }
            await VLMTypeRegistry.shared.registerModelType(type) { data in
                try SAM3VideoModel(configurationData: data)
            }
        }
    }

    private func normalizedNHWC(_ pixelValues: MLXArray) -> MLXArray {
        var img = pixelValues
        if img.ndim == 3 { img = img.expandedDimensions(axis: 0) }
        if img.dim(1) == configuration.visionConfig.backboneConfig.numChannels && img.dim(3) != configuration.visionConfig.backboneConfig.numChannels {
            img = img.transposed(0, 2, 3, 1)
        }
        return img.asType(visionEncoder.backbone.embeddings.positionEmbeddings.dtype)
    }
}
