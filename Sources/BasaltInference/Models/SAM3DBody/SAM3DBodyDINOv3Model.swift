import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM

public struct SAM3DBodyPrediction {
    public let poseParams: MLXArray
    public let globalRot6D: MLXArray
    public let bodyPose: MLXArray
    public let shapeParams: MLXArray
    public let scaleParams: MLXArray
    public let handPose: MLXArray
    public let faceExpr: MLXArray
    public let cameraParams: MLXArray
    public let intermediatePoseParams: [MLXArray]
    public let vertices3D: MLXArray
    public let joints3D: MLXArray
    public let handClassLogits: MLXArray?
    public let handBBoxes: MLXArray?
}

public final class SAM3DBodyDINOv3Model: Module, LLMModel, KVCacheDimensionProvider {
    public static let modelType = SAM3DBodyConfiguration.modelType
    public static let dinov3ModelType = SAM3DBodyConfiguration.dinov3ModelType
    public static let supportedModelTypes = SAM3DBodyConfiguration.supportedModelTypes

    public let configuration: SAM3DBodyConfiguration
    public let vocabularySize: Int
    public let kvHeads: [Int]

    @ModuleInfo(key: "backbone") var backbone: SAM3DBodyBackbone
    @ModuleInfo(key: "ray_cond_emb") var rayCondEmb: SAM3DBodyCameraEncoder
    @ModuleInfo(key: "prompt_encoder") var promptEncoder: SAM3DBodyPromptEncoder
    @ModuleInfo(key: "prompt_to_token") var promptToToken: Linear
    @ModuleInfo(key: "decoder") var decoder: SAM3DBodyPromptableDecoder
    @ModuleInfo(key: "head_pose") var headPose: SAM3DBodyMHRHead
    @ModuleInfo(key: "head_camera") var headCamera: SAM3DBodyCameraHead
    @ModuleInfo(key: "init_pose") var initPose: Embedding
    @ModuleInfo(key: "init_camera") var initCamera: Embedding
    @ModuleInfo(key: "init_to_token_mhr") var initToTokenMHR: Linear
    @ModuleInfo(key: "prev_to_token_mhr") var prevToTokenMHR: Linear
    @ModuleInfo(key: "keypoint_embedding") var keypointEmbedding: Embedding
    @ModuleInfo(key: "hand_box_embedding") var handBoxEmbedding: Embedding?
    @ModuleInfo(key: "hand_cls_embed") var handClsEmbed: Linear?
    @ModuleInfo(key: "bbox_embed") var bboxEmbed: SAM3DBodyFFN?

    public init(_ configuration: SAM3DBodyConfiguration) {
        self.configuration = configuration
        self.vocabularySize = 256
        let dec = configuration.decoderConfig
        let head = configuration.headConfig
        self.kvHeads = Array(repeating: dec.heads, count: dec.depth)
        self._backbone.wrappedValue = SAM3DBodyBackbone(configuration)
        self._rayCondEmb.wrappedValue = SAM3DBodyCameraEncoder(embedDim: configuration.backboneConfig.hiddenSize, patchSize: configuration.backboneConfig.patchSize)
        self._promptEncoder.wrappedValue = SAM3DBodyPromptEncoder(embedDim: configuration.backboneConfig.hiddenSize, numBodyJoints: dec.numKeypoints, maskEmbedType: head.maskEmbedType)
        self._promptToToken.wrappedValue = Linear(configuration.backboneConfig.hiddenSize, dec.dim)
        self._decoder.wrappedValue = SAM3DBodyPromptableDecoder(dec, contextDim: configuration.backboneConfig.hiddenSize)
        self._headPose.wrappedValue = SAM3DBodyMHRHead(inputDim: dec.dim, headConfig: head)
        self._headCamera.wrappedValue = SAM3DBodyCameraHead(inputDim: dec.dim, headConfig: head)
        self._initPose.wrappedValue = Embedding(embeddingCount: 1, dimensions: head.numPoseParams)
        self._initCamera.wrappedValue = Embedding(embeddingCount: 1, dimensions: head.numCameraParams)
        let initInDim = head.numPoseParams + head.numCameraParams + 3
        self._initToTokenMHR.wrappedValue = Linear(initInDim, dec.dim)
        self._prevToTokenMHR.wrappedValue = Linear(head.numPoseParams + head.numCameraParams, dec.dim)
        self._keypointEmbedding.wrappedValue = Embedding(embeddingCount: dec.numKeypoints, dimensions: dec.dim)
        self._handBoxEmbedding.wrappedValue = dec.doHandDetectTokens ? Embedding(embeddingCount: 2, dimensions: dec.dim) : nil
        self._handClsEmbed.wrappedValue = dec.doHandDetectTokens ? Linear(dec.dim, 2) : nil
        self._bboxEmbed.wrappedValue = dec.doHandDetectTokens ? SAM3DBodyFFN(embedDim: dec.dim, feedforwardDim: dec.dim, outputDim: 4, numFCs: 3) : nil
        super.init()
        train(false)
    }

    public convenience init(configurationData data: Data) throws {
        let decoded = try JSONDecoder.json5().decode(SAM3DBodyConfiguration.self, from: data).validated()
        self.init(decoded)
    }

    public var loraLayers: [Module] {
        backbone.encoder.layers + decoder.layers
    }
}

extension SAM3DBodyDINOv3Model {
    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        []
    }

    public func predict3DBody(
        pixelValues: MLXArray,
        camRays: MLXArray? = nil,
        keypoints: MLXArray? = nil,
        keypointLabels: MLXArray? = nil,
        maskPrompt: MLXArray? = nil
    ) -> SAM3DBodyPrediction {
        let nhwc = normalizedNHWC(pixelValues)
        let batch = nhwc.dim(0)
        var imageEmb = backbone(nhwc)
        let (gh, gw) = (imageEmb.dim(1), imageEmb.dim(2))
        if let camRays {
            let raysNHWC = normalizedRaysNHWC(camRays, height: nhwc.dim(1), width: nhwc.dim(2))
            imageEmb = rayCondEmb(imgEmbeddingsNHWC: imageEmb, raysNHWC: raysNHWC)
        }
        let maskNHWC = maskPrompt.map { m -> MLXArray in
            var arr = m.ndim == 3 ? m.expandedDimensions(axis: 0) : m
            if arr.dim(1) == 1 && arr.dim(3) != 1 { arr = arr.transposed(0, 2, 3, 1) }
            return arr
        }
        imageEmb = imageEmb + promptEncoder.encodeMask(maskNHWC, height: gh, width: gw, batch: batch)
        let imagePE = promptEncoder.densePE(height: gh, width: gw, dtype: imageEmb.dtype)
        let initPoseVal = broadcast(initPose.weight, to: [batch, configuration.headConfig.numPoseParams])
        let initCamVal = broadcast(initCamera.weight, to: [batch, configuration.headConfig.numCameraParams])
        let (tokens, tokenAug) = buildInitialTokens(batch: batch, keypoints: keypoints, labels: keypointLabels)
        let decOut = decoder(tokenEmbedding: tokens, imageEmbeddingNHWC: imageEmb, tokenAugment: tokenAug, imageAugmentNHWC: imagePE) { normTok, prev in
            self.headPose(normTok[0..., 0, 0...], initEstimate: prev ?? initPoseVal)
        }
        let poseToken = decOut.finalTokens[0..., 0, 0...]
        let basePose = decOut.intermediates.last ?? initPoseVal
        let poseParams = headPose(poseToken, initEstimate: basePose)
        let camParams = headCamera(poseToken, initEstimate: initCamVal)
        return assemblePrediction(
            poseParams: poseParams,
            camParams: camParams,
            intermediates: decOut.intermediates,
            finalTokens: decOut.finalTokens
        )
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let batch = inputs.ndim == 4 ? inputs.dim(0) : 1
        let h = configuration.imageSize.first ?? 512
        let w = configuration.imageSize.last ?? h
        let pixels = inputs.ndim == 4 ? inputs : MLXArray.zeros([batch, h, w, 3], dtype: .float32)
        return predict3DBody(pixelValues: pixels).poseParams
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        sanitize(weights: weights, metadata: [:])
    }

    public func sanitize(weights: [String: MLXArray], metadata: [String: String]) -> [String: MLXArray] {
        headPose.installBodyModelAssets(from: weights)
        let expectedShapes = Dictionary(uniqueKeysWithValues: parameters().flattened().map { ($0.0, $0.1.shape) })
        return SAM3DBodyCheckpoint.sanitize(
            weights,
            config: configuration,
            metadata: metadata,
            expectedKeys: Set(expectedShapes.keys),
            expectedShapes: expectedShapes
        )
    }
}

extension SAM3DBodyDINOv3Model {
    public static func registerAliases() async {
        for type in supportedModelTypes {
            await LLMTypeRegistry.shared.registerModelType(type) { data in
                try SAM3DBodyDINOv3Model(configurationData: data)
            }
            await VLMTypeRegistry.shared.registerModelType(type) { data in
                try SAM3DBodyDINOv3Model(configurationData: data)
            }
        }
    }

    private func buildInitialTokens(
        batch: Int,
        keypoints: MLXArray?,
        labels: MLXArray?
    ) -> (tokens: MLXArray, tokenAug: MLXArray) {
        let head = configuration.headConfig
        let dec = configuration.decoderConfig
        let initPoseB = broadcast(initPose.weight, to: [batch, head.numPoseParams])
        let initCamB = broadcast(initCamera.weight, to: [batch, head.numCameraParams])
        let condZeros = MLXArray.zeros([batch, 3], dtype: initPoseB.dtype)
        let mhrToken = initToTokenMHR(concatenated([initPoseB, initCamB, condZeros], axis: -1)).expandedDimensions(axis: 1)
        var tokenList: [MLXArray] = [mhrToken]
        if dec.doKeypointTokens {
            tokenList.append(broadcast(keypointEmbedding.weight.expandedDimensions(axis: 0), to: [batch, dec.numKeypoints, dec.dim]))
        }
        if let handBoxEmbedding {
            tokenList.append(broadcast(handBoxEmbedding.weight.expandedDimensions(axis: 0), to: [batch, 2, dec.dim]))
        }
        if let keypoints, let labels {
            let imgSize = configuration.imageSize.first ?? 512
            let kpEmb = promptEncoder.encodeKeypoints(points: keypoints, labels: labels, imageSize: imgSize)
            tokenList.append(promptToToken(kpEmb))
        }
        let tokens = concatenated(tokenList, axis: 1)
        return (tokens, tokens)
    }

    private func assemblePrediction(
        poseParams: MLXArray,
        camParams: MLXArray,
        intermediates: [MLXArray],
        finalTokens: MLXArray
    ) -> SAM3DBodyPrediction {
        let head = configuration.headConfig
        let dec = configuration.decoderConfig
        let (verts, joints) = headPose.regressMeshAndJoints(poseParams)
        var cursor = 0
        let rot = poseParams[0..., cursor ..< (cursor + 6)]; cursor += 6
        let body = poseParams[0..., cursor ..< (cursor + head.bodyContDim)]; cursor += head.bodyContDim
        let shape = poseParams[0..., cursor ..< (cursor + head.numShapeComps)]; cursor += head.numShapeComps
        let scale = poseParams[0..., cursor ..< (cursor + head.numScaleComps)]; cursor += head.numScaleComps
        let hand = poseParams[0..., cursor ..< (cursor + head.numHandComps * 2)]; cursor += head.numHandComps * 2
        let face = poseParams[0..., cursor ..< (cursor + head.numFaceComps)]
        let handOffset = 1 + (dec.doKeypointTokens ? dec.numKeypoints : 0)
        var handCls: MLXArray?
        var handBoxes: MLXArray?
        if let handClsEmbed, let bboxEmbed, finalTokens.dim(1) >= handOffset + 2 {
            let handTokens = finalTokens[0..., handOffset ..< (handOffset + 2), 0...]
            handCls = handClsEmbed(handTokens)
            handBoxes = bboxEmbed(handTokens)
        }
        return SAM3DBodyPrediction(
            poseParams: poseParams,
            globalRot6D: rot,
            bodyPose: body,
            shapeParams: shape,
            scaleParams: scale,
            handPose: hand,
            faceExpr: face,
            cameraParams: camParams,
            intermediatePoseParams: intermediates,
            vertices3D: verts,
            joints3D: joints,
            handClassLogits: handCls,
            handBBoxes: handBoxes
        )
    }

    private func normalizedNHWC(_ pixelValues: MLXArray) -> MLXArray {
        var img = pixelValues
        if img.ndim == 3 { img = img.expandedDimensions(axis: 0) }
        if img.dim(1) == 3 && img.dim(3) != 3 {
            img = img.transposed(0, 2, 3, 1)
        }
        return img.asType(backbone.encoder.embeddings.clsToken.dtype)
    }

    private func normalizedRaysNHWC(_ rays: MLXArray, height: Int, width: Int) -> MLXArray {
        var r = rays
        if r.ndim == 3 { r = r.expandedDimensions(axis: 0) }
        if r.dim(1) == 2 && r.dim(3) != 2 {
            r = r.transposed(0, 2, 3, 1)
        }
        return SAM3SpatialAlign.match(r, targetH: height, targetW: width)
    }
}
