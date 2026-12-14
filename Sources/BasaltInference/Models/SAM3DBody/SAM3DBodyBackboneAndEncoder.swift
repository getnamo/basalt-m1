import BasaltCore
import Foundation
import MLX
import MLXNN

final class SAM3DBodyBackbone: Module {
    @ModuleInfo(key: "encoder") var encoder: DINOv3ViTModel

    init(_ config: SAM3DBodyConfiguration) {
        let imgSize = config.imageSize.first ?? 512
        let vitConfig = DINOv3ViTConfiguration(backbone: config.backboneConfig, imageSize: imgSize)
        self._encoder.wrappedValue = DINOv3ViTModel(vitConfig)
    }

    func callAsFunction(_ pixelValuesNHWC: MLXArray) -> MLXArray {
        encoder.forwardPatchGrid(pixelValuesNHWC)
    }
}

final class SAM3DBodyCameraEncoder: Module {
    let patchSize: Int
    let embedDim: Int
    @ModuleInfo(key: "conv") var conv: Conv2d
    @ModuleInfo(key: "norm") var norm: SAM3LayerNorm2d

    init(embedDim: Int, patchSize: Int) {
        self.patchSize = patchSize
        self.embedDim = embedDim
        self._conv.wrappedValue = Conv2d(inputChannels: embedDim + 99, outputChannels: embedDim, kernelSize: 1, bias: false)
        self._norm.wrappedValue = SAM3LayerNorm2d(numChannels: embedDim, eps: 1e-6)
    }

    func callAsFunction(imgEmbeddingsNHWC: MLXArray, raysNHWC: MLXArray) -> MLXArray {
        let (b, h, w, _) = (imgEmbeddingsNHWC.dim(0), imgEmbeddingsNHWC.dim(1), imgEmbeddingsNHWC.dim(2), imgEmbeddingsNHWC.dim(3))
        let alignedRays = SAM3SpatialAlign.match(raysNHWC, targetH: h, targetW: w)
        let rayZ = MLXArray.ones([b, h, w, 1], dtype: alignedRays.dtype)
        let xyz = concatenated([alignedRays[0..., 0..., 0..., 0 ..< 2], rayZ], axis: -1).reshaped(b, h * w, 3)
        let encoded = fourierPositionEncoding(xyz).reshaped(b, h, w, 99).asType(imgEmbeddingsNHWC.dtype)
        let cat = concatenated([imgEmbeddingsNHWC, encoded], axis: -1)
        return norm(conv(cat))
    }

    private func fourierPositionEncoding(_ pos: MLXArray) -> MLXArray {
        let numBands = 16
        let maxRes = Float(64) / 2.0
        let step = (maxRes - 1.0) / Float(max(1, numBands - 1))
        let bands = MLXArray.zeros([numBands], dtype: .float32) + MLXArray((0 ..< numBands).map { 1.0 + Float($0) * step })
        let scaled = pos.asType(.float32).expandedDimensions(axis: -1) * bands[.newAxis, .newAxis, .newAxis, 0...]
        let flat = scaled.reshaped(pos.dim(0), pos.dim(1), 48)
        let sinCos = concatenated([MLX.sin(Float.pi * flat), MLX.cos(Float.pi * flat)], axis: -1)
        return concatenated([pos.asType(.float32), sinCos], axis: -1)
    }
}

final class SAM3DBodyPromptEncoder: Module {
    let embedDim: Int
    @ModuleInfo(key: "pe_layer") var peLayer: SAM3PositionalEmbedding2D
    @ModuleInfo(key: "point_embeddings") var pointEmbeddings: [Embedding]
    @ModuleInfo(key: "not_a_point_embed") var notAPointEmbed: Embedding
    @ModuleInfo(key: "invalid_point_embed") var invalidPointEmbed: Embedding
    @ModuleInfo(key: "mask_downscaling") var maskDownscaling: [Module]
    @ModuleInfo(key: "no_mask_embed") var noMaskEmbed: Embedding

    init(embedDim: Int, numBodyJoints: Int, maskEmbedType: String?) {
        self.embedDim = embedDim
        self._peLayer.wrappedValue = SAM3PositionalEmbedding2D(numPosFeats: embedDim / 2)
        self._pointEmbeddings.wrappedValue = (0 ..< numBodyJoints).map { _ in Embedding(embeddingCount: 1, dimensions: embedDim) }
        self._notAPointEmbed.wrappedValue = Embedding(embeddingCount: 1, dimensions: embedDim)
        self._invalidPointEmbed.wrappedValue = Embedding(embeddingCount: 1, dimensions: embedDim)
        self._noMaskEmbed.wrappedValue = Embedding(embeddingCount: 1, dimensions: embedDim)
        self._maskDownscaling.wrappedValue = Self.buildMaskDownscaler(embedDim: embedDim, maskEmbedType: maskEmbedType)
    }

    private static func buildMaskDownscaler(embedDim: Int, maskEmbedType: String?) -> [Module] {
        if maskEmbedType == "v2" {
            let c = 256
            return [
                Conv2d(inputChannels: 1, outputChannels: c / 64, kernelSize: 2, stride: 2),
                SAM3LayerNorm2d(numChannels: c / 64),
                GELU(),
                Conv2d(inputChannels: c / 64, outputChannels: c / 16, kernelSize: 2, stride: 2),
                SAM3LayerNorm2d(numChannels: c / 16),
                GELU(),
                Conv2d(inputChannels: c / 16, outputChannels: c / 4, kernelSize: 2, stride: 2),
                SAM3LayerNorm2d(numChannels: c / 4),
                GELU(),
                Conv2d(inputChannels: c / 4, outputChannels: c, kernelSize: 2, stride: 2),
                SAM3LayerNorm2d(numChannels: c),
                GELU(),
                Conv2d(inputChannels: c, outputChannels: embedDim, kernelSize: 1),
            ]
        }
        let c = 16
        return [
            Conv2d(inputChannels: 1, outputChannels: c / 4, kernelSize: 4, stride: 4),
            SAM3LayerNorm2d(numChannels: c / 4),
            GELU(),
            Conv2d(inputChannels: c / 4, outputChannels: c, kernelSize: 4, stride: 4),
            SAM3LayerNorm2d(numChannels: c),
            GELU(),
            Conv2d(inputChannels: c, outputChannels: embedDim, kernelSize: 1),
        ]
    }

    func densePE(height: Int, width: Int, dtype: DType) -> MLXArray {
        peLayer.denseGrid(height: height, width: width, dtype: dtype).expandedDimensions(axis: 0)
    }

    func encodeMask(_ maskNHWC: MLXArray?, height: Int, width: Int, batch: Int) -> MLXArray {
        guard let maskNHWC else {
            let base = noMaskEmbed.weight.reshaped(1, 1, 1, embedDim)
            return broadcast(base, to: [batch, height, width, embedDim])
        }
        var h = maskNHWC.asType(noMaskEmbed.weight.dtype)
        for layer in maskDownscaling {
            if let conv = layer as? Conv2d { h = conv(h) }
            else if let ln = layer as? SAM3LayerNorm2d { h = ln(h) }
            else if let act = layer as? GELU { h = act(h) }
        }
        return SAM3SpatialAlign.match(h, targetH: height, targetW: width)
    }

    func encodeKeypoints(points: MLXArray, labels: MLXArray, imageSize: Int) -> MLXArray {
        let normCoords = points.asType(.float32) / Float(max(1, imageSize))
        let posEmb = peLayer.encodePoints(normCoords)
        let batch = points.dim(0)
        let numPts = points.dim(1)
        let maxJoint = max(0, pointEmbeddings.count - 1)
        let table = pointEmbeddings.isEmpty
            ? MLXArray.zeros([1, embedDim], dtype: posEmb.dtype)
            : concatenated(pointEmbeddings.map(\.weight), axis: 0)
        let safeIdx = clip(labels, min: 0, max: maxJoint)
        let jointEmb = table.take(safeIdx, axis: 0)
        let invalid = broadcast(invalidPointEmbed.weight.expandedDimensions(axis: 0), to: [batch, numPts, embedDim])
        let notPt = broadcast(notAPointEmbed.weight.expandedDimensions(axis: 0), to: [batch, numPts, embedDim])
        let isInvalid = (labels .== -2).expandedDimensions(axis: -1)
        let isNotPt = (labels .== -1).expandedDimensions(axis: -1)
        let combined = MLX.where(isInvalid, invalid, MLX.where(isNotPt, notPt, jointEmb))
        return posEmb.asType(combined.dtype) + combined
    }
}
