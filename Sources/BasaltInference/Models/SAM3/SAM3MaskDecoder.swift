import BasaltCore
import Foundation
import MLX
import MLXNN

final class SAM3PositionalEmbedding2D: Module {
    @ParameterInfo(key: "positional_embedding") var positionalEmbedding: MLXArray

    init(numPosFeats: Int, scale: Float = 1.0) {
        self._positionalEmbedding.wrappedValue = MLXArray.ones([2, numPosFeats]) * scale
    }

    func encodePoints(_ coords: MLXArray) -> MLXArray {
        let angles = (2.0 * Float.pi) * matmul(coords, positionalEmbedding.asType(coords.dtype))
        return concatenated([MLX.sin(angles), MLX.cos(angles)], axis: -1)
    }

    func denseGrid(height: Int, width: Int, dtype: DType = .float32) -> MLXArray {
        let yCoords = (MLXArray(0 ..< height).asType(.float32) + 0.5) / Float(max(1, height))
        let xCoords = (MLXArray(0 ..< width).asType(.float32) + 0.5) / Float(max(1, width))
        let gridY = broadcast(yCoords[0..., .newAxis], to: [height, width])
        let gridX = broadcast(xCoords[.newAxis, 0...], to: [height, width])
        let xy = stacked([gridX, gridY], axis: -1)
        let angles = (2.0 * Float.pi) * matmul(xy, positionalEmbedding.asType(.float32))
        return concatenated([MLX.sin(angles), MLX.cos(angles)], axis: -1).asType(dtype)
    }
}

final class SAM3MaskEmbedding: Module {
    @ModuleInfo(key: "conv1") var conv1: Conv2d
    @ModuleInfo(key: "layer_norm1") var layerNorm1: SAM3LayerNorm2d
    @ModuleInfo(key: "conv2") var conv2: Conv2d
    @ModuleInfo(key: "layer_norm2") var layerNorm2: SAM3LayerNorm2d
    @ModuleInfo(key: "conv3") var conv3: Conv2d

    init(_ config: SAM3PromptEncoderConfiguration) {
        let mid = max(4, config.maskInputChannels / 4)
        self._conv1.wrappedValue = Conv2d(inputChannels: 1, outputChannels: mid, kernelSize: 2, stride: 2)
        self._layerNorm1.wrappedValue = SAM3LayerNorm2d(numChannels: mid, eps: config.layerNormEps)
        self._conv2.wrappedValue = Conv2d(inputChannels: mid, outputChannels: config.maskInputChannels, kernelSize: 2, stride: 2)
        self._layerNorm2.wrappedValue = SAM3LayerNorm2d(numChannels: config.maskInputChannels, eps: config.layerNormEps)
        self._conv3.wrappedValue = Conv2d(inputChannels: config.maskInputChannels, outputChannels: config.hiddenSize, kernelSize: 1)
    }

    func callAsFunction(_ maskNHWC: MLXArray) -> MLXArray {
        var h = gelu(layerNorm1(conv1(maskNHWC)))
        h = gelu(layerNorm2(conv2(h)))
        return conv3(h)
    }
}

final class SAM3PromptEncoder: Module {
    let config: SAM3PromptEncoderConfiguration
    @ModuleInfo(key: "shared_embedding") var sharedEmbedding: SAM3PositionalEmbedding2D
    @ModuleInfo(key: "mask_embed") var maskEmbed: SAM3MaskEmbedding
    @ModuleInfo(key: "no_mask_embed") var noMaskEmbed: Embedding
    @ModuleInfo(key: "point_embed") var pointEmbed: Embedding
    @ModuleInfo(key: "not_a_point_embed") var notAPointEmbed: Embedding

    init(_ config: SAM3PromptEncoderConfiguration) {
        self.config = config
        self._sharedEmbedding.wrappedValue = SAM3PositionalEmbedding2D(numPosFeats: config.hiddenSize / 2)
        self._maskEmbed.wrappedValue = SAM3MaskEmbedding(config)
        self._noMaskEmbed.wrappedValue = Embedding(embeddingCount: 1, dimensions: config.hiddenSize)
        self._pointEmbed.wrappedValue = Embedding(embeddingCount: config.numPointEmbeddings, dimensions: config.hiddenSize)
        self._notAPointEmbed.wrappedValue = Embedding(embeddingCount: 1, dimensions: config.hiddenSize)
    }

    func callAsFunction(
        pointCoords: MLXArray?,
        pointLabels: MLXArray?,
        maskInput: MLXArray?,
        embedHeight: Int,
        embedWidth: Int
    ) -> (sparse: MLXArray, dense: MLXArray) {
        let batch = pointCoords?.dim(0) ?? maskInput?.dim(0) ?? 1
        let sparse: MLXArray
        if let pointCoords, let pointLabels {
            let normCoords = pointCoords.asType(.float32) / Float(max(1, config.imageSize))
            let pe = sharedEmbedding.encodePoints(normCoords)
            let clamped = clip(pointLabels, min: 0, max: config.numPointEmbeddings - 1)
            let labelEmb = pointEmbed(clamped)
            let notPoint = broadcast(notAPointEmbed.weight.expandedDimensions(axis: 0), to: labelEmb.shape)
            let isPad = (pointLabels .< 0).expandedDimensions(axis: -1)
            sparse = pe + MLX.where(isPad, notPoint, labelEmb)
        } else {
            sparse = MLXArray.zeros([batch, 0, config.hiddenSize], dtype: noMaskEmbed.weight.dtype)
        }
        let dense: MLXArray
        if let maskInput {
            let encoded = maskEmbed(maskInput)
            dense = SAM3SpatialAlign.match(encoded, targetH: embedHeight, targetW: embedWidth)
        } else {
            let base = noMaskEmbed.weight.reshaped(1, 1, 1, config.hiddenSize)
            dense = broadcast(base, to: [batch, embedHeight, embedWidth, config.hiddenSize])
        }
        return (sparse, dense)
    }
}

final class SAM3DecoderAttention: Module {
    let numHeads: Int
    let headDim: Int
    let scale: Float

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "out_proj") var outProj: Linear

    init(hiddenSize: Int, numHeads: Int, downsampleRate: Int) {
        let internalDim = max(numHeads, hiddenSize / max(1, downsampleRate))
        self.numHeads = numHeads
        self.headDim = max(1, internalDim / max(1, numHeads))
        self.scale = pow(Float(headDim), -0.5)
        self._qProj.wrappedValue = Linear(hiddenSize, internalDim)
        self._kProj.wrappedValue = Linear(hiddenSize, internalDim)
        self._vProj.wrappedValue = Linear(hiddenSize, internalDim)
        self._outProj.wrappedValue = Linear(internalDim, hiddenSize)
    }

    func callAsFunction(query: MLXArray, key: MLXArray, value: MLXArray) -> MLXArray {
        let b = query.dim(0)
        let q = qProj(query).reshaped(b, query.dim(1), numHeads, headDim).transposed(0, 2, 1, 3)
        let k = kProj(key).reshaped(b, key.dim(1), numHeads, headDim).transposed(0, 2, 1, 3)
        let v = vProj(value).reshaped(b, value.dim(1), numHeads, headDim).transposed(0, 2, 1, 3)
        let out = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: .none)
        return outProj(out.transposed(0, 2, 1, 3).reshaped(b, query.dim(1), numHeads * headDim))
    }
}

final class SAM3FeedForward: Module, UnaryLayer {
    let sigmoidOutput: Bool
    @ModuleInfo(key: "proj_in") var projIn: Linear
    @ModuleInfo(key: "layers") var layers: [Linear]
    @ModuleInfo(key: "proj_out") var projOut: Linear?

    init(inputDim: Int, hiddenDim: Int, outputDim: Int, numLayers: Int, sigmoidOutput: Bool = false) {
        self.sigmoidOutput = sigmoidOutput
        let count = max(1, numLayers)
        if count == 1 {
            self._projIn.wrappedValue = Linear(inputDim, outputDim)
            self._layers.wrappedValue = []
            self._projOut.wrappedValue = nil
        } else {
            self._projIn.wrappedValue = Linear(inputDim, hiddenDim)
            self._layers.wrappedValue = (0 ..< max(0, count - 2)).map { _ in Linear(hiddenDim, hiddenDim) }
            self._projOut.wrappedValue = Linear(hiddenDim, outputDim)
        }
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard let projOut else {
            let out = projIn(x)
            return sigmoidOutput ? sigmoid(out) : out
        }
        var h = relu(projIn(x))
        for layer in layers {
            h = relu(layer(h))
        }
        let out = projOut(h)
        return sigmoidOutput ? sigmoid(out) : out
    }
}

final class SAM3TwoWayAttentionBlock: Module {
    let skipFirstLayerPE: Bool
    @ModuleInfo(key: "self_attn") var selfAttn: SAM3DecoderAttention
    @ModuleInfo(key: "layer_norm1") var layerNorm1: LayerNorm
    @ModuleInfo(key: "cross_attn_token_to_image") var crossAttnTokenToImage: SAM3DecoderAttention
    @ModuleInfo(key: "layer_norm2") var layerNorm2: LayerNorm
    @ModuleInfo(key: "mlp") var mlp: SAM3FeedForward
    @ModuleInfo(key: "layer_norm3") var layerNorm3: LayerNorm
    @ModuleInfo(key: "layer_norm4") var layerNorm4: LayerNorm
    @ModuleInfo(key: "cross_attn_image_to_token") var crossAttnImageToToken: SAM3DecoderAttention

    init(_ config: SAM3MaskDecoderConfiguration, skipFirstLayerPE: Bool) {
        self.skipFirstLayerPE = skipFirstLayerPE
        self._selfAttn.wrappedValue = SAM3DecoderAttention(hiddenSize: config.hiddenSize, numHeads: config.numAttentionHeads, downsampleRate: 1)
        self._layerNorm1.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        self._crossAttnTokenToImage.wrappedValue = SAM3DecoderAttention(hiddenSize: config.hiddenSize, numHeads: config.numAttentionHeads, downsampleRate: config.attentionDownsampleRate)
        self._layerNorm2.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        self._mlp.wrappedValue = SAM3FeedForward(inputDim: config.hiddenSize, hiddenDim: config.mlpDim, outputDim: config.hiddenSize, numLayers: 2)
        self._layerNorm3.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        self._layerNorm4.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        self._crossAttnImageToToken.wrappedValue = SAM3DecoderAttention(hiddenSize: config.hiddenSize, numHeads: config.numAttentionHeads, downsampleRate: config.attentionDownsampleRate)
    }

    func callAsFunction(queries: MLXArray, keys: MLXArray, queryPE: MLXArray, keyPE: MLXArray) -> (queries: MLXArray, keys: MLXArray) {
        let qSelf = skipFirstLayerPE
            ? selfAttn(query: queries, key: queries, value: queries)
            : selfAttn(query: queries + queryPE, key: queries + queryPE, value: queries)
        var outQ = layerNorm1(queries + qSelf)
        outQ = layerNorm2(outQ + crossAttnTokenToImage(query: outQ + queryPE, key: keys + keyPE, value: keys))
        outQ = layerNorm3(outQ + mlp(outQ))
        let outK = layerNorm4(keys + crossAttnImageToToken(query: keys + keyPE, key: outQ + queryPE, value: outQ))
        return (outQ, outK)
    }
}

final class SAM3TwoWayTransformer: Module {
    @ModuleInfo(key: "layers") var layers: [SAM3TwoWayAttentionBlock]
    @ModuleInfo(key: "final_attn_token_to_image") var finalAttnTokenToImage: SAM3DecoderAttention
    @ModuleInfo(key: "layer_norm_final_attn") var layerNormFinalAttn: LayerNorm

    init(_ config: SAM3MaskDecoderConfiguration) {
        self._layers.wrappedValue = (0 ..< config.numHiddenLayers).map { idx in
            SAM3TwoWayAttentionBlock(config, skipFirstLayerPE: idx == 0)
        }
        self._finalAttnTokenToImage.wrappedValue = SAM3DecoderAttention(
            hiddenSize: config.hiddenSize,
            numHeads: config.numAttentionHeads,
            downsampleRate: config.attentionDownsampleRate
        )
        self._layerNormFinalAttn.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
    }

    func callAsFunction(pointEmbedding: MLXArray, imageEmbedding: MLXArray, imagePE: MLXArray) -> (tokens: MLXArray, keys: MLXArray) {
        let (b, h, w, c) = (imageEmbedding.dim(0), imageEmbedding.dim(1), imageEmbedding.dim(2), imageEmbedding.dim(3))
        var keys = imageEmbedding.reshaped(b, h * w, c)
        let keyPE = imagePE.reshaped(b, h * w, c)
        var queries = pointEmbedding
        for layer in layers {
            (queries, keys) = layer(queries: queries, keys: keys, queryPE: pointEmbedding, keyPE: keyPE)
        }
        let finalAttn = finalAttnTokenToImage(query: queries + pointEmbedding, key: keys + keyPE, value: keys)
        queries = layerNormFinalAttn(queries + finalAttn)
        return (queries, keys)
    }
}

final class SAM3MaskDecoder: Module {
    let config: SAM3MaskDecoderConfiguration
    let numMaskTokens: Int
    @ModuleInfo(key: "iou_token") var iouToken: Embedding
    @ModuleInfo(key: "mask_tokens") var maskTokens: Embedding
    @ModuleInfo(key: "obj_score_token") var objScoreToken: Embedding
    @ModuleInfo(key: "transformer") var transformer: SAM3TwoWayTransformer
    @ModuleInfo(key: "upscale_conv1") var upscaleConv1: ConvTransposed2d
    @ModuleInfo(key: "upscale_layer_norm") var upscaleLayerNorm: SAM3LayerNorm2d
    @ModuleInfo(key: "upscale_conv2") var upscaleConv2: ConvTransposed2d
    @ModuleInfo(key: "output_hypernetworks_mlps") var outputHypernetworksMLPs: [SAM3FeedForward]
    @ModuleInfo(key: "iou_prediction_head") var iouPredictionHead: SAM3FeedForward
    @ModuleInfo(key: "pred_obj_score_head") var predObjScoreHead: SAM3FeedForward
    @ModuleInfo(key: "conv_s0") var convS0: Conv2d
    @ModuleInfo(key: "conv_s1") var convS1: Conv2d

    init(_ config: SAM3MaskDecoderConfiguration) {
        self.config = config
        let d = config.hiddenSize
        self.numMaskTokens = config.numMultimaskOutputs + 1
        self._iouToken.wrappedValue = Embedding(embeddingCount: 1, dimensions: d)
        self._maskTokens.wrappedValue = Embedding(embeddingCount: numMaskTokens, dimensions: d)
        self._objScoreToken.wrappedValue = Embedding(embeddingCount: 1, dimensions: d)
        self._transformer.wrappedValue = SAM3TwoWayTransformer(config)
        self._upscaleConv1.wrappedValue = ConvTransposed2d(inputChannels: d, outputChannels: d / 4, kernelSize: 2, stride: 2)
        self._upscaleLayerNorm.wrappedValue = SAM3LayerNorm2d(numChannels: d / 4, eps: config.layerNormEps)
        self._upscaleConv2.wrappedValue = ConvTransposed2d(inputChannels: d / 4, outputChannels: d / 8, kernelSize: 2, stride: 2)
        self._outputHypernetworksMLPs.wrappedValue = (0 ..< numMaskTokens).map { _ in
            SAM3FeedForward(inputDim: d, hiddenDim: d, outputDim: d / 8, numLayers: 3)
        }
        self._iouPredictionHead.wrappedValue = SAM3FeedForward(
            inputDim: d, hiddenDim: config.iouHeadHiddenDim, outputDim: numMaskTokens, numLayers: config.iouHeadDepth, sigmoidOutput: true
        )
        self._predObjScoreHead.wrappedValue = SAM3FeedForward(inputDim: d, hiddenDim: d, outputDim: 1, numLayers: 3)
        self._convS0.wrappedValue = Conv2d(inputChannels: d, outputChannels: d / 8, kernelSize: 1)
        self._convS1.wrappedValue = Conv2d(inputChannels: d, outputChannels: d / 4, kernelSize: 1)
    }

    func callAsFunction(
        imageEmbeddingsNHWC: MLXArray,
        imagePENHWC: MLXArray,
        sparsePromptEmbeddings: MLXArray,
        densePromptEmbeddings: MLXArray,
        highResFeaturesNHWC: [MLXArray],
        multimaskOutput: Bool
    ) -> (masks: MLXArray, iouScores: MLXArray, objectScores: MLXArray) {
        let batch = imageEmbeddingsNHWC.dim(0)
        let (h, w) = (imageEmbeddingsNHWC.dim(1), imageEmbeddingsNHWC.dim(2))
        let outputTokens = concatenated([objScoreToken.weight, iouToken.weight, maskTokens.weight], axis: 0)
        let tokens = concatenated([broadcast(outputTokens.expandedDimensions(axis: 0), to: [batch, outputTokens.dim(0), config.hiddenSize]), sparsePromptEmbeddings], axis: 1)
        let src = imageEmbeddingsNHWC + densePromptEmbeddings
        let posSrc = broadcast(imagePENHWC, to: src.shape)
        let (hs, keys) = transformer(pointEmbedding: tokens, imageEmbedding: src, imagePE: posSrc)
        let objScore = predObjScoreHead(hs[0..., 0, 0...])
        let iouPred = iouPredictionHead(hs[0..., 1, 0...])
        let maskTokensOut = hs[0..., 2 ..< (2 + numMaskTokens), 0...]
        let upscaled = upscaleMasks(keys.reshaped(batch, h, w, config.hiddenSize), highRes: highResFeaturesNHWC)
        let hyper = stacked((0 ..< numMaskTokens).map { idx in outputHypernetworksMLPs[idx](maskTokensOut[0..., idx, 0...]) }, axis: 1)
        let (upH, upW, upC) = (upscaled.dim(1), upscaled.dim(2), upscaled.dim(3))
        let masks = matmul(hyper, upscaled.reshaped(batch, upH * upW, upC).transposed(0, 2, 1)).reshaped(batch, numMaskTokens, upH, upW)
        let slice = multimaskOutput ? (1 ..< numMaskTokens) : (0 ..< 1)
        return (masks[0..., slice, 0..., 0...], iouPred[0..., slice], objScore)
    }

    private func upscaleMasks(_ srcNHWC: MLXArray, highRes: [MLXArray]) -> MLXArray {
        var up = upscaleLayerNorm(upscaleConv1(srcNHWC))
        if highRes.count >= 2 {
            let s1 = convS1(highRes[1])
            if s1.dim(1) == up.dim(1) && s1.dim(2) == up.dim(2) { up = up + s1 }
        }
        up = gelu(up)
        up = upscaleConv2(up)
        if let s0Raw = highRes.first {
            let s0 = convS0(s0Raw)
            if s0.dim(1) == up.dim(1) && s0.dim(2) == up.dim(2) { up = up + s0 }
        }
        return gelu(up)
    }
}
