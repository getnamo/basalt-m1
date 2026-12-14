import BasaltCore
import Foundation
import MLX
import MLXNN

final class SAM3LayerNorm2d: Module, UnaryLayer {
    let eps: Float
    @ParameterInfo(key: "weight") var weight: MLXArray
    @ParameterInfo(key: "bias") var bias: MLXArray

    init(numChannels: Int, eps: Float = 1e-6) {
        self.eps = eps
        self._weight.wrappedValue = MLXArray.ones([numChannels])
        self._bias.wrappedValue = MLXArray.zeros([numChannels])
    }

    func callAsFunction(_ xNHWC: MLXArray) -> MLXArray {
        let f32 = xNHWC.asType(.float32)
        let meanVal = mean(f32, axis: -1, keepDims: true)
        let diff = f32 - meanVal
        let varVal = mean(diff * diff, axis: -1, keepDims: true)
        let norm = diff * rsqrt(varVal + eps)
        let out = norm * weight.asType(.float32) + bias.asType(.float32)
        return out.asType(xNHWC.dtype)
    }
}

final class SAM3MemoryRoPEAttention: Module {
    let numHeads: Int
    let headDim: Int
    let scale: Float

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear

    init(hiddenSize: Int, kvInDim: Int, numHeads: Int, downsampleRate: Int) {
        let internalDim = max(numHeads, hiddenSize / max(1, downsampleRate))
        self.numHeads = numHeads
        self.headDim = max(1, internalDim / max(1, numHeads))
        self.scale = pow(Float(headDim), -0.5)
        self._qProj.wrappedValue = Linear(hiddenSize, internalDim)
        self._kProj.wrappedValue = Linear(kvInDim, internalDim)
        self._vProj.wrappedValue = Linear(kvInDim, internalDim)
        self._oProj.wrappedValue = Linear(internalDim, hiddenSize)
    }

    func callAsFunction(
        query: MLXArray,
        key: MLXArray,
        value: MLXArray,
        ropeCos: MLXArray? = nil,
        ropeSin: MLXArray? = nil,
        numKExcludeRope: Int = 0
    ) -> MLXArray {
        let b = query.dim(0)
        let qLen = query.dim(1)
        let kLen = key.dim(1)
        var q = qProj(query).reshaped(b, qLen, numHeads, headDim).transposed(0, 2, 1, 3)
        var k = kProj(key).reshaped(b, kLen, numHeads, headDim).transposed(0, 2, 1, 3)
        let v = vProj(value).reshaped(b, kLen, numHeads, headDim).transposed(0, 2, 1, 3)
        if let ropeCos, let ropeSin, headDim >= 4, headDim.isMultiple(of: 4) {
            q = SAM3Axial2DRoPE.apply(q, cos: ropeCos, sin: ropeSin)
            let kSpatialLen = max(0, kLen - numKExcludeRope)
            if kSpatialLen > 0, kSpatialLen == ropeCos.dim(0) {
                let kSpatial = SAM3Axial2DRoPE.apply(k[0..., 0..., ..<kSpatialLen, 0...], cos: ropeCos, sin: ropeSin)
                k = numKExcludeRope > 0 ? concatenated([kSpatial, k[0..., 0..., kSpatialLen..., 0...]], axis: 2) : kSpatial
            }
        }
        let attn = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: .none)
        return oProj(attn.transposed(0, 2, 1, 3).reshaped(b, qLen, numHeads * headDim))
    }
}

final class SAM3MemoryAttentionLayer: Module {
    @ModuleInfo(key: "self_attn") var selfAttn: SAM3MemoryRoPEAttention
    @ModuleInfo(key: "cross_attn_image") var crossAttnImage: SAM3MemoryRoPEAttention
    @ModuleInfo(key: "linear1") var linear1: Linear
    @ModuleInfo(key: "linear2") var linear2: Linear
    @ModuleInfo(key: "layer_norm1") var layerNorm1: LayerNorm
    @ModuleInfo(key: "layer_norm2") var layerNorm2: LayerNorm
    @ModuleInfo(key: "layer_norm3") var layerNorm3: LayerNorm

    init(_ config: SAM3TrackerConfiguration) {
        let hidden = config.memoryAttentionHiddenSize
        self._selfAttn.wrappedValue = SAM3MemoryRoPEAttention(
            hiddenSize: hidden,
            kvInDim: hidden,
            numHeads: config.memoryAttentionNumAttentionHeads,
            downsampleRate: config.memoryAttentionDownsampleRate
        )
        self._crossAttnImage.wrappedValue = SAM3MemoryRoPEAttention(
            hiddenSize: hidden,
            kvInDim: config.memoryEncoderOutputChannels,
            numHeads: config.memoryAttentionNumAttentionHeads,
            downsampleRate: config.memoryAttentionDownsampleRate
        )
        self._linear1.wrappedValue = Linear(hidden, config.memoryAttentionFeedForwardHiddenSize)
        self._linear2.wrappedValue = Linear(config.memoryAttentionFeedForwardHiddenSize, hidden)
        self._layerNorm1.wrappedValue = LayerNorm(dimensions: hidden, eps: 1e-6)
        self._layerNorm2.wrappedValue = LayerNorm(dimensions: hidden, eps: 1e-6)
        self._layerNorm3.wrappedValue = LayerNorm(dimensions: hidden, eps: 1e-6)
    }

    func callAsFunction(
        queries: MLXArray,
        keys: MLXArray,
        keyPosEmbed: MLXArray,
        ropeCos: MLXArray?,
        ropeSin: MLXArray?,
        numKExcludeRope: Int = 0
    ) -> MLXArray {
        let q1 = layerNorm1(queries)
        let selfOut = selfAttn(query: q1, key: q1, value: q1, ropeCos: ropeCos, ropeSin: ropeSin)
        let mid1 = queries + selfOut
        let q2 = layerNorm2(mid1)
        let crossOut = crossAttnImage(
            query: q2,
            key: keys + keyPosEmbed,
            value: keys,
            ropeCos: ropeCos,
            ropeSin: ropeSin,
            numKExcludeRope: numKExcludeRope
        )
        let mid2 = mid1 + crossOut
        let ffnIn = layerNorm3(mid2)
        return mid2 + linear2(relu(linear1(ffnIn)))
    }
}

final class SAM3MemoryAttention: Module {
    let config: SAM3TrackerConfiguration
    @ModuleInfo(key: "layers") var layers: [SAM3MemoryAttentionLayer]
    @ModuleInfo(key: "layer_norm") var layerNorm: LayerNorm

    init(_ config: SAM3TrackerConfiguration) {
        self.config = config
        self._layers.wrappedValue = (0 ..< config.memoryAttentionNumLayers).map { _ in SAM3MemoryAttentionLayer(config) }
        self._layerNorm.wrappedValue = LayerNorm(dimensions: config.memoryAttentionHiddenSize, eps: 1e-6)
    }

    func callAsFunction(
        currVisionFeatures: MLXArray,
        memory: MLXArray,
        memoryPosEmbed: MLXArray,
        height: Int,
        width: Int,
        numKExcludeRope: Int = 0
    ) -> MLXArray {
        let headDim = max(1, (config.memoryAttentionHiddenSize / max(1, config.memoryAttentionDownsampleRate)) / max(1, config.memoryAttentionNumAttentionHeads))
        let (cos, sin) = SAM3Axial2DRoPE(headDim: headDim, ropeTheta: config.ropeTheta).sinCos(height: height, width: width)
        var hidden = currVisionFeatures
        for layer in layers {
            hidden = layer(
                queries: hidden,
                keys: memory,
                keyPosEmbed: memoryPosEmbed,
                ropeCos: cos,
                ropeSin: sin,
                numKExcludeRope: numKExcludeRope
            )
        }
        return layerNorm(hidden)
    }
}

final class SAM3MaskDownSamplerLayer: Module {
    @ModuleInfo(key: "conv") var conv: Conv2d
    @ModuleInfo(key: "layer_norm") var layerNorm: SAM3LayerNorm2d

    init(inChannels: Int, outChannels: Int, kernelSize: Int = 3, stride: Int = 2, padding: Int = 1) {
        self._conv.wrappedValue = Conv2d(inputChannels: inChannels, outputChannels: outChannels, kernelSize: .init(kernelSize), stride: .init(stride), padding: .init(padding))
        self._layerNorm.wrappedValue = SAM3LayerNorm2d(numChannels: outChannels, eps: 1e-6)
    }

    func callAsFunction(_ xNHWC: MLXArray) -> MLXArray {
        gelu(layerNorm(conv(xNHWC)))
    }
}

final class SAM3MaskDownSampler: Module {
    @ModuleInfo(key: "layers") var layers: [SAM3MaskDownSamplerLayer]
    @ModuleInfo(key: "final_conv") var finalConv: Conv2d

    init(_ config: SAM3TrackerConfiguration) {
        var built: [SAM3MaskDownSamplerLayer] = []
        var ch = 1
        var strideAcc = 1
        while strideAcc < max(1, config.maskDownsamplerTotalStride) {
            let nextCh = min(config.maskDownsamplerEmbedDim, max(4, ch * 4))
            built.append(SAM3MaskDownSamplerLayer(inChannels: ch, outChannels: nextCh))
            ch = nextCh
            strideAcc *= 2
        }
        self._layers.wrappedValue = built
        self._finalConv.wrappedValue = Conv2d(inputChannels: ch, outputChannels: config.maskDownsamplerEmbedDim, kernelSize: 1)
    }

    func callAsFunction(_ maskNHWC: MLXArray) -> MLXArray {
        var h = maskNHWC
        for layer in layers { h = layer(h) }
        return finalConv(h)
    }
}

final class SAM3MemoryFuserCXBlock: Module {
    @ModuleInfo(key: "depthwise_conv") var depthwiseConv: Conv2d
    @ModuleInfo(key: "layer_norm") var layerNorm: SAM3LayerNorm2d
    @ModuleInfo(key: "pointwise_conv1") var pointwiseConv1: Linear
    @ModuleInfo(key: "pointwise_conv2") var pointwiseConv2: Linear
    @ParameterInfo(key: "scale") var scale: MLXArray

    init(_ config: SAM3TrackerConfiguration) {
        let dim = config.memoryFuserEmbedDim
        self._depthwiseConv.wrappedValue = Conv2d(
            inputChannels: dim,
            outputChannels: dim,
            kernelSize: .init(config.memoryFuserKernelSize),
            padding: .init(config.memoryFuserPadding),
            groups: dim
        )
        self._layerNorm.wrappedValue = SAM3LayerNorm2d(numChannels: dim, eps: 1e-6)
        self._pointwiseConv1.wrappedValue = Linear(dim, config.memoryFuserIntermediateDim)
        self._pointwiseConv2.wrappedValue = Linear(config.memoryFuserIntermediateDim, dim)
        self._scale.wrappedValue = MLXArray.ones([dim]) * config.memoryFuserLayerScaleInitValue
    }

    func callAsFunction(_ xNHWC: MLXArray) -> MLXArray {
        var h = depthwiseConv(xNHWC)
        h = layerNorm(h)
        h = pointwiseConv2(gelu(pointwiseConv1(h)))
        return xNHWC + h * scale.asType(h.dtype)
    }
}

final class SAM3MemoryFuser: Module {
    @ModuleInfo(key: "layers") var layers: [SAM3MemoryFuserCXBlock]

    init(_ config: SAM3TrackerConfiguration) {
        self._layers.wrappedValue = (0 ..< config.memoryFuserNumLayers).map { _ in SAM3MemoryFuserCXBlock(config) }
    }

    func callAsFunction(_ xNHWC: MLXArray) -> MLXArray {
        var h = xNHWC
        for layer in layers { h = layer(h) }
        return h
    }
}

final class SAM3MemoryEncoder: Module {
    @ModuleInfo(key: "mask_downsampler") var maskDownsampler: SAM3MaskDownSampler
    @ModuleInfo(key: "feature_projection") var featureProjection: Conv2d
    @ModuleInfo(key: "memory_fuser") var memoryFuser: SAM3MemoryFuser
    @ModuleInfo(key: "projection") var projection: Conv2d

    init(_ config: SAM3TrackerConfiguration) {
        let hidden = config.memoryEncoderHiddenSize
        self._maskDownsampler.wrappedValue = SAM3MaskDownSampler(config)
        self._featureProjection.wrappedValue = Conv2d(inputChannels: hidden, outputChannels: hidden, kernelSize: 1)
        self._memoryFuser.wrappedValue = SAM3MemoryFuser(config)
        self._projection.wrappedValue = Conv2d(inputChannels: hidden, outputChannels: config.memoryEncoderOutputChannels, kernelSize: 1)
    }

    func callAsFunction(visionFeaturesNHWC: MLXArray, maskNHWC: MLXArray) -> MLXArray {
        let scaledMask = sigmoid(maskNHWC.asType(.float32)) * Float(20.0) - Float(10.0)
        let downMask = maskDownsampler(scaledMask.asType(maskNHWC.dtype))
        let projFeat = featureProjection(visionFeaturesNHWC)
        let fused = projFeat + SAM3SpatialAlign.match(downMask, targetH: projFeat.dim(1), targetW: projFeat.dim(2))
        return projection(memoryFuser(fused))
    }
}

enum SAM3SpatialAlign {
    static func match(_ tensor: MLXArray, targetH: Int, targetW: Int) -> MLXArray {
        let (h, w) = (tensor.dim(1), tensor.dim(2))
        if h == targetH && w == targetW { return tensor }
        if h >= targetH && w >= targetW {
            let yIdx = MLXArray((0 ..< targetH).map { Int32(min(h - 1, ($0 * h) / max(1, targetH))) })
            let xIdx = MLXArray((0 ..< targetW).map { Int32(min(w - 1, ($0 * w) / max(1, targetW))) })
            return tensor.take(yIdx, axis: 1).take(xIdx, axis: 2)
        }
        let padH = max(0, targetH - h)
        let padW = max(0, targetW - w)
        return MLX.padded(tensor, widths: [0, .init((0, padH)), .init((0, padW)), 0])[0..., ..<targetH, ..<targetW, 0...]
    }
}
