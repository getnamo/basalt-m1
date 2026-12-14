import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package final class GigaChat35AudioSubsampling: Module {
    @ModuleInfo(key: "conv_layers") var convLayers: [Conv1d]

    package init(_ config: GigaChat35AudioEncoderConfiguration) {
        let stages = config.subsamplingStages
        var layers: [Conv1d] = []
        layers.reserveCapacity(stages)
        var inChannels = config.numMelBins
        for stage in 0 ..< stages {
            let outChannels = stage == stages - 1 ? config.hiddenSize : config.subsamplingConvChannels
            layers.append(Conv1d(
                inputChannels: inChannels, outputChannels: outChannels,
                kernelSize: config.convKernelSize, stride: 2, padding: config.subsamplingPadding, bias: true
            ))
            inChannels = outChannels
        }
        self._convLayers.wrappedValue = layers
    }

    package func callAsFunction(_ mel: MLXArray) -> MLXArray {
        var h = mel
        for layer in convLayers { h = relu(layer(h)) }
        return h
    }
}

package final class GigaChat35ConformerFeedForward: Module {
    @ModuleInfo(key: "linear1") var linear1: Linear
    @ModuleInfo(key: "linear2") var linear2: Linear

    package init(_ config: GigaChat35AudioEncoderConfiguration) {
        self._linear1.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: true)
        self._linear2.wrappedValue = Linear(config.intermediateSize, config.hiddenSize, bias: true)
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        linear2(silu(linear1(x)))
    }
}

package final class GigaChat35ConformerConvolution: Module {
    let channels: Int

    @ModuleInfo(key: "pointwise_conv1") var pointwiseConv1: Conv1d
    @ModuleInfo(key: "depthwise_conv") var depthwiseConv: Conv1d
    @ModuleInfo(key: "norm") var norm: LayerNorm
    @ModuleInfo(key: "pointwise_conv2") var pointwiseConv2: Conv1d

    package init(_ config: GigaChat35AudioEncoderConfiguration) {
        let d = config.hiddenSize
        self.channels = d
        self._pointwiseConv1.wrappedValue = Conv1d(inputChannels: d, outputChannels: 2 * d, kernelSize: 1, bias: true)
        self._depthwiseConv.wrappedValue = Conv1d(
            inputChannels: d, outputChannels: d, kernelSize: config.convKernelSize,
            stride: 1, padding: config.subsamplingPadding, dilation: 1, groups: d, bias: true
        )
        self._norm.wrappedValue = LayerNorm(dimensions: d, eps: config.layerNormEps)
        self._pointwiseConv2.wrappedValue = Conv1d(inputChannels: d, outputChannels: d, kernelSize: 1, bias: true)
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        let splitPW = split(pointwiseConv1(x), indices: [channels], axis: -1)
        let gated = splitPW[0] * sigmoid(splitPW[1])
        return pointwiseConv2(silu(norm(depthwiseConv(gated))))
    }
}

package final class GigaChat35ConformerAttention: Module {
    let numHeads: Int
    let headDim: Int
    let hiddenSize: Int
    let scale: Float

    @ModuleInfo(key: "linear_q") var linearQ: Linear
    @ModuleInfo(key: "linear_k") var linearK: Linear
    @ModuleInfo(key: "linear_v") var linearV: Linear
    @ModuleInfo(key: "linear_out") var linearOut: Linear

    package init(_ config: GigaChat35AudioEncoderConfiguration) {
        let d = config.hiddenSize
        self.hiddenSize = d
        self.numHeads = config.numAttentionHeads
        self.headDim = config.headDim
        self.scale = pow(Float(config.headDim), -0.5)
        self._linearQ.wrappedValue = Linear(d, d, bias: true)
        self._linearK.wrappedValue = Linear(d, d, bias: true)
        self._linearV.wrappedValue = Linear(d, d, bias: true)
        self._linearOut.wrappedValue = Linear(d, d, bias: true)
    }

    package func callAsFunction(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let (batch, frames) = (x.dim(0), x.dim(1))
        let rotated = applyPreProjectionRoPE(x, cos: cos, sin: sin, batch: batch, frames: frames)
        let q = linearQ(rotated).reshaped(batch, frames, numHeads, headDim).transposed(0, 2, 1, 3)
        let k = linearK(rotated).reshaped(batch, frames, numHeads, headDim).transposed(0, 2, 1, 3)
        let v = linearV(x).reshaped(batch, frames, numHeads, headDim).transposed(0, 2, 1, 3)
        let attended = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: .none)
        return linearOut(attended.transposed(0, 2, 1, 3).reshaped(batch, frames, hiddenSize))
    }

    private func applyPreProjectionRoPE(_ x: MLXArray, cos: MLXArray, sin: MLXArray, batch: Int, frames: Int) -> MLXArray {
        let cosView = cos[0 ..< frames].expandedDimensions(axes: [0, 2]).asType(.float32)
        let sinView = sin[0 ..< frames].expandedDimensions(axes: [0, 2]).asType(.float32)
        let parts = split(x.reshaped(batch, frames, numHeads, headDim).asType(.float32), indices: [headDim / 2], axis: -1)
        return concatenated([parts[0] * cosView - parts[1] * sinView, parts[0] * sinView + parts[1] * cosView], axis: -1)
            .reshaped(batch, frames, hiddenSize).asType(x.dtype)
    }
}

package final class GigaChat35ConformerLayer: Module {
    @ModuleInfo(key: "norm_feed_forward1") var normFeedForward1: LayerNorm
    @ModuleInfo(key: "feed_forward1") var feedForward1: GigaChat35ConformerFeedForward
    @ModuleInfo(key: "norm_self_att") var normSelfAtt: LayerNorm
    @ModuleInfo(key: "self_attn") var selfAttn: GigaChat35ConformerAttention
    @ModuleInfo(key: "norm_conv") var normConv: LayerNorm
    @ModuleInfo(key: "conv") var conv: GigaChat35ConformerConvolution
    @ModuleInfo(key: "norm_feed_forward2") var normFeedForward2: LayerNorm
    @ModuleInfo(key: "feed_forward2") var feedForward2: GigaChat35ConformerFeedForward
    @ModuleInfo(key: "norm_out") var normOut: LayerNorm

    package init(_ config: GigaChat35AudioEncoderConfiguration) {
        let d = config.hiddenSize
        let eps = config.layerNormEps
        self._normFeedForward1.wrappedValue = LayerNorm(dimensions: d, eps: eps)
        self._feedForward1.wrappedValue = GigaChat35ConformerFeedForward(config)
        self._normSelfAtt.wrappedValue = LayerNorm(dimensions: d, eps: eps)
        self._selfAttn.wrappedValue = GigaChat35ConformerAttention(config)
        self._normConv.wrappedValue = LayerNorm(dimensions: d, eps: eps)
        self._conv.wrappedValue = GigaChat35ConformerConvolution(config)
        self._normFeedForward2.wrappedValue = LayerNorm(dimensions: d, eps: eps)
        self._feedForward2.wrappedValue = GigaChat35ConformerFeedForward(config)
        self._normOut.wrappedValue = LayerNorm(dimensions: d, eps: eps)
    }

    package func callAsFunction(_ x: MLXArray, chunkSize: Int, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let half = MLXArray(Float(0.5), dtype: x.dtype)
        var h = x + half * feedForward1(normFeedForward1(x))
        h = h + runChunkedAttention(normSelfAtt(h), chunkSize: chunkSize, cos: cos, sin: sin)
        h = h + conv(normConv(h))
        h = h + half * feedForward2(normFeedForward2(h))
        return normOut(h)
    }

    private func runChunkedAttention(_ x: MLXArray, chunkSize: Int, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let total = x.dim(1)
        guard total > chunkSize else { return selfAttn(x, cos: cos, sin: sin) }
        let batch = x.dim(0)
        let fullChunks = total / chunkSize
        let covered = fullChunks * chunkSize
        var pieces: [MLXArray] = []
        if fullChunks > 0 {
            let main = x[0..., ..<covered, 0...].reshaped(batch * fullChunks, chunkSize, -1)
            pieces.append(selfAttn(main, cos: cos, sin: sin).reshaped(batch, covered, -1))
        }
        if covered < total {
            pieces.append(selfAttn(x[0..., covered..., 0...], cos: cos, sin: sin))
        }
        return pieces.count == 1 ? pieces[0] : concatenated(pieces, axis: 1)
    }
}

public final class GigaChat35AudioEncoder: Module {
    public let configuration: GigaChat35AudioEncoderConfiguration
    public let textHiddenSize: Int
    public let stackFactor: Int
    let ropeCos: MLXArray
    let ropeSin: MLXArray

    @ModuleInfo(key: "pre_encode") var preEncode: GigaChat35AudioSubsampling
    @ModuleInfo(key: "layers") var layers: [GigaChat35ConformerLayer]
    @ModuleInfo(key: "projector") var projector: Linear
    @ModuleInfo(key: "projector_fc2") var projectorFC2: Linear?

    public init(_ config: GigaChat35AudioEncoderConfiguration, textHiddenSize: Int, stackFactor: Int? = nil) {
        self.configuration = config
        self.textHiddenSize = textHiddenSize
        self.stackFactor = stackFactor ?? config.audioStackFactor
        self._preEncode.wrappedValue = GigaChat35AudioSubsampling(config)
        self._layers.wrappedValue = (0 ..< config.numHiddenLayers).map { _ in GigaChat35ConformerLayer(config) }
        let inDim = config.hiddenSize * self.stackFactor
        if let midDim = config.projectorHiddenSize {
            self._projector.wrappedValue = Linear(inDim, midDim, bias: true)
            self._projectorFC2.wrappedValue = Linear(midDim, textHiddenSize, bias: true)
        } else {
            self._projector.wrappedValue = Linear(inDim, textHiddenSize, bias: true)
        }
        let (cosTable, sinTable) = Self.buildRoPETables(
            chunkSize: config.attentionChunkSize, headDim: config.headDim, ropeTheta: config.ropeTheta
        )
        self.ropeCos = cosTable
        self.ropeSin = sinTable
    }

    public func encodeFrames(_ mel: MLXArray) -> MLXArray {
        var hidden = preEncode(mel.ndim == 2 ? mel[.newAxis] : mel)
        for layer in layers {
            hidden = layer(hidden, chunkSize: configuration.attentionChunkSize, cos: ropeCos, sin: ropeSin)
        }
        return hidden
    }

    public func callAsFunction(_ mel: MLXArray) -> MLXArray {
        let frames = encodeFrames(mel)
        let (batch, frameCount) = (frames.dim(0), frames.dim(1))
        let rem = frameCount % stackFactor
        let padded: MLXArray = rem == 0 ? frames : concatenated(
            [frames, MLXArray.zeros([batch, stackFactor - rem, configuration.hiddenSize], dtype: frames.dtype)],
            axis: 1
        )
        let stacked = padded.reshaped(batch, padded.dim(1) / stackFactor, stackFactor * configuration.hiddenSize)
        var projected = projector(stacked)
        if let projectorFC2 { projected = projectorFC2(gelu(projected)) }
        return mel.ndim == 2 ? projected.squeezed(axis: 0) : projected
    }

    private static func buildRoPETables(chunkSize: Int, headDim: Int, ropeTheta: Float) -> (MLXArray, MLXArray) {
        let halfDim = headDim / 2
        let exponents = MLXArray(0 ..< halfDim).asType(.float32) * Float(2.0 / Float(headDim))
        let invFreq = MLXArray(Float(1.0), dtype: .float32) / pow(MLXArray(ropeTheta, dtype: .float32), exponents)
        let angles = MLXArray(0 ..< chunkSize).asType(.float32).expandedDimensions(axis: -1) * invFreq.expandedDimensions(axis: 0)
        return (cos(angles), sin(angles))
    }

    package static func normalizeConvWeights(_ weights: inout [String: MLXArray], config: GigaChat35AudioEncoderConfiguration) {
        for stage in 0 ..< config.subsamplingStages {
            let key = "audio_tower.pre_encode.conv_layers.\(stage).weight"
            let inCh = stage == 0 ? config.numMelBins : config.subsamplingConvChannels
            if let w = weights[key], w.ndim == 3, w.dim(1) == inCh, w.dim(2) == config.convKernelSize, inCh != config.convKernelSize {
                weights[key] = w.swappedAxes(1, 2)
            }
        }
        for idx in 0 ..< config.numHiddenLayers {
            let base = "audio_tower.layers.\(idx).conv"
            if let dw = weights["\(base).depthwise_conv.weight"], dw.ndim == 3, dw.dim(1) == 1, dw.dim(2) == config.convKernelSize, config.convKernelSize != 1 {
                weights["\(base).depthwise_conv.weight"] = dw.swappedAxes(1, 2)
            }
            for pw in ["pointwise_conv1.weight", "pointwise_conv2.weight"] {
                if let w = weights["\(base).\(pw)"], w.ndim == 3, w.dim(2) == 1, w.dim(1) != 1 {
                    weights["\(base).\(pw)"] = w.swappedAxes(1, 2)
                }
            }
        }
    }
}

package final class InternViTEmbeddings: Module {
    let patchSize: Int
    let numChannels: Int
    let baseGridSide: Int

    @ParameterInfo(key: "class_embedding") var classEmbedding: MLXArray
    @ModuleInfo(key: "patch_embedding") var patchEmbedding: Conv2d
    @ParameterInfo(key: "position_embedding") var positionEmbedding: MLXArray

    package init(_ config: InternViTVisionConfiguration) {
        self.patchSize = config.patchSize
        self.numChannels = config.numChannels
        self.baseGridSide = config.gridSide
        self._classEmbedding.wrappedValue = MLXRandom.normal([1, 1, config.hiddenSize], dtype: .float32) * Float(0.02)
        self._patchEmbedding.wrappedValue = Conv2d(
            inputChannels: config.numChannels, outputChannels: config.hiddenSize,
            kernelSize: .init(config.patchSize), stride: .init(config.patchSize), bias: true
        )
        self._positionEmbedding.wrappedValue = MLXRandom.normal([1, config.gridSide * config.gridSide + 1, config.hiddenSize], dtype: .float32) * Float(0.02)
    }

    package func callAsFunction(_ pixelValues: MLXArray) -> (embeddings: MLXArray, gridH: Int, gridW: Int) {
        var nhwc = pixelValues.ndim == 3 ? pixelValues[.newAxis] : pixelValues
        if nhwc.dim(-1) != numChannels, nhwc.dim(1) == numChannels { nhwc = nhwc.transposed(0, 2, 3, 1) }
        let patchMap = patchEmbedding(nhwc.asType(patchEmbedding.weight.dtype))
        let (batch, gridH, gridW) = (patchMap.dim(0), patchMap.dim(1), patchMap.dim(2))
        let patchEmbeds = patchMap.reshaped(batch, gridH * gridW, -1)
        let clsEmbeds = broadcast(classEmbedding.asType(patchEmbeds.dtype), to: [batch, 1, patchEmbeds.dim(-1)])
        let combined = concatenated([clsEmbeds, patchEmbeds], axis: 1)
        return (combined + resolvedPositionEmbedding(gridH: gridH, gridW: gridW, dtype: combined.dtype), gridH, gridW)
    }

    private func resolvedPositionEmbedding(gridH: Int, gridW: Int, dtype: DType) -> MLXArray {
        guard gridH != baseGridSide || gridW != baseGridSide else { return positionEmbedding.asType(dtype) }
        let clsPos = positionEmbedding[0..., ..<1, 0...].asType(.float32)
        let patchPos = positionEmbedding[0..., 1..., 0...].reshaped(1, baseGridSide, baseGridSide, -1).asType(.float32)
        let interp = Self.bilinearResize(patchPos, targetH: gridH, targetW: gridW).reshaped(1, gridH * gridW, -1)
        return concatenated([clsPos, interp], axis: 1).asType(dtype)
    }

    private static func bilinearResize(_ grid: MLXArray, targetH: Int, targetW: Int) -> MLXArray {
        let (srcH, srcW) = (grid.dim(1), grid.dim(2))
        let yCoords = MLX.clip((MLXArray(0 ..< targetH).asType(.float32) + Float(0.5)) * (Float(srcH) / Float(targetH)) - Float(0.5), min: Float(0), max: Float(srcH - 1))
        let xCoords = MLX.clip((MLXArray(0 ..< targetW).asType(.float32) + Float(0.5)) * (Float(srcW) / Float(targetW)) - Float(0.5), min: Float(0), max: Float(srcW - 1))
        let y0 = floor(yCoords).asType(.int32)
        let x0 = floor(xCoords).asType(.int32)
        let y1 = minimum(y0 + Int32(1), Int32(srcH - 1))
        let x1 = minimum(x0 + Int32(1), Int32(srcW - 1))
        let wy = (yCoords - y0.asType(.float32)).reshaped(1, targetH, 1, 1)
        let wx = (xCoords - x0.asType(.float32)).reshaped(1, 1, targetW, 1)
        let (row0, row1) = (grid.take(y0, axis: 1), grid.take(y1, axis: 1))
        let top = (Float(1) - wx) * row0.take(x0, axis: 2) + wx * row0.take(x1, axis: 2)
        let bot = (Float(1) - wx) * row1.take(x0, axis: 2) + wx * row1.take(x1, axis: 2)
        return (Float(1) - wy) * top + wy * bot
    }
}

package final class InternViTAttention: Module {
    let numHeads: Int
    let headDim: Int
    let hiddenSize: Int
    let scale: Float

    @ModuleInfo(key: "qkv") var qkv: Linear
    @ModuleInfo(key: "q_norm") var qNorm: Module?
    @ModuleInfo(key: "k_norm") var kNorm: Module?
    @ModuleInfo(key: "proj") var proj: Linear

    package init(_ config: InternViTVisionConfiguration) {
        self.numHeads = config.numAttentionHeads
        self.headDim = config.headDim
        self.hiddenSize = config.hiddenSize
        self.scale = pow(Float(config.headDim), -0.5)
        self._qkv.wrappedValue = Linear(config.hiddenSize, 3 * config.hiddenSize, bias: config.qkvBias)
        if config.qkNormalization {
            self._qNorm.wrappedValue = InternViTLayer.makeNorm(config)
            self._kNorm.wrappedValue = InternViTLayer.makeNorm(config)
        }
        self._proj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: true)
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (batch, length) = (x.dim(0), x.dim(1))
        let parts = split(qkv(x), indices: [hiddenSize, 2 * hiddenSize], axis: -1)
        let q = InternViTLayer.applyNorm(qNorm, to: parts[0]).reshaped(batch, length, numHeads, headDim).transposed(0, 2, 1, 3)
        let k = InternViTLayer.applyNorm(kNorm, to: parts[1]).reshaped(batch, length, numHeads, headDim).transposed(0, 2, 1, 3)
        let v = parts[2].reshaped(batch, length, numHeads, headDim).transposed(0, 2, 1, 3)
        let out = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: .none)
        return proj(out.transposed(0, 2, 1, 3).reshaped(batch, length, hiddenSize))
    }
}

package final class InternViTMLP: Module {
    let act: String

    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear

    package init(_ config: InternViTVisionConfiguration) {
        self.act = config.hiddenAct.lowercased()
        self._fc1.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: true)
        self._fc2.wrappedValue = Linear(config.intermediateSize, config.hiddenSize, bias: true)
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h = fc1(x)
        let activated: MLXArray = switch act {
        case "silu": silu(h)
        case "quick_gelu": h * sigmoid(Float(1.702) * h.asType(.float32)).asType(h.dtype)
        default: gelu(h)
        }
        return fc2(activated)
    }
}

package final class InternViTLayer: Module {
    @ModuleInfo(key: "norm1") var norm1: Module
    @ModuleInfo(key: "attn") var attn: InternViTAttention
    @ParameterInfo(key: "ls1") var ls1: MLXArray
    @ModuleInfo(key: "norm2") var norm2: Module
    @ModuleInfo(key: "mlp") var mlp: InternViTMLP
    @ParameterInfo(key: "ls2") var ls2: MLXArray

    package init(_ config: InternViTVisionConfiguration) {
        self._norm1.wrappedValue = Self.makeNorm(config)
        self._attn.wrappedValue = InternViTAttention(config)
        self._ls1.wrappedValue = MLXArray.full([config.hiddenSize], values: MLXArray(config.initializerFactor, dtype: .float32))
        self._norm2.wrappedValue = Self.makeNorm(config)
        self._mlp.wrappedValue = InternViTMLP(config)
        self._ls2.wrappedValue = MLXArray.full([config.hiddenSize], values: MLXArray(config.initializerFactor, dtype: .float32))
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = x + attn(Self.applyNorm(norm1, to: x)) * ls1.asType(x.dtype)
        h = h + mlp(Self.applyNorm(norm2, to: h)) * ls2.asType(h.dtype)
        return h
    }

    static func makeNorm(_ config: InternViTVisionConfiguration) -> Module {
        let lower = config.normType.lowercased()
        return (lower == "rms_norm" || lower == "rmsnorm")
            ? RMSNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
            : LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
    }

    static func applyNorm(_ module: Module?, to x: MLXArray) -> MLXArray {
        if let ln = module as? LayerNorm { return ln(x) }
        if let rms = module as? RMSNorm { return rms(x) }
        return x
    }
}

package final class InternViTEncoder: Module {
    @ModuleInfo(key: "layers") var layers: [InternViTLayer]

    package init(_ config: InternViTVisionConfiguration) {
        self._layers.wrappedValue = (0 ..< config.numHiddenLayers).map { _ in InternViTLayer(config) }
    }

    package func callAsFunction(_ x: MLXArray, upToLayer layerCount: Int) -> MLXArray {
        var h = x
        for idx in 0 ..< min(layers.count, max(1, layerCount)) { h = layers[idx](h) }
        return h
    }
}

package final class InternViTProjector: Module {
    @ModuleInfo(key: "norm") var norm: LayerNorm
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear

    package init(inputDim: Int, hiddenDim: Int, outputDim: Int, eps: Float) {
        self._norm.wrappedValue = LayerNorm(dimensions: inputDim, eps: eps)
        self._fc1.wrappedValue = Linear(inputDim, hiddenDim, bias: true)
        self._fc2.wrappedValue = Linear(hiddenDim, outputDim, bias: true)
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray { fc2(gelu(fc1(norm(x)))) }
}

public final class InternViTVisionTower: Module {
    public let configuration: InternViTVisionConfiguration
    public let textHiddenSize: Int
    public let unshuffleFactor: Int

    @ModuleInfo(key: "embeddings") var embeddings: InternViTEmbeddings
    @ModuleInfo(key: "encoder") var encoder: InternViTEncoder
    @ModuleInfo(key: "projector") var projector: InternViTProjector

    public init(_ config: InternViTVisionConfiguration, textHiddenSize: Int, downsampleRatio: Double? = nil) {
        var resolved = config
        if let downsampleRatio { resolved.downsampleRatio = downsampleRatio }
        self.configuration = resolved
        self.textHiddenSize = textHiddenSize
        let factor = resolved.pixelUnshuffleFactor ?? 2
        self.unshuffleFactor = factor
        self._embeddings.wrappedValue = InternViTEmbeddings(resolved)
        self._encoder.wrappedValue = InternViTEncoder(resolved)
        self._projector.wrappedValue = InternViTProjector(
            inputDim: resolved.hiddenSize * factor * factor,
            hiddenDim: resolved.projectorHiddenSize ?? textHiddenSize,
            outputDim: textHiddenSize, eps: resolved.layerNormEps
        )
    }

    public func encodePatches(_ pixelValues: MLXArray) -> (patches: MLXArray, gridH: Int, gridW: Int) {
        let embedded = embeddings(pixelValues)
        let hidden = encoder(embedded.embeddings, upToLayer: configuration.resolvedLayerCount)
        return (hidden[0..., 1..., 0...], embedded.gridH, embedded.gridW)
    }

    public func pixelUnshuffle(_ patchTokens: MLXArray, gridH: Int, gridW: Int) -> MLXArray {
        let (batch, channels) = (patchTokens.dim(0), patchTokens.dim(-1))
        let (outH, outW) = (gridH / unshuffleFactor, gridW / unshuffleFactor)
        return patchTokens
            .reshaped(batch, outH, unshuffleFactor, outW, unshuffleFactor, channels)
            .transposed(0, 1, 3, 2, 4, 5)
            .reshaped(batch, outH * outW, unshuffleFactor * unshuffleFactor * channels)
    }

    public func callAsFunction(_ pixelValues: MLXArray) -> MLXArray {
        let encoded = encodePatches(pixelValues)
        return projector(pixelUnshuffle(encoded.patches, gridH: encoded.gridH, gridW: encoded.gridW))
    }

    package static func normalizeConvWeights(_ weights: inout [String: MLXArray], config: InternViTVisionConfiguration) {
        let patchKey = "vision_tower.embeddings.patch_embedding.weight"
        guard let w = weights[patchKey], w.ndim == 4, w.dim(1) == config.numChannels,
              w.dim(2) == config.patchSize, w.dim(3) == config.patchSize, config.numChannels != config.patchSize else { return }
        weights[patchKey] = w.transposed(0, 2, 3, 1)
    }
}
