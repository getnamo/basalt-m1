import BasaltCore
import Foundation
import MLX
import MLXNN

final class SAM3ViTPatchEmbeddings: Module {
    @ModuleInfo(key: "projection") var projection: Conv2d

    init(_ config: SAM3ViTConfiguration) {
        self._projection.wrappedValue = Conv2d(
            inputChannels: config.numChannels,
            outputChannels: config.hiddenSize,
            kernelSize: .init(config.patchSize),
            stride: .init(config.patchSize),
            bias: false
        )
    }

    func callAsFunction(_ pixelValuesNHWC: MLXArray) -> MLXArray {
        projection(pixelValuesNHWC)
    }
}

final class SAM3ViTEmbeddings: Module {
    let config: SAM3ViTConfiguration
    @ModuleInfo(key: "patch_embeddings") var patchEmbeddings: SAM3ViTPatchEmbeddings
    @ParameterInfo(key: "position_embeddings") var positionEmbeddings: MLXArray

    init(_ config: SAM3ViTConfiguration) {
        self.config = config
        let pretrainGrid = max(1, config.pretrainImageSize / config.patchSize)
        self._patchEmbeddings.wrappedValue = SAM3ViTPatchEmbeddings(config)
        self._positionEmbeddings.wrappedValue = MLXArray.zeros([1, pretrainGrid * pretrainGrid, config.hiddenSize])
    }

    func callAsFunction(_ pixelValuesNHWC: MLXArray) -> MLXArray {
        let patchMap = patchEmbeddings(pixelValuesNHWC.asType(positionEmbeddings.dtype))
        let (batch, height, width, channels) = (patchMap.dim(0), patchMap.dim(1), patchMap.dim(2), patchMap.dim(3))
        let pos = tiledPosEmbedding(height: height, width: width, channels: channels).asType(patchMap.dtype)
        return patchMap + broadcast(pos, to: [batch, height, width, channels])
    }

    private func tiledPosEmbedding(height: Int, width: Int, channels: Int) -> MLXArray {
        let posCount = positionEmbeddings.dim(1)
        let srcSide = max(1, Int(Double(posCount).squareRoot()))
        let pos2D = positionEmbeddings.reshaped(1, srcSide, srcSide, channels)
        if srcSide == height && srcSide == width {
            return pos2D
        }
        let tileH = max(1, (height + srcSide - 1) / srcSide)
        let tileW = max(1, (width + srcSide - 1) / srcSide)
        let tiledH = tileH > 1 ? concatenated(Array(repeating: pos2D, count: tileH), axis: 1) : pos2D
        let tiledHW = tileW > 1 ? concatenated(Array(repeating: tiledH, count: tileW), axis: 2) : tiledH
        return tiledHW[0..., ..<height, ..<width, 0...]
    }
}

struct SAM3Axial2DRoPE: Sendable {
    let headDim: Int
    let ropeTheta: Float

    func sinCos(height: Int, width: Int) -> (cos: MLXArray, sin: MLXArray) {
        let spatialDim = max(2, headDim / 2)
        let pairs = max(1, spatialDim / 2)
        let exponents = (MLXArray(0 ..< pairs).asType(.float32) * 2.0) / Float(spatialDim)
        let invFreq = 1.0 / pow(MLXArray(ropeTheta), exponents)
        let coordsH = MLXArray(0 ..< height).asType(.float32)
        let coordsW = MLXArray(0 ..< width).asType(.float32)
        let gridH = broadcast(coordsH[0..., .newAxis], to: [height, width]).reshaped(height * width)
        let gridW = broadcast(coordsW[.newAxis, 0...], to: [height, width]).reshaped(height * width)
        let freqsH = gridH[0..., .newAxis] * invFreq[.newAxis, 0...]
        let freqsW = gridW[0..., .newAxis] * invFreq[.newAxis, 0...]
        let combined = concatenated([freqsH, freqsW], axis: -1)
        let doubled = concatenated([combined, combined], axis: -1)
        return (MLX.cos(doubled), MLX.sin(doubled))
    }

    static func apply(_ tensor: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let cosView = cos.asType(tensor.dtype)[.newAxis, .newAxis, 0..., 0...]
        let sinView = sin.asType(tensor.dtype)[.newAxis, .newAxis, 0..., 0...]
        let half = tensor.dim(-1) / 2
        let rotated = concatenated([-tensor[.ellipsis, half...], tensor[.ellipsis, ..<half]], axis: -1)
        return tensor * cosView + rotated * sinView
    }
}

final class SAM3ViTMLP: Module, UnaryLayer {
    let activation: VisionActivation
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear

    init(_ config: SAM3ViTConfiguration) {
        self.activation = (try? VisionActivation.parse(config.hiddenAct, path: "", field: "hidden_act")) ?? .gelu
        self._fc1.wrappedValue = Linear(config.hiddenSize, config.intermediateSize)
        self._fc2.wrappedValue = Linear(config.intermediateSize, config.hiddenSize)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        fc2(activation.apply(fc1(x)))
    }
}

final class SAM3ViTRoPEAttention: Module {
    let numHeads: Int
    let headDim: Int
    let scale: Float

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear

    init(_ config: SAM3ViTConfiguration) {
        self.numHeads = config.numAttentionHeads
        self.headDim = config.hiddenSize / config.numAttentionHeads
        self.scale = pow(Float(headDim), -0.5)
        self._qProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize)
        self._kProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize)
        self._vProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize)
        self._oProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize)
    }

    func callAsFunction(_ hiddenStates: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let (b, h, w, _) = (hiddenStates.dim(0), hiddenStates.dim(1), hiddenStates.dim(2), hiddenStates.dim(3))
        let seqLen = h * w
        let q = SAM3Axial2DRoPE.apply(
            qProj(hiddenStates).reshaped(b, seqLen, numHeads, headDim).transposed(0, 2, 1, 3),
            cos: cos,
            sin: sin
        )
        let k = SAM3Axial2DRoPE.apply(
            kProj(hiddenStates).reshaped(b, seqLen, numHeads, headDim).transposed(0, 2, 1, 3),
            cos: cos,
            sin: sin
        )
        let v = vProj(hiddenStates).reshaped(b, seqLen, numHeads, headDim).transposed(0, 2, 1, 3)
        let attn = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: .none)
        let merged = attn.transposed(0, 2, 1, 3).reshaped(b, h, w, numHeads * headDim)
        return oProj(merged)
    }
}

final class SAM3ViTLayer: Module {
    let windowSize: Int
    let rope: SAM3Axial2DRoPE

    @ModuleInfo(key: "layer_norm1") var layerNorm1: LayerNorm
    @ModuleInfo(key: "attention") var attention: SAM3ViTRoPEAttention
    @ModuleInfo(key: "layer_norm2") var layerNorm2: LayerNorm
    @ModuleInfo(key: "mlp") var mlp: SAM3ViTMLP

    init(_ config: SAM3ViTConfiguration, layerIndex: Int) {
        self.windowSize = config.globalAttnIndexes.contains(layerIndex) ? 0 : config.windowSize
        self.rope = SAM3Axial2DRoPE(headDim: config.hiddenSize / config.numAttentionHeads, ropeTheta: config.ropeTheta)
        self._layerNorm1.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        self._attention.wrappedValue = SAM3ViTRoPEAttention(config)
        self._layerNorm2.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        self._mlp.wrappedValue = SAM3ViTMLP(config)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let normed = layerNorm1(x)
        let attended = windowSize > 0 ? windowedAttention(normed) : globalAttention(normed)
        let h = x + attended
        return h + mlp(layerNorm2(h))
    }

    private func globalAttention(_ x: MLXArray) -> MLXArray {
        let (cos, sin) = rope.sinCos(height: x.dim(1), width: x.dim(2))
        return attention(x, cos: cos, sin: sin)
    }

    private func windowedAttention(_ x: MLXArray) -> MLXArray {
        let (b, h, w, c) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
        let win = min(windowSize, max(h, w))
        let padH = (win - h % win) % win
        let padW = (win - w % win) % win
        let src = (padH > 0 || padW > 0) ? MLX.padded(x, widths: [0, .init((0, padH)), .init((0, padW)), 0]) : x
        let (hp, wp) = (h + padH, w + padW)
        let windows = src.reshaped(b, hp / win, win, wp / win, win, c)
            .transposed(0, 1, 3, 2, 4, 5)
            .reshaped(-1, win, win, c)
        let (cos, sin) = rope.sinCos(height: win, width: win)
        let outWin = attention(windows, cos: cos, sin: sin)
        let unwin = outWin.reshaped(b, hp / win, wp / win, win, win, c)
            .transposed(0, 1, 3, 2, 4, 5)
            .reshaped(b, hp, wp, c)
        return (padH > 0 || padW > 0) ? unwin[0..., ..<h, ..<w, 0...] : unwin
    }
}

final class SAM3ViTModel: Module {
    let config: SAM3ViTConfiguration
    @ModuleInfo(key: "embeddings") var embeddings: SAM3ViTEmbeddings
    @ModuleInfo(key: "layers") var layers: [SAM3ViTLayer]
    @ModuleInfo(key: "layer_norm") var layerNorm: LayerNorm

    init(_ config: SAM3ViTConfiguration) {
        self.config = config
        self._embeddings.wrappedValue = SAM3ViTEmbeddings(config)
        self._layers.wrappedValue = (0 ..< config.numHiddenLayers).map { SAM3ViTLayer(config, layerIndex: $0) }
        self._layerNorm.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
    }

    func callAsFunction(_ pixelValuesNHWC: MLXArray) -> MLXArray {
        var hidden = embeddings(pixelValuesNHWC)
        for layer in layers {
            hidden = layer(hidden)
        }
        return layerNorm(hidden)
    }
}

final class SAM3FPNLayer: Module {
    let scaleFactor: Float
    @ModuleInfo(key: "scale_layers") var scaleLayers: [Module]
    @ModuleInfo(key: "proj1") var proj1: Conv2d
    @ModuleInfo(key: "proj2") var proj2: Conv2d

    init(inChannels: Int, fpnDim: Int, scaleFactor: Float) {
        self.scaleFactor = scaleFactor
        var built: [Module] = []
        let midChannels: Int
        if scaleFactor == 4.0 {
            built.append(ConvTransposed2d(inputChannels: inChannels, outputChannels: inChannels / 2, kernelSize: 2, stride: 2))
            built.append(GELU())
            built.append(ConvTransposed2d(inputChannels: inChannels / 2, outputChannels: inChannels / 4, kernelSize: 2, stride: 2))
            midChannels = inChannels / 4
        } else if scaleFactor == 2.0 {
            built.append(ConvTransposed2d(inputChannels: inChannels, outputChannels: inChannels / 2, kernelSize: 2, stride: 2))
            midChannels = inChannels / 2
        } else if scaleFactor == 0.5 {
            built.append(MaxPool2d(kernelSize: 2, stride: 2))
            midChannels = inChannels
        } else {
            midChannels = inChannels
        }
        self._scaleLayers.wrappedValue = built
        self._proj1.wrappedValue = Conv2d(inputChannels: midChannels, outputChannels: fpnDim, kernelSize: 1)
        self._proj2.wrappedValue = Conv2d(inputChannels: fpnDim, outputChannels: fpnDim, kernelSize: 3, padding: 1)
    }

    func callAsFunction(_ xNHWC: MLXArray) -> MLXArray {
        var h = xNHWC.asType(proj1.weight.dtype)
        for layer in scaleLayers {
            if let convT = layer as? ConvTransposed2d { h = convT(h) }
            else if let act = layer as? GELU { h = act(h) }
            else if let pool = layer as? MaxPool2d { h = pool(h) }
        }
        return proj2(proj1(h))
    }
}

final class SAM3VisionNeck: Module {
    @ModuleInfo(key: "fpn_layers") var fpnLayers: [SAM3FPNLayer]

    init(_ config: SAM3VisionConfiguration) {
        self._fpnLayers.wrappedValue = config.scaleFactors.map { scale in
            SAM3FPNLayer(inChannels: config.backboneConfig.hiddenSize, fpnDim: config.fpnHiddenSize, scaleFactor: scale)
        }
    }

    func callAsFunction(_ featuresNHWC: MLXArray) -> [MLXArray] {
        fpnLayers.map { $0(featuresNHWC) }
    }
}

final class SAM3VisionModel: Module {
    @ModuleInfo(key: "backbone") var backbone: SAM3ViTModel
    @ModuleInfo(key: "neck") var neck: SAM3VisionNeck

    init(_ config: SAM3VisionConfiguration) {
        self._backbone.wrappedValue = SAM3ViTModel(config.backboneConfig)
        self._neck.wrappedValue = SAM3VisionNeck(config)
    }

    func callAsFunction(_ pixelValuesNHWC: MLXArray) -> (backboneFeatures: MLXArray, fpnFeatures: [MLXArray]) {
        let backboneFeatures = backbone(pixelValuesNHWC)
        let fpnFeatures = neck(backboneFeatures)
        return (backboneFeatures, fpnFeatures)
    }
}
