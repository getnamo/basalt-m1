import Foundation
import MLX
import MLXNN
import MLXLMCommon

final class DINOv3ViTEmbeddings: Module {
    let config: DINOv3ViTConfiguration

    @ParameterInfo(key: "cls_token") var clsToken: MLXArray
    @ParameterInfo(key: "register_tokens") var registerTokens: MLXArray?
    @ModuleInfo(key: "patch_embeddings") var patchEmbeddings: Conv2d

    init(_ config: DINOv3ViTConfiguration) {
        self.config = config
        self._clsToken.wrappedValue = zeros([1, 1, config.hiddenSize])
        self._registerTokens.wrappedValue = config.numRegisterTokens > 0
            ? zeros([1, config.numRegisterTokens, config.hiddenSize])
            : nil
        self._patchEmbeddings.wrappedValue = Conv2d(
            inputChannels: config.numChannels,
            outputChannels: config.hiddenSize,
            kernelSize: .init(config.patchSize),
            stride: .init(config.patchSize),
            bias: true)
    }

    func callAsFunction(_ pixelValuesNHWC: MLXArray) -> (hiddenStates: MLXArray, gridHeight: Int, gridWidth: Int) {
        let batchSize = pixelValuesNHWC.dim(0)
        let patchMap = patchEmbeddings(pixelValuesNHWC.asType(clsToken.dtype))
        let gridHeight = patchMap.dim(1)
        let gridWidth = patchMap.dim(2)
        let patches = patchMap.reshaped(batchSize, gridHeight * gridWidth, config.hiddenSize)
        let cls = broadcast(clsToken.asType(patches.dtype), to: [batchSize, 1, config.hiddenSize])
        if let registerTokens {
            let regs = broadcast(registerTokens.asType(patches.dtype), to: [batchSize, registerTokens.dim(1), config.hiddenSize])
            return (concatenated([cls, regs, patches], axis: 1), gridHeight, gridWidth)
        }
        return (concatenated([cls, patches], axis: 1), gridHeight, gridWidth)
    }
}

struct DINOv3ViTRopePositionEmbedding {
    let headDim: Int
    let ropeTheta: Float

    func sinCos(gridHeight: Int, gridWidth: Int) -> (cos: MLXArray, sin: MLXArray) {
        let halfDim = headDim / 2
        let quarterDim = headDim / 4
        let exponents = (MLXArray(0 ..< quarterDim).asType(.float32) * 4.0) / Float(headDim)
        let invFreq = pow(ropeTheta, -exponents)
        let coordsH = 2.0 * ((MLXArray(0 ..< gridHeight).asType(.float32) + 0.5) / Float(gridHeight)) - 1.0
        let coordsW = 2.0 * ((MLXArray(0 ..< gridWidth).asType(.float32) + 0.5) / Float(gridWidth)) - 1.0
        let hGrid = broadcast(coordsH[0..., .newAxis], to: [gridHeight, gridWidth])
        let wGrid = broadcast(coordsW[.newAxis, 0...], to: [gridHeight, gridWidth])
        let coords = stacked([hGrid, wGrid], axis: -1).reshaped(gridHeight * gridWidth, 2)
        let angles = (2.0 * Float.pi) * coords[0..., 0..., .newAxis] * invFreq[.newAxis, .newAxis, 0...]
        let flat = angles.reshaped(gridHeight * gridWidth, halfDim)
        let full = concatenated([flat, flat], axis: -1)
        return (MLX.cos(full), MLX.sin(full))
    }

    static func apply(_ tensor: MLXArray, cos: MLXArray, sin: MLXArray, numPrefixTokens: Int) -> MLXArray {
        let prefix = tensor[0..., 0..., ..<numPrefixTokens, 0...]
        let patches = tensor[0..., 0..., numPrefixTokens..., 0...]
        let cosView = cos.asType(patches.dtype)[.newAxis, .newAxis, 0..., 0...]
        let sinView = sin.asType(patches.dtype)[.newAxis, .newAxis, 0..., 0...]
        let half = patches.dim(-1) / 2
        let rotated = concatenated([-patches[.ellipsis, half...], patches[.ellipsis, ..<half]], axis: -1)
        let patchOut = patches * cosView + rotated * sinView
        return concatenated([prefix, patchOut], axis: 2)
    }
}

final class DINOv3ViTAttention: Module {
    let numHeads: Int
    let headDim: Int
    let scale: Float

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear

    init(_ config: DINOv3ViTConfiguration) {
        self.numHeads = config.numAttentionHeads
        self.headDim = config.hiddenSize / config.numAttentionHeads
        self.scale = 1.0 / sqrt(Float(headDim))
        self._qProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: config.queryBias)
        self._kProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: config.keyBias)
        self._vProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: config.valueBias)
        self._oProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: config.projBias)
    }

    func callAsFunction(_ x: MLXArray, cos: MLXArray, sin: MLXArray, numPrefixTokens: Int) -> MLXArray {
        let b = x.dim(0)
        let s = x.dim(1)
        var q = qProj(x).reshaped(b, s, numHeads, headDim).transposed(0, 2, 1, 3)
        var k = kProj(x).reshaped(b, s, numHeads, headDim).transposed(0, 2, 1, 3)
        let v = vProj(x).reshaped(b, s, numHeads, headDim).transposed(0, 2, 1, 3)
        q = DINOv3ViTRopePositionEmbedding.apply(q, cos: cos, sin: sin, numPrefixTokens: numPrefixTokens)
        k = DINOv3ViTRopePositionEmbedding.apply(k, cos: cos, sin: sin, numPrefixTokens: numPrefixTokens)
        let out = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: .none)
        return oProj(out.transposed(0, 2, 1, 3).reshaped(b, s, numHeads * headDim))
    }
}

final class DINOv3ViTLayerScale: Module {
    @ParameterInfo(key: "lambda1") var lambda1: MLXArray

    init(dimensions: Int, initialValue: Float) {
        self._lambda1.wrappedValue = ones([dimensions]) * initialValue
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        x * lambda1.asType(x.dtype)
    }
}

final class DINOv3ViTMLP: Module {
    let activation: VisionActivation

    @ModuleInfo(key: "gate_proj") var gateProj: Linear?
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(_ config: DINOv3ViTConfiguration) {
        self.activation = config.activation
        self._gateProj.wrappedValue = config.useGatedMlp
            ? Linear(config.hiddenSize, config.intermediateSize, bias: config.mlpBias)
            : nil
        self._upProj.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: config.mlpBias)
        self._downProj.wrappedValue = Linear(config.intermediateSize, config.hiddenSize, bias: config.mlpBias)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        if let gateProj {
            return downProj(activation.apply(gateProj(x)) * upProj(x))
        }
        return downProj(activation.apply(upProj(x)))
    }
}

final class DINOv3ViTLayer: Module {
    @ModuleInfo(key: "norm1") var norm1: LayerNorm
    @ModuleInfo(key: "attention") var attention: DINOv3ViTAttention
    @ModuleInfo(key: "layer_scale1") var layerScale1: DINOv3ViTLayerScale
    @ModuleInfo(key: "norm2") var norm2: LayerNorm
    @ModuleInfo(key: "mlp") var mlp: DINOv3ViTMLP
    @ModuleInfo(key: "layer_scale2") var layerScale2: DINOv3ViTLayerScale

    init(_ config: DINOv3ViTConfiguration) {
        self._norm1.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        self._attention.wrappedValue = DINOv3ViTAttention(config)
        self._layerScale1.wrappedValue = DINOv3ViTLayerScale(dimensions: config.hiddenSize, initialValue: config.layerScaleValue)
        self._norm2.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        self._mlp.wrappedValue = DINOv3ViTMLP(config)
        self._layerScale2.wrappedValue = DINOv3ViTLayerScale(dimensions: config.hiddenSize, initialValue: config.layerScaleValue)
    }

    func callAsFunction(_ x: MLXArray, cos: MLXArray, sin: MLXArray, numPrefixTokens: Int) -> MLXArray {
        var hidden = x + layerScale1(attention(norm1(x), cos: cos, sin: sin, numPrefixTokens: numPrefixTokens))
        hidden = hidden + layerScale2(mlp(norm2(hidden)))
        return hidden
    }
}

final class DINOv3ViTModel: Module, BaseLanguageModel {
    let config: DINOv3ViTConfiguration
    let rope: DINOv3ViTRopePositionEmbedding

    @ModuleInfo(key: "embeddings") var embeddings: DINOv3ViTEmbeddings
    @ModuleInfo(key: "layer") var layers: [DINOv3ViTLayer]
    @ModuleInfo(key: "norm") var norm: LayerNorm

    init(_ config: DINOv3ViTConfiguration) {
        self.config = config
        self.rope = DINOv3ViTRopePositionEmbedding(
            headDim: config.hiddenSize / config.numAttentionHeads,
            ropeTheta: config.ropeTheta)
        self._embeddings.wrappedValue = DINOv3ViTEmbeddings(config)
        self._layers.wrappedValue = (0 ..< config.numHiddenLayers).map { _ in DINOv3ViTLayer(config) }
        self._norm.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
    }

    func forward(_ pixelValuesNHWC: MLXArray) -> (lastHiddenState: MLXArray, poolerOutput: MLXArray) {
        let (embedded, gridHeight, gridWidth) = embeddings(pixelValuesNHWC)
        let (cos, sin) = rope.sinCos(gridHeight: gridHeight, gridWidth: gridWidth)
        let prefixCount = 1 + config.numRegisterTokens
        var hidden = embedded
        for layer in layers {
            hidden = layer(hidden, cos: cos, sin: sin, numPrefixTokens: prefixCount)
        }
        let sequenceOutput = norm(hidden)
        let pooled = sequenceOutput[0..., 0, 0...]
        return (sequenceOutput, pooled)
    }

    func forwardPatchGrid(_ pixelValuesNHWC: MLXArray) -> MLXArray {
        let (embedded, gridHeight, gridWidth) = embeddings(pixelValuesNHWC)
        let (cos, sin) = rope.sinCos(gridHeight: gridHeight, gridWidth: gridWidth)
        let prefixCount = 1 + config.numRegisterTokens
        var hidden = embedded
        for layer in layers {
            hidden = layer(hidden, cos: cos, sin: sin, numPrefixTokens: prefixCount)
        }
        let sequenceOutput = norm(hidden)
        let patches = sequenceOutput[0..., prefixCount..., 0...]
        return patches.reshaped(pixelValuesNHWC.dim(0), gridHeight, gridWidth, config.hiddenSize)
    }

    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        sanitize(weights: weights, metadata: [:])
    }

    func sanitize(weights: [String: MLXArray], metadata: [String: String]) -> [String: MLXArray] {
        let isMLXFormat = metadata["format"] == "mlx"
        var result: [String: MLXArray] = [:]
        result.reserveCapacity(weights.count)
        for rawKey in weights.keys.sorted() {
            guard let rawValue = weights[rawKey] else { continue }
            let key = Self.normalizedKey(rawKey)
            if shouldSkipWeight(key: key, value: rawValue) {
                continue
            }
            let transformed = transformedWeight(key: key, value: rawValue, isMLXFormat: isMLXFormat)
            if result[key] != nil {
                result["__collision__.\(rawKey)"] = transformed
            } else {
                result[key] = transformed
            }
        }
        return result
    }

    private static func normalizedKey(_ rawKey: String) -> String {
        var key = rawKey
        if key.hasPrefix("dinov3.") {
            key = String(key.dropFirst("dinov3.".count))
        }
        while key.hasPrefix("model.") {
            key = String(key.dropFirst("model.".count))
        }
        return key
    }

    private func shouldSkipWeight(key: String, value: MLXArray) -> Bool {
        key == "embeddings.mask_token"
            || key.hasPrefix("rope_embeddings.")
            || (key == "embeddings.register_tokens" && config.numRegisterTokens == 0 && value.size == 0)
    }

    private func transformedWeight(key: String, value: MLXArray, isMLXFormat: Bool) -> MLXArray {
        guard key == "embeddings.patch_embeddings.weight", value.ndim == 4 else { return value }
        let isAlreadyNHWC = value.dim(1) == config.patchSize
            && value.dim(2) == config.patchSize
            && value.dim(3) == config.numChannels
            && (config.patchSize != config.numChannels || isMLXFormat)
        return isAlreadyNHWC ? value : value.transposed(0, 2, 3, 1)
    }
}
