import Foundation
import MLX
import MLXNN

final class SigLIPAttention: Module {
    let numHeads: Int
    let headDim: Int
    let scale: Float

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "out_proj") var outProj: Linear

    init(hiddenSize: Int, numAttentionHeads: Int) {
        self.numHeads = numAttentionHeads
        self.headDim = hiddenSize / numAttentionHeads
        self.scale = 1.0 / sqrt(Float(headDim))
        self._qProj.wrappedValue = Linear(hiddenSize, hiddenSize, bias: true)
        self._kProj.wrappedValue = Linear(hiddenSize, hiddenSize, bias: true)
        self._vProj.wrappedValue = Linear(hiddenSize, hiddenSize, bias: true)
        self._outProj.wrappedValue = Linear(hiddenSize, hiddenSize, bias: true)
    }

    func callAsFunction(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode = .none
    ) -> MLXArray {
        let batchSize = queries.dim(0)
        let qLen = queries.dim(1)
        let kvLen = keys.dim(1)
        let q = qProj(queries).reshaped(batchSize, qLen, numHeads, headDim).transposed(0, 2, 1, 3)
        let k = kProj(keys).reshaped(batchSize, kvLen, numHeads, headDim).transposed(0, 2, 1, 3)
        let v = vProj(values).reshaped(batchSize, kvLen, numHeads, headDim).transposed(0, 2, 1, 3)
        let out = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: mask)
        return outProj(out.transposed(0, 2, 1, 3).reshaped(batchSize, qLen, numHeads * headDim))
    }
}

final class SigLIPMLP: Module {
    let activation: VisionActivation

    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear

    init(hiddenSize: Int, intermediateSize: Int, activation: VisionActivation) {
        self.activation = activation
        self._fc1.wrappedValue = Linear(hiddenSize, intermediateSize, bias: true)
        self._fc2.wrappedValue = Linear(intermediateSize, hiddenSize, bias: true)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        fc2(activation.apply(fc1(x)))
    }
}

final class SigLIPEncoderLayer: Module {
    @ModuleInfo(key: "layer_norm1") var layerNorm1: LayerNorm
    @ModuleInfo(key: "self_attn") var selfAttn: SigLIPAttention
    @ModuleInfo(key: "layer_norm2") var layerNorm2: LayerNorm
    @ModuleInfo(key: "mlp") var mlp: SigLIPMLP

    init(
        hiddenSize: Int,
        intermediateSize: Int,
        numAttentionHeads: Int,
        layerNormEps: Float,
        activation: VisionActivation
    ) {
        self._layerNorm1.wrappedValue = LayerNorm(dimensions: hiddenSize, eps: layerNormEps)
        self._selfAttn.wrappedValue = SigLIPAttention(hiddenSize: hiddenSize, numAttentionHeads: numAttentionHeads)
        self._layerNorm2.wrappedValue = LayerNorm(dimensions: hiddenSize, eps: layerNormEps)
        self._mlp.wrappedValue = SigLIPMLP(hiddenSize: hiddenSize, intermediateSize: intermediateSize, activation: activation)
    }

    func callAsFunction(_ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode = .none) -> MLXArray {
        let normed1 = layerNorm1(x)
        var hidden = x + selfAttn(queries: normed1, keys: normed1, values: normed1, mask: mask)
        hidden = hidden + mlp(layerNorm2(hidden))
        return hidden
    }
}

final class SigLIPEncoder: Module {
    @ModuleInfo(key: "layers") var layers: [SigLIPEncoderLayer]

    init(
        numHiddenLayers: Int,
        hiddenSize: Int,
        intermediateSize: Int,
        numAttentionHeads: Int,
        layerNormEps: Float,
        activation: VisionActivation
    ) {
        self._layers.wrappedValue = (0 ..< numHiddenLayers).map { _ in
            SigLIPEncoderLayer(
                hiddenSize: hiddenSize,
                intermediateSize: intermediateSize,
                numAttentionHeads: numAttentionHeads,
                layerNormEps: layerNormEps,
                activation: activation)
        }
    }

    func callAsFunction(_ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode = .none) -> MLXArray {
        var hidden = x
        for layer in layers {
            hidden = layer(hidden, mask: mask)
        }
        return hidden
    }
}

final class SigLIP2VisionEmbeddings: Module {
    let config: SigLIP2VisionConfiguration

    @ModuleInfo(key: "patch_embedding") var patchEmbedding: Linear
    @ModuleInfo(key: "position_embedding") var positionEmbedding: Embedding

    init(_ config: SigLIP2VisionConfiguration) {
        self.config = config
        let patchInputDim = config.numChannels * config.patchSize * config.patchSize
        self._patchEmbedding.wrappedValue = Linear(patchInputDim, config.hiddenSize, bias: true)
        self._positionEmbedding.wrappedValue = Embedding(embeddingCount: config.positionCount, dimensions: config.hiddenSize)
    }

    func encodeSingle(_ image: PreparedVisionImage) -> MLXArray {
        let posTable = positionEmbedding(MLXArray(Int32(0) ..< Int32(config.positionCount)))
        let dtype = posTable.dtype
        let patches = VisionImagePreprocessor.patchify(
            pixelValuesHWC: image.pixelValuesHWC.asType(dtype),
            patchSize: config.patchSize,
            gridHeight: image.gridHeight,
            gridWidth: image.gridWidth)
        let patchEmbedded = patchEmbedding(patches)
        let side = config.gridSide
        let posGrid = posTable.reshaped(side, side, config.hiddenSize)
        let resizedPos = VisionImageResampler.resizeHWC(
            posGrid,
            height: image.gridHeight,
            width: image.gridWidth,
            mode: .bilinear)
        let flatPos = resizedPos.reshaped(image.gridHeight * image.gridWidth, config.hiddenSize).asType(patchEmbedded.dtype)
        return patchEmbedded + flatPos
    }

    func callAsFunction(_ images: [PreparedVisionImage]) -> (hiddenStates: MLXArray, attentionMask: MLXArray?) {
        let sequences = images.map(encodeSingle)
        let lengths = sequences.map { $0.dim(0) }
        let maxLen = lengths.max() ?? 0
        if lengths.allSatisfy({ $0 == maxLen }) {
            return (stacked(sequences, axis: 0), nil)
        }
        var padded: [MLXArray] = []
        padded.reserveCapacity(sequences.count)
        var maskValues: [Int32] = []
        maskValues.reserveCapacity(sequences.count * maxLen)
        for sequence in sequences {
            let length = sequence.dim(0)
            if length < maxLen {
                let pad = zeros([maxLen - length, config.hiddenSize], dtype: sequence.dtype)
                padded.append(concatenated([sequence, pad], axis: 0))
            } else {
                padded.append(sequence)
            }
            maskValues.append(contentsOf: repeatElement(Int32(1), count: length))
            maskValues.append(contentsOf: repeatElement(Int32(0), count: maxLen - length))
        }
        let mask = MLXArray(maskValues, [sequences.count, maxLen])
        return (stacked(padded, axis: 0), mask)
    }
}

final class SigLIP2MAPHead: Module {
    @ParameterInfo(key: "probe") var probe: MLXArray
    @ModuleInfo(key: "attention") var attention: SigLIPAttention
    @ModuleInfo(key: "layernorm") var layerNorm: LayerNorm
    @ModuleInfo(key: "mlp") var mlp: SigLIPMLP

    init(_ config: SigLIP2VisionConfiguration) {
        self._probe.wrappedValue = zeros([1, 1, config.hiddenSize])
        self._attention.wrappedValue = SigLIPAttention(hiddenSize: config.hiddenSize, numAttentionHeads: config.numAttentionHeads)
        self._layerNorm.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        self._mlp.wrappedValue = SigLIPMLP(
            hiddenSize: config.hiddenSize,
            intermediateSize: config.intermediateSize,
            activation: config.activation)
    }

    func callAsFunction(_ hiddenStates: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode = .none) -> MLXArray {
        let batchSize = hiddenStates.dim(0)
        let query = broadcast(probe.asType(hiddenStates.dtype), to: [batchSize, 1, hiddenStates.dim(2)])
        var residual = attention(queries: query, keys: hiddenStates, values: hiddenStates, mask: mask)
        residual = residual + mlp(layerNorm(residual))
        return residual.squeezed(axis: 1)
    }
}

final class SigLIP2VisionTransformer: Module {
    @ModuleInfo(key: "embeddings") var embeddings: SigLIP2VisionEmbeddings
    @ModuleInfo(key: "encoder") var encoder: SigLIPEncoder
    @ModuleInfo(key: "post_layernorm") var postLayerNorm: LayerNorm
    @ModuleInfo(key: "head") var head: SigLIP2MAPHead

    init(_ config: SigLIP2VisionConfiguration) {
        self._embeddings.wrappedValue = SigLIP2VisionEmbeddings(config)
        self._encoder.wrappedValue = SigLIPEncoder(
            numHiddenLayers: config.numHiddenLayers,
            hiddenSize: config.hiddenSize,
            intermediateSize: config.intermediateSize,
            numAttentionHeads: config.numAttentionHeads,
            layerNormEps: config.layerNormEps,
            activation: config.activation)
        self._postLayerNorm.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        self._head.wrappedValue = SigLIP2MAPHead(config)
    }

    func callAsFunction(_ images: [PreparedVisionImage]) -> MLXArray {
        let (hiddenStates, rawMask) = embeddings(images)
        let sdpaMask: MLXFast.ScaledDotProductAttentionMaskMode
        if let rawMask {
            sdpaMask = .array(rawMask.asType(.bool)[0..., .newAxis, .newAxis, 0...])
        } else {
            sdpaMask = .none
        }
        let encoded = encoder(hiddenStates, mask: sdpaMask)
        let normed = postLayerNorm(encoded)
        return head(normed, mask: sdpaMask)
    }
}
