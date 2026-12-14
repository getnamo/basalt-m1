import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

public typealias VisionEncoder = GraniteDoclingVisionEncoder

public struct GraniteDoclingVisionOutput {
    public let finalStates: MLXArray
    public let intermediateStates: [Int: MLXArray]
}

final class GraniteDoclingVisionEmbeddings: Module {
    @ModuleInfo(key: "patch_embedding") var patchEmbedding: Conv2d
    @ModuleInfo(key: "position_embedding") var positionEmbedding: Embedding
    let side: Int

    init(_ config: GraniteDoclingVisionConfiguration) {
        self.side = config.globalPatchesPerSide
        self._patchEmbedding.wrappedValue = Conv2d(
            inputChannels: config.numChannels,
            outputChannels: config.hiddenSize,
            kernelSize: .init(config.patchSize),
            stride: .init(config.patchSize)
        )
        self._positionEmbedding.wrappedValue = Embedding(
            embeddingCount: side * side,
            dimensions: config.hiddenSize
        )
    }

    func callAsFunction(_ pixels: MLXArray) -> MLXArray {
        let embedded = patchEmbedding(pixels)
        let (batch, gridH, gridW) = (embedded.dim(0), embedded.dim(1), embedded.dim(2))
        let flat = embedded.reshaped(batch, gridH * gridW, -1)
        if gridH == side, gridW == side {
            let pos = positionEmbedding(MLXArray(0 ..< (side * side))).reshaped(1, side * side, -1)
            return flat + pos
        }
        let table = positionEmbedding(MLXArray(0 ..< (side * side))).reshaped(side, side, -1)
        let interp = Self.bilinear(table, height: gridH, width: gridW).asType(table.dtype).reshaped(1, gridH * gridW, -1)
        return flat + interp
    }

    private static func bilinear(_ grid: MLXArray, height: Int, width: Int) -> MLXArray {
        func axis(_ size: Int, _ input: Int) -> (low: MLXArray, high: MLXArray, weight: MLXArray) {
            let positions = size == 1
                ? MLXArray([Float(0)])
                : (MLXArray(0 ..< size).asType(.float32) + 0.5) * Float(input) / Float(size) - 0.5
            let low = clip(floor(positions).asType(.int32), min: 0, max: input - 1)
            let high = clip(floor(positions).asType(.int32) + 1, min: 0, max: input - 1)
            return (low, high, positions - low.asType(.float32))
        }
        let (rows, cols) = (axis(height, grid.dim(0)), axis(width, grid.dim(1)))
        let flat = grid.reshaped(-1, grid.dim(-1))
        func gather(_ r: MLXArray, _ c: MLXArray) -> MLXArray {
            flat.take((r.reshaped(-1, 1) * grid.dim(1) + c.reshaped(1, -1)).flattened(), axis: 0).reshaped(height, width, -1)
        }
        let rw = rows.weight.reshaped(height, 1, 1)
        let cw = cols.weight.reshaped(1, width, 1)
        return (1 - rw) * (1 - cw) * gather(rows.low, cols.low)
            + (1 - rw) * cw * gather(rows.low, cols.high)
            + rw * (1 - cw) * gather(rows.high, cols.low)
            + rw * cw * gather(rows.high, cols.high)
    }
}

final class GraniteDoclingVisionAttention: Module {
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "out_proj") var outProj: Linear

    let heads: Int
    let headDim: Int
    let scale: Float

    init(_ config: GraniteDoclingVisionConfiguration) {
        self.heads = config.numAttentionHeads
        self.headDim = config.headDim
        self.scale = pow(Float(config.headDim), -0.5)
        self._qProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: true)
        self._kProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: true)
        self._vProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: true)
        self._outProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: true)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (b, l, d) = (x.dim(0), x.dim(1), x.dim(2))
        let q = qProj(x).reshaped(b, l, heads, headDim).transposed(0, 2, 1, 3)
        let k = kProj(x).reshaped(b, l, heads, headDim).transposed(0, 2, 1, 3)
        let v = vProj(x).reshaped(b, l, heads, headDim).transposed(0, 2, 1, 3)
        let attended = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: .none)
        return outProj(attended.transposed(0, 2, 1, 3).reshaped(b, l, d))
    }
}

final class GraniteDoclingVisionMLP: Module, UnaryLayer {
    @ModuleInfo var fc1: Linear
    @ModuleInfo var fc2: Linear

    init(_ config: GraniteDoclingVisionConfiguration) {
        self._fc1.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: true)
        self._fc2.wrappedValue = Linear(config.intermediateSize, config.hiddenSize, bias: true)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        fc2(geluApproximate(fc1(x)))
    }
}

final class GraniteDoclingVisionLayer: Module {
    @ModuleInfo(key: "layer_norm1") var layerNorm1: LayerNorm
    @ModuleInfo(key: "self_attn") var selfAttn: GraniteDoclingVisionAttention
    @ModuleInfo(key: "layer_norm2") var layerNorm2: LayerNorm
    @ModuleInfo var mlp: GraniteDoclingVisionMLP

    init(_ config: GraniteDoclingVisionConfiguration) {
        self._layerNorm1.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        self._selfAttn.wrappedValue = GraniteDoclingVisionAttention(config)
        self._layerNorm2.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        self._mlp.wrappedValue = GraniteDoclingVisionMLP(config)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h = x + selfAttn(layerNorm1(x))
        return h + mlp(layerNorm2(h))
    }
}

public final class GraniteDoclingVisionEncoder: Module {
    @ModuleInfo var embeddings: GraniteDoclingVisionEmbeddings
    @ModuleInfo var layers: [GraniteDoclingVisionLayer]
    @ModuleInfo(key: "post_layernorm") var postLayernorm: LayerNorm

    public init(_ config: GraniteDoclingVisionConfiguration) {
        self._embeddings.wrappedValue = GraniteDoclingVisionEmbeddings(config)
        self._layers.wrappedValue = (0 ..< config.numHiddenLayers).map { _ in GraniteDoclingVisionLayer(config) }
        self._postLayernorm.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
    }

    public func callAsFunction(_ pixelValues: MLXArray, tapLayers: Set<Int> = []) -> GraniteDoclingVisionOutput {
        let pixels4D = pixelValues.ndim == 5
            ? pixelValues.reshaped(-1, pixelValues.dim(2), pixelValues.dim(3), pixelValues.dim(4))
            : pixelValues
        let targetDType = embeddings.patchEmbedding.weight.dtype
        var h = embeddings(pixels4D.asType(targetDType)).asType(targetDType)
        var tapped: [Int: MLXArray] = [:]
        for (idx, layer) in layers.enumerated() {
            h = layer(h)
            if tapLayers.contains(idx) {
                tapped[idx] = h
            }
        }
        return GraniteDoclingVisionOutput(finalStates: postLayernorm(h), intermediateStates: tapped)
    }
}

final class GraniteDoclingModalityProjection: Module, UnaryLayer {
    @ModuleInfo var proj: Linear

    init(inputDim: Int, outputDim: Int) {
        self._proj.wrappedValue = Linear(inputDim, outputDim, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        proj(x)
    }
}

final class GraniteDoclingDeepStackMerger: Module, UnaryLayer {
    @ModuleInfo(key: "layer_norm") var layerNorm: LayerNorm
    @ModuleInfo(key: "linear_1") var linear1: Linear
    @ModuleInfo(key: "linear_2") var linear2: Linear

    init(visionHiddenSize: Int, outHiddenSize: Int, scaleFactor: Int) {
        let mergedDim = visionHiddenSize * scaleFactor * scaleFactor
        self._layerNorm.wrappedValue = LayerNorm(dimensions: mergedDim)
        self._linear1.wrappedValue = Linear(mergedDim, outHiddenSize, bias: true)
        self._linear2.wrappedValue = Linear(outHiddenSize, outHiddenSize, bias: true)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        linear2(gelu(linear1(layerNorm(x))))
    }
}

private struct SinusoidalPositionBuffer {
    let values: MLXArray
}

final class GraniteDoclingConnectorPath: Module {
    let scaleFactor: Int
    let outHiddenSize: Int
    let cachedGridSize: Int
    private let cachedPosEmbed: SinusoidalPositionBuffer
    @ModuleInfo var projection: Linear
    @ModuleInfo(key: "deepstack_mergers") var deepstackMergers: [GraniteDoclingDeepStackMerger]

    init(config: GraniteDoclingConfiguration, scaleFactor: Int) {
        let textHiddenSize = config.textConfig.hiddenSize
        let gridSize = config.visionConfig.globalPatchesPerSide / max(1, scaleFactor)
        self.scaleFactor = scaleFactor
        self.outHiddenSize = textHiddenSize
        self.cachedGridSize = gridSize
        self.cachedPosEmbed = SinusoidalPositionBuffer(
            values: Self.build2DSinusoidalPositionEmbedding(gridSize: gridSize, embedDim: textHiddenSize)
        )
        let inputDim = config.visionConfig.hiddenSize * scaleFactor * scaleFactor
        self._projection.wrappedValue = Linear(inputDim, textHiddenSize, bias: false)
        self._deepstackMergers.wrappedValue = config.visionConfig.deepstackVisualIndexes.map { _ in
            GraniteDoclingDeepStackMerger(
                visionHiddenSize: config.visionConfig.hiddenSize,
                outHiddenSize: textHiddenSize,
                scaleFactor: scaleFactor
            )
        }
    }

    static func build2DSinusoidalPositionEmbedding(
        gridSize: Int,
        embedDim: Int,
        temperature: Float = 10_000.0
    ) -> MLXArray {
        let posDim = embedDim / 4
        guard posDim > 0, gridSize > 0 else {
            return MLXArray.zeros([max(1, gridSize * gridSize), embedDim], dtype: .float32)
        }
        let exponent = MLXArray(0 ..< posDim).asType(.float32) / Float(posDim)
        let omega = 1.0 / pow(MLXArray(temperature), exponent)
        let coords = MLXArray(0 ..< gridSize).asType(.float32)
        let gridH = broadcast(coords.reshaped(gridSize, 1), to: [gridSize, gridSize]).flattened()
        let gridW = broadcast(coords.reshaped(1, gridSize), to: [gridSize, gridSize]).flattened()
        let embH = gridH.expandedDimensions(axis: 1) * omega.expandedDimensions(axis: 0)
        let embW = gridW.expandedDimensions(axis: 1) * omega.expandedDimensions(axis: 0)
        return concatenated([sin(embW), cos(embW), sin(embH), cos(embH)], axis: 1)
    }

    func callAsFunction(
        _ hiddenStates: MLXArray,
        deepstackStates: [MLXArray]
    ) -> (features: MLXArray, deepstackFeatures: [MLXArray]) {
        let shuffled = GraniteDoclingConnector.pixelShuffle(hiddenStates, scaleFactor: scaleFactor)
        var projected = projection(shuffled)
        let gridSide = Int(Double(projected.dim(1)).squareRoot())
        let pos = gridSide == cachedGridSize
            ? cachedPosEmbed.values
            : Self.build2DSinusoidalPositionEmbedding(gridSize: gridSide, embedDim: outHiddenSize)
        projected = projected + pos.expandedDimensions(axis: 0).asType(projected.dtype)
        var merged: [MLXArray] = []
        merged.reserveCapacity(deepstackMergers.count)
        for (merger, deepstackHidden) in zip(deepstackMergers, deepstackStates) {
            let dsShuffled = GraniteDoclingConnector.pixelShuffle(deepstackHidden, scaleFactor: scaleFactor)
            let out = merger(dsShuffled)
            merged.append(out.reshaped(-1, out.dim(-1)))
        }
        return (projected, merged)
    }
}

final class GraniteDoclingDensityRouter: Module {
    @ModuleInfo var att: Linear
    @ModuleInfo var norm: LayerNorm
    @ModuleInfo var fc1: Linear
    @ModuleInfo var fc2: Linear

    init(visionHiddenSize: Int, routerHiddenSize: Int) {
        self._att.wrappedValue = Linear(visionHiddenSize, 1)
        self._norm.wrappedValue = LayerNorm(dimensions: visionHiddenSize)
        self._fc1.wrappedValue = Linear(visionHiddenSize, routerHiddenSize)
        self._fc2.wrappedValue = Linear(routerHiddenSize, 1)
    }

    func callAsFunction(_ imageHiddenStates: MLXArray) -> MLXArray {
        let weights = softmax(att(imageHiddenStates), axis: 1)
        let tileFeatures = (imageHiddenStates * weights).sum(axis: 1)
        let sampleFeature = tileFeatures.mean(axis: 0, keepDims: true)
        return fc2(gelu(fc1(norm(sampleFeature)))).squeezed(axis: -1)
    }
}

public final class GraniteDoclingConnector: Module {
    let scaleFactor: Int
    let usesDeepStack: Bool
    @ModuleInfo(key: "modality_projection") var modalityProjection: GraniteDoclingModalityProjection?
    @ModuleInfo(key: "ln_in") var lnIn: LayerNorm?
    @ModuleInfo var coarse: GraniteDoclingConnectorPath?
    @ModuleInfo var fine: GraniteDoclingConnectorPath?
    @ModuleInfo(key: "ln_mid") var lnMid: LayerNorm?
    @ModuleInfo(key: "mlp_fc2") var mlpFc2: Linear?
    @ModuleInfo(key: "ln_out") var lnOut: LayerNorm?

    public init(_ config: GraniteDoclingConfiguration) {
        self.scaleFactor = config.scaleFactor
        self.usesDeepStack = config.usesDeepStackConnector
        if usesDeepStack {
            self._lnIn.wrappedValue = LayerNorm(dimensions: config.visionConfig.hiddenSize)
            self._coarse.wrappedValue = GraniteDoclingConnectorPath(config: config, scaleFactor: config.scaleFactor)
            if config.visionConfig.useFineRoute {
                self._fine.wrappedValue = GraniteDoclingConnectorPath(config: config, scaleFactor: config.scaleFactor / 2)
            }
            self._lnMid.wrappedValue = LayerNorm(dimensions: config.textConfig.hiddenSize)
            self._mlpFc2.wrappedValue = Linear(config.textConfig.hiddenSize, config.textConfig.hiddenSize, bias: false)
            self._lnOut.wrappedValue = LayerNorm(dimensions: config.textConfig.hiddenSize)
        } else {
            let inputDim = config.visionConfig.hiddenSize * config.scaleFactor * config.scaleFactor
            self._modalityProjection.wrappedValue = GraniteDoclingModalityProjection(
                inputDim: inputDim,
                outputDim: config.textConfig.hiddenSize
            )
        }
    }

    public static func pixelShuffle(_ x: MLXArray, scaleFactor: Int) -> MLXArray {
        guard scaleFactor > 1 else { return x }
        let (batch, seq, dim) = (x.dim(0), x.dim(1), x.dim(2))
        let side = Int(Double(seq).squareRoot())
        let outSide = side / scaleFactor
        return x.reshaped(batch, outSide, scaleFactor, outSide, scaleFactor, dim)
            .transposed(0, 1, 3, 2, 4, 5)
            .reshaped(batch, outSide * outSide, dim * scaleFactor * scaleFactor)
    }

    public func callAsFunction(_ hiddenStates: MLXArray) -> MLXArray {
        if usesDeepStack {
            return project(hiddenStates, deepstackStates: [], fine: false).features
        }
        return modalityProjection!(Self.pixelShuffle(hiddenStates, scaleFactor: scaleFactor))
    }

    public func project(
        _ hiddenStates: MLXArray,
        deepstackStates: [MLXArray],
        fine: Bool = false
    ) -> (features: MLXArray, deepstackFeatures: [MLXArray]) {
        guard usesDeepStack, let lnIn, let lnMid, let mlpFc2, let lnOut else {
            return (modalityProjection!(Self.pixelShuffle(hiddenStates, scaleFactor: scaleFactor)), [])
        }
        let path = (fine ? self.fine : nil) ?? coarse!
        let (projected, deepstack) = path(lnIn(hiddenStates), deepstackStates: deepstackStates)
        let activated = gelu(lnMid(projected))
        let features = lnOut(mlpFc2(activated))
        return (features.reshaped(-1, features.dim(-1)), deepstack)
    }
}

final class GraniteDoclingFusionProjector: Module {
    let visionLayer: Int
    let decoderLayer: Int
    let scaleFactor: Int
    @ModuleInfo var norm: LayerNorm
    @ModuleInfo var proj: Linear

    init(visionLayer: Int, decoderLayer: Int, config: GraniteDoclingConfiguration) {
        self.visionLayer = visionLayer
        self.decoderLayer = decoderLayer
        self.scaleFactor = config.scaleFactor
        let inputDim = config.visionConfig.hiddenSize * config.scaleFactor * config.scaleFactor
        self._norm.wrappedValue = LayerNorm(dimensions: inputDim, eps: config.visionConfig.layerNormEps)
        self._proj.wrappedValue = Linear(inputDim, config.textConfig.hiddenSize, bias: false)
    }

    func callAsFunction(_ intermediateState: MLXArray) -> MLXArray {
        let shuffled = GraniteDoclingConnector.pixelShuffle(intermediateState, scaleFactor: scaleFactor)
        return proj(norm(shuffled)).reshaped(-1, proj.weight.dim(0))
    }
}

public final class GraniteDoclingCrossLayerFusion: Module {
    @ModuleInfo var projectors: [GraniteDoclingFusionProjector]
    public let tapLayers: Set<Int>

    public init(_ config: GraniteDoclingConfiguration) {
        let sortedPairs = config.intermediateFusionLayers.sorted {
            $0.value != $1.value ? $0.value < $1.value : $0.key < $1.key
        }
        self._projectors.wrappedValue = sortedPairs.map { visionLayer, decoderLayer in
            GraniteDoclingFusionProjector(visionLayer: visionLayer, decoderLayer: decoderLayer, config: config)
        }
        self.tapLayers = Set(sortedPairs.map(\.key))
    }

    public func project(intermediateStates: [Int: MLXArray], dtype: DType) -> [Int: MLXArray] {
        var projected: [Int: MLXArray] = [:]
        for projector in projectors {
            guard let state = intermediateStates[projector.visionLayer] else { continue }
            let features = projector(state).asType(dtype)
            if let existing = projected[projector.decoderLayer] {
                projected[projector.decoderLayer] = existing + features
            } else {
                projected[projector.decoderLayer] = features
            }
        }
        return projected
    }

    public static func apply(hidden: MLXArray, visualFeatures: MLXArray, imageMask: MLXArray) -> MLXArray {
        let index = maximum(cumsum(imageMask.asType(.int32), axis: -1) - 1, 0)
        let aligned = visualFeatures.take(index, axis: 0).asType(hidden.dtype)
        return which(imageMask[.ellipsis, .newAxis], hidden + aligned, hidden)
    }
}
