import BasaltCore
import Foundation
import MLX
import MLXNN

public struct UniversalBrainFourierGeometry: Sendable {
    public let nSpatialDims: Int
    public let coordinateScale: Float
    public let minFrequency: Float
    public let maxFrequency: Float
    public let unknownPosition: Bool

    public init(
        nSpatialDims: Int,
        coordinateScale: Float,
        minFrequency: Float,
        maxFrequency: Float,
        unknownPosition: Bool
    ) {
        self.nSpatialDims = nSpatialDims
        self.coordinateScale = coordinateScale
        self.minFrequency = minFrequency
        self.maxFrequency = maxFrequency
        self.unknownPosition = unknownPosition
    }
}

public final class UniversalBrainChannelPositionEmbed: Module {
    public static let invalidValue: Float = -0.1

    public let hiddenDim: Int
    public let nSpatialDims: Int
    public let coordinateScale: Float

    @ParameterInfo(key: "frequencies") public var frequencies: MLXArray
    @ParameterInfo(key: "unknown") public var unknown: MLXArray?

    public init(hidden: Int, geometry: UniversalBrainFourierGeometry) {
        self.hiddenDim = hidden
        self.nSpatialDims = geometry.nSpatialDims
        self.coordinateScale = geometry.coordinateScale
        let nFreq = max(1, (hidden + 2 * geometry.nSpatialDims - 1) / (2 * geometry.nSpatialDims))
        let lo = Foundation.log10(Double(geometry.minFrequency))
        let hi = Foundation.log10(Double(geometry.maxFrequency))
        var freqs: [Float] = []
        freqs.reserveCapacity(nFreq)
        if nFreq == 1 {
            freqs.append(Float(Foundation.pow(10.0, lo)))
        } else {
            let step = (hi - lo) / Double(nFreq - 1)
            for idx in 0 ..< nFreq {
                freqs.append(Float(Foundation.pow(10.0, lo + Double(idx) * step)))
            }
        }
        self._frequencies.wrappedValue = MLXArray(freqs, [nFreq])
        self._unknown.wrappedValue = geometry.unknownPosition ? MLXArray.zeros([hidden], dtype: .float32) : nil
    }

    public func embedding(for coordinates: MLXArray, dtype: DType) -> MLXArray {
        let coords = coordinates.asType(.float32)
        let batch = coords.dim(0)
        let channels = coords.dim(1)
        let invalid = all(coords .== MLXArray(Self.invalidValue), axis: -1)
        let scale = MLXArray(2.0 * Float.pi * coordinateScale)
        let angles = scale * coords.expandedDimensions(axis: -1) * frequencies.asType(.float32)
        var emb = concatenated([sin(angles), cos(angles)], axis: -1).reshaped(batch, channels, -1)
        let currentWidth = emb.dim(-1)
        if currentWidth < hiddenDim {
            let pad = MLXArray.zeros([batch, channels, hiddenDim - currentWidth], dtype: .float32)
            emb = concatenated([emb, pad], axis: -1)
        } else if currentWidth > hiddenDim {
            emb = emb[0..., 0..., ..<hiddenDim]
        }
        emb = MLX.where(invalid.expandedDimensions(axis: -1), MLXArray(Float(0)), emb)
        if let unknown {
            let zeroRows = all(coords .== MLXArray(Float(0)), axis: -1).expandedDimensions(axis: -1)
            emb = MLX.where(zeroRows, unknown.asType(.float32), emb)
        }
        return emb.asType(dtype)
    }
}

public final class UniversalBrainMegSensorEmbed: Module {
    public let nSpatialDims: Int
    public let sensorFeatureCount: Int

    @ModuleInfo(key: "positions") public var positions: UniversalBrainChannelPositionEmbed
    @ModuleInfo(key: "sensor_proj") public var sensorProj: Linear

    public init(
        hidden: Int,
        geometry: UniversalBrainFourierGeometry,
        nDirectionFeatures: Int,
        nCoilClasses: Int
    ) {
        self.nSpatialDims = geometry.nSpatialDims
        self.sensorFeatureCount = nDirectionFeatures + nCoilClasses
        self._positions.wrappedValue = UniversalBrainChannelPositionEmbed(hidden: hidden, geometry: geometry)
        self._sensorProj.wrappedValue = Linear(self.sensorFeatureCount, hidden, bias: false)
    }

    public func embedding(for sensorFeatures: MLXArray, dtype: DType) -> MLXArray {
        let coords = sensorFeatures[0..., 0..., ..<nSpatialDims]
        let posEmb = positions.embedding(for: coords, dtype: dtype)
        let invalid = all(sensorFeatures.asType(.float32) .== MLXArray(UniversalBrainChannelPositionEmbed.invalidValue), axis: -1)
        let extra = sensorFeatures[0..., 0..., nSpatialDims ..< (nSpatialDims + sensorFeatureCount)].asType(sensorProj.weight.dtype)
        let projEmb = MLX.where(invalid.expandedDimensions(axis: -1), MLXArray(Float(0), dtype: dtype), sensorProj(extra).asType(dtype))
        return posEmb + projEmb
    }
}

public final class UniversalBrainChannelFeatureEmbed: Module {
    public let nSpatialDims: Int

    @ModuleInfo(key: "positions") public var positions: UniversalBrainChannelPositionEmbed
    @ModuleInfo(key: "region_embed") public var regionEmbed: Embedding
    @ModuleInfo(key: "type_embed") public var typeEmbed: Embedding

    public init(
        hidden: Int,
        geometry: UniversalBrainFourierGeometry,
        nRegions: Int,
        nChannelTypes: Int
    ) {
        self.nSpatialDims = geometry.nSpatialDims
        self._positions.wrappedValue = UniversalBrainChannelPositionEmbed(hidden: hidden, geometry: geometry)
        self._regionEmbed.wrappedValue = Embedding(embeddingCount: nRegions + 1, dimensions: hidden)
        self._typeEmbed.wrappedValue = Embedding(embeddingCount: nChannelTypes + 1, dimensions: hidden)
    }

    public func embedding(for features: MLXArray, dtype: DType) -> MLXArray {
        let f32 = features.asType(.float32)
        let invalidVal = MLXArray(UniversalBrainChannelPositionEmbed.invalidValue)
        let channels = any(f32 .!= invalidVal, axis: -1)
        var pos = f32[0..., 0..., ..<nSpatialDims]
        if positions.unknown != nil {
            let located = any(pos .!= invalidVal, axis: -1) .&& any(pos .!= MLXArray(Float(0)), axis: -1)
            let fillUnknown = (channels .&& (.!located)).expandedDimensions(axis: -1)
            pos = MLX.where(fillUnknown, MLXArray(Float(0)), pos)
        }
        let posEmb = positions.embedding(for: pos, dtype: dtype)
        let regionIds = f32[0..., 0..., nSpatialDims ..< (nSpatialDims + 2)]
        let typeIds = f32[0..., 0..., (nSpatialDims + 2) ..< (nSpatialDims + 3)]
        let regEmb = idsEmbedding(regionEmbed, rawIds: regionIds, dtype: dtype)
        let typEmb = idsEmbedding(typeEmbed, rawIds: typeIds, dtype: dtype)
        return posEmb + regEmb + typEmb
    }

    private func idsEmbedding(_ embed: Embedding, rawIds: MLXArray, dtype: DType) -> MLXArray {
        let unknownIdx = embed.weight.dim(0) - 1
        let known = rawIds .!= MLXArray(UniversalBrainChannelPositionEmbed.invalidValue)
        let ids = MLX.where(known, rawIds.asType(.int32), MLXArray(Int32(unknownIdx)))
        let anyKnown = any(known, axis: -1, keepDims: true)
        var weights = known.asType(.float32)
        let firstCol = weights[0..., 0..., 0 ..< 1] + MLX.where(anyKnown, MLXArray(Float(0)), MLXArray(Float(1)))
        if weights.dim(-1) > 1 {
            weights = concatenated([firstCol, weights[0..., 0..., 1...]], axis: -1)
        } else {
            weights = firstCol
        }
        weights = weights / sum(weights, axis: -1, keepDims: true)
        let gathered = embed(ids).asType(.float32) * weights.expandedDimensions(axis: -1)
        return sum(gathered, axis: -2).asType(dtype)
    }
}

public final class UniversalBrainTimeInSecondsEmbed: Module {
    public let hiddenDim: Int
    public let tokenFrequencyHz: Float
    public let startSeconds: Float
    public let tokenOffsetSeconds: Float

    @ParameterInfo(key: "omega") public var omega: MLXArray

    public init(
        hidden: Int,
        spec: UniversalBrainTimePosEmbedSpec,
        sampleRateHz: Float,
        patchSize: Int
    ) {
        self.hiddenDim = hidden
        self.tokenFrequencyHz = spec.tokenFrequencyHz(sampleRateHz: sampleRateHz, patchSize: patchSize)
        self.startSeconds = spec.startSeconds
        self.tokenOffsetSeconds = spec.tokenOffsetSeconds(sampleRateHz: sampleRateHz, patchSize: patchSize)
        let half = hidden / 2
        var w: [Float] = []
        w.reserveCapacity(half)
        let denom = Double(hidden) / 2.0
        for idx in 0 ..< half {
            let val = (1.0 / Foundation.pow(Double(spec.base), Double(idx) / denom)) * 2.0 * Double.pi * Double(spec.maxFrequency)
            w.append(Float(val))
        }
        self._omega.wrappedValue = MLXArray(w, [half])
    }

    public func embedding(timeSteps: Int, dtype: DType) -> MLXArray {
        let coords = MLXArray(0 ..< timeSteps).asType(.float32) / tokenFrequencyHz + startSeconds + tokenOffsetSeconds
        let angles = coords.expandedDimensions(axis: -1) * omega.asType(.float32).expandedDimensions(axis: 0)
        return concatenated([sin(angles), cos(angles)], axis: -1).asType(dtype)
    }
}
