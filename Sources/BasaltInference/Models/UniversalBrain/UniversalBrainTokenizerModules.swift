import BasaltCore
import Foundation
import MLX
import MLXNN

private func greatestCommonDivisor(_ a: Int, _ b: Int) -> Int {
    var x = abs(a)
    var y = abs(b)
    while y != 0 {
        let rem = x % y
        x = y
        y = rem
    }
    return max(1, x)
}

public final class UniversalBrainConvStackPatchCnn: Module {
    public let patchSize: Int
    public let outputDim: Int
    @ModuleInfo(key: "layers") public var layers: [Module]
    @ModuleInfo(key: "proj") public var proj: Module

    public init(patchSize: Int, outputDim: Int, inputProj: UniversalBrainInputProjectionSpec) {
        self.patchSize = patchSize
        self.outputDim = outputDim
        guard case .convStack(let channels, let kernelSizes, let strides, let paddings, let groups) = inputProj else {
            self._layers.wrappedValue = []
            self._proj.wrappedValue = Identity()
            return
        }
        var built: [Module] = []
        var inWidth = 1
        var length = patchSize
        for idx in channels.indices {
            let outWidth = channels[idx]
            let kernel = kernelSizes[idx]
            let stride = strides[idx]
            let padding = paddings[idx]
            built.append(Conv1d(
                inputChannels: inWidth,
                outputChannels: outWidth,
                kernelSize: kernel,
                stride: stride,
                padding: padding,
                bias: true
            ))
            built.append(GroupNorm(
                groupCount: greatestCommonDivisor(groups, outWidth),
                dimensions: outWidth,
                eps: 1e-5,
                affine: true,
                pytorchCompatible: true
            ))
            built.append(GELU())
            inWidth = outWidth
            length = (length + 2 * padding - kernel) / stride + 1
        }
        self._layers.wrappedValue = built
        let flat = inWidth * max(1, length)
        self._proj.wrappedValue = flat == outputDim ? Identity() : Linear(flat, outputDim, bias: true)
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let lead = x.shape.dropLast()
        let n = lead.reduce(1, *)
        var h = x.reshaped(n, x.dim(-1), 1)
        for layer in layers {
            if let conv = layer as? Conv1d {
                h = conv(h)
            } else if let norm = layer as? GroupNorm {
                h = norm(h)
            } else if let act = layer as? GELU {
                h = act(h)
            }
        }
        let flat = h.transposed(0, 2, 1).reshaped(n, -1)
        let projected: MLXArray = if let linear = proj as? Linear {
            linear(flat)
        } else {
            flat
        }
        return projected.reshaped(Array(lead) + [projected.dim(-1)])
    }
}

public final class UniversalBrainPatchLayers: Module {
    public let numPatches: Int
    @ParameterInfo(key: "weight") public var weight: MLXArray
    @ParameterInfo(key: "bias") public var bias: MLXArray?
    @ModuleInfo(key: "down") public var down: Linear?
    @ModuleInfo(key: "up") public var up: Linear?

    public init(
        numPatches: Int,
        inFeatures: Int,
        outFeatures: Int,
        rank: Int?,
        sharedStage: String,
        bias: Bool
    ) {
        self.numPatches = numPatches
        var effectiveIn = inFeatures
        var effectiveOut = outFeatures
        if let rank, sharedStage == "first" {
            self._down.wrappedValue = Linear(inFeatures, rank, bias: false)
            self._up.wrappedValue = nil
            effectiveIn = rank
        } else if let rank {
            self._down.wrappedValue = nil
            self._up.wrappedValue = Linear(rank, outFeatures, bias: false)
            effectiveOut = rank
        } else {
            self._down.wrappedValue = nil
            self._up.wrappedValue = nil
        }
        let scale = 1.0 / Float(max(1, effectiveIn)).squareRoot()
        self._weight.wrappedValue = MLXRandom.normal([numPatches, effectiveIn, effectiveOut], dtype: .float32) * scale
        self._bias.wrappedValue = bias ? MLXArray.zeros([numPatches, effectiveOut], dtype: .float32) : nil
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = x
        if let down {
            h = down(h)
        }
        let batch = h.dim(0)
        let patches = h.dim(1)
        let timeSteps = h.dim(2)
        let inWidth = h.dim(3)
        let outWidth = weight.dim(2)
        let grouped = h.transposed(1, 0, 2, 3).reshaped(patches, batch * timeSteps, inWidth)
        var out = matmul(grouped, weight.asType(grouped.dtype))
            .reshaped(patches, batch, timeSteps, outWidth)
            .transposed(1, 0, 2, 3)
        if let bias {
            out = out + bias.asType(out.dtype).reshaped(1, patches, 1, outWidth)
        }
        if let up {
            out = up(out)
        }
        return out
    }
}

public final class UniversalBrainInputProjWrapper: Module {
    @ModuleInfo(key: "module") public var module: Module

    public init(spec: UniversalBrainTokenizerSpec, encoderDim: Int) {
        switch spec.inputProj {
        case .convStack:
            self._module.wrappedValue = UniversalBrainConvStackPatchCnn(
                patchSize: spec.patchSize,
                outputDim: encoderDim,
                inputProj: spec.inputProj
            )
        case .patchLayers(let numPatches, let inFeatures, let rank, let sharedStage, let bias):
            self._module.wrappedValue = UniversalBrainPatchLayers(
                numPatches: numPatches,
                inFeatures: inFeatures,
                outFeatures: encoderDim,
                rank: rank,
                sharedStage: sharedStage,
                bias: bias
            )
        case .mlp(let inFeatures, _, let bias):
            self._module.wrappedValue = Linear(inFeatures, encoderDim, bias: bias)
        }
    }

    public func project(_ x: MLXArray) -> MLXArray {
        if let conv = module as? UniversalBrainConvStackPatchCnn {
            return conv(x)
        }
        if let patchLayers = module as? UniversalBrainPatchLayers {
            return patchLayers(x)
        }
        if let linear = module as? Linear {
            return linear(x)
        }
        return x
    }
}

public final class UniversalBrainPosEmbedPair: Module {
    @ModuleInfo(key: "space") public var space: Module
    @ModuleInfo(key: "time") public var time: UniversalBrainTimeInSecondsEmbed

    public init(spec: UniversalBrainTokenizerSpec, encoderDim: Int) {
        self._space.wrappedValue = Self.makeSpaceModule(spec.spacePosEmbed, hidden: encoderDim)
        self._time.wrappedValue = UniversalBrainTimeInSecondsEmbed(
            hidden: encoderDim,
            spec: spec.timePosEmbed,
            sampleRateHz: spec.sampleRateHz,
            patchSize: spec.patchSize
        )
    }

    private static func makeSpaceModule(_ space: UniversalBrainSpacePosEmbedSpec, hidden: Int) -> Module {
        switch space {
        case .channelPosition(let dims, let scale, let minF, let maxF, let unk):
            let geom = UniversalBrainFourierGeometry(
                nSpatialDims: dims, coordinateScale: scale, minFrequency: minF, maxFrequency: maxF, unknownPosition: unk)
            return UniversalBrainChannelPositionEmbed(hidden: hidden, geometry: geom)
        case .megSensor(let dims, let dirs, let coils, let scale, let minF, let maxF, let unk, _):
            let geom = UniversalBrainFourierGeometry(
                nSpatialDims: dims, coordinateScale: scale, minFrequency: minF, maxFrequency: maxF, unknownPosition: unk)
            return UniversalBrainMegSensorEmbed(hidden: hidden, geometry: geom, nDirectionFeatures: dirs, nCoilClasses: coils)
        case .channelFeature(let dims, let regions, let types, let scale, let minF, let maxF, let unk):
            let geom = UniversalBrainFourierGeometry(
                nSpatialDims: dims, coordinateScale: scale, minFrequency: minF, maxFrequency: maxF, unknownPosition: unk)
            return UniversalBrainChannelFeatureEmbed(hidden: hidden, geometry: geom, nRegions: regions, nChannelTypes: types)
        }
    }

    public func spaceEmbedding(positions: MLXArray, dtype: DType) -> MLXArray {
        if let channelPos = space as? UniversalBrainChannelPositionEmbed {
            return channelPos.embedding(for: positions, dtype: dtype)
        }
        if let megPos = space as? UniversalBrainMegSensorEmbed {
            return megPos.embedding(for: positions, dtype: dtype)
        }
        if let featPos = space as? UniversalBrainChannelFeatureEmbed {
            return featPos.embedding(for: positions, dtype: dtype)
        }
        return MLXArray.zeros([positions.dim(0), positions.dim(1), 1], dtype: dtype)
    }
}

public final class UniversalBrainModalityTokenizer: Module {
    public let spec: UniversalBrainTokenizerSpec
    public let encoderDim: Int

    @ParameterInfo(key: "encoder_modality_embed") public var encoderModalityEmbed: MLXArray?
    @ModuleInfo(key: "encoder_pos_embeds") public var encoderPosEmbeds: UniversalBrainPosEmbedPair
    @ModuleInfo(key: "input_proj") public var inputProj: UniversalBrainInputProjWrapper

    public init(spec: UniversalBrainTokenizerSpec, encoderDim: Int, modalityEmbedding: Bool) {
        self.spec = spec
        self.encoderDim = encoderDim
        self._encoderModalityEmbed.wrappedValue = modalityEmbedding ? MLXArray.zeros([encoderDim], dtype: .float32) : nil
        self._encoderPosEmbeds.wrappedValue = UniversalBrainPosEmbedPair(spec: spec, encoderDim: encoderDim)
        self._inputProj.wrappedValue = UniversalBrainInputProjWrapper(spec: spec, encoderDim: encoderDim)
    }

    public func encodePatches(
        _ patches: MLXArray,
        positions: MLXArray?
    ) -> MLXArray {
        let targetDType = encoderModalityEmbed?.dtype ?? patches.dtype
        var tokens = inputProj.project(patches.asType(targetDType))
        let batch = tokens.dim(0)
        let spatial = tokens.dim(1)
        let timeSteps = tokens.dim(2)
        let resolvedPositions = positions ?? defaultPositions(batch: batch, spatial: spatial)
        let spaceEmb = encoderPosEmbeds.spaceEmbedding(positions: resolvedPositions, dtype: tokens.dtype)
            .expandedDimensions(axis: 2)
        let timeEmb = encoderPosEmbeds.time.embedding(timeSteps: timeSteps, dtype: tokens.dtype)
            .reshaped(1, 1, timeSteps, encoderDim)
        tokens = tokens + spaceEmb + timeEmb
        if let encoderModalityEmbed {
            tokens = tokens + encoderModalityEmbed.asType(tokens.dtype).reshaped(1, 1, 1, encoderDim)
        }
        return tokens.reshaped(batch, spatial * timeSteps, encoderDim)
    }

    private func defaultPositions(batch: Int, spatial: Int) -> MLXArray {
        let cols: Int = switch spec.spacePosEmbed {
        case .channelPosition(let dims, _, _, _, _): dims
        case .megSensor(let dims, let dirs, let coils, _, _, _, _, _): dims + dirs + coils
        case .channelFeature(let dims, _, _, _, _, _, _): dims + 3
        }
        return MLXArray.zeros([batch, spatial, cols], dtype: .float32)
    }
}
