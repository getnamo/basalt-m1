import BasaltCore
import Foundation
import MLX
import MLXNN

public final class ThetaConditionEmbedder: Module {
    public let inputDim: Int
    @ModuleInfo(key: "bottleneck") public var bottleneck: [Module]

    public init(inputDim: Int, conditionDim: Int) {
        self.inputDim = inputDim
        self._bottleneck.wrappedValue = [
            Linear(inputDim, conditionDim, bias: true),
            SiLU(),
            Linear(conditionDim, conditionDim, bias: true),
            LayerNorm(dimensions: conditionDim, eps: 1e-5, affine: true, bias: true),
        ]
    }

    public func callAsFunction(_ signal: MLXArray) -> MLXArray {
        var h = signal
        for layer in bottleneck {
            if let lin = layer as? Linear {
                h = lin(h)
            } else if let act = layer as? SiLU {
                h = act(h)
            } else if let norm = layer as? LayerNorm {
                h = norm(h)
            }
        }
        return h
    }
}

public final class ThetaNullVectors: Module {
    @ParameterInfo(key: "description") public var description: MLXArray

    public init(descriptionDim: Int) {
        self._description.wrappedValue = MLXArray.zeros([descriptionDim], dtype: .float32)
    }
}

public final class ThetaLearnedNullSignals: Module {
    @ModuleInfo(key: "nulls") public var nulls: ThetaNullVectors

    public init(descriptionDim: Int) {
        self._nulls.wrappedValue = ThetaNullVectors(descriptionDim: descriptionDim)
    }

    public func applyDescription(_ signal: MLXArray) -> MLXArray {
        let zeroMask = signal .== MLXArray(Float(0), dtype: signal.dtype)
        let axes = Array(1 ..< signal.ndim)
        let rowIsZero = all(zeroMask, axes: axes)
        let targetShape = [signal.dim(0)] + Array(repeating: 1, count: max(0, signal.ndim - 1))
        let mask = rowIsZero.reshaped(targetShape)
        let nullBroadcast = nulls.description.asType(signal.dtype)
        return MLX.where(mask, nullBroadcast, signal)
    }
}

public final class ThetaPositionConcatSignals: Module {
    @ModuleInfo(key: "lape") public var lape: Linear

    public init(signalDim: Int, dModel: Int) {
        self._lape.wrappedValue = Linear(signalDim, dModel, bias: true)
    }
}

public final class ThetaAdaLNSignals: Module {
    @ModuleInfo(key: "description") public var description: ThetaConditionEmbedder

    public init(signalDim: Int, conditionDim: Int) {
        self._description.wrappedValue = ThetaConditionEmbedder(inputDim: signalDim, conditionDim: conditionDim)
    }
}

public final class ThetaEncoderSignalLocation: Module {
    @ModuleInfo(key: "position_encoding_concat") public var positionEncodingConcat: ThetaPositionConcatSignals

    public init(lapeDim: Int, dModel: Int) {
        self._positionEncodingConcat.wrappedValue = ThetaPositionConcatSignals(signalDim: lapeDim, dModel: dModel)
    }
}

public final class ThetaDecoderSignalLocation: Module {
    @ModuleInfo(key: "position_encoding_concat") public var positionEncodingConcat: ThetaPositionConcatSignals
    @ModuleInfo(key: "adaln") public var adaln: ThetaAdaLNSignals

    public init(lapeDim: Int, descriptionDim: Int, conditionDim: Int, dModel: Int) {
        self._positionEncodingConcat.wrappedValue = ThetaPositionConcatSignals(signalDim: lapeDim, dModel: dModel)
        self._adaln.wrappedValue = ThetaAdaLNSignals(signalDim: descriptionDim, conditionDim: conditionDim)
    }
}

public final class ThetaSignalModules: Module {
    @ModuleInfo(key: "encoder") public var encoder: ThetaEncoderSignalLocation
    @ModuleInfo(key: "decoder") public var decoder: ThetaDecoderSignalLocation

    public init(_ config: ThetaConfiguration) {
        self._encoder.wrappedValue = ThetaEncoderSignalLocation(lapeDim: config.signalDims.lape, dModel: config.dModel)
        self._decoder.wrappedValue = ThetaDecoderSignalLocation(
            lapeDim: config.signalDims.lape,
            descriptionDim: config.signalDims.description,
            conditionDim: config.conditionDim,
            dModel: config.dModel
        )
    }
}

public final class ThetaNormalGaussianSampler: Module {
    @ModuleInfo(key: "fc_mean") public var fcMean: Linear
    @ModuleInfo(key: "fc_std") public var fcStd: Linear

    public init(latentDim: Int) {
        self._fcMean.wrappedValue = Linear(latentDim, latentDim, bias: true)
        self._fcStd.wrappedValue = Linear(latentDim, latentDim, bias: true)
    }

    public func callAsFunction(_ z: MLXArray) -> MLXArray {
        fcMean(z)
    }
}

public final class ThetaTransformer: Module {
    @ModuleInfo(key: "input_layer") public var inputLayer: Linear
    @ModuleInfo(key: "position_embedding") public var positionEmbedding: ThetaPositionEmbedding
    @ModuleInfo(key: "transformer") public var transformer: ThetaGPTTransformer
    @ModuleInfo(key: "output_layer") public var outputLayer: Linear

    public init(
        inputDim: Int,
        outputDim: Int,
        config: ThetaConfiguration,
        conditionDim: Int?
    ) {
        self._inputLayer.wrappedValue = Linear(inputDim, config.dModel, bias: false)
        self._positionEmbedding.wrappedValue = ThetaPositionEmbedding(
            embeddingDim: config.dModel,
            posColumns: config.posColumns,
            extraDim: config.positionConcatDim
        )
        self._transformer.wrappedValue = ThetaGPTTransformer(
            numLayers: config.numLayers,
            numHeads: config.numAttentionHeads,
            dModel: config.dModel,
            conditionDim: conditionDim
        )
        self._outputLayer.wrappedValue = Linear(config.dModel, outputDim, bias: true)
    }

    public func callAsFunction(
        _ x: MLXArray,
        positions: MLXArray,
        extra: [MLXArray],
        condition: MLXArray? = nil
    ) -> MLXArray {
        let projected = inputLayer(x)
        let embedded = positionEmbedding(projected, positions: positions, extra: extra)
        let transformed = transformer(embedded, condition: condition)
        return outputLayer(transformed)
    }
}

public final class ThetaAutoEncoder: Module {
    public let configuration: ThetaConfiguration

    @ModuleInfo(key: "encoder") public var encoder: ThetaTransformer
    @ModuleInfo(key: "decoder") public var decoder: ThetaTransformer
    @ModuleInfo(key: "sampler") public var sampler: ThetaNormalGaussianSampler
    @ModuleInfo(key: "signal_modules") public var signalModules: ThetaSignalModules
    @ModuleInfo(key: "conditioning_dropout") public var conditioningDropout: ThetaLearnedNullSignals

    public init(_ config: ThetaConfiguration) {
        self.configuration = config
        self._encoder.wrappedValue = ThetaTransformer(
            inputDim: config.inputDim,
            outputDim: config.latentDim,
            config: config,
            conditionDim: nil
        )
        self._decoder.wrappedValue = ThetaTransformer(
            inputDim: config.latentDim,
            outputDim: config.inputDim,
            config: config,
            conditionDim: config.conditionDim
        )
        self._sampler.wrappedValue = ThetaNormalGaussianSampler(latentDim: config.latentDim)
        self._signalModules.wrappedValue = ThetaSignalModules(config)
        self._conditioningDropout.wrappedValue = ThetaLearnedNullSignals(descriptionDim: config.signalDims.description)
    }

    public func encode(tokens: MLXArray, positions: MLXArray, lape: MLXArray) -> MLXArray {
        let dtype = encoder.outputLayer.weight.dtype
        let lapeSignal = lape.ndim == 2 ? lape.expandedDimensions(axis: 1) : lape
        let lapeCond = signalModules.encoder.positionEncodingConcat.lape(lapeSignal.asType(dtype))
        let z = encoder(tokens.asType(dtype), positions: positions, extra: [lapeCond], condition: nil)
        return sampler(z)
    }

    public func decode(
        latents: MLXArray,
        positions: MLXArray,
        lape: MLXArray,
        description: MLXArray? = nil
    ) -> MLXArray {
        let dtype = decoder.outputLayer.weight.dtype
        let batch = latents.dim(0)
        let rawDesc = description ?? MLXArray.zeros([batch, configuration.signalDims.description], dtype: dtype)
        let preparedDesc = conditioningDropout.applyDescription(rawDesc)
        let descSignal = preparedDesc.ndim == 2 ? preparedDesc.expandedDimensions(axis: 1) : preparedDesc
        let lapeSignal = lape.ndim == 2 ? lape.expandedDimensions(axis: 1) : lape
        let lapeCond = signalModules.decoder.positionEncodingConcat.lape(lapeSignal.asType(dtype))
        let adalnCond = signalModules.decoder.adaln.description(descSignal.asType(dtype))
        return decoder(latents.asType(dtype), positions: positions, extra: [lapeCond], condition: adalnCond)
    }

    public func callAsFunction(
        tokens: MLXArray,
        positions: MLXArray,
        lape: MLXArray,
        description: MLXArray? = nil
    ) -> MLXArray {
        let latents = encode(tokens: tokens, positions: positions, lape: lape)
        return decode(latents: latents, positions: positions, lape: lape, description: description)
    }
}
