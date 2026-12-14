import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public final class QuantizedIA3Linear: QuantizedLinear, IA3LayerProtocol {
    public let ia3Axis: IA3Axis
    public let ia3Config: IA3Config
    @ParameterInfo(key: "ia3_scale") public var scaleVector: MLXArray
    public var adapterScale: Float { 1.0 }
    public var loraEnabled: Bool = true

    public var baseInputDim: Int { shape.1 }
    public var baseOutputDim: Int { shape.0 }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        if let keys {
            try super.freeze(recursive: recursive, keys: keys, strict: strict)
            return
        }
        let local = filterMap(filter: Self.filterLocalParameters).flattened().map(\.0)
        let filtered = local.filter { $0 != IA3Math.scaleKey }
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public func materializeDeltaWeight() -> MLXArray {
        let base = SpectralLoRAMath.baseDenseWeight(of: self)
        return IA3Math.applyDeltaScale(scaleVector, axis: ia3Axis, toWeight: base)
    }

    public func fused() -> Module {
        let mergedBias = IA3Math.scaleBiasIfOutput(bias, scaleVector: scaleVector, axis: ia3Axis)
        if ia3Axis == .output, mode == .affine, let biases, globalScale == nil {
            let s = scaleVector.asType(.float32).reshaped([-1, 1])
            let scaledScales = (scales.asType(.float32) * s).asType(scales.dtype)
            let scaledBiases = (biases.asType(.float32) * s).asType(biases.dtype)
            return QuantizedLinear(
                weight: weight,
                bias: mergedBias,
                scales: scaledScales,
                biases: scaledBiases,
                groupSize: groupSize,
                bits: bits
            )
        }
        let dense = SpectralLoRAMath.baseDenseWeight(of: self)
        let scaled = IA3Math.applyScale(scaleVector, axis: ia3Axis, toWeight: dense)
            .asType(PEFTLoRAReader.computeType(of: self))
        return QuantizedLinear(
            weight: scaled,
            bias: mergedBias,
            groupSize: groupSize,
            bits: bits,
            mode: mode,
            globalScale: globalScale != nil ? maximum(abs(scaled).max(), MLXArray(Float(1e-12))) : nil
        )
    }

    public func reverted() -> Module {
        QuantizedLinear(
            weight: weight,
            bias: bias,
            scales: scales,
            biases: biases,
            groupSize: groupSize,
            bits: bits,
            mode: mode,
            globalScale: globalScale
        )
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let baseInput = BasisLayerSupport.quantizedForwardInput(x, scales: scales)
        guard loraEnabled else {
            return super.callAsFunction(baseInput)
        }
        switch ia3Axis {
        case .input:
            let scaled = (baseInput.asType(.float32) * scaleVector.asType(.float32)).asType(baseInput.dtype)
            return super.callAsFunction(scaled)
        case .output:
            let y = super.callAsFunction(baseInput)
            return (y.asType(.float32) * scaleVector.asType(.float32)).asType(y.dtype)
        }
    }

    public convenience init(
        linear: QuantizedLinear,
        axis: IA3Axis,
        config: IA3Config = IA3Config()
    ) throws(BasaltError) {
        try config.validate(prefix: "ia3")
        let (outputDim, inputDim) = linear.shape
        guard outputDim > 0, inputDim > 0 else {
            throw .invalidRequestStructure(details: "ia3: invalid QuantizedLinear shape (\(outputDim), \(inputDim))")
        }
        self.init(validatedLinear: linear, axis: axis, config: config, inputDim: inputDim, outputDim: outputDim)
    }

    private init(
        validatedLinear linear: QuantizedLinear,
        axis: IA3Axis,
        config: IA3Config,
        inputDim: Int,
        outputDim: Int
    ) {
        self.ia3Axis = axis
        self.ia3Config = config
        self._scaleVector.wrappedValue = IA3Math.makeInitialScale(
            axis: axis,
            inputDim: inputDim,
            outputDim: outputDim,
            initScale: config.initScale
        )
        super.init(weight: linear.weight, bias: linear.bias, scales: linear.scales, biases: linear.biases, groupSize: linear.groupSize, bits: linear.bits, mode: linear.mode, globalScale: linear.globalScale)
        train(linear.training)
        freeze()
    }
}
