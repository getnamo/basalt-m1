import Foundation
import MLX
import MLXNN
import BasaltCore

public enum REDMath: Sendable {
    public static let trainableKeys: Set<String> = ["l_scale", "l_bias"]

    static func materializeWeightDelta(baseWeight: MLXArray, lScale: MLXArray) -> MLXArray {
        let shift = (lScale.asType(.float32) - Float(1.0)).reshaped([-1, 1])
        return baseWeight.asType(.float32) * shift
    }

    static func mergedBias(baseBias: MLXArray?, lScale: MLXArray, lBias: MLXArray, targetDType: DType) -> MLXArray? {
        let s = lScale.asType(.float32)
        let bShift = lBias.asType(.float32)
        if let baseBias {
            return (s * baseBias.asType(.float32) + bShift).asType(targetDType)
        }
        let maxAbs = abs(bShift).max().item(Float.self)
        guard maxAbs > 0 else { return nil }
        return bShift.asType(targetDType)
    }

    static func applyOutputEdit(_ y: MLXArray, lScale: MLXArray, lBias: MLXArray) -> MLXArray {
        (y.asType(.float32) * lScale.asType(.float32) + lBias.asType(.float32)).asType(y.dtype)
    }

    static func wrappedModule(linear: Linear, config: REDConfig) throws(BasaltError) -> any ParameterEfficientLayer {
        if let quantized = linear as? QuantizedLinear {
            return try QuantizedREDLinear(linear: quantized, config: config)
        }
        if linear is any Quantized {
            throw .invalidRequestStructure(details: "red: unsupported quantized linear layer \(type(of: linear))")
        }
        return try REDLinear(linear: linear, config: config)
    }
}

public final class REDLinear: Linear, ParameterEfficientLayer {
    public let config: REDConfig
    public var loraEnabled: Bool = true
    public var adapterScale: Float { config.scale }
    @ParameterInfo(key: "l_scale") public var lScale: MLXArray
    @ParameterInfo(key: "l_bias") public var lBias: MLXArray

    public init(linear: Linear, config: REDConfig) throws(BasaltError) {
        let (outDim, inDim) = linear.shape
        try config.validate(inputDim: inDim, outputDim: outDim, prefix: "red")
        self.config = config
        self._lScale.wrappedValue = MLXArray.full([outDim], values: MLXArray(config.initScale), dtype: .float32)
        self._lBias.wrappedValue = MLXArray.full([outDim], values: MLXArray(config.initBias), dtype: .float32)
        super.init(weight: linear.weight, bias: linear.bias)
        train(linear.training)
        freeze()
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let filtered = BasisLayerSupport.nonTrainableLocalKeys(in: self, trainableKeys: REDMath.trainableKeys, explicitKeys: keys)
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public func materializeDeltaWeight() -> MLXArray {
        REDMath.materializeWeightDelta(baseWeight: weight, lScale: lScale)
    }

    public func fused() -> Module {
        let nextWeight = weight + materializeDeltaWeight().asType(weight.dtype)
        let nextBias = REDMath.mergedBias(baseBias: bias, lScale: lScale, lBias: lBias, targetDType: bias?.dtype ?? weight.dtype)
        return Linear(weight: nextWeight, bias: nextBias)
    }

    public func reverted() -> Module {
        Linear(weight: weight, bias: bias)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let y = super.callAsFunction(x.asType(weight.dtype))
        guard loraEnabled else { return y }
        return REDMath.applyOutputEdit(y, lScale: lScale, lBias: lBias)
    }
}

public final class QuantizedREDLinear: QuantizedLinear, ParameterEfficientLayer {
    public let config: REDConfig
    public var loraEnabled: Bool = true
    public var adapterScale: Float { config.scale }
    @ParameterInfo(key: "l_scale") public var lScale: MLXArray
    @ParameterInfo(key: "l_bias") public var lBias: MLXArray
    private let baseExtras: QuantizedAdapterExtras

    public init(linear: QuantizedLinear, config: REDConfig) throws(BasaltError) {
        let (outDim, inDim) = linear.shape
        try config.validate(inputDim: inDim, outputDim: outDim, prefix: "red")
        self.config = config
        self.baseExtras = QuantizedAdapterExtras(bias: linear.bias, globalScale: linear.globalScale)
        self._lScale.wrappedValue = MLXArray.full([outDim], values: MLXArray(config.initScale), dtype: .float32)
        self._lBias.wrappedValue = MLXArray.full([outDim], values: MLXArray(config.initBias), dtype: .float32)
        super.init(weight: linear.weight, scales: linear.scales, biases: linear.biases, groupSize: linear.groupSize, bits: linear.bits, mode: linear.mode)
        train(linear.training)
        freeze()
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let filtered = BasisLayerSupport.nonTrainableLocalKeys(in: self, trainableKeys: REDMath.trainableKeys, explicitKeys: keys)
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public func materializeDeltaWeight() -> MLXArray {
        REDMath.materializeWeightDelta(baseWeight: SpectralLoRAMath.baseDenseWeight(of: self), lScale: lScale)
    }

    public func fused() -> Module {
        let nextBias = REDMath.mergedBias(
            baseBias: baseExtras.bias,
            lScale: lScale,
            lBias: lBias,
            targetDType: baseExtras.bias?.dtype ?? PEFTLoRAReader.computeType(of: self)
        )
        return BasisLayerSupport.fusedQuantizedLinear(
            self,
            extras: baseExtras,
            deltaWeight: materializeDeltaWeight(),
            overrideBias: nextBias
        )
    }

    public func reverted() -> Module {
        baseExtras.revertedLinear(layer: self)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let baseInput = BasisLayerSupport.quantizedForwardInput(x, scales: scales)
        let y = baseExtras.apply(to: super.callAsFunction(baseInput))
        guard loraEnabled else { return y }
        return REDMath.applyOutputEdit(y, lScale: lScale, lBias: lBias)
    }
}
