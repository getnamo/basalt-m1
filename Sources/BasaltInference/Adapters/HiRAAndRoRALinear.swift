import Foundation
import MLX
import MLXNN
import BasaltCore

public enum HiRAMath: Sendable {
    public static let trainableKeys: Set<String> = ["lora_a", "lora_b"]

    static func materializeDelta(baseWeight: MLXArray, loraA: MLXArray, loraB: MLXArray, scale: Float) -> MLXArray {
        let abT = matmul(loraB.asType(.float32).T, loraA.asType(.float32).T)
        return stopGradient(baseWeight.asType(.float32)) * (MLXArray(scale) * abT)
    }

    static func wrappedModule(
        linear: Linear,
        config: HiRAConfig,
        layerSeed: UInt64
    ) throws(BasaltError) -> any ParameterEfficientLayer {
        if let quantized = linear as? QuantizedLinear {
            return try QuantizedHiRALinear(linear: quantized, config: config, layerSeed: layerSeed)
        }
        if linear is any Quantized {
            throw .invalidRequestStructure(details: "hira: unsupported quantized linear layer \(type(of: linear))")
        }
        return try HiRALinear(linear: linear, config: config, layerSeed: layerSeed)
    }
}

public final class HiRALinear: Linear, ParameterEfficientLayer {
    public let config: HiRAConfig
    public var loraEnabled: Bool = true
    public var adapterScale: Float { config.scale }
    @ParameterInfo(key: "lora_a") public var loraA: MLXArray
    @ParameterInfo(key: "lora_b") public var loraB: MLXArray

    public init(linear: Linear, config: HiRAConfig, layerSeed: UInt64 = 42) throws(BasaltError) {
        let (outDim, inDim) = linear.shape
        try config.validate(inputDim: inDim, outputDim: outDim, prefix: "hira")
        self.config = config
        self._loraA.wrappedValue = BasisLayerSupport.kaimingUniformA(inDim: inDim, rank: config.rank, seed: layerSeed)
        self._loraB.wrappedValue = MLXArray.zeros([config.rank, outDim], dtype: .float32)
        super.init(weight: linear.weight, bias: linear.bias)
        train(linear.training)
        freeze()
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let filtered = BasisLayerSupport.nonTrainableLocalKeys(in: self, trainableKeys: HiRAMath.trainableKeys, explicitKeys: keys)
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public func materializeDeltaWeight() -> MLXArray {
        HiRAMath.materializeDelta(baseWeight: weight, loraA: loraA, loraB: loraB, scale: config.scale)
    }

    public func fused() -> Module {
        BasisLayerSupport.fusedDenseLinear(linear: self, deltaWeight: materializeDeltaWeight())
    }

    public func reverted() -> Module {
        Linear(weight: weight, bias: bias)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let baseInput = x.asType(weight.dtype)
        let y = super.callAsFunction(baseInput)
        guard loraEnabled else { return y }
        let delta = matmul(baseInput.asType(.float32), materializeDeltaWeight().T)
        return y + delta.asType(y.dtype)
    }
}

public final class QuantizedHiRALinear: QuantizedLinear, ParameterEfficientLayer {
    public let config: HiRAConfig
    public var loraEnabled: Bool = true
    public var adapterScale: Float { config.scale }
    @ParameterInfo(key: "lora_a") public var loraA: MLXArray
    @ParameterInfo(key: "lora_b") public var loraB: MLXArray
    private let baseExtras: QuantizedAdapterExtras

    public init(linear: QuantizedLinear, config: HiRAConfig, layerSeed: UInt64 = 42) throws(BasaltError) {
        let (outDim, inDim) = linear.shape
        try config.validate(inputDim: inDim, outputDim: outDim, prefix: "hira")
        self.config = config
        self.baseExtras = QuantizedAdapterExtras(bias: linear.bias, globalScale: linear.globalScale)
        self._loraA.wrappedValue = BasisLayerSupport.kaimingUniformA(inDim: inDim, rank: config.rank, seed: layerSeed)
        self._loraB.wrappedValue = MLXArray.zeros([config.rank, outDim], dtype: .float32)
        super.init(weight: linear.weight, scales: linear.scales, biases: linear.biases, groupSize: linear.groupSize, bits: linear.bits, mode: linear.mode)
        train(linear.training)
        freeze()
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let filtered = BasisLayerSupport.nonTrainableLocalKeys(in: self, trainableKeys: HiRAMath.trainableKeys, explicitKeys: keys)
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    private func lazyBaseDenseWeight() -> MLXArray {
        stopGradient(
            dequantized(
                weight,
                scales: scales,
                biases: biases,
                groupSize: groupSize,
                bits: bits,
                mode: mode,
                globalScale: baseExtras.globalScale,
                dtype: .float32
            )
        )
    }

    public func materializeDeltaWeight() -> MLXArray {
        HiRAMath.materializeDelta(baseWeight: lazyBaseDenseWeight(), loraA: loraA, loraB: loraB, scale: config.scale)
    }

    public func fused() -> Module {
        BasisLayerSupport.fusedQuantizedLinear(self, extras: baseExtras, deltaWeight: materializeDeltaWeight())
    }

    public func reverted() -> Module {
        baseExtras.revertedLinear(layer: self)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let baseInput = BasisLayerSupport.quantizedForwardInput(x, scales: scales)
        let y = baseExtras.apply(to: super.callAsFunction(baseInput))
        guard loraEnabled else { return y }
        let delta = matmul(baseInput.asType(.float32), materializeDeltaWeight().T)
        return y + delta.asType(y.dtype)
    }
}

public enum RoRAMath: Sendable {
    public static let trainableKeys: Set<String> = ["lora_a", "lora_b", "rora_gamma"]

    static func materializeDelta(
        loraA: MLXArray,
        loraB: MLXArray,
        gamma: MLXArray?,
        effectiveScale: Float
    ) -> MLXArray {
        let base = MLXArray(effectiveScale) * matmul(loraB.asType(.float32).T, loraA.asType(.float32).T)
        guard let gamma else { return base }
        return gamma.asType(.float32) * base
    }

    static func forwardDelta(
        x: MLXArray,
        loraA: MLXArray,
        loraB: MLXArray,
        gamma: MLXArray?,
        effectiveScale: Float
    ) -> MLXArray {
        let proj = matmul(matmul(x.asType(.float32), loraA.asType(.float32)), loraB.asType(.float32))
        let scaled = MLXArray(effectiveScale) * proj
        guard let gamma else { return scaled }
        return gamma.asType(.float32) * scaled
    }

    static func wrappedModule(
        linear: Linear,
        config: RoRAConfig,
        layerSeed: UInt64
    ) throws(BasaltError) -> any ParameterEfficientLayer {
        if let quantized = linear as? QuantizedLinear {
            return try QuantizedRoRALinear(linear: quantized, config: config, layerSeed: layerSeed)
        }
        if linear is any Quantized {
            throw .invalidRequestStructure(details: "rora: unsupported quantized linear layer \(type(of: linear))")
        }
        return try RoRALinear(linear: linear, config: config, layerSeed: layerSeed)
    }
}

public final class RoRALinear: Linear, ParameterEfficientLayer {
    public let config: RoRAConfig
    public var loraEnabled: Bool = true
    public var adapterScale: Float { config.effectiveScale }
    @ParameterInfo(key: "lora_a") public var loraA: MLXArray
    @ParameterInfo(key: "lora_b") public var loraB: MLXArray
    @ParameterInfo(key: "rora_gamma") public var residualGamma: MLXArray?

    public init(linear: Linear, config: RoRAConfig, layerSeed: UInt64 = 42) throws(BasaltError) {
        let (outDim, inDim) = linear.shape
        try config.validate(inputDim: inDim, outputDim: outDim, prefix: "rora")
        self.config = config
        self._loraA.wrappedValue = BasisLayerSupport.kaimingUniformA(inDim: inDim, rank: config.rank, seed: layerSeed)
        self._loraB.wrappedValue = MLXArray.zeros([config.rank, outDim], dtype: .float32)
        self._residualGamma.wrappedValue = config.learnableResidualScale ? MLXArray([Float(1.0)]) : nil
        super.init(weight: linear.weight, bias: linear.bias)
        train(linear.training)
        freeze()
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let filtered = BasisLayerSupport.nonTrainableLocalKeys(in: self, trainableKeys: RoRAMath.trainableKeys, explicitKeys: keys)
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public func materializeDeltaWeight() -> MLXArray {
        RoRAMath.materializeDelta(loraA: loraA, loraB: loraB, gamma: residualGamma, effectiveScale: config.effectiveScale)
    }

    public func fused() -> Module {
        BasisLayerSupport.fusedDenseLinear(linear: self, deltaWeight: materializeDeltaWeight())
    }

    public func reverted() -> Module {
        Linear(weight: weight, bias: bias)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let baseInput = x.asType(weight.dtype)
        let y = super.callAsFunction(baseInput)
        guard loraEnabled else { return y }
        let delta = RoRAMath.forwardDelta(x: baseInput, loraA: loraA, loraB: loraB, gamma: residualGamma, effectiveScale: config.effectiveScale)
        return y + delta.asType(y.dtype)
    }
}

public final class QuantizedRoRALinear: QuantizedLinear, ParameterEfficientLayer {
    public let config: RoRAConfig
    public var loraEnabled: Bool = true
    public var adapterScale: Float { config.effectiveScale }
    @ParameterInfo(key: "lora_a") public var loraA: MLXArray
    @ParameterInfo(key: "lora_b") public var loraB: MLXArray
    @ParameterInfo(key: "rora_gamma") public var residualGamma: MLXArray?
    private let baseExtras: QuantizedAdapterExtras

    public init(linear: QuantizedLinear, config: RoRAConfig, layerSeed: UInt64 = 42) throws(BasaltError) {
        let (outDim, inDim) = linear.shape
        try config.validate(inputDim: inDim, outputDim: outDim, prefix: "rora")
        self.config = config
        self.baseExtras = QuantizedAdapterExtras(bias: linear.bias, globalScale: linear.globalScale)
        self._loraA.wrappedValue = BasisLayerSupport.kaimingUniformA(inDim: inDim, rank: config.rank, seed: layerSeed)
        self._loraB.wrappedValue = MLXArray.zeros([config.rank, outDim], dtype: .float32)
        self._residualGamma.wrappedValue = config.learnableResidualScale ? MLXArray([Float(1.0)]) : nil
        super.init(weight: linear.weight, scales: linear.scales, biases: linear.biases, groupSize: linear.groupSize, bits: linear.bits, mode: linear.mode)
        train(linear.training)
        freeze()
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let filtered = BasisLayerSupport.nonTrainableLocalKeys(in: self, trainableKeys: RoRAMath.trainableKeys, explicitKeys: keys)
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public func materializeDeltaWeight() -> MLXArray {
        RoRAMath.materializeDelta(loraA: loraA, loraB: loraB, gamma: residualGamma, effectiveScale: config.effectiveScale)
    }

    public func fused() -> Module {
        BasisLayerSupport.fusedQuantizedLinear(self, extras: baseExtras, deltaWeight: materializeDeltaWeight())
    }

    public func reverted() -> Module {
        baseExtras.revertedLinear(layer: self)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let baseInput = BasisLayerSupport.quantizedForwardInput(x, scales: scales)
        let y = baseExtras.apply(to: super.callAsFunction(baseInput))
        guard loraEnabled else { return y }
        let delta = RoRAMath.forwardDelta(x: baseInput, loraA: loraA, loraB: loraB, gamma: residualGamma, effectiveScale: config.effectiveScale)
        return y + delta.asType(y.dtype)
    }
}
