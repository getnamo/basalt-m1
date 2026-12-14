import Foundation
import MLX
import MLXNN
import BasaltCore

public enum LRLoRAMath: Sendable {
    public static let trainableKeys: Set<String> = ["lora_a", "lora_b", "knot_weights", "knot_centers", "knot_scales"]

    static func initialCenters(numKnots: Int) -> MLXArray {
        guard numKnots > 1 else { return MLXArray([Float(0.0)]) }
        let step = Float(2.0) / Float(numKnots - 1)
        return MLXArray((0 ..< numKnots).map { -Float(1.0) + Float($0) * step })
    }

    private static func safeSinc(_ u: MLXArray) -> MLXArray {
        let small = abs(u) .< Float(1e-4)
        let piU = Float.pi * u
        let safeDen = MLX.where(small, MLXArray(Float(1.0)), piU)
        let piU2 = piU * piU
        let taylor = 1.0 - piU2 / 6.0 + (piU2 * piU2) / 120.0
        return MLX.where(small, taylor, sin(piU) / safeDen)
    }

    static func applySincPhi(
        _ z: MLXArray,
        knotWeights: MLXArray,
        knotCenters: MLXArray,
        knotScales: MLXArray
    ) -> MLXArray {
        var phi = z
        let count = knotWeights.dim(0)
        for k in 0 ..< count {
            let sRaw = knotScales[k]
            let sSafe = MLX.where(abs(sRaw) .< Float(1e-3), MLXArray(Float(1e-3)), sRaw)
            let center = knotCenters[k]
            let u = (z - center) / sSafe
            let uZero = -center / sSafe
            phi = phi + knotWeights[k] * (safeSinc(u) - safeSinc(uZero))
        }
        return phi
    }

    static func materializeDelta(
        loraA: MLXArray,
        loraB: MLXArray,
        knotWeights: MLXArray,
        knotCenters: MLXArray,
        knotScales: MLXArray,
        scale: Float
    ) -> MLXArray {
        let z = matmul(loraB.asType(.float32).T, loraA.asType(.float32).T)
        let phi = applySincPhi(z, knotWeights: knotWeights.asType(.float32), knotCenters: knotCenters.asType(.float32), knotScales: knotScales.asType(.float32))
        return MLXArray(scale) * phi
    }

    static func wrappedModule(
        linear: Linear,
        config: LRLoRAConfig,
        layerSeed: UInt64
    ) throws(BasaltError) -> any ParameterEfficientLayer {
        if let quantized = linear as? QuantizedLinear {
            return try QuantizedLRLoRALinear(linear: quantized, config: config, layerSeed: layerSeed)
        }
        if linear is any Quantized {
            throw .invalidRequestStructure(details: "lrlora: unsupported quantized linear layer \(type(of: linear))")
        }
        return try LRLoRALinear(linear: linear, config: config, layerSeed: layerSeed)
    }
}

public final class LRLoRALinear: Linear, ParameterEfficientLayer {
    public let config: LRLoRAConfig
    public var loraEnabled: Bool = true
    public var adapterScale: Float { config.scale }
    @ParameterInfo(key: "lora_a") public var loraA: MLXArray
    @ParameterInfo(key: "lora_b") public var loraB: MLXArray
    @ParameterInfo(key: "knot_weights") public var knotWeights: MLXArray
    @ParameterInfo(key: "knot_centers") public var knotCenters: MLXArray
    @ParameterInfo(key: "knot_scales") public var knotScales: MLXArray

    public init(linear: Linear, config: LRLoRAConfig, layerSeed: UInt64 = 42) throws(BasaltError) {
        let (outDim, inDim) = linear.shape
        try config.validate(inputDim: inDim, outputDim: outDim, prefix: "lrlora")
        self.config = config
        self._loraA.wrappedValue = BasisLayerSupport.kaimingUniformA(inDim: inDim, rank: config.rank, seed: layerSeed)
        self._loraB.wrappedValue = MLXArray.zeros([config.rank, outDim], dtype: .float32)
        self._knotWeights.wrappedValue = MLXArray.zeros([config.numKnots], dtype: .float32)
        self._knotCenters.wrappedValue = LRLoRAMath.initialCenters(numKnots: config.numKnots)
        self._knotScales.wrappedValue = MLXArray.full([config.numKnots], values: MLXArray(Float(0.5)), dtype: .float32)
        super.init(weight: linear.weight, bias: linear.bias)
        train(linear.training)
        freeze()
        eval(self)
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let filtered = BasisLayerSupport.nonTrainableLocalKeys(in: self, trainableKeys: LRLoRAMath.trainableKeys, explicitKeys: keys)
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public func materializeDeltaWeight() -> MLXArray {
        LRLoRAMath.materializeDelta(
            loraA: loraA,
            loraB: loraB,
            knotWeights: knotWeights,
            knotCenters: knotCenters,
            knotScales: knotScales,
            scale: config.scale
        )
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

public final class QuantizedLRLoRALinear: QuantizedLinear, ParameterEfficientLayer {
    public let config: LRLoRAConfig
    public var loraEnabled: Bool = true
    public var adapterScale: Float { config.scale }
    @ParameterInfo(key: "lora_a") public var loraA: MLXArray
    @ParameterInfo(key: "lora_b") public var loraB: MLXArray
    @ParameterInfo(key: "knot_weights") public var knotWeights: MLXArray
    @ParameterInfo(key: "knot_centers") public var knotCenters: MLXArray
    @ParameterInfo(key: "knot_scales") public var knotScales: MLXArray
    private let baseExtras: QuantizedAdapterExtras

    public init(linear: QuantizedLinear, config: LRLoRAConfig, layerSeed: UInt64 = 42) throws(BasaltError) {
        let (outDim, inDim) = linear.shape
        try config.validate(inputDim: inDim, outputDim: outDim, prefix: "lrlora")
        self.config = config
        self.baseExtras = QuantizedAdapterExtras(bias: linear.bias, globalScale: linear.globalScale)
        self._loraA.wrappedValue = BasisLayerSupport.kaimingUniformA(inDim: inDim, rank: config.rank, seed: layerSeed)
        self._loraB.wrappedValue = MLXArray.zeros([config.rank, outDim], dtype: .float32)
        self._knotWeights.wrappedValue = MLXArray.zeros([config.numKnots], dtype: .float32)
        self._knotCenters.wrappedValue = LRLoRAMath.initialCenters(numKnots: config.numKnots)
        self._knotScales.wrappedValue = MLXArray.full([config.numKnots], values: MLXArray(Float(0.5)), dtype: .float32)
        super.init(weight: linear.weight, scales: linear.scales, biases: linear.biases, groupSize: linear.groupSize, bits: linear.bits, mode: linear.mode)
        train(linear.training)
        freeze()
        eval(self)
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let filtered = BasisLayerSupport.nonTrainableLocalKeys(in: self, trainableKeys: LRLoRAMath.trainableKeys, explicitKeys: keys)
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public func materializeDeltaWeight() -> MLXArray {
        LRLoRAMath.materializeDelta(
            loraA: loraA,
            loraB: loraB,
            knotWeights: knotWeights,
            knotCenters: knotCenters,
            knotScales: knotScales,
            scale: config.scale
        )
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
