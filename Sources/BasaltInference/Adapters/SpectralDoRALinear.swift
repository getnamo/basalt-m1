import Foundation
import MLX
import MLXLMCommon
import MLXNN
import BasaltCore

private struct DoRAForwardInputs {
    let a: MLXArray
    let b: MLXArray
    let scale: Float
    let magnitude: MLXArray
    let bias: MLXArray?
}

private enum SpectralDoRAMath {
    static let trainableKeys: Set<String> = ["lora_a", "lora_b", "m"]

    static func initialMagnitude(baseWeight: MLXArray, dtype: DType) -> MLXArray {
        let norm = MLX.maximum(MLXLinalg.norm(baseWeight.asType(.float32), axis: 1), MLXArray(Float(1e-8)))
        return norm.asType(dtype)
    }

    static func forwardDoRA(
        x: MLXArray,
        baseOut: MLXArray,
        baseWeight: MLXArray,
        factors: DoRAForwardInputs
    ) -> MLXArray {
        let xTyped = x.asType(factors.a.dtype)
        let z = matmul(matmul(xTyped, factors.a), factors.b)
        var out = baseOut + (MLXArray(factors.scale) * z).asType(baseOut.dtype)
        let adapted = baseWeight.asType(.float32) + SpectralLoRAMath.factorProduct(a: factors.a, b: factors.b, scale: factors.scale)
        let denom = stopGradient(MLX.maximum(MLXLinalg.norm(adapted, axis: 1), MLXArray(Float(1e-8))))
        let rowScale = (factors.magnitude.asType(.float32) / denom).asType(out.dtype)
        if let bias = factors.bias {
            out = (out - bias.asType(out.dtype)) * rowScale + bias.asType(out.dtype)
        } else {
            out = out * rowScale
        }
        return out
    }

    static func fusedWeight(
        baseWeight: MLXArray,
        a: MLXArray,
        b: MLXArray,
        scale: Float,
        magnitude: MLXArray
    ) -> MLXArray {
        let adapted = baseWeight.asType(.float32) + SpectralLoRAMath.factorProduct(a: a, b: b, scale: scale)
        let denom = MLX.maximum(MLXLinalg.norm(adapted, axis: 1), MLXArray(Float(1e-8)))
        return adapted * (magnitude.asType(.float32) / denom).reshaped([-1, 1])
    }
}

public final class SpectralDoRALinear: Linear, SpectralLoRAAdapterLayer {
    public let initMethod: AdapterInitMethod
    public let scale: Float
    private let snapshot: SpectralSnapshot
    private let residualCustomBase: Linear?
    @ParameterInfo(key: "lora_a") public var loraA: MLXArray
    @ParameterInfo(key: "lora_b") public var loraB: MLXArray
    @ParameterInfo(key: "m") public var magnitude: MLXArray
    public var adapterScale: Float { scale }
    public var loraEnabled: Bool = true
    public var originalWeight: MLXArray { snapshot.originalWeight }
    public var initialLoraA: MLXArray { snapshot.initialLoraA }
    public var initialLoraB: MLXArray { snapshot.initialLoraB }
    public var baseWeightMatrix: MLXArray {
        snapshot.originalCustomBase.map { SpectralLoRAMath.baseDenseWeight(of: $0) }
            ?? snapshot.originalWeight.asType(.float32)
    }
    public var isDoRA: Bool { true }
    public var doraMagnitude: MLXArray? { magnitude }

    init(
        linear: Linear,
        scale: Float,
        initMethod: AdapterInitMethod,
        factors: SpectralPreparedFactors
    ) throws(BasaltError) {
        let dtype = PEFTLoRAReader.computeType(of: linear)
        let (aTyped, bTyped, aInit, bInit) = SpectralLoRALinear.typedInitPair(a: factors.a, b: factors.b, dtype: dtype)
        let (resBase, resTyped) = try SpectralLoRALinear.resolveBase(
            linear: linear, scale: scale, initMethod: initMethod, factors: factors, dtype: dtype
        )
        let mag = (factors.magnitude ?? SpectralDoRAMath.initialMagnitude(
            baseWeight: resBase != nil ? SpectralLoRAMath.baseDenseWeight(of: linear) : linear.weight,
            dtype: dtype
        )).asType(dtype)
        eval(mag)
        self.initMethod = initMethod
        self.scale = scale
        self.residualCustomBase = resBase
        self.snapshot = SpectralSnapshot(
            originalWeight: linear.weight,
            originalScales: nil,
            originalBiases: nil,
            originalGlobalScale: nil,
            originalCustomBase: resBase != nil ? linear : nil,
            initialLoraA: aInit,
            initialLoraB: bInit
        )
        self._loraA.wrappedValue = aTyped
        self._loraB.wrappedValue = bTyped
        self._magnitude.wrappedValue = mag
        super.init(weight: resTyped, bias: linear.bias)
        resBase?.train(linear.training)
        train(linear.training)
        freeze()
    }

    static func wrappedPrepared(
        linear: Linear,
        scale: Float,
        initMethod: AdapterInitMethod,
        factors: SpectralPreparedFactors
    ) throws(BasaltError) -> Module {
        if let quantized = linear as? QuantizedLinear {
            return try QuantizedSpectralDoRALinear(linear: quantized, scale: scale, initMethod: initMethod, factors: factors)
        }
        return try SpectralDoRALinear(linear: linear, scale: scale, initMethod: initMethod, factors: factors)
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let local = keys ?? filterMap(filter: Self.filterLocalParameters).flattened().map(\.0)
        let filtered = local.filter { !SpectralDoRAMath.trainableKeys.contains($0) }
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public func materializeDeltaWeight() -> MLXArray {
        let currentBase = residualCustomBase.map { SpectralLoRAMath.baseDenseWeight(of: $0) } ?? weight
        let merged = SpectralDoRAMath.fusedWeight(baseWeight: currentBase, a: loraA, b: loraB, scale: scale, magnitude: magnitude)
        return merged - baseWeightMatrix
    }

    public func fused() -> Module {
        let currentBase = residualCustomBase.map { SpectralLoRAMath.baseDenseWeight(of: $0) } ?? weight
        let merged = SpectralDoRAMath.fusedWeight(baseWeight: currentBase, a: loraA, b: loraB, scale: scale, magnitude: magnitude)
        return SpectralLoRALinear.fusedCustomOrDense(
            customBase: residualCustomBase,
            merged: merged,
            bias: bias,
            originalDType: originalWeight.dtype
        )
    }

    public func reverted() -> Module {
        snapshot.originalCustomBase ?? Linear(weight: originalWeight, bias: bias)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let baseWeight: MLXArray
        let baseOut: MLXArray
        let baseInput: MLXArray
        if let residualCustomBase {
            let rgsScales = (residualCustomBase as? Raon1GlobalScaledLinear)?.scales
            baseInput = rgsScales.map { BasisLayerSupport.quantizedForwardInput(x, scales: $0) } ?? x
            baseOut = residualCustomBase(baseInput)
            baseWeight = SpectralLoRAMath.baseDenseWeight(of: residualCustomBase)
        } else {
            baseInput = x.asType(weight.dtype)
            baseOut = super.callAsFunction(baseInput)
            baseWeight = weight
        }
        guard loraEnabled else { return baseOut }
        return SpectralDoRAMath.forwardDoRA(
            x: baseInput,
            baseOut: baseOut,
            baseWeight: baseWeight,
            factors: DoRAForwardInputs(a: loraA, b: loraB, scale: scale, magnitude: magnitude, bias: bias)
        )
    }
}

public final class QuantizedSpectralDoRALinear: QuantizedLinear, SpectralLoRAAdapterLayer {
    public let initMethod: AdapterInitMethod
    public let scale: Float
    private let snapshot: SpectralSnapshot
    @ParameterInfo(key: "lora_a") public var loraA: MLXArray
    @ParameterInfo(key: "lora_b") public var loraB: MLXArray
    @ParameterInfo(key: "m") public var magnitude: MLXArray
    public var adapterScale: Float { scale }
    public var loraEnabled: Bool = true
    public var originalWeight: MLXArray { snapshot.originalWeight }
    public var originalScales: MLXArray { snapshot.originalScales ?? scales }
    public var originalBiases: MLXArray? { snapshot.originalBiases }
    public var originalGlobalScale: MLXArray? { snapshot.originalGlobalScale }
    public var initialLoraA: MLXArray { snapshot.initialLoraA }
    public var initialLoraB: MLXArray { snapshot.initialLoraB }
    public var isDoRA: Bool { true }
    public var doraMagnitude: MLXArray? { magnitude }

    public var baseWeightMatrix: MLXArray {
        UniversalSourceReader.dequantizeWithGlobalScale(
            originalWeight,
            scales: originalScales,
            biases: originalBiases,
            globalScale: originalGlobalScale,
            quantization: BaseConfiguration.Quantization(groupSize: groupSize, bits: bits, mode: mode),
            dtype: .float32
        )
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let local = keys ?? filterMap(filter: Self.filterLocalParameters).flattened().map(\.0)
        let filtered = local.filter { !SpectralDoRAMath.trainableKeys.contains($0) }
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public func materializeDeltaWeight() -> MLXArray {
        let residual = SpectralLoRAMath.baseDenseWeight(of: self)
        let merged = SpectralDoRAMath.fusedWeight(baseWeight: residual, a: loraA, b: loraB, scale: scale, magnitude: magnitude)
        return merged - baseWeightMatrix
    }

    public func fused() -> Module {
        let residual = SpectralLoRAMath.baseDenseWeight(of: self)
        let merged = SpectralDoRAMath.fusedWeight(baseWeight: residual, a: loraA, b: loraB, scale: scale, magnitude: magnitude)
        return QuantizedSpectralLoRALinear.quantizedFusedLinear(layer: self, mergedDense: merged)
    }

    public func reverted() -> Module {
        QuantizedLinear(
            weight: originalWeight,
            bias: bias,
            scales: originalScales,
            biases: originalBiases,
            groupSize: groupSize,
            bits: bits,
            mode: mode,
            globalScale: originalGlobalScale
        )
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let baseInput = BasisLayerSupport.quantizedForwardInput(x, scales: scales)
        let baseOut = super.callAsFunction(baseInput)
        guard loraEnabled else { return baseOut }
        let residual = SpectralLoRAMath.baseDenseWeight(of: self)
        return SpectralDoRAMath.forwardDoRA(
            x: baseInput,
            baseOut: baseOut,
            baseWeight: residual,
            factors: DoRAForwardInputs(a: loraA, b: loraB, scale: scale, magnitude: magnitude, bias: bias)
        )
    }

    init(
        linear: QuantizedLinear,
        scale: Float,
        initMethod: AdapterInitMethod,
        factors: SpectralPreparedFactors
    ) throws(BasaltError) {
        let computeDType = PEFTLoRAReader.computeType(of: linear)
        let (aTyped, bTyped, aInit, bInit) = SpectralLoRALinear.typedInitPair(a: factors.a, b: factors.b, dtype: computeDType)
        let magDense: MLXArray? = factors.magnitude == nil ? SpectralLoRAMath.baseDenseWeight(of: linear) : nil
        let mag = (factors.magnitude ?? SpectralDoRAMath.initialMagnitude(baseWeight: magDense!, dtype: computeDType)).asType(computeDType)
        eval(mag)
        let (qRes, resolvedGlobalScale) = QuantizedSpectralLoRALinear.resolveQuantizedResidual(
            linear: linear, scale: scale, initMethod: initMethod, factors: factors, computeDType: computeDType
        )
        self.initMethod = initMethod
        self.scale = scale
        self.snapshot = SpectralSnapshot(
            originalWeight: linear.weight,
            originalScales: linear.scales,
            originalBiases: linear.biases,
            originalGlobalScale: linear.globalScale,
            originalCustomBase: nil,
            initialLoraA: aInit,
            initialLoraB: bInit
        )
        self._loraA.wrappedValue = aTyped
        self._loraB.wrappedValue = bTyped
        self._magnitude.wrappedValue = mag
        super.init(
            weight: qRes.wq,
            bias: linear.bias,
            scales: qRes.scales,
            biases: qRes.biases,
            groupSize: linear.groupSize,
            bits: linear.bits,
            mode: linear.mode,
            globalScale: resolvedGlobalScale
        )
        train(linear.training)
        freeze()
    }
}
