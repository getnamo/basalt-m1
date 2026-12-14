import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public enum SpectralLoRAMath: Sendable {
    public static let trainableKeys: Set<String> = ["lora_a", "lora_b"]

    public static func baseDenseWeight(of linear: Linear) -> MLXArray {
        if let nf4 = linear as? NF4Linear {
            return NF4Metal.dequantized(nf4.weight, scales: nf4.scales, groupSize: nf4.groupSize, dtype: .float32)
        }
        if let rgs = linear as? Raon1GlobalScaledLinear {
            let q = BaseConfiguration.Quantization(groupSize: 16, bits: 4, mode: .nvfp4)
            return UniversalSourceReader.dequantizeDirectGlobalScale(
                rgs.weight,
                scales: rgs.scales,
                biases: nil,
                globalScale: rgs.globalScale,
                quantization: q,
                dtype: .float32
            )
        }
        guard let quantized = linear as? QuantizedLinear else {
            return linear.weight.asType(.float32)
        }
        let q = BaseConfiguration.Quantization(groupSize: quantized.groupSize, bits: quantized.bits, mode: quantized.mode)
        return UniversalSourceReader.dequantizeWithGlobalScale(
            quantized.weight,
            scales: quantized.scales,
            biases: quantized.biases,
            globalScale: quantized.globalScale,
            quantization: q,
            dtype: .float32
        )
    }

    public static func factorProduct(a: MLXArray, b: MLXArray, scale: Float) -> MLXArray {
        MLXArray(scale) * matmul(b.asType(.float32).T, a.asType(.float32).T)
    }

    public static func decompose(
        weight: MLXArray,
        rank: Int,
        scale: Float,
        method: AdapterInitMethod,
        seed: UInt64 = 42
    ) throws(BasaltError) -> (residual: MLXArray, a: MLXArray, b: MLXArray) {
        var options = SpectralInitOptions()
        options.seed = seed
        let out = try SpectralInitMath.decompose(weight: weight, rank: rank, scale: scale, method: method, options: options)
        return (out.residual, out.a, out.b)
    }

    public static func decompose(
        weight: MLXArray,
        rank: Int,
        scale: Float,
        method: AdapterInitMethod,
        options: SpectralInitOptions
    ) throws(BasaltError) -> (residual: MLXArray, a: MLXArray, b: MLXArray) {
        let out = try SpectralInitMath.decompose(weight: weight, rank: rank, scale: scale, method: method, options: options)
        return (out.residual, out.a, out.b)
    }
}

public protocol SpectralLoRAAdapterLayer: ParameterEfficientLayer {
    var initMethod: AdapterInitMethod { get }
    var loraA: MLXArray { get set }
    var loraB: MLXArray { get set }
    var initialLoraA: MLXArray { get }
    var initialLoraB: MLXArray { get }
    var baseWeightMatrix: MLXArray { get }
    var isDoRA: Bool { get }
    var doraMagnitude: MLXArray? { get }
}

extension SpectralLoRAAdapterLayer {
    public var isDoRA: Bool { false }
    public var doraMagnitude: MLXArray? { nil }
}

struct SpectralSnapshot {
    let originalWeight: MLXArray
    let originalScales: MLXArray?
    let originalBiases: MLXArray?
    var originalGlobalScale: MLXArray? = nil
    var originalCustomBase: Linear? = nil
    let initialLoraA: MLXArray
    let initialLoraB: MLXArray
}

public final class SpectralLoRALinear: Linear, SpectralLoRAAdapterLayer {
    public let initMethod: AdapterInitMethod
    public let scale: Float
    private let snapshot: SpectralSnapshot
    private let residualCustomBase: Linear?
    @ParameterInfo(key: "lora_a") public var loraA: MLXArray
    @ParameterInfo(key: "lora_b") public var loraB: MLXArray
    public var adapterScale: Float { scale }
    public var loraEnabled: Bool = true
    public var originalWeight: MLXArray { snapshot.originalWeight }
    public var initialLoraA: MLXArray { snapshot.initialLoraA }
    public var initialLoraB: MLXArray { snapshot.initialLoraB }
    public var baseWeightMatrix: MLXArray {
        snapshot.originalCustomBase.map { SpectralLoRAMath.baseDenseWeight(of: $0) }
            ?? snapshot.originalWeight.asType(.float32)
    }

    public convenience init(
        linear: Linear,
        rank: Int,
        scale: Float = 10.0,
        initMethod: AdapterInitMethod,
        loftqIterations: Int = 5
    ) throws(BasaltError) {
        let dtype = PEFTLoRAReader.computeType(of: linear)
        if initMethod == .standard, Self.usesCustomBaseWrapper(linear) {
            let (outDims, inDims) = linear.shape
            let bound = Float(1.0) / Float(max(1, inDims)).squareRoot()
            let a = MLXRandom.uniform(low: -bound, high: bound, [inDims, rank], dtype: .float32)
            let b = MLXArray.zeros([rank, outDims], dtype: .float32)
            try self.init(
                linear: linear,
                scale: scale,
                initMethod: .standard,
                factors: SpectralPreparedFactors(a: a, b: b)
            )
            return
        }
        if let customMeta = QuantAlignedTargetFormat.from(linear: linear), Self.usesCustomBaseWrapper(linear) {
            let dense = SpectralLoRAMath.baseDenseWeight(of: linear)
            let spec = SpectralDecomposeSpec(
                format: customMeta.format, directGlobalScale: customMeta.directGlobalScale,
                rank: rank, scale: scale, initMethod: initMethod, loftqIterations: loftqIterations, computeDType: dtype
            )
            let (resPack, aRaw, bRaw) = try QuantizedSpectralLoRALinear.decomposeForFormat(dense: dense, spec: spec)
            try self.init(
                linear: linear,
                scale: scale,
                initMethod: initMethod,
                factors: SpectralPreparedFactors(a: aRaw, b: bRaw, preparedResidual: .custom(resPack))
            )
            return
        }
        let parts = try SpectralLoRAMath.decompose(weight: linear.weight, rank: rank, scale: scale, method: initMethod)
        try self.init(
            linear: linear,
            scale: scale,
            initMethod: initMethod,
            factors: SpectralPreparedFactors(a: parts.a, b: parts.b, residual: parts.residual)
        )
    }

    init(
        linear: Linear,
        scale: Float,
        initMethod: AdapterInitMethod,
        factors: SpectralPreparedFactors
    ) throws(BasaltError) {
        let dtype = PEFTLoRAReader.computeType(of: linear)
        let (aTyped, bTyped, aInit, bInit) = Self.typedInitPair(a: factors.a, b: factors.b, dtype: dtype)
        let (resBase, resTyped) = try Self.resolveBase(
            linear: linear, scale: scale, initMethod: initMethod, factors: factors, dtype: dtype
        )
        self.initMethod = initMethod
        self.scale = scale
        self.residualCustomBase = resBase
        self.snapshot = SpectralSnapshot(
            originalWeight: linear.weight, originalScales: nil, originalBiases: nil,
            originalGlobalScale: nil, originalCustomBase: resBase != nil ? linear : nil,
            initialLoraA: aInit, initialLoraB: bInit
        )
        self._loraA.wrappedValue = aTyped
        self._loraB.wrappedValue = bTyped
        super.init(weight: resTyped, bias: linear.bias)
        resBase?.train(linear.training)
        train(linear.training)
        freeze()
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let local = keys ?? filterMap(filter: Self.filterLocalParameters).flattened().map(\.0)
        let filtered = local.filter { !SpectralLoRAMath.trainableKeys.contains($0) }
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public func materializeDeltaWeight() -> MLXArray {
        let currentBase = residualCustomBase.map { SpectralLoRAMath.baseDenseWeight(of: $0) } ?? weight.asType(.float32)
        let trained = currentBase + SpectralLoRAMath.factorProduct(a: loraA, b: loraB, scale: scale)
        return trained - baseWeightMatrix
    }

    public func fused() -> Module {
        let currentBase = residualCustomBase.map { SpectralLoRAMath.baseDenseWeight(of: $0) } ?? weight.asType(.float32)
        let merged = currentBase + SpectralLoRAMath.factorProduct(a: loraA, b: loraB, scale: scale)
        return Self.fusedCustomOrDense(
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
        let baseOut: MLXArray = if let residualCustomBase {
            residualCustomBase(x)
        } else {
            super.callAsFunction(x.asType(weight.dtype))
        }
        guard loraEnabled else { return baseOut }
        let z = matmul(matmul(x.asType(loraA.dtype), loraA), loraB)
        return baseOut + (MLXArray(scale) * z).asType(baseOut.dtype)
    }
}

extension SpectralLoRALinear {
    static func fusedCustomOrDense(
        customBase: Linear?,
        merged: MLXArray,
        bias: MLXArray?,
        originalDType: DType
    ) -> Module {
        if let nf4 = customBase as? NF4Linear {
            return NF4Linear(dense: merged, bias: nf4.bias, groupSize: nf4.groupSize)
        }
        if let rgs = customBase as? Raon1GlobalScaledLinear {
            let pack = QuantAlignedQuantizer.quantize(merged, format: .nvfp4, dtype: .bfloat16, directGlobalScale: true)
            return Raon1GlobalScaledLinear(weight: pack.wq, scales: pack.scales, globalScale: pack.globalScale!, bias: rgs.bias)
        }
        if let ql = customBase as? QuantizedLinear {
            return QuantizedSpectralLoRALinear.quantizedFusedLinear(layer: ql, mergedDense: merged)
        }
        return Linear(weight: merged.asType(originalDType), bias: bias)
    }

    static func resolveBase(
        linear: Linear,
        scale: Float,
        initMethod: AdapterInitMethod,
        factors: SpectralPreparedFactors,
        dtype: DType
    ) throws(BasaltError) -> (customBase: Linear?, weight: MLXArray) {
        if case .custom(let pack) = factors.preparedResidual {
            let base = try makeCustomBase(from: pack, original: linear)
            return (base, base.weight)
        }
        if !initMethod.modifiesBaseWeight, isQuantizedCustomBase(linear) {
            return (linear, linear.weight)
        }
        if let customMeta = QuantAlignedTargetFormat.from(linear: linear), usesCustomBaseWrapper(linear) {
            let base: Linear
            if initMethod.modifiesBaseWeight {
                let resDense = factors.residual
                    ?? (SpectralLoRAMath.baseDenseWeight(of: linear) - SpectralLoRAMath.factorProduct(a: factors.a, b: factors.b, scale: scale))
                let pack = QuantAlignedQuantizer.quantize(
                    resDense, format: customMeta.format, dtype: dtype, directGlobalScale: customMeta.directGlobalScale
                )
                base = try makeCustomBase(from: pack, original: linear)
            } else {
                base = linear
            }
            return (base, base.weight)
        }
        if case .dense(let preRes) = factors.preparedResidual {
            return (nil, preRes)
        }
        let resDense: MLXArray = if let r = factors.residual {
            r
        } else if initMethod.modifiesBaseWeight {
            linear.weight.asType(.float32) - SpectralLoRAMath.factorProduct(a: factors.a, b: factors.b, scale: scale)
        } else {
            linear.weight
        }
        let resTyped = (resDense + Float(0)).asType(linear.weight.dtype)
        eval(resTyped)
        return (nil, resTyped)
    }

    static func typedInitPair(a: MLXArray, b: MLXArray, dtype: DType) -> (a: MLXArray, b: MLXArray, aInit: MLXArray, bInit: MLXArray) {
        let aTyped = a.asType(dtype)
        let bTyped = b.asType(dtype)
        let aInit = (a + Float(0)).asType(dtype)
        let bInit = (b + Float(0)).asType(dtype)
        eval(aTyped, bTyped, aInit, bInit)
        return (aTyped, bTyped, aInit, bInit)
    }

    static func usesCustomBaseWrapper(_ linear: Linear) -> Bool {
        guard let ql = linear as? QuantizedLinear else { return true }
        return ql.globalScale != nil || (ql.bias != nil && ql.mode != .affine)
    }

    private static func isQuantizedCustomBase(_ linear: Linear) -> Bool {
        usesCustomBaseWrapper(linear)
            && (linear is QuantizedLinear || linear is NF4Linear || linear is Raon1GlobalScaledLinear)
    }

    private static func makeCustomBase(from pack: QuantizedTensorPack, original: Linear) throws(BasaltError) -> Linear {
        if let nf4 = original as? NF4Linear {
            do {
                return try NF4Linear(weight: pack.wq, bias: nf4.bias, scales: pack.scales, groupSize: nf4.groupSize)
            } catch {
                throw .invalidRequestStructure(details: "spectral_lora: NF4 residual init failed: \(error)")
            }
        }
        if let rgs = original as? Raon1GlobalScaledLinear, let gs = pack.globalScale {
            return Raon1GlobalScaledLinear(weight: pack.wq, scales: pack.scales, globalScale: gs, bias: rgs.bias)
        }
        if let ql = original as? QuantizedLinear {
            return QuantizedLinear(
                weight: pack.wq, bias: ql.bias, scales: pack.scales, biases: pack.biases,
                groupSize: ql.groupSize, bits: ql.bits, mode: ql.mode, globalScale: pack.globalScale
            )
        }
        throw .invalidRequestStructure(details: "spectral_lora: unsupported linear type \(type(of: original))")
    }

    public static func from(
        linear: Linear,
        rank: Int,
        scale: Float = 10.0,
        initMethod: AdapterInitMethod,
        loftqIterations: Int = 5
    ) throws(BasaltError) -> any SpectralLoRAAdapterLayer {
        if let quantized = linear as? QuantizedLinear, !usesCustomBaseWrapper(quantized) {
            return try QuantizedSpectralLoRALinear(
                linear: quantized, rank: rank, scale: scale, initMethod: initMethod, loftqIterations: loftqIterations
            )
        }
        return try SpectralLoRALinear(
            linear: linear, rank: rank, scale: scale, initMethod: initMethod, loftqIterations: loftqIterations
        )
    }

    static func wrappedModule(
        linear: Linear,
        rank: Int,
        scale: Float = 10.0,
        initMethod: AdapterInitMethod,
        loftqIterations: Int = 5
    ) throws(BasaltError) -> Module {
        if let quantized = linear as? QuantizedLinear, !usesCustomBaseWrapper(quantized) {
            return try QuantizedSpectralLoRALinear(
                linear: quantized, rank: rank, scale: scale, initMethod: initMethod, loftqIterations: loftqIterations
            )
        }
        return try SpectralLoRALinear(
            linear: linear, rank: rank, scale: scale, initMethod: initMethod, loftqIterations: loftqIterations
        )
    }

    static func wrappedPrepared(
        linear: Linear,
        scale: Float,
        initMethod: AdapterInitMethod,
        factors: SpectralPreparedFactors
    ) throws(BasaltError) -> Module {
        if let quantized = linear as? QuantizedLinear, !usesCustomBaseWrapper(quantized) {
            return QuantizedSpectralLoRALinear(linear: quantized, scale: scale, initMethod: initMethod, factors: factors)
        }
        return try SpectralLoRALinear(linear: linear, scale: scale, initMethod: initMethod, factors: factors)
    }
}
