import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

struct SpectralDecomposeSpec {
    let format: QuantAlignedTargetFormat
    let directGlobalScale: Bool
    let rank: Int
    let scale: Float
    let initMethod: AdapterInitMethod
    let loftqIterations: Int
    let computeDType: DType
}

extension QuantizedSpectralLoRALinear {
    static func decomposeForFormat(
        dense: MLXArray,
        spec: SpectralDecomposeSpec
    ) throws(BasaltError) -> (pack: QuantizedTensorPack, a: MLXArray, b: MLXArray) {
        switch spec.initMethod {
        case .standard:
            let parts = try SpectralLoRAMath.decompose(weight: dense, rank: spec.rank, scale: spec.scale, method: .standard)
            let pack = QuantAlignedQuantizer.quantize(
                dense, format: spec.format, dtype: spec.computeDType, directGlobalScale: spec.directGlobalScale
            )
            return (pack, parts.a, parts.b)
        case .pissa, .qpissa:
            let opts = QuantAlignedDecomposeOptions(
                rank: spec.rank, scale: spec.scale, dtype: spec.computeDType, directGlobalScale: spec.directGlobalScale
            )
            let res = try QPiSSAInitializer.decompose(weight: dense, format: spec.format, options: opts)
            return (res.packed, res.a, res.b)
        case .loftq:
            let cfg = LoftQConfig(iterations: spec.loftqIterations, rank: spec.rank, scale: spec.scale)
            let res = try LoftQInitializer.decompose(
                weight: dense, format: spec.format, config: cfg, dtype: spec.computeDType, directGlobalScale: spec.directGlobalScale
            )
            return (res.packed, res.a, res.b)
        case .olora:
            let parts = try SpectralLoRAMath.decompose(weight: dense, rank: spec.rank, scale: spec.scale, method: .olora)
            let pack = QuantAlignedQuantizer.quantize(
                parts.residual, format: spec.format, dtype: spec.computeDType, directGlobalScale: spec.directGlobalScale
            )
            return (pack, parts.a, parts.b)
        case .irQLoRA:
            let parts = try SpectralLoRAMath.decompose(weight: dense, rank: spec.rank, scale: spec.scale, method: .standard)
            let pack = try IRQLoRAInitializer.elasticQuantize(
                weight: dense, format: spec.format, dtype: spec.computeDType, directGlobalScale: spec.directGlobalScale
            )
            return (pack, parts.a, parts.b)
        default:
            let parts = try SpectralLoRAMath.decompose(weight: dense, rank: spec.rank, scale: spec.scale, method: spec.initMethod)
            let resDense = spec.initMethod.modifiesBaseWeight ? parts.residual : dense
            let pack = QuantAlignedQuantizer.quantize(
                resDense, format: spec.format, dtype: spec.computeDType, directGlobalScale: spec.directGlobalScale
            )
            return (pack, parts.a, parts.b)
        }
    }

    private static func initialQuantizedParts(
        linear: QuantizedLinear,
        spec: SpectralDecomposeSpec
    ) throws(BasaltError) -> (QuantizedTensorPack, MLXArray, MLXArray) {
        if spec.initMethod == .standard {
            let parts = try SpectralLoRAMath.decompose(
                weight: MLXArray.zeros([linear.shape.0, linear.shape.1], dtype: .float32),
                rank: spec.rank, scale: spec.scale, method: .standard
            )
            let pack = QuantizedTensorPack(
                wq: linear.weight + Int32(0), scales: linear.scales + Float(0),
                biases: linear.biases.map { $0 + Float(0) }, globalScale: linear.globalScale.map { $0 + Float(0) },
                format: spec.format, directGlobalScale: false
            )
            return (pack, parts.a, parts.b)
        }
        let denseBase = SpectralLoRAMath.baseDenseWeight(of: linear)
        return try decomposeForFormat(dense: denseBase, spec: spec)
    }

    static func resolveQuantizedResidual(
        linear: QuantizedLinear,
        scale: Float,
        initMethod: AdapterInitMethod,
        factors: SpectralPreparedFactors,
        computeDType: DType
    ) -> ((wq: MLXArray, scales: MLXArray, biases: MLXArray?), MLXArray?) {
        if case .custom(let pack) = factors.preparedResidual {
            eval(pack.wq, pack.scales)
            return ((wq: pack.wq, scales: pack.scales, biases: pack.biases), pack.globalScale ?? linear.globalScale)
        }
        if !initMethod.modifiesBaseWeight {
            return ((wq: linear.weight, scales: linear.scales, biases: linear.biases), linear.globalScale)
        }
        if case .quantized(let wq, let sc, let bi) = factors.preparedResidual {
            return ((wq: wq, scales: sc, biases: bi), linear.globalScale)
        }
        let residualDense = factors.residual
            ?? (SpectralLoRAMath.baseDenseWeight(of: linear) - SpectralLoRAMath.factorProduct(a: factors.a, b: factors.b, scale: scale))
        let qOut = MLX.quantized(
            residualDense.asType(computeDType),
            groupSize: linear.groupSize,
            bits: linear.bits,
            mode: linear.mode,
            globalScale: linear.globalScale
        )
        eval(qOut.wq, qOut.scales)
        return ((wq: qOut.wq, scales: qOut.scales, biases: qOut.biases), linear.globalScale)
    }
}

extension QuantizedSpectralLoRALinear {
    static func quantizedFusedLinear(layer: QuantizedLinear, mergedDense: MLXArray) -> QuantizedLinear {
        let computeDType = PEFTLoRAReader.computeType(of: layer)
        let merged = mergedDense.asType(computeDType)
        if layer.mode == .nvfp4, layer.globalScale != nil {
            let pack = QuantAlignedQuantizer.quantize(merged, format: .nvfp4, dtype: computeDType)
            return QuantizedLinear(
                weight: pack.wq,
                bias: layer.bias,
                scales: pack.scales,
                biases: nil,
                groupSize: layer.groupSize,
                bits: layer.bits,
                mode: layer.mode,
                globalScale: pack.globalScale
            )
        }
        return QuantizedLinear(
            weight: merged,
            bias: layer.bias,
            groupSize: layer.groupSize,
            bits: layer.bits,
            mode: layer.mode,
            globalScale: layer.globalScale
        )
    }

    public func materializeDeltaWeight() -> MLXArray {
        let residual = SpectralLoRAMath.baseDenseWeight(of: self)
        return (residual + SpectralLoRAMath.factorProduct(a: loraA, b: loraB, scale: scale)) - baseWeightMatrix
    }

    public func fused() -> Module {
        let residual = SpectralLoRAMath.baseDenseWeight(of: self)
        let merged = residual + SpectralLoRAMath.factorProduct(a: loraA, b: loraB, scale: scale)
        return Self.quantizedFusedLinear(layer: self, mergedDense: merged)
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
}

public final class QuantizedSpectralLoRALinear: QuantizedLinear, SpectralLoRAAdapterLayer {
    public let initMethod: AdapterInitMethod
    public let scale: Float
    private let snapshot: SpectralSnapshot
    @ParameterInfo(key: "lora_a") public var loraA: MLXArray
    @ParameterInfo(key: "lora_b") public var loraB: MLXArray
    public var adapterScale: Float { scale }
    public var loraEnabled: Bool = true
    public var originalWeight: MLXArray { snapshot.originalWeight }
    public var originalScales: MLXArray { snapshot.originalScales ?? scales }
    public var originalBiases: MLXArray? { snapshot.originalBiases }
    public var originalGlobalScale: MLXArray? { snapshot.originalGlobalScale }
    public var initialLoraA: MLXArray { snapshot.initialLoraA }
    public var initialLoraB: MLXArray { snapshot.initialLoraB }

    public var baseWeightMatrix: MLXArray {
        let q = BaseConfiguration.Quantization(groupSize: groupSize, bits: bits, mode: mode)
        return UniversalSourceReader.dequantizeWithGlobalScale(
            originalWeight,
            scales: originalScales,
            biases: originalBiases,
            globalScale: originalGlobalScale,
            quantization: q,
            dtype: .float32
        )
    }

    public convenience init(
        linear: QuantizedLinear,
        rank: Int,
        scale: Float = 10.0,
        initMethod: AdapterInitMethod,
        loftqIterations: Int = 5
    ) throws(BasaltError) {
        guard let fmtInfo = QuantAlignedTargetFormat.from(linear: linear) else {
            throw .invalidRequestStructure(details: "spectral_lora: unsupported QuantizedLinear mode \(linear.mode)")
        }
        let computeDType = PEFTLoRAReader.computeType(of: linear)
        let (qPack, aRaw, bRaw) = try Self.initialQuantizedParts(
            linear: linear,
            spec: SpectralDecomposeSpec(
                format: fmtInfo.format, directGlobalScale: false, rank: rank, scale: scale,
                initMethod: initMethod, loftqIterations: loftqIterations, computeDType: computeDType
            )
        )
        self.init(
            linear: linear,
            scale: scale,
            initMethod: initMethod,
            factors: SpectralPreparedFactors(a: aRaw, b: bRaw, preparedResidual: .custom(qPack))
        )
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let local = keys ?? filterMap(filter: Self.filterLocalParameters).flattened().map(\.0)
        let filtered = local.filter { !SpectralLoRAMath.trainableKeys.contains($0) }
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let targetDType = scales.dtype.isFloatingPoint ? scales.dtype : (x.dtype.isFloatingPoint ? x.dtype : .float32)
        let baseInput = x.asType(targetDType)
        let baseOut = super.callAsFunction(baseInput)
        guard loraEnabled else { return baseOut }
        let z = matmul(matmul(baseInput.asType(loraA.dtype), loraA), loraB)
        return baseOut + (MLXArray(scale) * z).asType(baseOut.dtype)
    }

    init(
        linear: QuantizedLinear,
        scale: Float,
        initMethod: AdapterInitMethod,
        factors: SpectralPreparedFactors
    ) {
        let computeDType = PEFTLoRAReader.computeType(of: linear)
        let (aTyped, bTyped, aInit, bInit) = SpectralLoRALinear.typedInitPair(a: factors.a, b: factors.b, dtype: computeDType)
        let (qRes, resolvedGlobalScale) = Self.resolveQuantizedResidual(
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
