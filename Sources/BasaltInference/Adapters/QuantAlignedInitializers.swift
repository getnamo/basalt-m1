import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public enum QuantAlignedTargetFormat: Sendable, Equatable {
    case affine(bits: Int, groupSize: Int)
    case nf4(groupSize: Int)
    case mxfp4
    case nvfp4

    public var groupSize: Int {
        switch self {
        case .affine(_, let g), .nf4(let g): g
        case .mxfp4: 32
        case .nvfp4: 16
        }
    }

    public var bits: Int {
        switch self {
        case .affine(let b, _): b
        case .nf4, .mxfp4, .nvfp4: 4
        }
    }

    public static func from(linear: Linear) -> (format: QuantAlignedTargetFormat, directGlobalScale: Bool)? {
        if let nf4 = linear as? NF4Linear {
            return (.nf4(groupSize: nf4.groupSize), false)
        }
        if linear is Raon1GlobalScaledLinear {
            return (.nvfp4, true)
        }
        if let ql = linear as? QuantizedLinear {
            switch ql.mode {
            case .affine: return (.affine(bits: ql.bits, groupSize: ql.groupSize), false)
            case .mxfp4: return (.mxfp4, false)
            case .nvfp4: return (.nvfp4, false)
            case .mxfp8: return nil
            }
        }
        return nil
    }
}

public struct QuantizedTensorPack {
    public let wq: MLXArray
    public let scales: MLXArray
    public let biases: MLXArray?
    public let globalScale: MLXArray?
    public let format: QuantAlignedTargetFormat
    public let directGlobalScale: Bool

    public func dequantizeToFloat32() -> MLXArray {
        switch format {
        case .affine(let bits, let groupSize):
            return dequantized(wq, scales: scales, biases: biases, groupSize: groupSize, bits: bits, mode: .affine, dtype: .float32)
        case .nf4(let groupSize):
            return NF4Metal.dequantized(wq, scales: scales, groupSize: groupSize, dtype: .float32)
        case .mxfp4:
            return dequantized(wq, scales: scales, biases: nil, groupSize: 32, bits: 4, mode: .mxfp4, dtype: .float32)
        case .nvfp4:
            let q = BaseConfiguration.Quantization(groupSize: 16, bits: 4, mode: .nvfp4)
            if directGlobalScale {
                return UniversalSourceReader.dequantizeDirectGlobalScale(
                    wq, scales: scales, biases: nil, globalScale: globalScale, quantization: q, dtype: .float32
                )
            }
            return UniversalSourceReader.dequantizeWithGlobalScale(
                wq, scales: scales, biases: nil, globalScale: globalScale, quantization: q, dtype: .float32
            )
        }
    }

    public func arrays(base: String) -> [String: MLXArray] {
        var out: [String: MLXArray] = [base + ".weight": wq, base + ".scales": scales]
        if let biases { out[base + ".biases"] = biases }
        if let globalScale { out[base + ".global_scale"] = globalScale }
        return out
    }
}

public enum QuantAlignedQuantizer {
    public static func quantize(
        _ weight: MLXArray,
        format: QuantAlignedTargetFormat,
        dtype: DType = .bfloat16,
        directGlobalScale: Bool = false
    ) -> QuantizedTensorPack {
        switch format {
        case .affine(let bits, let groupSize):
            let wTyped = weight.asType(dtype)
            let (wq, scales, biases) = MLX.quantized(wTyped, groupSize: groupSize, bits: bits, mode: .affine)
            eval(wq, scales)
            if let biases { eval(biases) }
            return QuantizedTensorPack(wq: wq, scales: scales, biases: biases, globalScale: nil, format: format, directGlobalScale: false)
        case .nf4(let groupSize):
            let (wq, scales) = NF4Metal.quantized(weight.asType(.float32), groupSize: groupSize)
            eval(wq, scales)
            return QuantizedTensorPack(wq: wq, scales: scales, biases: nil, globalScale: nil, format: format, directGlobalScale: false)
        case .mxfp4:
            let (wq, scales, _) = MLX.quantized(weight.asType(dtype), groupSize: 32, bits: 4, mode: .mxfp4)
            eval(wq, scales)
            return QuantizedTensorPack(wq: wq, scales: scales, biases: nil, globalScale: nil, format: format, directGlobalScale: false)
        case .nvfp4:
            return quantizeNVFP4(weight, dtype: dtype, directGlobalScale: directGlobalScale)
        }
    }

    private static func quantizeNVFP4(_ weight: MLXArray, dtype: DType, directGlobalScale: Bool) -> QuantizedTensorPack {
        let w32 = weight.asType(.float32)
        let maxAbs = maximum(abs(w32).max(), MLXArray(Float(1e-12)))
        if directGlobalScale {
            let directGS = (maxAbs / Float(448 * 6)).reshaped([])
            let scaled = (w32 / maximum(directGS, MLXArray(Float(1e-12)))).asType(dtype)
            let (wq, scales, _) = MLX.quantized(scaled, groupSize: 16, bits: 4, mode: .nvfp4)
            eval(wq, scales, directGS)
            return QuantizedTensorPack(wq: wq, scales: scales, biases: nil, globalScale: directGS, format: .nvfp4, directGlobalScale: true)
        }
        let (wq, scales, global) = WeightConverter.quantizedNVFP4(w32.asType(dtype))
        eval(wq, scales, global)
        return QuantizedTensorPack(wq: wq, scales: scales, biases: nil, globalScale: global, format: .nvfp4, directGlobalScale: false)
    }

    static func svdFactors(
        _ matrix: MLXArray,
        rank: Int,
        scale: Float,
        niterSVD: Int,
        seed: UInt64
    ) throws(BasaltError) -> (a: MLXArray, b: MLXArray) {
        guard matrix.ndim == 2, rank > 0 else {
            throw .invalidRequestStructure(details: "rsvd: expected 2D matrix and positive rank, got \(matrix.shape) rank=\(rank)")
        }
        let (outDims, inDims) = (matrix.dim(0), matrix.dim(1))
        let svd = RandomizedSVD.decompose(
            matrix,
            rank: rank,
            oversampling: 8,
            powerIterations: niterSVD,
            seed: seed
        )
        let invRootScale = Float(1.0) / scale.squareRoot()
        let rootS = sqrt(maximum(svd.s, MLXArray(Float(0)))) * invRootScale
        let bCore = (svd.u * rootS.expandedDimensions(axis: 0)).T
        let aCore = (rootS.expandedDimensions(axis: 1) * svd.vt).T
        return padFactors(aCore: aCore, bCore: bCore, inDims: inDims, outDims: outDims, targetRank: rank)
    }

    static func padFactors(
        aCore: MLXArray,
        bCore: MLXArray,
        inDims: Int,
        outDims: Int,
        targetRank: Int
    ) -> (a: MLXArray, b: MLXArray) {
        let activeRank = aCore.dim(1)
        guard targetRank > activeRank else { return (aCore, bCore) }
        let extra = targetRank - activeRank
        let aPad = concatenated([aCore, MLXArray.zeros([inDims, extra], dtype: .float32)], axis: 1)
        let bPad = concatenated([bCore, MLXArray.zeros([extra, outDims], dtype: .float32)], axis: 0)
        return (aPad, bPad)
    }
}

public enum LoftQInitializer: Sendable {
    public static func decompose(
        weight: MLXArray,
        format: QuantAlignedTargetFormat,
        config: LoftQConfig = LoftQConfig(),
        dtype: DType = .bfloat16,
        directGlobalScale: Bool = false
    ) throws(BasaltError) -> (packed: QuantizedTensorPack, a: MLXArray, b: MLXArray) {
        try config.validate(prefix: "loftq")
        guard weight.ndim == 2 else {
            throw .invalidRequestStructure(details: "loftq: expected 2D weight matrix, got \(weight.shape)")
        }
        let w = weight.asType(.float32)
        let (outDims, inDims) = (w.dim(0), w.dim(1))
        guard inDims.isMultiple(of: format.groupSize) else {
            throw .invalidRequestStructure(details: "loftq: inputDim \(inDims) must be divisible by groupSize \(format.groupSize)")
        }
        var a = MLXArray.zeros([inDims, config.rank], dtype: .float32)
        var b = MLXArray.zeros([config.rank, outDims], dtype: .float32)
        var best: (packed: QuantizedTensorPack, a: MLXArray, b: MLXArray, err: Float)?
        for iter in 0 ..< config.iterations {
            let target = iter == 0 ? w : (w - SpectralLoRAMath.factorProduct(a: a, b: b, scale: config.scale))
            let packed = QuantAlignedQuantizer.quantize(target, format: format, dtype: dtype, directGlobalScale: directGlobalScale)
            let qDense = packed.dequantizeToFloat32()
            (a, b) = try QuantAlignedQuantizer.svdFactors(
                w - qDense,
                rank: config.rank,
                scale: config.scale,
                niterSVD: config.niterSVD,
                seed: config.seed &+ UInt64(iter)
            )
            let approx = qDense + SpectralLoRAMath.factorProduct(a: a, b: b, scale: config.scale)
            let errTensor = sqrt(mean(square(w - approx)))
            eval(errTensor, a, b)
            let err = errTensor.item(Float.self)
            if best == nil || (err.isFinite && err <= best!.err) {
                best = (packed, a, b, err)
            }
        }
        guard let best else {
            throw .invalidRequestStructure(details: "loftq: failed to quantize weight")
        }
        return (best.packed, best.a, best.b)
    }
}

public struct QuantAlignedDecomposeOptions: Sendable, Equatable {
    public var rank: Int
    public var scale: Float
    public var niterSVD: Int
    public var seed: UInt64
    public var dtype: DType
    public var directGlobalScale: Bool

    public init(
        rank: Int = 16,
        scale: Float = 10.0,
        niterSVD: Int = 4,
        seed: UInt64 = 42,
        dtype: DType = .bfloat16,
        directGlobalScale: Bool = false
    ) {
        self.rank = rank
        self.scale = scale
        self.niterSVD = niterSVD
        self.seed = seed
        self.dtype = dtype
        self.directGlobalScale = directGlobalScale
    }
}

public enum QPiSSAInitializer: Sendable {
    public static func decompose(
        weight: MLXArray,
        format: QuantAlignedTargetFormat,
        options: QuantAlignedDecomposeOptions = QuantAlignedDecomposeOptions()
    ) throws(BasaltError) -> (packed: QuantizedTensorPack, a: MLXArray, b: MLXArray) {
        guard weight.ndim == 2 else {
            throw .invalidRequestStructure(details: "qpissa: expected 2D weight matrix, got \(weight.shape)")
        }
        let w = weight.asType(.float32)
        let inDims = w.dim(1)
        guard inDims.isMultiple(of: format.groupSize) else {
            throw .invalidRequestStructure(details: "qpissa: inputDim \(inDims) must be divisible by groupSize \(format.groupSize)")
        }
        let (a, b) = try QuantAlignedQuantizer.svdFactors(
            w, rank: options.rank, scale: options.scale, niterSVD: options.niterSVD, seed: options.seed
        )
        let residual = w - SpectralLoRAMath.factorProduct(a: a, b: b, scale: options.scale)
        let packed = QuantAlignedQuantizer.quantize(
            residual, format: format, dtype: options.dtype, directGlobalScale: options.directGlobalScale
        )
        eval(a, b)
        return (packed, a, b)
    }
}
