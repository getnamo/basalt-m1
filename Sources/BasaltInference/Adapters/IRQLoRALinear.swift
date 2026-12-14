import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public protocol IRQLoRAAdapterLayer: ParameterEfficientLayer {
    var loraA: MLXArray { get set }
    var loraB: MLXArray { get set }
    var ircGamma: MLXArray { get set }
    var enableIRC: Bool { get }
}

public enum IRQLoRAMath: Sendable {
    public static let trainableKeys: Set<String> = ["lora_a", "lora_b", "irc_gamma"]

    enum PoolPlan {
        case identity
        case divisibleDown(stride: Int)
        case divisibleUp(repeatCount: Int)
        case generalDown(gatherIndices: MLXArray, weights: MLXArray, maxWidth: Int, outDims: Int)
        case generalUp(gatherIndices: MLXArray)

        static func build(inputDim: Int, outputDim: Int) -> PoolPlan {
            if inputDim == outputDim { return .identity }
            if inputDim > outputDim, inputDim.isMultiple(of: outputDim) {
                return .divisibleDown(stride: inputDim / outputDim)
            }
            if outputDim > inputDim, outputDim.isMultiple(of: inputDim) {
                return .divisibleUp(repeatCount: outputDim / inputDim)
            }
            if inputDim > outputDim {
                var bins = Array(repeating: [Int](), count: outputDim)
                for j in 0 ..< inputDim {
                    bins[(j * outputDim) / inputDim].append(j)
                }
                let maxW = max(1, bins.map(\.count).max() ?? 1)
                var idxFlat: [Int32] = []
                var wFlat: [Float] = []
                idxFlat.reserveCapacity(outputDim * maxW)
                wFlat.reserveCapacity(outputDim * maxW)
                for bin in bins {
                    let inv = bin.isEmpty ? Float(0) : Float(1.0) / Float(bin.count)
                    for slot in 0 ..< maxW {
                        if slot < bin.count {
                            idxFlat.append(Int32(bin[slot]))
                            wFlat.append(inv)
                        } else {
                            idxFlat.append(0)
                            wFlat.append(0)
                        }
                    }
                }
                return .generalDown(
                    gatherIndices: MLXArray(idxFlat, [outputDim * maxW]),
                    weights: MLXArray(wFlat, [outputDim, maxW]),
                    maxWidth: maxW,
                    outDims: outputDim
                )
            }
            let upIdx = (0 ..< outputDim).map { Int32(($0 * inputDim) / outputDim) }
            return .generalUp(gatherIndices: MLXArray(upIdx, [outputDim]))
        }

        func apply(_ x: MLXArray) -> MLXArray {
            let leading = Array(x.shape.dropLast())
            switch self {
            case .identity:
                return x
            case .divisibleDown(let stride):
                let groups = x.dim(-1) / stride
                return mean(x.reshaped(leading + [groups, stride]), axis: -1)
            case .divisibleUp(let repeatCount):
                return MLX.repeated(x, count: repeatCount, axis: -1)
            case .generalDown(let indices, let weights, let maxWidth, let outDims):
                let gathered = x.take(indices, axis: -1).reshaped(leading + [outDims, maxWidth])
                return sum(gathered * weights.asType(x.dtype), axis: -1)
            case .generalUp(let indices):
                return x.take(indices, axis: -1)
            }
        }
    }

    public static func elasticPool(_ x: MLXArray, inputDim: Int, outputDim: Int) -> MLXArray {
        PoolPlan.build(inputDim: inputDim, outputDim: outputDim).apply(x)
    }

    public static func ircDenseMatrix(inputDim: Int, outputDim: Int, gamma: MLXArray) -> MLXArray {
        let g = gamma.asType(.float32).reshaped([])
        if inputDim == outputDim {
            return MLXArray.eye(outputDim, dtype: .float32) * g
        }
        if inputDim > outputDim {
            var rows = [Int32](repeating: 0, count: inputDim)
            var counts = [Int](repeating: 0, count: outputDim)
            for j in 0 ..< inputDim {
                let row = (j * outputDim) / inputDim
                rows[j] = Int32(row)
                counts[row] += 1
            }
            let colWeights = (0 ..< inputDim).map { Float(1.0) / Float(max(1, counts[Int(rows[$0])])) }
            let rowIdx = MLXArray(rows, [1, inputDim])
            let rowGrid = MLXArray(0 ..< Int32(outputDim)).reshaped([outputDim, 1])
            let mask = (rowGrid .== rowIdx).asType(.float32)
            return mask * MLXArray(colWeights, [1, inputDim]) * g
        }
        let cols = (0 ..< outputDim).map { Int32(($0 * inputDim) / outputDim) }
        let colIdx = MLXArray(cols, [outputDim, 1])
        let colGrid = MLXArray(0 ..< Int32(inputDim)).reshaped([1, inputDim])
        return (colGrid .== colIdx).asType(.float32) * g
    }

    public static func materializeDelta(
        loraA: MLXArray,
        loraB: MLXArray,
        ircGamma: MLXArray?,
        scale: Float
    ) -> MLXArray {
        let inDim = loraA.dim(0)
        let outDim = loraB.dim(1)
        let loraPart = SpectralLoRAMath.factorProduct(a: loraA, b: loraB, scale: scale)
        guard let ircGamma else { return loraPart }
        return loraPart + ircDenseMatrix(inputDim: inDim, outputDim: outDim, gamma: ircGamma)
    }
}

public final class IRQLoRALinear: Linear, IRQLoRAAdapterLayer {
    public let scale: Float
    public let enableIRC: Bool
    private let customBase: Linear?
    private let poolPlan: IRQLoRAMath.PoolPlan
    @ParameterInfo(key: "lora_a") public var loraA: MLXArray
    @ParameterInfo(key: "lora_b") public var loraB: MLXArray
    @ParameterInfo(key: "irc_gamma") public var ircGamma: MLXArray
    public var adapterScale: Float { scale }
    public var loraEnabled: Bool = true

    private init(
        validated linear: Linear,
        rank: Int,
        scale: Float,
        enableIRC: Bool,
        customBase: Linear?
    ) {
        let (outDims, inDims) = linear.shape
        let dtype = PEFTLoRAReader.computeType(of: linear)
        let bound = Float(1.0) / Float(max(1, inDims)).squareRoot()
        let a = MLXRandom.uniform(low: -bound, high: bound, [inDims, rank], dtype: .float32).asType(dtype)
        let b = MLXArray.zeros([rank, outDims], dtype: dtype)
        let gamma = MLXArray.zeros([1], dtype: dtype)
        eval(a, b, gamma)
        self.scale = scale
        self.enableIRC = enableIRC
        self.customBase = customBase
        self.poolPlan = IRQLoRAMath.PoolPlan.build(inputDim: inDims, outputDim: outDims)
        self._loraA.wrappedValue = a
        self._loraB.wrappedValue = b
        self._ircGamma.wrappedValue = gamma
        super.init(weight: linear.weight, bias: linear.bias)
        customBase?.train(linear.training)
        train(linear.training)
        freeze()
    }

    public convenience init(
        linear: Linear,
        rank: Int,
        scale: Float = 10.0,
        enableIRC: Bool = true
    ) throws(BasaltError) {
        try AdapterMethod.lora(rank: rank, scale: scale).validate(prefix: "ir_qlora")
        let isCustom = (linear is NF4Linear) || (linear is Raon1GlobalScaledLinear) || (linear is QuantizedLinear)
        self.init(
            validated: linear, rank: rank, scale: scale, enableIRC: enableIRC, customBase: isCustom ? linear : nil
        )
    }

    public static func from(
        linear: Linear,
        rank: Int,
        scale: Float = 10.0,
        enableIRC: Bool = true
    ) throws(BasaltError) -> any IRQLoRAAdapterLayer {
        if let quantized = linear as? QuantizedLinear,
           quantized.globalScale == nil,
           quantized.bias == nil || quantized.mode == .affine {
            return try QuantizedIRQLoRALinear(linear: quantized, rank: rank, scale: scale, enableIRC: enableIRC)
        }
        return try IRQLoRALinear(linear: linear, rank: rank, scale: scale, enableIRC: enableIRC)
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let local = keys ?? filterMap(filter: Self.filterLocalParameters).flattened().map(\.0)
        let filtered = local.filter { !IRQLoRAMath.trainableKeys.contains($0) }
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public func materializeDeltaWeight() -> MLXArray {
        IRQLoRAMath.materializeDelta(loraA: loraA, loraB: loraB, ircGamma: enableIRC ? ircGamma : nil, scale: scale)
    }

    public func fused() -> Module {
        BasisLayerSupport.fusedCustomBaseLinear(
            linear: self,
            customBase: customBase,
            deltaWeight: materializeDeltaWeight()
        )
    }

    public func reverted() -> Module {
        customBase ?? Linear(weight: weight, bias: bias)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let baseOut: MLXArray = if let customBase {
            customBase(x)
        } else {
            super.callAsFunction(x.asType(weight.dtype))
        }
        guard loraEnabled else { return baseOut }
        let xTyped = x.asType(loraA.dtype)
        var delta = MLXArray(scale) * matmul(matmul(xTyped, loraA), loraB)
        if enableIRC {
            delta = delta + ircGamma.asType(xTyped.dtype) * poolPlan.apply(xTyped)
        }
        return baseOut + delta.asType(baseOut.dtype)
    }
}

public final class QuantizedIRQLoRALinear: QuantizedLinear, IRQLoRAAdapterLayer {
    public let scale: Float
    public let enableIRC: Bool
    private let poolPlan: IRQLoRAMath.PoolPlan
    @ParameterInfo(key: "lora_a") public var loraA: MLXArray
    @ParameterInfo(key: "lora_b") public var loraB: MLXArray
    @ParameterInfo(key: "irc_gamma") public var ircGamma: MLXArray
    public var adapterScale: Float { scale }
    public var loraEnabled: Bool = true

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let local = keys ?? filterMap(filter: Self.filterLocalParameters).flattened().map(\.0)
        let filtered = local.filter { !IRQLoRAMath.trainableKeys.contains($0) }
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public func materializeDeltaWeight() -> MLXArray {
        IRQLoRAMath.materializeDelta(loraA: loraA, loraB: loraB, ircGamma: enableIRC ? ircGamma : nil, scale: scale)
    }

    public func fused() -> Module {
        let base = SpectralLoRAMath.baseDenseWeight(of: self)
        return BasisLayerSupport.fusedQuantizedMergedLinear(self, merged: base + materializeDeltaWeight())
    }

    public func reverted() -> Module {
        QuantizedLinear(
            weight: weight, bias: bias, scales: scales, biases: biases,
            groupSize: groupSize, bits: bits, mode: mode, globalScale: globalScale
        )
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let targetDType = scales.dtype.isFloatingPoint ? scales.dtype : (x.dtype.isFloatingPoint ? x.dtype : .float32)
        let baseInput = x.asType(targetDType)
        let baseOut = super.callAsFunction(baseInput)
        guard loraEnabled else { return baseOut }
        let xTyped = baseInput.asType(loraA.dtype)
        var delta = MLXArray(scale) * matmul(matmul(xTyped, loraA), loraB)
        if enableIRC {
            delta = delta + ircGamma.asType(xTyped.dtype) * poolPlan.apply(xTyped)
        }
        return baseOut + delta.asType(baseOut.dtype)
    }

    public init(
        linear: QuantizedLinear,
        rank: Int,
        scale: Float = 10.0,
        enableIRC: Bool = true
    ) throws(BasaltError) {
        try AdapterMethod.lora(rank: rank, scale: scale).validate(prefix: "ir_qlora")
        let (outDims, inDims) = linear.shape
        let dtype = PEFTLoRAReader.computeType(of: linear)
        let bound = Float(1.0) / Float(max(1, inDims)).squareRoot()
        let a = MLXRandom.uniform(low: -bound, high: bound, [inDims, rank], dtype: .float32).asType(dtype)
        let b = MLXArray.zeros([rank, outDims], dtype: dtype)
        let gamma = MLXArray.zeros([1], dtype: dtype)
        eval(a, b, gamma)
        self.scale = scale
        self.enableIRC = enableIRC
        self.poolPlan = IRQLoRAMath.PoolPlan.build(inputDim: inDims, outputDim: outDims)
        self._loraA.wrappedValue = a
        self._loraB.wrappedValue = b
        self._ircGamma.wrappedValue = gamma
        super.init(
            weight: linear.weight,
            bias: linear.bias,
            scales: linear.scales,
            biases: linear.biases,
            groupSize: linear.groupSize,
            bits: linear.bits,
            mode: linear.mode,
            globalScale: linear.globalScale
        )
        train(linear.training)
        freeze()
    }
}
