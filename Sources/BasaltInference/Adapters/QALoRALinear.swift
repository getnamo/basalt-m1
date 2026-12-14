import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public protocol QALoRAAdapterLayer: ParameterEfficientLayer {
    var qaGroupSize: Int { get }
    var loraA: MLXArray { get set }
    var loraB: MLXArray { get set }
}

public enum QALoRAMath: Sendable {
    public static let trainableKeys: Set<String> = ["lora_a", "lora_b"]

    public static func poolInput(_ x: MLXArray, groupSize: Int) -> MLXArray {
        let leading = Array(x.shape.dropLast())
        let groups = x.dim(-1) / groupSize
        return mean(x.reshaped(leading + [groups, groupSize]), axis: -1)
    }

    public static func forwardDelta(
        x: MLXArray,
        loraA: MLXArray,
        loraB: MLXArray,
        groupSize: Int,
        scale: Float
    ) -> MLXArray {
        let pooled = poolInput(x.asType(loraA.dtype), groupSize: groupSize)
        return MLXArray(scale) * matmul(matmul(pooled, loraA), loraB)
    }

    public static func materializeDelta(
        loraA: MLXArray,
        loraB: MLXArray,
        groupSize: Int,
        scale: Float
    ) -> MLXArray {
        let groupDelta = (MLXArray(scale / Float(groupSize)) * matmul(loraA.asType(.float32), loraB.asType(.float32))).T
        return MLX.repeated(groupDelta, count: groupSize, axis: -1)
    }

    public static func zeroDequantDelta(
        loraA: MLXArray,
        loraB: MLXArray,
        qaGroupSize: Int,
        targetGroupSize: Int,
        scale: Float
    ) -> MLXArray {
        let deltaZ = (MLXArray(scale / Float(qaGroupSize)) * matmul(loraA.asType(.float32), loraB.asType(.float32))).T
        let ratio = qaGroupSize / max(1, targetGroupSize)
        return ratio > 1 ? MLX.repeated(deltaZ, count: ratio, axis: -1) : deltaZ
    }

    static func initialFactors(
        inputDim: Int,
        outputDim: Int,
        rank: Int,
        groupSize: Int,
        dtype: DType
    ) -> (a: MLXArray, b: MLXArray) {
        let groups = inputDim / groupSize
        let bound = Float(1.0) / Float(max(1, groups)).squareRoot()
        let a = MLXRandom.uniform(low: -bound, high: bound, [groups, rank], dtype: .float32).asType(dtype)
        let b = MLXArray.zeros([rank, outputDim], dtype: dtype)
        eval(a, b)
        return (a, b)
    }
}

public final class QALoRALinear: Linear, QALoRAAdapterLayer {
    public let qaGroupSize: Int
    public let scale: Float
    private let customBase: Linear?
    @ParameterInfo(key: "lora_a") public var loraA: MLXArray
    @ParameterInfo(key: "lora_b") public var loraB: MLXArray
    public var adapterScale: Float { scale }
    public var loraEnabled: Bool = true

    private init(
        validated linear: Linear,
        rank: Int,
        groupSize: Int,
        scale: Float,
        customBase: Linear?
    ) {
        let (outDims, inDims) = linear.shape
        let dtype = PEFTLoRAReader.computeType(of: linear)
        let factors = QALoRAMath.initialFactors(
            inputDim: inDims, outputDim: outDims, rank: rank, groupSize: groupSize, dtype: dtype
        )
        self.qaGroupSize = groupSize
        self.scale = scale
        self.customBase = customBase
        self._loraA.wrappedValue = factors.a
        self._loraB.wrappedValue = factors.b
        super.init(weight: linear.weight, bias: linear.bias)
        customBase?.train(linear.training)
        train(linear.training)
        freeze()
    }

    public convenience init(
        linear: Linear,
        rank: Int,
        groupSize: Int = 64,
        scale: Float = 10.0
    ) throws(BasaltError) {
        let (outDims, inDims) = linear.shape
        try QALoRAConfig(rank: rank, groupSize: groupSize, scale: scale)
            .validate(inputDim: inDims, outputDim: outDims, prefix: "qalora")
        let isCustom = (linear is NF4Linear) || (linear is Raon1GlobalScaledLinear) || (linear is QuantizedLinear)
        self.init(
            validated: linear,
            rank: rank,
            groupSize: groupSize,
            scale: scale,
            customBase: isCustom ? linear : nil
        )
    }

    public static func from(
        linear: Linear,
        rank: Int,
        groupSize: Int = 64,
        scale: Float = 10.0
    ) throws(BasaltError) -> any QALoRAAdapterLayer {
        if let quantized = linear as? QuantizedLinear,
           quantized.globalScale == nil,
           quantized.bias == nil || quantized.mode == .affine {
            return try QuantizedQALoRALinear(linear: quantized, rank: rank, groupSize: groupSize, scale: scale)
        }
        return try QALoRALinear(linear: linear, rank: rank, groupSize: groupSize, scale: scale)
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let local = keys ?? filterMap(filter: Self.filterLocalParameters).flattened().map(\.0)
        let filtered = local.filter { !QALoRAMath.trainableKeys.contains($0) }
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public func materializeDeltaWeight() -> MLXArray {
        QALoRAMath.materializeDelta(loraA: loraA, loraB: loraB, groupSize: qaGroupSize, scale: scale)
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
        let delta = QALoRAMath.forwardDelta(x: x, loraA: loraA, loraB: loraB, groupSize: qaGroupSize, scale: scale)
        return baseOut + delta.asType(baseOut.dtype)
    }
}
