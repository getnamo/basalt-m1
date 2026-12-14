import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public final class QuantizedQALoRALinear: QuantizedLinear, QALoRAAdapterLayer {
    public let qaGroupSize: Int
    public let scale: Float
    @ParameterInfo(key: "lora_a") public var loraA: MLXArray
    @ParameterInfo(key: "lora_b") public var loraB: MLXArray
    public var adapterScale: Float { scale }
    public var loraEnabled: Bool = true

    public var supportsZeroDequantMerge: Bool {
        mode == .affine && biases != nil && qaGroupSize >= groupSize && qaGroupSize.isMultiple(of: groupSize)
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let local = keys ?? filterMap(filter: Self.filterLocalParameters).flattened().map(\.0)
        let filtered = local.filter { !QALoRAMath.trainableKeys.contains($0) }
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public func materializeDeltaWeight() -> MLXArray {
        QALoRAMath.materializeDelta(loraA: loraA, loraB: loraB, groupSize: qaGroupSize, scale: scale)
    }

    public func fusedZeroDequant() throws(BasaltError) -> QuantizedLinear {
        guard mode == .affine, let biases else {
            throw .invalidRequestStructure(details: "qalora: zero-dequant merge requires affine quantized weights with per-group biases")
        }
        guard qaGroupSize >= groupSize, qaGroupSize.isMultiple(of: groupSize) else {
            throw .invalidRequestStructure(details: "qalora: zero-dequant merge requires QA groupSize \(qaGroupSize) divisible by quant groupSize \(groupSize)")
        }
        let deltaZ = QALoRAMath.zeroDequantDelta(
            loraA: loraA, loraB: loraB, qaGroupSize: qaGroupSize, targetGroupSize: groupSize, scale: scale
        )
        let mergedBiases = (biases.asType(.float32) + deltaZ).asType(biases.dtype)
        eval(mergedBiases)
        return QuantizedLinear(
            weight: weight,
            bias: bias,
            scales: scales,
            biases: mergedBiases,
            groupSize: groupSize,
            bits: bits,
            mode: mode,
            globalScale: globalScale
        )
    }

    public func fused() -> Module {
        if supportsZeroDequantMerge, let exact = try? fusedZeroDequant() {
            return exact
        }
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
        let delta = QALoRAMath.forwardDelta(
            x: baseInput, loraA: loraA, loraB: loraB, groupSize: qaGroupSize, scale: scale
        )
        return baseOut + delta.asType(baseOut.dtype)
    }

    public init(
        linear: QuantizedLinear,
        rank: Int,
        groupSize: Int = 64,
        scale: Float = 10.0
    ) throws(BasaltError) {
        let (outDims, inDims) = linear.shape
        try QALoRAConfig(rank: rank, groupSize: groupSize, scale: scale)
            .validate(inputDim: inDims, outputDim: outDims, prefix: "qalora")
        let dtype = PEFTLoRAReader.computeType(of: linear)
        let factors = QALoRAMath.initialFactors(
            inputDim: inDims, outputDim: outDims, rank: rank, groupSize: groupSize, dtype: dtype
        )
        self.qaGroupSize = groupSize
        self.scale = scale
        self._loraA.wrappedValue = factors.a
        self._loraB.wrappedValue = factors.b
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
