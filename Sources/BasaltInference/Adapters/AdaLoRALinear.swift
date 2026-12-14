import Foundation
import MLX
import MLXNN
import MLXLMCommon
import BasaltCore

public final class AdaLoRALinear: Linear, AdaLoRAAdapterLayer {
    @ParameterInfo(key: "lora_a") public var loraA: MLXArray
    @ParameterInfo(key: "lora_b") public var loraB: MLXArray
    @ParameterInfo(key: "lora_e") public var loraE: MLXArray
    public var rankMask: MLXArray
    public let initRank: Int
    public let referenceRank: Int
    public private(set) var activeRank: Int
    public let adapterScale: Float
    public let activeRankScaling: Bool
    public var loraEnabled: Bool = true

    public var effectiveAdapterScale: Float {
        activeRankScaling ? adapterScale * Float(referenceRank) / Float(max(activeRank, 1)) : adapterScale
    }

    private init(
        validated linear: Linear,
        rank: Int,
        referenceRank: Int,
        scale: Float,
        activeRankScaling: Bool,
        skipRandomInit: Bool
    ) {
        let (outputDims, inputDims) = linear.shape
        let initWeights = AdaLoRAMath.initialTriplets(
            inputDims: inputDims,
            outputDims: outputDims,
            rank: rank,
            skipRandomInit: skipRandomInit
        )
        self._loraA.wrappedValue = initWeights.a
        self._loraB.wrappedValue = initWeights.b
        self._loraE.wrappedValue = initWeights.e
        self.rankMask = MLXArray.ones([rank], dtype: .float32)
        self.initRank = rank
        self.referenceRank = max(1, referenceRank)
        self.activeRank = rank
        self.adapterScale = scale
        self.activeRankScaling = activeRankScaling
        super.init(weight: linear.weight, bias: linear.bias)
        train(linear.training)
        freeze()
    }

    public convenience init(
        linear: Linear,
        rank: Int,
        scale: Float = 10.0,
        activeRankScaling: Bool = true,
        referenceRank: Int? = nil,
        skipRandomInit: Bool = false
    ) throws(BasaltError) {
        try AdaLoRAMath.validate(rank: rank, scale: scale)
        self.init(
            validated: linear,
            rank: rank,
            referenceRank: referenceRank ?? rank,
            scale: scale,
            activeRankScaling: activeRankScaling,
            skipRandomInit: skipRandomInit
        )
    }

    public static func from(
        linear: Linear,
        rank: Int,
        scale: Float = 10.0,
        activeRankScaling: Bool = true,
        referenceRank: Int? = nil,
        skipRandomInit: Bool = false
    ) throws(BasaltError) -> any AdaLoRAAdapterLayer {
        if let quantized = linear as? QuantizedLinear {
            return try QuantizedAdaLoRALinear(
                linear: quantized,
                rank: rank,
                scale: scale,
                activeRankScaling: activeRankScaling,
                referenceRank: referenceRank,
                skipRandomInit: skipRandomInit
            )
        }
        return try AdaLoRALinear(
            linear: linear,
            rank: rank,
            scale: scale,
            activeRankScaling: activeRankScaling,
            referenceRank: referenceRank,
            skipRandomInit: skipRandomInit
        )
    }

    public func setActiveRank(_ rank: Int) {
        activeRank = max(1, min(initRank, rank))
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let local = keys ?? filterMap(filter: Self.filterLocalParameters).flattened().map(\.0)
        let filtered = local.filter { !AdaLoRAMath.trainableKeys.contains($0) }
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public override func describeExtra(_ indent: Int) -> String {
        let (outputDims, inputDims) = shape
        return "(inputDimensions=\(inputDims), outputDimensions=\(outputDims), initRank=\(initRank), activeRank=\(activeRank), scale=\(effectiveAdapterScale))"
    }

    public func materializeDeltaWeight() -> MLXArray {
        AdaLoRAMath.materializeDelta(loraA: loraA, loraB: loraB, loraE: loraE, rankMask: rankMask)
    }

    public func fused() -> Module {
        let delta = (effectiveAdapterScale * materializeDeltaWeight()).asType(weight.dtype)
        return Linear(weight: weight + delta, bias: bias)
    }

    public func reverted() -> Module {
        Linear(weight: weight, bias: bias)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let y = super.callAsFunction(x.asType(weight.dtype))
        if !loraEnabled { return y }
        let z = AdaLoRAMath.forward(x, loraA: loraA, loraB: loraB, loraE: loraE, rankMask: rankMask)
        return y + (effectiveAdapterScale * z).asType(y.dtype)
    }
}

public final class QuantizedAdaLoRALinear: QuantizedLinear, AdaLoRAAdapterLayer {
    @ParameterInfo(key: "lora_a") public var loraA: MLXArray
    @ParameterInfo(key: "lora_b") public var loraB: MLXArray
    @ParameterInfo(key: "lora_e") public var loraE: MLXArray
    public var rankMask: MLXArray
    public let initRank: Int
    public let referenceRank: Int
    public private(set) var activeRank: Int
    public let adapterScale: Float
    public let activeRankScaling: Bool
    public var loraEnabled: Bool = true

    public var effectiveAdapterScale: Float {
        activeRankScaling ? adapterScale * Float(referenceRank) / Float(max(activeRank, 1)) : adapterScale
    }

    public convenience init(
        linear: QuantizedLinear,
        rank: Int,
        scale: Float = 10.0,
        activeRankScaling: Bool = true,
        referenceRank: Int? = nil,
        skipRandomInit: Bool = false
    ) throws(BasaltError) {
        try AdaLoRAMath.validate(rank: rank, scale: scale)
        self.init(
            validated: linear,
            rank: rank,
            referenceRank: referenceRank ?? rank,
            scale: scale,
            activeRankScaling: activeRankScaling,
            skipRandomInit: skipRandomInit
        )
    }

    public func setActiveRank(_ rank: Int) {
        activeRank = max(1, min(initRank, rank))
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let local = keys ?? filterMap(filter: Self.filterLocalParameters).flattened().map(\.0)
        let filtered = local.filter { !AdaLoRAMath.trainableKeys.contains($0) }
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public override func describeExtra(_ indent: Int) -> String {
        let (outputDims, inputDims) = shape
        return "(inputDimensions=\(inputDims), outputDimensions=\(outputDims), initRank=\(initRank), activeRank=\(activeRank), scale=\(effectiveAdapterScale))"
    }

    public func materializeDeltaWeight() -> MLXArray {
        AdaLoRAMath.materializeDelta(loraA: loraA, loraB: loraB, loraE: loraE, rankMask: rankMask)
    }

    public func fused() -> Module {
        let delta = effectiveAdapterScale * materializeDeltaWeight()
        return BasisLayerSupport.fusedQuantizedLinear(
            self,
            extras: QuantizedAdapterExtras(bias: bias, globalScale: globalScale),
            deltaWeight: delta
        )
    }

    public func reverted() -> Module {
        QuantizedLinear(
            weight: weight,
            bias: bias,
            scales: scales,
            biases: biases,
            groupSize: groupSize,
            bits: bits,
            mode: mode,
            globalScale: globalScale
        )
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let targetDType = scales.dtype.isFloatingPoint ? scales.dtype : (x.dtype.isFloatingPoint ? x.dtype : .float32)
        let y = super.callAsFunction(x.asType(targetDType))
        if !loraEnabled { return y }
        let z = AdaLoRAMath.forward(x, loraA: loraA, loraB: loraB, loraE: loraE, rankMask: rankMask)
        return y + (effectiveAdapterScale * z).asType(y.dtype)
    }

    private init(
        validated linear: QuantizedLinear,
        rank: Int,
        referenceRank: Int,
        scale: Float,
        activeRankScaling: Bool,
        skipRandomInit: Bool
    ) {
        let (outputDims, inputDims) = linear.shape
        let initWeights = AdaLoRAMath.initialTriplets(
            inputDims: inputDims,
            outputDims: outputDims,
            rank: rank,
            skipRandomInit: skipRandomInit
        )
        self._loraA.wrappedValue = initWeights.a
        self._loraB.wrappedValue = initWeights.b
        self._loraE.wrappedValue = initWeights.e
        self.rankMask = MLXArray.ones([rank], dtype: .float32)
        self.initRank = rank
        self.referenceRank = max(1, referenceRank)
        self.activeRank = rank
        self.adapterScale = scale
        self.activeRankScaling = activeRankScaling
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
