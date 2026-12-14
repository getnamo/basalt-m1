import Foundation
import MLX
import MLXNN
import Synchronization
import BasaltCore

public enum BitFitMath: Sendable {
    public static let trainableKeys: Set<String> = ["delta_bias"]

    static func mergedBias(originalBias: MLXArray?, deltaBias: MLXArray, fallbackDType: DType) -> MLXArray? {
        let shift = deltaBias.asType(.float32)
        if let originalBias {
            return (originalBias.asType(.float32) + shift).asType(originalBias.dtype)
        }
        let maxAbs = abs(shift).max().item(Float.self)
        guard maxAbs > 0 else { return nil }
        return shift.asType(fallbackDType)
    }

    static func wrappedModule(linear: Linear, config: BitFitConfig) throws(BasaltError) -> any ParameterEfficientLayer {
        if config.mode == .existingOnly, linear.bias == nil {
            throw .invalidRequestStructure(details: "bitfit (existing-only): target layer has no bias parameter")
        }
        if let quantized = linear as? QuantizedLinear {
            return try QuantizedBitFitLinear(linear: quantized, config: config)
        }
        if linear is any Quantized {
            throw .invalidRequestStructure(details: "bitfit: unsupported quantized linear layer \(type(of: linear))")
        }
        return try BitFitLinear(linear: linear, config: config)
    }
}

public final class BitFitLinear: Linear, ParameterEfficientLayer {
    public let config: BitFitConfig
    public let adapterScale: Float = 1.0
    public var loraEnabled: Bool = true
    public let hadOriginalBias: Bool
    @ParameterInfo(key: "delta_bias") public var deltaBias: MLXArray

    public init(linear: Linear, config: BitFitConfig) throws(BasaltError) {
        let (outDim, inDim) = linear.shape
        try config.validate(inputDim: inDim, outputDim: outDim, prefix: "bitfit")
        if config.mode == .existingOnly, linear.bias == nil {
            throw .invalidRequestStructure(details: "bitfit (existing-only): layer has no bias parameter")
        }
        self.config = config
        self.hadOriginalBias = linear.bias != nil
        self._deltaBias.wrappedValue = MLXArray.zeros([outDim], dtype: .float32)
        super.init(weight: linear.weight, bias: linear.bias)
        train(linear.training)
        freeze()
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let filtered = BasisLayerSupport.nonTrainableLocalKeys(in: self, trainableKeys: BitFitMath.trainableKeys, explicitKeys: keys)
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public func materializeDeltaWeight() -> MLXArray {
        let (outDim, inDim) = shape
        return MLXArray.zeros([outDim, inDim], dtype: .float32)
    }

    public func mergedBiasVector() -> MLXArray? {
        BitFitMath.mergedBias(originalBias: bias, deltaBias: deltaBias, fallbackDType: weight.dtype)
    }

    public func fused() -> Module {
        Linear(weight: weight, bias: mergedBiasVector())
    }

    public func reverted() -> Module {
        Linear(weight: weight, bias: hadOriginalBias ? bias : nil)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let y = super.callAsFunction(x.asType(weight.dtype))
        guard loraEnabled else { return y }
        return y + deltaBias.asType(y.dtype)
    }
}

public final class QuantizedBitFitLinear: QuantizedLinear, ParameterEfficientLayer {
    public let config: BitFitConfig
    public let adapterScale: Float = 1.0
    public var loraEnabled: Bool = true
    public let hadOriginalBias: Bool
    @ParameterInfo(key: "delta_bias") public var deltaBias: MLXArray
    private let baseExtras: QuantizedAdapterExtras

    public init(linear: QuantizedLinear, config: BitFitConfig) throws(BasaltError) {
        let (outDim, inDim) = linear.shape
        try config.validate(inputDim: inDim, outputDim: outDim, prefix: "bitfit")
        if config.mode == .existingOnly, linear.bias == nil {
            throw .invalidRequestStructure(details: "bitfit (existing-only): layer has no bias parameter")
        }
        self.config = config
        self.hadOriginalBias = linear.bias != nil
        self.baseExtras = QuantizedAdapterExtras(bias: linear.bias, globalScale: linear.globalScale)
        self._deltaBias.wrappedValue = MLXArray.zeros([outDim], dtype: .float32)
        super.init(weight: linear.weight, scales: linear.scales, biases: linear.biases, groupSize: linear.groupSize, bits: linear.bits, mode: linear.mode)
        train(linear.training)
        freeze()
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let filtered = BasisLayerSupport.nonTrainableLocalKeys(in: self, trainableKeys: BitFitMath.trainableKeys, explicitKeys: keys)
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public func materializeDeltaWeight() -> MLXArray {
        let (outDim, inDim) = shape
        return MLXArray.zeros([outDim, inDim], dtype: .float32)
    }

    public func mergedBiasVector() -> MLXArray? {
        BitFitMath.mergedBias(
            originalBias: baseExtras.bias,
            deltaBias: deltaBias,
            fallbackDType: PEFTLoRAReader.computeType(of: self)
        )
    }

    public func fused() -> Module {
        BasisLayerSupport.fusedQuantizedLinear(
            self,
            extras: baseExtras,
            deltaWeight: nil,
            overrideBias: mergedBiasVector()
        )
    }

    public func reverted() -> Module {
        QuantizedLinear(
            weight: weight,
            bias: hadOriginalBias ? baseExtras.bias : nil,
            scales: scales,
            biases: biases,
            groupSize: groupSize,
            bits: bits,
            mode: mode,
            globalScale: baseExtras.globalScale
        )
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let baseInput = BasisLayerSupport.quantizedForwardInput(x, scales: scales)
        let y = baseExtras.apply(to: super.callAsFunction(baseInput))
        guard loraEnabled else { return y }
        return y + deltaBias.asType(y.dtype)
    }
}

public protocol DiffPruningLayer: SparseCOOExportable {
    var logAlpha: MLXArray { get }
    var diffDelta: MLXArray { get }
    var l0PenaltyWeight: Float { get }
}

public enum DiffPruningMath: Sendable {
    public static let gamma: Float = -0.1
    public static let zeta: Float = 1.1
    public static let tau: Float = 2.0 / 3.0
    public static let l0Offset: Float = (2.0 / 3.0) * log(Float(0.1) / Float(1.1))
    public static let trainableKeys: Set<String> = ["diff_delta", "log_alpha"]
    private static let stochasticSeed = Mutex<UInt64>(0x9E37_79B9_7F4A_7C15)

    public static func deterministicGate(_ logAlpha: MLXArray) -> MLXArray {
        let stretched = sigmoid(logAlpha.asType(.float32)) * (zeta - gamma) + gamma
        return MLX.clip(stretched, min: Float(0), max: Float(1))
    }

    public static func stochasticGate(_ logAlpha: MLXArray) -> MLXArray {
        let seed = stochasticSeed.withLock { current in
            current &+= 0x9E37_79B9_7F4A_7C15
            return current
        }
        let u = MLXRandom.uniform(
            low: Float(1e-6),
            high: Float(1.0 - 1e-6),
            logAlpha.shape,
            dtype: .float32,
            key: MLXRandom.key(seed)
        )
        let noise = log(u) - log(Float(1.0) - u)
        let s = sigmoid((logAlpha.asType(.float32) + noise) / tau)
        return MLX.clip(s * (zeta - gamma) + gamma, min: Float(0), max: Float(1))
    }

    public static func activeDelta(diffDelta: MLXArray, logAlpha: MLXArray, scale: Float, training: Bool) -> MLXArray {
        let gate = training ? stochasticGate(logAlpha) : deterministicGate(logAlpha)
        return MLXArray(scale) * diffDelta.asType(.float32) * gate
    }

    public static func expectedL0(_ logAlpha: MLXArray) -> MLXArray {
        sigmoid(logAlpha.asType(.float32) - l0Offset)
    }

    public static func hasLayers(in model: Module) -> Bool {
        model.leafModules().flattened().contains { $0.1 is any DiffPruningLayer }
    }

    public static func applyingL0(to loss: MLXArray, in model: Module) -> MLXArray {
        guard hasLayers(in: model) else { return loss }
        return loss + l0Loss(in: model)
    }

    public static func l0Loss(in model: Module) -> MLXArray {
        var totalElements = 0
        var weightedSum = MLXArray(Float(0))
        for (_, mod) in model.leafModules().flattened() {
            guard let layer = mod as? any DiffPruningLayer, layer.l0PenaltyWeight > 0 else { continue }
            let count = layer.logAlpha.size
            let expected = expectedL0(layer.logAlpha).sum()
            weightedSum = weightedSum + MLXArray(layer.l0PenaltyWeight) * expected
            totalElements += count
        }
        guard totalElements > 0 else { return MLXArray(Float(0)) }
        return weightedSum / Float(totalElements)
    }

    public static func exportSparseCOO(diffDelta: MLXArray, logAlpha: MLXArray) -> SparseCOOTensor {
        let gate = deterministicGate(logAlpha)
        let effective = diffDelta.asType(.float32) * gate
        let mask = (gate .> Float(0)) .&& (abs(effective) .> Float(0))
        eval(mask, effective)
        let rows = mask.dim(0)
        let cols = mask.dim(1)
        let flatMask = mask.reshaped([-1]).asArray(Bool.self)
        let flatVals = effective.reshaped([-1]).asArray(Float.self)
        var keptRows: [Int32] = []
        var keptCols: [Int32] = []
        var keptVals: [Float] = []
        for idx in 0 ..< flatMask.count where flatMask[idx] {
            keptRows.append(Int32(idx / cols))
            keptCols.append(Int32(idx % cols))
            keptVals.append(flatVals[idx])
        }
        let _ = rows
        return SparseCOOTensor(rows: MLXArray(keptRows), cols: MLXArray(keptCols), values: MLXArray(keptVals))
    }

    static func wrappedModule(linear: Linear, config: SparseWeightConfig) throws(BasaltError) -> any DiffPruningLayer {
        if let quantized = linear as? QuantizedLinear {
            return try QuantizedDiffPruningLinear(linear: quantized, config: config)
        }
        if linear is any Quantized {
            throw .invalidRequestStructure(details: "diff_pruning: unsupported quantized linear layer \(type(of: linear))")
        }
        return try DiffPruningLinear(linear: linear, config: config)
    }
}

public final class DiffPruningLinear: Linear, DiffPruningLayer {
    public let config: SparseWeightConfig
    public var loraEnabled: Bool = true
    public var adapterScale: Float { config.scale }
    public var l0PenaltyWeight: Float { config.l0Weight }
    @ParameterInfo(key: "diff_delta") public var diffDelta: MLXArray
    @ParameterInfo(key: "log_alpha") public var logAlpha: MLXArray

    public init(linear: Linear, config: SparseWeightConfig) throws(BasaltError) {
        let (outDim, inDim) = linear.shape
        try config.validate(inputDim: inDim, outputDim: outDim, prefix: "diff_pruning")
        self.config = config
        self._diffDelta.wrappedValue = MLXArray.zeros([outDim, inDim], dtype: .float32)
        self._logAlpha.wrappedValue = MLXArray.full([outDim, inDim], values: MLXArray(Float(1.0)), dtype: .float32)
        super.init(weight: linear.weight, bias: linear.bias)
        train(linear.training)
        freeze()
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let filtered = BasisLayerSupport.nonTrainableLocalKeys(in: self, trainableKeys: DiffPruningMath.trainableKeys, explicitKeys: keys)
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public func materializeDeltaWeight() -> MLXArray {
        DiffPruningMath.activeDelta(diffDelta: diffDelta, logAlpha: logAlpha, scale: config.scale, training: false)
    }

    public func exportSparseCOO() -> SparseCOOTensor {
        DiffPruningMath.exportSparseCOO(diffDelta: diffDelta, logAlpha: logAlpha)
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
        let deltaW = DiffPruningMath.activeDelta(diffDelta: diffDelta, logAlpha: logAlpha, scale: config.scale, training: training)
        let delta = matmul(baseInput.asType(.float32), deltaW.T)
        return y + delta.asType(y.dtype)
    }
}

public final class QuantizedDiffPruningLinear: QuantizedLinear, DiffPruningLayer {
    public let config: SparseWeightConfig
    public var loraEnabled: Bool = true
    public var adapterScale: Float { config.scale }
    public var l0PenaltyWeight: Float { config.l0Weight }
    @ParameterInfo(key: "diff_delta") public var diffDelta: MLXArray
    @ParameterInfo(key: "log_alpha") public var logAlpha: MLXArray
    private let baseExtras: QuantizedAdapterExtras

    public init(linear: QuantizedLinear, config: SparseWeightConfig) throws(BasaltError) {
        let (outDim, inDim) = linear.shape
        try config.validate(inputDim: inDim, outputDim: outDim, prefix: "diff_pruning")
        self.config = config
        self.baseExtras = QuantizedAdapterExtras(bias: linear.bias, globalScale: linear.globalScale)
        self._diffDelta.wrappedValue = MLXArray.zeros([outDim, inDim], dtype: .float32)
        self._logAlpha.wrappedValue = MLXArray.full([outDim, inDim], values: MLXArray(Float(1.0)), dtype: .float32)
        super.init(weight: linear.weight, scales: linear.scales, biases: linear.biases, groupSize: linear.groupSize, bits: linear.bits, mode: linear.mode)
        train(linear.training)
        freeze()
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let filtered = BasisLayerSupport.nonTrainableLocalKeys(in: self, trainableKeys: DiffPruningMath.trainableKeys, explicitKeys: keys)
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public func materializeDeltaWeight() -> MLXArray {
        DiffPruningMath.activeDelta(diffDelta: diffDelta, logAlpha: logAlpha, scale: config.scale, training: false)
    }

    public func exportSparseCOO() -> SparseCOOTensor {
        DiffPruningMath.exportSparseCOO(diffDelta: diffDelta, logAlpha: logAlpha)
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
        let deltaW = DiffPruningMath.activeDelta(diffDelta: diffDelta, logAlpha: logAlpha, scale: config.scale, training: training)
        let delta = matmul(baseInput.asType(.float32), deltaW.T)
        return y + delta.asType(y.dtype)
    }
}
