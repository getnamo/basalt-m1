import Foundation
import MLX
import MLXNN
import BasaltCore

struct FourierScatterPlan {
    let srcIndices: MLXArray
    let dstFlat: MLXArray
    let weights: MLXArray
    let rows: Int
    let cols: Int
}

public enum FourierFTMath: Sendable {
    public static let trainableKeys: Set<String> = ["fourier_coeffs"]

    static func coordinateForModeIndex(_ index: Int, rows: Int, cols: Int) -> (u: Int, v: Int) {
        let halfM = rows / 2 + 1
        let boundaryCols = cols.isMultiple(of: 2) ? 2 : 1
        let boundaryCount = boundaryCols * halfM
        if index < halfM {
            return (u: index, v: 0)
        }
        if cols.isMultiple(of: 2), index < boundaryCount {
            return (u: index - halfM, v: cols / 2)
        }
        let rem = index - boundaryCount
        return (u: rem % rows, v: 1 + rem / rows)
    }

    static func buildScatterPlan(
        rows: Int,
        cols: Int,
        count: Int,
        seed: UInt64
    ) -> (plan: FourierScatterPlan, modes: [(u: Int, v: Int)]) {
        let total = FourierFTConfig.hermitianModeCount(rows: rows, cols: cols)
        let sampled = BasisLayerSupport.sampleUniqueIndices(count: count, total: total, seed: seed)
        let halfN = cols / 2 + 1
        var src: [Int32] = []
        var dst: [Int32] = []
        var w: [Float] = []
        var modes: [(u: Int, v: Int)] = []
        src.reserveCapacity(sampled.count * 2)
        dst.reserveCapacity(sampled.count * 2)
        w.reserveCapacity(sampled.count * 2)
        modes.reserveCapacity(sampled.count)
        for (k, modeIdx) in sampled.enumerated() {
            let (u, v) = coordinateForModeIndex(modeIdx, rows: rows, cols: cols)
            modes.append((u: u, v: v))
            let vBoundary = v == 0 || (cols.isMultiple(of: 2) && v == cols / 2)
            let uSelfConj = u == 0 || (rows.isMultiple(of: 2) && u == rows / 2)
            if vBoundary && uSelfConj {
                src.append(Int32(k))
                dst.append(Int32(u * halfN + v))
                w.append(1.0)
            } else if vBoundary {
                src.append(Int32(k))
                dst.append(Int32(u * halfN + v))
                w.append(0.5)
                src.append(Int32(k))
                dst.append(Int32((rows - u) * halfN + v))
                w.append(0.5)
            } else {
                src.append(Int32(k))
                dst.append(Int32(u * halfN + v))
                w.append(0.5)
            }
        }
        let plan = FourierScatterPlan(srcIndices: MLXArray(src), dstFlat: MLXArray(dst), weights: MLXArray(w), rows: rows, cols: cols)
        return (plan, modes)
    }

    static func materializeDelta(coeffs: MLXArray, plan: FourierScatterPlan, scale: Float) -> MLXArray {
        let halfN = plan.cols / 2 + 1
        guard plan.srcIndices.size > 0 else {
            return MLXArray.zeros([plan.rows, plan.cols], dtype: .float32)
        }
        let values = coeffs.asType(.float32)[plan.srcIndices] * plan.weights
        let halfReal = MLXArray.zeros([plan.rows * halfN], dtype: .float32)
            .at[plan.dstFlat].add(values)
            .reshaped([plan.rows, halfN])
        let reconstructed = MLXFFT.irfft2(halfReal.asType(.complex64), s: [plan.rows, plan.cols], axes: [-2, -1], norm: .ortho)
        return MLXArray(scale) * reconstructed
    }

    static func wrappedModule(
        linear: Linear,
        config: FourierFTConfig,
        layerSeed: UInt64
    ) throws(BasaltError) -> any ParameterEfficientLayer {
        if let quantized = linear as? QuantizedLinear {
            return try QuantizedFourierFTLinear(linear: quantized, config: config, layerSeed: layerSeed)
        }
        if linear is any Quantized {
            throw .invalidRequestStructure(details: "fourierft: unsupported quantized linear layer \(type(of: linear))")
        }
        return try FourierFTLinear(linear: linear, config: config, layerSeed: layerSeed)
    }
}

public final class FourierFTLinear: Linear, ParameterEfficientLayer {
    public let config: FourierFTConfig
    public var loraEnabled: Bool = true
    public var adapterScale: Float { config.scale }
    @ParameterInfo(key: "fourier_coeffs") public var coeffs: MLXArray
    private let plan: FourierScatterPlan
    public let sampledModes: [(u: Int, v: Int)]

    public init(linear: Linear, config: FourierFTConfig, layerSeed: UInt64? = nil) throws(BasaltError) {
        let (outDim, inDim) = linear.shape
        try config.validate(inputDim: inDim, outputDim: outDim, prefix: "fourierft")
        let effectiveCount = config.resolvedModeCount(inputDim: inDim, outputDim: outDim)
        let built = FourierFTMath.buildScatterPlan(rows: outDim, cols: inDim, count: effectiveCount, seed: layerSeed ?? config.seed)
        self.config = config
        self.plan = built.plan
        self.sampledModes = built.modes
        self._coeffs.wrappedValue = MLXArray.zeros([effectiveCount], dtype: .float32)
        super.init(weight: linear.weight, bias: linear.bias)
        train(linear.training)
        freeze()
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let filtered = BasisLayerSupport.nonTrainableLocalKeys(in: self, trainableKeys: FourierFTMath.trainableKeys, explicitKeys: keys)
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public func materializeDeltaWeight() -> MLXArray {
        FourierFTMath.materializeDelta(coeffs: coeffs, plan: plan, scale: config.scale)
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
        let deltaW = materializeDeltaWeight()
        let delta = matmul(baseInput.asType(.float32), deltaW.T)
        return y + delta.asType(y.dtype)
    }
}

public final class QuantizedFourierFTLinear: QuantizedLinear, ParameterEfficientLayer {
    public let config: FourierFTConfig
    public var loraEnabled: Bool = true
    public var adapterScale: Float { config.scale }
    @ParameterInfo(key: "fourier_coeffs") public var coeffs: MLXArray
    private let baseExtras: QuantizedAdapterExtras
    private let plan: FourierScatterPlan
    public let sampledModes: [(u: Int, v: Int)]

    public init(linear: QuantizedLinear, config: FourierFTConfig, layerSeed: UInt64? = nil) throws(BasaltError) {
        let (outDim, inDim) = linear.shape
        try config.validate(inputDim: inDim, outputDim: outDim, prefix: "fourierft")
        let effectiveCount = config.resolvedModeCount(inputDim: inDim, outputDim: outDim)
        let built = FourierFTMath.buildScatterPlan(rows: outDim, cols: inDim, count: effectiveCount, seed: layerSeed ?? config.seed)
        self.config = config
        self.baseExtras = QuantizedAdapterExtras(bias: linear.bias, globalScale: linear.globalScale)
        self.plan = built.plan
        self.sampledModes = built.modes
        self._coeffs.wrappedValue = MLXArray.zeros([effectiveCount], dtype: .float32)
        super.init(weight: linear.weight, scales: linear.scales, biases: linear.biases, groupSize: linear.groupSize, bits: linear.bits, mode: linear.mode)
        train(linear.training)
        freeze()
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let filtered = BasisLayerSupport.nonTrainableLocalKeys(in: self, trainableKeys: FourierFTMath.trainableKeys, explicitKeys: keys)
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public func materializeDeltaWeight() -> MLXArray {
        FourierFTMath.materializeDelta(coeffs: coeffs, plan: plan, scale: config.scale)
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
        let deltaW = materializeDeltaWeight()
        let delta = matmul(baseInput.asType(.float32), deltaW.T)
        return y + delta.asType(y.dtype)
    }
}
