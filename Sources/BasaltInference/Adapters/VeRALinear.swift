import Foundation
import MLX
import MLXLMCommon
import MLXNN
import BasaltCore

public enum VeRAMath: Sendable {
    public static let trainableKeys: Set<String> = ["vera_lambda_d", "vera_lambda_b"]

    public static func makeSharedBasis(
        maxIn: Int,
        maxOut: Int,
        config: VeRAConfig
    ) -> (sharedA: MLXArray, sharedB: MLXArray) {
        let rowsA = max(1, maxIn)
        let colsB = max(1, maxOut)
        let r = max(1, config.rank)
        let boundA = Float(1.0) / Float(rowsA).squareRoot()
        let boundB = Float(1.0) / Float(r).squareRoot()
        let (a, b) = withRandomState(MLXRandom.RandomState(seed: config.seed)) {
            (
                MLXRandom.uniform(low: -boundA, high: boundA, [rowsA, r], dtype: .float32),
                MLXRandom.uniform(low: -boundB, high: boundB, [r, colsB], dtype: .float32)
            )
        }
        eval(a, b)
        return (a, b)
    }

    public static func sliceBasis(
        sharedA: MLXArray,
        sharedB: MLXArray,
        inputDims: Int,
        outputDims: Int,
        rank: Int
    ) -> (a: MLXArray, b: MLXArray) {
        let aSlice = sharedA[..<inputDims, ..<rank]
        let bSlice = sharedB[..<rank, ..<outputDims]
        return (aSlice, bSlice)
    }

    public static func initialScalingVectors(
        rank: Int,
        outputDims: Int,
        dInitial: Float
    ) -> (lambdaD: MLXArray, lambdaB: MLXArray) {
        let d = MLXArray.full([rank], values: MLXArray(dInitial), dtype: .float32)
        let b = MLXArray.zeros([outputDims], dtype: .float32)
        eval(d, b)
        return (d, b)
    }

    public static func forwardDelta(
        x: MLXArray,
        a: MLXArray,
        b: MLXArray,
        lambdaD: MLXArray,
        lambdaB: MLXArray,
        scale: Float
    ) -> MLXArray {
        let h = matmul(x.asType(.float32), a.asType(.float32)) * lambdaD.asType(.float32)
        let out = matmul(h, b.asType(.float32)) * lambdaB.asType(.float32)
        return MLXArray(scale) * out
    }

    public static func materializeDelta(
        a: MLXArray,
        b: MLXArray,
        lambdaD: MLXArray,
        lambdaB: MLXArray,
        scale: Float
    ) -> MLXArray {
        let scaledA = a.asType(.float32) * lambdaD.asType(.float32).expandedDimensions(axis: 0)
        let scaledB = b.asType(.float32) * lambdaB.asType(.float32).expandedDimensions(axis: 0)
        return MLXArray(scale) * matmul(scaledB.T, scaledA.T)
    }
}

public protocol VeRAAdapterLayer: ParameterEfficientLayer {
    var veraConfig: VeRAConfig { get }
    var lambdaD: MLXArray { get set }
    var lambdaB: MLXArray { get set }
}

private struct VeRABasisSlice {
    let a: MLXArray
    let b: MLXArray
}

public final class VeRALinear: Linear, VeRAAdapterLayer {
    public let veraConfig: VeRAConfig
    private let basisSlice: VeRABasisSlice
    @ParameterInfo(key: "vera_lambda_d") public var lambdaD: MLXArray
    @ParameterInfo(key: "vera_lambda_b") public var lambdaB: MLXArray
    public var adapterScale: Float { veraConfig.scale }
    public var loraEnabled: Bool = true
    public var sharedA: MLXArray { basisSlice.a }
    public var sharedB: MLXArray { basisSlice.b }

    public init(
        linear: Linear,
        config: VeRAConfig,
        sharedA: MLXArray,
        sharedB: MLXArray
    ) throws(BasaltError) {
        let (outputDims, inputDims) = linear.shape
        try config.validate(inputDim: inputDims, outputDim: outputDims, prefix: "vera")
        let sliced = VeRAMath.sliceBasis(
            sharedA: sharedA,
            sharedB: sharedB,
            inputDims: inputDims,
            outputDims: outputDims,
            rank: config.rank
        )
        let initVecs = VeRAMath.initialScalingVectors(
            rank: config.rank,
            outputDims: outputDims,
            dInitial: config.dInitial
        )
        self.veraConfig = config
        self.basisSlice = VeRABasisSlice(a: sliced.a, b: sliced.b)
        self._lambdaD.wrappedValue = initVecs.lambdaD
        self._lambdaB.wrappedValue = initVecs.lambdaB
        super.init(weight: linear.weight, bias: linear.bias)
        train(linear.training)
        freeze()
    }

    public static func from(
        linear: Linear,
        config: VeRAConfig,
        sharedA: MLXArray,
        sharedB: MLXArray
    ) throws(BasaltError) -> any VeRAAdapterLayer {
        if let quantized = linear as? QuantizedLinear {
            return try QuantizedVeRALinear(linear: quantized, config: config, sharedA: sharedA, sharedB: sharedB)
        }
        return try VeRALinear(linear: linear, config: config, sharedA: sharedA, sharedB: sharedB)
    }

    static func wrappedModule(
        linear: Linear,
        config: VeRAConfig,
        sharedA: MLXArray,
        sharedB: MLXArray
    ) throws(BasaltError) -> Module {
        if let quantized = linear as? QuantizedLinear {
            return try QuantizedVeRALinear(linear: quantized, config: config, sharedA: sharedA, sharedB: sharedB)
        }
        return try VeRALinear(linear: linear, config: config, sharedA: sharedA, sharedB: sharedB)
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let local = keys ?? filterMap(filter: Self.filterLocalParameters).flattened().map(\.0)
        let filtered = local.filter { !VeRAMath.trainableKeys.contains($0) }
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public func materializeDeltaWeight() -> MLXArray {
        VeRAMath.materializeDelta(a: sharedA, b: sharedB, lambdaD: lambdaD, lambdaB: lambdaB, scale: veraConfig.scale)
    }

    public func fused() -> Module {
        let updated = weight.asType(.float32) + materializeDeltaWeight()
        return Linear(weight: updated.asType(weight.dtype), bias: bias)
    }

    public func reverted() -> Module {
        Linear(weight: weight, bias: bias)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let baseInput = x.asType(weight.dtype)
        let baseOut = super.callAsFunction(baseInput)
        guard loraEnabled else { return baseOut }
        let delta = VeRAMath.forwardDelta(
            x: baseInput,
            a: sharedA,
            b: sharedB,
            lambdaD: lambdaD,
            lambdaB: lambdaB,
            scale: veraConfig.scale
        )
        return baseOut + delta.asType(baseOut.dtype)
    }
}

public final class QuantizedVeRALinear: QuantizedLinear, VeRAAdapterLayer {
    public let veraConfig: VeRAConfig
    private let basisSlice: VeRABasisSlice
    private let baseExtras: QuantizedAdapterExtras
    @ParameterInfo(key: "vera_lambda_d") public var lambdaD: MLXArray
    @ParameterInfo(key: "vera_lambda_b") public var lambdaB: MLXArray
    public var adapterScale: Float { veraConfig.scale }
    public var loraEnabled: Bool = true
    public var sharedA: MLXArray { basisSlice.a }
    public var sharedB: MLXArray { basisSlice.b }

    public init(
        linear: QuantizedLinear,
        config: VeRAConfig,
        sharedA: MLXArray,
        sharedB: MLXArray
    ) throws(BasaltError) {
        guard linear.globalScale == nil else {
            throw .invalidRequestStructure(details: "vera: QuantizedLinear with globalScale is not supported")
        }
        let (outputDims, inputDims) = linear.shape
        try config.validate(inputDim: inputDims, outputDim: outputDims, prefix: "vera")
        let sliced = VeRAMath.sliceBasis(
            sharedA: sharedA,
            sharedB: sharedB,
            inputDims: inputDims,
            outputDims: outputDims,
            rank: config.rank
        )
        let initVecs = VeRAMath.initialScalingVectors(
            rank: config.rank,
            outputDims: outputDims,
            dInitial: config.dInitial
        )
        self.veraConfig = config
        self.basisSlice = VeRABasisSlice(a: sliced.a, b: sliced.b)
        self.baseExtras = QuantizedAdapterExtras(bias: linear.bias, globalScale: linear.globalScale)
        self._lambdaD.wrappedValue = initVecs.lambdaD
        self._lambdaB.wrappedValue = initVecs.lambdaB
        super.init(
            weight: linear.weight,
            scales: linear.scales,
            biases: linear.biases,
            groupSize: linear.groupSize,
            bits: linear.bits,
            mode: linear.mode
        )
        train(linear.training)
        freeze()
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let local = keys ?? filterMap(filter: Self.filterLocalParameters).flattened().map(\.0)
        let filtered = local.filter { !VeRAMath.trainableKeys.contains($0) }
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public func materializeDeltaWeight() -> MLXArray {
        VeRAMath.materializeDelta(a: sharedA, b: sharedB, lambdaD: lambdaD, lambdaB: lambdaB, scale: veraConfig.scale)
    }

    public func fused() -> Module {
        baseExtras.fusedLinear(layer: self, delta: materializeDeltaWeight())
    }

    public func reverted() -> Module {
        baseExtras.revertedLinear(layer: self)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let baseInput = BasisLayerSupport.quantizedForwardInput(x, scales: scales)
        let baseOut = baseExtras.apply(to: super.callAsFunction(baseInput))
        guard loraEnabled else { return baseOut }
        let delta = VeRAMath.forwardDelta(
            x: baseInput,
            a: sharedA,
            b: sharedB,
            lambdaD: lambdaD,
            lambdaB: lambdaB,
            scale: veraConfig.scale
        )
        return baseOut + delta.asType(baseOut.dtype)
    }
}
