import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct BottleneckAdapterConfiguration: Sendable, Codable, Equatable {
    public var fineTuneType: String
    public var numLayers: Int
    public var bottleneckParameters: BottleneckAdapterConfig
    public var layers: [Int]?
    public var keys: [String]?

    enum CodingKeys: String, CodingKey {
        case fineTuneType = "fine_tune_type"
        case numLayers = "num_layers"
        case bottleneckParameters = "bottleneck_parameters"
        case layers
        case keys
    }

    public init(
        fineTuneType: String,
        numLayers: Int,
        bottleneckParameters: BottleneckAdapterConfig,
        layers: [Int]? = nil,
        keys: [String]? = nil
    ) {
        self.fineTuneType = fineTuneType
        self.numLayers = numLayers
        self.bottleneckParameters = bottleneckParameters
        self.layers = layers
        self.keys = keys
    }
}

public protocol BottleneckLayerProtocol: LoRALayer {
    var bottleneckConfig: BottleneckAdapterConfig { get }
    var downProj: Linear { get }
    var upProj: Linear { get }
    var baseInputDim: Int { get }
    var baseOutputDim: Int { get }
}

package enum BottleneckMath {
    static let downWeightKey = "down_proj.weight"
    static let downBiasKey = "down_proj.bias"
    static let upWeightKey = "up_proj.weight"
    static let upBiasKey = "up_proj.bias"
    static let trainableLeafKeys: Set<String> = [downWeightKey, downBiasKey, upWeightKey, upBiasKey]

    static func makeProjections(outputDim: Int, config: BottleneckAdapterConfig) -> (down: Linear, up: Linear) {
        let std = Float(0.02)
        let downW = MLXRandom.normal([config.bottleneckDim, outputDim], dtype: .float32) * std
        let downB = MLXArray.zeros([config.bottleneckDim], dtype: .float32)
        let upW = MLXArray.zeros([outputDim, config.bottleneckDim], dtype: .float32)
        let upB = MLXArray.zeros([outputDim], dtype: .float32)
        eval(downW, downB, upW, upB)
        return (Linear(weight: downW, bias: downB), Linear(weight: upW, bias: upB))
    }

    static func residual(_ y: MLXArray, downProj: Linear, upProj: Linear, scaling: Float) -> MLXArray {
        let origType = y.dtype
        let h32 = y.asType(.float32)
        let hidden = gelu(downProj(h32))
        let out = upProj(hidden)
        return (h32 + MLXArray(scaling) * out).asType(origType)
    }

    static func nonMergeableError(variant: BottleneckVariant) -> BasaltError {
        .invalidRequestStructure(
            details: "adapter: nonlinear bottleneck '\(variant.rawValue)' is non-mergeable and cannot be folded into linear weights"
        )
    }
}

public final class BottleneckLinear: Linear, BottleneckLayerProtocol {
    public let bottleneckConfig: BottleneckAdapterConfig
    @ModuleInfo(key: "down_proj") public var downProj: Linear
    @ModuleInfo(key: "up_proj") public var upProj: Linear
    public var loraEnabled: Bool = true

    public var baseInputDim: Int { shape.1 }
    public var baseOutputDim: Int { shape.0 }

    public init(
        linear: Linear,
        config: BottleneckAdapterConfig
    ) throws(BasaltError) {
        try config.validate(prefix: "bottleneck")
        guard linear.weight.dtype.isFloatingPoint else {
            throw .invalidRequestStructure(details: "bottleneck: unsupported non-floating linear type \(type(of: linear))")
        }
        let (outputDim, inputDim) = linear.shape
        guard outputDim > 0, inputDim > 0 else {
            throw .invalidRequestStructure(details: "bottleneck: invalid Linear shape (\(outputDim), \(inputDim))")
        }
        self.bottleneckConfig = config
        let pair = BottleneckMath.makeProjections(outputDim: outputDim, config: config)
        self._downProj.wrappedValue = pair.down
        self._upProj.wrappedValue = pair.up
        super.init(weight: linear.weight, bias: linear.bias)
        train(linear.training)
        freeze()
    }

    public static func from(
        linear: Linear,
        config: BottleneckAdapterConfig
    ) throws(BasaltError) -> Module {
        if let quantized = linear as? QuantizedLinear {
            return try QuantizedBottleneckLinear(linear: quantized, config: config)
        }
        return try BottleneckLinear(linear: linear, config: config)
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        if let keys {
            try super.freeze(recursive: recursive, keys: keys, strict: strict)
            return
        }
        let local = filterMap(filter: Self.filterLocalParameters).flattened().map(\.0)
        try super.freeze(recursive: false, keys: local, strict: strict)
    }

    public func fused() -> Module {
        reverted()
    }

    public func reverted() -> Module {
        Linear(weight: weight, bias: bias)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let baseOut = super.callAsFunction(x.asType(weight.dtype))
        guard loraEnabled else { return baseOut }
        return BottleneckMath.residual(baseOut, downProj: downProj, upProj: upProj, scaling: bottleneckConfig.scaling)
    }
}
