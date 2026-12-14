import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct IA3AdapterConfiguration: Sendable, Codable, Equatable {
    public var fineTuneType: String
    public var numLayers: Int
    public var ia3Parameters: IA3Config
    public var layers: [Int]?
    public var keys: [String]?
    public var axisByModule: [String: IA3Axis]?

    enum CodingKeys: String, CodingKey {
        case fineTuneType = "fine_tune_type"
        case numLayers = "num_layers"
        case ia3Parameters = "ia3_parameters"
        case layers
        case keys
        case axisByModule = "axis_by_module"
    }

    public init(
        fineTuneType: String = "ia3",
        numLayers: Int,
        ia3Parameters: IA3Config = IA3Config(),
        layers: [Int]? = nil,
        keys: [String]? = nil,
        axisByModule: [String: IA3Axis]? = nil
    ) {
        self.fineTuneType = fineTuneType
        self.numLayers = numLayers
        self.ia3Parameters = ia3Parameters
        self.layers = layers
        self.keys = keys
        self.axisByModule = axisByModule
    }
}

public protocol IA3LayerProtocol: ParameterEfficientLayer {
    var ia3Axis: IA3Axis { get }
    var scaleVector: MLXArray { get set }
    var baseInputDim: Int { get }
    var baseOutputDim: Int { get }
}

public enum IA3Math: Sendable {
    public static let scaleKey = "ia3_scale"

    public static func applyScale(
        _ scaleVector: MLXArray,
        axis: IA3Axis,
        toWeight weight: MLXArray
    ) -> MLXArray {
        let s32 = scaleVector.asType(.float32)
        let w32 = weight.asType(.float32)
        return axis == .output
            ? (w32 * s32.reshaped([-1, 1]))
            : (w32 * s32.reshaped([1, -1]))
    }

    public static func applyDeltaScale(
        _ scaleVector: MLXArray,
        axis: IA3Axis,
        toWeight weight: MLXArray
    ) -> MLXArray {
        let delta = scaleVector.asType(.float32) - 1.0
        let w32 = weight.asType(.float32)
        return axis == .output
            ? (w32 * delta.reshaped([-1, 1]))
            : (w32 * delta.reshaped([1, -1]))
    }

    public static func scaleBiasIfOutput(
        _ bias: MLXArray?,
        scaleVector: MLXArray,
        axis: IA3Axis
    ) -> MLXArray? {
        guard axis == .output, let bias else { return bias }
        return (bias.asType(.float32) * scaleVector.asType(.float32)).asType(bias.dtype)
    }

    public static func makeInitialScale(
        axis: IA3Axis,
        inputDim: Int,
        outputDim: Int,
        initScale: Float
    ) -> MLXArray {
        let dim = axis == .output ? outputDim : inputDim
        let vector = MLXArray.full([max(1, dim)], values: MLXArray(initScale), dtype: .float32)
        eval(vector)
        return vector
    }
}

public final class IA3Linear: Linear, IA3LayerProtocol {
    public let ia3Axis: IA3Axis
    public let ia3Config: IA3Config
    @ParameterInfo(key: "ia3_scale") public var scaleVector: MLXArray
    public var adapterScale: Float { 1.0 }
    public var loraEnabled: Bool = true

    public var baseInputDim: Int { shape.1 }
    public var baseOutputDim: Int { shape.0 }

    public init(
        linear: Linear,
        axis: IA3Axis,
        config: IA3Config = IA3Config()
    ) throws(BasaltError) {
        try config.validate(prefix: "ia3")
        guard linear.weight.dtype.isFloatingPoint else {
            throw .invalidRequestStructure(details: "ia3: unsupported non-floating linear type \(type(of: linear))")
        }
        let (outputDim, inputDim) = linear.shape
        guard outputDim > 0, inputDim > 0 else {
            throw .invalidRequestStructure(details: "ia3: invalid Linear shape (\(outputDim), \(inputDim))")
        }
        self.ia3Axis = axis
        self.ia3Config = config
        self._scaleVector.wrappedValue = IA3Math.makeInitialScale(
            axis: axis,
            inputDim: inputDim,
            outputDim: outputDim,
            initScale: config.initScale
        )
        super.init(weight: linear.weight, bias: linear.bias)
        train(linear.training)
        freeze()
    }

    public static func from(
        linear: Linear,
        axis: IA3Axis,
        config: IA3Config = IA3Config()
    ) throws(BasaltError) -> Module {
        if let quantized = linear as? QuantizedLinear {
            return try QuantizedIA3Linear(linear: quantized, axis: axis, config: config)
        }
        return try IA3Linear(linear: linear, axis: axis, config: config)
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        if let keys {
            try super.freeze(recursive: recursive, keys: keys, strict: strict)
            return
        }
        let local = filterMap(filter: Self.filterLocalParameters).flattened().map(\.0)
        let filtered = local.filter { $0 != IA3Math.scaleKey }
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public func materializeDeltaWeight() -> MLXArray {
        IA3Math.applyDeltaScale(scaleVector, axis: ia3Axis, toWeight: weight)
    }

    public func fused() -> Module {
        let merged = IA3Math.applyScale(scaleVector, axis: ia3Axis, toWeight: weight)
        let mergedBias = IA3Math.scaleBiasIfOutput(bias, scaleVector: scaleVector, axis: ia3Axis)
        return Linear(weight: merged.asType(weight.dtype), bias: mergedBias)
    }

    public func reverted() -> Module {
        Linear(weight: weight, bias: bias)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard loraEnabled else {
            return super.callAsFunction(x.asType(weight.dtype))
        }
        let scale = scaleVector.asType(x.dtype)
        switch ia3Axis {
        case .input:
            let scaledX = (x * scale).asType(weight.dtype)
            return super.callAsFunction(scaledX)
        case .output:
            let y = super.callAsFunction(x.asType(weight.dtype))
            return (y.asType(.float32) * scaleVector.asType(.float32)).asType(y.dtype)
        }
    }
}
