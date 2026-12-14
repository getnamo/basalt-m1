import BasaltCore
import MLX
import MLXNN

package struct Raon1ScalarOne {
    package let array = MLXArray(Float(1.0), dtype: .float32)
}

private let compiledApplyGlobalScale: @Sendable (MLXArray, MLXArray) -> MLXArray = compile(
    shapeless: true
) { y, globalScale in
    (y.asType(.float32) * globalScale.asType(.float32)).asType(y.dtype)
}

package final class Raon1GlobalScaledLinear: Linear, Quantized {
    public var groupSize: Int { 16 }
    public var bits: Int { 4 }
    public var mode: QuantizationMode { .nvfp4 }

    @ParameterInfo(key: "scales") package var scales: MLXArray
    @ParameterInfo(key: "global_scale") package var globalScale: MLXArray

    public override var shape: (Int, Int) {
        (weight.dim(0), weight.dim(1) * 8)
    }

    package init(inputDimensions: Int, outputDimensions: Int, bias: MLXArray? = nil) {
        precondition(inputDimensions.isMultiple(of: 16), "Raon1GlobalScaledLinear requires inputDimensions divisible by 16")
        self._scales.wrappedValue = MLXArray.zeros([outputDimensions, inputDimensions / 16], dtype: .uint8)
        self._globalScale.wrappedValue = MLXArray(Float(1.0), dtype: .float32)
        super.init(weight: MLXArray.zeros([outputDimensions, inputDimensions / 8], dtype: .uint32), bias: bias)
        freeze()
        train(false)
    }

    package init(weight: MLXArray, scales: MLXArray, globalScale: MLXArray, bias: MLXArray? = nil) {
        self._scales.wrappedValue = scales
        self._globalScale.wrappedValue = globalScale.asType(.float32)
        super.init(weight: weight, bias: bias)
        freeze()
        train(false)
    }

    package convenience init(_ linear: Linear) {
        self.init(inputDimensions: linear.shape.1, outputDimensions: linear.shape.0, bias: linear.bias)
    }

    public override func describeExtra(_ indent: Int) -> String {
        let (outputs, inputs) = shape
        return "(inputDimensions=\(inputs), outputDimensions=\(outputs), bias=\(bias != nil), mode=nvfp4_global)"
    }

    public override func unfreeze(
        recursive: Bool = true, keys: [String]? = nil, strict: Bool = false
    ) throws {
        try super.unfreeze(recursive: recursive, keys: keys, strict: strict)
        freeze(recursive: false)
    }

    @discardableResult
    public override func update(
        parameters: ModuleParameters, verify: VerifyUpdate,
        path: [String] = [], modulePath: [String] = []
    ) throws -> Self {
        var adjusted = parameters
        if case .value(let incoming) = parameters["global_scale"], incoming.shape == [1], globalScale.ndim == 0 {
            adjusted["global_scale"] = .value(incoming.squeezed(axis: 0))
        }
        try super.update(parameters: adjusted, verify: verify, path: path, modulePath: modulePath)
        return self
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let scaled = (Device.defaultDevice() == .gpu && x.dtype != .float64)
            ? compiledApplyGlobalScale(callUnscaled(x), globalScale)
            : (callUnscaled(x).asType(.float32) * globalScale.asType(.float32)).asType(x.dtype)
        guard let bias else { return scaled }
        return scaled + bias
    }

    package func callUnscaled(_ x: MLXArray) -> MLXArray {
        let inputs = x.ndim > 0 ? x.dim(-1) : 0
        let outputs = weight.ndim > 0 ? weight.dim(0) : 0
        guard inputs > 0, outputs > 0, x.size > 0 else {
            let outShape = (x.ndim > 0 ? Array(x.shape.dropLast()) : []) + [outputs]
            return MLXArray.zeros(outShape, dtype: x.dtype)
        }
        return quantizedMM(
            x,
            weight,
            scales: scales,
            biases: nil,
            transpose: true,
            groupSize: groupSize,
            bits: bits,
            mode: mode
        )
    }

    package static func globalScaleArray(for linear: Linear) -> MLXArray? {
        if let rgs = linear as? Raon1GlobalScaledLinear {
            return rgs.globalScale.asType(.float32).reshaped([])
        }
        if let ql = linear as? QuantizedLinear, let gs = ql.globalScale, gs.size == 1 {
            return (gs.asType(.float32) / Float(448 * 6)).reshaped([])
        }
        return nil
    }

    package static func canFoldOutputScale(_ linear: Linear, dtype: DType) -> Bool {
        guard ObjectIdentifier(type(of: linear)) == ObjectIdentifier(Raon1GlobalScaledLinear.self),
              linear.bias == nil
        else {
            return false
        }
        return dtype == .bfloat16 || dtype == .float32
    }

    package static func install(in root: Module, paths: [String]) {
        guard !paths.isEmpty else { return }
        let targetPaths = Set(paths)
        var updates: [(String, Module)] = []
        var matched: Set<String> = []
        for (path, module) in root.leafModules().flattened() {
            let stripped = path.hasPrefix("model.") ? String(path.dropFirst("model.".count)) : "model.\(path)"
            let matchedKey = targetPaths.contains(path) ? path : (targetPaths.contains(stripped) ? stripped : nil)
            guard let matchedKey else { continue }
            matched.insert(matchedKey)
            if module is any Quantized { continue }
            guard let linear = module as? Linear else {
                BasaltLogger(module: "Raon1GlobalScaledLinear")
                    .warn("Skipping raon_global_scaled_linears entry '\(path)': expected Linear, found \(type(of: module))")
                continue
            }
            updates.append((path, Raon1GlobalScaledLinear(linear)))
        }
        let missing = targetPaths.subtracting(matched).sorted()
        if !missing.isEmpty {
            BasaltLogger(module: "Raon1GlobalScaledLinear")
                .warn("Unmatched raon_global_scaled_linears path(s): \(missing.joined(separator: ", "))")
        }
        FlintModel.applyLeafModuleUpdates(updates, in: root)
    }
}
