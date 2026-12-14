import BasaltCore
import Foundation
import MLX
import MLXNN

package final class StaticW4A8Linear: QuantizedLinear {
    @ParameterInfo(key: "act_scales") package var actScales: MLXArray?

    package init(replacing layer: QuantizedLinear, actScales: MLXArray? = nil) {
        self._actScales.wrappedValue = actScales
        super.init(
            weight: layer.weight, bias: layer.bias, scales: layer.scales,
            biases: layer.biases, groupSize: layer.groupSize, bits: layer.bits)
        freeze()
        train(false)
    }

    package static func placeholder(
        replacing linear: Linear,
        actScales: MLXArray?,
        groupSize: Int,
        bits: Int
    ) -> StaticW4A8Linear {
        let (outputs, inputs) = linear.shape
        let groups = inputs / groupSize
        let base = QuantizedLinear(
            weight: MLXArray.zeros([outputs, (inputs * bits) / 32], dtype: .uint32),
            bias: linear.bias,
            scales: MLXArray.zeros([outputs, groups], dtype: .bfloat16),
            biases: MLXArray.zeros([outputs, groups], dtype: .bfloat16),
            groupSize: groupSize,
            bits: bits,
            mode: .affine
        )
        return StaticW4A8Linear(replacing: base, actScales: actScales)
    }

    package func validateActScales() throws(BasaltError) {
        let (_, inputs) = shape
        guard let actScales else {
            throw .invalidRequestStructure(details: "static W4A8: missing act_scales for layer with inputs \(inputs)")
        }
        guard actScales.dtype.isFloatingPoint else {
            throw .invalidRequestStructure(details: "static W4A8: act_scales must be floating-point, got \(actScales.dtype)")
        }
        _ = try QATStaticActivationSpec.inferredGranularity(shape: actScales.shape, inputs: inputs)
        let values = actScales.asType(.float32).asArray(Float.self)
        try QATStaticActivationSpec.validateScaleValues(values)
    }

    package override func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard !training, let actScales else { return super.callAsFunction(x) }
        return StaticW4A8Matmul.linear(x, layer: self, actScales: actScales)
    }
}

package enum StaticW4A8Matmul {
    package static let supportedDTypes: Set<DType> = [.bfloat16, .float16, .float32]
    package static let supportedBits: Set<Int> = [4, 8]
    package static let supportedGroups: Set<Int> = [32, 64, 128]

    package static func supports(_ x: MLXArray, layer: QuantizedLinear, actScales: MLXArray) -> Bool {
        let (outputs, inputs) = layer.shape
        return canDispatch(x, layer: layer, actScales: actScales, k: inputs, nOut: outputs) != nil
    }

    package static func linear(_ x: MLXArray, layer: QuantizedLinear, actScales: MLXArray) -> MLXArray {
        if Device.defaultDevice() == .gpu,
           [x, layer.weight, layer.scales, layer.biases, layer.bias, actScales].contains(where: { $0?.dtype == .float64 }) {
            return Device.withDefaultDevice(.cpu) { linear(x, layer: layer, actScales: actScales) }
        }
        let origType = x.dtype
        let k = x.ndim > 0 ? x.dim(-1) : 0
        let nOut = layer.weight.ndim >= 2 ? layer.weight.dim(0) : 0
        let outShape = (x.ndim > 0 ? Array(x.shape.dropLast()) : []) + [nOut]
        guard k > 0, nOut > 0, x.size > 0 else {
            let zeros = MLXArray.zeros(outShape, dtype: origType)
            return layer.bias.map { zeros + $0.asType(origType) } ?? zeros
        }
        guard let (actMode, actGroup) = canDispatch(x, layer: layer, actScales: actScales, k: k, nOut: nOut) else {
            return fallback(x, layer: layer, actScales: actScales)
        }
        let rows = x.size / k
        let asClean = MACaQFusedMatmul.cleanDType(actScales).reshaped(max(1, actScales.size))
        let tgX = min(256, k)
        let gridX = ((k + tgX - 1) / tgX) * tgX
        let qx = staticFP8ActQuantKernel(
            [x.reshaped(rows, k), asClean],
            template: [
                ("T", origType), ("TAS", asClean.dtype),
                ("ACT_MODE", actMode), ("ACT_G", actGroup),
            ],
            grid: (gridX, rows, 1),
            threadGroup: (tgX, 1, 1),
            outputShapes: [[rows, k]],
            outputDTypes: [origType]
        )[0].reshaped(x.shape)
        if SmallMQuantizedMatmul.handles(qx, layer: layer), let biases = layer.biases {
            let result = SmallMQuantizedMatmul.matmul(qx, weight: layer.weight, scales: layer.scales, biases: biases, groupSize: layer.groupSize)
            return layer.bias.map { result + $0.asType(result.dtype) } ?? result
        }
        return quantizedFallback(qx, layer: layer, origType: origType)
    }

    private static func canDispatch(
        _ x: MLXArray, layer: QuantizedLinear, actScales: MLXArray, k: Int, nOut: Int
    ) -> (mode: Int, groupSize: Int)? {
        guard Device.defaultDevice() == .gpu,
              x.ndim >= 1, x.dim(-1) == k, k > 0, nOut > 0,
              supportedDTypes.contains(x.dtype),
              layer.mode == .affine, layer.globalScale == nil,
              supportedBits.contains(layer.bits),
              supportedGroups.contains(layer.groupSize),
              k.isMultiple(of: layer.groupSize),
              layer.weight.ndim == 2, layer.weight.dtype == .uint32,
              layer.weight.dim(0) == nOut, layer.weight.dim(1) == (k * layer.bits) / 32,
              layer.scales.shape == [nOut, k / layer.groupSize],
              layer.biases?.shape == [nOut, k / layer.groupSize],
              actScales.dtype.isFloatingPoint,
              layer.bias.map({ $0.ndim == 1 && $0.dim(0) == nOut }) ?? true,
              let spec = try? QATStaticActivationSpec.inferredGranularity(shape: actScales.shape, inputs: k) else {
            return nil
        }
        return switch spec.granularity {
        case .perTensor: (0, 1)
        case .perChannel: (1, 1)
        case .perGroup: (2, spec.groupSize)
        }
    }

    private static func fallback(_ x: MLXArray, layer: QuantizedLinear, actScales: MLXArray) -> MLXArray {
        let origType = x.dtype
        let k = x.ndim > 0 ? x.dim(-1) : 0
        guard k > 0, let spec = try? QATStaticActivationSpec.inferredGranularity(shape: actScales.shape, inputs: k) else {
            return quantizedFallback(x, layer: layer, origType: origType)
        }
        let hostX = x.asType(.float32).asArray(Float.self)
        let scales = actScales.asType(.float32).asArray(Float.self)
        var qx = [Float](repeating: 0, count: hostX.count)
        for i in 0 ..< hostX.count {
            let col = i % k
            let sc: Float = switch spec.granularity {
            case .perTensor: scales[0]
            case .perChannel: scales[col]
            case .perGroup: scales[col / spec.groupSize]
            }
            qx[i] = BasaltMetalSubstrate.cpuFP8E4M3QuantDequant(hostX[i], scale: sc)
        }
        return quantizedFallback(MLXArray(qx, x.shape).asType(.float32), layer: layer, origType: origType)
    }

    private static func quantizedFallback(_ x: MLXArray, layer: QuantizedLinear, origType: DType) -> MLXArray {
        let xIn = supportedDTypes.contains(x.dtype) ? x : x.asType(.float32)
        let sIn = supportedDTypes.contains(layer.scales.dtype) ? layer.scales : layer.scales.asType(.float32)
        let bIn = layer.biases.map { supportedDTypes.contains($0.dtype) ? $0 : $0.asType(.float32) }
        var out = MLX.quantizedMM(
            xIn, layer.weight, scales: sIn, biases: bIn,
            transpose: true, groupSize: layer.groupSize, bits: layer.bits, mode: layer.mode)
        if let bias = layer.bias {
            out = out + bias.asType(out.dtype)
        }
        return out.dtype == origType ? out : out.asType(origType)
    }
}

private enum StaticW4A8MSL {
    static let source = """
        const int M = int(x_shape[0]);
        const int K = int(x_shape[1]);
        const int row = int(thread_position_in_grid.y);
        const int col = int(thread_position_in_grid.x);
        if (row >= M || col >= K) { return; }
        const float sc = (ACT_MODE == 0) ? float(act_scales[0])
            : ((ACT_MODE == 1) ? float(act_scales[col]) : float(act_scales[col / ACT_G]));
        const float xv = float(x[size_t(row) * size_t(K) + size_t(col)]);
        const float xq = (isfinite(sc) && sc > 0.0f) ? basalt_quant_dequant_fp8_e4m3(xv, sc) : 0.0f;
        out[size_t(row) * size_t(K) + size_t(col)] = static_cast<T>(xq);
        """
}

private let staticFP8ActQuantKernel = MLXFast.metalKernel(
    name: "static_fp8_act_quant",
    inputNames: ["x", "act_scales"],
    outputNames: ["out"],
    source: StaticW4A8MSL.source,
    header: BasaltMetalSubstrate.combinedHeader
)
