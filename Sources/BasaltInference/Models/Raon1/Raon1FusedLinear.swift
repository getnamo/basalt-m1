import MLX
import MLXNN

package struct Raon1FusedLinear {
    private enum Backend {
        case dense(weightT: MLXArray)
        case quantized(
            weight: MLXArray,
            scales: MLXArray,
            biases: MLXArray?,
            groupSize: Int,
            bits: Int,
            mode: QuantizationMode
        )
    }

    package static let defaultMaxStackedBytes = 8 * 1024 * 1024

    private let unitScale = MLXArray(Float(1.0), dtype: .float32)

    private let backend: Backend
    private let outputCount: Int
    package let outputWidths: [Int]
    package let globalScales: [MLXArray?]
    package let hasAnyGlobalScale: Bool

    package static func build(
        _ linears: [Linear],
        maxStackedBytes: Int = defaultMaxStackedBytes
    ) -> Raon1FusedLinear? {
        guard !linears.isEmpty, linears.allSatisfy({ $0.bias == nil }) else {
            return nil
        }
        let widths = linears.map { $0.shape.0 }
        let totalOutputs = widths.reduce(0, +)
        if let fused = buildGlobalScaled(
            linears,
            widths: widths,
            totalOutputs: totalOutputs,
            maxStackedBytes: maxStackedBytes
        ) {
            return fused
        }
        if let fused = buildQuantized(
            linears,
            widths: widths,
            totalOutputs: totalOutputs,
            maxStackedBytes: maxStackedBytes
        ) {
            return fused
        }
        return buildDense(
            linears,
            widths: widths,
            totalOutputs: totalOutputs,
            maxStackedBytes: maxStackedBytes
        )
    }

    private static func buildGlobalScaled(
        _ linears: [Linear],
        widths: [Int],
        totalOutputs: Int,
        maxStackedBytes: Int
    ) -> Raon1FusedLinear? {
        let rgsType = ObjectIdentifier(Raon1GlobalScaledLinear.self)
        guard linears.allSatisfy({ ObjectIdentifier(type(of: $0)) == rgsType }) else {
            return nil
        }
        let items = linears.compactMap { $0 as? Raon1GlobalScaledLinear }
        guard items.count == linears.count else { return nil }
        let inDim = items[0].shape.1
        guard items.allSatisfy({ $0.shape.1 == inDim }) else { return nil }
        let totalBytes = items.reduce(0) { $0 + $1.weight.nbytes + $1.scales.nbytes }
        guard totalBytes <= maxStackedBytes else { return nil }
        let weight = concatenated(items.map(\.weight), axis: 0)
        let scales = concatenated(items.map(\.scales), axis: 0)
        let gs: [MLXArray?] = items.map { $0.globalScale.asType(.float32).reshaped([]) }
        eval(weight, scales)
        return Raon1FusedLinear(
            backend: .quantized(weight: weight, scales: scales, biases: nil, groupSize: 16, bits: 4, mode: .nvfp4),
            outputCount: totalOutputs,
            outputWidths: widths,
            globalScales: gs,
            hasAnyGlobalScale: true
        )
    }

    private static func buildQuantized(
        _ linears: [Linear],
        widths: [Int],
        totalOutputs: Int,
        maxStackedBytes: Int
    ) -> Raon1FusedLinear? {
        let qlType = ObjectIdentifier(QuantizedLinear.self)
        let smType = ObjectIdentifier(SmallMQuantizedLinear.self)
        guard linears.allSatisfy({
            let tid = ObjectIdentifier(type(of: $0))
            return tid == qlType || tid == smType
        }) else {
            return nil
        }
        let items = linears.compactMap { $0 as? QuantizedLinear }
        guard items.count == linears.count else { return nil }
        let first = items[0]
        guard first.bits <= 4 else { return nil }
        let hasBias = first.biases != nil
        let inDim = first.shape.1
        let sameConfig = items.allSatisfy {
            $0.shape.1 == inDim
                && $0.groupSize == first.groupSize
                && $0.bits == first.bits
                && $0.mode == first.mode
                && ($0.biases != nil) == hasBias
                && ($0.globalScale == nil || $0.globalScale?.size == 1)
        }
        guard sameConfig else { return nil }
        let totalBytes = items.reduce(0) {
            $0 + $1.weight.nbytes + $1.scales.nbytes + ($1.biases?.nbytes ?? 0)
        }
        guard totalBytes <= maxStackedBytes else { return nil }
        let weight = concatenated(items.map(\.weight), axis: 0)
        let scales = concatenated(items.map(\.scales), axis: 0)
        let biases = hasBias ? concatenated(items.compactMap(\.biases), axis: 0) : nil
        if let biases {
            eval(weight, scales, biases)
        } else {
            eval(weight, scales)
        }
        let gs: [MLXArray?] = items.map { ql in
            ql.globalScale.map { ($0.asType(.float32) / Float(448 * 6)).reshaped([]) }
        }
        return Raon1FusedLinear(
            backend: .quantized(
                weight: weight,
                scales: scales,
                biases: biases,
                groupSize: first.groupSize,
                bits: first.bits,
                mode: first.mode
            ),
            outputCount: totalOutputs,
            outputWidths: widths,
            globalScales: gs,
            hasAnyGlobalScale: gs.contains(where: { $0 != nil })
        )
    }

    private static func buildDense(
        _ linears: [Linear],
        widths: [Int],
        totalOutputs: Int,
        maxStackedBytes: Int
    ) -> Raon1FusedLinear? {
        let denseType = ObjectIdentifier(Linear.self)
        guard linears.allSatisfy({ ObjectIdentifier(type(of: $0)) == denseType }) else {
            return nil
        }
        let dtype = linears[0].weight.dtype
        let inDim = linears[0].shape.1
        guard linears.allSatisfy({ $0.weight.dtype == dtype && $0.shape.1 == inDim }) else {
            return nil
        }
        let totalBytes = linears.reduce(0) { $0 + $1.weight.nbytes }
        guard totalBytes <= maxStackedBytes else { return nil }
        let weightT = concatenated(linears.map(\.weight), axis: 0).T
        eval(weightT)
        return Raon1FusedLinear(
            backend: .dense(weightT: weightT),
            outputCount: totalOutputs,
            outputWidths: widths,
            globalScales: Array(repeating: nil, count: linears.count),
            hasAnyGlobalScale: false
        )
    }

    package func callUnscaled(_ x: MLXArray) -> MLXArray {
        guard x.size > 0, x.ndim > 0, x.dim(-1) > 0, outputCount > 0 else {
            let outShape = (x.ndim > 0 ? Array(x.shape.dropLast()) : []) + [outputCount]
            return MLXArray.zeros(outShape, dtype: x.dtype)
        }
        switch backend {
        case .dense(let weightT):
            return matmul(x, weightT)
        case .quantized(let weight, let scales, let biases, let groupSize, let bits, let mode):
            return quantizedMM(
                x,
                weight,
                scales: scales,
                biases: biases,
                transpose: true,
                groupSize: groupSize,
                bits: bits,
                mode: mode
            )
        }
    }

    package func scale(at index: Int) -> MLXArray {
        globalScales[index] ?? unitScale
    }
}
