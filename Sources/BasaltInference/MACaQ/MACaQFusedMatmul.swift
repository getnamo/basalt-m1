import BasaltCore
import Foundation
import MLX
import MLXNN

package enum MACaQActivationMode: String, Sendable, Codable, Equatable, CaseIterable {
    case fp16 = "w4a16"
    case w4a8 = "w4a8"
    case w4a4 = "w4a4"

    package var kernelCode: Int {
        switch self {
        case .fp16: 0
        case .w4a8: 1
        case .w4a4: 2
        }
    }

    package static var environmentDefault: MACaQActivationMode {
        guard let raw = ProcessInfo.processInfo.environment["BASALT_MACAQ_ACTIVATIONS"]?.lowercased(),
              let parsed = MACaQActivationMode(rawValue: raw) else {
            return .fp16
        }
        return parsed
    }
}

package struct MACaQFusedLinearInputs {
    package var packed: MACaQPackedWeights
    package var preScale: MLXArray
    package var rowScale: MLXArray?
    package var bias: MLXArray?
    package var spec: MACaQLayerSpec
    package var activationMode: MACaQActivationMode

    package var groupSize: Int { spec.groupSize }
    package var bits: Int { spec.bits }
    package var mode: QuantizationMode { spec.quantizationMode }
    package var hadamardBlock: Int { spec.hadamardBlock }

    package init(
        packed: MACaQPackedWeights,
        preScale: MLXArray,
        spec: MACaQLayerSpec,
        rowScale: MLXArray? = nil,
        bias: MLXArray? = nil,
        activationMode: MACaQActivationMode = .fp16
    ) {
        self.packed = packed
        self.preScale = preScale
        self.spec = spec
        self.rowScale = rowScale
        self.bias = bias
        self.activationMode = activationMode
    }
}

package enum MACaQFusedMatmul {
    package static let supportedDTypes: Set<DType> = [.bfloat16, .float16, .float32]
    package static let supportedBlocks: Set<Int> = [32, 64]
    package static let supportedBits: Set<Int> = [2, 3, 4, 8]
    package static let supportedGroups: Set<Int> = [32, 64, 128]
    static let rowsPerThreadgroup = 4
    static let outputsPerSimdgroup = 4

    package static func supportsLinear(_ x: MLXArray, inputs: MACaQFusedLinearInputs) -> Bool {
        guard Device.defaultDevice() == .gpu,
              x.ndim >= 1,
              supportedDTypes.contains(x.dtype),
              supportedBlocks.contains(inputs.hadamardBlock),
              supportedBits.contains(inputs.bits),
              supportedGroups.contains(inputs.groupSize),
              validQuantMode(mode: inputs.mode, bits: inputs.bits, groupSize: inputs.groupSize, hasBiases: inputs.packed.biases != nil)
        else { return false }
        return supportsLinearGeometry(x, inputs: inputs)
    }

    static func validQuantMode(mode: QuantizationMode, bits: Int, groupSize: Int, hasBiases: Bool) -> Bool {
        (mode == .affine && hasBiases) || (mode == .mxfp4 && bits == 4 && groupSize == 32)
    }

    private static func hasValidLinearPackedShapes(_ inputs: MACaQFusedLinearInputs, k: Int, nOut: Int) -> Bool {
        let expectedGroups = k / inputs.groupSize
        let expectedPacked = (k * inputs.bits) / 32
        guard inputs.packed.weight.ndim == 2,
              inputs.packed.weight.dtype == .uint32,
              inputs.packed.weight.dim(1) == expectedPacked,
              inputs.packed.scales.shape == [nOut, expectedGroups]
        else { return false }
        return inputs.mode != .affine || inputs.packed.biases?.shape == [nOut, expectedGroups]
    }

    private static func isLastAxisVector(_ array: MLXArray, dim: Int, maxRank: Int) -> Bool {
        array.ndim > 0 && array.ndim <= maxRank && array.size == dim && array.dim(-1) == dim
    }

    private static func supportsLinearGeometry(_ x: MLXArray, inputs: MACaQFusedLinearInputs) -> Bool {
        let k = x.dim(-1)
        let nOut = inputs.packed.weight.ndim >= 2 ? inputs.packed.weight.dim(0) : 0
        let rows = k > 0 ? (x.size / k) : 0
        guard rows > 0, k > 0, nOut > 0,
              k.isMultiple(of: inputs.hadamardBlock),
              k.isMultiple(of: inputs.groupSize),
              isLastAxisVector(inputs.preScale, dim: k, maxRank: x.ndim),
              inputs.rowScale.map({ isLastAxisVector($0, dim: nOut, maxRank: x.ndim) }) ?? true,
              inputs.bias.map({ isLastAxisVector($0, dim: nOut, maxRank: x.ndim) }) ?? true,
              hasValidLinearPackedShapes(inputs, k: k, nOut: nOut)
        else { return false }
        if inputs.activationMode == .fp16 && inputs.rowScale == nil && rows > 8 {
            return false
        }
        return true
    }

    private static func canDispatchLinearKernel(_ x: MLXArray, inputs: MACaQFusedLinearInputs, k: Int, nOut: Int) -> Bool {
        guard Device.defaultDevice() == .gpu,
              supportedDTypes.contains(x.dtype),
              supportedBlocks.contains(inputs.hadamardBlock),
              supportedBits.contains(inputs.bits),
              supportedGroups.contains(inputs.groupSize),
              validQuantMode(mode: inputs.mode, bits: inputs.bits, groupSize: inputs.groupSize, hasBiases: inputs.packed.biases != nil),
              k.isMultiple(of: inputs.hadamardBlock),
              k.isMultiple(of: inputs.groupSize),
              isLastAxisVector(inputs.preScale, dim: k, maxRank: x.ndim),
              hasValidLinearPackedShapes(inputs, k: k, nOut: nOut)
        else { return false }
        let rowScaleOK = inputs.rowScale.map { isLastAxisVector($0, dim: nOut, maxRank: x.ndim) } ?? true
        let biasOK = inputs.bias.map { isLastAxisVector($0, dim: nOut, maxRank: x.ndim) } ?? true
        return rowScaleOK && biasOK
    }

    static func cleanDType(_ array: MLXArray) -> MLXArray {
        supportedDTypes.contains(array.dtype) ? array : array.asType(.float32, stream: array.dtype == .float64 ? .cpu : .default)
    }

    private static func hasFloat64(_ arrays: [MLXArray?]) -> Bool {
        Device.defaultDevice() == .gpu && arrays.contains(where: { $0?.dtype == .float64 })
    }

    package static func linear(_ x: MLXArray, inputs: MACaQFusedLinearInputs) -> MLXArray {
        if hasFloat64([x, inputs.packed.weight, inputs.packed.scales, inputs.packed.biases, inputs.preScale, inputs.rowScale, inputs.bias]) {
            return Device.withDefaultDevice(.cpu) { linear(x, inputs: inputs) }
        }
        let origType = x.dtype
        let k = x.ndim > 0 ? x.dim(-1) : 0
        let nOut = inputs.packed.weight.ndim >= 2 ? inputs.packed.weight.dim(0) : 0
        let outShape = (x.ndim > 0 ? Array(x.shape.dropLast()) : []) + [nOut]
        guard k > 0, nOut > 0, x.size > 0 else {
            let zero = MLXArray.zeros(outShape, dtype: origType)
            if k == 0, outShape.allSatisfy({ $0 > 0 }), let bias = inputs.bias {
                return (zero + bias.asType(origType)).asType(origType)
            }
            return zero
        }
        guard canDispatchLinearKernel(x, inputs: inputs, k: k, nOut: nOut) else {
            return linearFallback(x, inputs: inputs)
        }
        let rows = x.size / k
        let mTile = selectMTile(rows: rows)
        let mBlocks = (rows + mTile - 1) / mTile
        let outputsPerThreadgroup = rowsPerThreadgroup * outputsPerSimdgroup
        let nGroups = (nOut + outputsPerThreadgroup - 1) / outputsPerThreadgroup
        let dummy = MLXArray.zeros([2], dtype: origType)
        let preClean = cleanDType(inputs.preScale)
        let scalesClean = inputs.mode == .mxfp4 ? inputs.packed.scales.asType(.uint8) : cleanDType(inputs.packed.scales)
        let biasesClean = inputs.packed.biases.map(cleanDType) ?? dummy
        let rowScaleClean = inputs.rowScale.map(cleanDType) ?? dummy
        let biasClean = inputs.bias.map(cleanDType) ?? dummy
        let shapeInfo = MLXArray([Int32(rows), Int32(nOut), Int32(k), Int32(inputs.packed.weight.dim(1))])
        let out = fusedLinearKernel(
            [x.reshaped(rows, k), inputs.packed.weight, scalesClean, biasesClean, preClean.reshaped(k), rowScaleClean.reshaped(rowScaleClean.size), biasClean.reshaped(biasClean.size), shapeInfo],
            template: [
                ("T", origType), ("TP", preClean.dtype), ("TS", scalesClean.dtype),
                ("TQB", biasesClean.dtype), ("TRS", rowScaleClean.dtype), ("TB", biasClean.dtype),
                ("B", inputs.hadamardBlock), ("BITS", inputs.bits), ("G", inputs.groupSize),
                ("IS_MXFP4", inputs.mode == .mxfp4), ("HAS_QBIASES", inputs.packed.biases != nil),
                ("ACT_MODE", inputs.activationMode.kernelCode),
                ("HAS_ROW_SCALE", inputs.rowScale != nil), ("HAS_BIAS", inputs.bias != nil), ("MTILE", mTile),
            ],
            grid: (32, nGroups * rowsPerThreadgroup, mBlocks),
            threadGroup: (32, rowsPerThreadgroup, 1),
            outputShapes: [[rows, nOut]],
            outputDTypes: [origType]
        )[0]
        return out.reshaped(outShape)
    }

    static func selectMTile(rows: Int) -> Int {
        if rows <= 1 { return 1 }
        if rows == 2 { return 2 }
        if rows <= 4 { return 4 }
        return 8
    }
}

private extension MACaQFusedMatmul {
    static func applyActivationQuantFallback(_ x: MLXArray, mode: MACaQActivationMode) -> MLXArray {
        guard mode != .fp16 else { return x }
        let host = x.asType(.float32).asArray(Float.self)
        let rowWidth = max(1, x.ndim > 0 ? x.dim(-1) : host.count)
        var quantized: [Float] = []
        quantized.reserveCapacity(host.count)
        for rowStart in stride(from: 0, to: host.count, by: rowWidth) {
            let rowEnd = min(rowStart + rowWidth, host.count)
            for base in stride(from: rowStart, to: rowEnd, by: 32) {
                let slice = Array(host[base ..< min(base + 32, rowEnd)])
                if slice.count == 32 {
                    quantized.append(contentsOf: mode == .w4a8
                        ? BasaltMetalSubstrate.cpuFP8E4M3QuantDequantBlock32(slice)
                        : BasaltMetalSubstrate.cpuMXFP4QuantDequantBlock32(slice))
                } else {
                    quantized.append(contentsOf: slice)
                }
            }
        }
        return MLXArray(quantized, x.shape).asType(x.dtype)
    }

    static func linearFallback(_ x: MLXArray, inputs: MACaQFusedLinearInputs) -> MLXArray {
        let origType = x.dtype
        let rotated = MACaQFusedKernels.blockHadamard(
            x, scaleVector: inputs.preScale, blockSize: inputs.hadamardBlock, isInverse: false)
        let xAct = applyActivationQuantFallback(rotated, mode: inputs.activationMode)
        let raw: MLXArray
        if inputs.mode != .affine {
            raw = MLX.quantizedMM(
                xAct.asType(.float32), inputs.packed.weight,
                scales: inputs.packed.scales.asType(.uint8), biases: nil,
                transpose: true, groupSize: inputs.groupSize, bits: inputs.bits, mode: inputs.mode)
        } else {
            let s = inputs.packed.scales.asType(.float32)
            let qb = inputs.packed.biases?.asType(.float32) ?? MLXArray.zeros(s.shape, dtype: .float32)
            raw = MLX.quantizedMM(
                xAct.asType(.float32), inputs.packed.weight,
                scales: s, biases: qb,
                transpose: true, groupSize: inputs.groupSize, bits: inputs.bits, mode: inputs.mode)
        }
        var out = raw.asType(.float32)
        if let rowScale = inputs.rowScale { out = out * rowScale.asType(.float32) }
        if let bias = inputs.bias { out = out + bias.asType(.float32) }
        return out.asType(origType)
    }
}

extension MACaQFusedMatmul {
    package static func supportsGather(
        _ x: MLXArray, indices: MLXArray, switchLayer: MACaQSwitchLinear, bias: MLXArray? = nil
    ) -> Bool {
        guard isSupportedGatherKernel(x, switchLayer: switchLayer) else { return false }
        let k = x.dim(-1)
        let rows = x.dim(-2)
        let numExperts = switchLayer.scales.ndim >= 1 ? switchLayer.scales.dim(0) : 0
        let nOut = switchLayer.scales.ndim >= 2 ? switchLayer.scales.dim(1) : 0
        guard let batchShape = BasaltMetalSubstrate.broadcastShape(Array(x.shape.dropLast(2)), indices.shape) else { return false }
        let flatTasks = batchShape.reduce(1, *) * max(0, rows)
        return x.size > 0 && indices.size > 0 && rows > 0 && flatTasks > 0 && flatTasks <= 64
            && k > 0 && hasGatherPreAndBias(switchLayer: switchLayer, k: k, numExperts: numExperts, nOut: nOut, bias: bias)
    }

    private static func isSupportedGatherKernel(_ x: MLXArray, switchLayer: MACaQSwitchLinear) -> Bool {
        Device.defaultDevice() == .gpu
            && x.ndim >= 2
            && supportedDTypes.contains(x.dtype)
            && supportedBlocks.contains(switchLayer.hadamardBlock)
            && supportedBits.contains(switchLayer.bits)
            && supportedGroups.contains(switchLayer.groupSize)
            && validQuantMode(mode: switchLayer.mode, bits: switchLayer.bits, groupSize: switchLayer.groupSize, hasBiases: switchLayer.biases != nil)
            && x.dim(-1).isMultiple(of: switchLayer.hadamardBlock)
            && x.dim(-1).isMultiple(of: switchLayer.groupSize)
    }

    private static func hasGatherPreAndBias(
        switchLayer: MACaQSwitchLinear, k: Int, numExperts: Int, nOut: Int, bias: MLXArray?
    ) -> Bool {
        guard numExperts > 0, nOut > 0 else { return false }
        let pre = switchLayer.preScale
        let preOK = (pre.ndim == 1 && pre.dim(0) == k) || (pre.ndim == 2 && pre.dim(0) >= numExperts && pre.dim(1) == k)
        let biasOK = bias.map { $0.ndim == 2 && $0.dim(0) >= numExperts && $0.dim(1) == nOut } ?? true
        return preOK && biasOK
    }

    private static func hasValidGatherShapes(
        weight: MLXArray, switchLayer: MACaQSwitchLinear, k: Int, bias: MLXArray?
    ) -> Bool {
        guard weight.ndim == 3, weight.dtype == .uint32 else { return false }
        let (numExperts, nOut) = (weight.dim(0), weight.dim(1))
        let expectedGroups = k / switchLayer.groupSize
        let expectedPacked = (k * switchLayer.bits) / 32
        return weight.dim(2) == expectedPacked
            && switchLayer.scales.shape == [numExperts, nOut, expectedGroups]
            && (switchLayer.mode != .affine || switchLayer.biases?.shape == [numExperts, nOut, expectedGroups])
            && hasGatherPreAndBias(switchLayer: switchLayer, k: k, numExperts: numExperts, nOut: nOut, bias: bias)
    }

    private static func canDispatchGatherKernel(
        _ x: MLXArray, weight: MLXArray, k: Int, switchLayer: MACaQSwitchLinear, bias: MLXArray?
    ) -> Bool {
        isSupportedGatherKernel(x, switchLayer: switchLayer)
            && hasValidGatherShapes(weight: weight, switchLayer: switchLayer, k: k, bias: bias)
    }

    private static func gatherFallback(
        _ x: MLXArray, indices: MLXArray, weight: MLXArray, switchLayer: MACaQSwitchLinear, bias: MLXArray?
    ) -> MLXArray {
        let origType = x.dtype
        let numExperts = weight.dim(0)
        let rotated = MACaQFusedKernels.switchBlockHadamard(
            x, indices: indices, preScale: switchLayer.preScale,
            blockSize: switchLayer.hadamardBlock, numExperts: numExperts)
        let idx64 = indices.asType(.int64)
        let valid = (idx64 .>= Int64(0)) .&& (idx64 .< Int64(numExperts))
        let safeIdx = which(valid, idx64, Int64(0)).asType(.int32)
        let raw: MLXArray
        if switchLayer.mode != .affine {
            raw = MLX.gatherQuantizedMM(
                rotated.asType(.float32), weight, scales: switchLayer.scales.asType(.uint8), biases: nil,
                rhsIndices: safeIdx, transpose: true, groupSize: switchLayer.groupSize, bits: switchLayer.bits, mode: switchLayer.mode)
        } else {
            let s = switchLayer.scales.asType(.float32)
            let qb = switchLayer.biases?.asType(.float32) ?? MLXArray.zeros(s.shape, dtype: .float32)
            raw = MLX.gatherQuantizedMM(
                rotated.asType(.float32), weight, scales: s, biases: qb,
                rhsIndices: safeIdx, transpose: true, groupSize: switchLayer.groupSize, bits: switchLayer.bits, mode: switchLayer.mode)
        }
        var out = raw.asType(.float32)
        if let bias {
            out = out + expandedDimensions(bias.asType(.float32).take(safeIdx, axis: 0), axis: -2)
        }
        let mask = valid.reshaped(indices.shape + [1, 1])
        return which(mask, out, MLXArray.zeros(out.shape, dtype: .float32)).asType(origType)
    }

    private static func emptyGatherOutput(
        outShape: [Int], batchShape: [Int], indices: MLXArray, numExperts: Int, bias: MLXArray?, dtype: DType
    ) -> MLXArray {
        let zero = MLXArray.zeros(outShape, dtype: dtype)
        guard outShape.allSatisfy({ $0 > 0 }), numExperts > 0, let bias else { return zero }
        let idxB = indices.shape == batchShape ? indices : broadcast(indices, to: batchShape)
        let idx64 = idxB.asType(.int64)
        let valid = (idx64 .>= Int64(0)) .&& (idx64 .< Int64(numExperts))
        let safeIdx = which(valid, idx64, Int64(0)).asType(.int32)
        let gathered = expandedDimensions(bias.asType(dtype).take(safeIdx, axis: 0), axis: -2)
        return which(valid.reshaped(batchShape + [1, 1]), zero + gathered, zero).asType(dtype)
    }
}

extension MACaQFusedMatmul {
    package static func gather(
        _ x: MLXArray, indices: MLXArray, weight: MLXArray, switchLayer: MACaQSwitchLinear, bias: MLXArray?
    ) -> MLXArray {
        if hasFloat64([x, indices, weight, switchLayer.scales, switchLayer.biases, switchLayer.preScale, bias]) {
            return Device.withDefaultDevice(.cpu) {
                gather(x, indices: indices, weight: weight, switchLayer: switchLayer, bias: bias)
            }
        }
        let origType = x.dtype
        let xBatch = x.ndim >= 2 ? Array(x.shape.dropLast(2)) : []
        let validBroadcast = BasaltMetalSubstrate.broadcastShape(xBatch, indices.shape)
        let batchShape = validBroadcast ?? indices.shape
        let batch = batchShape.reduce(1, *)
        let (rows, k) = x.ndim >= 2 ? (x.dim(-2), x.dim(-1)) : (0, 0)
        let (numExperts, nOut) = (weight.ndim >= 1 ? weight.dim(0) : 0, weight.ndim >= 2 ? weight.dim(1) : 0)
        let outShape = batchShape + [max(0, rows), max(0, nOut)]
        guard k > 0, rows > 0, nOut > 0, numExperts > 0, x.size > 0, indices.size > 0, batch > 0,
              validBroadcast != nil else {
            return emptyGatherOutput(
                outShape: outShape, batchShape: batchShape, indices: indices,
                numExperts: k == 0 && validBroadcast != nil ? numExperts : 0, bias: bias, dtype: origType)
        }
        let targetXShape = batchShape + [rows, k]
        let xExp = x.shape == targetXShape ? x : broadcast(x, to: targetXShape)
        let idxB = indices.shape == batchShape ? indices : broadcast(indices, to: batchShape)
        guard canDispatchGatherKernel(xExp, weight: weight, k: k, switchLayer: switchLayer, bias: bias) else {
            return gatherFallback(xExp, indices: idxB, weight: weight, switchLayer: switchLayer, bias: bias)
        }
        let idxExp = rows == 1
            ? idxB.asType(.int64)
            : broadcast(idxB.asType(.int64).expandedDimensions(axis: -1), to: batchShape + [rows])
        let flatTasks = batch * rows
        let outputsPerThreadgroup = rowsPerThreadgroup * outputsPerSimdgroup
        let nGroups = (nOut + outputsPerThreadgroup - 1) / outputsPerThreadgroup
        let dummy = MLXArray.zeros([2], dtype: origType)
        let preClean = cleanDType(switchLayer.preScale)
        let scalesClean = switchLayer.mode == .mxfp4 ? switchLayer.scales.asType(.uint8) : cleanDType(switchLayer.scales)
        let biasesClean = switchLayer.biases.map(cleanDType) ?? dummy
        let biasClean = bias.map(cleanDType) ?? dummy
        let shapeInfo = MLXArray([Int32(flatTasks), Int32(numExperts), Int32(nOut), Int32(k), Int32(weight.dim(2))])
        let out = fusedGatherKernel(
            [xExp.reshaped(flatTasks, k), idxExp.reshaped(flatTasks), weight, scalesClean, biasesClean, preClean, biasClean, shapeInfo],
            template: [
                ("T", origType), ("TP", preClean.dtype), ("TS", scalesClean.dtype),
                ("TQB", biasesClean.dtype), ("TB", biasClean.dtype),
                ("B", switchLayer.hadamardBlock), ("BITS", switchLayer.bits), ("G", switchLayer.groupSize),
                ("IS_MXFP4", switchLayer.mode == .mxfp4), ("HAS_QBIASES", switchLayer.biases != nil),
                ("PER_EXPERT_PRE", switchLayer.preScale.ndim == 2), ("HAS_BIAS", bias != nil),
            ],
            grid: (32, nGroups * rowsPerThreadgroup, flatTasks),
            threadGroup: (32, rowsPerThreadgroup, 1),
            outputShapes: [[flatTasks, nOut]],
            outputDTypes: [origType]
        )[0]
        return out.reshaped(outShape)
    }
}

private let fusedLinearKernel = MLXFast.metalKernel(
    name: "macaq_fused_linear_qmm",
    inputNames: ["x", "w", "scales", "qbiases", "pre_scale", "row_scale", "bias", "shapes"],
    outputNames: ["out"],
    source: MACaQFusedMatmulMSL.linearSource,
    header: BasaltMetalSubstrate.combinedHeader + MACaQFusedMatmulMSL.helpers
)

private let fusedGatherKernel = MLXFast.metalKernel(
    name: "macaq_fused_gather_qmm",
    inputNames: ["x", "rhs_indices", "w", "scales", "qbiases", "pre_scale", "bias", "shapes"],
    outputNames: ["out"],
    source: MACaQFusedMatmulMSL.gatherSource,
    header: BasaltMetalSubstrate.combinedHeader + MACaQFusedMatmulMSL.helpers
)
