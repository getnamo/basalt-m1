import BasaltCore
import Foundation
import MLX
import MLXNN

public struct VectorCodebookWeights {
    public let codes: MLXArray
    public let scales: MLXArray
    public let codebook: MLXArray
    public let groupSize: Int

    public init(
        codes: MLXArray,
        scales: MLXArray,
        codebook: MLXArray,
        groupSize: Int = 64
    ) {
        self.codes = codes
        self.scales = scales
        self.codebook = codebook
        self.groupSize = groupSize
    }
}

public enum VectorCodebookMetal {
    public static let method = "macaq-vq"
    public static let vectorDim = 4
    public static let defaultCodebookSize = 65_536
    public static let maxCodebookSize = 65_536
    public static let groupSizes: Set<Int> = [32, 64, 128]
    public static let dtypes: Set<DType> = [.float16, .bfloat16, .float32]

    private static func onCPUIfFloat64<T>(_ dtypes: [DType?], _ body: () -> T) -> T {
        Device.defaultDevice() == .gpu && dtypes.contains(.float64) ? Device.withDefaultDevice(.cpu, body) : body()
    }

    public static func packCodes(_ codes16: MLXArray) -> MLXArray {
        guard codes16.ndim >= 1, codes16.dim(-1).isMultiple(of: 2) else {
            return codes16.asType(.uint16)
        }
        let leading = Array(codes16.shape.dropLast())
        let pairs = codes16.asType(.uint32).reshaped(leading + [codes16.dim(-1) / 2, 2])
        let lo = pairs[.ellipsis, 0] & UInt32(0xFFFF)
        let hi = (pairs[.ellipsis, 1] & UInt32(0xFFFF)) << UInt32(16)
        return (lo | hi).asType(.uint32)
    }

    public static func unpackCodes(_ packed: MLXArray) -> MLXArray {
        if packed.dtype == .uint16 { return packed }
        guard packed.ndim >= 1 else { return packed.asType(.uint16) }
        let leading = Array(packed.shape.dropLast())
        let words = packed.dim(-1)
        let u = packed.asType(.uint32)
        let lo = (u & UInt32(0xFFFF)).expandedDimensions(axis: -1)
        let hi = (u >> UInt32(16)).expandedDimensions(axis: -1)
        return concatenated([lo, hi], axis: -1).reshaped(leading + [words * 2]).asType(.uint16)
    }

    public static func quantized(
        _ weight: MLXArray,
        codebook: MLXArray,
        groupSize: Int = 64
    ) -> VectorCodebookWeights {
        onCPUIfFloat64([weight.dtype, codebook.dtype]) {
            precondition(groupSizes.contains(groupSize), "VectorCodebook groupSize must be 32, 64, or 128")
            let columns = weight.dim(-1)
            precondition(weight.ndim >= 2 && columns % groupSize == 0, "VectorCodebook input dimension \(columns) must be divisible by \(groupSize)")
            precondition(codebook.ndim == 2 && codebook.dim(1) == vectorDim && codebook.dim(0) > 0 && codebook.dim(0) <= maxCodebookSize, "VectorCodebook must have shape [1...65536, 4]")
            let leading = Array(weight.shape.dropLast())
            guard weight.size > 0 else {
                return VectorCodebookWeights(
                    codes: MLXArray.zeros(leading + [columns / (vectorDim * 2)], dtype: .uint32),
                    scales: MLXArray.zeros(leading + [columns / groupSize], dtype: .bfloat16),
                    codebook: codebook.asType(.bfloat16),
                    groupSize: groupSize
                )
            }
            let groups = weight.asType(.float32).reshaped(-1, groupSize)
            let rms = sqrt(mean(groups * groups, axis: -1, keepDims: true))
            let rawScale = maximum(rms, MLXArray(Float(1e-6)))
            let scales = minimum(rawScale, Float(Float16.greatestFiniteMagnitude)).asType(.bfloat16)
            let scaleF = scales.asType(.float32)
            let safeScale = which(scaleF .> Float(1e-12), scaleF, Float(1))
            let normalized = (groups / safeScale).reshaped(-1, vectorDim)
            let codes16 = assignNearestVectors(normalized, codebook: codebook)
            let packed = packCodes(codes16.reshaped(leading + [columns / vectorDim]))
            return VectorCodebookWeights(
                codes: packed,
                scales: scales.reshaped(leading + [columns / groupSize]),
                codebook: codebook.asType(.bfloat16),
                groupSize: groupSize
            )
        }
    }

    public static func dequantized(_ weights: VectorCodebookWeights, dtype: DType? = nil) -> MLXArray {
        onCPUIfFloat64([weights.codes.dtype, weights.scales.dtype, weights.codebook.dtype, dtype]) {
            let leading = weights.codes.ndim > 0 ? Array(weights.codes.shape.dropLast()) : []
            let unpacked = unpackCodes(weights.codes)
            let vecCols = unpacked.ndim > 0 ? unpacked.dim(-1) : 0
            let columns = vecCols * vectorDim
            guard unpacked.size > 0, columns > 0, weights.groupSize > 0 else {
                return MLXArray.zeros(leading + [columns], dtype: dtype ?? weights.scales.dtype)
            }
            let groups = columns / weights.groupSize
            let vecsPerGroup = weights.groupSize / vectorDim
            let cb = weights.codebook.asType(.float32)
            let cbSize = cb.ndim == 3 ? cb.dim(1) : cb.dim(0)
            let clamped = minimum(unpacked.asType(.int32), Int32(max(0, cbSize - 1)))
                .reshaped(leading + [groups, vecsPerGroup])
            let gathered: MLXArray
            if cb.ndim == 3, unpacked.ndim == 3 {
                let experts = unpacked.dim(0)
                let offsets = (MLXArray(0 ..< experts).asType(.int32) * Int32(cbSize)).reshaped(experts, 1, 1, 1)
                gathered = cb.reshaped(experts * cbSize, vectorDim).take(clamped + offsets, axis: 0)
            } else {
                gathered = cb.reshaped(cbSize, vectorDim).take(clamped, axis: 0)
            }
            let restored = gathered.reshaped(leading + [groups, weights.groupSize])
                * weights.scales.asType(.float32).expandedDimensions(axis: -1)
            return restored.reshaped(leading + [columns]).asType(dtype ?? weights.scales.dtype)
        }
    }

    public static func matmul(
        _ x: MLXArray,
        weights: VectorCodebookWeights,
        training: Bool = false
    ) -> MLXArray {
        onCPUIfFloat64([x.dtype, weights.codes.dtype, weights.scales.dtype, weights.codebook.dtype]) {
            let packedCodes = weights.codes.dtype == .uint16 ? packCodes(weights.codes) : weights.codes
            let packedWeights = VectorCodebookWeights(
                codes: packedCodes, scales: weights.scales, codebook: weights.codebook, groupSize: weights.groupSize)
            let elemsPerCode = packedCodes.dtype == .uint16 ? vectorDim : (vectorDim * 2)
            let inputs = packedCodes.ndim > 0 ? packedCodes.dim(-1) * elemsPerCode : 0
            let outputs = packedCodes.ndim > 0 ? packedCodes.dim(0) : 0
            let leading = x.ndim > 0 ? Array(x.shape.dropLast()) : []
            guard x.ndim >= 1, inputs > 0, outputs > 0, x.size > 0 else {
                return MLXArray.zeros(leading + [max(0, outputs)], dtype: x.dtype)
            }
            guard x.dim(-1) == inputs, packedWeights.scales.ndim >= 2,
                  packedWeights.scales.dim(-1) * packedWeights.groupSize == inputs else {
                return fallbackDenseMatmul(x, weights: packedWeights)
            }
            let rows = x.size / inputs
            guard canUseDenseKernel(x: x, weights: packedWeights, outputs: outputs, training: training) else {
                return fallbackDenseMatmul(x, weights: packedWeights)
            }
            return runDenseKernel(x: x.reshaped(rows, inputs), weights: packedWeights, rows: rows, outputs: outputs)
                .reshaped(leading + [outputs])
        }
    }

    public static func gatherMatmul(
        _ x: MLXArray,
        weights: VectorCodebookWeights,
        rhsIndices: MLXArray,
        training: Bool = false
    ) -> MLXArray {
        onCPUIfFloat64([x.dtype, weights.codes.dtype, weights.scales.dtype, weights.codebook.dtype, rhsIndices.dtype]) {
            let packedCodes = weights.codes.dtype == .uint16 ? packCodes(weights.codes) : weights.codes
            let packedWeights = VectorCodebookWeights(
                codes: packedCodes, scales: weights.scales, codebook: weights.codebook, groupSize: weights.groupSize)
            let xBatch = x.ndim >= 2 ? Array(x.shape.dropLast(2)) : []
            let batchShape = BasaltMetalSubstrate.broadcastShape(xBatch, rhsIndices.shape) ?? rhsIndices.shape
            let batch = batchShape.reduce(1, *)
            let elemsPerCode = packedCodes.dtype == .uint16 ? vectorDim : (vectorDim * 2)
            let inputs = packedCodes.ndim > 0 ? packedCodes.dim(-1) * elemsPerCode : 0
            let outputs = packedCodes.ndim >= 2 ? packedCodes.dim(1) : 0
            let rows = x.ndim >= 2 ? x.dim(-2) : 0
            guard batch > 0, x.size > 0, rhsIndices.size > 0, rows > 0, outputs > 0, inputs > 0,
                  BasaltMetalSubstrate.broadcastShape(xBatch, rhsIndices.shape) != nil,
                  packedCodes.ndim == 3, packedWeights.scales.ndim == 3,
                  packedCodes.dim(0) > 0, x.dim(-1) == inputs,
                  packedWeights.scales.dim(-1) * packedWeights.groupSize == inputs else {
                return MLXArray.zeros(batchShape + [max(0, rows), max(0, outputs)], dtype: x.dtype)
            }
            let xExpanded = x.shape == (batchShape + [rows, inputs]) ? x : broadcast(x, to: batchShape + [rows, inputs])
            let idxExpanded = rhsIndices.shape == batchShape ? rhsIndices : broadcast(rhsIndices, to: batchShape)
            guard canUseGatherKernel(x: x, weights: packedWeights, outputs: outputs, training: training) else {
                return gatherMatmulFallback(xExpanded, weights: packedWeights, rhsIndices: idxExpanded)
            }
            return runGatherKernel(
                x: xExpanded.reshaped(batch, rows, inputs), weights: packedWeights,
                indices: idxExpanded, batch: batch, rows: rows
            ).reshaped(batchShape + [rows, outputs])
        }
    }
}

extension VectorCodebookMetal {
    static func assignNearestVectors(_ vectors: MLXArray, codebook: MLXArray) -> MLXArray {
        let totalVecs = vectors.dim(0)
        guard totalVecs > 0 else { return MLXArray.zeros([0], dtype: .uint16) }
        let k = codebook.dim(0)
        let chunkVecs = max(1, min(totalVecs, 8_388_608 / max(1, k)))
        let cbF32 = codebook.asType(.float32)
        let vF32 = vectors.asType(.float32)
        var chunks: [MLXArray] = []
        chunks.reserveCapacity((totalVecs + chunkVecs - 1) / chunkVecs)
        for start in stride(from: 0, to: totalVecs, by: chunkVecs) {
            let end = min(totalVecs, start + chunkVecs)
            let idx = EMeans.nearestIndices(points: vF32[start ..< end], centroids: cbF32, precision: .float32)
            chunks.append(idx.asType(.uint16))
        }
        return chunks.count == 1 ? chunks[0] : concatenated(chunks, axis: 0)
    }

    private static func canUseDenseKernel(
        x: MLXArray, weights: VectorCodebookWeights, outputs: Int, training: Bool
    ) -> Bool {
        Device.defaultDevice() == .gpu
            && !training
            && groupSizes.contains(weights.groupSize)
            && dtypes.contains(x.dtype)
            && weights.codes.dtype == .uint32
            && dtypes.contains(weights.scales.dtype)
            && dtypes.contains(weights.codebook.dtype)
            && weights.codes.ndim == 2
            && weights.scales.ndim == 2
            && weights.scales.dim(0) == outputs
            && weights.codebook.ndim == 2
            && weights.codebook.dim(0) > 0
            && weights.codebook.dim(1) == vectorDim
    }

    private static func canUseGatherKernel(
        x: MLXArray, weights: VectorCodebookWeights, outputs: Int, training: Bool
    ) -> Bool {
        guard Device.defaultDevice() == .gpu, !training,
              groupSizes.contains(weights.groupSize), dtypes.contains(x.dtype),
              weights.codes.dtype == .uint32, dtypes.contains(weights.scales.dtype),
              dtypes.contains(weights.codebook.dtype),
              weights.scales.dim(0) == weights.codes.dim(0),
              weights.scales.dim(1) == outputs else {
            return false
        }
        let sharedOK = weights.codebook.ndim == 2 && weights.codebook.dim(0) > 0 && weights.codebook.dim(1) == vectorDim
        let perExpertOK = weights.codebook.ndim == 3
            && weights.codebook.dim(0) == weights.codes.dim(0)
            && weights.codebook.dim(1) > 0
            && weights.codebook.dim(2) == vectorDim
        return sharedOK || perExpertOK
    }

    private static func runDenseKernel(
        x: MLXArray, weights: VectorCodebookWeights, rows: Int, outputs: Int
    ) -> MLXArray {
        let rowGroups = (outputs + 3) / 4
        let tgRows = min(max(1, rowGroups), 2)
        let paddedGroups = ((rowGroups + tgRows - 1) / tgRows) * tgRows
        let template: [(String, any KernelTemplateArg)] = [("T", x.dtype), ("G", weights.groupSize)]
        if rows == 1 {
            return vectorCodebookQmvKernel(
                [x, weights.codes, weights.scales, weights.codebook],
                template: template,
                grid: (32, paddedGroups, 1),
                threadGroup: (32, tgRows, 1),
                outputShapes: [[1, outputs]],
                outputDTypes: [x.dtype]
            )[0]
        }
        let mTiles = (rows + 7) / 8
        return vectorCodebookQmmKernel(
            [x, weights.codes, weights.scales, weights.codebook],
            template: template,
            grid: (32, paddedGroups, mTiles),
            threadGroup: (32, tgRows, 1),
            outputShapes: [[rows, outputs]],
            outputDTypes: [x.dtype]
        )[0]
    }

    private static func runGatherKernel(
        x: MLXArray, weights: VectorCodebookWeights, indices: MLXArray, batch: Int, rows: Int
    ) -> MLXArray {
        let outputs = weights.codes.dim(1)
        let rowGroups = (outputs + 3) / 4
        let tgRows = min(max(1, rowGroups), 2)
        let paddedGroups = ((rowGroups + tgRows - 1) / tgRows) * tgRows
        let perExpert = weights.codebook.ndim == 3 ? 1 : 0
        let idxFlat = indices.asType(.int64).reshaped(batch)
        let template: [(String, any KernelTemplateArg)] = [
            ("T", x.dtype), ("G", weights.groupSize), ("PER_EXPERT_CB", perExpert),
        ]
        if rows == 1 {
            return vectorCodebookGatherQmvKernel(
                [x, weights.codes, weights.scales, weights.codebook, idxFlat],
                template: template,
                grid: (32, paddedGroups, batch),
                threadGroup: (32, tgRows, 1),
                outputShapes: [[batch, 1, outputs]],
                outputDTypes: [x.dtype]
            )[0]
        }
        let mTiles = (rows + 7) / 8
        return vectorCodebookGatherQmmKernel(
            [x, weights.codes, weights.scales, weights.codebook, idxFlat],
            template: template,
            grid: (32, paddedGroups, batch * mTiles),
            threadGroup: (32, tgRows, 1),
            outputShapes: [[batch, rows, outputs]],
            outputDTypes: [x.dtype]
        )[0]
    }

    private static func fallbackDenseMatmul(_ x: MLXArray, weights: VectorCodebookWeights) -> MLXArray {
        let inexact = x.dtype.isFloatingPoint || x.dtype.isComplex
        let cType: DType = inexact ? x.dtype : .float32
        let dense = dequantized(weights, dtype: cType)
        let out = MLX.matmul(inexact ? x : x.asType(.float32), dense.T)
        return inexact ? out : out.asType(x.dtype)
    }

    private static func gatherMatmulFallback(
        _ xExpanded: MLXArray,
        weights: VectorCodebookWeights,
        rhsIndices: MLXArray
    ) -> MLXArray {
        let batchShape = rhsIndices.shape
        let batch = rhsIndices.size
        let rows = xExpanded.dim(-2)
        let numExperts = weights.codes.dim(0)
        let outputs = weights.codes.dim(1)
        let elemsPerCode = weights.codes.dtype == .uint16 ? vectorDim : (vectorDim * 2)
        let inputs = weights.codes.dim(2) * elemsPerCode
        let picks = rhsIndices.reshaped(batch).asType(.int64).asArray(Int64.self)
        let x3D = xExpanded.reshaped(batch, rows, inputs)
        let pieces = picks.enumerated().map { idx, expert -> MLXArray in
            guard expert >= 0, expert < Int64(numExperts) else {
                return MLXArray.zeros([1, rows, outputs], dtype: xExpanded.dtype)
            }
            let e = Int(expert)
            let cb = weights.codebook.ndim == 3 ? weights.codebook[e] : weights.codebook
            let slice = VectorCodebookWeights(
                codes: weights.codes[e], scales: weights.scales[e], codebook: cb, groupSize: weights.groupSize)
            return fallbackDenseMatmul(x3D[idx], weights: slice).expandedDimensions(axis: 0)
        }
        return concatenated(pieces, axis: 0).reshaped(batchShape + [rows, outputs])
    }
}

extension VectorCodebookMetal {
    private static let logger = BasaltLogger(module: "vector-codebook")

    static var envDisabled: Bool {
        ProcessInfo.processInfo.environment["BASALT_VECTOR_CODEBOOK_KERNEL"] == "0"
    }

    static func installIfEnabled(in model: Module, enabled: Bool = false) {
        let useKernel = enabled || !envDisabled
        let (count, downgradedActivations) = install(in: model, enabled: useKernel)
        guard count > 0 else { return }
        if useKernel {
            logger.info("Vector-codebook Metal kernel (#929): \(count) MACaQ 4D VQ layers use fused gather-qmv/gather-qmm kernels")
        } else {
            logger.warn("Vector-codebook Metal kernel disabled via BASALT_VECTOR_CODEBOOK_KERNEL=0: \(count) layers run through dequantized fallback")
        }
        if downgradedActivations > 0 {
            logger.warn("Vector-codebook layers do not support w4a8/w4a4 activation quantization: \(downgradedActivations) layers run in fp16 activations")
        }
    }

    @discardableResult
    package static func install(in model: Module, enabled: Bool = true) -> (layers: Int, downgradedActivations: Int) {
        var count = 0
        var downgraded = 0
        let leaves = model.leafModules().flattened().map(\.1)
        for module in leaves.isEmpty ? [model] : leaves {
            if let layer = module as? MACaQQuantizedLinear, layer.codebook != nil {
                layer.useVectorCodebookKernel = enabled
                count += 1
                if layer.activationMode != .fp16 { downgraded += 1 }
            } else if let layer = module as? MACaQSwitchLinear, layer.codebook != nil {
                layer.useVectorCodebookKernel = enabled
                count += 1
            } else if let layer = module as? MACaQStreamedSwitchLinear,
                      layer.sharedCodebook != nil || layer.store.layouts[layer.module].macaq?.codebook != nil {
                layer.useVectorCodebookKernel = enabled
                count += 1
            }
        }
        return (count, downgraded)
    }
}
