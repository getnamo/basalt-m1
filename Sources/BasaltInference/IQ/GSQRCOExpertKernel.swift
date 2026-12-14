import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package struct GSQRCOSwitchSpec: Sendable, Equatable {
    package let numExperts: Int
    package let outputDims: Int
    package let inputDims: Int
    package let type: GGMLType
    package let blockSize: Int
    package let blockBytes: Int

    package var packedRowBytes: Int { (inputDims / blockSize) * blockBytes }
    package var packedShape: [Int] { [numExperts, outputDims, packedRowBytes] }

    package init(
        numExperts: Int, outputDims: Int, inputDims: Int,
        type: GGMLType = .iq3S, blockSize: Int? = nil
    ) throws(BasaltError) {
        guard GSQRCOExpertMetal.supports(type) else {
            throw .invalidRequestStructure(details: "GSQ-RCO expert kernel does not support \(type.name)")
        }
        let (be, bb) = type.block
        if let blockSize, blockSize != be {
            throw .invalidRequestStructure(details: "GSQ-RCO \(type.name) requires blockSize \(be), got \(blockSize)")
        }
        guard numExperts > 0, outputDims > 0, inputDims > 0 else {
            throw .invalidRequestStructure(
                details: "GSQ-RCO switch dimensions must be positive: E=\(numExperts), out=\(outputDims), in=\(inputDims)")
        }
        guard inputDims.isMultiple(of: be) else {
            throw .invalidRequestStructure(
                details: "GSQ-RCO inputDims \(inputDims) must be a multiple of \(type.name) block size \(be)")
        }
        (self.numExperts, self.outputDims, self.inputDims) = (numExperts, outputDims, inputDims)
        (self.type, self.blockSize, self.blockBytes) = (type, be, bb)
    }

    package func validatePacked(_ packed: MLXArray) throws(BasaltError) {
        guard packed.dtype == .uint8, packed.shape == packedShape else {
            throw .invalidRequestStructure(
                details: "GSQ-RCO packed weight must be uint8 \(packedShape), got \(packed.dtype) \(packed.shape)")
        }
    }
}

package enum GSQRCOExpertEncoder {
    package static func encodeExperts(
        _ weights: MLXArray, type: GGMLType = .iq3S
    ) throws(BasaltError) -> (packed: MLXArray, spec: GSQRCOSwitchSpec) {
        guard GSQRCOBlockEncoder.supports(type) else {
            throw .invalidRequestStructure(details: "GSQRCOBlockEncoder does not support \(type.name)")
        }
        guard weights.ndim == 3 else {
            throw .invalidRequestStructure(
                details: "GSQRCOExpertEncoder expects 3D [E, outDim, inDim] weights, got shape \(weights.shape)")
        }
        let spec = try GSQRCOSwitchSpec(
            numExperts: weights.dim(0), outputDims: weights.dim(1), inputDims: weights.dim(2), type: type)
        let wf = weights.dtype == .float64 && Device.defaultDevice() == .gpu
            ? weights.asType(.float32, stream: .cpu)
            : weights.asType(.float32)
        let flat = wf.reshaped(spec.numExperts * spec.outputDims * spec.inputDims)
        eval(flat)
        let bytes = GSQRCOBlockEncoder.encodeMatrix(
            flat.asArray(Float.self), rows: spec.numExperts * spec.outputDims, columns: spec.inputDims, type: type)
        return (MLXArray(bytes, spec.packedShape), spec)
    }

    package static func dequantizeExperts(
        _ packed: MLXArray, spec: GSQRCOSwitchSpec, dtype: DType = .float32
    ) throws(BasaltError) -> MLXArray {
        try spec.validatePacked(packed)
        let bytesArr = packed.dtype == .uint8 ? packed : packed.asType(.uint8)
        eval(bytesArr)
        let raw = bytesArr.asArray(UInt8.self)
        let floats = GGUFDequant.floats(
            raw.span.bytes, type: spec.type, count: spec.numExperts * spec.outputDims * spec.inputDims)
        let result = MLXArray(floats, [spec.numExperts, spec.outputDims, spec.inputDims])
        if dtype == .float32 { return result }
        if dtype == .float64 && Device.defaultDevice() == .gpu { return result.asType(.float64, stream: .cpu) }
        return result.asType(dtype)
    }

    package static func dequantizeExperts(
        _ packed: MLXArray, type: GGMLType, inputDims: Int, dtype: DType = .float32
    ) throws(BasaltError) -> MLXArray {
        guard packed.ndim == 3 else {
            throw .invalidRequestStructure(details: "GSQRCOExpertEncoder expects 3D packed tensor, got shape \(packed.shape)")
        }
        let spec = try GSQRCOSwitchSpec(
            numExperts: packed.dim(0), outputDims: packed.dim(1), inputDims: inputDims, type: type)
        return try dequantizeExperts(packed, spec: spec, dtype: dtype)
    }

    static func dequantizeExpert(_ packed: MLXArray, expert: Int, spec: GSQRCOSwitchSpec) -> MLXArray {
        let slice = packed[expert]
        let bytesArr = slice.dtype == .uint8 ? slice : slice.asType(.uint8)
        eval(bytesArr)
        let raw = bytesArr.asArray(UInt8.self)
        let floats = GGUFDequant.floats(raw.span.bytes, type: spec.type, count: spec.outputDims * spec.inputDims)
        return MLXArray(floats, [spec.outputDims, spec.inputDims])
    }
}

package enum GSQRCOExpertMetal {
    package static let supportedTypes: [GGMLType] = IQMetalKernels.supportedTypes + [.q8_0]
    package static let supportedDTypes: Set<DType> = [.float32, .float16, .bfloat16]
    private static let simdgroups = GSQRCOExpertShaders.simdgroups
    private static let rowsPerSimdgroup = GSQRCOExpertShaders.rowsPerSimdgroup
    private static let maxGridZ = 65_535

    private static let kernels: [GGMLType: MLXFast.MLXFastKernel] = Dictionary(
        uniqueKeysWithValues: supportedTypes.map { type in
            let kernel = MLXFast.metalKernel(
                name: "gsq_rco_gather_\(type.name)",
                inputNames: ["x", "w", "expert_ids"],
                outputNames: ["out"],
                source: GSQRCOExpertShaders.gatherSource(for: type),
                header: GSQRCOExpertShaders.header(for: type))
            return (type, kernel)
        })

    package static func supports(_ type: GGMLType) -> Bool { kernels[type] != nil }

    package static func gatherMatmul(
        _ x: MLXArray, packed: MLXArray, indices: MLXArray, spec: GSQRCOSwitchSpec, bias: MLXArray? = nil
    ) -> MLXArray {
        if Device.defaultDevice() == .gpu, [x, packed, indices, bias].contains(where: { $0?.dtype == .float64 }) {
            return Device.withDefaultDevice(.cpu) { gatherMatmul(x, packed: packed, indices: indices, spec: spec, bias: bias) }
        }
        precondition(
            x.ndim >= 1 && x.dim(-1) == spec.inputDims,
            "GSQRCOExpertMetal input shape \(x.shape) does not match inputDims \(spec.inputDims)")
        precondition(
            packed.dtype == .uint8 && packed.shape == spec.packedShape,
            "GSQRCOExpertMetal packed shape \(packed.shape) dtype \(packed.dtype) does not match \(spec.packedShape)")
        if let bias {
            precondition(
                bias.shape == [spec.numExperts, spec.outputDims],
                "GSQRCOExpertMetal bias shape \(bias.shape) does not match [\(spec.numExperts), \(spec.outputDims)]")
        }
        let plan = resolvePlan(x: x, indices: indices, spec: spec)
        if plan.isEmpty { return MLXArray.zeros(plan.outputShape, dtype: x.dtype) }
        let raw: MLXArray
        if let kernel = eligibleMetalKernel(dtype: x.dtype, spec: spec, kPerTok: plan.idx2D.dim(1)) {
            raw = dispatchMetal(kernel: kernel, x2D: plan.x2D, packed: packed, idx2D: plan.idx2D, spec: spec)
                .reshaped(plan.outputShape)
        } else {
            raw = cpuGatherFallback(x2D: plan.x2D, packed: packed, idx2D: plan.idx2D, spec: spec, outputShape: plan.outputShape)
        }
        return applyBias(raw, bias: bias, mode: plan.mode, indices: indices, numExperts: spec.numExperts)
    }

    package static func gatherMatmul(
        _ x: MLXArray, packed: MLXArray, indices: MLXArray, type: GGMLType, inputDims: Int? = nil
    ) -> MLXArray {
        let resolvedIn = inputDims ?? (x.ndim > 0 ? x.dim(-1) : 0)
        precondition(packed.ndim == 3, "GSQRCOExpertMetal requires 3D packed weights [E, outDim, rowBytes]")
        let spec: GSQRCOSwitchSpec
        do {
            spec = try GSQRCOSwitchSpec(numExperts: packed.dim(0), outputDims: packed.dim(1), inputDims: resolvedIn, type: type)
        } catch {
            preconditionFailure("GSQRCOExpertMetal invalid spec: \(error.localizedDescription)")
        }
        return gatherMatmul(x, packed: packed, indices: indices, spec: spec)
    }

    package static func referenceGatherMatmul(
        _ x: MLXArray, packed: MLXArray, indices: MLXArray, spec: GSQRCOSwitchSpec, bias: MLXArray? = nil
    ) -> MLXArray {
        if Device.defaultDevice() == .gpu, [x, packed, indices, bias].contains(where: { $0?.dtype == .float64 }) {
            return Device.withDefaultDevice(.cpu) { referenceGatherMatmul(x, packed: packed, indices: indices, spec: spec, bias: bias) }
        }
        precondition(
            x.ndim >= 1 && x.dim(-1) == spec.inputDims,
            "GSQRCOExpertMetal reference input shape \(x.shape) does not match inputDims \(spec.inputDims)")
        let plan = resolvePlan(x: x, indices: indices, spec: spec)
        if plan.isEmpty { return MLXArray.zeros(plan.outputShape, dtype: x.dtype) }
        let dense: MLXArray
        do {
            dense = try GSQRCOExpertEncoder.dequantizeExperts(packed, spec: spec, dtype: .float32)
        } catch {
            preconditionFailure("GSQRCOExpertMetal reference dequantize failed: \(error.localizedDescription)")
        }
        let idx64 = indices.asType(.int64)
        let valid = (idx64 .>= Int64(0)) .&& (idx64 .< Int64(spec.numExperts))
        let safeIdx = which(valid, idx64, Int64(0)).asType(.uint32)
        let (raw, validMask) = runReferenceGatherMM(
            x: x, wT: dense.swappedAxes(-1, -2), safeIdx: safeIdx, valid: valid, plan: plan, spec: spec)
        let masked = which(validMask, raw, MLXArray.zeros(raw.shape, dtype: raw.dtype)).asType(x.dtype)
        return applyBias(masked, bias: bias, mode: plan.mode, indices: indices, numExperts: spec.numExperts)
    }
}

private extension GSQRCOExpertMetal {
    enum GatherMode: Sendable, Equatable {
        case tokenTopK, pairedSlot, switchBroadcast
    }

    struct GatherPlan {
        let x2D: MLXArray
        let idx2D: MLXArray
        let outputShape: [Int]
        let mode: GatherMode
        let isEmpty: Bool
    }

    static func eligibleMetalKernel(dtype: DType, spec: GSQRCOSwitchSpec, kPerTok: Int) -> MLXFast.MLXFastKernel? {
        guard Device.defaultDevice() == .gpu, let kernel = kernels[spec.type],
              supportedDTypes.contains(dtype), kPerTok <= maxGridZ, gridFits(outputs: spec.outputDims) else {
            return nil
        }
        return kernel
    }

    static func gridFits(outputs: Int) -> Bool {
        let groups = (outputs + simdgroups * rowsPerSimdgroup - 1) / (simdgroups * rowsPerSimdgroup)
        return simdgroups * groups <= Int(Int32.max)
    }

    static func resolvePlan(x: MLXArray, indices: MLXArray, spec: GSQRCOSwitchSpec) -> GatherPlan {
        if x.ndim == indices.ndim && Array(x.shape.dropLast()) == Array(indices.shape.dropLast()) {
            let leading = Array(x.shape.dropLast())
            let k = indices.dim(-1)
            let outputShape = leading + [k, spec.outputDims]
            let tokens = leading.reduce(1, *)
            if tokens == 0 || k == 0 {
                return GatherPlan(x2D: x, idx2D: indices, outputShape: outputShape, mode: .tokenTopK, isEmpty: true)
            }
            return GatherPlan(
                x2D: x.reshaped(tokens, spec.inputDims), idx2D: indices.asType(.int64).reshaped(tokens, k),
                outputShape: outputShape, mode: .tokenTopK, isEmpty: false)
        }
        if x.ndim == indices.ndim + 1 && Array(x.shape.dropLast()) == indices.shape {
            let outputShape = indices.shape + [spec.outputDims]
            let total = indices.size
            if total == 0 {
                return GatherPlan(x2D: x, idx2D: indices, outputShape: outputShape, mode: .pairedSlot, isEmpty: true)
            }
            return GatherPlan(
                x2D: x.reshaped(total, spec.inputDims), idx2D: indices.asType(.int64).reshaped(total, 1),
                outputShape: outputShape, mode: .pairedSlot, isEmpty: false)
        }
        return resolveSwitchPlan(x: x, indices: indices, spec: spec)
    }

    static func isSharedTokenSwitch(xBatch: [Int], rows: Int, idxShape: [Int]) -> Bool {
        rows == 1 && xBatch.count == idxShape.count && xBatch.last == 1
            && Array(xBatch.dropLast()) == Array(idxShape.dropLast())
    }

    static func resolveSwitchPlan(x: MLXArray, indices: MLXArray, spec: GSQRCOSwitchSpec) -> GatherPlan {
        precondition(x.ndim >= 2, "GSQRCOExpertMetal switch broadcast requires x.ndim >= 2, got \(x.shape)")
        let xBatch = Array(x.shape.dropLast(2))
        let rows = x.dim(-2)
        guard let batchShape = BasaltMetalSubstrate.broadcastShape(xBatch, indices.shape) else {
            preconditionFailure("GSQRCOExpertMetal cannot broadcast x batch \(xBatch) with indices \(indices.shape)")
        }
        let outputShape = batchShape + [rows, spec.outputDims]
        let batch = batchShape.reduce(1, *)
        if batch == 0 || rows == 0 {
            return GatherPlan(x2D: x, idx2D: indices, outputShape: outputShape, mode: .switchBroadcast, isEmpty: true)
        }
        if isSharedTokenSwitch(xBatch: xBatch, rows: rows, idxShape: indices.shape) {
            let tokens = indices.shape.dropLast().reduce(1, *)
            return GatherPlan(
                x2D: x.reshaped(tokens, spec.inputDims), idx2D: indices.asType(.int64).reshaped(tokens, indices.dim(-1)),
                outputShape: outputShape, mode: .switchBroadcast, isEmpty: false)
        }
        if rows == 1 && xBatch == indices.shape {
            return GatherPlan(
                x2D: x.reshaped(batch, spec.inputDims), idx2D: indices.asType(.int64).reshaped(batch, 1),
                outputShape: outputShape, mode: .switchBroadcast, isEmpty: false)
        }
        let targetX = batchShape + [rows, spec.inputDims]
        let xExp = x.shape == targetX ? x : broadcast(x, to: targetX)
        let idxExp = indices.shape == batchShape ? indices : broadcast(indices, to: batchShape)
        let idxCol = idxExp.asType(.int64).reshaped(batch, 1)
        let idxFlat = rows == 1 ? idxCol : repeated(idxCol, count: rows, axis: 1).reshaped(batch * rows, 1)
        return GatherPlan(
            x2D: xExp.reshaped(batch * rows, spec.inputDims), idx2D: idxFlat,
            outputShape: outputShape, mode: .switchBroadcast, isEmpty: false)
    }
}

private extension GSQRCOExpertMetal {
    static func dispatchMetal(
        kernel: MLXFast.MLXFastKernel, x2D: MLXArray, packed: MLXArray, idx2D: MLXArray, spec: GSQRCOSwitchSpec
    ) -> MLXArray {
        let tokens = x2D.dim(0)
        let kPerTok = idx2D.dim(1)
        if tokens * kPerTok <= maxGridZ {
            return launchMetalChunk(kernel: kernel, x2D: x2D, packed: packed, idx2D: idx2D, spec: spec)
        }
        let step = max(1, maxGridZ / kPerTok)
        var parts: [MLXArray] = []
        parts.reserveCapacity((tokens + step - 1) / step)
        for start in stride(from: 0, to: tokens, by: step) {
            let end = min(tokens, start + step)
            parts.append(launchMetalChunk(
                kernel: kernel, x2D: x2D[start ..< end], packed: packed, idx2D: idx2D[start ..< end], spec: spec))
        }
        return parts.count == 1 ? parts[0] : concatenated(parts, axis: 0)
    }

    static func launchMetalChunk(
        kernel: MLXFast.MLXFastKernel, x2D: MLXArray, packed: MLXArray, idx2D: MLXArray, spec: GSQRCOSwitchSpec
    ) -> MLXArray {
        let assignments = idx2D.size
        let groups = (spec.outputDims + simdgroups * rowsPerSimdgroup - 1) / (simdgroups * rowsPerSimdgroup)
        let template: [(String, any KernelTemplateArg)] = [
            ("K", spec.inputDims), ("BE", spec.blockSize), ("BB", spec.blockBytes), ("T", x2D.dtype),
        ]
        return kernel(
            [x2D, packed, idx2D], template: template,
            grid: (32, simdgroups * groups, assignments), threadGroup: (32, simdgroups, 1),
            outputShapes: [[assignments, spec.outputDims]], outputDTypes: [x2D.dtype])[0]
    }

    static func cpuGatherFallback(
        x2D: MLXArray, packed: MLXArray, idx2D: MLXArray, spec: GSQRCOSwitchSpec, outputShape: [Int]
    ) -> MLXArray {
        let kPerTok = idx2D.dim(1)
        let assignments = idx2D.size
        eval(idx2D)
        let picks = idx2D.asArray(Int64.self)
        var decoded: [Int64: MLXArray] = [:]
        for expert in Set(picks) where expert >= 0 && expert < Int64(spec.numExperts) {
            decoded[expert] = GSQRCOExpertEncoder.dequantizeExpert(packed, expert: Int(expert), spec: spec)
        }
        let xF32 = x2D.asType(.float32)
        let pieces: [MLXArray] = (0 ..< assignments).map { idx in
            guard let weight = decoded[picks[idx]] else { return MLXArray.zeros([1, spec.outputDims], dtype: .float32) }
            let tok = idx / kPerTok
            return MLX.matmul(xF32[tok ..< (tok + 1)], weight.T)
        }
        let combined = pieces.count == 1 ? pieces[0] : concatenated(pieces, axis: 0)
        return combined.reshaped(outputShape).asType(x2D.dtype)
    }

    static func runReferenceGatherMM(
        x: MLXArray, wT: MLXArray, safeIdx: MLXArray, valid: MLXArray, plan: GatherPlan, spec: GSQRCOSwitchSpec
    ) -> (MLXArray, MLXArray) {
        let xF32 = x.asType(.float32)
        switch plan.mode {
        case .tokenTopK:
            let xExp = xF32.reshaped(Array(x.shape.dropLast()) + [1, 1, spec.inputDims])
            return (MLX.gatherMM(xExp, wT, rhsIndices: safeIdx, sortedIndices: false).squeezed(axis: -2),
                    valid.expandedDimensions(axis: -1))
        case .pairedSlot:
            let xExp = xF32.expandedDimensions(axis: -2)
            return (MLX.gatherMM(xExp, wT, rhsIndices: safeIdx, sortedIndices: false).squeezed(axis: -2),
                    valid.expandedDimensions(axis: -1))
        case .switchBroadcast:
            return (MLX.gatherMM(xF32, wT, rhsIndices: safeIdx, sortedIndices: false),
                    valid.reshaped(safeIdx.shape + [1, 1]))
        }
    }

    static func applyBias(
        _ out: MLXArray, bias: MLXArray?, mode: GatherMode, indices: MLXArray, numExperts: Int
    ) -> MLXArray {
        guard let bias, out.size > 0, bias.ndim == 2, bias.dim(0) == numExperts else { return out }
        let idx64 = indices.asType(.int64)
        let valid = (idx64 .>= Int64(0)) .&& (idx64 .< Int64(numExperts))
        let safeIdx = which(valid, idx64, Int64(0)).asType(.int32)
        let gathered: MLXArray
        let validMask: MLXArray
        switch mode {
        case .tokenTopK, .pairedSlot:
            gathered = bias[safeIdx]
            validMask = valid.expandedDimensions(axis: -1)
        case .switchBroadcast:
            gathered = expandedDimensions(bias[safeIdx], axis: -2)
            validMask = valid.reshaped(indices.shape + [1, 1])
        }
        let masked = which(validMask, gathered, MLXArray.zeros(gathered.shape, dtype: gathered.dtype))
        return out + masked.asType(out.dtype)
    }
}

private enum GSQRCOExpertShaders {
    static let simdgroups = IQMetalShaders.simdgroups
    static let rowsPerSimdgroup = 4

    static func header(for type: GGMLType) -> String {
        type == .q8_0 ? IQMetalShaders.header(for: .q8_0) + q8_0Functions : IQMetalShaders.header(for: type)
    }

    private static func lutConfig(for type: GGMLType) -> (decls: String, load: String, args: String) {
        switch type {
        case .iq3S: ("threadgroup uint lut_tg[512];", "iq_load_lut(lut_tg, tid);", ", lut_tg")
        case .iq3XXS: ("threadgroup uint lut_tg[256];", "iq_load_lut(lut_tg, tid);", ", lut_tg")
        case .iq2S: ("threadgroup ulong lut_tg[1024];", "iq_load_lut(lut_tg, tid);", ", lut_tg")
        case .iq2XS: ("threadgroup ulong lut_tg[512];", "iq_load_lut(lut_tg, tid);", ", lut_tg")
        case .iq2XXS: ("threadgroup ulong lut_tg[256];", "iq_load_lut(lut_tg, tid);", ", lut_tg")
        case .iq1S, .iq1M: ("threadgroup ulong lut_tg[2048];", "iq_load_lut(lut_tg, tid);", ", lut_tg")
        case .f32, .f16, .bf16, .q4_0, .q2_0, .q8_0, .q2K, .q3K, .q4K, .q5K, .q6K, .iq4NL, .iq4XS: ("", "", "")
        }
    }

    static func gatherSource(for type: GGMLType) -> String {
        let lut = lutConfig(for: type)
        return """
            constexpr uint GPR = uint(K) / 32u, SUB = uint(BE) / 32u, ROW = (uint(K) / uint(BE)) * uint(BB);
            const int64_t E = int64_t(w_shape[0]);
            const uint N = uint(w_shape[1]);
            const uint kPerTok = uint(expert_ids_shape[1]);
            const uint tid = thread_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint row0 = (threadgroup_position_in_grid.y * 2u + simdgroup_index_in_threadgroup) * 4u;
            const uint assignIdx = threadgroup_position_in_grid.z;
            threadgroup float4 x_tg[256];
            \(lut.decls)
            \(lut.load)
            const int64_t expert = expert_ids[size_t(assignIdx)];
            if (expert < int64_t(0) || expert >= E) {
                if (lane == 0u) {
                    const size_t outBase = size_t(assignIdx) * size_t(N);
                    for (uint r = 0u; r < 4u && row0 + r < N; ++r) out[outBase + size_t(row0 + r)] = static_cast<T>(0.0f);
                }
                return;
            }
            const size_t tokBase = size_t(assignIdx / kPerTok) * size_t(K);
            const device uchar* wExpert = w + size_t(expert) * size_t(N) * size_t(ROW);
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint gBase = 0u; gBase < GPR; gBase += 32u) {
                const uint tileG = min(32u, GPR - gBase);
                const uint vecCount = tileG * 8u;
                const size_t xTileBase = tokBase + size_t(gBase) * size_t(32);
                for (uint vi = tid; vi < vecCount; vi += 64u) {
                    const size_t xOff = xTileBase + size_t(vi) * size_t(4);
                    x_tg[vi] = float4(float(x[xOff]), float(x[xOff + size_t(1)]), float(x[xOff + size_t(2)]), float(x[xOff + size_t(3)]));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (lane < tileG) {
                    const uint g = gBase + lane;
                    float4 xr[8];
                    for (uint j = 0u; j < 8u; ++j) xr[j] = x_tg[lane * 8u + j];
                    const size_t blkOff = size_t(g / SUB) * size_t(BB);
                    const uint sub = g % SUB;
                    for (uint r = 0u; r < 4u; ++r) {
                        acc[r] += iq_dot32(wExpert + size_t(min(row0 + r, N - 1u)) * size_t(ROW) + blkOff, sub, xr\(lut.args));
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            const size_t outBase = size_t(assignIdx) * size_t(N);
            for (uint r = 0u; r < 4u && row0 + r < N; ++r) {
                float s = simd_sum(acc[r]);
                if (lane == 0u) out[outBase + size_t(row0 + r)] = static_cast<T>(s);
            }
            """
    }

    private static let q8_0Functions = """
        inline float iq_dot32(device const uchar* b, uint g, thread const float4* xr) {
            (void)g;
            float s = 0.0f;
            for (uint j = 0u; j < 8u; ++j) {
                const uint o = 2u + 4u * j;
                float4 q = float4(float(as_type<char>(b[o])), float(as_type<char>(b[o + 1u])),
                                  float(as_type<char>(b[o + 2u])), float(as_type<char>(b[o + 3u])));
                s += dot(q, xr[j]);
            }
            return iq_h16(b, 0u) * s;
        }

        """
}

package final class GSQRCOSwitchLinear: SwitchLinear {
    package let spec: GSQRCOSwitchSpec
    package var useMetalKernel = true

    package var packedWeight: MLXArray {
        guard case .value(let w)? = parameters()["weight"] else {
            preconditionFailure("GSQRCOSwitchLinear missing packed weight parameter")
        }
        return w
    }

    package var expertBias: MLXArray? {
        guard case .value(let b)? = parameters()["bias"] else { return nil }
        return b
    }

    package init(spec: GSQRCOSwitchSpec, packedWeight: MLXArray, bias: MLXArray? = nil) throws(BasaltError) {
        try spec.validatePacked(packedWeight)
        if let bias, bias.shape != [spec.numExperts, spec.outputDims] {
            throw .invalidRequestStructure(
                details: "GSQ-RCO bias must have shape [\(spec.numExperts), \(spec.outputDims)], got \(bias.shape)")
        }
        self.spec = spec
        super.init(
            inputDims: spec.inputDims, outputDims: spec.outputDims, numExperts: spec.numExperts,
            weight: packedWeight, bias: bias)
        freeze()
        train(false)
    }

    package convenience init(denseWeights: MLXArray, bias: MLXArray? = nil, type: GGMLType = .iq3S) throws(BasaltError) {
        let (packed, spec) = try GSQRCOExpertEncoder.encodeExperts(denseWeights, type: type)
        try self.init(spec: spec, packedWeight: packed, bias: bias)
    }

    package convenience init(replacing other: SwitchLinear, type: GGMLType = .iq3S) throws(BasaltError) {
        let flat = Dictionary(uniqueKeysWithValues: other.parameters().flattened())
        guard let dense = flat["weight"] else {
            throw .invalidRequestStructure(details: "SwitchLinear missing weight parameter")
        }
        try self.init(denseWeights: dense, bias: flat["bias"], type: type)
    }

    package convenience init(
        spec: GSQRCOSwitchSpec, hasBias: Bool = false, biasDType: DType = .bfloat16
    ) throws(BasaltError) {
        let zeros = MLXArray.zeros(spec.packedShape, dtype: .uint8)
        let bias = hasBias ? MLXArray.zeros([spec.numExperts, spec.outputDims], dtype: biasDType) : nil
        try self.init(spec: spec, packedWeight: zeros, bias: bias)
    }

    public override func callAsFunction(_ x: MLXArray, _ indices: MLXArray, sortedIndices: Bool = false) -> MLXArray {
        if !useMetalKernel || training { return referenceForward(x, indices) }
        return GSQRCOExpertMetal.gatherMatmul(x, packed: packedWeight, indices: indices, spec: spec, bias: expertBias)
    }

    package func callAsFunction(_ x: MLXArray, indices: MLXArray) -> MLXArray {
        callAsFunction(x, indices, sortedIndices: false)
    }

    package func referenceForward(_ x: MLXArray, _ indices: MLXArray) -> MLXArray {
        GSQRCOExpertMetal.referenceGatherMatmul(x, packed: packedWeight, indices: indices, spec: spec, bias: expertBias)
    }

    package func referenceForward(_ x: MLXArray, indices: MLXArray) -> MLXArray {
        referenceForward(x, indices)
    }

    package func dequantizedWeights(dtype: DType = .float32) throws(BasaltError) -> MLXArray {
        try GSQRCOExpertEncoder.dequantizeExperts(packedWeight, spec: spec, dtype: dtype)
    }
}
