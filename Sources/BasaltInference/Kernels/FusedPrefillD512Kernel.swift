import Foundation
import MLX
import MLXLMCommon

enum FusedPrefillD512Kernel {
    struct Policy: Sendable, Equatable {
        var respectNAXGuard: Bool = true
        var minQueryLength: Int = 2
    }

    private struct ResolvedMask {
        let doCausal: Bool
        let hasMask: Bool
        let boolMask: Bool
        let array: MLXArray
    }

    static let headDim = 512
    static let blockQSmall = 16
    static let blockQ = 32
    static let maxThreadgroupMemoryBytes = 32_768
    static let enableEnvKey = "BASALT_EXPERIMENTAL_FUSED_PREFILL_D512"
    static let disableEnvKey = "BASALT_DISABLE_FUSED_PREFILL_D512"

    static var isDisabled: Bool {
        ProcessInfo.processInfo.environment[disableEnvKey] == "1"
    }

    static var isEnabled: Bool {
        ProcessInfo.processInfo.environment[enableEnvKey] == "1" && !isDisabled
    }

    static func shouldFuseRuntime(
        nax: Bool = PrefillAttentionScratch.deviceHasNAX,
        optIn: Bool = isEnabled
    ) -> Bool {
        !nax && optIn && !isDisabled
    }

    static func rowWarps(qLen: Int, dtype: DType) -> Int {
        (dtype != .float32 && qLen > blockQSmall) ? 4 : 2
    }

    static func blockQ(qLen: Int, dtype: DType) -> Int {
        rowWarps(qLen: qLen, dtype: dtype) * 8
    }

    static func blockK(for dtype: DType) -> Int {
        dtype == .float32 ? 8 : 16
    }

    static func padKV(for dtype: DType) -> Int {
        dtype == .float32 ? 4 : 8
    }

    static func threadgroupMemoryBytes(dtype: DType, qLen: Int) -> Int {
        let wm = rowWarps(qLen: qLen, dtype: dtype)
        let bk = blockK(for: dtype)
        let elemBytes = dtype == .float32 ? 4 : 2
        let kvBytes = bk * (headDim + padKV(for: dtype)) * elemBytes
        let xchgBytes = wm * 4 * (bk / 8) * 64 * MemoryLayout<Float>.size
        return kvBytes + xchgBytes
    }

    static func isKEqualsV(keys: MLXArray, values: MLXArray) -> Bool {
        keys === values
    }

    static func isEligible(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> Bool {
        guard hasValidShapesAndDTypes(queries: queries, keys: keys, values: values) else {
            return false
        }
        let targetShape = [queries.dim(0), queries.dim(1), queries.dim(2), keys.dim(2)]
        return resolveMask(mask, targetShape: targetShape) != nil
    }

    static func attention(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        scale: Float,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray? {
        guard hasValidShapesAndDTypes(queries: queries, keys: keys, values: values) else {
            return nil
        }
        let (batch, qHeads, qLen) = (queries.dim(0), queries.dim(1), queries.dim(2))
        let (kvHeads, kLen) = (keys.dim(1), keys.dim(2))
        let targetShape = [batch, qHeads, qLen, kLen]
        guard let resolved = resolveMask(mask, targetShape: targetShape) else {
            return nil
        }
        if batch == 0 || qHeads == 0 || kvHeads == 0 || qLen == 0 || kLen == 0 {
            return MLXArray.zeros([batch, qHeads, qLen, headDim], dtype: queries.dtype)
        }
        let wm = rowWarps(qLen: qLen, dtype: queries.dtype)
        let bq = wm * 8
        let threads = wm * 128
        let gqa = qHeads / kvHeads
        let nqBlocks = (qLen + bq - 1) / bq
        let shapes = MLXArray([
            Int32(batch), Int32(qHeads), Int32(kvHeads),
            Int32(qLen), Int32(kLen), Int32(nqBlocks),
        ])
        let scaleArr = MLXArray([scale])
        let template: [(String, any KernelTemplateArg)] = [
            ("T", queries.dtype),
            ("M", resolved.hasMask ? resolved.array.dtype : .float32),
            ("WM", wm),
            ("BK", blockK(for: queries.dtype)),
            ("DO_CAUSAL", resolved.doCausal),
            ("HAS_MASK", resolved.hasMask),
            ("BOOL_MASK", resolved.boolMask),
            ("K_EQ_V", isKEqualsV(keys: keys, values: values)),
        ]
        return Self.fusedPrefillD512MetalKernel(
            [queries, keys, values, resolved.array, scaleArr, shapes],
            template: template,
            grid: (threads * gqa, nqBlocks, batch * kvHeads),
            threadGroup: (threads, 1, 1),
            outputShapes: [[batch, qHeads, qLen, headDim]],
            outputDTypes: [queries.dtype]
        )[0]
    }

    static func attendOrFallback(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        scale: Float,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        policy: Policy = Policy()
    ) -> MLXArray {
        let policyAllows = !policy.respectNAXGuard || shouldFuseRuntime()
        if policyAllows,
           queries.dim(2) >= policy.minQueryLength,
           let out = attention(queries: queries, keys: keys, values: values, scale: scale, mask: mask) {
            return out
        }
        return MLXFast.scaledDotProductAttention(
            queries: queries, keys: keys, values: values, scale: scale, mask: mask)
    }
}

extension FusedPrefillD512Kernel {
    private static func hasValidShapesAndDTypes(
        queries: MLXArray, keys: MLXArray, values: MLXArray
    ) -> Bool {
        guard queries.ndim == 4, keys.ndim == 4, values.ndim == 4 else { return false }
        guard queries.dim(3) == headDim, keys.dim(3) == headDim, values.dim(3) == headDim else {
            return false
        }
        guard queries.dim(0) == keys.dim(0), keys.dim(0) == values.dim(0),
              keys.dim(1) == values.dim(1), keys.dim(2) == values.dim(2) else {
            return false
        }
        let (qHeads, kvHeads) = (queries.dim(1), keys.dim(1))
        guard qHeads > 0, kvHeads > 0, qHeads % kvHeads == 0 else { return false }
        guard queries.dtype == keys.dtype, keys.dtype == values.dtype else { return false }
        return queries.dtype == .bfloat16 || queries.dtype == .float16 || queries.dtype == .float32
    }

    private static func resolveMask(
        _ mask: MLXFast.ScaledDotProductAttentionMaskMode,
        targetShape: [Int]
    ) -> ResolvedMask? {
        switch mask {
        case .none:
            return ResolvedMask(
                doCausal: false, hasMask: false, boolMask: false,
                array: MLXArray.zeros([1, 1, 1, 1], dtype: .float32))
        case .causal:
            return ResolvedMask(
                doCausal: true, hasMask: false, boolMask: false,
                array: MLXArray.zeros([1, 1, 1, 1], dtype: .float32))
        case .array(let arr):
            return resolveArrayMask(arr, targetShape: targetShape)
        case .arrays(let list):
            if list.isEmpty {
                return ResolvedMask(
                    doCausal: false, hasMask: false, boolMask: false,
                    array: MLXArray.zeros([1, 1, 1, 1], dtype: .float32))
            }
            guard list.count == 1 else { return nil }
            return resolveArrayMask(list[0], targetShape: targetShape)
        }
    }

    private static func resolveArrayMask(_ arr: MLXArray, targetShape: [Int]) -> ResolvedMask? {
        let boolMask: Bool
        switch arr.dtype {
        case .bool:
            boolMask = true
        case .float32, .bfloat16, .float16:
            boolMask = false
        default:
            return nil
        }
        guard arr.ndim <= 4 else { return nil }
        let padded = arr.ndim < 4
            ? arr.reshaped([Int](repeating: 1, count: 4 - arr.ndim) + arr.shape)
            : arr
        guard zip(padded.shape, targetShape).allSatisfy({ $0 == 1 || $0 == $1 }) else {
            return nil
        }
        let empty = targetShape.contains(0)
        let resolvedArray = empty
            ? MLXArray.zeros([1, 1, 1, 1], dtype: arr.dtype)
            : MLX.broadcast(padded, to: targetShape)
        return ResolvedMask(doCausal: false, hasMask: true, boolMask: boolMask, array: resolvedArray)
    }
}
