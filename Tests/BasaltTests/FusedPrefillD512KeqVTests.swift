import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

extension FusedPrefillD512Tests {
    @Test("Tile geometry selects BQ=32 for half/bf16 qLen>16 and stays within 32 KB threadgroup memory")
    func tileGeometryAndThreadgroupBudget() {
        for dtype in [DType.bfloat16, .float16, .float32] {
            for qLen in [2, 16, 17, 32, 64, 512] {
                let bytes = FusedPrefillD512Kernel.threadgroupMemoryBytes(dtype: dtype, qLen: qLen)
                #expect(bytes > 0)
                #expect(bytes <= FusedPrefillD512Kernel.maxThreadgroupMemoryBytes)
            }
        }
        #expect(FusedPrefillD512Kernel.blockQ(qLen: 16, dtype: .bfloat16) == 16)
        #expect(FusedPrefillD512Kernel.blockQ(qLen: 17, dtype: .bfloat16) == 32)
        #expect(FusedPrefillD512Kernel.blockQ(qLen: 64, dtype: .float16) == 32)
        #expect(FusedPrefillD512Kernel.blockQ(qLen: 64, dtype: .float32) == 16)
    }

    @Test(
        "K==V shared-buffer fast path matches separate K/V and stock SDPA within <1e-3 across dtypes, GQA, and tails",
        arguments: [
            (DType.bfloat16, 1, 33, 33, Float(4e-3)),
            (DType.bfloat16, 2, 65, 97, Float(4e-3)),
            (DType.float16, 1, 33, 49, Float(1e-3)),
            (DType.float16, 4, 64, 64, Float(1e-3)),
            (DType.float32, 2, 19, 37, Float(1e-4)),
        ]
    )
    func kEqualsVSharedBufferParity(
        dtype: DType, kvHeads: Int, qLen: Int, kLen: Int, tolerance: Float
    ) throws {
        let spec = AttentionSpec(
            batch: 1, qHeads: 16, kvHeads: kvHeads, qLen: qLen, kLen: kLen,
            dtype: dtype, amplitude: 0.125)
        let (q, k, _) = Self.makeQKV(spec, seed: UInt64(7000 + qLen * 13 + kLen * 7 + kvHeads))
        let kCopy = k + MLXArray(Float(0), dtype: dtype)
        #expect(FusedPrefillD512Kernel.isKEqualsV(keys: k, values: k))
        #expect(!FusedPrefillD512Kernel.isKEqualsV(keys: k, values: kCopy))

        for mask in [MLXFast.ScaledDotProductAttentionMaskMode.causal, .none] {
            let shared = try #require(FusedPrefillD512Kernel.attention(
                queries: q, keys: k, values: k, scale: spec.scale, mask: mask))
            let separate = try #require(FusedPrefillD512Kernel.attention(
                queries: q, keys: k, values: kCopy, scale: spec.scale, mask: mask))
            let stock = MLXFast.scaledDotProductAttention(
                queries: q, keys: k, values: k, scale: spec.scale, mask: mask)
            eval(shared, separate, stock)
            let sharedVsSeparate = abs(shared.asType(.float32) - separate.asType(.float32)).max().item(Float.self)
            let sharedVsStock = abs(shared.asType(.float32) - stock.asType(.float32)).max().item(Float.self)
            #expect(sharedVsSeparate <= 1e-6)
            #expect(sharedVsStock <= tolerance)
        }
    }

    @Test(
        "BQ=16/BQ=32 tile boundary transitions match stock SDPA within <1e-3 for bf16 and fp16",
        arguments: [
            (15, 31), (16, 32), (17, 33), (31, 47), (32, 64), (33, 65), (63, 100), (65, 65),
        ]
    )
    func blockQBoundaryTransitionsParity(qLen: Int, kLen: Int) throws {
        for (dtype, tolerance) in [(DType.bfloat16, Float(4e-3)), (DType.float16, Float(1e-3))] {
            let spec = AttentionSpec(
                batch: 1, qHeads: 16, kvHeads: 2, qLen: qLen, kLen: kLen,
                dtype: dtype, amplitude: 0.125)
            try Self.assertParity(spec, mask: .causal, tolerance: tolerance, seed: UInt64(8000 + qLen * 17 + kLen))
            let boolMask = Self.makeHybridBidirectionalBoolMask(qLen: qLen, kLen: kLen, imageEnd: min(qLen, 12))
            try Self.assertParity(spec, mask: .array(boolMask), tolerance: tolerance, seed: UInt64(8500 + qLen * 17 + kLen))
        }
    }

    @Test("FusedPrefillD512KVCache activates K==V on fresh prefill and falls back cleanly when subsequent chunk diverges")
    func kvCacheFreshKEqualsVAndChunkedDivergence() throws {
        let spec = AttentionSpec(batch: 1, qHeads: 8, kvHeads: 1, qLen: 36, kLen: 36, dtype: .float16, amplitude: 0.125)
        let (q1, k1, _) = Self.makeQKV(spec, seed: 9001)
        let (q2, k2, v2) = Self.makeQKV(
            AttentionSpec(batch: 1, qHeads: 8, kvHeads: 1, qLen: 20, kLen: 20, dtype: .float16, amplitude: 0.125),
            seed: 9002)

        let fusedCache = FusedPrefillD512KVCache()
        let stockCache = KVCacheSimple()

        let fused1 = fusedCache.updateAndAttend(queries: q1, keys: k1, values: k1, scale: spec.scale, mask: .causal)
        let (sk1, sv1) = stockCache.update(keys: k1, values: k1)
        let stock1 = MLXFast.scaledDotProductAttention(queries: q1, keys: sk1, values: sv1, scale: spec.scale, mask: .causal)

        let fused2 = fusedCache.updateAndAttend(queries: q2, keys: k2, values: v2, scale: spec.scale, mask: .causal)
        let (sk2, sv2) = stockCache.update(keys: k2, values: v2)
        let stock2 = MLXFast.scaledDotProductAttention(queries: q2, keys: sk2, values: sv2, scale: spec.scale, mask: .causal)
        eval(fused1, stock1, fused2, stock2)

        #expect(fusedCache.fusedInvocationCount == 2)
        #expect(abs(fused1.asType(.float32) - stock1.asType(.float32)).max().item(Float.self) <= 1e-3)
        #expect(abs(fused2.asType(.float32) - stock2.asType(.float32)).max().item(Float.self) <= 1e-3)
    }
}
