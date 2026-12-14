import BasaltCore
import Foundation
import MLX

package enum PagedAttentionMetal {
    package static let supportedDTypes: Set<DType> = [.bfloat16, .float16, .float32]
    package static let maxHeadDim = 512

    package struct KVBuffers {
        package var keys: MLXArray
        package var values: MLXArray

        package init(keys: MLXArray, values: MLXArray) {
            self.keys = keys
            self.values = values
        }
    }

    package struct BlockLayout {
        package var blockTable: MLXArray
        package var seqLens: MLXArray
        package var maxSeqLen: Int
        package var blockTokens: Int

        package init(blockTable: MLXArray, seqLens: MLXArray, maxSeqLen: Int, blockTokens: Int) {
            self.blockTable = blockTable
            self.seqLens = seqLens
            self.maxSeqLen = maxSeqLen
            self.blockTokens = blockTokens
        }
    }

    package struct Inputs {
        package var queries: MLXArray
        package var pool: KVBuffers
        package var shared: KVBuffers?
        package var layout: BlockLayout
        package var scale: Float
        package var kEqV: Bool

        package init(
            queries: MLXArray,
            pool: KVBuffers,
            shared: KVBuffers? = nil,
            layout: BlockLayout,
            scale: Float,
            kEqV: Bool = false
        ) {
            self.queries = queries
            self.pool = pool
            self.shared = shared
            self.layout = layout
            self.scale = scale
            self.kEqV = kEqV
        }
    }

    private struct LaunchConfig {
        let batch: Int
        let numHeads: Int
        let numKVHeads: Int
        let headDim: Int
        let vecW: Int
        let chunks: Int
        let gqaGroup: Int
        let fullSimd: Bool
        let hasShared: Bool
        let sharedLen: Int
        let maxBlocks: Int
        let numSplits: Int
        let origType: DType
    }

    package static func supports(_ inputs: Inputs) -> Bool {
        guard Device.defaultDevice() == .gpu,
              inputs.queries.ndim == 4, inputs.queries.dim(2) == 1,
              inputs.pool.keys.ndim == 4, inputs.pool.values.ndim == 4,
              supportedDTypes.contains(inputs.queries.dtype),
              inputs.pool.keys.dtype == inputs.queries.dtype,
              inputs.pool.values.dtype == inputs.queries.dtype
        else { return false }
        return hasValidShapes(inputs) && hasValidShared(inputs)
    }

    private static func hasValidShapes(_ inputs: Inputs) -> Bool {
        let (b, hQ, d) = (inputs.queries.dim(0), inputs.queries.dim(1), inputs.queries.dim(3))
        let hKV = inputs.pool.keys.dim(1)
        return b > 0 && hQ > 0 && hKV > 0 && hQ.isMultiple(of: hKV)
            && d > 0 && d <= maxHeadDim && inputs.layout.blockTokens > 0
            && inputs.pool.keys.dim(0) > 0
            && inputs.pool.keys.dim(2) == inputs.layout.blockTokens
            && inputs.pool.keys.dim(3) == d
            && inputs.pool.values.shape == inputs.pool.keys.shape
            && inputs.layout.blockTable.ndim == 2 && inputs.layout.blockTable.dim(0) == b
            && inputs.layout.seqLens.ndim == 1 && inputs.layout.seqLens.dim(0) == b
    }

    private static func hasValidShared(_ inputs: Inputs) -> Bool {
        guard let shared = inputs.shared else { return true }
        return shared.keys.ndim == 3 && shared.values.ndim == 3
            && shared.keys.dtype == inputs.queries.dtype && shared.values.dtype == inputs.queries.dtype
            && shared.keys.dim(0) == inputs.pool.keys.dim(1) && shared.keys.dim(2) == inputs.queries.dim(3)
            && shared.values.shape == shared.keys.shape
    }

    package static func splitCount(batch: Int, numHeads: Int, maxSeqLen: Int) -> Int {
        guard maxSeqLen > 256 else { return 1 }
        let totalHeads = max(1, batch * numHeads)
        let desired = max(1, (128 + totalHeads - 1) / totalHeads)
        let maxByLen = max(1, (maxSeqLen + 255) / 256)
        let minForLong = maxSeqLen >= 2048 ? 4 : (maxSeqLen >= 1024 ? 2 : 1)
        return min(16, max(minForLong, min(desired, maxByLen)))
    }

    package static func decode(_ inputs: Inputs, forcedSplits: Int? = nil) -> MLXArray {
        let origType = inputs.queries.dtype
        if inputs.queries.dim(0) == 0 || inputs.layout.maxSeqLen <= 0 {
            return MLXArray.zeros(inputs.queries.shape, dtype: origType)
        }
        guard supports(inputs) else {
            let host = cpuDecode(inputs)
            return MLXArray(host, inputs.queries.shape).asType(origType)
        }
        return dispatchMetal(inputs, config: makeConfig(inputs, forcedSplits: forcedSplits))
    }

    private static func makeConfig(_ inputs: Inputs, forcedSplits: Int?) -> LaunchConfig {
        let b = inputs.queries.dim(0)
        let hQ = inputs.queries.dim(1)
        let d = inputs.queries.dim(3)
        let hKV = inputs.pool.keys.dim(1)
        let gqaRatio = hQ / hKV
        let gqaGroup = gqaRatio.isMultiple(of: 4) ? 4 : (gqaRatio.isMultiple(of: 2) ? 2 : 1)
        let vecW = d.isMultiple(of: 128) ? 4 : 1
        let chunks = (d + 32 * vecW - 1) / (32 * vecW)
        let numSplits = max(1, min(16, forcedSplits ?? splitCount(batch: b, numHeads: hQ, maxSeqLen: inputs.layout.maxSeqLen)))
        let shared = activeShared(inputs)
        return LaunchConfig(
            batch: b, numHeads: hQ, numKVHeads: hKV, headDim: d,
            vecW: vecW, chunks: chunks, gqaGroup: gqaGroup,
            fullSimd: d == chunks * 32 * vecW,
            hasShared: shared != nil,
            sharedLen: shared?.keys.dim(1) ?? 0,
            maxBlocks: inputs.layout.blockTable.dim(1),
            numSplits: numSplits, origType: inputs.queries.dtype)
    }

    private static func dispatchMetal(_ inputs: Inputs, config c: LaunchConfig) -> MLXArray {
        let qContig = contiguous(inputs.queries).reshaped(c.batch, c.numHeads, c.headDim)
        let pK = contiguous(inputs.pool.keys)
        let pV = inputs.kEqV ? pK : contiguous(inputs.pool.values)
        let shared = activeShared(inputs)
        let sK = shared.map { contiguous($0.keys) } ?? pK
        let sV = shared.map { inputs.kEqV ? sK : contiguous($0.values) } ?? pV
        let shapes = MLXArray([
            Int32(c.batch), Int32(c.numHeads), Int32(c.numKVHeads), Int32(c.headDim),
            Int32(inputs.layout.blockTokens), Int32(c.maxBlocks), Int32(c.sharedLen), Int32(c.numSplits),
        ])
        let kernelInputs = [
            qContig, pK, pV, sK, sV,
            contiguous(inputs.layout.blockTable.asType(.int32)),
            contiguous(inputs.layout.seqLens.asType(.int32)),
            MLXArray([inputs.scale]), shapes,
        ]
        let template: [(String, KernelTemplateArg)] = [
            ("T", c.origType), ("VEC_W", c.vecW), ("CHUNKS", c.chunks),
            ("GQA_GROUP", c.gqaGroup), ("FULL_SIMD", c.fullSimd),
            ("HAS_SHARED", c.hasShared), ("K_EQ_V", inputs.kEqV),
        ]
        let numQGroups = (c.numHeads + c.gqaGroup - 1) / c.gqaGroup
        if c.numSplits == 1 {
            let out = pagedDecodeDirectKernel(
                kernelInputs, template: template,
                grid: (32, c.gqaGroup * numQGroups, c.batch),
                threadGroup: (32, c.gqaGroup, 1),
                outputShapes: [[c.batch, c.numHeads, c.headDim]],
                outputDTypes: [c.origType]
            )[0]
            return out.reshaped(c.batch, c.numHeads, 1, c.headDim)
        }
        let partials = pagedDecodeSplitKKernel(
            kernelInputs, template: template,
            grid: (32 * c.numSplits, c.gqaGroup * numQGroups, c.batch),
            threadGroup: (32, c.gqaGroup, 1),
            outputShapes: [[c.batch, c.numHeads, c.numSplits, c.headDim], [c.batch, c.numHeads, c.numSplits], [c.batch, c.numHeads, c.numSplits]],
            outputDTypes: [.float32, .float32, .float32]
        )
        let reduced = pagedDecodeReduceKernel(
            [partials[0], partials[1], partials[2], shapes],
            template: [("T", c.origType), ("VEC_W", c.vecW), ("CHUNKS", c.chunks), ("FULL_SIMD", c.fullSimd)],
            grid: (32, c.numHeads, c.batch), threadGroup: (32, 1, 1),
            outputShapes: [[c.batch, c.numHeads, c.headDim]], outputDTypes: [c.origType]
        )[0]
        return reduced.reshaped(c.batch, c.numHeads, 1, c.headDim)
    }
}

extension PagedAttentionMetal {
    private struct CPUContext {
        let q: [Float]
        let pk: [Float]
        let pv: [Float]
        let sk: [Float]
        let sv: [Float]
        let bt: [Int32]
        let lens: [Int32]
        let hQ: Int
        let hKV: Int
        let d: Int
        let blockTokens: Int
        let maxBlocks: Int
        let sharedLen: Int
        let scale: Float
    }

    package static func cpuDecode(_ inputs: Inputs) -> [Float] {
        let (b, hQ, d) = (inputs.queries.dim(0), inputs.queries.dim(1), inputs.queries.dim(3))
        let hKV = inputs.pool.keys.dim(1)
        guard b > 0, hQ > 0, hKV > 0, d > 0 else { return [] }
        let shared = activeShared(inputs)
        let pk = inputs.pool.keys.asType(.float32).asArray(Float.self)
        let sk = shared?.keys.asType(.float32).asArray(Float.self) ?? []
        let ctx = CPUContext(
            q: inputs.queries.asType(.float32).asArray(Float.self),
            pk: pk,
            pv: inputs.kEqV ? pk : inputs.pool.values.asType(.float32).asArray(Float.self),
            sk: sk,
            sv: inputs.kEqV ? sk : (shared?.values.asType(.float32).asArray(Float.self) ?? []),
            bt: inputs.layout.blockTable.asType(.int32).asArray(Int32.self),
            lens: inputs.layout.seqLens.asType(.int32).asArray(Int32.self),
            hQ: hQ, hKV: hKV, d: d,
            blockTokens: inputs.layout.blockTokens,
            maxBlocks: inputs.layout.blockTable.dim(1),
            sharedLen: shared?.keys.dim(1) ?? 0,
            scale: inputs.scale)
        var out = [Float](repeating: 0, count: b * hQ * d)
        for bi in 0 ..< b {
            guard Int(ctx.lens[bi]) > 0 else { continue }
            for hq in 0 ..< hQ {
                let row = cpuAttendHead(ctx, batch: bi, head: hq)
                let dst = (bi * hQ + hq) * d
                for c in 0 ..< d { out[dst + c] = row[c] }
            }
        }
        return out
    }

    private struct SoftmaxState {
        var m: Float = -.infinity
        var l: Float = 0
        var acc: [Float]
    }

    private static func cpuAttendHead(_ ctx: CPUContext, batch bi: Int, head hq: Int) -> [Float] {
        let seqLen = Int(ctx.lens[bi])
        let hkv = hq / max(1, ctx.hQ / ctx.hKV)
        let qOff = (bi * ctx.hQ + hq) * ctx.d
        var state = SoftmaxState(acc: [Float](repeating: 0, count: ctx.d))
        let numBlocks = (seqLen + ctx.blockTokens - 1) / ctx.blockTokens
        for blk in 0 ..< numBlocks {
            let phys = Int(ctx.bt[bi * ctx.maxBlocks + blk])
            let count = min(ctx.blockTokens, seqLen - blk * ctx.blockTokens)
            let isShared = phys < 0
            let base = isShared
                ? (hkv * ctx.sharedLen + (-phys - 1) * ctx.blockTokens) * ctx.d
                : (phys * ctx.hKV + hkv) * ctx.blockTokens * ctx.d
            cpuAttendBlock(ctx, qOff: qOff, base: base, count: count, isShared: isShared, state: &state)
        }
        let invL: Float = (state.l.isNaN || state.m.isNaN) ? .nan : (state.l > 0 ? 1.0 / state.l : 0)
        return state.acc.map { $0 * invL }
    }

    private static func onlineSoftmaxStep(score: Float, state: inout SoftmaxState) -> (alpha: Float, beta: Float) {
        let mPrev = state.m
        if score.isNaN || mPrev.isNaN {
            state.m = .nan
            state.l = .nan
            return (.nan, .nan)
        }
        let mNew = max(mPrev, score)
        let alpha: Float = mNew == -.infinity ? 0 : (mPrev == mNew ? 1 : (mPrev > -.infinity ? expf(mPrev - mNew) : 0))
        let beta: Float = mNew == -.infinity ? 0 : (score == mNew ? 1 : (score > -.infinity ? expf(score - mNew) : 0))
        state.l = state.l * alpha + beta
        state.m = mNew
        return (alpha, beta)
    }

    private static func cpuAttendBlock(
        _ ctx: CPUContext, qOff: Int, base: Int, count: Int, isShared: Bool, state: inout SoftmaxState
    ) {
        let kSrc = isShared ? ctx.sk : ctx.pk
        let vSrc = isShared ? ctx.sv : ctx.pv
        for t in 0 ..< count {
            let tokBase = base + t * ctx.d
            var dot: Float = 0
            for c in 0 ..< ctx.d { dot += ctx.q[qOff + c] * kSrc[tokBase + c] }
            let (alpha, beta) = onlineSoftmaxStep(score: dot * ctx.scale, state: &state)
            for c in 0 ..< ctx.d { state.acc[c] = state.acc[c] * alpha + beta * vSrc[tokBase + c] }
        }
    }
    private static func activeShared(_ inputs: Inputs) -> KVBuffers? {
        guard let shared = inputs.shared,
              shared.keys.ndim == 3, shared.values.ndim == 3,
              shared.keys.dim(1) > 0
        else { return nil }
        return shared
    }
}
