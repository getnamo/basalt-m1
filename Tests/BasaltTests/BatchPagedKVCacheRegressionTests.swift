import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private final class DirectUpdateAttentionModel: Module, LLMModel {
    let numHeads = 2
    let headDim = 8
    let embedTable: MLXArray
    let wQ: MLXArray
    let wK: MLXArray
    let wV: MLXArray
    let wOut: MLXArray

    override init() {
        let dim = 16
        (embedTable, wQ, wK, wV, wOut) = withRandomState(MLXRandom.RandomState(seed: 9992)) {
            (
                MLXRandom.normal([32, dim], dtype: .float32) * 0.5 + 0.3,
                MLXRandom.normal([dim, dim], dtype: .float32) * 0.4,
                MLXRandom.normal([dim, dim], dtype: .float32) * 0.4,
                MLXRandom.normal([dim, dim], dtype: .float32) * 0.4,
                MLXRandom.normal([dim, 32], dtype: .float32) * 0.4
            )
        }
        super.init()
    }

    var loraLayers: [Module] { [] }

    func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        [KVCacheSimple()]
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let (b, l) = (inputs.dim(0), inputs.dim(1))
        let h = embedTable[inputs]
        let q = matmul(h, wQ).reshaped(b, l, numHeads, headDim).transposed(0, 2, 1, 3)
        let k = matmul(h, wK).reshaped(b, l, numHeads, headDim).transposed(0, 2, 1, 3)
        let v = matmul(h, wV).reshaped(b, l, numHeads, headDim).transposed(0, 2, 1, 3)
        let mask = createAttentionMask(h: h, cache: cache?.first)
        let (allK, allV) = cache?.first?.update(keys: k, values: v) ?? (k, v)
        let attn = MLXFast.scaledDotProductAttention(
            queries: q, keys: allK, values: allV, scale: 1.0 / sqrt(Float(headDim)), mask: mask)
        let flat = attn.transposed(0, 2, 1, 3).reshaped(b, l, numHeads * headDim)
        return matmul(flat, wOut)
    }
}

private enum PagedRegressionHelper {
    static func syntheticPromptCache(tokens: [Int], kvHeads: Int = 2, headDim: Int = 8) -> PromptCache {
        let simple = KVCacheSimple()
        let kRows = tokens.map { token in
            MLXArray.full([1, kvHeads, 1, headDim], values: MLXArray(Float(token) + 0.25), dtype: .float32)
        }
        let vRows = tokens.map { token in
            MLXArray.full([1, kvHeads, 1, headDim], values: MLXArray(Float(token) * 2.0 + 0.5), dtype: .float32)
        }
        _ = simple.update(keys: concatenated(kRows, axis: 2), values: concatenated(vRows, axis: 2))
        return PromptCache([simple])
    }

    static func verifyRowAttention(
        batch: BatchPagedKVCache, rows: [PagedKVCache], kvHeads: Int = 2, headDim: Int = 8
    ) {
        let b = rows.count
        let q = MLXArray.ones([b, kvHeads, 1, headDim], dtype: .float32) * 0.1
        let kStep = MLXArray.ones([b, kvHeads, 1, headDim], dtype: .float32) * 0.5
        let vStep = MLXArray.ones([b, kvHeads, 1, headDim], dtype: .float32) * 1.5
        let refs = rows.enumerated().map { idx, row -> MLXArray in
            let state = row.state
            let rk = concatenated([state[0], kStep[idx ..< (idx + 1)]], axis: 2)
            let rv = concatenated([state[1], vStep[idx ..< (idx + 1)]], axis: 2)
            return MLXFast.scaledDotProductAttention(
                queries: q[idx ..< (idx + 1)], keys: rk, values: rv,
                scale: 1.0 / sqrt(Float(headDim)), mask: .none)
        }
        let out = batch.updateAndAttend(
            queries: q, keys: kStep, values: vStep,
            scale: 1.0 / sqrt(Float(headDim)), mask: .none)
        eval([out] + refs)
        for idx in 0 ..< b {
            #expect(BatchPagedFixture.maxAbsDiff(out[idx ..< (idx + 1)], refs[idx]) <= 1e-4)
        }
        #expect(batch.checkInvariants() == [])
    }

    static func makeAsymmetricPagedRow(
        prefixLen: Int, tailLen: Int, blockTokens: Int, seed: UInt64
    ) -> (paged: PagedKVCache, ref: KVCacheSimple) {
        withRandomState(MLXRandom.RandomState(seed: seed)) {
            let kPre = (MLXRandom.normal([1, 2, prefixLen, 32]) * 0.25).asType(.float32)
            let vPre = (MLXRandom.normal([1, 2, prefixLen, 16]) * 0.25).asType(.float32)
            let kTail = (MLXRandom.normal([1, 2, tailLen, 32]) * 0.25).asType(.float32)
            let vTail = (MLXRandom.normal([1, 2, tailLen, 16]) * 0.25).asType(.float32)
            let paged = PagedKVCache(blockTokens: blockTokens)
            paged.state = [kPre, vPre]
            _ = paged.update(keys: kTail, values: vTail)
            let ref = KVCacheSimple()
            _ = ref.update(keys: concatenated([kPre, kTail], axis: 2), values: concatenated([vPre, vTail], axis: 2))
            return (paged, ref)
        }
    }

    static func runPagedIteratorPair(
        model: any LanguageModel, shortPrompt: [Int], longPrompt: [Int], steps: Int
    ) throws -> (short: [Int], long: [Int]) {
        let core = BatchCore(model: model, slots: 2)
        let seat1 = try #require(core.decoder.seat(on: core, paged: true))
        let seat2 = try #require(core.decoder.seat(on: core, paged: true))
        let decoding = DecodingSettings(
            processor: nil,
            sampler: GenerateParameters(temperature: 0).sampler(),
            prefill: PrefillParameters(),
            maxTokens: steps)
        var iter1 = try BatchedTokenIterator(
            input: LMInput(tokens: MLXArray(shortPrompt.map(Int32.init))),
            model: model, layers: [PagedKVCache(blockTokens: 4)],
            decoding: decoding, stopTokens: [], seat: seat1)
        var iter2 = try BatchedTokenIterator(
            input: LMInput(tokens: MLXArray(longPrompt.map(Int32.init))),
            model: model, layers: [PagedKVCache(blockTokens: 4)],
            decoding: decoding, stopTokens: [], seat: seat2)
        var out1: [Int] = []
        var out2: [Int] = []
        for _ in 0 ..< steps {
            if let t1 = iter1.next() { out1.append(t1) }
            if let t2 = iter2.next() { out2.append(t2) }
        }
        return (out1, out2)
    }
}

extension BatchPagedKVCacheTests {
    @Test("In-place split of a leased PromptCacheNode refreshes layersID so row 2 does not alias row 1 primarySharedK")
    func splitLeasedNodeDoesNotAliasStaleSharedPrefix() throws {
        var tree = PromptCacheTree(byteBudget: ByteCount(1 << 24), anchorLimit: 4)
        let promptA = Array(1 ... 16)
        tree.store("split", tokens: promptA, cache: PagedRegressionHelper.syntheticPromptCache(tokens: promptA))
        let node = try #require(tree.roots["split"]?.children[1])
        let idBefore = node.layersID

        guard let lease1 = tree.lease("split", for: promptA + [99], pagedBlockTokens: 4) else {
            Issue.record("missing pre-split lease")
            return
        }
        let promptB = Array(1 ... 8) + Array(101 ... 108)
        tree.store("split", tokens: promptB, cache: PagedRegressionHelper.syntheticPromptCache(tokens: promptB))
        #expect(node.layersID != idBefore)

        guard let lease2 = tree.lease("split", for: promptA + [98], pagedBlockTokens: 4) else {
            Issue.record("missing post-split lease")
            return
        }
        let row1 = try #require(lease1.cache.layers.first as? PagedKVCache)
        let row2 = try #require(lease2.cache.layers.first as? PagedKVCache)
        let batch = BatchPagedKVCache(blockTokens: 4, requiresAttentionThroughCache: true)
        batch.append([row1, row2])
        let state = batch.state
        eval(state)
        #expect(BatchPagedFixture.maxAbsDiff(state[0][0 ..< 1], row1.state[0]) == 0)
        #expect(BatchPagedFixture.maxAbsDiff(state[0][1 ..< 2], row2.state[0]) == 0)
        #expect(BatchPagedFixture.maxAbsDiff(state[1][1 ..< 2], row2.state[1]) == 0)
        PagedRegressionHelper.verifyRowAttention(batch: batch, rows: [row1, row2])
    }

    @Test("In-place merge of a leased PromptCacheNode refreshes layersID so row 2 neither aliases nor reads OOB")
    func mergeLeasedNodeDoesNotAliasOrReadOOB() throws {
        var tree = PromptCacheTree(byteBudget: ByteCount(1 << 24), anchorLimit: 4)
        let promptA = Array(1 ... 12)
        let promptB = Array(1 ... 4) + Array(201 ... 204)
        tree.store("merge", tokens: promptA, cache: PagedRegressionHelper.syntheticPromptCache(tokens: promptA))
        tree.store("merge", tokens: promptB, cache: PagedRegressionHelper.syntheticPromptCache(tokens: promptB))
        let head = try #require(tree.roots["merge"]?.children[1])
        let nodeA = try #require(head.children[5])
        let idBefore = nodeA.layersID

        guard let lease1 = tree.lease("merge", for: promptA + [99], pagedBlockTokens: 4) else {
            Issue.record("missing pre-merge lease")
            return
        }
        let rowDirect = try #require(PagedKVCache.borrowing([(nodeA, 8)], layer: 0, blockTokens: 4))
        tree.rebudget(head.bytes + nodeA.bytes)
        #expect(nodeA.tokens.count == 12)
        #expect(nodeA.layersID != idBefore)

        guard let lease2 = tree.lease("merge", for: promptA + [98], pagedBlockTokens: 4) else {
            Issue.record("missing post-merge lease")
            return
        }
        let row1 = try #require(lease1.cache.layers.first as? PagedKVCache)
        let row2 = try #require(lease2.cache.layers.first as? PagedKVCache)

        let primaryBatch = BatchPagedKVCache(blockTokens: 4, requiresAttentionThroughCache: true)
        primaryBatch.append([rowDirect, row2])
        let primaryState = primaryBatch.state
        eval(primaryState)
        #expect(BatchPagedFixture.maxAbsDiff(primaryState[0][1 ..< 2], row2.state[0]) == 0)
        PagedRegressionHelper.verifyRowAttention(batch: primaryBatch, rows: [rowDirect, row2])

        let secondaryBatch = BatchPagedKVCache(blockTokens: 4, requiresAttentionThroughCache: true)
        secondaryBatch.append([row1, row2])
        let secondaryState = secondaryBatch.state
        eval(secondaryState)
        #expect(BatchPagedFixture.maxAbsDiff(secondaryState[0][1 ..< 2], row2.state[0]) == 0)
        PagedRegressionHelper.verifyRowAttention(batch: secondaryBatch, rows: [row1, row2])
    }
}

extension BatchPagedKVCacheTests {
    @Test("Direct cache.update model with unequal row lengths gets left-padding mask and exact solo greedy parity")
    func directUpdateModelUnequalRowsSoloParity() throws {
        let model = DirectUpdateAttentionModel()
        #expect(try !BatchPagedKVCache.modelAttendsThroughCache(model))

        let shortPrompt = [1, 4, 7]
        let longPrompt = [1, 4, 7, 11, 15, 2, 8, 19, 23, 5, 13]
        let steps = 6
        let soloShort = try BatchFixture.soloGreedy(model, shortPrompt, steps: steps)
        let soloLong = try BatchFixture.soloGreedy(model, longPrompt, steps: steps)
        let batched = try PagedRegressionHelper.runPagedIteratorPair(
            model: model, shortPrompt: shortPrompt, longPrompt: longPrompt, steps: steps)
        #expect(batched.short == soloShort)
        #expect(batched.long == soloLong)
    }

    @Test("PagedAttentionMetal handles <8-element inputs (B=1, Hq=1, Hkv=1, D=4) with, without, and empty shared")
    func metalSmallTensorAddressSpaces() {
        let smallCases: [PagedMetalCase] = [
            PagedMetalCase(batch: 1, numHeads: 1, numKVHeads: 1, headDim: 4, blockTokens: 1, seqLens: [1], sharedBlocks: 0, forcedSplits: 1, kEqV: false),
            PagedMetalCase(batch: 1, numHeads: 1, numKVHeads: 1, headDim: 4, blockTokens: 1, seqLens: [3], sharedBlocks: 1, forcedSplits: 1, kEqV: false),
            PagedMetalCase(batch: 1, numHeads: 1, numKVHeads: 1, headDim: 4, blockTokens: 1, seqLens: [3], sharedBlocks: 1, forcedSplits: 2, kEqV: true),
        ]
        let dtypeChecks: [(DType, Float)] = [(.float32, 1e-4), (.float16, 1e-3), (.bfloat16, 4e-3)]
        for (caseIdx, spec) in smallCases.enumerated() {
            for (dtypeIdx, (dtype, tol)) in dtypeChecks.enumerated() {
                let (inputs, denseK, denseV) = BatchPagedFixture.buildSyntheticInputs(
                    spec, dtype: dtype, seed: UInt64(4000 + caseIdx * 31 + dtypeIdx))
                let got = PagedAttentionMetal.decode(inputs, forcedSplits: spec.forcedSplits)
                let cpu = MLXArray(PagedAttentionMetal.cpuDecode(inputs), got.shape)
                let ref = MLXFast.scaledDotProductAttention(
                    queries: inputs.queries, keys: denseK[0], values: denseV[0],
                    scale: inputs.scale, mask: .none)
                eval(got, cpu, ref)
                #expect(BatchPagedFixture.maxAbsDiff(got, cpu) <= tol)
                #expect(BatchPagedFixture.maxAbsDiff(got, ref) <= tol)
            }
        }
        let (baseInputs, denseK, denseV) = BatchPagedFixture.buildSyntheticInputs(smallCases[0], dtype: .float32, seed: 4099)
        var emptySharedInputs = baseInputs
        let emptyBuf = MLXArray.zeros([1, 0, 4], dtype: .float32)
        emptySharedInputs.shared = PagedAttentionMetal.KVBuffers(keys: emptyBuf, values: emptyBuf)
        if Device.defaultDevice() == .gpu {
            #expect(PagedAttentionMetal.supports(emptySharedInputs))
        }
        let gotEmpty = PagedAttentionMetal.decode(emptySharedInputs, forcedSplits: 1)
        let refEmpty = MLXFast.scaledDotProductAttention(
            queries: emptySharedInputs.queries, keys: denseK[0], values: denseV[0],
            scale: emptySharedInputs.scale, mask: .none)
        eval(gotEmpty, refEmpty)
        #expect(BatchPagedFixture.maxAbsDiff(gotEmpty, refEmpty) <= 1e-4)
    }

    @Test("BatchPagedKVCache supports asymmetric K/V head dimensions (D_k=32, D_v=16) across append, update and attend")
    func asymmetricKeyValueHeadDims() {
        let row0 = PagedRegressionHelper.makeAsymmetricPagedRow(prefixLen: 4, tailLen: 2, blockTokens: 4, seed: 5101)
        let row1 = PagedRegressionHelper.makeAsymmetricPagedRow(prefixLen: 4, tailLen: 6, blockTokens: 4, seed: 5102)
        let batch = BatchPagedKVCache(blockTokens: 4, requiresAttentionThroughCache: true)
        batch.append([row0.paged, row1.paged])
        #expect(batch.checkInvariants() == [])

        withRandomState(MLXRandom.RandomState(seed: 5103)) {
            for _ in 0 ..< 5 {
                let kStep = (MLXRandom.normal([2, 2, 1, 32]) * 0.25).asType(.float32)
                let vStep = (MLXRandom.normal([2, 2, 1, 16]) * 0.25).asType(.float32)
                let (r0K, r0V) = row0.ref.update(keys: kStep[0 ..< 1], values: vStep[0 ..< 1])
                let (r1K, r1V) = row1.ref.update(keys: kStep[1 ..< 2], values: vStep[1 ..< 2])
                let (bK, bV) = batch.update(keys: kStep, values: vStep)
                eval(bK, bV, r0K, r0V, r1K, r1V)
                #expect(bK.shape == [2, 2, r1K.dim(2), 32])
                #expect(bV.shape == [2, 2, r1V.dim(2), 16])
                let pad0 = r1K.dim(2) - r0K.dim(2)
                #expect(BatchPagedFixture.maxAbsDiff(bK[0 ..< 1, 0..., pad0..., 0...], r0K) == 0)
                #expect(BatchPagedFixture.maxAbsDiff(bV[0 ..< 1, 0..., pad0..., 0...], r0V) == 0)
                #expect(BatchPagedFixture.maxAbsDiff(bK[1 ..< 2], r1K) == 0)
                #expect(BatchPagedFixture.maxAbsDiff(bV[1 ..< 2], r1V) == 0)
                #expect(batch.checkInvariants() == [])
            }

            let q = (MLXRandom.normal([2, 4, 1, 32]) * 0.25).asType(.float32)
            let kStep = (MLXRandom.normal([2, 2, 1, 32]) * 0.25).asType(.float32)
            let vStep = (MLXRandom.normal([2, 2, 1, 16]) * 0.25).asType(.float32)
            let (r0K, r0V) = row0.ref.update(keys: kStep[0 ..< 1], values: vStep[0 ..< 1])
            let (r1K, r1V) = row1.ref.update(keys: kStep[1 ..< 2], values: vStep[1 ..< 2])
            let scale: Float = 1.0 / sqrt(32.0)
            let ref0 = MLXFast.scaledDotProductAttention(queries: q[0 ..< 1], keys: r0K, values: r0V, scale: scale, mask: .none)
            let ref1 = MLXFast.scaledDotProductAttention(queries: q[1 ..< 2], keys: r1K, values: r1V, scale: scale, mask: .none)
            let out = batch.updateAndAttend(queries: q, keys: kStep, values: vStep, scale: scale, mask: .none)
            eval(out, ref0, ref1)
            #expect(out.shape == [2, 4, 1, 16])
            #expect(BatchPagedFixture.maxAbsDiff(out[0 ..< 1], ref0) <= 1e-4)
            #expect(BatchPagedFixture.maxAbsDiff(out[1 ..< 2], ref1) <= 1e-4)
            #expect(batch.checkInvariants() == [])
        }
    }
}
