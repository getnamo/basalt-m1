import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

struct PagedMetalCase: Sendable, CustomTestStringConvertible {
    let batch: Int
    let numHeads: Int
    let numKVHeads: Int
    let headDim: Int
    let blockTokens: Int
    let seqLens: [Int]
    let sharedBlocks: Int
    let forcedSplits: Int
    let kEqV: Bool

    var testDescription: String {
        "B=\(batch) Hq=\(numHeads) Hkv=\(numKVHeads) D=\(headDim) blk=\(blockTokens) splits=\(forcedSplits) kEqV=\(kEqV)"
    }
}

enum BatchPagedFixture {
    static func buildSyntheticInputs(_ spec: PagedMetalCase, dtype: DType, seed: UInt64) -> (
        inputs: PagedAttentionMetal.Inputs, denseKeys: [MLXArray], denseValues: [MLXArray]
    ) {
        withRandomState(MLXRandom.RandomState(seed: seed)) {
            let maxBlocks = max(1, spec.seqLens.map { ($0 + spec.blockTokens - 1) / spec.blockTokens }.max() ?? 1)
            let sharedLen = max(spec.sharedBlocks * spec.blockTokens, 0)
            let sharedK: MLXArray? = sharedLen > 0
                ? (MLXRandom.normal([spec.numKVHeads, sharedLen, spec.headDim]) * 0.25).asType(dtype)
                : nil
            let sharedV: MLXArray? = sharedLen > 0
                ? (spec.kEqV ? sharedK : (MLXRandom.normal([spec.numKVHeads, sharedLen, spec.headDim]) * 0.25).asType(dtype))
                : nil
            var flatTable = [Int32](repeating: 0, count: spec.batch * maxBlocks)
            var nextPhys = 0
            for bi in 0 ..< spec.batch {
                let nBlocks = (spec.seqLens[bi] + spec.blockTokens - 1) / spec.blockTokens
                for blk in 0 ..< nBlocks {
                    if blk < spec.sharedBlocks && (blk + 1) * spec.blockTokens <= spec.seqLens[bi] {
                        flatTable[bi * maxBlocks + blk] = Int32(-(blk + 1))
                    } else {
                        flatTable[bi * maxBlocks + blk] = Int32(nextPhys)
                        nextPhys += 1
                    }
                }
            }
            let poolCap = max(1, nextPhys)
            let poolK = (MLXRandom.normal([poolCap, spec.numKVHeads, spec.blockTokens, spec.headDim]) * 0.25).asType(dtype)
            let poolV = spec.kEqV ? poolK : (MLXRandom.normal([poolCap, spec.numKVHeads, spec.blockTokens, spec.headDim]) * 0.25).asType(dtype)
            let q = (MLXRandom.normal([spec.batch, spec.numHeads, 1, spec.headDim]) * 0.25).asType(dtype)
            let bt = MLXArray(flatTable, [spec.batch, maxBlocks])
            let lens = MLXArray(spec.seqLens.map(Int32.init))
            let sharedBuffers: PagedAttentionMetal.KVBuffers? = if let sk = sharedK, let sv = sharedV {
                PagedAttentionMetal.KVBuffers(keys: sk, values: sv)
            } else {
                nil
            }
            let inputs = PagedAttentionMetal.Inputs(
                queries: q,
                pool: PagedAttentionMetal.KVBuffers(keys: poolK, values: poolV),
                shared: sharedBuffers,
                layout: PagedAttentionMetal.BlockLayout(
                    blockTable: bt, seqLens: lens,
                    maxSeqLen: spec.seqLens.max() ?? 0,
                    blockTokens: spec.blockTokens),
                scale: 1.0 / sqrt(Float(spec.headDim)),
                kEqV: spec.kEqV)
            let (dk, dv) = assembleDense(inputs: inputs, flatTable: flatTable, maxBlocks: maxBlocks, spec: spec)
            return (inputs, dk, dv)
        }
    }

    private static func assembleDense(
        inputs: PagedAttentionMetal.Inputs, flatTable: [Int32], maxBlocks: Int, spec: PagedMetalCase
    ) -> ([MLXArray], [MLXArray]) {
        var denseK: [MLXArray] = []
        var denseV: [MLXArray] = []
        for bi in 0 ..< spec.batch {
            let seqLen = spec.seqLens[bi]
            let nBlocks = (seqLen + spec.blockTokens - 1) / spec.blockTokens
            var kParts: [MLXArray] = []
            var vParts: [MLXArray] = []
            for blk in 0 ..< nBlocks {
                let phys = Int(flatTable[bi * maxBlocks + blk])
                let used = min(spec.blockTokens, seqLen - blk * spec.blockTokens)
                if phys < 0, let shared = inputs.shared {
                    let start = (-phys - 1) * spec.blockTokens
                    kParts.append(shared.keys[0..., start ..< (start + used), 0...].expandedDimensions(axis: 0))
                    vParts.append(shared.values[0..., start ..< (start + used), 0...].expandedDimensions(axis: 0))
                } else {
                    kParts.append(inputs.pool.keys[phys, 0..., ..<used, 0...].expandedDimensions(axis: 0))
                    vParts.append(inputs.pool.values[phys, 0..., ..<used, 0...].expandedDimensions(axis: 0))
                }
            }
            if kParts.isEmpty {
                let empty = MLXArray.zeros([1, spec.numKVHeads, 0, spec.headDim], dtype: inputs.pool.keys.dtype)
                denseK.append(empty)
                denseV.append(empty)
            } else {
                denseK.append(kParts.count == 1 ? kParts[0] : concatenated(kParts, axis: 2))
                denseV.append(vParts.count == 1 ? vParts[0] : concatenated(vParts, axis: 2))
            }
        }
        return (denseK, denseV)
    }

    static func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
    }

    static func prepareBatched(
        model: any LanguageModel,
        tree: inout PromptCacheTree,
        prefix: [Int32],
        suffixes: [[Int32]],
        paged: Bool
    ) throws -> (layers: [KVCache], firstTokens: [Int]) {
        let routePaged = try BatchPagedKVCache.modelAttendsThroughCache(model)
        var rows: [[KVCache]] = []
        var firsts: [Int] = []
        for suffix in suffixes {
            let full = prefix.map(Int.init) + suffix.map(Int.init)
            guard let lease = tree.lease(
                PagedFixture.namespace, for: full,
                pagedBlockTokens: paged ? PagedFixture.blockTokens : nil)
            else {
                throw BasaltError.inferenceError("missing prompt cache lease")
            }
            let layers = lease.cache.layers
            let out = model(LMInput.Text(tokens: MLXArray(suffix)[.newAxis]), cache: layers, state: nil)
            let token = argMax(out.logits[0, -1]).item(Int.self)
            eval([out.logits] + layers.flatMap { $0.innerState() })
            rows.append(layers)
            firsts.append(token)
        }
        let batchLayers: [KVCache] = rows[0].indices.map { layerIndex in
            let sample = rows[0][layerIndex]
            if let pagedRow = sample as? PagedKVCache {
                let batch = BatchPagedKVCache(
                    blockTokens: pagedRow.pool.table.blockTokens,
                    requiresAttentionThroughCache: routePaged)
                batch.append(rows.map { $0[layerIndex] })
                return batch
            }
            let batch = BatchCore.batchLayer(sample)
            BatchCore.join(rows.map { $0[layerIndex] }, into: batch)
            return batch
        }
        return (batchLayers, firsts)
    }

    static func filterLayers(_ layers: [KVCache], keeping kept: [Int]) {
        let idx = MLXArray(kept.map(Int32.init))
        for layer in layers {
            if let paged = layer as? BatchPagedKVCache { paged.filter(rows: kept) }
            else if let batch = layer as? BatchKVCache { batch.filter(rows: kept) }
            else if let rotating = layer as? BatchRotatingKVCache { rotating.filter(rows: kept) }
            else if let recurrent = layer as? ArraysCache { recurrent.filter(batchIndices: idx) }
        }
    }

    struct ParityRun {
        let model: any LanguageModel
        let stock: [KVCache]
        let paged: [KVCache]
        let initialTokens: [Int]
        let steps: Int
        let evictStep: Int?
        let evictKept: [Int]
        let label: String
    }

    static func verifySteps(_ run: ParityRun) {
        var tokens = run.initialTokens
        let pagedLayers = run.paged.compactMap { $0 as? BatchPagedKVCache }
        for step in 0 ..< run.steps {
            if let evictStep = run.evictStep, step == evictStep {
                filterLayers(run.stock, keeping: run.evictKept)
                filterLayers(run.paged, keeping: run.evictKept)
                tokens = run.evictKept.map { tokens[$0] }
            }
            let stockLogits = BatchKVCacheTests.batchStep(run.model, run.stock, tokens)
            let pagedLogits = BatchKVCacheTests.batchStep(run.model, run.paged, tokens)
            eval(stockLogits, pagedLogits)
            let stockNext = argMax(stockLogits, axis: -1).asArray(Int.self)
            let pagedNext = argMax(pagedLogits, axis: -1).asArray(Int.self)
            #expect(pagedNext == stockNext, "\(run.label) step \(step): greedy tokens diverged")
            let gap = maxAbsDiff(pagedLogits, stockLogits)
            let scale = max(abs(stockLogits.asType(.float32)).max().item(Float.self), 1e-6)
            #expect(gap / scale <= 1e-3, "\(run.label) step \(step): relative logit gap \(gap / scale) > 1e-3")
            for layer in pagedLayers { #expect(layer.checkInvariants() == []) }
            tokens = stockNext
        }
    }
}

@Suite("PagedAttentionMetal and BatchPagedKVCache parity, CoW sharing and TinyModel batched decode (#999, #228)", .serialized)
struct BatchPagedKVCacheTests {
    static let metalCases: [PagedMetalCase] = [
        PagedMetalCase(batch: 1, numHeads: 4, numKVHeads: 2, headDim: 16, blockTokens: 4, seqLens: [11], sharedBlocks: 2, forcedSplits: 1, kEqV: false),
        PagedMetalCase(batch: 4, numHeads: 4, numKVHeads: 2, headDim: 64, blockTokens: 16, seqLens: [19, 37, 50, 64], sharedBlocks: 1, forcedSplits: 1, kEqV: false),
        PagedMetalCase(batch: 4, numHeads: 8, numKVHeads: 2, headDim: 128, blockTokens: 32, seqLens: [65, 97, 130, 160], sharedBlocks: 2, forcedSplits: 1, kEqV: false),
        PagedMetalCase(batch: 4, numHeads: 8, numKVHeads: 2, headDim: 128, blockTokens: 32, seqLens: [130, 195, 260, 320], sharedBlocks: 4, forcedSplits: 4, kEqV: false),
        PagedMetalCase(batch: 4, numHeads: 8, numKVHeads: 4, headDim: 256, blockTokens: 32, seqLens: [70, 140, 210, 290], sharedBlocks: 2, forcedSplits: 4, kEqV: false),
        PagedMetalCase(batch: 1, numHeads: 16, numKVHeads: 1, headDim: 512, blockTokens: 64, seqLens: [310], sharedBlocks: 4, forcedSplits: 4, kEqV: false),
        PagedMetalCase(batch: 8, numHeads: 16, numKVHeads: 1, headDim: 512, blockTokens: 64, seqLens: [260, 275, 290, 305, 320, 335, 350, 365], sharedBlocks: 4, forcedSplits: 4, kEqV: false),
        PagedMetalCase(batch: 4, numHeads: 16, numKVHeads: 1, headDim: 512, blockTokens: 64, seqLens: [135, 195, 260, 315], sharedBlocks: 2, forcedSplits: 4, kEqV: true),
        PagedMetalCase(batch: 4, numHeads: 4, numKVHeads: 4, headDim: 128, blockTokens: 16, seqLens: [1, 16, 17, 48], sharedBlocks: 0, forcedSplits: 1, kEqV: true),
    ]

    @Test("PagedAttentionMetal matches CPU reference and stock SDPA across B=1/4/8, GQA, D=16..512, Split-K and K==V in fp32, fp16 and bf16",
          arguments: metalCases)
    func metalMatchesReferenceAndSDPA(spec: PagedMetalCase) {
        let dtypeChecks: [(DType, Float)] = [(.float32, 1e-4), (.float16, 1e-3), (.bfloat16, 4e-3)]
        for (idx, (dtype, tol)) in dtypeChecks.enumerated() {
            let (inputs, denseK, denseV) = BatchPagedFixture.buildSyntheticInputs(spec, dtype: dtype, seed: UInt64(999 + idx * 17))
            let got = PagedAttentionMetal.decode(inputs, forcedSplits: spec.forcedSplits)
            let cpu = MLXArray(PagedAttentionMetal.cpuDecode(inputs), got.shape)
            eval(got, cpu)
            let cpuGap = BatchPagedFixture.maxAbsDiff(got, cpu)
            #expect(cpuGap <= tol, "\(spec.testDescription) \(dtype): cpuGap=\(cpuGap) > \(tol)")
            for bi in 0 ..< spec.batch {
                let ref = MLXFast.scaledDotProductAttention(
                    queries: inputs.queries[bi ..< (bi + 1)],
                    keys: denseK[bi],
                    values: denseV[bi],
                    scale: inputs.scale,
                    mask: .none)
                let sdpaGap = BatchPagedFixture.maxAbsDiff(got[bi ..< (bi + 1)], ref)
                #expect(sdpaGap <= tol, "\(spec.testDescription) \(dtype) row \(bi): sdpaGap=\(sdpaGap) > \(tol)")
            }
        }
    }

    @Test("PagedAttentionMetal handles empty sequences cleanly and propagates NaN without silent suppression")
    func metalEdgeCases() {
        let spec = PagedMetalCase(batch: 2, numHeads: 4, numKVHeads: 2, headDim: 128, blockTokens: 16, seqLens: [0, 20], sharedBlocks: 0, forcedSplits: 2, kEqV: false)
        let (inputs, _, _) = BatchPagedFixture.buildSyntheticInputs(spec, dtype: .float32, seed: 42)
        let out = PagedAttentionMetal.decode(inputs, forcedSplits: 2)
        eval(out)
        #expect(abs(out[0]).max().item(Float.self) == 0)
        #expect(isFinite(out[1]).all().item(Bool.self))

        var nanInputs = inputs
        nanInputs.queries = MLXArray.full(inputs.queries.shape, values: MLXArray(Float.nan))
        let nanOut = PagedAttentionMetal.decode(nanInputs, forcedSplits: 2)
        eval(nanOut)
        #expect(isNaN(nanOut[1]).all().item(Bool.self))
    }

    @Test("KVBlockTable.attachShared shares blocks across sequences, enforces CoW on write and maintains all invariants")
    func blockTableAttachSharedInvariants() {
        var table = KVBlockTable(blockTokens: 4)
        let s1 = table.open()
        let b0 = table.borrow(4, into: s1)
        let b1 = table.borrow(4, into: s1)
        #expect(b0 != nil && b1 != nil)
        let s2 = table.open()
        let attached0 = table.attachShared(b0!, tokens: 4, to: s2)
        let attached1 = table.attachShared(b1!, tokens: 4, to: s2)
        let attachedDup = table.attachShared(b0!, tokens: 4, to: s2)
        #expect(attached0)
        #expect(attached1)
        #expect(!attachedDup)
        #expect(table.tokens(of: s2) == 8)
        #expect(table.usage.sharedBlocks == 2)
        #expect(table.checkInvariants() == [])
        _ = table.append(2, to: s1)
        _ = table.append(3, to: s2)
        #expect(table.checkInvariants() == [])
        _ = table.release(s1)
        #expect(table.usage.sharedBlocks == 2)
        #expect(table.checkInvariants() == [])
        _ = table.release(s2)
        #expect(table.usage == KVBlockTable.Usage())
        #expect(table.checkInvariants() == [])
    }

    @Test("BatchPagedKVCache shares primary prefix zero-copy, deduplicates secondary prefixes, reuses freed physical slots and resets cleanly")
    func zeroCopyPrefixAndSlotLifecycle() throws {
        let model = try TinyModel.make(.qwen3)
        let longPrefix = Array((0 ..< 42).map { Int32(($0 * 7 + 3) % 240) })
        var tree = try PagedFixture.tree(holding: longPrefix, of: model)
        let fullBlocks = longPrefix.count / PagedFixture.blockTokens
        let batch = BatchPagedKVCache(blockTokens: PagedFixture.blockTokens, requiresAttentionThroughCache: true)

        var leases: [PagedKVCache] = []
        for idx in 0 ..< 4 {
            let prompt = longPrefix.map(Int.init) + [200 + idx]
            guard let lease = tree.lease(PagedFixture.namespace, for: prompt, pagedBlockTokens: PagedFixture.blockTokens) else {
                Issue.record("missing lease \(idx)")
                return
            }
            let pagedLayer = try #require(lease.cache.layers.first as? PagedKVCache)
            let kStep = MLXArray.ones([1, 2, 1, 16], dtype: .float32) * Float(idx + 1)
            let vStep = MLXArray.ones([1, 2, 1, 16], dtype: .float32) * Float(idx + 1)
            _ = pagedLayer.update(keys: kStep, values: vStep)
            leases.append(pagedLayer)
        }
        batch.append(leases)
        #expect(batch.primaryZeroCopyBlocks == fullBlocks)
        #expect(batch.allocatedPhysicalSlots == 4)
        #expect(batch.hasPrimarySharedPrefix)
        #expect(batch.checkInvariants() == [])

        for step in 0 ..< 6 {
            let q = MLXArray.ones([4, 4, 1, 16], dtype: .float32) * 0.1
            let kv = MLXArray.ones([4, 2, 1, 16], dtype: .float32) * Float(step + 1)
            let out = batch.updateAndAttend(queries: q, keys: kv, values: kv, scale: 0.25, mask: .none)
            eval(out)
            #expect(batch.checkInvariants() == [])
        }
        #expect(batch.primaryZeroCopyBlocks == fullBlocks)

        batch.filter(rows: [0, 2])
        #expect(batch.sequences.count == 2)
        #expect(batch.checkInvariants() == [])

        batch.filter(rows: [])
        #expect(batch.sequences.isEmpty)
        #expect(batch.allocatedPhysicalSlots == 0)
        #expect(!batch.hasPrimarySharedPrefix)
        #expect(batch.checkInvariants() == [])
    }
}

extension BatchPagedKVCacheTests {
    static let tinyFamilies: [TinyModel.Family] = [.qwen3, .gemma4, .gemma4KEqV, .gemma4KEqV512, .qwen35]

    @Test("TinyModel batched decode with BatchPagedKVCache matches stock BatchKVCache on exact greedy tokens and logits across B=4 with staggered eviction (#999, #228)",
          arguments: tinyFamilies)
    func tinyModelBatchedDecodeParity(family: TinyModel.Family) throws {
        let model = try TinyModel.make(family)
        model.train(false)
        let prefix = PagedFixture.prompt
        var tree = try PagedFixture.tree(holding: prefix, of: model)
        let suffixes: [[Int32]] = [[64, 11], [91, 22, 33], [140], [185, 44, 55, 66]]
        let stock = try BatchPagedFixture.prepareBatched(model: model, tree: &tree, prefix: prefix, suffixes: suffixes, paged: false)
        let paged = try BatchPagedFixture.prepareBatched(model: model, tree: &tree, prefix: prefix, suffixes: suffixes, paged: true)
        #expect(paged.firstTokens == stock.firstTokens)
        let pagedLayers = paged.layers.compactMap { $0 as? BatchPagedKVCache }
        #expect(!pagedLayers.isEmpty)
        #expect(pagedLayers.allSatisfy { $0.primaryZeroCopyBlocks == prefix.count / PagedFixture.blockTokens })
        BatchPagedFixture.verifySteps(BatchPagedFixture.ParityRun(
            model: model, stock: stock.layers, paged: paged.layers,
            initialTokens: stock.firstTokens, steps: 10, evictStep: 5, evictKept: [0, 2, 3], label: family.rawValue))
        if Device.defaultDevice() == .gpu,
           try BatchPagedKVCache.modelAttendsThroughCache(model) {
            #expect(pagedLayers.allSatisfy { $0.metalDecodeSteps > 0 })
        }
        BatchPagedFixture.filterLayers(paged.layers, keeping: [])
        #expect(pagedLayers.allSatisfy { $0.allocatedPhysicalSlots == 0 && !$0.hasPrimarySharedPrefix && $0.checkInvariants() == [] })
    }

    @Test("BatchPagedKVCache matches stock BatchKVCache at B=1 and B=8 on TinyModel .gemma4KEqV512 and .qwen3 (#999, #228)",
          arguments: [(TinyModel.Family.qwen3, 1), (.qwen3, 8), (.gemma4KEqV512, 1), (.gemma4KEqV512, 8)])
    func tinyModelBatchSizeMatrix(family: TinyModel.Family, batchSize: Int) throws {
        let model = try TinyModel.make(family)
        model.train(false)
        let prefix = PagedFixture.prompt
        var tree = try PagedFixture.tree(holding: prefix, of: model)
        let suffixes: [[Int32]] = (0 ..< batchSize).map { idx in
            (0 ..< (1 + (idx % 3))).map { step in Int32(50 + idx * 13 + step * 7) }
        }
        let stock = try BatchPagedFixture.prepareBatched(model: model, tree: &tree, prefix: prefix, suffixes: suffixes, paged: false)
        let paged = try BatchPagedFixture.prepareBatched(model: model, tree: &tree, prefix: prefix, suffixes: suffixes, paged: true)
        #expect(paged.firstTokens == stock.firstTokens)
        BatchPagedFixture.verifySteps(BatchPagedFixture.ParityRun(
            model: model, stock: stock.layers, paged: paged.layers,
            initialTokens: stock.firstTokens, steps: 6, evictStep: nil, evictKept: [], label: "\(family.rawValue) B=\(batchSize)"))
    }
}
