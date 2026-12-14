import ArgumentParser
@testable import BasaltCLI
import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing

private enum CoDesignTestSupport {
    static func randomArray(_ shape: [Int], scale: Float = 0.2, seed: UInt64) -> MLXArray {
        MLXRandom.normal(shape, dtype: .float32, key: MLXRandom.key(seed)) * scale
    }

    static func argmaxLastToken(_ logits: MLXArray) -> Int32 {
        let last = logits[0, logits.dim(1) - 1, 0...]
        eval(last)
        return argMax(last).item(Int32.self)
    }

    static func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        let diff = abs(a.asType(.float32) - b.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func makeSharedABasis(layers: [Int], rank: Int = 2, seed: UInt64 = 101) -> SharedALoRASharedBasis {
        var basisLayers: [Int: SharedALoRALayerBasis] = [:]
        for (idx, layer) in layers.enumerated() {
            let kA = randomArray([64, rank], scale: 0.25, seed: seed + UInt64(idx * 2))
            let vA = randomArray([64, rank], scale: 0.25, seed: seed + UInt64(idx * 2 + 1))
            eval(kA, vA)
            basisLayers[layer] = SharedALoRALayerBasis(kA: kA, vA: vA)
        }
        return SharedALoRASharedBasis(layers: basisLayers)
    }

    static func makeTenant(
        id: String, fingerprint: String, layers: [Int], rank: Int = 2, scale: Float, seed: UInt64
    ) -> SharedALoRATenantAdapter {
        var heads: [Int: SharedALoRATenantLayerHead] = [:]
        for (idx, layer) in layers.enumerated() {
            let kB = randomArray([rank, 32], scale: 0.25, seed: seed + UInt64(idx * 2))
            let vB = randomArray([rank, 32], scale: 0.25, seed: seed + UInt64(idx * 2 + 1))
            eval(kB, vB)
            heads[layer] = SharedALoRATenantLayerHead(kB: kB, vB: vB, scale: scale)
        }
        return SharedALoRATenantAdapter(tenantID: id, sharedAFingerprint: fingerprint, layers: heads)
    }
}

@Suite("PEFT + KV co-design value core and CLI flag parsing (#1075)")
struct PEFTKVCoDesignCoreTests {
    @Test("LongLoRAConfig, PatchKVConfig, SharedALoRACachePolicy, and PEFTKVCoDesignConfig validate and track state")
    func coreConfigsAndPolicy() throws {
        #expect(throws: BasaltError.self) { try LongLoRAConfig(groupSize: 0).validate() }
        #expect(throws: BasaltError.self) { try LongLoRAConfig(groupSize: 7).validate() }
        let longCfg = LongLoRAConfig(groupSize: 8, unfreezeNorms: true, unfreezeEmbeddings: false)
        try longCfg.validate()
        let fullLayout = LongLoRAConfig(groupSize: 16).groupLayout(seqLen: 12)
        #expect(!fullLayout.usesSparseAttention)
        #expect(fullLayout.unshiftedGroups == [0 ..< 12])
        let sparseLayout = longCfg.groupLayout(seqLen: 12)
        #expect(sparseLayout.usesSparseAttention)
        #expect(sparseLayout.shiftSize == 4)
        #expect(sparseLayout.unshiftedGroups == [0 ..< 8, 8 ..< 12])
        #expect(sparseLayout.shiftedGroups == [0 ..< 4, 4 ..< 12])
        let budget = longCfg.parameterBudget(totalParams: 1000, loraParams: 40, normParams: 10, embeddingParams: 200)
        #expect(budget.trainableNormParams == 10)
        #expect(budget.trainableEmbeddingParams == 0)

        #expect(throws: BasaltError.self) { try PatchKVConfig(ridgeLambda: 0).validate() }
        #expect(throws: BasaltError.self) { try PatchKVConfig(patchRank: 0).validate() }
        #expect(PatchKVConfig.strategy(sampleCount: 16, inputDim: 128) == .dualWoodbury)
        #expect(PatchKVConfig.strategy(sampleCount: 128, inputDim: 64) == .primal)

        var policy = SharedALoRACachePolicy(byteBudget: 200)
        let keyA = SharedALoRASharedKey(baseNamespace: "m1", sharedAFingerprint: "fpA", tokens: [1, 2, 3])
        policy.registerShared(key: keyA, byteCost: 120, baseKVBytes: 100)
        let tenant1 = SharedALoRATenantKey(baseNamespace: "m1", sharedAFingerprint: "fpA", tenantID: "t1")
        let tenant2 = SharedALoRATenantKey(baseNamespace: "m1", sharedAFingerprint: "fpA", tenantID: "t2")
        #expect(try policy.lookup(sharedKey: keyA, tenant: tenant1))
        #expect(try policy.lookup(sharedKey: keyA, tenant: tenant2))
        #expect(policy.metrics.hits == 2)
        #expect(policy.metrics.perTenantSavedBytes == 100)
        let wrongTenant = SharedALoRATenantKey(baseNamespace: "m1", sharedAFingerprint: "fpB", tenantID: "t3")
        #expect(throws: BasaltError.self) { _ = try policy.lookup(sharedKey: keyA, tenant: wrongTenant) }
        #expect(policy.metrics.rejectedMismatches == 1)
    }

    @Test("CLI KVCoDesignServeOptions and LongLoRACoDesignOptions parse valid flags and reject invalid values")
    func cliOptionsParsingAndValidation() throws {
        let serveCmd = try ServeCommand.parse(["--shared-a-kv", "--patch-kv", "--patch-kv-lambda", "0.01", "--patch-kv-rank", "8"])
        var engineCfg = EngineConfiguration.standard
        serveCmd.promptCache.configure(&engineCfg)
        #expect(engineCfg.peftKVCoDesign.sharedALoRAKV)
        #expect(engineCfg.peftKVCoDesign.patchKV?.ridgeLambda == 0.01)
        #expect(engineCfg.peftKVCoDesign.patchKV?.patchRank == 8)

        #expect(throws: Error.self) {
            _ = try ServeCommand.parse(["--patch-kv", "--patch-kv-lambda", "0"])
        }
        let trainCmd = try TrainSubcommand.parse([
            "m", "--dataset", "/tmp/data.jsonl", "--longlora-group-size", "16",
            "--no-longlora-unfreeze-norms", "--longlora-unfreeze-embeddings"
        ])
        let parsedLong = try trainCmd.longLoRA.resolveConfig()
        #expect(parsedLong == LongLoRAConfig(groupSize: 16, unfreezeNorms: false, unfreezeEmbeddings: true))

        #expect(throws: Error.self) {
            _ = try TrainSubcommand.parse(["m", "--dataset", "/tmp/data.jsonl", "--longlora-group-size", "7"])
        }
        #expect(throws: Error.self) {
            _ = try TrainSubcommand.parse(["m", "--longlora-group-size", "16"])
        }
    }
}

@Suite("LongLoRA S2-Attn forward parity, cross-group flow, and TinyModel training (#1075, #228)", .serialized)
struct LongLoRAS2AttnTests {
    @Test("ShiftedSparseAttention shifts second head half and equals full causal attention when groupSize >= seqLen")
    func s2AttnShiftAndFullCausalParity() throws {
        let q = CoDesignTestSupport.randomArray([1, 4, 12, 16], seed: 1)
        let k = CoDesignTestSupport.randomArray([1, 2, 12, 16], seed: 2)
        let v = CoDesignTestSupport.randomArray([1, 2, 12, 16], seed: 3)
        eval(q, k, v)
        let scale = pow(Float(16), -0.5)

        let noShift = ShiftedSparseAttention.shiftHalfHeads(q, groupSize: 12)
        #expect(CoDesignTestSupport.maxAbsDiff(noShift, q) == 0)
        let shifted = ShiftedSparseAttention.shiftHalfHeads(q, groupSize: 6)
        #expect(CoDesignTestSupport.maxAbsDiff(shifted[0..., ..<2, 0..., 0...], q[0..., ..<2, 0..., 0...]) == 0)
        #expect(CoDesignTestSupport.maxAbsDiff(shifted[0..., 2..., 0, 0...], q[0..., 2..., 3, 0...]) == 0)

        let denseRef = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: .causal)
        for groupSize in [12, 16] {
            let s2Out = ShiftedSparseAttention.attend(queries: q, keys: k, values: v, scale: scale, groupSize: groupSize)
            #expect(CoDesignTestSupport.maxAbsDiff(s2Out, denseRef) < 1e-5)
        }

        let tiny = try TinyModel.make(.qwen3)
        let tokens = MLXArray((0 ..< 12).map { Int32($0 + 1) }).reshaped(1, 12)
        let stockLogits = tiny(tokens, cache: nil)
        let s2ModelLogits = try LongLoRATrainer.forward(model: tiny, tokens: tokens, groupSize: 16)
        #expect(CoDesignTestSupport.maxAbsDiff(stockLogits, s2ModelLogits) < 1e-4)
        #expect(CoDesignTestSupport.argmaxLastToken(stockLogits) == CoDesignTestSupport.argmaxLastToken(s2ModelLogits))
    }

    @Test("ShiftedSparseAttention bridges cross-group information in two layers while enforcing causality")
    func s2AttnCrossGroupFlowAndCausality() throws {
        let q1 = CoDesignTestSupport.randomArray([1, 4, 12, 8], scale: 0.4, seed: 31)
        let k1 = CoDesignTestSupport.randomArray([1, 4, 12, 8], scale: 0.4, seed: 32)
        let v1 = CoDesignTestSupport.randomArray([1, 4, 12, 8], scale: 0.4, seed: 33)
        let mix = CoDesignTestSupport.randomArray([32, 32], scale: 0.25, seed: 34)
        let q2 = CoDesignTestSupport.randomArray([1, 4, 12, 8], scale: 0.4, seed: 35)
        let k2 = CoDesignTestSupport.randomArray([1, 4, 12, 8], scale: 0.4, seed: 36)
        let scale = pow(Float(8), -0.5)
        func twoLayerOutput(_ vInput: MLXArray) -> MLXArray {
            let h1 = ShiftedSparseAttention.attend(queries: q1, keys: k1, values: vInput, scale: scale, groupSize: 8)
            let mixed = matmul(h1.transposed(0, 2, 1, 3).reshaped(1, 12, 32), mix).reshaped(1, 12, 4, 8).transposed(0, 2, 1, 3)
            return ShiftedSparseAttention.attend(queries: q2, keys: k2, values: mixed, scale: scale, groupSize: 8)
        }
        let baseline = twoLayerOutput(v1)
        var perturbedData = v1.asArray(Float.self)
        perturbedData[0] += 5.0
        let vPerturbed = MLXArray(perturbedData, [1, 4, 12, 8])
        let layer1Base = ShiftedSparseAttention.attend(queries: q1, keys: k1, values: v1, scale: scale, groupSize: 8)
        let layer1Pert = ShiftedSparseAttention.attend(queries: q1, keys: k1, values: vPerturbed, scale: scale, groupSize: 8)
        #expect(CoDesignTestSupport.maxAbsDiff(layer1Pert[0..., ..<2, 8..<12, 0...], layer1Base[0..., ..<2, 8..<12, 0...]) == 0)
        let tailDiff = CoDesignTestSupport.maxAbsDiff(twoLayerOutput(vPerturbed)[0..., 0..., 11, 0...], baseline[0..., 0..., 11, 0...])
        #expect(tailDiff > 1e-5)

        let tiny = try TinyModel.make(.qwen3)
        let tBase = MLXArray((0 ..< 16).map { Int32($0 + 1) }).reshaped(1, 16)
        let tTail = MLXArray((0 ..< 15).map { Int32($0 + 1) } + [Int32(99)]).reshaped(1, 16)
        let outBase = try LongLoRATrainer.forward(model: tiny, tokens: tBase, groupSize: 8)
        let outTail = try LongLoRATrainer.forward(model: tiny, tokens: tTail, groupSize: 8)
        #expect(CoDesignTestSupport.maxAbsDiff(outTail[0..., ..<15, 0...], outBase[0..., ..<15, 0...]) < 1e-6)
    }

    @Test("LongLoRA trains TinyModel Qwen3 with S2-Attn, unfreezes norms, flows gradients, and lowers loss")
    func longLoRATinyModelTraining() throws {
        let tiny = try TinyModel.make(.qwen3)
        _ = try MLXInferenceEngine.attachLoRA(to: tiny, rank: 2)
        let seq1 = MLXArray((0 ..< 16).map { Int32(($0 * 7 + 3) % 200) }).reshaped(1, 16)
        let seq2 = MLXArray((0 ..< 16).map { Int32(($0 * 11 + 5) % 200) }).reshaped(1, 16)
        let config = LongLoRAConfig(groupSize: 8, unfreezeNorms: true, unfreezeEmbeddings: false)
        let outcome = try LongLoRATrainer.train(model: tiny, sequences: [seq1, seq2], config: config, learningRate: 3e-3, steps: 6)
        #expect(outcome.normParamsUnfrozen > 0)
        #expect(outcome.embeddingParamsUnfrozen == 0)
        #expect(outcome.loraParams > 0)
        let first = try #require(outcome.losses.first)
        let last = try #require(outcome.losses.last)
        #expect(last < first)
        let denseLogits = tiny(seq1, cache: nil)
        eval(denseLogits)
        #expect(denseLogits.asArray(Float.self).allSatisfy { $0.isFinite })
    }
}

@Suite("PatchKV analytical ridge weight patch and prefill KV delta patching (#1075, #228)", .serialized)
struct PatchKVEngineTests {
    @Test("PatchKVMath solveRidgePatch matches primal and dual Woodbury least-squares oracles and SVD rank cap")
    func ridgeOracleAndWoodburyDualParity() {
        let trueDelta = CoDesignTestSupport.randomArray([12, 16], scale: 0.3, seed: 51)
        let fewInputs = CoDesignTestSupport.randomArray([6, 16], scale: 0.4, seed: 52)
        let lowRankTrue = matmul(CoDesignTestSupport.randomArray([12, 2], seed: 53), CoDesignTestSupport.randomArray([2, 16], seed: 54))
        let rank2Targets = matmul(fewInputs, lowRankTrue.transposed())
        let dualPatch = PatchKVMath.solveRidgePatch(inputs: fewInputs, targetDelta: rank2Targets, lambda: 1e-6, rank: 2)
        #expect(dualPatch.shape == [12, 16])
        let dualFitErr = CoDesignTestSupport.maxAbsDiff(matmul(fewInputs, dualPatch.transposed()), rank2Targets)
        #expect(dualFitErr < 1e-3)

        let manyInputs = CoDesignTestSupport.randomArray([32, 16], scale: 0.4, seed: 55)
        let fullTargets = matmul(manyInputs, trueDelta.transposed())
        let primalPatch = PatchKVMath.solveRidgePatch(inputs: manyInputs, targetDelta: fullTargets, lambda: 1e-6)
        #expect(CoDesignTestSupport.maxAbsDiff(primalPatch, trueDelta) < 1e-3)
    }

    @Test("PatchKV patches frozen prefix KV deltas without prefix recomputation and bounds error vs fresh full prefill")
    func patchKVPrefixDeltaParity() throws {
        let tiny = try TinyModel.make(.qwen3)
        let graph = try #require(CoDesignModelGraph(tiny))
        let prefix = (0 ..< 10).map { $0 + 5 }
        let suffix = [20, 21, 22, 23]
        let snapshot = try PatchKVEngine.capturePrefix(model: tiny, tokens: prefix)
        #expect(snapshot.layers.count == graph.layers.count)

        let lastIdx = graph.layers.count - 1
        let kA = CoDesignTestSupport.randomArray([64, 2], scale: 0.2, seed: 62)
        let kB = CoDesignTestSupport.randomArray([2, 32], scale: 0.2, seed: 63)
        let vA = CoDesignTestSupport.randomArray([64, 2], scale: 0.2, seed: 64)
        let vB = CoDesignTestSupport.randomArray([2, 32], scale: 0.2, seed: 65)
        let kvDeltas: [Int: (k: PatchKVProjectionDelta?, v: PatchKVProjectionDelta?)] = [
            lastIdx: (PatchKVProjectionDelta(a: kA, b: kB, scale: 0.1), PatchKVProjectionDelta(a: vA, b: vB, scale: 0.1))
        ]
        let deltaAdapter = SharedALoRATenantAdapter(
            tenantID: "kv-delta", sharedAFingerprint: "fp",
            layers: [lastIdx: SharedALoRATenantLayerHead(kB: kB, vB: vB, scale: 0.1)])
        let deltaBasis = SharedALoRASharedBasis(layers: [lastIdx: SharedALoRALayerBasis(kA: kA, vA: vA)])
        let appliedKV = deltaAdapter.applyIndependent(to: tiny, basis: deltaBasis)
        defer { appliedKV.forEach { $0.restore() } }
        let (patchedLogits, recomputed) = try PatchKVEngine.evaluatePatchedSuffix(
            model: tiny, snapshot: snapshot, suffixTokens: suffix, kvDeltas: kvDeltas)
        #expect(recomputed == 0)
        let freshAll = tiny(MLXArray((prefix + suffix).map(Int32.init)).reshaped(1, prefix.count + suffix.count), cache: nil)
        let freshTail = freshAll[0..., prefix.count..., 0...]
        let (staleLogits, _) = try PatchKVEngine.evaluatePatchedSuffix(
            model: tiny, snapshot: snapshot, suffixTokens: suffix, kvDeltas: [:])
        let cmp = PatchKVEngine.compareLogits(patchedLogits, against: freshTail, recomputedPrefixTokens: recomputed, patchedLayers: 1)
        let staleCmp = PatchKVEngine.compareLogits(staleLogits, against: freshTail, recomputedPrefixTokens: 0, patchedLayers: 0)
        #expect(cmp.maxAbsDiff < 1e-4)
        #expect(cmp.maxAbsDiff < staleCmp.maxAbsDiff * 0.1)
    }

    @Test("PatchKV analytical MLP ridge patch compensates compressed KV error and reverts bit-identically")
    func patchKVAnalyticalMLPCompensationAndRevert() throws {
        let tiny = try TinyModel.make(.qwen3)
        let graph = try #require(CoDesignModelGraph(tiny))
        let layer0 = graph.layers[0]
        let gate = try #require(layer0.mlpGate)
        let up = try #require(layer0.mlpUp)
        let downLinear = try #require(layer0.mlpDown as? Linear)
        let origWeightClone = downLinear.weight + MLXArray(0, dtype: downLinear.weight.dtype)
        eval(origWeightClone)
        let fullPostNorm = CoDesignTestSupport.randomArray([1, 12, 64], scale: 0.3, seed: 72)
        let compressedPostNorm = fullPostNorm + CoDesignTestSupport.randomArray([1, 12, 64], scale: 0.08, seed: 73)
        let targetMLPOut = layer0.applyMLP(fullPostNorm, patchResidual: nil)
        let compressedMLPOut = layer0.applyMLP(compressedPostNorm, patchResidual: nil)
        let mlpMid = silu(gate(compressedPostNorm)) * up(compressedPostNorm)
        let residual = (targetMLPOut - compressedMLPOut).reshaped(12, -1)
        let patches = try PatchKVEngine.computeLowRankPatches(
            layerResiduals: [0: (inputs: mlpMid.reshaped(12, -1), targetDelta: residual)],
            config: PatchKVConfig(ridgeLambda: 1e-4)
        )
        let compensatedMLPOut = layer0.applyMLP(compressedPostNorm, patchResidual: patches[0])
        let beforeErr = CoDesignTestSupport.maxAbsDiff(compressedMLPOut, targetMLPOut)
        let afterErr = CoDesignTestSupport.maxAbsDiff(compensatedMLPOut, targetMLPOut)
        #expect(afterErr < beforeErr * 0.1)
        #expect(CoDesignTestSupport.maxAbsDiff(downLinear.weight, origWeightClone) == 0)
    }
}

@Suite("Multi-LoRA Shared-A KV parity, compression, and namespace safety (#1075, #228)", .serialized)
struct SharedALoRAKVCacheTests {
    @Test("SharedALoRACache shares K_0, V_0 and rank-r A projections across tenants with exact forward parity and namespace isolation")
    func sharedALoRAParityAndNamespaceSafety() throws {
        let tiny = try TinyModel.make(.qwen3)
        let freshCopyA = try TinyModel.make(.qwen3)
        let freshCopyB = try TinyModel.make(.qwen3)
        let prefix = (0 ..< 10).map { $0 + 2 }
        let suffix = [15, 16, 17]
        let fullTokens = MLXArray((prefix + suffix).map(Int32.init)).reshaped(1, prefix.count + suffix.count)

        let basis = CoDesignTestSupport.makeSharedABasis(layers: [3], rank: 2, seed: 100)
        let tenantA = CoDesignTestSupport.makeTenant(id: "alpha", fingerprint: basis.sharedAFingerprint, layers: [3], scale: 0.4, seed: 200)
        let tenantB = CoDesignTestSupport.makeTenant(id: "beta", fingerprint: basis.sharedAFingerprint, layers: [3], scale: 0.4, seed: 300)

        var store = SharedALoRACacheStore(byteBudget: 8 << 20)
        try store.storeSharedPrefix(baseNamespace: "qwen3-tiny", model: tiny, tokens: prefix, sharedBasis: basis)

        let sharedOutA = try store.forwardWithSharedKV(
            model: tiny,
            query: SharedALoRASuffixQuery(baseNamespace: "qwen3-tiny", prefixTokens: prefix, suffixTokens: suffix, sharedBasis: basis, tenant: tenantA))
        let sharedOutB = try store.forwardWithSharedKV(
            model: tiny,
            query: SharedALoRASuffixQuery(baseNamespace: "qwen3-tiny", prefixTokens: prefix, suffixTokens: suffix, sharedBasis: basis, tenant: tenantB))

        let appliedA = tenantA.applyIndependent(to: freshCopyA, basis: basis)
        let appliedB = tenantB.applyIndependent(to: freshCopyB, basis: basis)
        defer {
            appliedA.forEach { $0.restore() }
            appliedB.forEach { $0.restore() }
        }
        let refA = freshCopyA(fullTokens, cache: nil)[0..., prefix.count..., 0...]
        let refB = freshCopyB(fullTokens, cache: nil)[0..., prefix.count..., 0...]
        #expect(CoDesignTestSupport.maxAbsDiff(sharedOutA.logits, refA) < 1e-4)
        #expect(CoDesignTestSupport.maxAbsDiff(sharedOutB.logits, refB) < 1e-4)
        #expect(CoDesignTestSupport.argmaxLastToken(sharedOutA.logits) == CoDesignTestSupport.argmaxLastToken(refA))
        #expect(CoDesignTestSupport.argmaxLastToken(sharedOutB.logits) == CoDesignTestSupport.argmaxLastToken(refB))
        #expect(CoDesignTestSupport.maxAbsDiff(sharedOutA.logits, sharedOutB.logits) > 1e-4)
        #expect(store.metrics.hits == 2)
        #expect(store.metrics.perTenantSavedBytes > 0)
        #expect(store.isolatedSuffixStates(for: tenantA.tenantKey(baseNamespace: "qwen3-tiny"))?.count == 4)

        let badBasis = CoDesignTestSupport.makeSharedABasis(layers: [3], rank: 2, seed: 999)
        #expect(badBasis.sharedAFingerprint != basis.sharedAFingerprint)
        #expect(throws: BasaltError.self) {
            _ = try store.materializePrefixKV(baseNamespace: "wrong-model", tokens: prefix, tenant: tenantA, model: tiny)
        }
        let mismatchedTenant = CoDesignTestSupport.makeTenant(id: "rogue", fingerprint: badBasis.sharedAFingerprint, layers: [3], scale: 0.4, seed: 400)
        #expect(throws: BasaltError.self) {
            _ = try store.forwardWithSharedKV(
                model: tiny,
                query: SharedALoRASuffixQuery(baseNamespace: "qwen3-tiny", prefixTokens: prefix, suffixTokens: suffix, sharedBasis: basis, tenant: mismatchedTenant))
        }
    }

    @Test("SharedALoRACache bounds multi-layer tenant error and enforces LRU byte-budget eviction")
    func sharedALoRAMultiLayerAndEviction() throws {
        let tiny = try TinyModel.make(.qwen3)
        let refModel = try TinyModel.make(.qwen3)
        let prefix = [1, 2, 3, 4, 5, 6]
        let suffix = [7, 8]
        let allLayers = [0, 1, 2, 3]
        let basis = CoDesignTestSupport.makeSharedABasis(layers: allLayers, rank: 2, seed: 500)
        let tenant = CoDesignTestSupport.makeTenant(id: "multi", fingerprint: basis.sharedAFingerprint, layers: allLayers, scale: 0.01, seed: 600)
        var store = SharedALoRACacheStore(byteBudget: 8 << 20)
        try store.storeSharedPrefix(baseNamespace: "qwen3-tiny", model: tiny, tokens: prefix, sharedBasis: basis)
        let out = try store.forwardWithSharedKV(
            model: tiny,
            query: SharedALoRASuffixQuery(baseNamespace: "qwen3-tiny", prefixTokens: prefix, suffixTokens: suffix, sharedBasis: basis, tenant: tenant))
        let applied = tenant.applyIndependent(to: refModel, basis: basis)
        defer { applied.forEach { $0.restore() } }
        let refTail = refModel(MLXArray((prefix + suffix).map(Int32.init)).reshaped(1, 8), cache: nil)[0..., 6..., 0...]
        let cmp = PatchKVEngine.compareLogits(out.logits, against: refTail, recomputedPrefixTokens: 0, patchedLayers: 4)
        #expect(cmp.relativeError < 0.05)

        var tinyBudgetStore = SharedALoRACacheStore(byteBudget: max(1, store.metrics.sharedBytes * 3 / 2))
        try tinyBudgetStore.storeSharedPrefix(baseNamespace: "qwen3-tiny", model: tiny, tokens: [1, 2, 3, 4, 5, 6], sharedBasis: basis)
        try tinyBudgetStore.storeSharedPrefix(baseNamespace: "qwen3-tiny", model: tiny, tokens: [9, 10, 11, 12, 13, 14], sharedBasis: basis)
        try tinyBudgetStore.storeSharedPrefix(baseNamespace: "qwen3-tiny", model: tiny, tokens: [15, 16, 17, 18, 19, 20], sharedBasis: basis)
        #expect(tinyBudgetStore.metrics.evictions >= 1)
    }
}
