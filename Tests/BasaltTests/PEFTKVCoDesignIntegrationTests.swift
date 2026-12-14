import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing

private enum CoDesignIntegrationSupport {
    static func tempDir(_ prefix: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(component: "\(prefix)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func writeKVLoRADir(
        at dir: URL,
        kA: [Int: MLXArray],
        vA: [Int: MLXArray],
        seed: UInt64,
        kvOutDim: Int = 32,
        addQProjSeed: UInt64? = nil
    ) throws {
        let layers = Array(Set(kA.keys).union(vA.keys)).sorted()
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let config = LoRAConfiguration(
            numLayers: 4, fineTuneType: .lora,
            loraParameters: LoRAConfiguration.LoRAParameters(
                rank: 2, scale: 0.4, dropout: 0,
                keys: addQProjSeed == nil ? ["self_attn.k_proj", "self_attn.v_proj"] : ["self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj"]))
        try JSONEncoder().encode(config).write(to: dir.appending(component: "adapter_config.json"))
        var arrays: [String: MLXArray] = [:]
        for (offset, layerIdx) in layers.enumerated() {
            let prefix = "model.layers.\(layerIdx).self_attn"
            if let aK = kA[layerIdx] {
                arrays["\(prefix).k_proj.lora_a"] = aK
                arrays["\(prefix).k_proj.lora_b"] = MLXRandom.normal([aK.dim(1), kvOutDim], dtype: .float32, key: MLXRandom.key(seed + UInt64(offset * 4))) * 0.25
            }
            if let aV = vA[layerIdx] {
                arrays["\(prefix).v_proj.lora_a"] = aV
                arrays["\(prefix).v_proj.lora_b"] = MLXRandom.normal([aV.dim(1), kvOutDim], dtype: .float32, key: MLXRandom.key(seed + UInt64(offset * 4 + 1))) * 0.25
            }
            if let qSeed = addQProjSeed {
                let rank = kA[layerIdx]?.dim(1) ?? 2
                arrays["\(prefix).q_proj.lora_a"] = MLXRandom.normal([64, rank], dtype: .float32, key: MLXRandom.key(qSeed + UInt64(offset * 2))) * 0.2
                arrays["\(prefix).q_proj.lora_b"] = MLXRandom.normal([rank, 64], dtype: .float32, key: MLXRandom.key(qSeed + UInt64(offset * 2 + 1))) * 0.2
            }
        }
        try MLX.save(arrays: arrays, url: dir.appending(component: "adapters.safetensors"))
    }

    static func quantizedQwen3Container(groupSize: Int = 32, bits: Int = 4) throws -> ModelContainer {
        let model = try TinyModel.make(.qwen3)
        quantize(model: model, groupSize: groupSize, bits: bits, filter: { _, m in m is Linear })
        eval(model)
        return ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: "tiny-qwen3-q\(bits)"),
            model: model, processor: ByteInputProcessor(), tokenizer: ByteTokenizer()))
    }

    static func greedyRequest(_ prompt: String, adapter: String? = nil, cacheKey: String? = "shared") -> GenerationRequest {
        var req = GenerationRequest(prompt: prompt, maxTokens: 6, temperature: 0.0)
        req.cacheKey = cacheKey
        return req.withAdapter(adapter)
    }

    static func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        let d = abs(a.asType(.float32) - b.asType(.float32)).max()
        eval(d)
        return d.item(Float.self)
    }
}

@Suite("Shared-A Multi-LoRA Prefix KV Integration (#1137, #228)", .serialized)
struct SharedAEngineReuseTests {
    @Test("MLXInferenceEngine shares prefill KV across compatible Shared-A tenants on BF16 and 4-bit Qwen3")
    func sharedAEngineReuseBF16AndQuantized() async throws {
        let root = try CoDesignIntegrationSupport.tempDir("shared-a-engine")
        defer { try? FileManager.default.removeItem(at: root) }
        let kA = MLXRandom.normal([64, 2], dtype: .float32, key: MLXRandom.key(11)) * 0.25
        let vA = MLXRandom.normal([64, 2], dtype: .float32, key: MLXRandom.key(12)) * 0.25
        let dirA = root.appending(component: "alpha")
        let dirB = root.appending(component: "beta")
        try CoDesignIntegrationSupport.writeKVLoRADir(at: dirA, kA: [3: kA], vA: [3: vA], seed: 21)
        try CoDesignIntegrationSupport.writeKVLoRADir(at: dirB, kA: [3: kA], vA: [3: vA], seed: 31)

        for useQuantized in [false, true] {
            let sharedCfg = EngineConfiguration(
                promptCacheBytes: 16 << 20,
                peftKVCoDesign: PEFTKVCoDesignConfig(sharedALoRAKV: true))
            let telemetry = TelemetryTracker()
            let engine = MLXInferenceEngine(sharedCfg, telemetry: telemetry)
            let container = useQuantized ? try CoDesignIntegrationSupport.quantizedQwen3Container() : try TinyModel.container(.qwen3)
            await engine.attach(container)
            try await engine.loadAdapters(["alpha": dirA, "beta": dirB])

            let prefix = "The quick brown fox jumps over the lazy dog "
            try await engine.useAdapter("alpha")
            let respA = try await engine.generate(request: CoDesignIntegrationSupport.greedyRequest(prefix + "alpha question?", adapter: "alpha"))
            #expect(respA.cachedPromptTokens == 0)

            try await engine.useAdapter("beta")
            let respB = try await engine.generate(request: CoDesignIntegrationSupport.greedyRequest(prefix + "beta query?", adapter: "beta"))
            #expect(respB.cachedPromptTokens > 0)

            let coldCfg = EngineConfiguration(promptCacheBytes: 0)
            let coldEngine = MLXInferenceEngine(coldCfg)
            let coldContainer = useQuantized ? try CoDesignIntegrationSupport.quantizedQwen3Container() : try TinyModel.container(.qwen3)
            await coldEngine.attach(coldContainer)
            try await coldEngine.loadAdapters(["beta": dirB])
            try await coldEngine.useAdapter("beta")
            let coldB = try await coldEngine.generate(request: CoDesignIntegrationSupport.greedyRequest(prefix + "beta query?", adapter: "beta", cacheKey: nil))
            #expect(respB.generatedText == coldB.generatedText)

            let sharedMetrics = await engine.sharedALoRAMetrics
            #expect(sharedMetrics.hits >= 1)
            #expect(sharedMetrics.perTenantSavedBytes > 0)
            let snap = await telemetry.snapshot()
            #expect((snap.cache?.sharedALoRA?.hits ?? 0) >= 1)
        }
    }

    @Test("Shared-A strictly rejects mismatched A matrices and requires approx opt-in when Q LoRA differs")
    func sharedASafetyAndApproxMode() async throws {
        let root = try CoDesignIntegrationSupport.tempDir("shared-a-safety")
        defer { try? FileManager.default.removeItem(at: root) }
        let kA1 = MLXRandom.normal([64, 2], dtype: .float32, key: MLXRandom.key(41)) * 0.25
        let vA1 = MLXRandom.normal([64, 2], dtype: .float32, key: MLXRandom.key(42)) * 0.25
        let kA2 = MLXRandom.normal([64, 2], dtype: .float32, key: MLXRandom.key(43)) * 0.25
        let vA2 = MLXRandom.normal([64, 2], dtype: .float32, key: MLXRandom.key(44)) * 0.25

        let dirA = root.appending(component: "alpha")
        let dirC = root.appending(component: "charlie")
        let dirD = root.appending(component: "delta-q")
        try CoDesignIntegrationSupport.writeKVLoRADir(at: dirA, kA: [3: kA1], vA: [3: vA1], seed: 51)
        try CoDesignIntegrationSupport.writeKVLoRADir(at: dirC, kA: [3: kA2], vA: [3: vA2], seed: 61)
        try CoDesignIntegrationSupport.writeKVLoRADir(at: dirD, kA: [3: kA1], vA: [3: vA1], seed: 71, addQProjSeed: 81)

        let engineExact = MLXInferenceEngine(EngineConfiguration(
            promptCacheBytes: 16 << 20,
            peftKVCoDesign: PEFTKVCoDesignConfig(sharedALoRAKV: true, sharedALoRAApprox: false)))
        await engineExact.attach(try TinyModel.container(.qwen3))
        try await engineExact.loadAdapters(["alpha": dirA, "charlie": dirC, "delta": dirD])

        let sharedPrompt = "System prompt shared across all requests "
        try await engineExact.useAdapter("alpha")
        _ = try await engineExact.generate(request: CoDesignIntegrationSupport.greedyRequest(sharedPrompt + "a", adapter: "alpha"))

        try await engineExact.useAdapter("charlie")
        let respC = try await engineExact.generate(request: CoDesignIntegrationSupport.greedyRequest(sharedPrompt + "c", adapter: "charlie"))
        #expect(respC.cachedPromptTokens == 0)

        try await engineExact.useAdapter("delta")
        let respDExact = try await engineExact.generate(request: CoDesignIntegrationSupport.greedyRequest(sharedPrompt + "d", adapter: "delta"))
        #expect(respDExact.cachedPromptTokens == 0)

        let engineApprox = MLXInferenceEngine(EngineConfiguration(
            promptCacheBytes: 16 << 20,
            peftKVCoDesign: PEFTKVCoDesignConfig(sharedALoRAKV: true, sharedALoRAApprox: true)))
        await engineApprox.attach(try TinyModel.container(.qwen3))
        try await engineApprox.loadAdapters(["alpha": dirA, "delta": dirD])
        try await engineApprox.useAdapter("alpha")
        _ = try await engineApprox.generate(request: CoDesignIntegrationSupport.greedyRequest(sharedPrompt + "a", adapter: "alpha"))
        try await engineApprox.useAdapter("delta")
        let respDApprox = try await engineApprox.generate(request: CoDesignIntegrationSupport.greedyRequest(sharedPrompt + "d", adapter: "delta"))
        #expect(respDApprox.cachedPromptTokens > 0)
    }

    @Test("PromptCacheTree+SharedA splits longest-prefix trie nodes and enforces shared budget eviction")
    func sharedATrieSplitAndEviction() throws {
        let model = try TinyModel.make(.qwen3)
        let basis = SharedALoRASharedBasis(layers: [
            0: SharedALoRALayerBasis(
                kA: MLXRandom.normal([64, 2], dtype: .float32, key: MLXRandom.key(91)) * 0.2,
                vA: MLXRandom.normal([64, 2], dtype: .float32, key: MLXRandom.key(92)) * 0.2)
        ])
        let layers12 = try SharedALoRAExtractor.captureBasePrefix(
            model: model, tokens: Array(1 ... 12), sharedBasis: basis, hints: nil)
        var tree = PromptCacheTree(byteBudget: ByteCount(8 << 20))
        tree.storeSharedAPrefix(baseNamespace: "base", fingerprint: basis.sharedAFingerprint, tokens: Array(1 ... 12), layers: layers12)

        let diverged = Array(1 ... 6) + [99, 100, 101]
        let layersDiv = try SharedALoRAExtractor.captureBasePrefix(
            model: model, tokens: diverged, sharedBasis: basis, hints: nil)
        tree.storeSharedAPrefix(baseNamespace: "base", fingerprint: basis.sharedAFingerprint, tokens: diverged, layers: layersDiv)

        let hit = tree.leaseSharedAPrefix(baseNamespace: "base", fingerprint: basis.sharedAFingerprint, tenantID: "t2", for: Array(1 ... 6) + [77, 78])
        #expect(hit?.reusedTokens == 6)
        #expect(tree.sharedABytes > 0)

        let halfBudget = ByteCount(max(1, tree.sharedABytes.rawValue / 2))
        tree.rebudget(halfBudget)
        #expect(tree.byteCount + tree.sharedABytes <= halfBudget)
        #expect(tree.sharedA.evictions >= 1)
    }
}

@Suite("Race-Free Quantized PatchKV & Quality Integration (#1137, #300, #228)", .serialized)
struct RaceFreeQuantizedPatchKVTests {
    @Test("PatchKV Dual Woodbury QR-SVD and 4-bit QuantizedLinear calibration keep packed weights immutable")
    func quantizedPatchKVNonMutatingAndParity() throws {
        let qModel = try TinyModel.make(.qwen3HeadDim32)
        quantize(model: qModel, groupSize: 32, bits: 4, filter: { _, m in m is Linear })
        eval(qModel)
        let graph = try #require(CoDesignModelGraph(qModel))
        let downQ = try #require(graph.layers[0].mlpDown as? QuantizedLinear)
        let packedBefore = downQ.weight + MLXArray(0, dtype: downQ.weight.dtype)
        eval(packedBefore)

        let calTokens = (0 ..< 24).map { ($0 * 5 + 1) % 200 }
        let residuals = try PatchKVEngine.calibrateCompressedKVPatch(
            model: qModel, hints: nil, tokens: calTokens, kvBits: 2, kvGroupSize: 32,
            config: PatchKVConfig(ridgeLambda: 1e-3, patchRank: 8))
        #expect(!residuals.isEmpty)
        let outLogits = try PatchKVEngine.evaluateWithPatches(model: qModel, tokens: calTokens, patchResiduals: residuals)
        #expect(outLogits.asArray(Float.self).allSatisfy { $0.isFinite })
        let packedDiff = CoDesignIntegrationSupport.maxAbsDiff(downQ.weight, packedBefore)
        #expect(packedDiff == 0)

        let inputs = MLXRandom.normal([10, 64], dtype: .float32, key: MLXRandom.key(111)) * 0.3
        let factorU = MLXRandom.normal([32, 3], dtype: .float32, key: MLXRandom.key(112)) * 0.2
        let factorV = MLXRandom.normal([64, 3], dtype: .float32, key: MLXRandom.key(113)) * 0.2
        let targets = matmul(inputs, matmul(factorU, factorV.transposed()).transposed())
        let qrLowRank = PatchKVMath.solveLowRankResidual(inputs: inputs, targetDelta: targets, lambda: 1e-6, rank: 3)
        let denseRidge = PatchKVMath.solveRidgePatch(inputs: inputs, targetDelta: targets, lambda: 1e-6, rank: 3)
        #expect(qrLowRank.rank <= 3)
        #expect(CoDesignIntegrationSupport.maxAbsDiff(qrLowRank.materializeDelta(), denseRidge) < 1e-4)
    }

    @Test("Concurrent requests with distinct PatchKVLowRankResidual maps isolate outputs cleanly (#300)")
    func concurrentPatchKVIsolation() async throws {
        let model = try TinyModel.make(.qwen3)
        quantize(model: model, groupSize: 32, bits: 4, filter: { _, m in m is Linear })
        eval(model)
        let tokens = [2, 5, 9, 14, 19, 24]
        let u1 = MLXRandom.normal([64, 2], dtype: .float32, key: MLXRandom.key(201)) * 0.1
        let v1 = MLXRandom.normal([128, 2], dtype: .float32, key: MLXRandom.key(202)) * 0.1
        let u2 = MLXRandom.normal([64, 2], dtype: .float32, key: MLXRandom.key(203)) * 0.15
        let v2 = MLXRandom.normal([128, 2], dtype: .float32, key: MLXRandom.key(204)) * 0.15
        let patchA = [0: PatchKVLowRankResidual(u: u1, v: v1)]
        let patchB = [0: PatchKVLowRankResidual(u: u2, v: v2)]

        let seqA = try PatchKVEngine.evaluateWithPatches(model: model, tokens: tokens, patchResiduals: patchA).asArray(Float.self)
        let seqB = try PatchKVEngine.evaluateWithPatches(model: model, tokens: tokens, patchResiduals: patchB).asArray(Float.self)
        let seqMaxDiff = zip(seqA, seqB).map { abs($0 - $1) }.max() ?? 0
        #expect(seqMaxDiff > 1e-4)

        let container = ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: "tiny-q4-concurrent"),
            model: model, processor: ByteInputProcessor(), tokenizer: ByteTokenizer()))
        let outcomes = try await withThrowingTaskGroup(of: (Int, Float).self) { group in
            for i in 0 ..< 6 {
                let useA = i.isMultiple(of: 2)
                let patch = useA ? patchA : patchB
                let ref = useA ? seqA : seqB
                group.addTask {
                    let candidate: [Float] = try await container.perform { context in
                        try PatchKVEngine.evaluateWithPatches(model: context.model, tokens: tokens, patchResiduals: patch).asArray(Float.self)
                    }
                    let maxDiff = zip(candidate, ref).map { abs($0 - $1) }.max() ?? 0
                    return (i, maxDiff)
                }
            }
            var diffs: [(Int, Float)] = []
            for try await item in group { diffs.append(item) }
            return diffs
        }
        #expect(outcomes.count == 6)
        #expect(outcomes.allSatisfy { $0.1 < 1e-4 })
    }

    @Test("MLXInferenceEngine qualityPositions applies PatchKV under quantized KV cleanly")
    func qualityPositionsPatchKVIntegration() async throws {
        var cfg = EngineConfiguration.standard
        cfg.promptCacheBytes = 0
        cfg.kvPrecision = .q4
        cfg.quantizedKVStart = 0
        cfg.peftKVCoDesign = PEFTKVCoDesignConfig(patchKV: PatchKVConfig(ridgeLambda: 1e-3, patchRank: 8))
        let engine = MLXInferenceEngine(cfg)
        await engine.attach(try TinyModel.container(.qwen3HeadDim32))
        let prompt = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        let cont = [11, 12, 13, 14]
        let row = QualityReferenceRow(
            id: "r1", model: "tiny-qwen3", revision: "main", tokenizerSha: "t",
            promptTokens: prompt, continuationTokens: cont,
            topkIds: Array(repeating: [10, 11, 12, 13], count: cont.count),
            topkLogprobs: Array(repeating: [-1.0, -2.0, -3.0, -4.0], count: cont.count),
            tokenLogprob: Array(repeating: -1.5, count: cont.count))
        let positions = try await engine.qualityPositions(row)
        #expect(positions.count == cont.count)
        #expect(positions.allSatisfy { $0.candidateTokenLogprob.isFinite })

        let noCacheReq = CoDesignIntegrationSupport.greedyRequest("PatchKV q4 uncached test", cacheKey: nil)
        let uncachedGen = try await engine.generate(request: noCacheReq)
        #expect(uncachedGen.completionTokens > 0)

        let qwenSlidingHint = CoDesignModelHints(configJSON: [
            "model_type": "qwen3",
            "sliding_window": 4,
            "layer_types": ["sliding_attention", "sliding_attention", "full_attention", "sliding_attention"],
        ])
        let qwenModel = try TinyModel.make(.qwen3HeadDim32)
        let qwenGraph = try #require(CoDesignModelGraph(qwenModel, hints: qwenSlidingHint))
        #expect(qwenGraph.layers.allSatisfy { !$0.isSliding })

        let gemmaModel = try TinyModel.make(.gemma4)
        let gemmaHint = try CoDesignModelHints(
            configJSON: JSONSerialization.jsonObject(with: Data(TinyModel.Family.gemma4.config.utf8)) as? [String: Any])
        let gemmaGraph = try #require(CoDesignModelGraph(gemmaModel, hints: gemmaHint))
        let longTokens = MLXArray((0 ..< 20).map { Int32(($0 % 200) + 1) }).reshaped(1, 20)
        let gemmaCache = try gemmaModel.newCache(parameters: GenerateParameters())
        let refCache = try gemmaModel.newCache(parameters: GenerateParameters())
        let c1 = gemmaGraph.forward(tokens: longTokens[0..., 0 ..< 10], cache: gemmaCache)
        let c2 = gemmaGraph.forward(tokens: longTokens[0..., 10 ..< 20], cache: gemmaCache)
        let r1 = gemmaModel(longTokens[0..., 0 ..< 10], cache: refCache)
        let r2 = gemmaModel(longTokens[0..., 10 ..< 20], cache: refCache)
        eval(c1, c2, r1, r2)
        #expect(CoDesignIntegrationSupport.maxAbsDiff(c2, r2) < 1e-3)
    }

    @Test("Shared-A reuses prefix KV even when kvPrecision is .q4 and quantizedKVStart == 0")
    func sharedAWorksWithQuantizedKV() async throws {
        let root = try CoDesignIntegrationSupport.tempDir("shared-a-qkv")
        defer { try? FileManager.default.removeItem(at: root) }
        let kA = MLXRandom.normal([64, 2], dtype: .float32, key: MLXRandom.key(241)) * 0.2
        let vA = MLXRandom.normal([64, 2], dtype: .float32, key: MLXRandom.key(242)) * 0.2
        let dirA = root.appending(component: "alpha")
        let dirB = root.appending(component: "beta")
        try CoDesignIntegrationSupport.writeKVLoRADir(at: dirA, kA: [3: kA], vA: [3: vA], seed: 251, kvOutDim: 64)
        try CoDesignIntegrationSupport.writeKVLoRADir(at: dirB, kA: [3: kA], vA: [3: vA], seed: 261, kvOutDim: 64)

        var cfg = EngineConfiguration(promptCacheBytes: 16 << 20, peftKVCoDesign: PEFTKVCoDesignConfig(sharedALoRAKV: true))
        cfg.kvPrecision = .q4
        cfg.quantizedKVStart = 0
        let engine = MLXInferenceEngine(cfg)
        await engine.attach(try TinyModel.container(.qwen3HeadDim32))
        try await engine.loadAdapters(["alpha": dirA, "beta": dirB])

        let prefix = "Shared quantized KV prefix for multi-LoRA adapters "
        try await engine.useAdapter("alpha")
        _ = try await engine.generate(request: CoDesignIntegrationSupport.greedyRequest(prefix + "alpha?", adapter: "alpha"))
        try await engine.useAdapter("beta")
        let respB = try await engine.generate(request: CoDesignIntegrationSupport.greedyRequest(prefix + "beta?", adapter: "beta"))
        #expect(respB.cachedPromptTokens > 0)
    }
}

@Suite("LongLoRA Gemma3/Gemma4 Support, Serving, Conversion, & Hybrid Refusal (#1137, #546, #228)", .serialized)
struct LongLoRAE2EServingAndConversionTests {
    @Test("CoDesignModelGraph matches Gemma3, Gemma4, Gemma4 K-eq-V, and Gemma4Unified forward parity")
    func gemmaFamilyCoDesignGraphParity() throws {
        let tokens = MLXArray((0 ..< 12).map { Int32($0 + 1) }).reshaped(1, 12)
        for family in [TinyModel.Family.gemma3, .gemma4, .gemma4KEqV, .gemma4Unified] {
            let model = try TinyModel.make(family)
            let hints = try CoDesignModelHints(
                configJSON: JSONSerialization.jsonObject(with: Data(family.config.utf8)) as? [String: Any])
            let graph = try #require(CoDesignModelGraph(model, hints: hints))
            let expected = model(tokens, cache: nil)
            let actual = graph.forward(tokens: tokens, cache: nil, sparseGroupSize: 32)
            eval(expected, actual)
            let maxDiff = CoDesignIntegrationSupport.maxAbsDiff(expected, actual)
            #expect(maxDiff < 1e-3, "Parity mismatch on \(family): \(maxDiff)")
        }

        let gemma4 = try TinyModel.make(.gemma4)
        _ = try MLXInferenceEngine.attachLoRA(to: gemma4, rank: 2)
        let seq = MLXArray((0 ..< 16).map { Int32(($0 * 5 + 2) % 200) }).reshaped(1, 16)
        let outcome = try LongLoRATrainer.train(
            model: gemma4, sequences: [seq],
            config: LongLoRAConfig(groupSize: 8, unfreezeNorms: true, unfreezeEmbeddings: false),
            learningRate: 3e-3, steps: 5)
        #expect(outcome.normParamsUnfrozen > 0)
        #expect(try #require(outcome.losses.last) < #require(outcome.losses.first))

        let unified = try TinyModel.make(.gemma4Unified)
        _ = try MLXInferenceEngine.attachLoRA(to: unified, rank: 2)
        _ = LongLoRATrainer.configureTrainableParameters(
            in: unified, config: LongLoRAConfig(groupSize: 8, unfreezeNorms: true, unfreezeEmbeddings: true))
        let unifiedKeys = unified.trainableParameters().flattened().map(\.0)
        #expect(unifiedKeys.allSatisfy { $0.hasPrefix("language_model.model.") })
    }

    @Test("LongLoRAAdapterContainer serves and restores longlora_extra.safetensors and WeightConverter merges it")
    func longLoRAServeRestoreAndConvertParity() throws {
        let root = try CoDesignIntegrationSupport.tempDir("longlora-e2e")
        defer { try? FileManager.default.removeItem(at: root) }
        let baseModel = try TinyModel.make(.qwen3)
        let paramsBefore = Dictionary(baseModel.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        let origFinalNorm = paramsBefore["model.norm.weight"]! + MLXArray(0, dtype: paramsBefore["model.norm.weight"]!.dtype)
        let origLayer0Norm = paramsBefore["model.layers.0.input_layernorm.weight"]! + MLXArray(0, dtype: .float32)
        let origEmbed = paramsBefore["model.embed_tokens.weight"]! + MLXArray(0, dtype: .float32)
        eval(origFinalNorm, origLayer0Norm, origEmbed)

        let adapterDir = root.appending(component: "adapter")
        try FileManager.default.createDirectory(at: adapterDir, withIntermediateDirectories: true)
        let loraCfg = LoRAConfiguration(
            numLayers: 4, fineTuneType: .lora,
            loraParameters: LoRAConfiguration.LoRAParameters(rank: 2, scale: 0.5, dropout: 0, keys: ["self_attn.k_proj"]))
        try JSONEncoder().encode(loraCfg).write(to: adapterDir.appending(component: "adapter_config.json"))
        let kA = MLXRandom.normal([64, 2], dtype: .float32, key: MLXRandom.key(301)) * 0.2
        let kB = MLXRandom.normal([2, 32], dtype: .float32, key: MLXRandom.key(302)) * 0.2
        try MLX.save(arrays: [
            "model.layers.0.self_attn.k_proj.lora_a": kA,
            "model.layers.0.self_attn.k_proj.lora_b": kB,
        ], url: adapterDir.appending(component: "adapters.safetensors"))
        let trainedFinalNorm = origFinalNorm.asType(.float32) + 0.35
        let trainedLayer0Norm = origLayer0Norm.asType(.float32) - 0.15
        let trainedEmbed = origEmbed.asType(.float32) + 0.05
        eval(trainedFinalNorm, trainedLayer0Norm, trainedEmbed)
        try MLX.save(arrays: [
            "model.norm.weight": trainedFinalNorm,
            "model.layers.0.input_layernorm.weight": trainedLayer0Norm,
            "model.embed_tokens.weight": trainedEmbed,
        ], url: adapterDir.appending(component: LongLoRAAdapterContainer.extraWeightsFile))

        let tok = MLXArray([Int32(1), 2, 3, 4, 5]).reshaped(1, 5)
        let plainLoRALogits = baseModel(tok, cache: nil)
        let container = try LongLoRAAdapterContainer.from(directory: adapterDir)
        try baseModel.load(adapter: container)
        let servedLogits = baseModel(tok, cache: nil)
        #expect(CoDesignIntegrationSupport.maxAbsDiff(servedLogits, plainLoRALogits) > 1e-3)

        container.unload(from: baseModel)
        let restoredParams = Dictionary(baseModel.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        #expect(CoDesignIntegrationSupport.maxAbsDiff(restoredParams["model.norm.weight"]!, origFinalNorm) == 0)
        #expect(CoDesignIntegrationSupport.maxAbsDiff(restoredParams["model.layers.0.input_layernorm.weight"]!, origLayer0Norm) == 0)
        #expect(CoDesignIntegrationSupport.maxAbsDiff(restoredParams["model.embed_tokens.weight"]!, origEmbed) == 0)

        let sourceDir = root.appending(component: "source")
        try FileManager.default.createDirectory(at: sourceDir, withIntermediateDirectories: true)
        try Data(TinyModel.Family.qwen3.config.utf8).write(to: sourceDir.appending(component: "config.json"))
        let flatSource = Dictionary(uniqueKeysWithValues: baseModel.parameters().flattened())
        try MLX.save(arrays: flatSource, url: sourceDir.appending(component: "model.safetensors"))

        let mergedDir = root.appending(component: "merged")
        _ = try WeightConverter(precision: .dense(.float32), adapter: adapterDir).run(source: sourceDir, output: mergedDir)
        let mergedWeights = try MLX.loadArrays(url: mergedDir.appending(component: "model.safetensors"))
        #expect(CoDesignIntegrationSupport.maxAbsDiff(mergedWeights["model.norm.weight"]!, trainedFinalNorm) < 1e-5)
        #expect(CoDesignIntegrationSupport.maxAbsDiff(mergedWeights["model.layers.0.input_layernorm.weight"]!, trainedLayer0Norm) < 1e-5)
        #expect(CoDesignIntegrationSupport.maxAbsDiff(mergedWeights["model.embed_tokens.weight"]!, trainedEmbed) < 1e-5)

        try verifySINQLongLoRAMerge(
            adapterDir: adapterDir, sourceDir: sourceDir, root: root,
            trainedFinalNorm: trainedFinalNorm, trainedLayer0Norm: trainedLayer0Norm, origLayer0Norm: origLayer0Norm)
    }

    private func verifySINQLongLoRAMerge(
        adapterDir: URL, sourceDir: URL, root: URL,
        trainedFinalNorm: MLXArray, trainedLayer0Norm: MLXArray, origLayer0Norm: MLXArray
    ) throws {
        let sinqDir = root.appending(component: "merged-sinq")
        _ = try WeightConverter(
            precision: .affine(bits: 4, groupSize: 32), adapter: adapterDir, recipe: .sinq
        ).run(source: sourceDir, output: sinqDir)
        let sinqWeights = try MLX.loadArrays(url: sinqDir.appending(component: "model.safetensors"))
        #expect(CoDesignIntegrationSupport.maxAbsDiff(sinqWeights["model.norm.weight"]!, trainedFinalNorm) < 1e-4)

        let loraOnlyDir = root.appending(component: "adapter-lora-only")
        try FileManager.default.createDirectory(at: loraOnlyDir, withIntermediateDirectories: true)
        for file in ["adapter_config.json", "adapters.safetensors"] {
            try FileManager.default.copyItem(at: adapterDir.appending(component: file), to: loraOnlyDir.appending(component: file))
        }
        let sinqNoExtraDir = root.appending(component: "merged-sinq-no-extra")
        _ = try WeightConverter(
            precision: .affine(bits: 4, groupSize: 32), adapter: loraOnlyDir, recipe: .sinq
        ).run(source: sourceDir, output: sinqNoExtraDir)
        let sinqNoExtra = try MLX.loadArrays(url: sinqNoExtraDir.appending(component: "model.safetensors"))
        let actualNorm = sinqWeights["model.layers.0.input_layernorm.weight"]!.asType(.float32)
        let noExtraNorm = sinqNoExtra["model.layers.0.input_layernorm.weight"]!.asType(.float32)
        let expectedNorm = noExtraNorm * (trainedLayer0Norm.asType(.float32) / origLayer0Norm.asType(.float32))
        #expect(CoDesignIntegrationSupport.maxAbsDiff(actualNorm, expectedNorm) < 1e-4)
        #expect(CoDesignIntegrationSupport.maxAbsDiff(actualNorm, noExtraNorm) > 1e-3)
    }

    @Test("LongLoRA DoRA .m split, batching, checkpoint/resume, and hybrid refusal work deterministically")
    func longLoRACheckpointResumeAndHybridRefusal() throws {
        let root = try CoDesignIntegrationSupport.tempDir("longlora-cp")
        defer { try? FileManager.default.removeItem(at: root) }
        let nemotron = try TinyModel.make(.nemotronH)
        let tok = MLXArray([Int32(1), 2, 3, 4]).reshaped(1, 4)
        #expect(throws: BasaltError.self) { _ = try LongLoRATrainer.forward(model: nemotron, tokens: tok, groupSize: 2) }
        #expect(throws: BasaltError.self) {
            _ = try LongLoRATrainer.train(model: nemotron, sequences: [tok], config: LongLoRAConfig(groupSize: 2), steps: 1)
        }
        #expect(throws: BasaltError.self) {
            try ModelCapabilities.refuseUnsupportedPEFTKVCoDesign(
                PEFTKVCoDesignConfig(sharedALoRAKV: true, patchKV: PatchKVConfig()),
                config: ["model_type": "nemotron_h"], modelType: "nemotron_h", path: "/tmp/nemotron")
        }

        let qwen = try TinyModel.make(.qwen3)
        let doraCfg = try MLXInferenceEngine.attachLoRA(to: qwen, rank: 2, fineTuneType: .dora)
        let seq1 = MLXArray((0 ..< 12).map { Int32(($0 * 3 + 1) % 200) }).reshaped(1, 12)
        let seq2 = MLXArray((0 ..< 12).map { Int32(($0 * 7 + 2) % 200) }).reshaped(1, 12)
        let cpDir = root.appending(component: "checkpoint")
        let partSchedule = LongLoRATrainSchedule(
            learningRate: 2e-3, steps: 2, batchSize: 2,
            optimizerOptions: TrainingOptimizerOptions(kind: .muon),
            checkpointEvery: 0, resume: false)
        let firstOutcome = try LongLoRATrainer.train(
            model: qwen, sequences: [seq1, seq2], config: LongLoRAConfig(groupSize: 8),
            schedule: partSchedule, checkpointDirectory: nil)
        #expect(firstOutcome.losses.count == 2)

        let doraDir = root.appending(component: "dora-out")
        try MLXInferenceEngine.saveLongLoRAAdapter(doraCfg, model: qwen, to: doraDir)
        let doraLoRA = try MLX.loadArrays(url: doraDir.appending(component: "adapters.safetensors"))
        let doraExtra = try MLX.loadArrays(url: doraDir.appending(component: LongLoRAAdapterContainer.extraWeightsFile))
        #expect(doraLoRA.keys.contains(where: { $0.hasSuffix(".m") }))
        #expect(!doraExtra.keys.contains(where: { $0.hasSuffix(".m") }))

        let opt = TrainingOptimizerFactory.make(options: partSchedule.optimizerOptions, learningRate: 2e-3)
        try LongLoRATrainer.saveCheckpoint(step: 2, losses: firstOutcome.losses, module: qwen, optimizer: opt, directory: cpDir)
        #expect(FileManager.default.fileExists(atPath: cpDir.appending(component: "longlora_checkpoint.json").path))

        let resumedSchedule = LongLoRATrainSchedule(
            learningRate: 2e-3, steps: 4, batchSize: 2,
            optimizerOptions: TrainingOptimizerOptions(kind: .muon),
            checkpointEvery: 2, resume: true)
        let resumedOutcome = try LongLoRATrainer.train(
            model: qwen, sequences: [seq1, seq2], config: LongLoRAConfig(groupSize: 8),
            schedule: resumedSchedule, checkpointDirectory: cpDir)
        #expect(resumedOutcome.losses.count == 4)
        #expect(!FileManager.default.fileExists(atPath: cpDir.path))
    }
}
