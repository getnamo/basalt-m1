import ArgumentParser
import BasaltCore
@testable import BasaltCLI
@testable import BasaltInference
@testable import BasaltWSC
import Darwin
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Synchronization
import Testing

private final class WSCMockArchiveLookup: WSCArchiveLookup, Sendable {
    let minOrder: Int
    let maxOrder: Int
    private let entries: [[UInt32]: WSCContextEntry]
    private let stats = Mutex<(lookups: Int, prefetches: Int)>((0, 0))

    init(minOrder: Int = 2, maxOrder: Int = 4, entries: [[UInt32]: WSCContextEntry]) {
        self.minOrder = minOrder
        self.maxOrder = maxOrder
        self.entries = entries
    }

    var counts: (lookups: Int, prefetches: Int) {
        stats.withLock { $0 }
    }

    func tryLookupSync(contextTokens: [UInt32]) -> WSCContextEntry? {
        stats.withLock { $0.lookups += 1 }
        return entries[contextTokens]
    }

    func prefetch(contextTokens: [UInt32], epoch: UInt64) {
        stats.withLock { $0.prefetches += 1 }
    }
}

@Suite("WSC-05 Mode B Co-Trained Residual Adapter (#1038)", .serialized)
struct WSCResidualAdapterTests {
    @Test("Sparse lookup batch builds [B, T, K] and [B, T, 4] metadata with longest backoff, zero dense V, and deterministic dropout")
    func sparseBatchBuilderBackoffAndDropout() throws {
        let e23 = try Self.makeEntry(
            contextCount: 100,
            topKMass: 0.75,
            items: [(10, log(0.5)), (20, log(0.25)), (999, log(0.1))]
        )
        let e3 = try Self.makeEntry(contextCount: 25, topKMass: 0.4, items: [(5, log(0.4))])
        let lookup = WSCMockArchiveLookup(minOrder: 2, maxOrder: 4, entries: [[2, 3]: e23, [3]: e3])
        let config = WSCResidualConfig(bottleneckDim: 16, tableDropout: 0, replayFraction: 0.15, n0: 100, topK: 4)
        let batch = WSCSparseBatchBuilder.buildSync(tokens: [[1, 2, 3, 9]], lookup: lookup, vocabSize: 256, config: config)
        let arrays = batch.makeMLXArrays()
        #expect(arrays.ids.shape == [1, 4, 4])
        #expect(arrays.probs.shape == [1, 4, 4])
        #expect(arrays.meta.shape == [1, 4, 4])
        #expect(Array(batch.meta[0 ..< 4]) == [0, 0, 1, 0])

        let expectedP0 = exp(e23.entries[0].logProb)
        let expectedP1 = exp(e23.entries[1].logProb)
        let expectedMass = expectedP0 + expectedP1
        let hitIds = Array(batch.ids[(2 * 4) ..< (3 * 4)])
        let hitProbs = Array(batch.probs[(2 * 4) ..< (3 * 4)])
        let hitMeta = Array(batch.meta[(2 * 4) ..< (3 * 4)])
        #expect(hitIds == [10, 20, 0, 0])
        #expect(abs(hitProbs[0] - expectedP0) < 1e-6 && abs(hitProbs[1] - expectedP1) < 1e-6)
        #expect(abs(hitMeta[0] - 0.5) < 1e-5)
        #expect(abs(hitMeta[1] - Float(Foundation.log1p(100.0) / 16.0)) < 1e-5)
        #expect(abs(hitMeta[2] - (1 - expectedMass)) < 1e-5)
        #expect(hitMeta[3] > 0 && hitMeta[3] <= 1)

        var drop30Config = config
        drop30Config.tableDropout = 0.3
        let dropBatch = WSCSparseBatchBuilder.buildSync(
            tokens: [Array(repeating: UInt32(3), count: 80)],
            lookup: lookup,
            vocabSize: 256,
            config: drop30Config,
            dropoutSeed: 99
        )
        let hits = (0 ..< 80).filter { dropBatch.meta[$0 * 4] > 0 }.count
        #expect(hits >= 35 && hits <= 70)

        var dropAllConfig = config
        dropAllConfig.tableDropout = 1.0
        let allDropped = WSCSparseBatchBuilder.buildSync(tokens: [[2, 3]], lookup: lookup, vocabSize: 256, config: dropAllConfig, dropoutSeed: 1)
        #expect(allDropped.meta[4] == 0)

        let sliced = batch.slice(tokenRange: 2 ..< 3)
        #expect(sliced.seqLen == 1)
        #expect(Array(sliced.ids) == hitIds)
    }

    @Test("Three-way A/B/C split is disjoint and replay mixer tracks 15% replay fraction deterministically")
    func threeWaySplitAndReplayFraction() throws {
        let sequences: [[Int32]] = (0 ..< 20).map { idx in [Int32(idx), Int32(idx + 1), Int32(idx + 2)] }
        let split = try WSCCorpusThreeWaySplit.partition(sequences, tableFraction: 0.70, trainFraction: 0.15, seed: 42)
        #expect(split.tableCompile.count == 14)
        #expect(split.train.count == 3)
        #expect(split.eval.count == 3)
        let seen = Set(split.tableCompile.map { $0[0] } + split.train.map { $0[0] } + split.eval.map { $0[0] })
        #expect(seen.count == 20)

        var schedule = WSCReplayBatchSchedule(
            domainRows: [[1, 2]],
            replayRows: [[9, 10]],
            replayFraction: 0.15,
            seed: 77
        )
        for _ in 0 ..< 200 {
            _ = schedule.nextBatch(size: 4)
        }
        let ratio = Float(schedule.replayCount) / Float(schedule.replayCount + schedule.domainCount)
        #expect(ratio > 0.10 && ratio < 0.22)
    }

    @Test("Zero-gate init preserves bit-exact forward and tied asLinear logits on TinyModel (.qwen3Small and .lfm2) (#228)")
    func zeroGateInitIdentityParity() throws {
        let lookup = WSCMockArchiveLookup(entries: [
            [2, 3]: try Self.makeEntry(contextCount: 200, topKMass: 0.9, items: [(7, log(0.9))])
        ])
        let config = WSCResidualConfig(bottleneckDim: 32, tableDropout: 0, n0: 100, topK: 8)
        let batch = WSCSparseBatchBuilder.buildSync(tokens: [[2, 3, 4, 5]], lookup: lookup, vocabSize: 256, config: config)
        let tokens = MLXArray([Int32(2), 3, 4, 5])[.newAxis]
        let hiddenSample = MLXArray.ones([1, 2, 64], dtype: .float32) * 0.25

        for family in [TinyModel.Family.qwen3Small, TinyModel.Family.lfm2] {
            let model = try TinyModel.make(family)
            model.train(false)
            let (embedPath, baseEmbed) = try WSCResidualApplicator.findPrimaryEmbedding(in: model)
            let baseLinearOut = baseEmbed.asLinear(hiddenSample)
            let baseLogits = model(tokens, cache: nil)
            eval(baseLinearOut, baseLogits)

            let appliedPath = try WSCResidualApplicator.apply(to: model, config: config, seed: 11)
            #expect(appliedPath == embedPath)
            let layer = try #require(WSCResidualApplicator.activeLayer(in: model)?.layer)
            eval(layer.adapter.gate)
            #expect(layer.adapter.gate.item(Float.self) == 0)

            let wrappedLinearOut = (layer as! Embedding).asLinear(hiddenSample)
            let wrappedLogits = WSCResidualContextSlot.withBatch(batch) { model(tokens, cache: nil) }
            eval(wrappedLinearOut, wrappedLogits)
            #expect(abs(wrappedLinearOut - baseLinearOut).max().item(Float.self) < 1e-6)
            #expect(abs(wrappedLogits - baseLogits).max().item(Float.self) < 1e-6)

            let reverted = WSCResidualApplicator.revert(in: model)
            #expect(reverted == [embedPath])
            #expect(WSCResidualApplicator.activeLayer(in: model) == nil)
        }
    }

    @Test("QuantizedWSCResidualEmbedding preserves nvfp4 globalScale, tied asLinear, and freeze boundaries")
    func quantizedEmbeddingPreservesGlobalScale() throws {
        let model = try TinyModel.make(.qwen3Small)
        let (path, baseEmbed) = try WSCResidualApplicator.findPrimaryEmbedding(in: model)
        let w = baseEmbed.weight.asType(.float32)
        let gs = MLX.maximum(w.abs().max() / (6.0 * 448.0), MLXArray(Float(1e-6)))
        let quantizedBase = QuantizedEmbedding(weight: w, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: gs)
        PHMAdapterApplicator.updateLeafModules(in: model, updates: [(path, quantizedBase)])
        MLXInferenceEngine.settle(model)

        let probe = MLXArray.ones([1, 2, w.dim(1)], dtype: .float32) * 0.1
        let baseAsLinear = quantizedBase.asLinear(probe)
        eval(baseAsLinear, gs)

        _ = try WSCResidualApplicator.apply(to: model, config: WSCResidualConfig(bottleneckDim: 32, tableDropout: 0, topK: 4), seed: 3)
        let wrapped = try #require(WSCResidualApplicator.activeLayer(in: model)?.layer as? QuantizedWSCResidualEmbedding)
        #expect(wrapped.globalScale != nil)
        eval(wrapped.globalScale!)
        #expect(abs(wrapped.globalScale!.item(Float.self) - gs.item(Float.self)) < 1e-6)

        let wrappedAsLinear = wrapped.asLinear(probe)
        eval(wrappedAsLinear)
        #expect(abs(wrappedAsLinear - baseAsLinear).max().item(Float.self) < 1e-5)

        let trainableKeys = Set(model.trainableParameters().flattened().map(\.0))
        #expect(trainableKeys.contains("\(path).adapter.gate"))
        #expect(trainableKeys.contains("\(path).adapter.down_proj.weight"))
        #expect(trainableKeys.contains("\(path).adapter.up_proj.weight"))
        #expect(!trainableKeys.contains("\(path).weight"))
        #expect(!trainableKeys.contains("\(path).scales"))
        #expect(!trainableKeys.contains("\(path).global_scale"))
    }
}

extension WSCResidualAdapterTests {
    @Test("Mode B gradient flows through gate + bottleneck + MACaQQuantizedLinear without mutating frozen embeddings (#228)")
    func gradientFlowThroughBottleneckAndMACaQWithZeroFrozenMutation() async throws {
        let model = try Self.makeMACaQQwen3Small()
        let (_, baseEmbed) = try WSCResidualApplicator.findPrimaryEmbedding(in: model)
        let originalEmbed = baseEmbed.weight + 0
        eval(originalEmbed)

        let dir = try Self.makeTempDir("wsc-modeb-grad")
        defer { try? FileManager.default.removeItem(at: dir) }
        let sha = [UInt8](repeating: 0x11, count: 32)
        let bwstURL = try Self.compileTinyArchive(in: dir, sha: sha)
        let archive = try BWSTArchive.open(url: bwstURL, expectedTokenizerSHA256: sha, validation: .full)

        let baselineEmptyLoss = WSCModeBTrainer.evaluatePrebuilt(
            model: model,
            batches: [WSCPrebuiltBatch(rows: [[2, 3, 4, 7, 8, 9]], sparse: .empty(batchSize: 1, seqLen: 5, width: 8))],
            maxSeqLen: 16
        )
        let trainConfig = WSCModeBTrainConfig(
            residualConfig: WSCResidualConfig(bottleneckDim: 32, tableDropout: 0.3, replayFraction: 0.15, n0: 10, topK: 8),
            iterations: 8,
            batchSize: 2,
            learningRate: 5e-2,
            maxSeqLen: 16,
            seed: 42
        )
        let seqs: [[Int32]] = (0 ..< 6).map { _ in [2, 3, 4, 7, 8, 9, 2, 3, 4, 7] }
        let result = try await WSCModeBTrainer.train(
            model: model,
            source: .archive(archive),
            corpus: WSCModeBCorpus(domain: seqs, replay: [[10, 11, 12, 13, 14]], eval: [[2, 3, 4, 7, 8, 9]]),
            config: trainConfig,
            saveTo: dir.appending(component: "adapter-out")
        )
        await archive.close()

        #expect(result.initialGateValue == 0)
        #expect(abs(result.finalGateValue) > 1e-4)
        #expect(result.stepsRun == 8)
        #expect((result.finalEvalLoss ?? .infinity) < (result.initialEvalLoss ?? -.infinity))
        #expect(abs((result.finalEmptyTableEvalLoss ?? 0) - (baselineEmptyLoss ?? 1)) < 1e-5)

        let active = try #require(WSCResidualApplicator.activeLayer(in: model))
        let afterEmbed = (active.layer as! Embedding).weight
        eval(afterEmbed)
        #expect(abs(afterEmbed - originalEmbed).max().item(Float.self) == 0)
    }

    @Test("QuantizedEmbedding training leaves base quantized storage untouched and verifies down/up projection updates")
    func quantizedEmbeddingTrainAndBottleneckUpdates() async throws {
        let model = try TinyModel.make(.qwen3Small)
        let (path, baseEmbed) = try WSCResidualApplicator.findPrimaryEmbedding(in: model)
        let qEmbed = QuantizedEmbedding(baseEmbed, groupSize: 32, bits: 4, mode: .affine)
        let origWeight = qEmbed.weight + 0
        let origScales = qEmbed.scales + 0
        eval(origWeight, origScales)
        PHMAdapterApplicator.updateLeafModules(in: model, updates: [(path, qEmbed)])
        MLXInferenceEngine.settle(model)

        let lookup = WSCMockArchiveLookup(entries: [
            [3, 4]: try Self.makeEntry(contextCount: 50, topKMass: 0.8, items: [(7, log(0.8))])
        ])
        let cfg = WSCModeBTrainConfig(
            residualConfig: WSCResidualConfig(bottleneckDim: 16, tableDropout: 0, n0: 25, topK: 4),
            iterations: 5,
            batchSize: 1,
            learningRate: 3e-2,
            maxSeqLen: 16,
            seed: 5
        )
        let result = try await WSCModeBTrainer.train(
            model: model,
            source: .lookup(lookup),
            corpus: WSCModeBCorpus(domain: [[2, 3, 4, 7, 8]], eval: [[2, 3, 4, 7, 8]]),
            config: cfg
        )
        #expect(abs(result.finalGateValue) > 1e-4)
        let active = try #require(WSCResidualApplicator.activeLayer(in: model)?.layer as? QuantizedWSCResidualEmbedding)
        eval(active.weight, active.scales, active.adapter.downProj.weight, active.adapter.upProj.weight)
        #expect(abs(active.weight - origWeight).max().item(Float.self) == 0)
        #expect(abs(active.scales - origScales).max().item(Float.self) == 0)
        #expect(active.adapter.downProj.weight.abs().max().item(Float.self) > 0)
        #expect(active.adapter.upProj.weight.abs().max().item(Float.self) > 0)
        let freshAdapter = try WSCResidualMLPBlock(vocabSize: active.adapter.vocabSize, hiddenSize: active.adapter.hiddenSize, config: cfg.residualConfig, seed: 5)
        eval(freshAdapter.downProj.weight, freshAdapter.upProj.weight)
        #expect(abs(active.adapter.downProj.weight - freshAdapter.downProj.weight).max().item(Float.self) > 1e-5)
        #expect(abs(active.adapter.upProj.weight - freshAdapter.upProj.weight).max().item(Float.self) > 1e-5)
    }

    @Test("Explicit typed refusal on unsupported custom quantizers (E8PLinear and HadamardQuantizedEmbedding)")
    func unsupportedQuantizerRefusal() throws {
        let badE8PModel = try TinyModel.make(.qwen3Small)
        let targetLinear = try #require(
            badE8PModel.namedModules().first { $0.1 is Linear && ($0.1 as? Linear)?.shape.1 == 64 }?.1 as? Linear
        )
        let badPath = try #require(badE8PModel.namedModules().first { $0.1 === targetLinear }?.0)
        let packedE8P = E8PMetalKernels.QuantizedPack(
            packedCodes: MLXArray.zeros([targetLinear.shape.0, targetLinear.shape.1 / 8], dtype: .uint32),
            rowScale: MLXArray.ones([targetLinear.shape.0], dtype: .float16),
            rhtSigns: MLXArray.ones([targetLinear.shape.1], dtype: .float16)
        )
        PHMAdapterApplicator.updateLeafModules(in: badE8PModel, updates: [(badPath, E8PLinear(pack: packedE8P))])
        #expect(throws: BasaltError.self) {
            try WSCModeBQuantizerSupport.validate(model: badE8PModel)
        }

        let badHadamardModel = try TinyModel.make(.qwen3Small)
        let (hPath, hEmbed) = try WSCResidualApplicator.findPrimaryEmbedding(in: badHadamardModel)
        let hQuant = PrismHadamardManifest.Quantization(groupSize: 32, bits: 4, mode: "affine")
        let rotation = try #require(SignedBlockHadamard(blockSize: 32, width: hEmbed.shape.1))
        let hadamardEmbed = HadamardQuantizedEmbedding(
            replacing: hEmbed,
            quantization: hQuant,
            rotation: rotation
        )
        PHMAdapterApplicator.updateLeafModules(in: badHadamardModel, updates: [(hPath, hadamardEmbed)])
        #expect(throws: BasaltError.self) {
            try WSCResidualApplicator.apply(to: badHadamardModel, config: WSCResidualConfig(bottleneckDim: 16))
        }
    }
}

extension WSCResidualAdapterTests {
    @Test("Save/load round-trip enforces 0700/0600 permissions, fused refusal, and tied model parity")
    func saveLoadPortabilityAndPermissions() async throws {
        let dir = try Self.makeTempDir("wsc-port")
        defer { try? FileManager.default.removeItem(at: dir) }

        let adapterDir = dir.appending(component: "mode-b-adapter")
        let trainModel = try TinyModel.make(.lfm2)
        let lookup = WSCMockArchiveLookup(entries: [
            [3, 4]: try Self.makeEntry(contextCount: 80, topKMass: 0.85, items: [(9, log(0.85))])
        ])
        let resConfig = WSCResidualConfig(bottleneckDim: 24, tableDropout: 0, n0: 50, topK: 4)
        let trainCfg = WSCModeBTrainConfig(residualConfig: resConfig, iterations: 4, batchSize: 1, learningRate: 4e-2, maxSeqLen: 16, seed: 13)
        _ = try await WSCModeBTrainer.train(
            model: trainModel,
            source: .lookup(lookup),
            corpus: WSCModeBCorpus(domain: [[2, 3, 4, 9, 10]]),
            config: trainCfg,
            saveTo: adapterDir
        )

        let dirAttrs = try FileManager.default.attributesOfItem(atPath: adapterDir.path)
        #expect((dirAttrs[.posixPermissions] as? Int) == 0o700)
        let cfgAttrs = try FileManager.default.attributesOfItem(atPath: adapterDir.appending(component: "adapter_config.json").path)
        let weightsAttrs = try FileManager.default.attributesOfItem(atPath: adapterDir.appending(component: "adapters.safetensors").path)
        #expect((cfgAttrs[.posixPermissions] as? Int) == 0o600)
        #expect((weightsAttrs[.posixPermissions] as? Int) == 0o600)

        let tokens = MLXArray([Int32(2), 3, 4, 9])[.newAxis]
        let batch = WSCSparseBatchBuilder.buildSync(tokens: [[2, 3, 4, 9]], lookup: lookup, vocabSize: 256, config: resConfig)
        trainModel.train(false)
        let trainedLogits = WSCResidualContextSlot.withBatch(batch) { trainModel(tokens, cache: nil) }
        eval(trainedLogits)

        let freshModel = try TinyModel.make(.lfm2)
        let container = try WSCResidualAdapterContainer.from(directory: adapterDir)
        try freshModel.load(adapter: container)
        freshModel.train(false)
        let loadedLogits = WSCResidualContextSlot.withBatch(batch) { freshModel(tokens, cache: nil) }
        eval(loadedLogits)
        #expect(abs(trainedLogits - loadedLogits).max().item(Float.self) < 1e-5)

        #expect(throws: BasaltError.self) { try container.fuse(with: freshModel) }
        container.unload(from: freshModel)
        #expect(WSCResidualApplicator.activeLayer(in: freshModel) == nil)
    }

    @Test("CLI parsing and --experimental-wsc-adapter gate refusing unflagged serve and enabling Mode B inference")
    func cliParsingAndExperimentalEngineGating() async throws {
        #expect(try !ServeCommand.parse(["--model", "org/model"]).experimental.wscAdapter)
        #expect(try ServeCommand.parse(["--model", "org/model", "--experimental-wsc-adapter"]).experimental.wscAdapter)

        let dir = try Self.makeTempDir("wsc-engine")
        defer { try? FileManager.default.removeItem(at: dir) }
        let dummyBWST = dir.appending(component: "a.bwst")
        FileManager.default.createFile(atPath: dummyBWST.path, contents: Data())

        let parsedTrain = try WSCCommand.TrainAdapter.parse([
            "--wsc", dummyBWST.path, "--corpus", "/tmp/c.txt", "--model", "org/model",
            "--out", dir.appending(component: "out").path, "--replay-fraction", "0.15", "--table-dropout", "0.3",
            "--bottleneck-dim", "32", "--iterations", "3", "--json",
        ])
        #expect(parsedTrain.replayFraction == 0.15 && parsedTrain.tableDropout == 0.3 && parsedTrain.bottleneckDim == 32 && parsedTrain.iterations == 3 && parsedTrain.json)

        let lookup = WSCMockArchiveLookup(entries: [
            [UInt32(Character("a").asciiValue!), UInt32(Character("b").asciiValue!)]: try Self.makeEntry(
                contextCount: 500,
                topKMass: 0.9,
                items: [(UInt32(Character("z").asciiValue!), log(0.9))]
            )
        ])
        let resConfig = WSCResidualConfig(bottleneckDim: 24, tableDropout: 0, n0: 50, topK: 4)
        let adapterDir = dir.appending(component: "served-wsc")
        _ = try await WSCModeBTrainer.train(
            model: try TinyModel.make(.qwen3Small),
            source: .lookup(lookup),
            corpus: WSCModeBCorpus(domain: [[97, 98, 122, 97, 98, 122]]),
            config: WSCModeBTrainConfig(residualConfig: resConfig, iterations: 4, batchSize: 1, learningRate: 5e-2, maxSeqLen: 16, seed: 21),
            saveTo: adapterDir
        )

        let gatedEngine = try await TinyModel.engine(.qwen3Small)
        await #expect(throws: BasaltError.self) {
            try await gatedEngine.loadAdapters(["modeb": adapterDir])
        }

        var enabledCfg = EngineConfiguration(promptCacheBytes: 0)
        enabledCfg.experimentalWSCAdapter = true
        enabledCfg.wscFusion = WSCFusionConfig(lambdaMax: 0, n0: 50)
        enabledCfg.wscArchiveLookup = lookup
        let enabledEngine = MLXInferenceEngine(enabledCfg)
        await enabledEngine.attach(try TinyModel.container(.qwen3Small))
        try await enabledEngine.loadAdapters(["modeb": adapterDir])
        try await enabledEngine.useAdapter("modeb")
        let beforeLookups = lookup.counts.lookups
        let req = GenerationRequest(prompt: "ab", maxTokens: 4, temperature: 0).withAdapter("modeb")
        let generated = try await enabledEngine.generate(request: req)
        #expect(lookup.counts.lookups > beforeLookups)
        #expect(!generated.generatedText.isEmpty)
    }
}

extension WSCResidualAdapterTests {
    @Test("MLXInferenceEngine.trainWSCModeBAdapter trains over TinyModel container, saves 0700 adapter, and reverts live model (#228)")
    func engineContainerTrainAndRevert() async throws {
        let dir = try Self.makeTempDir("wsc-engine-train")
        defer { try? FileManager.default.removeItem(at: dir) }
        let sha = [UInt8](repeating: 0x11, count: 32)
        let bwstURL = try Self.compileTinyArchive(in: dir, sha: sha)
        let outDir = dir.appending(component: "engine-adapter")

        let engine = try await TinyModel.engine(.qwen3Small)
        let cfg = WSCModeBTrainConfig(
            residualConfig: WSCResidualConfig(bottleneckDim: 24, tableDropout: 0.3, replayFraction: 0.15, n0: 10, topK: 8),
            iterations: 4,
            batchSize: 2,
            learningRate: 4e-2,
            maxSeqLen: 16,
            seed: 9
        )
        let seqs: [[Int32]] = (0 ..< 4).map { _ in [2, 3, 4, 7, 8, 9] }
        let result = try await engine.trainWSCModeBAdapter(
            bwstURL: bwstURL,
            corpus: WSCModeBCorpus(domain: seqs, replay: [[11, 12, 13]], eval: [[2, 3, 4, 7, 8, 9]]),
            config: cfg,
            saveTo: outDir,
            expectedTokenizerSHA256: sha
        )
        #expect(result.stepsRun == 4)
        #expect(abs(result.finalGateValue) > 1e-4)
        #expect(FileManager.default.fileExists(atPath: outDir.appending(component: "adapters.safetensors").path))
        let stillWrapped = await engine.container?.perform { context in
            WSCResidualApplicator.activeLayer(in: context.model) != nil
        }
        #expect(stillWrapped == false)
    }

    @Test("WSCResidualPrefetchHook rolls back rejected speculative draft tokens before the next decode step")
    func residualPrefetchHookRollsBackRejectedSpeculativeDrafts() throws {
        let e234 = try Self.makeEntry(contextCount: 64, topKMass: 0.8, items: [(42, log(0.8))])
        let e884 = try Self.makeEntry(contextCount: 64, topKMass: 0.8, items: [(77, log(0.8))])
        let lookup = WSCMockArchiveLookup(minOrder: 2, maxOrder: 4, entries: [[2, 3, 4]: e234, [88, 4]: e884])
        var hook = WSCResidualPrefetchHook(archive: lookup, vocabSize: 256, n0: 10)
        let state = try #require(hook.hiddenObserver as? WSCResidualRuntimeState)

        hook.prefetchPrompt(fullTokens: [2], cachedPrefixCount: 0)
        _ = state.consumeSparseBatch(forTokens: [2], width: 4, n0: 10)

        let draft: [UInt32] = [99, 88]
        hook.prefetchDraftTokens(last: 3, draft: draft.span)
        _ = state.consumeSparseBatch(forTokens: [3, 99, 88], width: 4, n0: 10)
        hook.endSpeculativeRound()

        let nextTok: [UInt32] = [4]
        hook.prefetchTokens(nextTok.span)
        let batch = state.consumeSparseBatch(forTokens: nextTok, width: 4, n0: 10)
        #expect(batch.ids[0] == 42)
    }
}

extension WSCResidualAdapterTests {
    @Test("MambaCache replay with WSCResidualPrefetchHook preserves exact context prefix and bitwise greedy parity")
    func mambaReplayPreservesWSCResidualContextParity() throws {
        let e23 = try Self.makeEntry(contextCount: 80, topKMass: 0.9, items: [(42, log(0.9))])
        let e235 = try Self.makeEntry(contextCount: 80, topKMass: 0.9, items: [(55, log(0.9))])
        let e353 = try Self.makeEntry(contextCount: 80, topKMass: 0.9, items: [(99, log(0.9))])
        let unitLookup = WSCMockArchiveLookup(minOrder: 2, maxOrder: 4, entries: [[2, 3]: e23, [2, 3, 5]: e235, [3, 5, 3]: e353])
        var hook = WSCResidualPrefetchHook(archive: unitLookup, vocabSize: 256, n0: 10)
        let state = try #require(hook.hiddenObserver as? WSCResidualRuntimeState)
        hook.prefetchPrompt(fullTokens: [2], cachedPrefixCount: 0)
        _ = state.consumeSparseBatch(forTokens: [2], width: 4, n0: 10)

        let draft: [UInt32] = [5, 77]
        hook.prefetchDraftTokens(last: 3, draft: draft.span)
        let initialBatch = state.consumeSparseBatch(forTokens: [3, 5, 77], width: 4, n0: 10)
        hook.advanceSpeculativeStep(committedToken: 5, position: 1)
        hook.prepareSpeculativeReplay()
        let replayBatch = state.consumeSparseBatch(forTokens: [3, 5], width: 4, n0: 10)
        hook.endSpeculativeRound()
        #expect(replayBatch == initialBatch.slice(tokenRange: 0 ..< 2))
        #expect(replayBatch.ids[0] == 42)
        #expect(replayBatch.ids[4] == 55)

        let model = try TinyModel.make(.qwen35)
        model.train(false)
        let residualCfg = WSCResidualConfig(bottleneckDim: 16, tableDropout: 0, n0: 10, topK: 4)
        _ = try WSCResidualApplicator.apply(to: model, config: residualCfg, seed: 13)
        let active = try #require(WSCResidualApplicator.activeLayer(in: model))
        try active.layer.adapter.update(parameters: .unflattened([("gate", MLXArray([Float(1.5)]))]), verify: .none)
        eval(model)

        let prompt = [10, 11, 12, 13]
        var denseEntries: [[UInt32]: WSCContextEntry] = [:]
        for a in 0 ..< 256 {
            denseEntries[[UInt32(a)]] = try Self.makeEntry(contextCount: 100, topKMass: 0.85, items: [(UInt32((a * 7 + 3) % 256), log(0.85))])
        }
        let archive = WSCMockArchiveLookup(minOrder: 2, maxOrder: 4, entries: denseEntries)
        let params = GenerateParameters(maxTokens: 8, temperature: 0)
        let baseline = Array(try ProbedTokenIterator(
            input: LMInput(tokens: MLXArray(prompt.map(Int32.init))),
            model: model,
            decoding: DecodingSettings(
                processor: LogitProcessorChain(single: WSCResidualPrefetchHook(archive: archive, vocabSize: 256, n0: 10)),
                parameters: params)
        ))
        var specIter = try PromptLookupTokenIterator(
            prompt: .init(input: LMInput(tokens: MLXArray(prompt.map(Int32.init))), history: prompt),
            model: model,
            cache: try model.newCache(parameters: nil),
            decoding: DecodingSettings(
                processor: LogitProcessorChain(single: WSCResidualPrefetchHook(archive: archive, vocabSize: 256, n0: 10)),
                parameters: params),
            lookup: LookupOptions(speculative: true, routesExperts: false, wscArchive: archive)
        )
        var specTokens: [Int] = []
        while let tok = specIter.next() { specTokens.append(tok) }
        #expect(specIter.replayRounds > 0)
        #expect(specTokens == baseline)
    }

    @Test("Quantized .nvfp4/.mxfp4 Mode B training preserves frozen base weights and saves even after freezing gate")
    func nvfp4Mxfp4TrainingAndFrozenSave() async throws {
        let dir = try Self.makeTempDir("wsc-modeb-r2")
        defer { try? FileManager.default.removeItem(at: dir) }

        for mode in [QuantizationMode.nvfp4, .mxfp4] {
            let model = try TinyModel.make(.qwen3Small)
            let (path, baseEmbed) = try WSCResidualApplicator.findPrimaryEmbedding(in: model)
            let w = baseEmbed.weight.asType(.float32)
            let groupSize = mode == .nvfp4 ? 16 : 32
            let gs: MLXArray? = mode == .nvfp4
                ? MLX.maximum(w.abs().max() / (6.0 * 448.0), MLXArray(Float(1e-6)))
                : nil
            let qBase = QuantizedEmbedding(weight: w, groupSize: groupSize, bits: 4, mode: mode, globalScale: gs)
            let (origW, origS) = (qBase.weight + 0, qBase.scales + 0)
            eval(origW, origS)
            PHMAdapterApplicator.updateLeafModules(in: model, updates: [(path, qBase)])
            MLXInferenceEngine.settle(model)

            let lookup = WSCMockArchiveLookup(entries: [
                [2, 3]: try Self.makeEntry(contextCount: 60, topKMass: 0.85, items: [(7, log(0.85))])
            ])
            let trainCfg = WSCModeBTrainConfig(
                residualConfig: WSCResidualConfig(bottleneckDim: 16, tableDropout: 0, replayFraction: 0, n0: 10, topK: 4),
                iterations: 4, batchSize: 1, learningRate: 5e-2, maxSeqLen: 8, seed: 17)
            let result = try await WSCModeBTrainer.train(
                model: model, source: .lookup(lookup),
                corpus: WSCModeBCorpus(domain: [[2, 3, 7, 2, 3, 7]], eval: [[2, 3, 7, 2, 3, 7]]),
                config: trainCfg, saveTo: dir.appending(component: "adapter-\(mode)"))
            #expect(result.finalLoss.isFinite && abs(result.finalGateValue) > 1e-4)

            let wrapped = try #require(WSCResidualApplicator.activeLayer(in: model)?.layer as? QuantizedWSCResidualEmbedding)
            #expect(abs(wrapped.weight - origW).max().item(Float.self) == 0)
            #expect(abs(wrapped.scales - origS).max().item(Float.self) == 0)
            if let gs, let wrappedGS = wrapped.globalScale {
                eval(gs, wrappedGS)
                #expect(abs(wrappedGS.item(Float.self) - gs.item(Float.self)) < 1e-6)
            }
            wrapped.adapter.freeze(keys: ["gate"])
            let frozenDir = dir.appending(component: "frozen-\(mode)")
            let adapterCfg = WSCResidualAdapterConfiguration(
                hiddenSize: wrapped.adapter.hiddenSize, config: trainCfg.residualConfig, embedPath: path)
            try WSCResidualAdapterContainer.save(configuration: adapterCfg, model: model, to: frozenDir)
            #expect(try WSCResidualAdapterContainer.from(directory: frozenDir).configuration == adapterCfg)
        }
    }

    @Test("WSCResidualMLPBlock RNG isolation and symlinked corpus collection")
    func rngIsolationAndSymlinkedCorpusCollection() throws {
        let dir = try Self.makeTempDir("wsc-symlink-r2")
        defer { try? FileManager.default.removeItem(at: dir) }

        let beforeKey = MLXRandom.normal([4], key: MLXRandom.key(777))
        eval(beforeKey)
        _ = try WSCResidualMLPBlock(vocabSize: 32, hiddenSize: 16, config: WSCResidualConfig(bottleneckDim: 8, topK: 4), seed: nil)
        let afterKey = MLXRandom.normal([4], key: MLXRandom.key(777))
        eval(afterKey)
        #expect(abs(beforeKey - afterKey).max().item(Float.self) == 0)

        let blobsDir = dir.appending(component: "blobs")
        let snapDir = dir.appending(component: "snap")
        let linkDir = dir.appending(component: "snap-link")
        try FileManager.default.createDirectory(at: blobsDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: snapDir, withIntermediateDirectories: true)
        let blobFile = blobsDir.appending(component: "deadbeef1234")
        try Data("hello world corpus line\n".utf8).write(to: blobFile)
        try FileManager.default.createSymbolicLink(at: snapDir.appending(component: "train.txt"), withDestinationURL: blobFile)
        try FileManager.default.createSymbolicLink(at: linkDir, withDestinationURL: snapDir)
        let collected = try WSCCommand.Compile.collectCorpusFiles(at: linkDir)
        #expect(collected.count == 1 && collected[0].lastPathComponent == "train.txt")
    }
}

extension WSCResidualAdapterTests {
    private static func makeEntry(
        contextCount: UInt32,
        topKMass: Float,
        items: [(UInt32, Float)]
    ) throws -> WSCContextEntry {
        var entries = InlineArray<32, PackedContinuation>(repeating: PackedContinuation(rawValue: 0))
        let count = min(items.count, BWSTFormat.maxContinuations)
        for idx in 0 ..< count {
            entries[idx] = try PackedContinuation(tokenID: items[idx].0, logProb: items[idx].1)
        }
        return WSCContextEntry(
            header: BWSTRecordHeader(
                fp32: 0,
                contextCount: contextCount,
                topKMass: Float16(topKMass),
                count: UInt8(count)
            ),
            entries: entries
        )
    }

    private static func makeTempDir(_ prefix: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(component: "\(prefix)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private static func makeMACaQQwen3Small() throws -> any LanguageModel {
        let model = try TinyModel.make(.qwen3Small)
        var swaps: [(String, Module)] = []
        for (path, module) in model.namedModules() {
            guard let linear = module as? Linear, path.contains(".mlp."), linear.shape.1 % 32 == 0 else { continue }
            let rotatedW = MACaQMath.rotateBlocks(linear.weight.asType(.float32), blockSize: 32)
            let (qWeight, scales, biases) = MLX.quantized(rotatedW, groupSize: 32, bits: 4, mode: .affine)
            let spec = MACaQLayerSpec(bits: 4, groupSize: 32, mode: .affine, hadamardBlock: 32)
            let packed = MACaQPackedWeights(weight: qWeight, scales: scales, biases: biases, levels: nil)
            let preScale = MLXArray.ones([linear.shape.1], dtype: .bfloat16)
            swaps.append((path, MACaQQuantizedLinear(packed: packed, bias: linear.bias, preScale: preScale, spec: spec)))
        }
        #expect(!swaps.isEmpty)
        PHMAdapterApplicator.updateLeafModules(in: model, updates: swaps)
        MLXInferenceEngine.settle(model)
        return model
    }

    private static func compileTinyArchive(in dir: URL, sha: [UInt8]) throws -> URL {
        let docs: [[UInt32]] = (0 ..< 10).map { _ in [2, 3, 4, 7, 8, 9, 2, 3, 4, 7] }
        let url = dir.appending(component: "domain.bwst")
        let compileConfig = try CorpusCompileConfiguration(
            tokenizerSHA256: sha,
            vocabSize: 256,
            orderRange: 2 ... 4,
            pruning: CorpusPruningPolicy(topK: 8, minCount: 2, variableLengthPayload: true),
            memoryBudget: .bytes(32_768)
        )
        _ = try CorpusCompiler.compile(documents: docs, configuration: compileConfig, to: url)
        return url
    }
}
