import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum FullRankTestSupport {
    static var inputs: MLXArray { MLXArray([Int32(2), 5, 9, 14, 21, 27], [1, 6]) }

    static func writeSampleCorpus(to directory: URL, count: Int = 8) throws -> URL {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let file = directory.appending(component: "corpus.jsonl")
        let lines = (0 ..< count).map { idx in
            #"{"messages":[{"role":"user","content":"Item \#(idx)?"},{"role":"assistant","content":"Answer is blue \#(idx % 2)."}]}"#
        }.joined(separator: "\n")
        try Data(lines.utf8).write(to: file)
        return file
    }

    static func writeBaseCheckpoint(_ model: any LanguageModel, family: TinyModel.Family, to dir: URL) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var flat: [String: MLXArray] = [:]
        for (key, value) in model.parameters().flattened() {
            flat[key] = value.asType(.float32)
        }
        try save(arrays: flat, metadata: ["format": "mlx"], url: dir.appending(component: "model.safetensors"))
        try Data(family.config.utf8).write(to: dir.appending(component: "config.json"))
    }

    static func numericalRank(_ matrix: MLXArray, tolRatio: Float = 1e-5) -> Int {
        let (_, s, _) = MLX.svd(matrix.asType(.float32), stream: .cpu)
        let host = s.asType(.float32).asArray(Float.self)
        guard let top = host.first, top > 0 else { return 0 }
        let threshold = top * tolRatio
        return host.filter { $0 > threshold }.count
    }

    static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let diff = MLX.abs(lhs.asType(.float32) - rhs.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func maxWeightDictDiff(_ lhs: [String: [Float]], _ rhs: [String: [Float]]) -> Float {
        var worst: Float = 0
        for (k, a) in lhs {
            guard let b = rhs[k], a.count == b.count else { return .infinity }
            for (x, y) in zip(a, b) {
                worst = max(worst, abs(x - y))
            }
        }
        return worst
    }

    static func quantize4Bit(_ container: ModelContainer) async {
        await container.performEvaluating(nonSendable: ()) { context, _ in
            MLXNN.quantize(model: context.model, groupSize: 32, bits: 4) { _, mod in
                (mod as? Linear).map { $0.weight.dim(-1).isMultiple(of: 32) } ?? false
            }
            eval(context.model)
        }
    }

    static func qgaloreCorpusRequest(corpusURL: URL, output: URL, iterations: Int = 6) -> CorpusTrainRequest {
        var req = CorpusTrainRequest(corpus: CorpusSourceSpec(source: corpusURL.path, maxRows: 6))
        req.fullRank = true
        req.optimizer = .qgalore
        var opts = TrainingOptimizerOptions(kind: .qgalore)
        opts.galore = GaLoreConfig(rank: 8, updateProjGap: 3, scale: 0.25, stateBits: 8, projectorBits: 4)
        req.optimizerOptions = opts
        req.iterations = iterations
        req.batchSize = 2
        req.learningRate = 3e-3
        req.maxSeqLen = 256
        req.checkpointEvery = 0
        req.output = output.path
        return req
    }
}

@Suite("FullRankTrainer: GaLore rank growth, Gemma-4 Q-GaLore, resume, quantized refusal & WeightConverter (#1139, #228)", .serialized)
struct FullRankTrainerTests {
    @Test("Qwen3Small full-rank GaLore lowers NLL, grows delta rank > r across SVD refreshes, keeps embeddings frozen, and restores base weights")
    func qwen3SmallFullRankRankGrowthAndRestore() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "fullrank-qwen-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let corpusURL = try FullRankTestSupport.writeSampleCorpus(to: scratch, count: 6)
        let outDir = scratch.appending(component: "fullrank-out")

        let engine = try await TinyModel.engine(.qwen3Small)
        let container = try #require(await engine.container)
        let beforeWeights = await DistillTests.baseWeights(container)

        var req = CorpusTrainRequest(corpus: CorpusSourceSpec(source: corpusURL.path, maxRows: 6))
        req.fullRank = true
        req.optimizer = .galore
        var opts = TrainingOptimizerOptions(kind: .galore)
        opts.galore = GaLoreConfig(rank: 8, updateProjGap: 4, scale: 0.25, stateBits: 32, projectorBits: 32)
        req.optimizerOptions = opts
        req.iterations = 12
        req.batchSize = 2
        req.learningRate = 3e-3
        req.maxSeqLen = 256
        req.checkpointEvery = 0
        req.output = outDir.path

        let report = try await engine.trainCorpus(req, lease: nil)
        #expect(report.losses.count == 12 && report.losses.allSatisfy(\.isFinite))
        #expect(try #require(report.nllAfter) < #require(report.nllBefore))
        #expect(report.provenance?.fullRank == true)
        #expect(try #require(report.provenance?.fullRankTrainableParams) > 0)
        #expect(await DistillTests.baseWeights(container) == beforeWeights)

        let deltas = try MLX.loadArrays(url: outDir.appending(component: FullRankDeltaAdapterContainer.deltasFile))
        #expect(!deltas.keys.contains { $0.contains("embed_tokens") || $0.contains("lm_head") })
        let qDeltas = deltas.filter { $0.key.hasSuffix("q_proj.weight") || $0.key.hasSuffix("o_proj.weight") }
        #expect(!qDeltas.isEmpty)
        let maxRank = qDeltas.values.map { FullRankTestSupport.numericalRank($0) }.max() ?? 0
        #expect(maxRank > 8)
    }

    @Test("Gemma4 full-rank Q-GaLore with gradAccumSteps=2 lowers NLL and restores base weights")
    func gemma4FullRankQGaLoreAndGradAccum() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "fullrank-gemma4-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let corpusURL = try FullRankTestSupport.writeSampleCorpus(to: scratch, count: 6)
        let outDir = scratch.appending(component: "fullrank-gemma4-out")

        let engine = try await TinyModel.engine(.gemma4)
        let container = try #require(await engine.container)
        let beforeWeights = await DistillTests.baseWeights(container)

        var req = CorpusTrainRequest(corpus: CorpusSourceSpec(source: corpusURL.path, maxRows: 6))
        req.fullRank = true
        req.gradAccumSteps = 2
        req.optimizer = .qgalore
        var opts = TrainingOptimizerOptions(kind: .qgalore)
        opts.galore = GaLoreConfig(rank: 8, updateProjGap: 4, scale: 0.25, stateBits: 8, projectorBits: 4)
        req.optimizerOptions = opts
        req.iterations = 8
        req.batchSize = 2
        req.learningRate = 3e-3
        req.maxSeqLen = 256
        req.checkpointEvery = 0
        req.output = outDir.path

        let report = try await engine.trainCorpus(req, lease: nil)
        #expect(report.losses.count == 8 && report.losses.allSatisfy(\.isFinite))
        #expect(try #require(report.nllAfter) < #require(report.nllBefore))
        #expect(await DistillTests.baseWeights(container) == beforeWeights)
        #expect(FullRankDeltaAdapterContainer.isFullRankDirectory(outDir))
    }

    @Test("Full-rank checkpoint/resume parity (< 1e-5) and cancellation base-weight restoration")
    func checkpointResumeAndCancellationParity() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "fullrank-resume-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let corpusURL = try FullRankTestSupport.writeSampleCorpus(to: scratch, count: 6)
        let refDir = scratch.appending(component: "ref")
        let resDir = scratch.appending(component: "res")

        let engine = try await TinyModel.engine(.qwen3Small)
        let container = try #require(await engine.container)
        let beforeWeights = await DistillTests.baseWeights(container)

        let refReq = FullRankTestSupport.qgaloreCorpusRequest(corpusURL: corpusURL, output: refDir, iterations: 6)
        let refReport = try await engine.trainCorpus(refReq, lease: nil)

        var intReq = FullRankTestSupport.qgaloreCorpusRequest(corpusURL: corpusURL, output: resDir, iterations: 6)
        intReq.checkpointEvery = 3
        let parsedRows = try NemotronRowMapper.parseJSONLines(try String(contentsOf: corpusURL, encoding: .utf8))
        let split = try NemotronRowMapper.prepare(rows: parsedRows, spec: intReq.corpus, heldOutFraction: intReq.heldOutFraction)
        let markers = await engine.profile.thinkingMarkers
        let rawFP = await engine.modelFingerprint
        let rawDesc = await engine.modelDescription
        let fingerprint = rawFP ?? rawDesc
        let input = FullRankTrainInput(
            split: split,
            markers: markers,
            request: intReq,
            directory: resDir,
            fingerprint: fingerprint,
            stepHook: { step in if step == 3 { throw CancellationError() } }
        )
        let thrown: Bool = await container.perform { ctx in
            do {
                _ = try FullRankTrainer.trainSync(input, context: ctx)
                return false
            } catch {
                return true
            }
        }
        #expect(thrown)
        #expect(await DistillTests.baseWeights(container) == beforeWeights)
        #expect(FileManager.default.fileExists(atPath: AdapterCheckpoint.directory(in: resDir).appending(component: "optimizer.safetensors").path))

        intReq.resume = true
        let resReport = try await engine.trainCorpus(intReq, lease: nil)
        #expect(resReport.resumedAt == 3)
        #expect(abs(try #require(resReport.losses.last) - #require(refReport.losses.last)) < 1e-5)
        #expect(!FileManager.default.fileExists(atPath: AdapterCheckpoint.directory(in: resDir).path))

        let refDeltas = try MLX.loadArrays(url: refDir.appending(component: FullRankDeltaAdapterContainer.deltasFile))
        let resDeltas = try MLX.loadArrays(url: resDir.appending(component: FullRankDeltaAdapterContainer.deltasFile))
        for (k, v) in refDeltas {
            #expect(FullRankTestSupport.maxAbsDiff(v, try #require(resDeltas[k])) < 1e-5)
        }
    }

    @Test("Quantized models and conflicting PEFT flags are explicitly refused")
    func quantizedModelAndConflictingFlagsRefused() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "fullrank-refuse-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let corpusURL = try FullRankTestSupport.writeSampleCorpus(to: scratch, count: 4)
        let qEngine = try await TinyModel.engine(.qwen3Small)
        let qContainer = try #require(await qEngine.container)
        await FullRankTestSupport.quantize4Bit(qContainer)
        var req = CorpusTrainRequest(corpus: CorpusSourceSpec(source: corpusURL.path, maxRows: 4))
        req.fullRank = true
        req.optimizer = .qgalore
        req.iterations = 4
        req.output = scratch.appending(component: "out-refused").path
        await #expect(throws: BasaltError.self) { _ = try await qEngine.trainCorpus(req, lease: nil) }

        let denseEngine = try await TinyModel.engine(.qwen3Small)
        var conflict = req
        conflict.method = .oft(blockSize: 16, parameterization: .cayley, blockShared: false)
        await #expect(throws: BasaltError.self) { _ = try await denseEngine.trainCorpus(conflict, lease: nil) }

        var badAccum = CorpusTrainRequest(corpus: CorpusSourceSpec(source: corpusURL.path, maxRows: 4))
        badAccum.fullRank = false
        badAccum.gradAccumSteps = 2
        await #expect(throws: BasaltError.self) { _ = try await denseEngine.trainCorpus(badAccum, lease: nil) }
    }
}

@Suite("FullRankDeltaAdapter: merge, overlay gate/undo & layer subset (#1139, #228)", .serialized)
struct FullRankMergeAndOverlayTests {
    @Test("WeightConverter merges full_rank_deltas identically to live container and overlay apply/undo restores base weights")
    func weightConverterMergeAndOverlayUndoParity() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "fullrank-merge-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let corpusURL = try FullRankTestSupport.writeSampleCorpus(to: scratch, count: 6)
        let adapterDir = scratch.appending(component: "fullrank-adapter")

        let engine = try await TinyModel.engine(.qwen3Small)
        let container = try #require(await engine.container)
        let beforeWeights = await DistillTests.baseWeights(container)

        var req = CorpusTrainRequest(corpus: CorpusSourceSpec(source: corpusURL.path, maxRows: 6))
        req.fullRank = true
        req.optimizer = .galore
        var opts = TrainingOptimizerOptions(kind: .galore)
        opts.galore = GaLoreConfig(rank: 8, updateProjGap: 3, scale: 0.25, stateBits: 32, projectorBits: 32)
        req.optimizerOptions = opts
        req.iterations = 6
        req.batchSize = 2
        req.learningRate = 3e-3
        req.maxSeqLen = 256
        req.checkpointEvery = 0
        req.output = adapterDir.path
        _ = try await engine.trainCorpus(req, lease: nil)

        let verdict = try await engine.applyAdapter(.directory(adapterDir.path), gate: nil)
        let overlay = try #require(verdict.overlay)
        let duringWeights = await DistillTests.baseWeights(container)
        #expect(FullRankTestSupport.maxWeightDictDiff(beforeWeights, duringWeights) > 1e-4)
        try await engine.undo(overlay.id)
        #expect(await DistillTests.baseWeights(container) == beforeWeights)

        let unfused = try TinyModel.make(.qwen3Small)
        let attached = try MLXInferenceEngine.attachAnyAdapterDirectory(adapterDir, to: unfused)
        #expect(!attached.isEmpty)
        let baseDir = scratch.appending(component: "base-f32")
        let fusedDir = scratch.appending(component: "fused-f32")
        let fusedAffineDir = scratch.appending(component: "fused-affine")
        try FullRankTestSupport.writeBaseCheckpoint(try TinyModel.make(.qwen3Small), family: .qwen3Small, to: baseDir)
        _ = try WeightConverter(precision: .source, adapter: adapterDir).run(source: baseDir, output: fusedDir)
        _ = try WeightConverter(precision: .affine(bits: 4, groupSize: 32), adapter: adapterDir).run(source: baseDir, output: fusedAffineDir)
        #expect(FileManager.default.fileExists(atPath: fusedAffineDir.appending(component: "model.safetensors").path))
        let fused = try PEFTFusedExportTests.loadFusedModel(.qwen3Small, from: fusedDir)
        let unfusedLogits = unfused(FullRankTestSupport.inputs, cache: nil).asType(.float32)
        let fusedLogits = fused(FullRankTestSupport.inputs, cache: nil).asType(.float32)
        #expect(FullRankTestSupport.maxAbsDiff(unfusedLogits, fusedLogits) < 1e-4)
        #expect(argMax(unfusedLogits, axis: -1).asArray(Int32.self) == argMax(fusedLogits, axis: -1).asArray(Int32.self))
    }

    @Test("Layer subset training only updates selected blocks and applyOverlay gates cleanly")
    func layerSubsetAndApplyOverlay() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "fullrank-layers-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let corpusURL = try FullRankTestSupport.writeSampleCorpus(to: scratch, count: 6)
        let outDir = scratch.appending(component: "layer0-only")
        let engine = try await TinyModel.engine(.qwen3Small)
        let container = try #require(await engine.container)
        let beforeWeights = await DistillTests.baseWeights(container)

        var req = FullRankTestSupport.qgaloreCorpusRequest(corpusURL: corpusURL, output: outDir, iterations: 4)
        req.layers = [0]
        req.applyOverlay = true
        req.gate = GateRequest(heldOut: CorpusTrainRequest.defaultHeldOutPrompts, maxKL: 100.0, maxPerplexityRise: 100.0)
        let report = try await engine.trainCorpus(req, lease: nil)
        #expect(report.provenance?.gatePassed == true)
        if let overlayID = report.verdict?.overlay?.id {
            try await engine.undo(overlayID)
        }
        #expect(await DistillTests.baseWeights(container) == beforeWeights)

        let deltas = try MLX.loadArrays(url: outDir.appending(component: FullRankDeltaAdapterContainer.deltasFile))
        #expect(deltas.keys.contains { $0.contains("layers.0.") })
        #expect(!deltas.keys.contains { $0.contains("layers.1.") })
    }

    @Test("Pre-load full-rank directory check refuses quantized configs without loading weights and SINQ merges full_rank_deltas")
    func preloadQuantizedRefusalAndSINQMerge() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "basalt-preload-sinq-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let ggufURL = root.appending(component: "model.gguf")
        #expect(throws: BasaltError.self) {
            try FullRankTrainer.validateModelDirectoryBeforeLoad(atPath: ggufURL.path)
        }

        let quantDir = root.appending(component: "quant-cfg")
        try FileManager.default.createDirectory(at: quantDir, withIntermediateDirectories: true)
        try Data("{\"quantization\":{\"bits\":4,\"group_size\":64}}".utf8).write(to: quantDir.appending(component: "config.json"))
        #expect(throws: BasaltError.self) {
            try FullRankTrainer.validateModelDirectoryBeforeLoad(atPath: quantDir.path)
        }

        let nestedQuantDir = root.appending(component: "nested-quant-cfg")
        try FileManager.default.createDirectory(at: nestedQuantDir, withIntermediateDirectories: true)
        try Data("{\"text_config\":{\"quantization_config\":{\"bits\":4}}}".utf8).write(to: nestedQuantDir.appending(component: "config.json"))
        #expect(throws: BasaltError.self) {
            try FullRankTrainer.validateModelDirectoryBeforeLoad(atPath: nestedQuantDir.path)
        }

        let denseDir = root.appending(component: "dense-cfg")
        try FileManager.default.createDirectory(at: denseDir, withIntermediateDirectories: true)
        try Data("{\"model_type\":\"qwen3\",\"quantization\":null}".utf8).write(to: denseDir.appending(component: "config.json"))
        try FullRankTrainer.validateModelDirectoryBeforeLoad(atPath: denseDir.path)

        let modelDir = root.appending(component: "base")
        let adapterDir = root.appending(component: "adapter")
        let sinqOutDir = root.appending(component: "sinq-merged")
        let engine = try await TinyModel.engine(.qwen3Small)
        let container = try #require(await engine.container)
        let baseWeights = await DistillTests.baseWeights(container)
        let corpusURL = try FullRankTestSupport.writeSampleCorpus(to: root, count: 6)
        _ = try await engine.trainCorpus(FullRankTestSupport.qgaloreCorpusRequest(corpusURL: corpusURL, output: adapterDir, iterations: 2), lease: nil)
        #expect(await DistillTests.baseWeights(container) == baseWeights)

        let baseModel = try TinyModel.make(.qwen3Small)
        try FullRankTestSupport.writeBaseCheckpoint(baseModel, family: .qwen3Small, to: modelDir)
        let sinqSummary = try WeightConverter(
            precision: .affine(bits: 4, groupSize: 32), adapter: adapterDir, recipe: .sinq
        ).run(source: modelDir, output: sinqOutDir)
        #expect((sinqSummary.sinq?.absorbedGroups ?? 0) > 0)
        #expect(FileManager.default.fileExists(atPath: sinqOutDir.appending(component: "model.safetensors").path))
    }
}

@Suite("FullRank gradAccumSteps=2, SINQ norm delta merge, and Compose full_rank_deltas regressions (#1139, #228)", .serialized)
struct FullRankSINQAndAccumRegressionTests {
    @Test("SINQ merges full_rank norm weight deltas accurately and ComposeSpec discovers full_rank_deltas directories")
    func sinqNormDeltaAndComposeDiscovery() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "fullrank-sinq-compose-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: scratch) }

        let corpusURL = try FullRankTestSupport.writeSampleCorpus(to: scratch, count: 4)
        let trainedDir = scratch.appending(component: "trained")
        let engine = try await TinyModel.engine(.qwen3Small)
        _ = try await engine.trainCorpus(FullRankTestSupport.qgaloreCorpusRequest(corpusURL: corpusURL, output: trainedDir, iterations: 1), lease: nil)

        var composeSpec = ComposeSpec(name: "fullrank-compose", models: ["chat": ComposeSpec.Model(source: .local("org/m"))], answer: "chat")
        var adapterSpec = ComposeAdapterSpec(base: "chat", corpus: CorpusSourceSpec(source: corpusURL.path))
        adapterSpec.output = trainedDir.path
        composeSpec.adapters = ["fr": adapterSpec]
        #expect(composeSpec.adapters(forBase: "chat")["fr"]?.standardizedFileURL == trainedDir.standardizedFileURL)

        let baseDir = scratch.appending(component: "base")
        let normOnlyDir = scratch.appending(component: "norm-only-adapter")
        let sinqBaseDir = scratch.appending(component: "sinq-base")
        let sinqNormDir = scratch.appending(component: "sinq-norm-merged")
        try FullRankTestSupport.writeBaseCheckpoint(try TinyModel.make(.qwen3Small), family: .qwen3Small, to: baseDir)
        try FileManager.default.copyItem(at: trainedDir, to: normOnlyDir)

        let baseArrays = try MLX.loadArrays(url: baseDir.appending(component: "model.safetensors"))
        let normKey = "model.layers.0.input_layernorm.weight"
        let baseNorm = try #require(baseArrays[normKey])
        let deltaVal = MLXArray(Array(repeating: Float(0.25), count: baseNorm.size), baseNorm.shape)
        try MLX.save(arrays: [normKey: deltaVal], url: normOnlyDir.appending(component: FullRankDeltaAdapterContainer.deltasFile))

        _ = try WeightConverter(precision: .affine(bits: 4, groupSize: 32), adapter: nil, recipe: .sinq).run(source: baseDir, output: sinqBaseDir)
        _ = try WeightConverter(precision: .affine(bits: 4, groupSize: 32), adapter: normOnlyDir, recipe: .sinq).run(source: baseDir, output: sinqNormDir)

        let sinqBaseArrays = try MLX.loadArrays(url: sinqBaseDir.appending(component: "model.safetensors"))
        let sinqMergedArrays = try MLX.loadArrays(url: sinqNormDir.appending(component: "model.safetensors"))
        let normBaseOut = try #require(sinqBaseArrays[normKey]).asType(.float32)
        let normMergedOut = try #require(sinqMergedArrays[normKey]).asType(.float32)
        eval(normBaseOut, normMergedOut, baseNorm, deltaVal)
        let colScale = normBaseOut / baseNorm.asType(.float32)
        let expectedMerged = (baseNorm.asType(.float32) + deltaVal) * colScale
        #expect(FullRankTestSupport.maxAbsDiff(normMergedOut, expectedMerged) < 1e-3)
    }

    @Test("FullRankTrainer gradAccumSteps=2 runs MuonClip QK-clipping and masked logit telemetry")
    func gradAccumTwoMuonClipAndTelemetry() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "fullrank-accum-mc-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: scratch) }

        let corpusURL = try FullRankTestSupport.writeSampleCorpus(to: scratch, count: 6)
        let outDir = scratch.appending(component: "accum-mc-out")
        let engine = try await TinyModel.engine(.qwen3Small)
        let container = try #require(await engine.container)
        let beforeWeights = await DistillTests.baseWeights(container)

        var req = CorpusTrainRequest(corpus: CorpusSourceSpec(source: corpusURL.path, maxRows: 6))
        req.fullRank = true
        req.gradAccumSteps = 2
        req.batchSize = 2
        req.iterations = 2
        req.learningRate = 2e-3
        req.maxSeqLen = 256
        req.checkpointEvery = 0
        req.stabilityTelemetryEvery = 1
        req.optimizer = .muonclip
        var opts = TrainingOptimizerOptions(kind: .muonclip)
        opts.qkClipTau = 1.0
        opts.qkClipAlpha = 0.5
        req.optimizerOptions = opts
        req.output = outDir.path

        let report = try await engine.trainCorpus(req, lease: nil)
        #expect(report.losses.count == 2 && report.losses.allSatisfy(\.isFinite))
        #expect(report.provenance?.qkClipCurve?.count == 2)
        #expect(report.provenance?.stabilitySummary != nil)
        #expect(await DistillTests.baseWeights(container) == beforeWeights)
    }
}
