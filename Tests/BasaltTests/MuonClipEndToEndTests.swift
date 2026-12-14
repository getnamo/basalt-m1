import Foundation
import Synchronization
import Testing
import MLX
import MLXNN
import MLXLMCommon
@testable import BasaltCore
@testable import BasaltInference

@Suite("MuonClip end-to-end training: QK-Norm 4-bit, Gemma 4 KV-shared, dense Q/K, overlay undo, and quantized non-QK-Norm refusal (#998)", .serialized, .timeLimit(.minutes(2)))
struct MuonClipEndToEndTests {
    private static func quantize4Bit(_ container: ModelContainer) async {
        await container.performEvaluating(nonSendable: ()) { context, _ in
            MLXNN.quantize(model: context.model, groupSize: 32, bits: 4, filter: { _, module in
                guard let linear = module as? Linear else { return false }
                return linear.shape.1 >= 32 && linear.shape.1 % 32 == 0
            })
            eval(context.model)
        }
    }

    private static func probeUnclippedPeak(_ engine: MLXInferenceEngine, output: URL) async throws -> Float {
        var opts = TrainingOptimizerOptions(kind: .muonclip)
        opts.qkClipTau = 1_000_000
        var req = PreemptibleTrainingTests.request(output: output, iterations: 2)
        (req.optimizer, req.optimizerOptions, req.checkpointEvery) = (.muonclip, opts, 0)
        let run = try await PreemptibleTrainingTests.run(engine, req)
        #expect(run.qkClipCurve?.allSatisfy { $0.clippedLayers == 0 } == true)
        return try #require(run.qkClipCurve?.first?.maxLogit)
    }

    @Test("4-bit QK-Norm model runs MuonClip end-to-end, clips S_max to tau each step, resumes identically, restores base weights on undo, and refuses unrelated base keys")
    func quantizedQKNormMuonClipEndToEndAndResume() async throws {
        let engine = try await TinyModel.engine(.qwen3)
        let container = try #require(await engine.container)
        await Self.quantize4Bit(container)
        let before = await DistillTests.baseWeights(container)
        let scratch = FileManager.default.temporaryDirectory.appending(path: "muonclip-qknorm-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: scratch) }

        let initialPeak = try await Self.probeUnclippedPeak(engine, output: scratch.appending(component: "unclipped"))
        #expect(initialPeak > 0)
        let tightTau = max(initialPeak * 0.45, 0.5)
        var clippedOpts = TrainingOptimizerOptions(kind: .muonclip)
        clippedOpts.qkClipTau = tightTau
        let (full, copy) = (scratch.appending(component: "clipped-full"), scratch.appending(component: "clipped-resumed"))
        let copied = Mutex(false)
        let snapshot = StepLease(enter: {
            if PreemptibleTrainingTests.savedStep(full) == 2, !copied.withLock({ $0 }) {
                try? FileManager.default.createDirectory(at: copy, withIntermediateDirectories: true)
                try? FileManager.default.copyItem(at: AdapterCheckpoint.directory(in: full), to: AdapterCheckpoint.directory(in: copy))
                copied.withLock { $0 = true }
            }
            return 0
        }, leave: { _ in })

        var fullReq = PreemptibleTrainingTests.request(output: full, iterations: 6)
        (fullReq.learningRate, fullReq.optimizer, fullReq.optimizerOptions) = (5e-3, .muonclip, clippedOpts)
        let reference = try await PreemptibleTrainingTests.run(engine, fullReq, lease: snapshot)
        let curve = try #require(reference.qkClipCurve)
        #expect(curve.count == 6 && reference.losses.allSatisfy(\.isFinite))
        #expect(curve[0].clippedLayers >= 1 && curve[0].clippedHeads >= 1)
        #expect(curve.last.map { $0.maxLogit <= tightTau * 1.25 } == true)
        #expect(reference.nllAfter < reference.nllBefore)
        #expect(await DistillTests.baseWeights(container) == before)

        var resumeReq = PreemptibleTrainingTests.request(output: copy, iterations: 6)
        (resumeReq.learningRate, resumeReq.optimizer, resumeReq.optimizerOptions, resumeReq.resume) = (5e-3, .muonclip, clippedOpts, true)
        let resumed = try await PreemptibleTrainingTests.run(engine, resumeReq)
        #expect(resumed.resumedAt == 2 && zip(resumed.losses, reference.losses).allSatisfy { Swift.abs($0 - $1) < 1e-4 })
        #expect(Swift.abs(resumed.nllAfter - reference.nllAfter) < 1e-4)

        let overlay = try #require(try await engine.applyAdapter(.directory(full.path), gate: nil).overlay)
        try await engine.undo(overlay.id)
        #expect(await DistillTests.baseWeights(container) == before)

        let tampered = scratch.appending(component: "tampered-embed")
        try FileManager.default.copyItem(at: full, to: tampered)
        let embedKeyAndShape = await container.perform { context -> (String, [Int])? in
            context.model.parameters().flattened().first { $0.0.hasSuffix("embed_tokens.weight") }.map { ($0.0, $0.1.shape) }
        }
        let (embedKey, embedShape) = try #require(embedKeyAndShape)
        let weightsURL = tampered.appending(component: "adapters.safetensors")
        var tamperedArrays = try MLX.loadArrays(url: weightsURL)
        tamperedArrays[embedKey] = MLXArray.zeros(embedShape, dtype: .float32)
        try MLX.save(arrays: tamperedArrays, metadata: [:], url: weightsURL)
        await #expect(throws: BasaltError.self) { _ = try await engine.applyAdapter(.directory(tampered.path), gate: nil) }
        #expect(await DistillTests.baseWeights(container) == before)
    }

    @Test("Gemma 4 with KV-shared layers runs MuonClip end-to-end and logs bounded max-logit curve")
    func gemma4KVSharedMuonClipEndToEnd() async throws {
        let engine = try await TinyModel.engine(.gemma4)
        let container = try #require(await engine.container)
        let before = await DistillTests.baseWeights(container)
        let scratch = FileManager.default.temporaryDirectory.appending(path: "muonclip-gemma4-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: scratch) }

        var options = TrainingOptimizerOptions(kind: .muonclip)
        options.qkClipTau = 1.0
        var request = PreemptibleTrainingTests.request(output: scratch.appending(component: "gemma4-clip"), iterations: 4)
        request.learningRate = 5e-3
        request.optimizer = .muonclip
        request.optimizerOptions = options
        request.checkpointEvery = 0
        let run = try await PreemptibleTrainingTests.run(engine, request)
        let curve = try #require(run.qkClipCurve)
        #expect(curve.count == 4 && run.losses.allSatisfy(\.isFinite))
        #expect(curve.contains { $0.clippedLayers > 0 })
        #expect(curve.last.map { $0.maxLogit <= options.qkClipTau * 1.25 } == true)
        #expect(await DistillTests.baseWeights(container) == before)
    }

    @Test("Dense non-QK-Norm model unwraps q_proj/k_proj for MuonClip while 4-bit quantized non-QK-Norm refuses before creating output dir")
    func denseNonQKNormTrainsAndQuantizedNonQKNormRefuses() async throws {
        let denseEngine = try await TinyModel.engine(.deepseekV1)
        let denseContainer = try #require(await denseEngine.container)
        let denseBefore = await DistillTests.baseWeights(denseContainer)
        let scratch = FileManager.default.temporaryDirectory.appending(path: "muonclip-dense-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: scratch) }

        var options = TrainingOptimizerOptions(kind: .muonclip)
        options.qkClipTau = 1.0
        let denseOut = scratch.appending(component: "dense-clip")
        var denseReq = PreemptibleTrainingTests.request(output: denseOut, iterations: 4)
        denseReq.learningRate = 5e-3
        denseReq.optimizer = .muonclip
        denseReq.optimizerOptions = options
        denseReq.checkpointEvery = 0
        let run = try await PreemptibleTrainingTests.run(denseEngine, denseReq)
        let curve = try #require(run.qkClipCurve)
        #expect(curve.count == 4 && run.losses.allSatisfy(\.isFinite))
        #expect(curve.contains { $0.clippedLayers > 0 })
        #expect(curve.last.map { $0.maxLogit <= options.qkClipTau * 1.25 } == true)
        #expect(await DistillTests.baseWeights(denseContainer) == denseBefore)

        let verdict = try await denseEngine.applyAdapter(.directory(denseOut.path), gate: nil)
        let overlay = try #require(verdict.overlay)
        try await denseEngine.undo(overlay.id)
        #expect(await DistillTests.baseWeights(denseContainer) == denseBefore)

        let qEngine = try await TinyModel.engine(.deepseekV1)
        let qContainer = try #require(await qEngine.container)
        await Self.quantize4Bit(qContainer)
        let refusedOut = scratch.appending(component: "refused-4bit-non-qknorm")
        var refusedReq = PreemptibleTrainingTests.request(output: refusedOut, iterations: 2)
        refusedReq.optimizer = .muonclip
        refusedReq.optimizerOptions = TrainingOptimizerOptions(kind: .muonclip)
        await #expect(throws: BasaltError.self) { _ = try await qEngine.distill(refusedReq, lease: nil) }
        #expect(!FileManager.default.fileExists(atPath: refusedOut.path))
    }
}
