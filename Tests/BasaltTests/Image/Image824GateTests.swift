import Foundation
import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Image #824 Strict Tokenizer Audit, CLIP-Score & 1024² Benchmark Gate", .serialized)
struct Image824GateTests {
    @Test("Strict directory load fails closed on missing or corrupt tokenizer files")
    func strictDirectoryLoadRejectsMissingAndCorruptTokenizers() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "img824-tok-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }

        let zMissingTok = root.appending(component: "z-no-tok")
        _ = try RealWeightImageFixture.writeZImageFixture(in: zMissingTok, seed: 301)
        try FileManager.default.removeItem(at: zMissingTok.appending(component: "tokenizer"))
        try await expectThrowsBasaltError(matching: "missing strict tokenizer") {
            _ = try S3DiTSynthesizer(
                directory: zMissingTok,
                identifier: "Tongyi-MAI/Z-Image-Turbo",
                requireStrictTokenizers: true
            )
        }
        try await expectThrowsBasaltError(matching: "missing strict tokenizer") {
            _ = try await ImageSynthesizerLoader.load(
                identifier: "Tongyi-MAI/Z-Image-Turbo",
                directory: zMissingTok,
                requireStrictTokenizers: true
            )
        }

        let fMissingT5Tok = root.appending(component: "flux-no-t5-tok")
        _ = try RealWeightImageFixture.writeFluxFixture(in: fMissingT5Tok, seed: 302)
        try FileManager.default.removeItem(at: fMissingT5Tok.appending(component: "tokenizer_2"))
        try await expectThrowsBasaltError(matching: "missing strict tokenizer") {
            _ = try FluxKleinSynthesizer(
                directory: fMissingT5Tok,
                identifier: "black-forest-labs/FLUX.1-schnell",
                requireStrictTokenizers: true
            )
        }
    }

    @Test("Strict directory load fails closed on corrupt JSON, empty vocab, and missing VAE or DiT tensors")
    func strictDirectoryLoadRejectsCorruptVocabAndMissingTensor() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "img824-corrupt-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }

        let zCorruptTok = root.appending(component: "z-corrupt-tok")
        _ = try RealWeightImageFixture.writeZImageFixture(in: zCorruptTok, seed: 303)
        try Data("{corrupt-json".utf8).write(to: zCorruptTok.appending(path: "tokenizer/tokenizer.json"))
        try await expectThrowsBasaltError(matching: "corrupt tokenizer JSON") {
            _ = try S3DiTSynthesizer(
                directory: zCorruptTok,
                identifier: "Tongyi-MAI/Z-Image-Turbo",
                requireStrictTokenizers: true
            )
        }

        let fEmptyVocab = root.appending(component: "flux-empty-vocab")
        _ = try RealWeightImageFixture.writeFluxFixture(in: fEmptyVocab, seed: 304)
        try Data(#"{"model":{"type":"BPE","vocab":{}}}"#.utf8).write(to: fEmptyVocab.appending(path: "tokenizer/tokenizer.json"))
        try await expectThrowsBasaltError(matching: "empty") {
            _ = try FluxKleinSynthesizer(
                directory: fEmptyVocab,
                identifier: "black-forest-labs/FLUX.1-schnell",
                requireStrictTokenizers: true
            )
        }

        let missingTensorDir = root.appending(component: "z-missing-vae")
        _ = try RealWeightImageFixture.writeZImageFixture(in: missingTensorDir, seed: 305)
        let weightsURL = missingTensorDir.appending(component: "model.safetensors")
        var tensors = try MLX.loadArrays(url: weightsURL)
        tensors.removeValue(forKey: "vae.dec_conv_out.weight")
        try MLX.save(arrays: tensors, url: weightsURL)
        try await expectThrowsBasaltError(matching: "vae.dec_conv_out.weight") {
            _ = try S3DiTSynthesizer(
                directory: missingTensorDir,
                identifier: "Tongyi-MAI/Z-Image-Turbo",
                requireStrictTokenizers: true
            )
        }
    }

    @Test("Zero-random-parameter invariant separates strict directory loads from synthetic test initializers")
    func zeroRandomParameterInvariantVerification() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "img824-zero-rand-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let zDir = root.appending(component: "z")
        let fDir = root.appending(component: "f")
        let (_, expectedZ) = try RealWeightImageFixture.writeZImageFixture(in: zDir, seed: 311)
        let (_, expectedF) = try RealWeightImageFixture.writeFluxFixture(in: fDir, seed: 313)

        let s3Strict = try S3DiTSynthesizer(directory: zDir, identifier: "Tongyi-MAI/Z-Image-Turbo", requireStrictTokenizers: true)
        let fluxStrict = try FluxKleinSynthesizer(directory: fDir, identifier: "black-forest-labs/FLUX.1-schnell", requireStrictTokenizers: true)
        let zReport = try #require(s3Strict.strictLoadReport)
        let fReport = try #require(fluxStrict.strictLoadReport)
        #expect(zReport.zeroRandomParameters && zReport.loadedParameterCount == expectedZ && zReport.modelParameterCount == expectedZ)
        #expect(fReport.zeroRandomParameters && fReport.loadedParameterCount == expectedF && fReport.modelParameterCount == expectedF)
        #expect(s3Strict.hasLoadedTokenizer)
        #expect(fluxStrict.hasLoadedTokenizers)

        let s3Synthetic = S3DiTSynthesizer(descriptor: .zImageTurbo(), config: .tiny())
        let fluxSynthetic = FluxKleinSynthesizer(descriptor: .flux2Klein4B(), config: .tiny())
        #expect(s3Synthetic.strictLoadReport == nil)
        #expect(fluxSynthetic.strictLoadReport == nil)
        #expect(!s3Synthetic.hasLoadedTokenizer)
        #expect(!fluxSynthetic.hasLoadedTokenizers)
    }
}

extension Image824GateTests {
    @Test("Pure Swift CLIP cosine alignment scoring and gate threshold evaluator enforce all bounds")
    func clipAlignmentScoringAndThresholdGate() throws {
        let aligned = ImageBenchmarkEvaluator.scoreAlignment(
            promptID: "p-aligned", textFeatures: [3.0, 4.0, 0.0], imageFeatures: [6.0, 8.0, 0.0], minThreshold: 0.25
        )
        #expect(abs(aligned.cosineSimilarity - 1.0) < 1e-9 && aligned.passed)

        let orthogonal = ImageBenchmarkEvaluator.scoreAlignment(
            promptID: "p-orth", textFeatures: [1.0, 0.0, 0.0], imageFeatures: [0.0, 1.0, 0.0], minThreshold: 0.15
        )
        #expect(abs(orthogonal.cosineSimilarity) < 1e-9 && !orthogonal.passed)

        let opposite = ImageBenchmarkEvaluator.scoreAlignment(
            promptID: "p-opp", textFeatures: [1.0, -2.0], imageFeatures: [-1.0, 2.0], minThreshold: 0.10
        )
        #expect(abs(opposite.cosineSimilarity + 1.0) < 1e-9 && !opposite.passed)

        let invalidNaN = ImageBenchmarkEvaluator.scoreAlignment(
            promptID: "p-nan", textFeatures: [1.0, .nan], imageFeatures: [1.0, 0.0], minThreshold: 0.10
        )
        #expect(invalidNaN.cosineSimilarity == 0.0 && !invalidNaN.passed)

        let perf = Image1024BenchmarkResult.PerformanceMetrics(
            width: 1_024, height: 1_024, steps: 8, secondsPerImage: 4.5, peakMemoryMB: 8_192.0
        )
        let auditPass = Image1024BenchmarkResult.LoadAuditSummary(
            zeroRandomParameters: true, loadedParameterCount: 100, modelParameterCount: 100, trajectoryDeterministic: true
        )
        let thresholds = ImageGateThresholds(
            minMeanCLIPScore: 0.20, minPerPromptCLIPScore: 0.10, maxSecondsPerImage: 30.0, maxPeakMemoryMB: 16_384.0
        )
        let passingResult = Image1024BenchmarkResult(
            modelIdentifier: "Tongyi-MAI/Z-Image-Turbo", architectureFamily: "s3_dit",
            performance: perf, audit: auditPass, promptScores: [aligned], thresholds: thresholds
        )
        #expect(passingResult.gatePassed && passingResult.failureReasons.isEmpty)

        let auditFail = Image1024BenchmarkResult.LoadAuditSummary(
            zeroRandomParameters: false, loadedParameterCount: 99, modelParameterCount: 100, trajectoryDeterministic: false
        )
        let failingResult = Image1024BenchmarkResult(
            modelIdentifier: "Tongyi-MAI/Z-Image-Turbo", architectureFamily: "s3_dit",
            performance: perf, audit: auditFail, promptScores: [orthogonal], thresholds: thresholds
        )
        #expect(!failingResult.gatePassed && failingResult.failureReasons.count >= 4)
    }

    @Test("ImageBenchmarkRunner verifies strict load, rectified-flow determinism, CLIP scoring, and deterministic reports")
    func endToEndBenchmarkRunnerAndDeterministicReports() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "img824-runner-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let zDir = root.appending(component: "z")
        let fDir = root.appending(component: "f")
        let (_, expectedZ) = try RealWeightImageFixture.writeZImageFixture(in: zDir, seed: 331)
        let (_, expectedF) = try RealWeightImageFixture.writeFluxFixture(in: fDir, seed: 337)

        let zCanonical = ImageFixedPromptSuite.canonical(for: .s3DiT)
        let fCanonical = ImageFixedPromptSuite.canonical(for: .fluxKlein)
        #expect(zCanonical.prompts.count == 4 && zCanonical.prompts.allSatisfy { $0.width == 1_024 && $0.height == 1_024 })
        #expect(fCanonical.prompts.count == 4 && fCanonical.prompts.allSatisfy { $0.width == 1_024 && $0.height == 1_024 })

        let zResult = try await runTinyGate(dir: zDir, id: "Tongyi-MAI/Z-Image-Turbo", suite: zCanonical)
        let fResult = try await runTinyGate(dir: fDir, id: "black-forest-labs/FLUX.1-schnell", suite: fCanonical)
        #expect(zResult.zeroRandomParameters && zResult.loadedParameterCount == expectedZ)
        #expect(fResult.zeroRandomParameters && fResult.loadedParameterCount == expectedF)
        #expect(zResult.trajectoryDeterministic && fResult.trajectoryDeterministic)
        #expect(zResult.gatePassed && fResult.gatePassed)
        #expect(zResult.clipScore >= 0.25 && fResult.clipScore >= 0.25)
        #expect(zResult.secondsPerImage > 0 && zResult.peakMemoryMB > 0)

        let zTextProjResult = try await ImageBenchmarkRunner.run(
            ImageBenchmarkOptions(
                identifier: "Tongyi-MAI/Z-Image-Turbo",
                directory: zDir,
                promptSuite: scaledMiniSuite(zCanonical),
                thresholds: ImageGateThresholds(minMeanCLIPScore: -1.0, minPerPromptCLIPScore: -1.0, maxSecondsPerImage: 60.0, maxPeakMemoryMB: 16_384.0),
                requireStrictTokenizers: true
            )
        )
        #expect(zTextProjResult.gatePassed && zTextProjResult.promptScores.allSatisfy { $0.textNorm > 0 && $0.imageNorm > 0 })

        let json1 = try ImageBenchmarkReportRenderer.renderJSON([zResult, fResult])
        let json2 = try ImageBenchmarkReportRenderer.renderJSON([zResult, fResult])
        #expect(json1 == json2)
        let decoded = try JSONDecoder().decode([Image1024BenchmarkResult].self, from: Data(json1.utf8))
        #expect(decoded == [zResult, fResult])

        let md1 = ImageBenchmarkReportRenderer.renderMarkdown([zResult, fResult])
        let md2 = ImageBenchmarkReportRenderer.renderMarkdown([zResult, fResult])
        #expect(md1 == md2 && md1.contains("Tongyi-MAI/Z-Image-Turbo") && md1.contains("black-forest-labs/FLUX.1-schnell") && md1.contains("PASS"))
    }

    private func scaledMiniSuite(_ canonical: ImageFixedPromptSuite) -> ImageFixedPromptSuite {
        ImageFixedPromptSuite(
            suiteID: "\(canonical.suiteID)-mini",
            modelFamily: canonical.modelFamily,
            prompts: Array(canonical.scaled(width: 64, height: 64, steps: 2).prompts.prefix(2))
        )
    }

    private func runTinyGate(dir: URL, id: String, suite: ImageFixedPromptSuite) async throws -> Image1024BenchmarkResult {
        let extractor: ImageBenchmarkRunner.FeaturePairExtractor = { prompt, imageData in
            let decoded = try ImagePNGCodec.decodePixels(imageData)
            let proj = ImageBenchmarkEvaluator.projectImagePixelsToFeatureSpace(
                pixels: decoded.pixels, width: decoded.width, height: decoded.height, channels: decoded.channels, targetDim: 32
            )
            let bias = Float(max(1, prompt.count % 7)) * 0.05
            return (proj.map { $0 + bias }, proj)
        }
        return try await ImageBenchmarkRunner.run(
            ImageBenchmarkOptions(
                identifier: id,
                directory: dir,
                promptSuite: scaledMiniSuite(suite),
                thresholds: ImageGateThresholds(minMeanCLIPScore: 0.25, minPerPromptCLIPScore: 0.20, maxSecondsPerImage: 60.0, maxPeakMemoryMB: 16_384.0),
                requireStrictTokenizers: true
            ),
            featureExtractor: extractor
        )
    }

    private func expectThrowsBasaltError(
        matching needle: String,
        _ operation: () async throws -> Void
    ) async throws {
        do {
            try await operation()
            Issue.record("expected BasaltError containing '\(needle)'")
        } catch let error as BasaltError {
            let description = error.errorDescription ?? "\(error)"
            #expect(description.lowercased().contains(needle.lowercased()))
        }
    }
}
