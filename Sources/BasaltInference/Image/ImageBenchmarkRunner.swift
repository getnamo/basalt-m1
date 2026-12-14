import Foundation
import MLX
import BasaltCore

public struct ImageBenchmarkOptions: Sendable, Codable, Equatable {
    public var identifier: String
    public var directory: URL
    public var externalDecoderDirectory: URL?
    public var promptSuite: ImageFixedPromptSuite
    public var thresholds: ImageGateThresholds
    public var requireStrictTokenizers: Bool

    public init(
        identifier: String,
        directory: URL,
        externalDecoderDirectory: URL? = nil,
        promptSuite: ImageFixedPromptSuite? = nil,
        thresholds: ImageGateThresholds = ImageGateThresholds(),
        requireStrictTokenizers: Bool = true
    ) {
        self.identifier = identifier
        self.directory = directory
        self.externalDecoderDirectory = externalDecoderDirectory
        if let promptSuite {
            self.promptSuite = promptSuite
        } else {
            let detected = ImageModelDescriptor.detect(identifier: identifier)
            self.promptSuite = ImageFixedPromptSuite.canonical(for: detected.family)
        }
        self.thresholds = thresholds
        self.requireStrictTokenizers = requireStrictTokenizers
    }
}

public enum ImageBenchmarkRunner: Sendable {
    public typealias FeaturePairExtractor = @Sendable (_ prompt: String, _ imageData: Data) async throws -> (text: [Float], image: [Float])

    public static func run(
        _ options: ImageBenchmarkOptions,
        featureExtractor: FeaturePairExtractor? = nil
    ) async throws -> Image1024BenchmarkResult {
        guard let firstPrompt = options.promptSuite.prompts.first else {
            throw BasaltError.invalidRequestStructure(details: "image benchmark: prompt suite must not be empty")
        }
        let synthesizer = try await ImageSynthesizerLoader.load(
            identifier: options.identifier,
            directory: options.directory,
            externalDecoderDirectory: options.externalDecoderDirectory,
            requireStrictTokenizers: options.requireStrictTokenizers
        )
        defer {
            await withTaskCancellationShield {
                await synthesizer.unload()
            }
        }
        let loadAudit = try await verifyStrictLoad(
            synthesizer: synthesizer,
            directory: options.directory,
            requireStrictTokenizers: options.requireStrictTokenizers
        )
        let deterministic = try await verifyRectifiedFlowDeterminism(
            synthesizer: synthesizer,
            probePrompt: firstPrompt
        )
        let (performance, scores) = try await evaluateSuite(
            synthesizer: synthesizer,
            options: options,
            featureExtractor: featureExtractor
        )
        let auditSummary = Image1024BenchmarkResult.LoadAuditSummary(
            zeroRandomParameters: loadAudit.zeroRandomParameters,
            loadedParameterCount: loadAudit.loaded,
            modelParameterCount: loadAudit.total,
            trajectoryDeterministic: deterministic
        )
        return Image1024BenchmarkResult(
            modelIdentifier: synthesizer.modelIdentifier,
            architectureFamily: synthesizer.descriptor.family.rawValue,
            performance: performance,
            audit: auditSummary,
            promptScores: scores,
            thresholds: options.thresholds
        )
    }
}

extension ImageBenchmarkRunner {
    private struct StrictAuditStats {
        let loaded: Int
        let total: Int
        let zeroRandomParameters: Bool
    }

    private static func verifyStrictLoad(
        synthesizer: any ImageSynthesizer,
        directory: URL,
        requireStrictTokenizers: Bool
    ) async throws(BasaltError) -> StrictAuditStats {
        let report: ImageStrictLoadReport?
        let hasTokenizers: Bool
        if let s3 = synthesizer as? S3DiTSynthesizer {
            report = s3.strictLoadReport
            hasTokenizers = s3.hasLoadedTokenizer
        } else if let flux = synthesizer as? FluxKleinSynthesizer {
            report = flux.strictLoadReport
            hasTokenizers = flux.hasLoadedTokenizers
        } else if let flux3 = synthesizer as? Flux3KleinSynthesizer {
            report = flux3.strictLoadReport
            hasTokenizers = flux3.hasLoadedTokenizers
        } else if let ideogram46 = synthesizer as? Ideogram46Synthesizer {
            report = ideogram46.strictLoadReport
            hasTokenizers = ideogram46.hasLoadedTokenizers
        } else {
            report = nil
            hasTokenizers = false
        }
        guard let report else {
            throw .weightsCorrupted(
                path: directory.path,
                reason: "synthesizer did not produce a strict load report"
            )
        }
        guard report.zeroRandomParameters else {
            throw .weightsCorrupted(
                path: directory.path,
                reason: "incomplete strict load: \(report.loadedParameterCount)/\(report.modelParameterCount) parameters"
            )
        }
        if requireStrictTokenizers && !hasTokenizers {
            throw .weightsCorrupted(
                path: directory.path,
                reason: "strict checkpoint loaded without required tokenizer vocabularies"
            )
        }
        return StrictAuditStats(
            loaded: report.loadedParameterCount,
            total: report.modelParameterCount,
            zeroRandomParameters: report.zeroRandomParameters
        )
    }

    private static func verifyRectifiedFlowDeterminism(
        synthesizer: any ImageSynthesizer,
        probePrompt: ImageFixedPrompt
    ) async throws -> Bool {
        let probeW = max(64, min(probePrompt.width, 128))
        let probeH = max(64, min(probePrompt.height, 128))
        let probeSteps = max(2, min(probePrompt.steps, 4))
        guard verifyScheduleMonotonicity(family: synthesizer.descriptor.family, width: probeW, height: probeH, steps: probeSteps) else {
            return false
        }
        let cfg = ImageGenerationConfig(guidanceScale: probePrompt.guidanceScale, seed: probePrompt.seed)
        var req = try ImageGenerationRequest(
            model: synthesizer.modelIdentifier,
            prompt: probePrompt.prompt,
            dimensions: ImageDimensions(width: probeW, height: probeH),
            steps: probeSteps,
            outputFormat: .png,
            config: cfg
        )
        req.negativePrompt = probePrompt.negativePrompt
        let first = try await collectCompletedArtifact(synthesizer: synthesizer, request: req)
        let second = try await collectCompletedArtifact(synthesizer: synthesizer, request: req)
        guard first.imageData == second.imageData else { return false }
        let decoded = try ImagePNGCodec.decodePixels(first.imageData)
        return decoded.width == probeW && decoded.height == probeH && decoded.pixels.allSatisfy(\.isFinite)
    }

    private static func verifyScheduleMonotonicity(
        family: ImageArchitectureFamily,
        width: Int,
        height: Int,
        steps: Int
    ) -> Bool {
        let sigmas: [Float]
        switch family {
        case .fluxKlein, .flux3Klein, .fiboPerceiver:
            let seqLen = max(1, (height / 16) * (width / 16))
            sigmas = RectifiedFlowSchedule.fluxSigmas(steps: steps, imageSeqLen: seqLen)
        default:
            sigmas = RectifiedFlowSchedule.zImageSigmas(steps: steps, shift: 3.0)
        }
        guard sigmas.count == steps + 1, sigmas.first == 1.0, sigmas.last == 0.0 else {
            return false
        }
        for idx in 0 ..< (sigmas.count - 1) where !(sigmas[idx] > sigmas[idx + 1]) {
            return false
        }
        return true
    }
}

extension ImageBenchmarkRunner {
    private static func evaluateSuite(
        synthesizer: any ImageSynthesizer,
        options: ImageBenchmarkOptions,
        featureExtractor: FeaturePairExtractor?
    ) async throws -> (performance: Image1024BenchmarkResult.PerformanceMetrics, scores: [CLIPAlignmentScore]) {
        Memory.peakMemory = 0
        let clock = ContinuousClock()
        let started = clock.now
        var scores: [CLIPAlignmentScore] = []
        scores.reserveCapacity(options.promptSuite.prompts.count)
        for fixed in options.promptSuite.prompts {
            try Task.checkCancellation()
            let score = try await evaluateSinglePrompt(
                synthesizer: synthesizer,
                fixed: fixed,
                minThreshold: options.thresholds.minPerPromptCLIPScore,
                featureExtractor: featureExtractor
            )
            scores.append(score)
        }
        let elapsed = clock.now - started
        let totalSeconds = Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) / 1e18
        let secondsPerImage = totalSeconds / Double(max(1, options.promptSuite.prompts.count))
        let vmFootprint = Int(MachVMSampler().sample()?.physFootprintBytes ?? 0)
        let peakBytes = max(Memory.peakMemory, vmFootprint)
        let peakMemoryMB = Double(peakBytes) / (1024.0 * 1024.0)
        let ref = options.promptSuite.prompts[0]
        let perf = Image1024BenchmarkResult.PerformanceMetrics(
            width: ref.width,
            height: ref.height,
            steps: ref.steps,
            secondsPerImage: secondsPerImage,
            peakMemoryMB: peakMemoryMB
        )
        return (perf, scores)
    }

    private static func evaluateSinglePrompt(
        synthesizer: any ImageSynthesizer,
        fixed: ImageFixedPrompt,
        minThreshold: Double,
        featureExtractor: FeaturePairExtractor?
    ) async throws -> CLIPAlignmentScore {
        let cfg = ImageGenerationConfig(guidanceScale: fixed.guidanceScale, seed: fixed.seed)
        var req = try ImageGenerationRequest(
            model: synthesizer.modelIdentifier,
            prompt: fixed.prompt,
            dimensions: fixed.dimensions,
            steps: fixed.steps,
            outputFormat: .png,
            config: cfg
        )
        req.negativePrompt = fixed.negativePrompt
        let artifact = try await collectCompletedArtifact(synthesizer: synthesizer, request: req)
        let decoded = try ImagePNGCodec.decodePixels(artifact.imageData)
        guard decoded.width == fixed.width, decoded.height == fixed.height, decoded.pixels.allSatisfy(\.isFinite) else {
            throw BasaltError.modelProbeFailed(
                path: synthesizer.modelIdentifier,
                check: "image_decode",
                reason: "decoded image dimensions or pixels invalid for prompt '\(fixed.id)'"
            )
        }
        let (textFeatures, imageFeatures) = try await resolveFeatures(
            synthesizer: synthesizer,
            prompt: fixed.prompt,
            artifactData: artifact.imageData,
            decoded: decoded,
            extractor: featureExtractor
        )
        return ImageBenchmarkEvaluator.scoreAlignment(
            promptID: fixed.id,
            textFeatures: textFeatures,
            imageFeatures: imageFeatures,
            minThreshold: minThreshold
        )
    }

    private static func resolveFeatures(
        synthesizer: any ImageSynthesizer,
        prompt: String,
        artifactData: Data,
        decoded: DecodedImageBuffer,
        extractor: FeaturePairExtractor?
    ) async throws -> (text: [Float], image: [Float]) {
        if let extractor {
            return try await extractor(prompt, artifactData)
        }
        let textVec: [Float]
        if let s3 = synthesizer as? S3DiTSynthesizer {
            textVec = try await s3.debugEncodePrompt(prompt).pooled
        } else if let flux = synthesizer as? FluxKleinSynthesizer {
            textVec = try await flux.debugEncodePrompt(prompt).pooled
        } else if let ideogram46 = synthesizer as? Ideogram46Synthesizer {
            textVec = await ideogram46.debugEncodePrompt(prompt)
        } else {
            throw BasaltError.inferenceError("unsupported synthesizer for text feature extraction")
        }
        let imageVec = ImageBenchmarkEvaluator.projectImagePixelsToFeatureSpace(
            pixels: decoded.pixels,
            width: decoded.width,
            height: decoded.height,
            channels: decoded.channels,
            targetDim: textVec.count
        )
        return (textVec, imageVec)
    }

    private static func collectCompletedArtifact(
        synthesizer: any ImageSynthesizer,
        request: ImageGenerationRequest
    ) async throws -> ImageCompletedArtifact {
        var finalArtifact: ImageCompletedArtifact?
        for try await event in try await synthesizer.generate(request) {
            if case .completed(let artifact) = event {
                finalArtifact = artifact
            }
        }
        guard let finalArtifact, !finalArtifact.imageData.isEmpty else {
            throw BasaltError.modelProbeFailed(
                path: synthesizer.modelIdentifier,
                check: "image_synthesis",
                reason: "synthesizer did not emit a completed artifact"
            )
        }
        return finalArtifact
    }
}
