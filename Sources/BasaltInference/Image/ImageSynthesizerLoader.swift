import Foundation
import BasaltCore

public enum ImageSynthesizerLoader {
    private struct LoadContext {
        let identifier: String
        let directory: URL
        let sharedTextEmbedder: (@Sendable (String) async throws -> [Float])?
        let externalDecoderDirectory: URL?
        let requireStrictTokenizers: Bool
    }

    public static func load(
        identifier: String,
        directory: URL,
        sharedTextEmbedder: (@Sendable (String) async throws -> [Float])? = nil,
        externalDecoderDirectory: URL? = nil,
        requireStrictTokenizers: Bool = false
    ) async throws -> any ImageSynthesizer {
        try Task.checkCancellation()
        let (descriptor, _) = try ImageRunnerCore.parseDirectoryConfig(
            directory: directory,
            identifier: identifier,
            externalDecoderDirectory: externalDecoderDirectory
        )
        let ctx = LoadContext(
            identifier: identifier,
            directory: directory,
            sharedTextEmbedder: sharedTextEmbedder,
            externalDecoderDirectory: externalDecoderDirectory,
            requireStrictTokenizers: requireStrictTokenizers
        )
        let synthesizer = try makeSynthesizer(family: descriptor.family, context: ctx)
        if let ideogram = synthesizer as? Ideogram46Synthesizer {
            await ideogram.warmUpstreamTokenizerIfPresent()
        }
        return synthesizer
    }

    private static func makeSynthesizer(
        family: ImageArchitectureFamily,
        context ctx: LoadContext
    ) throws -> any ImageSynthesizer {
        switch family {
        case .flux3Klein where Flux3KleinLoader.isRealFlux3Directory(ctx.directory):
            return try Flux3KleinSynthesizer(
                directory: ctx.directory, identifier: ctx.identifier,
                sharedTextEmbedder: ctx.sharedTextEmbedder, externalDecoderDirectory: ctx.externalDecoderDirectory,
                requireStrictTokenizers: ctx.requireStrictTokenizers
            )
        case .fluxKlein, .flux3Klein, .fiboPerceiver:
            return try FluxKleinSynthesizer(
                directory: ctx.directory, identifier: ctx.identifier,
                sharedTextEmbedder: ctx.sharedTextEmbedder, externalDecoderDirectory: ctx.externalDecoderDirectory,
                requireStrictTokenizers: ctx.requireStrictTokenizers
            )
        case .s3DiT, .step1XReasonEdit:
            return try S3DiTSynthesizer(
                directory: ctx.directory, identifier: ctx.identifier,
                sharedTextEmbedder: ctx.sharedTextEmbedder, externalDecoderDirectory: ctx.externalDecoderDirectory,
                requireStrictTokenizers: ctx.requireStrictTokenizers
            )
        case .ideogram46:
            return try Ideogram46Synthesizer(
                directory: ctx.directory, identifier: ctx.identifier,
                sharedTextEmbedder: ctx.sharedTextEmbedder, externalDecoderDirectory: ctx.externalDecoderDirectory,
                requireStrictTokenizers: ctx.requireStrictTokenizers
            )
        case .pixelDiT, .linearSana, .ternaryBitNet, .unifiedMoT, .audioToImage:
            return try PixelDiTSynthesizer(
                directory: ctx.directory, identifier: ctx.identifier,
                sharedTextEmbedder: ctx.sharedTextEmbedder, externalDecoderDirectory: ctx.externalDecoderDirectory
            )
        case .seedVR2Upscaler:
            return try SeedVR2OneStepUpscaler(directory: ctx.directory, identifier: ctx.identifier)
        case .kandinskyImageSR2:
            return try KandinskyImageSR2Synthesizer(directory: ctx.directory, identifier: ctx.identifier)
        }
    }

    public static func inspect(
        identifier: String,
        directory: URL
    ) throws(BasaltError) -> ImageModelDescriptor {
        let (descriptor, _) = try ImageRunnerCore.parseDirectoryConfig(
            directory: directory,
            identifier: identifier
        )
        return descriptor
    }

    @discardableResult
    public static func probeImageSynthesizer(
        _ synthesizer: any ImageSynthesizer
    ) async throws(BasaltError) -> ImageCompletedArtifact {
        var cfg = ImageGenerationConfig(guidanceScale: 2.0, seed: 42)
        cfg.previewEverySteps = 0
        if synthesizer.descriptor.family == .seedVR2Upscaler || synthesizer.descriptor.family == .kandinskyImageSR2 {
            let pixels = [Float](repeating: 0.5, count: 16 * 16 * 3)
            let encoded = try ImagePNGCodec.encodePixels(pixels, dimensions: ImageDimensions(width: 16, height: 16), channels: 3)
            cfg.referenceImages = [encoded.data]
        }
        let request = try ImageGenerationRequest(
            model: synthesizer.modelIdentifier,
            prompt: "Basalt native MLX image probe",
            dimensions: ImageDimensions(width: 64, height: 64),
            steps: 2,
            outputFormat: .png,
            config: cfg
        )
        do {
            let stream = try await synthesizer.generate(request)
            var finalArtifact: ImageCompletedArtifact?
            for try await event in stream {
                if case .completed(let artifact) = event {
                    finalArtifact = artifact
                }
            }
            guard let finalArtifact, !finalArtifact.imageData.isEmpty else {
                throw BasaltError.modelProbeFailed(
                    path: synthesizer.modelIdentifier,
                    check: "image_synthesis",
                    reason: "synthesizer did not emit a non-empty completed artifact"
                )
            }
            return finalArtifact
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .modelProbeFailed(
                path: synthesizer.modelIdentifier,
                check: "image_synthesis",
                reason: error.localizedDescription
            )
        }
    }
}
