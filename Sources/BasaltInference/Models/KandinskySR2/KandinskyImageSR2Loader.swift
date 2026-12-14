import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

struct KandinskySR2DummyTokenizer: MLXLMCommon.Tokenizer {
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { nil }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        throw MLXLMCommon.TokenizerError.missingChatTemplate
    }
}

struct KandinskySR2InputProcessor: UserInputProcessor {
    func prepare(input: UserInput) throws -> LMInput {
        throw BasaltError.invalidRequestStructure(
            details: "kandinsky_image_sr_2 is a super-resolution model and does not generate chat tokens")
    }
}

package enum KandinskyImageSR2Loader {
    package static func loadContainer(from directory: URL) async throws -> ModelContainer? {
        guard isKandinskySR2Directory(directory) else { return nil }
        let config = try KandinskyImageSR2Configuration.load(from: directory)
        let (model, _) = try loadTransformer(directory: directory, config: config)
        let context = ModelContext(
            configuration: ModelConfiguration(directory: directory),
            model: model,
            processor: KandinskySR2InputProcessor(),
            tokenizer: KandinskySR2DummyTokenizer()
        )
        return ModelContainer(context: context)
    }

    package static func isKandinskySR2Directory(_ directory: URL) -> Bool {
        for candidate in [directory.appending(component: "config.json"), directory.appending(path: "transformer/config.json")] {
            guard ImageStrictWeightLoader.isRegularFile(candidate),
                  let data = try? Data(contentsOf: candidate.resolvingSymlinksInPath()),
                  let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                continue
            }
            let modelType = (json["model_type"] as? String)?.lowercased() ?? ""
            let className = (json["_class_name"] as? String)?.lowercased() ?? ""
            if KandinskyImageSR2Configuration.supportedModelTypes.contains(modelType)
                || className == "kandinskyimagesrbakedtransformer3dmodel" {
                return true
            }
        }
        return false
    }

    package static func loadTransformer(
        directory: URL,
        config: KandinskyImageSR2Configuration
    ) throws(BasaltError) -> (model: KandinskyImageSR2Model, report: ImageStrictLoadReport) {
        let model = KandinskyImageSR2Model(config)
        let weightDir = MediaDiTStrictLoader.resolveTransformerWeightDir(in: directory)
        let (rawTensors, sourcePath) = try MediaDiTStrictLoader.loadDirectoryTensors(in: weightDir, tag: "kandinsky_image_sr_2")
        let scaleKeys = Set(rawTensors.keys.filter { $0.hasSuffix(".scales") })
        try MediaDiTStrictLoader.installQuantizationIfPresent(in: [weightDir, directory], model: model, scaleKeys: scaleKeys)
        let sanitized = KandinskyImageSR2Checkpoint.sanitize(rawTensors, config: config)
        let expected = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try MediaDiTStrictLoader.applyStrictUpdate(expected: expected, sanitized: sanitized, into: model, path: sourcePath, tag: "kandinsky_image_sr_2")
        let report = ImageStrictLoadReport(
            checkpointKeyCount: rawTensors.count,
            modelParameterCount: expected.count,
            loadedParameterCount: sanitized.count,
            transposedConv2dCount: 0,
            componentPaths: [sourcePath]
        )
        return (model, report)
    }

    package static func loadVAEIfPresent(
        directory: URL,
        vaeDir: URL,
        into vae: DiffusionAutoencoderKL
    ) throws(BasaltError) -> ImageStrictLoadReport? {
        let rawTensors: [String: MLXArray]
        let sourcePath: String
        let requireVAEPrefix: Bool
        let quantDirs: [URL]
        if MediaDiTStrictLoader.hasCheckpointFiles(in: vaeDir) {
            (rawTensors, sourcePath) = try MediaDiTStrictLoader.loadDirectoryTensors(
                in: vaeDir,
                tag: "kandinsky_image_sr_2.vae"
            )
            requireVAEPrefix = false
            quantDirs = [vaeDir]
        } else if MediaDiTStrictLoader.hasCheckpointFiles(in: directory) {
            let loaded = try MediaDiTStrictLoader.loadDirectoryTensors(
                in: directory,
                tag: "kandinsky_image_sr_2.vae"
            )
            guard loaded.tensors.keys.contains(where: { $0.hasPrefix("vae.") }) else {
                return nil
            }
            (rawTensors, sourcePath) = loaded
            requireVAEPrefix = true
            quantDirs = [directory]
        } else {
            return nil
        }
        let scaleKeys = Set(rawTensors.keys.filter { $0.hasSuffix(".scales") && (!requireVAEPrefix || $0.hasPrefix("vae.")) })
        if !scaleKeys.isEmpty {
            try MediaDiTStrictLoader.installQuantizationIfPresent(in: quantDirs, model: vae, scaleKeys: scaleKeys)
        }
        let expected = Dictionary(uniqueKeysWithValues: vae.parameters().flattened())
        let (mapped, transposedCount) = try KandinskyImageSR2Checkpoint.sanitizeVAE(
            rawTensors,
            expected: expected,
            requireVAEPrefix: requireVAEPrefix,
            path: sourcePath
        )
        try MediaDiTStrictLoader.applyStrictUpdate(
            expected: expected,
            sanitized: mapped,
            into: vae,
            path: sourcePath,
            tag: "kandinsky_image_sr_2.vae"
        )
        return ImageStrictLoadReport(
            checkpointKeyCount: rawTensors.count,
            modelParameterCount: expected.count,
            loadedParameterCount: mapped.count,
            transposedConv2dCount: transposedCount,
            componentPaths: [sourcePath]
        )
    }
}

public actor KandinskyImageSR2Synthesizer: ImageSynthesizer {
    public nonisolated let modelIdentifier: String
    public nonisolated let descriptor: ImageModelDescriptor
    public nonisolated let configuration: KandinskyImageSR2Configuration
    package nonisolated let strictLoadReport: ImageStrictLoadReport?
    package nonisolated let vaeStrictLoadReport: ImageStrictLoadReport?
    private var model: KandinskyImageSR2Model?
    private var vae: DiffusionAutoencoderKL?

    public init(
        descriptor: ImageModelDescriptor = .kandinskyImageSR2(),
        configuration: KandinskyImageSR2Configuration = KandinskyImageSR2Configuration {
            $0.inVisualDim = 16
            $0.outVisualDim = 16
            $0.timeDim = 32
            $0.patchSize = [1, 2, 2]
            $0.modelDim = 48
            $0.ffDim = 96
            $0.numVisualBlocks = 2
            $0.axesDims = [4, 6, 6]
            $0.bakedLatentSize = 8
            $0.tileSize = 64
        }
    ) {
        self.modelIdentifier = descriptor.id
        self.descriptor = descriptor
        self.configuration = configuration
        self.strictLoadReport = nil
        self.vaeStrictLoadReport = nil
        let built = withRandomState(MLXRandom.RandomState(seed: 12592)) {
            (
                KandinskyImageSR2Model(configuration),
                DiffusionAutoencoderKL(DiffusionVAEConfig.tiny(latentChannels: configuration.inVisualDim, decoderChannels: 24))
            )
        }
        eval(built.0, built.1)
        self.model = built.0
        self.vae = built.1
    }

    public init(directory: URL, identifier: String) throws(BasaltError) {
        let cfg = try KandinskyImageSR2Configuration.load(from: directory)
        let (loadedModel, report) = try KandinskyImageSR2Loader.loadTransformer(directory: directory, config: cfg)
        let vaeDir = directory.appending(component: "vae")
        let vaeCfg = Self.resolveVAEConfig(in: vaeDir, modelConfig: cfg)
        let builtVAE = DiffusionAutoencoderKL(vaeCfg)
        let vaeReport = try KandinskyImageSR2Loader.loadVAEIfPresent(
            directory: directory,
            vaeDir: vaeDir,
            into: builtVAE
        )
        self.modelIdentifier = identifier
        self.descriptor = .kandinskyImageSR2(id: identifier)
        self.configuration = cfg
        self.strictLoadReport = report
        self.vaeStrictLoadReport = vaeReport
        self.model = loadedModel
        self.vae = builtVAE
    }

    public func unload() async {
        model = nil
        vae = nil
        Memory.clearCache()
    }

    public func upscalePixels(
        _ pixels: [Float],
        shape: [Int],
        scaleFactor: Int = 2,
        oneStepT: Float? = nil,
        creativity: Int? = nil
    ) throws(BasaltError) -> (pixels: [Float], shape: [Int]) {
        guard let model, let vae else { throw .modelNotLoaded }
        guard configuration.upscaleFactors.contains(scaleFactor) else {
            throw .invalidRequestStructure(details: "kandinsky_image_sr_2: unsupported upscale_factor \(scaleFactor)")
        }
        let raw = MLXArray(pixels, shape)
        let squeeze = raw.ndim == 3
        let nhwc = squeeze ? raw[.newAxis] : raw
        guard nhwc.ndim == 4, nhwc.dim(0) == 1, nhwc.dim(3) == 3 || nhwc.dim(3) == 4 else {
            throw .invalidRequestStructure(details: "kandinsky_image_sr_2: expected [H,W,C] or [1,H,W,C] with C in {3,4}")
        }
        let resolved = try model.resolveTimestep(upscaleFactor: scaleFactor, oneStepT: oneStepT, creativity: creativity)
        let rgbIn = nhwc[0..., 0..., 0..., ..<3]
        let upscaledRGB = try Self.runTiledSuperResolution(
            rgbIn,
            scaleFactor: scaleFactor,
            timestep: resolved.timestep,
            model: model,
            vae: vae,
            config: configuration
        )
        let output: MLXArray
        if nhwc.dim(3) == 4 {
            let alphaUp = SeedVR2TileBlender.upsampleBilinearNHWC(nhwc[0..., 0..., 0..., 3...], scaleFactor: scaleFactor)
            output = concatenated([upscaledRGB, alphaUp], axis: 3)
        } else {
            output = upscaledRGB
        }
        let finalOut = squeeze ? output[0] : output
        let f32 = finalOut.asType(.float32)
        eval(f32)
        return (f32.reshaped(-1).asArray(Float.self), f32.shape)
    }

    public func generate(_ request: ImageGenerationRequest) async throws -> AsyncThrowingStream<ImageGenerationEvent, any Error> {
        try request.validate()
        guard let firstRef = request.config.referenceImages.first else {
            throw BasaltError.invalidRequestStructure(details: "kandinsky_image_sr_2: requires at least one reference image")
        }
        let scale = request.config.upscaleFactor ?? 2
        let decoded = try ImagePNGCodec.decodePixels(firstRef)
        let ch = decoded.hasTransparency && request.outputFormat != .jpeg ? 4 : 3
        let raw = MLXArray(decoded.pixels, [1, decoded.height, decoded.width, 4])
        let input = ch == 4 ? raw : raw[0..., 0..., 0..., ..<3]
        let flat = input.asType(.float32).reshaped(-1).asArray(Float.self)
        let (outPixels, outShape) = try upscalePixels(flat, shape: input.shape, scaleFactor: scale)
        let outDims = ImageDimensions(width: outShape[2], height: outShape[1])
        let encoded = try ImagePNGCodec.encodePixels(
            outPixels,
            dimensions: outDims,
            channels: outShape[3],
            format: request.outputFormat,
            forceOpaque: request.outputFormat == .jpeg || !decoded.hasTransparency
        )
        var artifact = ImageCompletedArtifact(
            imageData: encoded.data,
            format: encoded.format,
            dimensions: outDims,
            hasAlpha: encoded.hasAlpha,
            seed: request.config.seed ?? 0,
            model: modelIdentifier
        )
        artifact.stepsExecuted = 1
        artifact.upscaledBy = scale
        artifact.licenseTier = descriptor.licenseTier
        return AsyncThrowingStream { continuation in
            continuation.yield(.completed(artifact))
            continuation.finish()
        }
    }
}

extension KandinskyImageSR2Synthesizer {
    private static func runTiledSuperResolution(
        _ rgbNHWC: MLXArray,
        scaleFactor: Int,
        timestep: Float,
        model: KandinskyImageSR2Model,
        vae: DiffusionAutoencoderKL,
        config: KandinskyImageSR2Configuration
    ) throws(BasaltError) -> MLXArray {
        let tileHR = max(16, config.tileSize)
        let tileLQ = max(8, tileHR / max(1, scaleFactor))
        let strideLQ = max(1, Int(Double(tileLQ) * (1.0 - config.overlap)))
        let (padded, origH, origW) = KandinskyImageSR2Tiler.padToMinTile(rgbNHWC, tile: tileLQ)
        let padH = padded.dim(1)
        let padW = padded.dim(2)
        let tops = KandinskyImageSR2Tiler.tilePositions(length: padH, tile: tileLQ, stride: strideLQ)
        let lefts = KandinskyImageSR2Tiler.tilePositions(length: padW, tile: tileLQ, stride: strideLQ)
        let outH = padH * scaleFactor
        let outW = padW * scaleFactor
        let accum = MLXArray.zeros([1, outH, outW, 3], dtype: .float32)
        let weights = MLXArray.zeros([1, outH, outW, 1], dtype: .float32)

        for (rIdx, top) in tops.enumerated() {
            for (cIdx, left) in lefts.enumerated() {
                let lqTile = padded[0..., top ..< (top + tileLQ), left ..< (left + tileLQ), 0...]
                let hrTile = SeedVR2TileBlender.upsampleBilinearNHWC(lqTile, scaleFactor: scaleFactor)
                let lqLatents = vae.encode(hrTile)
                let corrected = try model.superResolveLatents(lq: lqLatents, timestep: timestep)
                let predHR = vae.decode(corrected, includeAlpha: false)[0..., ..<tileHR, ..<tileHR, 0...].asType(.float32)
                let win = KandinskyImageSR2Tiler.boundaryAwareWindow(
                    height: tileHR,
                    width: tileHR,
                    edges: SeedVR2TileBlender.TileEdgeMask(
                        top: rIdx == 0,
                        bottom: rIdx == tops.count - 1,
                        left: cIdx == 0,
                        right: cIdx == lefts.count - 1
                    )
                )
                let topHR = top * scaleFactor
                let leftHR = left * scaleFactor
                accum[0..., topHR ..< (topHR + tileHR), leftHR ..< (leftHR + tileHR), 0...] += predHR * win
                weights[0..., topHR ..< (topHR + tileHR), leftHR ..< (leftHR + tileHR), 0...] += win
            }
        }
        let merged = accum / maximum(weights, MLXArray(Float(1e-6)))
        return clip(merged[0..., ..<(origH * scaleFactor), ..<(origW * scaleFactor), 0...], min: 0.0, max: 1.0)
    }

    private static func resolveVAEConfig(
        in vaeDir: URL,
        modelConfig: KandinskyImageSR2Configuration
    ) -> DiffusionVAEConfig {
        let cfgURL = vaeDir.appending(component: "config.json")
        if ImageStrictWeightLoader.isRegularFile(cfgURL),
           let data = try? Data(contentsOf: cfgURL.resolvingSymlinksInPath()),
           let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let blocks = json["block_out_channels"] as? [Int], blocks.count == 4 {
            var cfg = DiffusionVAEConfig(
                inChannels: json["in_channels"] as? Int ?? 3,
                outChannels: json["out_channels"] as? Int ?? 3,
                latentChannels: json["latent_channels"] as? Int ?? modelConfig.inVisualDim,
                blockOutChannels: blocks,
                layersPerBlock: json["layers_per_block"] as? Int ?? 2,
                normNumGroups: json["norm_num_groups"] as? Int ?? 32
            )
            cfg.scalingFactor = (json["scaling_factor"] as? Double).map(Float.init) ?? modelConfig.vaeScalingFactor
            cfg.shiftFactor = (json["shift_factor"] as? Double).map(Float.init) ?? modelConfig.vaeShiftFactor
            cfg.doubleZ = json["double_z"] as? Bool ?? true
            cfg.decoderLayersPerBlock = cfg.layersPerBlock + 1
            return cfg
        }
        var tiny = DiffusionVAEConfig.tiny(latentChannels: modelConfig.inVisualDim, decoderChannels: 24)
        tiny.scalingFactor = modelConfig.vaeScalingFactor
        tiny.shiftFactor = modelConfig.vaeShiftFactor
        return tiny
    }
}
