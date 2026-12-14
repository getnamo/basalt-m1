import BasaltCore
import Foundation
import MLX
import MLXNN

public actor Flux3KleinSynthesizer: ImageStepRunner {
    struct ActiveSession {
        let request: ImageGenerationRequest
        let scheduler: Flux3FlowMapScheduler
        let seed: UInt64
        let epoch: Int
        let wantsAlpha: Bool
        var state: MLXArray
        let latentHeight: Int
        let latentWidth: Int
        let imgIDs: MLXArray
        let condTokens: MLXArray
        let condIDsText: MLXArray
        let condVec: MLXArray
        let uncondTokens: MLXArray?
        let uncondIDsText: MLXArray?
        let refHiddenStates: MLXArray?
        let refIDs: MLXArray?
        let primaryRefImage: MLXArray?
        let pixelMask: MLXArray?
    }

    public nonisolated let modelIdentifier: String
    public nonisolated let descriptor: ImageModelDescriptor
    public nonisolated let configuration: Flux3KleinConfiguration
    package nonisolated let strictLoadReport: ImageStrictLoadReport?
    let tokenizer: DiffusionPromptTokenizer
    private let sharedTextEmbedder: (@Sendable (String) async throws -> [Float])?
    private var model: Flux3KleinModel?
    private var vae: DiffusionAutoencoderKL?
    private var sessions: [Int: ActiveSession] = [:]
    private var nextSessionID = 0
    private var epoch = 0

    package nonisolated var hasLoadedTokenizers: Bool {
        tokenizer.hasLoadedVocabulary
    }

    package init(
        descriptor: ImageModelDescriptor = .flux3Klein(),
        configuration: Flux3KleinConfiguration = Flux3KleinConfiguration {
            $0.inChannels = 64
            $0.condInChannels = 64
            $0.numLayers = 1
            $0.numSingleLayers = 2
            $0.attentionHeadDim = 16
            $0.numAttentionHeads = 4
            $0.jointAttentionDim = 64
            $0.timestepChannels = 16
            $0.axesDimsRope = [4, 4, 4, 4]
        },
        sharedTextEmbedder: (@Sendable (String) async throws -> [Float])? = nil,
        tokenizer: DiffusionPromptTokenizer? = nil
    ) {
        self.modelIdentifier = descriptor.id
        self.descriptor = descriptor
        self.configuration = configuration
        self.strictLoadReport = nil
        self.tokenizer = tokenizer ?? DiffusionPromptTokenizer(vocabSize: 320)
        self.sharedTextEmbedder = sharedTextEmbedder
        let latCh = max(4, configuration.inChannels / 4)
        let built = withRandomState(MLXRandom.RandomState(seed: 1259)) {
            (
                Flux3KleinModel(configuration),
                DiffusionAutoencoderKL(DiffusionVAEConfig.tiny(latentChannels: latCh, decoderChannels: 24))
            )
        }
        eval(built.0, built.1)
        self.model = built.0
        self.vae = built.1
    }

    public init(
        directory: URL,
        identifier: String,
        sharedTextEmbedder: (@Sendable (String) async throws -> [Float])? = nil,
        externalDecoderDirectory: URL? = nil,
        requireStrictTokenizers: Bool = false
    ) throws(BasaltError) {
        let cfg = try Flux3KleinConfiguration.load(from: directory)
        let (loadedModel, report) = try Flux3KleinLoader.loadTransformer(directory: directory, config: cfg)
        let vaeCfg = Self.resolveVAEConfig(directory: directory, externalDecoderDirectory: externalDecoderDirectory, modelConfig: cfg)
        let builtVAE = DiffusionAutoencoderKL(vaeCfg)
        if Self.hasVAEWeights(directory: directory, externalDecoderDirectory: externalDecoderDirectory) {
            _ = try ImageStrictWeightLoader.loadStrict(
                directory: externalDecoderDirectory ?? directory,
                into: builtVAE,
                vaeModule: builtVAE,
                externalDecoderDirectory: externalDecoderDirectory,
                family: "flux3_klein.vae"
            )
        }
        let tok: DiffusionPromptTokenizer
        if requireStrictTokenizers {
            tok = try DiffusionPromptTokenizer.loadStrict(
                in: directory,
                subdirectories: ["tokenizer", "text_encoder"],
                fallbackVocabSize: 320
            )
        } else {
            tok = DiffusionPromptTokenizer.load(
                in: directory,
                subdirectories: ["tokenizer", "text_encoder"],
                fallbackVocabSize: 320
            )
        }
        self.modelIdentifier = identifier
        self.descriptor = ImageModelDescriptor.detect(identifier: identifier)
        self.configuration = cfg
        self.strictLoadReport = report
        self.tokenizer = tok
        self.sharedTextEmbedder = sharedTextEmbedder
        self.model = loadedModel
        self.vae = builtVAE
    }

    public func unload() async {
        epoch &+= 1
        sessions.removeAll()
        model = nil
        vae = nil
        Memory.clearCache()
    }

    public func generate(_ request: ImageGenerationRequest) async throws -> AsyncThrowingStream<ImageGenerationEvent, any Error> {
        try request.validate()
        guard model != nil, vae != nil else { throw BasaltError.modelNotLoaded }
        let capturedEpoch = epoch
        let vectors = try await ImageRunnerCore.resolveOptionalSharedVectors(
            request: request,
            sharedEmbedder: sharedTextEmbedder
        )
        guard model != nil, vae != nil, epoch == capturedEpoch else { throw BasaltError.modelNotLoaded }
        return ImageRunnerCore.makeGenerationStream(
            runner: self,
            request: request,
            promptVectors: vectors,
            expectedEpoch: capturedEpoch
        )
    }

    package func predictVelocityOnce(_ request: Flux3ForwardRequest) throws(BasaltError) -> MLXArray {
        guard let model else { throw .modelNotLoaded }
        let vel = model.predictVelocity(request)
        eval(vel)
        return vel
    }
}

extension Flux3KleinSynthesizer {
    func beginCandidateSession(
        request: ImageGenerationRequest,
        promptVectors: PromptVectorPair,
        seed: UInt64,
        expectedEpoch: Int
    ) async throws(BasaltError) -> Int {
        guard model != nil, let vae, epoch == expectedEpoch else { throw .modelNotLoaded }
        let hLat = max(2, ((request.height / 8 + 1) / 2) * 2)
        let wLat = max(2, ((request.width / 8 + 1) / 2) * 2)
        let latCh = max(4, configuration.inChannels / 4)
        let rawNoise = MLXRandom.normal([1, hLat, wLat, latCh], dtype: .float32, key: MLXRandom.key(seed))
        let stateTokens = Flux3KleinModel.packLatents(rawNoise)
        let imgIDs = Flux3PosEmbed.buildImageIDs(height: hLat / 2, width: wLat / 2, streamIndex: 0)
        let (refHidden, refIDs, primaryRef, mask) = try encodeReferenceImages(request: request, vae: vae, targetH: hLat, targetW: wLat)
        let (condTokens, condIDsText, condVec) = encodeTextConditioning(
            prompt: request.effectivePrompt,
            sharedVector: promptVectors.hasSharedVector ? promptVectors.positive : nil
        )
        let uncond = request.negativePrompt.flatMap { neg -> (MLXArray, MLXArray)? in
            let trimmed = neg.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { return nil }
            let encoded = encodeTextConditioning(
                prompt: trimmed,
                sharedVector: promptVectors.hasSharedVector ? promptVectors.negative : nil
            )
            return (encoded.tokens, encoded.ids)
        }
        let scheduler = Flux3FlowMapScheduler(steps: request.steps, alpha: configuration.flowAlpha)
        eval(stateTokens, condTokens, condVec)
        nextSessionID += 1
        sessions[nextSessionID] = ActiveSession(
            request: request,
            scheduler: scheduler,
            seed: seed,
            epoch: expectedEpoch,
            wantsAlpha: ImageRunnerCore.wantsNativeAlpha(request: request, descriptor: descriptor),
            state: stateTokens,
            latentHeight: hLat,
            latentWidth: wLat,
            imgIDs: imgIDs,
            condTokens: condTokens,
            condIDsText: condIDsText,
            condVec: condVec,
            uncondTokens: uncond?.0,
            uncondIDsText: uncond?.1,
            refHiddenStates: refHidden,
            refIDs: refIDs,
            primaryRefImage: primaryRef,
            pixelMask: mask
        )
        return nextSessionID
    }

    func stepCandidateSession(_ sessionID: Int, step: Int, emitPreview: Bool) async throws(BasaltError) -> ImagePartialFrame? {
        guard let model, var session = sessions[sessionID], epoch == session.epoch else {
            throw .modelNotLoaded
        }
        let tCur = session.scheduler.timesteps[min(step, session.scheduler.timesteps.count - 1)]
        let tNext = session.scheduler.timesteps[min(step + 1, session.scheduler.timesteps.count - 1)]
        let tArr = MLXArray([tCur], [1])
        let targetArr: MLXArray? = configuration.flowMap ? MLXArray([tNext], [1]) : nil
        let vPos = model.predictVelocity(
            Flux3ForwardRequest(
                hiddenStates: session.state,
                imgIDs: session.imgIDs,
                encoderHiddenStates: session.condTokens,
                txtIDs: session.condIDsText,
                timestep: tArr,
                conditioning: .init(targetTimestep: targetArr, hiddenStates: session.refHiddenStates, ids: session.refIDs)
            )
        )
        let guidance = Float(max(0.0, session.request.config.guidanceScale))
        let velocity: MLXArray
        if !configuration.flowMap, let uTok = session.uncondTokens, let uIDs = session.uncondIDsText, guidance > 1.0 {
            let vNeg = model.predictVelocity(
                Flux3ForwardRequest(
                    hiddenStates: session.state,
                    imgIDs: session.imgIDs,
                    encoderHiddenStates: uTok,
                    txtIDs: uIDs,
                    timestep: tArr,
                    conditioning: .init(targetTimestep: nil, hiddenStates: session.refHiddenStates, ids: session.refIDs)
                )
            )
            velocity = (vNeg.asType(.float32) + guidance * (vPos.asType(.float32) - vNeg.asType(.float32)))
        } else {
            velocity = vPos
        }
        let nextTokens = session.scheduler.step(latents: session.state, velocity: velocity, stepIndex: step)
        eval(nextTokens)
        session.state = nextTokens
        sessions[sessionID] = session
        guard emitPreview else { return nil }
        let grid = Flux3KleinModel.unpackLatents(nextTokens, height: session.latentHeight, width: session.latentWidth)
        return try TinyAutoencoderPreview.makePartialFrame(
            state: grid, step: step, request: session.request, isLatent: true, includeAlpha: session.wantsAlpha
        )
    }

    func finalizeCandidateSession(_ sessionID: Int) async throws(BasaltError) -> CandidateOutcome {
        guard let vae, let session = sessions[sessionID], epoch == session.epoch else {
            throw .modelNotLoaded
        }
        let latentGrid = Flux3KleinModel.unpackLatents(session.state, height: session.latentHeight, width: session.latentWidth)
        let rawDecoded = vae.decode(latentGrid, includeAlpha: session.wantsAlpha)
        let decoded = rawDecoded[0..., ..<session.request.height, ..<session.request.width, 0...]
        let composited = ImageRunnerCore.compositeMaskedPixels(
            generated: decoded,
            reference: session.primaryRefImage,
            mask: session.pixelMask,
            includeAlpha: session.wantsAlpha
        )
        eval(composited)
        let pixels = composited[0].asType(.float32).asArray(Float.self)
        let channels = composited.dim(3)
        let dims = ImageDimensions(width: session.request.width, height: session.request.height)
        let encoded = try ImagePNGCodec.encodePixels(
            pixels,
            dimensions: dims,
            channels: channels,
            format: session.request.outputFormat,
            forceOpaque: !session.wantsAlpha
        )
        let score = ImageRunnerCore.scoreConditionedPixels(
            pixels: pixels,
            dimensions: dims,
            channels: channels,
            condVec: session.condVec
        )
        var outcome = CandidateOutcome(
            encoded: encoded,
            seed: session.seed,
            stepsExecuted: session.request.steps,
            teacacheSkippedSteps: 0,
            alignmentScore: score
        )
        outcome.dimensions = dims
        outcome.referenceKVReused = false
        return outcome
    }

    func releaseCandidateSession(_ sessionID: Int) async {
        sessions.removeValue(forKey: sessionID)
    }
}

extension Flux3KleinSynthesizer {
    private func encodeReferenceImages(
        request: ImageGenerationRequest,
        vae: DiffusionAutoencoderKL,
        targetH: Int,
        targetW: Int
    ) throws(BasaltError) -> (tokens: MLXArray?, ids: MLXArray?, primary: MLXArray?, mask: MLXArray?) {
        guard !request.config.referenceImages.isEmpty else {
            let mask = try request.config.maskImage != nil ? ImageRunnerCore.decodeReferencesAndMask(request: request).mask : nil
            return (nil, nil, nil, mask)
        }
        let (refs, mask) = try ImageRunnerCore.decodeReferencesAndMask(request: request)
        var condTokenList: [MLXArray] = []
        var condIDList: [MLXArray] = []
        for (idx, refImg) in refs.enumerated() {
            let encoded = vae.encode(refImg)
            let aligned = encoded[0..., ..<targetH, ..<targetW, 0...]
            let packed = Flux3KleinModel.packLatents(aligned)
            let ids = Flux3PosEmbed.buildImageIDs(height: targetH / 2, width: targetW / 2, streamIndex: Int32(10 + idx))
            condTokenList.append(packed)
            condIDList.append(ids)
        }
        return (
            concatenated(condTokenList, axis: 1),
            concatenated(condIDList, axis: 0),
            refs.first,
            mask
        )
    }

    private func encodeTextConditioning(
        prompt: String,
        sharedVector: [Float]?
    ) -> (tokens: MLXArray, ids: MLXArray, vec: MLXArray) {
        let tokenized = tokenizer.encode(prompt, maxLength: 64)
        let seqLen = max(1, tokenized.ids.count)
        let jointDim = configuration.jointAttentionDim
        let raw = sharedVector ?? FourierTextEmbedder.embed(prompt, dimension: 256)
        let vecArr = MLXArray(FourierTextEmbedder.projectAndNormalize(raw, to: min(256, jointDim))).reshaped(1, -1)
        var tokData = [Float](repeating: 0, count: seqLen * jointDim)
        let idHash = tokenized.ids.reduce(0) { ($0 &* 31) &+ Int($1) }
        for row in 0 ..< seqLen {
            let tokSeed = Float((Int(tokenized.ids[row]) + idHash + row) % 97) / 97.0
            let maskWeight = row < tokenized.attentionMask.count ? tokenized.attentionMask[row] : 1.0
            for col in 0 ..< jointDim {
                let srcVal = raw[col % max(1, raw.count)]
                tokData[row * jointDim + col] = (srcVal + tokSeed * 0.05) * maskWeight
            }
        }
        let tokens = MLXArray(tokData, [1, seqLen, jointDim])
        let ids = Flux3PosEmbed.buildTextIDs(length: seqLen)
        return (tokens, ids, vecArr)
    }

    private static func hasVAEWeights(directory: URL, externalDecoderDirectory: URL?) -> Bool {
        let candidates = [
            externalDecoderDirectory?.appending(component: "vae"),
            externalDecoderDirectory,
            directory.appending(component: "vae"),
        ].compactMap { $0 }
        return candidates.contains { dir in
            !MediaDiTStrictLoader.safetensorsFiles(in: dir).isEmpty
        }
    }

    private static func resolveVAEConfig(
        directory: URL,
        externalDecoderDirectory: URL?,
        modelConfig: Flux3KleinConfiguration
    ) -> DiffusionVAEConfig {
        let latCh = max(4, modelConfig.inChannels / 4)
        let candidates = [
            externalDecoderDirectory?.appending(component: "config.json"),
            externalDecoderDirectory?.appending(path: "vae/config.json"),
            directory.appending(path: "vae/config.json"),
        ].compactMap { $0 }
        for cfgURL in candidates where ImageStrictWeightLoader.isRegularFile(cfgURL) {
            guard let data = try? Data(contentsOf: cfgURL.resolvingSymlinksInPath()),
                  let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let blocks = json["block_out_channels"] as? [Int], blocks.count == 4 else {
                continue
            }
            return DiffusionVAEConfig(
                inChannels: json["in_channels"] as? Int ?? 3,
                outChannels: json["out_channels"] as? Int ?? 3,
                latentChannels: json["latent_channels"] as? Int ?? latCh,
                blockOutChannels: blocks,
                layersPerBlock: json["layers_per_block"] as? Int ?? 1,
                normNumGroups: json["norm_num_groups"] as? Int ?? 32
            )
        }
        return DiffusionVAEConfig.tiny(latentChannels: latCh, decoderChannels: 24)
    }
}
