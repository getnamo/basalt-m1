import BasaltCore
import Foundation
import MLX
import MLXNN
import Tokenizers

public actor Ideogram46Synthesizer: ImageStepRunner {
    struct ActiveSession {
        let request: ImageGenerationRequest
        let sigmas: [Float]
        let seed: UInt64
        let epoch: Int
        let wantsAlpha: Bool
        var state: MLXArray
        let latentHeight: Int
        let latentWidth: Int
        let textFeatures: MLXArray
        let textHidden: MLXArray
        let uncondFeatures: MLXArray?
        let uncondHidden: MLXArray?
        let condVec: MLXArray
        let refTokens: MLXArray?
        let refGrids: [(height: Int, width: Int)]
        let primaryRefImage: MLXArray?
        let pixelMask: MLXArray?
    }

    public nonisolated let modelIdentifier: String
    public nonisolated let descriptor: ImageModelDescriptor
    public nonisolated let configuration: Ideogram46Configuration
    package nonisolated let strictLoadReport: ImageStrictLoadReport?
    let tokenizer: DiffusionPromptTokenizer
    private let tokenizerDirectory: URL?
    private var upstreamTokenizer: (any Tokenizers.Tokenizer)?
    private let sharedTextEmbedder: (@Sendable (String) async throws -> [Float])?
    private var model: Ideogram46Model?
    private var textEncoder: Ideogram46Qwen3TextEncoder?
    private var vae: DiffusionAutoencoderKL?
    private var vaeLatentNorm: Ideogram46VAELatentNorm?
    private var sessions: [Int: ActiveSession] = [:]
    private var nextSessionID = 0
    private var epoch = 0

    package nonisolated var hasLoadedTokenizers: Bool {
        tokenizer.hasLoadedVocabulary || hasTokenizerJSON(in: tokenizerDirectory)
    }

    package var hasLoadedTextEncoder: Bool {
        textEncoder != nil
    }

    package init(
        descriptor: ImageModelDescriptor = .ideogram46Dev(),
        configuration: Ideogram46Configuration = Ideogram46Configuration {
            $0.numLayers = 2
            $0.numAttentionHeads = 4
            $0.attentionHeadDim = 16
            $0.intermediateSize = 128
            $0.inChannels = 16
            $0.outChannels = 16
            $0.refInChannels = 64
            $0.adalnDim = 32
            $0.llmFeaturesDim = 64
            $0.mropeSection = [4, 2, 2]
        },
        sharedTextEmbedder: (@Sendable (String) async throws -> [Float])? = nil,
        tokenizer: DiffusionPromptTokenizer? = nil
    ) {
        self.modelIdentifier = descriptor.id
        self.descriptor = descriptor
        self.configuration = configuration
        self.strictLoadReport = nil
        self.tokenizer = tokenizer ?? DiffusionPromptTokenizer(vocabSize: 320)
        self.tokenizerDirectory = nil
        self.upstreamTokenizer = nil
        self.sharedTextEmbedder = sharedTextEmbedder
        let patchArea = max(1, configuration.patchSize * configuration.patchSize)
        let latCh = max(4, configuration.inChannels / patchArea)
        let built = withRandomState(MLXRandom.RandomState(seed: 12541)) {
            (
                Ideogram46Model(configuration),
                DiffusionAutoencoderKL(DiffusionVAEConfig.tiny(latentChannels: latCh, decoderChannels: 24))
            )
        }
        eval(built.0, built.1)
        self.model = built.0
        self.textEncoder = nil
        self.vae = built.1
        self.vaeLatentNorm = nil
    }

    public init(
        directory: URL,
        identifier: String,
        sharedTextEmbedder: (@Sendable (String) async throws -> [Float])? = nil,
        externalDecoderDirectory: URL? = nil,
        requireStrictTokenizers: Bool = false
    ) throws(BasaltError) {
        let cfg = try Ideogram46Configuration.load(from: directory)
        let (loadedModel, report) = try Ideogram46Loader.loadTransformer(directory: directory, config: cfg)
        let loadedTextEncoder = try Ideogram46TextEncoderLoader.loadIfPresent(in: directory)
        let (builtVAE, loadedNorm) = try Ideogram46VAELoader.loadVAEIfPresent(
            directory: directory,
            externalDecoderDirectory: externalDecoderDirectory,
            modelConfig: cfg
        )
        let tok: DiffusionPromptTokenizer
        if requireStrictTokenizers {
            tok = try DiffusionPromptTokenizer.loadStrict(
                in: directory,
                subdirectories: ["tokenizer", "text_encoder"],
                fallbackVocabSize: 151_936
            )
        } else {
            tok = DiffusionPromptTokenizer.load(
                in: directory,
                subdirectories: ["tokenizer", "text_encoder"],
                fallbackVocabSize: 151_936
            )
        }
        self.modelIdentifier = identifier
        self.descriptor = ImageModelDescriptor.detect(identifier: identifier)
        self.configuration = cfg
        self.strictLoadReport = report
        self.tokenizer = tok
        self.tokenizerDirectory = Self.resolveTokenizerDirectory(in: directory)
        self.upstreamTokenizer = nil
        self.sharedTextEmbedder = sharedTextEmbedder
        self.model = loadedModel
        self.textEncoder = loadedTextEncoder
        self.vae = builtVAE
        self.vaeLatentNorm = loadedNorm
    }

    package func warmUpstreamTokenizerIfPresent() async {
        guard upstreamTokenizer == nil, let tokDir = tokenizerDirectory else { return }
        if let loaded = try? await MLXInferenceEngine.upstreamTokenizer(at: tokDir) {
            upstreamTokenizer = loaded
        }
    }

    public func unload() async {
        epoch &+= 1
        sessions.removeAll()
        model = nil
        textEncoder = nil
        vae = nil
        vaeLatentNorm = nil
        upstreamTokenizer = nil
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

    package func predictVelocityOnce(_ request: Ideogram46ForwardRequest) throws(BasaltError) -> MLXArray {
        guard let model else { throw .modelNotLoaded }
        let vel = model.predictVelocity(request)
        eval(vel)
        return vel
    }

    package func debugEncodePrompt(_ prompt: String) -> [Float] {
        encodeTextConditioning(prompt: prompt, hasReferences: false, sharedVector: nil).pooled
    }

    private nonisolated func hasTokenizerJSON(in dir: URL?) -> Bool {
        guard let dir else { return false }
        return ImageStrictWeightLoader.isRegularFile(dir.appending(component: "tokenizer.json"))
    }
}

extension Ideogram46Synthesizer {
    func beginCandidateSession(
        request: ImageGenerationRequest,
        promptVectors: PromptVectorPair,
        seed: UInt64,
        expectedEpoch: Int
    ) async throws(BasaltError) -> Int {
        await warmUpstreamTokenizerIfPresent()
        guard let model, let vae, epoch == expectedEpoch else { throw .modelNotLoaded }
        let p = max(1, configuration.patchSize)
        let hLat = max(p, ((request.height / 8 + p - 1) / p) * p)
        let wLat = max(p, ((request.width / 8 + p - 1) / p) * p)
        let latCh = max(4, configuration.inChannels / (p * p))
        let rawNoise = MLXRandom.normal([1, hLat, wLat, latCh], dtype: .float32, key: MLXRandom.key(seed))
        let stateTokens = Ideogram46Model.packLatents(rawNoise, patchSize: p)
        let refResult = try encodeReferenceImages(request: request, vae: vae, targetH: hLat, targetW: wLat)
        let hasRefs = refResult.tokens != nil
        let cond = encodeTextConditioning(
            prompt: request.effectivePrompt,
            hasReferences: hasRefs,
            sharedVector: promptVectors.hasSharedVector ? promptVectors.positive : nil
        )
        let textHidden = model.projectTextConditioning(cond.tokens)
        let uncondPair = encodeNegativeConditioning(
            request: request,
            hasReferences: hasRefs,
            promptVectors: promptVectors,
            model: model
        )
        let sigmas = Ideogram46Schedule.sigmas(steps: request.steps, height: request.height, width: request.width)
        eval(stateTokens, textHidden, cond.vec)
        if let uHidden = uncondPair.hidden { eval(uHidden) }
        Memory.clearCache()
        nextSessionID += 1
        sessions[nextSessionID] = ActiveSession(
            request: request,
            sigmas: sigmas,
            seed: seed,
            epoch: expectedEpoch,
            wantsAlpha: ImageRunnerCore.wantsNativeAlpha(request: request, descriptor: descriptor),
            state: stateTokens,
            latentHeight: hLat,
            latentWidth: wLat,
            textFeatures: cond.tokens,
            textHidden: textHidden,
            uncondFeatures: uncondPair.tokens,
            uncondHidden: uncondPair.hidden,
            condVec: cond.vec,
            refTokens: refResult.tokens,
            refGrids: refResult.grids,
            primaryRefImage: refResult.primary,
            pixelMask: refResult.mask
        )
        return nextSessionID
    }

    func stepCandidateSession(_ sessionID: Int, step: Int, emitPreview: Bool) async throws(BasaltError) -> ImagePartialFrame? {
        guard let model, var session = sessions[sessionID], epoch == session.epoch else {
            throw .modelNotLoaded
        }
        let p = max(1, configuration.patchSize)
        let gridH = max(1, session.latentHeight / p)
        let gridW = max(1, session.latentWidth / p)
        let tCur = session.sigmas[min(step, session.sigmas.count - 1)]
        let tNext = session.sigmas[min(step + 1, session.sigmas.count - 1)]
        let dt = tNext - tCur
        let tArr = MLXArray([tCur], [1])
        let vPos = model.predictVelocity(
            Ideogram46ForwardRequest(
                hiddenStates: session.state,
                textFeatures: session.textFeatures,
                timestep: tArr,
                referenceLatents: session.refTokens,
                gridHeight: gridH,
                gridWidth: gridW
            ).withConditioning(
                precomputedTextHidden: session.textHidden,
                referenceGrids: session.refGrids
            )
        )
        let guidance = Float(max(0.0, session.request.config.guidanceScale))
        let velocity: MLXArray
        if let uTok = session.uncondFeatures, let uHidden = session.uncondHidden, guidance > 1.0 {
            let vNeg = model.predictVelocity(
                Ideogram46ForwardRequest(
                    hiddenStates: session.state,
                    textFeatures: uTok,
                    timestep: tArr,
                    referenceLatents: session.refTokens,
                    gridHeight: gridH,
                    gridWidth: gridW
                ).withConditioning(
                    precomputedTextHidden: uHidden,
                    referenceGrids: session.refGrids
                )
            )
            velocity = vNeg.asType(.float32) + guidance * (vPos.asType(.float32) - vNeg.asType(.float32))
        } else {
            velocity = vPos.asType(.float32)
        }
        let nextTokens = (session.state.asType(.float32) + dt * velocity).asType(session.state.dtype)
        eval(nextTokens)
        session.state = nextTokens
        sessions[sessionID] = session
        guard emitPreview else { return nil }
        let grid = Ideogram46Model.unpackLatents(denormalizePackedLatents(nextTokens), height: session.latentHeight, width: session.latentWidth, patchSize: p)
        return try TinyAutoencoderPreview.makePartialFrame(
            state: grid, step: step, request: session.request, isLatent: true, includeAlpha: session.wantsAlpha
        )
    }
}

extension Ideogram46Synthesizer {
    func finalizeCandidateSession(_ sessionID: Int) async throws(BasaltError) -> CandidateOutcome {
        guard let vae, let session = sessions[sessionID], epoch == session.epoch else {
            throw .modelNotLoaded
        }
        let p = max(1, configuration.patchSize)
        let denorm = denormalizePackedLatents(session.state)
        let latentGrid = Ideogram46Model.unpackLatents(
            denorm, height: session.latentHeight, width: session.latentWidth, patchSize: p
        )
        let rawDecoded = vae.decode(latentGrid, includeAlpha: session.wantsAlpha, tileLatentSize: Int.max)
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

extension Ideogram46Synthesizer {
    private struct EncodedReferences {
        let tokens: MLXArray?
        let grids: [(height: Int, width: Int)]
        let primary: MLXArray?
        let mask: MLXArray?
    }

    private func encodeReferenceImages(
        request: ImageGenerationRequest,
        vae: DiffusionAutoencoderKL,
        targetH: Int,
        targetW: Int
    ) throws(BasaltError) -> EncodedReferences {
        guard let model else { throw .modelNotLoaded }
        guard !request.config.referenceImages.isEmpty else {
            let mask = try request.config.maskImage != nil ? ImageRunnerCore.decodeReferencesAndMask(request: request).mask : nil
            return EncodedReferences(tokens: nil, grids: [], primary: nil, mask: mask)
        }
        let (refs, mask) = try ImageRunnerCore.decodeReferencesAndMask(request: request)
        let p = max(1, configuration.patchSize)
        let latCh = max(4, configuration.inChannels / (p * p))
        let refPatch = max(1, Int(Double(max(1, configuration.refInChannels / max(1, latCh))).squareRoot()))
        var refTokenList: [MLXArray] = []
        var refGrids: [(height: Int, width: Int)] = []
        for refImg in refs {
            let encoded = vae.encode(refImg)
            let snapH = max(refPatch, (min(encoded.dim(1), targetH) / refPatch) * refPatch)
            let snapW = max(refPatch, (min(encoded.dim(2), targetW) / refPatch) * refPatch)
            var aligned = encoded[0..., ..<snapH, ..<snapW, 0...]
            if let norm = vaeLatentNorm, snapH.isMultiple(of: p), snapW.isMultiple(of: p) {
                let packed2 = Ideogram46Model.packLatents(aligned, patchSize: p)
                let normalized = (packed2.asType(.float32) - norm.mean) / norm.std
                aligned = Ideogram46Model.unpackLatents(normalized, height: snapH, width: snapW, patchSize: p)
            }
            let packed = Ideogram46Model.packLatents(aligned, patchSize: refPatch)
            refTokenList.append(model.adaptReferenceTokens(packed))
            refGrids.append((snapH / refPatch, snapW / refPatch))
        }
        return EncodedReferences(
            tokens: concatenated(refTokenList, axis: 1),
            grids: refGrids,
            primary: refs.first,
            mask: mask
        )
    }

    private func encodeNegativeConditioning(
        request: ImageGenerationRequest,
        hasReferences: Bool,
        promptVectors: PromptVectorPair,
        model: Ideogram46Model
    ) -> (tokens: MLXArray?, hidden: MLXArray?) {
        guard let neg = request.negativePrompt else { return (nil, nil) }
        let trimmed = neg.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return (nil, nil) }
        let cond = encodeTextConditioning(
            prompt: trimmed,
            hasReferences: hasReferences,
            sharedVector: promptVectors.hasSharedVector ? promptVectors.negative : nil
        )
        return (cond.tokens, model.projectTextConditioning(cond.tokens))
    }

    private func encodeTextConditioning(
        prompt: String,
        hasReferences: Bool,
        sharedVector: [Float]?
    ) -> (tokens: MLXArray, vec: MLXArray, pooled: [Float]) {
        if let textEncoder {
            let formatted = Ideogram46TextEncoderLoader.formatChatMLPrompt(prompt, hasReferences: hasReferences)
            let tokenIDs = encodePromptTokenIDs(formatted)
            let (features, pooled) = textEncoder.extractInterleavedFeatures(
                tokenIDs: tokenIDs,
                expectedFeatureDim: configuration.llmFeaturesDim
            )
            return (features, MLXArray(pooled).reshaped(1, -1), pooled)
        }
        return encodeFallbackTextConditioning(prompt: prompt, sharedVector: sharedVector)
    }

    private func encodePromptTokenIDs(_ formattedPrompt: String) -> [Int32] {
        if let upstreamTokenizer {
            let raw = upstreamTokenizer.encode(text: formattedPrompt, addSpecialTokens: false)
            let capped = raw.prefix(2048).map(Int32.init)
            if !capped.isEmpty { return Array(capped) }
        }
        let tokenized = tokenizer.encode(formattedPrompt, maxLength: 512)
        var active: [Int32] = []
        active.reserveCapacity(tokenized.ids.count)
        for idx in tokenized.ids.indices {
            if idx < tokenized.attentionMask.count && tokenized.attentionMask[idx] <= 0 { continue }
            active.append(tokenized.ids[idx])
        }
        return active.isEmpty ? [Int32(0)] : active
    }

    private func encodeFallbackTextConditioning(
        prompt: String,
        sharedVector: [Float]?
    ) -> (tokens: MLXArray, vec: MLXArray, pooled: [Float]) {
        let tokenized = tokenizer.encode(prompt, maxLength: 64)
        let seqLen = max(1, tokenized.ids.count)
        let featDim = configuration.llmFeaturesDim
        let raw = sharedVector ?? FourierTextEmbedder.embed(prompt, dimension: 256)
        let pooled = FourierTextEmbedder.projectAndNormalize(raw, to: min(256, featDim))
        let vecArr = MLXArray(pooled).reshaped(1, -1)
        var tokData = [Float](repeating: 0, count: seqLen * featDim)
        let idHash = tokenized.ids.reduce(0) { ($0 &* 31) &+ Int($1) }
        for row in 0 ..< seqLen {
            let tokSeed = Float((Int(tokenized.ids[row]) + idHash + row) % 97) / 97.0
            let maskWeight = row < tokenized.attentionMask.count ? tokenized.attentionMask[row] : 1.0
            for col in 0 ..< featDim {
                let srcVal = raw[col % max(1, raw.count)]
                tokData[row * featDim + col] = (srcVal + tokSeed * 0.05) * maskWeight
            }
        }
        return (MLXArray(tokData, [1, seqLen, featDim]), vecArr, pooled)
    }

    private func denormalizePackedLatents(_ tokens: MLXArray) -> MLXArray {
        guard let norm = vaeLatentNorm else { return tokens }
        return tokens.asType(.float32) * norm.std + norm.mean
    }
}

extension Ideogram46Synthesizer {
    private static func resolveTokenizerDirectory(in directory: URL) -> URL? {
        for sub in ["tokenizer", "text_encoder"] {
            let candidate = directory.appending(component: sub)
            if ImageStrictWeightLoader.isRegularFile(candidate.appending(component: "tokenizer.json")) {
                return candidate
            }
        }
        if ImageStrictWeightLoader.isRegularFile(directory.appending(component: "tokenizer.json")) {
            return directory
        }
        return nil
    }
}
