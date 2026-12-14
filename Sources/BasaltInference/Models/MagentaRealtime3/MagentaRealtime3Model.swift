import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM
import BasaltCore

public struct MagentaRealtime3GenerationOptions: Sendable, Equatable {
    public var styleTokens: [Int32]
    public var role: MagentaRealtime3Role?
    public var guidance: MagentaRealtime3GuidanceConfig
    public var sampling: MagentaRealtime3Sampling

    public static let recommendedA2A = MagentaRealtime3GenerationOptions()

    public init(
        styleTokens: [Int32] = [],
        role: MagentaRealtime3Role? = .other,
        guidance: MagentaRealtime3GuidanceConfig = .recommended,
        sampling: MagentaRealtime3Sampling = .recommendedA2A
    ) {
        self.styleTokens = styleTokens
        self.role = role
        self.guidance = guidance
        self.sampling = sampling
    }
}

public struct MagentaRealtime3FrameResult {
    public let vocabCodes: MLXArray
    public let codebookCodes: MLXArray
    public let logits: MLXArray
    public let encodedHidden: MLXArray
    public let temporalHidden: MLXArray
}

public final class MagentaRealtime3StreamingState {
    public var encoderCaches: [KVCache]
    public var temporalSelfCaches: [KVCache]
    public var temporalCrossCaches: [KVCache]
    public var previousOutputTokens: MLXArray
    public var stepCount: Int

    init(
        encoderCaches: [KVCache],
        temporalSelfCaches: [KVCache],
        temporalCrossCaches: [KVCache],
        previousOutputTokens: MLXArray
    ) {
        self.encoderCaches = encoderCaches
        self.temporalSelfCaches = temporalSelfCaches
        self.temporalCrossCaches = temporalCrossCaches
        self.previousOutputTokens = previousOutputTokens
        self.stepCount = 0
    }
}

public final class MagentaRealtime3Model: Module, LLMModel, KVCacheDimensionProvider, LoRAModel {
    public static let modelType = MagentaRealtime3Configuration.modelType
    public static let supportedModelTypes = MagentaRealtime3Configuration.supportedModelTypes

    public let configuration: MagentaRealtime3Configuration
    public let vocabularySize: Int
    public let kvHeads: [Int]

    @ModuleInfo(key: "encoder") var encoder: MagentaRealtime3Encoder
    @ModuleInfo(key: "temporal_decoder") var temporalDecoder: MagentaRealtime3TemporalDecoder
    @ModuleInfo(key: "depth_decoder") var depthDecoder: MagentaRealtime3DepthDecoder
    @ModuleInfo(key: "codec") var codec: MagentaRealtime3SpectroStream

    public init(_ configuration: MagentaRealtime3Configuration) {
        self.configuration = configuration
        self.vocabularySize = configuration.targetVocabSize
        self.kvHeads = Array(
            repeating: configuration.temporalDecoder.numAttentionHeads,
            count: configuration.temporalDecoder.numLayers
        )
        self._encoder.wrappedValue = MagentaRealtime3Encoder(configuration)
        self._temporalDecoder.wrappedValue = MagentaRealtime3TemporalDecoder(configuration)
        self._depthDecoder.wrappedValue = MagentaRealtime3DepthDecoder(configuration)
        self._codec.wrappedValue = MagentaRealtime3SpectroStream(configuration.audio)
        super.init()
        train(false)
    }

    public convenience init(configurationData data: Data) throws {
        let decoded = try JSONDecoder.json5().decode(MagentaRealtime3Configuration.self, from: data).validated()
        self.init(decoded)
    }

    public var loraLayers: [Module] {
        encoder.layers + temporalDecoder.layers
    }

    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        let win = configuration.temporalDecoder.maxPastHorizon + 1
        return (0 ..< configuration.temporalDecoder.numLayers).map { _ -> any KVCache in
            win > 1 ? MagentaSlidingKVCache(maxSize: win) : KVCacheSimple()
        }
    }

    public func newStreamingState(batchSize: Int = 1) -> MagentaRealtime3StreamingState {
        let encWin = configuration.encoder.maxPastHorizon + 1
        let decWin = configuration.temporalDecoder.maxPastHorizon + 1
        let encCaches: [KVCache] = (0 ..< configuration.encoder.numLayers).map { _ -> any KVCache in
            encWin > 1 ? MagentaSlidingKVCache(maxSize: encWin) : KVCacheSimple()
        }
        let selfCaches: [KVCache] = (0 ..< configuration.temporalDecoder.numLayers).map { _ -> any KVCache in
            decWin > 1 ? MagentaSlidingKVCache(maxSize: decWin) : KVCacheSimple()
        }
        let crossCaches: [KVCache] = (0 ..< configuration.temporalDecoder.numLayers).map { _ -> any KVCache in
            decWin > 1 ? MagentaSlidingKVCache(maxSize: decWin) : KVCacheSimple()
        }
        let sos = MLXArray.full(
            [batchSize, 1, configuration.targetNumCodebooks],
            values: MLXArray(Int32(configuration.sosTokenId))
        )
        return MagentaRealtime3StreamingState(
            encoderCaches: encCaches,
            temporalSelfCaches: selfCaches,
            temporalCrossCaches: crossCaches,
            previousOutputTokens: sos
        )
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let b = inputs.dim(0)
        let t = inputs.dim(1)
        let frameTokens = inputs.ndim == 3
            ? inputs
            : broadcast(inputs.expandedDimensions(axis: -1), to: [b, t, configuration.targetNumCodebooks])
        let cond = MLXArray.full(
            [b, t, configuration.totalInputChannels],
            values: MLXArray(Int32(configuration.numExtraTokens))
        )
        let encoded = encoder(cond, cache: nil)
        let temporalHidden = temporalDecoder(frameTokens, encoderMemory: encoded, selfCaches: cache, crossCaches: nil)
        return depthDecoder.forwardLogits(temporalHidden, cache: nil)
    }

    public func encodeConditioning(_ conditioningTokens: MLXArray, cache: [KVCache]?) -> MLXArray {
        encoder(conditioningTokens, cache: cache)
    }

    public func stepFrame(
        conditioningTokens: MLXArray,
        state: MagentaRealtime3StreamingState,
        sampling: MagentaRealtime3Sampling = .greedy
    ) -> MagentaRealtime3FrameResult {
        let cond = conditioningTokens.ndim == 2 ? conditioningTokens.expandedDimensions(axis: 1) : conditioningTokens
        let encoded = encoder(cond, cache: state.encoderCaches)
        let temporalHidden = temporalDecoder(
            state.previousOutputTokens,
            encoderMemory: encoded,
            selfCaches: state.temporalSelfCaches,
            crossCaches: state.temporalCrossCaches
        )
        let generated = depthDecoder.generateFrame(
            temporalHidden: temporalHidden,
            embedToken: { temporalDecoder.embedTokens($0) },
            sampling: sampling,
            stepOffsetBase: state.stepCount * configuration.targetNumCodebooks
        )
        state.previousOutputTokens = generated.vocabCodes.expandedDimensions(axis: 1)
        state.stepCount += 1
        return MagentaRealtime3FrameResult(
            vocabCodes: generated.vocabCodes,
            codebookCodes: generated.codebookCodes,
            logits: generated.logits,
            encodedHidden: encoded,
            temporalHidden: temporalHidden
        )
    }

    public func encodeAudioFrame(_ samples: [Float]) -> [Int32] {
        let ch = configuration.audio.channels
        let targetSamples = configuration.audio.frameSamples
        let normalized = normalizeFrameSamples(samples, frameSamples: targetSamples, channels: ch)
        let wave = MLXArray(normalized).reshaped(1, targetSamples, ch)
        let codes = codec.encodeAudio(wave, numQuantizers: configuration.inputAudioNumLevels)
        eval(codes)
        return codes.reshaped(-1).asArray(Int32.self)
    }

    public func decodeAudioFrame(_ codebookCodes: [Int32]) -> [Float] {
        let q = configuration.targetNumCodebooks
        let paddedCodes = (0 ..< q).map { idx -> Int32 in
            idx < codebookCodes.count ? max(0, min(Int32(configuration.targetCodebookSize - 1), codebookCodes[idx])) : 0
        }
        let tensor = MLXArray(paddedCodes).reshaped(1, 1, q)
        let wave = codec.decodeCodes(tensor)
        eval(wave)
        return wave.reshaped(-1).asArray(Float.self)
    }
}

extension MagentaRealtime3Model {
    public func generateAccompaniment(
        inputAudio: [Float],
        sourceRate: Int,
        interleavedChannels: Int = 1,
        options: MagentaRealtime3GenerationOptions = .recommendedA2A
    ) throws(BasaltError) -> (audio: [Float], frames: [[Int32]]) {
        var chunker = MagentaRealtime3AudioChunker(config: configuration.audio)
        var frames = try chunker.push(samples: inputAudio, sourceRate: sourceRate, interleavedChannels: interleavedChannels)
        if let tail = chunker.flush() {
            frames.append(tail)
        }
        guard !frames.isEmpty else { return ([], []) }
        let ch = configuration.audio.channels
        let frameSamples = configuration.audio.frameSamples
        var fullInput: [Float] = []
        fullInput.reserveCapacity(frames.count * frameSamples * ch)
        for frame in frames {
            fullInput.append(contentsOf: normalizeFrameSamples(frame, frameSamples: frameSamples, channels: ch))
        }
        let fullWave = MLXArray(fullInput).reshaped(1, frames.count * frameSamples, ch)
        let encodedAll = codec.encodeAudio(fullWave, numQuantizers: configuration.inputAudioNumLevels)
        eval(encodedAll)
        let encodedFrames = encodedAll.dim(1)
        let inLevels = encodedAll.dim(2)
        let flatInCodes = encodedAll.reshaped(-1).asArray(Int32.self)
        let state = newStreamingState(batchSize: 1)
        var outputCodes: [[Int32]] = []
        outputCodes.reserveCapacity(frames.count)
        let qTarget = configuration.targetNumCodebooks
        var flatOutCodes: [Int32] = []
        flatOutCodes.reserveCapacity(frames.count * qTarget)
        for idx in 0 ..< frames.count {
            let srcIdx = min(idx, max(0, encodedFrames - 1))
            let start = srcIdx * inLevels
            let inCodes = encodedFrames > 0 ? Array(flatInCodes[start ..< (start + inLevels)]) : []
            let condFrame = MagentaRealtime3ConditioningFrame(
                styleTokens: options.styleTokens,
                inputAudioTokens: inCodes,
                role: options.role,
                guidance: options.guidance
            )
            let channels = condFrame.encodedChannels(config: configuration)
            let condTensor = MLXArray(channels).reshaped(1, 1, configuration.totalInputChannels)
            let stepOut = stepFrame(conditioningTokens: condTensor, state: state, sampling: options.sampling)
            eval(stepOut.codebookCodes)
            let generatedCodes = stepOut.codebookCodes.reshaped(-1).asArray(Int32.self)
            outputCodes.append(generatedCodes)
            for q in 0 ..< qTarget {
                let raw = q < generatedCodes.count ? generatedCodes[q] : 0
                flatOutCodes.append(max(0, min(Int32(configuration.targetCodebookSize - 1), raw)))
            }
        }
        let codeTensor = MLXArray(flatOutCodes).reshaped(1, frames.count, qTarget)
        let decodedWave = codec.decodeCodes(codeTensor)
        eval(decodedWave)
        return (decodedWave.reshaped(-1).asArray(Float.self), outputCodes)
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        MagentaRealtime3WeightSanitizer.sanitize(weights, config: configuration, model: self)
    }

    public static func registerAliases() async {
        for type in supportedModelTypes {
            await LLMTypeRegistry.shared.registerModelType(type) { data in
                try MagentaRealtime3Model(configurationData: data)
            }
            await VLMTypeRegistry.shared.registerModelType(type) { data in
                try MagentaRealtime3Model(configurationData: data)
            }
        }
    }

    private func normalizeFrameSamples(_ samples: [Float], frameSamples: Int, channels: Int) -> [Float] {
        let clean = samples.map { $0.isFinite ? max(-1, min(1, $0)) : 0 }
        let expected = frameSamples * channels
        if clean.count == expected { return clean }
        if channels == 2 && clean.count == frameSamples {
            var stereo: [Float] = []
            stereo.reserveCapacity(expected)
            for sample in clean {
                stereo.append(sample)
                stereo.append(sample)
            }
            return stereo
        }
        if clean.count > expected { return Array(clean.prefix(expected)) }
        return clean + Array(repeating: Float(0), count: expected - clean.count)
    }
}
