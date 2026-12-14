import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

public final class PHOTONModel: Module, LLMModel, KVCacheDimensionProvider {
    public static let modelType = PHOTONConfiguration.modelType
    public static let supportedModelTypes = PHOTONConfiguration.supportedModelTypes
    public static let decodingModeStateKey = LMOutput.Key<PHOTONDecodingMode>("basalt.photon.decodingMode")

    public let vocabularySize: Int
    public let kvHeads: [Int]
    public let configuration: PHOTONConfiguration

    @ModuleInfo(key: "encoder_embed_tokens") public var encoderEmbedTokens: Embedding
    @ModuleInfo(key: "decoder_embed_tokens") public var decoderEmbedTokens: Embedding
    @ModuleInfo(key: "levels") package var levels: [PHOTONHierarchyLevel]
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ config: PHOTONConfiguration) {
        self.configuration = config
        self.vocabularySize = config.vocabSize
        self.kvHeads = Array(repeating: config.numKVHeads, count: config.levels * config.numLayers)
        self._encoderEmbedTokens.wrappedValue = Embedding(
            embeddingCount: config.vocabSize,
            dimensions: config.resolvedEncoderEmbedDim
        )
        self._decoderEmbedTokens.wrappedValue = Embedding(
            embeddingCount: config.vocabSize,
            dimensions: config.hiddenDim
        )
        self._levels.wrappedValue = (0 ..< config.levels).map { idx in
            PHOTONHierarchyLevel(config, levelIndex: idx)
        }
        if !config.tieWordEmbeddings {
            self._lmHead.wrappedValue = Linear(config.hiddenDim, config.vocabSize, bias: false)
        } else {
            self._lmHead.wrappedValue = nil
        }
        super.init()
    }

    public convenience init(configurationData data: Data) throws {
        let config = try JSONDecoder.json5().decode(PHOTONConfiguration.self, from: data).validated()
        self.init(config)
    }

    public var loraLayers: [Module] {
        levels.flatMap { $0.encoder.layers + $0.decoder.layers }
    }

    public func newCache(parameters _: GenerateParameters?) throws -> [any KVCache] {
        (0 ..< configuration.levels).map { idx in
            PHOTONLevelCache(configuration: configuration, levelIndex: idx)
        }
    }

    public func releaseLowerEncoderCaches(in cache: [any KVCache]) {
        guard configuration.levels > 1 else { return }
        for idx in 0 ..< (configuration.levels - 1) {
            (cache[idx] as? PHOTONLevelCache)?.releaseEncoderState()
        }
    }

    public func cacheFootprintSnapshot(in cache: [any KVCache]) -> PHOTONRuntimeKVSnapshot {
        let levelCaches = cache.compactMap { $0 as? PHOTONLevelCache }
        let encPos = levelCaches.map(\.encoderKVPositions)
        let encBytes = levelCaches.map(\.encoderKVBytes)
        let decPos = levelCaches.map(\.decoderWindowPositions)
        let decBytes = levelCaches.map(\.decoderKVBytes)
        let scratch = levelCaches.reduce(Int64(0)) { $0 + $1.scratchBytes }
        let total = encBytes.reduce(0, +) + decBytes.reduce(0, +) + scratch
        let lowerReleased = levelCaches.dropLast().allSatisfy(\.encoderReleased)
        return PHOTONRuntimeKVSnapshot(
            encoderKVPositionsPerLevel: encPos,
            encoderKVBytesPerLevel: encBytes,
            decoderWindowPositionsPerLevel: decPos,
            decoderKVBytesPerLevel: decBytes,
            scratchBytes: scratch,
            totalBytes: total,
            lowerEncoderLevelsReleased: lowerReleased
        )
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        forward(inputs, cache: cache, mode: configuration.decodingMode)
    }

    public func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
        let mode = state?[Self.decodingModeStateKey] ?? configuration.decodingMode
        let logits = forward(input.tokens, cache: cache, mode: mode)
        return LMOutput(logits: logits, state: state)
    }

    public func prepare(
        _ input: LMInput,
        cache: [KVCache],
        state: LMOutput.State?,
        prefill: PrefillParameters
    ) throws -> PrepareResult {
        let text = input.text
        let total = text.tokens.ndim == 0 ? 0 : text.tokens.dim(-1)
        guard total > 0 else { return .tokens(text) }
        let mode = state?[Self.decodingModeStateKey] ?? configuration.decodingMode
        if mode == .hierGen {
            return try prepareHierGen(text: text, total: total, cache: cache, prefill: prefill)
        }
        return try prepareRecGen(text: text, total: total, cache: cache, state: state, prefill: prefill)
    }

    public func forward(_ inputs: MLXArray, cache: [KVCache]?, mode: PHOTONDecodingMode) -> MLXArray {
        let batchTokens = inputs.ndim == 1 ? inputs.reshaped(1, -1) : inputs
        let levelCaches = resolveLevelCaches(cache)
        return forwardStreaming(batchTokens, caches: levelCaches, mode: mode)
    }

    package func projectLogits(_ hidden: MLXArray) -> MLXArray {
        if let lmHead {
            return lmHead(hidden)
        }
        return decoderEmbedTokens.asLinear(hidden)
    }
}

extension PHOTONModel {
    private func prepareHierGen(
        text: LMInput.Text,
        total: Int,
        cache: [KVCache],
        prefill: PrefillParameters
    ) throws -> PrepareResult {
        let stepSize = prefill.resolvedStepSize()
        guard total > stepSize else { return .tokens(text) }
        let processed = try prefill.forEachChunk(total: total, reserving: 1) { range in
            _ = forward(slicedBatchTokens(text.tokens, range: range), cache: cache, mode: .hierGen)
            asyncEval(cache)
        }
        if processed > 0 { eval(cache) }
        let remaining = text.tokens.ndim == 1 ? text[processed...] : text[0..., processed...]
        return .tokens(remaining)
    }

    private func prepareRecGen(
        text: LMInput.Text,
        total: Int,
        cache: [KVCache],
        state: LMOutput.State?,
        prefill: PrefillParameters
    ) throws -> PrepareResult {
        let levelCaches = resolveLevelCaches(cache)
        let prefillMode: PHOTONDecodingMode = levelCaches.first?.encoderReleased == true ? .recGen : .hierGen
        var processed = 0
        if total > 1 {
            processed = try prefill.forEachChunk(total: total, reserving: 1) { range in
                let chunk = slicedBatchTokens(text.tokens, range: range)
                _ = forwardStreaming(chunk, caches: levelCaches, mode: prefillMode)
                asyncEval(cache)
            }
        }
        let tailSlice = slicedBatchTokens(text.tokens, range: processed ..< total)
        let tailLogits = forwardStreaming(tailSlice, caches: levelCaches, mode: prefillMode)
        let lastLogits = tailLogits[0..., (tailLogits.dim(1) - 1)..., 0...]
        releaseLowerEncoderCaches(in: levelCaches)
        eval(cache)
        prefill.progress?(total, total)
        return .logits(LMOutput(logits: lastLogits, state: state))
    }

    private func slicedBatchTokens(_ tokens: MLXArray, range: Range<Int>) -> MLXArray {
        if tokens.ndim == 1 {
            return tokens[range].reshaped(1, -1)
        }
        return tokens[0..., range]
    }

    private func resolveLevelCaches(_ cache: [KVCache]?) -> [PHOTONLevelCache] {
        if let cache,
           cache.count == configuration.levels,
           let typed = cache as? [PHOTONLevelCache]
        {
            return typed
        }
        return (0 ..< configuration.levels).map { PHOTONLevelCache(configuration: configuration, levelIndex: $0) }
    }
}

extension PHOTONModel {
    private func forwardStreaming(
        _ tokens: MLXArray,
        caches: [PHOTONLevelCache],
        mode: PHOTONDecodingMode
    ) -> MLXArray {
        let seqLen = tokens.dim(1)
        guard seqLen > 0 else {
            return MLXArray.zeros([tokens.dim(0), 0, vocabularySize], dtype: .float32)
        }
        ensureInitialized(caches: caches, batchSize: tokens.dim(0), dtype: decoderEmbedTokens.weight.dtype)
        let effectiveMode: PHOTONDecodingMode = configuration.levels == 1 ? .hierGen : mode
        var cursor = 0
        var outputs: [MLXArray] = []
        let chunkSize0 = configuration.chunkFactors[0]
        while cursor < seqLen {
            let buffered = caches[0].offset % chunkSize0
            let take = Swift.min(seqLen - cursor, chunkSize0 - buffered)
            let span = tokens[0..., cursor ..< (cursor + take)]
            outputs.append(processTokenSpan(span, caches: caches, mode: effectiveMode))
            cursor += take
        }
        return outputs.count == 1 ? outputs[0] : concatenated(outputs, axis: 1)
    }

    private func ensureInitialized(
        caches: [PHOTONLevelCache],
        batchSize: Int,
        dtype: DType
    ) {
        let topIdx = configuration.levels - 1
        guard caches[topIdx].activeLatent == nil else { return }
        for idx in stride(from: topIdx, through: 0, by: -1) {
            let start = broadcast(
                levels[idx].startLatent.asType(dtype),
                to: [batchSize, 1, configuration.hiddenDim]
            )
            caches[idx].activeLatent = start
            let condLen = configuration.conditioningLengths[idx]
            let u = levels[idx].converter(start).reshaped(batchSize, condLen, configuration.hiddenDim)
            let decOut = levels[idx].decoder(u, caches: caches[idx].decoderCaches())
            caches[idx].lastDecoderOutput = decOut[0..., (condLen - 1) ..< condLen, 0...]
        }
    }

    private func processTokenSpan(
        _ span: MLXArray,
        caches: [PHOTONLevelCache],
        mode: PHOTONDecodingMode
    ) -> MLXArray {
        let take = span.dim(1)
        let buffered = caches[0].offset % configuration.chunkFactors[0]
        let completesChunk = (buffered + take) == configuration.chunkFactors[0]
        if !completesChunk {
            return processPartialSpan(span, caches: caches, mode: mode)
        }
        return processCompletingSpan(span, caches: caches, mode: mode)
    }

    private func processPartialSpan(
        _ span: MLXArray,
        caches: [PHOTONLevelCache],
        mode: PHOTONDecodingMode
    ) -> MLXArray {
        let take = span.dim(1)
        let decOut = levels[0].decoder(decoderEmbedTokens(span), caches: caches[0].decoderCaches())
        if mode == .hierGen {
            caches[0].appendEncoderBuffer(encoderEmbedTokens(span))
        }
        advanceCacheOffsets(caches, by: take)
        return projectLogits(decOut)
    }

    private func processCompletingSpan(
        _ span: MLXArray,
        caches: [PHOTONLevelCache],
        mode: PHOTONDecodingMode
    ) -> MLXArray {
        let take = span.dim(1)
        var prefixLogits: MLXArray?
        if take > 1 {
            let prefixSpan = span[0..., ..<(take - 1)]
            let decPrefix = levels[0].decoder(decoderEmbedTokens(prefixSpan), caches: caches[0].decoderCaches())
            prefixLogits = projectLogits(decPrefix)
        }
        if mode == .hierGen {
            caches[0].appendEncoderBuffer(encoderEmbedTokens(span))
        }
        let nextTotal = caches[0].offset + take
        let transition = PHOTONChunkScheduleCore.stepTransition(configuration, processedTokenCount: nextTotal)
        let topCompleted = transition.topCompletedLevel ?? 1
        let boundaryHidden = advanceHierarchyBoundary(
            topCompleted: topCompleted,
            batchSize: span.dim(0),
            caches: caches,
            mode: mode
        )
        advanceCacheOffsets(caches, by: take)
        let boundaryLogits = projectLogits(boundaryHidden)
        if let prefixLogits {
            return concatenated([prefixLogits, boundaryLogits], axis: 1)
        }
        return boundaryLogits
    }

    private func advanceCacheOffsets(_ caches: [PHOTONLevelCache], by count: Int) {
        for levelCache in caches {
            levelCache.offset += count
        }
    }
}

extension PHOTONModel {
    private func advanceHierarchyBoundary(
        topCompleted: Int,
        batchSize: Int,
        caches: [PHOTONLevelCache],
        mode: PHOTONDecodingMode
    ) -> MLXArray {
        let topLevel = configuration.levels
        runUpwardCascade(topCompleted: topCompleted, caches: caches, mode: mode)
        return runDownwardCascade(
            topCompleted: topCompleted,
            topLevel: topLevel,
            batchSize: batchSize,
            caches: caches,
            mode: mode
        )
    }

    private func runUpwardCascade(
        topCompleted: Int,
        caches: [PHOTONLevelCache],
        mode: PHOTONDecodingMode
    ) {
        let topLevel = configuration.levels
        if mode == .recGen {
            guard topCompleted == topLevel else { return }
            let topIdx = topLevel - 1
            if topIdx > 0, let bottleneck = caches[topIdx].lastDecoderOutput {
                caches[topIdx].appendDecoderReconstruction(bottleneck)
            }
            if let recInput = caches[topIdx].takeDecoderReconstruction() {
                let chunked = levels[topIdx].chunker(recInput)
                caches[topIdx].lastEncoderOutput = levels[topIdx].encoder(
                    chunked, caches: caches[topIdx].encoderCaches()
                )
            }
            return
        }
        for idx in 0 ..< topCompleted {
            guard let chunkInput = caches[idx].takeEncoderBuffer() else { continue }
            let chunked = levels[idx].chunker(chunkInput)
            let encoded = levels[idx].encoder(chunked, caches: caches[idx].encoderCaches())
            caches[idx].lastEncoderOutput = encoded
            if idx + 1 < topLevel {
                caches[idx + 1].appendEncoderBuffer(encoded)
                if idx + 1 == topLevel - 1 {
                    if topCompleted == topLevel {
                        _ = caches[idx + 1].takeDecoderReconstruction()
                    } else {
                        caches[idx + 1].appendDecoderReconstruction(encoded)
                    }
                }
            }
        }
    }

    private func runDownwardCascade(
        topCompleted: Int,
        topLevel: Int,
        batchSize: Int,
        caches: [PHOTONLevelCache],
        mode: PHOTONDecodingMode
    ) -> MLXArray {
        var nextConditioning: MLXArray
        if topCompleted < topLevel {
            let parentIdx = topCompleted
            let stepInput = mode == .hierGen
                ? caches[parentIdx - 1].lastEncoderOutput!
                : caches[parentIdx].lastDecoderOutput!
            if mode == .recGen && parentIdx == topLevel - 1 {
                caches[parentIdx].appendDecoderReconstruction(stepInput)
            }
            let parentOut = levels[parentIdx].decoder(stepInput, caches: caches[parentIdx].decoderCaches())
            caches[parentIdx].lastDecoderOutput = parentOut
            nextConditioning = parentOut
        } else {
            let topIdx = topLevel - 1
            let topLatent = caches[topIdx].lastEncoderOutput!
            caches[topIdx].resetDecoder()
            caches[topIdx].activeLatent = topLatent
            let condLen = configuration.conditioningLengths[topIdx]
            let uTop = levels[topIdx].converter(topLatent).reshaped(batchSize, condLen, configuration.hiddenDim)
            let decOut = levels[topIdx].decoder(uTop, caches: caches[topIdx].decoderCaches())
            nextConditioning = decOut[0..., (condLen - 1) ..< condLen, 0...]
            caches[topIdx].lastDecoderOutput = nextConditioning
        }
        let startDown = topCompleted == topLevel ? (topLevel - 2) : (topCompleted - 1)
        if startDown >= 0 {
            for idx in stride(from: startDown, through: 0, by: -1) {
                caches[idx].resetDecoder()
                caches[idx].activeLatent = nextConditioning
                let condLen = configuration.conditioningLengths[idx]
                let u = levels[idx].converter(nextConditioning).reshaped(batchSize, condLen, configuration.hiddenDim)
                let decOut = levels[idx].decoder(u, caches: caches[idx].decoderCaches())
                nextConditioning = decOut[0..., (condLen - 1) ..< condLen, 0...]
                caches[idx].lastDecoderOutput = nextConditioning
            }
        }
        return nextConditioning
    }
}
