import BasaltCore
import Foundation
import MLX
import MLXLMCommon

public struct QuantQualityCaptureConfig: Sendable, Equatable {
    public var modelID: String
    public var revision: String
    public var tokenizerSHA256: String
    public var topK: Int
    public var continuationTokens: Int
    public var prependBOS: Bool
    public var chunkSize: Int
    public var limit: Int?

    public init(
        modelID: String,
        revision: String,
        tokenizerSHA256: String,
        topK: Int = 32,
        continuationTokens: Int = 32,
        prependBOS: Bool = true
    ) {
        self.modelID = modelID
        self.revision = revision
        self.tokenizerSHA256 = tokenizerSHA256
        self.topK = topK
        self.continuationTokens = continuationTokens
        self.prependBOS = prependBOS
        self.chunkSize = 256
        self.limit = nil
    }
}

public struct QuantQualityScoreKVOptions: Sendable, Equatable {
    public var precision: KVPrecision?
    public var schemeOverride: String?
    public var quantizedKVStart: Int

    public init(
        precision: KVPrecision? = nil,
        schemeOverride: String? = nil,
        quantizedKVStart: Int = KVCacheGeometry.defaultQuantizedKVStart
    ) {
        self.precision = precision
        self.schemeOverride = schemeOverride
        self.quantizedKVStart = quantizedKVStart
    }
}

public struct QuantQualityScoreConfig: Sendable, Equatable {
    public var packID: String
    public var modelDirectory: URL?
    public var kv: QuantQualityScoreKVOptions
    public var chunkSize: Int
    public var limit: Int?
    public var allowTokenizerMismatch: Bool

    public init(
        packID: String,
        modelDirectory: URL? = nil,
        kv: QuantQualityScoreKVOptions = QuantQualityScoreKVOptions(),
        chunkSize: Int = 256,
        limit: Int? = nil,
        allowTokenizerMismatch: Bool = false
    ) {
        self.packID = packID
        self.modelDirectory = modelDirectory
        self.kv = kv
        self.chunkSize = chunkSize
        self.limit = limit
        self.allowTokenizerMismatch = allowTokenizerMismatch
    }
}

public enum QuantQualitySuite {
    public static func tokenizePrompt(
        _ prompt: QuantQualityPrompt,
        tokenizer: any MLXLMCommon.Tokenizer,
        prependBOS: Bool = true
    ) -> [Int] {
        let messages: [[String: any Sendable]] = prompt.turns.map {
            ["role": $0.role, "content": $0.content]
        }
        if let templated = try? tokenizer.applyChatTemplate(
            messages: messages,
            tools: nil,
            additionalContext: nil
        ), !templated.isEmpty {
            return applyBOSIfNeeded(templated, tokenizer: tokenizer, prependBOS: prependBOS)
        }
        let transcript = prompt.renderedTranscript
        if prependBOS {
            return WhiteningCalibrator.encodeWithBOS(transcript, tokenizer: tokenizer)
        }
        return tokenizer.encode(text: transcript, addSpecialTokens: false)
    }

    static func applyBOSIfNeeded(
        _ tokens: [Int],
        tokenizer: any MLXLMCommon.Tokenizer,
        prependBOS: Bool
    ) -> [Int] {
        guard prependBOS, !tokens.isEmpty else { return tokens }
        guard let bos = tokenizer.bosToken.flatMap(tokenizer.convertTokenToId), tokens.first != bos else {
            return tokens
        }
        return [bos] + tokens
    }

    static func greedyContinuation(
        context: ModelContext,
        promptTokens: [Int],
        maxTokens: Int
    ) throws -> [Int] {
        try Task.checkCancellation()
        let cache = try context.model.newCache(parameters: nil)
        var state: LMOutput.State?
        var logits = MLXInferenceEngine.forward(context, probe: nil, promptTokens, cache: cache, state: &state)
        var generated: [Int] = []
        generated.reserveCapacity(maxTokens)
        for step in 0 ..< maxTokens {
            try Task.checkCancellation()
            let lastLogits = logits[0, logits.dim(1) - 1]
            let nextToken = argMax(lastLogits, axis: -1)
            eval(nextToken, cache)
            let tokenID = Int(nextToken.item(Int32.self))
            generated.append(tokenID)
            if step + 1 < maxTokens {
                logits = MLXInferenceEngine.forward(context, probe: nil, [tokenID], cache: cache, state: &state)
            }
        }
        return generated
    }

    static func captureTeacherForcedSample(
        prompt: QuantQualityPrompt,
        context: ModelContext,
        config: QuantQualityCaptureConfig
    ) throws -> (sample: QuantQualityReferenceSample, effectiveTopK: Int) {
        let promptTokens = tokenizePrompt(prompt, tokenizer: context.tokenizer, prependBOS: config.prependBOS)
        guard !promptTokens.isEmpty else {
            throw BasaltError.invalidRequestStructure(details: "quality prompt '\(prompt.id)' tokenized to empty sequence")
        }
        let continuation = try greedyContinuation(context: context, promptTokens: promptTokens, maxTokens: config.continuationTokens)
        let sequence = promptTokens + continuation
        let first = promptTokens.count - 1
        let cache = try context.model.newCache(parameters: nil)
        var state: LMOutput.State?
        var topKIDs: [[Int32]] = []
        var topKLogProbs: [[Float]] = []
        var targetLogProbs: [Float] = []
        var effectiveTopK = 0
        var start = 0
        while start < sequence.count - 1 {
            try Task.checkCancellation()
            let stop = min(start + config.chunkSize, sequence.count - 1)
            let logits = MLXInferenceEngine.forward(context, probe: nil, Array(sequence[start ..< stop]), cache: cache, state: &state)
            let k = min(config.topK, logits.dim(-1))
            effectiveTopK = k
            let from = max(start, first)
            if from < stop {
                let slice = logits[0, (from - start) ..< (stop - start)]
                let extracted = extractTopKRows(slice, topK: k, targets: Array(sequence[(from + 1) ... stop]))
                topKIDs.append(contentsOf: extracted.ids)
                topKLogProbs.append(contentsOf: extracted.logProbs)
                targetLogProbs.append(contentsOf: extracted.targets)
            }
            eval(cache)
            start = stop
        }
        let sample = QuantQualityReferenceSample(
            id: prompt.id,
            category: prompt.category,
            promptTokens: promptTokens.map(Int32.init),
            continuationTokens: continuation.map(Int32.init),
            distribution: QuantQualityDistribution(topKTokenIDs: topKIDs, topKLogProbs: topKLogProbs, targetLogProbs: targetLogProbs)
        )
        return (sample, effectiveTopK)
    }
}

extension QuantQualitySuite {
    static func extractTopKRows(
        _ logits: MLXArray,
        topK: Int,
        targets: [Int]
    ) -> (ids: [[Int32]], logProbs: [[Float]], targets: [Float]) {
        let logp = LogitDrift.normalizedLogProbabilities(logits)
        let sortedIDs = argSort(-logp, axis: -1)[0..., 0 ..< topK].asType(.int32)
        let topValues = takeAlong(logp, sortedIDs, axis: -1)
        let targetArr = MLXArray(targets.map(Int32.init))[0..., .newAxis]
        let targetValues = takeAlong(logp, targetArr, axis: -1).squeezed(axis: -1)
        eval(sortedIDs, topValues, targetValues)
        let flatIDs = sortedIDs.asArray(Int32.self)
        let flatLogProbs = topValues.asArray(Float.self)
        let flatTargets = targetValues.asArray(Float.self)
        let rowsIDs = targets.indices.map { Array(flatIDs[($0 * topK) ..< (($0 + 1) * topK)]) }
        let rowsLPs = targets.indices.map { Array(flatLogProbs[($0 * topK) ..< (($0 + 1) * topK)]) }
        return (rowsIDs, rowsLPs, flatTargets)
    }

    static func scoreSample(
        _ sample: QuantQualityReferenceSample,
        context: ModelContext,
        parameters: GenerateParameters,
        chunkSize: Int
    ) throws -> [QuantQualityPositionObservation] {
        guard context.tokenizer.convertIdToToken(sample.maxTokenID) != nil else {
            throw BasaltError.modelConfigurationInvalid(
                path: sample.id,
                reason: "reference token id \(sample.maxTokenID) is missing from model tokenizer"
            )
        }
        let sequence = (sample.promptTokens + sample.continuationTokens).map(Int.init)
        let first = sample.promptTokens.count - 1
        var cache = try context.model.newCache(parameters: parameters)
        var state: LMOutput.State?
        var observations: [QuantQualityPositionObservation] = []
        observations.reserveCapacity(sample.continuationTokens.count)
        var start = 0
        while start < sequence.count - 1 {
            try Task.checkCancellation()
            let stop = min(start + chunkSize, sequence.count - 1)
            let logits = MLXInferenceEngine.forward(context, probe: nil, Array(sequence[start ..< stop]), cache: cache, state: &state)
            guard sample.maxTokenID < logits.dim(-1) else {
                throw BasaltError.modelConfigurationInvalid(
                    path: sample.id,
                    reason: "reference token id \(sample.maxTokenID) exceeds model vocabulary \(logits.dim(-1))"
                )
            }
            maybeQuantizeKVCache(
                cache: &cache,
                kvBits: parameters.kvBits,
                kvGroupSize: parameters.kvGroupSize,
                quantizedKVStart: parameters.quantizedKVStart,
                kvScheme: parameters.kvScheme
            )
            let from = max(start, first)
            if from < stop {
                let slice = logits[0, (from - start) ..< (stop - start)]
                let supportIDs = Array(sample.topKTokenIDs[(from - first) ..< (stop - first)])
                let targets = Array(sample.continuationTokens[(from - first) ..< (stop - first)])
                observations.append(contentsOf: scoreSlice(slice, supportIDs: supportIDs, targets: targets))
            }
            eval(cache)
            start = stop
        }
        return observations
    }

    static func scoreSlice(
        _ logits: MLXArray,
        supportIDs: [[Int32]],
        targets: [Int32]
    ) -> [QuantQualityPositionObservation] {
        let logp = LogitDrift.normalizedLogProbabilities(logits)
        let k = supportIDs[0].count
        let supportIndex = MLXArray(supportIDs.joined().map { $0 }).reshaped(supportIDs.count, k)
        let supportValues = takeAlong(logp, supportIndex, axis: -1)
        let targetValues = takeAlong(logp, MLXArray(targets)[0..., .newAxis], axis: -1).squeezed(axis: -1)
        let winners = argMax(logp, axis: -1).asType(.int32)
        eval(supportValues, targetValues, winners)
        let flatSupport = supportValues.asArray(Float.self)
        let flatTargets = targetValues.asArray(Float.self)
        let flatWinners = winners.asArray(Int32.self)
        return targets.indices.map { idx in
            QuantQualityPositionObservation(
                candidateLogProbsOnSupport: Array(flatSupport[(idx * k) ..< ((idx + 1) * k)]),
                candidateArgmax: flatWinners[idx],
                candidateTargetLogProb: flatTargets[idx]
            )
        }
    }
}

extension MLXInferenceEngine {
    public func captureQualityReference(
        promptSet: QuantQualityPromptSet,
        config: QuantQualityCaptureConfig
    ) async throws(BasaltError) -> QuantQualityReferenceArtifact {
        guard let container else { throw .modelNotLoaded }
        let epoch = modelEpoch
        try promptSet.validate()
        try validateCaptureConfig(config)
        let prompts = config.limit.map { Array(promptSet.prompts.prefix($0)) } ?? promptSet.prompts
        guard !prompts.isEmpty else {
            throw .invalidRequestStructure(details: "quality capture requires at least one prompt")
        }
        var samples: [QuantQualityReferenceSample] = []
        samples.reserveCapacity(prompts.count)
        var effectiveTopK = config.topK
        for prompt in prompts {
            guard self.container === container, modelEpoch == epoch else { throw .modelNotLoaded }
            let captured = try await runQualityStep(container: container, label: "quality capture '\(prompt.id)'") { context in
                try QuantQualitySuite.captureTeacherForcedSample(prompt: prompt, context: context, config: config)
            }
            guard self.container === container, modelEpoch == epoch else { throw .modelNotLoaded }
            effectiveTopK = captured.effectiveTopK
            samples.append(captured.sample)
        }
        let header = QuantQualityReferenceHeader(
            modelID: config.modelID,
            revision: config.revision,
            tokenizerSHA256: config.tokenizerSHA256,
            promptSetSHA256: promptSet.canonicalSHA256(),
            topK: effectiveTopK,
            bosPrepended: config.prependBOS
        )
        let artifact = QuantQualityReferenceArtifact(header: header, samples: samples)
        try artifact.validate()
        return artifact
    }

    public func scoreQualityReference(
        _ reference: QuantQualityReferenceArtifact,
        config: QuantQualityScoreConfig
    ) async throws(BasaltError) -> QuantQualityReport {
        guard let container else { throw .modelNotLoaded }
        let epoch = modelEpoch
        try reference.validate()
        guard config.chunkSize >= 1 else {
            throw .invalidRequestStructure(details: "quality scoring requires positive chunkSize")
        }
        let samples = config.limit.map { Array(reference.samples.prefix($0)) } ?? reference.samples
        guard !samples.isEmpty else {
            throw .invalidRequestStructure(details: "quality scoring requires at least one sample")
        }
        let tokenizerStatus = try await verifyQualityTokenizer(reference: reference, samples: samples, config: config)
        guard self.container === container, modelEpoch == epoch else { throw .modelNotLoaded }
        let parameters = resolveQualityKVParameters(config.kv)
        let started = Date()
        var scorer = QuantQualityScorer()
        for sample in samples {
            guard self.container === container, modelEpoch == epoch else { throw .modelNotLoaded }
            let observations = try await runQualityStep(container: container, label: "quality score '\(sample.id)'") { context in
                try QuantQualitySuite.scoreSample(sample, context: context, parameters: parameters, chunkSize: config.chunkSize)
            }
            guard self.container === container, modelEpoch == epoch else { throw .modelNotLoaded }
            try scorer.add(sample: sample, observations: observations)
        }
        let kvActive = parameters.kvBits != nil || parameters.kvScheme != nil
        let kvDesc = QuantQualityKVDescriptor(
            bits: kvActive ? (config.kv.precision?.description ?? configuration.kvPrecision?.description) : nil,
            scheme: parameters.kvScheme ?? (parameters.kvBits != nil ? "affine" : nil)
        )
        return QuantQualityReport(
            pack: config.packID,
            header: reference.header,
            kv: kvDesc,
            tokenizerCheck: tokenizerStatus,
            elapsedSeconds: Date().timeIntervalSince(started),
            scorer: scorer
        )
    }

    private func runQualityStep<T: Sendable>(
        container: ModelContainer,
        label: String,
        body: @Sendable @escaping (ModelContext) throws -> T
    ) async throws(BasaltError) -> T {
        do {
            try Task.checkCancellation()
            return try await container.performEvaluating(nonSendable: ()) { context, _ in
                try body(context)
            }
        } catch let error as BasaltError {
            throw error
        } catch is CancellationError {
            throw .cancelled
        } catch {
            throw .inferenceError("\(label): \(Self.briefly(error))")
        }
    }

    private func resolveQualityKVParameters(_ kv: QuantQualityScoreKVOptions) -> GenerateParameters {
        var parameters = GenerateParameters()
        let activePrecision = kv.precision ?? configuration.kvPrecision
        parameters.kvBits = modelFacts.capabilities.kvBits(activePrecision)
        parameters.kvScheme = modelFacts.capabilities.kvScheme(activePrecision)
        if modelFacts.capabilities.allows(.kvQuantization),
           let scheme = kv.schemeOverride?.lowercased(), !scheme.isEmpty {
            if scheme == "affine" {
                parameters.kvScheme = nil
            } else {
                parameters.kvBits = nil
                parameters.kvScheme = scheme
            }
        }
        parameters.quantizedKVStart = kv.quantizedKVStart
        return parameters
    }

    private func validateCaptureConfig(_ config: QuantQualityCaptureConfig) throws(BasaltError) {
        guard (1 ... 1024).contains(config.topK), config.continuationTokens >= 1, config.chunkSize >= 1 else {
            throw .invalidRequestStructure(details: "quality capture requires topK in 1...1024 and positive continuationTokens and chunkSize")
        }
        guard !config.modelID.isEmpty, !config.revision.isEmpty, !config.tokenizerSHA256.isEmpty else {
            throw .invalidRequestStructure(details: "quality capture requires non-empty modelID, revision, and tokenizerSHA256")
        }
    }

    private func verifyQualityTokenizer(
        reference: QuantQualityReferenceArtifact,
        samples: [QuantQualityReferenceSample],
        config: QuantQualityScoreConfig
    ) async throws(BasaltError) -> String {
        if let directory = config.modelDirectory,
           QualityReference.tokenizerSha(modelDirectory: directory) == reference.header.tokenizerSHA256 {
            return "sha256 match"
        }
        let probe = Array(samples.prefix(3).map { $0.promptTokens.map(Int.init) })
        if try await tokenizerRoundTrips(probe) {
            return "tokenizer round-trip match"
        }
        guard config.allowTokenizerMismatch else {
            throw .modelConfigurationInvalid(
                path: config.packID,
                reason: "tokenizer differs from reference sha256 \(reference.header.tokenizerSHA256); pass --allow-tokenizer-mismatch to score anyway"
            )
        }
        return "mismatch allowed"
    }
}
