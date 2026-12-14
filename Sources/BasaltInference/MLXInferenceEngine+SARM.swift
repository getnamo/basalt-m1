import Foundation
import MLX
import MLXLMCommon
import BasaltCore

extension MLXInferenceEngine {
    public func trainSARM(_ config: SARMTrainConfig) async throws(BasaltError) -> SARMTrainReport {
        guard let container else { throw .modelNotLoaded }
        guard !modelModified else {
            throw .invalidRequestStructure(details: "sarm: an overlay or weights delta changes the live model; undo it before training")
        }
        try config.validate(prefix: "sarm")
        let directory = try adapterDirectory(config.output)
        let pairs = try PreferencePairsLoader.load(from: config.pairsPath)
        let epoch = modelEpoch
        let report = try await Self.labRun(container, "SARM training") { context in
            try SARMTrainer.train(pairs: pairs, config: config, directory: directory, context: context).report
        }
        guard self.container === container, modelEpoch == epoch else {
            throw .inferenceError("sarm: the model changed during training; the SARM head in \(directory.path) belongs to the previous model")
        }
        return report
    }

    public func runSARMAttribute(_ request: SARMAttributeRequest) async throws(BasaltError) -> SARMFeatureAttribution {
        guard let container else { throw .modelNotLoaded }
        try request.validate(prefix: "sarm")
        let canonicalPath = Self.canonicalHeadPath(request.headPath)
        let reqOverrides = try SARMFeatureOverrideParser.validate(request.overrides, prefix: "sarm")
        for _ in 0 ..< 4 {
            let epoch = modelEpoch
            let generation = sarmSteerOverrides.generation
            var mergedOverrides = (sarmSteerOverrides.epoch == epoch ? sarmSteerOverrides.byHead[canonicalPath] : nil) ?? [:]
            for (idx, val) in reqOverrides {
                mergedOverrides[idx] = val
            }
            let effectiveOverrides = mergedOverrides
            let attribution = try await Self.labRun(container, "SARM attribution") { context in
                try Self.attributeWithSARM(
                    headPath: request.headPath,
                    request: request,
                    overrides: effectiveOverrides,
                    context: context
                )
            }
            guard self.container === container, modelEpoch == epoch else {
                throw .inferenceError("sarm: the model changed while running SARM attribution; retry")
            }
            if sarmSteerOverrides.epoch == epoch, sarmSteerOverrides.generation == generation {
                return attribution
            }
        }
        throw .inferenceError("sarm: steering state changed concurrently while running SARM attribution; retry")
    }

    public func runSARMSteer(_ request: SARMSteerRequest) async throws(BasaltError) -> SARMSteerReport {
        guard let container else { throw .modelNotLoaded }
        try request.validate(prefix: "sarm")
        let canonicalPath = Self.canonicalHeadPath(request.headPath)
        let newOverrides = request.clear ? [:] : try SARMFeatureOverrideParser.validate(request.overrides, prefix: "sarm")
        for _ in 0 ..< 4 {
            let epoch = modelEpoch
            if sarmSteerOverrides.epoch != epoch {
                sarmSteerOverrides = (epoch: epoch, generation: sarmSteerOverrides.generation &+ 1, byHead: [:])
            }
            let generation = sarmSteerOverrides.generation
            let previousOverrides = sarmSteerOverrides.byHead[canonicalPath] ?? [:]
            let outcome = try await Self.labRun(container, "SARM steering") { context in
                try Self.evaluateSARMSteer(
                    headPath: request.headPath,
                    previousOverrides: previousOverrides,
                    newOverrides: newOverrides,
                    request: request,
                    context: context
                )
            }
            guard self.container === container, modelEpoch == epoch, sarmSteerOverrides.epoch == epoch else {
                throw .inferenceError("sarm: the model changed while applying SARM steering; retry")
            }
            guard sarmSteerOverrides.generation == generation else {
                continue
            }
            sarmSteerOverrides.generation &+= 1
            if request.clear || newOverrides.isEmpty {
                sarmSteerOverrides.byHead.removeValue(forKey: canonicalPath)
            } else {
                sarmSteerOverrides.byHead[canonicalPath] = newOverrides
            }
            let sortedApplied = newOverrides.sorted { $0.key < $1.key }.map { SARMFeatureOverride(index: $0.key, value: $0.value) }
            return SARMSteerReport(
                headPath: canonicalPath,
                appliedOverrides: sortedApplied,
                activeOverrideCount: sarmSteerOverrides.byHead[canonicalPath]?.count ?? 0,
                modelEpoch: UInt64(max(0, epoch.rawValue)),
                before: outcome.before,
                after: outcome.after
            )
        }
        throw .inferenceError("sarm: steering state changed concurrently while applying SARM steering; retry")
    }
}

private extension MLXInferenceEngine {
    static func canonicalHeadPath(_ raw: String) -> String {
        let expanded = (raw as NSString).expandingTildeInPath
        let url = URL(fileURLWithPath: expanded).resolvingSymlinksInPath().standardizedFileURL
        return url.pathExtension == "safetensors" ? url.deletingLastPathComponent().path : url.path
    }

    static func attributeWithSARM(
        headPath: String,
        request: SARMAttributeRequest,
        overrides: [Int: Float],
        context: ModelContext
    ) throws -> SARMFeatureAttribution {
        let (norm, hiddenDim) = try ForwardHiddenExtractor.validateSupport(model: context.model, prefix: "sarm")
        let head = try SARMRewardHead.load(from: headPath, expectedInputDim: hiddenDim)
        let tokens = try tokenizeSARMInput(
            prompt: request.prompt,
            response: request.response,
            maxSeqLen: request.maxSeqLen,
            context: context
        )
        let hidden = try ForwardHiddenExtractor.lastTokenHidden(model: context.model, norm: norm, tokens: tokens)
        let result = try head.scoreWithAttribution(hidden, overrides: overrides, topK: request.topK)
        Memory.clearCache()
        return result
    }

    static func evaluateSARMSteer(
        headPath: String,
        previousOverrides: [Int: Float],
        newOverrides: [Int: Float],
        request: SARMSteerRequest,
        context: ModelContext
    ) throws -> (before: SARMFeatureAttribution?, after: SARMFeatureAttribution?) {
        let (norm, hiddenDim) = try ForwardHiddenExtractor.validateSupport(model: context.model, prefix: "sarm")
        let head = try SARMRewardHead.load(from: headPath, expectedInputDim: hiddenDim)
        _ = try SARMFeatureOverrideParser.validate(request.overrides, saeDim: head.saeDim, prefix: "sarm")
        guard let prompt = request.prompt, !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return (nil, nil)
        }
        let tokens = try tokenizeSARMInput(prompt: prompt, response: request.response, maxSeqLen: request.maxSeqLen, context: context)
        let hidden = try ForwardHiddenExtractor.lastTokenHidden(model: context.model, norm: norm, tokens: tokens)
        let before = try head.scoreWithAttribution(hidden, overrides: previousOverrides, topK: request.topK)
        let after = try head.scoreWithAttribution(hidden, overrides: newOverrides, topK: request.topK)
        Memory.clearCache()
        return (before, after)
    }

    static func tokenizeSARMInput(
        prompt: String,
        response: String?,
        maxSeqLen: Int,
        context: ModelContext
    ) throws -> [Int] {
        var ids = try MLXInferenceEngine.labPrompt(prompt, context)
        if let response, !response.isEmpty {
            ids.append(contentsOf: context.tokenizer.encode(text: response, addSpecialTokens: false))
        }
        let trimmed = Array(ids.prefix(maxSeqLen))
        let vocab = MLXInferenceEngine.vocabularySize(context.model)
        guard !trimmed.isEmpty, trimmed.allSatisfy({ $0 >= 0 && $0 < vocab }) else {
            throw BasaltError.invalidRequestStructure(details: "sarm: prompt tokenized to empty or out-of-vocabulary sequence")
        }
        return trimmed
    }
}
