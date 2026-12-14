import Foundation
import MLX
import MLXNN
import MLXLLM
import MLXLMCommon
import MLXEmbedders
import MLXOptimizers
import BasaltCore

extension MLXInferenceEngine {
    static let jepaProjection = 512
    static let jepaHidden = 2048
    static let jepaSlices = 1024
    static let jepaBatchScenes = 1...1024
    static let jepaSequence = 4...512

    public static func isEmbedderOnlyModel(at directory: URL) -> Bool {
        let resolved = directory.resolvingSymlinksInPath()
        let modelType = ModelCache.config(at: resolved)?["model_type"] as? String ?? ""
        return LeJEPABackbone.isEmbedderOnlyModelType(modelType)
    }

    public func trainJEPA(_ request: LeJEPATrainRequest) async throws(BasaltError) -> LeJEPATrainReport {
        guard let container else { throw .modelNotLoaded }
        try Self.validate(request)
        let dataset = try GoodViewDataset.load(from: request.datasetPath)
        let directory = try adapterDirectory(request.output)
        let report = try await Self.labRun(container, "JEPA training") { context in
            try Self.trainJEPA(request, dataset: dataset, directory: directory, context: context)
        }
        guard self.container === container else { throw .inferenceError("the model changed during JEPA training; the adapter in \(directory.path) is saved but belongs to the previous model") }
        return report
    }

    public static func trainEmbedderJEPA(
        _ request: LeJEPATrainRequest,
        modelDirectory: URL
    ) async throws(BasaltError) -> LeJEPATrainReport {
        try Self.validate(request)
        let dataset = try GoodViewDataset.load(from: request.datasetPath)
        let resolvedDir = modelDirectory.resolvingSymlinksInPath()
        let directory = try resolveEmbedderAdapterDirectory(output: request.output, modelDirectory: resolvedDir)
        let container: EmbedderModelContainer
        do {
            container = try await EmbedderModelFactory.shared.loadContainer(from: resolvedDir, using: DefaultTokenizerLoader())
        } catch {
            throw .modelConfigurationInvalid(path: resolvedDir.path, reason: error.localizedDescription)
        }
        do {
            return try await container.perform { context in
                try withError {
                    try Self.trainJEPAModel(
                        request, dataset: dataset, directory: directory,
                        model: context.model, tokenizer: context.tokenizer)
                }
            }
        } catch {
            throw labFailure(error, "JEPA training")
        }
    }

    public static func validate(_ request: LeJEPATrainRequest) throws(BasaltError) {
        func refused(_ reason: String) -> BasaltError { .invalidRequestStructure(details: "train_jepa: \(reason)") }
        guard trainingRanks.contains(request.rank) else { throw refused("rank must be in \(trainingRanks)") }
        guard trainingIterations.contains(request.iterations) else { throw refused("iterations must be in \(trainingIterations)") }
        guard jepaBatchScenes.contains(request.batchSize) else { throw refused("batchSize must be in \(jepaBatchScenes)") }
        guard jepaSequence.contains(request.maxSeqLen) else { throw refused("maxSeqLen must be in \(jepaSequence)") }
        guard request.learningRate.isFinite, request.learningRate > 0, request.learningRate <= 1 else { throw refused("learningRate must be in (0, 1]") }
        guard request.weightDecay.isFinite, request.weightDecay >= 0 else { throw refused("weightDecay must be finite and non-negative") }
        guard request.warmupRatio.isFinite, (0 ... 1).contains(request.warmupRatio) else { throw refused("warmupRatio must be in [0, 1]") }
        guard request.lambda.isFinite, request.lambda >= 0 else { throw refused("lambda must be finite and non-negative") }
        guard request.maxGradNorm.isFinite, request.maxGradNorm > 0 else { throw refused("maxGradNorm must be finite and positive") }
        guard request.servedSigReg.isFinite, request.servedSigReg >= 0 else { throw refused("servedSigReg must be finite and non-negative") }
        guard (request.loraTopLayers ?? 1) >= 1, request.loraTopLayers == nil || request.layers == nil else { throw refused("loraTopLayers must be positive and is exclusive with layers") }
        try request.effectiveOptimizerOptions.validateAdapterCompatible(prefix: "train_jepa")
    }

    static func jepaSchedule(_ request: LeJEPATrainRequest) -> (Int) -> Float {
        let warmup = max(1, Int(Float(request.iterations) * request.warmupRatio))
        return joinSchedules(
            [linearSchedule(0, end: request.learningRate, steps: warmup),
             cosineDecay(request.learningRate, decaySteps: max(1, request.iterations - warmup))],
            boundaries: [warmup])
    }

    static func jepaScenes(_ scenes: [GoodViewScene], batchSize: Int, step: Int) -> [GoodViewScene] {
        let size = min(batchSize, scenes.count)
        return (0 ..< size).map { scenes[(step * size + $0) % scenes.count] }
    }
}

extension MLXInferenceEngine {
    struct JEPAProbeTelemetry {
        let projectedRank: Int?
        let servedEffectiveRank: Double?
        let servedEppsPulley: Double?
    }

    static func embeddingRank(_ head: JEPAHead, _ batch: GoodViewBatch) -> Int? {
        probeTelemetry(head, batch).projectedRank
    }

    static func probeTelemetry(_ head: JEPAHead, _ batch: GoodViewBatch) -> JEPAProbeTelemetry {
        let (embeddings, projected) = head(batch.inputIds, attentionMask: batch.attentionMask)
        eval(embeddings, projected)
        let projectedRank = (try? WeightSpectrum.measure(rows: projected.dim(0), columns: projected.dim(1)) { projected[$0] })?.rank
        let norms = MLX.maximum(MLX.sqrt(MLX.sum(embeddings * embeddings, axis: -1, keepDims: true)), MLXArray(Float(1e-9)))
        let unitServed = embeddings / norms
        eval(unitServed)
        let isotropy = try? EmbeddingIsotropy.measure(unitServed, sliceCount: min(jepaSlices, 256), seed: 42)
        return JEPAProbeTelemetry(
            projectedRank: projectedRank,
            servedEffectiveRank: isotropy?.effectiveRank,
            servedEppsPulley: isotropy?.eppsPulley)
    }

    static func trainJEPA(
        _ request: LeJEPATrainRequest, dataset: GoodViewDataset, directory: URL, context: ModelContext
    ) throws -> LeJEPATrainReport {
        try trainJEPAModel(request, dataset: dataset, directory: directory, model: context.model, tokenizer: context.tokenizer)
    }

    static func trainJEPAModel(
        _ request: LeJEPATrainRequest,
        dataset: GoodViewDataset,
        directory: URL,
        model: Module,
        tokenizer: any MLXLMCommon.Tokenizer
    ) throws -> LeJEPATrainReport {
        let effectiveMaxSeqLen = (model as? any EmbeddingModel)?.maxPositionEmbeddings.map { min(request.maxSeqLen, $0) } ?? request.maxSeqLen
        let collator = GoodViewCollator(maxSeqLen: effectiveMaxSeqLen)
        let encode: (String) -> [Int] = { tokenizer.encode(text: $0, addSpecialTokens: true) }
        var rng = SplitMix64(seed: 0)
        let probe = try collator.collate(scenes: jepaScenes(dataset.scenes, batchSize: request.batchSize, step: 0), encode: encode, rng: &rng)
        guard let hidden = LeJEPABackbone.encode(
            model: model, inputIds: probe.inputIds[0 ..< 1],
            attentionMask: probe.attentionMask[0 ..< 1], isCausal: request.isCausal
        ).hiddenStates else {
            throw BasaltError.invalidRequestStructure(details: "train_jepa: this architecture has no attention-only encoder path (hybrid and recurrent layers are not supported)")
        }
        let usesQKClip = request.effectiveOptimizerOptions.kind == .muonclip
        if usesQKClip { try QKClipController.validateModelSupport(for: model, prefix: "train_jepa") }
        let keys = QKClipController.targetKeysIfNeeded(for: model, usesQKClip: usesQKClip)
        let configuration = try attachLoRA(to: model, layers: loraLayers(request, model: model), rank: request.rank, keys: keys)
        var qkRestore: QKClipTrainableRestore?
        defer {
            qkRestore?.restore()
            detachLoRA(from: model)
        }
        if usesQKClip { qkRestore = try QKClipController.prepareTrainableTargets(in: model, prefix: "train_jepa") }
        let head = JEPAHead(
            backbone: model, inputDim: hidden.dim(-1), hiddenDim: jepaHidden, outputDim: jepaProjection,
            isCausal: request.isCausal, poolingStrategy: .mean)
        eval(head)
        head.projector.train(false)
        let before = probeTelemetry(head, probe)
        head.projector.train()
        var history = try jepaSteps(request, dataset: dataset, collator: collator, encode: encode, head: head)
        head.projector.train(false)
        let after = probeTelemetry(head, probe)
        applyProbeTelemetry(&history, before: before, after: after)
        try saveJEPAArtifacts(model: model, head: head, configuration: configuration, isCausal: request.isCausal, directory: directory)
        history.adapterDirectory = directory.path
        history.projectorPath = directory.appending(component: "jepa_projector.safetensors").path
        return history
    }
}

extension MLXInferenceEngine {
    static func jepaSteps(
        _ request: LeJEPATrainRequest, dataset: GoodViewDataset, collator: GoodViewCollator, encode: (String) -> [Int], head: JEPAHead
    ) throws -> LeJEPATrainReport {
        let views = GoodViewCollator.totalViewsPerScene
        let loss = LeJEPALoss(baseLambda: request.lambda, referenceSamples: request.batchSize * views, sliceCount: jepaSlices, viewsPerScene: views)
        let optimizer = TrainingOptimizerFactory.make(options: request.effectiveOptimizerOptions, learningRate: request.learningRate)
        if optimizer.usesQKClip {
            try QKClipController.validateTrainableSupport(for: head.backbone, prefix: "train_jepa")
        }
        let schedule = jepaSchedule(request)
        let step = valueAndGrad(model: head) { head, arrays in
            let (embeddings, projected) = head(arrays[0], attentionMask: arrays[1])
            let out = loss(projected, directions: arrays[2])
            guard arrays.count > 3 else { return [out.total, out.invariance, out.sigReg] }
            let served = loss.sigRegLoss(LeJEPALoss.servedSpace(embeddings), directions: arrays[3])
            return [out.total + MLXArray(request.servedSigReg) * served, out.invariance, out.sigReg, served]
        }
        var report = LeJEPATrainReport()
        var served: [Float] = []
        for index in 0 ..< request.iterations {
            try Task.checkCancellation()
            let seed = UInt64(index) &+ 42
            var rng = SplitMix64(seed: seed)
            let batch = try collator.collate(scenes: jepaScenes(dataset.scenes, batchSize: request.batchSize, step: index), encode: encode, rng: &rng)
            let directions = LeJEPALoss.unitDirections(projDim: jepaProjection, sliceCount: jepaSlices, seed: seed)
            let (values, gradients) = step(head, [batch.inputIds, batch.attentionMask, directions] + servedDirections(request, head: head, seed: seed))
            let (clipped, norm) = clipGradNorm(gradients: gradients, maxNorm: request.maxGradNorm)
            eval(values, norm)
            let total = values[0].item(Float.self)
            guard total.isFinite, norm.item(Float.self).isFinite else {
                throw BasaltError.inferenceError(
                    "train_jepa: the loss or its gradient became non-finite at step \(index) (loss \(total), invariance \(values[1].item(Float.self)), "
                        + "SIGReg \(values[2].item(Float.self)), gradient norm \(norm.item(Float.self))); "
                        + "the steps before it: loss \(report.losses.suffix(4)), gradient norm \(report.gradNorms.suffix(4)); nothing was saved")
            }
            optimizer.learningRate = schedule(index)
            optimizer.update(model: head, gradients: clipped)
            eval(head, optimizer)
            if optimizer.usesQKClip {
                QKClipController.measureAndClip(model: head.backbone, inputs: batch.inputIds, isCausal: request.isCausal, options: optimizer.options)
            }
            report.losses.append(total)
            report.invarianceLosses.append(values[1].item(Float.self))
            report.sigRegLosses.append(values[2].item(Float.self))
            report.gradNorms.append(norm.item(Float.self))
            served += values.dropFirst(3).map { $0.item(Float.self) }
        }
        var result = LeJEPATrainReport(
            losses: reported(report.losses), invarianceLosses: reported(report.invarianceLosses),
            sigRegLosses: reported(report.sigRegLosses), gradNorms: reported(report.gradNorms))
        result.servedSigRegLosses = served.isEmpty ? nil : reported(served)
        return result
    }

    static func applyProbeTelemetry(
        _ history: inout LeJEPATrainReport,
        before: JEPAProbeTelemetry,
        after: JEPAProbeTelemetry
    ) {
        history.embeddingRankBefore = before.projectedRank
        history.embeddingRankAfter = after.projectedRank
        history.servedEffectiveRankBefore = before.servedEffectiveRank
        history.servedEffectiveRankAfter = after.servedEffectiveRank
        history.servedEppsPulleyBefore = before.servedEppsPulley
        history.servedEppsPulleyAfter = after.servedEppsPulley
        history.rankCollapseGuardTriggered = LeJEPAEvalCore.evaluateRankCollapseGuard(
            projectedBefore: before.projectedRank,
            projectedAfter: after.projectedRank,
            effectiveBefore: before.servedEffectiveRank,
            effectiveAfter: after.servedEffectiveRank)
    }

    static func saveJEPAArtifacts(
        model: Module,
        head: JEPAHead,
        configuration: LoRAConfiguration,
        isCausal: Bool,
        directory: URL
    ) throws {
        try withTaskCancellationShield {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            try JSONEncoder().encode(configuration).write(to: directory.appending(component: "adapter_config.json"))
            try JSONEncoder().encode(LeJEPAAdapterMode(isCausal: isCausal))
                .write(to: directory.appending(component: LeJEPAAdapterMode.fileName))
            try LoRATrain.saveLoRAWeights(model: model, url: directory.appending(component: "adapters.safetensors"))
            try MLX.save(arrays: Dictionary(uniqueKeysWithValues: head.projector.parameters().flattened()), url: directory.appending(component: "jepa_projector.safetensors"))
        }
    }

    static func resolveEmbedderAdapterDirectory(output: String?, modelDirectory: URL) throws(BasaltError) -> URL {
        let fingerprint = PromptCacheDiskStore.fingerprint(modelDirectory: modelDirectory)
        let stamp = String(Int(Date().timeIntervalSince1970 * 1000))
        let directory = output.map { URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath) }
            ?? FileManager.default.homeDirectoryForCurrentUser.appending(path: ".basalt/adapters/\(fingerprint)/\(stamp)")
        guard !Self.isInside(directory, modelDirectory) else {
            throw .invalidRequestStructure(details: "train: the adapter is never written next to the source weights; choose an output outside \(modelDirectory.path)")
        }
        guard !FileManager.default.fileExists(atPath: directory.path) else {
            throw .invalidRequestStructure(details: "train: \(directory.path) already exists; the adapter goes to a new directory, nothing is overwritten")
        }
        return directory
    }

    static func loraLayers(_ request: LeJEPATrainRequest, model: Module) -> [Int]? {
        guard let top = request.loraTopLayers else { return request.layers }
        let count = loraBlocks(of: model).count
        return Array(max(0, count - top) ..< count)
    }

    static func servedDirections(_ request: LeJEPATrainRequest, head: JEPAHead, seed: UInt64) -> [MLXArray] {
        guard request.servedSigReg > 0 else { return [] }
        return [LeJEPALoss.unitDirections(projDim: head.projector.inputDim, sliceCount: jepaSlices, seed: seed)]
    }
}
