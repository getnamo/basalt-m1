import Foundation
import MLX
import MLXLMCommon
import BasaltCore
import BasaltWSC

struct WSCPrebuiltBatch: Sendable {
    let rows: [[Int32]]
    let sparse: WSCSparseLookupBatch
}

struct WSCPrebuiltDataset: Sendable {
    let train: [WSCPrebuiltBatch]
    let eval: [WSCPrebuiltBatch]
    let emptyEval: [WSCPrebuiltBatch]
    let domainCount: Int
    let replayCount: Int
}

extension WSCModeBTrainer {
    static func evaluatePrebuilt(
        model: any LanguageModel,
        batches: [WSCPrebuiltBatch],
        maxSeqLen: Int
    ) -> Float? {
        guard !batches.isEmpty else { return nil }
        var totalLoss: Double = 0
        var totalWeight: Double = 0
        for item in batches {
            let prepared = WSCPreparedSequenceBatch.make(sequences: item.rows, maxSeqLen: maxSeqLen)
            let batchWeight = Double(prepared.mask.sum().item(Float.self))
            guard batchWeight > 0 else { continue }
            let loss = Double(evaluateSingleBatch(model: model, batch: prepared, sparse: item.sparse))
            totalLoss += loss * batchWeight
            totalWeight += batchWeight
        }
        return totalWeight > 0 ? Float(totalLoss / totalWeight) : nil
    }

    static func runPrebuiltOnLoadedModel(
        model: any LanguageModel,
        dataset: WSCPrebuiltDataset,
        config: WSCModeBTrainConfig,
        saveTo directory: URL
    ) throws -> WSCModeBTrainResult {
        let appliedPath = try WSCResidualApplicator.apply(
            to: model,
            config: config.residualConfig,
            seed: config.seed
        )
        defer { _ = WSCResidualApplicator.revert(in: model) }
        guard let active = WSCResidualApplicator.activeLayer(in: model) else {
            throw BasaltError.inferenceError("wsc_residual: adapter layer missing after attach")
        }
        let hiddenSize = active.layer.adapter.hiddenSize
        let initialGate = active.layer.adapter.gate.item(Float.self)
        let initialEvalLoss = evaluatePrebuilt(model: model, batches: dataset.eval, maxSeqLen: config.maxSeqLen)
        let stepState = makeTrainingState(model: model, config: config)
        var lastLoss: Float = 0
        for item in dataset.train {
            try Task.checkCancellation()
            let prepared = WSCPreparedSequenceBatch.make(sequences: item.rows, maxSeqLen: config.maxSeqLen)
            lastLoss = try executeStep(
                model: model,
                batch: prepared,
                sparse: item.sparse,
                optimizer: stepState.optimizer,
                lossGrad: stepState.lossGrad
            )
        }
        let finalEvalLoss = evaluatePrebuilt(model: model, batches: dataset.eval, maxSeqLen: config.maxSeqLen)
        let finalEmptyLoss = evaluatePrebuilt(model: model, batches: dataset.emptyEval, maxSeqLen: config.maxSeqLen)
        return try savePrebuiltResult(
            model: model,
            gate: active.layer.adapter.gate,
            config: config,
            context: FinalizeContext(
                appliedPath: appliedPath,
                vocabSize: active.layer.adapter.vocabSize,
                hiddenSize: hiddenSize,
                initialGate: initialGate,
                initialEvalLoss: initialEvalLoss,
                lastLoss: lastLoss,
                domainRowsUsed: dataset.domainCount,
                replayRowsUsed: dataset.replayCount,
                saveDirectory: directory
            ),
            evalPair: (finalEvalLoss, finalEmptyLoss)
        )
    }

    private static func savePrebuiltResult(
        model: any LanguageModel,
        gate: MLXArray,
        config: WSCModeBTrainConfig,
        context: FinalizeContext,
        evalPair: (eval: Float?, empty: Float?)
    ) throws -> WSCModeBTrainResult {
        eval(gate)
        let finalGate = gate.item(Float.self)
        if let dir = context.saveDirectory {
            let adapterConfig = WSCResidualAdapterConfiguration(
                hiddenSize: context.hiddenSize,
                config: config.residualConfig,
                embedPath: context.appliedPath,
                bwstTokenizerSHA256Hex: config.bwstTokenizerSHA256Hex
            )
            try WSCResidualAdapterContainer.save(configuration: adapterConfig, model: model, to: dir)
        }
        return WSCModeBTrainResult(
            embedPath: context.appliedPath,
            stepsRun: config.iterations,
            finalLoss: context.lastLoss,
            initialEvalLoss: context.initialEvalLoss,
            finalEvalLoss: evalPair.eval,
            finalEmptyTableEvalLoss: evalPair.empty,
            initialGateValue: context.initialGate,
            finalGateValue: finalGate,
            replayRowsUsed: context.replayRowsUsed,
            domainRowsUsed: context.domainRowsUsed,
            savedDirectoryPath: context.saveDirectory?.path
        )
    }
}

extension MLXInferenceEngine {
    public func trainWSCModeBAdapter(
        bwstURL: URL,
        corpus: WSCModeBCorpus,
        config explicitConfig: WSCModeBTrainConfig = WSCModeBTrainConfig(),
        saveTo directory: URL,
        expectedTokenizerSHA256: [UInt8]? = nil
    ) async throws -> WSCModeBTrainResult {
        guard let container else { throw BasaltError.modelNotLoaded }
        let epoch = modelEpoch
        var config = explicitConfig
        try config.validate()
        let usableDomain = corpus.domain.filter { $0.count >= 2 }
        let usableReplay = corpus.replay.filter { $0.count >= 2 }
        let usableEval = corpus.eval.filter { $0.count >= 2 }
        guard !usableDomain.isEmpty else {
            throw BasaltError.invalidRequestStructure(
                details: "wsc_residual: domain training corpus has no sequences with >= 2 tokens"
            )
        }
        let archive = try BWSTArchive.open(
            url: bwstURL,
            expectedTokenizerSHA256: expectedTokenizerSHA256,
            validation: .full
        )
        defer { await archive.close() }
        let modelVocabSize = try await container.perform { context in
            try WSCResidualApplicator.findPrimaryEmbedding(in: context.model).1.shape.0
        }
        guard epoch == modelEpoch, self.container != nil else { throw BasaltError.modelNotLoaded }
        let vocabSize = min(modelVocabSize, Int(archive.header.vocabSize))
        config.bwstTokenizerSHA256Hex = archive.header.tokenizerSHA256
            .map { String(format: "%02x", $0) }
            .joined()
        let frozenConfig = config
        let source = WSCLookupSource.archive(archive)
        let dataset = try await Self.buildTrainingDataset(
            corpus: WSCModeBCorpus(domain: usableDomain, replay: usableReplay, eval: usableEval),
            vocabSize: vocabSize,
            source: source,
            config: frozenConfig
        )
        await archive.close()
        guard epoch == modelEpoch, let activeContainer = self.container else {
            throw BasaltError.modelNotLoaded
        }
        return try await activeContainer.perform { context in
            try WSCModeBTrainer.runPrebuiltOnLoadedModel(
                model: context.model,
                dataset: dataset,
                config: frozenConfig,
                saveTo: directory
            )
        }
    }

    private static func buildTrainingDataset(
        corpus: WSCModeBCorpus,
        vocabSize: Int,
        source: WSCLookupSource,
        config: WSCModeBTrainConfig
    ) async throws -> WSCPrebuiltDataset {
        var schedule = WSCReplayBatchSchedule(
            domainRows: corpus.domain,
            replayRows: corpus.replay,
            replayFraction: config.residualConfig.replayFraction,
            seed: config.seed
        )
        var trainBatches: [WSCPrebuiltBatch] = []
        trainBatches.reserveCapacity(config.iterations)
        for stepIndex in 0 ..< config.iterations {
            try Task.checkCancellation()
            let chosen = schedule.nextBatch(size: config.batchSize)
            let prepared = WSCPreparedSequenceBatch.make(sequences: chosen, maxSeqLen: config.maxSeqLen)
            let dropoutSeed = config.seed &+ UInt64(stepIndex) &* 0x9E37_79B9_7F4A_7C15
            let sparse = try await WSCModeBTrainer.buildSparseBatch(
                tokens: prepared.inputTokens,
                source: source,
                vocabSize: vocabSize,
                config: config.residualConfig,
                dropoutSeed: dropoutSeed
            )
            trainBatches.append(WSCPrebuiltBatch(rows: chosen, sparse: sparse))
        }
        let evalPair = try await buildEvalBatches(
            sequences: corpus.eval,
            vocabSize: vocabSize,
            source: source,
            config: config
        )
        return WSCPrebuiltDataset(
            train: trainBatches,
            eval: evalPair.eval,
            emptyEval: evalPair.emptyEval,
            domainCount: schedule.domainCount,
            replayCount: schedule.replayCount
        )
    }

    private static func buildEvalBatches(
        sequences: [[Int32]],
        vocabSize: Int,
        source: WSCLookupSource,
        config: WSCModeBTrainConfig
    ) async throws -> (eval: [WSCPrebuiltBatch], emptyEval: [WSCPrebuiltBatch]) {
        var evalConfig = config.residualConfig
        evalConfig.tableDropout = 0
        var evalBatches: [WSCPrebuiltBatch] = []
        var emptyEvalBatches: [WSCPrebuiltBatch] = []
        for start in stride(from: 0, to: sequences.count, by: config.batchSize) {
            let end = min(sequences.count, start + config.batchSize)
            let chunk = Array(sequences[start ..< end])
            let prepared = WSCPreparedSequenceBatch.make(sequences: chunk, maxSeqLen: config.maxSeqLen)
            let sparse = try await WSCModeBTrainer.buildSparseBatch(
                tokens: prepared.inputTokens,
                source: source,
                vocabSize: vocabSize,
                config: evalConfig,
                dropoutSeed: nil
            )
            let empty = try await WSCModeBTrainer.buildSparseBatch(
                tokens: prepared.inputTokens,
                source: .none,
                vocabSize: vocabSize,
                config: evalConfig,
                dropoutSeed: nil
            )
            evalBatches.append(WSCPrebuiltBatch(rows: chunk, sparse: sparse))
            emptyEvalBatches.append(WSCPrebuiltBatch(rows: chunk, sparse: empty))
        }
        return (evalBatches, emptyEvalBatches)
    }
}
