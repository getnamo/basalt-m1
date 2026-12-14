import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXOptimizers

struct FullRankOutcome: Sendable {
    let losses: [Float]
    let nllBefore: Float
    let nllAfter: Float
    let tooLong: Int
    let resumedAt: Int?
    let trainableParams: Int
    let layerIndices: [Int]
    let digest: String
    let stabilitySummary: TrainingStabilitySummary?
    let qkClipCurve: [QKClipStepRecord]?
}

struct FullRankTrainInput: Sendable {
    let split: PreparedCorpusSplit
    let markers: ThinkingMarkers
    let request: CorpusTrainRequest
    let directory: URL
    let fingerprint: String
    let stepHook: (@Sendable (Int) throws -> Void)?

    init(
        split: PreparedCorpusSplit,
        markers: ThinkingMarkers,
        request: CorpusTrainRequest,
        directory: URL,
        fingerprint: String,
        stepHook: (@Sendable (Int) throws -> Void)? = nil
    ) {
        self.split = split
        self.markers = markers
        self.request = request
        self.directory = directory
        self.fingerprint = fingerprint
        self.stepHook = stepHook
    }
}

struct FullRankSession {
    let request: CorpusTrainRequest
    let optimizer: TrainingOptimizer
    let directory: URL
    let checkpointDir: URL
    let paramCount: Int
    let layerIndices: [Int]
    let ulmfit: ULMFiTController?
    let allCandidateKeys: Set<String>
}

public enum FullRankTrainer {
    static func trainCorpus(
        split: PreparedCorpusSplit,
        markers: ThinkingMarkers,
        request: CorpusTrainRequest,
        directory: URL,
        steps: AdapterSteps
    ) async throws(BasaltError) -> FullRankOutcome {
        let ticket = try await steps.enter()
        let what = steps.what
        let input = FullRankTrainInput(
            split: split,
            markers: markers,
            request: request,
            directory: directory,
            fingerprint: steps.fingerprint
        )
        return try await performLocked(ticket: ticket, steps: steps) { () async throws(BasaltError) in
            let container = steps.container
            let outcome = await container.perform { context -> Result<FullRankOutcome, BasaltError> in
                do {
                    return .success(try trainSync(input, context: context))
                } catch let err as BasaltError {
                    return .failure(err)
                } catch {
                    return .failure(MLXInferenceEngine.labFailure(error, what))
                }
            }
            return try outcome.get()
        }
    }

    private static func performLocked<R>(
        ticket: Int?,
        steps: AdapterSteps,
        body: () async throws(BasaltError) -> R
    ) async throws(BasaltError) -> R {
        do {
            let result = try await body()
            await steps.leave(ticket)
            return result
        } catch {
            await steps.leave(ticket)
            throw error
        }
    }

    static func trainSync(_ input: FullRankTrainInput, context: ModelContext) throws -> FullRankOutcome {
        let rows = try CorpusAdapterRunner.prepareRows(
            split: input.split, markers: input.markers, request: input.request, context: context
        )
        let selection = try configureTrainableParameters(
            in: context.model, layers: input.request.layers, prefix: "train"
        )
        if input.request.effectiveOptimizerOptions.kind == .muonclip {
            try QKClipController.validateModelSupport(for: context.model, prefix: "train")
        }
        let digest = AdapterProgress.digest(rows.train + rows.heldOut)
        var identity = AdapterProgress(input.request, model: input.fingerprint, data: digest, layerCount: selection.layerCount)
        let candidateKeys = Set(context.model.trainableParameters().flattened().map(\.0))
        let (ulmfitController, optimizer) = ULMFiTController.makeSession(
            config: input.request.ulmfit,
            layerCount: selection.layerCount,
            totalSteps: input.request.iterations,
            learningRate: input.request.learningRate,
            options: input.request.effectiveOptimizerOptions
        )
        let session = FullRankSession(
            request: input.request,
            optimizer: optimizer,
            directory: input.directory,
            checkpointDir: AdapterCheckpoint.directory(in: input.directory),
            paramCount: selection.paramCount,
            layerIndices: selection.layerIndices,
            ulmfit: ulmfitController,
            allCandidateKeys: candidateKeys
        )
        var keepCheckpointOnExit = input.request.checkpointEvery > 0 || input.request.resume
        defer { cleanupModel(context.model, session: session, keepCheckpoint: keepCheckpointOnExit) }
        var progress = try initializeOrResume(context: context, rows: rows, identity: &identity, session: session)
        let resumedAt = input.request.resume ? progress.step : nil
        let oracleHook = UMAOracleTrainingHook.wrapFullRankStepHook(
            model: context.model, rows: rows.train, batchSize: input.request.batchSize, inner: input.stepHook
        )
        let loop = try runLoop(
            context: context, rows: rows.train, session: session,
            progress: &progress, keepCheckpointOnExit: &keepCheckpointOnExit, stepHook: oracleHook
        )
        session.ulmfit?.restorePEFTUnfrozen(model: context.model, peftKeys: session.allCandidateKeys)
        let nllAfter = MLXInferenceEngine.nll(rows.heldOut, context.model)
        try exportDeltas(context: context, session: session)
        keepCheckpointOnExit = false
        return FullRankOutcome(
            losses: MLXInferenceEngine.reported(progress.losses),
            nllBefore: progress.nllBefore ?? 0,
            nllAfter: nllAfter,
            tooLong: rows.tooLong,
            resumedAt: resumedAt,
            trainableParams: selection.paramCount,
            layerIndices: selection.layerIndices,
            digest: digest,
            stabilitySummary: loop.summary,
            qkClipCurve: loop.qkClipCurve
        )
    }

    private static func cleanupModel(_ model: Module, session: FullRankSession, keepCheckpoint: Bool) {
        withTaskCancellationShield {
            try? restoreBaseSnapshot(checkpointDir: session.checkpointDir, model: model)
            model.freeze()
            model.invalidateCompiledTraces()
            Memory.clearCache()
            if !keepCheckpoint { AdapterCheckpoint.discard(in: session.directory) }
        }
    }
}
