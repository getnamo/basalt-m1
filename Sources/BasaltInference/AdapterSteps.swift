import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXOptimizers
import BasaltCore

struct AdapterState {
    var weights: [(String, MLXArray)] = []
    let optimizer: TrainingOptimizer
    var adaLoRA: AdaLoRAScheduleState? = nil
    var attachedConfiguration: ConfiguredAdapter? = nil
    var externalCoDesignModule: Module? = nil
    var adaLoRAStats: AdaLoRAImportanceTracker? = nil
    var spectralInit: SpectralInitBundle? = nil
    var calibrationBatches: [MLXArray] = []
    var sparseMasks: [String: (rows: MLXArray, cols: MLXArray)] = [:]
    var referenceSnapshot: GRPOReferenceSnapshot? = nil
}

struct SpectralStepConfig: Sendable {
    var initMethod: AdapterInitMethod = .standard
    var options: SpectralInitOptions = SpectralInitOptions()
}

struct AdapterSteps: Sendable {
    let engine: MLXInferenceEngine
    let container: ModelContainer
    let epoch: ModelEpoch
    let fingerprint: String
    let layers: [Int]?
    let rank: Int
    let method: AdapterMethod
    let lease: StepLease?
    let what: String
    let initialAdapter: URL?
    let baseContext: PEFTBaseContext
    let adapterInit: AdapterInitMethod
    let spectralOptions: SpectralInitOptions
    let sourceModelDirectory: URL?
    let qat: QATTrainConfig?

    func enter() async throws(BasaltError) -> Int? {
        let ticket = try await lease?.enter()
        do {
            try await confirm()
        } catch {
            await leave(ticket)
            throw error
        }
        return ticket
    }

    func confirm() async throws(BasaltError) {
        guard await engine.trainsOn(epoch) else {
            throw .inferenceError("the model was switched, or changed by an overlay or weights delta, during \(what); training stopped")
        }
    }

    func leave(_ ticket: Int?) async {
        guard let ticket, let lease else { return }
        await withTaskCancellationShield {
            await lease.leave(ticket)
        }
    }

    func read<R: Sendable>(_ body: @Sendable (ModelContext) throws -> R) async throws(BasaltError) -> R {
        let ticket = try await enter()
        defer { await leave(ticket) }
        return try await MLXInferenceEngine.labRun(container, what, body)
    }

    func section<R: Sendable>(
        _ state: inout sending AdapterState, _ body: @Sendable (ModelContext, inout AdapterState) throws -> R
    ) async throws(BasaltError) -> R {
        let ticket = try await enter()
        defer { await leave(ticket) }
        let what = what
        let (next, outcome) = await container.performEvaluating(nonSendable: state) { context, state in
            var state = state
            let outcome = Result { () throws(BasaltError) -> R in
                do {
                    return try withError { try body(context, &state) }
                } catch {
                    throw MLXInferenceEngine.labFailure(error, what)
                }
            }
            return (state, outcome)
        }
        state = next
        return try outcome.get()
    }

    func trained<R: Sendable>(
        _ state: inout sending AdapterState, _ body: @Sendable (ModelContext, TrainingOptimizer, LoRAConfiguration) throws -> R
    ) async throws(BasaltError) -> R {
        try await section(&state) { context, state in try withLoRA(&state, context: context, body) }
    }

    func trainedAdapter<R: Sendable>(
        _ state: inout sending AdapterState, _ body: @Sendable (ModelContext, TrainingOptimizer, ConfiguredAdapter) throws -> R
    ) async throws(BasaltError) -> R {
        try await section(&state) { context, state in try withAdapter(&state, context: context, body) }
    }

    func withLoRA<R>(_ state: inout AdapterState, context: ModelContext, _ body: (ModelContext, TrainingOptimizer, LoRAConfiguration) throws -> R) throws -> R {
        let keys = QKClipController.targetKeysIfNeeded(for: context.model, usesQKClip: state.optimizer.usesQKClip)
        let configuration = try MLXInferenceEngine.attachLoRA(to: context.model, layers: layers, rank: rank, keys: keys)
        var qkRestore: QKClipTrainableRestore?
        defer {
            qkRestore?.restore()
            MLXInferenceEngine.detachLoRA(from: context.model)
        }
        if state.optimizer.usesQKClip {
            qkRestore = try QKClipController.prepareTrainableTargets(in: context.model, prefix: what)
        }
        if state.weights.isEmpty {
            let flat = context.model.trainableParameters().flattened()
            state.weights = state.optimizer.usesQKClip ? QKClipController.cloneParameters(flat) : flat
        } else {
            context.model.update(parameters: .unflattened(state.weights))
        }
        let result = try body(context, state.optimizer, configuration)
        let updated = context.model.trainableParameters().flattened()
        state.weights = state.optimizer.usesQKClip ? QKClipController.cloneParameters(updated) : updated
        if !state.optimizer.usesQKClip { eval(state.weights.map(\.1)) }
        return result
    }

    func withAdapter<R>(_ state: inout AdapterState, context: ModelContext, _ body: (ModelContext, TrainingOptimizer, ConfiguredAdapter) throws -> R) throws -> R {
        let keys = QKClipController.targetKeysIfNeeded(for: context.model, usesQKClip: state.optimizer.usesQKClip)
        let configuration = try resolveConfiguration(&state, context: context, keys: keys)
        var qkRestore: QKClipTrainableRestore?
        defer {
            qkRestore?.restore()
            _ = PHMAdapterApplicator.revert(in: context.model)
        }
        if let qat {
            _ = try QATAdapterApplicator.apply(
                to: context.model,
                config: qat,
                adapterScale: QATAdapterApplicator.scale(for: configuration)
            )
        }
        if state.optimizer.usesQKClip {
            qkRestore = try QKClipController.prepareTrainableTargets(in: context.model, prefix: what)
        }
        if state.weights.isEmpty {
            let flat = context.model.trainableParameters().flattened()
            state.weights = state.optimizer.usesQKClip ? QKClipController.cloneParameters(flat) : flat
        } else {
            context.model.update(parameters: .unflattened(state.weights))
        }
        if let adaLoRA = state.adaLoRA {
            AdaLoRAMath.applyMasks(adaLoRA.activeMasks, to: context.model)
        }
        let result = try body(context, state.optimizer, configuration)
        let updated = context.model.trainableParameters().flattened()
        state.weights = state.optimizer.usesQKClip ? QKClipController.cloneParameters(updated) : updated
        if !state.optimizer.usesQKClip { eval(state.weights.map(\.1)) }
        return result
    }

    private func resolveConfiguration(
        _ state: inout AdapterState,
        context: ModelContext,
        keys: [String]?
    ) throws -> ConfiguredAdapter {
        if state.weights.isEmpty, let initialAdapter {
            let configuration = try OfflineDPOTrainer.attachInitialAdapter(at: initialAdapter, to: context.model, baseContext: baseContext)
            state.attachedConfiguration = configuration
            return configuration
        }
        if !state.weights.isEmpty, let attached = state.attachedConfiguration {
            if case .lora(let loraCfg) = attached {
                try ExtendedLoRAContainer.applyStructure(configuration: loraCfg, stateKeys: state.weights.map(\.0), to: context.model)
            } else {
                try MLXInferenceEngine.attachStructure(of: attached, to: context.model)
            }
            return attached
        }
        if var bundle = state.spectralInit {
            let configuration = ConfiguredAdapter.lora(try SpectralLoRAApplicator.applyPrepared(to: context.model, bundle: &bundle))
            state.spectralInit = bundle
            return configuration
        }
        let configuration = try MLXInferenceEngine.attachConfiguredAdapter(
            to: context.model,
            layers: layers,
            method: method,
            alternativeContext: AlternativeApplyContext(
                targetSuffixes: keys,
                calibrationBatches: state.calibrationBatches,
                precomputedSparseMasks: state.sparseMasks
            ),
            skipRandomInit: !state.weights.isEmpty
        )
        captureSparseMasksIfEmpty(in: context.model, state: &state)
        return configuration
    }

    private func captureSparseMasksIfEmpty(in model: Module, state: inout AdapterState) {
        guard state.sparseMasks.isEmpty else { return }
        for (path, mod) in model.namedModules() where !path.isEmpty {
            if let sparse = mod as? SHiRALinear {
                state.sparseMasks[path] = (rows: sparse.rowIdx, cols: sparse.colIdx)
            } else if let sparseQ = mod as? QuantizedSHiRALinear {
                state.sparseMasks[path] = (rows: sparseQ.rowIdx, cols: sparseQ.colIdx)
            }
        }
    }

    func restore(_ state: inout AdapterState, from adapter: URL, context: ModelContext) throws {
        if let restoredBundle = try AdapterCheckpoint.restoreSpectralInit(from: adapter) {
            state.spectralInit = restoredBundle
        }
        try AdapterCheckpoint.preloadSparseMasks(&state, from: adapter)
        let trainable = try withAdapter(&state, context: context) { context, _, _ in
            Dictionary(uniqueKeysWithValues: context.model.trainableParameters().flattened().map { ($0.0, $0.1.shape) })
        }
        try AdapterCheckpoint.restore(&state, from: adapter, trainable: trainable)
    }
}

extension AdapterSteps {
    func withQAT(_ qat: QATTrainConfig?) -> AdapterSteps {
        AdapterSteps(
            engine: engine,
            container: container,
            epoch: epoch,
            fingerprint: fingerprint,
            layers: layers,
            rank: rank,
            method: method,
            lease: lease,
            what: what,
            initialAdapter: initialAdapter,
            baseContext: baseContext,
            adapterInit: adapterInit,
            spectralOptions: spectralOptions,
            sourceModelDirectory: sourceModelDirectory,
            qat: qat
        )
    }

    func prepareSpectralInit(
        _ state: inout AdapterState,
        context: ModelContext,
        calibrationSequences: [[Int]]
    ) throws(BasaltError) {
        guard adapterInit != .standard, state.spectralInit == nil else { return }
        let keys = QKClipController.targetKeysIfNeeded(for: context.model, usesQKClip: state.optimizer.usesQKClip)
        let input = SpectralBundlePrepareInput(
            method: method,
            layers: layers,
            keys: keys,
            initMethod: adapterInit,
            options: spectralOptions,
            calibrationSequences: calibrationSequences
        )
        state.spectralInit = try SpectralLoRAApplicator.prepareBundle(for: context.model, input: input)
    }

    func saveOptions(for state: AdapterState) -> SpectralSaveOptions? {
        guard let bundle = state.spectralInit else { return nil }
        return SpectralSaveOptions(
            initMethod: bundle.method,
            exportMode: spectralOptions.exportMode,
            perLayerRanks: bundle.perLayerRanks,
            perLayerScales: bundle.perLayerScales,
            sourceModelDirectory: sourceModelDirectory
        )
    }

    static func calibrationSequences(
        rows: [DistillRow],
        initMethod: AdapterInitMethod,
        options: SpectralInitOptions,
        context: ModelContext
    ) throws(BasaltError) -> [[Int]] {
        guard initMethod.requiresCalibration else { return [] }
        if initMethod.usesProtectedPrompts, let path = options.cordaProtectedPromptsPath {
            return try protectedCalibrationSequences(at: path, limit: options.calibrationSamples, context: context)
        }
        return Array(rows.prefix(options.calibrationSamples).map(\.tokens))
    }

    private static func protectedCalibrationSequences(
        at path: String,
        limit: Int,
        context: ModelContext
    ) throws(BasaltError) -> [[Int]] {
        let expanded = (path as NSString).expandingTildeInPath
        let raw: String
        do {
            raw = try String(contentsOfFile: expanded, encoding: .utf8)
        } catch {
            throw .invalidRequestStructure(details: "corda: cannot read protected prompts file \(expanded): \(error.localizedDescription)")
        }
        var sequences: [[Int]] = []
        for line in raw.split(whereSeparator: \.isNewline) where sequences.count < limit {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            guard !trimmed.isEmpty,
                  let data = trimmed.data(using: .utf8),
                  let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let prompt = PreferencePairsLoader.extractPrompt(from: obj) else { continue }
            let ids = (try? MLXInferenceEngine.labPrompt(prompt, context)) ?? context.tokenizer.encode(text: prompt)
            if !ids.isEmpty { sequences.append(ids) }
        }
        guard !sequences.isEmpty else {
            throw .invalidRequestStructure(details: "corda: protected prompts file \(expanded) yielded no non-empty prompts")
        }
        return sequences
    }
}

struct AdapterInitialSource: Sendable {
    var url: URL? = nil
    var baseContext: PEFTBaseContext = PEFTBaseContext()
}

extension MLXInferenceEngine {
    func adapterSteps(
        layers: [Int]?,
        rank: Int,
        lease: StepLease?,
        what: String
    ) throws(BasaltError) -> AdapterSteps {
        try adapterSteps(layers: layers, method: .lora(rank: rank, scale: 10.0), lease: lease, what: what)
    }

    func adapterSteps(
        layers: [Int]?,
        method: AdapterMethod,
        lease: StepLease?,
        what: String,
        initial: AdapterInitialSource = AdapterInitialSource(),
        spectral: SpectralStepConfig = SpectralStepConfig()
    ) throws(BasaltError) -> AdapterSteps {
        guard let container else { throw .modelNotLoaded }
        guard !modelModified else {
            throw .invalidRequestStructure(details: "\(what): an overlay or weights delta changes the live model; undo it before training on the base weights")
        }
        let rankValue = method.effectiveRankHint
        return AdapterSteps(
            engine: self,
            container: container,
            epoch: modelEpoch,
            fingerprint: modelFingerprint ?? modelDescription,
            layers: layers,
            rank: rankValue,
            method: method,
            lease: lease,
            what: what,
            initialAdapter: initial.url,
            baseContext: initial.baseContext,
            adapterInit: spectral.initMethod,
            spectralOptions: spectral.options,
            sourceModelDirectory: resolvedSourceDirectory(),
            qat: nil
        )
    }

    func resolvedSourceDirectory() -> URL? {
        guard !modelDescription.isEmpty else { return nil }
        if FileManager.default.fileExists(atPath: modelDescription) {
            return URL(fileURLWithPath: modelDescription)
        }
        return ModelCache.resolve(repoId: modelDescription)
    }

    func trainsOn(_ epoch: ModelEpoch) -> Bool { modelEpoch == epoch && !modelModified }
}
