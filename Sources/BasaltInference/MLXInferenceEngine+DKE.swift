import BasaltCore
import BasaltDKECore
import Foundation
import MLXLMCommon

extension MLXInferenceEngine {
    public var dkeOverlayNames: [String] {
        modelFacts.dkeOverlayNames
    }

    public func loadDKEOverlays(
        calibrationURL: URL,
        overlays: [(name: String, url: URL)]
    ) async throws(BasaltError) {
        guard let container else {
            throw .inferenceHardwareFailure(reason: "MLX engine not initialized — call load() first")
        }
        let epoch = modelEpoch
        let modelDirectory = modelDescription.isEmpty ? nil : URL(fileURLWithPath: modelDescription)
        let options = BWSEStoreOptions(modelDirectory: modelDirectory)
        let store: BWSEOverlayStore
        do {
            let loaded = try await BWSEOverlayStore.loadFromDisk(
                calibrationURL: calibrationURL,
                overlays: overlays,
                container: container,
                options: options,
                persistRecompiled: false)
            store = loaded.store
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .inferenceError("failed to load DKE overlays: \(Self.briefly(error))")
        }
        guard self.container === container, modelEpoch == epoch else {
            throw .inferenceHardwareFailure(reason: "the model changed while loading DKE overlays; retry")
        }
        let names = await store.registeredNames()
        guard self.container === container, modelEpoch == epoch else {
            throw .inferenceHardwareFailure(reason: "the model changed while registering DKE overlays; retry")
        }
        record(.learned(epoch) {
            $0.dkeOverlayStore = store
            $0.dkeOverlayNames = names
        })
    }

    func resolveDKESnapshot(
        for request: GenerationRequest,
        epoch: ModelEpoch
    ) async throws(BasaltError) -> CompiledOverlaySnapshot? {
        guard modelEpoch == epoch else {
            throw .inferenceHardwareFailure(reason: "the model changed before resolving DKE overlays; retry")
        }
        guard let store = modelFacts.dkeOverlayStore else {
            if let requested = request.dkeOverlays, !requested.isEmpty {
                throw .invalidRequestStructure(details: "unknown DKE overlay '\(requested[0].prefix(64))'; server has no DKE calibration loaded")
            }
            return nil
        }
        if let requested = request.dkeOverlays, requested.isEmpty {
            throw .invalidRequestStructure(details: "X-Basalt-DKE-Overlay header must name at least one registered overlay")
        }
        let snapshot = try await store.snapshot(forStack: request.dkeOverlays)
        guard modelEpoch == epoch else {
            throw .inferenceHardwareFailure(reason: "the model changed while resolving DKE overlays; retry")
        }
        return snapshot
    }

    func applyingDKEHook(
        to components: GenerationComponents,
        for request: GenerationRequest,
        epoch: ModelEpoch,
        temperature: Float
    ) async throws(BasaltError) -> GenerationComponents {
        guard let snapshot = try await resolveDKESnapshot(for: request, epoch: epoch) else {
            return components
        }
        return components.appendingBasaltProcessor {
            DKELogitHook(snapshot: snapshot, temperature: Double(temperature))
        }
    }
}

extension MLXInferenceEngine {
    public func applyDKEEdit(
        rule: FactEditRule,
        overlayURL: URL,
        calibrationURL: URL,
        defaultPrecedence: OverlayPrecedence = .base
    ) async throws(BasaltError) -> (artifact: BWSEArtifact, latencyMs: Double) {
        guard let container else {
            throw .inferenceHardwareFailure(reason: "MLX engine not initialized — call load() first")
        }
        let epoch = modelEpoch
        let calibration: DKECalibArtifact
        let calibSHA: String
        let existing: BWSEArtifact?
        do {
            calibration = try DKECalibFormat.read(from: calibrationURL)
            calibSHA = try DKERuleCompiler.sha256Hex(of: calibrationURL)
            existing = FileManager.default.fileExists(atPath: overlayURL.path) ? try BWSEFormat.read(from: overlayURL) : nil
        } catch {
            throw .invalidRequestStructure(details: "unable to read DKE inputs: \(error.localizedDescription)")
        }
        let modelDirectory = modelDescription.isEmpty ? nil : URL(fileURLWithPath: modelDescription)
        let options = BWSEStoreOptions(modelDirectory: modelDirectory)
        let (store, compiler) = await BWSEOverlayStore.makeStore(
            calibration: calibration,
            calibSHA256: calibSHA,
            container: container,
            options: options)
        do {
            if let existing {
                let recompiled = try await container.performEvaluating(nonSendable: ()) { context, _ in
                    let runner = PartialForwardRunner(model: context.model, modelDirectory: modelDirectory)
                    return try compiler.compileArtifact(existing, runner: runner, tokenizer: context.tokenizer).artifact
                }
                try await store.register(recompiled, named: "edit", sourceURL: overlayURL)
            }
            guard self.container === container, modelEpoch == epoch else {
                throw BasaltError.inferenceHardwareFailure(reason: "the model changed while compiling DKE edit; retry")
            }
            return try await store.applyOnlineEdit(
                rule: rule,
                toOverlay: "edit",
                defaultPrecedence: defaultPrecedence,
                container: container,
                modelDirectory: modelDirectory,
                persistTo: overlayURL)
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .inferenceError("DKE edit compilation failed: \(Self.briefly(error))")
        }
    }

    public func recompileDKEOverlay(
        from sourceURL: URL,
        to destinationURL: URL,
        calibrationURL: URL,
        forceRecompile: Bool = false
    ) async throws(BasaltError) -> DKECompilationReport {
        guard let container else {
            throw .inferenceHardwareFailure(reason: "MLX engine not initialized — call load() first")
        }
        let modelDirectory = modelDescription.isEmpty ? nil : URL(fileURLWithPath: modelDescription)
        do {
            let calibration = try DKECalibFormat.read(from: calibrationURL)
            let calibSHA = try DKERuleCompiler.sha256Hex(of: calibrationURL)
            let raw = try BWSEFormat.read(from: sourceURL)
            let (_, compiler) = await BWSEOverlayStore.makeStore(
                calibration: calibration,
                calibSHA256: calibSHA,
                container: container,
                options: BWSEStoreOptions(modelDirectory: modelDirectory))
            let compiled = try await container.performEvaluating(nonSendable: ()) { context, _ in
                let runner = PartialForwardRunner(model: context.model, modelDirectory: modelDirectory)
                return try compiler.compileArtifact(
                    raw,
                    runner: runner,
                    tokenizer: context.tokenizer,
                    forceRecompile: forceRecompile)
            }
            try withTaskCancellationShield {
                try BWSEFormat.write(compiled.artifact, to: destinationURL, preservingCoWFrom: sourceURL)
            }
            return compiled.report
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .inferenceError("DKE recompile failed: \(Self.briefly(error))")
        }
    }

    public func runDKELocalityBench(
        calibrationURL: URL,
        suite: DKELocalitySuite
    ) async throws(BasaltError) -> DKEComparisonBenchReport {
        guard let container else {
            throw .inferenceHardwareFailure(reason: "MLX engine not initialized — call load() first")
        }
        let modelDirectory = modelDescription.isEmpty ? nil : URL(fileURLWithPath: modelDescription)
        do {
            let calibration = try DKECalibFormat.read(from: calibrationURL)
            let calibSHA = try DKERuleCompiler.sha256Hex(of: calibrationURL)
            return try await container.performEvaluating(nonSendable: ()) { context, _ in
                try DKELocalityBench.run(
                    context: context,
                    calibration: calibration,
                    calibSHA256: calibSHA,
                    suite: suite,
                    modelDirectory: modelDirectory)
            }
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .inferenceError("DKE benchmark failed: \(Self.briefly(error))")
        }
    }
}
