import CryptoKit
import Foundation
import MLX
import MLXOptimizers
import BasaltCore

struct AdapterProgress: Sendable, Codable, Equatable {
    var step = 0
    var losses: [Float] = []
    var model: String
    var data: String
    var layers: [Int]
    var layerCount: Int
    var rank: Int
    var method: AdapterMethod?
    var adapterInit: AdapterInitMethod?
    var spectralOptions: SpectralInitOptions?
    var adaLoRAConfig: AdaLoRARankScheduleConfig?
    var optimizer: TrainingOptimizerKind?
    var optimizerOptions: TrainingOptimizerOptions?
    var ulmfit: ULMFiTConfig? = nil
    var batchSize: Int
    var learningRate: Float
    var fullRank: Bool?
    var gradAccumSteps: Int?
    var nllBefore: Float?

    var effectiveOptimizer: TrainingOptimizerKind { optimizer ?? .adamw }
    var effectiveOptimizerOptions: TrainingOptimizerOptions {
        var resolved = optimizerOptions ?? TrainingOptimizerOptions(kind: effectiveOptimizer)
        resolved.kind = effectiveOptimizer
        return resolved
    }

    init(_ request: DistillRequest, model: String, data: String, layerCount: Int) {
        (self.model, self.data, self.layerCount) = (model, data, layerCount)
        layers = request.layers ?? Array(0 ..< layerCount)
        (rank, method, adapterInit, spectralOptions, optimizer, optimizerOptions, ulmfit, batchSize, learningRate) = (
            request.rank, request.method, request.adapterInit, request.spectralOptions, request.optimizer, request.effectiveOptimizerOptions, request.ulmfit, request.batchSize, request.learningRate
        )
        if case .adalora(let initRank, let targetAvg, _) = request.effectiveMethod {
            adaLoRAConfig = request.adaLoRASchedule ?? AdaLoRARankScheduler.defaultConfig(
                initRank: initRank,
                targetAverageRank: targetAvg,
                totalSteps: request.iterations
            )
        }
    }

    static func digest(_ rows: [DistillRow]) -> String {
        var hash = SHA256()
        for row in rows {
            hash.update(data: Data("\(row.promptCount):\(row.tokens.map(String.init).joined(separator: ","))\n".utf8))
        }
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }

    func advanced(by loss: Float) -> AdapterProgress {
        var next = self
        next.step += 1
        next.losses.append(loss)
        return next
    }

    func checkpointDue(every: Int, of iterations: Int) -> Bool {
        every > 0 && step % every == 0 && step < iterations
    }

    func resumable(as identity: AdapterProgress, iterations: Int) -> String? {
        guard model == identity.model else { return "the checkpoint was trained on another model (\(model.prefix(40))), not \(identity.model.prefix(40))" }
        guard data == identity.data else { return "the training rows differ from the checkpoint's: prompts, teacher answers, filter, held-out split, maxSeqLen, samples or reasoning changed" }
        var normalized = self
        normalized.optimizer = effectiveOptimizer
        normalized.optimizerOptions = effectiveOptimizerOptions
        var same = identity
        (same.step, same.losses, same.optimizer, same.optimizerOptions, same.nllBefore) = (
            step, losses, identity.effectiveOptimizer, identity.effectiveOptimizerOptions, nllBefore
        )
        guard same == normalized else {
            let methodDesc = method.map { "method \($0)" } ?? "rank \(rank)"
            let optDesc = optimizerSummary(effectiveOptimizerOptions)
            return "the checkpoint was trained with \(methodDesc), optimizer \(optDesc), layers \(layers) of \(layerCount), batch size \(batchSize) and learning rate \(learningRate); resume with the same settings"
        }
        guard step < iterations else { return "the checkpoint is at step \(step); iterations must be larger to resume" }
        return nil
    }

    private func optimizerSummary(_ options: TrainingOptimizerOptions) -> String {
        let base = switch options.kind {
        case .adamw, .muon:
            options.kind.rawValue
        case .muonclip:
            "muonclip(tau=\(options.qkClipTau), alpha=\(options.qkClipAlpha))"
        case .soap:
            "soap(freq=\(options.soapPrecondFreq), maxDim=\(options.soapMaxPrecondDim), shampooBeta=\(options.soapShampooBeta))"
        case .galore, .qgalore:
            galoreSummary(options)
        }
        return options.loraPlusRatio == LoRAPlusMath.defaultRatio
            ? base
            : "\(base)[loraPlusRatio=\(options.loraPlusRatio)]"
    }

    private func galoreSummary(_ options: TrainingOptimizerOptions) -> String {
        let g = options.effectiveGaLoreConfig
        return "\(options.kind.rawValue)(rank=\(g.rank), T=\(g.updateProjGap), stateBits=\(g.stateBits), projBits=\(g.projectorBits))"
    }
}

enum AdapterCheckpoint {
    static let adaLoRAFile = "adalora.json"
    static let adaLoRAStatsFile = "adalora_stats.safetensors"
    static func directory(in adapter: URL) -> URL { adapter.appending(component: "checkpoint") }
    static func staging(in adapter: URL) -> URL { adapter.appending(component: "checkpoint.next") }

    static func write(_ state: AdapterState, _ progress: AdapterProgress, to adapter: URL) throws {
        try withTaskCancellationShield {
            let files = FileManager.default
            let next = staging(in: adapter)
            try? files.removeItem(at: next)
            try files.createDirectory(at: next, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
            var written = [next.appending(component: "adapter.safetensors"), next.appending(component: "progress.json")]
            try MLX.save(arrays: Dictionary(uniqueKeysWithValues: state.weights), url: written[0])
            try JSONEncoder().encode(progress).write(to: written[1])
            if let adaLoRA = state.adaLoRA {
                let adaURL = next.appending(component: adaLoRAFile)
                try JSONEncoder().encode(adaLoRA).write(to: adaURL)
                written.append(adaURL)
            }
            if let stats = state.adaLoRAStats?.serializedArrays(), !stats.isEmpty {
                let statsURL = next.appending(component: adaLoRAStatsFile)
                try MLX.save(arrays: stats, url: statsURL)
                written.append(statsURL)
            }
            if let spectralInit = state.spectralInit {
                written += try SpectralCheckpointIO.write(spectralInit, to: next)
            }
            if !state.sparseMasks.isEmpty {
                let maskURL = next.appending(component: "sparse_masks.safetensors")
                var flatMasks: [String: MLXArray] = [:]
                for (path, pair) in state.sparseMasks {
                    flatMasks["\(path).sparse_rows"] = pair.rows
                    flatMasks["\(path).sparse_cols"] = pair.cols
                }
                try MLX.save(arrays: flatMasks, url: maskURL)
                written.append(maskURL)
            }
            let optimizer = Dictionary(uniqueKeysWithValues: state.optimizer.state().flattened())
            if !optimizer.isEmpty {
                let optURL = next.appending(component: "optimizer.safetensors")
                written.append(optURL)
                try MLX.save(arrays: optimizer, url: optURL)
            }
            try (written + [next]).forEach(fullSync)
            let current = directory(in: adapter)
            if files.fileExists(atPath: current.path) {
                _ = try files.replaceItemAt(current, withItemAt: next)
            } else {
                try files.moveItem(at: next, to: current)
            }
        }
    }

    static func fullSync(_ url: URL) throws {
        let descriptor = open(url.path, O_RDONLY)
        guard descriptor >= 0 else { throw CocoaError(.fileReadNoPermission, userInfo: [NSFilePathErrorKey: url.path]) }
        defer { close(descriptor) }
        guard fcntl(descriptor, F_FULLFSYNC) != -1 else { throw CocoaError(.fileWriteUnknown, userInfo: [NSFilePathErrorKey: url.path]) }
    }

    static func progress(in adapter: URL, as identity: AdapterProgress, iterations: Int) throws(BasaltError) -> AdapterProgress {
        let progress = try saved(in: adapter)
        if let refusal = progress.resumable(as: identity, iterations: iterations) { throw .invalidRequestStructure(details: "distill: \(refusal)") }
        return progress
    }

    static func saved(in adapter: URL) throws(BasaltError) -> AdapterProgress {
        let file = directory(in: adapter).appending(component: "progress.json")
        guard let data = try? Data(contentsOf: file), let progress = try? JSONDecoder().decode(AdapterProgress.self, from: data) else {
            throw .invalidRequestStructure(details: "distill: resume needs the checkpoint of an interrupted run in output; \(file.path) is missing or unreadable")
        }
        return progress
    }

    static func preloadSparseMasks(_ state: inout AdapterState, from adapter: URL) throws {
        let maskFile = directory(in: adapter).appending(component: "sparse_masks.safetensors")
        guard FileManager.default.fileExists(atPath: maskFile.path) else { return }
        let loaded = try MLX.loadArrays(url: maskFile)
        var byPath: [String: (rows: MLXArray?, cols: MLXArray?)] = [:]
        for (key, value) in loaded {
            if key.hasSuffix(".sparse_rows") {
                let path = String(key.dropLast(".sparse_rows".count))
                byPath[path, default: (nil, nil)].rows = value
            } else if key.hasSuffix(".sparse_cols") {
                let path = String(key.dropLast(".sparse_cols".count))
                byPath[path, default: (nil, nil)].cols = value
            }
        }
        for (path, pair) in byPath {
            if let rows = pair.rows, let cols = pair.cols {
                state.sparseMasks[path] = (rows: rows, cols: cols)
            }
        }
    }

    static func restore(_ state: inout AdapterState, from adapter: URL, trainable: [String: [Int]]) throws {
        let directory = directory(in: adapter)
        let weights = try MLX.loadArrays(url: directory.appending(component: "adapter.safetensors"))
        let optimizerFile = directory.appending(component: "optimizer.safetensors")
        let optimizer = FileManager.default.fileExists(atPath: optimizerFile.path) ? try MLX.loadArrays(url: optimizerFile) : [:]
        if let problem = mismatch(
            weights: weights.mapValues(\.shape),
            optimizer: optimizer.mapValues(\.shape),
            trainable: trainable,
            options: state.optimizer.options
        ) {
            throw BasaltError.invalidRequestStructure(details: "distill: the checkpoint in \(directory.path) does not fit this adapter: \(problem)")
        }
        state.weights = weights.sorted { $0.key < $1.key }.map { ($0.key, $0.value) }
        if state.sparseMasks.isEmpty { try preloadSparseMasks(&state, from: adapter) }
        let adaFile = directory.appending(component: adaLoRAFile)
        if FileManager.default.fileExists(atPath: adaFile.path) {
            state.adaLoRA = try JSONDecoder().decode(AdaLoRAScheduleState.self, from: Data(contentsOf: adaFile))
        }
        let statsFile = directory.appending(component: adaLoRAStatsFile)
        if FileManager.default.fileExists(atPath: statsFile.path) {
            let loadedStats = try MLX.loadArrays(url: statsFile)
            eval(Array(loadedStats.values))
            state.adaLoRAStats = AdaLoRAImportanceTracker(restoring: loadedStats)
        }
        if !optimizer.isEmpty { state.optimizer.update(parameters: .unflattened(optimizer)) }
        eval(state.weights.map(\.1), state.optimizer)
    }

    static func withResumeHint(_ error: BasaltError, in adapter: URL) -> BasaltError {
        guard case .inferenceError(let message) = error,
              FileManager.default.fileExists(atPath: directory(in: adapter).appending(component: "progress.json").path) else { return error }
        return .inferenceError("\(message); its checkpoint is in \(directory(in: adapter).path): resume with output \(adapter.path) and resume true")
    }

    static func discard(in adapter: URL) {
        try? FileManager.default.removeItem(at: directory(in: adapter))
        try? FileManager.default.removeItem(at: staging(in: adapter))
    }
}

extension MLXInferenceEngine {
    func resumedDirectory(_ output: String?) throws(BasaltError) -> URL {
        guard let output else {
            throw .invalidRequestStructure(details: "distill: resume continues the run in output; give the adapter directory of the interrupted run")
        }
        let directory = URL(fileURLWithPath: (output as NSString).expandingTildeInPath)
        try refuseInsideModel(directory)
        _ = try AdapterCheckpoint.saved(in: directory)
        return directory
    }

    func reservedDirectory(_ output: String?) throws(BasaltError) -> URL {
        let directory = try adapterDirectory(output)
        try Self.reserve(directory)
        return directory
    }

    static func reserve(_ directory: URL) throws(BasaltError) {
        do {
            try FileManager.default.createDirectory(at: directory.deletingLastPathComponent(), withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        } catch {
            throw .invalidRequestStructure(details: "distill: \(directory.path) could not be reserved (\(error.localizedDescription)); the adapter goes to a new directory, nothing is overwritten")
        }
    }

    func reserving<R>(_ directory: URL, resume: Bool, _ body: () async throws(BasaltError) -> R) async throws(BasaltError) -> R {
        guard !resume else { return try await body() }
        try Self.reserve(directory)
        do {
            return try await body()
        } catch {
            Self.releaseIfEmpty(directory)
            throw error
        }
    }

    static func releaseIfEmpty(_ directory: URL) {
        guard (try? FileManager.default.contentsOfDirectory(atPath: directory.path))?.isEmpty == true else { return }
        try? FileManager.default.removeItem(at: directory)
    }
}

extension AdapterCheckpoint {
    static func restoreSpectralInit(from adapter: URL) throws -> SpectralInitBundle? {
        try SpectralCheckpointIO.restore(from: directory(in: adapter))
    }
}

private enum SpectralCheckpointIO {
    static let metaFile = "spectral_init.json"
    static let weightsFile = "spectral_init.safetensors"

    struct Metadata: Codable {
        let method: AdapterInitMethod
        let rank: Int
        let scale: Float
        let isDoRA: Bool
        let numLayers: Int
        let targetKeys: [String]
        let perLayerRanks: [String: Int]
        let perLayerScales: [String: Float]
    }

    static func write(_ bundle: SpectralInitBundle, to directory: URL) throws -> [URL] {
        let meta = Metadata(
            method: bundle.method,
            rank: bundle.rank,
            scale: bundle.scale,
            isDoRA: bundle.isDoRA,
            numLayers: bundle.numLayers,
            targetKeys: bundle.targetKeys,
            perLayerRanks: bundle.perLayerRanks,
            perLayerScales: bundle.perLayerScales
        )
        let metaURL = directory.appending(component: metaFile)
        try JSONEncoder().encode(meta).write(to: metaURL)
        var tensors: [String: MLXArray] = [:]
        for (path, a) in bundle.initialA { tensors["\(path).initial_a"] = a }
        for (path, b) in bundle.initialB { tensors["\(path).initial_b"] = b }
        let weightsURL = directory.appending(component: weightsFile)
        try MLX.save(arrays: tensors, url: weightsURL)
        return [metaURL, weightsURL]
    }

    static func restore(from directory: URL) throws -> SpectralInitBundle? {
        let metaURL = directory.appending(component: metaFile)
        let weightsURL = directory.appending(component: weightsFile)
        guard FileManager.default.fileExists(atPath: metaURL.path),
              FileManager.default.fileExists(atPath: weightsURL.path) else {
            return nil
        }
        let meta = try JSONDecoder().decode(Metadata.self, from: Data(contentsOf: metaURL))
        let tensors = try MLX.loadArrays(url: weightsURL)
        eval(Array(tensors.values))
        var aMap: [String: MLXArray] = [:]
        var bMap: [String: MLXArray] = [:]
        for (key, value) in tensors {
            if key.hasSuffix(".initial_a") {
                aMap[String(key.dropLast(".initial_a".count))] = value
            } else if key.hasSuffix(".initial_b") {
                bMap[String(key.dropLast(".initial_b".count))] = value
            }
        }
        return SpectralInitBundle(
            method: meta.method,
            rank: meta.rank,
            scale: meta.scale,
            isDoRA: meta.isDoRA,
            numLayers: meta.numLayers,
            targetKeys: meta.targetKeys,
            initialA: aMap,
            initialB: bMap,
            perLayerRanks: meta.perLayerRanks,
            perLayerScales: meta.perLayerScales
        )
    }
}
