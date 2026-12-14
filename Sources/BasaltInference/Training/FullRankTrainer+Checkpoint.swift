import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXOptimizers

extension FullRankTrainer {
    static let baseSnapshotFile = "base_snapshot.safetensors"

    static func initializeOrResume(
        context: ModelContext,
        rows: (train: [DistillRow], heldOut: [DistillRow], tooLong: Int),
        identity: inout AdapterProgress,
        session: FullRankSession
    ) throws -> AdapterProgress {
        let baseURL = session.checkpointDir.appending(component: baseSnapshotFile)
        if session.request.resume {
            let savedProgress = try AdapterCheckpoint.progress(
                in: session.directory, as: identity, iterations: session.request.iterations
            )
            guard FileManager.default.fileExists(atPath: baseURL.path) else {
                throw BasaltError.invalidRequestStructure(details: "train: resume checkpoint is missing \(baseSnapshotFile)")
            }
            let trainable = Dictionary(
                uniqueKeysWithValues: context.model.trainableParameters().flattened().map { ($0.0, $0.1.shape) }
            )
            try restoreCheckpointWeights(
                from: session.checkpointDir, model: context.model, optimizer: session.optimizer, trainable: trainable
            )
            return savedProgress
        }
        identity.nllBefore = MLXInferenceEngine.nll(rows.heldOut, context.model)
        try saveBaseSnapshot(to: session.checkpointDir, model: context.model)
        if session.request.checkpointEvery > 0 {
            try saveCheckpoint(
                stepProgress: identity, model: context.model, optimizer: session.optimizer, to: session.directory
            )
        }
        return identity
    }

    static func saveBaseSnapshot(to checkpointDir: URL, model: Module) throws {
        try withTaskCancellationShield {
            try FileManager.default.createDirectory(at: checkpointDir, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            let baseURL = checkpointDir.appending(component: baseSnapshotFile)
            let weights = Dictionary(uniqueKeysWithValues: model.trainableParameters().flattened())
            try MLX.save(arrays: weights, url: baseURL)
            try AdapterCheckpoint.fullSync(baseURL)
        }
    }

    static func restoreBaseSnapshot(checkpointDir: URL, model: Module) throws {
        let baseURL = checkpointDir.appending(component: baseSnapshotFile)
        guard FileManager.default.fileExists(atPath: baseURL.path) else { return }
        let baseWeights = try MLX.loadArrays(url: baseURL)
        try model.update(parameters: ModuleParameters.unflattened(baseWeights), verify: .noUnusedKeys)
        eval(model)
    }

    static func saveCheckpoint(
        stepProgress: AdapterProgress,
        model: Module,
        optimizer: TrainingOptimizer,
        to directory: URL
    ) throws {
        try withTaskCancellationShield {
            let files = FileManager.default
            let next = AdapterCheckpoint.staging(in: directory)
            try? files.removeItem(at: next)
            try files.createDirectory(at: next, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
            let current = AdapterCheckpoint.directory(in: directory)
            let baseURL = current.appending(component: baseSnapshotFile)
            let nextBaseURL = next.appending(component: baseSnapshotFile)
            if files.fileExists(atPath: baseURL.path) {
                try files.copyItem(at: baseURL, to: nextBaseURL)
            }
            let trainableURL = next.appending(component: "trainable.safetensors")
            let progressURL = next.appending(component: "progress.json")
            try MLX.save(arrays: Dictionary(uniqueKeysWithValues: model.trainableParameters().flattened()), url: trainableURL)
            try JSONEncoder().encode(stepProgress).write(to: progressURL)
            var written = [trainableURL, progressURL]
            if files.fileExists(atPath: nextBaseURL.path) { written.append(nextBaseURL) }
            let optArrays = Dictionary(uniqueKeysWithValues: optimizer.state().flattened())
            if !optArrays.isEmpty {
                let optURL = next.appending(component: "optimizer.safetensors")
                try MLX.save(arrays: optArrays, url: optURL)
                written.append(optURL)
            }
            try (written + [next]).forEach(AdapterCheckpoint.fullSync)
            if files.fileExists(atPath: current.path) {
                _ = try files.replaceItemAt(current, withItemAt: next)
            } else {
                try files.moveItem(at: next, to: current)
            }
        }
    }

    static func restoreCheckpointWeights(
        from checkpointDir: URL,
        model: Module,
        optimizer: TrainingOptimizer,
        trainable: [String: [Int]]
    ) throws {
        let weights = try MLX.loadArrays(url: checkpointDir.appending(component: "trainable.safetensors"))
        let optURL = checkpointDir.appending(component: "optimizer.safetensors")
        let optArrays = FileManager.default.fileExists(atPath: optURL.path) ? try MLX.loadArrays(url: optURL) : [:]
        if let problem = AdapterCheckpoint.mismatch(
            weights: weights.mapValues(\.shape),
            optimizer: optArrays.mapValues(\.shape),
            trainable: trainable,
            options: optimizer.options
        ) {
            throw BasaltError.invalidRequestStructure(details: "train: full-rank checkpoint does not match: \(problem)")
        }
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: .noUnusedKeys)
        if !optArrays.isEmpty {
            optimizer.update(parameters: ModuleParameters.unflattened(optArrays))
        }
        eval(model, optimizer.innerState())
    }
}
