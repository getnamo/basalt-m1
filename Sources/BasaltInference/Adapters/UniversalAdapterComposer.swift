import BasaltCore
import Foundation

public struct UniversalAdapterComposer: AdapterCompositionService, Sendable {
    public init() {}

    public func compose(_ request: AdapterComposeRequest, cacheRoot: URL = ModelCache.root) async throws -> AdapterComposeResult {
        try request.validate(prefix: "compose")
        let modelURL = try UniversalModelConverter.resolveDirectory(request.model, cacheRoot: cacheRoot)
        let outURL = try UniversalModelConverter.cacheSnapshotDirectory(for: request.outputId, cacheRoot: cacheRoot)
        guard !FileManager.default.fileExists(atPath: outURL.path) else {
            throw BasaltError.invalidRequestStructure(details: "compose: output '\(request.outputId)' already exists")
        }
        let sources = try await Self.resolveSources(request.sources, cacheRoot: cacheRoot)
        try FileManager.default.createDirectory(at: outURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        let engine = MLXInferenceEngine()
        defer {
            await withTaskCancellationShield {
                await engine.unload()
            }
        }
        try await engine.load(modelPath: modelURL.path)
        do {
            let result = try await engine.executeCompose(
                request: request,
                sources: sources,
                outputDirectory: outURL,
                outputId: request.outputId
            )
            let refsDir = outURL.deletingLastPathComponent().deletingLastPathComponent().appending(component: "refs")
            try? FileManager.default.createDirectory(at: refsDir, withIntermediateDirectories: true)
            try? Data("local\n".utf8).write(to: refsDir.appending(component: "main"))
            return result
        } catch {
            try? FileManager.default.removeItem(at: outURL)
            throw error
        }
    }

    static func resolveSources(
        _ specs: [AdapterComposeSourceSpec],
        cacheRoot: URL
    ) async throws -> [SuperAdapterSpec.Source] {
        var resolved: [SuperAdapterSpec.Source] = []
        resolved.reserveCapacity(specs.count)
        for spec in specs {
            let dir = try await UniversalModelConverter.resolveAdapterDirectory(spec.adapter, cacheRoot: cacheRoot)
            resolved.append(SuperAdapterSpec.Source(name: spec.name, directory: dir, weight: spec.weight))
        }
        return resolved
    }
}

extension MLXInferenceEngine {
    public func composeAdapters(_ request: AdapterComposeRequest) async throws(BasaltError) -> AdapterComposeResult {
        guard container != nil else { throw .modelNotLoaded }
        try request.validate(prefix: "compose")
        let trimmedOut = request.outputId.trimmingCharacters(in: .whitespacesAndNewlines)
        let outDir = try adapterDirectory(trimmedOut.isEmpty ? nil : trimmedOut)
        let sources = try resolveLocalSources(request.sources)
        let outputId = trimmedOut.isEmpty ? outDir.lastPathComponent : trimmedOut
        do {
            return try await executeCompose(request: request, sources: sources, outputDirectory: outDir, outputId: outputId)
        } catch {
            try? FileManager.default.removeItem(at: outDir)
            throw error
        }
    }

    func executeCompose(
        request: AdapterComposeRequest,
        sources: [SuperAdapterSpec.Source],
        outputDirectory: URL,
        outputId: String
    ) async throws(BasaltError) -> AdapterComposeResult {
        var result = AdapterComposeResult(
            outputId: outputId,
            outputPath: outputDirectory.path,
            mode: request.mode,
            sourceNames: sources.map(\.name)
        )
        switch request.mode {
        case .blockStack, .taskArithmetic, .ties, .dareLinear, .dareTies:
            try await composeAdapters(sources: sources, strategy: request.mergeStrategy(), outputDirectory: outputDirectory)
        case .cat:
            let examples = try loadCalibrationExamples(for: request)
            result.catReport = try await calibrateCATAdapters(
                sources: sources,
                calibrationExamples: examples,
                config: request.catConfig(),
                outputDirectory: outputDirectory
            )
        case .moe:
            let examples = try loadOptionalCalibrationExamples(for: request)
            let options = MoEComposeOptions(
                topK: request.moeTopK,
                sharedA: request.moeSharedA,
                loadBalanceWeight: request.moeLoadBalanceWeight,
                zeroInitGate: examples == nil,
                seed: request.seed
            )
            let calSpec = examples == nil ? nil : request.moeCalibrationSpec()
            let moeOut = try await composeMoELoRA(
                sources: sources,
                options: options,
                calibrationExamples: examples,
                calibrationSpec: calSpec,
                outputDirectory: outputDirectory
            )
            result.routingBefore = moeOut.routingBefore
            result.routingAfter = moeOut.routingAfter
            result.calibrationLosses = moeOut.losses
        }
        return result
    }

    private func loadCalibrationExamples(for request: AdapterComposeRequest) throws(BasaltError) -> [CalibrationTextPair] {
        guard let examples = try loadOptionalCalibrationExamples(for: request), !examples.isEmpty else {
            throw .invalidRequestStructure(details: "compose: calibration dataset or examples required")
        }
        return examples
    }

    private func loadOptionalCalibrationExamples(for request: AdapterComposeRequest) throws(BasaltError) -> [CalibrationTextPair]? {
        if let inline = request.calibrationExamples, !inline.isEmpty {
            return inline
        }
        if let path = request.calibrationDatasetPath?.trimmingCharacters(in: .whitespacesAndNewlines), !path.isEmpty {
            return try AdapterCalibrationLoader.load(from: path)
        }
        return nil
    }

    private func resolveLocalSources(_ specs: [AdapterComposeSourceSpec]) throws(BasaltError) -> [SuperAdapterSpec.Source] {
        var out: [SuperAdapterSpec.Source] = []
        out.reserveCapacity(specs.count)
        for spec in specs {
            let expanded = (spec.adapter as NSString).expandingTildeInPath
            let url: URL
            if FileManager.default.fileExists(atPath: expanded) {
                url = URL(fileURLWithPath: expanded)
            } else {
                let stripped = spec.adapter.hasPrefix(ServedAdapterSource.repositoryPrefix)
                    ? String(spec.adapter.dropFirst(ServedAdapterSource.repositoryPrefix.count))
                    : spec.adapter
                guard let cached = ServedAdapterSource.cachedDirectory(for: stripped) else {
                    throw .modelNotFound(identifier: spec.adapter)
                }
                url = cached
            }
            out.append(SuperAdapterSpec.Source(name: spec.name, directory: url, weight: spec.weight))
        }
        return out
    }
}
