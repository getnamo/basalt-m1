import ArgumentParser
import BasaltBench
import BasaltCore
import BasaltInference
import Foundation

extension TrainSubcommand {
    func validateDataValuation() throws {
        try dataValuationOptions.validate()
        guard dataValuationOptions.isEnabled else { return }
        let conflicts: [(Bool, String)] = [
            (distributedOptions.isEnabled, "--distributed"),
            (sarmOptions.isEnabled, "--sarm-pairs"),
            (longLoRA.longLoRAGroupSize != nil, "--longlora-group-size"),
            (grpoOptions.isEnabled, "--grpo or --dapo"),
            (ppoOptions.isEnabled, "--ppo"),
            (dataset != nil && preferencePath != nil, "two-stage SFT -> DPO (--dataset with --dpo-pairs / --kto-data)"),
            (preference.ktoData != nil, "--kto-data"),
            (resume, "--resume"),
        ]
        for (active, flag) in conflicts where active {
            throw ValidationError("--data-valuation / --prune-bottom-fraction cannot be combined with \(flag)")
        }
        if let dataset {
            guard case .localFile = CorpusLocation(dataset) else {
                throw ValidationError("--data-valuation / --prune-bottom-fraction requires a local dataset file path")
            }
        }
    }

    func prepareDatasetWithValuation(
        modelPath: String,
        sourcePath: String
    ) async throws -> (effectivePath: String, tempURL: URL?) {
        guard dataValuationOptions.isEnabled else { return (sourcePath, nil) }
        let expandedPath = (sourcePath as NSString).expandingTildeInPath
        guard FileManager.default.fileExists(atPath: expandedPath) else {
            throw BasaltError.invalidRequestStructure(
                details: "data_valuation: --data-valuation and --prune-bottom-fraction require an existing local dataset file path"
            )
        }
        var request = try dataValuationOptions.buildRequest(datasetPath: expandedPath)
        let ext = URL(fileURLWithPath: expandedPath).pathExtension
        let suffix = ext.isEmpty ? "jsonl" : ext
        let tempURL = dataValuationOptions.pruneBottomFraction > 0
            ? FileManager.default.temporaryDirectory.appending(component: "basalt-valued-\(UUID().uuidString).\(suffix)")
            : nil
        request.outputPath = tempURL?.path
        let report = try await GPULock.withLock(timeout: .seconds(300)) { [modelPath, request] in
            let engine = Self.makeValuationEngine()
            let orchestrator = ModelOrchestratorActor(engine: engine)
            defer { await orchestrator.shutdown() }
            try await orchestrator.loadModel(path: modelPath)
            return try await engine.runDataValuation(request)
        }
        print("data-valuation (\(report.method.rawValue)): samples=\(report.sampleCount) kept=\(report.keptIndices.count) pruned=\(report.prunedCount)")
        return (tempURL?.path ?? sourcePath, tempURL)
    }

    private static func makeValuationEngine() -> MLXInferenceEngine {
        var config = EngineConfiguration.standard
        config.promptCacheBytes = 0
        return MLXInferenceEngine(config)
    }
}
