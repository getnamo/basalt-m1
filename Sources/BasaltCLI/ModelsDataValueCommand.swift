import ArgumentParser
import BasaltBench
import BasaltCore
import BasaltInference
import Foundation

extension DataValuationMethod: ExpressibleByArgument {}
extension GlobalImportanceMethod: ExpressibleByArgument {}

struct DataValuationOptions: ParsableArguments {
    @Flag(name: .customLong("data-valuation"), help: "Enable 1-run Data Shapley / Beta Shapley / Data Banzhaf / Leave-One-Out sample valuation")
    var dataValuation = false

    @Option(name: .customLong("prune-bottom-fraction"), help: "Prune bottom fraction of lowest-value samples in [0, 0.9] (default 0.0)")
    var pruneBottomFraction: Double = 0.0

    @Option(name: .customLong("valuation-method"), help: "Data valuation method: in_run_shapley (default), beta_shapley, data_banzhaf, or leave_one_out")
    var valuationMethod: DataValuationMethod = .inRunShapley

    @Option(name: .customLong("valuation-val-fraction"), help: "Held-out validation fraction in (0, 0.9] (default 0.2)")
    var valuationValFraction: Double = 0.2

    @Option(name: .customLong("beta-alpha"), help: "Beta Shapley alpha parameter > 0 (default 4.0)")
    var betaAlpha: Double = 4.0

    @Option(name: .customLong("beta-beta"), help: "Beta Shapley beta parameter > 0 (default 1.0)")
    var betaBeta: Double = 1.0

    var isEnabled: Bool { dataValuation || pruneBottomFraction > 0.0 }

    func validate() throws {
        guard pruneBottomFraction.isFinite, pruneBottomFraction >= 0.0, pruneBottomFraction <= 0.9 else {
            throw ValidationError("--prune-bottom-fraction must be finite and in [0, 0.9]")
        }
        guard valuationValFraction.isFinite, valuationValFraction > 0.0, valuationValFraction <= 0.9 else {
            throw ValidationError("--valuation-val-fraction must be finite and in (0, 0.9]")
        }
        guard betaAlpha.isFinite, betaAlpha > 0.0, betaAlpha <= 1000.0 else {
            throw ValidationError("--beta-alpha must be finite and in (0, 1000]")
        }
        guard betaBeta.isFinite, betaBeta > 0.0, betaBeta <= 1000.0 else {
            throw ValidationError("--beta-beta must be finite and in (0, 1000]")
        }
    }

    func buildRequest(
        datasetPath: String? = nil,
        validationPath: String? = nil
    ) throws(BasaltError) -> DataValuationRequest {
        var req = DataValuationRequest(
            method: valuationMethod,
            pruneBottomFraction: pruneBottomFraction,
            validationFraction: valuationValFraction,
            betaAlpha: betaAlpha,
            betaBeta: betaBeta
        )
        req.datasetPath = datasetPath
        req.validationPath = validationPath
        try req.validate()
        return req
    }
}

struct DataValueSubcommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "data-value",
        abstract: "Compute 1-run Data Shapley / Beta Shapley / Data Banzhaf / LOO sample values or LOCO / SAGE / SPVIM global feature importance"
    )

    @Argument(help: "Model repo id from the local cache, or a local model directory (required unless --game is specified)")
    var model: String?

    @Option(name: .long, help: "Training or calibration dataset path (.jsonl or plain text lines)")
    var dataset: String?

    @Option(name: .long, help: "Optional held-out validation dataset path")
    var validation: String?

    @Option(name: .long, help: "Optional inline coalition game JSON file for cooperative valuation or global feature importance")
    var game: String?

    @Option(name: .customLong("importance-method"), help: "Global feature importance method over --game: loco, sage, or spvim")
    var importanceMethod: GlobalImportanceMethod?

    @Option(name: .long, help: "Coalition evaluation budget for SAGE/SPVIM (default 128)")
    var budget: Int = 128

    @OptionGroup
    var valuation: DataValuationOptions

    @Option(name: .long, help: "1-run valuation gradient steps (default 1)")
    var iterations: Int = 1

    @Option(name: .customLong("learning-rate"), help: "Step scale for 1-run gradient valuation (default 1e-4)")
    var learningRate: Float = 1e-4

    @Option(name: .customLong("max-seq-len"), help: "Maximum sequence token length (default 512)")
    var maxSeqLen: Int = 512

    @Option(name: .long, help: "Deterministic SplitMix64 seed (default 42)")
    var seed: UInt64 = 42

    @Option(name: .long, help: "Optional output path for pruned dataset")
    var output: String?

    @Flag(name: .long, help: "Emit JSON output")
    var json = false

    func validate() throws {
        try valuation.validate()
        if game == nil && dataset == nil {
            throw ValidationError("Provide --dataset or --game")
        }
        if game != nil && dataset != nil {
            throw ValidationError("Specify either --dataset or --game, not both")
        }
        if importanceMethod != nil && game == nil {
            throw ValidationError("--importance-method requires --game")
        }
        guard (ExplainabilityLimits.minBudget ... ExplainabilityLimits.maxBudget).contains(budget) else {
            throw ValidationError("--budget must be in \(ExplainabilityLimits.minBudget)...\(ExplainabilityLimits.maxBudget)")
        }
        guard (1 ... 1000).contains(iterations) else {
            throw ValidationError("--iterations must be in 1...1000")
        }
        guard learningRate.isFinite, learningRate > 0, learningRate <= 1.0 else {
            throw ValidationError("--learning-rate must be finite and in (0, 1]")
        }
        guard (16 ... 32_768).contains(maxSeqLen) else {
            throw ValidationError("--max-seq-len must be in 16...32768")
        }
    }

    mutating func run() async throws {
        if let gamePath = game {
            try runGameMode(gamePath: gamePath)
            return
        }
        guard let modelArg = model else {
            throw ValidationError("Provide a model repo id or local model directory when using --dataset")
        }
        guard let modelPath = FileManager.default.fileExists(atPath: modelArg) ? modelArg : ModelCache.resolve(repoId: modelArg)?.path else {
            throw ValidationError("Model '\(modelArg)' is not in the local cache; run `basalt models download \(modelArg)` first")
        }
        if let dataset {
            _ = try DataValuationFileReader.readRegularFile(at: dataset)
        }
        if let validation {
            _ = try DataValuationFileReader.readRegularFile(at: validation)
        }
        var request = try valuation.buildRequest(datasetPath: dataset, validationPath: validation)
        request.iterations = iterations
        request.learningRate = learningRate
        request.maxSeqLen = maxSeqLen
        request.seed = seed
        request.outputPath = output
        try request.validate()
        let report = try await GPULock.withLock(timeout: .seconds(300)) { [modelPath, request] in
            var config = EngineConfiguration.standard
            config.promptCacheBytes = 0
            let engine = MLXInferenceEngine(config)
            let orchestrator = ModelOrchestratorActor(engine: engine)
            defer { await orchestrator.shutdown() }
            try await orchestrator.loadModel(path: modelPath)
            return try await engine.runDataValuation(request)
        }
        try printValuationReport(report)
    }

    private func runGameMode(gamePath: String) throws {
        let (_, data) = try DataValuationFileReader.readRegularFile(at: gamePath)
        let spec = try JSONDecoder().decode(InlineCoalitionGameSpec.self, from: data)
        try spec.validate()
        if let importanceMethod {
            let config = GlobalImportanceConfig(method: importanceMethod, budget: budget, seed: seed)
            let report = try GlobalImportanceCore.evaluateInlineGame(spec, config: config)
            try printImportanceReport(report)
            return
        }
        var request = try valuation.buildRequest()
        request.game = spec
        request.seed = seed
        request.outputPath = output
        let report = try DataValuationCore.evaluateInlineGame(request)
        try printValuationReport(report)
    }

    private func printValuationReport(_ report: DataValuationReport) throws {
        if json {
            try printEncoded(report)
            return
        }
        print("data-value (\(report.method.rawValue)): samples=\(report.sampleCount) val=\(report.validationCount) pruned=\(report.prunedCount)")
        for entry in report.entries.prefix(10) {
            let tag = entry.pruned ? "PRUNE" : "KEEP"
            print("  [\(entry.index)] \(tag) score=\(String(format: "%.6f", entry.score))")
        }
    }

    private func printImportanceReport(_ report: GlobalImportanceReport) throws {
        if json {
            try printEncoded(report)
            return
        }
        print("global-importance (\(report.method.rawValue)): features=\(report.featureCount) evals=\(report.evaluationsUsed) exact=\(report.isExact)")
        for entry in report.entries.prefix(10) {
            print("  [\(entry.index)] importance=\(String(format: "%.6f", entry.importance)) se=\(String(format: "%.6f", entry.stdError)) ci=[\(String(format: "%.6f", entry.confidenceLower)), \(String(format: "%.6f", entry.confidenceUpper))]")
        }
    }

    private func printEncoded<T: Encodable>(_ value: T) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(
            positiveInfinity: "inf",
            negativeInfinity: "-inf",
            nan: "nan"
        )
        let data = try encoder.encode(value)
        print(String(decoding: data, as: UTF8.self))
    }
}
