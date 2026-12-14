import ArgumentParser
import BasaltBench
import BasaltCore
import BasaltInference
import Foundation

enum AdapterComposeMode: String, ExpressibleByArgument, CaseIterable, Sendable {
    case blockStack = "block-stack"
    case taskArithmetic = "task-arithmetic"
    case ties
    case dareLinear = "dare-linear"
    case dareTies = "dare-ties"
    case cat
    case moe
}

struct CATComposeOptions: ParsableArguments {
    @Option(name: .customLong("cat-dataset"), help: "Calibration JSONL file for --mode cat")
    var catDataset: String?

    @Option(name: .customLong("cat-iterations"), help: "CAT calibration iterations (default 20)")
    var catIterations: Int = 20

    @Option(name: .customLong("cat-lr"), help: "CAT calibration learning rate (default 0.05)")
    var catLearningRate: Float = 5e-2

    @Option(name: .customLong("cat-batch-size"), help: "CAT calibration batch size in 1...64 (default 2)")
    var catBatchSize: Int = 2

    @Option(name: .customLong("cat-max-seq-len"), help: "CAT calibration max sequence length in 16...32768 (default 256)")
    var catMaxSeqLen: Int = 256

    @Flag(name: .customLong("cat-global"), help: "Use independent per-projection CAT weights instead of tying weights per transformer layer")
    var catGlobal = false

    @Flag(name: .customLong("cat-normalize-softmax"), help: "Normalize CAT mixing weights onto the probability simplex via softmax")
    var catNormalizeSoftmax = false

    func buildConfig(seed: UInt64) -> CATSoupConfig {
        var config = CATSoupConfig(
            iterations: catIterations,
            learningRate: catLearningRate,
            batchSize: catBatchSize,
            maxSeqLen: catMaxSeqLen,
            perLayer: !catGlobal,
            seed: seed
        )
        config.normalizeWeights = catNormalizeSoftmax
        return config
    }
}

struct MoEComposeCLIOptionGroup: ParsableArguments {
    @Option(name: .customLong("moe-top-k"), help: "Active experts per token for --mode moe")
    var moeTopK: Int?

    @Flag(name: .customLong("moe-shared-a"), help: "Project composed MoE-LoRA experts onto a shared HydraLoRA A basis via SVD")
    var moeSharedA = false

    @Option(name: .customLong("moe-dataset"), help: "Optional calibration JSONL file to train moe_gate while keeping expert A/B frozen")
    var moeDataset: String?

    @Option(name: .customLong("moe-load-balance-weight"), help: "Switch-style router load-balance weight for --mode moe (default 0.01)")
    var moeLoadBalanceWeight: Float = 0.01

    @Option(name: .customLong("moe-iterations"), help: "MoE router calibration iterations with --moe-dataset (default 20)")
    var moeIterations: Int = 20

    @Option(name: .customLong("moe-lr"), help: "MoE router calibration learning rate with --moe-dataset (default 0.05)")
    var moeLearningRate: Float = 5e-2

    @Option(name: .customLong("moe-batch-size"), help: "MoE router calibration batch size with --moe-dataset (default 2)")
    var moeBatchSize: Int = 2

    @Option(name: .customLong("moe-max-seq-len"), help: "MoE router calibration max sequence length with --moe-dataset (default 256)")
    var moeMaxSeqLen: Int = 256

    func buildCalibrationSpec(seed: UInt64) -> MoERouterCalibrationSpec {
        MoERouterCalibrationSpec(
            iterations: moeIterations,
            learningRate: moeLearningRate,
            batchSize: moeBatchSize,
            maxSeqLen: moeMaxSeqLen,
            loadBalanceWeight: moeLoadBalanceWeight,
            seed: seed
        )
    }

    func buildComposeOptions(seed: UInt64) -> MoEComposeOptions {
        MoEComposeOptions(
            topK: moeTopK,
            sharedA: moeSharedA,
            loadBalanceWeight: moeDataset == nil ? 0.0 : moeLoadBalanceWeight,
            zeroInitGate: moeDataset == nil,
            seed: seed
        )
    }
}

struct ComposeAdaptersSubcommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "compose",
        abstract: "Compose or merge LoRA/DoRA adapters (block-stack, task-arithmetic, TIES, DARE-TIES, CAT LoRA Soups, MoE-LoRA) (#1075, #1136)"
    )

    @Argument(help: "Model repo id from the local cache, or a local model directory")
    var model: String

    @Option(name: .customLong("adapter"), help: "Adapter spec as [name=]<path>[:weight] (repeatable)")
    var adapters: [String] = []

    @Option(name: .long, help: "Composition mode: block-stack, task-arithmetic, ties, dare-linear, dare-ties, cat, or moe")
    var mode: AdapterComposeMode = .blockStack

    @Option(name: .long, help: "TIES top-k magnitude density in (0, 1] (default 0.2)")
    var density: Float = 0.2

    @Option(name: .customLong("dare-drop-rate"), help: "DARE random drop rate in [0, 1) (default 0.5)")
    var dareDropRate: Float = 0.5

    @Option(name: .long, help: "Post-merge scaling lambda (default 1.0)")
    var lambda: Float = 1.0

    @Option(name: .customLong("svd-rank"), help: "Optional SVD projection rank for merged LoRA adapters")
    var svdRank: Int?

    @OptionGroup
    var catOptions: CATComposeOptions

    @OptionGroup
    var moeOptions: MoEComposeCLIOptionGroup

    @Option(name: .long, help: "Deterministic seed for DARE masks, CAT batching, and MoE router init")
    var seed: UInt64 = 42

    @Option(name: .long, help: "Output directory for the composed adapter")
    var output: String

    var catDataset: String? { catOptions.catDataset }
    var catIterations: Int { catOptions.catIterations }
    var moeTopK: Int? { moeOptions.moeTopK }

    func validate() throws {
        let minSources = mode == .moe ? 2 : 1
        guard adapters.count >= minSources else {
            throw ValidationError("--mode \(mode.rawValue) requires at least \(minSources) --adapter entry")
        }
        let parsed = try resolveSources()
        var names = Set<String>()
        for source in parsed where !names.insert(source.name).inserted {
            throw ValidationError("duplicate adapter name '\(source.name)'")
        }
        try validateModeOptions(sourceCount: parsed.count)
    }

    func resolveSources() throws -> [SuperAdapterSpec.Source] {
        try adapters.enumerated().map { index, raw in
            try Self.parseSource(raw, index: index)
        }
    }

    func resolveMergeStrategy() -> AdapterMergeStrategy {
        switch mode {
        case .blockStack, .cat, .moe: .blockStack
        case .taskArithmetic: .taskArithmetic(scale: lambda, svdRank: svdRank)
        case .ties: .ties(density: density, scalingLambda: lambda, svdRank: svdRank)
        case .dareLinear: .dareLinear(dropRate: dareDropRate, scalingLambda: lambda, seed: seed, svdRank: svdRank)
        case .dareTies: .dareTies(density: density, dropRate: dareDropRate, scalingLambda: lambda, seed: seed, svdRank: svdRank)
        }
    }

    mutating func run() async throws {
        guard let modelPath = FileManager.default.fileExists(atPath: model) ? model : ModelCache.resolve(repoId: model)?.path else {
            throw ValidationError("Model '\(model)' is not in the local cache; run `basalt models download \(model)` first")
        }
        let sources = try resolveSources()
        let outDir = URL(fileURLWithPath: (output as NSString).expandingTildeInPath)
        let plan = ComposePlan(
            mode: mode,
            strategy: resolveMergeStrategy(),
            catDataset: catOptions.catDataset,
            catConfig: catOptions.buildConfig(seed: seed),
            moeDataset: moeOptions.moeDataset,
            moeComposeOptions: moeOptions.buildComposeOptions(seed: seed),
            moeCalibrationSpec: moeOptions.buildCalibrationSpec(seed: seed)
        )
        try await GPULock.withLock(timeout: .seconds(300)) { [modelPath, sources, outDir, plan] in
            let engine = MLXInferenceEngine()
            let orchestrator = ModelOrchestratorActor(engine: engine)
            defer { await orchestrator.shutdown() }
            try await orchestrator.loadModel(path: modelPath)
            try await Self.executeComposition(engine: engine, plan: plan, sources: sources, outDir: outDir)
        }
        print("composed (\(mode.rawValue)) adapter saved to \(outDir.path)")
    }
}

private struct ComposePlan: Sendable {
    let mode: AdapterComposeMode
    let strategy: AdapterMergeStrategy
    let catDataset: String?
    let catConfig: CATSoupConfig
    let moeDataset: String?
    let moeComposeOptions: MoEComposeOptions
    let moeCalibrationSpec: MoERouterCalibrationSpec
}

extension ComposeAdaptersSubcommand {
    private func validateModeOptions(sourceCount: Int) throws {
        do {
            try resolveMergeStrategy().validate(prefix: "compose")
        } catch {
            throw ValidationError(error.localizedDescription)
        }
        if mode == .cat {
            guard catOptions.catDataset != nil else { throw ValidationError("--mode cat requires --cat-dataset <jsonl>") }
            do {
                try catOptions.buildConfig(seed: seed).validate(prefix: "cat")
            } catch {
                throw ValidationError(error.localizedDescription)
            }
        }
        if mode != .moe && (moeOptions.moeDataset != nil || moeOptions.moeSharedA || moeOptions.moeTopK != nil) {
            throw ValidationError("--moe-dataset, --moe-shared-a and --moe-top-k require --mode moe")
        }
        if let topK = moeOptions.moeTopK {
            guard (1 ... sourceCount).contains(topK) else {
                throw ValidationError("--moe-top-k must be in 1...\(sourceCount)")
            }
        }
        if mode == .moe {
            do {
                try moeOptions.buildCalibrationSpec(seed: seed).validate(prefix: "moe_lora")
            } catch {
                throw ValidationError(error.localizedDescription)
            }
        }
    }

    static func parseSource(_ raw: String, index: Int) throws -> SuperAdapterSpec.Source {
        let name: String
        let remainder: String
        if let eq = raw.firstIndex(of: "=") {
            name = String(raw[..<eq]).trimmingCharacters(in: .whitespacesAndNewlines)
            remainder = String(raw[raw.index(after: eq)...])
        } else {
            name = "adapter-\(index)"
            remainder = raw
        }
        var pathPart = remainder
        var weight: Float = 1.0
        if let colon = remainder.lastIndex(of: ":"),
           let parsedWeight = Float(remainder[remainder.index(after: colon)...]),
           parsedWeight.isFinite {
            pathPart = String(remainder[..<colon])
            weight = parsedWeight
        }
        let expanded = (pathPart as NSString).expandingTildeInPath
        guard !name.isEmpty, !expanded.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw ValidationError("Invalid --adapter '\(raw)'; expected [name=]<path>[:weight]")
        }
        return SuperAdapterSpec.Source(name: name, directory: URL(fileURLWithPath: expanded), weight: weight)
    }

    private static func executeComposition(
        engine: MLXInferenceEngine,
        plan: ComposePlan,
        sources: [SuperAdapterSpec.Source],
        outDir: URL
    ) async throws {
        switch plan.mode {
        case .blockStack, .taskArithmetic, .ties, .dareLinear, .dareTies:
            try await engine.composeAdapters(sources: sources, strategy: plan.strategy, outputDirectory: outDir)
        case .cat:
            guard let catPath = plan.catDataset else {
                throw BasaltError.invalidRequestStructure(details: "cat: missing calibration dataset")
            }
            let examples = try AdapterCalibrationLoader.load(from: catPath)
            let report = try await engine.calibrateCATAdapters(
                sources: sources, calibrationExamples: examples, config: plan.catConfig, outputDirectory: outDir
            )
            print("cat loss: \(String(format: "%.4f", report.calibrationLossBefore)) -> \(String(format: "%.4f", report.calibrationLossAfter))")
        case .moe:
            let examples = try plan.moeDataset.map { try AdapterCalibrationLoader.load(from: $0) }
            let outcome = try await engine.composeMoELoRA(
                sources: sources,
                options: plan.moeComposeOptions,
                calibrationExamples: examples,
                calibrationSpec: examples == nil ? nil : plan.moeCalibrationSpec,
                outputDirectory: outDir
            )
            if let before = outcome.routingBefore, let after = outcome.routingAfter {
                print("moe router entropy: \(String(format: "%.3f", before.normalizedEntropy)) -> \(String(format: "%.3f", after.normalizedEntropy)), balance: \(String(format: "%.3f", before.loadBalanceScore)) -> \(String(format: "%.3f", after.loadBalanceScore))")
            }
        }
    }
}
