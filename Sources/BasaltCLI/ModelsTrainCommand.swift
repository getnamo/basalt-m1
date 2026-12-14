import ArgumentParser
import BasaltBench
import BasaltCore
import BasaltInference
import Foundation

struct TrainSubcommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "train",
        abstract: "Train LoRA, DoRA, QA-LoRA, AdaLoRA, VeRA, PHM, OFT, MoE-LoRA, alternative/sparse basis, classic PEFT, or full-rank models via SFT, DPO/SimPO/ORPO/KTO, GRPO/DAPO, PPO, or distributed training"
    )

    @Argument(help: "Model repo id from the local cache, or a local model directory")
    var model: String

    @Option(
        name: .long,
        help: "Dataset preset (nemotron:post-v2, nemotron:post-v1, nemotron:code, nemotron:math, nemotron:crossthink, nemotron:personas), hf:<org>/<repo>, or a local .jsonl file"
    )
    var dataset: String?

    @Option(name: .long, help: "Optional Hugging Face dataset subset/config name")
    var subset: String?

    @Option(name: .long, help: "Optional dataset split name (defaults to preset split or auto-detected split)")
    var split: String?

    @Option(name: .long, help: "Maximum corpus examples to sample deterministically (2...50000)")
    var maxRows: Int = 512

    @Option(name: .long, help: "Minimum pass_rate / score filter in [0, 1] for verified code or math traces")
    var minPassRate: Double?

    @Flag(name: .long, inversion: .prefixedNo, help: "Keep <think> reasoning spans in target completions")
    var includeReasoning = true

    @Option(name: .long, help: "Deterministic SplitMix64 sampling seed")
    var seed: UInt64 = 42

    @Option(name: .long, help: "Training iterations")
    var iterations: Int = 200

    @Option(name: .long, help: "Batch size (1...64)")
    var batchSize: Int = 2

    @Option(name: .long, help: "Optimizer learning rate")
    var learningRate: Float = 1e-4

    @OptionGroup
    var optimizerOptions: OptimizerTrainingOptions

    var optimizer: TrainingOptimizerKind { optimizerOptions.optimizer }

    @Option(name: .long, help: "Maximum tokenized sequence length (16...32768)")
    var maxSeqLen: Int = 2048

    @OptionGroup
    var longLoRA: LongLoRACoDesignOptions

    @Option(name: .long, help: "LoRA rank (or PHM / HiRA / RoRA / LR-LoRA factor rank)")
    var rank: Int = 16

    @Option(name: .long, help: "Optional comma-separated layer indices to adapt (default: all layers)")
    var layers: String?

    @OptionGroup
    var adapter: AdapterTrainingOptions

    @OptionGroup
    var moeOptions: MoELoRATrainingOptions

    @OptionGroup
    var spectral: SpectralVeRATrainingOptions

    @OptionGroup
    var basisOptions: AlternativeBasisTrainingOptions

    @Option(name: .long, help: "Output adapter directory (default ~/.basalt/adapters/<model fingerprint>/<timestamp>)")
    var output: String?

    @Option(name: .long, help: "Write resumable checkpoint every N steps; 0 disables")
    var checkpointEvery: Int = 50

    @Flag(name: .long, help: "Resume an interrupted SFT training run from --output/checkpoint")
    var resume = false

    @Flag(name: .long, help: "Run quality gate check after saving")
    var checkGate = false

    @Option(name: .customLong("dpo-pairs"), help: "Preference pairs JSONL for standalone offline DPO or two-stage SFT -> DPO refinement (#822)")
    var dpoPairs: String?

    @Option(name: .customLong("dpo-beta"), help: "DPO inverse temperature beta (> 0, default 0.1)")
    var dpoBeta: Float = 0.1

    @Option(name: .customLong("max-sharpening-tax"), help: "Maximum relative entropy drop 1 - H/H0 allowed during DPO before aborting (in (0, 1], default 0.8)")
    var maxSharpeningTax: Float = 0.8

    @Option(name: .customLong("min-entropy"), help: "Minimum policy entropy floor in nats allowed during DPO before aborting (>= 0, default 0.05)")
    var minEntropy: Float = 0.05

    @OptionGroup
    var preference: PreferenceTrainingOptions

    @OptionGroup
    var grpoOptions: GRPOTrainingOptions

    @OptionGroup
    var ppoOptions: PPOTrainingOptions

    @OptionGroup var sarmOptions: SARMTrainingOptions

    var grpo: Bool { grpoOptions.grpo }
    var dapo: Bool { grpoOptions.dapo }
    var grpoGroupSize: Int { grpoOptions.grpoGroupSize }
    var grpoBetaKL: Float { grpoOptions.grpoBetaKL }
    var grpoRounds: Int { grpoOptions.grpoRounds }
    var grpoTasks: Int { grpoOptions.grpoTasks }

    @Option(name: .customLong("quantized-base-bits"), help: "Quantized base weight bit-width (e.g. 4 or 8) to apply 40x LR scaling policy (#617)")
    var quantizedBaseBits: Int?

    @OptionGroup
    var adaLoRAOptions: AdaLoRATrainingOptions

    var adaLoRATargetRank: Int? { adaLoRAOptions.adaLoRATargetRank }

    @Option(name: .customLong("stability-telemetry-every"), help: "Sample training stability telemetry every N steps; 0 disables (#861)")
    var stabilityTelemetryEvery: Int = 0

    @OptionGroup
    var qatOptions: QATTrainingOptions

    @OptionGroup
    var fullRankOptions: FullRankTrainingOptions

    @OptionGroup
    var distributedOptions: DistributedTrainingOptions

    @OptionGroup var classicOptions: ClassicPEFTTrainingOptions
    @OptionGroup var dataValuationOptions: DataValuationOptions
    @OptionGroup var chunkedOptions: ChunkedTrainingCLIOptions
    func validate() throws {
        try optimizerOptions.validate()
        try adapter.validate()
        try validateDataValuation()
        try chunkedOptions.validate()
        try basisOptions.validate(adapterMethod: adapter.adapterMethod)
        try classicOptions.validate(adapterMethod: adapter.adapterMethod)
        try longLoRA.validate()
        if longLoRA.longLoRAGroupSize != nil && (dataset == nil || dpoPairs != nil || grpoOptions.isEnabled || ppoOptions.isEnabled) {
            throw ValidationError("--longlora-group-size requires --dataset without --dpo-pairs, --grpo, or --ppo")
        }
        try distributedOptions.validate(
            dataset: dataset,
            hasPreferenceOrRL: preferencePath != nil || grpoOptions.isEnabled || ppoOptions.isEnabled,
            resume: resume,
            hasLongLoRA: longLoRA.longLoRAGroupSize != nil,
            adaLoRATargetRank: adaLoRATargetRank
        )
        try validateModes()
        try validateSARMOptions()
        try validatePostTrainingOptions()
        try validateAdaLoRAOptions()
        try grpoOptions.validate()
        try ppoOptions.validate()
        try validateSpectralAndMoEOptions()
        try validateDistributedConflicts()
        try fullRankOptions.validate(
            hasDataset: dataset != nil,
            hasPostTrain: preferencePath != nil || grpoOptions.isEnabled || ppoOptions.isEnabled,
            adapter: adapter,
            conflicts: fullRankConflicts()
        )
        _ = try XrayFormatter.parseLayers(layers)
    }

    private func validateDistributedConflicts() throws {
        guard distributedOptions.isEnabled else { return }
        if let method = adapter.adapterMethod, method != "lora" {
            throw ValidationError("--distributed supports standard LoRA/FedMed-LoRA only; cannot combine with --adapter-method \(method)")
        }
        if adapter.hasImpliedOFT || adapter.hasImpliedPHM || adapter.hasImpliedQALoRA || basisOptions.hasImpliedBasisFlags || classicOptions.hasImpliedClassicOptions {
            throw ValidationError("--distributed cannot be combined with QA-LoRA, PHM, OFT, alternative basis, or classic PEFT options")
        }
        if moeOptions.hasImpliedMoE {
            throw ValidationError("--distributed cannot be combined with --moe-*")
        }
        if qatOptions.isEnabled {
            throw ValidationError("--distributed cannot be combined with --qad, --qarl, or --qat-target")
        }
        if fullRankOptions.fullRank {
            throw ValidationError("--distributed cannot be combined with --full-rank")
        }
        if spectral.hasCustomInitOrVeRA {
            throw ValidationError("--distributed cannot be combined with --vera-*, --adapter-init, or --initial-adapter")
        }
        try distributedOptions.validateOptimizerAndLayerConflicts(optimizerOptions: optimizerOptions, layers: layers)
    }

    private func fullRankConflicts() -> FullRankConflictContext {
        FullRankConflictContext(
            adaLoRATargetRank: (adaLoRATargetRank != nil || adaLoRAOptions.hasScheduleOverrides) ? (adaLoRATargetRank ?? 0) : nil,
            quantizedBaseBits: quantizedBaseBits,
            loraPlusRatio: optimizerOptions.loraPlusRatio,
            hasLongLoRA: longLoRA.longLoRAGroupSize != nil,
            hasMoE: moeOptions.hasImpliedMoE,
            hasSpectralOrVeRA: spectral.hasCustomInitOrVeRA || spectral.assumeResidualBase || spectral.spectralExport != .compensated,
            hasQAT: qatOptions.isEnabled,
            hasClassicOrBasis: classicOptions.hasImpliedClassicOptions || basisOptions.hasImpliedBasisFlags
        )
    }

    var preferencePath: String? { dpoPairs ?? preference.ktoData }

    mutating func run() async throws {
        guard let modelPath = FileManager.default.fileExists(atPath: model) ? model : ModelCache.resolve(repoId: model)?.path else {
            throw ValidationError("Model '\(model)' is not in the local cache; run `basalt models download \(model)` first")
        }
        if distributedOptions.isEnabled {
            try await runDistributedTraining(modelPath: modelPath)
            return
        }
        if sarmOptions.isEnabled { try await runSARM(modelPath: modelPath); return }
        if fullRankOptions.fullRank {
            try FullRankTrainer.validateModelDirectoryBeforeLoad(atPath: modelPath, prefix: "train")
        }
        let resolvedMethod = try adapter.resolveMethod(
            fallbackRank: rank,
            adaLoRATargetRank: adaLoRATargetRank,
            moeOptions: moeOptions,
            basisOptions: basisOptions,
            veraOptions: spectral,
            classicOptions: classicOptions
        )
        if let longLoRAConfig = try longLoRA.resolveConfig(), let dataset {
            try await runLongLoRACorpus(modelPath: modelPath, dataset: dataset, longLoRA: longLoRAConfig, method: resolvedMethod)
            return
        }
        if grpoOptions.isEnabled {
            try await runGRPO(modelPath: modelPath, method: resolvedMethod)
        } else if ppoOptions.isEnabled {
            try await runPPO(modelPath: modelPath, method: resolvedMethod)
        } else if let dataset, let pairsPath = preferencePath {
            try await runTwoStageSFTDPO(modelPath: modelPath, dataset: dataset, pairsPath: pairsPath, method: resolvedMethod)
        } else if let pairsPath = preferencePath {
            try await runOfflineDPO(modelPath: modelPath, pairsPath: pairsPath, method: resolvedMethod)
        } else if let dataset {
            try await runCorpusSFT(modelPath: modelPath, dataset: dataset, method: resolvedMethod)
        }
    }
}

extension TrainSubcommand {
    private func validateModes() throws {
        let hasPreference = preferencePath != nil
        let useGRPO = grpoOptions.isEnabled
        let usePPO = ppoOptions.isEnabled
        if !distributedOptions.isEnabled && !sarmOptions.isEnabled && dataset == nil && !hasPreference && !useGRPO && !usePPO {
            throw ValidationError("Provide at least one training mode: --dataset, --dpo-pairs, --kto-data, --grpo, --dapo, --ppo, or --sarm-pairs")
        }
        if useGRPO && (dataset != nil || hasPreference || usePPO) {
            throw ValidationError("--grpo/--dapo cannot be combined with --dataset, --dpo-pairs, --kto-data, or --ppo")
        }
        if usePPO && (dataset != nil || hasPreference || useGRPO) {
            throw ValidationError("--ppo cannot be combined with --dataset, --dpo-pairs, --kto-data, or --grpo/--dapo")
        }
        try validateResumeFlags(usePPO: usePPO)
    }

    private func validateResumeFlags(usePPO: Bool) throws {
        if resume && dataset == nil {
            throw ValidationError("--resume requires --dataset")
        }
        if resume && spectral.initialAdapter != nil {
            throw ValidationError("--initial-adapter cannot be combined with --resume")
        }
        if usePPO && spectral.initialAdapter != nil {
            throw ValidationError("--initial-adapter cannot be combined with --ppo")
        }
    }

    private func validateSpectralAndMoEOptions() throws {
        try moeOptions.validate(adapterMethod: adapter.adapterMethod)
        if moeOptions.hasImpliedMoE && (spectral.requestsVeRA || spectral.adapterInit != .standard) {
            throw ValidationError("--moe-* options cannot be combined with --vera-* or --adapter-init")
        }
        let isAnyPrefOrRL = preferencePath != nil || grpoOptions.isEnabled || ppoOptions.isEnabled
        let resolved = try? adapter.resolveMethod(
            fallbackRank: rank,
            adaLoRATargetRank: adaLoRATargetRank,
            moeOptions: moeOptions,
            basisOptions: basisOptions,
            veraOptions: spectral,
            classicOptions: classicOptions
        )
        try qatOptions.validate(isSFT: dataset != nil, isPrefOrRL: isAnyPrefOrRL, method: resolved)
        let isStandalonePrefOrRL = grpoOptions.isEnabled || ppoOptions.isEnabled || (preferencePath != nil && dataset == nil)
        try spectral.validate(adapter: adapter, fallbackRank: rank, isPreferenceOrRL: isStandalonePrefOrRL, basisOptions: basisOptions)
        guard spectral.spectralExport == .residualBase else { return }
        if checkGate {
            throw ValidationError("--spectral-export residual-base writes a standalone residual checkpoint and cannot be combined with --check-gate")
        }
        if dataset != nil && preferencePath != nil {
            throw ValidationError("--spectral-export residual-base cannot be combined with two-stage SFT -> DPO (--dpo-pairs / --kto-data)")
        }
    }

    private func validatePostTrainingOptions() throws {
        try requireValid(dpoBeta.isFinite && dpoBeta > 0 && dpoBeta <= 100, "--dpo-beta must be finite and in (0, 100]")
        try requireValid(maxSharpeningTax.isFinite && maxSharpeningTax > 0 && maxSharpeningTax <= 1, "--max-sharpening-tax must be finite and in (0, 1]")
        try requireValid(minEntropy.isFinite && minEntropy >= 0, "--min-entropy must be finite and >= 0")
        try requireValid(stabilityTelemetryEvery >= 0, "--stability-telemetry-every must be 0 or positive")
        try preference.validate(dpoPairs: dpoPairs)
    }

    private func requireValid(_ condition: Bool, _ message: String) throws {
        guard condition else { throw ValidationError(message) }
    }

    private func validateAdaLoRAOptions() throws {
        if let targetRank = adaLoRATargetRank {
            guard dataset != nil else {
                throw ValidationError("--adalora-target-rank requires --dataset")
            }
            let resolved = try adapter.resolveMethod(fallbackRank: rank, adaLoRATargetRank: targetRank)
            _ = try adaLoRAOptions.resolveSchedule(method: resolved, fallbackRank: rank, totalSteps: iterations)
        } else if adapter.adapterMethod == "adalora" {
            guard dataset != nil else {
                throw ValidationError("--adapter-method adalora requires --dataset")
            }
            let resolved = try adapter.resolveMethod(fallbackRank: rank)
            _ = try adaLoRAOptions.resolveSchedule(method: resolved, fallbackRank: rank, totalSteps: iterations)
        } else if adaLoRAOptions.hasScheduleOverrides {
            throw ValidationError("--adalora-* schedule flags require AdaLoRA adapter method")
        }
    }
}

extension TrainSubcommand {
    func buildCorpusRequest(
        dataset: String,
        method: AdapterMethod?,
        effectiveLR: Float,
        outputPath: String?,
        applyOverlay: Bool
    ) -> CorpusTrainRequest {
        var corpus = CorpusSourceSpec(source: dataset, subset: subset, split: split, maxRows: maxRows, includeReasoning: includeReasoning)
        corpus.minPassRate = minPassRate
        corpus.seed = seed
        var request = CorpusTrainRequest(corpus: corpus)
        request.layers = try? XrayFormatter.parseLayers(layers)
        request.rank = rank
        request.method = fullRankOptions.fullRank ? nil : method
        request.optimizer = optimizer
        request.optimizerOptions = optimizerOptions.buildOptions()
        (request.iterations, request.batchSize, request.learningRate, request.maxSeqLen) = (iterations, batchSize, effectiveLR, maxSeqLen)
        (request.output, request.checkpointEvery, request.resume, request.applyOverlay) = (outputPath, checkpointEvery, resume, applyOverlay)
        request.dpoPairsPath = preferencePath
        request.quantizedBaseBits = quantizedBaseBits
        request.adaLoRATargetRank = adaLoRATargetRank
        request.adaLoRASchedule = try? adaLoRAOptions.resolveSchedule(method: method, fallbackRank: rank, totalSteps: iterations)
        if spectral.adapterInit != .standard {
            request.adapterInit = spectral.adapterInit
            request.spectralOptions = spectral.resolvedSpectralOptions(seed: seed)
        }
        request.stabilityTelemetryEvery = stabilityTelemetryEvery > 0 ? stabilityTelemetryEvery : nil
        request.qat = try? qatOptions.buildConfig()
        request.loftqIterations = spectral.adapterInit == .standard ? nil : spectral.loftqIterations
        request.initialAdapterPath = spectral.initialAdapter
        request.assumeResidualBase = spectral.assumeResidualBase ? true : nil
        request.fullRank = fullRankOptions.fullRank
        request.gradAccumSteps = fullRankOptions.gradAccumSteps
        request.ulmfit = try? classicOptions.buildULMFiTConfig()
        request.chunked = chunkedOptions.rawOptions
        return request
    }

    func buildDPOConfig(
        pairsPath: String,
        method: AdapterMethod?,
        effectiveLR: Float,
        outputPath: String?,
        initialAdapterPath: String?
    ) -> OfflineDPOConfig {
        let algorithm = (try? preference.resolvedAlgorithm()) ?? (preference.ktoData != nil ? .kto : .dpo)
        var config = OfflineDPOConfig(
            pairsPath: pairsPath,
            beta: preference.resolvedBeta(defaultBeta: dpoBeta, algorithm: algorithm),
            iterations: iterations,
            learningRate: effectiveLR,
            batchSize: batchSize,
            maxSeqLen: maxSeqLen
        )
        config.algorithm = algorithm
        config.referenceFree = algorithm.isReferenceFree
        config.simpoGamma = preference.simpoGamma
        config.ktoDesirableWeight = preference.ktoDesirableWeight
        config.ktoUndesirableWeight = preference.ktoUndesirableWeight
        config.ktoZ0EMADecay = preference.ktoZ0EMADecay
        config.rank = rank
        config.layers = try? XrayFormatter.parseLayers(layers)
        config.method = method
        config.optimizer = optimizer
        config.optimizerOptions = optimizerOptions.buildOptions(weightDecay: config.weightDecay)
        config.seed = seed
        config.initialAdapterPath = initialAdapterPath
        config.assumeResidualBase = spectral.assumeResidualBase ? true : nil
        config.output = outputPath
        config.applyOverlay = checkGate
        config.gate = checkGate ? GateRequest(heldOut: CorpusTrainRequest.defaultHeldOutPrompts) : nil
        config.adaLoRASchedule = try? adaLoRAOptions.resolveSchedule(method: method, fallbackRank: rank, totalSteps: iterations)
        config.stabilityTelemetryEvery = stabilityTelemetryEvery > 0 ? stabilityTelemetryEvery : nil
        config.maxSharpeningTax = maxSharpeningTax
        config.minEntropy = minEntropy
        config.qat = try? qatOptions.buildConfig()
        config.rubricPath = preference.dpoRubric
        config.rubric = preference.dpoRubric.flatMap { try? RubricDefinition.load(from: $0, prefix: "dpo") }
        config.minRubricMargin = preference.minRubricMargin
        config.chunked = chunkedOptions.rawOptions
        return config
    }

    func buildGRPOConfig(method: AdapterMethod?, effectiveLR: Float) -> GRPOConfig {
        var config = grpoOptions.makeConfig(seed: seed, effectiveLR: effectiveLR)
        config.optimizer = optimizer
        config.optimizerOptions = optimizerOptions.buildOptions(weightDecay: config.weightDecay)
        config.rank = rank
        config.layers = try? XrayFormatter.parseLayers(layers)
        config.method = method
        config.output = output
        config.applyOverlay = checkGate
        config.stabilityTelemetryEvery = stabilityTelemetryEvery > 0 ? stabilityTelemetryEvery : nil
        config.qat = try? qatOptions.buildConfig()
        config.initialAdapterPath = spectral.initialAdapter
        config.assumeResidualBase = spectral.assumeResidualBase ? true : nil
        config.chunked = chunkedOptions.rawOptions
        return config
    }
}

extension TrainSubcommand {
    private static func makeTrainingEngine() -> MLXInferenceEngine {
        var config = EngineConfiguration.standard
        config.promptCacheBytes = 0
        return MLXInferenceEngine(config)
    }

    private func runDistributedTraining(modelPath: String) async throws {
        let effectiveLR = try QuantizedLRPolicy.effectiveLearningRate(baseLR: learningRate, weightBits: quantizedBaseBits)
        let resolvedScale: Float? = adapter.hasImpliedLoRA ? try adapter.resolvedLoRAScale(rank: rank) : nil
        let template = buildCorpusRequest(
            dataset: dataset ?? "",
            method: resolvedScale.map { .lora(rank: rank, scale: $0) },
            effectiveLR: effectiveLR,
            outputPath: output,
            applyOverlay: false
        )
        let request = try distributedOptions.buildRequest(modelPath: modelPath, corpusTemplate: template, adapterScale: resolvedScale)
        let report = try await GPULock.withLock(timeout: .seconds(300)) { [request] in
            let engine = Self.makeTrainingEngine()
            return try await engine.trainDistributed(request)
        }
        print("Distributed training (\(report.mode.rawValue)) completed: rounds=\(report.roundsCompleted) loss=\(report.initialMeanLoss)->\(report.finalMeanLoss) peers=\(report.activePeerIds.joined(separator: ","))")
        if !report.evictedPeerIds.isEmpty {
            print("Evicted disconnected peers: \(report.evictedPeerIds.joined(separator: ","))")
        }
        if let out = report.outputDirectory {
            print("Adapter checkpoint: \(out)")
        }
    }

    private func runCorpusSFT(modelPath: String, dataset: String, method: AdapterMethod?) async throws {
        let (effectiveDataset, tempValURL) = try await prepareDatasetWithValuation(modelPath: modelPath, sourcePath: dataset)
        defer { if let tempValURL { try? FileManager.default.removeItem(at: tempValURL) } }
        let effectiveLR = try QuantizedLRPolicy.effectiveLearningRate(baseLR: learningRate, weightBits: quantizedBaseBits)
        let request = buildCorpusRequest(dataset: effectiveDataset, method: method, effectiveLR: effectiveLR, outputPath: output, applyOverlay: checkGate)
        let report = try await GPULock.withLock(timeout: .seconds(300)) { [modelPath, request] in
            let engine = Self.makeTrainingEngine()
            let orchestrator = ModelOrchestratorActor(engine: engine)
            defer { await orchestrator.shutdown() }
            try await orchestrator.loadModel(path: modelPath)
            return try await engine.trainCorpus(request, lease: nil)
        }
        printCorpusSummary(report)
    }

    private func runOfflineDPO(modelPath: String, pairsPath: String, method: AdapterMethod?) async throws {
        let (effectivePairs, tempValURL) = try await prepareDatasetWithValuation(modelPath: modelPath, sourcePath: pairsPath)
        defer { if let tempValURL { try? FileManager.default.removeItem(at: tempValURL) } }
        let effectiveLR = try QuantizedLRPolicy.effectiveLearningRate(baseLR: learningRate, weightBits: quantizedBaseBits)
        let config = buildDPOConfig(pairsPath: effectivePairs, method: method, effectiveLR: effectiveLR, outputPath: output, initialAdapterPath: spectral.initialAdapter)
        let report = try await GPULock.withLock(timeout: .seconds(300)) { [modelPath, config] in
            let engine = Self.makeTrainingEngine()
            let orchestrator = ModelOrchestratorActor(engine: engine)
            defer { await orchestrator.shutdown() }
            try await orchestrator.loadModel(path: modelPath)
            return try await engine.trainOfflineDPO(config)
        }
        printDPOSummary(report)
    }

    func resolvedTwoStageParameters(pairsPath: String) throws -> (algorithm: OfflinePreferenceAlgorithm, stages: (sftLR: Float, dpoLR: Float, beta: Float)) {
        let algorithm = try preference.resolvedAlgorithm()
        let resolvedBeta = preference.resolvedBeta(defaultBeta: dpoBeta, algorithm: algorithm)
        let policy = TwoStageSFTDPOPolicy(baseLearningRate: learningRate, dpoLearningRateRatio: 0.2, dpoBeta: resolvedBeta, dpoPairsPath: pairsPath)
        return (algorithm, try policy.resolvedStages(weightBits: quantizedBaseBits))
    }

    static func twoStageOutputDirectory(sftDirectory: String?, algorithm: OfflinePreferenceAlgorithm) -> String? {
        sftDirectory.map { "\($0)-\(algorithm.rawValue)" }
    }

    private func runTwoStageSFTDPO(
        modelPath: String,
        dataset: String,
        pairsPath: String,
        method: AdapterMethod?
    ) async throws {
        let (algorithm, stages) = try resolvedTwoStageParameters(pairsPath: pairsPath)
        let sftOutput = output.map { URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath).standardizedFileURL.path + "-sft" }
        let sftRequest = buildCorpusRequest(dataset: dataset, method: method, effectiveLR: stages.sftLR, outputPath: sftOutput, applyOverlay: false)
        let dpoTemplate = buildDPOConfig(pairsPath: pairsPath, method: method, effectiveLR: stages.dpoLR, outputPath: output, initialAdapterPath: nil)
        let (sftReport, dpoReport) = try await GPULock.withLock(timeout: .seconds(300)) { [modelPath, sftRequest, dpoTemplate] in
            let engine = Self.makeTrainingEngine()
            let orchestrator = ModelOrchestratorActor(engine: engine)
            defer { await orchestrator.shutdown() }
            try await orchestrator.loadModel(path: modelPath)
            let sft = try await engine.trainCorpus(sftRequest, lease: nil)
            var dpoConfig = dpoTemplate
            dpoConfig.initialAdapterPath = sft.adapterDirectory
            if dpoConfig.output == nil {
                dpoConfig.output = Self.twoStageOutputDirectory(sftDirectory: sft.adapterDirectory, algorithm: algorithm)
            }
            let dpo = try await engine.trainOfflineDPO(dpoConfig)
            return (sft, dpo)
        }
        printCorpusSummary(sftReport)
        printDPOSummary(dpoReport)
    }

    private func runGRPO(modelPath: String, method: AdapterMethod?) async throws {
        let effectiveLR = try QuantizedLRPolicy.effectiveLearningRate(baseLR: learningRate, weightBits: quantizedBaseBits)
        let config = buildGRPOConfig(method: method, effectiveLR: effectiveLR)
        let tasks = try RLVRTask.load(config.tasks)
        let scorers = try grpoOptions.makeScorers(tasks: tasks)
        let report = try await GPULock.withLock(timeout: .seconds(300)) { [modelPath, config, tasks, scorers] in
            let engine = Self.makeTrainingEngine()
            let orchestrator = ModelOrchestratorActor(engine: engine)
            defer { await orchestrator.shutdown() }
            try await orchestrator.loadModel(path: modelPath)
            return try await engine.trainGRPO(config, tasks: tasks, scorer: scorers.sync, asyncScorer: scorers.async)
        }
        print("grpo accuracy: \(String(format: "%.3f", report.accuracyBefore)) -> \(String(format: "%.3f", report.accuracyAfter)), updates: \(report.updatesApplied), skipped: \(report.skippedGroups), resamples: \(report.dynamicResamples), prompts: \(report.uniquePromptsEvaluated), mean KL: \(String(format: "%.4f", report.meanKL)), gate: \(report.gatePassed ? "passed" : "failed")")
        if let stability = report.stabilitySummary { print(stability.formattedSummaryLine()) }
        print("adapter: \(report.outputPath)")
    }

    private func printCorpusSummary(_ report: CorpusTrainReport) {
        print("corpus: \(report.fetchedRows) fetched, \(report.keptRows) train, \(report.heldOutRows) held-out")
        print("held-out NLL: \(report.nllBefore.map { String(format: "%.3f", $0) } ?? "-") -> \(report.nllAfter.map { String(format: "%.3f", $0) } ?? "-")")
        if let step = report.resumedAt { print("resumed at step \(step) of \(iterations)") }
        if let stability = report.provenance?.stabilitySummary { print(stability.formattedSummaryLine()) }
        if let curve = report.provenance?.qkClipCurve, let first = curve.first, let last = curve.last {
            let peak = curve.map(\.maxLogit).max() ?? 0
            let clipped = curve.filter { $0.clippedLayers > 0 }.count
            print("qk-clip: steps=\(curve.count) maxLogit=\(String(format: "%.2f", first.maxLogit))->\(String(format: "%.2f", last.maxLogit)) peak=\(String(format: "%.2f", peak)) clippedSteps=\(clipped)")
        }
        if let ranks = report.provenance?.adaLoRARanks, !ranks.isEmpty {
            let values = Array(ranks.values)
            let avg = Double(values.reduce(0, +)) / Double(values.count)
            print("adalora ranks: matrices=\(values.count) avg=\(String(format: "%.2f", avg)) range=\(values.min() ?? 0)...\(values.max() ?? 0)")
        }
        if report.provenance?.fullRank == true, let params = report.provenance?.fullRankTrainableParams {
            print("full-rank: optimizer=\(optimizer.rawValue), trainableParams=\(params), gradAccumSteps=\(fullRankOptions.gradAccumSteps)")
        }
        print("adapter: \(report.adapterDirectory ?? "-")")
    }

    private func printDPOSummary(_ report: OfflineDPOReport) {
        let label = ((try? preference.resolvedAlgorithm()) ?? (preference.ktoData != nil ? .kto : .dpo)).rawValue
        print("\(label) margin: \(String(format: "%.3f", report.meanMarginBefore)) -> \(String(format: "%.3f", report.meanMarginAfter)), accuracy: \(String(format: "%.3f", report.preferenceAccuracyBefore)) -> \(String(format: "%.3f", report.preferenceAccuracyAfter)), KL: \(String(format: "%.4f", report.klDivergence))")
        if let before = report.entropyBefore, let after = report.entropyAfter, let tax = report.sharpeningTax {
            print("\(label) entropy: \(String(format: "%.3f", before)) -> \(String(format: "%.3f", after)), sharpening tax: \(String(format: "%.3f", tax))")
        }
        if let gatePassed = report.gatePassed {
            print("\(label) gate: \(gatePassed ? "passed" : "failed")")
        }
        if let stability = report.stabilitySummary { print(stability.formattedSummaryLine()) }
        print("adapter: \(report.outputPath)")
    }
}
