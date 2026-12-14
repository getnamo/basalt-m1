import ArgumentParser
import BasaltBench
import BasaltCore
import BasaltInference
import Foundation

struct SARMTrainingOptions: ParsableArguments {
    @Option(name: .customLong("sarm-pairs"), help: "Preference pairs JSONL to train a Sparse Autoencoder Reward Model (#1178)")
    var sarmPairs: String?

    @Option(name: .customLong("sarm-sae-dim"), help: "SAE dictionary width (1...65536, default 1024)")
    var sarmSAEDim: Int = 1024

    @Option(name: .customLong("sarm-topk"), help: "Active Top-K SAE features per token when using topk sparsity (default 32)")
    var sarmTopK: Int = 32

    @Option(name: .customLong("sarm-sparsity-mode"), help: "SAE sparsity activation: topk or jumprelu (default topk)")
    var sarmSparsityMode: String = "topk"

    @Option(name: .customLong("sarm-jump-threshold"), help: "Initial JumpReLU threshold in [1e-6, 1e3] (default 0.1)")
    var sarmJumpThreshold: Float = 0.1

    @Option(name: .customLong("sarm-stage"), help: "SARM training schedule: two_stage or joint (default two_stage)")
    var sarmStage: String = "two_stage"

    @Option(name: .customLong("sarm-recon-weight"), help: "SAE reconstruction MSE weight >= 0 (default 1.0)")
    var sarmReconWeight: Float = 1.0

    @Option(name: .customLong("sarm-l1-weight"), help: "SAE L1 sparsity penalty weight >= 0 (default 1e-3)")
    var sarmL1Weight: Float = 1e-3

    var isEnabled: Bool { sarmPairs != nil }

    func resolvedSparsityMode() throws -> SARMSparsityMode {
        switch sarmSparsityMode.lowercased() {
        case "topk", "top_k", "top-k":
            return .topK(sarmTopK)
        case "jumprelu", "jump_relu", "jump-relu":
            return .jumpReLU(sarmJumpThreshold)
        default:
            throw ValidationError("--sarm-sparsity-mode must be 'topk' or 'jumprelu', got '\(sarmSparsityMode)'")
        }
    }

    func resolvedStage() throws -> SARMTrainingStage {
        switch sarmStage.lowercased() {
        case "two_stage", "two-stage":
            return .twoStage
        case "joint":
            return .joint
        default:
            throw ValidationError("--sarm-stage must be 'two_stage' or 'joint', got '\(sarmStage)'")
        }
    }

    func validateRanges() throws {
        guard (1 ... SARMConfig.maxSAEDim).contains(sarmSAEDim) else {
            throw ValidationError("--sarm-sae-dim must be in 1...\(SARMConfig.maxSAEDim)")
        }
        let mode = try resolvedSparsityMode()
        do {
            try mode.validate(saeDim: sarmSAEDim, prefix: "sarm")
        } catch {
            throw ValidationError(error.localizedDescription)
        }
        _ = try resolvedStage()
        guard sarmReconWeight.isFinite, sarmReconWeight >= 0, sarmReconWeight <= 1_000 else {
            throw ValidationError("--sarm-recon-weight must be finite and in [0, 1000]")
        }
        guard sarmL1Weight.isFinite, sarmL1Weight >= 0, sarmL1Weight <= 1_000 else {
            throw ValidationError("--sarm-l1-weight must be finite and in [0, 1000]")
        }
    }

    func makeConfig(
        iterations: Int,
        batchSize: Int,
        learningRate: Float,
        maxSeqLen: Int,
        seed: UInt64,
        output: String?
    ) throws -> SARMTrainConfig {
        guard let pairsPath = sarmPairs?.trimmingCharacters(in: .whitespacesAndNewlines), !pairsPath.isEmpty else {
            throw ValidationError("--sarm-pairs cannot be empty")
        }
        var config = SARMTrainConfig(
            pairsPath: pairsPath,
            saeDim: sarmSAEDim,
            sparsityMode: try resolvedSparsityMode(),
            stage: try resolvedStage(),
            iterations: iterations,
            learningRate: learningRate
        )
        config.batchSize = batchSize
        config.maxSeqLen = maxSeqLen
        config.reconWeight = sarmReconWeight
        config.l1Weight = sarmL1Weight
        config.seed = seed
        config.output = output
        try config.validate(prefix: "sarm")
        return config
    }
}

extension TrainSubcommand {
    func validateSARMOptions() throws {
        try sarmOptions.validateRanges()
        guard sarmOptions.isEnabled else { return }
        guard let pairs = sarmOptions.sarmPairs?.trimmingCharacters(in: .whitespacesAndNewlines), !pairs.isEmpty else {
            throw ValidationError("--sarm-pairs cannot be empty")
        }
        try validateSARMModeConflicts()
        try validateSARMAdapterConflicts()
        do {
            _ = try buildSARMConfig()
        } catch let error as ValidationError {
            throw error
        } catch {
            throw ValidationError(error.localizedDescription)
        }
    }

    private func validateSARMModeConflicts() throws {
        let conflictingModes = [
            dataset != nil,
            dpoPairs != nil,
            preference.ktoData != nil,
            grpoOptions.isEnabled,
            ppoOptions.isEnabled,
            distributedOptions.isEnabled,
        ]
        if conflictingModes.contains(true) {
            throw ValidationError("--sarm-pairs cannot be combined with --dataset, --dpo-pairs, --kto-data, --grpo, --dapo, --ppo, or --distributed")
        }
        let conflictingModifiers = [
            fullRankOptions.fullRank,
            resume,
            checkGate,
            longLoRA.longLoRAGroupSize != nil,
            qatOptions.isEnabled,
        ]
        if conflictingModifiers.contains(true) {
            throw ValidationError("--sarm-pairs cannot be combined with --full-rank, --resume, --check-gate, --longlora-group-size, or --qad/--qarl/--qat-target")
        }
    }

    private func validateSARMAdapterConflicts() throws {
        let adapterFlags = [
            adapter.adapterMethod != nil,
            adapter.hasImpliedLoRA,
            adapter.hasImpliedQALoRA,
            adapter.hasImpliedOFT,
            adapter.hasImpliedPHM,
            adaLoRATargetRank != nil,
            adaLoRAOptions.hasScheduleOverrides,
            moeOptions.hasImpliedMoE,
            basisOptions.hasImpliedBasisFlags,
            classicOptions.hasImpliedClassicOptions,
            spectral.hasCustomInitOrVeRA,
            spectral.assumeResidualBase,
            spectral.spectralExport != .compensated,
        ]
        if adapterFlags.contains(true) {
            throw ValidationError("--sarm-pairs trains a standalone SARM reward head and cannot be combined with adapter, AdaLoRA, MoE, basis, classic PEFT, spectral, or VeRA/init flags")
        }
        if optimizerOptions.optimizer != .adamw || optimizerOptions.loraPlusRatio != nil {
            throw ValidationError("--sarm-pairs uses AdamW internally and cannot be combined with --optimizer or --lora-plus-ratio")
        }
        if layers != nil {
            throw ValidationError("--sarm-pairs trains on the final residual stream and cannot be combined with --layers")
        }
    }

    func buildSARMConfig() throws -> SARMTrainConfig {
        let effectiveLR = try QuantizedLRPolicy.effectiveLearningRate(baseLR: learningRate, weightBits: quantizedBaseBits)
        return try sarmOptions.makeConfig(
            iterations: iterations,
            batchSize: batchSize,
            learningRate: effectiveLR,
            maxSeqLen: maxSeqLen,
            seed: seed,
            output: output
        )
    }

    func runSARM(modelPath: String) async throws {
        let config = try buildSARMConfig()
        _ = try PreferencePairsLoader.load(from: config.pairsPath)
        let report = try await GPULock.withLock(timeout: .seconds(300)) { [modelPath, config] in
            var engineCfg = EngineConfiguration.standard
            engineCfg.promptCacheBytes = 0
            let engine = MLXInferenceEngine(engineCfg)
            let orchestrator = ModelOrchestratorActor(engine: engine)
            defer { await orchestrator.shutdown() }
            try await orchestrator.loadModel(path: modelPath)
            return try await engine.trainSARM(config)
        }
        print(
            "sarm (\(report.stage.rawValue), saeDim=\(report.saeDim)) accuracy: \(String(format: "%.3f", report.accuracyBefore)) -> \(String(format: "%.3f", report.accuracyAfter)), margin: \(String(format: "%.3f", report.meanMarginBefore)) -> \(String(format: "%.3f", report.meanMarginAfter)), meanL0: \(String(format: "%.2f", report.meanActiveFeatures)), dead: \(String(format: "%.1f%%", report.deadFeatureFraction * 100.0)), reconMSE: \(String(format: "%.4f", report.reconstructionMSE))"
        )
        print("sarm head: \(report.outputPath)")
    }
}
