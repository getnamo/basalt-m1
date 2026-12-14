import ArgumentParser
import BasaltBench
import BasaltCore
import BasaltInference
import Foundation

struct PPOTrainingOptions: ParsableArguments {
    @Flag(name: .customLong("ppo"), help: "Train a shared-backbone LoRA policy and value critic with RLHF PPO-ptx (#1135)")
    var ppo = false

    @Option(name: .customLong("ppo-reward-pairs"), help: "Preference pairs JSONL to train a compact Bradley-Terry reward head inline (#1135)")
    var ppoRewardPairs: String?

    @Option(name: .customLong("ppo-reward-head"), help: "Directory or safetensors path of a pre-trained reward_head (#1135)")
    var ppoRewardHead: String?

    @Option(name: .customLong("ppo-reward-hidden-dim"), help: "Optional MLP hidden width for the scalar reward head (omit for linear)")
    var ppoRewardHiddenDim: Int?

    @Option(name: .customLong("ppo-prompts"), help: "Prompts JSONL for PPO rollouts (defaults to prompts from --ppo-reward-pairs)")
    var ppoPrompts: String?

    @Option(name: .customLong("ppo-ptx-dataset"), help: "Optional pretraining/SFT JSONL for PPO-ptx NLL anchor (#1135)")
    var ppoPtxDataset: String?

    @Option(name: .customLong("ppo-ptx-weight"), help: "PPO-ptx NLL anchor weight gamma >= 0 (default 0.0)")
    var ppoPtxWeight: Float = 0.0

    @Option(name: .customLong("ppo-beta-kl"), help: "Schulman KL penalty weight beta >= 0 (default 0.04)")
    var ppoBetaKL: Float = 0.04

    @Option(name: .customLong("ppo-gae-lambda"), help: "GAE lambda in [0, 1] (default 0.95)")
    var ppoGAELambda: Float = 0.95

    @Option(name: .customLong("ppo-value-coeff"), help: "Value critic loss coefficient c_v >= 0 (default 0.5)")
    var ppoValueCoeff: Float = 0.5

    @Option(name: .customLong("ppo-rounds"), help: "Number of PPO rollout/update rounds (1...10000, default 8)")
    var ppoRounds: Int = 8

    @Option(name: .customLong("ppo-rollouts"), help: "Rollouts per PPO round (1...64, default 4)")
    var ppoRollouts: Int = 4

    @Option(name: .customLong("ppo-max-tokens"), help: "Maximum rollout generation tokens per prompt (1...4096, default 64)")
    var ppoMaxTokens: Int = 64

    @Option(name: .customLong("ppo-temperature"), help: "Rollout sampling temperature in (0, 2] (default 0.7)")
    var ppoTemperature: Float = 0.7

    @Option(name: .customLong("ppo-epochs"), help: "PPO update epochs per round (1...16, default 2)")
    var ppoEpochs: Int = 2

    @Option(name: .customLong("ppo-value-lr"), help: "Value critic head learning rate in (0, 1] (default 1e-3)")
    var ppoValueLR: Float = 1e-3

    var isEnabled: Bool { ppo || ppoRewardPairs != nil || ppoRewardHead != nil }

    func validate() throws {
        try validateSources()
        try validateRanges()
    }

    private func validateSources() throws {
        if isEnabled {
            if ppoRewardPairs == nil && ppoRewardHead == nil {
                throw ValidationError("--ppo requires either --ppo-reward-pairs or --ppo-reward-head")
            }
            if ppoRewardPairs != nil && ppoRewardHead != nil {
                throw ValidationError("Provide either --ppo-reward-pairs or --ppo-reward-head, not both")
            }
        }
        if ppoPtxWeight > 0 && ppoPtxDataset == nil {
            throw ValidationError("--ppo-ptx-weight > 0 requires --ppo-ptx-dataset")
        }
    }

    private func validateRanges() throws {
        try requireRange(ppoPtxWeight, in: 0 ... 100, flag: "--ppo-ptx-weight")
        try requireRange(ppoBetaKL, in: 0 ... 100, flag: "--ppo-beta-kl")
        try requireRange(ppoGAELambda, in: 0 ... 1, flag: "--ppo-gae-lambda")
        try requireRange(ppoValueCoeff, in: 0 ... 100, flag: "--ppo-value-coeff")
        try requireIntRange(ppoRounds, in: 1 ... 10_000, flag: "--ppo-rounds")
        try requireIntRange(ppoRollouts, in: 1 ... 64, flag: "--ppo-rollouts")
        try requireIntRange(ppoMaxTokens, in: 1 ... 4096, flag: "--ppo-max-tokens")
        try requireValid(ppoTemperature.isFinite && ppoTemperature > 0 && ppoTemperature <= 2, "--ppo-temperature must be in (0, 2]")
        try requireIntRange(ppoEpochs, in: 1 ... 16, flag: "--ppo-epochs")
        try requireValid(ppoValueLR.isFinite && ppoValueLR > 0 && ppoValueLR <= 1, "--ppo-value-lr must be in (0, 1]")
        if let dim = ppoRewardHiddenDim {
            try requireIntRange(dim, in: 1 ... 16_384, flag: "--ppo-reward-hidden-dim")
        }
    }

    private func requireRange(_ value: Float, in range: ClosedRange<Float>, flag: String) throws {
        guard value.isFinite, range.contains(value) else {
            throw ValidationError("\(flag) must be in \(range)")
        }
    }

    private func requireIntRange(_ value: Int, in range: ClosedRange<Int>, flag: String) throws {
        guard range.contains(value) else {
            throw ValidationError("\(flag) must be in \(range)")
        }
    }

    private func requireValid(_ condition: Bool, _ message: String) throws {
        guard condition else { throw ValidationError(message) }
    }

    func makeConfig(seed: UInt64, effectiveLR: Float, maxSeqLen: Int) -> PPOConfig {
        var config = PPOConfig(
            rewardPairsPath: ppoRewardPairs,
            rewardHeadPath: ppoRewardHead,
            betaKL: ppoBetaKL,
            rounds: ppoRounds,
            learningRate: effectiveLR,
            seed: seed
        )
        config.promptsPath = ppoPrompts
        config.rewardHiddenDim = ppoRewardHiddenDim
        config.ptxDatasetPath = ppoPtxDataset
        config.ptxWeight = ppoPtxWeight
        config.gaeLambda = ppoGAELambda
        config.valueLossCoeff = ppoValueCoeff
        config.rolloutsPerRound = ppoRollouts
        config.maxTokens = ppoMaxTokens
        config.maxSeqLen = maxSeqLen
        config.temperature = ppoTemperature
        config.ppoEpochs = ppoEpochs
        config.valueLearningRate = ppoValueLR
        return config
    }
}

extension TrainSubcommand {
    func buildPPOConfig(method: AdapterMethod?, effectiveLR: Float) -> PPOConfig {
        var config = ppoOptions.makeConfig(seed: seed, effectiveLR: effectiveLR, maxSeqLen: maxSeqLen)
        config.optimizer = optimizer
        config.optimizerOptions = optimizerOptions.buildOptions(weightDecay: config.weightDecay)
        config.rank = rank
        config.layers = try? XrayFormatter.parseLayers(layers)
        config.method = method
        config.output = output
        config.applyOverlay = checkGate
        config.gate = checkGate ? GateRequest(heldOut: CorpusTrainRequest.defaultHeldOutPrompts) : nil
        return config
    }

    func runPPO(modelPath: String, method: AdapterMethod?) async throws {
        let effectiveLR = try QuantizedLRPolicy.effectiveLearningRate(baseLR: learningRate, weightBits: quantizedBaseBits)
        let config = buildPPOConfig(method: method, effectiveLR: effectiveLR)
        let report = try await GPULock.withLock(timeout: .seconds(300)) { [modelPath, config] in
            let engine = MLXInferenceEngine()
            let orchestrator = ModelOrchestratorActor(engine: engine)
            defer { await orchestrator.shutdown() }
            try await orchestrator.loadModel(path: modelPath)
            return try await engine.trainPPO(config)
        }
        if let rmBefore = report.rewardAccuracyBefore, let rmAfter = report.rewardAccuracyAfter {
            print("reward head accuracy: \(String(format: "%.3f", rmBefore)) -> \(String(format: "%.3f", rmAfter))")
        }
        let firstReward = report.meanRewards.first.map { String(format: "%.3f", $0) } ?? "-"
        let lastReward = report.meanRewards.last.map { String(format: "%.3f", $0) } ?? "-"
        print("ppo reward: \(firstReward) -> \(lastReward), mean KL: \(String(format: "%.4f", report.meanKL)), updates: \(report.losses.count)")
        if let gatePassed = report.gatePassed { print("gate: \(gatePassed ? "passed" : "failed")") }
        print("adapter: \(report.outputPath)")
    }
}
