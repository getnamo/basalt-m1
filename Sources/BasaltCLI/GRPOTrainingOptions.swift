import ArgumentParser
import BasaltCore
import BasaltInference
import Foundation

extension GRPOLossType: ExpressibleByArgument {}
extension GRPOAdvantageEstimator: ExpressibleByArgument {}
extension RLVRVerifierKind: ExpressibleByArgument {}

struct GRPOTrainingOptions: ParsableArguments {
    @Flag(name: .customLong("grpo"), help: "Train a LoRA adapter with DeepSeekMath GRPO on verifiable tasks (#822)")
    var grpo = false

    @Option(name: .customLong("grpo-group-size"), help: "Rollouts per prompt for GRPO (2...64, default 4)")
    var grpoGroupSize: Int = 4

    @Option(name: .customLong("grpo-beta-kl"), help: "Schulman KL penalty weight for GRPO (>= 0, default 0.04)")
    var grpoBetaKL: Float = 0.04

    @Option(name: .customLong("grpo-rounds"), help: "Number of GRPO rollout/update rounds (1...10000, default 8)")
    var grpoRounds: Int = 8

    @Option(name: .customLong("grpo-tasks"), help: "Number of verifiable arithmetic tasks for GRPO (2...10000, default 8)")
    var grpoTasks: Int = 8

    @Option(name: .customLong("grpo-tasks-file"), help: "JSONL file of verifiable RLVR tasks ({\"prompt\",\"answer\",\"metadata\"}) (#1134)")
    var grpoTasksFile: String?

    @Option(name: .customLong("grpo-verifier"), help: "RLVR verifier: arithmetic, math, chess, draughts100, rubik, code, or rubric (#1134, #1177)")
    var grpoVerifier: RLVRVerifierKind = .arithmetic

    @Option(name: .customLong("grpo-advantage"), help: "Group advantage estimator: grpo, rloo, or gdpo (#1134)")
    var grpoAdvantage: GRPOAdvantageEstimator = .grpo

    @Option(name: .customLong("grpo-max-tokens"), help: "Maximum rollout generation tokens per prompt (1...4096, default 64)")
    var grpoMaxTokens: Int = 64

    @Option(name: .customLong("grpo-temperature"), help: "Rollout sampling temperature in (0, 2] (default 0.7)")
    var grpoTemperature: Float = 0.7

    @Option(name: .customLong("grpo-ppo-epochs"), help: "PPO update epochs per non-degenerate group (1...16, default 2)")
    var grpoPPOEpochs: Int = 2

    @Option(name: .customLong("grpo-max-resamples"), help: "Maximum dynamic resampling multiplier per slot (0...16, default 3)")
    var grpoMaxResamples: Int = 3

    @Option(name: .customLong("grpo-format-weight"), help: "Optional <think>/<answer> format channel weight >= 0 (default 0)")
    var grpoFormatWeight: Float = 0.0

    @Flag(name: .customLong("grpo-enable-thinking"), help: "Enable chat template thinking mode (<think> blocks) for RLVR rollouts")
    var grpoEnableThinking = false

    @Option(name: .customLong("grpo-sandbox-image"), help: "Pinned @sha256: container image for --grpo-verifier code")
    var grpoSandboxImage: String?

    @Flag(name: .customLong("allow-code-sandbox"), help: "Allow executing pinned container sandboxes for .code rubric criteria")
    var allowCodeSandbox = false

    @Option(name: .customLong("grpo-rubric"), help: "Declarative rubric JSON file for --grpo-verifier rubric (#1177)")
    var grpoRubric: String?

    @Flag(name: .customLong("dapo"), help: "Enable DAPO RLVR upgrades (Clip-Higher 0.28, dynamic sampling, token-level loss, beta-kl 0, overlong shaping) (#1075)")
    var dapo = false

    @Option(name: .customLong("grpo-loss-type"), help: "Policy loss formulation for GRPO: grpo or dapo")
    var grpoLossType: GRPOLossType?

    @Option(name: .customLong("grpo-clip-low"), help: "Lower PPO clip epsilon for GRPO/DAPO in (0, 1) (default 0.2)")
    var grpoClipLow: Float = 0.2

    @Option(name: .customLong("grpo-clip-high"), help: "Upper PPO clip epsilon for Clip-Higher in (0, 1) (defaults to 0.28 under DAPO)")
    var grpoClipHigh: Float?

    @Flag(name: .customLong("grpo-dynamic-sampling"), help: "Resample zero-variance reward groups during GRPO/DAPO")
    var grpoDynamicSampling = false

    @Option(name: .customLong("grpo-overlong-cache"), help: "Soft overlong reward shaping buffer tokens (0 disables)")
    var grpoOverlongCache: Int?

    var isEnabled: Bool { grpo || dapo }

    func validate() throws {
        try requireValid((2 ... 64).contains(grpoGroupSize), "--grpo-group-size must be in 2...64")
        try requireValid(grpoBetaKL.isFinite && grpoBetaKL >= 0 && grpoBetaKL <= 100, "--grpo-beta-kl must be finite and in [0, 100]")
        try requireValid((1 ... 10_000).contains(grpoRounds), "--grpo-rounds must be in 1...10000")
        try requireValid((2 ... 10_000).contains(grpoTasks), "--grpo-tasks must be in 2...10000")
        try requireValid((1 ... 4096).contains(grpoMaxTokens), "--grpo-max-tokens must be in 1...4096")
        try requireValid(grpoTemperature.isFinite && grpoTemperature > 0 && grpoTemperature <= 2, "--grpo-temperature must be finite and in (0, 2]")
        try requireValid((1 ... 16).contains(grpoPPOEpochs), "--grpo-ppo-epochs must be in 1...16")
        try requireValid((0 ... 16).contains(grpoMaxResamples), "--grpo-max-resamples must be in 0...16")
        try requireValid(grpoFormatWeight.isFinite && grpoFormatWeight >= 0 && grpoFormatWeight <= 100, "--grpo-format-weight must be finite and in [0, 100]")
        try validateDAPOOptions()
        try validateSandboxOptions()
    }

    private func validateDAPOOptions() throws {
        try requireValid(grpoClipLow.isFinite && grpoClipLow > 0 && grpoClipLow < 1, "--grpo-clip-low must be in (0, 1)")
        if let high = grpoClipHigh {
            try requireValid(high.isFinite && high > 0 && high < 1, "--grpo-clip-high must be in (0, 1)")
            try requireValid(high >= grpoClipLow, "--grpo-clip-high must be >= --grpo-clip-low")
        }
        if let cache = grpoOverlongCache {
            try requireValid((0 ... grpoMaxTokens).contains(cache), "--grpo-overlong-cache must be in 0...\(grpoMaxTokens)")
        }
    }

    private func validateSandboxOptions() throws {
        if let img = grpoSandboxImage {
            do {
                _ = try CodeSandboxRLVRVerifier.validateImage(img)
            } catch {
                throw ValidationError(error.localizedDescription)
            }
        }
        if isEnabled, grpoVerifier == .code, grpoSandboxImage == nil, grpoTasksFile == nil {
            throw ValidationError("--grpo-verifier code requires --grpo-sandbox-image with an @sha256: digest or --grpo-tasks-file with per-task pinned images")
        }
        if let grpoRubric {
            let def: RubricDefinition
            do {
                def = try RubricDefinition.load(from: grpoRubric, prefix: "grpo")
            } catch {
                throw ValidationError(error.localizedDescription)
            }
            if def.containsCodeCriterion, !allowCodeSandbox, grpoVerifier != .code {
                throw ValidationError("--grpo-rubric contains a code criterion; pass --allow-code-sandbox to enable container execution")
            }
        }
        if isEnabled, grpoVerifier == .rubric, grpoRubric == nil, grpoTasksFile == nil {
            throw ValidationError("--grpo-verifier rubric requires --grpo-rubric <rubric.json> or --grpo-tasks-file with per-task metadata.rubric")
        }
    }

    private func requireValid(_ condition: Bool, _ message: String) throws {
        guard condition else { throw ValidationError(message) }
    }
}

extension GRPOTrainingOptions {
    func makeConfig(seed: UInt64, effectiveLR: Float) -> GRPOConfig {
        let resolvedLossType: GRPOLossType = grpoLossType ?? (dapo ? .dapo : .grpo)
        let isDAPO = dapo || resolvedLossType == .dapo
        let resolvedBetaKL = (dapo && grpoBetaKL == 0.04) ? Float(0.0) : grpoBetaKL
        var config = GRPOConfig(
            groupSize: grpoGroupSize,
            betaKL: resolvedBetaKL,
            clipEpsilon: grpoClipLow,
            rounds: grpoRounds,
            learningRate: effectiveLR,
            seed: seed
        )
        config.lossType = resolvedLossType
        config.clipEpsilonHigh = grpoClipHigh ?? (isDAPO ? max(grpoClipLow, 0.28) : nil)
        config.dynamicSampling = grpoDynamicSampling || dapo
        config.maxDynamicResampleAttempts = grpoMaxResamples
        config.maxTokens = grpoMaxTokens
        config.temperature = grpoTemperature
        config.ppoEpochs = grpoPPOEpochs
        config.overlongCacheLength = grpoOverlongCache ?? (isDAPO ? max(1, grpoMaxTokens / 4) : 0)
        config.advantageEstimator = grpoAdvantage
        config.verifier = grpoVerifier
        config.formatRewardWeight = grpoFormatWeight
        config.enableThinking = grpoEnableThinking
        config.sandboxImage = grpoSandboxImage
        config.allowCodeSandbox = allowCodeSandbox || grpoVerifier == .code
        config.rubricPath = grpoRubric
        config.rubric = grpoRubric.flatMap { try? RubricDefinition.load(from: $0, prefix: "grpo") }
        config.tasks = grpoTasksFile.map { .file($0) } ?? .arithmetic(count: grpoTasks, seed: seed)
        return config
    }

    func makeScorers(tasks: [RLVRTask]) throws -> (sync: GRPOTrainer.RLVRScorer?, async: GRPOTrainer.AsyncRLVRScorer?) {
        let fmt = grpoFormatWeight
        switch grpoVerifier {
        case .arithmetic, .math:
            return (nil, nil)
        case .chess:
            let verifier = ChessRLVRVerifier(formatWeight: fmt)
            return ({ task, output in verifier.scoreSync(task: task, response: output) }, nil)
        case .draughts100:
            let verifier = Draughts100RLVRVerifier(formatWeight: fmt)
            return ({ task, output in verifier.scoreSync(task: task, response: output) }, nil)
        case .rubik:
            let verifier = RubikRLVRVerifier(formatWeight: fmt)
            return ({ task, output in verifier.scoreSync(task: task, response: output) }, nil)
        case .code:
            try CodeSandboxRLVRVerifier.validateTasks(tasks, defaultImage: grpoSandboxImage)
            let verifier = CodeSandboxRLVRVerifier(defaultImage: grpoSandboxImage, formatWeight: fmt)
            return (nil, { task, output in await verifier.score(task: task, response: output) })
        case .rubric:
            _ = try AutoRubricSynthesizer.resolveGRPORubrics(for: makeConfig(seed: 42, effectiveLR: 1e-4), tasks: tasks)
            return (nil, nil)
        }
    }
}
