import ArgumentParser
import BasaltCore

struct AdaLoRATrainingOptions: ParsableArguments {
    @Option(name: .customLong("adalora-target-rank"), help: "Optional AdaLoRA target average rank for importance-based rank pruning (#617)")
    var adaLoRATargetRank: Int?

    @Option(name: .customLong("adalora-orth-reg-weight"), help: "AdaLoRA orthogonality regularizer weight (default 0.05)")
    var orthRegWeight: Float = 0.05

    @Option(name: .customLong("adalora-warmup-steps"), help: "AdaLoRA warmup steps before rank pruning begins")
    var warmupSteps: Int?

    @Option(name: .customLong("adalora-prune-interval"), help: "AdaLoRA pruning step interval deltaT")
    var pruneInterval: Int?

    @Option(name: .customLong("adalora-beta1"), help: "AdaLoRA sensitivity EMA beta1 in [0, 1) (default 0.85)")
    var beta1: Float = 0.85

    @Option(name: .customLong("adalora-beta2"), help: "AdaLoRA uncertainty EMA beta2 in [0, 1) (default 0.85)")
    var beta2: Float = 0.85

    @Option(name: .customLong("adalora-final-fraction"), help: "AdaLoRA fraction of total steps where pruning reaches target rank (default 0.8)")
    var finalPruneFraction: Float = 0.8

    var hasScheduleOverrides: Bool {
        orthRegWeight != 0.05 || warmupSteps != nil || pruneInterval != nil || beta1 != 0.85 || beta2 != 0.85 || finalPruneFraction != 0.8
    }

    func resolveSchedule(
        method: AdapterMethod?,
        fallbackRank: Int,
        totalSteps: Int
    ) throws -> AdaLoRARankScheduleConfig? {
        guard case .adalora(let initRank, let targetAvg, _) = method ?? .lora(rank: fallbackRank) else {
            if adaLoRATargetRank != nil || hasScheduleOverrides {
                throw ValidationError("--adalora-* schedule flags require AdaLoRA adapter method")
            }
            return nil
        }
        var cfg = AdaLoRARankScheduler.defaultConfig(
            initRank: initRank,
            targetAverageRank: targetAvg,
            totalSteps: totalSteps,
            uncertaintyBeta: beta2,
            finalPruneFraction: finalPruneFraction,
            orthRegWeight: orthRegWeight
        )
        cfg.importanceBeta = beta1
        if let warmupSteps { cfg.warmupSteps = warmupSteps }
        if let pruneInterval { cfg.pruneInterval = pruneInterval }
        do {
            try cfg.validate()
        } catch {
            throw ValidationError(error.localizedDescription)
        }
        return cfg
    }
}
