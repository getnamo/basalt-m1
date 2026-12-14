import ArgumentParser
import BasaltCore
import Foundation

struct FullRankTrainingOptions: ParsableArguments {
    @Flag(
        name: .customLong("full-rank"),
        help: "Train dense Linear and norm weights directly in full rank on BF16/FP16 models (refuses quantized bases and LoRA flags)"
    )
    var fullRank = false

    @Option(
        name: .customLong("grad-accum-steps"),
        help: "Gradient accumulation microbatches per optimizer step (1...64, requires --full-rank)"
    )
    var gradAccumSteps: Int = 1

    func validate(
        hasDataset: Bool,
        hasPostTrain: Bool,
        adapter: AdapterTrainingOptions,
        conflicts: FullRankConflictContext
    ) throws {
        guard (1 ... 64).contains(gradAccumSteps) else {
            throw ValidationError("--grad-accum-steps must be in 1...64")
        }
        if !fullRank {
            guard gradAccumSteps == 1 else {
                throw ValidationError("--grad-accum-steps > 1 requires --full-rank")
            }
            return
        }
        guard hasDataset, !hasPostTrain else {
            throw ValidationError("--full-rank requires --dataset SFT without --dpo-pairs, --kto-data, --grpo, --dapo, or --ppo")
        }
        if let method = adapter.adapterMethod {
            throw ValidationError("--full-rank cannot be combined with --adapter-method \(method)")
        }
        if adapter.hasImpliedOFT || adapter.hasImpliedPHM || adapter.hasImpliedLoRA || adapter.hasImpliedQALoRA {
            throw ValidationError("--full-rank cannot be combined with LoRA, QA-LoRA, PHM, or OFT adapter flags")
        }
        try conflicts.validate()
    }
}

struct FullRankConflictContext {
    let adaLoRATargetRank: Int?
    let quantizedBaseBits: Int?
    let loraPlusRatio: Float?
    let hasLongLoRA: Bool
    let hasMoE: Bool
    let hasSpectralOrVeRA: Bool
    let hasQAT: Bool
    let hasClassicOrBasis: Bool

    func validate() throws {
        if adaLoRATargetRank != nil {
            throw ValidationError("--full-rank cannot be combined with --adalora-target-rank")
        }
        if quantizedBaseBits != nil {
            throw ValidationError("--full-rank refuses --quantized-base-bits and quantized base models")
        }
        if let ratio = loraPlusRatio, ratio != LoRAPlusMath.defaultRatio {
            throw ValidationError("--full-rank cannot be combined with --lora-plus-ratio")
        }
        if hasLongLoRA {
            throw ValidationError("--full-rank cannot be combined with --longlora-group-size")
        }
        if hasMoE {
            throw ValidationError("--full-rank cannot be combined with --moe-* options")
        }
        if hasSpectralOrVeRA {
            throw ValidationError("--full-rank cannot be combined with --spectral-lora, --vera, or --adapter-init")
        }
        if hasQAT {
            throw ValidationError("--full-rank cannot be combined with --qad, --qarl, or --qat-target")
        }
        if hasClassicOrBasis {
            throw ValidationError("--full-rank cannot be combined with classic PEFT or alternative basis options")
        }
    }
}
