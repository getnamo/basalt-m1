import ArgumentParser
import BasaltCore
import Foundation

struct QATTrainingOptions: ParsableArguments {
    @Flag(name: .customLong("qad"), help: "Enable quantization-aware distillation (QAD) with deployment-aligned STE (#1130)")
    var qad = false

    @Flag(name: .customLong("qarl"), help: "Enable quantization-aware reinforcement learning (QARL) rollout+policy STE (#1130)")
    var qarl = false

    @Option(name: .customLong("qat-target"), help: "Target quantization grid for STE adapter training (e.g. nvfp4, mxfp4, nf4:64, affine:4:64, macaq:mxfp4)")
    var qatTarget: String?

    @Option(name: .customLong("qat-act-mode"), help: "Activation fake-quant mode during QAT: w4a16 (default), w4a8, or w4a4")
    var qatActMode: QATActivationMode = .w4a16

    @Option(name: .customLong("qad-teacher"), help: "Optional teacher model repo id or local directory for sequential QAD logits")
    var qadTeacher: String?

    @Option(name: .customLong("qad-loss"), help: "QAD KL direction: forward-kl (default), reverse-kl, or jsd")
    var qadLoss: QADLossKind = .forwardKL

    @Option(name: .customLong("qad-alpha"), help: "Blend weight in [0, 1] for QAD KL loss alongside CE loss (default 0.5)")
    var qadAlpha: Float = 0.5

    var isEnabled: Bool { qad || qarl || qatTarget != nil }

    func validate(isSFT: Bool, isPrefOrRL: Bool, method: AdapterMethod? = nil) throws {
        if !isEnabled {
            if qadTeacher != nil || qatActMode != .w4a16 || qadLoss != .forwardKL || qadAlpha != 0.5 {
                throw ValidationError("--qad-teacher, --qat-act-mode, --qad-loss, and --qad-alpha require --qad, --qarl, or --qat-target")
            }
            return
        }
        if let method, !method.supportsQAT {
            throw ValidationError("QAT/QAD/QARL requires LoRA or DoRA adapter layers; '\(method.fineTuneTypeIdentifier)' is unsupported")
        }
        if qarl && isSFT && !isPrefOrRL {
            throw ValidationError("--qarl applies to --grpo, --dapo, --dpo-pairs, or --kto-data; use --qad for --dataset SFT")
        }
        guard let cfg = try buildConfig() else { return }
        do {
            try cfg.validate(prefix: "train")
        } catch {
            throw ValidationError(error.localizedDescription)
        }
    }

    func buildConfig() throws -> QATTrainConfig? {
        guard isEnabled else { return nil }
        var cfg = QATTrainConfig(
            targetSpec: qatTarget,
            activationMode: qatActMode,
            qadEnabled: qad,
            qadLoss: qadLoss,
            qadAlpha: qadAlpha,
            qarlEnabled: qarl
        )
        cfg.qadTeacher = qadTeacher
        return cfg
    }
}
