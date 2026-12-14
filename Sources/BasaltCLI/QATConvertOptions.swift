import ArgumentParser
import BasaltCore
import Foundation

extension QADLossKind: ExpressibleByArgument {}
extension QATActivationMode: ExpressibleByArgument {}

struct QATConvertOptions: ParsableArguments {
    @Flag(name: .customLong("qat-refine"), help: "Run domain-aware QAT fake-quant STE refinement before packing (#1130)")
    var qatRefine = false

    @Flag(name: .customLong("qad"), help: "Enable QAT+QAD teacher distillation during conversion (#1130)")
    var qad = false

    @Option(name: .customLong("qat-steps"), help: "Optimizer steps per layer window during QAT refinement (1...1000, default 8)")
    var qatSteps: Int?

    @Option(name: .customLong("qat-loss"), help: "QAD distillation objective: forward-kl (default), reverse-kl, or jsd")
    var qatLoss: QADLossKind?

    @Option(name: .customLong("qat-act-mode"), help: "Activation fake-quant mode: w4a16 (default), w4a8, or w4a4")
    var qatActMode: QATActivationMode?

    var usesQAT: Bool { qatRefine || qad }

    func validate(target: QuantizationTarget) throws {
        if usesQAT, !target.supportsQAT {
            throw ValidationError("--qat-refine / --qad is not supported for target '\(target.specString)'")
        }
        if !usesQAT, (qatSteps != nil || qatLoss != nil || qatActMode != nil) {
            throw ValidationError("--qat-steps, --qat-loss, and --qat-act-mode require --qat-refine or --qad")
        }
        if let steps = qatSteps, !(1 ... 1000).contains(steps) {
            throw ValidationError("--qat-steps must be in 1...1000")
        }
    }

    func validateLegacyAbsent() throws {
        if usesQAT || qatSteps != nil || qatLoss != nil || qatActMode != nil {
            throw ValidationError("--qat-refine / --qad requires unified --to <target>")
        }
    }
}
