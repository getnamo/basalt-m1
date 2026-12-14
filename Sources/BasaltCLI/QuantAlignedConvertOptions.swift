import ArgumentParser
import BasaltCore

extension AdapterMergeMode: ExpressibleByArgument {}

struct QuantAlignedConvertOptions: ParsableArguments {
    @Option(
        name: .customLong("adapter-init-out"),
        help: "Output directory for the initial adapter emitted by --quant-recipe loftq | qpissa | ir-qlora (default: <out>/initial_adapter)"
    )
    var adapterInitOut: String?

    @Option(name: .customLong("loftq-iters"), help: "Alternating SVD+quantization iterations for LoftQ (1...20, default 5)")
    var loftqIterations: Int = 5

    @Option(name: .customLong("loftq-rank"), help: "Initial LoRA rank emitted by --quant-recipe loftq | qpissa | ir-qlora (1...64, default 16)")
    var loftqRank: Int = 16

    @Option(
        name: .customLong("adapter-merge-mode"),
        help: "Adapter merge mode during conversion: auto, zero-dequant, or dense-requant"
    )
    var adapterMergeMode: AdapterMergeMode = .auto

    @Flag(
        name: .customLong("assume-residual-base"),
        help: "Allow merging HF PEFT loftq/pissa/olora adapters as residual base updates without checking quant_aligned_init"
    )
    var assumeResidualBase = false

    func validate(
        recipe: QuantizationRecipe,
        supportsZeroDequant: Bool,
        hasAdapter: Bool
    ) throws {
        do {
            try LoftQConfig(iterations: loftqIterations, rank: loftqRank).validate(prefix: "convert")
        } catch {
            throw ValidationError(error.localizedDescription)
        }
        if let out = adapterInitOut?.trimmingCharacters(in: .whitespacesAndNewlines),
           !out.isEmpty,
           !recipe.emitsInitialAdapter {
            throw ValidationError("--adapter-init-out requires --quant-recipe loftq, qpissa, or ir-qlora")
        }
        if adapterMergeMode == .zeroDequant {
            guard hasAdapter else {
                throw ValidationError("--adapter-merge-mode zero-dequant requires --adapter")
            }
            guard supportsZeroDequant else {
                throw ValidationError("--adapter-merge-mode zero-dequant requires an affine MLX target without PV-Tuning or MACaQ refinement")
            }
        }
    }
}
