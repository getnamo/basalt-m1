import ArgumentParser
import BasaltCore
import Foundation

struct ClassicPEFTTrainingOptions: ParsableArguments {
    @Flag(name: .customLong("ulmfit-stlr"), help: "Enable ULMFiT slanted triangular learning-rate schedule (STLR)")
    var ulmfitSTLR = false

    @Option(name: .customLong("ulmfit-stlr-cut-frac"), help: "Fraction of total steps for STLR warmup peak in (0, 1) (default 0.1)")
    var stlrCutFrac: Double?

    @Option(name: .customLong("ulmfit-stlr-ratio"), help: "STLR max-to-min learning-rate ratio >= 1 (default 32.0)")
    var stlrRatio: Double?

    @Option(name: .customLong("ulmfit-discriminative-divisor"), help: "ULMFiT per-layer discriminative LR geometric divisor >= 1 (e.g. 2.6)")
    var discriminativeDivisor: Double?

    @Flag(name: .customLong("ulmfit-gradual-unfreeze"), help: "Enable ULMFiT top-to-bottom gradual unfreezing")
    var gradualUnfreeze = false

    @Option(name: .customLong("ulmfit-unfreeze-every"), help: "Steps between unfreezing lower layers under ULMFiT gradual unfreezing (default 1)")
    var unfreezeEvery: Int?

    @Option(name: .customLong("prefix-length"), help: "Virtual soft/prefix token count in 1...512 (default 20 for soft prompts, 16 for MAM/UniPELT)")
    var prefixLength: Int?

    @Option(name: .customLong("bottleneck-dim"), help: "Hidden bottleneck dimension in 1...1024 for adapter-h/adapter-p/mam/unipelt (default 64)")
    var bottleneckDim: Int?

    @Option(name: .customLong("prompt-reparam-dim"), help: "Training-only MLP reparameterization width in 8...4096 for p-tuning or prefix-tuning")
    var promptReparamDim: Int?

    @Option(name: .customLong("adapter-scaling"), help: "Residual scaling factor in (0, 64] for bottleneck adapters (default 1.0, MAM 4.0)")
    var adapterScaling: Float?

    @Option(name: .customLong("ia3-targets"), help: "Comma-separated projection suffixes for IA3 scaling (default k_proj,v_proj,down_proj,fc2,w2)")
    var ia3TargetsRaw: String?

    var hasImpliedClassicOptions: Bool {
        prefixLength != nil || bottleneckDim != nil || promptReparamDim != nil
            || adapterScaling != nil || ia3TargetsRaw != nil
    }

    func buildULMFiTConfig() throws -> ULMFiTConfig? {
        let stlr: STLRConfig? = if ulmfitSTLR || stlrCutFrac != nil || stlrRatio != nil {
            STLRConfig(
                cutFrac: stlrCutFrac ?? STLRConfig.defaultCutFrac,
                ratio: stlrRatio ?? STLRConfig.defaultRatio
            )
        } else {
            nil
        }
        let disc = discriminativeDivisor.map { DiscriminativeLRConfig(divisor: $0) }
        let unfreeze: GradualUnfreezeConfig? = (gradualUnfreeze || unfreezeEvery != nil)
            ? GradualUnfreezeConfig(everySteps: unfreezeEvery ?? GradualUnfreezeConfig.defaultEverySteps)
            : nil
        guard stlr != nil || disc != nil || unfreeze != nil else { return nil }
        let config = ULMFiTConfig(stlr: stlr, discriminative: disc, gradualUnfreeze: unfreeze)
        do {
            try config.validate(prefix: "ulmfit")
        } catch {
            throw ValidationError(error.localizedDescription)
        }
        return config
    }

    func validate(adapterMethod: String?) throws {
        _ = try buildULMFiTConfig()
        guard let method = adapterMethod else {
            if hasImpliedClassicOptions {
                throw ValidationError("--prefix-length, --bottleneck-dim, --prompt-reparam-dim, --adapter-scaling and --ia3-targets require an explicit classic --adapter-method")
            }
            return
        }
        let normalized = Self.canonicalMethodName(method)
        if !["ia3"].contains(normalized), ia3TargetsRaw != nil {
            throw ValidationError("--ia3-targets applies to --adapter-method ia3 only")
        }
        if !["prefix_tuning", "prompt_tuning", "p_tuning", "mam", "unipelt"].contains(normalized), prefixLength != nil {
            throw ValidationError("--prefix-length applies to soft-prompt, prefix-tuning, mam, or unipelt only")
        }
        if !["p_tuning", "prefix_tuning"].contains(normalized), promptReparamDim != nil {
            throw ValidationError("--prompt-reparam-dim applies to p-tuning or prefix-tuning only")
        }
        if !["adapter_h", "adapter_p", "mam", "unipelt"].contains(normalized),
           bottleneckDim != nil || adapterScaling != nil {
            throw ValidationError("--bottleneck-dim and --adapter-scaling apply to adapter-h, adapter-p, mam, or unipelt only")
        }
    }

    func resolveClassicMethod(
        rawMethod: String,
        fallbackRank: Int,
        loraScale: Float?
    ) throws -> AdapterMethod? {
        let key = Self.canonicalMethodName(rawMethod)
        let method: AdapterMethod?
        switch key {
        case "ia3":
            let parsedTargets = ia3TargetsRaw.map {
                $0.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
            }
            method = .ia3(IA3Config(targets: parsedTargets ?? IA3Config.defaultTargets))
        case "adapter_h", "adapter_p", "mam", "unipelt":
            guard let variant = BottleneckVariant(rawValue: key) else { return nil }
            var cfg = BottleneckAdapterConfig(
                variant: variant,
                bottleneckDim: bottleneckDim ?? BottleneckAdapterConfig.defaultDim,
                scaling: adapterScaling,
                loraRank: fallbackRank,
                prefixLength: prefixLength ?? BottleneckAdapterConfig.defaultPrefixLength
            )
            cfg.loraScale = loraScale ?? Float(max(1, fallbackRank) * 2)
            method = .bottleneck(cfg)
        case "prompt_tuning", "p_tuning", "prefix_tuning":
            guard let variant = SoftPromptVariant(rawValue: key) else { return nil }
            method = .softPrompt(SoftPromptConfig(
                variant: variant,
                length: prefixLength ?? SoftPromptConfig.defaultLength,
                reparamHiddenDim: promptReparamDim
            ))
        default:
            return nil
        }
        if let method {
            do {
                try method.validate(prefix: "adapter")
            } catch {
                throw ValidationError(error.localizedDescription)
            }
        }
        return method
    }

    static func isClassicMethodName(_ raw: String?) -> Bool {
        guard let raw else { return false }
        let key = canonicalMethodName(raw)
        return ["ia3", "adapter_h", "adapter_p", "prompt_tuning", "p_tuning", "prefix_tuning", "mam", "unipelt"].contains(key)
    }

    static func canonicalMethodName(_ raw: String) -> String {
        raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased().replacingOccurrences(of: "-", with: "_")
    }
}
