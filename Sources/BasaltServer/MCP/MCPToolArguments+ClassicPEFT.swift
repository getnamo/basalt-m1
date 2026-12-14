import BasaltCore
import Foundation

enum MCPClassicPEFTHelper {
    static let methodNames = [
        "ia3", "adapter_h", "adapter_p", "prefix_tuning", "prompt_tuning", "p_tuning", "mam", "unipelt",
    ]

    static func parseMethod(
        chosen: String,
        fallbackRank: Int,
        loraScale: Float?,
        args: [String: Any]?
    ) throws(MCPFailure) -> AdapterMethod? {
        let key = chosen.lowercased().replacingOccurrences(of: "-", with: "_")
        let prefixLength = try MCPArguments.integer("prefixLength", in: args, SoftPromptConfig.allowedLengthRange)
        let bottleneckDim = try MCPArguments.integer("bottleneckDim", in: args, BottleneckAdapterConfig.allowedDimRange)
        let promptReparamDim = try MCPArguments.integer("promptReparamDim", in: args, SoftPromptConfig.allowedReparamRange)
        let adapterScaling = try MCPArguments.number("adapterScaling", in: args)
        let method: AdapterMethod?
        switch key {
        case "ia3":
            let targets = try parseIA3Targets(args)
            method = .ia3(IA3Config(targets: targets ?? IA3Config.defaultTargets))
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
                try method.validate(prefix: "mcp")
            } catch {
                throw .invalidParams(error.localizedDescription)
            }
        }
        return method
    }

    private static func parseIA3Targets(_ args: [String: Any]?) throws(MCPFailure) -> [String]? {
        guard let raw = args?["ia3Targets"], !(raw is NSNull) else { return nil }
        if let list = raw as? [String] {
            let clean = list.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
            return clean.isEmpty ? nil : clean
        }
        if let text = raw as? String {
            let clean = text.split(separator: ",").map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
            return clean.isEmpty ? nil : clean
        }
        throw .invalidParams("ia3Targets must be a string or array of strings")
    }

    static func parseULMFiT(_ args: [String: Any]?) throws(MCPFailure) -> ULMFiTConfig? {
        let stlrEnabled = try MCPArguments.optionalBoolean("ulmfitSTLR", in: args) ?? false
        let cutFrac = try MCPArguments.double("ulmfitSTLRCutFrac", in: args)
        let ratio = try MCPArguments.double("ulmfitSTLRRatio", in: args)
        let divisor = try MCPArguments.double("ulmfitDiscriminativeDivisor", in: args)
        let gradual = try MCPArguments.optionalBoolean("ulmfitGradualUnfreeze", in: args) ?? false
        let every = try MCPArguments.integer("ulmfitUnfreezeEvery", in: args, 1...10_000)
        let stlr = (stlrEnabled || cutFrac != nil || ratio != nil)
            ? STLRConfig(cutFrac: cutFrac ?? STLRConfig.defaultCutFrac, ratio: ratio ?? STLRConfig.defaultRatio)
            : nil
        let disc = divisor.map { DiscriminativeLRConfig(divisor: $0) }
        let unfreeze = (gradual || every != nil)
            ? GradualUnfreezeConfig(everySteps: every ?? GradualUnfreezeConfig.defaultEverySteps)
            : nil
        let cfg = ULMFiTConfig(stlr: stlr, discriminative: disc, gradualUnfreeze: unfreeze)
        guard cfg.isEnabled else { return nil }
        do {
            try cfg.validate(prefix: "ulmfit")
        } catch {
            throw .invalidParams(error.localizedDescription)
        }
        return cfg
    }

    static var schemaProperties: [String: Any] {
        [
            "prefixLength": [
                "type": "integer",
                "minimum": SoftPromptConfig.allowedLengthRange.lowerBound,
                "maximum": SoftPromptConfig.allowedLengthRange.upperBound,
                "description": "Soft/prefix virtual token count for prompt_tuning, p_tuning, prefix_tuning, mam, or unipelt",
            ],
            "bottleneckDim": [
                "type": "integer",
                "minimum": BottleneckAdapterConfig.allowedDimRange.lowerBound,
                "maximum": BottleneckAdapterConfig.allowedDimRange.upperBound,
                "description": "Hidden bottleneck dimension for adapter_h, adapter_p, mam, or unipelt",
            ],
            "promptReparamDim": [
                "type": "integer",
                "minimum": SoftPromptConfig.allowedReparamRange.lowerBound,
                "maximum": SoftPromptConfig.allowedReparamRange.upperBound,
                "description": "Training-only MLP encoder width for p_tuning or prefix_tuning",
            ],
            "adapterScaling": [
                "type": "number",
                "description": "Residual scaling factor in (0, 64] for bottleneck adapters",
            ],
            "ia3Targets": [
                "type": "array",
                "items": ["type": "string"],
                "description": "ia3: target projection suffixes to rescale (default k_proj, v_proj, down_proj)",
            ],
            "ulmfitSTLR": ["type": "boolean", "description": "Enable ULMFiT slanted triangular LR schedule"],
            "ulmfitSTLRCutFrac": ["type": "number", "description": "STLR warmup fraction in (0, 1)"],
            "ulmfitSTLRRatio": ["type": "number", "description": "STLR max-to-min LR ratio >= 1"],
            "ulmfitDiscriminativeDivisor": ["type": "number", "description": "ULMFiT per-layer discriminative LR geometric divisor >= 1"],
            "ulmfitGradualUnfreeze": ["type": "boolean", "description": "Enable ULMFiT top-to-bottom gradual unfreezing"],
            "ulmfitUnfreezeEvery": ["type": "integer", "minimum": 1, "description": "Steps between unfreezing lower layers under ULMFiT"],
        ]
    }
}
