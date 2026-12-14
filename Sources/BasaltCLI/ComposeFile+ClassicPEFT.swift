import BasaltCore
import Foundation
import Yams

enum ComposeClassicPEFTHelper {
    static func parseMethod(
        _ methodName: String,
        field: [String: Node],
        path: String,
        node: Node,
        rank: Int,
        scale: Float?,
        walk: inout ComposeFile.Walk
    ) -> AdapterMethod? {
        switch methodName {
        case "ia3":
            let targets = field["ia3_targets"].map { walk.list($0, "\(path).ia3_targets") } ?? IA3Config.defaultTargets
            return .ia3(IA3Config(targets: targets))
        case "adapter_h", "adapter_p", "mam", "unipelt":
            guard let variant = BottleneckVariant(rawValue: methodName) else { return nil }
            let dim = walk.integer(field["bottleneck_dim"], "\(path).bottleneck_dim") ?? BottleneckAdapterConfig.defaultDim
            let prefixLen = walk.integer(field["prefix_length"], "\(path).prefix_length") ?? BottleneckAdapterConfig.defaultPrefixLength
            let scaling = walk.number(field["adapter_scaling"], "\(path).adapter_scaling").map(Float.init)
            var cfg = BottleneckAdapterConfig(
                variant: variant,
                bottleneckDim: dim,
                scaling: scaling,
                loraRank: rank,
                prefixLength: prefixLen
            )
            cfg.loraScale = scale ?? Float(max(1, rank) * 2)
            return .bottleneck(cfg)
        case "prompt_tuning", "p_tuning", "prefix_tuning":
            guard let variant = SoftPromptVariant(rawValue: methodName) else { return nil }
            let length = walk.integer(field["prefix_length"], "\(path).prefix_length") ?? SoftPromptConfig.defaultLength
            let reparam = walk.integer(field["prompt_reparam_dim"], "\(path).prompt_reparam_dim")
            return .softPrompt(SoftPromptConfig(variant: variant, length: length, reparamHiddenDim: reparam))
        default:
            return nil
        }
    }

    static func parseULMFiT(
        field: [String: Node],
        path: String,
        node: Node,
        walk: inout ComposeFile.Walk
    ) -> ULMFiTConfig? {
        let stlrEnabled = walk.flag(field["ulmfit_stlr"], "\(path).ulmfit_stlr") ?? false
        let cutFrac = walk.number(field["ulmfit_stlr_cut_frac"], "\(path).ulmfit_stlr_cut_frac")
        let ratio = walk.number(field["ulmfit_stlr_ratio"], "\(path).ulmfit_stlr_ratio")
        let divisor = walk.number(field["ulmfit_discriminative_divisor"], "\(path).ulmfit_discriminative_divisor")
        let gradual = walk.flag(field["ulmfit_gradual_unfreeze"], "\(path).ulmfit_gradual_unfreeze") ?? false
        let every = walk.integer(field["ulmfit_unfreeze_every"], "\(path).ulmfit_unfreeze_every")
        let stlr = (stlrEnabled || cutFrac != nil || ratio != nil)
            ? STLRConfig(cutFrac: cutFrac ?? STLRConfig.defaultCutFrac, ratio: ratio ?? STLRConfig.defaultRatio)
            : nil
        let disc = divisor.map { DiscriminativeLRConfig(divisor: $0) }
        let unfreeze = (gradual || every != nil)
            ? GradualUnfreezeConfig(everySteps: every ?? GradualUnfreezeConfig.defaultEverySteps)
            : nil
        let cfg = ULMFiTConfig(stlr: stlr, discriminative: disc, gradualUnfreeze: unfreeze)
        guard cfg.isEnabled else { return nil }
        do throws(BasaltError) {
            try cfg.validate(prefix: "\(path).ulmfit")
        } catch {
            walk.issue("\(path).ulmfit_stlr", node, error.localizedDescription)
        }
        return cfg
    }

    static func isClassicMethod(_ methodName: String) -> Bool {
        ["ia3", "adapter_h", "adapter_p", "prompt_tuning", "p_tuning", "prefix_tuning", "mam", "unipelt"].contains(methodName)
    }
}
