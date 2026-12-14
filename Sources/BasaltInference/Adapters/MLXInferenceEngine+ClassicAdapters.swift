import Foundation
import MLX
import MLXNN
import MLXLMCommon
import BasaltCore

extension MLXInferenceEngine {
    static func saveClassicConfigured(
        _ configuration: ConfiguredAdapter,
        model: Module,
        externalModule: Module?,
        to directory: URL
    ) throws -> Bool {
        switch configuration {
        case .ia3(let ia3Config):
            try IA3AdapterContainer.save(configuration: ia3Config, model: model, to: directory)
        case .bottleneck(let bnConfig):
            try BottleneckAdapterContainer.save(configuration: bnConfig, model: model, to: directory)
        case .softPrompt(let softConfig):
            guard let externalModule else {
                throw BasaltError.invalidRequestStructure(details: "adapter: missing SoftPrompt trainable module when saving")
            }
            try SoftPromptAdapterContainer.save(configuration: softConfig, module: externalModule, to: directory)
        case .mamAndUniPELT(let mamConfig):
            guard let mamModule = externalModule as? MAMUniPELTModule else {
                throw BasaltError.invalidRequestStructure(details: "adapter: missing MAM/UniPELT trainable module when saving")
            }
            try MAMAndUniPELTContainer.save(configuration: mamConfig, module: mamModule, to: directory)
        default:
            return false
        }
        return true
    }

    static func loadClassicTypedContainer(
        kind: String,
        at directory: URL
    ) throws -> (any ModelAdapter)? {
        switch kind {
        case "ia3": return try IA3AdapterContainer.from(directory: directory)
        case "adapter_h", "adapter_p": return try BottleneckAdapterContainer.from(directory: directory)
        case "prompt_tuning", "p_tuning", "prefix_tuning": return try SoftPromptAdapterContainer.from(directory: directory)
        case "mam", "unipelt": return try MAMAndUniPELTContainer.from(directory: directory)
        default: return nil
        }
    }
}
