import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension FullRankTrainer {
    public static func isQuantizedModule(_ module: Module) -> Bool {
        module is any Quantized
            || module is NF4Linear
            || module is NF4SwitchLinear
            || module is GGUFLinear
            || module is GGUFEmbedding
    }

    public static func validateDenseModelSupport(_ model: Module, prefix: String = "train") throws(BasaltError) {
        for (path, module) in model.namedModules() {
            if isQuantizedModule(module) {
                throw .invalidRequestStructure(
                    details: "\(prefix): --full-rank requires dense floating-point weights and refuses quantized models (found \(type(of: module)) at '\(path)'); omit --full-rank to train LoRA on quantized models"
                )
            }
        }
    }

    public static func configureTrainableParameters(
        in model: Module,
        layers: [Int]? = nil,
        prefix: String = "train"
    ) throws(BasaltError) -> (paramCount: Int, layerIndices: [Int], layerCount: Int) {
        try validateDenseModelSupport(model, prefix: prefix)
        let blocks = transformerBlocks(of: model)
        guard !blocks.isEmpty else {
            throw .invalidRequestStructure(details: "\(prefix): --full-rank found no transformer blocks in model")
        }
        let targetIndices = try resolveLayerIndices(layers, blockCount: blocks.count, prefix: prefix)
        model.freeze()
        for idx in targetIndices {
            unfreezeBlockDenseParameters(blocks[idx])
        }
        unfreezeBackboneNorm(in: model)
        model.invalidateCompiledTraces()
        let trainable = model.trainableParameters().flattened()
        guard !trainable.isEmpty else {
            throw .invalidRequestStructure(details: "\(prefix): --full-rank found no trainable dense Linear or norm parameters")
        }
        let paramCount = trainable.reduce(0) { $0 + $1.1.size }
        return (paramCount, targetIndices, blocks.count)
    }

    private static func transformerBlocks(of model: Module) -> [Module] {
        let direct = LeJEPABackbone.layers(of: model)
        if !direct.isEmpty { return direct }
        if case .value(let lm) = model.children()["language_model"] {
            return LeJEPABackbone.layers(of: lm)
        }
        return []
    }

    private static func resolveLayerIndices(_ layers: [Int]?, blockCount: Int, prefix: String) throws(BasaltError) -> [Int] {
        guard let layers else { return Array(0 ..< blockCount) }
        guard !layers.isEmpty else {
            throw .invalidRequestStructure(details: "\(prefix): layers cannot be empty")
        }
        for idx in layers {
            guard (0 ..< blockCount).contains(idx) else {
                throw .invalidRequestStructure(details: "\(prefix): layer \(idx) out of range 0..<\(blockCount)")
            }
        }
        return layers
    }

    private static func unfreezeBlockDenseParameters(_ block: Module) {
        let linearType = ObjectIdentifier(Linear.self)
        for (subPath, mod) in block.namedModules() {
            if mod is Embedding { continue }
            if ObjectIdentifier(type(of: mod)) == linearType {
                mod.unfreeze(recursive: false)
            } else if isNormModule(path: subPath, module: mod) {
                mod.unfreeze(recursive: false)
            }
        }
    }

    private static func unfreezeBackboneNorm(in model: Module) {
        let normPaths: Set<String> = ["norm", "model.norm", "language_model.model.norm"]
        for (path, mod) in model.namedModules() where normPaths.contains(path) {
            if isNormModule(path: path, module: mod) {
                mod.unfreeze(recursive: false)
            }
        }
    }

    private static func isNormModule(path: String, module: Module) -> Bool {
        if module is RMSNorm || module is LayerNorm { return true }
        let leaf = path.split(separator: ".").last ?? ""
        return leaf.contains("norm") && module.parameters().flattened().contains { $0.1.ndim == 1 && $0.1.dtype.isFloatingPoint }
    }

    public static func validateModelDirectoryBeforeLoad(atPath path: String, prefix: String = "train") throws(BasaltError) {
        let url = URL(fileURLWithPath: path)
        if url.pathExtension.lowercased() == "gguf" {
            throw BasaltError.invalidRequestStructure(
                details: "\(prefix): --full-rank requires dense floating-point weights and refuses quantized GGUF models"
            )
        }
        let configURL = url.appending(component: "config.json")
        guard let data = try? Data(contentsOf: configURL),
              let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let reason = quantizedConfigMarker(in: json) else {
            return
        }
        throw BasaltError.invalidRequestStructure(
            details: "\(prefix): --full-rank requires dense floating-point weights and refuses quantized models (config.json \(reason)); omit --full-rank to train LoRA on quantized models"
        )
    }

    private static func quantizedConfigMarker(in json: [String: Any]) -> String? {
        let rootKeys = [
            "quantization",
            "quantization_config",
            "macaq_quantization",
            "flatquant_quantization",
            "lirquant_quantization",
        ]
        for key in rootKeys {
            if let dict = json[key] as? [String: Any], !dict.isEmpty {
                return key
            }
        }
        if let textConfig = json["text_config"] as? [String: Any] {
            for key in ["quantization", "quantization_config"] {
                if let dict = textConfig[key] as? [String: Any], !dict.isEmpty {
                    return "text_config.\(key)"
                }
            }
        }
        return nil
    }
}
