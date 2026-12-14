import Foundation
import MLX
import MLXNN
import MLXLMCommon
import BasaltCore

public struct QKClipTrainableRestore {
    private let snapshots: [(module: Module, parameters: [(String, MLXArray)])]

    init(snapshots: [(module: Module, parameters: [(String, MLXArray)])]) {
        self.snapshots = snapshots
    }

    public func restore() {
        guard !snapshots.isEmpty else { return }
        var restored: [MLXArray] = []
        for entry in snapshots {
            entry.module.update(parameters: ModuleParameters.unflattened(entry.parameters))
            entry.module.freeze(recursive: false)
            restored.append(contentsOf: entry.parameters.map(\.1))
        }
        eval(restored)
    }
}

extension QKClipController {
    static func cloneParameters(_ flat: [(String, MLXArray)]) -> [(String, MLXArray)] {
        let cloned = flat.map { key, array in
            (key, (array + MLXArray(0, dtype: array.dtype)).asType(array.dtype))
        }
        if !cloned.isEmpty { eval(cloned.map(\.1)) }
        return cloned
    }

    static func isPlainDenseProjection(_ module: any UnaryLayer) -> Bool {
        !(module is any Quantized)
            && !(module is LoRALayer)
            && !(module is ParameterEfficientLayer)
            && !(module is OFTAdapterLayer)
    }

    public static func adapterTargetKeys(
        defaultKeys: [String],
        model: Module,
        usesQKClip: Bool
    ) -> [String] {
        guard usesQKClip else { return defaultKeys }
        let layers = attentionLayers(of: model)
        let denseNoNorm = layers.filter { $0.components.qNorm == nil && $0.components.kNorm == nil }
        guard !denseNoNorm.isEmpty,
              denseNoNorm.allSatisfy({ !($0.components.qProj is any Quantized) && !($0.components.kProj is any Quantized) }) else {
            return defaultKeys
        }
        let filtered = defaultKeys.filter { key in
            key != "q_proj" && key != "k_proj" && !key.hasSuffix(".q_proj") && !key.hasSuffix(".k_proj")
        }
        return filtered.isEmpty ? defaultKeys : filtered
    }

    public static func targetKeysIfNeeded(for model: Module, usesQKClip: Bool) -> [String]? {
        guard usesQKClip else { return nil }
        let blocks = MLXInferenceEngine.loraBlocks(of: model)
        let defaultKeys = (model as? LoRAModel)?.loraDefaultKeys
            ?? Array(Set(blocks.flatMap { $0.namedModules() }.compactMap { pair in
                (pair.1 as? Linear).flatMap { MLXInferenceEngine.restorable($0) ? pair.0 : nil }
            }))
        return adapterTargetKeys(defaultKeys: defaultKeys, model: model, usesQKClip: true)
    }

    public static func validateModelSupport(for model: Module, prefix: String = "train") throws(BasaltError) {
        let layers = attentionLayers(of: model)
        guard !layers.isEmpty, layers.allSatisfy(supportsTrainableClipping) else {
            throw .invalidRequestStructure(
                details: "\(prefix): muonclip requires trainable Q/K projections (or trainable QK-norms on QK-norm models) to bound attention logits; quantized models without QK-norm cannot be clipped — use muon instead"
            )
        }
    }

    public static func prepareTrainableTargets(
        in model: Module,
        prefix: String = "train"
    ) throws(BasaltError) -> QKClipTrainableRestore {
        let layers = attentionLayers(of: model)
        guard !layers.isEmpty else {
            throw .invalidRequestStructure(
                details: "\(prefix): muonclip found no compatible attention layers to bound logits — use muon instead"
            )
        }
        var snapshots: [(module: Module, parameters: [(String, MLXArray)])] = []
        for layer in layers {
            guard let targets = trainableTargetModules(for: layer) else {
                QKClipTrainableRestore(snapshots: snapshots).restore()
                throw .invalidRequestStructure(
                    details: "\(prefix): muonclip requires trainable Q/K projections (or trainable QK-norms on QK-norm models) to bound attention logits; quantized models without QK-norm cannot be clipped — use muon instead"
                )
            }
            for target in targets {
                let originals = cloneParameters(target.parameters().flattened())
                snapshots.append((module: target, parameters: originals))
                target.unfreeze(recursive: false)
            }
        }
        let restore = QKClipTrainableRestore(snapshots: snapshots)
        do {
            try validateTrainableSupport(for: model, prefix: prefix)
        } catch {
            restore.restore()
            throw error
        }
        return restore
    }

    static func allowedAdapterBaseKeys(in model: Module) -> Set<String> {
        let targetIDs = Set(
            attentionLayers(of: model).flatMap { trainableTargetModules(for: $0) ?? [] }.map(ObjectIdentifier.init)
        )
        guard !targetIDs.isEmpty else { return [] }
        var allowed: Set<String> = []
        for (path, module) in model.namedModules() where targetIDs.contains(ObjectIdentifier(module)) {
            for (param, _) in module.parameters().flattened() {
                allowed.insert(path.isEmpty ? param : "\(path).\(param)")
            }
        }
        return allowed
    }

    private static func supportsTrainableClipping(_ layer: QKAttentionLayer) -> Bool {
        let c = layer.components
        if c.qNorm != nil || c.kNorm != nil {
            return hasWeightParameter(c.qNorm) || hasWeightParameter(c.kNorm)
        }
        return !(c.qProj is any Quantized) && !(c.kProj is any Quantized)
    }

    private static func trainableTargetModules(for layer: QKAttentionLayer) -> [Module]? {
        let c = layer.components
        if c.qNorm != nil || c.kNorm != nil {
            let norms: [Module] = [c.qNorm, c.kNorm].compactMap { norm in
                guard let norm, hasWeightParameter(norm) else { return nil }
                return norm
            }
            return norms.isEmpty ? nil : norms
        }
        guard isPlainDenseProjection(c.qProj), isPlainDenseProjection(c.kProj) else {
            return nil
        }
        return [c.qProj, c.kProj]
    }

    private static func hasWeightParameter(_ module: (any UnaryLayer)?) -> Bool {
        module?.parameters().flattened().contains { $0.0 == "weight" } ?? false
    }
}
