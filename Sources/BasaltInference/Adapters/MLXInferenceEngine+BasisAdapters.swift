import Foundation
import MLX
import MLXNN
import MLXLMCommon
import BasaltCore

extension MLXInferenceEngine {
    static func attachAlternativeConfigured(
        to model: Module,
        layers: [Int]?,
        method: AdapterMethod,
        context: AlternativeApplyContext
    ) throws(BasaltError) -> ConfiguredAdapter {
        let blocks = loraBlocks(of: model)
        guard !blocks.isEmpty else {
            throw .invalidRequestStructure(details: "train: this architecture has no LoRA layers in the fork")
        }
        guard !model.namedModules().contains(where: { $0.1 is LoRALayer }) else {
            throw .invalidRequestStructure(details: "train: an adapter is applied; undo it before training another")
        }
        let chosen = layers ?? Array(blocks.indices)
        guard let first = chosen.min(), chosen.allSatisfy(blocks.indices.contains) else {
            throw .invalidRequestStructure(details: "train: layers must be a non-empty subset of 0..<\(blocks.count)")
        }
        let defaultKeys = (model as? LoRAModel)?.loraDefaultKeys
            ?? Array(Set(blocks.flatMap { $0.namedModules() }.compactMap { $0.1 is Linear ? $0.0 : nil }))
        let targetKeys = (context.targetSuffixes ?? defaultKeys).sorted()
        var applyContext = context
        applyContext.targetSuffixes = targetKeys
        let spec = AdapterSpec(method: method, layers: chosen.sorted(), targetSuffixes: targetKeys)
        let paths = try PHMAdapterApplicator.applyAlternative(
            to: model,
            spec: spec,
            context: applyContext
        )
        let numLayers = blocks.count - first
        if case .vera(let veraConfig) = method {
            let veraParams = VeRAAdapterConfiguration.Parameters(
                rank: veraConfig.rank,
                dInitial: veraConfig.dInitial,
                scale: veraConfig.scale,
                seed: veraConfig.seed,
                layers: chosen.sorted(),
                keys: targetKeys
            )
            return .vera(VeRAAdapterConfiguration(numLayers: numLayers, veraParameters: veraParams))
        }
        let params = GenericBasisAdapterConfiguration.Parameters(
            method: method,
            layers: chosen.sorted(),
            keys: targetKeys,
            targetPaths: paths
        )
        return .basis(GenericBasisAdapterConfiguration(numLayers: numLayers, basisParameters: params))
    }

    static func saveBasisOrVeRAConfigured(_ configuration: ConfiguredAdapter, model: Module, to directory: URL) throws -> Bool {
        switch configuration {
        case .vera(let veraConfig):
            try VeRAAdapterContainer.save(configuration: veraConfig, model: model, to: directory)
            return true
        case .basis(let basisConfig):
            try GenericBasisAdapterContainer.save(configuration: basisConfig, model: model, to: directory)
            return true
        default:
            return false
        }
    }

    static func loadBasisFineTuneType(
        _ kind: String,
        at directory: URL,
        refused: (String) -> BasaltError
    ) throws(BasaltError) -> (any ModelAdapter)? {
        guard GenericBasisAdapterContainer.supportedFineTuneTypes.contains(kind) else { return nil }
        do {
            return try GenericBasisAdapterContainer.from(directory: directory)
        } catch {
            throw refused("invalid \(kind) adapter directory: \(briefly(error))")
        }
    }

    static func attachAlternativeStructure(of configuration: ConfiguredAdapter, to model: Module) throws(BasaltError) {
        switch configuration {
        case .vera(let cfg):
            let p = cfg.veraParameters
            let spec = AdapterSpec(
                method: .vera(VeRAConfig(rank: p.rank, dInitial: p.dInitial, scale: p.scale, seed: p.seed)),
                layers: p.layers,
                targetSuffixes: p.keys
            )
            _ = try PHMAdapterApplicator.applyAlternative(to: model, spec: spec, context: AlternativeApplyContext(targetSuffixes: p.keys))
        case .basis(let cfg):
            let p = cfg.basisParameters
            let spec = AdapterSpec(method: p.method, layers: p.layers, targetSuffixes: p.keys)
            _ = try PHMAdapterApplicator.applyAlternative(to: model, spec: spec, context: AlternativeApplyContext(targetSuffixes: p.keys))
        default:
            break
        }
    }
}
