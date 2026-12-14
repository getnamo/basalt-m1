import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct ExtendedLoRAContainer: ModelAdapter, Sendable {
    public let configuration: LoRAConfiguration
    public let tensors: [String: PHMAdapterContainer.SavedTensor]

    public init(configuration: LoRAConfiguration, parameters: ModuleParameters) {
        let flat = parameters.flattened()
        eval(flat.map(\.1))
        self.configuration = configuration
        self.tensors = Dictionary(uniqueKeysWithValues: flat.map { ($0.0, PHMAdapterContainer.SavedTensor($0.1)) })
    }

    static func isExtendedLinear(_ module: Module) -> Bool {
        if module is NF4Linear || module is Raon1GlobalScaledLinear { return true }
        if let ql = module as? QuantizedLinear, ql.globalScale != nil || (ql.bias != nil && ql.mode != .affine) { return true }
        return false
    }

    static func needsExtendedWrapper(in model: Module, adapter: LoRAContainer) -> Bool {
        guard adapter.configuration.fineTuneType == .lora else { return false }
        let modules = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        for (key, _) in adapter.parameters.flattened() {
            let ownerPath = key.split(separator: ".").dropLast().joined(separator: ".")
            if let mod = modules[ownerPath], isExtendedLinear(mod) {
                return true
            }
        }
        return false
    }

    static func applyStructure(
        configuration: LoRAConfiguration,
        stateKeys: [String],
        to model: Module,
        settle: Bool = true
    ) throws {
        guard !model.namedModules().contains(where: { $0.1 is LoRALayer }) else {
            throw BasaltError.invalidRequestStructure(details: "adapter: another adapter is applied; undo it first")
        }
        let modules = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        var targetPaths: Set<String> = []
        for key in stateKeys where key.hasSuffix(".lora_a") || key.hasSuffix(".lora_b") {
            targetPaths.insert(key.split(separator: ".").dropLast().joined(separator: "."))
        }
        model.freeze()
        var updates: [(String, Module)] = []
        updates.reserveCapacity(targetPaths.count)
        for path in targetPaths.sorted() {
            guard let linear = modules[path] as? Linear else {
                throw BasaltError.invalidRequestStructure(details: "adapter: \(path) is not a linear layer")
            }
            let wrapped: Module = if isExtendedLinear(linear) {
                try SpectralLoRALinear.wrappedModule(
                    linear: linear,
                    rank: configuration.loraParameters.rank,
                    scale: configuration.loraParameters.scale,
                    initMethod: .standard
                )
            } else if configuration.fineTuneType == .dora {
                withRandomState(MLXRandom.RandomState(seed: 0)) {
                    DoRALinear.from(linear: linear, rank: configuration.loraParameters.rank, scale: configuration.loraParameters.scale, dropout: configuration.loraParameters.dropout)
                }
            } else {
                withRandomState(MLXRandom.RandomState(seed: 0)) {
                    LoRALinear.from(linear: linear, rank: configuration.loraParameters.rank, scale: configuration.loraParameters.scale, dropout: configuration.loraParameters.dropout)
                }
            }
            updates.append((path, wrapped))
        }
        PHMAdapterApplicator.updateLeafModules(in: model, updates: updates)
        if settle { MLXInferenceEngine.settle(model) }
    }

    static func apply(
        configuration: LoRAConfiguration,
        parameters: ModuleParameters,
        to model: Module
    ) throws {
        try applyStructure(
            configuration: configuration,
            stateKeys: parameters.flattened().map(\.0),
            to: model,
            settle: false
        )
        do {
            try model.update(parameters: parameters, verify: [.noUnusedKeys, .shapeMismatch])
            eval(model.trainableParameters().flattened().map(\.1))
            MLXInferenceEngine.settle(model)
        } catch {
            _ = PHMAdapterApplicator.revert(in: model)
            throw error
        }
    }

    public func load(into model: any LanguageModel) throws {
        let params = ModuleParameters.unflattened(tensors.mapValues { $0.makeArray() })
        try Self.apply(configuration: configuration, parameters: params, to: model)
    }

    public func fuse(with model: any LanguageModel) throws {
        try load(into: model)
        _ = PHMAdapterApplicator.fuse(in: model)
    }

    public func unload(from model: any LanguageModel) {
        _ = PHMAdapterApplicator.revert(in: model)
    }
}
