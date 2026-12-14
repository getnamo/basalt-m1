import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public final class IA3AdapterContainer: ModelAdapter, Sendable {
    public let configuration: IA3AdapterConfiguration
    public let tensors: [String: PHMAdapterContainer.SavedTensor]

    public init(
        configuration: IA3AdapterConfiguration,
        tensors: [String: PHMAdapterContainer.SavedTensor]
    ) {
        self.configuration = configuration
        self.tensors = tensors
    }

    public func load(into model: LanguageModel) throws {
        let layers = Self.resolvedLayers(configuration: configuration, model: model)
        let suffixes = Self.resolvedTargets(configuration: configuration)
        _ = try IA3Applicator.apply(
            to: model,
            config: configuration.ia3Parameters,
            layers: layers,
            targetSuffixes: suffixes
        )
        var updates: [(String, MLXArray)] = []
        for (path, module) in model.namedModules() where module is any IA3LayerProtocol {
            let key = "\(path).\(IA3Math.scaleKey)"
            guard let saved = tensors[key] else {
                PHMAdapterApplicator.revert(in: model)
                throw BasaltError.invalidRequestStructure(details: "ia3: adapter is missing scale vector '\(key)'")
            }
            let array = saved.makeArray()
            if let ia3Layer = module as? any IA3LayerProtocol {
                let expected = ia3Layer.ia3Axis == .output ? ia3Layer.baseOutputDim : ia3Layer.baseInputDim
                guard array.ndim == 1, array.dim(0) == expected else {
                    PHMAdapterApplicator.revert(in: model)
                    throw BasaltError.invalidRequestStructure(
                        details: "ia3: scale '\(key)' shape \(array.shape) does not match expected [\(expected)]"
                    )
                }
            }
            updates.append((key, array))
        }
        guard !updates.isEmpty else {
            PHMAdapterApplicator.revert(in: model)
            throw BasaltError.invalidRequestStructure(details: "ia3: no target layers matched adapter in model")
        }
        model.update(parameters: .unflattened(updates))
        eval(model)
        MLXInferenceEngine.settle(model)
    }

    public func fuse(with model: LanguageModel) throws {
        try load(into: model)
        _ = PHMAdapterApplicator.fuse(in: model)
        model.unfreeze()
        MLXInferenceEngine.settle(model)
    }

    public func unload(from model: LanguageModel) {
        _ = PHMAdapterApplicator.revert(in: model)
    }

    public static func save(
        configuration: IA3AdapterConfiguration,
        model: Module,
        to directory: URL
    ) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        var axisMap: [String: IA3Axis] = [:]
        var arrays: [String: MLXArray] = [:]
        for (path, module) in model.namedModules() {
            guard let layer = module as? any IA3LayerProtocol else { continue }
            axisMap[path] = layer.ia3Axis
            let vec = layer.scaleVector
            eval(vec)
            arrays["\(path).\(IA3Math.scaleKey)"] = vec
        }
        guard !arrays.isEmpty else {
            throw BasaltError.invalidRequestStructure(details: "ia3: no active (IA)3 layers found in model when saving")
        }
        var finalConfig = configuration
        finalConfig.axisByModule = axisMap
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(finalConfig).write(to: directory.appending(component: "adapter_config.json"), options: .atomic)
        try MLX.save(arrays: arrays, url: directory.appending(component: "adapters.safetensors"))
    }

    public static func from(directory: URL) throws -> IA3AdapterContainer {
        let configURL = directory.appending(component: "adapter_config.json")
        let weightsURL = directory.appending(component: "adapters.safetensors")
        let data = try Data(contentsOf: configURL)
        let config = try JSONDecoder().decode(IA3AdapterConfiguration.self, from: data)
        try config.ia3Parameters.validate(prefix: "ia3")
        let raw = try MLX.loadArrays(url: weightsURL)
        eval(Array(raw.values))
        let tensors = raw.mapValues { PHMAdapterContainer.SavedTensor($0) }
        return IA3AdapterContainer(configuration: config, tensors: tensors)
    }

    private static func resolvedLayers(configuration: IA3AdapterConfiguration, model: LanguageModel) -> [Int]? {
        if let layers = configuration.layers { return layers }
        let blocks = MLXInferenceEngine.loraBlocks(of: model)
        guard !blocks.isEmpty else { return nil }
        return Array(max(0, blocks.count - configuration.numLayers)..<blocks.count)
    }

    private static func resolvedTargets(configuration: IA3AdapterConfiguration) -> [String] {
        configuration.keys ?? configuration.ia3Parameters.targets
    }
}

package enum IA3Applicator {
    @discardableResult
    package static func apply(
        to model: Module,
        config: IA3Config,
        layers: [Int]?,
        targetSuffixes: [String]? = nil
    ) throws(BasaltError) -> [String] {
        try config.validate(prefix: "ia3")
        guard !model.namedModules().contains(where: { $0.1 is LoRALayer }) else {
            throw .invalidRequestStructure(details: "ia3: an adapter is already applied; revert it before applying another")
        }
        let suffixes = targetSuffixes ?? config.targets
        let spec = AdapterSpec(method: .ia3(config), layers: layers, targetSuffixes: suffixes)
        let targets = try PHMAdapterApplicator.resolveTargets(
            in: model,
            spec: spec,
            targetSuffixes: suffixes,
            includeExtendedQuantized: false,
            allowGlobalScale: true
        )
        model.freeze()
        var replacements: [(String, Module)] = []
        replacements.reserveCapacity(targets.count)
        for target in targets {
            let axis = config.axis(forKey: target.relativeKey)
            let wrapped = try IA3Linear.from(linear: target.linear, axis: axis, config: config)
            replacements.append((target.fullPath, wrapped))
        }
        PHMAdapterApplicator.updateLeafModules(in: model, updates: replacements)
        MLXInferenceEngine.settle(model)
        return replacements.map(\.0)
    }
}

package enum IA3WeightMerger {
    package static func isIA3Directory(_ directory: URL) -> Bool {
        MLXInferenceEngine.probeFineTuneType(directory) == "ia3"
    }

    package static func mergeInModel(_ model: Module) -> Int {
        PHMAdapterApplicator.fuse(in: model).count
    }

    package static func mergeOntoDisk(
        sourceDirectory: URL,
        adapterDirectory: URL,
        outputDirectory: URL,
        precision: WeightConverter.Precision = .source
    ) throws -> WeightConverter.Summary {
        let converter = WeightConverter(precision: precision, adapter: adapterDirectory)
        return try converter.run(source: sourceDirectory, output: outputDirectory)
    }
}

extension MLXInferenceEngine {
    static func attachIA3Config(
        to model: Module,
        layers: [Int]?,
        keys: [String]?,
        config: IA3Config
    ) throws(BasaltError) -> ConfiguredAdapter {
        let blocks = loraBlocks(of: model)
        let suffixes = keys ?? config.targets
        let applied = try IA3Applicator.apply(to: model, config: config, layers: layers, targetSuffixes: suffixes)
        guard !applied.isEmpty else {
            throw .invalidRequestStructure(details: "ia3: no target layers matched")
        }
        let chosen = (layers ?? Array(blocks.indices)).sorted()
        let numLayers = blocks.isEmpty ? 1 : max(1, blocks.count - (chosen.first ?? 0))
        return .ia3(IA3AdapterConfiguration(numLayers: numLayers, ia3Parameters: config, layers: chosen, keys: suffixes))
    }
}
