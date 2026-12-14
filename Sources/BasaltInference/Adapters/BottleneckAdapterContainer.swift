import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public final class BottleneckAdapterContainer: ModelAdapter, Sendable {
    public let configuration: BottleneckAdapterConfiguration
    public let tensors: [String: PHMAdapterContainer.SavedTensor]

    public init(
        configuration: BottleneckAdapterConfiguration,
        tensors: [String: PHMAdapterContainer.SavedTensor]
    ) {
        self.configuration = configuration
        self.tensors = tensors
    }

    public func load(into model: LanguageModel) throws {
        let layers = Self.resolvedLayers(configuration: configuration, model: model)
        let suffixes = configuration.keys ?? configuration.bottleneckParameters.targets
        _ = try BottleneckApplicator.apply(
            to: model,
            config: configuration.bottleneckParameters,
            layers: layers,
            targetSuffixes: suffixes
        )
        var updates: [(String, MLXArray)] = []
        for (path, module) in model.namedModules() where module is any BottleneckLayerProtocol {
            for leaf in BottleneckMath.trainableLeafKeys {
                let key = "\(path).\(leaf)"
                guard let saved = tensors[key]?.makeArray() else {
                    PHMAdapterApplicator.revert(in: model)
                    throw BasaltError.invalidRequestStructure(details: "bottleneck: missing tensor '\(key)'")
                }
                updates.append((key, saved))
            }
        }
        guard !updates.isEmpty else {
            PHMAdapterApplicator.revert(in: model)
            throw BasaltError.invalidRequestStructure(details: "bottleneck: no target layers matched adapter in model")
        }
        do {
            try model.update(parameters: .unflattened(updates), verify: [.noUnusedKeys, .shapeMismatch])
        } catch {
            PHMAdapterApplicator.revert(in: model)
            throw BasaltError.invalidRequestStructure(details: "bottleneck: invalid tensor shapes: \(error)")
        }
        eval(model)
        MLXInferenceEngine.settle(model)
    }

    public func fuse(with model: LanguageModel) throws {
        throw BottleneckMath.nonMergeableError(variant: configuration.bottleneckParameters.variant)
    }

    public func unload(from model: LanguageModel) {
        _ = PHMAdapterApplicator.revert(in: model)
    }

    public static func save(
        configuration: BottleneckAdapterConfiguration,
        model: Module,
        to directory: URL
    ) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        var arrays: [String: MLXArray] = [:]
        for (path, module) in model.namedModules() {
            guard let layer = module as? any BottleneckLayerProtocol else { continue }
            for (k, v) in layer.trainableParameters().flattened() {
                eval(v)
                arrays["\(path).\(k)"] = v
            }
        }
        guard !arrays.isEmpty else {
            throw BasaltError.invalidRequestStructure(details: "bottleneck: no active bottleneck layers found when saving")
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(configuration).write(to: directory.appending(component: "adapter_config.json"), options: .atomic)
        try MLX.save(arrays: arrays, url: directory.appending(component: "adapters.safetensors"))
    }

    public static func from(directory: URL) throws -> BottleneckAdapterContainer {
        let data = try Data(contentsOf: directory.appending(component: "adapter_config.json"))
        let config = try JSONDecoder().decode(BottleneckAdapterConfiguration.self, from: data)
        try config.bottleneckParameters.validate(prefix: "bottleneck")
        let raw = try MLX.loadArrays(url: directory.appending(component: "adapters.safetensors"))
        eval(Array(raw.values))
        return BottleneckAdapterContainer(
            configuration: config,
            tensors: raw.mapValues { PHMAdapterContainer.SavedTensor($0) }
        )
    }

    private static func resolvedLayers(configuration: BottleneckAdapterConfiguration, model: LanguageModel) -> [Int]? {
        if let layers = configuration.layers { return layers }
        let blocks = MLXInferenceEngine.loraBlocks(of: model)
        guard !blocks.isEmpty else { return nil }
        return Array(max(0, blocks.count - configuration.numLayers)..<blocks.count)
    }
}

package enum BottleneckApplicator {
    @discardableResult
    package static func apply(
        to model: Module,
        config: BottleneckAdapterConfig,
        layers: [Int]?,
        targetSuffixes: [String]? = nil
    ) throws(BasaltError) -> [String] {
        try config.validate(prefix: "bottleneck")
        guard config.variant == .houlsby || config.variant == .pfeiffer else {
            throw .invalidRequestStructure(details: "bottleneck: \(config.variant.rawValue) uses MAMAndUniPELT applicator")
        }
        guard !model.namedModules().contains(where: { $0.1 is LoRALayer }) else {
            throw .invalidRequestStructure(details: "bottleneck: an adapter is already applied; revert it before applying another")
        }
        let suffixes = targetSuffixes ?? config.targets
        let spec = AdapterSpec(method: .bottleneck(config), layers: layers, targetSuffixes: suffixes)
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
            let wrapped = try BottleneckLinear.from(linear: target.linear, config: config)
            replacements.append((target.fullPath, wrapped))
        }
        PHMAdapterApplicator.updateLeafModules(in: model, updates: replacements)
        MLXInferenceEngine.settle(model)
        return replacements.map(\.0)
    }
}

extension PHMAdapterApplicator {
    package static func checkedFuse(in model: Module) throws(BasaltError) -> [String] {
        for (_, module) in model.namedModules() {
            if let bottleneck = module as? any BottleneckLayerProtocol {
                throw BottleneckMath.nonMergeableError(variant: bottleneck.bottleneckConfig.variant)
            }
        }
        return fuse(in: model)
    }
}

extension MLXInferenceEngine {
    static func attachBottleneckConfig(
        to model: Module,
        layers: [Int]?,
        keys: [String]?,
        config: BottleneckAdapterConfig
    ) throws(BasaltError) -> ConfiguredAdapter {
        if config.variant == .mam || config.variant == .unipelt {
            guard let lm = model as? LanguageModel else {
                throw .invalidRequestStructure(details: "bottleneck: \(config.variant.rawValue) requires a LanguageModel")
            }
            return try CoDesignPEFTTrainer.attachExternalModule(to: lm, method: .bottleneck(config)).config
        }
        let blocks = loraBlocks(of: model)
        let suffixes = keys ?? config.targets
        _ = try BottleneckApplicator.apply(to: model, config: config, layers: layers, targetSuffixes: suffixes)
        let chosen = (layers ?? Array(blocks.indices)).sorted()
        let numLayers = blocks.isEmpty ? 1 : max(1, blocks.count - (chosen.first ?? 0))
        return .bottleneck(BottleneckAdapterConfiguration(
            fineTuneType: config.variant.rawValue,
            numLayers: numLayers,
            bottleneckParameters: config,
            layers: chosen,
            keys: suffixes
        ))
    }
}

public final class QuantizedBottleneckLinear: QuantizedLinear, BottleneckLayerProtocol {
    public let bottleneckConfig: BottleneckAdapterConfig
    @ModuleInfo(key: "down_proj") public var downProj: Linear
    @ModuleInfo(key: "up_proj") public var upProj: Linear
    public var loraEnabled: Bool = true

    public var baseInputDim: Int { shape.1 }
    public var baseOutputDim: Int { shape.0 }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        if let keys {
            try super.freeze(recursive: recursive, keys: keys, strict: strict)
            return
        }
        let local = filterMap(filter: Self.filterLocalParameters).flattened().map(\.0)
        try super.freeze(recursive: false, keys: local, strict: strict)
    }

    public func fused() -> Module {
        reverted()
    }

    public func reverted() -> Module {
        QuantizedLinear(
            weight: weight,
            bias: bias,
            scales: scales,
            biases: biases,
            groupSize: groupSize,
            bits: bits,
            mode: mode,
            globalScale: globalScale
        )
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let baseInput = BasisLayerSupport.quantizedForwardInput(x, scales: scales)
        let baseOut = super.callAsFunction(baseInput)
        guard loraEnabled else { return baseOut }
        return BottleneckMath.residual(baseOut, downProj: downProj, upProj: upProj, scaling: bottleneckConfig.scaling)
    }

    public convenience init(
        linear: QuantizedLinear,
        config: BottleneckAdapterConfig
    ) throws(BasaltError) {
        try config.validate(prefix: "bottleneck")
        let (outputDim, inputDim) = linear.shape
        guard outputDim > 0, inputDim > 0 else {
            throw .invalidRequestStructure(details: "bottleneck: invalid QuantizedLinear shape (\(outputDim), \(inputDim))")
        }
        self.init(validatedLinear: linear, config: config, outputDim: outputDim)
    }

    private init(
        validatedLinear linear: QuantizedLinear,
        config: BottleneckAdapterConfig,
        outputDim: Int
    ) {
        self.bottleneckConfig = config
        let pair = BottleneckMath.makeProjections(outputDim: outputDim, config: config)
        self._downProj.wrappedValue = pair.down
        self._upProj.wrappedValue = pair.up
        super.init(weight: linear.weight, bias: linear.bias, scales: linear.scales, biases: linear.biases, groupSize: linear.groupSize, bits: linear.bits, mode: linear.mode, globalScale: linear.globalScale)
        train(linear.training)
        freeze()
    }
}
