import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXOptimizers
import BasaltCore

public struct MoEComposeOptions: Sendable, Equatable {
    public var topK: Int?
    public var sharedA: Bool
    public var loadBalanceWeight: Float
    public var zeroInitGate: Bool
    public var seed: UInt64

    public init(
        topK: Int? = nil,
        sharedA: Bool = false,
        loadBalanceWeight: Float = 0.0,
        zeroInitGate: Bool = true,
        seed: UInt64 = 42
    ) {
        self.topK = topK
        self.sharedA = sharedA
        self.loadBalanceWeight = loadBalanceWeight
        self.zeroInitGate = zeroInitGate
        self.seed = seed
    }
}

public struct MoERouterCalibrationReport: Sendable {
    public let losses: [Float]
    public let routingBefore: MoERoutingSnapshot
    public let routingAfter: MoERoutingSnapshot
    public let container: MoELoRAAdapterContainer
}

public struct MoELoRAConfiguration: Sendable, Codable, Equatable {
    public var fineTuneType: String
    public var numLayers: Int
    public var moeParameters: MoELoRAConfig

    enum CodingKeys: String, CodingKey {
        case fineTuneType = "fine_tune_type"
        case numLayers = "num_layers"
        case moeParameters = "moe_parameters"
    }

    public init(numLayers: Int, moeParameters: MoELoRAConfig) {
        self.fineTuneType = "moe_lora"
        self.numLayers = numLayers
        self.moeParameters = moeParameters
    }
}

public struct MoELoRAAdapterContainer: ModelAdapter {
    public typealias SavedTensor = PHMAdapterContainer.SavedTensor

    public let configuration: MoELoRAConfiguration
    public let tensors: [String: SavedTensor]

    public init(configuration: MoELoRAConfiguration, tensors: [String: SavedTensor]) {
        self.configuration = configuration
        self.tensors = tensors
    }

    public init(configuration: MoELoRAConfiguration, weights: [String: MLXArray]) {
        self.configuration = configuration
        self.tensors = weights.mapValues { SavedTensor($0) }
    }

    public static func from(directory: URL) throws -> MoELoRAAdapterContainer {
        let configURL = directory.appending(component: "adapter_config.json")
        let weightsURL = directory.appending(component: "adapters.safetensors")
        let data = try Data(contentsOf: configURL)
        let configuration = try JSONDecoder().decode(MoELoRAConfiguration.self, from: data)
        guard configuration.fineTuneType == "moe_lora" else {
            throw BasaltError.invalidRequestStructure(details: "moe_lora: expected fine_tune_type moe_lora, got \(configuration.fineTuneType)")
        }
        try configuration.moeParameters.validate(prefix: "moe_lora")
        let arrays = try MLX.loadArrays(url: weightsURL)
        return MoELoRAAdapterContainer(configuration: configuration, weights: arrays)
    }

    public static func save(configuration: MoELoRAConfiguration, model: Module, to directory: URL) throws {
        let weights = Dictionary(uniqueKeysWithValues: model.trainableParameters().flattened())
        try save(configuration: configuration, weights: weights, to: directory)
    }

    public static func save(configuration: MoELoRAConfiguration, weights: [String: MLXArray], to directory: URL) throws {
        guard !weights.isEmpty else {
            throw BasaltError.invalidRequestStructure(details: "moe_lora: cannot save empty adapter weights")
        }
        try withTaskCancellationShield {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let data = try encoder.encode(configuration)
            try data.write(to: directory.appending(component: "adapter_config.json"), options: .atomic)
            try MLX.save(arrays: weights, url: directory.appending(component: "adapters.safetensors"))
        }
    }

    public func save(to directory: URL) throws {
        let arrays = tensors.mapValues { $0.makeArray() }
        try Self.save(configuration: configuration, weights: arrays, to: directory)
    }

    public func load(into model: any LanguageModel) throws {
        _ = try MoELoRAApplicator.apply(to: model, config: configuration.moeParameters)
        let expected = Dictionary(uniqueKeysWithValues: model.trainableParameters().flattened().map { ($0.0, $0.1.shape) })
        let allParams = Dictionary(model.parameters().flattened().map { ($0.0, $0.1.shape) }, uniquingKeysWith: { first, _ in first })
        let actual = tensors.mapValues(\.shape)
        let matchesExpected = expected.allSatisfy { actual[$0.key] == $0.value }
        let extrasValid = actual.allSatisfy { expected[$0.key] != nil || allParams[$0.key] == $0.value }
        guard matchesExpected, extrasValid else {
            _ = PHMAdapterApplicator.revert(in: model)
            throw BasaltError.invalidRequestStructure(details: "moe_lora: adapter weights do not match target model shapes")
        }
        do {
            let arrays = tensors.mapValues { $0.makeArray() }
            try model.update(parameters: .unflattened(arrays), verify: [.noUnusedKeys, .shapeMismatch])
            eval(model.trainableParameters().flattened().map(\.1))
            MLXInferenceEngine.settle(model)
        } catch {
            _ = PHMAdapterApplicator.revert(in: model)
            throw error
        }
    }

    public func fuse(with model: any LanguageModel) throws {
        try load(into: model)
        _ = PHMAdapterApplicator.fuse(in: model)
    }

    public func unload(from model: any LanguageModel) {
        _ = PHMAdapterApplicator.revert(in: model)
    }
}

public enum MoELoRAApplicator {
    @discardableResult
    public static func apply(to model: Module, config: MoELoRAConfig) throws(BasaltError) -> [String] {
        try config.validate(prefix: "moe_lora")
        guard !model.namedModules().contains(where: { $0.1 is LoRALayer }) else {
            throw .invalidRequestStructure(details: "moe_lora: an adapter is already applied; revert it before applying another")
        }
        let dummy = AdapterSpec(method: .lora(rank: 1), layers: config.layers, targetSuffixes: config.targetSuffixes)
        let targets = try PHMAdapterApplicator.resolveTargets(in: model, spec: dummy, targetSuffixes: config.targetSuffixes)
        model.freeze()
        var replacements: [(String, Module)] = []
        replacements.reserveCapacity(targets.count)
        for target in targets {
            let adapted = try MoELoRALinear.wrappedModule(linear: target.linear, config: config)
            replacements.append((target.fullPath, adapted))
        }
        PHMAdapterApplicator.updateLeafModules(in: model, updates: replacements)
        MLXInferenceEngine.settle(model)
        return replacements.map(\.0)
    }

    public static func composeFromSources(
        sources: [SuperAdapterSpec.Source],
        topK: Int? = nil,
        seed: UInt64 = 42,
        for model: Module
    ) throws(BasaltError) -> MoELoRAAdapterContainer {
        let options = MoEComposeOptions(topK: topK, sharedA: false, loadBalanceWeight: 0.0, zeroInitGate: true, seed: seed)
        return try composeFromSources(sources: sources, options: options, for: model)
    }

    public static func composeFromSources(
        sources: [SuperAdapterSpec.Source],
        options: MoEComposeOptions,
        for model: Module
    ) throws(BasaltError) -> MoELoRAAdapterContainer {
        try SuperAdapterComposer.validateSources(sources)
        guard sources.count >= 2 else {
            throw .invalidRequestStructure(details: "moe_lora: composeFromSources requires at least 2 source adapters")
        }
        guard let loraModel = model as? LoRAModel else {
            throw .invalidRequestStructure(details: "moe_lora: the \(type(of: model)) architecture takes no LoRA adapter")
        }
        let linears = Dictionary(
            model.namedModules().compactMap { path, module in (module as? Linear).flatMap { MLXInferenceEngine.restorable($0) ? (path, $0) : nil } },
            uniquingKeysWith: { first, _ in first }
        )
        var loaded: [SuperAdapterComposer.LoadedSource] = []
        loaded.reserveCapacity(sources.count)
        for source in sources {
            loaded.append(try SuperAdapterComposer.loadSource(source, linears: linears, for: model))
        }
        let maxRank = max(1, loaded.map(\.rank).max() ?? 1)
        let allModules = Set(loaded.flatMap(\.pairs.keys)).sorted()
        guard !allModules.isEmpty else {
            throw .invalidRequestStructure(details: "moe_lora: sources contain no LoRA weights")
        }
        let suffixKeys = Array(Set(allModules.compactMap { PEFTLoRAReader.layerRelative($0) })).sorted()
        let adaptedLayers = extractLayerIndices(from: allModules, totalLayers: loraModel.loraLayers.count)
        var config = MoELoRAConfig(
            rank: maxRank,
            numExperts: loaded.count,
            topK: options.topK,
            sharedA: options.sharedA,
            scale: 1.0,
            loadBalanceWeight: options.loadBalanceWeight
        )
        config.layers = adaptedLayers
        config.targetSuffixes = suffixKeys
        try config.validate(prefix: "moe_lora")
        let params = try buildExpertParameters(loaded: loaded, modules: allModules, linears: linears, config: config, options: options)
        return MoELoRAAdapterContainer(
            configuration: MoELoRAConfiguration(numLayers: loraModel.loraLayers.count, moeParameters: config),
            weights: params
        )
    }

    public static func trainCalibration(
        config: MoELoRAConfig,
        samples: [CATSoupTrainer.CalibrationSample],
        optimization: CATSoupConfig = CATSoupConfig(),
        for model: any LanguageModel,
        outputDirectory: URL? = nil
    ) throws(BasaltError) -> (losses: [Float], container: MoELoRAAdapterContainer) {
        try config.validate(prefix: "moe_lora")
        try optimization.validate(prefix: "moe_lora")
        guard !samples.isEmpty, samples.allSatisfy({ !$0.promptIds.isEmpty && !$0.targetIds.isEmpty }) else {
            throw .invalidRequestStructure(details: "moe_lora: trainCalibration requires non-empty samples with valid tokens")
        }
        let numLayers = (model as? LoRAModel)?.loraLayers.count ?? 1
        defer { _ = PHMAdapterApplicator.revert(in: model) }
        do {
            _ = try withRandomState(MLXRandom.RandomState(seed: optimization.seed)) {
                try apply(to: model, config: config)
            }
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .inferenceError("moe_lora: failed to initialize layers: \(error.localizedDescription)")
        }
        let losses = try runCalibrationSteps(samples: samples, optimization: optimization, for: model)
        let weights = Dictionary(uniqueKeysWithValues: model.trainableParameters().flattened())
        let configuration = MoELoRAConfiguration(numLayers: numLayers, moeParameters: config)
        let container = MoELoRAAdapterContainer(configuration: configuration, weights: weights)
        if let outputDirectory {
            do {
                try MoELoRAAdapterContainer.save(configuration: configuration, weights: weights, to: outputDirectory)
            } catch {
                throw .inferenceError("moe_lora: could not save to \(outputDirectory.path): \(error.localizedDescription)")
            }
        }
        return (losses, container)
    }
}
