import Foundation
import MLX
import MLXLMCommon
import MLXNN
import BasaltCore

public struct VeRAAdapterConfiguration: Sendable, Codable, Equatable {
    public struct Parameters: Sendable, Codable, Equatable {
        public var rank: Int
        public var dInitial: Float
        public var scale: Float
        public var seed: UInt64
        public var layers: [Int]?
        public var keys: [String]?

        enum CodingKeys: String, CodingKey {
            case rank
            case dInitial = "d_initial"
            case scale
            case seed
            case layers
            case keys
        }

        public init(
            rank: Int = 256,
            dInitial: Float = 0.1,
            scale: Float = 1.0,
            seed: UInt64 = 42,
            layers: [Int]? = nil,
            keys: [String]? = nil
        ) {
            self.rank = rank
            self.dInitial = dInitial
            self.scale = scale
            self.seed = seed
            self.layers = layers
            self.keys = keys
        }
    }

    public var fineTuneType: String
    public var numLayers: Int
    public var veraParameters: Parameters

    enum CodingKeys: String, CodingKey {
        case fineTuneType = "fine_tune_type"
        case numLayers = "num_layers"
        case veraParameters = "vera_parameters"
    }

    public init(numLayers: Int, veraParameters: Parameters) {
        self.fineTuneType = "vera"
        self.numLayers = numLayers
        self.veraParameters = veraParameters
    }

    public var veraConfig: VeRAConfig {
        VeRAConfig(
            rank: veraParameters.rank,
            dInitial: veraParameters.dInitial,
            scale: veraParameters.scale,
            seed: veraParameters.seed,
            layers: veraParameters.layers,
            targetSuffixes: veraParameters.keys
        )
    }
}

public struct VeRAAdapterContainer: ModelAdapter, Sendable, Equatable {
    public let configuration: VeRAAdapterConfiguration
    public let tensors: [String: PHMAdapterContainer.SavedTensor]

    public init(
        configuration: VeRAAdapterConfiguration,
        tensors: [String: PHMAdapterContainer.SavedTensor]
    ) {
        self.configuration = configuration
        self.tensors = tensors
    }

    public init(configuration: VeRAAdapterConfiguration, parameters: ModuleParameters) {
        let flat = parameters.flattened()
        eval(flat.map(\.1))
        self.configuration = configuration
        self.tensors = Dictionary(uniqueKeysWithValues: flat.map { ($0.0, PHMAdapterContainer.SavedTensor($0.1)) })
    }

    public static func from(directory: URL) throws -> VeRAAdapterContainer {
        let data = try Data(contentsOf: directory.appending(component: "adapter_config.json"))
        let config = try JSONDecoder().decode(VeRAAdapterConfiguration.self, from: data)
        guard config.fineTuneType == "vera" else {
            throw ModelAdapterError.unsupportedAdapterType(config.fineTuneType)
        }
        let arrays = try MLX.loadArrays(url: directory.appending(component: "adapters.safetensors"))
        eval(Array(arrays.values))
        return VeRAAdapterContainer(configuration: config, tensors: arrays.mapValues { PHMAdapterContainer.SavedTensor($0) })
    }

    public static func save(configuration: VeRAAdapterConfiguration, model: Module, to directory: URL) throws {
        try withTaskCancellationShield {
            try FileManager.default.createDirectory(
                at: directory,
                withIntermediateDirectories: true,
                attributes: [.posixPermissions: 0o700]
            )
            try JSONEncoder().encode(configuration).write(to: directory.appending(component: "adapter_config.json"))
            let weights = Dictionary(uniqueKeysWithValues: model.trainableParameters().flattened())
            try MLX.save(arrays: weights, url: directory.appending(component: "adapters.safetensors"))
        }
    }

    public func load(into model: any LanguageModel) throws {
        _ = try VeRAApplicator.apply(to: model, config: configuration.veraConfig)
        let expected = Dictionary(uniqueKeysWithValues: model.trainableParameters().flattened().map { ($0.0, $0.1.shape) })
        let actual = tensors.mapValues(\.shape)
        guard expected.allSatisfy({ actual[$0.key] == $0.value }),
              actual.allSatisfy({ expected[$0.key] != nil }) else {
            _ = PHMAdapterApplicator.revert(in: model)
            throw BasaltError.invalidRequestStructure(details: "vera: adapter weights do not match target model shapes")
        }
        do {
            try model.update(parameters: .unflattened(tensors.mapValues { $0.makeArray() }), verify: [.noUnusedKeys, .shapeMismatch])
            eval(model.trainableParameters().flattened().map(\.1))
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

public enum VeRAApplicator {
    @discardableResult
    public static func apply(
        to model: Module,
        config: VeRAConfig
    ) throws(BasaltError) -> VeRAAdapterConfiguration {
        try config.validate(prefix: "vera")
        guard !model.namedModules().contains(where: { $0.1 is LoRALayer }) else {
            throw .invalidRequestStructure(details: "vera: an adapter is already applied; revert it before applying another")
        }
        let blocks = MLXInferenceEngine.loraBlocks(of: model)
        let spec = AdapterSpec(method: .lora(rank: 1), layers: config.layers, targetSuffixes: config.targetSuffixes)
        let targets = try PHMAdapterApplicator.resolveTargets(in: model, spec: spec, targetSuffixes: config.targetSuffixes)
        var maxIn = 1
        var maxOut = 1
        for target in targets {
            let (outDim, inDim) = target.linear.shape
            try config.validate(inputDim: inDim, outputDim: outDim, prefix: "vera (\(target.fullPath))")
            maxIn = max(maxIn, inDim)
            maxOut = max(maxOut, outDim)
        }
        let basis = VeRAMath.makeSharedBasis(maxIn: maxIn, maxOut: maxOut, config: config)
        model.freeze()
        var replacements: [(String, Module)] = []
        replacements.reserveCapacity(targets.count)
        for target in targets {
            let wrapped = try VeRALinear.wrappedModule(
                linear: target.linear,
                config: config,
                sharedA: basis.sharedA,
                sharedB: basis.sharedB
            )
            replacements.append((target.fullPath, wrapped))
        }
        PHMAdapterApplicator.updateLeafModules(in: model, updates: replacements)
        MLXInferenceEngine.settle(model)
        let chosenFirst = config.layers?.min() ?? 0
        let layerCount = blocks.isEmpty ? 1 : max(1, blocks.count - chosenFirst)
        let params = VeRAAdapterConfiguration.Parameters(
            rank: config.rank,
            dInitial: config.dInitial,
            scale: config.scale,
            seed: config.seed,
            layers: config.layers,
            keys: Array(Set(targets.map(\.relativeKey))).sorted()
        )
        return VeRAAdapterConfiguration(numLayers: layerCount, veraParameters: params)
    }
}
