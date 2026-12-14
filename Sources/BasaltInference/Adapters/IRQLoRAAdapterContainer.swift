import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct IRQLoRAAdapterConfiguration: Sendable, Codable, Equatable {
    public struct Parameters: Sendable, Codable, Equatable {
        public var rank: Int
        public var scale: Float
        public var enableIRC: Bool
        public var layers: [Int]?
        public var keys: [String]?

        enum CodingKeys: String, CodingKey {
            case rank, scale, layers, keys
            case enableIRC = "enable_irc"
        }

        public init(rank: Int, scale: Float = 10.0, enableIRC: Bool = true, layers: [Int]? = nil, keys: [String]? = nil) {
            self.rank = rank
            self.scale = scale
            self.enableIRC = enableIRC
            self.layers = layers
            self.keys = keys
        }
    }

    public var fineTuneType: String
    public var numLayers: Int
    public var irQloraParameters: Parameters

    enum CodingKeys: String, CodingKey {
        case fineTuneType = "fine_tune_type"
        case numLayers = "num_layers"
        case irQloraParameters = "ir_qlora_parameters"
    }

    public init(numLayers: Int, irQloraParameters: Parameters) {
        self.fineTuneType = "ir_qlora"
        self.numLayers = numLayers
        self.irQloraParameters = irQloraParameters
    }
}

public enum IRQLoRAApplicator {
    @discardableResult
    public static func apply(
        to model: Module,
        configuration: IRQLoRAAdapterConfiguration
    ) throws(BasaltError) -> [String] {
        let params = configuration.irQloraParameters
        let spec = AdapterSpec(method: .lora(rank: params.rank, scale: params.scale), layers: params.layers, targetSuffixes: params.keys)
        try spec.validate(prefix: "ir_qlora")
        guard !model.namedModules().contains(where: { $0.1 is LoRALayer }) else {
            throw .invalidRequestStructure(details: "ir_qlora: an adapter is already applied; revert it before applying another")
        }
        let targets = try PHMAdapterApplicator.resolveTargets(
            in: model, spec: spec, targetSuffixes: params.keys, includeExtendedQuantized: true
        )
        model.freeze()
        var replacements: [(String, Module)] = []
        for target in targets {
            let wrapped = try IRQLoRALinear.from(
                linear: target.linear, rank: params.rank, scale: params.scale, enableIRC: params.enableIRC
            )
            replacements.append((target.fullPath, wrapped))
        }
        PHMAdapterApplicator.updateLeafModules(in: model, updates: replacements)
        MLXInferenceEngine.settle(model)
        return replacements.map(\.0)
    }
}

public struct IRQLoRAAdapterContainer: ModelAdapter, Sendable, Equatable {
    public let configuration: IRQLoRAAdapterConfiguration
    public let tensors: [String: PHMAdapterContainer.SavedTensor]

    public init(configuration: IRQLoRAAdapterConfiguration, tensors: [String: PHMAdapterContainer.SavedTensor]) {
        self.configuration = configuration
        self.tensors = tensors
    }

    public static func from(directory: URL) throws -> IRQLoRAAdapterContainer {
        let data = try Data(contentsOf: directory.appending(component: "adapter_config.json"))
        let config = try JSONDecoder().decode(IRQLoRAAdapterConfiguration.self, from: data)
        guard config.fineTuneType == "ir_qlora" else {
            throw ModelAdapterError.unsupportedAdapterType(config.fineTuneType)
        }
        let arrays = try MLX.loadArrays(url: directory.appending(component: "adapters.safetensors"))
        eval(Array(arrays.values))
        return IRQLoRAAdapterContainer(configuration: config, tensors: arrays.mapValues { PHMAdapterContainer.SavedTensor($0) })
    }

    public static func save(configuration: IRQLoRAAdapterConfiguration, model: Module, to directory: URL) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        try JSONEncoder().encode(configuration).write(to: directory.appending(component: "adapter_config.json"))
        let weights = Dictionary(uniqueKeysWithValues: model.trainableParameters().flattened())
        try MLX.save(arrays: weights, url: directory.appending(component: "adapters.safetensors"))
    }

    public func load(into model: any LanguageModel) throws {
        _ = try IRQLoRAApplicator.apply(to: model, configuration: configuration)
        let expected = Dictionary(uniqueKeysWithValues: model.trainableParameters().flattened().map { ($0.0, $0.1.shape) })
        let actual = tensors.mapValues(\.shape)
        guard expected.allSatisfy({ actual[$0.key] == $0.value }), actual.allSatisfy({ expected[$0.key] != nil }) else {
            _ = PHMAdapterApplicator.revert(in: model)
            throw BasaltError.invalidRequestStructure(details: "ir_qlora adapter weights do not match target model shapes")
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
