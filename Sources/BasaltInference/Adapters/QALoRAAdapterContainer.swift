import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct QALoRAAdapterConfiguration: Sendable, Codable, Equatable {
    public struct Parameters: Sendable, Codable, Equatable {
        public var rank: Int
        public var groupSize: Int
        public var scale: Float
        public var layers: [Int]?
        public var keys: [String]?

        enum CodingKeys: String, CodingKey {
            case rank, scale, layers, keys
            case groupSize = "group_size"
        }

        public init(rank: Int, groupSize: Int = 64, scale: Float = 10.0, layers: [Int]? = nil, keys: [String]? = nil) {
            self.rank = rank
            self.groupSize = groupSize
            self.scale = scale
            self.layers = layers
            self.keys = keys
        }
    }

    public var fineTuneType: String
    public var numLayers: Int
    public var qaloraParameters: Parameters

    enum CodingKeys: String, CodingKey {
        case fineTuneType = "fine_tune_type"
        case numLayers = "num_layers"
        case qaloraParameters = "qalora_parameters"
    }

    public init(numLayers: Int, qaloraParameters: Parameters) {
        self.fineTuneType = "qalora"
        self.numLayers = numLayers
        self.qaloraParameters = qaloraParameters
    }

    public var spec: AdapterSpec {
        AdapterSpec(
            method: .qalora(rank: qaloraParameters.rank, groupSize: qaloraParameters.groupSize, scale: qaloraParameters.scale),
            layers: qaloraParameters.layers,
            targetSuffixes: qaloraParameters.keys
        )
    }
}

public struct QALoRAAdapterContainer: ModelAdapter, Sendable, Equatable {
    public let configuration: QALoRAAdapterConfiguration
    public let tensors: [String: PHMAdapterContainer.SavedTensor]

    public init(configuration: QALoRAAdapterConfiguration, tensors: [String: PHMAdapterContainer.SavedTensor]) {
        self.configuration = configuration
        self.tensors = tensors
    }

    public static func from(directory: URL) throws -> QALoRAAdapterContainer {
        let data = try Data(contentsOf: directory.appending(component: "adapter_config.json"))
        let config = try JSONDecoder().decode(QALoRAAdapterConfiguration.self, from: data)
        guard config.fineTuneType == "qalora" else {
            throw ModelAdapterError.unsupportedAdapterType(config.fineTuneType)
        }
        let arrays = try MLX.loadArrays(url: directory.appending(component: "adapters.safetensors"))
        eval(Array(arrays.values))
        return QALoRAAdapterContainer(configuration: config, tensors: arrays.mapValues { PHMAdapterContainer.SavedTensor($0) })
    }

    public static func save(configuration: QALoRAAdapterConfiguration, model: Module, to directory: URL) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        try JSONEncoder().encode(configuration).write(to: directory.appending(component: "adapter_config.json"))
        let weights = Dictionary(uniqueKeysWithValues: model.trainableParameters().flattened())
        try MLX.save(arrays: weights, url: directory.appending(component: "adapters.safetensors"))
    }

    public func load(into model: any LanguageModel) throws {
        _ = try PHMAdapterApplicator.apply(
            to: model, spec: configuration.spec, targetSuffixes: configuration.qaloraParameters.keys
        )
        let expected = Dictionary(uniqueKeysWithValues: model.trainableParameters().flattened().map { ($0.0, $0.1.shape) })
        let actual = tensors.mapValues(\.shape)
        guard expected.allSatisfy({ actual[$0.key] == $0.value }), actual.allSatisfy({ expected[$0.key] != nil }) else {
            _ = PHMAdapterApplicator.revert(in: model)
            throw BasaltError.invalidRequestStructure(details: "qalora adapter weights do not match target model shapes")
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
