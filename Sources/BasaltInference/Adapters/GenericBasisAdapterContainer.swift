import Foundation
import MLX
import MLXLMCommon
import MLXNN
import BasaltCore

public enum SavedTensorValue: Sendable, Equatable {
    case float32(shape: [Int], values: [Float])
    case int32(shape: [Int], values: [Int32])

    public init(_ array: MLXArray) {
        eval(array)
        switch array.dtype {
        case .int8, .int16, .int32, .int64, .uint8, .uint16, .uint32, .uint64:
            self = .int32(shape: array.shape, values: array.asType(.int32).asArray(Int32.self))
        default:
            self = .float32(shape: array.shape, values: array.asType(.float32).asArray(Float.self))
        }
    }

    public var shape: [Int] {
        switch self {
        case .float32(let shape, _): shape
        case .int32(let shape, _): shape
        }
    }

    public func makeArray() -> MLXArray {
        switch self {
        case .float32(let shape, let values): MLXArray(values, shape)
        case .int32(let shape, let values): MLXArray(values, shape)
        }
    }
}

public struct GenericBasisAdapterConfiguration: Codable, Sendable, Equatable {
    public struct Parameters: Codable, Sendable, Equatable {
        public let method: AdapterMethod
        public let layers: [Int]?
        public let keys: [String]
        public let targetPaths: [String]

        enum CodingKeys: String, CodingKey {
            case method
            case layers
            case keys
            case targetPaths = "target_paths"
        }

        public init(method: AdapterMethod, layers: [Int]?, keys: [String], targetPaths: [String]) {
            self.method = method
            self.layers = layers
            self.keys = keys
            self.targetPaths = targetPaths
        }
    }

    public let fineTuneType: String
    public let numLayers: Int
    public let basisParameters: Parameters

    enum CodingKeys: String, CodingKey {
        case fineTuneType = "fine_tune_type"
        case numLayers = "num_layers"
        case basisParameters = "basis_parameters"
    }

    public init(numLayers: Int, basisParameters: Parameters) {
        self.fineTuneType = basisParameters.method.fineTuneType
        self.numLayers = numLayers
        self.basisParameters = basisParameters
    }
}

public struct GenericBasisAdapterContainer: ModelAdapter, Sendable, Equatable {
    public static let supportedFineTuneTypes: Set<String> = [
        "fourierft", "hira", "rora", "lrlora", "red", "bitfit", "shira", "waveft", "fishmask", "diff_pruning"
    ]
    public static let sparseCOOFineTuneTypes: Set<String> = ["shira", "fishmask", "diff_pruning"]

    public let configuration: GenericBasisAdapterConfiguration
    public let tensors: [String: SavedTensorValue]

    public init(configuration: GenericBasisAdapterConfiguration, tensors: [String: SavedTensorValue]) {
        self.configuration = configuration
        self.tensors = tensors
    }

    public static func from(directory: URL) throws -> GenericBasisAdapterContainer {
        let data = try Data(contentsOf: directory.appending(component: "adapter_config.json"))
        let config = try JSONDecoder().decode(GenericBasisAdapterConfiguration.self, from: data)
        guard supportedFineTuneTypes.contains(config.fineTuneType) else {
            throw ModelAdapterError.unsupportedAdapterType(config.fineTuneType)
        }
        let arrays = try MLX.loadArrays(url: directory.appending(component: "adapters.safetensors"))
        eval(Array(arrays.values))
        return GenericBasisAdapterContainer(configuration: config, tensors: arrays.mapValues(SavedTensorValue.init))
    }

    public static func save(configuration: GenericBasisAdapterConfiguration, model: Module, to directory: URL) throws {
        try withTaskCancellationShield {
            try FileManager.default.createDirectory(
                at: directory,
                withIntermediateDirectories: true,
                attributes: [.posixPermissions: 0o700]
            )
            try JSONEncoder().encode(configuration).write(to: directory.appending(component: "adapter_config.json"))
            let weights = collectSavedTensors(in: model)
            try MLX.save(arrays: weights, url: directory.appending(component: "adapters.safetensors"))
        }
    }

    private static func collectSavedTensors(in model: Module) -> [String: MLXArray] {
        var weights: [String: MLXArray] = [:]
        for (path, module) in model.namedModules() where !path.isEmpty {
            if let sparse = module as? any SparseCOOExportable {
                let coo = sparse.exportSparseCOO()
                weights["\(path).sparse_rows"] = coo.rows
                weights["\(path).sparse_cols"] = coo.cols
                weights["\(path).sparse_values"] = coo.values
            } else if module is any ParameterEfficientLayer {
                for (leafKey, arr) in module.trainableParameters().flattened() {
                    weights["\(path).\(leafKey)"] = arr
                }
            }
        }
        return weights
    }

    public func load(into model: any LanguageModel) throws {
        if Self.sparseCOOFineTuneTypes.contains(configuration.fineTuneType) {
            try loadSparseCOO(into: model)
            return
        }
        let params = configuration.basisParameters
        let spec = AdapterSpec(method: params.method, layers: params.layers, targetSuffixes: params.keys)
        _ = try PHMAdapterApplicator.applyAlternative(
            to: model,
            spec: spec,
            context: AlternativeApplyContext(
                targetSuffixes: params.keys,
                allowedPaths: params.targetPaths.isEmpty ? nil : Set(params.targetPaths)
            )
        )
        try applyParameterUpdates(to: model)
    }

    private func loadSparseCOO(into model: any LanguageModel) throws {
        let params = configuration.basisParameters
        var precomputed: [String: (rows: MLXArray, cols: MLXArray)] = [:]
        var valueUpdates: [String: MLXArray] = [:]
        for path in params.targetPaths {
            guard let rows = tensors["\(path).sparse_rows"],
                  let cols = tensors["\(path).sparse_cols"],
                  let values = tensors["\(path).sparse_values"],
                  rows.shape == cols.shape, rows.shape == values.shape else {
                throw BasaltError.invalidRequestStructure(details: "sparse adapter missing valid COO tensors for \(path)")
            }
            precomputed[path] = (rows: rows.makeArray(), cols: cols.makeArray())
            valueUpdates["\(path).sparse_values"] = values.makeArray()
        }
        let specMethod = AdapterMethod.sparse(
            SparseWeightConfig(kind: .shira, scale: params.method.scale)
        )
        let spec = AdapterSpec(method: specMethod, layers: params.layers, targetSuffixes: params.keys)
        _ = try PHMAdapterApplicator.applyAlternative(
            to: model,
            spec: spec,
            context: AlternativeApplyContext(
                targetSuffixes: params.keys,
                precomputedSparseMasks: precomputed,
                allowedPaths: params.targetPaths.isEmpty ? nil : Set(params.targetPaths)
            )
        )
        do {
            try model.update(parameters: .unflattened(valueUpdates), verify: [.noUnusedKeys, .shapeMismatch])
            eval(model.trainableParameters().flattened().map(\.1))
        } catch {
            _ = PHMAdapterApplicator.revert(in: model)
            throw error
        }
    }

    private func applyParameterUpdates(to model: any LanguageModel) throws {
        let expected = Dictionary(uniqueKeysWithValues: model.trainableParameters().flattened().map { ($0.0, $0.1.shape) })
        let actual = tensors.mapValues(\.shape)
        guard expected.allSatisfy({ actual[$0.key] == $0.value }),
              actual.allSatisfy({ expected[$0.key] != nil }) else {
            _ = PHMAdapterApplicator.revert(in: model)
            throw BasaltError.invalidRequestStructure(details: "\(configuration.fineTuneType) adapter weights do not match target model shapes")
        }
        do {
            let arrays = tensors.mapValues { $0.makeArray() }
            try model.update(parameters: .unflattened(arrays), verify: [.noUnusedKeys, .shapeMismatch])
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
