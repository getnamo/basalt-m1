import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Synchronization

public struct FullRankAdapterConfig: Sendable, Codable, Equatable {
    public var fineTuneType: String
    public var optimizer: String
    public var rank: Int
    public var scale: Float
    public var stateBits: Int
    public var projectorBits: Int
    public var trainableParamCount: Int
    public var layers: [Int]

    enum CodingKeys: String, CodingKey {
        case fineTuneType = "fine_tune_type"
        case optimizer
        case rank = "galore_rank"
        case scale = "galore_scale"
        case stateBits = "state_bits"
        case projectorBits = "projector_bits"
        case trainableParamCount = "trainable_param_count"
        case layers
    }

    public init(
        optimizer: String,
        config: GaLoreConfig,
        trainableParamCount: Int,
        layers: [Int]
    ) {
        self.fineTuneType = "full_rank"
        self.optimizer = optimizer
        self.rank = config.rank
        self.scale = config.scale
        self.stateBits = config.stateBits
        self.projectorBits = config.projectorBits
        self.trainableParamCount = trainableParamCount
        self.layers = layers
    }
}

public final class FullRankDeltaAdapterContainer: ModelAdapter, Sendable {
    public static let deltasFile = "full_rank_deltas.safetensors"
    public static let configFile = "adapter_config.json"

    public let configuration: FullRankAdapterConfig
    public let deltas: [String: MaterializedArray]
    private let savedByModel = Mutex<[UInt: [SavedBaseTensor]]>([:])

    public init(configuration: FullRankAdapterConfig, deltas: [String: MaterializedArray]) {
        self.configuration = configuration
        self.deltas = deltas
    }

    public static func isFullRankDirectory(_ directory: URL) -> Bool {
        let fm = FileManager.default
        return fm.fileExists(atPath: directory.appending(component: configFile).path)
            && fm.fileExists(atPath: directory.appending(component: deltasFile).path)
            && MLXInferenceEngine.probeFineTuneType(directory) == "full_rank"
    }

    public static func from(directory: URL) throws -> FullRankDeltaAdapterContainer {
        let configData = try Data(contentsOf: directory.appending(component: configFile))
        let configuration = try JSONDecoder().decode(FullRankAdapterConfig.self, from: configData)
        guard configuration.fineTuneType == "full_rank" else {
            throw BasaltError.invalidRequestStructure(details: "full_rank: adapter_config.json fine_tune_type must be 'full_rank'")
        }
        let raw = try MLX.loadArrays(url: directory.appending(component: deltasFile))
        guard !raw.isEmpty else {
            throw BasaltError.invalidRequestStructure(details: "full_rank: \(deltasFile) in \(directory.path) is empty")
        }
        eval(Array(raw.values))
        let materialized = raw.mapValues { MLX.materialize(contiguous($0)) }
        return FullRankDeltaAdapterContainer(configuration: configuration, deltas: materialized)
    }

    public func load(into model: any LanguageModel) throws {
        let key = UInt(bitPattern: ObjectIdentifier(model))
        let alreadyLoaded = savedByModel.withLock { $0[key] != nil }
        guard !alreadyLoaded else {
            throw BasaltError.invalidRequestStructure(details: "full_rank adapter is already loaded on this model; unload it first")
        }
        let saved = try validateAndSnapshot(in: model)
        do {
            try applyDeltas(to: model)
        } catch {
            try? MLXInferenceEngine.restoreBaseTensors(saved, in: model)
            throw error
        }
        savedByModel.withLock { $0[key] = saved }
    }

    public func fuse(with model: any LanguageModel) throws {
        let key = UInt(bitPattern: ObjectIdentifier(model))
        let alreadyLoaded = savedByModel.withLock { $0.removeValue(forKey: key) != nil }
        guard !alreadyLoaded else { return }
        _ = try validateAndSnapshot(in: model)
        try applyDeltas(to: model)
    }

    public func unload(from model: any LanguageModel) {
        let key = UInt(bitPattern: ObjectIdentifier(model))
        let saved = savedByModel.withLock { $0.removeValue(forKey: key) } ?? []
        try? MLXInferenceEngine.restoreBaseTensors(saved, in: model)
        model.invalidateCompiledTraces()
    }

    private func validateAndSnapshot(in model: any LanguageModel) throws -> [SavedBaseTensor] {
        let params = Dictionary(model.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        let modules = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        for (name, delta) in deltas {
            guard let target = params[name] else {
                throw BasaltError.invalidRequestStructure(details: "full_rank: model has no parameter '\(name)'")
            }
            guard target.shape == delta.shape else {
                throw BasaltError.invalidRequestStructure(details: "full_rank: delta '\(name)' shape \(delta.shape) does not match \(target.shape)")
            }
            let owner = name.split(separator: ".").dropLast().joined(separator: ".")
            let isQuantized = modules[owner].map(FullRankTrainer.isQuantizedModule) ?? false
            guard target.dtype.isFloatingPoint, !isQuantized else {
                throw BasaltError.invalidRequestStructure(details: "full_rank: delta '\(name)' targets quantized or non-floating weight")
            }
        }
        let saved = MLXInferenceEngine.snapshotBaseTensors(keys: deltas.keys.sorted(), in: model)
        guard saved.count == deltas.count else {
            throw BasaltError.invalidRequestStructure(details: "full_rank: failed to snapshot base tensors for restore")
        }
        return saved
    }

    private func applyDeltas(to model: any LanguageModel) throws {
        let params = Dictionary(model.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        var updates: [(String, MLXArray)] = []
        updates.reserveCapacity(deltas.count)
        for (name, delta) in deltas {
            guard let base = params[name] else { continue }
            let merged = (base.asType(.float32) + delta.reshaped(delta.shape).asType(.float32)).asType(base.dtype)
            updates.append((name, merged))
        }
        eval(updates.map(\.1))
        try model.update(parameters: ModuleParameters.unflattened(updates), verify: .noUnusedKeys)
        model.invalidateCompiledTraces()
    }
}
