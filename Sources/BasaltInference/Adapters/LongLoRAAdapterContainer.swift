import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Synchronization

public final class LongLoRAAdapterContainer: ModelAdapter, Sendable {
    public static let extraWeightsFile = "longlora_extra.safetensors"

    public let configuration: LoRAConfiguration
    public let loraTensors: [String: MaterializedArray]
    public let extraTensors: [String: MaterializedArray]
    private let savedByModel = Mutex<[UInt: [SavedBaseTensor]]>([:])

    public init(
        configuration: LoRAConfiguration,
        loraTensors: [String: MaterializedArray],
        extraTensors: [String: MaterializedArray]
    ) {
        self.configuration = configuration
        self.loraTensors = loraTensors
        self.extraTensors = extraTensors
    }

    public static func isLongLoRADirectory(_ directory: URL) -> Bool {
        let fm = FileManager.default
        return fm.fileExists(atPath: directory.appending(component: "adapter_config.json").path)
            && fm.fileExists(atPath: directory.appending(component: "adapters.safetensors").path)
            && fm.fileExists(atPath: directory.appending(component: extraWeightsFile).path)
    }

    public static func from(directory: URL) throws -> LongLoRAAdapterContainer {
        let configData = try Data(contentsOf: directory.appending(component: "adapter_config.json"))
        let configuration = try JSONDecoder().decode(LoRAConfiguration.self, from: configData)
        let loraRaw = try MLX.loadArrays(url: directory.appending(component: "adapters.safetensors"))
        let extraRaw = try MLX.loadArrays(url: directory.appending(component: extraWeightsFile))
        guard !extraRaw.isEmpty else {
            throw BasaltError.invalidRequestStructure(details: "longlora: \(extraWeightsFile) in \(directory.path) is empty")
        }
        eval(Array(loraRaw.values) + Array(extraRaw.values))
        let lora = loraRaw.mapValues { MLX.materialize(contiguous($0)) }
        let extra = extraRaw.mapValues { MLX.materialize(contiguous($0)) }
        return LongLoRAAdapterContainer(configuration: configuration, loraTensors: lora, extraTensors: extra)
    }

    public func makeLoRAContainer() -> LoRAContainer {
        let arrays = loraTensors.mapValues { $0.reshaped($0.shape) }
        return LoRAContainer(configuration: configuration, parameters: .unflattened(arrays))
    }

    public func load(into model: any LanguageModel) throws {
        let key = UInt(bitPattern: ObjectIdentifier(model))
        let alreadyLoaded = savedByModel.withLock { $0[key] != nil }
        guard !alreadyLoaded else {
            throw BasaltError.invalidRequestStructure(details: "longlora adapter is already loaded on this model; unload it first")
        }
        let saved = try validateAndSnapshotExtras(in: model)
        let base = makeLoRAContainer()
        try base.load(into: model)
        do {
            try applyExtraTensors(to: model)
        } catch {
            base.unload(from: model)
            try? MLXInferenceEngine.restoreBaseTensors(saved, in: model)
            throw error
        }
        savedByModel.withLock { $0[key] = saved }
    }

    public func fuse(with model: any LanguageModel) throws {
        let key = UInt(bitPattern: ObjectIdentifier(model))
        let base = makeLoRAContainer()
        try base.fuse(with: model)
        try applyExtraTensors(to: model)
        _ = savedByModel.withLock { $0.removeValue(forKey: key) }
    }

    public func unload(from model: any LanguageModel) {
        let key = UInt(bitPattern: ObjectIdentifier(model))
        let saved = savedByModel.withLock { $0.removeValue(forKey: key) } ?? []
        makeLoRAContainer().unload(from: model)
        try? MLXInferenceEngine.restoreBaseTensors(saved, in: model)
        model.invalidateCompiledTraces()
    }

    private func validateAndSnapshotExtras(in model: any LanguageModel) throws -> [SavedBaseTensor] {
        let params = Dictionary(model.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        let modules = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        for (name, extra) in extraTensors {
            guard let target = params[name] else {
                throw BasaltError.invalidRequestStructure(details: "longlora: model has no parameter '\(name)' for extra weight")
            }
            guard target.shape == extra.shape else {
                throw BasaltError.invalidRequestStructure(details: "longlora: extra weight '\(name)' shape \(extra.shape) does not fit model \(target.shape)")
            }
            let owner = name.split(separator: ".").dropLast().joined(separator: ".")
            guard target.dtype.isFloatingPoint, !(modules[owner] is Quantized) else {
                throw BasaltError.invalidRequestStructure(details: "longlora: extra weight '\(name)' targets quantized or non-floating layer")
            }
        }
        let saved = MLXInferenceEngine.snapshotBaseTensors(keys: extraTensors.keys.sorted(), in: model)
        guard saved.count == extraTensors.count else {
            throw BasaltError.invalidRequestStructure(details: "longlora: failed to snapshot base tensors for restore")
        }
        return saved
    }

    private func applyExtraTensors(to model: any LanguageModel) throws {
        let params = Dictionary(model.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        var updates: [(String, MLXArray)] = []
        updates.reserveCapacity(extraTensors.count)
        for (name, extra) in extraTensors {
            guard let target = params[name] else { continue }
            updates.append((name, extra.asType(target.dtype)))
        }
        let arrays = updates.map(\.1)
        eval(arrays)
        try model.update(parameters: ModuleParameters.unflattened(updates), verify: .noUnusedKeys)
        model.invalidateCompiledTraces()
    }
}
