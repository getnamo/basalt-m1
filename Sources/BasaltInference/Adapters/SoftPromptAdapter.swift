import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct SoftPromptAdapterConfiguration: Sendable, Codable, Equatable {
    public var fineTuneType: String
    public var numLayers: Int
    public var hiddenDim: Int
    public var kvHeadsPerLayer: [Int]
    public var headDimsPerLayer: [Int]
    public var softPromptParameters: SoftPromptConfig

    enum CodingKeys: String, CodingKey {
        case fineTuneType = "fine_tune_type"
        case numLayers = "num_layers"
        case hiddenDim = "hidden_dim"
        case kvHeadsPerLayer = "kv_heads_per_layer"
        case headDimsPerLayer = "head_dims_per_layer"
        case softPromptParameters = "soft_prompt_parameters"
    }

    public init(
        fineTuneType: String,
        numLayers: Int,
        hiddenDim: Int,
        kvHeadsPerLayer: [Int],
        headDimsPerLayer: [Int],
        softPromptParameters: SoftPromptConfig
    ) {
        self.fineTuneType = fineTuneType
        self.numLayers = numLayers
        self.hiddenDim = hiddenDim
        self.kvHeadsPerLayer = kvHeadsPerLayer
        self.headDimsPerLayer = headDimsPerLayer
        self.softPromptParameters = softPromptParameters
    }
}

public final class SoftPromptModule: Module {
    public let config: SoftPromptConfig
    @ParameterInfo(key: "soft_prompt") public var latentPrompt: MLXArray
    @ModuleInfo(key: "reparam_fc1") public var reparamFc1: Linear?
    @ModuleInfo(key: "reparam_fc2") public var reparamFc2: Linear?

    public init(hiddenDim: Int, config: SoftPromptConfig) throws(BasaltError) {
        try config.validate(prefix: "soft_prompt")
        guard config.variant == .promptTuning || config.variant == .pTuning else {
            throw .invalidRequestStructure(details: "soft_prompt: SoftPromptModule expects prompt_tuning or p_tuning")
        }
        self.config = config
        let initTensor = MLXRandom.normal([config.length, hiddenDim], dtype: .float32) * config.initStd
        eval(initTensor)
        self._latentPrompt.wrappedValue = initTensor
        if config.variant == .pTuning, let reparamDim = config.reparamHiddenDim {
            self._reparamFc1.wrappedValue = Linear(hiddenDim, reparamDim)
            self._reparamFc2.wrappedValue = Linear(reparamDim, hiddenDim)
        }
        super.init()
        eval(self)
    }

    public func materializedPrompt() -> MLXArray {
        guard let fc1 = reparamFc1, let fc2 = reparamFc2 else {
            return latentPrompt
        }
        return fc2(gelu(fc1(latentPrompt)))
    }

    public func savedMaterializedArrays() -> [String: MLXArray] {
        let prompt = materializedPrompt()
        eval(prompt)
        return ["soft_prompt": prompt]
    }
}

public final class SoftPromptAdapterContainer: ModelAdapter, Sendable {
    public let configuration: SoftPromptAdapterConfiguration
    public let tensors: [String: PHMAdapterContainer.SavedTensor]

    public init(
        configuration: SoftPromptAdapterConfiguration,
        tensors: [String: PHMAdapterContainer.SavedTensor]
    ) {
        self.configuration = configuration
        self.tensors = tensors
    }

    public func load(into model: LanguageModel) throws {
        let graph = try ClassicPEFTCompatibility.validateCoDesignSupport(
            model: model,
            hints: nil,
            methodLabel: configuration.fineTuneType
        )
        _ = try makeServingRuntime(graph: graph)
    }

    public func fuse(with model: LanguageModel) throws {
        throw BasaltError.invalidRequestStructure(
            details: "adapter: soft-prompt method '\(configuration.fineTuneType)' is non-mergeable and cannot be folded into linear weights"
        )
    }

    public func unload(from model: LanguageModel) {
        model.invalidateCompiledTraces()
    }

    package func makeServingRuntime(graph: CoDesignModelGraph) throws -> ClassicPEFTServingRuntime {
        switch configuration.softPromptParameters.variant {
        case .promptTuning, .pTuning:
            guard let prompt = tensors["soft_prompt"]?.makeArray() else {
                throw BasaltError.invalidRequestStructure(details: "soft_prompt: missing materialized 'soft_prompt' tensor")
            }
            guard prompt.ndim == 2,
                  prompt.dim(0) == configuration.softPromptParameters.length,
                  prompt.dim(1) == graph.hiddenDim else {
                throw BasaltError.invalidRequestStructure(
                    details: "soft_prompt: shape \(prompt.shape) does not match [\(configuration.softPromptParameters.length), \(graph.hiddenDim)]"
                )
            }
            return ClassicPEFTServingRuntime(mode: .softPrompt(prompt), graph: graph)
        case .prefixTuning:
            let pairs = try validatedPrefixSlices(graph: graph)
            return ClassicPEFTServingRuntime(mode: .prefixTuning(pairs), graph: graph)
        }
    }

    private func validatedPrefixSlices(graph: CoDesignModelGraph) throws -> [PrefixKVSlice] {
        guard graph.layers.count == configuration.numLayers else {
            throw BasaltError.invalidRequestStructure(
                details: "prefix_tuning: layer count \(configuration.numLayers) does not match model \(graph.layers.count)"
            )
        }
        var pairs: [PrefixKVSlice] = []
        pairs.reserveCapacity(graph.layers.count)
        let len = configuration.softPromptParameters.length
        for idx in graph.layers.indices {
            let layer = graph.layers[idx]
            guard let k = tensors["prefix_layers.\(idx).prefix_k"]?.makeArray(),
                  let v = tensors["prefix_layers.\(idx).prefix_v"]?.makeArray() else {
                throw BasaltError.invalidRequestStructure(details: "prefix_tuning: missing prefix KV tensors at layer \(idx)")
            }
            let expected = [1, layer.kvHeads, len, layer.headDim]
            guard k.shape == expected, v.shape == expected else {
                throw BasaltError.invalidRequestStructure(
                    details: "prefix_tuning: layer \(idx) prefix shapes \(k.shape)/\(v.shape) do not match \(expected)"
                )
            }
            pairs.append(PrefixKVSlice(keys: k, values: v))
        }
        return pairs
    }

    public static func save(
        configuration: SoftPromptAdapterConfiguration,
        module: Module,
        to directory: URL
    ) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let arrays: [String: MLXArray]
        if let promptMod = module as? SoftPromptModule {
            arrays = promptMod.savedMaterializedArrays()
        } else if let prefixMod = module as? PrefixTuningModule {
            arrays = prefixMod.savedMaterializedArrays()
        } else {
            throw BasaltError.invalidRequestStructure(details: "soft_prompt: unexpected module type during save")
        }
        var savedConfig = configuration
        savedConfig.softPromptParameters.reparamHiddenDim = nil
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(savedConfig).write(to: directory.appending(component: "adapter_config.json"), options: .atomic)
        try MLX.save(arrays: arrays, url: directory.appending(component: "adapters.safetensors"))
    }

    public static func from(directory: URL) throws -> SoftPromptAdapterContainer {
        let data = try Data(contentsOf: directory.appending(component: "adapter_config.json"))
        let config = try JSONDecoder().decode(SoftPromptAdapterConfiguration.self, from: data)
        try config.softPromptParameters.validate(prefix: "soft_prompt")
        let raw = try MLX.loadArrays(url: directory.appending(component: "adapters.safetensors"))
        eval(Array(raw.values))
        return SoftPromptAdapterContainer(
            configuration: config,
            tensors: raw.mapValues { PHMAdapterContainer.SavedTensor($0) }
        )
    }
}
