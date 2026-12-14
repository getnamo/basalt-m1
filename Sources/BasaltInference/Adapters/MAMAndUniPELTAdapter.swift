import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct MAMAndUniPELTConfiguration: Sendable, Codable, Equatable {
    public var fineTuneType: String
    public var numLayers: Int
    public var hiddenDim: Int
    public var kvHeadsPerLayer: [Int]
    public var headDimsPerLayer: [Int]
    public var bottleneckParameters: BottleneckAdapterConfig

    enum CodingKeys: String, CodingKey {
        case fineTuneType = "fine_tune_type"
        case numLayers = "num_layers"
        case hiddenDim = "hidden_dim"
        case kvHeadsPerLayer = "kv_heads_per_layer"
        case headDimsPerLayer = "head_dims_per_layer"
        case bottleneckParameters = "bottleneck_parameters"
    }
}

public final class MAMUniPELTLayerModule: Module {
    public let kvHeads: Int
    public let headDim: Int
    public let qOutDim: Int
    public let vOutDim: Int
    public let hiddenDim: Int
    public let config: BottleneckAdapterConfig

    @ParameterInfo(key: "prefix_k") public var prefixK: MLXArray
    @ParameterInfo(key: "prefix_v") public var prefixV: MLXArray
    @ModuleInfo(key: "ffn_down") public var ffnDown: Linear
    @ModuleInfo(key: "ffn_up") public var ffnUp: Linear

    @ParameterInfo(key: "lora_q_a") public var loraQA: MLXArray?
    @ParameterInfo(key: "lora_q_b") public var loraQB: MLXArray?
    @ParameterInfo(key: "lora_v_a") public var loraVA: MLXArray?
    @ParameterInfo(key: "lora_v_b") public var loraVB: MLXArray?
    @ModuleInfo(key: "gate_lora") public var gateLoRA: Linear?
    @ModuleInfo(key: "gate_prefix") public var gatePrefix: Linear?
    @ModuleInfo(key: "gate_adapter") public var gateAdapter: Linear?

    public init(
        hiddenDim: Int,
        kvHeads: Int,
        headDim: Int,
        qOutDim: Int,
        vOutDim: Int,
        config: BottleneckAdapterConfig
    ) {
        self.hiddenDim = hiddenDim
        self.kvHeads = kvHeads
        self.headDim = headDim
        self.qOutDim = qOutDim
        self.vOutDim = vOutDim
        self.config = config
        let pk = MLXRandom.normal([1, kvHeads, config.prefixLength, headDim], dtype: .float32) * 0.02
        let pv = MLXArray.zeros([1, kvHeads, config.prefixLength, headDim], dtype: .float32)
        eval(pk, pv)
        self._prefixK.wrappedValue = pk
        self._prefixV.wrappedValue = pv
        let pair = BottleneckMath.makeProjections(outputDim: hiddenDim, config: config)
        self._ffnDown.wrappedValue = pair.down
        self._ffnUp.wrappedValue = pair.up
        if config.variant == .unipelt {
            let r = config.loraRank
            let scaleA = 1.0 / Float(max(1, r)).squareRoot()
            let qa = MLXRandom.normal([hiddenDim, r], dtype: .float32) * scaleA
            let qb = MLXArray.zeros([r, qOutDim], dtype: .float32)
            let va = MLXRandom.normal([hiddenDim, r], dtype: .float32) * scaleA
            let vb = MLXArray.zeros([r, vOutDim], dtype: .float32)
            eval(qa, qb, va, vb)
            self._loraQA.wrappedValue = qa
            self._loraQB.wrappedValue = qb
            self._loraVA.wrappedValue = va
            self._loraVB.wrappedValue = vb
            self._gateLoRA.wrappedValue = Self.makeGateLinear(hiddenDim: hiddenDim)
            self._gatePrefix.wrappedValue = Self.makeGateLinear(hiddenDim: hiddenDim)
            self._gateAdapter.wrappedValue = Self.makeGateLinear(hiddenDim: hiddenDim)
        }
        super.init()
    }

    private static func makeGateLinear(hiddenDim: Int) -> Linear {
        let w = MLXRandom.normal([1, hiddenDim], dtype: .float32) * 0.01
        let b = MLXArray.zeros([1], dtype: .float32)
        eval(w, b)
        return Linear(weight: w, bias: b)
    }

    public func computeGates(_ hidden: MLXArray) -> (lora: MLXArray?, prefix: MLXArray?, adapter: MLXArray?) {
        let h = hidden.asType(.float32)
        let gL = gateLoRA.map { sigmoid($0(h)) }
        let gP = gatePrefix.map { sigmoid($0(h)) }
        let gA = gateAdapter.map { sigmoid($0(h)) }
        return (gL, gP, gA)
    }
}

public final class MAMUniPELTModule: Module {
    public let config: BottleneckAdapterConfig
    @ModuleInfo(key: "layers") public var layers: [MAMUniPELTLayerModule]

    package init(graph: CoDesignModelGraph, config: BottleneckAdapterConfig) throws(BasaltError) {
        try config.validate(prefix: config.variant.rawValue)
        guard config.variant == .mam || config.variant == .unipelt else {
            throw .invalidRequestStructure(details: "bottleneck: expected mam or unipelt variant")
        }
        self.config = config
        self._layers.wrappedValue = graph.layers.map { layer in
            let qOut = layer.attentionHeads * layer.headDim
            let vOut = layer.kvHeads * layer.headDim
            return MAMUniPELTLayerModule(
                hiddenDim: graph.hiddenDim,
                kvHeads: layer.kvHeads,
                headDim: layer.headDim,
                qOutDim: qOut,
                vOutDim: vOut,
                config: config
            )
        }
        super.init()
    }
}

public final class MAMAndUniPELTContainer: ModelAdapter, Sendable {
    public let configuration: MAMAndUniPELTConfiguration
    public let tensors: [String: PHMAdapterContainer.SavedTensor]

    public init(
        configuration: MAMAndUniPELTConfiguration,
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
        throw BottleneckMath.nonMergeableError(variant: configuration.bottleneckParameters.variant)
    }

    public func unload(from model: LanguageModel) {
        model.invalidateCompiledTraces()
    }

    package func makeServingRuntime(graph: CoDesignModelGraph) throws -> ClassicPEFTServingRuntime {
        let module = try MAMUniPELTModule(graph: graph, config: configuration.bottleneckParameters)
        let moduleKeys = Dictionary(uniqueKeysWithValues: module.trainableParameters().flattened().map { ($0.0, $0.1.shape) })
        var updates: [(String, MLXArray)] = []
        updates.reserveCapacity(moduleKeys.count)
        for (key, shape) in moduleKeys {
            guard let saved = tensors[key]?.makeArray(), saved.shape == shape else {
                throw BasaltError.invalidRequestStructure(
                    details: "\(configuration.fineTuneType): missing or mismatched tensor '\(key)' expected \(shape)"
                )
            }
            updates.append((key, saved))
        }
        module.update(parameters: .unflattened(updates))
        eval(module)
        let mode: ClassicPEFTServingRuntime.Mode = configuration.bottleneckParameters.variant == .mam
            ? .mam(module)
            : .unipelt(module)
        return ClassicPEFTServingRuntime(mode: mode, graph: graph)
    }

    public static func save(
        configuration: MAMAndUniPELTConfiguration,
        module: MAMUniPELTModule,
        to directory: URL
    ) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        var arrays: [String: MLXArray] = [:]
        for (key, value) in module.trainableParameters().flattened() {
            eval(value)
            arrays[key] = value
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(configuration).write(to: directory.appending(component: "adapter_config.json"), options: .atomic)
        try MLX.save(arrays: arrays, url: directory.appending(component: "adapters.safetensors"))
    }

    public static func from(directory: URL) throws -> MAMAndUniPELTContainer {
        let data = try Data(contentsOf: directory.appending(component: "adapter_config.json"))
        let config = try JSONDecoder().decode(MAMAndUniPELTConfiguration.self, from: data)
        try config.bottleneckParameters.validate(prefix: config.fineTuneType)
        let raw = try MLX.loadArrays(url: directory.appending(component: "adapters.safetensors"))
        eval(Array(raw.values))
        return MAMAndUniPELTContainer(
            configuration: config,
            tensors: raw.mapValues { PHMAdapterContainer.SavedTensor($0) }
        )
    }
}
