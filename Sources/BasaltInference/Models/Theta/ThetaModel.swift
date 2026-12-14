import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

public final class ThetaModel: Module, LLMModel, KVCacheDimensionProvider {
    public static let modelType = ThetaConfiguration.modelType
    public static let supportedModelTypes = ThetaConfiguration.supportedModelTypes

    public let configuration: ThetaConfiguration
    public let vocabularySize: Int
    public let kvHeads: [Int]

    @ModuleInfo(key: "autoencoder") public var autoencoder: ThetaAutoEncoder

    public init(_ configuration: ThetaConfiguration) {
        self.configuration = configuration
        self.vocabularySize = configuration.inputDim
        self.kvHeads = Array(repeating: configuration.numAttentionHeads, count: configuration.numLayers)
        self._autoencoder.wrappedValue = ThetaAutoEncoder(configuration)
        super.init()
        train(false)
    }

    public convenience init(configurationData data: Data) throws {
        let decoded = try JSONDecoder.json5().decode(ThetaConfiguration.self, from: data).validated()
        self.init(decoded)
    }

    public var loraLayers: [Module] {
        autoencoder.encoder.transformer.transformer + autoencoder.decoder.transformer.transformer
    }

    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        []
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        if inputs.ndim == 3, inputs.dim(-1) == configuration.inputDim, inputs.dtype.isFloatingPoint {
            let batch = inputs.dim(0)
            let seqLen = inputs.dim(1)
            let positions = defaultPositions(batch: batch, seqLen: seqLen)
            let lape = MLXArray.zeros([batch, seqLen, configuration.signalDims.lape], dtype: inputs.dtype)
            return autoencoder(tokens: inputs, positions: positions, lape: lape, description: nil)
        }
        let ids = inputs.ndim == 1 ? inputs.expandedDimensions(axis: 0) : inputs
        let batch = ids.dim(0)
        let seqLen = ids.dim(1)
        let tokens = MLXArray.zeros([batch, seqLen, configuration.inputDim], dtype: autoencoder.encoder.outputLayer.weight.dtype)
        let positions = defaultPositions(batch: batch, seqLen: seqLen)
        let lape = MLXArray.zeros([batch, seqLen, configuration.signalDims.lape], dtype: tokens.dtype)
        return autoencoder(tokens: tokens, positions: positions, lape: lape, description: nil)
    }

    public func encode(tokens: MLXArray, positions: MLXArray, lape: MLXArray) -> MLXArray {
        autoencoder.encode(tokens: tokens, positions: positions, lape: lape)
    }

    public func decode(
        latents: MLXArray,
        positions: MLXArray,
        lape: MLXArray,
        description: MLXArray? = nil
    ) -> MLXArray {
        autoencoder.decode(latents: latents, positions: positions, lape: lape, description: description)
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let expected = Dictionary(parameters().flattened(), uniquingKeysWith: { first, _ in first })
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for (rawKey, value) in weights {
            let key = rawKey.hasPrefix("autoencoder.") ? rawKey : "autoencoder.\(rawKey)"
            guard expected[key] != nil else { continue }
            out[key] = value
        }
        return out
    }

    public static func registerAliases() async {
        for type in supportedModelTypes {
            await LLMTypeRegistry.shared.registerModelType(type) { data in
                try ThetaModel(configurationData: data)
            }
        }
    }

    private func defaultPositions(batch: Int, seqLen: Int) -> MLXArray {
        var rows: [Int32] = []
        rows.reserveCapacity(seqLen * 3)
        for idx in 0 ..< seqLen {
            rows.append(0)
            rows.append(Int32(idx))
            rows.append(0)
        }
        let base = MLXArray(rows, [1, seqLen, 3])
        return batch > 1 ? repeated(base, count: batch, axis: 0) : base
    }
}
