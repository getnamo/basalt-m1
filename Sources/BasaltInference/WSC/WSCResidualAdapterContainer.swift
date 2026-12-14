import Foundation
import MLX
import MLXNN
import MLXLMCommon
import BasaltCore
import BasaltWSC

public struct WSCResidualAdapterConfiguration: Sendable, Codable, Equatable {
    public static let expectedFineTuneType = "wsc_residual"

    public var fineTuneType: String
    public var hiddenSize: Int
    public var bottleneckDim: Int
    public var topK: Int
    public var n0: Float
    public var embedPath: String
    public var bwstTokenizerSHA256Hex: String?
    public var tableDropout: Float
    public var replayFraction: Float

    enum CodingKeys: String, CodingKey {
        case fineTuneType = "fine_tune_type"
        case hiddenSize = "hidden_size"
        case bottleneckDim = "bottleneck_dim"
        case topK = "top_k"
        case n0
        case embedPath = "embed_path"
        case bwstTokenizerSHA256Hex = "bwst_tokenizer_sha256"
        case tableDropout = "table_dropout"
        case replayFraction = "replay_fraction"
    }

    public init(
        hiddenSize: Int,
        config: WSCResidualConfig,
        embedPath: String,
        bwstTokenizerSHA256Hex: String? = nil
    ) {
        self.fineTuneType = Self.expectedFineTuneType
        self.hiddenSize = hiddenSize
        self.bottleneckDim = config.bottleneckDim
        self.topK = config.topK
        self.n0 = config.n0
        self.embedPath = embedPath
        self.bwstTokenizerSHA256Hex = bwstTokenizerSHA256Hex
        self.tableDropout = config.tableDropout
        self.replayFraction = config.replayFraction
    }

    public var residualConfig: WSCResidualConfig {
        WSCResidualConfig(
            bottleneckDim: bottleneckDim,
            tableDropout: tableDropout,
            replayFraction: replayFraction,
            n0: n0,
            topK: topK
        )
    }

    public func validate() throws(BasaltError) {
        guard fineTuneType == Self.expectedFineTuneType else {
            throw .invalidRequestStructure(
                details: "wsc_residual: unexpected fine_tune_type '\(fineTuneType)'"
            )
        }
        guard hiddenSize > 0, !embedPath.isEmpty else {
            throw .invalidRequestStructure(
                details: "wsc_residual: adapter_config.json requires positive hidden_size and non-empty embed_path"
            )
        }
        try residualConfig.validate(prefix: "wsc_residual")
    }
}

public final class WSCResidualAdapterContainer: ModelAdapter, Sendable {
    public let configuration: WSCResidualAdapterConfiguration
    let tensors: [String: PHMAdapterContainer.SavedTensor]

    init(
        configuration: WSCResidualAdapterConfiguration,
        tensors: [String: PHMAdapterContainer.SavedTensor]
    ) {
        self.configuration = configuration
        self.tensors = tensors
    }

    public func load(into model: LanguageModel) throws {
        let appliedPath = try WSCResidualApplicator.apply(
            to: model,
            config: configuration.residualConfig
        )
        do {
            let updates = try mappedUpdates(targetPath: appliedPath, in: model)
            try model.update(parameters: .unflattened(updates), verify: [.noUnusedKeys, .shapeMismatch])
            eval(model)
            MLXInferenceEngine.settle(model)
        } catch {
            unload(from: model)
            throw error
        }
    }

    public func fuse(with model: LanguageModel) throws {
        throw BasaltError.invalidRequestStructure(
            details: "wsc_residual: Mode B residual adapter depends on live .bwst lookups and cannot be permanently fused into static weights"
        )
    }

    public func unload(from model: LanguageModel) {
        _ = WSCResidualApplicator.revert(in: model)
        model.invalidateCompiledTraces()
    }

    public static func save(
        configuration: WSCResidualAdapterConfiguration,
        model: Module,
        to directory: URL
    ) throws {
        try configuration.validate()
        let arrays = try collectSavedArrays(from: model)
        let permissions: [FileAttributeKey: Any] = [.posixPermissions: 0o700]
        try FileManager.default.createDirectory(
            at: directory,
            withIntermediateDirectories: true,
            attributes: permissions
        )
        try FileManager.default.setAttributes(permissions, ofItemAtPath: directory.path)
        let configURL = directory.appending(component: "adapter_config.json")
        let weightsURL = directory.appending(component: "adapters.safetensors")
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(configuration).write(to: configURL, options: .atomic)
        try MLX.save(arrays: arrays, url: weightsURL)
        let filePermissions: [FileAttributeKey: Any] = [.posixPermissions: 0o600]
        try FileManager.default.setAttributes(filePermissions, ofItemAtPath: configURL.path)
        try FileManager.default.setAttributes(filePermissions, ofItemAtPath: weightsURL.path)
    }

    public static func from(directory: URL) throws -> WSCResidualAdapterContainer {
        let configURL = directory.appending(component: "adapter_config.json")
        let weightsURL = directory.appending(component: "adapters.safetensors")
        let data = try Data(contentsOf: configURL)
        let config = try JSONDecoder().decode(WSCResidualAdapterConfiguration.self, from: data)
        try config.validate()
        let raw = try MLX.loadArrays(url: weightsURL)
        eval(Array(raw.values))
        try validateLoadedArrays(raw, configuration: config)
        return WSCResidualAdapterContainer(
            configuration: config,
            tensors: raw.mapValues { PHMAdapterContainer.SavedTensor($0) }
        )
    }

    private func mappedUpdates(targetPath: String, in model: LanguageModel) throws -> [(String, MLXArray)] {
        guard let embed = model.namedModules().first(where: { $0.0 == targetPath })?.1 as? any WSCResidualLayer else {
            throw BasaltError.invalidRequestStructure(
                details: "wsc_residual: target embedding '\(targetPath)' was not attached"
            )
        }
        guard embed.adapter.hiddenSize == configuration.hiddenSize else {
            throw BasaltError.invalidRequestStructure(
                details: "wsc_residual: adapter hidden_size=\(configuration.hiddenSize) mismatches model hidden_size=\(embed.adapter.hiddenSize)"
            )
        }
        let specs = Self.expectedTensorSpecs(configuration: configuration)
        var updates: [(String, MLXArray)] = []
        updates.reserveCapacity(specs.count)
        for (suffix, shape) in specs {
            let savedKey = "\(configuration.embedPath).\(suffix)"
            guard let tensor = tensors[savedKey]?.makeArray(), tensor.shape == shape else {
                throw BasaltError.invalidRequestStructure(
                    details: "wsc_residual: missing or mismatched tensor '\(savedKey)'"
                )
            }
            updates.append(("\(targetPath).\(suffix)", tensor))
        }
        return updates
    }

    private static func collectSavedArrays(from model: Module) throws -> [String: MLXArray] {
        var arrays: [String: MLXArray] = [:]
        for (path, module) in model.namedModules() {
            guard let layer = module as? any WSCResidualLayer else { continue }
            for (key, value) in layer.adapter.parameters().flattened() {
                eval(value)
                guard isFinite(value).all().item(Bool.self) else {
                    throw BasaltError.nonFiniteLogits
                }
                arrays["\(path).adapter.\(key)"] = value
            }
        }
        guard !arrays.isEmpty else {
            throw BasaltError.invalidRequestStructure(
                details: "wsc_residual: no active WSCResidualLayer found in model when saving"
            )
        }
        return arrays
    }

    private static func validateLoadedArrays(
        _ raw: [String: MLXArray],
        configuration: WSCResidualAdapterConfiguration
    ) throws {
        let specs = expectedTensorSpecs(configuration: configuration)
        let expectedKeys = Set(specs.map { "\(configuration.embedPath).\($0.key)" })
        guard Set(raw.keys) == expectedKeys else {
            throw BasaltError.invalidRequestStructure(
                details: "wsc_residual: safetensors keys do not match adapter_config.json embed_path '\(configuration.embedPath)'"
            )
        }
        for (suffix, shape) in specs {
            let fullKey = "\(configuration.embedPath).\(suffix)"
            guard let arr = raw[fullKey], arr.shape == shape, isFinite(arr).all().item(Bool.self) else {
                throw BasaltError.invalidRequestStructure(
                    details: "wsc_residual: invalid or non-finite tensor '\(fullKey)', expected shape \(shape)"
                )
            }
        }
    }

    private static func expectedTensorSpecs(
        configuration: WSCResidualAdapterConfiguration
    ) -> [(key: String, shape: [Int])] {
        let d = configuration.hiddenSize
        let r = configuration.bottleneckDim
        return [
            ("adapter.gate", [1]),
            ("adapter.down_proj.weight", [r, d + 4]),
            ("adapter.down_proj.bias", [r]),
            ("adapter.up_proj.weight", [d, r]),
            ("adapter.up_proj.bias", [d]),
        ]
    }
}

package enum WSCResidualApplicator {
    private static let ignoredPathTokens: [String] = [
        "embed_tokens_per_layer",
        "vision",
        "visual",
        "audio",
        "speech",
        "mtp",
        "draft",
        "multimodal",
        "projector",
        "lm_head",
        "classifier",
    ]
    private static let preferredSuffixes: [String] = [
        "embed_tokens",
        "tok_embeddings",
        "word_embeddings",
        "wte",
        "embed_in",
        "word_embedding",
        "embeddings",
    ]

    @discardableResult
    package static func apply(
        to model: Module,
        config: WSCResidualConfig,
        seed: UInt64? = nil
    ) throws(BasaltError) -> String {
        try config.validate(prefix: "wsc_residual")
        try WSCModeBQuantizerSupport.validate(model: model)
        let (path, embed) = try findPrimaryEmbedding(in: model)
        guard !(embed is any WSCResidualLayer) else {
            throw .invalidRequestStructure(details: "wsc_residual: adapter already applied at '\(path)'")
        }
        let wrapped: Module
        if let quantized = embed as? QuantizedEmbedding {
            wrapped = try QuantizedWSCResidualEmbedding(base: quantized, config: config, seed: seed)
        } else {
            wrapped = try WSCResidualEmbedding(base: embed, config: config, seed: seed)
        }
        model.freeze()
        PHMAdapterApplicator.updateLeafModules(in: model, updates: [(path, wrapped)])
        MLXInferenceEngine.settle(model)
        return path
    }

    @discardableResult
    package static func revert(in model: Module) -> [String] {
        let updates: [(String, Module)] = model.namedModules().compactMap { path, module in
            guard !path.isEmpty, let layer = module as? any WSCResidualLayer else { return nil }
            return (path, layer.reverted())
        }
        PHMAdapterApplicator.updateLeafModules(in: model, updates: updates)
        model.unfreeze()
        MLXInferenceEngine.settle(model)
        return updates.map(\.0)
    }

    package static func activeLayer(in model: Module) -> (path: String, layer: any WSCResidualLayer)? {
        for (path, module) in model.namedModules() {
            if let layer = module as? any WSCResidualLayer {
                return (path, layer)
            }
        }
        return nil
    }

    package static func findPrimaryEmbedding(in model: Module) throws(BasaltError) -> (String, Embedding) {
        let candidates = model.namedModules().compactMap { path, module -> (String, Embedding)? in
            guard !path.isEmpty, let embed = module as? Embedding else { return nil }
            let lower = path.lowercased()
            if ignoredPathTokens.contains(where: { lower.contains($0) }) { return nil }
            return (path, embed)
        }
        for suffix in preferredSuffixes {
            let matches = candidates.filter { $0.0 == suffix || $0.0.hasSuffix(".\(suffix)") }
            if let first = matches.first, matches.count == 1 {
                return first
            }
        }
        if candidates.count == 1, let single = candidates.first {
            return single
        }
        throw .invalidRequestStructure(
            details: "wsc_residual: could not uniquely locate primary text Embedding layer"
        )
    }
}
