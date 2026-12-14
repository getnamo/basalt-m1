import Foundation
import BasaltCore

public struct MimiArchitectureConfig: Sendable, Codable, Equatable {
    public var numSemanticCodebooks: Int
    public var codebookDim: Int
    public var nFilters: Int
    public var compress: Int
    public var residualLayers: Int
    public var kernelSize: Int
    public var residualKernelSize: Int
    public var lastKernelSize: Int
    public var downsampleFactor: Int
    public var transformerLayers: Int
    public var transformerHeads: Int
    public var transformerMLPDim: Int
    public var transformerContext: Int
    public var ropeTheta: Float
    public var layerScaleInit: Float
    public var useConvBias: Bool

    public init(
        numSemanticCodebooks: Int = 1,
        codebookDim: Int = 0,
        nFilters: Int = 16,
        compress: Int = 2,
        residualLayers: Int = 1
    ) {
        self.numSemanticCodebooks = max(0, numSemanticCodebooks)
        self.codebookDim = max(0, codebookDim)
        self.nFilters = max(4, nFilters)
        self.compress = max(1, compress)
        self.residualLayers = max(0, residualLayers)
        self.kernelSize = 7
        self.residualKernelSize = 3
        self.lastKernelSize = 3
        self.downsampleFactor = 1
        self.transformerLayers = 0
        self.transformerHeads = 4
        self.transformerMLPDim = 0
        self.transformerContext = 250
        self.ropeTheta = 10_000.0
        self.layerScaleInit = 0.01
        self.useConvBias = true
    }

    public static var moshi: MimiArchitectureConfig {
        var cfg = MimiArchitectureConfig(
            numSemanticCodebooks: 1,
            codebookDim: 256,
            nFilters: 64,
            compress: 2,
            residualLayers: 1
        )
        cfg.downsampleFactor = 2
        cfg.transformerLayers = 8
        cfg.transformerHeads = 8
        cfg.transformerMLPDim = 2_048
        cfg.transformerContext = 250
        return cfg
    }

    public static var tinyReal: MimiArchitectureConfig {
        var cfg = MimiArchitectureConfig(
            numSemanticCodebooks: 1,
            codebookDim: 16,
            nFilters: 8,
            compress: 2,
            residualLayers: 1
        )
        cfg.downsampleFactor = 2
        cfg.transformerLayers = 2
        cfg.transformerHeads = 4
        cfg.transformerMLPDim = 64
        cfg.transformerContext = 64
        return cfg
    }
}

public struct MimiCodecConfig: Sendable, Codable, Equatable {
    public static let defaultStrides = [8, 6, 5, 4]

    public var sampleRate: Int
    public var strides: [Int]
    public var numCodebooks: Int
    public var codebookSize: Int
    public var latentDim: Int
    public var architecture: MimiArchitectureConfig

    public var resolvedCodebookDim: Int {
        architecture.codebookDim > 0 ? architecture.codebookDim : latentDim
    }

    public var resolvedMLPDim: Int {
        architecture.transformerMLPDim > 0 ? architecture.transformerMLPDim : latentDim * 4
    }

    public var semanticCodebooks: Int {
        min(numCodebooks, max(0, architecture.numSemanticCodebooks))
    }

    public var acousticCodebooks: Int {
        max(0, numCodebooks - semanticCodebooks)
    }

    public var frameSamples: Int {
        max(1, strides.reduce(1, *) * max(1, architecture.downsampleFactor))
    }

    public var frameStrideMs: Double {
        Double(frameSamples) / Double(max(1, sampleRate)) * 1_000.0
    }

    public static var tiny: MimiCodecConfig {
        var cfg = MimiCodecConfig(sampleRate: 24_000, strides: defaultStrides, numCodebooks: 8, codebookSize: 64, latentDim: 32)
        cfg.architecture = MimiArchitectureConfig(numSemanticCodebooks: 1, codebookDim: 32, nFilters: 8, compress: 2, residualLayers: 1)
        return cfg
    }

    public static var tinyReal: MimiCodecConfig {
        var cfg = MimiCodecConfig(sampleRate: 24_000, strides: defaultStrides, numCodebooks: 8, codebookSize: 64, latentDim: 32)
        cfg.architecture = .tinyReal
        return cfg
    }

    public static var moshi: MimiCodecConfig {
        var cfg = MimiCodecConfig(sampleRate: 24_000, strides: defaultStrides, numCodebooks: 8, codebookSize: 2_048, latentDim: 512)
        cfg.architecture = .moshi
        return cfg
    }

    public init(
        sampleRate: Int = SpeechRequest.defaultSampleRate,
        strides: [Int] = Self.defaultStrides,
        numCodebooks: Int = 8,
        codebookSize: Int = 256,
        latentDim: Int = 64
    ) {
        self.sampleRate = max(8_000, sampleRate)
        let validStrides = strides.map { max(2, $0) }
        self.strides = validStrides.isEmpty ? Self.defaultStrides : validStrides
        self.numCodebooks = max(1, numCodebooks)
        self.codebookSize = max(8, codebookSize)
        self.latentDim = max(8, latentDim)
        self.architecture = MimiArchitectureConfig()
    }

    public func validated(path: String = "MimiCodecConfig") throws(BasaltError) -> MimiCodecConfig {
        guard sampleRate >= 8_000, !strides.isEmpty, strides.allSatisfy({ $0 >= 2 }),
              numCodebooks >= 1, codebookSize >= 8, latentDim >= 8,
              architecture.nFilters >= 4, architecture.compress >= 1,
              architecture.downsampleFactor >= 1 else {
            throw .modelConfigurationInvalid(path: path, reason: "mimi: invalid codec dimensions")
        }
        if architecture.transformerLayers > 0 {
            guard architecture.transformerHeads >= 1, latentDim.isMultiple(of: architecture.transformerHeads) else {
                throw .modelConfigurationInvalid(path: path, reason: "mimi: latent_dim must be divisible by transformer_heads")
            }
        }
        return self
    }
}

extension MimiCodecConfig {
    public static func from(directory: URL) throws(BasaltError) -> MimiCodecConfig {
        let configURL = directory.appending(component: "config.json")
        let standaloneURL = directory.appending(component: "mimi_config.json")
        guard FileManager.default.fileExists(atPath: configURL.path) else {
            if FileManager.default.fileExists(atPath: standaloneURL.path) {
                return try parseStandaloneFile(standaloneURL)
            }
            return .moshi
        }
        let (data, root) = try loadJSONObject(at: configURL)
        if root["architecture"] != nil, let direct = try? JSONDecoder().decode(MimiCodecConfig.self, from: data) {
            return try direct.validated(path: configURL.path)
        }
        if let section = (root["mimi_config"] as? [String: Any])
            ?? (root["audio_tokenizer_config"] as? [String: Any])
            ?? (root["codec"] as? [String: Any]) {
            return try parseSection(section, path: configURL.path)
        }
        if isBackboneConfig(root) {
            if FileManager.default.fileExists(atPath: standaloneURL.path) {
                return try parseStandaloneFile(standaloneURL)
            }
            var cfg = MimiCodecConfig.moshi
            if let depQ = intVal(root, keys: ["dep_q", "num_agent_codebooks"]), depQ >= 1 {
                cfg.numCodebooks = depQ
            }
            return try cfg.validated(path: configURL.path)
        }
        return try parseDictionary(root, path: configURL.path).validated(path: configURL.path)
    }

    private static func loadJSONObject(at url: URL) throws(BasaltError) -> (Data, [String: Any]) {
        let data: Data
        let rawObj: Any
        do {
            data = try Data(contentsOf: url)
            rawObj = try JSONSerialization.jsonObject(with: data)
        } catch {
            throw .modelConfigurationInvalid(path: url.path, reason: "mimi: invalid \(url.lastPathComponent): \(error.localizedDescription)")
        }
        guard let root = rawObj as? [String: Any] else {
            throw .modelConfigurationInvalid(path: url.path, reason: "mimi: \(url.lastPathComponent) must be a JSON object")
        }
        return (data, root)
    }

    private static func parseStandaloneFile(_ url: URL) throws(BasaltError) -> MimiCodecConfig {
        let (data, root) = try loadJSONObject(at: url)
        if root["architecture"] != nil, let direct = try? JSONDecoder().decode(MimiCodecConfig.self, from: data) {
            return try direct.validated(path: url.path)
        }
        return try parseDictionary(root, path: url.path).validated(path: url.path)
    }

    private static func parseSection(_ section: [String: Any], path: String) throws(BasaltError) -> MimiCodecConfig {
        if section["architecture"] != nil,
           let secData = try? JSONSerialization.data(withJSONObject: section),
           let direct = try? JSONDecoder().decode(MimiCodecConfig.self, from: secData) {
            return try direct.validated(path: path)
        }
        return try parseDictionary(section, path: path).validated(path: path)
    }

    private static func isBackboneConfig(_ root: [String: Any]) -> Bool {
        if root["dep_q"] != nil || root["depformer_dim"] != nil
            || root["depformer"] != nil || root["num_agent_codebooks"] != nil {
            return true
        }
        let modelType = (root["model_type"] as? String ?? "").lowercased()
        let moshiTypes = ["moshi", "moshi_7b", "moshiko", "moshika", "personaplex"]
        return moshiTypes.contains(modelType)
            || modelType.hasPrefix("moshi")
            || modelType.hasPrefix("lfm2")
    }

    private static func parseDictionary(_ dict: [String: Any], path: String) throws(BasaltError) -> MimiCodecConfig {
        let base = MimiCodecConfig.moshi
        let sampleRate = intVal(dict, keys: ["sampling_rate", "sample_rate"]) ?? base.sampleRate
        let strides = (dict["upsampling_ratios"] as? [Int]) ?? (dict["strides"] as? [Int]) ?? base.strides
        let numCodebooks = intVal(dict, keys: ["num_quantizers", "num_codebooks", "n_q"]) ?? base.numCodebooks
        let codebookSize = intVal(dict, keys: ["codebook_size", "card"]) ?? base.codebookSize
        let latentDim = intVal(dict, keys: ["hidden_size", "latent_dim", "dimension"]) ?? base.latentDim
        var cfg = MimiCodecConfig(
            sampleRate: sampleRate, strides: strides, numCodebooks: numCodebooks,
            codebookSize: codebookSize, latentDim: latentDim
        )
        cfg.architecture = parseArchitecture(dict, base: base.architecture, sampleRate: sampleRate, strides: strides)
        return cfg
    }

    private static func parseArchitecture(
        _ dict: [String: Any],
        base: MimiArchitectureConfig,
        sampleRate: Int,
        strides: [Int]
    ) -> MimiArchitectureConfig {
        var arch = base
        arch.numSemanticCodebooks = intVal(dict, keys: ["num_semantic_quantizers", "num_semantic_codebooks"]) ?? base.numSemanticCodebooks
        arch.codebookDim = intVal(dict, keys: ["codebook_dim", "vector_quantization_hidden_dimension"]) ?? base.codebookDim
        arch.nFilters = intVal(dict, keys: ["num_filters", "n_filters"]) ?? base.nFilters
        arch.compress = intVal(dict, keys: ["compress"]) ?? base.compress
        arch.residualLayers = intVal(dict, keys: ["num_residual_layers", "residual_layers"]) ?? base.residualLayers
        arch.kernelSize = intVal(dict, keys: ["kernel_size"]) ?? base.kernelSize
        arch.residualKernelSize = intVal(dict, keys: ["residual_kernel_size"]) ?? base.residualKernelSize
        arch.lastKernelSize = intVal(dict, keys: ["last_kernel_size"]) ?? base.lastKernelSize
        if let ds = intVal(dict, keys: ["downsample_factor"]) {
            arch.downsampleFactor = ds
        } else if let frameRate = doubleVal(dict, keys: ["frame_rate"]), frameRate > 0 {
            let seanetHop = max(1, strides.reduce(1, *))
            let targetHop = Int((Double(sampleRate) / frameRate).rounded())
            arch.downsampleFactor = max(1, targetHop / seanetHop)
        }
        arch.transformerLayers = intVal(dict, keys: ["num_hidden_layers", "transformer_layers"]) ?? base.transformerLayers
        arch.transformerHeads = intVal(dict, keys: ["num_attention_heads", "transformer_heads"]) ?? base.transformerHeads
        arch.transformerMLPDim = intVal(dict, keys: ["intermediate_size", "transformer_mlp_dim"]) ?? base.transformerMLPDim
        arch.transformerContext = intVal(dict, keys: ["sliding_window", "transformer_context"]) ?? base.transformerContext
        if let rope = doubleVal(dict, keys: ["rope_theta"]) { arch.ropeTheta = Float(rope) }
        if let ls = doubleVal(dict, keys: ["layer_scale_initial_scale", "layer_scale_init"]) { arch.layerScaleInit = Float(ls) }
        if let bias = dict["use_conv_bias"] as? Bool { arch.useConvBias = bias }
        return arch
    }

    private static func intVal(_ dict: [String: Any], keys: [String]) -> Int? {
        for key in keys {
            if let value = dict[key] as? Int { return value }
            if let value = dict[key] as? NSNumber { return value.intValue }
        }
        return nil
    }

    private static func doubleVal(_ dict: [String: Any], keys: [String]) -> Double? {
        for key in keys {
            if let value = dict[key] as? Double { return value }
            if let value = dict[key] as? NSNumber { return value.doubleValue }
        }
        return nil
    }
}
