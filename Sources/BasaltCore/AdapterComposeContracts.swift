import Foundation

public enum AdapterComposeModeSpec: String, Sendable, Codable, CaseIterable, Equatable {
    case blockStack = "block-stack"
    case taskArithmetic = "task-arithmetic"
    case ties
    case dareLinear = "dare-linear"
    case dareTies = "dare-ties"
    case cat
    case moe
}

public struct AdapterComposeSourceSpec: Sendable, Codable, Equatable {
    public var name: String
    public var adapter: String
    public var weight: Float

    public init(name: String, adapter: String, weight: Float = 1.0) {
        self.name = name
        self.adapter = adapter
        self.weight = weight
    }

    enum CodingKeys: String, CodingKey {
        case name, adapter, weight
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        name = try c.decode(String.self, forKey: .name)
        adapter = try c.decode(String.self, forKey: .adapter)
        weight = try c.decodeIfPresent(Float.self, forKey: .weight) ?? 1.0
    }
}

public struct AdapterComposeRequest: Sendable, Codable, Equatable {
    public static let maxInlineCalibrationExamples = 256

    public var model: String
    public var outputId: String
    public var mode: AdapterComposeModeSpec
    public var sources: [AdapterComposeSourceSpec]
    public var density: Float = 0.2
    public var dareDropRate: Float = 0.5
    public var lambda: Float = 1.0
    public var svdRank: Int? = nil
    public var seed: UInt64 = 42
    public var catIterations: Int = 20
    public var catLearningRate: Float = 5e-2
    public var catBatchSize: Int = 2
    public var catMaxSeqLen: Int = 256
    public var catPerLayer: Bool = true
    public var catNormalizeSoftmax: Bool = false
    public var moeTopK: Int? = nil
    public var moeSharedA: Bool = false
    public var moeLoadBalanceWeight: Float = 0.01
    public var moeIterations: Int = 20
    public var moeLearningRate: Float = 5e-2
    public var moeBatchSize: Int = 2
    public var moeMaxSeqLen: Int = 256
    public var calibrationDatasetPath: String? = nil
    public var calibrationExamples: [CalibrationTextPair]? = nil

    public init(
        model: String,
        outputId: String,
        mode: AdapterComposeModeSpec = .blockStack,
        sources: [AdapterComposeSourceSpec]
    ) {
        self.model = model
        self.outputId = outputId
        self.mode = mode
        self.sources = sources
    }

    enum CodingKeys: String, CodingKey {
        case model
        case outputId = "output_id"
        case mode, sources, density, lambda, seed
        case dareDropRate = "dare_drop_rate"
        case svdRank = "svd_rank"
        case catIterations = "cat_iterations"
        case catLearningRate = "cat_learning_rate"
        case catBatchSize = "cat_batch_size"
        case catMaxSeqLen = "cat_max_seq_len"
        case catPerLayer = "cat_per_layer"
        case catNormalizeSoftmax = "cat_normalize_softmax"
        case moeTopK = "moe_top_k"
        case moeSharedA = "moe_shared_a"
        case moeLoadBalanceWeight = "moe_load_balance_weight"
        case moeIterations = "moe_iterations"
        case moeLearningRate = "moe_learning_rate"
        case moeBatchSize = "moe_batch_size"
        case moeMaxSeqLen = "moe_max_seq_len"
        case calibrationDatasetPath = "calibration_dataset_path"
        case calibrationExamples = "calibration_examples"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        model = try c.decode(String.self, forKey: .model)
        outputId = try c.decode(String.self, forKey: .outputId)
        mode = try Self.opt(c, .mode, .blockStack)
        sources = try c.decode([AdapterComposeSourceSpec].self, forKey: .sources)
        density = try Self.opt(c, .density, 0.2)
        dareDropRate = try Self.opt(c, .dareDropRate, 0.5)
        lambda = try Self.opt(c, .lambda, 1.0)
        svdRank = try c.decodeIfPresent(Int.self, forKey: .svdRank)
        seed = try Self.opt(c, .seed, 42)
        catIterations = try Self.opt(c, .catIterations, 20)
        catLearningRate = try Self.opt(c, .catLearningRate, 5e-2)
        catBatchSize = try Self.opt(c, .catBatchSize, 2)
        catMaxSeqLen = try Self.opt(c, .catMaxSeqLen, 256)
        catPerLayer = try Self.opt(c, .catPerLayer, true)
        catNormalizeSoftmax = try Self.opt(c, .catNormalizeSoftmax, false)
        moeTopK = try c.decodeIfPresent(Int.self, forKey: .moeTopK)
        moeSharedA = try Self.opt(c, .moeSharedA, false)
        moeLoadBalanceWeight = try Self.opt(c, .moeLoadBalanceWeight, 0.01)
        moeIterations = try Self.opt(c, .moeIterations, 20)
        moeLearningRate = try Self.opt(c, .moeLearningRate, 5e-2)
        moeBatchSize = try Self.opt(c, .moeBatchSize, 2)
        moeMaxSeqLen = try Self.opt(c, .moeMaxSeqLen, 256)
        calibrationDatasetPath = try c.decodeIfPresent(String.self, forKey: .calibrationDatasetPath)
        calibrationExamples = try c.decodeIfPresent([CalibrationTextPair].self, forKey: .calibrationExamples)
    }

    private static func opt<T: Decodable>(
        _ container: KeyedDecodingContainer<CodingKeys>,
        _ key: CodingKeys,
        _ fallback: T
    ) throws -> T {
        try container.decodeIfPresent(T.self, forKey: key) ?? fallback
    }
}

extension AdapterComposeRequest {
    public func mergeStrategy() -> AdapterMergeStrategy {
        switch mode {
        case .blockStack, .cat, .moe: .blockStack
        case .taskArithmetic: .taskArithmetic(scale: lambda, svdRank: svdRank)
        case .ties: .ties(density: density, scalingLambda: lambda, svdRank: svdRank)
        case .dareLinear: .dareLinear(dropRate: dareDropRate, scalingLambda: lambda, seed: seed, svdRank: svdRank)
        case .dareTies: .dareTies(density: density, dropRate: dareDropRate, scalingLambda: lambda, seed: seed, svdRank: svdRank)
        }
    }

    public func catConfig() -> CATSoupConfig {
        var config = CATSoupConfig(
            iterations: catIterations,
            learningRate: catLearningRate,
            batchSize: catBatchSize,
            maxSeqLen: catMaxSeqLen,
            perLayer: catPerLayer,
            seed: seed
        )
        config.normalizeWeights = catNormalizeSoftmax
        return config
    }

    public func moeCalibrationSpec() -> MoERouterCalibrationSpec {
        MoERouterCalibrationSpec(
            iterations: moeIterations,
            learningRate: moeLearningRate,
            batchSize: moeBatchSize,
            maxSeqLen: moeMaxSeqLen,
            loadBalanceWeight: moeLoadBalanceWeight,
            seed: seed
        )
    }

    public func validate(prefix: String = "compose") throws(BasaltError) {
        try validateSources(prefix: prefix)
        try mergeStrategy().validate(prefix: prefix)
        try validateModeOptions(prefix: prefix)
        try validateCalibrationExamples(prefix: prefix)
    }

    private func validateSources(prefix: String) throws(BasaltError) {
        let minSources = mode == .moe ? 2 : 1
        guard sources.count >= minSources else {
            throw .invalidRequestStructure(details: "\(prefix): mode \(mode.rawValue) requires at least \(minSources) source adapter(s)")
        }
        var seen = Set<String>()
        for source in sources {
            let trimmed = source.name.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, seen.insert(trimmed).inserted else {
                throw .invalidRequestStructure(details: "\(prefix): source adapter names must be non-empty and unique")
            }
            guard !source.adapter.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw .invalidRequestStructure(details: "\(prefix): adapter for '\(trimmed)' must not be empty")
            }
            guard source.weight.isFinite else {
                throw .invalidRequestStructure(details: "\(prefix): weight for '\(trimmed)' must be finite")
            }
        }
    }

    private func validateModeOptions(prefix: String) throws(BasaltError) {
        if mode == .cat {
            try catConfig().validate(prefix: "cat")
            let hasInline = !(calibrationExamples ?? []).isEmpty
            let hasFile = !(calibrationDatasetPath?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true)
            guard hasInline || hasFile else {
                throw .invalidRequestStructure(details: "\(prefix): mode cat requires calibration_examples or calibration_dataset_path")
            }
        }
        if mode == .moe {
            if let moeTopK, !(1 ... sources.count).contains(moeTopK) {
                throw .invalidRequestStructure(details: "\(prefix): moe_top_k must be in 1...\(sources.count)")
            }
            try moeCalibrationSpec().validate(prefix: "moe_lora")
        }
    }

    private func validateCalibrationExamples(prefix: String) throws(BasaltError) {
        guard let examples = calibrationExamples else { return }
        guard examples.count <= Self.maxInlineCalibrationExamples else {
            throw .invalidRequestStructure(details: "\(prefix): calibration_examples supports at most \(Self.maxInlineCalibrationExamples) entries")
        }
        for example in examples {
            let promptOK = !example.prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            let completionOK = !example.completion.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            guard promptOK, completionOK else {
                throw .invalidRequestStructure(details: "\(prefix): every calibration example requires non-empty prompt and completion")
            }
        }
    }
}

public struct AdapterComposeResult: Sendable, Codable, Equatable {
    public var outputId: String
    public var outputPath: String
    public var mode: AdapterComposeModeSpec
    public var sourceNames: [String]
    public var catReport: CATSoupReport?
    public var routingBefore: MoERoutingSnapshot?
    public var routingAfter: MoERoutingSnapshot?
    public var calibrationLosses: [Float]?

    enum CodingKeys: String, CodingKey {
        case outputId = "output_id"
        case outputPath = "output_path"
        case mode
        case sourceNames = "source_names"
        case catReport = "cat_report"
        case routingBefore = "routing_before"
        case routingAfter = "routing_after"
        case calibrationLosses = "calibration_losses"
    }

    public init(
        outputId: String,
        outputPath: String,
        mode: AdapterComposeModeSpec,
        sourceNames: [String]
    ) {
        self.outputId = outputId
        self.outputPath = outputPath
        self.mode = mode
        self.sourceNames = sourceNames
        self.catReport = nil
        self.routingBefore = nil
        self.routingAfter = nil
        self.calibrationLosses = nil
    }
}

public protocol AdapterCompositionService: Sendable {
    func compose(_ request: AdapterComposeRequest, cacheRoot: URL) async throws -> AdapterComposeResult
}
