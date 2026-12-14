import Foundation

public enum AdapterInitMethod: String, Sendable, Codable, CaseIterable, Equatable {
    case standard
    case pissa
    case olora
    case loftq
    case qpissa
    case irQLoRA = "ir-qlora"
    case eva
    case cordaIPM = "corda-ipm"
    case cordaKPM = "corda-kpm"
    case loram

    public var requiresCalibration: Bool {
        switch self {
        case .eva, .cordaIPM, .cordaKPM:
            true
        case .standard, .pissa, .olora, .loftq, .qpissa, .irQLoRA, .loram:
            false
        }
    }

    public var usesProtectedPrompts: Bool {
        self == .cordaKPM
    }

    public var modifiesBaseWeight: Bool {
        switch self {
        case .standard, .eva, .irQLoRA:
            false
        case .pissa, .olora, .loftq, .qpissa, .cordaIPM, .cordaKPM, .loram:
            true
        }
    }

    public func validate(prefix: String = "adapter") throws(BasaltError) {
        switch self {
        case .standard, .pissa, .olora, .loftq, .qpissa, .irQLoRA, .eva, .cordaIPM, .cordaKPM, .loram:
            return
        }
    }
}

public enum SpectralExportMode: String, Sendable, Codable, CaseIterable, Equatable {
    case compensated
    case svdCompressed = "svd-compressed"
    case residualBase = "residual-base"
}

public struct SpectralInitOptions: Sendable, Codable, Equatable {
    public var svdNiter: Int
    public var calibrationSamples: Int
    public var evaRedistributeRanks: Bool
    public var cordaProtectedPromptsPath: String?
    public var loramEnergySelect: Bool
    public var exportMode: SpectralExportMode
    public var seed: UInt64
    public var loftqIterations: Int = 5

    enum CodingKeys: String, CodingKey {
        case svdNiter = "svd_niter"
        case calibrationSamples = "calibration_samples"
        case evaRedistributeRanks = "eva_redistribute_ranks"
        case cordaProtectedPromptsPath = "corda_protected_prompts"
        case loramEnergySelect = "loram_energy_select"
        case exportMode = "export_mode"
        case seed
        case loftqIterations = "loftq_iterations"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        svdNiter = try c.decodeIfPresent(Int.self, forKey: .svdNiter) ?? 4
        calibrationSamples = try c.decodeIfPresent(Int.self, forKey: .calibrationSamples) ?? 16
        evaRedistributeRanks = try c.decodeIfPresent(Bool.self, forKey: .evaRedistributeRanks) ?? false
        cordaProtectedPromptsPath = try c.decodeIfPresent(String.self, forKey: .cordaProtectedPromptsPath)
        loramEnergySelect = try c.decodeIfPresent(Bool.self, forKey: .loramEnergySelect) ?? false
        exportMode = try c.decodeIfPresent(SpectralExportMode.self, forKey: .exportMode) ?? .compensated
        seed = try c.decodeIfPresent(UInt64.self, forKey: .seed) ?? 42
        loftqIterations = try c.decodeIfPresent(Int.self, forKey: .loftqIterations) ?? 5
    }

    public init(
        svdNiter: Int = 4,
        calibrationSamples: Int = 16,
        evaRedistributeRanks: Bool = false,
        cordaProtectedPromptsPath: String? = nil,
        loramEnergySelect: Bool = false,
        exportMode: SpectralExportMode = .compensated
    ) {
        self.svdNiter = svdNiter
        self.calibrationSamples = calibrationSamples
        self.evaRedistributeRanks = evaRedistributeRanks
        self.cordaProtectedPromptsPath = cordaProtectedPromptsPath
        self.loramEnergySelect = loramEnergySelect
        self.exportMode = exportMode
        self.seed = 42
        self.loftqIterations = 5
    }

    public func validate(prefix: String = "spectral") throws(BasaltError) {
        guard (0 ... 16).contains(svdNiter) else {
            throw .invalidRequestStructure(details: "\(prefix): svdNiter must lie in 0...16")
        }
        guard (1 ... 512).contains(calibrationSamples) else {
            throw .invalidRequestStructure(details: "\(prefix): calibrationSamples must lie in 1...512")
        }
        guard (1 ... 20).contains(loftqIterations) else {
            throw .invalidRequestStructure(details: "\(prefix): loftqIterations must lie in 1...20")
        }
    }
}

public struct VeRAConfig: AlternativeBasisConfig {
    public static let allowedRanks = 1...4096

    public var rank: Int
    public var dInitial: Float
    public var scale: Float
    public var seed: UInt64
    public var layers: [Int]?
    public var targetSuffixes: [String]?

    enum CodingKeys: String, CodingKey {
        case rank
        case dInitial = "d_initial"
        case scale
        case seed
        case layers
        case targetSuffixes = "target_suffixes"
    }

    public init(
        rank: Int = 256,
        dInitial: Float = 0.1,
        scale: Float = 1.0,
        seed: UInt64 = 42,
        layers: [Int]? = nil,
        targetSuffixes: [String]? = nil
    ) {
        self.rank = rank
        self.dInitial = dInitial
        self.scale = scale
        self.seed = seed
        self.layers = layers
        self.targetSuffixes = targetSuffixes
    }

    public func validate(prefix: String = "vera") throws(BasaltError) {
        guard Self.allowedRanks.contains(rank) else {
            throw .invalidRequestStructure(details: "\(prefix): rank must lie in \(Self.allowedRanks)")
        }
        guard dInitial.isFinite, dInitial != 0 else {
            throw .invalidRequestStructure(details: "\(prefix): dInitial must be finite and non-zero")
        }
        guard scale.isFinite, scale > 0 else {
            throw .invalidRequestStructure(details: "\(prefix): scale must be finite and positive")
        }
        if let layers, layers.isEmpty || layers.contains(where: { $0 < 0 }) {
            throw .invalidRequestStructure(details: "\(prefix): layers must be a non-empty list of non-negative indices")
        }
        if let targetSuffixes, targetSuffixes.isEmpty || targetSuffixes.contains(where: \.isEmpty) {
            throw .invalidRequestStructure(details: "\(prefix): targetSuffixes must contain non-empty strings")
        }
    }

    public func validate(inputDim: Int, outputDim: Int, prefix: String = "vera") throws(BasaltError) {
        try validate(prefix: prefix)
        guard inputDim > 0, outputDim > 0 else {
            throw .invalidRequestStructure(details: "\(prefix): inputDim (\(inputDim)) and outputDim (\(outputDim)) must be positive")
        }
    }

    public var adapterScale: Float { scale }

    public var effectiveRankValue: Int { min(AdapterMethod.allowedRanks.upperBound, max(1, rank)) }

    public func parameterCount(inputDim: Int, outputDim: Int) -> Int {
        parameterCount(inputDim: inputDim, outputDim: outputDim, layerCount: 1)
    }

    public func parameterCount(inputDim: Int, outputDim: Int, layerCount: Int = 1) -> Int {
        guard layerCount > 0, inputDim > 0, outputDim > 0, rank > 0 else { return 0 }
        return layerCount * (rank + outputDim)
    }

    public func parameterCount(projections: [(inputDim: Int, outputDim: Int)]) -> Int {
        let valid = projections.filter { $0.inputDim > 0 && $0.outputDim > 0 }
        guard !valid.isEmpty, rank > 0 else { return 0 }
        return valid.reduce(0) { $0 + rank + $1.outputDim }
    }
}

public enum LoRAPlusMath: Sendable {
    public static let defaultRatio: Float = 1.0
    public static let maxRatio: Float = 256.0
    public static let fastParameterLeaves: Set<String> = ["lora_b", "vera_lambda_b", "moe_b", "lora_p"]

    public static func validate(ratio: Float, prefix: String = "optimizer") throws(BasaltError) {
        guard ratio.isFinite, ratio > 0, ratio <= maxRatio else {
            throw .invalidRequestStructure(details: "\(prefix): loraPlusRatio must be finite and in (0, \(maxRatio)]")
        }
    }

    public static func fastLearningRate(baseLR: Float, ratio: Float) -> Float {
        baseLR * ratio
    }

    public static func isFastGroupParameter(key: String) -> Bool {
        let leaf = key.split(separator: ".").last.map(String.init) ?? key
        return fastParameterLeaves.contains(leaf)
    }
}
