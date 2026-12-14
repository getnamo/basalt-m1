import Foundation

public struct LoftQConfig: Sendable, Codable, Equatable {
    public static let allowedIterations = 1...10
    public static let allowedRanks = 1...256
    public static let allowedPowerIterations = 0...16

    public var iterations: Int
    public var rank: Int
    public var scale: Float
    public var niterSVD: Int
    public var seed: UInt64

    enum CodingKeys: String, CodingKey {
        case iterations, rank, scale
        case niterSVD = "niter_svd"
        case seed
    }

    public init(
        iterations: Int = 5,
        rank: Int = 16,
        scale: Float = 10.0,
        niterSVD: Int = 4,
        seed: UInt64 = 42
    ) {
        self.iterations = iterations
        self.rank = rank
        self.scale = scale
        self.niterSVD = niterSVD
        self.seed = seed
    }

    public func validate(prefix: String = "loftq") throws(BasaltError) {
        guard Self.allowedIterations.contains(iterations) else {
            throw .invalidRequestStructure(details: "\(prefix): iterations must lie in \(Self.allowedIterations)")
        }
        guard Self.allowedRanks.contains(rank) else {
            throw .invalidRequestStructure(details: "\(prefix): rank must lie in \(Self.allowedRanks)")
        }
        guard scale.isFinite, scale > 0 else {
            throw .invalidRequestStructure(details: "\(prefix): scale must be finite and positive")
        }
        guard Self.allowedPowerIterations.contains(niterSVD) else {
            throw .invalidRequestStructure(details: "\(prefix): niterSVD must lie in \(Self.allowedPowerIterations)")
        }
    }
}

public struct QALoRAConfig: Sendable, Codable, Equatable {
    public static let allowedGroupSizes: Set<Int> = [32, 64, 128]

    public var rank: Int
    public var groupSize: Int
    public var scale: Float

    enum CodingKeys: String, CodingKey {
        case rank
        case groupSize = "group_size"
        case scale
    }

    public init(rank: Int = 16, groupSize: Int = 64, scale: Float = 10.0) {
        self.rank = rank
        self.groupSize = groupSize
        self.scale = scale
    }

    public func validate(prefix: String = "qalora") throws(BasaltError) {
        guard AdapterMethod.allowedRanks.contains(rank) else {
            throw .invalidRequestStructure(details: "\(prefix): rank must lie in \(AdapterMethod.allowedRanks)")
        }
        guard Self.allowedGroupSizes.contains(groupSize) else {
            throw .invalidRequestStructure(details: "\(prefix): groupSize must be 32, 64, or 128")
        }
        guard scale.isFinite, scale > 0 else {
            throw .invalidRequestStructure(details: "\(prefix): scale must be finite and positive")
        }
    }

    public func validate(inputDim: Int, outputDim: Int, prefix: String = "qalora") throws(BasaltError) {
        try validate(prefix: prefix)
        guard inputDim > 0, outputDim > 0 else {
            throw .invalidRequestStructure(details: "\(prefix): inputDim (\(inputDim)) and outputDim (\(outputDim)) must be positive")
        }
        guard inputDim.isMultiple(of: groupSize) else {
            throw .invalidRequestStructure(details: "\(prefix): inputDim (\(inputDim)) must be divisible by groupSize (\(groupSize))")
        }
    }
}

public struct IRQLoRAConfig: Sendable, Codable, Equatable {
    public var entropyWeight: Float
    public var distortionCap: Float
    public var enableIRC: Bool

    enum CodingKeys: String, CodingKey {
        case entropyWeight = "entropy_weight"
        case distortionCap = "distortion_cap"
        case enableIRC = "enable_irc"
    }

    public init(entropyWeight: Float = 1.0, distortionCap: Float = 1.02, enableIRC: Bool = true) {
        self.entropyWeight = entropyWeight
        self.distortionCap = distortionCap
        self.enableIRC = enableIRC
    }

    public func validate(prefix: String = "ir_qlora") throws(BasaltError) {
        guard entropyWeight.isFinite, entropyWeight >= 0 else {
            throw .invalidRequestStructure(details: "\(prefix): entropyWeight must be finite and non-negative")
        }
        guard distortionCap.isFinite, distortionCap >= 1.0, distortionCap <= 2.0 else {
            throw .invalidRequestStructure(details: "\(prefix): distortionCap must lie in [1.0, 2.0]")
        }
    }
}

public enum AdapterMergeMode: String, Sendable, CaseIterable, Codable, Equatable {
    case auto
    case zeroDequant = "zero-dequant"
    case denseRequant = "dense-requant"
}

public struct QuantAlignedInitManifest: Sendable, Codable, Equatable {
    public static let configKey = "quant_aligned_init"

    public var method: String
    public var target: String
    public var rank: Int
    public var iterations: Int
    public var scale: Float
    public var niterSVD: Int
    public var adapterSubdirectory: String?

    enum CodingKeys: String, CodingKey {
        case method, target, rank, iterations, scale
        case niterSVD = "niter_svd"
        case adapterSubdirectory = "adapter_subdirectory"
    }

    public init(
        method: String,
        target: String,
        rank: Int,
        iterations: Int,
        scale: Float,
        adapterSubdirectory: String? = nil
    ) {
        self.method = method
        self.target = target
        self.rank = rank
        self.iterations = iterations
        self.scale = scale
        self.niterSVD = 4
        self.adapterSubdirectory = adapterSubdirectory
    }
}

public struct PEFTLoFTQConfig: Sendable, Codable, Equatable {
    public var loftqBits: Int?
    public var loftqIter: Int?
    public var loftqFake: Bool?

    enum CodingKeys: String, CodingKey {
        case loftqBits = "loftq_bits"
        case loftqIter = "loftq_iter"
        case loftqFake = "loftq_fake"
    }

    public init(loftqBits: Int? = nil, loftqIter: Int? = nil, loftqFake: Bool? = nil) {
        self.loftqBits = loftqBits
        self.loftqIter = loftqIter
        self.loftqFake = loftqFake
    }
}

public struct PEFTBaseContext: Sendable, Equatable {
    public var quantAlignedInit: QuantAlignedInitManifest?
    public var assumeResidualBase: Bool
    public var recomputeSpectralResidual: Bool
    public var quantAlignedInitMethod: String?

    public var allowsResidualInit: Bool {
        assumeResidualBase || quantAlignedInit != nil || quantAlignedInitMethod != nil
    }

    public init(
        quantAlignedInit: QuantAlignedInitManifest? = nil,
        assumeResidualBase: Bool = false,
        recomputeSpectralResidual: Bool = false,
        quantAlignedInitMethod: String? = nil
    ) {
        self.quantAlignedInit = quantAlignedInit
        self.assumeResidualBase = assumeResidualBase
        self.recomputeSpectralResidual = recomputeSpectralResidual
        self.quantAlignedInitMethod = quantAlignedInitMethod ?? quantAlignedInit?.method
    }

    public static func detect(fromModelDirectory directory: URL?, assumeResidualBase: Bool = false) -> PEFTBaseContext {
        let base = fromModelDirectory(directory, assumeResidualBase: assumeResidualBase)
        if base.quantAlignedInit != nil {
            return base
        }
        var method: String?
        if let directory {
            let cfgURL = directory.appending(component: "config.json")
            if let data = try? Data(contentsOf: cfgURL),
               let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
               let qInit = json[QuantAlignedInitManifest.configKey] {
                if let dict = qInit as? [String: Any], let m = dict["method"] as? String {
                    method = m
                } else if let s = qInit as? String {
                    method = s
                } else if (qInit as? Bool) == true {
                    method = "quant_aligned_init"
                }
            }
        }
        return PEFTBaseContext(
            quantAlignedInit: nil,
            assumeResidualBase: assumeResidualBase,
            recomputeSpectralResidual: false,
            quantAlignedInitMethod: method
        )
    }

    public static func fromModelDirectory(_ directory: URL?, assumeResidualBase: Bool = false, recomputeSpectralResidual: Bool = false) -> PEFTBaseContext {
        guard let directory else {
            return PEFTBaseContext(quantAlignedInit: nil, assumeResidualBase: assumeResidualBase, recomputeSpectralResidual: recomputeSpectralResidual)
        }
        let cfgURL = directory.appending(component: "config.json")
        guard let data = try? Data(contentsOf: cfgURL),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let rawManifest = json[QuantAlignedInitManifest.configKey],
              let manifestData = try? JSONSerialization.data(withJSONObject: rawManifest),
              let manifest = try? JSONDecoder().decode(QuantAlignedInitManifest.self, from: manifestData) else {
            return PEFTBaseContext(quantAlignedInit: nil, assumeResidualBase: assumeResidualBase, recomputeSpectralResidual: recomputeSpectralResidual)
        }
        return PEFTBaseContext(
            quantAlignedInit: manifest,
            assumeResidualBase: assumeResidualBase,
            recomputeSpectralResidual: recomputeSpectralResidual,
            quantAlignedInitMethod: manifest.method
        )
    }
}
