import Compression
import Foundation

public enum RepetitionCompression {
    public static let defaultTailChars = 6_000
    public static let defaultRatioThreshold = 0.15

    public static func compressionRatio(_ text: String, tailChars: Int = defaultTailChars) -> Double {
        let cap = max(1, tailChars)
        let tail = text.count > cap ? String(text.suffix(cap)) : text
        let bytes = Array(tail.utf8)
        guard !bytes.isEmpty else { return 1.0 }
        let destCapacity = max(64, bytes.count + 64)
        var dest = [UInt8](repeating: 0, count: destCapacity)
        let compressedSize = bytes.withUnsafeBufferPointer { srcPtr in
            dest.withUnsafeMutableBufferPointer { dstPtr in
                guard let dstBase = dstPtr.baseAddress, let srcBase = srcPtr.baseAddress else { return 0 }
                return compression_encode_buffer(dstBase, destCapacity, srcBase, bytes.count, nil, COMPRESSION_ZLIB)
            }
        }
        guard compressedSize > 0 else { return 1.0 }
        return Double(compressedSize) / Double(bytes.count)
    }

    public static func isLooping(
        _ text: String,
        tailChars: Int = defaultTailChars,
        ratioThreshold: Double = defaultRatioThreshold
    ) -> Bool {
        let tail = text.count > max(1, tailChars) ? String(text.suffix(max(1, tailChars))) : text
        guard tail.utf8.count >= 64 else { return false }
        return compressionRatio(tail, tailChars: tailChars) < ratioThreshold
    }
}

public enum ContrastAggregation: String, Sendable, Codable, Equatable {
    case lastToken = "last_token"
    case meanTokens = "mean_tokens"
}

public struct EditTensorSlice: Sendable, Codable, Equatable {
    public let start: Int
    public let count: Int

    public init(start: Int, count: Int) {
        self.start = start
        self.count = count
    }

    enum CodingKeys: String, CodingKey {
        case start
        case count
    }

    public init(from decoder: any Decoder) throws {
        if var unkeyed = try? decoder.unkeyedContainer() {
            let s = try unkeyed.decode(Int.self)
            let c = try unkeyed.decode(Int.self)
            self.start = s
            self.count = c
            return
        }
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.start = try container.decode(Int.self, forKey: .start)
        self.count = try container.decode(Int.self, forKey: .count)
    }
}

public enum HiddenReadMode: Sendable, Codable, Equatable {
    case meanAnswer
    case lastK(Int)
    case strideK(Int)
    case periodicityLag(lastK: Int, maxLag: Int)
}

public struct HiddenLagSummary: Sendable, Codable, Equatable {
    public let bestLag: Int?
    public let peakCosine: Double
    public let lagCosines: [Double]

    public init(bestLag: Int?, peakCosine: Double, lagCosines: [Double]) {
        self.bestLag = bestLag
        self.peakCosine = peakCosine
        self.lagCosines = lagCosines
    }
}

public enum HiddenStatePeriodicity {
    public static func cosineSimilarity(_ lhs: [Float], _ rhs: [Float]) -> Double {
        guard lhs.count == rhs.count, !lhs.isEmpty else { return 0 }
        var dot = 0.0
        var normA = 0.0
        var normB = 0.0
        for idx in lhs.indices {
            let a = Double(lhs[idx])
            let b = Double(rhs[idx])
            dot += a * b
            normA += a * a
            normB += b * b
        }
        let denom = sqrt(normA) * sqrt(normB)
        guard denom > 1e-12 else { return 0 }
        return dot / denom
    }

    public static func lagProfile(vectors: [[Float]], maxLag: Int) -> HiddenLagSummary {
        guard vectors.count >= 2, maxLag >= 1 else {
            return HiddenLagSummary(bestLag: nil, peakCosine: 0, lagCosines: [])
        }
        let limit = min(maxLag, vectors.count - 1)
        var cosines: [Double] = []
        cosines.reserveCapacity(limit)
        var bestLag: Int?
        var peak = -Double.greatestFiniteMagnitude
        for lag in 1 ... limit {
            var total = 0.0
            let pairs = vectors.count - lag
            for idx in lag ..< vectors.count {
                total += cosineSimilarity(vectors[idx], vectors[idx - lag])
            }
            let meanCos = total / Double(pairs)
            cosines.append(meanCos)
            if meanCos > peak {
                peak = meanCos
                bestLag = lag
            }
        }
        return HiddenLagSummary(
            bestLag: bestLag,
            peakCosine: bestLag == nil ? 0 : peak,
            lagCosines: cosines
        )
    }
}

public struct TensorOutlierScanEntry: Sendable, Codable, Equatable {
    public struct Metrics: Sendable, Codable, Equatable {
        public let maxAbs: Float
        public let absMedian: Float
        public let outlierRatio: Float
        public let std: Float
        public let l2Norm: Float

        public init(maxAbs: Float, absMedian: Float, outlierRatio: Float, std: Float, l2Norm: Float) {
            self.maxAbs = maxAbs
            self.absMedian = absMedian
            self.outlierRatio = outlierRatio
            self.std = std
            self.l2Norm = l2Norm
        }
    }

    public let name: String
    public let shape: [Int]
    public let maxAbs: Float
    public let absMedian: Float
    public let outlierRatio: Float
    public let std: Float
    public let l2Norm: Float
    public let blastRadiusWarning: String?

    public init(
        name: String,
        shape: [Int],
        metrics: Metrics,
        blastRadiusWarning: String?
    ) {
        self.name = name
        self.shape = shape
        self.maxAbs = metrics.maxAbs
        self.absMedian = metrics.absMedian
        self.outlierRatio = metrics.outlierRatio
        self.std = metrics.std
        self.l2Norm = metrics.l2Norm
        self.blastRadiusWarning = blastRadiusWarning
    }
}

public struct HiddenReadLayerReport: Sendable, Codable, Equatable {
    public let layer: Int
    public let positionCount: Int
    public let positionNorms: [Float]
    public let stepCosines: [Double]
    public let meanVectorNorm: Float?
    public let periodicity: HiddenLagSummary?

    public init(
        layer: Int,
        positionCount: Int,
        positionNorms: [Float],
        stepCosines: [Double],
        meanVectorNorm: Float? = nil,
        periodicity: HiddenLagSummary? = nil
    ) {
        self.layer = layer
        self.positionCount = positionCount
        self.positionNorms = positionNorms
        self.stepCosines = stepCosines
        self.meanVectorNorm = meanVectorNorm
        self.periodicity = periodicity
    }
}

public struct SelfRewriteRunMetrics: Sendable, Codable, Equatable {
    public let passed: Bool
    public let tokens: Int
    public let wasCut: Bool
    public let isLooping: Bool

    public init(passed: Bool, tokens: Int, wasCut: Bool, isLooping: Bool) {
        self.passed = passed
        self.tokens = tokens
        self.wasCut = wasCut
        self.isLooping = isLooping
    }
}

public struct SelfRewriteCensusRecord: Sendable, Codable, Equatable {
    public let problemId: String
    public let seed: UInt64
    public let base: SelfRewriteRunMetrics
    public let edited: SelfRewriteRunMetrics?
    public let tailPreview: String

    public init(
        problemId: String,
        seed: UInt64,
        base: SelfRewriteRunMetrics,
        edited: SelfRewriteRunMetrics? = nil,
        tailPreview: String
    ) {
        self.problemId = problemId
        self.seed = seed
        self.base = base
        self.edited = edited
        self.tailPreview = tailPreview
    }
}

public struct EditorSamplingConfig: Sendable, Codable, Equatable {
    public var temperature: Float
    public var topP: Float
    public var topK: Int
    public var enableThinking: Bool

    public init(
        temperature: Float = 0.0,
        topP: Float = 1.0,
        topK: Int = 0,
        enableThinking: Bool = true
    ) {
        self.temperature = max(0, temperature)
        self.topP = min(1.0, max(0.01, topP))
        self.topK = max(0, topK)
        self.enableThinking = enableThinking
    }
}
