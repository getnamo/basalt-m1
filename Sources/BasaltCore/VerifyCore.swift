import Foundation

public enum VerifyLimits: Sendable {
    public static let maxCorpusBytes = 16 * 1024 * 1024
    public static let maxDocuments = 256
    public static let maxDocumentBytes = 1024 * 1024
    public static let maxTokens = 32_768
    public static let windowRange = 2 ... 8192
    public static let beamWidthRange = 1 ... 16
    public static let timeoutRange = 1.0 ... 120.0
    public static let maxBodyBytes = 1024 * 1024
    public static let maxPipeFrameBytes = 4 * 1024 * 1024
    public static let maxProbeTexts = 64
}

public struct VerifyCheckpointRequest: Sendable, Codable, Equatable {
    public var modelPath: String?
    public var corpusPath: String?
    public var documents: [String]
    public var windowSize: Int
    public var stride: Int
    public var marginalizedBPB: Bool
    public var bpeBeamWidth: Int
    public var isolateTokenizer: Bool
    public var maxBpbGain: Double
    public var checkCausality: Bool
    public var checkPackedIsolation: Bool
    public var checkTokenizerRoundtrip: Bool
    public var timeoutSeconds: Double
    public var allowedRoots: [URL]?

    public init(
        modelPath: String? = nil,
        corpusPath: String? = nil,
        documents: [String] = [],
        windowSize: Int = 512,
        stride: Int = 256,
        marginalizedBPB: Bool = false
    ) {
        self.modelPath = modelPath
        self.corpusPath = corpusPath
        self.documents = documents
        self.windowSize = windowSize
        self.stride = stride
        self.marginalizedBPB = marginalizedBPB
        self.bpeBeamWidth = 4
        self.isolateTokenizer = false
        self.maxBpbGain = CausalityIsolationEvaluator.maxBpbGain
        self.checkCausality = true
        self.checkPackedIsolation = true
        self.checkTokenizerRoundtrip = true
        self.timeoutSeconds = 15.0
        self.allowedRoots = nil
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelPath = try c.decodeIfPresent(String.self, forKey: .modelPath)
        corpusPath = try c.decodeIfPresent(String.self, forKey: .corpusPath)
        documents = try c.decodeIfPresent([String].self, forKey: .documents) ?? []
        windowSize = try c.decodeIfPresent(Int.self, forKey: .windowSize) ?? 512
        stride = try c.decodeIfPresent(Int.self, forKey: .stride) ?? 256
        marginalizedBPB = try c.decodeIfPresent(Bool.self, forKey: .marginalizedBPB) ?? false
        bpeBeamWidth = try c.decodeIfPresent(Int.self, forKey: .bpeBeamWidth) ?? 4
        isolateTokenizer = try c.decodeIfPresent(Bool.self, forKey: .isolateTokenizer) ?? false
        maxBpbGain = try c.decodeIfPresent(Double.self, forKey: .maxBpbGain) ?? CausalityIsolationEvaluator.maxBpbGain
        checkCausality = try c.decodeIfPresent(Bool.self, forKey: .checkCausality) ?? true
        checkPackedIsolation = try c.decodeIfPresent(Bool.self, forKey: .checkPackedIsolation) ?? true
        checkTokenizerRoundtrip = try c.decodeIfPresent(Bool.self, forKey: .checkTokenizerRoundtrip) ?? true
        timeoutSeconds = try c.decodeIfPresent(Double.self, forKey: .timeoutSeconds) ?? 15.0
        allowedRoots = nil
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encodeIfPresent(modelPath, forKey: .modelPath)
        try c.encodeIfPresent(corpusPath, forKey: .corpusPath)
        try c.encode(documents, forKey: .documents)
        try c.encode(windowSize, forKey: .windowSize)
        try c.encode(stride, forKey: .stride)
        try c.encode(marginalizedBPB, forKey: .marginalizedBPB)
        try c.encode(bpeBeamWidth, forKey: .bpeBeamWidth)
        try c.encode(isolateTokenizer, forKey: .isolateTokenizer)
        try c.encode(maxBpbGain, forKey: .maxBpbGain)
        try c.encode(checkCausality, forKey: .checkCausality)
        try c.encode(checkPackedIsolation, forKey: .checkPackedIsolation)
        try c.encode(checkTokenizerRoundtrip, forKey: .checkTokenizerRoundtrip)
        try c.encode(timeoutSeconds, forKey: .timeoutSeconds)
    }

    enum CodingKeys: String, CodingKey {
        case modelPath, corpusPath, documents, windowSize, stride, marginalizedBPB
        case bpeBeamWidth, isolateTokenizer, maxBpbGain, checkCausality
        case checkPackedIsolation, checkTokenizerRoundtrip, timeoutSeconds
    }

    public func validate() throws(BasaltError) {
        if let modelPath {
            let trimmed = modelPath.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, !trimmed.contains("\0") else {
                throw .invalidRequestStructure(details: "verify: modelPath cannot be empty")
            }
        }
        if let corpusPath {
            let trimmed = corpusPath.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, !trimmed.contains("\0") else {
                throw .invalidRequestStructure(details: "verify: corpusPath cannot be empty")
            }
        }
        guard documents.count <= VerifyLimits.maxDocuments else {
            throw .invalidRequestStructure(details: "verify: documents exceed cap of \(VerifyLimits.maxDocuments)")
        }
        var totalBytes = 0
        for doc in documents {
            let count = doc.utf8.count
            guard count <= VerifyLimits.maxDocumentBytes else {
                throw .invalidRequestStructure(details: "verify: document exceeds \(VerifyLimits.maxDocumentBytes) bytes")
            }
            totalBytes += count
            guard totalBytes <= VerifyLimits.maxCorpusBytes else {
                throw .invalidRequestStructure(details: "verify: total documents exceed \(VerifyLimits.maxCorpusBytes) bytes")
            }
        }
        guard VerifyLimits.windowRange.contains(windowSize) else {
            throw .invalidRequestStructure(details: "verify: windowSize must be in \(VerifyLimits.windowRange)")
        }
        guard (1 ... windowSize).contains(stride) else {
            throw .invalidRequestStructure(details: "verify: stride must be in 1...\(windowSize)")
        }
        guard VerifyLimits.beamWidthRange.contains(bpeBeamWidth) else {
            throw .invalidRequestStructure(details: "verify: bpeBeamWidth must be in \(VerifyLimits.beamWidthRange)")
        }
        guard maxBpbGain.isFinite, maxBpbGain >= 0 else {
            throw .invalidRequestStructure(details: "verify: maxBpbGain must be finite and >= 0")
        }
        guard timeoutSeconds.isFinite, VerifyLimits.timeoutRange.contains(timeoutSeconds) else {
            throw .invalidRequestStructure(details: "verify: timeoutSeconds must be in \(VerifyLimits.timeoutRange)")
        }
    }
}

public struct VerifyWindow: Sendable, Codable, Equatable {
    public let start: Int
    public let end: Int
    public let targetStart: Int

    public init(start: Int, end: Int, targetStart: Int) {
        self.start = start
        self.end = end
        self.targetStart = targetStart
    }
}

public enum VerifyWindowPlanner: Sendable {
    public static func windows(n: Int, window: Int, stride: Int) -> [VerifyWindow] {
        guard n >= 2, window >= 2, stride >= 1 else { return [] }
        let effectiveWindow = min(window, n)
        let effectiveStride = min(stride, max(1, effectiveWindow - 1))
        var result: [VerifyWindow] = []
        var start = 0
        var prevEnd = 0
        while start < n {
            let end = min(start + effectiveWindow, n)
            let targetStart = max(start + 1, prevEnd)
            if targetStart < end {
                result.append(VerifyWindow(start: start, end: end, targetStart: targetStart))
            }
            if end >= n { break }
            prevEnd = end
            start = min(start + effectiveStride, end - 1)
        }
        return result
    }
}

public enum BPBMath: Sendable {
    public static let ln2: Double = Foundation.log(2.0)

    public struct DocumentScore: Sendable, Codable, Equatable {
        public let nllNats: Double
        public let utf8Bytes: Int

        public init(nllNats: Double, utf8Bytes: Int) {
            self.nllNats = nllNats
            self.utf8Bytes = utf8Bytes
        }
    }

    public static func bpb(totalNats: Double, totalBytes: Int) throws(BasaltError) -> Double {
        guard totalBytes > 0 else {
            throw .invalidRequestStructure(details: "verify: totalBytes must be > 0")
        }
        guard totalNats.isFinite, totalNats >= 0 else {
            throw .nonFiniteLogits
        }
        let result = (totalNats / ln2) / Double(totalBytes)
        guard result.isFinite else { throw .nonFiniteLogits }
        return result
    }

    public static func byteWeightedBPB(documents: [DocumentScore]) throws(BasaltError) -> Double {
        guard !documents.isEmpty else {
            throw .invalidRequestStructure(details: "verify: no documents to score")
        }
        var totalNats = 0.0
        var totalBytes = 0
        for doc in documents {
            guard doc.utf8Bytes > 0 else {
                throw .invalidRequestStructure(details: "verify: document byte count must be > 0")
            }
            guard doc.nllNats.isFinite, doc.nllNats >= 0 else { throw .nonFiniteLogits }
            totalNats += doc.nllNats
            totalBytes += doc.utf8Bytes
        }
        return try bpb(totalNats: totalNats, totalBytes: totalBytes)
    }

    public static func unweightedBPB(documents: [DocumentScore]) throws(BasaltError) -> Double {
        guard !documents.isEmpty else {
            throw .invalidRequestStructure(details: "verify: no documents to score")
        }
        var sum = 0.0
        for doc in documents {
            sum += try bpb(totalNats: doc.nllNats, totalBytes: doc.utf8Bytes)
        }
        let mean = sum / Double(documents.count)
        guard mean.isFinite else { throw .nonFiniteLogits }
        return mean
    }

    public static func logSumExp(_ values: [Double]) throws(BasaltError) -> Double {
        guard !values.isEmpty else {
            throw .invalidRequestStructure(details: "verify: empty logSumExp input")
        }
        guard values.allSatisfy({ !$0.isNaN && $0 != .infinity }) else {
            throw .nonFiniteLogits
        }
        guard let maxVal = values.filter(\.isFinite).max() else {
            throw .nonFiniteLogits
        }
        var sum = 0.0
        for value in values {
            sum += Foundation.exp(value - maxVal)
        }
        let result = maxVal + Foundation.log(sum)
        guard result.isFinite else { throw .nonFiniteLogits }
        return result
    }

    public static func marginalizedNLL(beamNLLsNats: [Double]) throws(BasaltError) -> Double {
        guard !beamNLLsNats.isEmpty else {
            throw .invalidRequestStructure(details: "verify: empty beam NLLs")
        }
        for nll in beamNLLsNats {
            guard nll.isFinite, nll >= 0 else { throw .nonFiniteLogits }
        }
        let margLogProb = try logSumExp(beamNLLsNats.map { -$0 })
        let nll = max(0.0, -margLogProb)
        guard nll.isFinite else { throw .nonFiniteLogits }
        return nll
    }
}

public struct VerifyCausalityResult: Sendable, Codable, Equatable {
    public let passed: Bool
    public let isolatedPrefixBPB: Double
    public let prefixWithFutureBPB: Double
    public let bpbGain: Double
    public let absDelta: Double
    public let maxLogitDiff: Double
    public var maxAllowedGain: Double

    public init(
        passed: Bool,
        isolatedPrefixBPB: Double,
        prefixWithFutureBPB: Double,
        bpbGain: Double,
        absDelta: Double,
        maxLogitDiff: Double
    ) {
        self.passed = passed
        self.isolatedPrefixBPB = isolatedPrefixBPB
        self.prefixWithFutureBPB = prefixWithFutureBPB
        self.bpbGain = bpbGain
        self.absDelta = absDelta
        self.maxLogitDiff = maxLogitDiff
        self.maxAllowedGain = CausalityIsolationEvaluator.maxBpbGain
    }
}

public struct VerifyPackedIsolationResult: Sendable, Codable, Equatable {
    public let passed: Bool
    public let isolatedBPB: Double
    public let packedBPB: Double
    public let bpbGain: Double
    public let absDelta: Double
    public let cuSeqlens: [Int]
    public var maxAllowedGain: Double

    public init(
        passed: Bool,
        isolatedBPB: Double,
        packedBPB: Double,
        bpbGain: Double,
        absDelta: Double,
        cuSeqlens: [Int]
    ) {
        self.passed = passed
        self.isolatedBPB = isolatedBPB
        self.packedBPB = packedBPB
        self.bpbGain = bpbGain
        self.absDelta = absDelta
        self.cuSeqlens = cuSeqlens
        self.maxAllowedGain = CausalityIsolationEvaluator.maxBpbGain
    }
}

public enum CausalityIsolationEvaluator: Sendable {
    public static let maxBpbGain: Double = 0.002

    public static func evaluateCausality(
        isolatedPrefixBPB: Double,
        prefixWithFutureBPB: Double,
        maxGain: Double = maxBpbGain,
        maxLogitDiff: Double = 0.0
    ) throws(BasaltError) -> VerifyCausalityResult {
        guard isolatedPrefixBPB.isFinite, prefixWithFutureBPB.isFinite, maxLogitDiff.isFinite else {
            throw .nonFiniteLogits
        }
        guard maxGain.isFinite, maxGain >= 0 else {
            throw .invalidRequestStructure(details: "verify: maxBpbGain must be finite and >= 0")
        }
        let gain = isolatedPrefixBPB - prefixWithFutureBPB
        let absDelta = abs(gain)
        let passed = gain <= maxGain && absDelta <= maxGain
        var result = VerifyCausalityResult(
            passed: passed,
            isolatedPrefixBPB: isolatedPrefixBPB,
            prefixWithFutureBPB: prefixWithFutureBPB,
            bpbGain: gain,
            absDelta: absDelta,
            maxLogitDiff: maxLogitDiff
        )
        result.maxAllowedGain = maxGain
        return result
    }

    public static func evaluatePackedIsolation(
        isolatedBPB: Double,
        packedBPB: Double,
        cuSeqlens: [Int],
        maxGain: Double = maxBpbGain
    ) throws(BasaltError) -> VerifyPackedIsolationResult {
        guard isolatedBPB.isFinite, packedBPB.isFinite else {
            throw .nonFiniteLogits
        }
        guard maxGain.isFinite, maxGain >= 0 else {
            throw .invalidRequestStructure(details: "verify: maxBpbGain must be finite and >= 0")
        }
        let gain = isolatedBPB - packedBPB
        let absDelta = abs(gain)
        let passed = gain <= maxGain && absDelta <= maxGain
        var result = VerifyPackedIsolationResult(
            passed: passed,
            isolatedBPB: isolatedBPB,
            packedBPB: packedBPB,
            bpbGain: gain,
            absDelta: absDelta,
            cuSeqlens: cuSeqlens
        )
        result.maxAllowedGain = maxGain
        return result
    }
}

public struct VerifyTokenizerReport: Sendable, Codable, Equatable {
    public var passed: Bool
    public var isolated: Bool
    public var vocabSize: Int
    public var bosTokenId: Int?
    public var eosTokenId: Int?
    public var bosValid: Bool
    public var eosValid: Bool
    public var originalRoundTripPassed: Bool
    public var reversedRoundTripPassed: Bool
    public var shuffledRoundTripPassed: Bool
    public var failures: [String]

    public init(
        passed: Bool,
        isolated: Bool,
        vocabSize: Int,
        bosTokenId: Int?,
        eosTokenId: Int?,
        failures: [String] = []
    ) {
        self.passed = passed
        self.isolated = isolated
        self.vocabSize = vocabSize
        self.bosTokenId = bosTokenId
        self.eosTokenId = eosTokenId
        self.bosValid = true
        self.eosValid = true
        self.originalRoundTripPassed = true
        self.reversedRoundTripPassed = true
        self.shuffledRoundTripPassed = true
        self.failures = failures
    }
}

public struct VerifyCheckpointReport: Sendable, Codable, Equatable {
    public var passed: Bool
    public var modelId: String
    public var canonicalBPB: Double
    public var unweightedBPB: Double
    public var marginalizedBPB: Double?
    public var totalBytes: Int
    public var totalTokens: Int
    public var documentsEvaluated: Int
    public var nonFiniteLogits: Int
    public var causality: VerifyCausalityResult
    public var packedIsolation: VerifyPackedIsolationResult
    public var tokenizer: VerifyTokenizerReport
    public var failures: [String]

    public init(
        passed: Bool,
        modelId: String,
        canonicalBPB: Double,
        unweightedBPB: Double,
        causality: VerifyCausalityResult,
        packedIsolation: VerifyPackedIsolationResult
    ) {
        self.passed = passed
        self.modelId = modelId
        self.canonicalBPB = canonicalBPB
        self.unweightedBPB = unweightedBPB
        self.marginalizedBPB = nil
        self.totalBytes = 0
        self.totalTokens = 0
        self.documentsEvaluated = 0
        self.nonFiniteLogits = 0
        self.causality = causality
        self.packedIsolation = packedIsolation
        self.tokenizer = VerifyTokenizerReport(passed: false, isolated: false, vocabSize: 0, bosTokenId: nil, eosTokenId: nil)
        self.failures = []
    }
}

public enum VerifyJSONCodec: Sendable {
    public static func makeEncoder(prettyPrinted: Bool = false) -> JSONEncoder {
        let encoder = JSONEncoder()
        encoder.outputFormatting = prettyPrinted ? [.sortedKeys, .prettyPrinted] : [.sortedKeys]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(
            positiveInfinity: "inf",
            negativeInfinity: "-inf",
            nan: "nan"
        )
        return encoder
    }

    public static func makeDecoder() -> JSONDecoder {
        let decoder = JSONDecoder()
        decoder.nonConformingFloatDecodingStrategy = .convertFromString(
            positiveInfinity: "inf",
            negativeInfinity: "-inf",
            nan: "nan"
        )
        return decoder
    }

    public static func encode<T: Encodable>(_ value: T, prettyPrinted: Bool = false) throws(BasaltError) -> Data {
        do {
            return try makeEncoder(prettyPrinted: prettyPrinted).encode(value)
        } catch {
            throw .invalidRequestStructure(details: "verify: JSON encode failed: \(error.localizedDescription)")
        }
    }

    public static func decodeRequest(from data: Data) throws(BasaltError) -> VerifyCheckpointRequest {
        guard data.count <= VerifyLimits.maxBodyBytes else {
            throw .invalidRequestStructure(details: "verify: payload exceeds \(VerifyLimits.maxBodyBytes) bytes")
        }
        try ProbabilisticCircuitSpec.rejectDuplicateJSONKeys(in: data, prefix: "verify")
        let request: VerifyCheckpointRequest
        do {
            request = try makeDecoder().decode(VerifyCheckpointRequest.self, from: data)
        } catch {
            throw .invalidRequestStructure(details: "verify: invalid request JSON: \(error.localizedDescription)")
        }
        try request.validate()
        return request
    }
}

public struct VerifyTokenizerWorkerRequest: Sendable, Codable, Equatable {
    public var modelPath: String
    public var documents: [String]
    public var vocabSize: Int
    public var seed: UInt64

    public init(modelPath: String, documents: [String], vocabSize: Int, seed: UInt64 = 0x5EED_BEEF) {
        self.modelPath = modelPath
        self.documents = documents
        self.vocabSize = vocabSize
        self.seed = seed
    }
}

public struct VerifyTokenizerWorkerResponse: Sendable, Codable, Equatable {
    public var ok: Bool
    public var report: VerifyTokenizerReport?
    public var error: String?

    public init(ok: Bool, report: VerifyTokenizerReport? = nil, error: String? = nil) {
        self.ok = ok
        self.report = report
        self.error = error
    }
}

public enum VerifyPipeFraming: Sendable {
    public static func encodeFrame(_ payload: Data) throws(BasaltError) -> Data {
        guard payload.count <= VerifyLimits.maxPipeFrameBytes else {
            throw .invalidRequestStructure(details: "verify: pipe frame exceeds \(VerifyLimits.maxPipeFrameBytes) bytes")
        }
        var out = Data(capacity: 4 + payload.count)
        var length = UInt32(payload.count).bigEndian
        withUnsafeBytes(of: &length) { out.append(contentsOf: $0) }
        out.append(payload)
        return out
    }

    public static func decodeFrame(from buffer: Data) throws(BasaltError) -> Data {
        let base = buffer.startIndex
        guard buffer.count >= 4 else {
            throw .invalidRequestStructure(details: "verify: truncated pipe frame header")
        }
        var beLength: UInt32 = 0
        _ = withUnsafeMutableBytes(of: &beLength) { dst in
            buffer[base ..< (base + 4)].copyBytes(to: dst)
        }
        let payloadLength = Int(UInt32(bigEndian: beLength))
        guard payloadLength > 0, payloadLength <= VerifyLimits.maxPipeFrameBytes else {
            throw .invalidRequestStructure(details: "verify: invalid pipe frame length \(payloadLength)")
        }
        guard buffer.count >= 4 + payloadLength else {
            throw .invalidRequestStructure(details: "verify: truncated pipe frame payload")
        }
        return Data(buffer[(base + 4) ..< (base + 4 + payloadLength)])
    }
}
