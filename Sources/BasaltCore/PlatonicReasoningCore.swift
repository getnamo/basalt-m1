import Foundation

public enum PlatonicBridgeMethod: String, Sendable, Codable, Equatable, CaseIterable {
    case ridge
    case ridgeProcrustes = "ridge-procrustes"
    case procrustes
}

public struct PlatonicBridgeConfig: Sendable, Codable, Equatable {
    public var method: PlatonicBridgeMethod = .ridgeProcrustes
    public var regularization: Double = 1e-3
    public var singularValueThreshold: Double = 1e-12
    public var normalizeRows: Bool = false
    public var center: Bool = true
    public var maxLeaveOneOutFolds: Int = 128

    public init(
        method: PlatonicBridgeMethod = .ridgeProcrustes,
        regularization: Double = 1e-3,
        normalizeRows: Bool = false,
        center: Bool = true
    ) {
        self.method = method
        self.regularization = regularization
        self.normalizeRows = normalizeRows
        self.center = center
    }

    public func validate(prefix: String = "platonic_bridge") throws(BasaltError) {
        guard regularization.isFinite, regularization >= 0 else {
            throw .invalidRequestStructure(details: "\(prefix): regularization must be finite and >= 0")
        }
        guard singularValueThreshold.isFinite, singularValueThreshold > 0 else {
            throw .invalidRequestStructure(details: "\(prefix): singularValueThreshold must be finite and > 0")
        }
        guard maxLeaveOneOutFolds >= 1 else {
            throw .invalidRequestStructure(details: "\(prefix): maxLeaveOneOutFolds must be >= 1")
        }
    }
}

public struct PlatonicBridgeMetadata: Sendable, Codable, Equatable {
    public var version: Int = 1
    public var method: PlatonicBridgeMethod
    public var anchorDim: Int
    public var textDim: Int
    public var pairCount: Int
    public var regularization: Double = 1e-3
    public var normalizeRows: Bool = false
    public var center: Bool = true
    public var meanCosine: Float = 0
    public var recallAt1: Float = 0
    public var recallAt5: Float = 0
    public var recallAt10: Float = 0
    public var leaveOneOutMeanCosine: Float = 0
    public var leaveOneOutRecallAt1: Float = 0
    public var reverseMeanCosine: Float = 0
    public var reverseRecallAt1: Float = 0
    public var conditionNumber: Double = 1
    public var numericalRank: Int = 0
    public var effectiveRank: Double = 0
    public var sigma: Float?
    public var createdAt: String

    enum CodingKeys: String, CodingKey {
        case version, method
        case anchorDim = "anchor_dim"
        case textDim = "text_dim"
        case pairCount = "pair_count"
        case regularization
        case normalizeRows = "normalize_rows"
        case center
        case meanCosine = "mean_cosine"
        case recallAt1 = "recall_at_1"
        case recallAt5 = "recall_at_5"
        case recallAt10 = "recall_at_10"
        case leaveOneOutMeanCosine = "leave_one_out_mean_cosine"
        case leaveOneOutRecallAt1 = "leave_one_out_recall_at_1"
        case reverseMeanCosine = "reverse_mean_cosine"
        case reverseRecallAt1 = "reverse_recall_at_1"
        case conditionNumber = "condition_number"
        case numericalRank = "numerical_rank"
        case effectiveRank = "effective_rank"
        case sigma
        case createdAt = "created_at"
    }

    public init(
        method: PlatonicBridgeMethod,
        anchorDim: Int,
        textDim: Int,
        pairCount: Int,
        createdAt: String
    ) {
        self.method = method
        self.anchorDim = anchorDim
        self.textDim = textDim
        self.pairCount = pairCount
        self.createdAt = createdAt
    }
}

public struct PlatonicRetrievalMatch: Sendable, Codable, Equatable {
    public var index: Int
    public var text: String
    public var score: Float
    public var probability: Float

    public init(index: Int, text: String, score: Float, probability: Float) {
        self.index = index
        self.text = text
        self.score = score
        self.probability = probability
    }
}

public struct PlatonicRetrievalResult: Sendable, Codable, Equatable {
    public var matches: [PlatonicRetrievalMatch]
    public var confidenceMargin: Float
    public var usedCoarseIndex: Bool

    public init(matches: [PlatonicRetrievalMatch], confidenceMargin: Float, usedCoarseIndex: Bool) {
        self.matches = matches
        self.confidenceMargin = confidenceMargin
        self.usedCoarseIndex = usedCoarseIndex
    }
}

public enum PlatonicReasonMode: String, Sendable, Codable, Equatable, CaseIterable {
    case inContext = "in-context"
    case latentDecoder = "latent-decoder"
}

public struct PlatonicReasonRequest: Sendable, Codable, Equatable {
    public var bridgePath: String
    public var anchorPath: String
    public var anchorKey: String?
    public var prompt: String
    public var mode: PlatonicReasonMode = .inContext
    public var bankPath: String?
    public var bankEmbeddingsPath: String?
    public var decoderPath: String?
    public var topK: Int = 5
    public var eMeansClusters: Int?
    public var nprobe: Int = 4
    public var maxTokens: Int = 128
    public var temperature: Double = 0.0

    public init(
        bridgePath: String,
        anchorPath: String,
        prompt: String,
        mode: PlatonicReasonMode = .inContext
    ) {
        self.bridgePath = bridgePath
        self.anchorPath = anchorPath
        self.prompt = prompt
        self.mode = mode
    }
}

public struct PlatonicReasonResponse: Sendable, Codable, Equatable {
    public var mode: PlatonicReasonMode
    public var answer: String
    public var retrieval: [PlatonicRetrievalResult]
    public var bridgeCosine: Float
    public var bridgeLOORecallAt1: Float

    public init(
        mode: PlatonicReasonMode,
        answer: String,
        retrieval: [PlatonicRetrievalResult],
        bridgeCosine: Float,
        bridgeLOORecallAt1: Float
    ) {
        self.mode = mode
        self.answer = answer
        self.retrieval = retrieval
        self.bridgeCosine = bridgeCosine
        self.bridgeLOORecallAt1 = bridgeLOORecallAt1
    }
}

public struct PlatonicLatentDecoderConfig: Sendable, Codable, Equatable {
    public var latentDim: Int
    public var hiddenDim: Int
    public var prefixLength: Int
    public var projectorHiddenDim: Int?
    public var noiseSigma: Float?

    public init(
        latentDim: Int,
        hiddenDim: Int,
        prefixLength: Int,
        projectorHiddenDim: Int? = nil,
        noiseSigma: Float? = nil
    ) {
        self.latentDim = latentDim
        self.hiddenDim = hiddenDim
        self.prefixLength = prefixLength
        self.projectorHiddenDim = projectorHiddenDim
        self.noiseSigma = noiseSigma
    }
}

public struct PlatonicLatentDecoderTrainRequest: Sendable, Codable, Equatable {
    public var textsPath: String
    public var embeddingsPath: String?
    public var jepaAdapterPath: String?
    public var output: String
    public var prefixLength: Int = 4
    public var projectorHiddenDim: Int?
    public var iterations: Int = 50
    public var batchSize: Int = 4
    public var learningRate: Float = 1e-3
    public var maxSeqLen: Int = 128
    public var noiseSigma: Float?
    public var isCausal: Bool = false
    public var seed: UInt64 = 42

    public init(textsPath: String, output: String) {
        self.textsPath = textsPath
        self.output = output
    }
}

public struct PlatonicLatentDecoderTrainReport: Sendable, Codable, Equatable {
    public var losses: [Float]
    public var outputDirectory: String
    public var prefixLength: Int
    public var latentDim: Int
    public var sampleCount: Int

    public init(losses: [Float], outputDirectory: String, prefixLength: Int, latentDim: Int, sampleCount: Int) {
        self.losses = losses
        self.outputDirectory = outputDirectory
        self.prefixLength = prefixLength
        self.latentDim = latentDim
        self.sampleCount = sampleCount
    }
}

public struct PlatonicDecoderExample: Sendable, Codable, Equatable {
    public var text: String
    public var prompt: String
    public var completion: String

    public init(text: String, prompt: String, completion: String) {
        self.text = text
        self.prompt = prompt
        self.completion = completion
    }
}

public enum PlatonicPromptBuilder {
    public static func buildGroundedPrompt(question: String, retrieval: PlatonicRetrievalResult) -> String {
        var lines = [
            "Use the retrieved Platonic concept matches (confidence margin: \(String(format: "%.3f", Double(retrieval.confidenceMargin)))) to answer the question.",
            "",
            "Retrieved evidence:"
        ]
        for (idx, match) in retrieval.matches.enumerated() {
            let line = "[\(idx + 1)] (cosine=\(String(format: "%.3f", Double(match.score))), p=\(String(format: "%.3f", Double(match.probability)))) \(match.text)"
            lines.append(line)
        }
        lines.append("")
        lines.append("Question: \(question)")
        lines.append("Answer:")
        return lines.joined(separator: "\n")
    }

    public static func softmaxMargins(scores: [Float]) -> (probabilities: [Float], margin: Float) {
        guard !scores.isEmpty else { return ([], 0) }
        if scores.count == 1 { return ([1.0], max(0.0, scores[0])) }
        let maxVal = scores.max() ?? 0
        let exps = scores.map { exp(Double($0 - maxVal) * 10.0) }
        let total = max(exps.reduce(0, +), 1e-12)
        let probs = exps.map { Float($0 / total) }
        let sorted = scores.sorted(by: >)
        return (probs, sorted[0] - sorted[1])
    }

    public static func validate(_ request: PlatonicReasonRequest) throws(BasaltError) {
        guard !request.bridgePath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "platonic_reason: bridgePath must not be empty")
        }
        guard !request.anchorPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "platonic_reason: anchorPath must not be empty")
        }
        guard !request.prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "platonic_reason: prompt must not be empty")
        }
        guard (1 ... 64).contains(request.topK) else {
            throw .invalidRequestStructure(details: "platonic_reason: topK must be in 1...64")
        }
        guard (1 ... 2048).contains(request.maxTokens) else {
            throw .invalidRequestStructure(details: "platonic_reason: maxTokens must be in 1...2048")
        }
        guard request.temperature.isFinite, (0.0 ... 2.0).contains(request.temperature) else {
            throw .invalidRequestStructure(details: "platonic_reason: temperature must be in [0, 2]")
        }
        if let clusters = request.eMeansClusters, clusters < 1 {
            throw .invalidRequestStructure(details: "platonic_reason: eMeansClusters must be >= 1")
        }
        guard request.nprobe >= 1 else {
            throw .invalidRequestStructure(details: "platonic_reason: nprobe must be >= 1")
        }
        let trimmedBank = (request.bankPath ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        if request.mode == .inContext, trimmedBank.isEmpty {
            throw .invalidRequestStructure(details: "platonic_reason: in-context mode requires bankPath")
        }
        let trimmedDecoder = (request.decoderPath ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        if request.mode == .latentDecoder, trimmedDecoder.isEmpty {
            throw .invalidRequestStructure(details: "platonic_reason: latent-decoder mode requires decoderPath")
        }
    }

    public static func validate(_ request: PlatonicLatentDecoderTrainRequest) throws(BasaltError) {
        guard !request.textsPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "platonic_decoder: textsPath must not be empty")
        }
        guard !request.output.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "platonic_decoder: output must not be empty")
        }
        let hasEmbeddings = !(request.embeddingsPath ?? "").trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        let hasAdapter = !(request.jepaAdapterPath ?? "").trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        guard !(hasEmbeddings && hasAdapter) else {
            throw .invalidRequestStructure(details: "platonic_decoder: embeddingsPath and jepaAdapterPath are mutually exclusive")
        }
        guard (1 ... 64).contains(request.prefixLength) else {
            throw .invalidRequestStructure(details: "platonic_decoder: prefixLength must be in 1...64")
        }
        if let hidden = request.projectorHiddenDim, hidden < 1 {
            throw .invalidRequestStructure(details: "platonic_decoder: projectorHiddenDim must be >= 1")
        }
        guard (1 ... 10_000).contains(request.iterations) else {
            throw .invalidRequestStructure(details: "platonic_decoder: iterations must be in 1...10000")
        }
        guard (1 ... 128).contains(request.batchSize) else {
            throw .invalidRequestStructure(details: "platonic_decoder: batchSize must be in 1...128")
        }
        guard request.learningRate.isFinite, request.learningRate > 0, request.learningRate <= 1 else {
            throw .invalidRequestStructure(details: "platonic_decoder: learningRate must be in (0, 1]")
        }
        guard (8 ... 2048).contains(request.maxSeqLen) else {
            throw .invalidRequestStructure(details: "platonic_decoder: maxSeqLen must be in 8...2048")
        }
        if let sigma = request.noiseSigma, (!sigma.isFinite || sigma < 0) {
            throw .invalidRequestStructure(details: "platonic_decoder: noiseSigma must be finite and >= 0")
        }
    }

    public static func parseDecoderExamples(jsonl raw: String) throws(BasaltError) -> [PlatonicDecoderExample] {
        let lines = raw.split(whereSeparator: \.isNewline)
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        guard !lines.isEmpty else {
            throw .invalidRequestStructure(details: "platonic_decoder: texts JSONL is empty")
        }
        let decoder = JSONDecoder()
        var examples: [PlatonicDecoderExample] = []
        examples.reserveCapacity(lines.count)
        for (index, line) in lines.enumerated() {
            if let record = try? decoder.decode(RawDecoderRecord.self, from: Data(line.utf8)),
               let text = record.resolvedText {
                let prompt = (record.prompt?.trimmingCharacters(in: .whitespacesAndNewlines)).flatMap { $0.isEmpty ? nil : $0 }
                    ?? "Describe the concept:"
                let completion = (record.completion?.trimmingCharacters(in: .whitespacesAndNewlines)).flatMap { $0.isEmpty ? nil : $0 }
                    ?? text
                examples.append(PlatonicDecoderExample(text: text, prompt: prompt, completion: completion))
            } else if let plain = try? decoder.decode(String.self, from: Data(line.utf8)) {
                let trimmed = plain.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !trimmed.isEmpty else { continue }
                examples.append(PlatonicDecoderExample(text: trimmed, prompt: "Describe the concept:", completion: trimmed))
            } else {
                throw .invalidRequestStructure(details: "platonic_decoder: line \(index + 1) must be JSON string or {\"text\": ...}")
            }
        }
        guard !examples.isEmpty else {
            throw .invalidRequestStructure(details: "platonic_decoder: no valid examples found")
        }
        return examples
    }

    private struct RawDecoderRecord: Decodable {
        let text: String?
        let prompt: String?
        let completion: String?
        let views: [String]?

        var resolvedText: String? {
            let candidate = text ?? views?.first
            let trimmed = candidate?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            return trimmed.isEmpty ? nil : trimmed
        }
    }
}

public enum NpyHeaderValidator {
    public static let maxHeaderBytes = 1_048_576
    private static let magic: [UInt8] = [0x93, 0x4E, 0x55, 0x4D, 0x50, 0x59]

    public static func validate(
        prefix: Data,
        fileSize: Int,
        allow1D: Bool,
        label: String
    ) throws(BasaltError) {
        let base = prefix.startIndex
        guard prefix.count >= 10, fileSize >= 10, Array(prefix.prefix(6)) == magic else {
            throw .invalidRequestStructure(details: "platonic bridge: \(label) is not a valid .npy file")
        }
        let major = prefix[base + 6]
        let (headerOffset, headerLen) = try parseHeaderBounds(prefix: prefix, base: base, major: major, label: label)
        let dataOffset = headerOffset + headerLen
        guard headerLen <= maxHeaderBytes, dataOffset <= fileSize, dataOffset <= prefix.count else {
            throw .invalidRequestStructure(details: "platonic bridge: \(label) has out-of-bounds .npy header length \(headerLen)")
        }
        guard let header = String(data: prefix[base + headerOffset ..< base + dataOffset], encoding: .utf8) else {
            throw .invalidRequestStructure(details: "platonic bridge: \(label) has non-UTF8 .npy header")
        }
        let itemSize = try parseFloatItemSize(header: header, label: label)
        let dims = try parseShape(header: header, allow1D: allow1D, label: label)
        var elements = 1
        for dim in dims {
            let (next, overflow) = elements.multipliedReportingOverflow(by: dim)
            guard !overflow else {
                throw .invalidRequestStructure(details: "platonic bridge: \(label) .npy shape overflows")
            }
            elements = next
        }
        let (payloadBytes, byteOverflow) = elements.multipliedReportingOverflow(by: itemSize)
        guard !byteOverflow, payloadBytes <= fileSize - dataOffset else {
            throw .invalidRequestStructure(details: "platonic bridge: \(label) .npy payload is truncated or exceeds file size")
        }
    }

    private static func parseHeaderBounds(prefix: Data, base: Int, major: UInt8, label: String) throws(BasaltError) -> (Int, Int) {
        switch major {
        case 1:
            return (10, Int(prefix[base + 8]) | (Int(prefix[base + 9]) << 8))
        case 2, 3:
            guard prefix.count >= 12 else {
                throw .invalidRequestStructure(details: "platonic bridge: \(label) has truncated v\(major) .npy header")
            }
            let len = Int(prefix[base + 8]) | (Int(prefix[base + 9]) << 8)
                | (Int(prefix[base + 10]) << 16) | (Int(prefix[base + 11]) << 24)
            return (12, len)
        default:
            throw .invalidRequestStructure(details: "platonic bridge: \(label) has unsupported .npy version \(major)")
        }
    }

    private static func parseFloatItemSize(header: String, label: String) throws(BasaltError) -> Int {
        guard let range = header.range(of: #"'descr'\s*:\s*'([^']+)'"#, options: .regularExpression) else {
            throw .invalidRequestStructure(details: "platonic bridge: \(label) .npy header missing descr")
        }
        let slice = header[range]
        guard let lastQuote = slice.lastIndex(of: "'"),
              let prevQuote = slice[..<lastQuote].lastIndex(of: "'") else {
            throw .invalidRequestStructure(details: "platonic bridge: \(label) malformed .npy descr")
        }
        let descr = String(slice[slice.index(after: prevQuote) ..< lastQuote])
        switch descr {
        case "<f2", ">f2", "|f2", "=f2", "f2", "<V2", "|V2": return 2
        case "<f4", ">f4", "|f4", "=f4", "f4": return 4
        case "<f8", ">f8", "|f8", "=f8", "f8": return 8
        default:
            throw .invalidRequestStructure(details: "platonic bridge: \(label) has unsupported .npy dtype '\(descr)'")
        }
    }

    private static func parseShape(header: String, allow1D: Bool, label: String) throws(BasaltError) -> [Int] {
        guard let range = header.range(of: #"'shape'\s*:\s*\(([^)]*)\)"#, options: .regularExpression),
              let open = header[range].firstIndex(of: "("),
              let close = header[range].lastIndex(of: ")") else {
            throw .invalidRequestStructure(details: "platonic bridge: \(label) .npy header missing shape")
        }
        let body = header[header.index(after: open) ..< close]
        let tokens = body.split(separator: ",").map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
        let dims = try tokens.map { token throws(BasaltError) -> Int in
            guard let dim = Int(token), dim > 0 else {
                throw .invalidRequestStructure(details: "platonic bridge: \(label) has invalid .npy dimension '\(token)'")
            }
            return dim
        }
        let validRank = dims.count == 2 || (allow1D && dims.count == 1)
        guard validRank else {
            throw .invalidRequestStructure(details: "platonic bridge: \(label) must be a 2-D floating-point array")
        }
        return dims
    }
}
