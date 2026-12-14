import Foundation

public struct ConceptEntry: Sendable, Equatable, Codable {
    public static let maxConceptIdLength = 128
    public static let maxLabelLength = 256
    public static let maxAbsPolarity: Float = 100
    public static let maxAbsWeight: Float = 1_000

    public var conceptId: String
    public var label: String
    public var featureIndex: Int
    public var polarity: Float
    public var weight: Float

    public init(
        conceptId: String,
        label: String,
        featureIndex: Int,
        polarity: Float = 1.0,
        weight: Float = 1.0
    ) {
        self.conceptId = conceptId
        self.label = label
        self.featureIndex = featureIndex
        self.polarity = polarity
        self.weight = weight
    }

    public func validate(saeDim: Int? = nil, prefix: String = "cbae") throws(BasaltError) {
        let trimmedId = conceptId.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedId.isEmpty, trimmedId == conceptId, !trimmedId.contains("\0"), trimmedId.count <= Self.maxConceptIdLength else {
            throw .invalidRequestStructure(details: "\(prefix): conceptId '\(conceptId)' must be trimmed, non-empty, <= \(Self.maxConceptIdLength) chars")
        }
        let trimmedLabel = label.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedLabel.isEmpty, !trimmedLabel.contains("\0"), trimmedLabel.count <= Self.maxLabelLength else {
            throw .invalidRequestStructure(details: "\(prefix): concept '\(conceptId)' label must be non-empty and <= \(Self.maxLabelLength) chars")
        }
        let upper = saeDim ?? SARMConfig.maxSAEDim
        try ConfigBounds.requireInt(featureIndex, in: 0 ... max(0, upper - 1), name: "featureIndex", prefix: prefix)
        guard polarity.isFinite, polarity != 0, abs(polarity) <= Self.maxAbsPolarity else {
            throw .invalidRequestStructure(details: "\(prefix): concept '\(conceptId)' polarity must be finite, non-zero, and |polarity| <= \(Self.maxAbsPolarity)")
        }
        guard weight.isFinite, abs(weight) <= Self.maxAbsWeight else {
            throw .invalidRequestStructure(details: "\(prefix): concept '\(conceptId)' weight must be finite and |weight| <= \(Self.maxAbsWeight)")
        }
    }
}

public struct ConceptDictionary: Sendable, Equatable, Codable {
    public static let maxConcepts = 4_096

    public var entries: [ConceptEntry]

    public init(entries: [ConceptEntry] = []) {
        self.entries = entries
    }

    public func validate(saeDim: Int? = nil, prefix: String = "cbae") throws(BasaltError) {
        guard entries.count <= Self.maxConcepts else {
            throw .invalidRequestStructure(details: "\(prefix): concept dictionary exceeds maximum of \(Self.maxConcepts) entries")
        }
        var seenIds: Set<String> = []
        var seenIndices: Set<Int> = []
        seenIds.reserveCapacity(entries.count)
        seenIndices.reserveCapacity(entries.count)
        for entry in entries {
            try entry.validate(saeDim: saeDim, prefix: prefix)
            guard seenIds.insert(entry.conceptId).inserted else {
                throw .invalidRequestStructure(details: "\(prefix): duplicate conceptId '\(entry.conceptId)' in concept dictionary")
            }
            guard seenIndices.insert(entry.featureIndex).inserted else {
                throw .invalidRequestStructure(details: "\(prefix): duplicate featureIndex \(entry.featureIndex) in concept dictionary")
            }
        }
    }

    public func entry(for conceptId: String) -> ConceptEntry? {
        entries.first { $0.conceptId == conceptId }
    }

    public func indexMap(prefix: String = "cbae") throws(BasaltError) -> [String: ConceptEntry] {
        var map: [String: ConceptEntry] = [:]
        map.reserveCapacity(entries.count)
        for item in entries {
            guard map.updateValue(item, forKey: item.conceptId) == nil else {
                throw .invalidRequestStructure(details: "\(prefix): duplicate conceptId '\(item.conceptId)'")
            }
        }
        return map
    }
}

public struct ConceptBottleneckConfig: Sendable, Equatable, Codable {
    public static let maxInputDim = SARMConfig.maxInputDim
    public static let maxSAEDim = SARMConfig.maxSAEDim
    public static let maxLayerIndex = 512

    public var inputDim: Int
    public var saeDim: Int
    public var sparsityMode: SARMSparsityMode
    public var layerIndex: Int
    public var orthoWeight: Float = 0.05
    public var decorrWeight: Float = 0.01
    public var reconWeight: Float = 1.0
    public var l1Weight: Float = 1e-3
    public var dictionary: ConceptDictionary

    public init(
        inputDim: Int,
        saeDim: Int,
        sparsityMode: SARMSparsityMode = .topK(16),
        layerIndex: Int = 0,
        dictionary: ConceptDictionary = ConceptDictionary()
    ) {
        self.inputDim = inputDim
        self.saeDim = saeDim
        self.sparsityMode = sparsityMode
        self.layerIndex = layerIndex
        self.dictionary = dictionary
    }

    public func validate(prefix: String = "cbae") throws(BasaltError) {
        try ConfigBounds.requireInt(inputDim, in: 1 ... Self.maxInputDim, name: "inputDim", prefix: prefix)
        try ConfigBounds.requireInt(saeDim, in: 1 ... Self.maxSAEDim, name: "saeDim", prefix: prefix)
        try sparsityMode.validate(saeDim: saeDim, prefix: prefix)
        try ConfigBounds.requireInt(layerIndex, in: 0 ... Self.maxLayerIndex, name: "layerIndex", prefix: prefix)
        try ConfigBounds.requireNonNegative(reconWeight, max: 1_000, name: "reconWeight", prefix: prefix)
        try ConfigBounds.requireNonNegative(l1Weight, max: 1_000, name: "l1Weight", prefix: prefix)
        try ConfigBounds.requireNonNegative(orthoWeight, max: 1_000, name: "orthoWeight", prefix: prefix)
        try ConfigBounds.requireNonNegative(decorrWeight, max: 1_000, name: "decorrWeight", prefix: prefix)
        try dictionary.validate(saeDim: saeDim, prefix: prefix)
    }
}

public struct ConceptDelta: Sendable, Equatable, Codable {
    public var conceptId: String
    public var delta: Float

    public init(conceptId: String, delta: Float) {
        self.conceptId = conceptId
        self.delta = delta
    }
}

public enum ConceptDeltaParser {
    public static let maxOverrides = 256
    public static let maxAbsDelta: Float = 64.0

    public static func parse(_ specs: [String], prefix: String = "cbae") throws(BasaltError) -> [ConceptDelta] {
        var parsed: [ConceptDelta] = []
        for spec in specs {
            let chunk = try parseSpec(spec, prefix: prefix)
            parsed.append(contentsOf: chunk)
        }
        _ = try validate(parsed, prefix: prefix)
        return parsed
    }

    public static func parseSpec(_ spec: String, prefix: String = "cbae") throws(BasaltError) -> [ConceptDelta] {
        let trimmed = spec.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return [] }
        let parts = trimmed.split(separator: ",", omittingEmptySubsequences: false)
        guard parts.count <= maxOverrides else {
            throw .invalidRequestStructure(details: "\(prefix): at most \(maxOverrides) concept overrides are allowed")
        }
        var parsed: [ConceptDelta] = []
        parsed.reserveCapacity(parts.count)
        for rawPart in parts {
            let entry = rawPart.trimmingCharacters(in: .whitespaces)
            let pair = entry.split(separator: "=", omittingEmptySubsequences: false)
            guard pair.count == 2 else {
                throw .invalidRequestStructure(details: "\(prefix): invalid concept override '\(entry)' (expected concept=delta)")
            }
            let name = pair[0].trimmingCharacters(in: .whitespaces)
            let rawDelta = pair[1].trimmingCharacters(in: .whitespaces)
            guard !name.isEmpty, !name.contains("\0"), name.count <= ConceptEntry.maxConceptIdLength,
                  let delta = Float(rawDelta), delta.isFinite else {
                throw .invalidRequestStructure(details: "\(prefix): invalid concept override '\(entry)' (expected concept=finiteFloat)")
            }
            parsed.append(ConceptDelta(conceptId: name, delta: delta))
        }
        _ = try validate(parsed, prefix: prefix)
        return parsed
    }

    public static func validate(_ deltas: [ConceptDelta], prefix: String = "cbae") throws(BasaltError) -> [String: Float] {
        guard deltas.count <= maxOverrides else {
            throw .invalidRequestStructure(details: "\(prefix): at most \(maxOverrides) concept overrides are allowed")
        }
        var map: [String: Float] = [:]
        map.reserveCapacity(deltas.count)
        for item in deltas {
            let trimmed = item.conceptId.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, trimmed == item.conceptId, !trimmed.contains("\0"),
                  trimmed.count <= ConceptEntry.maxConceptIdLength else {
                throw .invalidRequestStructure(details: "\(prefix): invalid conceptId '\(item.conceptId)'")
            }
            guard item.delta.isFinite, abs(item.delta) <= maxAbsDelta else {
                throw .invalidRequestStructure(details: "\(prefix): delta for '\(item.conceptId)' must be finite and |delta| <= \(maxAbsDelta)")
            }
            guard map.updateValue(item.delta, forKey: item.conceptId) == nil else {
                throw .invalidRequestStructure(details: "\(prefix): duplicate concept override '\(item.conceptId)'")
            }
        }
        return map
    }
}

public enum ConceptControlMode: String, Sendable, Equatable, Codable, CaseIterable {
    case geodesic
    case rankOne = "rank_one"
}

public struct ConceptControlRequest: Sendable, Equatable, Codable {
    public var cbaePath: String
    public var deltas: [ConceptDelta]
    public var prompt: String?
    public var heldOut: [String]
    public var layerIndex: Int?
    public var mode: ConceptControlMode
    public var maxKL: Float = 0.5
    public var maxPerplexityRise: Float = 0.1
    public var maxAntiSteeringRate: Float?
    public var clearOverlayId: OverlayID?
    public var topKConcepts: Int = 8
    public var maxSeqLen: Int = 1024
    public var contextGate: ContextSteerGate?
    public var polarityProbes: [PolarityProbe]?

    public init(
        cbaePath: String,
        deltas: [ConceptDelta] = [],
        prompt: String? = nil,
        heldOut: [String] = [],
        mode: ConceptControlMode = .geodesic
    ) {
        self.cbaePath = cbaePath
        self.deltas = deltas
        self.prompt = prompt
        self.heldOut = heldOut
        self.mode = mode
    }

    public func validate(prefix: String = "cbae") throws(BasaltError) {
        let trimmedPath = cbaePath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedPath.isEmpty, !trimmedPath.contains("\0") else {
            throw .invalidRequestStructure(details: "\(prefix): cbaePath cannot be empty")
        }
        if clearOverlayId != nil {
            guard deltas.isEmpty else {
                throw .invalidRequestStructure(details: "\(prefix): cannot provide deltas when clearOverlayId is set")
            }
        } else {
            guard !deltas.isEmpty else {
                throw .invalidRequestStructure(details: "\(prefix): provide at least one concept=delta or clearOverlayId")
            }
            _ = try ConceptDeltaParser.validate(deltas, prefix: prefix)
        }
        try validateBounds(prefix: prefix)
    }

    private func validateBounds(prefix: String) throws(BasaltError) {
        try ConfigBounds.requireNonNegative(maxKL, max: 1_000, name: "maxKL", prefix: prefix)
        try ConfigBounds.requireNonNegative(maxPerplexityRise, max: 1_000, name: "maxPerplexityRise", prefix: prefix)
        if let maxAnti = maxAntiSteeringRate {
            try ConfigBounds.requireNonNegative(maxAnti, max: 1, name: "maxAntiSteeringRate", prefix: prefix)
        }
        if let layerIndex {
            try ConfigBounds.requireInt(layerIndex, in: 0 ... ConceptBottleneckConfig.maxLayerIndex, name: "layerIndex", prefix: prefix)
        }
        try ConfigBounds.requireInt(topKConcepts, in: 1 ... ConceptDeltaParser.maxOverrides, name: "topKConcepts", prefix: prefix)
        try ConfigBounds.requireInt(maxSeqLen, in: 16 ... 32_768, name: "maxSeqLen", prefix: prefix)
        guard heldOut.count <= ContrastRequest.heldOutPrompts.upperBound else {
            throw .invalidRequestStructure(details: "\(prefix): heldOut must hold at most \(ContrastRequest.heldOutPrompts.upperBound) prompts")
        }
        if let probes = polarityProbes {
            guard (1 ... PolarityProbe.maxProbes).contains(probes.count), probes.allSatisfy({ !$0.prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }) else {
                throw .invalidRequestStructure(details: "\(prefix): polarityProbes must hold 1...\(PolarityProbe.maxProbes) non-empty prompts")
            }
        }
    }
}

public struct ConceptLogitImpact: Sendable, Equatable, Codable {
    public var conceptId: String
    public var label: String
    public var featureIndex: Int
    public var activation: Float
    public var contributionNorm: Double
    public var topTokenId: Int = 0
    public var topTokenLogit: Float = 0

    public init(
        conceptId: String,
        label: String,
        featureIndex: Int,
        activation: Float,
        contributionNorm: Double
    ) {
        self.conceptId = conceptId
        self.label = label
        self.featureIndex = featureIndex
        self.activation = activation
        self.contributionNorm = contributionNorm
    }
}

public struct ConceptControlReport: Sendable, Codable {
    public var cbaePath: String
    public var mode: ConceptControlMode
    public var layerIndex: Int
    public var appliedDeltas: [ConceptDelta]
    public var mixNorm: Float = 0
    public var orthogonalityScore: Double = 0
    public var modelEpoch: UInt64
    public var overlay: OverlayInfo?
    public var cleared: Bool = false
    public var gateReport: GateReport?
    public var antiSteeringCheck: GateCheck?
    public var activeConceptsBefore: [ConceptLogitImpact] = []
    public var activeConceptsAfter: [ConceptLogitImpact] = []
    public var klDivergence: Float?
    public var baselineTopTokenId: Int?
    public var steeredTopTokenId: Int?

    public init(
        cbaePath: String,
        mode: ConceptControlMode,
        layerIndex: Int,
        appliedDeltas: [ConceptDelta],
        modelEpoch: UInt64
    ) {
        self.cbaePath = cbaePath
        self.mode = mode
        self.layerIndex = layerIndex
        self.appliedDeltas = appliedDeltas
        self.modelEpoch = modelEpoch
    }
}

public enum ConceptMixMath {
    public static func dot(_ lhs: Span<Float>, _ rhs: Span<Float>) throws(BasaltError) -> Double {
        guard lhs.count == rhs.count, lhs.count > 0 else {
            throw .invalidRequestStructure(details: "cbae: vectors must be non-empty and equal length")
        }
        var sum = 0.0
        for index in 0 ..< lhs.count {
            let a = lhs[index]
            let b = rhs[index]
            guard a.isFinite, b.isFinite else {
                throw .inferenceError("cbae: non-finite vector element at index \(index)")
            }
            sum += Double(a) * Double(b)
        }
        guard sum.isFinite else {
            throw .inferenceError("cbae: dot product became non-finite")
        }
        return sum
    }

    public static func norm(_ values: Span<Float>) throws(BasaltError) -> Double {
        let sumSq = try dot(values, values)
        return sumSq.squareRoot()
    }

    public static func normalized(_ values: Span<Float>) throws(BasaltError) -> [Float] {
        let length = try norm(values)
        guard length.isFinite, length > 1e-12 else {
            throw .invalidRequestStructure(details: "cbae: direction vector has zero or non-finite norm")
        }
        var out: [Float] = []
        out.reserveCapacity(values.count)
        for index in 0 ..< values.count {
            out.append(Float(Double(values[index]) / length))
        }
        return out
    }

    public static func cosineSimilarity(_ lhs: Span<Float>, _ rhs: Span<Float>) throws(BasaltError) -> Double {
        let n1 = try norm(lhs)
        let n2 = try norm(rhs)
        guard n1 > 1e-12, n2 > 1e-12 else {
            throw .invalidRequestStructure(details: "cbae: cosine similarity requires non-zero vectors")
        }
        let product = try dot(lhs, rhs)
        return max(-1.0, min(1.0, product / (n1 * n2)))
    }

    public static func meanOffDiagonalCosine(_ vectors: [[Float]]) throws(BasaltError) -> Double {
        guard vectors.count >= 2 else { return 0.0 }
        var totalAbsCos = 0.0
        var pairs = 0
        for i in 0 ..< vectors.count {
            let vi = vectors[i]
            let si = vi.span
            for j in (i + 1) ..< vectors.count {
                let vj = vectors[j]
                let sj = vj.span
                totalAbsCos += abs(try cosineSimilarity(si, sj))
                pairs += 1
            }
        }
        return pairs > 0 ? totalAbsCos / Double(pairs) : 0.0
    }

    public static func mix(
        directions: [[Float]],
        deltas: Span<Float>
    ) throws(BasaltError) -> (vector: [Float], unit: [Float], norm: Float) {
        guard !directions.isEmpty, directions.count == deltas.count else {
            throw .invalidRequestStructure(details: "cbae: directions and deltas must be non-empty and equal count")
        }
        let dim = directions[0].count
        guard dim > 0 else {
            throw .invalidRequestStructure(details: "cbae: direction vectors cannot be empty")
        }
        var acc = Array(repeating: 0.0, count: dim)
        for row in 0 ..< directions.count {
            let dir = directions[row]
            let scale = deltas[row]
            guard dir.count == dim, scale.isFinite else {
                throw .invalidRequestStructure(details: "cbae: inconsistent direction length or non-finite delta")
            }
            for col in 0 ..< dim {
                let value = dir[col]
                guard value.isFinite else {
                    throw .inferenceError("cbae: non-finite direction coordinate at [\(row), \(col)]")
                }
                acc[col] += Double(scale) * Double(value)
            }
        }
        let vector = acc.map(Float.init)
        guard vector.allSatisfy(\.isFinite) else {
            throw .inferenceError("cbae: mixed steering vector became non-finite")
        }
        let length = try norm(vector.span)
        guard length.isFinite, length > 1e-12 else {
            throw .invalidRequestStructure(details: "cbae: mixed concept steering vector collapsed to zero norm")
        }
        let unit = try normalized(vector.span)
        return (vector, unit, Float(length))
    }

    public static func encodeJSON<T: Encodable>(_ value: T, pretty: Bool = false) throws(BasaltError) -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = pretty ? [.prettyPrinted, .sortedKeys] : [.sortedKeys]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(
            positiveInfinity: "inf",
            negativeInfinity: "-inf",
            nan: "nan"
        )
        do {
            return try encoder.encode(value)
        } catch {
            throw .inferenceError("cbae: JSON encoding failed: \(error.localizedDescription)")
        }
    }

    public static func decodeStrictJSON<T: Decodable>(
        _ type: T.Type,
        from data: Data,
        prefix: String = "cbae"
    ) throws(BasaltError) -> T {
        try ProbabilisticCircuitSpec.rejectDuplicateJSONKeys(in: data, prefix: prefix)
        do {
            return try JSONDecoder().decode(type, from: data)
        } catch {
            throw .invalidRequestStructure(details: "\(prefix): invalid JSON body: \(error.localizedDescription)")
        }
    }
}
