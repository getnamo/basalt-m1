import Foundation

public enum ExplainabilityLimits: Sendable {
    public static let maxFeatures = 1024
    public static let maxOrder = 3
    public static let minBudget = 2
    public static let maxBudget = 16_384
    public static let maxModelBudget = 512
    public static let maxFrontierSize = 4_096
    public static let maxObservations = 16_384
    public static let maxTopK = 512
    public static let maxTreeCount = 128
    public static let maxTreeDepth = 12
    public static let maxNodeVisits = 200_000
    public static let maxSpans = 64
    public static let maxPromptCharacters = 32_768
    public static let maxGameFileBytes = 2 * 1024 * 1024
    public static let interactionsBodyLimit = 2 * 1024 * 1024
    public static let exactEnumerationMaxFeatures = 12
}

public struct CoalitionMask: Sendable, Hashable, Comparable, Codable {
    private static let wordCapacity = 16
    private var words: InlineArray<16, UInt64>
    public let featureCount: Int

    public init(featureCount: Int) {
        let clamped = max(0, min(featureCount, ExplainabilityLimits.maxFeatures))
        self.featureCount = clamped
        self.words = InlineArray<16, UInt64>(repeating: 0)
    }

    public init(featureCount: Int, indices: some Sequence<Int>) {
        self.init(featureCount: featureCount)
        for index in indices {
            insert(index)
        }
    }

    public static func empty(featureCount: Int) -> CoalitionMask {
        CoalitionMask(featureCount: featureCount)
    }

    public static func full(featureCount: Int) -> CoalitionMask {
        var mask = CoalitionMask(featureCount: featureCount)
        let fullWords = mask.featureCount / 64
        for word in 0 ..< fullWords {
            mask.words[word] = UInt64.max
        }
        let remainder = mask.featureCount % 64
        if remainder > 0, fullWords < Self.wordCapacity {
            mask.words[fullWords] = (UInt64(1) << UInt64(remainder)) &- 1
        }
        return mask
    }

    public static func fromBitmask(_ bits: UInt64, featureCount: Int) -> CoalitionMask {
        var mask = CoalitionMask(featureCount: featureCount)
        if mask.featureCount >= 64 {
            mask.words[0] = bits
        } else if mask.featureCount > 0 {
            mask.words[0] = bits & ((UInt64(1) << UInt64(mask.featureCount)) &- 1)
        }
        return mask
    }

    public func contains(_ index: Int) -> Bool {
        guard index >= 0, index < featureCount else { return false }
        return (words[index >> 6] & (UInt64(1) << UInt64(index & 63))) != 0
    }

    public mutating func insert(_ index: Int) {
        guard index >= 0, index < featureCount else { return }
        words[index >> 6] |= (UInt64(1) << UInt64(index & 63))
    }

    public mutating func remove(_ index: Int) {
        guard index >= 0, index < featureCount else { return }
        words[index >> 6] &= ~(UInt64(1) << UInt64(index & 63))
    }

    public func inserting(_ index: Int) -> CoalitionMask {
        var copy = self
        copy.insert(index)
        return copy
    }

    public func complement() -> CoalitionMask {
        var result = CoalitionMask(featureCount: featureCount)
        let fullWords = featureCount / 64
        for word in 0 ..< fullWords {
            result.words[word] = ~words[word]
        }
        let remainder = featureCount % 64
        if remainder > 0, fullWords < Self.wordCapacity {
            let validMask = (UInt64(1) << UInt64(remainder)) &- 1
            result.words[fullWords] = (~words[fullWords]) & validMask
        }
        return result
    }

    public var count: Int {
        let activeWords = (featureCount + 63) / 64
        var total = 0
        for word in 0 ..< activeWords {
            total += words[word].nonzeroBitCount
        }
        return total
    }

    public var isEmpty: Bool { count == 0 }
    public var isFull: Bool { count == featureCount }

    public var activeIndices: [Int] {
        var result: [Int] = []
        result.reserveCapacity(count)
        let activeWords = (featureCount + 63) / 64
        for word in 0 ..< activeWords {
            var remaining = words[word]
            let base = word * 64
            while remaining != 0 {
                let bit = remaining.trailingZeroBitCount
                result.append(base + bit)
                remaining &= remaining &- 1
            }
        }
        return result
    }

    public func isSuperset(of subset: InteractionSubset) -> Bool {
        for index in subset.indices where !contains(index) {
            return false
        }
        return true
    }

    public func intersectionCount(with subset: InteractionSubset) -> Int {
        var hits = 0
        for index in subset.indices where contains(index) {
            hits += 1
        }
        return hits
    }

    public func walshParity(for subset: InteractionSubset) -> Double {
        let missing = subset.order - intersectionCount(with: subset)
        return (missing & 1) == 0 ? 1.0 : -1.0
    }

    public static func == (lhs: CoalitionMask, rhs: CoalitionMask) -> Bool {
        guard lhs.featureCount == rhs.featureCount else { return false }
        let activeWords = (lhs.featureCount + 63) / 64
        for word in 0 ..< activeWords where lhs.words[word] != rhs.words[word] {
            return false
        }
        return true
    }

    public static func < (lhs: CoalitionMask, rhs: CoalitionMask) -> Bool {
        if lhs.featureCount != rhs.featureCount {
            return lhs.featureCount < rhs.featureCount
        }
        let activeWords = (lhs.featureCount + 63) / 64
        for word in 0 ..< activeWords where lhs.words[word] != rhs.words[word] {
            return lhs.words[word] < rhs.words[word]
        }
        return false
    }

    public func hash(into hasher: inout Hasher) {
        hasher.combine(featureCount)
        let activeWords = (featureCount + 63) / 64
        for word in 0 ..< activeWords {
            hasher.combine(words[word])
        }
    }

    private enum CodingKeys: String, CodingKey {
        case featureCount
        case indices
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let count = try container.decode(Int.self, forKey: .featureCount)
        guard (1 ... ExplainabilityLimits.maxFeatures).contains(count) else {
            throw DecodingError.dataCorruptedError(
                forKey: .featureCount, in: container,
                debugDescription: "featureCount must be in 1...\(ExplainabilityLimits.maxFeatures)"
            )
        }
        let indices = try container.decode([Int].self, forKey: .indices)
        var mask = CoalitionMask(featureCount: count)
        for index in indices {
            guard (0 ..< count).contains(index), !mask.contains(index) else {
                throw DecodingError.dataCorruptedError(
                    forKey: .indices, in: container,
                    debugDescription: "indices must be unique values in 0..<\(count)"
                )
            }
            mask.insert(index)
        }
        self = mask
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(featureCount, forKey: .featureCount)
        try container.encode(activeIndices, forKey: .indices)
    }
}

public struct InteractionSubset: Sendable, Hashable, Comparable, Codable {
    public let indices: [Int]
    public var order: Int { indices.count }

    public init(_ indices: [Int]) {
        self.indices = Array(Set(indices.filter { $0 >= 0 })).sorted()
    }

    public init(validatedSortedUnique indices: [Int]) {
        self.indices = indices
    }

    public func contains(_ index: Int) -> Bool {
        indices.contains(index)
    }

    public func isSubset(of other: InteractionSubset) -> Bool {
        guard indices.count <= other.indices.count else { return false }
        var i = 0
        var j = 0
        while i < indices.count, j < other.indices.count {
            if indices[i] == other.indices[j] {
                i += 1
                j += 1
            } else if indices[i] > other.indices[j] {
                j += 1
            } else {
                return false
            }
        }
        return i == indices.count
    }

    public static func < (lhs: InteractionSubset, rhs: InteractionSubset) -> Bool {
        if lhs.indices.count != rhs.indices.count {
            return lhs.indices.count < rhs.indices.count
        }
        for (a, b) in zip(lhs.indices, rhs.indices) where a != b {
            return a < b
        }
        return false
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.singleValueContainer()
        let raw = try container.decode([Int].self)
        guard !raw.isEmpty else {
            throw DecodingError.dataCorruptedError(in: container, debugDescription: "InteractionSubset cannot be empty")
        }
        let uniqueSorted = Array(Set(raw)).sorted()
        guard uniqueSorted.count == raw.count, let first = uniqueSorted.first, first >= 0 else {
            throw DecodingError.dataCorruptedError(in: container, debugDescription: "InteractionSubset must contain unique non-negative indices")
        }
        self.indices = uniqueSorted
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(indices)
    }
}

public enum CoalitionKernel: Sendable, Equatable, Hashable, Codable {
    case shapley
    case banzhaf(p: Double = 0.5)

    public func validate() throws(BasaltError) {
        switch self {
        case .shapley:
            return
        case .banzhaf(let p):
            guard p.isFinite, p > 0.0, p < 1.0 else {
                throw .invalidRequestStructure(details: "banzhaf kernel probability p must be finite and in (0, 1)")
            }
        }
    }
}

public enum InteractionIndexKind: String, Sendable, Equatable, Hashable, Codable, CaseIterable {
    case shapley
    case sii
    case kSII = "k_sii"
    case faithSHAP = "faith_shap"
    case banzhaf
}

public struct CoalitionObservation: Sendable, Equatable, Codable {
    public var mask: CoalitionMask
    public var value: Double
    public var weight: Double

    public init(mask: CoalitionMask, value: Double, weight: Double = 1.0) {
        self.mask = mask
        self.value = value
        self.weight = weight
    }
}

public struct CoalitionSamplingPlan: Sendable, Equatable {
    public var featureCount: Int
    public var coalitions: [CoalitionMask]
    public var weights: [Double]
    public var isExact: Bool
    public var paired: Bool

    public init(
        featureCount: Int,
        coalitions: [CoalitionMask],
        weights: [Double],
        isExact: Bool,
        paired: Bool
    ) {
        self.featureCount = featureCount
        self.coalitions = coalitions
        self.weights = weights
        self.isExact = isExact
        self.paired = paired
    }
}

public protocol CoalitionGame: Sendable {
    var featureCount: Int { get }
    func evaluate(_ coalitions: [CoalitionMask]) async throws(BasaltError) -> [Double]
}

public protocol SyncCoalitionGame: Sendable {
    var featureCount: Int { get }
    func evaluate(_ coalition: CoalitionMask) throws(BasaltError) -> Double
}

extension SyncCoalitionGame {
    public func evaluate(_ coalitions: [CoalitionMask]) throws(BasaltError) -> [Double] {
        var values: [Double] = []
        values.reserveCapacity(coalitions.count)
        for coalition in coalitions {
            let v = try evaluate(coalition)
            guard v.isFinite else {
                throw .invalidRequestStructure(details: "coalition game returned non-finite value")
            }
            values.append(v)
        }
        return values
    }
}

public struct TabularCoalitionGame: SyncCoalitionGame, CoalitionGame, Sendable {
    public let featureCount: Int
    private let table: [CoalitionMask: Double]

    public init(featureCount: Int, observations: [CoalitionObservation]) throws(BasaltError) {
        guard (1 ... ExplainabilityLimits.maxFeatures).contains(featureCount) else {
            throw .invalidRequestStructure(details: "featureCount must be in 1...\(ExplainabilityLimits.maxFeatures)")
        }
        var map: [CoalitionMask: Double] = [:]
        map.reserveCapacity(observations.count)
        for obs in observations {
            guard obs.mask.featureCount == featureCount else {
                throw .invalidRequestStructure(details: "observation mask featureCount does not match game featureCount \(featureCount)")
            }
            guard obs.value.isFinite else {
                throw .invalidRequestStructure(details: "coalition observation contains non-finite value")
            }
            map[obs.mask] = obs.value
        }
        self.featureCount = featureCount
        self.table = map
    }

    public func evaluate(_ coalition: CoalitionMask) throws(BasaltError) -> Double {
        guard let value = table[coalition] else {
            throw .invalidRequestStructure(details: "coalition mask missing from tabular game")
        }
        return value
    }

    public func evaluate(_ coalitions: [CoalitionMask]) async throws(BasaltError) -> [Double] {
        try (self as any SyncCoalitionGame).evaluate(coalitions)
    }
}

public struct InteractionEntry: Sendable, Equatable, Codable {
    public var subset: InteractionSubset
    public var value: Double
    public var label: String?

    public init(subset: InteractionSubset, value: Double, label: String? = nil) {
        self.subset = subset
        self.value = value
        self.label = label
    }
}

public struct InteractionExplanation: Sendable, Equatable, Codable {
    public var featureCount: Int
    public var baselineValue: Double
    public var grandCoalitionValue: Double
    public var index: InteractionIndexKind
    public var maxOrder: Int
    public var entries: [InteractionEntry]
    public var efficiencyError: Double
    public var evaluationsUsed: Int
    public var isExact: Bool
    public var conditionNumberEstimate: Double?
    public var ridgeApplied: Double
    public var msrReport: MSRReport?

    public init(
        featureCount: Int,
        baselineValue: Double,
        grandCoalitionValue: Double,
        index: InteractionIndexKind,
        maxOrder: Int,
        entries: [InteractionEntry]
    ) {
        self.featureCount = featureCount
        self.baselineValue = baselineValue
        self.grandCoalitionValue = grandCoalitionValue
        self.index = index
        self.maxOrder = maxOrder
        self.entries = entries
        self.efficiencyError = 0.0
        self.evaluationsUsed = 0
        self.isExact = false
        self.conditionNumberEstimate = nil
        self.ridgeApplied = 0.0
        self.msrReport = nil
    }

    public func withDiagnostics(
        efficiencyError: Double,
        evaluationsUsed: Int,
        isExact: Bool,
        conditionNumberEstimate: Double? = nil,
        ridgeApplied: Double = 0.0,
        msrReport: MSRReport? = nil
    ) -> InteractionExplanation {
        var copy = self
        copy.efficiencyError = efficiencyError
        copy.evaluationsUsed = evaluationsUsed
        copy.isExact = isExact
        copy.conditionNumberEstimate = conditionNumberEstimate
        copy.ridgeApplied = ridgeApplied
        copy.msrReport = msrReport
        return copy
    }

    public func value(for subset: InteractionSubset) -> Double {
        entries.first { $0.subset == subset }?.value ?? 0.0
    }

    public func rankedInteractions(limit: Int? = nil) -> [InteractionEntry] {
        let sorted = entries.sorted { lhs, rhs in
            let la = abs(lhs.value)
            let ra = abs(rhs.value)
            if la != ra { return la > ra }
            if lhs.value != rhs.value { return lhs.value > rhs.value }
            return lhs.subset < rhs.subset
        }
        guard let limit else { return sorted }
        return Array(sorted.prefix(max(0, limit)))
    }
}
