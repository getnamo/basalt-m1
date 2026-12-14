import Foundation

public enum InteractionFrontier: Sendable, Equatable, Hashable, Codable {
    case full(order: Int)
    case odd(maxOrder: Int)
    case bipartite(left: [Int], right: [Int], includeMainEffects: Bool)
    case custom([InteractionSubset])

    public var maxOrder: Int {
        switch self {
        case .full(let order): order
        case .odd(let maxOrder): maxOrder
        case .bipartite: 2
        case .custom(let subsets): subsets.map(\.order).max() ?? 0
        }
    }

    public func subsets(
        featureCount: Int,
        maxCount: Int = ExplainabilityLimits.maxFrontierSize
    ) throws(BasaltError) -> [InteractionSubset] {
        guard (1 ... ExplainabilityLimits.maxFeatures).contains(featureCount) else {
            throw .invalidRequestStructure(details: "featureCount must be in 1...\(ExplainabilityLimits.maxFeatures)")
        }
        switch self {
        case .full(let order):
            return try Self.fullSubsets(featureCount: featureCount, order: order, maxCount: maxCount)
        case .odd(let maxOrder):
            return try Self.oddSubsets(featureCount: featureCount, maxOrder: maxOrder, maxCount: maxCount)
        case .bipartite(let left, let right, let includeMainEffects):
            return try Self.bipartiteSubsets(
                featureCount: featureCount, left: left, right: right,
                includeMainEffects: includeMainEffects, maxCount: maxCount
            )
        case .custom(let raw):
            return try Self.customSubsets(raw, featureCount: featureCount, maxCount: maxCount)
        }
    }
}

extension InteractionFrontier {
    private static func fullSubsets(featureCount: Int, order: Int, maxCount: Int) throws(BasaltError) -> [InteractionSubset] {
        guard (1 ... ExplainabilityLimits.maxOrder).contains(order) else {
            throw .invalidRequestStructure(details: "interaction order must be in 1...\(ExplainabilityLimits.maxOrder)")
        }
        let cappedOrder = min(order, featureCount)
        var out: [InteractionSubset] = []
        for size in 1 ... cappedOrder {
            try appendCombinations(featureCount: featureCount, size: size, maxCount: maxCount, into: &out)
        }
        return out
    }

    private static func oddSubsets(featureCount: Int, maxOrder: Int, maxCount: Int) throws(BasaltError) -> [InteractionSubset] {
        guard maxOrder == 1 || maxOrder == 3 else {
            throw .invalidRequestStructure(details: "odd frontier maxOrder must be 1 or 3")
        }
        var out: [InteractionSubset] = []
        try appendCombinations(featureCount: featureCount, size: 1, maxCount: maxCount, into: &out)
        if maxOrder >= 3, featureCount >= 3 {
            try appendCombinations(featureCount: featureCount, size: 3, maxCount: maxCount, into: &out)
        }
        return out
    }

    private static func bipartiteSubsets(
        featureCount: Int,
        left: [Int],
        right: [Int],
        includeMainEffects: Bool,
        maxCount: Int
    ) throws(BasaltError) -> [InteractionSubset] {
        let leftUnique = Array(Set(left)).sorted()
        let rightUnique = Array(Set(right)).sorted()
        guard !leftUnique.isEmpty, !rightUnique.isEmpty else {
            throw .invalidRequestStructure(details: "bipartite frontier requires non-empty left and right feature index sets")
        }
        guard leftUnique.allSatisfy({ (0 ..< featureCount).contains($0) }),
              rightUnique.allSatisfy({ (0 ..< featureCount).contains($0) }) else {
            throw .invalidRequestStructure(details: "bipartite frontier indices must lie in 0..<\(featureCount)")
        }
        var seen: Set<InteractionSubset> = []
        if includeMainEffects {
            for idx in leftUnique + rightUnique {
                seen.insert(InteractionSubset(validatedSortedUnique: [idx]))
            }
        }
        for l in leftUnique {
            for r in rightUnique where l != r {
                let pair = l < r ? [l, r] : [r, l]
                seen.insert(InteractionSubset(validatedSortedUnique: pair))
                if seen.count > maxCount {
                    throw .invalidRequestStructure(details: "frontier exceeds limit of \(maxCount) subsets")
                }
            }
        }
        guard !seen.isEmpty else {
            throw .invalidRequestStructure(details: "bipartite frontier produced no valid subsets")
        }
        return seen.sorted()
    }

    private static func customSubsets(
        _ raw: [InteractionSubset],
        featureCount: Int,
        maxCount: Int
    ) throws(BasaltError) -> [InteractionSubset] {
        guard !raw.isEmpty else {
            throw .invalidRequestStructure(details: "custom frontier must be non-empty")
        }
        var unique: Set<InteractionSubset> = []
        for subset in raw {
            guard !subset.indices.isEmpty, subset.order <= ExplainabilityLimits.maxOrder else {
                throw .invalidRequestStructure(details: "custom frontier subset order must be in 1...\(ExplainabilityLimits.maxOrder)")
            }
            guard subset.indices.allSatisfy({ (0 ..< featureCount).contains($0) }) else {
                throw .invalidRequestStructure(details: "custom frontier subset index out of range 0..<\(featureCount)")
            }
            unique.insert(subset)
            if unique.count > maxCount {
                throw .invalidRequestStructure(details: "frontier exceeds limit of \(maxCount) subsets")
            }
        }
        return unique.sorted()
    }

    private static func appendCombinations(
        featureCount: Int,
        size: Int,
        maxCount: Int,
        into out: inout [InteractionSubset]
    ) throws(BasaltError) {
        if size == 1 {
            guard out.count + featureCount <= maxCount else {
                throw .invalidRequestStructure(details: "frontier exceeds limit of \(maxCount) subsets")
            }
            for i in 0 ..< featureCount {
                out.append(InteractionSubset(validatedSortedUnique: [i]))
            }
            return
        }
        if size == 2 {
            for i in 0 ..< featureCount {
                for j in (i + 1) ..< featureCount {
                    guard out.count < maxCount else {
                        throw .invalidRequestStructure(details: "frontier exceeds limit of \(maxCount) subsets")
                    }
                    out.append(InteractionSubset(validatedSortedUnique: [i, j]))
                }
            }
            return
        }
        for i in 0 ..< featureCount {
            for j in (i + 1) ..< featureCount {
                for k in (j + 1) ..< featureCount {
                    guard out.count < maxCount else {
                        throw .invalidRequestStructure(details: "frontier exceeds limit of \(maxCount) subsets")
                    }
                    out.append(InteractionSubset(validatedSortedUnique: [i, j, k]))
                }
            }
        }
    }
}
