import Foundation

public struct MKNCountHistogram: Sendable, Equatable {
    public var n1: UInt64
    public var n2: UInt64
    public var n3: UInt64
    public var n4: UInt64

    public init(n1: UInt64 = 0, n2: UInt64 = 0, n3: UInt64 = 0, n4: UInt64 = 0) {
        self.n1 = n1
        self.n2 = n2
        self.n3 = n3
        self.n4 = n4
    }

    public mutating func record(count: UInt64) {
        switch count {
        case 1: n1 &+= 1
        case 2: n2 &+= 1
        case 3: n3 &+= 1
        case 4: n4 &+= 1
        default: break
        }
    }
}

public struct MKNDiscounts: Sendable, Equatable {
    public let order: Int
    public let histogram: MKNCountHistogram
    public let d1: Double
    public let d2: Double
    public let d3Plus: Double

    public init(order: Int, histogram: MKNCountHistogram, d1: Double, d2: Double, d3Plus: Double) {
        self.order = order
        self.histogram = histogram
        self.d1 = d1
        self.d2 = d2
        self.d3Plus = d3Plus
    }

    public func discount(for count: UInt64) -> Double {
        switch count {
        case 0: 0.0
        case 1: d1
        case 2: d2
        default: d3Plus
        }
    }

    public static func compute(order: Int, histogram: MKNCountHistogram) -> MKNDiscounts {
        let denomY = histogram.n1 &+ (2 &* histogram.n2)
        guard denomY > 0 else {
            return MKNDiscounts(order: order, histogram: histogram, d1: 0.0, d2: 0.0, d3Plus: 0.0)
        }
        let y = Double(histogram.n1) / Double(denomY)
        let d1 = histogram.n1 > 0
            ? clamp(1.0 - 2.0 * y * (Double(histogram.n2) / Double(histogram.n1)), upper: 1.0)
            : 0.0
        let d2 = histogram.n2 > 0
            ? clamp(2.0 - 3.0 * y * (Double(histogram.n3) / Double(histogram.n2)), upper: 2.0)
            : 0.0
        let d3 = histogram.n3 > 0
            ? clamp(3.0 - 4.0 * y * (Double(histogram.n4) / Double(histogram.n3)), upper: 3.0)
            : 0.0
        return MKNDiscounts(order: order, histogram: histogram, d1: d1, d2: d2, d3Plus: d3)
    }

    private static func clamp(_ value: Double, upper: Double) -> Double {
        guard value.isFinite else { return 0.0 }
        return min(upper, max(0.0, value))
    }
}

public struct MKNContextStats: Sendable, Equatable {
    public private(set) var denominator: UInt64
    public private(set) var n1: UInt64
    public private(set) var n2: UInt64
    public private(set) var n3Plus: UInt64

    public init(denominator: UInt64 = 0, n1: UInt64 = 0, n2: UInt64 = 0, n3Plus: UInt64 = 0) {
        self.denominator = denominator
        self.n1 = n1
        self.n2 = n2
        self.n3Plus = n3Plus
    }

    public mutating func add(adjustedCount: UInt64) {
        guard adjustedCount > 0 else { return }
        denominator &+= adjustedCount
        switch adjustedCount {
        case 1: n1 &+= 1
        case 2: n2 &+= 1
        default: n3Plus &+= 1
        }
    }

    public func backoffWeight(discounts: MKNDiscounts) -> Double {
        guard denominator > 0 else { return 1.0 }
        let numerator =
            discounts.d1 * Double(n1)
            + discounts.d2 * Double(n2)
            + discounts.d3Plus * Double(n3Plus)
        let weight = numerator / Double(denominator)
        guard weight.isFinite else { return 1.0 }
        return min(1.0, max(0.0, weight))
    }
}

public enum ModifiedKneserNey {
    public static func interpolatedProbability(
        adjustedCount: UInt64,
        denominator: UInt64,
        backoffWeight: Double,
        discounts: MKNDiscounts,
        lowerOrderProbability: Double
    ) -> Double {
        let lower = lowerOrderProbability.isFinite ? min(1.0, max(0.0, lowerOrderProbability)) : 0.0
        let backoff = backoffWeight.isFinite ? min(1.0, max(0.0, backoffWeight)) : 1.0
        let discounted: Double
        if denominator > 0, adjustedCount > 0 {
            let mass = max(0.0, Double(adjustedCount) - discounts.discount(for: adjustedCount))
            discounted = mass / Double(denominator)
        } else {
            discounted = 0.0
        }
        return min(1.0, max(0.0, discounted + backoff * lower))
    }
}
