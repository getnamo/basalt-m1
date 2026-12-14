import Foundation

public enum CoalitionSampler: Sendable {
    public static func sample(
        featureCount d: Int,
        budget: Int,
        kernel: CoalitionKernel,
        paired: Bool,
        seed: UInt64
    ) throws(BasaltError) -> CoalitionSamplingPlan {
        guard (1 ... ExplainabilityLimits.maxFeatures).contains(d) else {
            throw .invalidRequestStructure(details: "featureCount must be in 1...\(ExplainabilityLimits.maxFeatures)")
        }
        guard (ExplainabilityLimits.minBudget ... ExplainabilityLimits.maxBudget).contains(budget) else {
            throw .invalidRequestStructure(details: "budget must be in \(ExplainabilityLimits.minBudget)...\(ExplainabilityLimits.maxBudget)")
        }
        try kernel.validate()
        if d <= ExplainabilityLimits.exactEnumerationMaxFeatures, (1 << d) <= budget {
            return exactPlan(featureCount: d, kernel: kernel, paired: paired)
        }
        switch kernel {
        case .shapley:
            return sampleShapley(featureCount: d, budget: budget, paired: paired, seed: seed)
        case .banzhaf(let p):
            return sampleBanzhaf(featureCount: d, budget: budget, p: p, paired: paired, seed: seed)
        }
    }

    private static func exactPlan(
        featureCount d: Int,
        kernel: CoalitionKernel,
        paired: Bool
    ) -> CoalitionSamplingPlan {
        let total = 1 << d
        var coalitions: [CoalitionMask] = []
        var weights: [Double] = []
        coalitions.reserveCapacity(total)
        weights.reserveCapacity(total)
        let empty = CoalitionMask.empty(featureCount: d)
        let full = CoalitionMask.full(featureCount: d)
        coalitions.append(empty)
        weights.append(exactWeight(size: 0, featureCount: d, kernel: kernel))
        if d > 0 {
            coalitions.append(full)
            weights.append(exactWeight(size: d, featureCount: d, kernel: kernel))
        }
        if total > 2 {
            for bits in 1 ..< (total - 1) {
                let mask = CoalitionMask.fromBitmask(UInt64(bits), featureCount: d)
                coalitions.append(mask)
                weights.append(exactWeight(size: mask.count, featureCount: d, kernel: kernel))
            }
        }
        return CoalitionSamplingPlan(
            featureCount: d, coalitions: coalitions, weights: weights, isExact: true, paired: paired
        )
    }

    private static func exactWeight(size s: Int, featureCount d: Int, kernel: CoalitionKernel) -> Double {
        switch kernel {
        case .shapley:
            return (s == 0 || s == d) ? 0.0 : LogCombinatorics.shapleyKernelWeight(featureCount: d, size: s)
        case .banzhaf(let p):
            return Foundation.exp(Double(s) * Foundation.log(p) + Double(d - s) * Foundation.log(1.0 - p))
        }
    }

    private static func sampleShapley(
        featureCount d: Int,
        budget: Int,
        paired: Bool,
        seed: UInt64
    ) -> CoalitionSamplingPlan {
        let empty = CoalitionMask.empty(featureCount: d)
        let full = CoalitionMask.full(featureCount: d)
        var coalitions = [empty, full]
        var weights = [0.0, 0.0]
        guard d >= 2 else {
            return CoalitionSamplingPlan(featureCount: d, coalitions: coalitions, weights: weights, isExact: true, paired: paired)
        }
        var seen: [CoalitionMask: Int] = [empty: 0, full: 1]
        let cdf = shapleySizeCDF(featureCount: d)
        var rng = SplitMix64(seed: seed)
        let maxAttempts = max(budget * 8, 64)
        var attempts = 0
        while coalitions.count < budget, attempts < maxAttempts {
            attempts += 1
            let size = drawSize(from: cdf, rng: &rng)
            let mask = drawUniformMask(featureCount: d, size: size, rng: &rng)
            if paired {
                let comp = mask.complement()
                if let i1 = seen[mask], let i2 = seen[comp] {
                    weights[i1] += 1.0
                    weights[i2] += 1.0
                    continue
                }
                guard coalitions.count + 2 <= budget else { break }
                recordMask(mask, weight: 1.0, into: &coalitions, weights: &weights, seen: &seen)
                recordMask(comp, weight: 1.0, into: &coalitions, weights: &weights, seen: &seen)
            } else {
                recordMask(mask, weight: 1.0, into: &coalitions, weights: &weights, seen: &seen)
            }
        }
        return CoalitionSamplingPlan(
            featureCount: d, coalitions: coalitions, weights: weights, isExact: false, paired: paired
        )
    }
}

extension CoalitionSampler {
    private static func sampleBanzhaf(
        featureCount d: Int,
        budget: Int,
        p: Double,
        paired: Bool,
        seed: UInt64
    ) -> CoalitionSamplingPlan {
        let empty = CoalitionMask.empty(featureCount: d)
        let full = CoalitionMask.full(featureCount: d)
        var coalitions = [empty, full]
        var weights = [0.0, 0.0]
        var seen: [CoalitionMask: Int] = [empty: 0, full: 1]
        let usePaired = paired && abs(p - 0.5) < 1e-12
        var rng = SplitMix64(seed: seed)
        let maxAttempts = max(budget * 8, 64)
        var attempts = 0
        while coalitions.count < budget, attempts < maxAttempts {
            attempts += 1
            let mask = drawBernoulliMask(featureCount: d, p: p, rng: &rng)
            if usePaired {
                let comp = mask.complement()
                if let i1 = seen[mask], let i2 = seen[comp] {
                    weights[i1] += 1.0
                    weights[i2] += 1.0
                    continue
                }
                let needed = (seen[mask] == nil ? 1 : 0) + (seen[comp] == nil ? 1 : 0)
                guard coalitions.count + needed <= budget else { break }
                recordMask(mask, weight: 1.0, into: &coalitions, weights: &weights, seen: &seen)
                recordMask(comp, weight: 1.0, into: &coalitions, weights: &weights, seen: &seen)
            } else {
                recordMask(mask, weight: 1.0, into: &coalitions, weights: &weights, seen: &seen)
            }
        }
        return CoalitionSamplingPlan(
            featureCount: d, coalitions: coalitions, weights: weights, isExact: false, paired: usePaired
        )
    }

    private static func recordMask(
        _ mask: CoalitionMask,
        weight: Double,
        into coalitions: inout [CoalitionMask],
        weights: inout [Double],
        seen: inout [CoalitionMask: Int]
    ) {
        if let existing = seen[mask] {
            weights[existing] += weight
        } else {
            seen[mask] = coalitions.count
            coalitions.append(mask)
            weights.append(weight)
        }
    }

    private static func shapleySizeCDF(featureCount d: Int) -> [Double] {
        var cdf: [Double] = []
        cdf.reserveCapacity(d - 1)
        var total = 0.0
        for s in 1 ..< d {
            total += 1.0 / Double(s * (d - s))
            cdf.append(total)
        }
        if total > 0 {
            for idx in cdf.indices {
                cdf[idx] /= total
            }
            cdf[cdf.count - 1] = 1.0
        }
        return cdf
    }

    private static func drawSize(from cdf: [Double], rng: inout SplitMix64) -> Int {
        let u = nextUnitDouble(&rng)
        var lo = 0
        var hi = cdf.count - 1
        while lo < hi {
            let mid = (lo + hi) >> 1
            if u <= cdf[mid] {
                hi = mid
            } else {
                lo = mid + 1
            }
        }
        return lo + 1
    }

    private static func drawUniformMask(featureCount d: Int, size s: Int, rng: inout SplitMix64) -> CoalitionMask {
        let invert = s > (d / 2)
        let picks = invert ? (d - s) : s
        var indices = Array(0 ..< d)
        var mask = invert ? CoalitionMask.full(featureCount: d) : CoalitionMask.empty(featureCount: d)
        for i in 0 ..< picks {
            let span = UInt64(d - i)
            let j = i + Int(rng.next() % span)
            indices.swapAt(i, j)
            if invert {
                mask.remove(indices[i])
            } else {
                mask.insert(indices[i])
            }
        }
        return mask
    }

    private static func drawBernoulliMask(featureCount d: Int, p: Double, rng: inout SplitMix64) -> CoalitionMask {
        var mask = CoalitionMask.empty(featureCount: d)
        for i in 0 ..< d where nextUnitDouble(&rng) < p {
            mask.insert(i)
        }
        return mask
    }

    private static func nextUnitDouble(_ rng: inout SplitMix64) -> Double {
        Double(rng.next() >> 11) * (1.0 / Double(UInt64(1) << 53))
    }
}
