import BasaltCore
import Foundation
import MLX

extension CognitiveRouter {
    public func computeUsageFractions(selectedIndices: MLXArray) -> [Float] {
        let b = max(1, selectedIndices.dim(0))
        let flat = selectedIndices.asArray(Int32.self)
        var counts = [Int](repeating: 0, count: expertCount)
        for idx in flat {
            let i = Int(idx)
            if i >= 0, i < expertCount { counts[i] += 1 }
        }
        return counts.map { Float($0) / Float(b) }
    }

    public func updateLoadBias(usageFractions: [Float], stepRate: Float = 0.05) {
        guard usageFractions.count == expertCount else { return }
        updateFamilyBias(range: 0 ..< tacticalCount, usage: usageFractions, stepRate: stepRate)
        updateFamilyBias(range: tacticalCount ..< expertCount, usage: usageFractions, stepRate: stepRate)
    }

    public func balanceMetrics(usageFractions: [Float], batchSize: Int) -> MoELoadBalanceMetrics {
        let counts = usageFractions.map { Int(($0 * Float(batchSize)).rounded()) }
        return MoELoadBalanceMath.evaluate(counts: counts)
    }

    private func updateFamilyBias(range: Range<Int>, usage: [Float], stepRate: Float) {
        guard !range.isEmpty else { return }
        let famMean = range.reduce(Float(0)) { $0 + usage[$1] } / Float(range.count)
        for i in range {
            let delta = usage[i] < Self.familyFloor
                ? max(stepRate, stepRate * (famMean - usage[i]))
                : stepRate * (famMean - usage[i])
            loadBias[i] += delta
        }
        projectZeroMeanBounded(range: range)
    }

    private func projectZeroMeanBounded(range: Range<Int>) {
        let cap = Self.maxLoadBias
        let vals = range.map { loadBias[$0] }
        var lo = (vals.min() ?? 0) - cap
        var hi = (vals.max() ?? 0) + cap
        for _ in 0 ..< 28 {
            let mid = 0.5 * (lo + hi)
            let s = vals.reduce(Float(0)) { $0 + max(-cap, min(cap, $1 - mid)) }
            if s > 0 { lo = mid } else { hi = mid }
        }
        let shift = 0.5 * (lo + hi)
        for i in range {
            loadBias[i] = max(-cap, min(cap, loadBias[i] - shift))
        }
    }
}
