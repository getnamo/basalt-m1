import Foundation

extension PairedTestStatistics {
    public static func mcnemarExactPValue(wrongToRight b: Int, rightToWrong c: Int) -> Double {
        let n = max(0, b) + max(0, c)
        guard n > 0 else { return 1.0 }
        let k = min(max(0, b), max(0, c))
        var logNChooseI = -Double(n) * log(2.0)
        var terms = [logNChooseI]
        for i in 0 ..< k {
            logNChooseI += log(Double(n - i)) - log(Double(i + 1))
            terms.append(logNChooseI)
        }
        let maxLog = terms.max() ?? 0
        let tail = exp(maxLog) * terms.reduce(0.0) { $0 + exp($1 - maxLog) }
        return min(1.0, max(0.0, 2.0 * tail))
    }

    public static func signFlipPermutationPValue(
        pairedDeltas: [Double],
        iterations: Int = 10_000,
        seed: UInt64 = 42
    ) -> Double {
        let nonZero = pairedDeltas.filter { abs($0) > 1e-12 }
        guard !nonZero.isEmpty, iterations > 0 else { return 1.0 }
        let observed = abs(nonZero.reduce(0.0, +))
        var state = seed == 0 ? 0x9E37_79B9_7F4A_7C15 : seed
        var hits = 0
        for _ in 0 ..< iterations {
            var sum = 0.0
            for delta in nonZero {
                state &+= 0x9E37_79B9_7F4A_7C15
                var mixed = state
                mixed = (mixed ^ (mixed >> 30)) &* 0xBF58_476D_1CE4_E5B9
                mixed = (mixed ^ (mixed >> 27)) &* 0x94D0_49BB_1331_11EB
                let bit = (mixed ^ (mixed >> 31)) & 1
                sum += bit == 0 ? delta : -delta
            }
            if abs(sum) >= observed - 1e-12 { hits += 1 }
        }
        return Double(hits + 1) / Double(iterations + 1)
    }

    public static func smoothedEloDelta(wins: Double, draws: Double, totalGames: Double) -> Double {
        guard totalGames > 0 else { return 0 }
        let score = (wins + 0.5 * draws + 0.5) / (totalGames + 1.0)
        let clamped = min(1.0 - 1e-12, max(1e-12, score))
        return 400.0 * log10(clamped / (1.0 - clamped))
    }

    public static func holmBonferroni(_ pValues: [Double]) -> [Double] {
        let m = pValues.count
        guard m > 0 else { return [] }
        let sorted = pValues.enumerated().sorted { $0.element < $1.element }
        var adjusted = [Double](repeating: 1.0, count: m)
        var runningMax = 0.0
        for (rank, entry) in sorted.enumerated() {
            let scaled = min(1.0, max(0.0, entry.element * Double(m - rank)))
            runningMax = max(runningMax, scaled)
            adjusted[entry.offset] = runningMax
        }
        return adjusted
    }
}
