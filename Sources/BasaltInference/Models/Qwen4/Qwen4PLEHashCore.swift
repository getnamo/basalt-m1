import Foundation

package enum Qwen4PLEHashCore: Sendable {
    package static let splitMixGamma: UInt64 = 0x9E37_79B9_7F4A_7C15
    package static let splitMixM1: UInt64 = 0xBF58_476D_1CE4_E5B9
    package static let splitMixM2: UInt64 = 0x94D0_49BB_1331_11EB
    package static let prime1: UInt64 = 10_007

    package static func splitMix64(_ value: UInt64) -> UInt64 {
        var z = value &+ splitMixGamma
        z = (z ^ (z >> 30)) &* splitMixM1
        z = (z ^ (z >> 27)) &* splitMixM2
        return z ^ (z >> 31)
    }

    package static func layerMultipliers(
        vocabSize: Int,
        ngramSize: Int,
        pleLayerIndex: Int,
        seed: Int
    ) -> [Int64] {
        guard ngramSize > 0 else { return [] }
        let maxLong = UInt64(Int64.max)
        let multiplierMax = maxLong / UInt64(max(vocabSize, 1))
        let halfBound = max(UInt64(1), multiplierMax / 2)
        let baseSeed = UInt64(bitPattern: Int64(seed)) &+ prime1 &* UInt64(max(0, pleLayerIndex))
        var multipliers: [Int64] = []
        multipliers.reserveCapacity(ngramSize)
        for index in 0 ..< ngramSize {
            let value = baseSeed &+ splitMixGamma &* UInt64(index + 1)
            let odd = (splitMix64(value) % halfBound) &* 2 &+ 1
            multipliers.append(Int64(bitPattern: odd))
        }
        return multipliers
    }

    package static func isPrime(_ value: Int) -> Bool {
        if value < 2 { return false }
        if value % 2 == 0 { return value == 2 }
        var divisor = 3
        while divisor <= value / divisor {
            if value % divisor == 0 { return false }
            divisor += 2
        }
        return true
    }

    package static func findNthPrimeAfter(start: Int, count: Int) -> Int {
        guard count > 0 else { return start }
        var prime = start
        for _ in 0 ..< count {
            prime += 1
            while !isPrime(prime) {
                prime += 1
            }
        }
        return prime
    }

    package static func headVocabSizes(
        ngramVocabSizeBase: Int,
        totalHeads: Int,
        pleLayerIndex: Int
    ) -> [Int] {
        guard totalHeads > 0 else { return [] }
        var sizes: [Int] = []
        sizes.reserveCapacity(totalHeads)
        let firstCount = max(0, pleLayerIndex) * totalHeads + 1
        var current = findNthPrimeAfter(start: ngramVocabSizeBase - 1, count: firstCount)
        sizes.append(current)
        for _ in 1 ..< totalHeads {
            current = findNthPrimeAfter(start: current, count: 1)
            sizes.append(current)
        }
        return sizes
    }

    package static func headOffsets(headVocabSizes: [Int]) -> [Int] {
        var offsets: [Int] = []
        offsets.reserveCapacity(headVocabSizes.count)
        var running = 0
        for size in headVocabSizes {
            offsets.append(running)
            running += size
        }
        return offsets
    }

    package static func paddedVocabSize(totalVocabSize: Int, divisibleBy: Int) -> Int {
        let divisor = max(1, divisibleBy)
        return ((totalVocabSize + divisor - 1) / divisor) * divisor
    }

    package static func totalHeads(ngramSize: Int, headsPerNGram: Int) -> Int {
        max(0, (ngramSize - 1) * headsPerNGram)
    }
}
