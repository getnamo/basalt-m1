import Foundation

public enum SinkhornHyperConnectionCore: Sendable {
    public static let splitMixGamma: UInt64 = 0x9E37_79B9_7F4A_7C15
    private static let splitMixM1: UInt64 = 0xBF58_476D_1CE4_E5B9
    private static let splitMixM2: UInt64 = 0x94D0_49BB_1331_11EB

    public static func splitMix64(_ value: UInt64) -> UInt64 {
        var z = value &+ splitMixGamma
        z = (z ^ (z >> 30)) &* splitMixM1
        z = (z ^ (z >> 27)) &* splitMixM2
        return z ^ (z >> 31)
    }

    public static func normalizeDoublyStochastic(
        logits: [Float],
        size: Int,
        iterations: Int = 20,
        eps: Float = 1e-6
    ) -> [Float] {
        guard size > 0, logits.count == size * size, iterations >= 1, eps.isFinite, eps > 0 else {
            return []
        }
        var p = exponentiateRows(logits: logits, size: size)
        let eps64 = Double(eps)
        for _ in 0 ..< iterations {
            normalizeRows(&p, size: size, eps: eps64)
            normalizeCols(&p, size: size, eps: eps64)
        }
        return p.map(Float.init)
    }

    public static func rowAndColumnDeviations(
        matrix: [Float],
        size: Int
    ) -> (minEntry: Float, maxRowError: Float, maxColError: Float) {
        BirkhoffMath.rowColDeviations(matrix: matrix, n: size)
    }

    public static func isDoublyStochastic(
        _ matrix: [Float],
        size: Int,
        tolerance: Float = 1e-4
    ) -> Bool {
        guard size > 0, matrix.count == size * size, tolerance.isFinite, tolerance >= 0 else {
            return false
        }
        guard matrix.allSatisfy(\.isFinite) else { return false }
        let dev = rowAndColumnDeviations(matrix: matrix, size: size)
        return dev.minEntry >= 0 && dev.maxRowError <= tolerance && dev.maxColError <= tolerance
    }

    public static func hashRouteExpertIndex(
        tokenID: Int,
        layerIdx: Int,
        expertCount: Int
    ) -> Int {
        guard expertCount > 0 else { return 0 }
        let mixed = tokenLayerHash(tokenID: tokenID, layerIdx: layerIdx)
        return Int(mixed % UInt64(expertCount))
    }

    public static func hashRouteExpertIndices(
        tokenID: Int,
        layerIdx: Int,
        expertCount: Int,
        topK: Int
    ) -> [Int] {
        let seedHash = tokenLayerHash(tokenID: tokenID, layerIdx: layerIdx)
        return distinctBucketSequence(seedHash: seedHash, expertCount: expertCount, topK: topK)
    }

    public static func hashRouteHiddenBucket(
        hidden: [Float],
        layerIdx: Int,
        expertCount: Int
    ) -> Int {
        guard expertCount > 0 else { return 0 }
        let mixed = hiddenLayerHash(hidden: hidden, layerIdx: layerIdx)
        return Int(mixed % UInt64(expertCount))
    }

    public static func hashRouteHiddenBuckets(
        hidden: [Float],
        layerIdx: Int,
        expertCount: Int,
        topK: Int
    ) -> [Int] {
        let seedHash = hiddenLayerHash(hidden: hidden, layerIdx: layerIdx)
        return distinctBucketSequence(seedHash: seedHash, expertCount: expertCount, topK: topK)
    }
}

extension SinkhornHyperConnectionCore {
    private static func tokenLayerHash(tokenID: Int, layerIdx: Int) -> UInt64 {
        let tokBits = UInt64(bitPattern: Int64(tokenID))
        let layerBits = UInt64(bitPattern: Int64(layerIdx))
        return splitMix64(tokBits ^ (layerBits &* splitMixGamma))
    }

    private static func hiddenLayerHash(hidden: [Float], layerIdx: Int) -> UInt64 {
        var acc = splitMix64(UInt64(bitPattern: Int64(layerIdx)) ^ UInt64(hidden.count))
        for (idx, value) in hidden.enumerated() {
            let signBit: UInt64 = (value.isFinite && value >= 0) ? 1 : 0
            let magBucket = value.isFinite ? UInt64(min(max(Int((abs(value) * 4.0).rounded(.down)), 0), 15)) : 16
            let lane = (signBit << 4) | magBucket
            acc = splitMix64(acc ^ ((lane &+ UInt64(idx)) &* splitMixGamma))
        }
        return acc
    }

    private static func distinctBucketSequence(
        seedHash: UInt64,
        expertCount: Int,
        topK: Int
    ) -> [Int] {
        let targetCount = min(max(0, topK), max(0, expertCount))
        guard targetCount > 0 else { return [] }
        var picked: [Int] = []
        picked.reserveCapacity(targetCount)
        var used = Set<Int>(minimumCapacity: targetCount)
        var probe = seedHash
        var slot = 0
        while picked.count < targetCount {
            let candidate = Int(probe % UInt64(expertCount))
            if used.insert(candidate).inserted {
                picked.append(candidate)
            }
            slot += 1
            probe = splitMix64(seedHash &+ UInt64(slot) &* splitMixGamma)
        }
        return picked
    }

    private static func exponentiateRows(logits: [Float], size: Int) -> [Double] {
        var p = [Double](repeating: 0, count: size * size)
        for row in 0 ..< size {
            let base = row * size
            var rowMax = -Double.infinity
            var rowNaN = false
            for col in 0 ..< size {
                let v = Double(logits[base + col])
                if v.isNaN { rowNaN = true } else if v > rowMax { rowMax = v }
            }
            for col in 0 ..< size {
                let v = Double(logits[base + col])
                if rowNaN || v.isNaN {
                    p[base + col] = .nan
                } else if rowMax == .infinity {
                    p[base + col] = v == .infinity ? 1.0 : 0.0
                } else if rowMax == -.infinity {
                    p[base + col] = 0.0
                } else {
                    p[base + col] = Foundation.exp(v - rowMax)
                }
            }
        }
        return p
    }

    private static func normalizeRows(_ p: inout [Double], size: Int, eps: Double) {
        for row in 0 ..< size {
            let base = row * size
            var sum = 0.0
            for col in 0 ..< size { sum += p[base + col] }
            let inv = 1.0 / (sum + eps)
            for col in 0 ..< size { p[base + col] *= inv }
        }
    }

    private static func normalizeCols(_ p: inout [Double], size: Int, eps: Double) {
        for col in 0 ..< size {
            var sum = 0.0
            for row in 0 ..< size { sum += p[row * size + col] }
            let inv = 1.0 / (sum + eps)
            for row in 0 ..< size { p[row * size + col] *= inv }
        }
    }
}
