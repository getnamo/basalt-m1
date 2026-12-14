import Accelerate
import BasaltCore
import BasaltDKECore
import Foundation

public struct CompiledRuleAnchors: Sendable, Equatable {
    public let keyBits: [UInt16]
    public let thresholds: [Float]
    public let targetTokens: [Int32]

    public var anchorCount: Int { thresholds.count }

    public init(keyBits: [UInt16], thresholds: [Float], targetTokens: [Int32]) {
        self.keyBits = keyBits
        self.thresholds = thresholds
        self.targetTokens = targetTokens
    }
}

public struct AnchorCandidate: Sendable, Equatable {
    public let vector: [Float]
    public let isExplicit: Bool

    public init(vector: [Float], isExplicit: Bool) {
        self.vector = vector
        self.isExplicit = isExplicit
    }
}

struct AnchorThresholdSpec {
    let estimate: DKEThresholdEstimate
    let bgMax: Double
    let bgQuantile: Double
    let selfScore: Double
    let isExplicit: Bool
    let projectedDim: Int
    let config: DKEThresholdConfig
}

public enum DKEAnchorCompiler {
    public static let maxAnchorsPerRule = 16
    public static let dedupCosineLimit: Double = 0.94

    public static func selectDiverseAnchors(
        explicit: [[Float]],
        templates: [[Float]],
        dimension: Int,
        maxAnchors: Int = maxAnchorsPerRule
    ) -> [AnchorCandidate] {
        let cap = max(1, maxAnchors)
        var kept: [AnchorCandidate] = []
        kept.reserveCapacity(min(cap, explicit.count + templates.count + 2))
        for vec in explicit {
            if kept.count >= cap { break }
            kept.append(AnchorCandidate(vector: normalize(vec), isExplicit: true))
        }
        for vec in templates {
            if kept.count >= cap { break }
            let unit = normalize(vec)
            let maxSim = kept.map { dotProduct($0.vector, unit) }.max() ?? -1.0
            if maxSim < dedupCosineLimit {
                kept.append(AnchorCandidate(vector: unit, isExplicit: false))
            }
        }
        appendCentroidAnchors(explicit: explicit, templates: templates, dimension: dimension, cap: cap, into: &kept)
        return kept
    }

    public static func orthogonalizeAnchor(
        _ anchor: [Float],
        against hardNegatives: [[Float]],
        minSelfDot: Double = 0.60
    ) -> [Float] {
        let unit = normalize(anchor)
        guard let unitDouble = normalizeFiniteDouble(unit) else { return unit }
        let basis = orthonormalHardBasis(for: unitDouble, hardNegatives: hardNegatives)
        guard !basis.isEmpty else { return unit }
        var projection = [Double](repeating: 0, count: unitDouble.count)
        for q in basis {
            let coeff = dotDouble(unitDouble, q)
            for idx in projection.indices {
                projection[idx] += coeff * q[idx]
            }
        }
        for beta in [1.0, 0.92, 0.85, 0.75, 0.60, 0.45, 0.25] {
            guard let candidate = subtractProjection(unit: unitDouble, projection: projection, beta: beta) else { continue }
            if dotProduct(unit, candidate) >= minSelfDot {
                return candidate
            }
        }
        return unit
    }

    public static func compileAnchors(
        explicit: [[Float]],
        templates: [[Float]],
        hardNegatives: [[Float]],
        calibration: DKECalibArtifact,
        config: DKEThresholdConfig
    ) throws -> (keyBits: [UInt16], thresholds: [Float]) {
        guard !explicit.isEmpty else {
            throw BasaltError.invalidRequestStructure(details: "DKE rule calibration prompts produced zero vectors")
        }
        let candidates = selectDiverseAnchors(
            explicit: explicit,
            templates: templates,
            dimension: calibration.projectedDim)
        let keys = candidates.map { orthogonalizeAnchor($0.vector, against: hardNegatives) }
        let keyBitsRows = keys.map { $0.map { Float16($0).bitPattern } }
        let bgScoreRows = WhiteningCalibrator.scoreFP16BankBatch(
            keyBitsRows: keyBitsRows,
            bankBits: calibration.bNegBits,
            dimension: calibration.projectedDim,
            count: calibration.negCount)
        return assembleCompiledAnchors(
            candidates: candidates,
            keys: keys,
            keyBitsRows: keyBitsRows,
            bgScoreRows: bgScoreRows,
            hardNegatives: hardNegatives,
            config: config)
    }

    public static func calibratedAnchorThreshold(
        estimate: DKEThresholdEstimate,
        bgMax: Double,
        bgQuantile: Double,
        selfScore: Double,
        isExplicit: Bool,
        config: DKEThresholdConfig
    ) -> Float? {
        calibratedAnchorThreshold(
            AnchorThresholdSpec(
                estimate: estimate,
                bgMax: bgMax,
                bgQuantile: bgQuantile,
                selfScore: selfScore,
                isExplicit: isExplicit,
                projectedDim: 256,
                config: config))
    }

    static func calibratedAnchorThreshold(_ spec: AnchorThresholdSpec) -> Float? {
        let selfScore = spec.selfScore
        guard selfScore.isFinite, selfScore > 0.02 else {
            return spec.isExplicit ? Float(0.992) : nil
        }
        let hardMargin = max(spec.config.hardNegativeMargin, 0.03)
        let hardLimit = spec.estimate.hardNegativeMax.isFinite
            ? spec.estimate.hardNegativeMax + hardMargin
            : -.infinity
        let rawBg = spec.estimate.evtQuantileUCL.isFinite
            ? spec.estimate.evtQuantileUCL + spec.config.backgroundMargin
            : Double(spec.estimate.threshold)
        let boundedBg = resolvedBackgroundBound(
            rawBg: rawBg,
            bgMax: spec.bgMax,
            bgQuantile: spec.bgQuantile,
            backgroundMargin: spec.config.backgroundMargin)
        let combined = max(boundedBg, hardLimit)
        let dimScaleFloor = min(0.86, max(0.64, 3.5 / Double(max(1, spec.projectedDim)).squareRoot()))
        if spec.isExplicit {
            let floorLimit = hardLimit.isFinite ? hardLimit : 0.0
            let gapFloor = combined.isFinite ? combined + 0.18 * max(0.0, selfScore - combined) : 0.0
            let explicitFloor = max(gapFloor, selfScore * dimScaleFloor)
            let upperCap = min(0.999, max(floorLimit, selfScore - 0.01))
            return Float(min(max(combined, explicitFloor), upperCap))
        }
        guard combined < selfScore - 0.02 else { return nil }
        let gapFloor = combined.isFinite ? combined + 0.22 * (selfScore - combined) : 0.0
        let synthFloor = max(gapFloor, selfScore * min(0.86, dimScaleFloor + 0.02))
        return Float(min(max(combined, synthFloor), min(0.992, selfScore - 0.01)))
    }

    private static func resolvedBackgroundBound(
        rawBg: Double,
        bgMax: Double,
        bgQuantile: Double,
        backgroundMargin: Double
    ) -> Double {
        guard bgMax.isFinite else { return rawBg }
        let maxCap = bgMax + max(0.05, backgroundMargin)
        guard bgQuantile.isFinite else { return min(rawBg, maxCap) }
        let quantileCap = bgQuantile + max(0.05, backgroundMargin)
        return min(rawBg, min(maxCap, quantileCap))
    }
}

extension DKEAnchorCompiler {
    private static func assembleCompiledAnchors(
        candidates: [AnchorCandidate],
        keys: [[Float]],
        keyBitsRows: [[UInt16]],
        bgScoreRows: [[Float]],
        hardNegatives: [[Float]],
        config: DKEThresholdConfig
    ) -> (keyBits: [UInt16], thresholds: [Float]) {
        var flatKeys: [UInt16] = []
        var keptThresholds: [Float] = []
        flatKeys.reserveCapacity(keyBitsRows.reduce(0) { $0 + $1.count })
        keptThresholds.reserveCapacity(candidates.count)
        for idx in candidates.indices {
            let candidate = candidates[idx]
            let key = keys[idx]
            let bgScores = idx < bgScoreRows.count ? bgScoreRows[idx] : []
            let hardScores = hardNegatives.map { Float(dotProduct(key, $0)) }
            let estimate = EVTThresholdEngine.estimateThreshold(
                backgroundScores: bgScores,
                hardNegativeScores: hardScores,
                config: config)
            let bgMax = bgScores.filter(\.isFinite).map(Double.init).max() ?? -.infinity
            let bgQuantile = bgScores.count >= 500
                ? EVTThresholdEngine.highQuantile(of: bgScores, probability: 0.9998)
                : bgMax
            let selfScore = dotProduct(candidate.vector, key)
            guard let tau = calibratedAnchorThreshold(
                AnchorThresholdSpec(
                    estimate: estimate,
                    bgMax: bgMax,
                    bgQuantile: bgQuantile,
                    selfScore: selfScore,
                    isExplicit: candidate.isExplicit,
                    projectedDim: key.count,
                    config: config)) else {
                continue
            }
            flatKeys.append(contentsOf: keyBitsRows[idx])
            keptThresholds.append(tau)
        }
        return (flatKeys, keptThresholds)
    }

    static func buildDiscriminativeKey(
        explicit: [[Float]],
        templates: [[Float]],
        hardNegatives: [[Float]],
        dimension: Int
    ) throws -> [Float] {
        guard !explicit.isEmpty else {
            throw BasaltError.invalidRequestStructure(details: "DKE rule calibration prompts produced zero vectors")
        }
        let explicitCentroid = weightedNormalize(
            vectors: explicit,
            weights: Array(repeating: 1.0, count: explicit.count),
            dimension: dimension)
        var positiveVectors = explicit
        var positiveWeights = Array(repeating: 1.0, count: explicit.count)
        for vec in templates {
            let sim = dotProduct(vec, explicitCentroid)
            if sim > 0.15 {
                positiveVectors.append(vec)
                positiveWeights.append(0.5 * sim)
            }
        }
        let baseKey = weightedNormalize(vectors: positiveVectors, weights: positiveWeights, dimension: dimension)
        return orthogonalizeAnchor(baseKey, against: hardNegatives, minSelfDot: 0.45)
    }

    static func calibratedLegacyThreshold(
        estimate: DKEThresholdEstimate,
        empiricalBackgroundMax: Double,
        explicitVecs: [[Float]],
        unitKey: [Float],
        config: DKEThresholdConfig
    ) -> Float {
        let hardLimit = estimate.hardNegativeMax.isFinite
            ? estimate.hardNegativeMax + config.hardNegativeMargin
            : -.infinity
        let rawBg = estimate.evtQuantileUCL.isFinite
            ? estimate.evtQuantileUCL + config.backgroundMargin
            : Double(estimate.threshold)
        let boundedBg: Double = if empiricalBackgroundMax.isFinite {
            min(rawBg, empiricalBackgroundMax + max(0.05, config.backgroundMargin))
        } else {
            rawBg
        }
        let combined = max(boundedBg, hardLimit)
        let minExplicit = explicitVecs.map { dotProduct($0, unitKey) }.min() ?? 1.0
        let upperCap = min(0.992, max(hardLimit.isFinite ? hardLimit : 0.0, minExplicit - 0.01))
        return Float(min(combined, upperCap))
    }

    private static func orthonormalHardBasis(for unit: [Double], hardNegatives: [[Float]]) -> [[Double]] {
        let aligned = hardNegatives.compactMap { vec -> [Double]? in
            guard let normalized = normalizeFiniteDouble(vec, expectedCount: unit.count) else { return nil }
            return dotDouble(normalized, unit) > 0.05 ? normalized : nil
        }
        var basis: [[Double]] = []
        basis.reserveCapacity(aligned.count)
        for var v in aligned {
            for _ in 0 ..< 2 {
                for q in basis {
                    let proj = dotDouble(v, q)
                    for idx in v.indices { v[idx] -= proj * q[idx] }
                }
            }
            let norm = v.reduce(0.0) { $0 + $1 * $1 }.squareRoot()
            if norm.isFinite, norm > 1e-6 {
                let inv = 1.0 / norm
                basis.append(v.map { $0 * inv })
            }
        }
        return basis
    }

    private static func subtractProjection(unit: [Double], projection: [Double], beta: Double) -> [Float]? {
        var shifted = [Double](repeating: 0, count: unit.count)
        var normSq = 0.0
        for idx in shifted.indices {
            let val = unit[idx] - beta * projection[idx]
            shifted[idx] = val
            normSq += val * val
        }
        guard normSq.isFinite, normSq > 1e-12 else { return nil }
        let inv = 1.0 / normSq.squareRoot()
        return shifted.map { Float($0 * inv) }
    }

    static func weightedNormalize(vectors: [[Float]], weights: [Double], dimension: Int) -> [Float] {
        var sum = [Double](repeating: 0, count: dimension)
        for (vec, w) in zip(vectors, weights) {
            for idx in 0 ..< min(dimension, vec.count) {
                sum[idx] += Double(vec[idx]) * w
            }
        }
        let normSq = sum.reduce(0.0) { $0 + $1 * $1 }
        let invNorm = 1.0 / max(normSq, 1e-24).squareRoot()
        return sum.map { Float($0 * invNorm) }
    }

    static func normalize(_ vector: [Float]) -> [Float] {
        let normSq = vector.reduce(0.0) { $0 + Double($1) * Double($1) }
        let invNorm = 1.0 / max(normSq, 1e-24).squareRoot()
        return vector.map { Float(Double($0) * invNorm) }
    }

    static func dotProduct(_ lhs: [Float], _ rhs: [Float]) -> Double {
        var acc = 0.0
        for idx in 0 ..< min(lhs.count, rhs.count) {
            acc += Double(lhs[idx]) * Double(rhs[idx])
        }
        return acc
    }
}

extension DKEAnchorCompiler {
    private static func normalizeFiniteDouble(_ vector: [Float], expectedCount: Int? = nil) -> [Double]? {
        if let expectedCount, vector.count != expectedCount { return nil }
        guard !vector.isEmpty, vector.allSatisfy(\.isFinite) else { return nil }
        let normSq = vector.reduce(0.0) { $0 + Double($1) * Double($1) }
        guard normSq.isFinite, normSq > 1e-24 else { return nil }
        let inv = 1.0 / normSq.squareRoot()
        return vector.map { Double($0) * inv }
    }

    private static func dotDouble(_ lhs: [Double], _ rhs: [Double]) -> Double {
        var acc = 0.0
        for idx in 0 ..< min(lhs.count, rhs.count) {
            acc += lhs[idx] * rhs[idx]
        }
        return acc
    }
}

extension DKEAnchorCompiler {
    private static func appendCentroidAnchors(
        explicit: [[Float]],
        templates: [[Float]],
        dimension: Int,
        cap: Int,
        into kept: inout [AnchorCandidate]
    ) {
        guard kept.count < cap, !explicit.isEmpty, !templates.isEmpty else { return }
        let explicitUnits = explicit.map(normalize)
        let explicitCentroid = weightedNormalize(
            vectors: explicitUnits,
            weights: Array(repeating: 1.0, count: explicitUnits.count),
            dimension: dimension)
        var alignedVectors = explicitUnits
        var alignedWeights = Array(repeating: 1.0, count: explicitUnits.count)
        var secondaryVectors: [[Float]] = []
        var secondaryWeights: [Double] = []
        for vec in templates {
            let unit = normalize(vec)
            let sim = dotProduct(unit, explicitCentroid)
            if sim > 0.20 {
                alignedVectors.append(unit)
                alignedWeights.append(1.0)
            } else {
                secondaryVectors.append(unit)
                secondaryWeights.append(1.0)
            }
        }
        if alignedVectors.count > explicitUnits.count {
            let primaryCentroid = weightedNormalize(vectors: alignedVectors, weights: alignedWeights, dimension: dimension)
            let maxSim = kept.map { dotProduct($0.vector, primaryCentroid) }.max() ?? -1.0
            if maxSim < dedupCosineLimit {
                kept.append(AnchorCandidate(vector: primaryCentroid, isExplicit: false))
            }
        }
        if kept.count < cap, secondaryVectors.count >= 2 {
            let secondaryCentroid = weightedNormalize(vectors: secondaryVectors, weights: secondaryWeights, dimension: dimension)
            let maxSim = kept.map { dotProduct($0.vector, secondaryCentroid) }.max() ?? -1.0
            if maxSim < dedupCosineLimit {
                kept.append(AnchorCandidate(vector: secondaryCentroid, isExplicit: false))
            }
        }
    }
}

private struct FP16BankChunkSpec {
    let rowOffset: Int
    let rows: Int
    let dimension: Int
    let keyCount: Int
}

extension WhiteningCalibrator {
    public static func scoreFP16BankBatch(
        keyBitsRows: [[UInt16]],
        bankBits: [UInt16],
        dimension: Int,
        count: Int
    ) -> [[Float]] {
        let keyCount = keyBitsRows.count
        guard keyCount > 0 else { return [] }
        guard dimension > 0, count > 0,
              bankBits.count >= count * dimension,
              keyBitsRows.allSatisfy({ $0.count == dimension }) else {
            return Array(repeating: [], count: keyCount)
        }
        if keyCount == 1 {
            return [scoreFP16BankFast(keyBits: keyBitsRows[0], bankBits: bankBits, dimension: dimension, count: count)]
        }
        let keysF32 = flattenFP16Keys(keyBitsRows, dimension: dimension)
        var outputs = Array(repeating: [Float](repeating: 0, count: count), count: keyCount)
        let chunkRows = min(count, 4096)
        var chunkF32 = [Float](repeating: 0, count: chunkRows * dimension)
        var chunkOut = [Float](repeating: 0, count: chunkRows * keyCount)
        var rowOffset = 0
        while rowOffset < count {
            let rows = min(chunkRows, count - rowOffset)
            let spec = FP16BankChunkSpec(rowOffset: rowOffset, rows: rows, dimension: dimension, keyCount: keyCount)
            scoreFP16BankChunk(spec: spec, bankBits: bankBits, keysF32: keysF32, chunkF32: &chunkF32, chunkOut: &chunkOut)
            for r in 0 ..< rows {
                let srcRow = r * keyCount
                for k in 0 ..< keyCount {
                    outputs[k][rowOffset + r] = chunkOut[srcRow + k]
                }
            }
            rowOffset += rows
        }
        return outputs
    }

    private static func flattenFP16Keys(_ rows: [[UInt16]], dimension: Int) -> [Float] {
        var flat: [Float] = []
        flat.reserveCapacity(rows.count * dimension)
        for row in rows {
            for bits in row { flat.append(Float(Float16(bitPattern: bits))) }
        }
        return flat
    }

    private static func scoreFP16BankChunk(
        spec: FP16BankChunkSpec,
        bankBits: [UInt16],
        keysF32: [Float],
        chunkF32: inout [Float],
        chunkOut: inout [Float]
    ) {
        let elemCount = spec.rows * spec.dimension
        bankBits.withUnsafeBufferPointer { bankBuf in
            keysF32.withUnsafeBufferPointer { keysBuf in
                chunkF32.withUnsafeMutableBufferPointer { tmpBuf in
                    chunkOut.withUnsafeMutableBufferPointer { outBuf in
                        guard let bankBase = bankBuf.baseAddress,
                              let keysBase = keysBuf.baseAddress,
                              let tmpBase = tmpBuf.baseAddress,
                              let outBase = outBuf.baseAddress else { return }
                        var src = vImage_Buffer(
                            data: UnsafeMutableRawPointer(mutating: bankBase.advanced(by: spec.rowOffset * spec.dimension)),
                            height: 1,
                            width: vImagePixelCount(elemCount),
                            rowBytes: elemCount * MemoryLayout<UInt16>.stride)
                        var dst = vImage_Buffer(
                            data: UnsafeMutableRawPointer(tmpBase),
                            height: 1,
                            width: vImagePixelCount(elemCount),
                            rowBytes: elemCount * MemoryLayout<Float>.stride)
                        vImageConvert_Planar16FtoPlanarF(&src, &dst, vImage_Flags(kvImageNoFlags))
                        cblas_sgemm(
                            CblasRowMajor, CblasNoTrans, CblasTrans,
                            Int32(spec.rows), Int32(spec.keyCount), Int32(spec.dimension),
                            1.0, tmpBase, Int32(spec.dimension),
                            keysBase, Int32(spec.dimension),
                            0.0, outBase, Int32(spec.keyCount))
                    }
                }
            }
        }
    }
}
