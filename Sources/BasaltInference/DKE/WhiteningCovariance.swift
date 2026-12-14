import Accelerate
import BasaltCore
import Foundation
import MLX

public struct WhiteningCalibrationConfig: Sendable, Equatable {
    public var layer: Int?
    public var projectedDim: Int
    public var minTokens: Int?
    public var negBankSize: Int
    public var batchTokens: Int
    public var seed: UInt64
    public var relativeFloor: Double = 1e-3
    public var absoluteFloor: Double = 1e-6

    public init(
        layer: Int? = nil,
        projectedDim: Int = 256,
        minTokens: Int? = nil,
        negBankSize: Int = 65_536,
        batchTokens: Int = 512,
        seed: UInt64 = 0x444B_4530
    ) {
        self.layer = layer
        self.projectedDim = projectedDim
        self.minTokens = minTokens
        self.negBankSize = negBankSize
        self.batchTokens = batchTokens
        self.seed = seed
    }

    public func resolvedMinTokens(hiddenDim: Int) -> Int {
        minTokens ?? max(8 * hiddenDim, 32_768)
    }

    public func validate(layerCount: Int? = nil) throws(BasaltError) {
        guard projectedDim > 0 else {
            throw .invalidRequestStructure(details: "dke calibrate: projectedDim must be positive")
        }
        guard negBankSize >= 0 else {
            throw .invalidRequestStructure(details: "dke calibrate: negBankSize must be non-negative")
        }
        guard batchTokens > 0 else {
            throw .invalidRequestStructure(details: "dke calibrate: batchTokens must be positive")
        }
        guard relativeFloor.isFinite, relativeFloor >= 0, absoluteFloor.isFinite, absoluteFloor > 0 else {
            throw .invalidRequestStructure(details: "dke calibrate: eigenvalue floor must be finite and positive")
        }
        if let minTokens, minTokens < 2 {
            throw .invalidRequestStructure(details: "dke calibrate: minTokens must be at least 2")
        }
        if let layer, let layerCount {
            guard layer >= 0, layer < layerCount else {
                throw .invalidRequestStructure(details: "dke calibrate: layer \(layer) out of range 0..<\(layerCount)")
            }
        } else if let layer, layer < 0 {
            throw .invalidRequestStructure(details: "dke calibrate: layer must be non-negative")
        }
    }
}

public struct WhiteningFitResult: Sendable, Equatable {
    public let hiddenDim: Int
    public let projectedDim: Int
    public let mu: [Float]
    public let wWhit: [Float]
    public let rawEigenvalues: [Double]
    public let flooredEigenvalues: [Double]
    public let medianEigenvalue: Double

    public var transform: WhiteningTransform {
        WhiteningTransform(mu: mu, wWhit: wWhit, hiddenDim: hiddenDim, projectedDim: projectedDim)
    }
}

public struct CovarianceAccumulator: Sendable {
    public let hiddenDim: Int
    public private(set) var count: Int = 0
    public private(set) var mean: [Double]
    private var m2: [Double]
    private var chunkDoubles: [Double]
    private var chunkMean: [Double]
    private var chunkM2: [Double]
    private var delta: [Double]

    private static let maxChunkRows = 2048

    public init(hiddenDim: Int) throws(BasaltError) {
        guard hiddenDim > 0 else {
            throw .invalidRequestStructure(details: "CovarianceAccumulator requires positive hiddenDim")
        }
        self.hiddenDim = hiddenDim
        self.mean = [Double](repeating: 0, count: hiddenDim)
        self.m2 = [Double](repeating: 0, count: hiddenDim * hiddenDim)
        self.chunkDoubles = []
        self.chunkMean = [Double](repeating: 0, count: hiddenDim)
        self.chunkM2 = [Double](repeating: 0, count: hiddenDim * hiddenDim)
        self.delta = [Double](repeating: 0, count: hiddenDim)
    }

    public mutating func update(vector: [Float]) throws(BasaltError) {
        try update(batch: vector, count: 1)
    }

    public mutating func update(batch rows: [Float], count batchCount: Int) throws(BasaltError) {
        guard batchCount >= 0, rows.count == batchCount * hiddenDim else {
            throw .invalidRequestStructure(details: "CovarianceAccumulator batch size \(rows.count) mismatches \(batchCount) x \(hiddenDim)")
        }
        guard batchCount > 0 else { return }
        var offset = 0
        while offset < batchCount {
            let chunkCount = min(Self.maxChunkRows, batchCount - offset)
            rows.withUnsafeBufferPointer { buffer in
                updateChunk(buffer: buffer, startRow: offset, rowCount: chunkCount)
            }
            offset += chunkCount
        }
    }

    public func covariance() -> [Double] {
        guard count >= 2 else {
            return [Double](repeating: 0, count: hiddenDim * hiddenDim)
        }
        let invScale = 1.0 / Double(count - 1)
        var cov = [Double](repeating: 0, count: hiddenDim * hiddenDim)
        for row in 0 ..< hiddenDim {
            let rowBase = row * hiddenDim
            for col in row ..< hiddenDim {
                let value = m2[rowBase + col] * invScale
                cov[rowBase + col] = value
                cov[col * hiddenDim + row] = value
            }
        }
        return cov
    }

    public func fitWhitening(
        projectedDim: Int,
        relativeFloor: Double = 1e-3,
        absoluteFloor: Double = 1e-6
    ) throws(BasaltError) -> WhiteningFitResult {
        guard count >= 2 else {
            throw .invalidRequestStructure(details: "Whitening fit requires at least 2 samples, got \(count)")
        }
        guard projectedDim > 0 else {
            throw .invalidRequestStructure(details: "Whitening fit requires positive projectedDim")
        }
        let effectiveDp = min(projectedDim, hiddenDim)
        let sigma = covariance()
        let (rawDesc, vectorsColMajor) = try SymmetricEigenSolver.topEigenpairs(matrix: sigma, dimension: hiddenDim, topK: effectiveDp)
        let medianLambda = SymmetricEigenSolver.median(sortedDescending: rawDesc)
        let floorValue = max(absoluteFloor, relativeFloor * max(0.0, medianLambda))
        let floored = rawDesc.map { max($0, floorValue) }
        var wWhit = [Float](repeating: 0, count: effectiveDp * hiddenDim)
        for row in 0 ..< effectiveDp {
            let srcCol = effectiveDp - 1 - row
            let invSqrt = 1.0 / floored[row].squareRoot()
            let dstBase = row * hiddenDim
            let srcBase = srcCol * hiddenDim
            for col in 0 ..< hiddenDim {
                wWhit[dstBase + col] = Float(vectorsColMajor[srcBase + col] * invSqrt)
            }
        }
        let mu = mean.map(Float.init)
        guard mu.allSatisfy(\.isFinite), wWhit.allSatisfy(\.isFinite) else {
            throw .inferenceHardwareFailure(reason: "Whitening fit produced non-finite parameters")
        }
        return WhiteningFitResult(
            hiddenDim: hiddenDim,
            projectedDim: effectiveDp,
            mu: mu,
            wWhit: wWhit,
            rawEigenvalues: rawDesc,
            flooredEigenvalues: floored,
            medianEigenvalue: medianLambda
        )
    }

    private mutating func updateChunk(buffer: UnsafeBufferPointer<Float>, startRow: Int, rowCount m: Int) {
        let needed = m * hiddenDim
        if chunkDoubles.count < needed {
            chunkDoubles = [Double](repeating: 0, count: needed)
        }
        let srcOffset = startRow * hiddenDim
        if let srcBase = buffer.baseAddress {
            chunkDoubles.withUnsafeMutableBufferPointer { dstBuf in
                guard let dstBase = dstBuf.baseAddress else { return }
                vDSP_vspdp(srcBase.advanced(by: srcOffset), 1, dstBase, 1, vDSP_Length(needed))
            }
        }
        let ones = [Double](repeating: 1.0, count: m)
        let invM = 1.0 / Double(m)
        chunkDoubles.withUnsafeBufferPointer { matBuf in
            ones.withUnsafeBufferPointer { onesBuf in
                chunkMean.withUnsafeMutableBufferPointer { meanBuf in
                    guard let matBase = matBuf.baseAddress,
                          let onesBase = onesBuf.baseAddress,
                          let meanBase = meanBuf.baseAddress else { return }
                    cblas_dgemv(
                        CblasRowMajor, CblasTrans,
                        Int32(m), Int32(hiddenDim),
                        invM, matBase, Int32(hiddenDim),
                        onesBase, 1, 0.0, meanBase, 1)
                }
            }
        }
        ones.withUnsafeBufferPointer { onesBuf in
            chunkMean.withUnsafeBufferPointer { meanBuf in
                chunkDoubles.withUnsafeMutableBufferPointer { matBuf in
                    guard let onesBase = onesBuf.baseAddress,
                          let meanBase = meanBuf.baseAddress,
                          let matBase = matBuf.baseAddress else { return }
                    cblas_dger(
                        CblasRowMajor, Int32(m), Int32(hiddenDim),
                        -1.0, onesBase, 1, meanBase, 1, matBase, Int32(hiddenDim))
                }
            }
        }
        computeUpperChunkM2(rowCount: m)
        mergeChunk(rowCount: m)
    }

    private mutating func computeUpperChunkM2(rowCount m: Int) {
        guard m > 1 else { return }
        let d = Int32(hiddenDim)
        chunkDoubles.withUnsafeBufferPointer { aPtr in
            chunkM2.withUnsafeMutableBufferPointer { cPtr in
                cblas_dsyrk(CblasRowMajor, CblasUpper, CblasTrans, d, Int32(m), 1.0, aPtr.baseAddress!, d, 0.0, cPtr.baseAddress!, d)
            }
        }
    }

    private mutating func mergeChunk(rowCount m: Int) {
        if count == 0 {
            mean = chunkMean
            if m > 1 {
                copyUpperTriangle(from: chunkM2, into: &m2)
            }
            count = m
            return
        }
        let newCount = count + m
        let scaleMean = Double(m) / Double(newCount)
        let scaleDelta = Double(count) * Double(m) / Double(newCount)
        for col in 0 ..< hiddenDim {
            let diff = chunkMean[col] - mean[col]
            delta[col] = diff
            mean[col] += scaleMean * diff
        }
        if m > 1 {
            addUpperTriangle(chunkM2, into: &m2)
        }
        let d = Int32(hiddenDim)
        delta.withUnsafeBufferPointer { xPtr in
            m2.withUnsafeMutableBufferPointer { aPtr in
                cblas_dsyr(CblasRowMajor, CblasUpper, d, scaleDelta, xPtr.baseAddress!, 1, aPtr.baseAddress!, d)
            }
        }
        count = newCount
    }

    private func copyUpperTriangle(from src: [Double], into dst: inout [Double]) {
        src.withUnsafeBufferPointer { srcBuf in
            dst.withUnsafeMutableBufferPointer { dstBuf in
                guard let sBase = srcBuf.baseAddress, let dBase = dstBuf.baseAddress else { return }
                for row in 0 ..< hiddenDim {
                    let offset = row * hiddenDim + row
                    let len = hiddenDim - row
                    dBase.advanced(by: offset).update(from: sBase.advanced(by: offset), count: len)
                }
            }
        }
    }

    private func addUpperTriangle(_ src: [Double], into dst: inout [Double]) {
        src.withUnsafeBufferPointer { srcBuf in
            dst.withUnsafeMutableBufferPointer { dstBuf in
                guard let sBase = srcBuf.baseAddress, let dBase = dstBuf.baseAddress else { return }
                for row in 0 ..< hiddenDim {
                    let offset = row * hiddenDim + row
                    let len = vDSP_Length(hiddenDim - row)
                    vDSP_vaddD(dBase.advanced(by: offset), 1, sBase.advanced(by: offset), 1, dBase.advanced(by: offset), 1, len)
                }
            }
        }
    }
}

private enum SymmetricEigenSolver {
    static func topEigenpairs(
        matrix: [Double],
        dimension: Int,
        topK: Int
    ) throws(BasaltError) -> (descending: [Double], colMajorVectors: [Double]) {
        var a = matrix
        var n = Int32(dimension)
        var vl = 0.0
        var vu = 0.0
        var il = Int32(dimension - topK + 1)
        var iu = Int32(dimension)
        var abstol = 0.0
        var foundM: Int32 = 0
        var w = [Double](repeating: 0, count: dimension)
        var z = [Double](repeating: 0, count: dimension * topK)
        var isuppz = [Int32](repeating: 0, count: 2 * dimension)
        var workQuery = 0.0
        var lwork: Int32 = -1
        var iworkQuery: Int32 = 0
        var liwork: Int32 = -1
        var info: Int32 = 0
        var jobz: CChar = 86
        var range: CChar = 73
        var uplo: CChar = 85

        dsyevr_(&jobz, &range, &uplo, &n, &a, &n, &vl, &vu, &il, &iu, &abstol, &foundM, &w, &z, &n, &isuppz, &workQuery, &lwork, &iworkQuery, &liwork, &info)
        guard info == 0 else {
            throw .inferenceHardwareFailure(reason: "Accelerate dsyevr_ workspace query failed with info=\(info)")
        }

        lwork = max(1, Int32(workQuery.rounded(.up)))
        liwork = max(1, iworkQuery)
        var work = [Double](repeating: 0, count: Int(lwork))
        var iwork = [Int32](repeating: 0, count: Int(liwork))
        dsyevr_(&jobz, &range, &uplo, &n, &a, &n, &vl, &vu, &il, &iu, &abstol, &foundM, &w, &z, &n, &isuppz, &work, &lwork, &iwork, &liwork, &info)
        guard info == 0, foundM == Int32(topK) else {
            throw .inferenceHardwareFailure(reason: "Accelerate dsyevr_ failed with info=\(info), found=\(foundM), expected=\(topK)")
        }
        return ((0 ..< topK).map { w[topK - 1 - $0] }, z)
    }

    static func median(sortedDescending: [Double]) -> Double {
        let n = sortedDescending.count
        guard n > 0 else { return 0 }
        if n % 2 == 1 { return sortedDescending[n / 2] }
        return 0.5 * (sortedDescending[n / 2 - 1] + sortedDescending[n / 2])
    }
}

public struct StratifiedResidualReservoir {
    public let capacity: Int
    public let hiddenDim: Int
    public private(set) var totalSeen: Int = 0
    public private(set) var samples: [Float] = []
    private var rng: SplitMix64

    public init(capacity: Int, hiddenDim: Int, seed: UInt64) {
        self.capacity = max(0, capacity)
        self.hiddenDim = hiddenDim
        self.rng = SplitMix64(seed: seed)
        if capacity > 0 {
            self.samples.reserveCapacity(capacity * hiddenDim)
        }
    }

    public var storedCount: Int {
        hiddenDim > 0 ? samples.count / hiddenDim : 0
    }

    public mutating func append(batch rows: [Float], count: Int) {
        guard capacity > 0, count > 0 else {
            totalSeen += max(0, count)
            return
        }
        for row in 0 ..< count {
            let start = row * hiddenDim
            let end = start + hiddenDim
            if totalSeen < capacity {
                samples.append(contentsOf: rows[start ..< end])
            } else {
                let slot = Int.random(in: 0 ... totalSeen, using: &rng)
                if slot < capacity {
                    let dstStart = slot * hiddenDim
                    samples.replaceSubrange(dstStart ..< (dstStart + hiddenDim), with: rows[start ..< end])
                }
            }
            totalSeen += 1
        }
    }
}

public struct WhiteningTransform: Sendable, Equatable {
    public let mu: [Float]
    public let wWhit: [Float]
    public let hiddenDim: Int
    public let projectedDim: Int

    public init(mu: [Float], wWhit: [Float], hiddenDim: Int, projectedDim: Int) {
        self.mu = mu
        self.wWhit = wWhit
        self.hiddenDim = hiddenDim
        self.projectedDim = projectedDim
    }

    public func project(_ hidden: [Float]) -> [Float] {
        projectBatch(hidden, count: 1, normalize: false)
    }

    public func projectAndNormalize(_ hidden: [Float]) -> [Float] {
        projectBatch(hidden, count: 1, normalize: true)
    }

    public func projectAndNormalizeBatch(_ rows: [Float], count: Int) -> [Float] {
        projectBatch(rows, count: count, normalize: true)
    }

    public func projectAndNormalizeFP16Bits(_ rows: [Float], count: Int) -> [UInt16] {
        projectBatch(rows, count: count, normalize: true).map { Float16($0).bitPattern }
    }

    public func projectAndNormalize(_ hidden: MLXArray) -> MLXArray {
        let muArray = MLXArray(mu, [hiddenDim])
        let wArray = MLXArray(wWhit, [projectedDim, hiddenDim])
        let centered = hidden.asType(.float32) - muArray
        let projected = matmul(centered, wArray.transposed(1, 0))
        let norm = MLX.maximum(MLX.sqrt((projected * projected).sum(axis: -1, keepDims: true)), MLXArray(Float(1e-12)))
        return (projected / norm).asType(.float16)
    }

    private func projectBatch(_ rows: [Float], count: Int, normalize: Bool) -> [Float] {
        guard count > 0, hiddenDim > 0, projectedDim > 0 else { return [] }
        var centered = [Float](repeating: 0, count: count * hiddenDim)
        for row in 0 ..< count {
            let base = row * hiddenDim
            for col in 0 ..< hiddenDim {
                centered[base + col] = rows[base + col] - mu[col]
            }
        }
        var projected = [Float](repeating: 0, count: count * projectedDim)
        centered.withUnsafeBufferPointer { aPtr in
            wWhit.withUnsafeBufferPointer { bPtr in
                projected.withUnsafeMutableBufferPointer { cPtr in
                    cblas_sgemm(
                        CblasRowMajor, CblasNoTrans, CblasTrans,
                        Int32(count), Int32(projectedDim), Int32(hiddenDim),
                        1.0, aPtr.baseAddress!, Int32(hiddenDim), bPtr.baseAddress!, Int32(hiddenDim),
                        0.0, cPtr.baseAddress!, Int32(projectedDim)
                    )
                }
            }
        }
        guard normalize else { return projected }
        for row in 0 ..< count {
            let base = row * projectedDim
            var normSq = 0.0
            for col in 0 ..< projectedDim {
                let v = Double(projected[base + col])
                normSq += v * v
            }
            let invNorm = Float(1.0 / max(normSq, 1e-24).squareRoot())
            for col in 0 ..< projectedDim {
                projected[base + col] *= invNorm
            }
        }
        return projected
    }
}
