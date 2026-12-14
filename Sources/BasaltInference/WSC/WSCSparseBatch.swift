import Foundation
import MLX
import MLXLMCommon
import BasaltCore
import BasaltWSC

public struct WSCResidualConfig: Sendable, Codable, Equatable {
    public var bottleneckDim: Int
    public var tableDropout: Float
    public var replayFraction: Float
    public var n0: Float
    public var topK: Int

    public init(
        bottleneckDim: Int = 1024,
        tableDropout: Float = 0.3,
        replayFraction: Float = 0.15,
        n0: Float = WSCFusionConfig.defaultN0,
        topK: Int = 8
    ) {
        self.bottleneckDim = bottleneckDim
        self.tableDropout = tableDropout
        self.replayFraction = replayFraction
        self.n0 = n0
        self.topK = topK
    }

    public func validate(prefix: String = "wsc_residual") throws(BasaltError) {
        guard bottleneckDim > 0 else {
            throw .invalidRequestStructure(details: "\(prefix): bottleneckDim must be > 0, got \(bottleneckDim)")
        }
        guard tableDropout.isFinite, tableDropout >= 0, tableDropout <= 1 else {
            throw .invalidRequestStructure(details: "\(prefix): tableDropout must be in [0, 1], got \(tableDropout)")
        }
        guard replayFraction.isFinite, replayFraction >= 0, replayFraction < 1 else {
            throw .invalidRequestStructure(details: "\(prefix): replayFraction must be in [0, 1), got \(replayFraction)")
        }
        guard n0.isFinite, n0 > 0 else {
            throw .invalidRequestStructure(details: "\(prefix): n0 must be positive and finite, got \(n0)")
        }
        guard topK > 0, topK <= BWSTFormat.maxContinuations else {
            throw .invalidRequestStructure(
                details: "\(prefix): topK must be in 1...\(BWSTFormat.maxContinuations), got \(topK)"
            )
        }
    }
}

public struct WSCSparseLookupBatch: Sendable, Equatable {
    public let batchSize: Int
    public let seqLen: Int
    public let width: Int
    public let ids: [Int32]
    public let probs: [Float]
    public let meta: [Float]

    public init(batchSize: Int, seqLen: Int, width: Int, ids: [Int32], probs: [Float], meta: [Float]) {
        self.batchSize = batchSize
        self.seqLen = seqLen
        self.width = width
        self.ids = ids
        self.probs = probs
        self.meta = meta
    }

    public static func empty(batchSize: Int, seqLen: Int, width: Int) -> WSCSparseLookupBatch {
        let count = max(0, batchSize) * max(0, seqLen) * max(1, width)
        let rows = max(0, batchSize) * max(0, seqLen)
        var meta = [Float](repeating: 0, count: rows * 4)
        for index in 0 ..< rows {
            meta[index * 4 + 2] = 1
        }
        return WSCSparseLookupBatch(
            batchSize: max(0, batchSize),
            seqLen: max(0, seqLen),
            width: max(1, width),
            ids: [Int32](repeating: 0, count: count),
            probs: [Float](repeating: 0, count: count),
            meta: meta
        )
    }

    public static func concatenateRows(_ batches: [WSCSparseLookupBatch], width: Int) -> WSCSparseLookupBatch {
        guard let first = batches.first else {
            return empty(batchSize: 0, seqLen: 0, width: width)
        }
        if batches.count == 1 { return first }
        let seqLen = first.seqLen
        var ids: [Int32] = []
        var probs: [Float] = []
        var meta: [Float] = []
        ids.reserveCapacity(batches.reduce(0) { $0 + $1.ids.count })
        probs.reserveCapacity(batches.reduce(0) { $0 + $1.probs.count })
        meta.reserveCapacity(batches.reduce(0) { $0 + $1.meta.count })
        for batch in batches where batch.seqLen == seqLen && batch.width == width {
            ids.append(contentsOf: batch.ids)
            probs.append(contentsOf: batch.probs)
            meta.append(contentsOf: batch.meta)
        }
        return WSCSparseLookupBatch(
            batchSize: batches.count,
            seqLen: seqLen,
            width: width,
            ids: ids,
            probs: probs,
            meta: meta
        )
    }

    public func slice(tokenRange: Range<Int>) -> WSCSparseLookupBatch {
        let lo = max(0, tokenRange.lowerBound)
        let hi = min(seqLen, max(lo, tokenRange.upperBound))
        let sliceLen = hi - lo
        if sliceLen == seqLen && lo == 0 { return self }
        guard sliceLen > 0, batchSize > 0 else {
            return .empty(batchSize: batchSize, seqLen: 0, width: width)
        }
        var outIds: [Int32] = []
        var outProbs: [Float] = []
        var outMeta: [Float] = []
        outIds.reserveCapacity(batchSize * sliceLen * width)
        outProbs.reserveCapacity(batchSize * sliceLen * width)
        outMeta.reserveCapacity(batchSize * sliceLen * 4)
        for row in 0 ..< batchSize {
            let rowTokenBase = row * seqLen
            let idStart = (rowTokenBase + lo) * width
            let idEnd = (rowTokenBase + hi) * width
            outIds.append(contentsOf: ids[idStart ..< idEnd])
            outProbs.append(contentsOf: probs[idStart ..< idEnd])
            let metaStart = (rowTokenBase + lo) * 4
            let metaEnd = (rowTokenBase + hi) * 4
            outMeta.append(contentsOf: meta[metaStart ..< metaEnd])
        }
        return WSCSparseLookupBatch(
            batchSize: batchSize,
            seqLen: sliceLen,
            width: width,
            ids: outIds,
            probs: outProbs,
            meta: outMeta
        )
    }

    public var hasActiveHit: Bool {
        var index = 0
        while index < meta.count {
            if meta[index] > 0 { return true }
            index += 4
        }
        return false
    }

    public func makeMLXArrays() -> (ids: MLXArray, probs: MLXArray, meta: MLXArray) {
        (
            MLXArray(ids, [batchSize, seqLen, width]),
            MLXArray(probs, [batchSize, seqLen, width]),
            MLXArray(meta, [batchSize, seqLen, 4])
        )
    }
}

public enum WSCSparseBatchBuilder {
    public static func buildSync(
        tokens: [[UInt32]],
        lookup: (any WSCArchiveLookup)?,
        vocabSize: Int,
        config: WSCResidualConfig,
        dropoutSeed: UInt64? = nil
    ) -> WSCSparseLookupBatch {
        guard let lookup else {
            let seqLen = tokens.map(\.count).max() ?? 0
            return .empty(batchSize: tokens.count, seqLen: seqLen, width: config.topK)
        }
        let bounds = contextBounds(minOrder: lookup.minOrder, maxOrder: lookup.maxOrder)
        let kept = computeKeepMask(tokens: tokens, dropout: config.tableDropout, seed: dropoutSeed)
        let options = SparsePackOptions(vocabSize: vocabSize, config: config, bounds: bounds)
        return packBatch(tokens: tokens, keepMask: kept, options: options) { suffix in
            lookup.tryLookupSync(contextTokens: suffix)
        }
    }

    public static func build(
        tokens: [[UInt32]],
        archive: BWSTArchive,
        vocabSize: Int,
        config: WSCResidualConfig,
        dropoutSeed: UInt64? = nil
    ) async throws -> WSCSparseLookupBatch {
        let bounds = contextBounds(minOrder: Int(archive.header.minOrder), maxOrder: Int(archive.header.maxOrder))
        let kept = computeKeepMask(tokens: tokens, dropout: config.tableDropout, seed: dropoutSeed)
        let cache = try await prefetchFromArchive(
            tokens: tokens,
            keepMask: kept,
            bounds: bounds,
            archive: archive
        )
        let options = SparsePackOptions(vocabSize: vocabSize, config: config, bounds: bounds)
        return packBatch(tokens: tokens, keepMask: kept, options: options) { suffix in
            cache[suffix] ?? nil
        }
    }

    public static func resolveTailSync(
        historyPrefix: [UInt32],
        tailTokens: [UInt32],
        lookup: any WSCArchiveLookup,
        vocabSize: Int,
        width: Int,
        n0: Float
    ) -> WSCSparseLookupBatch {
        let bounds = contextBounds(minOrder: lookup.minOrder, maxOrder: lookup.maxOrder)
        let combined = historyPrefix + tailTokens
        let start = historyPrefix.count
        var config = WSCResidualConfig(tableDropout: 0, n0: n0, topK: width)
        config.tableDropout = 0
        var storage = SparseBuffers(batchSize: 1, seqLen: tailTokens.count, width: width)
        for offset in 0 ..< tailTokens.count {
            let entry = resolveSync(
                sequence: combined,
                endIndex: start + offset,
                bounds: bounds
            ) { suffix in
                lookup.tryLookupSync(contextTokens: suffix)
            }
            storage.write(
                row: 0,
                col: offset,
                seqLen: tailTokens.count,
                entry: entry,
                vocabSize: vocabSize,
                config: config
            )
        }
        return storage.finish(batchSize: 1, seqLen: tailTokens.count, width: width)
    }

    static func contextBounds(minOrder: Int, maxOrder: Int) -> (minLen: Int, maxLen: Int) {
        (max(1, minOrder - 1), max(0, maxOrder - 1))
    }

    private static func computeKeepMask(tokens: [[UInt32]], dropout: Float, seed: UInt64?) -> [[Bool]] {
        var rng = seed.map { SplitMix64(seed: $0) }
        return tokens.map { row in
            row.map { _ in
                if dropout <= 0 { return true }
                if dropout >= 1 { return false }
                guard var generator = rng else { return true }
                let sample = Double(generator.next() & 0x1F_FFFF_FFFF_FFFF) / Double(1 << 53)
                rng = generator
                return sample >= Double(dropout)
            }
        }
    }

    private static func prefetchFromArchive(
        tokens: [[UInt32]],
        keepMask: [[Bool]],
        bounds: (minLen: Int, maxLen: Int),
        archive: BWSTArchive
    ) async throws -> [[UInt32]: WSCContextEntry?] {
        var memo: [[UInt32]: WSCContextEntry?] = [:]
        guard bounds.maxLen >= bounds.minLen else { return memo }
        for (rowIndex, row) in tokens.enumerated() {
            for pos in row.indices where keepMask[rowIndex][pos] {
                let upper = min(pos + 1, bounds.maxLen)
                guard upper >= bounds.minLen else { continue }
                for length in stride(from: upper, through: bounds.minLen, by: -1) {
                    let suffix = Array(row[(pos + 1 - length) ... pos])
                    if let cached = memo[suffix] {
                        if cached != nil { break }
                        continue
                    }
                    let fetched = try await archive.lookup(contextTokens: suffix)
                    memo[suffix] = fetched
                    if fetched != nil { break }
                }
            }
        }
        return memo
    }

    private static func resolveSync(
        sequence: [UInt32],
        endIndex: Int,
        bounds: (minLen: Int, maxLen: Int),
        fetch: ([UInt32]) -> WSCContextEntry?
    ) -> WSCContextEntry? {
        let upper = min(endIndex + 1, bounds.maxLen)
        guard upper >= bounds.minLen else { return nil }
        for length in stride(from: upper, through: bounds.minLen, by: -1) {
            let suffix = Array(sequence[(endIndex + 1 - length) ... endIndex])
            if let hit = fetch(suffix) {
                return hit
            }
        }
        return nil
    }

    private struct SparsePackOptions {
        let vocabSize: Int
        let config: WSCResidualConfig
        let bounds: (minLen: Int, maxLen: Int)
    }

    private static func packBatch(
        tokens: [[UInt32]],
        keepMask: [[Bool]],
        options: SparsePackOptions,
        fetch: ([UInt32]) -> WSCContextEntry?
    ) -> WSCSparseLookupBatch {
        let batchSize = tokens.count
        let seqLen = tokens.map(\.count).max() ?? 0
        var storage = SparseBuffers(batchSize: batchSize, seqLen: seqLen, width: options.config.topK)
        for rowIndex in 0 ..< batchSize {
            let row = tokens[rowIndex]
            for pos in row.indices where keepMask[rowIndex][pos] {
                let entry = resolveSync(sequence: row, endIndex: pos, bounds: options.bounds, fetch: fetch)
                storage.write(
                    row: rowIndex,
                    col: pos,
                    seqLen: seqLen,
                    entry: entry,
                    vocabSize: options.vocabSize,
                    config: options.config
                )
            }
        }
        return storage.finish(batchSize: batchSize, seqLen: seqLen, width: options.config.topK)
    }
}

private struct SparseBuffers {
    private var ids: [Int32]
    private var probs: [Float]
    private var meta: [Float]
    private let width: Int

    init(batchSize: Int, seqLen: Int, width: Int) {
        let safeBatch = max(0, batchSize)
        let safeSeq = max(0, seqLen)
        let safeWidth = max(1, width)
        self.width = safeWidth
        self.ids = [Int32](repeating: 0, count: safeBatch * safeSeq * safeWidth)
        self.probs = [Float](repeating: 0, count: safeBatch * safeSeq * safeWidth)
        self.meta = [Float](repeating: 0, count: safeBatch * safeSeq * 4)
        for index in 0 ..< (safeBatch * safeSeq) {
            self.meta[index * 4 + 2] = 1
        }
    }

    mutating func write(
        row: Int,
        col: Int,
        seqLen: Int,
        entry: WSCContextEntry?,
        vocabSize: Int,
        config: WSCResidualConfig
    ) {
        guard let entry else { return }
        let activeCount = min(Int(entry.header.count), BWSTFormat.maxContinuations)
        guard activeCount > 0, entry.header.contextCount > 0 else { return }
        let slotBase = (row * seqLen + col) * width
        let metaBase = (row * seqLen + col) * 4
        var keptCount = 0
        var sumProb: Double = 0
        var seen: Set<Int32> = []
        seen.reserveCapacity(width)
        for index in 0 ..< activeCount {
            let continuation = entry.entries[index]
            guard keptCount < width, continuation.tokenID < UInt32(max(0, vocabSize)) else { continue }
            let tokenID = Int32(continuation.tokenID)
            guard seen.insert(tokenID).inserted else { continue }
            let prob = exp(Double(continuation.logProb))
            guard prob.isFinite, prob > 0 else { continue }
            ids[slotBase + keptCount] = tokenID
            probs[slotBase + keptCount] = Float(prob)
            sumProb += prob
            keptCount += 1
        }
        guard keptCount > 0, sumProb > 0 else { return }
        let clampedMass = Float(min(1.0, max(0.0, sumProb)))
        let nc = Float(entry.header.contextCount)
        let kappa = (nc + config.n0) > 0 ? min(1, max(0, nc / (nc + config.n0))) : 0
        let normalizedCount = Float(Foundation.log1p(Double(entry.header.contextCount)) / 16.0)
        let entropyNorm = Self.normalizedEntropy(
            probs: probs[slotBase ..< (slotBase + keptCount)],
            totalMass: sumProb,
            width: width
        )
        meta[metaBase] = kappa
        meta[metaBase + 1] = normalizedCount
        meta[metaBase + 2] = max(0, min(1, 1 - clampedMass))
        meta[metaBase + 3] = entropyNorm
    }

    func finish(batchSize: Int, seqLen: Int, width: Int) -> WSCSparseLookupBatch {
        WSCSparseLookupBatch(
            batchSize: max(0, batchSize),
            seqLen: max(0, seqLen),
            width: max(1, width),
            ids: ids,
            probs: probs,
            meta: meta
        )
    }

    private static func normalizedEntropy(
        probs: ArraySlice<Float>,
        totalMass: Double,
        width: Int
    ) -> Float {
        guard width > 1, totalMass > 0 else { return 0 }
        var entropy: Double = 0
        for p in probs {
            let norm = Double(p) / totalMass
            if norm > 0 {
                entropy -= norm * Foundation.log(norm)
            }
        }
        let denom = Foundation.log(Double(width))
        guard denom > 0, entropy.isFinite else { return 0 }
        return Float(min(1.0, max(0.0, entropy / denom)))
    }
}

package protocol WSCResidualBatchResolver: AnyObject {
    func resolveSparseBatch(forTokens tokens: MLXArray, width: Int, n0: Float) -> WSCSparseLookupBatch
}

package final class WSCResidualBatchCursor {
    private let batch: WSCSparseLookupBatch
    private var tokenCursor = 0

    package init(batch: WSCSparseLookupBatch) {
        self.batch = batch
    }

    package func consume(batchSize: Int, seqLen: Int, width: Int) -> WSCSparseLookupBatch {
        guard batch.batchSize == batchSize,
              batch.width == width,
              seqLen > 0,
              tokenCursor + seqLen <= batch.seqLen
        else {
            return .empty(batchSize: batchSize, seqLen: seqLen, width: width)
        }
        let sliced = batch.slice(tokenRange: tokenCursor ..< (tokenCursor + seqLen))
        tokenCursor += seqLen
        return sliced
    }
}

package enum WSCResidualContextSlot {
    private static let key = "basalt.wsc.residualBatchCursor"

    package static var current: WSCResidualBatchCursor? {
        Thread.current.threadDictionary[key] as? WSCResidualBatchCursor
    }

    package static func withBatch<R>(_ batch: WSCSparseLookupBatch?, _ body: () throws -> R) rethrows -> R {
        let cursor = batch.map { WSCResidualBatchCursor(batch: $0) }
        return try withCursor(cursor, body)
    }

    private static func withCursor<R>(_ cursor: WSCResidualBatchCursor?, _ body: () throws -> R) rethrows -> R {
        let dict = Thread.current.threadDictionary
        let previous = dict[key]
        if cursor == nil && previous == nil {
            return try body()
        }
        if let cursor {
            dict[key] = cursor
        } else {
            dict.removeObject(forKey: key)
        }
        defer {
            if let previous {
                dict[key] = previous
            } else {
                dict.removeObject(forKey: key)
            }
        }
        return try body()
    }
}
