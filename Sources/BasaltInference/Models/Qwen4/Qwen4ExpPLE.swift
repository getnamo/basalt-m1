import BasaltCore
import Foundation
import MLX
import MLXNN

package final class Qwen4ExpNGramEmbedding: Module {
    @ModuleInfo(key: "shards") var shards: [Embedding]
    let shardStarts: [Int]
    let shardSizes: [Int]

    package init(vocabSize: Int, dimensions: Int, numShards: Int) {
        let count = max(1, min(numShards, max(1, vocabSize)))
        let baseSize = vocabSize / count
        var starts: [Int] = []
        var sizes: [Int] = []
        var built: [Embedding] = []
        var offset = 0
        for idx in 0 ..< count {
            let size = idx == count - 1 ? (vocabSize - offset) : baseSize
            starts.append(offset)
            sizes.append(size)
            built.append(Embedding(embeddingCount: size, dimensions: dimensions))
            offset += size
        }
        self.shardStarts = starts
        self.shardSizes = sizes
        self._shards.wrappedValue = built
        super.init()
    }

    package func lookup(_ rowIndices: MLXArray) -> MLXArray {
        let flat = rowIndices.reshaped(-1).asType(.int32)
        if shards.count == 1 {
            return shards[0](flat)
        }
        let dim = shards[0].weight.dim(1)
        var out = MLXArray.zeros([flat.dim(0), dim], dtype: shards[0].weight.dtype)
        for idx in shards.indices {
            let start = shardStarts[idx]
            let size = shardSizes[idx]
            let local = MLX.clip(flat - Int32(start), min: Int32(0), max: Int32(max(0, size - 1)))
            let mask = (flat .>= Int32(start)) .&& (flat .< Int32(start + size))
            let values = shards[idx](local)
            out = MLX.where(mask.expandedDimensions(axis: -1), values, out)
        }
        return out
    }
}

package final class Qwen4ExpPLEEmbedding: Module {
    @ModuleInfo(key: "ngram_embedding") var ngramEmbedding: Qwen4ExpNGramEmbedding

    package init(vocabSize: Int, dimensions: Int, numShards: Int) {
        self._ngramEmbedding.wrappedValue = Qwen4ExpNGramEmbedding(
            vocabSize: vocabSize,
            dimensions: dimensions,
            numShards: numShards
        )
        super.init()
    }
}

package protocol Qwen4PLEHistoryCache: AnyObject {
    var pleHistory: Qwen4PLETokenHistory { get set }
}

package struct Qwen4PLETokenHistory: Sendable {
    package var rows: [[Int32]] = []

    package init() {}

    package mutating func append(_ tokens: MLXArray, limit: Int) {
        let normalized = tokens.ndim == 1 ? tokens.reshaped(1, -1) : tokens
        let batch = normalized.dim(0)
        let steps = normalized.dim(1)
        guard batch > 0, steps > 0, limit > 0 else { return }
        let flat = normalized.asType(.int32).asArray(Int32.self)
        if rows.count < batch {
            rows.append(contentsOf: Array(repeating: [], count: batch - rows.count))
        }
        for b in 0 ..< batch {
            let start = b * steps
            rows[b].append(contentsOf: flat[start ..< (start + steps)])
            if rows[b].count > limit {
                rows[b].removeFirst(rows[b].count - limit)
            }
        }
    }

    package mutating func trim(_ n: Int) {
        guard n > 0 else { return }
        for b in rows.indices {
            rows[b].removeLast(min(n, rows[b].count))
        }
    }

    package func encodedMeta() -> String? {
        guard !rows.isEmpty else { return nil }
        return "ple:" + rows.map { $0.map(String.init).joined(separator: ",") }.joined(separator: ";")
    }

    package mutating func decodeMeta(from metaState: [String]) {
        guard let entry = metaState.first(where: { $0.hasPrefix("ple:") }) else { return }
        let payload = entry.dropFirst(4)
        rows = payload.split(separator: ";", omittingEmptySubsequences: false).map { row in
            row.isEmpty ? [] : row.split(separator: ",").compactMap { Int32($0) }
        }
    }
}

package final class Qwen4ExpPLEBlock: Module {
    @ModuleInfo(key: "ple_embedding") var pleEmbedding: Qwen4ExpPLEEmbedding
    @ModuleInfo(key: "ple_proj") var pleProj: Linear
    @ModuleInfo(key: "ple_norm") var pleNorm: Qwen4RMSNorm

    let pleVocabSize: Int
    let pleNGramSize: Int
    let pleEmbeddingDim: Int
    private var rowStore: NGramRowStore?
    private var pendingPrefetch: (indices: [Int], flight: NGramRowInFlight)?

    package init(_ config: Qwen4ExpConfiguration) {
        self.pleVocabSize = config.pleVocabSize
        self.pleNGramSize = config.pleNGramSize
        self.pleEmbeddingDim = config.pleEmbeddingDim
        self._pleEmbedding.wrappedValue = Qwen4ExpPLEEmbedding(
            vocabSize: config.pleVocabSize,
            dimensions: config.pleEmbeddingDim,
            numShards: config.pleNumShards
        )
        self._pleProj.wrappedValue = Linear(config.pleEmbeddingDim, config.base.hiddenSize, bias: false)
        self._pleNorm.wrappedValue = Qwen4RMSNorm(dimensions: config.base.hiddenSize, eps: config.base.rmsNormEps)
        super.init()
    }

    package func attachRowStore(_ store: NGramRowStore?) {
        self.pendingPrefetch = nil
        self.rowStore = store
    }

    package func beginStepPrefetch(tokenIds: MLXArray, previousToken: Int32 = 0, previousTokens: [[Int32]] = []) {
        guard let rowStore, pendingPrefetch == nil else { return }
        let normalized = tokenIds.ndim == 1 ? tokenIds.reshaped(1, -1) : tokenIds
        let indices = computeRowIndices(tokenIds: normalized, previousToken: previousToken, previousTokens: previousTokens)
        if let flight = try? rowStore.startPrefetch(indices) {
            pendingPrefetch = (indices, flight)
        }
    }

    package func computeRowIndices(tokenIds: MLXArray, previousToken: Int32 = 0, previousTokens: [[Int32]] = []) -> [Int] {
        guard pleVocabSize > 0, tokenIds.size > 0 else { return [] }
        let normalized = tokenIds.ndim == 1 ? tokenIds.reshaped(1, -1) : tokenIds
        let batch = normalized.dim(0)
        let steps = normalized.dim(1)
        let raw = normalized.reshaped(batch, steps).asType(.int32).asArray(Int32.self)
        var out: [Int] = []
        out.reserveCapacity(raw.count)
        let mod = UInt64(pleVocabSize)
        if pleNGramSize <= 1 {
            for tok in raw {
                let signed = Int(tok)
                out.append(((signed % pleVocabSize) + pleVocabSize) % pleVocabSize)
            }
            return out
        }
        let windowLen = pleNGramSize
        for b in 0 ..< batch {
            var window = Self.initialWindow(
                previousToken: previousToken,
                previousTokens: previousTokens,
                batch: b,
                windowLen: windowLen
            )
            for t in 0 ..< steps {
                let cur = raw[b * steps + t]
                window.removeFirst()
                window.append(cur)
                var h: UInt64 = 0xcbf2_9ce4_8422_2325
                for item in window {
                    h ^= UInt64(bitPattern: Int64(item))
                    h &*= 0x0000_0100_0000_01b3
                }
                out.append(Int(h % mod))
            }
        }
        return out
    }

    private static func initialWindow(
        previousToken: Int32,
        previousTokens: [[Int32]],
        batch: Int,
        windowLen: Int
    ) -> [Int32] {
        if previousTokens.isEmpty {
            return Array(repeating: previousToken, count: windowLen)
        }
        let hist = batch < previousTokens.count ? previousTokens[batch] : []
        let tail = hist.suffix(max(0, windowLen - 1))
        return Array(repeating: Int32(0), count: max(0, windowLen - tail.count)) + tail
    }

    package func forward(
        tokenIds: MLXArray,
        previousToken: Int32 = 0,
        previousTokens: [[Int32]] = [],
        dtype: DType
    ) throws(BasaltError) -> MLXArray {
        let normalized = tokenIds.ndim == 1 ? tokenIds.reshaped(1, -1) : tokenIds
        let batch = normalized.dim(0)
        let steps = normalized.dim(1)
        let indices = computeRowIndices(tokenIds: normalized, previousToken: previousToken, previousTokens: previousTokens)
        let rows: MLXArray
        if let rowStore {
            if let pending = pendingPrefetch, pending.indices == indices {
                pendingPrefetch = nil
                rows = try rowStore.consumePrefetch(pending.flight).reshaped(batch, steps, pleEmbeddingDim)
            } else {
                pendingPrefetch = nil
                rows = try rowStore.lookup(indices).reshaped(batch, steps, pleEmbeddingDim)
            }
        } else {
            let idxArray = MLXArray(indices.map(Int32.init))
            rows = pleEmbedding.ngramEmbedding.lookup(idxArray).reshaped(batch, steps, pleEmbeddingDim)
        }
        return pleNorm(pleProj(rows.asType(dtype)))
    }

    package func callAsFunction(
        _ tokenIds: MLXArray,
        previousToken: Int32 = 0,
        previousTokens: [[Int32]] = [],
        dtype: DType
    ) -> MLXArray {
        do {
            return try forward(tokenIds: tokenIds, previousToken: previousToken, previousTokens: previousTokens, dtype: dtype)
        } catch {
            BasaltLogger(module: "Qwen4ExpPLE").warn("Falling back to resident table after rowStore error: \(error)")
            let normalized = tokenIds.ndim == 1 ? tokenIds.reshaped(1, -1) : tokenIds
            let batch = normalized.dim(0)
            let steps = normalized.dim(1)
            let indices = computeRowIndices(tokenIds: normalized, previousToken: previousToken, previousTokens: previousTokens)
            let rows = pleEmbedding.ngramEmbedding
                .lookup(MLXArray(indices.map(Int32.init)))
                .reshaped(batch, steps, pleEmbeddingDim)
            return pleNorm(pleProj(rows.asType(dtype)))
        }
    }
}
