import BasaltCore
import Darwin
import Foundation
import MLX

final class WeakNGramPrefetch {
    weak var flight: NGramRowInFlight?
    init(_ flight: NGramRowInFlight) { self.flight = flight }
}

package final class NGramRowInFlight {
    struct Plan {
        let requestedIndices: [Int]
        let uniqueRows: [Int]
        let gatherMap: [Int32]
        let missed: [(position: Int, rowID: Int)]
        let layout: NGramRowStore.BatchLayout
        let readBytes: Int64
    }

    let plan: Plan
    let scratch: UnsafeMutableRawPointer
    var inFlight: ExpertReader.InFlight?

    init(
        plan: Plan,
        scratch: UnsafeMutableRawPointer,
        inFlight: consuming ExpertReader.InFlight?
    ) {
        self.plan = plan
        self.scratch = scratch
        self.inFlight = inFlight
    }

    deinit {
        inFlight = nil
        scratch.deallocate()
    }
}

extension NGramRowStore {
    public func prefetch(tokenIDs: [Int32], ngramSize: Int = 1) throws(BasaltError) {
        let rows = Self.hashTokenIDs(tokenIDs, vocabSize: index.totalRows, ngramSize: ngramSize)
        try prefetch(rows)
    }

    static func hashTokenIDs(_ tokens: [Int32], vocabSize: Int, ngramSize: Int) -> [Int] {
        guard vocabSize > 0, !tokens.isEmpty else { return [] }
        if ngramSize <= 1 {
            return tokens.map { ((Int($0) % vocabSize) + vocabSize) % vocabSize }
        }
        let mod = UInt64(vocabSize)
        var window = Array(repeating: Int32(0), count: ngramSize)
        var out: [Int] = []
        out.reserveCapacity(tokens.count)
        for cur in tokens {
            window.removeFirst()
            window.append(cur)
            var h: UInt64 = 0xcbf2_9ce4_8422_2325
            for item in window {
                h ^= UInt64(bitPattern: Int64(item))
                h &*= 0x0000_0100_0000_01b3
            }
            out.append(Int(h % mod))
        }
        return out
    }

    package func startPrefetch(_ indices: [Int]) throws(BasaltError) -> NGramRowInFlight? {
        guard !isClosed else {
            throw .inferenceError("ngram row store: store is closed")
        }
        guard !indices.isEmpty else { return nil }
        for row in indices {
            guard row >= 0, row < index.totalRows else {
                throw .inferenceError("ngram row store: index \(row) out of bounds 0..<\(index.totalRows)")
            }
        }
        let (uniqueRows, gatherMap) = Self.deduplicate(indices)
        let layout = try BatchLayout(uniqueCount: uniqueRows.count, index: index)
        let ptr = UnsafeMutableRawPointer.allocate(byteCount: max(1, layout.totalBytes), alignment: 16)
        var handoff = false
        defer {
            if !handoff { ptr.deallocate() }
        }
        var cachedHits: [(position: Int, slot: Int)] = []
        var missed: [(position: Int, rowID: Int)] = []
        var requests: [ExpertReader.Request] = []
        var readBytes: Int64 = 0
        for (position, rowID) in uniqueRows.enumerated() {
            if let slot = cache.touch(rowID) {
                cachedHits.append((position, slot))
            } else {
                let loc = try index.locate(row: rowID)
                missed.append((position, rowID))
                readBytes += appendRequests(for: loc, position: position, base: ptr, layout: layout, into: &requests)
            }
        }
        fillCachedHits(cachedHits, into: ptr, layout: layout)
        let flight = requests.isEmpty ? nil : ExpertReader.InFlight(requests)
        handoff = true
        let wrapper = NGramRowInFlight(
            plan: .init(
                requestedIndices: indices,
                uniqueRows: uniqueRows,
                gatherMap: gatherMap,
                missed: missed,
                layout: layout,
                readBytes: readBytes
            ),
            scratch: ptr,
            inFlight: flight
        )
        activePrefetches.removeAll { $0.flight == nil }
        activePrefetches.append(WeakNGramPrefetch(wrapper))
        return wrapper
    }

    package func consumePrefetch(_ flight: NGramRowInFlight) throws(BasaltError) -> MLXArray {
        guard !isClosed else {
            throw .inferenceError("ngram row store: store is closed")
        }
        flight.inFlight.take()?.finish()
        let plan = flight.plan
        let buffer = Array(UnsafeBufferPointer(
            start: flight.scratch.assumingMemoryBound(to: UInt8.self),
            count: plan.layout.totalBytes))
        insertMissedIntoCache(missed: plan.missed, layout: plan.layout, scratch: buffer)
        recordPrefetchStats(
            misses: plan.missed.count,
            hits: plan.requestedIndices.count - plan.missed.count,
            readBytes: plan.readBytes
        )
        let uniqueOut = Self.decodeBatch(scratch: buffer, layout: plan.layout, index: index)
        guard plan.uniqueRows.count < plan.requestedIndices.count else { return uniqueOut }
        return uniqueOut.take(MLXArray(plan.gatherMap), axis: 0)
    }
}
