import Foundation
import MLX
import MLXNN
import Synchronization
import Testing
@testable import BasaltCore
@testable import BasaltInference

private actor PrefetchGate {
    private var enteredRows: [Int] = []
    private var released = false
    private var entryWaiters: [(target: Int, continuation: CheckedContinuation<Void, Never>)] = []
    private var releaseWaiters: [CheckedContinuation<Void, Never>] = []

    var enteredCount: Int { enteredRows.count }

    func hold(row: Int) async {
        enteredRows.append(row)
        var remaining: [(target: Int, continuation: CheckedContinuation<Void, Never>)] = []
        for waiter in entryWaiters {
            if enteredRows.count >= waiter.target {
                waiter.continuation.resume()
            } else {
                remaining.append(waiter)
            }
        }
        entryWaiters = remaining
        guard !released else { return }
        await withCheckedContinuation { releaseWaiters.append($0) }
    }

    func waitForEntry(count: Int = 1) async {
        guard enteredRows.count < count else { return }
        await withCheckedContinuation { entryWaiters.append((count, $0)) }
    }

    func release() {
        released = true
        let waiters = releaseWaiters
        releaseWaiters.removeAll()
        for waiter in waiters { waiter.resume() }
    }
}

private actor CancellableDeadlineGate {
    private enum Slot {
        case pending
        case waiting(CheckedContinuation<Void, any Error>)
    }

    private var nextID: UInt64 = 0
    private var armed = false
    private var triggered = false
    private var armWaiters: [CheckedContinuation<Void, Never>] = []
    private var slots: [UInt64: Slot] = [:]

    func wait() async throws {
        let id = nextID
        nextID &+= 1
        armed = true
        let waiters = armWaiters
        armWaiters.removeAll()
        for waiter in waiters { waiter.resume() }
        if triggered { return }
        slots[id] = .pending
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, any Error>) in
                if triggered {
                    slots.removeValue(forKey: id)
                    continuation.resume()
                    return
                }
                guard let slot = slots[id], case .pending = slot, !Task.isCancelled else {
                    slots.removeValue(forKey: id)
                    continuation.resume(throwing: CancellationError())
                    return
                }
                slots[id] = .waiting(continuation)
            }
        } onCancel: {
            Task { await self.cancel(id: id) }
        }
    }

    func waitForArmed() async {
        guard !armed else { return }
        await withCheckedContinuation { armWaiters.append($0) }
    }

    func trigger() {
        triggered = true
        let existing = slots
        slots.removeAll()
        for slot in existing.values {
            if case .waiting(let continuation) = slot { continuation.resume() }
        }
    }

    private func cancel(id: UInt64) {
        guard let slot = slots.removeValue(forKey: id) else { return }
        if case .waiting(let continuation) = slot { continuation.resume(throwing: CancellationError()) }
    }
}

@Suite("NGramPrefetchReducer pure value core: deduplication, epoch guards, cache bounds, and telemetry (#639)")
struct NGramPrefetchReducerTests {
    @Test("Deduplicates scheduled indices in order, bounds ready cache capacity, and evicts previous epoch entries immediately")
    func deduplicationBoundsAndImmediateEviction() throws {
        var reducer = NGramPrefetchReducer(maxCachedRows: 3)
        #expect(reducer.epoch == 0 && reducer.stats.hitRate == 0)

        let plan = reducer.schedule(rowIndices: [5, 12, 5, 19, 12, 23])
        #expect(plan.epoch == 1 && plan.toFetch == [5, 12, 19])
        #expect(reducer.pending == [5, 12, 19] && reducer.stats.deduplicatedRows == 2)

        let accepted = reducer.complete(epoch: plan.epoch, rows: [
            5: [1, 2], 12: [3, 4], 19: [5, 6], 99: [7, 8],
        ])
        #expect(accepted && reducer.pending.isEmpty && reducer.ready.count == 3 && reducer.ready[99] == nil)

        let hit5a = reducer.take(rowIndex: 5)
        let hit12 = reducer.take(rowIndex: 12)
        let hit5b = reducer.take(rowIndex: 5)
        let miss77 = reducer.take(rowIndex: 77)
        #expect(hit5a == [1, 2])
        #expect(hit12 == [3, 4])
        #expect(hit5b == [1, 2])
        #expect(miss77 == nil)
        reducer.recordMiss()
        #expect(reducer.stats.hits == 3 && reducer.stats.misses == 1 && reducer.stats.hitRate == 0.75)

        let next = reducer.schedule(rowIndices: [42])
        #expect(next.epoch == 2 && next.toFetch == [42] && reducer.ready.isEmpty)
        let evicted5 = reducer.take(rowIndex: 5)
        #expect(evicted5 == nil)

        var zeroCap = NGramPrefetchReducer(maxCachedRows: 0)
        let zeroPlan = zeroCap.schedule(rowIndices: [1, 2, 1])
        #expect(zeroPlan.toFetch.isEmpty && zeroCap.stats.deduplicatedRows == 1)
        let zeroAccepted = zeroCap.complete(epoch: zeroPlan.epoch, rows: [1: [9]])
        #expect(zeroAccepted && zeroCap.ready.isEmpty)

        let encoded = try JSONEncoder().encode(reducer.stats)
        let decoded = try JSONDecoder().decode(NGramPrefetchStats.self, from: encoded)
        #expect(decoded == reducer.stats)
    }

    @Test("Rejects stale-epoch, deadline-expired, and cancelled completions with distinct drop counters and supports reset")
    func staleLateAndCancelledDropAccounting() {
        var reducer = NGramPrefetchReducer(maxCachedRows: 8)
        let first = reducer.schedule(rowIndices: [1, 2])
        let second = reducer.schedule(rowIndices: [3, 4])
        let staleDone = reducer.complete(epoch: first.epoch, rows: [1: [0xAA]])
        #expect(!staleDone)
        #expect(reducer.ready.isEmpty && reducer.stats.staleEpochDrops == 1)
        #expect(reducer.stats.lateDrops == 0 && reducer.stats.cancelledDrops == 0)

        reducer.expireDeadline()
        #expect(reducer.epoch == second.epoch + 1 && reducer.pending.isEmpty)
        let lateDone = reducer.complete(epoch: second.epoch, rows: [3: [0xBB]])
        #expect(!lateDone)
        #expect(reducer.ready.isEmpty && reducer.stats.lateDrops == 1)

        let third = reducer.schedule(rowIndices: [5])
        reducer.cancel()
        #expect(reducer.epoch == third.epoch + 1 && reducer.pending.isEmpty)
        let cancelledDone = reducer.complete(epoch: third.epoch, rows: [5: [0xCC]])
        #expect(!cancelledDone)
        #expect(reducer.ready.isEmpty && reducer.stats.cancelledDrops == 1)

        let unknownDone = reducer.complete(epoch: 999, rows: [9: [0xDD]])
        #expect(!unknownDone)
        #expect(reducer.stats.staleEpochDrops == 2)

        reducer.reset()
        #expect(reducer.epoch == 0 && reducer.pending.isEmpty && reducer.ready.isEmpty)
        #expect(reducer.stats == NGramPrefetchStats())
    }
}

@Suite("NGramPrefetchScheduler deterministic async scheduling, deadline fallback, and epoch cancellation (#639)")
struct NGramPrefetchSchedulerAsyncTests {
    @Test("Prefetch completing before layer 2 arrives yields 100% hit rate, exact bytes, duplicate order, and zero fallback calls", .timeLimit(.minutes(1)))
    func prefetchHitPathExactBytesAndDuplicates() async throws {
        let loadedRows = Mutex<[Int]>([])
        let fallbackRows = Mutex<[Int]>([])
        let scheduler = NGramPrefetchScheduler(maxCachedRows: 16) { row in
            loadedRows.withLock { $0.append(row) }
            return [UInt8(truncatingIfNeeded: row), UInt8(truncatingIfNeeded: row ^ 0x5A)]
        }
        defer { await scheduler.finish() }

        let batch = [5, 12, 5, 19, 12]
        let epoch = await scheduler.prefetch(rowIndices: batch)
        #expect(epoch == 1)
        await scheduler.drainInFlight()

        let rows = try await scheduler.consumeBytes(for: batch) { row in
            fallbackRows.withLock { $0.append(row) }
            return [0xFF, UInt8(truncatingIfNeeded: row)]
        }
        let expectedRows: [[UInt8]] = [
            [5, 5 ^ 0x5A], [12, 12 ^ 0x5A], [5, 5 ^ 0x5A], [19, 19 ^ 0x5A], [12, 12 ^ 0x5A],
        ]
        #expect(rows == expectedRows)
        #expect(loadedRows.withLock { $0 } == [5, 12, 19])
        #expect(fallbackRows.withLock { $0 }.isEmpty)

        let stats = await scheduler.stats
        #expect(stats.hits == 5 && stats.misses == 0 && stats.hitRate == 1.0)
        #expect(stats.deduplicatedRows == 2 && stats.lateDrops == 0 && stats.staleEpochDrops == 0 && stats.cancelledDrops == 0)
    }

    @Test("Immediate consume while prefetch is blocked falls back cleanly without hanging and records lateDrops after delayed read arrives", .timeLimit(.minutes(1)))
    func blockedPrefetchImmediateFallbackAndLateDrop() async throws {
        let gate = PrefetchGate()
        let fallbackRows = Mutex<[Int]>([])
        let scheduler = NGramPrefetchScheduler(maxCachedRows: 8) { row in
            await gate.hold(row: row)
            return [0xAA, UInt8(truncatingIfNeeded: row)]
        }
        defer { await scheduler.finish() }
        defer { await gate.release() }

        await scheduler.prefetch(rowIndices: [10, 20])
        await gate.waitForEntry(count: 1)

        let rows = try await scheduler.consumeBytes(for: [10, 20], deadline: .zero) { row in
            fallbackRows.withLock { $0.append(row) }
            return [0xBB, UInt8(truncatingIfNeeded: row)]
        }
        #expect(rows == [[0xBB, 10], [0xBB, 20]])
        #expect(fallbackRows.withLock { $0 } == [10, 20])

        let beforeRelease = await scheduler.stats
        #expect(beforeRelease.hits == 0 && beforeRelease.misses == 2 && beforeRelease.hitRate == 0)

        await gate.release()
        await scheduler.drainInFlight()

        let afterRelease = await scheduler.stats
        #expect(afterRelease.lateDrops == 1)
        #expect(await scheduler.readyRowCount == 0)
    }

    @Test("Positive deadline hits when prefetch finishes before the deadline fires", .timeLimit(.minutes(1)))
    func positiveDeadlineHitsWhenPrefetchWins() async throws {
        let loadGate = PrefetchGate()
        let deadlineGate = CancellableDeadlineGate()
        let scheduler = NGramPrefetchScheduler(
            maxCachedRows: 8,
            waitForDeadline: { _ in try await deadlineGate.wait() },
            loader: { row in
                await loadGate.hold(row: row)
                return [0xAA, UInt8(truncatingIfNeeded: row)]
            }
        )
        defer { await scheduler.finish() }
        defer { await loadGate.release() }

        await scheduler.prefetch(rowIndices: [7])
        await loadGate.waitForEntry(count: 1)
        let consumeTask = Task {
            try await scheduler.consumeBytes(for: [7], deadline: .seconds(1)) { row in
                [0xFF, UInt8(truncatingIfNeeded: row)]
            }
        }
        await deadlineGate.waitForArmed()
        await loadGate.release()
        let rows = try await consumeTask.value
        let stats = await scheduler.stats
        #expect(rows == [[0xAA, 7]] && stats.hits == 1 && stats.misses == 0)
    }

    @Test("Positive deadline falls back cleanly when the deadline fires before a blocked prefetch completes", .timeLimit(.minutes(1)))
    func positiveDeadlineFallsBackWhenDeadlineExpires() async throws {
        let loadGate = PrefetchGate()
        let deadlineGate = CancellableDeadlineGate()
        let scheduler = NGramPrefetchScheduler(
            maxCachedRows: 8,
            waitForDeadline: { _ in try await deadlineGate.wait() },
            loader: { row in
                await loadGate.hold(row: row)
                return [0xAA, UInt8(truncatingIfNeeded: row)]
            }
        )
        defer { await scheduler.finish() }
        defer { await loadGate.release() }

        await scheduler.prefetch(rowIndices: [8])
        await loadGate.waitForEntry(count: 1)
        let consumeTask = Task {
            try await scheduler.consumeBytes(for: [8], deadline: .seconds(1)) { row in
                [0xDD, UInt8(truncatingIfNeeded: row)]
            }
        }
        await deadlineGate.waitForArmed()
        await deadlineGate.trigger()
        let rows = try await consumeTask.value
        #expect(rows == [[0xDD, 8]])

        await loadGate.release()
        await scheduler.drainInFlight()
        let stats = await scheduler.stats
        #expect(stats.misses == 1 && stats.lateDrops == 1)
    }

    @Test("Starting a new step cancels the previous prefetch, discards stale results via epoch guard, and explicit cancel counts cancelledDrops", .timeLimit(.minutes(1)))
    func newStepCancelsPreviousAndDiscardsStaleResults() async throws {
        let gate1 = PrefetchGate()
        let scheduler = NGramPrefetchScheduler(maxCachedRows: 8) { row in
            if row < 100 {
                await gate1.hold(row: row)
                return [0x11, UInt8(truncatingIfNeeded: row)]
            }
            return [0x22, UInt8(truncatingIfNeeded: row - 100)]
        }
        defer { await scheduler.finish() }
        defer { await gate1.release() }

        let e1 = await scheduler.prefetch(rowIndices: [10, 20])
        await gate1.waitForEntry(count: 1)
        let e2 = await scheduler.prefetch(rowIndices: [105, 106])
        #expect(e2 > e1)

        await gate1.release()
        await scheduler.drainInFlight()

        #expect(await gate1.enteredCount == 1)
        #expect(await scheduler.stats.staleEpochDrops == 1)

        let step2Rows = try await scheduler.consumeBytes(for: [105, 106]) { _ in [0xEE] }
        let step2Stats = await scheduler.stats
        #expect(step2Rows == [[0x22, 5], [0x22, 6]] && step2Stats.hits == 2 && step2Stats.misses == 0)
        #expect(await scheduler.takeReadyBytes(for: [10]) == [nil])

        let cancelGate = PrefetchGate()
        let cancelScheduler = NGramPrefetchScheduler(maxCachedRows: 8) { row in
            await cancelGate.hold(row: row)
            return [0x33, UInt8(truncatingIfNeeded: row)]
        }
        defer { await cancelScheduler.finish() }
        defer { await cancelGate.release() }

        await cancelScheduler.prefetch(rowIndices: [1, 2])
        await cancelGate.waitForEntry(count: 1)
        await cancelScheduler.cancel()
        await cancelGate.release()
        await cancelScheduler.drainInFlight()
        #expect(await cancelScheduler.stats.cancelledDrops == 1)
    }

    @Test("finish() runs shielded teardown once even under task cancellation and ignores subsequent prefetches", .timeLimit(.minutes(1)))
    func shieldedFinishUnderCancellation() async {
        let finishCount = Mutex(0)
        let sawCancelledInShield = Mutex(true)
        let scheduler = NGramPrefetchScheduler(
            maxCachedRows: 4,
            onFinish: {
                sawCancelledInShield.withLock { $0 = Task.isCancelled }
                finishCount.withLock { $0 += 1 }
            },
            loader: { row in [UInt8(truncatingIfNeeded: row)] }
        )
        let teardownTask = Task {
            await scheduler.finish()
        }
        teardownTask.cancel()
        await teardownTask.value
        await scheduler.finish()
        #expect(finishCount.withLock { $0 } == 1)
        #expect(!sawCancelledInShield.withLock { $0 })

        let epochBefore = await scheduler.epoch
        let epochAfter = await scheduler.prefetch(rowIndices: [1, 2, 3])
        let pendingAfter = await scheduler.pendingRows
        #expect(epochAfter == epochBefore && pendingAfter.isEmpty)
    }
}

@Suite("NGramPrefetchScheduler bitwise parity with NGramRowStore across float16, bfloat16, float32, and quantized tables (#639)", .serialized)
struct NGramPrefetchBitwiseParityTests {
    @Test("Prefetched dense rows match synchronous NGramRowStore lookup bit-for-bit across float16, bfloat16, and float32 with duplicates",
          arguments: [DType.float16, DType.bfloat16, DType.float32])
    func denseFloatBitwiseParityWithDuplicates(dtype: DType) async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("ngram-prefetch-\(dtype)-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)

        let totalRows = 32
        let embedDim = 64
        let rawWeight = withRandomState(MLXRandom.RandomState(seed: 137)) {
            MLXRandom.normal([totalRows, embedDim]).asType(dtype)
        }
        eval(rawWeight)

        let url = dir.appendingPathComponent("model.safetensors")
        let prefix = "model.ple.ple_embedding.ngram_embedding.shards"
        try MLX.save(arrays: [
            "\(prefix).0.weight": rawWeight[0 ..< 13],
            "\(prefix).1.weight": rawWeight[13 ..< totalRows],
        ], url: url)

        let store = try NGramRowStore(shards: [url], config: .init(maxCachedRows: 4))
        defer { store.close() }
        let scheduler = try NGramPrefetchScheduler.makeDiskScheduler(for: store)
        defer { await scheduler.finish() }

        let batch = [0, 12, 13, 31, 12, 0, 13]
        await scheduler.prefetch(rowIndices: batch)
        await scheduler.drainInFlight()

        let prefetched = await scheduler.takeReadyBytes(for: batch)
        let stats = await scheduler.stats
        #expect(prefetched.allSatisfy { $0 != nil } && stats.hitRate == 1.0 && stats.deduplicatedRows == 3)

        let decodedByIndex = try NGramPrefetchScheduler.resolveAndDecode(rowIndices: batch, prefetched: prefetched, store: store)
        let rawRows = try prefetched.map { try #require($0) }
        let decodedByDType = try NGramPrefetchScheduler.decodeRows(rawRows, dtype: dtype, width: embedDim)
        let expected = try store.lookup(batch)
        eval(decodedByIndex, decodedByDType, expected)

        #expect(decodedByIndex.shape == expected.shape && decodedByIndex.dtype == expected.dtype)
        #expect(MLX.arrayEqual(decodedByIndex, expected).item(Bool.self))
        #expect(decodedByDType.shape == expected.shape && decodedByDType.dtype == expected.dtype)
        #expect(MLX.arrayEqual(decodedByDType, expected).item(Bool.self))

        var partial = prefetched
        partial[0] = nil
        partial[4] = nil
        let decodedPartial = try NGramPrefetchScheduler.resolveAndDecode(rowIndices: batch, prefetched: partial, store: store)
        eval(decodedPartial)
        #expect(MLX.arrayEqual(decodedPartial, expected).item(Bool.self))

        let emptyByIndex = try NGramPrefetchScheduler.decodeRows([], index: store.index)
        let emptyByDType = try NGramPrefetchScheduler.decodeRows([], dtype: dtype, width: embedDim)
        #expect(emptyByIndex.shape == [0, embedDim] && emptyByIndex.dtype == dtype)
        #expect(emptyByDType.shape == [0, embedDim] && emptyByDType.dtype == dtype)
    }

    @Test("Prefetched multi-shard 4-bit affine quantized rows match synchronous NGramRowStore lookup bit-for-bit and validate decode bounds")
    func quantizedMultiShardParityAndValidation() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("ngram-prefetch-q4-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)

        let shardRowCounts = [11, 13, 9]
        let totalRows = shardRowCounts.reduce(0, +)
        let embedDim = 128
        let rawWeight = withRandomState(MLXRandom.RandomState(seed: 73)) {
            MLXRandom.normal([totalRows, embedDim]).asType(.bfloat16)
        }
        let resident = QuantizedEmbedding(weight: rawWeight, groupSize: 32, bits: 4, mode: .affine)
        eval(resident.weight, resident.scales)
        if let biases = resident.biases { eval(biases) }

        let file0 = dir.appendingPathComponent("model-00001-of-00002.safetensors")
        let file1 = dir.appendingPathComponent("model-00002-of-00002.safetensors")
        let prefix = "model.ple.ple_embedding.ngram_embedding.shards"
        var arrays0: [String: MLXArray] = [:]
        var arrays1: [String: MLXArray] = [:]
        var offset = 0
        for (idx, count) in shardRowCounts.enumerated() {
            let range = offset ..< (offset + count)
            if idx < 2 {
                arrays0["\(prefix).\(idx).weight"] = resident.weight[range]
                arrays0["\(prefix).\(idx).scales"] = resident.scales[range]
                if let biases = resident.biases { arrays0["\(prefix).\(idx).biases"] = biases[range] }
            } else {
                arrays1["\(prefix).\(idx).weight"] = resident.weight[range]
                arrays1["\(prefix).\(idx).scales"] = resident.scales[range]
                if let biases = resident.biases { arrays1["\(prefix).\(idx).biases"] = biases[range] }
            }
            offset += count
        }
        try MLX.save(arrays: arrays0, url: file0)
        try MLX.save(arrays: arrays1, url: file1)

        let store = try NGramRowStore(shards: [file0, file1], config: .init(quantization: .affine4g32, maxCachedRows: 0))
        defer { store.close() }
        let scheduler = try NGramPrefetchScheduler.makeDiskScheduler(for: store)
        defer { await scheduler.finish() }

        let batch = [0, 10, 11, 23, 24, 32, 11, 0]
        await scheduler.prefetch(rowIndices: batch)
        await scheduler.drainInFlight()

        let prefetched = await scheduler.takeReadyBytes(for: batch)
        let stats = await scheduler.stats
        #expect(prefetched.allSatisfy { $0 != nil } && stats.hitRate == 1.0)

        let actual = try NGramPrefetchScheduler.resolveAndDecode(rowIndices: batch, prefetched: prefetched, store: store)
        let expected = try store.lookup(batch)
        eval(actual, expected)
        #expect(actual.shape == expected.shape && actual.dtype == expected.dtype)
        #expect(MLX.arrayEqual(actual, expected).item(Bool.self))

        #expect(throws: BasaltError.self) { _ = try NGramPrefetchScheduler.decodeRows([[1, 2]], index: store.index) }
        #expect(throws: BasaltError.self) { _ = try NGramPrefetchScheduler.decodeRows([[1, 2]], dtype: .float16, width: 0) }
        #expect(throws: BasaltError.self) { _ = try NGramPrefetchScheduler.decodeRows([[1]], dtype: .float32, width: 2) }
        #expect(throws: BasaltError.self) { _ = try NGramPrefetchScheduler.resolveAndDecode(rowIndices: [0, 1], prefetched: [nil], store: store) }
        #expect(throws: BasaltError.self) { _ = try NGramDiskRowReader(shards: [], index: store.index) }
    }
}
