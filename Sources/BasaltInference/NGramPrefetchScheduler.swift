import BasaltCore
import Foundation
import MLX

public struct NGramPrefetchStats: Sendable, Equatable, Codable {
    public var hits = 0
    public var misses = 0
    public var lateDrops = 0
    public var cancelledDrops = 0
    public var staleEpochDrops = 0
    public var deduplicatedRows = 0

    public init(
        hits: Int = 0, misses: Int = 0, lateDrops: Int = 0,
        cancelledDrops: Int = 0, staleEpochDrops: Int = 0, deduplicatedRows: Int = 0
    ) {
        self.hits = hits
        self.misses = misses
        self.lateDrops = lateDrops
        self.cancelledDrops = cancelledDrops
        self.staleEpochDrops = staleEpochDrops
        self.deduplicatedRows = deduplicatedRows
    }

    public var hitRate: Double {
        let total = hits + misses
        return total > 0 ? Double(hits) / Double(total) : 0
    }
}

public struct NGramPrefetchReducer: Sendable, Equatable {
    public static let defaultMaxCachedRows = 512
    private static let maxClosedReasonHistory = 64

    private enum CloseReason: Sendable, Equatable {
        case superseded
        case deadlineExpired
        case cancelled
    }

    public let maxCachedRows: Int
    public private(set) var epoch: UInt64 = 0
    public private(set) var pending: [Int] = []
    public private(set) var ready: [Int: [UInt8]] = [:]
    public private(set) var stats = NGramPrefetchStats()
    private var closedReasons: [UInt64: CloseReason] = [:]

    public init(maxCachedRows: Int = defaultMaxCachedRows) {
        self.maxCachedRows = max(0, maxCachedRows)
    }

    public mutating func schedule(rowIndices: [Int]) -> (epoch: UInt64, toFetch: [Int]) {
        closeCurrentPending(reason: .superseded)
        epoch &+= 1
        ready.removeAll(keepingCapacity: true)
        var seen: Set<Int> = []
        seen.reserveCapacity(rowIndices.count)
        var unique: [Int] = []
        unique.reserveCapacity(rowIndices.count)
        for row in rowIndices {
            if seen.insert(row).inserted {
                unique.append(row)
            } else {
                stats.deduplicatedRows += 1
            }
        }
        let boundedCount = min(unique.count, maxCachedRows)
        let toFetch = boundedCount == unique.count ? unique : Array(unique.prefix(boundedCount))
        pending = toFetch
        return (epoch: epoch, toFetch: toFetch)
    }

    @discardableResult
    public mutating func complete(epoch: UInt64, rows: [Int: [UInt8]]) -> Bool {
        guard epoch == self.epoch else {
            recordDroppedEpoch(epoch)
            return false
        }
        let scheduled = pending
        pending.removeAll(keepingCapacity: true)
        guard maxCachedRows > 0 else { return true }
        for row in scheduled {
            guard ready.count < maxCachedRows || ready[row] != nil else { break }
            if let bytes = rows[row] { ready[row] = bytes }
        }
        for row in rows.keys.sorted() where ready[row] == nil {
            guard ready.count < maxCachedRows else { break }
            if let bytes = rows[row] { ready[row] = bytes }
        }
        return true
    }

    public mutating func take(rowIndex: Int) -> [UInt8]? {
        guard let bytes = ready[rowIndex] else { return nil }
        stats.hits += 1
        return bytes
    }

    public mutating func recordMiss() { stats.misses += 1 }

    public mutating func expireDeadline() {
        closeCurrentPending(reason: .deadlineExpired)
        epoch &+= 1
        pending.removeAll(keepingCapacity: true)
        ready.removeAll(keepingCapacity: true)
    }

    public mutating func cancel() {
        closeCurrentPending(reason: .cancelled)
        epoch &+= 1
        pending.removeAll(keepingCapacity: true)
        ready.removeAll(keepingCapacity: true)
    }

    public mutating func failCurrentPending() { pending.removeAll(keepingCapacity: true) }

    public mutating func recordCancelled(epoch: UInt64) {
        if epoch == self.epoch {
            pending.removeAll(keepingCapacity: true)
            stats.cancelledDrops += 1
            return
        }
        recordDroppedEpoch(epoch)
    }

    public mutating func reset() {
        epoch = 0
        pending.removeAll(keepingCapacity: true)
        ready.removeAll(keepingCapacity: true)
        closedReasons.removeAll(keepingCapacity: true)
        stats = NGramPrefetchStats()
    }

    private mutating func closeCurrentPending(reason: CloseReason) {
        guard !pending.isEmpty else { return }
        if closedReasons.count >= Self.maxClosedReasonHistory, let oldest = closedReasons.keys.min() {
            closedReasons.removeValue(forKey: oldest)
        }
        closedReasons[epoch] = reason
    }

    private mutating func recordDroppedEpoch(_ droppedEpoch: UInt64) {
        switch closedReasons.removeValue(forKey: droppedEpoch) {
        case .deadlineExpired: stats.lateDrops += 1
        case .cancelled: stats.cancelledDrops += 1
        case .superseded, nil: stats.staleEpochDrops += 1
        }
    }
}

private final class ShardDescriptors {
    private var descriptors: UniqueArray<OwnedFileDescriptor>
    private var isClosed = false

    init(urls: [URL]) throws(BasaltError) {
        var opened = UniqueArray<OwnedFileDescriptor>()
        opened.reserveCapacity(urls.count)
        for url in urls { opened.append(try OwnedFileDescriptor(opening: url, noCache: true)) }
        self.descriptors = opened
    }

    func readRow(at location: NGramRowLocation, index: NGramTableIndex) throws(BasaltError) -> [UInt8] {
        guard !isClosed else { throw .inferenceError("ngram prefetch reader: reader is closed") }
        return try NGramRowStore.readRawRow(at: location, index: index) { self.descriptors[$0].descriptor }
    }

    func close() {
        guard !isClosed else { return }
        isClosed = true
        while !descriptors.isEmpty {
            let handle = descriptors.removeLast()
            handle.close()
        }
    }
}

public actor NGramDiskRowReader {
    public let index: NGramTableIndex
    private var table: ShardDescriptors?

    public init(shards urls: [URL], index: NGramTableIndex) throws(BasaltError) {
        guard !urls.isEmpty else { throw .inferenceError("ngram prefetch reader: shard list is empty") }
        for span in index.shards {
            guard span.weightFileIndex >= 0, span.weightFileIndex < urls.count else {
                throw .inferenceError("ngram prefetch reader: weight file index \(span.weightFileIndex) out of bounds")
            }
            if let scalesFile = span.scalesFileIndex, scalesFile < 0 || scalesFile >= urls.count {
                throw .inferenceError("ngram prefetch reader: scales file index \(scalesFile) out of bounds")
            }
            if let biasesFile = span.biasesFileIndex, biasesFile < 0 || biasesFile >= urls.count {
                throw .inferenceError("ngram prefetch reader: biases file index \(biasesFile) out of bounds")
            }
        }
        self.index = index
        self.table = try ShardDescriptors(urls: urls)
    }

    public func readRow(_ row: Int) throws(BasaltError) -> [UInt8] {
        guard let table else { throw .inferenceError("ngram prefetch reader: reader is closed") }
        let location = try index.locate(row: row)
        return try table.readRow(at: location, index: index)
    }

    public func close() {
        table?.close()
        table = nil
    }
}

public actor NGramPrefetchScheduler {
    public typealias RowByteLoader = @Sendable (Int) async throws -> [UInt8]
    public typealias DeadlineWaiter = @Sendable (Duration) async throws -> Void
    public typealias FinishHandler = @Sendable () async -> Void

    private enum WaiterSlot {
        case pendingRegistration
        case waiting(CheckedContinuation<Void, Never>)
    }

    private let loader: RowByteLoader
    private let waitForDeadline: DeadlineWaiter
    private let onFinish: FinishHandler?
    private var reducer: NGramPrefetchReducer
    private var inFlightEpoch: UInt64?
    private var inFlightTasks: [UInt64: Task<Void, Never>] = [:]
    private var nextWaiterID: UInt64 = 0
    private var waiters: [UInt64: (epoch: UInt64, slot: WaiterSlot)] = [:]
    private var isFinished = false
    private var finishTask: Task<Void, Never>?

    public init(
        maxCachedRows: Int = NGramPrefetchReducer.defaultMaxCachedRows,
        waitForDeadline: @escaping DeadlineWaiter = NGramPrefetchScheduler.continuousClockWaiter(),
        onFinish: FinishHandler? = nil,
        loader: @escaping RowByteLoader
    ) {
        self.reducer = NGramPrefetchReducer(maxCachedRows: maxCachedRows)
        self.waitForDeadline = waitForDeadline
        self.onFinish = onFinish
        self.loader = loader
    }

    public var epoch: UInt64 { reducer.epoch }
    public var stats: NGramPrefetchStats { reducer.stats }
    public var pendingRows: [Int] { reducer.pending }
    public var readyRowCount: Int { reducer.ready.count }

    @discardableResult
    public func prefetch(rowIndices: [Int]) -> UInt64 {
        guard !isFinished else { return reducer.epoch }
        cancelActiveInFlight()
        let plan = reducer.schedule(rowIndices: rowIndices)
        guard !plan.toFetch.isEmpty else { return plan.epoch }
        let epoch = plan.epoch
        let toFetch = plan.toFetch
        let loader = self.loader
        inFlightEpoch = epoch
        inFlightTasks[epoch] = Task { @concurrent in
            await self.runPrefetch(epoch: epoch, toFetch: toFetch, loader: loader)
        }
        return epoch
    }

    public func takeReadyBytes(for rowIndices: [Int], deadline: Duration = .zero) async -> [[UInt8]?] {
        guard !rowIndices.isEmpty else { return [] }
        let targetEpoch = reducer.epoch
        if shouldWaitForInFlight(rowIndices: rowIndices, targetEpoch: targetEpoch, deadline: deadline) {
            await waitForInFlight(epoch: targetEpoch, deadline: deadline)
        }
        guard reducer.epoch == targetEpoch else {
            for _ in rowIndices { reducer.recordMiss() }
            return Array(repeating: nil, count: rowIndices.count)
        }
        let result = takeFromReducer(rowIndices)
        if inFlightEpoch == targetEpoch, result.contains(where: { $0 == nil }) {
            expireCurrentInFlight()
        }
        return result
    }

    public nonisolated func consumeBytes(
        for rowIndices: [Int],
        deadline: Duration = .zero,
        fallback: @Sendable (Int) throws -> [UInt8]
    ) async throws -> [[UInt8]] {
        let slots = await takeReadyBytes(for: rowIndices, deadline: deadline)
        var resolved: [[UInt8]] = []
        resolved.reserveCapacity(rowIndices.count)
        var fallbackCache: [Int: [UInt8]] = [:]
        for (offset, rowIndex) in rowIndices.enumerated() {
            if let hit = slots[offset] {
                resolved.append(hit)
            } else if let cached = fallbackCache[rowIndex] {
                resolved.append(cached)
            } else {
                let bytes = try fallback(rowIndex)
                fallbackCache[rowIndex] = bytes
                resolved.append(bytes)
            }
        }
        return resolved
    }

    public func cancel() {
        cancelActiveInFlight()
        reducer.cancel()
        resumeAllWaiters()
    }

    public func drainInFlight() async {
        while !inFlightTasks.isEmpty {
            let tasks = Array(inFlightTasks.values)
            for task in tasks { await task.value }
        }
    }

    public func finish() async {
        if let existing = finishTask {
            await withTaskCancellationShield { await existing.value }
            return
        }
        isFinished = true
        let tasks = Array(inFlightTasks.values)
        let finishHandler = onFinish
        inFlightEpoch = nil
        for task in tasks { task.cancel() }
        reducer.cancel()
        resumeAllWaiters()
        let runner = Task {
            await withTaskCancellationShield {
                for task in tasks { await task.value }
                if let finishHandler { await finishHandler() }
            }
        }
        finishTask = runner
        await withTaskCancellationShield { await runner.value }
    }
}

extension NGramPrefetchScheduler {
    private func shouldWaitForInFlight(rowIndices: [Int], targetEpoch: UInt64, deadline: Duration) -> Bool {
        guard deadline > .zero, inFlightEpoch == targetEpoch, !isFinished else { return false }
        let pendingSet = Set(reducer.pending)
        return rowIndices.contains { reducer.ready[$0] == nil && pendingSet.contains($0) }
    }

    private func takeFromReducer(_ rowIndices: [Int]) -> [[UInt8]?] {
        var result: [[UInt8]?] = []
        result.reserveCapacity(rowIndices.count)
        for rowIndex in rowIndices {
            if let bytes = reducer.take(rowIndex: rowIndex) {
                result.append(bytes)
            } else {
                reducer.recordMiss()
                result.append(nil)
            }
        }
        return result
    }

    private func cancelActiveInFlight() {
        guard let current = inFlightEpoch else { return }
        inFlightTasks[current]?.cancel()
        inFlightEpoch = nil
        resumeWaiters(for: current)
    }

    private func expireCurrentInFlight() {
        cancelActiveInFlight()
        reducer.expireDeadline()
    }

    private nonisolated func runPrefetch(epoch: UInt64, toFetch: [Int], loader: RowByteLoader) async {
        var fetched: [Int: [UInt8]] = [:]
        fetched.reserveCapacity(toFetch.count)
        for rowIndex in toFetch {
            if Task.isCancelled {
                await finishInFlight(epoch: epoch, rows: nil, cancelled: true)
                return
            }
            do {
                let bytes = try await loader(rowIndex)
                if Task.isCancelled {
                    await finishInFlight(epoch: epoch, rows: nil, cancelled: true)
                    return
                }
                fetched[rowIndex] = bytes
            } catch is CancellationError {
                await finishInFlight(epoch: epoch, rows: nil, cancelled: true)
                return
            } catch {
                await finishInFlight(epoch: epoch, rows: nil, cancelled: false)
                return
            }
        }
        await finishInFlight(epoch: epoch, rows: fetched, cancelled: Task.isCancelled)
    }

    private func finishInFlight(epoch: UInt64, rows: [Int: [UInt8]]?, cancelled: Bool) {
        inFlightTasks.removeValue(forKey: epoch)
        if inFlightEpoch == epoch { inFlightEpoch = nil }
        defer { resumeWaiters(for: epoch) }
        if cancelled {
            reducer.recordCancelled(epoch: epoch)
        } else if let rows {
            _ = reducer.complete(epoch: epoch, rows: rows)
        } else if epoch == reducer.epoch {
            reducer.failCurrentPending()
        } else {
            reducer.recordCancelled(epoch: epoch)
        }
    }

    private func waitForInFlight(epoch targetEpoch: UInt64, deadline: Duration) async {
        guard deadline > .zero, inFlightEpoch == targetEpoch, reducer.epoch == targetEpoch, !isFinished else { return }
        let waiter = waitForDeadline
        await withTaskGroup(of: Void.self) { group in
            group.addTask { await self.awaitEpoch(targetEpoch) }
            group.addTask { try? await waiter(deadline) }
            _ = await group.next()
            group.cancelAll()
        }
    }

    private func awaitEpoch(_ targetEpoch: UInt64) async {
        let waiterID = nextWaiterID
        nextWaiterID &+= 1
        waiters[waiterID] = (epoch: targetEpoch, slot: .pendingRegistration)
        await withTaskCancellationHandler {
            await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
                guard let entry = waiters[waiterID],
                      case .pendingRegistration = entry.slot,
                      !Task.isCancelled, inFlightEpoch == targetEpoch, reducer.epoch == targetEpoch, !isFinished
                else {
                    waiters.removeValue(forKey: waiterID)
                    continuation.resume()
                    return
                }
                waiters[waiterID] = (epoch: targetEpoch, slot: .waiting(continuation))
            }
        } onCancel: {
            Task { await self.cancelWaiter(id: waiterID) }
        }
    }

    private func cancelWaiter(id: UInt64) {
        guard let entry = waiters.removeValue(forKey: id) else { return }
        if case .waiting(let continuation) = entry.slot { continuation.resume() }
    }

    private func resumeWaiters(for epoch: UInt64) {
        let matching = waiters.filter { $0.value.epoch == epoch }.map(\.key)
        for id in matching {
            guard let entry = waiters.removeValue(forKey: id) else { continue }
            if case .waiting(let continuation) = entry.slot { continuation.resume() }
        }
    }

    private func resumeAllWaiters() {
        let existing = waiters
        waiters.removeAll(keepingCapacity: true)
        for entry in existing.values {
            if case .waiting(let continuation) = entry.slot { continuation.resume() }
        }
    }
}

extension NGramPrefetchScheduler {
    public nonisolated static func continuousClockWaiter(_ clock: ContinuousClock = ContinuousClock()) -> DeadlineWaiter {
        clockWaiter(clock)
    }

    public nonisolated static func clockWaiter<C: Clock>(_ clock: C) -> DeadlineWaiter where C.Duration == Duration {
        { duration in
            guard duration > .zero else { return }
            let deadline = clock.now.advanced(by: duration)
            try await clock.sleep(until: deadline, tolerance: nil)
        }
    }

    public nonisolated static func makeDiskScheduler(
        for store: NGramRowStore,
        maxCachedRows: Int = NGramPrefetchReducer.defaultMaxCachedRows,
        waitForDeadline: @escaping DeadlineWaiter = NGramPrefetchScheduler.continuousClockWaiter()
    ) throws(BasaltError) -> NGramPrefetchScheduler {
        try makeDiskScheduler(shards: store.shardURLs, index: store.index, maxCachedRows: maxCachedRows, waitForDeadline: waitForDeadline)
    }

    public nonisolated static func makeDiskScheduler(
        shards urls: [URL],
        index: NGramTableIndex,
        maxCachedRows: Int = NGramPrefetchReducer.defaultMaxCachedRows,
        waitForDeadline: @escaping DeadlineWaiter = NGramPrefetchScheduler.continuousClockWaiter()
    ) throws(BasaltError) -> NGramPrefetchScheduler {
        let reader = try NGramDiskRowReader(shards: urls, index: index)
        return NGramPrefetchScheduler(
            maxCachedRows: maxCachedRows,
            waitForDeadline: waitForDeadline,
            onFinish: { await reader.close() },
            loader: { row in try await reader.readRow(row) }
        )
    }

    public nonisolated static func decodeRows(_ rows: [[UInt8]], index: NGramTableIndex) throws(BasaltError) -> MLXArray {
        try NGramRowStore.decodeRows(rows, index: index)
    }

    public nonisolated static func decodeRows(_ rows: [[UInt8]], dtype: DType, width: Int) throws(BasaltError) -> MLXArray {
        guard width > 0 else { throw .inferenceError("ngram prefetch: row width must be positive") }
        guard !rows.isEmpty else { return MLXArray.zeros([0, width], dtype: dtype) }
        let (rowBytes, ov1) = width.multipliedReportingOverflow(by: dtype.size)
        let (totalBytes, ov2) = rows.count.multipliedReportingOverflow(by: rowBytes)
        guard !ov1, !ov2 else { throw .inferenceError("ngram prefetch: row byte size overflow for \(rows.count) rows") }
        var flat: [UInt8] = []
        flat.reserveCapacity(totalBytes)
        for (position, row) in rows.enumerated() {
            guard row.count == rowBytes else {
                throw .inferenceError("ngram prefetch: row \(position) byte length \(row.count) != expected \(rowBytes)")
            }
            flat.append(contentsOf: row)
        }
        return MLXArray(Data(flat), [rows.count, width], dtype: dtype)
    }

    public nonisolated static func resolveAndDecode(
        rowIndices: [Int],
        prefetched: [[UInt8]?],
        store: NGramRowStore
    ) throws(BasaltError) -> MLXArray {
        guard prefetched.count == rowIndices.count else {
            throw .inferenceError("ngram prefetch: prefetched count \(prefetched.count) != requested \(rowIndices.count)")
        }
        var resolved: [[UInt8]] = []
        resolved.reserveCapacity(rowIndices.count)
        var fallbackCache: [Int: [UInt8]] = [:]
        for (offset, rowIndex) in rowIndices.enumerated() {
            if let hit = prefetched[offset] {
                resolved.append(hit)
            } else if let cached = fallbackCache[rowIndex] {
                resolved.append(cached)
            } else {
                let bytes = try store.rawRowBytes(at: rowIndex)
                fallbackCache[rowIndex] = bytes
                resolved.append(bytes)
            }
        }
        return try NGramRowStore.decodeRows(resolved, index: store.index)
    }
}
