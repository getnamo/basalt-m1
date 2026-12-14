import BasaltCore
import Foundation
import Synchronization

private struct CacheStorage: ~Copyable {
    var descriptor: WSCFileDescriptor?
    var core: WSCCacheCore
}

public final class WSCTieredCache: WSCArchiveLookup, Sendable {
    public typealias DeadlineSleeper = @Sendable (Duration) -> @Sendable () async throws -> Void
    typealias Tier2Reader = @Sendable ([UInt32]) async throws(BWSTError) -> WSCContextEntry?

    public let archive: BWSTArchive
    public let configuration: WSCTieredCacheConfiguration
    private let makeDeadlineSleep: DeadlineSleeper
    private let customTier2Reader: Tier2Reader?
    private let storage: Mutex<CacheStorage>

    public var minOrder: Int { archive.minOrder }
    public var maxOrder: Int { archive.maxOrder }
    public var tier1MaxOrder: Int { configuration.tier1MaxOrder }
    public var stats: WSCCacheStats { storage.withLock { $0.core.stats } }
    public var isClosed: Bool { storage.withLock { $0.core.isClosed } }

    public init(
        archive: BWSTArchive,
        configuration: WSCTieredCacheConfiguration = WSCTieredCacheConfiguration(),
        clock: any Clock<Duration> = ContinuousClock()
    ) throws(BWSTError) {
        let fd = try WSCFileDescriptor(opening: archive.url, noCache: true)
        self.archive = archive
        self.configuration = configuration
        self.makeDeadlineSleep = Self.openClockSleeper(clock)
        self.customTier2Reader = nil
        self.storage = Mutex(CacheStorage(descriptor: fd, core: WSCCacheCore(configuration: configuration)))
    }

    init(
        archive: BWSTArchive,
        configuration: WSCTieredCacheConfiguration = WSCTieredCacheConfiguration(),
        clock: any Clock<Duration> = ContinuousClock(),
        tier2Reader: @escaping Tier2Reader
    ) throws(BWSTError) {
        let fd = try WSCFileDescriptor(opening: archive.url, noCache: true)
        self.archive = archive
        self.configuration = configuration
        self.makeDeadlineSleep = Self.openClockSleeper(clock)
        self.customTier2Reader = tier2Reader
        self.storage = Mutex(CacheStorage(descriptor: fd, core: WSCCacheCore(configuration: configuration)))
    }

    public func tryLookupSync(contextTokens: [UInt32]) -> WSCContextEntry? {
        let order = contextTokens.count + 1
        guard !contextTokens.isEmpty, order >= minOrder, order <= maxOrder else {
            return nil
        }
        let key = WSCContextKey(tokens: contextTokens)
        return storage.withLock { box in
            box.core.tryLookupSync(key: key, isTier1: order <= configuration.tier1MaxOrder)
        }
    }

    public func tryLookupLongestSync(history: Span<UInt32>) -> WSCContextEntry? {
        let lower = max(1, minOrder - 1)
        let upper = min(history.count, maxOrder - 1)
        guard upper >= lower else { return nil }
        return storage.withLock { box in
            guard !box.core.isClosed else { return nil }
            for length in stride(from: upper, through: lower, by: -1) {
                let slice = history.extracting((history.count - length) ..< history.count)
                let key = WSCContextKey(tokens: slice)
                if let hit = box.core.tryLookupSync(key: key, isTier1: (length + 1) <= configuration.tier1MaxOrder) {
                    return hit
                }
            }
            return nil
        }
    }

    public func tryLookupTier1Sync(contextTokens: [UInt32]) -> WSCContextEntry? {
        let order = contextTokens.count + 1
        guard !contextTokens.isEmpty, order >= minOrder, order <= min(maxOrder, tier1MaxOrder) else {
            return nil
        }
        let key = WSCContextKey(tokens: contextTokens)
        return storage.withLock { box in
            box.core.tryLookupSync(key: key, isTier1: true)
        }
    }

    public func prefetchTier1(contextTokens: [UInt32]) {
        let order = contextTokens.count + 1
        guard archive.header.contextCount > 0, !contextTokens.isEmpty, order >= minOrder, order <= min(maxOrder, tier1MaxOrder) else {
            return
        }
        let key = WSCContextKey(tokens: contextTokens)
        let taskID = storage.withLock { $0.core.planTier1Prefetch(key: key) }
        guard let taskID else { return }
        spawnTier1Task(taskID: taskID, key: key, contextTokens: contextTokens)
    }

    public func prefetch(contextTokens: [UInt32], epoch: UInt64) {
        let order = contextTokens.count + 1
        guard !contextTokens.isEmpty, order >= minOrder, order <= maxOrder else {
            return
        }
        if archive.header.contextCount == 0 && customTier2Reader == nil {
            return
        }
        let key = WSCContextKey(tokens: contextTokens)
        let isTier1 = order <= configuration.tier1MaxOrder
        let dispatch = storage.withLock { box in
            box.core.planPrefetch(key: key, isTier1: isTier1, epoch: epoch, rawFD: box.descriptor?.descriptor)
        }
        guard let dispatch else { return }
        for task in dispatch.toCancel { task.cancel() }
        for waiter in dispatch.waitersToResume { waiter.resume() }
        switch dispatch.kind {
        case .tier1(let taskID) where taskID > 0:
            spawnTier1Task(taskID: taskID, key: key, contextTokens: contextTokens)
        case .tier1:
            break
        case .tier2(let readTaskID, let deadlineTaskID, let rawFD):
            if let deadlineTaskID {
                let sleeper = makeDeadlineSleep(configuration.timeoutDuration)
                spawnDeadlineTask(taskID: deadlineTaskID, epoch: epoch, sleepUntilDeadline: sleeper)
            }
            spawnTier2Task(taskID: readTaskID, epoch: epoch, key: key, contextTokens: contextTokens, rawFD: rawFD)
        }
    }

    public func lookup(contextTokens: [UInt32], epoch: UInt64? = nil) async -> WSCContextEntry? {
        let order = contextTokens.count + 1
        guard !contextTokens.isEmpty, order >= minOrder, order <= maxOrder else {
            return nil
        }
        let key = WSCContextKey(tokens: contextTokens)
        if order <= configuration.tier1MaxOrder {
            return await lookupTier1(key: key, contextTokens: contextTokens)
        }
        let targetEpoch = epoch ?? storage.withLock { ($0.core.currentEpoch ?? 0) &+ 1 }
        prefetch(contextTokens: contextTokens, epoch: targetEpoch)
        await awaitTier2Epoch(targetEpoch)
        return tryLookupSync(contextTokens: contextTokens)
    }

    public func warmTier1(contexts: [[UInt32]]) async {
        for contextTokens in contexts {
            let order = contextTokens.count + 1
            guard !contextTokens.isEmpty,
                  order >= minOrder,
                  order <= min(maxOrder, configuration.tier1MaxOrder)
            else { continue }
            let key = WSCContextKey(tokens: contextTokens)
            let skip = storage.withLock { $0.core.isClosed || $0.core.tier1.contains(key) }
            if skip { continue }
            guard let entry = try? await archive.lookup(contextTokens: contextTokens) else { continue }
            storage.withLock { box in
                guard !box.core.isClosed else { return }
                if box.core.tier1.insert(key, entry: entry) {
                    box.core.stats.evictions += 1
                }
                box.core.stats.cachedTier1Entries = box.core.tier1.count
            }
        }
    }

    public func cancelEpoch() {
        let outcome = storage.withLock { $0.core.cancelCurrentEpoch() }
        for task in outcome.toCancel { task.cancel() }
        for waiter in outcome.waiters { waiter.resume() }
    }

    public func drainInFlight() async {
        await withTaskCancellationShield {
            while true {
                let nextTask = storage.withLock { box -> Task<Void, Never>? in
                    for slot in box.core.inFlight.values {
                        if case .running(let task) = slot { return task }
                    }
                    return nil
                }
                if let nextTask {
                    await nextTask.value
                    continue
                }
                let isEmpty = storage.withLock { $0.core.inFlight.isEmpty }
                if isEmpty { return }
                await awaitDrainProgress()
            }
        }
    }

    public func close() async {
        await close(closingArchive: true)
    }

    public func close(closingArchive: Bool = true) async {
        let action = storage.withLock { $0.core.beginClose() }
        for task in action.toCancel { task.cancel() }
        for waiter in action.waiters { waiter.resume() }
        await withTaskCancellationShield {
            if action.alreadyClosing {
                await awaitCloseCompletion()
                return
            }
            await drainInFlight()
            let fd = storage.withLock { $0.descriptor.take() }
            if let fd { fd.close() }
            if closingArchive {
                await archive.close()
            }
            let finishers = storage.withLock { box -> [CheckedContinuation<Void, Never>] in
                box.core.isCloseCompleted = true
                let list = box.core.closeWaiters
                box.core.closeWaiters.removeAll(keepingCapacity: true)
                return list
            }
            for waiter in finishers { waiter.resume() }
        }
    }
}

extension WSCTieredCache {
    private static func openClockSleeper(_ clock: any Clock<Duration>) -> DeadlineSleeper {
        clockSleeper(clock)
    }

    private static func clockSleeper<C: Clock>(_ clock: C) -> DeadlineSleeper where C.Duration == Duration {
        { duration in
            let deadline = clock.now.advanced(by: duration)
            return {
                guard duration > .zero else { return }
                try await clock.sleep(until: deadline, tolerance: nil)
            }
        }
    }

    private func lookupTier1(key: WSCContextKey, contextTokens: [UInt32]) async -> WSCContextEntry? {
        if let hit = storage.withLock({ box -> WSCContextEntry? in
            guard !box.core.isClosed else { return nil }
            return box.core.tryLookupSync(key: key, isTier1: true)
        }) {
            return hit
        }
        guard !isClosed else { return nil }
        let fetched = try? await archive.lookup(contextTokens: contextTokens)
        return storage.withLock { box in
            guard !box.core.isClosed, let fetched else { return nil }
            if box.core.tier1.insert(key, entry: fetched) {
                box.core.stats.evictions += 1
            }
            box.core.stats.cachedTier1Entries = box.core.tier1.count
            return fetched
        }
    }

    private func spawnTier1Task(taskID: UInt64, key: WSCContextKey, contextTokens: [UInt32]) {
        let task = Task { @concurrent in
            let entry: WSCContextEntry? = Task.isCancelled ? nil : (try? await self.archive.lookup(contextTokens: contextTokens))
            let waiters = self.storage.withLock { $0.core.completeTier1(key: key, taskID: taskID, entry: entry) }
            for waiter in waiters { waiter.resume() }
        }
        finishTaskRegistration(id: taskID, task: task)
    }

    private func spawnTier2Task(
        taskID: UInt64,
        epoch: UInt64,
        key: WSCContextKey,
        contextTokens: [UInt32],
        rawFD: Int32?
    ) {
        let customReader = customTier2Reader
        let header = archive.header
        let mphf = archive.mphf
        let task = Task { @concurrent in
            var result: WSCContextEntry?
            var cancelled = Task.isCancelled
            if !cancelled {
                if let customReader {
                    do {
                        result = try await customReader(contextTokens)
                    } catch {
                        result = nil
                    }
                    cancelled = Task.isCancelled
                } else if let rawFD,
                          let resolved = BWSTRecordDecoder.slotForContext(contextTokens, header: header, mphf: mphf) {
                    result = try? BWSTRecordDecoder.readFromDescriptor(
                        rawFD, slot: resolved.slot, expectedFP: resolved.fp32, header: header
                    )
                    cancelled = Task.isCancelled
                }
            }
            let outcome = self.storage.withLock {
                $0.core.completeTier2(epoch: epoch, key: key, taskID: taskID, entry: result, cancelled: cancelled)
            }
            for item in outcome.toCancel { item.cancel() }
            for waiter in outcome.waiters { waiter.resume() }
        }
        finishTaskRegistration(id: taskID, task: task)
    }

    private func spawnDeadlineTask(
        taskID: UInt64,
        epoch: UInt64,
        sleepUntilDeadline: @escaping @Sendable () async throws -> Void
    ) {
        let task = Task { @concurrent in
            do {
                try await sleepUntilDeadline()
            } catch {
                let waiters = self.storage.withLock { box -> [CheckedContinuation<Void, Never>] in
                    box.core.inFlight.removeValue(forKey: taskID)
                    box.core.cancelledPending.remove(taskID)
                    if box.core.deadlineTaskID == taskID { box.core.deadlineTaskID = nil }
                    guard box.core.inFlight.isEmpty else { return [] }
                    let list = box.core.drainWaiters
                    box.core.drainWaiters.removeAll(keepingCapacity: true)
                    return list
                }
                for waiter in waiters { waiter.resume() }
                return
            }
            let outcome = self.storage.withLock { $0.core.expireEpoch(epoch, deadlineID: taskID) }
            for item in outcome.toCancel { item.cancel() }
            for waiter in outcome.waiters { waiter.resume() }
        }
        finishTaskRegistration(id: taskID, task: task)
    }

    private func finishTaskRegistration(id: UInt64, task: Task<Void, Never>) {
        let reg = storage.withLock { $0.core.registerTask(id: id, task: task) }
        if reg.cancelNow { task.cancel() }
        for waiter in reg.drainWaiters { waiter.resume() }
    }
}

extension WSCTieredCache {
    private func awaitDrainProgress() async {
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            let resumeNow = storage.withLock { box -> Bool in
                if box.core.inFlight.isEmpty { return true }
                for slot in box.core.inFlight.values {
                    if case .running = slot { return true }
                }
                box.core.drainWaiters.append(continuation)
                return false
            }
            if resumeNow { continuation.resume() }
        }
    }

    private func awaitCloseCompletion() async {
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            let done = storage.withLock { box -> Bool in
                if box.core.isCloseCompleted { return true }
                box.core.closeWaiters.append(continuation)
                return false
            }
            if done { continuation.resume() }
        }
    }

    private func awaitTier2Epoch(_ targetEpoch: UInt64) async {
        let waiterID = storage.withLock { box -> UInt64? in
            guard !box.core.isClosed,
                  box.core.currentEpoch == targetEpoch,
                  !box.core.epochTimedOut,
                  !box.core.tier2Pending.isEmpty
            else { return nil }
            let id = box.core.nextWaiterID
            box.core.nextWaiterID &+= 1
            box.core.epochWaiters[id] = (targetEpoch, .pending)
            return id
        }
        guard let waiterID else { return }
        await withTaskCancellationHandler {
            await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
                let resumeNow = storage.withLock { box -> Bool in
                    guard let entry = box.core.epochWaiters[waiterID],
                          case .pending = entry.slot,
                          !Task.isCancelled,
                          !box.core.isClosed,
                          box.core.currentEpoch == targetEpoch,
                          !box.core.epochTimedOut,
                          !box.core.tier2Pending.isEmpty
                    else {
                        box.core.epochWaiters.removeValue(forKey: waiterID)
                        return true
                    }
                    box.core.epochWaiters[waiterID] = (targetEpoch, .waiting(continuation))
                    return false
                }
                if resumeNow { continuation.resume() }
            }
        } onCancel: {
            let continuation = storage.withLock { box -> CheckedContinuation<Void, Never>? in
                guard let entry = box.core.epochWaiters.removeValue(forKey: waiterID),
                      case .waiting(let cont) = entry.slot
                else { return nil }
                return cont
            }
            continuation?.resume()
        }
    }
}
