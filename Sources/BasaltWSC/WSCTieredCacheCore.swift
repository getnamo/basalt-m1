import BasaltCore
import Foundation

public struct WSCTieredCacheConfiguration: Sendable, Equatable {
    public static let defaultTier1BudgetBytes = ByteCount(256 * 1_048_576)
    public static let defaultTier1MaxOrder = 4
    public static let defaultTimeoutMs: Double = 1.5
    public static let defaultTier2MaxReadyEntries = 64

    public let tier1BudgetBytes: ByteCount
    public let tier1MaxEntries: Int?
    public let tier1MaxOrder: Int
    public let wscTimeoutMs: Double
    public let tier2MaxReadyEntries: Int

    public init(
        tier1BudgetBytes: ByteCount = defaultTier1BudgetBytes,
        tier1MaxEntries: Int? = nil,
        tier1MaxOrder: Int = defaultTier1MaxOrder,
        wscTimeoutMs: Double = defaultTimeoutMs,
        tier2MaxReadyEntries: Int = defaultTier2MaxReadyEntries
    ) {
        self.tier1BudgetBytes = max(.zero, tier1BudgetBytes)
        self.tier1MaxEntries = tier1MaxEntries.map { max(0, $0) }
        self.tier1MaxOrder = max(1, tier1MaxOrder)
        self.wscTimeoutMs = max(0.0, wscTimeoutMs)
        self.tier2MaxReadyEntries = max(0, tier2MaxReadyEntries)
    }

    public var timeoutDuration: Duration {
        let clampedMs = max(0.0, wscTimeoutMs)
        return .nanoseconds(Int64((clampedMs * 1_000_000.0).rounded()))
    }

    var resolvedTier1MaxEntries: Int {
        if let tier1MaxEntries {
            return tier1MaxEntries
        }
        let approxNodeBytes = Int64(max(1, MemoryLayout<WSCTier1LRUCache.Node>.stride + 32))
        return max(0, Int(min(Int64(Int.max), tier1BudgetBytes.rawValue / approxNodeBytes)))
    }
}

public struct WSCCacheStats: Sendable, Equatable {
    public var hits = 0
    public var misses = 0
    public var tier1Hits = 0
    public var tier2Hits = 0
    public var lateDrops = 0
    public var staleEpochDrops = 0
    public var cancelledDrops = 0
    public var evictions = 0
    public var cachedTier1Entries = 0

    public init() {}

    public var hitRate: Double {
        let total = hits + misses
        return total > 0 ? Double(hits) / Double(total) : 0
    }
}

struct WSCContextKey: Hashable, Sendable {
    let keyHash: UInt64
    let fp32: UInt32

    init(tokens: Span<UInt32>) {
        keyHash = BWSTHash.contextKey(tokens)
        fp32 = BWSTHash.fingerprint32(tokens)
    }

    init(tokens: [UInt32]) {
        keyHash = BWSTHash.contextKey(tokens.span)
        fp32 = BWSTHash.fingerprint32(tokens.span)
    }
}

struct WSCTier1LRUCache: Sendable {
    struct Node: Sendable {
        var key: WSCContextKey
        var entry: WSCContextEntry
        var prev: Int
        var next: Int
    }

    let capacity: Int
    private var slotOf: [WSCContextKey: Int] = [:]
    private var nodes: [Node] = []
    private var head = -1
    private var tail = -1

    init(capacity: Int) {
        self.capacity = max(0, capacity)
    }

    var count: Int { nodes.count }

    func contains(_ key: WSCContextKey) -> Bool {
        slotOf[key] != nil
    }

    mutating func get(_ key: WSCContextKey) -> WSCContextEntry? {
        guard let slot = slotOf[key] else { return nil }
        moveToFront(slot)
        return nodes[slot].entry
    }

    mutating func insert(_ key: WSCContextKey, entry: WSCContextEntry) -> Bool {
        guard capacity > 0 else { return false }
        if let existing = slotOf[key] {
            nodes[existing].entry = entry
            moveToFront(existing)
            return false
        }
        if nodes.count < capacity {
            let slot = nodes.count
            nodes.append(Node(key: key, entry: entry, prev: -1, next: -1))
            slotOf[key] = slot
            attachFront(slot)
            return false
        }
        let slot = tail
        let evictedKey = nodes[slot].key
        slotOf.removeValue(forKey: evictedKey)
        detach(slot)
        nodes[slot].key = key
        nodes[slot].entry = entry
        slotOf[key] = slot
        attachFront(slot)
        return true
    }

    mutating func clear() {
        slotOf.removeAll(keepingCapacity: true)
        nodes.removeAll(keepingCapacity: true)
        head = -1
        tail = -1
    }

    private mutating func moveToFront(_ slot: Int) {
        guard slot != head else { return }
        detach(slot)
        attachFront(slot)
    }

    private mutating func detach(_ slot: Int) {
        let prev = nodes[slot].prev
        let next = nodes[slot].next
        if prev != -1 { nodes[prev].next = next } else { head = next }
        if next != -1 { nodes[next].prev = prev } else { tail = prev }
        nodes[slot].prev = -1
        nodes[slot].next = -1
    }

    private mutating func attachFront(_ slot: Int) {
        nodes[slot].prev = -1
        nodes[slot].next = head
        if head != -1 { nodes[head].prev = slot } else { tail = slot }
        head = slot
    }
}

enum EpochCloseReason: Sendable {
    case timedOut
    case superseded
    case cancelled
}

enum TaskSlot: Sendable {
    case pending
    case running(Task<Void, Never>)
}

enum WaiterSlot: Sendable {
    case pending
    case waiting(CheckedContinuation<Void, Never>)
}

struct PrefetchDispatch: Sendable {
    enum Kind: Sendable {
        case tier1(taskID: UInt64)
        case tier2(readTaskID: UInt64, deadlineTaskID: UInt64?, rawFD: Int32?)
    }

    let kind: Kind
    let toCancel: [Task<Void, Never>]
    let waitersToResume: [CheckedContinuation<Void, Never>]
}

struct WSCCacheCore: Sendable {
    private static let maxClosedHistory = 64

    let tier1MaxOrder: Int
    let tier2MaxReadyEntries: Int
    var tier1: WSCTier1LRUCache
    var tier1Pending: Set<WSCContextKey> = []
    var currentEpoch: UInt64?
    var epochTimedOut = false
    var tier2Pending: Set<WSCContextKey> = []
    var tier2Ready: [WSCContextKey: WSCContextEntry] = [:]
    var tier2EpochTasks: Set<UInt64> = []
    var deadlineTaskID: UInt64?
    var closedEpochReasons: [UInt64: EpochCloseReason] = [:]
    var nextTaskID: UInt64 = 1
    var inFlight: [UInt64: TaskSlot] = [:]
    var cancelledPending: Set<UInt64> = []
    var nextWaiterID: UInt64 = 1
    var epochWaiters: [UInt64: (epoch: UInt64, slot: WaiterSlot)] = [:]
    var drainWaiters: [CheckedContinuation<Void, Never>] = []
    var closeWaiters: [CheckedContinuation<Void, Never>] = []
    var isClosed = false
    var isCloseCompleted = false
    var stats = WSCCacheStats()

    init(configuration: WSCTieredCacheConfiguration) {
        self.tier1MaxOrder = configuration.tier1MaxOrder
        self.tier2MaxReadyEntries = configuration.tier2MaxReadyEntries
        self.tier1 = WSCTier1LRUCache(capacity: configuration.resolvedTier1MaxEntries)
    }

    mutating func tryLookupSync(key: WSCContextKey, isTier1: Bool) -> WSCContextEntry? {
        guard !isClosed else { return nil }
        if isTier1 {
            if let hit = tier1.get(key) {
                stats.hits += 1
                stats.tier1Hits += 1
                return hit
            }
        } else if let hit = tier2Ready[key] {
            stats.hits += 1
            stats.tier2Hits += 1
            return hit
        }
        stats.misses += 1
        return nil
    }

    mutating func planPrefetch(key: WSCContextKey, isTier1: Bool, epoch: UInt64, rawFD: Int32?) -> PrefetchDispatch? {
        guard !isClosed else { return nil }
        var toCancel: [Task<Void, Never>] = []
        var waitersToResume: [CheckedContinuation<Void, Never>] = []
        if let active = currentEpoch {
            if epoch < active {
                stats.staleEpochDrops += 1
                return nil
            }
            if epoch > active {
                let transitions = advanceEpoch(from: active, to: epoch, reason: .superseded)
                toCancel.append(contentsOf: transitions.toCancel)
                waitersToResume.append(contentsOf: transitions.waiters)
            }
        } else {
            currentEpoch = epoch
        }
        return planTierPrefetch(
            key: key, isTier1: isTier1, rawFD: rawFD,
            toCancel: toCancel, waitersToResume: waitersToResume
        )
    }

    mutating func planTier1Prefetch(key: WSCContextKey) -> UInt64? {
        guard !isClosed, !tier1.contains(key), !tier1Pending.contains(key) else {
            return nil
        }
        tier1Pending.insert(key)
        return allocatePendingTask()
    }

    private mutating func planTierPrefetch(
        key: WSCContextKey,
        isTier1: Bool,
        rawFD: Int32?,
        toCancel: [Task<Void, Never>],
        waitersToResume: [CheckedContinuation<Void, Never>]
    ) -> PrefetchDispatch? {
        if isTier1 {
            guard let taskID = planTier1Prefetch(key: key) else {
                return emptyDispatchIfNeeded(toCancel: toCancel, waiters: waitersToResume)
            }
            return PrefetchDispatch(kind: .tier1(taskID: taskID), toCancel: toCancel, waitersToResume: waitersToResume)
        }
        guard !epochTimedOut, tier2Ready[key] == nil, !tier2Pending.contains(key) else {
            return emptyDispatchIfNeeded(toCancel: toCancel, waiters: waitersToResume)
        }
        tier2Pending.insert(key)
        let readID = allocatePendingTask()
        tier2EpochTasks.insert(readID)
        var deadlineID: UInt64?
        if deadlineTaskID == nil {
            let id = allocatePendingTask()
            deadlineTaskID = id
            deadlineID = id
        }
        return PrefetchDispatch(
            kind: .tier2(readTaskID: readID, deadlineTaskID: deadlineID, rawFD: rawFD),
            toCancel: toCancel,
            waitersToResume: waitersToResume
        )
    }

    private func emptyDispatchIfNeeded(
        toCancel: [Task<Void, Never>],
        waiters: [CheckedContinuation<Void, Never>]
    ) -> PrefetchDispatch? {
        guard !toCancel.isEmpty || !waiters.isEmpty else { return nil }
        return PrefetchDispatch(kind: .tier1(taskID: 0), toCancel: toCancel, waitersToResume: waiters)
    }
}

extension WSCCacheCore {
    mutating func allocatePendingTask() -> UInt64 {
        let id = nextTaskID
        nextTaskID &+= 1
        inFlight[id] = .pending
        return id
    }

    mutating func registerTask(id: UInt64, task: Task<Void, Never>) -> (cancelNow: Bool, drainWaiters: [CheckedContinuation<Void, Never>]) {
        guard inFlight[id] != nil else { return (false, []) }
        inFlight[id] = .running(task)
        let shouldCancel = cancelledPending.remove(id) != nil || isClosed
        return (shouldCancel, takeDrainWaiters())
    }

    mutating func completeTier1(key: WSCContextKey, taskID: UInt64, entry: WSCContextEntry?) -> [CheckedContinuation<Void, Never>] {
        removeInFlight(taskID)
        tier1Pending.remove(key)
        if !isClosed, let entry {
            if tier1.insert(key, entry: entry) {
                stats.evictions += 1
            }
            stats.cachedTier1Entries = tier1.count
        }
        return inFlight.isEmpty ? takeDrainWaiters() : []
    }

    mutating func completeTier2(
        epoch: UInt64,
        key: WSCContextKey,
        taskID: UInt64,
        entry: WSCContextEntry?,
        cancelled: Bool
    ) -> (toCancel: [Task<Void, Never>], waiters: [CheckedContinuation<Void, Never>]) {
        removeInFlight(taskID)
        tier2EpochTasks.remove(taskID)
        var toCancel: [Task<Void, Never>] = []
        var waiters: [CheckedContinuation<Void, Never>] = []
        if isClosed {
            stats.cancelledDrops += 1
        } else if epoch != currentEpoch {
            recordDrop(for: epoch)
        } else if epochTimedOut {
            stats.lateDrops += 1
        } else {
            tier2Pending.remove(key)
            if cancelled {
                stats.cancelledDrops += 1
            } else if let entry {
                storeTier2Ready(key: key, entry: entry)
            }
            if tier2Pending.isEmpty {
                if let dID = deadlineTaskID, let task = cancelTask(id: dID) { toCancel.append(task) }
                deadlineTaskID = nil
                waiters.append(contentsOf: takeEpochWaiters(for: epoch))
            }
        }
        if inFlight.isEmpty { waiters.append(contentsOf: takeDrainWaiters()) }
        return (toCancel, waiters)
    }

    mutating func expireEpoch(_ epoch: UInt64, deadlineID: UInt64) -> (toCancel: [Task<Void, Never>], waiters: [CheckedContinuation<Void, Never>]) {
        removeInFlight(deadlineID)
        if deadlineTaskID == deadlineID { deadlineTaskID = nil }
        var toCancel: [Task<Void, Never>] = []
        var waiters: [CheckedContinuation<Void, Never>] = []
        if !isClosed, epoch == currentEpoch, !epochTimedOut, !tier2Pending.isEmpty {
            epochTimedOut = true
            recordClosedReason(epoch: epoch, reason: .timedOut)
            for id in tier2EpochTasks {
                if let task = cancelTask(id: id) { toCancel.append(task) }
            }
            waiters.append(contentsOf: takeEpochWaiters(for: epoch))
        }
        if inFlight.isEmpty { waiters.append(contentsOf: takeDrainWaiters()) }
        return (toCancel, waiters)
    }

    mutating func cancelCurrentEpoch() -> (toCancel: [Task<Void, Never>], waiters: [CheckedContinuation<Void, Never>]) {
        guard let active = currentEpoch else { return ([], []) }
        return advanceEpoch(from: active, to: active &+ 1, reason: .cancelled)
    }
}

extension WSCCacheCore {
    mutating func beginClose() -> (alreadyClosing: Bool, toCancel: [Task<Void, Never>], waiters: [CheckedContinuation<Void, Never>]) {
        if isClosed { return (true, [], []) }
        isClosed = true
        if let active = currentEpoch, !tier2Pending.isEmpty {
            recordClosedReason(epoch: active, reason: .cancelled)
        }
        tier1.clear()
        tier1Pending.removeAll(keepingCapacity: true)
        tier2Pending.removeAll(keepingCapacity: true)
        tier2Ready.removeAll(keepingCapacity: true)
        stats.cachedTier1Entries = 0
        var toCancel: [Task<Void, Never>] = []
        for id in Array(inFlight.keys) {
            if let task = cancelTask(id: id) { toCancel.append(task) }
        }
        return (false, toCancel, takeAllEpochWaiters())
    }

    mutating func advanceEpoch(
        from oldEpoch: UInt64,
        to newEpoch: UInt64,
        reason: EpochCloseReason
    ) -> (toCancel: [Task<Void, Never>], waiters: [CheckedContinuation<Void, Never>]) {
        if !tier2Pending.isEmpty {
            recordClosedReason(epoch: oldEpoch, reason: reason)
        }
        var toCancel: [Task<Void, Never>] = []
        for id in tier2EpochTasks {
            if let task = cancelTask(id: id) { toCancel.append(task) }
        }
        if let dID = deadlineTaskID, let task = cancelTask(id: dID) {
            toCancel.append(task)
        }
        tier2EpochTasks.removeAll(keepingCapacity: true)
        deadlineTaskID = nil
        tier2Pending.removeAll(keepingCapacity: true)
        tier2Ready.removeAll(keepingCapacity: true)
        epochTimedOut = false
        currentEpoch = newEpoch
        return (toCancel, takeEpochWaiters(for: oldEpoch))
    }

    private mutating func storeTier2Ready(key: WSCContextKey, entry: WSCContextEntry) {
        guard tier2MaxReadyEntries > 0 else { return }
        if tier2Ready[key] != nil || tier2Ready.count < tier2MaxReadyEntries {
            tier2Ready[key] = entry
        }
    }

    private mutating func removeInFlight(_ id: UInt64) {
        inFlight.removeValue(forKey: id)
        cancelledPending.remove(id)
    }

    private mutating func cancelTask(id: UInt64) -> Task<Void, Never>? {
        switch inFlight[id] {
        case .running(let task):
            return task
        case .pending:
            cancelledPending.insert(id)
            return nil
        case nil:
            return nil
        }
    }

    private mutating func recordClosedReason(epoch: UInt64, reason: EpochCloseReason) {
        if closedEpochReasons.count >= Self.maxClosedHistory, let oldest = closedEpochReasons.keys.min() {
            closedEpochReasons.removeValue(forKey: oldest)
        }
        closedEpochReasons[epoch] = reason
    }

    private mutating func recordDrop(for epoch: UInt64) {
        switch closedEpochReasons[epoch] {
        case .timedOut: stats.lateDrops += 1
        case .cancelled: stats.cancelledDrops += 1
        case .superseded, nil: stats.staleEpochDrops += 1
        }
    }

    private mutating func takeEpochWaiters(for epoch: UInt64) -> [CheckedContinuation<Void, Never>] {
        var resumed: [CheckedContinuation<Void, Never>] = []
        let keys = epochWaiters.filter { $0.value.epoch == epoch }.map(\.key)
        for id in keys {
            if let entry = epochWaiters.removeValue(forKey: id), case .waiting(let cont) = entry.slot {
                resumed.append(cont)
            }
        }
        return resumed
    }

    private mutating func takeAllEpochWaiters() -> [CheckedContinuation<Void, Never>] {
        var resumed: [CheckedContinuation<Void, Never>] = []
        let existing = epochWaiters
        epochWaiters.removeAll(keepingCapacity: true)
        for entry in existing.values {
            if case .waiting(let cont) = entry.slot { resumed.append(cont) }
        }
        return resumed
    }

    private mutating func takeDrainWaiters() -> [CheckedContinuation<Void, Never>] {
        let waiters = drainWaiters
        drainWaiters.removeAll(keepingCapacity: true)
        return waiters
    }
}
