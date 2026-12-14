import Foundation

public struct ExpertKey: Hashable, Sendable, Equatable, Codable, Comparable {
    public let layer: Int
    public let expert: Int
    public init(layer: Int = 0, expert: Int) { (self.layer, self.expert) = (layer, expert) }
    public static func < (lhs: Self, rhs: Self) -> Bool { lhs.layer != rhs.layer ? lhs.layer < rhs.layer : lhs.expert < rhs.expert }
}

public struct ExpertHotSetConfig: Sendable, Equatable, Codable {
    public static let defaultHotPartitionFraction = 0.65
    public static let maxTrackedScore = 1e9

    public var hotPartitionFraction: Double
    public var decayFactor: Double
    public var halfLifeSteps: Int
    public var minPromotionScore: Double
    public var promotionMargin: Double

    public init(
        hotPartitionFraction: Double = defaultHotPartitionFraction, decayFactor: Double = 0.5,
        halfLifeSteps: Int = 64, minPromotionScore: Double = 1.75, promotionMargin: Double = 1.05
    ) {
        self.hotPartitionFraction = hotPartitionFraction.isFinite ? min(1.0, max(0.0, hotPartitionFraction)) : Self.defaultHotPartitionFraction
        self.decayFactor = decayFactor.isFinite ? min(1.0, max(0.01, decayFactor)) : 0.5
        self.halfLifeSteps = max(1, halfLifeSteps)
        self.minPromotionScore = minPromotionScore.isFinite ? max(0.0, minPromotionScore) : 1.75
        self.promotionMargin = promotionMargin.isFinite ? max(1.0, promotionMargin) : 1.05
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self = ExpertHotSetConfig(
            hotPartitionFraction: try c.decodeIfPresent(Double.self, forKey: .hotPartitionFraction) ?? Self.defaultHotPartitionFraction,
            decayFactor: try c.decodeIfPresent(Double.self, forKey: .decayFactor) ?? 0.5,
            halfLifeSteps: try c.decodeIfPresent(Int.self, forKey: .halfLifeSteps) ?? 64,
            minPromotionScore: try c.decodeIfPresent(Double.self, forKey: .minPromotionScore) ?? 1.75,
            promotionMargin: try c.decodeIfPresent(Double.self, forKey: .promotionMargin) ?? 1.05
        )
    }
}

public struct ExpertReplayStats: Sendable, Equatable, Codable {
    public var hits: Int
    public var misses: Int
    public var evictions: Int
    public var hotEvictions: Int
    public var bytesRead: ByteCount
    public var hitRateGainPoints: Double

    public init(hits: Int = 0, misses: Int = 0, evictions: Int = 0, hotEvictions: Int = 0, bytesRead: ByteCount = .zero, hitRateGainPoints: Double = 0) {
        (self.hits, self.misses, self.evictions, self.hotEvictions, self.bytesRead, self.hitRateGainPoints) = (hits, misses, evictions, hotEvictions, bytesRead, hitRateGainPoints)
    }

    public var totalLookups: Int { hits + misses }
    public var hitRate: Double { totalLookups > 0 ? Double(hits) / Double(totalLookups) : 0 }
}

public struct ExpertReplayComparison: Sendable, Equatable, Codable {
    public let lru: ExpertReplayStats
    public let hotSet: ExpertReplayStats
    public init(lru: ExpertReplayStats, hotSet: ExpertReplayStats) { (self.lru, self.hotSet) = (lru, hotSet) }
    public var hitRateGainPoints: Double { hotSet.hitRateGainPoints }
    public var bytesSaved: ByteCount { lru.bytesRead > hotSet.bytesRead ? lru.bytesRead - hotSet.bytesRead : .zero }
}

private struct SlotLRUList: Equatable, Sendable {
    var prev: [Int], next: [Int]
    var head = -1, tail = -1, count = 0

    init(capacity: Int) { (prev, next) = (Array(repeating: -1, count: capacity), Array(repeating: -1, count: capacity)) }

    mutating func append(_ slot: Int) {
        (prev[slot], next[slot]) = (tail, -1)
        if tail >= 0 { next[tail] = slot } else { head = slot }
        (tail, count) = (slot, count + 1)
    }

    mutating func remove(_ slot: Int) {
        let (p, n) = (prev[slot], next[slot])
        if p >= 0 { next[p] = n } else { head = n }
        if n >= 0 { prev[n] = p } else { tail = p }
        (prev[slot], next[slot], count) = (-1, -1, count - 1)
    }

    mutating func moveToTail(_ slot: Int) {
        guard slot != tail else { return }
        remove(slot); append(slot)
    }

    func firstUnpinned(pinnedClock: [Int], clock: Int) -> Int? {
        var cursor = head
        while cursor >= 0 {
            if pinnedClock[cursor] != clock { return cursor }
            cursor = next[cursor]
        }
        return nil
    }
}

public struct ExpertHotSetPolicy: Sendable, Equatable {
    public typealias Config = ExpertHotSetConfig
    private enum Segment: Equatable, Sendable { case empty, probation, hot }
    private struct SlotEntry: Equatable, Sendable {
        var key: ExpertKey?
        var segment: Segment = .empty
        var touchSeq = 0, heapIndex = -1
    }

    public let capacity: Int
    public let hotCapacity: Int
    public let config: Config
    private let invStepDecay: Double
    private var slots: [SlotEntry]
    private var pinnedClock: [Int]
    private var slotByKey: [ExpertKey: Int] = [:]
    private var scaledScores: [ExpertKey: Double] = [:]
    private var probation: SlotLRUList
    private var hotHeap: [Int] = []
    private var freeSlots: [Int]
    private var stepCount = 0, stepsSinceRenorm = 0, clock = 0, touchSeq = 0
    private var scaleFactor = 1.0

    public init(capacity: Int, config: Config = Config()) {
        let cap = max(0, capacity)
        (self.capacity, self.config) = (cap, config)
        self.hotCapacity = Self.partitionHotSlots(total: cap, fraction: config.hotPartitionFraction)
        self.invStepDecay = config.decayFactor >= 1.0 ? 1.0 : Foundation.pow(1.0 / config.decayFactor, 1.0 / Double(config.halfLifeSteps))
        (self.slots, self.pinnedClock) = (Array(repeating: SlotEntry(), count: cap), Array(repeating: 0, count: cap))
        (self.probation, self.freeSlots) = (SlotLRUList(capacity: cap), Array((0 ..< cap).reversed()))
        self.slotByKey.reserveCapacity(cap)
        self.hotHeap.reserveCapacity(self.hotCapacity)
    }

    public init(arenaPlan: ExpertArenaPlan, bytesPerExpert: ByteCount, config: Config = Config()) {
        let count = bytesPerExpert > .zero && arenaPlan.arenaBytes > .zero ? Int(min(Int64(Int.max), arenaPlan.arenaBytes.rawValue / bytesPerExpert.rawValue)) : 0
        self = ExpertHotSetPolicy(capacity: count, config: config)
    }

    public var probationCapacity: Int { capacity - hotCapacity }
    public var residentCount: Int { slotByKey.count }
    public var hotPinnedCount: Int { hotHeap.count }
    public var probationResidentCount: Int { probation.count }
    public var completedSteps: Int { stepCount }
    public var hotExperts: [ExpertKey] { hotHeap.compactMap { slots[$0].key }.sorted() }
    public var residentExperts: [ExpertKey] { slots.compactMap(\.key) }
    public func slot(of key: ExpertKey) -> Int? { slotByKey[key] }
    public func slot(of expert: Int, layer: Int = 0) -> Int? { slotByKey[ExpertKey(layer: layer, expert: expert)] }
    public func isHot(_ key: ExpertKey) -> Bool { slotByKey[key].map { slots[$0].segment == .hot } ?? false }

    public func decayedScore(of key: ExpertKey) -> Double {
        guard let raw = scaledScores[key], raw > 0, scaleFactor > 0 else { return 0 }
        let value = raw / scaleFactor
        return value.isFinite && value >= 1e-12 ? min(Config.maxTrackedScore, value) : 0
    }

    public static func partitionHotSlots(total: Int, fraction: Double) -> Int {
        guard total > 0, fraction > 0 else { return 0 }
        if fraction >= 1.0 { return total }
        if total == 1 { return fraction >= 0.5 ? 1 : 0 }
        return min(total - 1, max(1, Int((Double(total) * fraction).rounded())))
    }
}

extension ExpertHotSetPolicy {
    public enum ReplayPolicy: Sendable, Equatable, Codable { case lru; case hotSet(Config) }

    public struct SlotLoad: Sendable, Equatable, Codable {
        public let key: ExpertKey
        public let slot: Int
        public init(key: ExpertKey, slot: Int) { (self.key, self.slot) = (key, slot) }
        public var slotTableLoad: ExpertSlotTable.Load { ExpertSlotTable.Load(expert: key.expert, slot: slot) }
    }

    public struct StepDecision: Sendable, Equatable {
        public var loads: [SlotLoad] = []
        public var bypassed: [ExpertKey] = []
        public var hits = 0, misses = 0, admissions = 0, evictions = 0, hotEvictions = 0, promotions = 0, demotions = 0
        public var bytesRead: ByteCount = .zero
        public init() {}
    }

    public mutating func step(_ keys: [ExpertKey], bytesPerExpert: ByteCount = .zero) -> StepDecision {
        let unique = Self.deduplicated(keys)
        guard !unique.isEmpty else { return StepDecision() }
        advanceDecay()
        (stepCount, clock) = (stepCount + 1, clock + 1)
        var decision = StepDecision(), misses: [(key: ExpertKey, score: Double)] = [], probHits: [Int] = []
        misses.reserveCapacity(unique.count)
        for key in unique {
            let score = recordAccess(key: key)
            if let slot = slotByKey[key] {
                pinnedClock[slot] = clock
                decision.hits += 1
                if slots[slot].segment == .hot { touchHot(slot) } else { probHits.append(slot) }
            } else {
                decision.misses += 1
                misses.append((key, score))
            }
        }
        for slot in probHits { touchProbationAndPromote(slot: slot, decision: &decision) }
        for miss in misses { admitMiss(key: miss.key, score: miss.score, decision: &decision) }
        decision.bytesRead = Self.saturatingBytes(count: decision.misses, perExpert: bytesPerExpert)
        return decision
    }

    public mutating func step(_ experts: [Int], layer: Int = 0, bytesPerExpert: ByteCount = .zero) -> StepDecision { step(experts.map { ExpertKey(layer: layer, expert: $0) }, bytesPerExpert: bytesPerExpert) }

    public mutating func warmStart(from ranked: [ExpertKey], initialScore: Double? = nil) -> StepDecision {
        let target = Array(Self.deduplicated(ranked).prefix(capacity))
        guard !target.isEmpty else { return StepDecision() }
        clock += 1
        let rawSeed = initialScore ?? config.minPromotionScore
        let baseSeed = rawSeed.isFinite && rawSeed > 0 ? min(Config.maxTrackedScore, rawSeed) : config.minPromotionScore
        var decision = StepDecision()
        for (rank, key) in target.enumerated() {
            scaledScores[key] = max(scaledScores[key] ?? 0, (baseSeed + Double(target.count - rank) * 1e-6) * scaleFactor)
            if let slot = slotByKey[key] {
                pinnedClock[slot] = clock
                if slots[slot].segment == .hot { touchHot(slot) } else { touchProbationAndPromote(slot: slot, decision: &decision) }
            }
        }
        let hotCut = min(hotCapacity, target.count)
        for key in Array(target[..<hotCut]) + Array(target[hotCut...].reversed()) where slotByKey[key] == nil {
            guard let slot = freeSlots.popLast() ?? selectVictimSlot() else { continue }
            if slots[slot].segment != .empty { evict(slot: slot, decision: &decision) }
            install(key: key, into: slot, asHot: false, decision: &decision)
            tryPromote(slot: slot, decision: &decision)
        }
        return decision
    }

    public mutating func warmStart(from profile: ExpertRoutingProfile, layer: Int) -> StepDecision { warmStart(from: profile.rankedExpertIDs(forLayer: layer).map { ExpertKey(layer: layer, expert: $0) }) }

    private static func deduplicated(_ keys: [ExpertKey]) -> [ExpertKey] {
        var seen: Set<ExpertKey> = [], unique: [ExpertKey] = []
        unique.reserveCapacity(keys.count)
        for key in keys where seen.insert(key).inserted { unique.append(key) }
        return unique
    }
    private static func saturatingBytes(count: Int, perExpert: ByteCount) -> ByteCount {
        guard count > 0, perExpert.rawValue > 0 else { return .zero }
        let (product, overflow) = Int64(count).multipliedReportingOverflow(by: perExpert.rawValue)
        return ByteCount(overflow ? Int64.max : product)
    }
}

extension ExpertHotSetPolicy {
    private mutating func recordAccess(key: ExpertKey) -> Double {
        let cap = Config.maxTrackedScore * scaleFactor, next = (scaledScores[key] ?? 0) + scaleFactor
        let bounded = next.isFinite ? min(cap, next) : cap
        scaledScores[key] = bounded
        return bounded
    }

    private mutating func touchHot(_ slot: Int) {
        touchSeq += 1
        slots[slot].touchSeq = touchSeq
        let idx = slots[slot].heapIndex
        if idx >= 0 && idx < hotHeap.count { siftDown(idx) }
    }

    private mutating func touchProbationAndPromote(slot: Int, decision: inout StepDecision) {
        guard slots[slot].segment == .probation else { return }
        touchSeq += 1
        slots[slot].touchSeq = touchSeq
        probation.moveToTail(slot)
        tryPromote(slot: slot, decision: &decision)
    }

    private mutating func admitMiss(key: ExpertKey, score: Double, decision: inout StepDecision) {
        guard capacity > 0 else { decision.bypassed.append(key); return }
        if let freeSlot = freeSlots.popLast() {
            install(key: key, into: freeSlot, asHot: false, decision: &decision)
            tryPromote(slot: freeSlot, decision: &decision)
            return
        }
        guard let victim = selectVictimSlot() else { decision.bypassed.append(key); return }
        let victimScore = slots[victim].key.flatMap { scaledScores[$0] } ?? 0
        guard score >= victimScore else { decision.bypassed.append(key); return }
        let wasHot = slots[victim].segment == .hot
        evict(slot: victim, decision: &decision)
        let directHot = wasHot && hotCapacity > 0 && score >= config.minPromotionScore * scaleFactor && hotHeap.count < hotCapacity
        install(key: key, into: victim, asHot: directHot, decision: &decision)
        if !directHot { tryPromote(slot: victim, decision: &decision) }
    }

    private func selectVictimSlot() -> Int? { probation.firstUnpinned(pinnedClock: pinnedClock, clock: clock) ?? coldestUnpinnedHotHeapIndex().map { hotHeap[$0] } }

    private mutating func install(key: ExpertKey, into slot: Int, asHot: Bool, decision: inout StepDecision) {
        touchSeq += 1
        (slots[slot].key, slots[slot].touchSeq, pinnedClock[slot], slotByKey[key]) = (key, touchSeq, clock, slot)
        if asHot { heapPush(slot) } else { slots[slot].segment = .probation; probation.append(slot) }
        decision.loads.append(SlotLoad(key: key, slot: slot))
        decision.admissions += 1
    }

    private mutating func evict(slot: Int, decision: inout StepDecision) {
        guard let oldKey = slots[slot].key else { return }
        switch slots[slot].segment {
        case .probation: probation.remove(slot)
        case .hot:
            let idx = slots[slot].heapIndex
            if idx >= 0 && idx < hotHeap.count { _ = heapRemove(at: idx) }
            decision.hotEvictions += 1
        case .empty: return
        }
        (slotByKey[oldKey], slots[slot], pinnedClock[slot]) = (nil, SlotEntry(), 0)
        decision.evictions += 1
    }

    private mutating func tryPromote(slot: Int, decision: inout StepDecision) {
        guard hotCapacity > 0, slots[slot].segment == .probation, let key = slots[slot].key else { return }
        let score = scaledScores[key] ?? 0
        guard score >= config.minPromotionScore * scaleFactor else { return }
        if hotHeap.count < hotCapacity { probation.remove(slot); heapPush(slot); decision.promotions += 1; return }
        guard let coldestSlot = hotHeap.first else { return }
        let coldestScore = slots[coldestSlot].key.flatMap { scaledScores[$0] } ?? 0
        guard score > coldestScore * config.promotionMargin else { return }
        _ = heapRemove(at: 0)
        touchSeq += 1
        (slots[coldestSlot].touchSeq, slots[coldestSlot].segment) = (touchSeq, .probation)
        probation.append(coldestSlot)
        probation.remove(slot)
        heapPush(slot)
        (decision.demotions, decision.promotions) = (decision.demotions + 1, decision.promotions + 1)
    }
}

extension ExpertHotSetPolicy {
    private mutating func advanceDecay() {
        guard stepCount > 0, invStepDecay > 1.0 else { return }
        stepsSinceRenorm += 1
        let nextScale = Foundation.pow(invStepDecay, Double(stepsSinceRenorm))
        if !nextScale.isFinite || nextScale >= 1e100 {
            renormalizeScores()
            (stepsSinceRenorm, scaleFactor) = (1, invStepDecay)
        } else { scaleFactor = nextScale }
    }

    private mutating func renormalizeScores() {
        let divisor = scaleFactor.isFinite && scaleFactor > 0 ? scaleFactor : 1.0
        var compacted: [ExpertKey: Double] = [:]
        compacted.reserveCapacity(scaledScores.count)
        for (key, value) in scaledScores {
            let normalized = value / divisor
            let valid = normalized.isFinite && normalized >= 1e-12 ? normalized : 0
            if slotByKey[key] != nil || valid > 0 { compacted[key] = valid }
        }
        (scaledScores, stepsSinceRenorm, scaleFactor) = (compacted, 0, 1.0)
        for idx in hotHeap.indices { slots[hotHeap[idx]].heapIndex = idx }
        guard hotHeap.count > 1 else { return }
        for idx in stride(from: (hotHeap.count >> 1) - 1, through: 0, by: -1) { siftDown(idx) }
    }

    private mutating func heapPush(_ slot: Int) {
        (slots[slot].segment, slots[slot].heapIndex) = (.hot, hotHeap.count)
        hotHeap.append(slot); siftUp(hotHeap.count - 1)
    }

    private mutating func heapRemove(at index: Int) -> Int {
        let removed = hotHeap[index]
        if index != hotHeap.count - 1 { heapSwap(index, hotHeap.count - 1) }
        hotHeap.removeLast(); slots[removed].heapIndex = -1
        if index < hotHeap.count {
            let moved = hotHeap[index]
            siftUp(index)
            if slots[moved].heapIndex == index { siftDown(index) }
        }
        return removed
    }

    private mutating func heapSwap(_ lhs: Int, _ rhs: Int) { hotHeap.swapAt(lhs, rhs); (slots[hotHeap[lhs]].heapIndex, slots[hotHeap[rhs]].heapIndex) = (lhs, rhs) }

    private mutating func siftUp(_ start: Int) {
        var idx = start
        while idx > 0 {
            let parent = (idx - 1) >> 1
            guard isColder(hotHeap[idx], than: hotHeap[parent]) else { break }
            heapSwap(idx, parent); idx = parent
        }
    }

    private mutating func siftDown(_ start: Int) {
        var idx = start
        while (idx << 1) + 1 < hotHeap.count {
            let left = (idx << 1) + 1, right = left + 1
            let smallest = right < hotHeap.count && isColder(hotHeap[right], than: hotHeap[left]) ? right : left
            guard isColder(hotHeap[smallest], than: hotHeap[idx]) else { break }
            heapSwap(idx, smallest); idx = smallest
        }
    }

    private func isColder(_ lhsSlot: Int, than rhsSlot: Int) -> Bool {
        let (lhsKey, rhsKey) = (slots[lhsSlot].key, slots[rhsSlot].key)
        let (lhsScore, rhsScore) = (lhsKey.flatMap { scaledScores[$0] } ?? 0, rhsKey.flatMap { scaledScores[$0] } ?? 0)
        if lhsScore != rhsScore { return lhsScore < rhsScore }
        if slots[lhsSlot].touchSeq != slots[rhsSlot].touchSeq { return slots[lhsSlot].touchSeq < slots[rhsSlot].touchSeq }
        guard let lk = lhsKey, let rk = rhsKey else { return lhsSlot < rhsSlot }
        return lk < rk
    }

    private func coldestUnpinnedHotHeapIndex() -> Int? {
        guard !hotHeap.isEmpty else { return nil }
        if pinnedClock[hotHeap[0]] != clock { return 0 }
        var bestIdx: Int?
        for idx in 1 ..< hotHeap.count where pinnedClock[hotHeap[idx]] != clock {
            if bestIdx.map({ isColder(hotHeap[idx], than: hotHeap[$0]) }) ?? true { bestIdx = idx }
        }
        return bestIdx
    }
}

extension ExpertHotSetPolicy {
    public static func replay(trace: [[ExpertKey]], capacity: Int, policy: ReplayPolicy, bytesPerExpert: ByteCount = .zero) -> ExpertReplayStats {
        switch policy {
        case .lru: runLRUReplay(trace: trace, capacity: capacity, bytesPerExpert: bytesPerExpert)
        case .hotSet(let config): compare(trace: trace, capacity: capacity, config: config, bytesPerExpert: bytesPerExpert).hotSet
        }
    }

    public static func replay(trace: [[Int]], capacity: Int, policy: ReplayPolicy, layer: Int = 0, bytesPerExpert: ByteCount = .zero) -> ExpertReplayStats { replay(trace: trace.map { $0.map { ExpertKey(layer: layer, expert: $0) } }, capacity: capacity, policy: policy, bytesPerExpert: bytesPerExpert) }

    public static func compare(trace: [[ExpertKey]], capacity: Int, config: Config = Config(), bytesPerExpert: ByteCount = .zero) -> ExpertReplayComparison {
        let lru = runLRUReplay(trace: trace, capacity: capacity, bytesPerExpert: bytesPerExpert)
        var engine = ExpertHotSetPolicy(capacity: capacity, config: config), hot = ExpertReplayStats()
        for stepKeys in trace {
            let d = engine.step(stepKeys, bytesPerExpert: bytesPerExpert)
            (hot.hits, hot.misses, hot.evictions, hot.hotEvictions) = (hot.hits + d.hits, hot.misses + d.misses, hot.evictions + d.evictions, hot.hotEvictions + d.hotEvictions)
        }
        hot.bytesRead = saturatingBytes(count: hot.misses, perExpert: bytesPerExpert)
        hot.hitRateGainPoints = (hot.hitRate - lru.hitRate) * 100.0
        return ExpertReplayComparison(lru: lru, hotSet: hot)
    }

    private static func runLRUReplay(trace: [[ExpertKey]], capacity: Int, bytesPerExpert: ByteCount) -> ExpertReplayStats {
        let cap = max(0, capacity)
        var list = SlotLRUList(capacity: cap), slotOf: [ExpertKey: Int] = [:], keyIn = Array<ExpertKey?>(repeating: nil, count: cap)
        var pinnedClock = Array(repeating: 0, count: cap), freeSlots = Array((0 ..< cap).reversed()), clock = 0
        var stats = ExpertReplayStats(), stepMisses: [ExpertKey] = []
        slotOf.reserveCapacity(cap)
        for stepKeys in trace {
            let unique = deduplicated(stepKeys)
            guard !unique.isEmpty else { continue }
            clock += 1
            stepMisses.removeAll(keepingCapacity: true)
            for key in unique {
                if let slot = slotOf[key] { pinnedClock[slot] = clock; list.moveToTail(slot); stats.hits += 1 }
                else { stats.misses += 1; stepMisses.append(key) }
            }
            for key in stepMisses where cap > 0 {
                let slot: Int
                if let free = freeSlots.popLast() { slot = free }
                else if let victim = list.firstUnpinned(pinnedClock: pinnedClock, clock: clock) {
                    if let old = keyIn[victim] { slotOf[old] = nil }
                    list.remove(victim); stats.evictions += 1; slot = victim
                } else { continue }
                (keyIn[slot], slotOf[key], pinnedClock[slot]) = (key, slot, clock)
                list.append(slot)
            }
        }
        stats.bytesRead = saturatingBytes(count: stats.misses, perExpert: bytesPerExpert)
        return stats
    }
}

public struct WiredArenaPlan: Sendable, Equatable, Codable {
    public static let appleSiliconPageBytes = ByteCount(16_384)
    public static let wiredShare24GB = 0.15, wiredShareMidTier = 0.35, wiredShare64GBPlus = 0.60

    public enum Status: String, Sendable, Equatable, Codable { case enabled, capped, disabled }
    public enum FallbackReason: String, Sendable, Equatable, Codable, Hashable {
        case emptyArena, lowRAMTierDisabled, tierWiredLimit, workingSetBudgetTight
        case osHeadroomTight, rlimitMemlockCap, rlimitMemlockZero, insufficientForSingleSlot
    }
    public enum ValidationError: Error, Sendable, Equatable {
        case invalidTotalRAM, invalidWorkingSet, invalidOSHeadroom, invalidMemlockLimit
        case invalidArenaBytes, invalidNonArenaBytes, invalidSlotSize, invalidHotPartitionFraction
    }

    public struct Host: Sendable, Equatable, Codable {
        public var totalRAMBytes: ByteCount
        public var workingSetBytes: ByteCount
        public var osHeadroomFloorBytes: ByteCount
        public var rlimitMemlockBytes: ByteCount?

        public init(totalRAMBytes: ByteCount, workingSetBytes: ByteCount, osHeadroomFloorBytes: ByteCount? = nil, rlimitMemlockBytes: ByteCount? = nil) {
            (self.totalRAMBytes, self.workingSetBytes, self.rlimitMemlockBytes) = (totalRAMBytes, workingSetBytes, rlimitMemlockBytes)
            self.osHeadroomFloorBytes = osHeadroomFloorBytes ?? ExpertArenaPlanner.macOSReserve(for: totalRAMBytes)
        }

        public init(arenaHost: ExpertArenaHost, workingSetBytes: ByteCount? = nil, osHeadroomFloorBytes: ByteCount? = nil, rlimitMemlockBytes: ByteCount? = nil) {
            let reserve = osHeadroomFloorBytes ?? ExpertArenaPlanner.macOSReserve(for: arenaHost.totalRAMBytes)
            let defaultWS = arenaHost.metalWorkingSetBytes > .zero ? min(arenaHost.totalRAMBytes, arenaHost.metalWorkingSetBytes) : WiredArenaPlan.clampedSubtract(arenaHost.totalRAMBytes, reserve)
            self = Host(totalRAMBytes: arenaHost.totalRAMBytes, workingSetBytes: workingSetBytes ?? defaultWS, osHeadroomFloorBytes: reserve, rlimitMemlockBytes: rlimitMemlockBytes)
        }
    }

    public struct Arena: Sendable, Equatable, Codable {
        public var arenaBytes: ByteCount
        public var nonArenaBytes: ByteCount
        public var bytesPerExpertSlot: ByteCount
        public var hotPartitionFraction: Double

        public init(arenaBytes: ByteCount, nonArenaBytes: ByteCount, bytesPerExpertSlot: ByteCount, hotPartitionFraction: Double = ExpertHotSetConfig.defaultHotPartitionFraction) {
            (self.arenaBytes, self.nonArenaBytes, self.bytesPerExpertSlot, self.hotPartitionFraction) = (arenaBytes, nonArenaBytes, bytesPerExpertSlot, hotPartitionFraction)
        }

        public init(plan: ExpertArenaPlan, bytesPerExpertSlot: ByteCount, hotPartitionFraction: Double = ExpertHotSetConfig.defaultHotPartitionFraction) {
            self = Arena(arenaBytes: plan.arenaBytes, nonArenaBytes: plan.fixedFootprintBytes, bytesPerExpertSlot: bytesPerExpertSlot, hotPartitionFraction: hotPartitionFraction)
        }
    }

    public let status: Status
    public let wiredBytes: ByteCount
    public let pinnedHotSlotCount: Int
    public let targetHotSlotCount: Int
    public let totalArenaSlotCount: Int
    public let pageSizeBytes: ByteCount
    public let fallbackReasons: [FallbackReason]
    public var isWiringEnabled: Bool { wiredBytes > .zero }
}

extension WiredArenaPlan {
    public static func evaluateWiring(host: Host, arena: Arena) throws(ValidationError) -> WiredArenaPlan {
        try validate(host: host, arena: arena)
        let totalSlots = Int(min(Int64(Int.max), arena.arenaBytes.rawValue / arena.bytesPerExpertSlot.rawValue))
        guard arena.arenaBytes > .zero, arena.hotPartitionFraction > 0 else { return disabledPlan(totalSlots: totalSlots, targetSlots: 0, reasons: [.emptyArena]) }
        guard totalSlots > 0 else { return disabledPlan(totalSlots: 0, targetSlots: 0, reasons: [.insufficientForSingleSlot]) }
        let targetSlots = ExpertHotSetPolicy.partitionHotSlots(total: totalSlots, fraction: arena.hotPartitionFraction)
        guard targetSlots > 0 else { return disabledPlan(totalSlots: totalSlots, targetSlots: 0, reasons: [.emptyArena]) }
        let desired = desiredHotBytes(arena: arena, targetSlots: targetSlots)
        let wsCap = clampedSubtract(host.workingSetBytes, arena.nonArenaBytes)
        let osCap = clampedSubtract(clampedSubtract(host.totalRAMBytes, host.osHeadroomFloorBytes), arena.nonArenaBytes)
        let tierCap = tierWiredCap(for: host.totalRAMBytes)
        let rlimitCap = host.rlimitMemlockBytes ?? ByteCount(Int64.max)
        var reasons = collectReasons(desired: desired, tierCap: tierCap, wsCap: wsCap, osCap: osCap, rlimit: host.rlimitMemlockBytes)
        let aligned = alignDownToPage(min(desired, min(wsCap, min(osCap, min(tierCap, rlimitCap)))))
        if aligned < arena.bytesPerExpertSlot {
            if reasons.isEmpty || aligned > .zero { reasons.append(.insufficientForSingleSlot) }
            return disabledPlan(totalSlots: totalSlots, targetSlots: targetSlots, reasons: reasons)
        }
        let pinned = min(targetSlots, Int(min(Int64(Int.max), aligned.rawValue / arena.bytesPerExpertSlot.rawValue)))
        return WiredArenaPlan(
            status: reasons.isEmpty ? .enabled : .capped, wiredBytes: aligned, pinnedHotSlotCount: pinned,
            targetHotSlotCount: targetSlots, totalArenaSlotCount: totalSlots, pageSizeBytes: appleSiliconPageBytes, fallbackReasons: reasons
        )
    }

    private static func validate(host: Host, arena: Arena) throws(ValidationError) {
        guard host.totalRAMBytes > .zero else { throw .invalidTotalRAM }
        guard host.workingSetBytes >= .zero, host.workingSetBytes <= host.totalRAMBytes else { throw .invalidWorkingSet }
        guard host.osHeadroomFloorBytes >= .zero else { throw .invalidOSHeadroom }
        if let limit = host.rlimitMemlockBytes, limit < .zero { throw .invalidMemlockLimit }
        guard arena.arenaBytes >= .zero else { throw .invalidArenaBytes }
        guard arena.nonArenaBytes >= .zero else { throw .invalidNonArenaBytes }
        guard arena.bytesPerExpertSlot > .zero else { throw .invalidSlotSize }
        guard arena.hotPartitionFraction.isFinite, arena.hotPartitionFraction >= 0, arena.hotPartitionFraction <= 1 else { throw .invalidHotPartitionFraction }
    }

    private static func collectReasons(desired: ByteCount, tierCap: ByteCount, wsCap: ByteCount, osCap: ByteCount, rlimit: ByteCount?) -> [FallbackReason] {
        var reasons: [FallbackReason] = []
        if tierCap == .zero { reasons.append(.lowRAMTierDisabled) } else if tierCap < desired { reasons.append(.tierWiredLimit) }
        if wsCap < desired { reasons.append(.workingSetBudgetTight) }
        if osCap < desired { reasons.append(.osHeadroomTight) }
        if let limit = rlimit {
            if limit == .zero { reasons.append(.rlimitMemlockZero) } else if limit < desired { reasons.append(.rlimitMemlockCap) }
        }
        return reasons
    }

    private static func disabledPlan(totalSlots: Int, targetSlots: Int, reasons: [FallbackReason]) -> WiredArenaPlan { WiredArenaPlan(status: .disabled, wiredBytes: .zero, pinnedHotSlotCount: 0, targetHotSlotCount: targetSlots, totalArenaSlotCount: totalSlots, pageSizeBytes: appleSiliconPageBytes, fallbackReasons: reasons) }
    private static func tierWiredCap(for totalRAM: ByteCount) -> ByteCount {
        if totalRAM < ExpertArenaPlanner.tier24GB { return .zero }
        if totalRAM <= ExpertArenaPlanner.tier24GB { return scaleBytes(totalRAM, by: wiredShare24GB) }
        if totalRAM < ExpertArenaPlanner.tier64GB { return scaleBytes(totalRAM, by: wiredShareMidTier) }
        return scaleBytes(totalRAM, by: wiredShare64GBPlus)
    }
    private static func desiredHotBytes(arena: Arena, targetSlots: Int) -> ByteCount {
        if arena.hotPartitionFraction >= 1.0 { return arena.arenaBytes }
        let (raw, overflow) = Int64(targetSlots).multipliedReportingOverflow(by: arena.bytesPerExpertSlot.rawValue)
        return min(arena.arenaBytes, ByteCount(overflow ? Int64.max : raw))
    }
    private static func alignDownToPage(_ bytes: ByteCount) -> ByteCount { let raw = max(0, bytes.rawValue); return ByteCount(raw - (raw % appleSiliconPageBytes.rawValue)) }
    private static func scaleBytes(_ value: ByteCount, by ratio: Double) -> ByteCount {
        guard value.rawValue > 0, ratio.isFinite, ratio > 0 else { return .zero }
        let scaled = (Double(value.rawValue) * ratio).rounded(.towardZero)
        return scaled < Double(Int64.max) ? ByteCount(Int64(scaled)) : ByteCount(Int64.max)
    }
    private static func clampedSubtract(_ lhs: ByteCount, _ rhs: ByteCount) -> ByteCount { lhs.rawValue > rhs.rawValue ? ByteCount(lhs.rawValue - rhs.rawValue) : .zero }
}
