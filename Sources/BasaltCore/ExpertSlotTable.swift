import Foundation

public struct ExpertCacheStats: Sendable, Equatable, Codable {
    public var hits = 0
    public var misses = 0
    public var evictions = 0
    public var warmed = 0
    public var prefetched = 0
    public var prefetchHits = 0
    public var bytesRead = ByteCount.zero

    public init() {}

    public var hitRate: Double { hits + misses > 0 ? Double(hits) / Double(hits + misses) : 0 }
    public var prefetchHitRate: Double { prefetched > 0 ? Double(prefetchHits) / Double(prefetched) : 0 }

    public var summary: String {
        let base = String(
            format: "hit rate %.1f%% (%d hits, %d misses, %d evictions, %@ read)",
            hitRate * 100, hits, misses, evictions, formatRAMBytes(bytesRead.rawValue))
        guard warmed > 0 || prefetched > 0 else { return base }
        return String(
            format: "%@, warmed %d, prefetch %d/%d (%.1f%%)",
            base, warmed, prefetchHits, prefetched, prefetchHitRate * 100)
    }
}

public struct ExpertPrefetchGate: Sendable, Equatable {
    public let threshold: Double
    public private(set) var scores: [Double]

    public init(topK: Int, threshold: Double = 0.5) {
        self.threshold = threshold
        let count = max(0, topK)
        let active = max(1, count / 2)
        scores = (0 ..< count).map { $0 < active ? 0.65 : 0.35 }
    }

    public var budget: Int {
        scores.reduce(0) { $0 + ($1 >= threshold ? 1 : 0) }
    }

    public func select(_ predicted: [Int]) -> [Int] {
        var seen: Set<Int> = []
        return zip(predicted, scores).compactMap { expert, score in
            score >= threshold && seen.insert(expert).inserted ? expert : nil
        }
    }

    public mutating func observe(predicted: [Int], actual: Set<Int>) {
        for index in 0 ..< min(scores.count, predicted.count) {
            let hit = actual.contains(predicted[index]) ? 1.0 : 0.0
            scores[index] = scores[index] * 0.8 + hit * 0.2
        }
    }
}

public struct ExpertSlotTable: Sendable, Equatable {
    public struct Placement: Sendable, Equatable {
        public var slots: [Int]
        public var loads: [Load]
        public var misses: Int
        public var evictions: Int
        public var prefetchHits = 0
    }

    public struct Load: Sendable, Equatable {
        public let expert: Int
        public let slot: Int
    }

    private struct FrequencyEntry: Sendable, Equatable {
        var score: Double
        var epoch: Int
    }

    private static let decayWindow = 16
    private static let decayFactor = 0.5
    private static let maxFrequencyBucket = 3
    private static let prefetchProtectSteps = 2

    public let capacity: Int
    private var slotOf: [Int: Int] = [:]
    package private(set) var expertIn: [Int?]
    private var lastUse: [Int]
    private var lastDemandStep: [Int]
    private var prefetched: Set<Int> = []
    private var speculative: Set<Int> = []
    private var frequencies: [Int: FrequencyEntry] = [:]
    private var demandSteps = 0
    private var clock = 0

    public init(slots: Int) {
        capacity = max(0, slots)
        expertIn = Array(repeating: nil, count: capacity)
        lastUse = Array(repeating: -1, count: capacity)
        lastDemandStep = Array(repeating: -Self.prefetchProtectSteps, count: capacity)
    }

    public func slot(of expert: Int) -> Int? { slotOf[expert] }

    public mutating func place(_ experts: [Int], prefetch: Bool = false, speculative isSpeculative: Bool = false) -> Placement? {
        guard experts.count <= capacity, Set(experts).count == experts.count else { return nil }
        if isSpeculative {
            return placeSpeculative(experts)
        }
        clock += 1
        if !prefetch {
            demandSteps += 1
            let epoch = currentEpoch
            for expert in experts { recordFrequency(expert, epoch: epoch) }
        }
        let pinned = Set(experts)
        for expert in experts {
            if let slot = slotOf[expert] {
                lastUse[slot] = clock
                if !prefetch { lastDemandStep[slot] = demandSteps }
            }
        }
        var placement = Placement(slots: [], loads: [], misses: 0, evictions: 0)
        for expert in experts where slotOf[expert] == nil {
            let slot = selectDemandVictim(excluding: pinned)
            evictIfOccupied(slot: slot, evictions: &placement.evictions)
            (expertIn[slot], slotOf[expert], lastUse[slot]) = (expert, slot, clock)
            lastDemandStep[slot] = prefetch ? -Self.prefetchProtectSteps : demandSteps
            placement.loads.append(Load(expert: expert, slot: slot))
            if prefetch { prefetched.insert(expert) }
        }
        placement.slots = experts.map { slotOf[$0]! }
        guard !prefetch else { return placement }
        placement.misses = placement.loads.count
        for expert in experts where prefetched.remove(expert) != nil { placement.misses += 1 }
        for expert in experts where speculative.remove(expert) != nil { placement.prefetchHits += 1 }
        return placement
    }

    public mutating func warm(_ ranked: [Int]) -> Placement {
        var seen: Set<Int> = []
        let target = Array(ranked.filter { seen.insert($0).inserted }.prefix(capacity))
        guard !target.isEmpty else { return Placement(slots: [], loads: [], misses: 0, evictions: 0) }
        let base = clock
        let pinned = Set(target)
        let epoch = currentEpoch
        for (rank, expert) in target.enumerated() {
            if frequencies[expert] == nil { frequencies[expert] = FrequencyEntry(score: 1.0, epoch: epoch) }
            if let slot = slotOf[expert] { lastUse[slot] = base + target.count - rank }
        }
        var placement = Placement(slots: [], loads: [], misses: 0, evictions: 0)
        for (rank, expert) in target.enumerated() where slotOf[expert] == nil {
            let slot = selectDemandVictim(excluding: pinned)
            evictIfOccupied(slot: slot, evictions: &placement.evictions)
            (expertIn[slot], slotOf[expert], lastUse[slot]) = (expert, slot, base + target.count - rank)
            placement.loads.append(Load(expert: expert, slot: slot))
        }
        clock = base + target.count
        placement.slots = target.map { slotOf[$0]! }
        return placement
    }

    private var currentEpoch: Int {
        demandSteps > 0 ? (demandSteps - 1) / Self.decayWindow : 0
    }

    private mutating func placeSpeculative(_ candidates: [Int]) -> Placement {
        var placement = Placement(slots: [], loads: [], misses: 0, evictions: 0)
        let pinned = Set(candidates)
        for expert in candidates where slotOf[expert] == nil {
            guard let slot = selectSpeculativeVictim(excluding: pinned) else { continue }
            evictIfOccupied(slot: slot, evictions: &placement.evictions)
            (expertIn[slot], slotOf[expert], lastUse[slot]) = (expert, slot, clock)
            speculative.insert(expert)
            placement.loads.append(Load(expert: expert, slot: slot))
        }
        placement.slots = candidates.compactMap { slotOf[$0] }
        return placement
    }

    private func selectDemandVictim(excluding pinned: Set<Int>) -> Int {
        var bestSlot = 0
        var bestKey = (Int.max, Int.max)
        for slot in 0 ..< capacity {
            guard let old = expertIn[slot] else { return slot }
            if pinned.contains(old) { continue }
            let freqBucket = min(Self.maxFrequencyBucket, Int(decayedScore(of: old).rounded(.down)))
            let key = (freqBucket, lastUse[slot])
            if key < bestKey {
                bestKey = key
                bestSlot = slot
            }
        }
        return bestSlot
    }

    private func selectSpeculativeVictim(excluding pinned: Set<Int>) -> Int? {
        var bestSlot: Int?
        var bestKey = (Int.max, Int.max)
        for slot in 0 ..< capacity {
            guard let old = expertIn[slot] else { return slot }
            if pinned.contains(old) { continue }
            if !speculative.contains(old), demandSteps - lastDemandStep[slot] < Self.prefetchProtectSteps {
                continue
            }
            let freqBucket = min(Self.maxFrequencyBucket, Int(decayedScore(of: old).rounded(.down)))
            let key = (freqBucket, lastUse[slot])
            if key < bestKey { (bestKey, bestSlot) = (key, slot) }
        }
        return bestSlot
    }

    private func decayedScore(of expert: Int) -> Double {
        guard let entry = frequencies[expert] else { return 0 }
        let delta = currentEpoch - entry.epoch
        guard delta > 0 else { return entry.score }
        if delta >= 64 { return 0 }
        return entry.score * pow(Self.decayFactor, Double(delta))
    }

    private mutating func recordFrequency(_ expert: Int, epoch: Int) {
        let next = decayedScore(of: expert) + 1.0
        frequencies[expert] = FrequencyEntry(score: min(next, 1e9), epoch: epoch)
    }

    private mutating func evictIfOccupied(slot: Int, evictions: inout Int) {
        guard let old = expertIn[slot] else { return }
        slotOf[old] = nil
        prefetched.remove(old)
        speculative.remove(old)
        evictions += 1
    }
}

extension ExpertSlotTable {
    public var residents: [Int] { expertIn.compactMap { $0 } }

    public mutating func replace(_ victim: Int, with expert: Int) -> Load? {
        guard let slot = slotOf[victim], slotOf[expert] == nil else { return nil }
        var evictions = 0
        evictIfOccupied(slot: slot, evictions: &evictions)
        (expertIn[slot], slotOf[expert], lastUse[slot], lastDemandStep[slot]) = (expert, slot, clock, demandSteps)
        return Load(expert: expert, slot: slot)
    }

    public mutating func fillEmpty(_ ranked: [Int]) -> [Load] {
        var emptySlots: [Int] = []
        emptySlots.reserveCapacity(max(0, capacity - slotOf.count))
        for slot in 0 ..< capacity where expertIn[slot] == nil {
            emptySlots.append(slot)
        }
        guard !emptySlots.isEmpty else { return [] }
        let epoch = currentEpoch
        var loads: [Load] = []
        loads.reserveCapacity(min(emptySlots.count, ranked.count))
        var nextEmpty = 0
        for expert in ranked where slotOf[expert] == nil {
            guard nextEmpty < emptySlots.count else { break }
            let slot = emptySlots[nextEmpty]
            nextEmpty += 1
            clock += 1
            expertIn[slot] = expert
            slotOf[expert] = slot
            lastUse[slot] = clock
            lastDemandStep[slot] = demandSteps
            if frequencies[expert] == nil {
                frequencies[expert] = FrequencyEntry(score: 1.0, epoch: epoch)
            }
            loads.append(Load(expert: expert, slot: slot))
        }
        return loads
    }
}
