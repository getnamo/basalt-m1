import Foundation
import Testing
@testable import BasaltCore

private let gibBytes = ExpertArenaPlanner.gib
private let mibBytes: Int64 = 1_048_576

private func gib(_ value: Double) -> ByteCount {
    ByteCount(Int64((value * Double(gibBytes)).rounded()))
}

private func makeQwen512Trace(
    steps: Int,
    numExperts: Int = 512,
    topK: Int = 10,
    seed: UInt64 = 0x6390_4001,
    shiftOffset: Int = 0
) -> [[Int]] {
    var rng = SplitMix64(seed: seed)
    var cdf: [Double] = []
    cdf.reserveCapacity(numExperts)
    var total = 0.0
    for rank in 1 ... numExperts {
        total += 1.0 / Foundation.pow(Double(rank), 1.25)
        cdf.append(total)
    }
    var trace: [[Int]] = []
    trace.reserveCapacity(steps)
    let coldStart = numExperts / 3
    let coldSpan = UInt64(max(1, numExperts - coldStart))
    for step in 0 ..< steps {
        let inBurst = (step % 20) >= 17
        var chosen: [Int] = []
        var seen: Set<Int> = []
        while chosen.count < topK {
            let raw: Int
            if inBurst || (step % 7 == 0 && chosen.count >= topK - 2) {
                raw = coldStart + Int(rng.next() % coldSpan)
            } else {
                let u = (Double(rng.next() >> 11) / Double(1 << 53)) * total
                var lo = 0, hi = numExperts - 1
                while lo < hi {
                    let mid = (lo + hi) >> 1
                    if cdf[mid] >= u { hi = mid } else { lo = mid + 1 }
                }
                raw = lo
            }
            let expert = (shiftOffset + raw) % numExperts
            if seen.insert(expert).inserted { chosen.append(expert) }
        }
        trace.append(chosen)
    }
    return trace
}

@Suite("ExpertHotSetPolicy 512-expert Zipfian burst replay and phase-shift adaptation (#639)")
struct ExpertHotSetReplayTests {
    @Test("Zipfian + bursty 512-expert top-10 trace at 24 GB arena capacities beats LRU by >= +5 percentage points", arguments: [80, 96])
    func zipfianBursty512ExpertReplayBeatsLRU(capacity: Int) {
        let trace = makeQwen512Trace(steps: 2_000, numExperts: 512, topK: 10, seed: 0x6390_4001)
        let bytesPerExpert = ByteCount(64 * mibBytes)
        let config = ExpertHotSetConfig()
        let keyTrace = trace.map { $0.map { ExpertKey(layer: 0, expert: $0) } }

        let comparison = ExpertHotSetPolicy.compare(trace: keyTrace, capacity: capacity, config: config, bytesPerExpert: bytesPerExpert)
        let lruDirect = ExpertHotSetPolicy.replay(trace: trace, capacity: capacity, policy: .lru, bytesPerExpert: bytesPerExpert)
        let hotDirect = ExpertHotSetPolicy.replay(trace: trace, capacity: capacity, policy: .hotSet(config), bytesPerExpert: bytesPerExpert)

        #expect(lruDirect == comparison.lru)
        #expect(hotDirect == comparison.hotSet)
        #expect(comparison.hotSet.totalLookups == 20_000)
        #expect(comparison.lru.totalLookups == 20_000)
        #expect(comparison.hitRateGainPoints >= 5.0)
        #expect(comparison.hotSet.hitRateGainPoints >= 5.0)
        #expect(comparison.lru.hitRateGainPoints == 0)
        #expect(comparison.hotSet.evictions < comparison.lru.evictions)
        #expect(comparison.hotSet.hotEvictions == 0)
        #expect(comparison.bytesSaved > .zero)
        #expect(comparison.hotSet.bytesRead == ByteCount(Int64(comparison.hotSet.misses) * bytesPerExpert.rawValue))
        #expect(comparison.lru.bytesRead == ByteCount(Int64(comparison.lru.misses) * bytesPerExpert.rawValue))
        #expect(ExpertHotSetPolicy.replay(trace: trace, capacity: capacity, policy: .hotSet(config), bytesPerExpert: bytesPerExpert) == hotDirect)
    }

    @Test("Workload phase shift from coding to math unpins stale hot experts via exponential decay and adapts within bounded steps")
    func workloadPhaseShiftUnpinsOldHotSetAndAdapts() {
        let phaseA = makeQwen512Trace(steps: 500, numExperts: 512, topK: 10, seed: 0x6390_A001, shiftOffset: 0)
        let phaseB = makeQwen512Trace(steps: 400, numExperts: 512, topK: 10, seed: 0x6390_B002, shiftOffset: 256)
        var policy = ExpertHotSetPolicy(capacity: 96, config: ExpertHotSetConfig(hotPartitionFraction: 0.65, decayFactor: 0.5, halfLifeSteps: 48))

        for stepExperts in phaseA { _ = policy.step(stepExperts) }
        let phaseACore = Set((0 ..< 40).map { ExpertKey(layer: 0, expert: $0) })
        let phaseBCore = Set((256 ..< 296).map { ExpertKey(layer: 0, expert: $0) })
        let hotAfterA = Set(policy.hotExperts)
        #expect(policy.residentCount <= policy.capacity && policy.hotPinnedCount <= policy.hotCapacity)
        #expect(hotAfterA.intersection(phaseACore).count >= 30)

        for stepExperts in phaseB { _ = policy.step(stepExperts) }
        let hotAfterB = Set(policy.hotExperts)
        #expect(policy.residentCount <= policy.capacity && policy.hotPinnedCount <= policy.hotCapacity)
        #expect(hotAfterB.intersection(phaseBCore).count >= 30)
        #expect(hotAfterB.intersection(phaseACore).count <= 5)
        #expect(policy.decayedScore(of: ExpertKey(expert: 256)) > policy.decayedScore(of: ExpertKey(expert: 0)) * 5.0)
    }

    @Test("Composes with ExpertArenaPlanner, ExpertRoutingProfile warmStart, ExpertSlotTable.Load, and sanitized Config Codable")
    func composesWithArenaPlannerProfileAndConfigCodable() throws {
        let host = ExpertArenaHost(totalRAMBytes: gib(24), availableMemoryBytes: gib(20), metalWorkingSetBytes: gib(18))
        let workload = ExpertArenaWorkload(denseWeightsBytes: gib(3.6), kvCacheBytes: gib(0.5), scratchOverheadBytes: gib(1.5), expertBytesTotal: gib(34.0))
        let arenaPlan = ExpertArenaPlanner.plan(ExpertArenaInput(host: host, workload: workload))
        let slotSize = ByteCount(64 * mibBytes)
        let policy = ExpertHotSetPolicy(arenaPlan: arenaPlan, bytesPerExpert: slotSize)
        #expect(policy.capacity == Int(arenaPlan.arenaBytes.rawValue / slotSize.rawValue))
        #expect(policy.hotCapacity > 0 && policy.probationCapacity > 0)

        var routing = ExpertRouting()
        routing.record(module: 2, [7, 7, 7, 3, 3, 1])
        let profile = ExpertRoutingProfile.from(routing: routing, modelId: "qwen4_exp-test", totalTokens: 64)
        var small = ExpertHotSetPolicy(capacity: 3)
        let warmed = small.warmStart(from: profile, layer: 2)
        #expect(warmed.admissions == 3 && small.hotPinnedCount == 2 && small.probationResidentCount == 1)
        #expect(small.isHot(ExpertKey(layer: 2, expert: 7)) && small.isHot(ExpertKey(layer: 2, expert: 3)))
        #expect(warmed.loads.first?.slotTableLoad == ExpertSlotTable.Load(expert: 7, slot: 0))

        let badJSON = Data(#"{"hotPartitionFraction":9.0,"decayFactor":0,"halfLifeSteps":0,"minPromotionScore":-5,"promotionMargin":0.1}"#.utf8)
        let decoded = try JSONDecoder().decode(ExpertHotSetConfig.self, from: badJSON)
        #expect(decoded.hotPartitionFraction == 1.0 && decoded.decayFactor == 0.01 && decoded.halfLifeSteps == 1)
        #expect(decoded.minPromotionScore == 0.0 && decoded.promotionMargin == 1.0)
    }
}

@Suite("ExpertHotSetPolicy invariants, edge cases, multi-layer keys, and slot accounting (#639)")
struct ExpertHotSetInvariantTests {
    @Test("Capacity 0, capacity 1, and full-resident arenas uphold residency, zero-eviction, and 100% hit-rate invariants")
    func capacityZeroOneAndFullResidentInvariants() {
        let expertBytes = ByteCount(4 * mibBytes)
        var zero = ExpertHotSetPolicy(capacity: 0)
        let z = zero.step([1, 2, 3], bytesPerExpert: expertBytes)
        #expect(z.hits == 0 && z.misses == 3 && z.evictions == 0 && z.bypassed.count == 3)
        #expect(z.bytesRead == ByteCount(12 * mibBytes) && zero.residentCount == 0 && zero.hotPinnedCount == 0)

        var oneHot = ExpertHotSetPolicy(capacity: 1, config: ExpertHotSetConfig(hotPartitionFraction: 0.65))
        #expect(oneHot.hotCapacity == 1 && oneHot.probationCapacity == 0)
        let d1 = oneHot.step([10, 20], bytesPerExpert: expertBytes)
        #expect(d1.misses == 2 && d1.admissions == 1 && d1.evictions == 0 && d1.bypassed == [ExpertKey(expert: 20)])
        #expect(oneHot.slot(of: 10) == 0 && oneHot.slot(of: 20) == nil)
        let d2 = oneHot.step([10])
        #expect(d2.hits == 1 && oneHot.isHot(ExpertKey(expert: 10)))

        var oneProb = ExpertHotSetPolicy(capacity: 1, config: ExpertHotSetConfig(hotPartitionFraction: 0.25))
        #expect(oneProb.hotCapacity == 0 && oneProb.probationCapacity == 1)
        _ = oneProb.step([10])
        let swap = oneProb.step([20])
        #expect(swap.evictions == 1 && swap.hotEvictions == 0 && oneProb.slot(of: 20) == 0)

        var full = ExpertHotSetPolicy(capacity: 16)
        let warmup = (0 ..< 4).map { Array(($0 * 4) ..< ($0 * 4 + 4)) }
        for batch in warmup {
            let d = full.step(batch, bytesPerExpert: expertBytes)
            #expect(d.evictions == 0)
        }
        #expect(full.residentCount == 16)
        for round in 0 ..< 20 {
            let batch = (0 ..< 4).map { (round + $0) % 16 }
            let d = full.step(batch, bytesPerExpert: expertBytes)
            #expect(d.hits == 4 && d.misses == 0 && d.evictions == 0 && d.bytesRead == .zero)
        }
    }

    @Test("Duplicate expert indices deduplicate per step, empty steps are no-ops, and active step experts are never evicted")
    func deduplicationEmptyStepAndActiveStepProtection() {
        let expertBytes = ByteCount(2 * mibBytes)
        var policy = ExpertHotSetPolicy(capacity: 4)
        let emptyInt: [Int] = []
        let empty = policy.step(emptyInt, bytesPerExpert: expertBytes)
        #expect(empty.hits == 0 && empty.misses == 0 && policy.completedSteps == 0)

        let dup = policy.step([5, 5, 12, 5, 12], bytesPerExpert: expertBytes)
        #expect(dup.misses == 2 && dup.admissions == 2 && dup.bytesRead == ByteCount(4 * mibBytes))
        #expect(policy.completedSteps == 1 && policy.decayedScore(of: ExpertKey(expert: 5)) == 1.0)

        let scoreBeforeEmpty = policy.decayedScore(of: ExpertKey(expert: 5))
        let emptyKeys: [ExpertKey] = []
        _ = policy.step(emptyKeys)
        #expect(policy.completedSteps == 1 && policy.decayedScore(of: ExpertKey(expert: 5)) == scoreBeforeEmpty)

        var small = ExpertHotSetPolicy(capacity: 4)
        let oversized = small.step([1, 2, 3, 4, 5, 6], bytesPerExpert: expertBytes)
        #expect(oversized.misses == 6 && oversized.admissions == 4 && oversized.evictions == 0)
        #expect(oversized.bypassed == [ExpertKey(expert: 5), ExpertKey(expert: 6)])
        #expect(oversized.bytesRead == ByteCount(12 * mibBytes))
        for expert in 1 ... 4 { #expect(small.slot(of: expert) != nil) }

        var fallback = ExpertHotSetPolicy(capacity: 3, config: ExpertHotSetConfig(hotPartitionFraction: 0.65, decayFactor: 0.5, halfLifeSteps: 4, minPromotionScore: 2.5))
        for _ in 0 ..< 4 { _ = fallback.step([0, 1]) }
        #expect(fallback.isHot(ExpertKey(expert: 0)) && fallback.isHot(ExpertKey(expert: 1)))
        for _ in 0 ..< 10 { _ = fallback.step([0]) }
        _ = fallback.step([2])
        #expect(!fallback.isHot(ExpertKey(expert: 2)) && fallback.probationResidentCount == 1)
        let forced = fallback.step([2, 3])
        #expect(forced.hotEvictions == 1 && forced.evictions == 1)
        #expect(fallback.slot(of: 0) != nil && fallback.slot(of: 1) == nil && fallback.slot(of: 2) != nil && fallback.slot(of: 3) != nil)
    }

    @Test("Multi-layer ExpertKeys isolate layers, tie-break deterministically, saturate bytesRead, and survive 1e100 decay renormalization")
    func multiLayerDeterminismBytesAccountingAndRenormalization() {
        let trace: [[ExpertKey]] = [
            [ExpertKey(layer: 0, expert: 3), ExpertKey(layer: 1, expert: 3), ExpertKey(layer: 0, expert: 7)],
            [ExpertKey(layer: 0, expert: 3), ExpertKey(layer: 1, expert: 3), ExpertKey(layer: 1, expert: 9)],
            [ExpertKey(layer: 0, expert: 3), ExpertKey(layer: 2, expert: 1), ExpertKey(layer: 0, expert: 7)],
        ]
        var a = ExpertHotSetPolicy(capacity: 4)
        var b = ExpertHotSetPolicy(capacity: 4)
        for stepKeys in trace {
            let da = a.step(stepKeys)
            let db = b.step(stepKeys)
            #expect(da == db)
        }
        #expect(a == b)
        #expect(a.slot(of: ExpertKey(layer: 0, expert: 3)) != a.slot(of: ExpertKey(layer: 1, expert: 3)))
        #expect(ExpertKey(layer: 0, expert: 9) < ExpertKey(layer: 1, expert: 0))

        var huge = ExpertHotSetPolicy(capacity: 0)
        let overflowed = huge.step([1, 2, 3], bytesPerExpert: ByteCount(Int64.max / 2))
        #expect(overflowed.bytesRead == ByteCount(Int64.max))

        var stress = ExpertHotSetPolicy(capacity: 8, config: ExpertHotSetConfig(hotPartitionFraction: 0.65, decayFactor: 0.5, halfLifeSteps: 1))
        for stepIdx in 0 ..< 450 {
            _ = stress.step([0, 1, 2, (stepIdx % 50) + 10])
        }
        #expect(stress.residentCount <= stress.capacity && stress.hotPinnedCount <= stress.hotCapacity)
        for expert in [0, 1, 2] {
            let key = ExpertKey(expert: expert)
            #expect(stress.slot(of: key) != nil && stress.isHot(key))
            #expect(stress.decayedScore(of: key).isFinite && stress.decayedScore(of: key) > 1.5)
        }
    }
}

@Suite("WiredArenaPlan Apple Silicon mlock budget, 16 KiB alignment, and tier headrooms (#639)")
struct WiredArenaPlanTests {
    struct TierFixture: Sendable, CustomTestStringConvertible {
        let ramGB: Int
        let workingSetGB: Double
        let nonArenaGB: Double
        let arenaGB: Double
        let slotMB: Int64
        let expectedStatus: WiredArenaPlan.Status

        var testDescription: String { "\(ramGB)GB-\(expectedStatus.rawValue)" }
    }

    static let tierFixtures: [TierFixture] = [
        TierFixture(ramGB: 24, workingSetGB: 14.0, nonArenaGB: 5.725, arenaGB: 7.5, slotMB: 64, expectedStatus: .capped),
        TierFixture(ramGB: 64, workingSetGB: 48.0, nonArenaGB: 6.6, arenaGB: 34.0, slotMB: 64, expectedStatus: .enabled),
        TierFixture(ramGB: 128, workingSetGB: 96.0, nonArenaGB: 8.3, arenaGB: 67.9, slotMB: 128, expectedStatus: .enabled),
        TierFixture(ramGB: 256, workingSetGB: 192.0, nonArenaGB: 14.3, arenaGB: 128.3, slotMB: 256, expectedStatus: .enabled),
    ]

    @Test("Evaluates 24 GB strict capped wiring vs 64, 128, and 256 GB full hot-set wiring with all invariants", arguments: tierFixtures)
    func evaluatesMacTiersAcross24To256GB(_ fixture: TierFixture) throws {
        let host = WiredArenaPlan.Host(totalRAMBytes: gib(Double(fixture.ramGB)), workingSetBytes: gib(fixture.workingSetGB))
        let arena = WiredArenaPlan.Arena(
            arenaBytes: gib(fixture.arenaGB),
            nonArenaBytes: gib(fixture.nonArenaGB),
            bytesPerExpertSlot: ByteCount(fixture.slotMB * mibBytes),
            hotPartitionFraction: 0.65
        )
        let plan = try WiredArenaPlan.evaluateWiring(host: host, arena: arena)

        #expect(plan.status == fixture.expectedStatus)
        #expect(plan.isWiringEnabled)
        #expect(plan.pageSizeBytes == WiredArenaPlan.appleSiliconPageBytes)
        #expect(plan.wiredBytes.rawValue % WiredArenaPlan.appleSiliconPageBytes.rawValue == 0)
        #expect(plan.wiredBytes <= arena.arenaBytes)
        #expect(plan.wiredBytes + arena.nonArenaBytes <= host.workingSetBytes)
        #expect(plan.wiredBytes + arena.nonArenaBytes + host.osHeadroomFloorBytes <= host.totalRAMBytes)
        #expect(plan.pinnedHotSlotCount > 0 && plan.pinnedHotSlotCount <= plan.targetHotSlotCount)
        #expect(ByteCount(Int64(plan.pinnedHotSlotCount) * arena.bytesPerExpertSlot.rawValue) <= plan.wiredBytes)

        if fixture.ramGB == 24 {
            #expect(plan.fallbackReasons == [.tierWiredLimit])
            #expect(plan.pinnedHotSlotCount < plan.targetHotSlotCount)
        } else {
            #expect(plan.fallbackReasons.isEmpty)
            #expect(plan.pinnedHotSlotCount == plan.targetHotSlotCount)
        }
    }

    @Test("Enforces 16 KiB Apple Silicon page alignment, RLIMIT_MEMLOCK clamping, and ExpertArenaPlan bridging")
    func enforcesPageAlignmentRlimitClampingAndPlannerBridge() throws {
        let unalignedLimit = ByteCount(2 * mibBytes + 20_000)
        let hostOdd = WiredArenaPlan.Host(totalRAMBytes: gib(64), workingSetBytes: gib(48), rlimitMemlockBytes: unalignedLimit)
        let smallArena = WiredArenaPlan.Arena(arenaBytes: ByteCount(100 * mibBytes), nonArenaBytes: gib(4), bytesPerExpertSlot: ByteCount(mibBytes))
        let oddPlan = try WiredArenaPlan.evaluateWiring(host: hostOdd, arena: smallArena)
        #expect(oddPlan.status == .capped && oddPlan.fallbackReasons == [.rlimitMemlockCap])
        #expect(oddPlan.wiredBytes == ByteCount(2 * mibBytes + 16_384))
        #expect(oddPlan.wiredBytes.rawValue % 16_384 == 0 && oddPlan.wiredBytes <= unalignedLimit)
        #expect(oddPlan.pinnedHotSlotCount == 2)

        let fourGiB = gib(4)
        let host4G = WiredArenaPlan.Host(totalRAMBytes: gib(64), workingSetBytes: gib(48), rlimitMemlockBytes: fourGiB)
        let bigArena = WiredArenaPlan.Arena(arenaBytes: gib(34), nonArenaBytes: gib(6.6), bytesPerExpertSlot: ByteCount(64 * mibBytes))
        let clamped4G = try WiredArenaPlan.evaluateWiring(host: host4G, arena: bigArena)
        #expect(clamped4G.status == .capped && clamped4G.wiredBytes == fourGiB && clamped4G.fallbackReasons == [.rlimitMemlockCap])

        let hostZero = WiredArenaPlan.Host(totalRAMBytes: gib(64), workingSetBytes: gib(48), rlimitMemlockBytes: .zero)
        let refusedZero = try WiredArenaPlan.evaluateWiring(host: hostZero, arena: bigArena)
        #expect(refusedZero.status == .disabled && !refusedZero.isWiringEnabled && refusedZero.wiredBytes == .zero)
        #expect(refusedZero.pinnedHotSlotCount == 0 && refusedZero.fallbackReasons.contains(.rlimitMemlockZero))

        let arenaHost = ExpertArenaHost(totalRAMBytes: gib(128), availableMemoryBytes: gib(120), metalWorkingSetBytes: gib(96))
        let workload = ExpertArenaWorkload(denseWeightsBytes: gib(4.0), kvCacheBytes: gib(1.7), scratchOverheadBytes: gib(2.5), expertBytesTotal: gib(67.9))
        let arenaPlan = ExpertArenaPlanner.plan(ExpertArenaInput(host: arenaHost, workload: workload))
        let bridged = try WiredArenaPlan.evaluateWiring(
            host: WiredArenaPlan.Host(arenaHost: arenaHost),
            arena: WiredArenaPlan.Arena(plan: arenaPlan, bytesPerExpertSlot: ByteCount(128 * mibBytes))
        )
        #expect(bridged.status == .enabled && bridged.wiredBytes <= arenaPlan.arenaBytes && bridged.wiredBytes.rawValue % 16_384 == 0)
    }

    @Test("Falls back cleanly to zero wiring when RAM tier, working-set, OS headroom, empty arena, or single-slot budget is tight")
    func zeroWiringFallbacksUnderMemoryPressure() throws {
        let slot = ByteCount(64 * mibBytes)
        let standardArena = WiredArenaPlan.Arena(arenaBytes: gib(7.5), nonArenaBytes: gib(5.5), bytesPerExpertSlot: slot)

        let lowRAM = try WiredArenaPlan.evaluateWiring(host: WiredArenaPlan.Host(totalRAMBytes: gib(16), workingSetBytes: gib(11.5)), arena: standardArena)
        #expect(lowRAM.status == .disabled && lowRAM.wiredBytes == .zero && lowRAM.fallbackReasons.contains(.lowRAMTierDisabled))

        let tightWS = try WiredArenaPlan.evaluateWiring(
            host: WiredArenaPlan.Host(totalRAMBytes: gib(24), workingSetBytes: gib(14)),
            arena: WiredArenaPlan.Arena(arenaBytes: gib(7.5), nonArenaBytes: gib(14), bytesPerExpertSlot: slot)
        )
        #expect(tightWS.status == .disabled && tightWS.wiredBytes == .zero && tightWS.fallbackReasons.contains(.workingSetBudgetTight))

        let tightOS = try WiredArenaPlan.evaluateWiring(
            host: WiredArenaPlan.Host(totalRAMBytes: gib(24), workingSetBytes: gib(14), osHeadroomFloorBytes: gib(19)),
            arena: WiredArenaPlan.Arena(arenaBytes: gib(7.5), nonArenaBytes: gib(5.5), bytesPerExpertSlot: slot)
        )
        #expect(tightOS.status == .disabled && tightOS.wiredBytes == .zero && tightOS.fallbackReasons.contains(.osHeadroomTight))

        let emptyArena = try WiredArenaPlan.evaluateWiring(
            host: WiredArenaPlan.Host(totalRAMBytes: gib(64), workingSetBytes: gib(48)),
            arena: WiredArenaPlan.Arena(arenaBytes: .zero, nonArenaBytes: gib(4), bytesPerExpertSlot: slot)
        )
        #expect(emptyArena.status == .disabled && emptyArena.wiredBytes == .zero && emptyArena.fallbackReasons == [.emptyArena])

        let subSlot = try WiredArenaPlan.evaluateWiring(
            host: WiredArenaPlan.Host(totalRAMBytes: gib(64), workingSetBytes: gib(48), rlimitMemlockBytes: ByteCount(32_768)),
            arena: standardArena
        )
        #expect(subSlot.status == .disabled && subSlot.wiredBytes == .zero && subSlot.fallbackReasons.contains(.insufficientForSingleSlot))
    }

    @Test("Rejects malformed host and arena inputs with typed ValidationError")
    func typedValidationRejectsInvalidInputs() {
        let validHost = WiredArenaPlan.Host(totalRAMBytes: gib(64), workingSetBytes: gib(48))
        let validArena = WiredArenaPlan.Arena(arenaBytes: gib(16), nonArenaBytes: gib(6), bytesPerExpertSlot: ByteCount(64 * mibBytes))

        let cases: [(WiredArenaPlan.Host, WiredArenaPlan.Arena, WiredArenaPlan.ValidationError)] = [
            (WiredArenaPlan.Host(totalRAMBytes: .zero, workingSetBytes: .zero), validArena, .invalidTotalRAM),
            (WiredArenaPlan.Host(totalRAMBytes: gib(64), workingSetBytes: gib(80)), validArena, .invalidWorkingSet),
            (WiredArenaPlan.Host(totalRAMBytes: gib(64), workingSetBytes: gib(48), osHeadroomFloorBytes: ByteCount(-1)), validArena, .invalidOSHeadroom),
            (WiredArenaPlan.Host(totalRAMBytes: gib(64), workingSetBytes: gib(48), rlimitMemlockBytes: ByteCount(-1)), validArena, .invalidMemlockLimit),
            (validHost, WiredArenaPlan.Arena(arenaBytes: ByteCount(-1), nonArenaBytes: .zero, bytesPerExpertSlot: ByteCount(mibBytes)), .invalidArenaBytes),
            (validHost, WiredArenaPlan.Arena(arenaBytes: gib(4), nonArenaBytes: ByteCount(-1), bytesPerExpertSlot: ByteCount(mibBytes)), .invalidNonArenaBytes),
            (validHost, WiredArenaPlan.Arena(arenaBytes: gib(4), nonArenaBytes: .zero, bytesPerExpertSlot: .zero), .invalidSlotSize),
            (validHost, WiredArenaPlan.Arena(arenaBytes: gib(4), nonArenaBytes: .zero, bytesPerExpertSlot: ByteCount(mibBytes), hotPartitionFraction: 1.5), .invalidHotPartitionFraction),
            (validHost, WiredArenaPlan.Arena(arenaBytes: gib(4), nonArenaBytes: .zero, bytesPerExpertSlot: ByteCount(mibBytes), hotPartitionFraction: .nan), .invalidHotPartitionFraction),
        ]
        for (host, arena, expected) in cases {
            let err = #expect(throws: WiredArenaPlan.ValidationError.self) {
                _ = try WiredArenaPlan.evaluateWiring(host: host, arena: arena)
            }
            #expect(err == expected)
        }
    }
}
