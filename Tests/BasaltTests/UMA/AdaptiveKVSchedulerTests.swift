@testable import BasaltCore
@testable import BasaltInference
import Foundation
import Synchronization
import Testing

private final class VirtualClockNs: Sendable {
    private let currentNs: Mutex<UInt64>

    init(initialNs: UInt64 = 0) {
        self.currentNs = Mutex(initialNs)
    }

    var nowNs: UInt64 {
        currentNs.withLock { $0 }
    }

    func advance(seconds: UInt64) {
        currentNs.withLock { $0 &+= seconds * 1_000_000_000 }
    }

    func advance(nanoseconds: UInt64) {
        currentNs.withLock { $0 &+= nanoseconds }
    }

    func set(nanoseconds: UInt64) {
        currentNs.withLock { $0 = nanoseconds }
    }
}

private final class StubPressureSource: MemoryPressureSource {
    private let current: Mutex<MemorySample>

    init(_ sample: MemorySample = MemorySample(pressure: .normal, availableBytes: 16 << 30)) {
        self.current = Mutex(sample)
    }

    func set(_ pressure: MemoryPressure, availableBytes: Int64 = 16 << 30) {
        current.withLock { $0 = MemorySample(pressure: pressure, availableBytes: availableBytes) }
    }

    func sample() -> MemorySample {
        current.withLock { $0 }
    }
}

private actor ObserverRecorder {
    private(set) var tieredKV: [AdaptiveKVDirective] = []
    private(set) var kvarn: [AdaptiveKVDirective] = []
    private(set) var prefill: [AdaptiveKVDirective] = []
    private(set) var cacheBlend: [AdaptiveKVDirective] = []
    private(set) var speculative: [AdaptiveKVDirective] = []
    private(set) var general: [AdaptiveKVDirective] = []

    func recordTieredKV(_ directive: AdaptiveKVDirective) { tieredKV.append(directive) }
    func recordKVarN(_ directive: AdaptiveKVDirective) { kvarn.append(directive) }
    func recordPrefill(_ directive: AdaptiveKVDirective) { prefill.append(directive) }
    func recordCacheBlend(_ directive: AdaptiveKVDirective) { cacheBlend.append(directive) }
    func recordSpeculative(_ directive: AdaptiveKVDirective) { speculative.append(directive) }
    func recordGeneral(_ directive: AdaptiveKVDirective) { general.append(directive) }

    func makeObservers() -> AdaptiveKVSubsystemObservers {
        AdaptiveKVSubsystemObservers(
            onTieredKV: { [self] in await self.recordTieredKV($0) },
            onKVarN: { [self] in await self.recordKVarN($0) },
            onPrefill: { [self] in await self.recordPrefill($0) },
            onCacheBlend: { [self] in await self.recordCacheBlend($0) },
            onSpeculative: { [self] in await self.recordSpeculative($0) },
            onDirective: { [self] in await self.recordGeneral($0) }
        )
    }
}

@Suite("Adaptive KV scheduler value core: regimes, levers, and hysteresis recovery")
struct AdaptiveKVSchedulerCoreTests {
    @Test("Initial state starts in nominal regime with FP16 L0, full prefill, full draft width, and CacheBlend enabled")
    func initialNominalBaselineLevers() {
        let state = AdaptiveKVSchedulerState()
        #expect(state.epoch == 0)
        #expect(state.regime == .nominal)
        #expect(state.directive.regime == .nominal)
        #expect(state.directive.kvL0Bits == 16)
        #expect(state.directive.kvarnCompressToL1Bits == nil)
        #expect(state.directive.prefillChunkFraction == 1.0)
        #expect(state.directive.cacheBlendEnabled)
        #expect(!state.directive.evictColdToNVMeL2)
        #expect(state.directive.speculativeDraftWidth == AdaptiveKVSchedulerConfig.defaultBaseSpeculativeDraftWidth)
        #expect(!state.directive.isSpeculativeSuspended)
        #expect(!state.directive.paceCommandSubmissions)
        #expect(state.recentTransitions.isEmpty)
    }

    @Test("Fair thermal, serious thermal, or warning memory pressure escalates immediately to elevated with KVarN 8-bit, halved prefill, and halved draft width", arguments: [
        (ThermalLevel.fair, MemoryPressure.normal),
        (.serious, .normal),
        (.nominal, .warning),
        (.serious, .warning),
    ])
    func elevatedEscalationTriggersAndLevers(thermal: ThermalLevel, pressure: MemoryPressure) {
        var state = AdaptiveKVSchedulerState(config: AdaptiveKVSchedulerConfig(baseSpeculativeDraftWidth: 6))
        let transition = state.reduce(event: .sample(thermal: thermal, pressure: pressure, availableBytes: 4 << 30, atNs: 1_000))
        #expect(transition != nil)
        #expect(transition?.fromRegime == .nominal)
        #expect(transition?.toRegime == .elevated)
        #expect(transition?.isEscalation == true)
        #expect(state.epoch == 1)
        #expect(state.regime == .elevated)
        #expect(state.directive.kvL0Bits == 16)
        #expect(state.directive.kvarnCompressToL1Bits == 8)
        #expect(state.directive.prefillChunkFraction == 0.5)
        #expect(state.directive.cacheBlendEnabled)
        #expect(!state.directive.evictColdToNVMeL2)
        #expect(state.directive.speculativeDraftWidth == 3)
        #expect(!state.directive.paceCommandSubmissions)
        #expect(state.availableMemoryBytes == 4 << 30)
    }

    @Test("Critical thermal or critical memory pressure escalates immediately to critical with 4-bit KVarN, L2 NVMe eviction, CacheBlend disabled, zero draft width, and command pacing", arguments: [
        (ThermalLevel.critical, MemoryPressure.normal),
        (.nominal, .critical),
        (.serious, .critical),
    ])
    func criticalEscalationTriggersAndLevers(thermal: ThermalLevel, pressure: MemoryPressure) {
        var state = AdaptiveKVSchedulerState(config: AdaptiveKVSchedulerConfig(baseSpeculativeDraftWidth: 8))
        let transition = state.reduce(event: .sample(thermal: thermal, pressure: pressure, availableBytes: 512 << 20, atNs: 2_000))
        #expect(transition?.toRegime == .critical)
        #expect(state.epoch == 1)
        #expect(state.regime == .critical)
        #expect(state.directive.kvL0Bits == 8)
        #expect(state.directive.kvarnCompressToL1Bits == 4)
        #expect(state.directive.prefillChunkFraction == 0.25)
        #expect(!state.directive.cacheBlendEnabled)
        #expect(state.directive.evictColdToNVMeL2)
        #expect(state.directive.speculativeDraftWidth == 0)
        #expect(state.directive.isSpeculativeSuspended)
        #expect(state.directive.paceCommandSubmissions)
    }

    @Test("Hysteresis recovery steps down one regime per cooldown window and resets on renewed pressure")
    func hysteresisStepDownRequiresCooldownPerLevel() {
        let sec: UInt64 = 1_000_000_000
        let config = AdaptiveKVSchedulerConfig(stepDownCooldownNs: 30 * sec)
        var state = AdaptiveKVSchedulerState(config: config)
        #expect(state.reduce(event: .sample(thermal: .critical, pressure: .critical, atNs: 10 * sec))?.toRegime == .critical)
        #expect(state.reduce(event: .sample(thermal: .nominal, pressure: .normal, atNs: 20 * sec)) == nil)
        #expect(state.regime == .critical)
        #expect(state.reduce(event: .tick(atNs: 49 * sec)) == nil)
        #expect(state.regime == .critical)
        let firstStepDown = state.reduce(event: .tick(atNs: 50 * sec))
        #expect(firstStepDown?.fromRegime == .critical)
        #expect(firstStepDown?.toRegime == .elevated)
        #expect(firstStepDown?.isEscalation == false)
        #expect(state.regime == .elevated)
        #expect(state.reduce(event: .tick(atNs: 79 * sec)) == nil)
        #expect(state.regime == .elevated)
        #expect(state.reduce(event: .memoryPressureChanged(.warning, atNs: 79 * sec)) == nil)
        #expect(state.recoverySinceTimestampNs == nil)
        #expect(state.reduce(event: .memoryPressureChanged(.normal, atNs: 80 * sec)) == nil)
        #expect(state.reduce(event: .tick(atNs: 109 * sec)) == nil)
        let secondStepDown = state.reduce(event: .tick(atNs: 110 * sec))
        #expect(secondStepDown?.fromRegime == .elevated)
        #expect(secondStepDown?.toRegime == .nominal)
        #expect(state.regime == .nominal)
        #expect(state.recoverySinceTimestampNs == nil)
        #expect(state.escalationCount == 1)
        #expect(state.recoveryCount == 2)
        #expect(state.transitionCount == 3)
    }

    @Test("Duration events, TieredKV and speculative budget adjustments, UMACacheCeilings scaling, and Codable round-trip remain consistent")
    func durationEventsAndIntegrationHelpers() throws {
        var state = AdaptiveKVSchedulerState(config: AdaptiveKVSchedulerConfig(stepDownCooldownNs: 10_000_000_000))
        _ = state.reduce(event: .thermal(.serious, at: .seconds(5)))
        #expect(state.regime == .elevated)
        let baseTiered = TieredKVConfig(chunkTokens: 512, l0CapacityBytes: 512 << 20, l1CapacityBytes: 2 << 30, l2CapacityBytes: 8 << 30)
        let elevatedTiered = state.directive.adjustedTieredKVConfig(baseTiered)
        #expect(elevatedTiered.chunkTokens == 256)
        #expect(elevatedTiered.l0CapacityBytes == 512 << 20)
        let baseSpec = DynamicTreeBudget(depth: 6, width: 4)
        let elevatedSpec = try #require(state.directive.adjustedSpeculativeBudget(baseSpec))
        #expect(elevatedSpec.depth == 3)
        #expect(elevatedSpec.width == 2)
        _ = state.reduce(event: .pressure(.critical, availableBytes: 1 << 30, at: .seconds(6)))
        #expect(state.regime == .critical)
        let criticalTiered = state.directive.adjustedTieredKVConfig(baseTiered)
        #expect(criticalTiered.chunkTokens == 128)
        #expect(criticalTiered.l0CapacityBytes == 256 << 20)
        #expect(state.directive.adjustedSpeculativeBudget(baseSpec) == nil)
        let ceilings = UMACacheCeilings(
            tieredKVConfig: baseTiered,
            promptCacheBudgetBytes: ByteCount(2 << 30),
            kvarnTileCap: 32,
            kvarnMaxTokens: 2048,
            kvarnTileTokens: 64,
            prefillChunkTokens: 512,
            maxContextTokens: 8192,
            kvPrecisionDescription: "fp16"
        )
        let adaptedCeilings = state.directive.effectiveCacheCeilings(from: ceilings)
        #expect(adaptedCeilings.prefillChunkTokens == 128)
        #expect(adaptedCeilings.promptCacheBudgetBytes.rawValue == (512 << 20))
        #expect(adaptedCeilings.kvPrecisionDescription == "l0_q8_kvarn_4b")
        let encoded = try JSONEncoder().encode(state.snapshot)
        let decoded = try JSONDecoder().decode(AdaptiveKVMetricsSnapshot.self, from: encoded)
        #expect(decoded == state.snapshot)
    }
}

@Suite("Adaptive KV scheduler actor: streams, observers, cancellation, and stress")
struct AdaptiveKVSchedulerActorTests {
    @Test("Injected thermal and memory streams drive regime transitions and notify all five runtime subsystems")
    func injectedStreamsDriveRegimeTransitionsAndAllSubsystemObservers() async {
        let clock = VirtualClockNs()
        let recorder = ObserverRecorder()
        let (thermalStream, thermalCont) = AsyncStream.makeStream(of: ThermalLevel.self)
        let (pressureStream, pressureCont) = AsyncStream.makeStream(of: MemoryPressure.self)
        let scheduler = AdaptiveKVScheduler(
            config: AdaptiveKVSchedulerConfig(baseSpeculativeDraftWidth: 4),
            nowNs: { clock.nowNs },
            thermalStream: thermalStream,
            pressureStream: pressureStream,
            observers: await recorder.makeObservers()
        )
        await scheduler.start()
        var directivesIterator = scheduler.directives.makeAsyncIterator()
        clock.advance(seconds: 1)
        thermalCont.yield(.fair)
        let first = await directivesIterator.next()
        #expect(first?.regime == .elevated)
        #expect(first?.kvarnCompressToL1Bits == 8)
        #expect(first?.prefillChunkFraction == 0.5)
        #expect(first?.speculativeDraftWidth == 2)
        clock.advance(seconds: 1)
        pressureCont.yield(.critical)
        let second = await directivesIterator.next()
        #expect(second?.regime == .critical)
        #expect(second?.kvarnCompressToL1Bits == 4)
        #expect(second?.prefillChunkFraction == 0.25)
        #expect(second?.evictColdToNVMeL2 == true)
        #expect(second?.cacheBlendEnabled == false)
        #expect(second?.speculativeDraftWidth == 0)
        #expect(second?.paceCommandSubmissions == true)
        thermalCont.finish()
        pressureCont.finish()
        await scheduler.waitUntilStopped()
        #expect(await scheduler.currentRegime == .critical)
        #expect(await recorder.tieredKV.map(\.regime) == [.elevated, .critical])
        #expect(await recorder.kvarn.map(\.regime) == [.elevated, .critical])
        #expect(await recorder.prefill.map(\.regime) == [.elevated, .critical])
        #expect(await recorder.cacheBlend.map(\.regime) == [.elevated, .critical])
        #expect(await recorder.speculative.map(\.regime) == [.elevated, .critical])
        #expect(await recorder.general.map(\.regime) == [.elevated, .critical])
    }

    @Test("Stopping the scheduler cancels stream monitoring, closes the directive stream, and ignores subsequent submissions")
    func stopCancelsMonitoringAndClosesDirectiveStream() async {
        let clock = VirtualClockNs()
        let (thermalStream, _) = AsyncStream.makeStream(of: ThermalLevel.self)
        let (pressureStream, pressureCont) = AsyncStream.makeStream(of: MemoryPressure.self)
        let scheduler = AdaptiveKVScheduler(
            nowNs: { clock.nowNs },
            thermalStream: thermalStream,
            pressureStream: pressureStream
        )
        await scheduler.start()
        #expect(await scheduler.running)
        var iterator = scheduler.directives.makeAsyncIterator()
        pressureCont.yield(.warning)
        let emitted = await iterator.next()
        #expect(emitted?.regime == .elevated)
        await scheduler.stop()
        await scheduler.waitUntilStopped()
        let isStopped = await scheduler.stopped
        let isRunning = await scheduler.running
        #expect(isStopped)
        #expect(!isRunning)
        #expect(await iterator.next() == nil)
        #expect(await scheduler.submit(thermal: .critical) == nil)
        #expect(await scheduler.currentRegime == .elevated)
    }

    @Test("Epoch guard drops stale observer callbacks when a newer pressure escalation supersedes an in-flight dispatch")
    func epochGuardDropsStaleObserverCallbacksOnReentrancy() async {
        let clock = VirtualClockNs()
        let (enteredStream, enteredContinuation) = AsyncStream.makeStream(of: Void.self)
        let pauseContinuation = Mutex<CheckedContinuation<Void, Never>?>(nil)
        let speculativeSeen = Mutex<[AdaptiveKVRegime]>([])
        let observers = AdaptiveKVSubsystemObservers(
            onTieredKV: { directive in
                guard directive.regime == .elevated else { return }
                await withCheckedContinuation { cont in
                    pauseContinuation.withLock { $0 = cont }
                    enteredContinuation.yield()
                }
            },
            onSpeculative: { directive in
                speculativeSeen.withLock { $0.append(directive.regime) }
            }
        )
        let scheduler = AdaptiveKVScheduler(nowNs: { clock.nowNs }, observers: observers)
        let firstTask = Task {
            clock.advance(seconds: 1)
            return await scheduler.submit(thermal: .serious)
        }
        var enteredIterator = enteredStream.makeAsyncIterator()
        _ = await enteredIterator.next()
        clock.advance(seconds: 1)
        await scheduler.submit(pressure: .critical)
        let paused = pauseContinuation.withLock { cont in
            let current = cont
            cont = nil
            return current
        }
        paused?.resume()
        _ = await firstTask.value
        #expect(await scheduler.currentRegime == .critical)
        #expect(speculativeSeen.withLock { $0 } == [.critical])
        #expect(await scheduler.observerTelemetry.staleSkips >= 1)
    }

    @Test("Connecting to MemoryCoordinator and polling a MemoryPressureSource emit expected adaptive directives")
    func memoryCoordinatorAndPollingIntegration() async {
        let clock = VirtualClockNs()
        let source = StubPressureSource(MemorySample(pressure: .normal, availableBytes: 8 << 30))
        let coordinator = MemoryCoordinator(source: source, now: { .zero }, sleep: { _ in })
        let linked = AdaptiveKVScheduler.connecting(coordinator: coordinator, nowNs: { clock.nowNs })
        await linked.start()
        var iterator = linked.directives.makeAsyncIterator()
        source.set(.warning, availableBytes: 2 << 30)
        _ = await coordinator.sample()
        let directive = await iterator.next()
        #expect(directive?.regime == .elevated)
        await linked.stop()
        await linked.waitUntilStopped()

        let polled = AdaptiveKVScheduler.system(nowNs: { clock.nowNs })
        source.set(.critical, availableBytes: 256 << 20)
        let record = await polled.poll(thermalSource: { .nominal }, pressureSource: source)
        #expect(record?.toRegime == .critical)
        #expect(await polled.snapshot.availableMemoryBytes == 256 << 20)
    }

    @Test("Sustained rapid sequence of 1200 thermal and memory transitions keeps history bounded and counters exact")
    func sustainedRapidTransitionStressWithBoundedHistory() async {
        let clock = VirtualClockNs()
        let maxHistory = 32
        let config = AdaptiveKVSchedulerConfig(stepDownCooldownNs: 5_000_000_000, maxHistoryCount: maxHistory)
        let scheduler = AdaptiveKVScheduler(config: config, nowNs: { clock.nowNs })
        for step in 0 ..< 1200 {
            clock.advance(seconds: 2)
            let phase = step % 4
            switch phase {
            case 0:
                await scheduler.submit(event: .sample(thermal: .fair, pressure: .normal, atNs: clock.nowNs))
            case 1:
                await scheduler.submit(event: .sample(thermal: .critical, pressure: .critical, atNs: clock.nowNs))
            case 2:
                await scheduler.submit(event: .sample(thermal: .nominal, pressure: .normal, atNs: clock.nowNs))
            default:
                clock.advance(seconds: 4)
                await scheduler.tick(atNs: clock.nowNs)
            }
        }
        let snap = await scheduler.snapshot
        #expect(snap.totalEventsProcessed == 1200)
        #expect(snap.recentTransitions.count == maxHistory)
        #expect(snap.escalationCount + snap.recoveryCount == snap.transitionCount)
        #expect(snap.epoch >= snap.transitionCount)
        #expect(snap.transitionCount > 300)
    }
}
