import BasaltCore
import Foundation

public struct AdaptiveKVSubsystemObservers: Sendable {
    public var onTieredKV: (@Sendable (AdaptiveKVDirective) async -> Void)?
    public var onKVarN: (@Sendable (AdaptiveKVDirective) async -> Void)?
    public var onPrefill: (@Sendable (AdaptiveKVDirective) async -> Void)?
    public var onCacheBlend: (@Sendable (AdaptiveKVDirective) async -> Void)?
    public var onSpeculative: (@Sendable (AdaptiveKVDirective) async -> Void)?
    public var onDirective: (@Sendable (AdaptiveKVDirective) async -> Void)?

    public init(
        onTieredKV: (@Sendable (AdaptiveKVDirective) async -> Void)? = nil,
        onKVarN: (@Sendable (AdaptiveKVDirective) async -> Void)? = nil,
        onPrefill: (@Sendable (AdaptiveKVDirective) async -> Void)? = nil,
        onCacheBlend: (@Sendable (AdaptiveKVDirective) async -> Void)? = nil,
        onSpeculative: (@Sendable (AdaptiveKVDirective) async -> Void)? = nil,
        onDirective: (@Sendable (AdaptiveKVDirective) async -> Void)? = nil
    ) {
        self.onTieredKV = onTieredKV
        self.onKVarN = onKVarN
        self.onPrefill = onPrefill
        self.onCacheBlend = onCacheBlend
        self.onSpeculative = onSpeculative
        self.onDirective = onDirective
    }

    var callbacks: [@Sendable (AdaptiveKVDirective) async -> Void] {
        [onTieredKV, onKVarN, onPrefill, onCacheBlend, onSpeculative, onDirective].compactMap { $0 }
    }
}

public struct AdaptiveKVObserverTelemetry: Sendable, Codable, Equatable {
    public let dispatches: UInt64
    public let staleSkips: UInt64

    public init(dispatches: UInt64 = 0, staleSkips: UInt64 = 0) {
        self.dispatches = dispatches
        self.staleSkips = staleSkips
    }
}

public actor AdaptiveKVScheduler {
    private enum PressureInput: Sendable {
        case direct(AsyncStream<MemoryPressure>)
        case coordinator(AsyncStream<MemoryState>)
    }

    public nonisolated let directives: AsyncStream<AdaptiveKVDirective>
    private let directivesContinuation: AsyncStream<AdaptiveKVDirective>.Continuation
    private let nowNs: @Sendable () -> UInt64
    private let thermalStream: AsyncStream<ThermalLevel>?
    private let pressureInput: PressureInput?
    private var state: AdaptiveKVSchedulerState
    private var subsystemObservers: AdaptiveKVSubsystemObservers
    private var registeredObservers: [(id: UUID, handler: @Sendable (AdaptiveKVDirective) async -> Void)]
    private var monitorTask: Task<Void, Never>?
    private var isStopped: Bool
    private var observerDispatchCount: UInt64
    private var staleObserverSkips: UInt64

    public init(
        config: AdaptiveKVSchedulerConfig = .init(),
        nowNs: @escaping @Sendable () -> UInt64 = AdaptiveKVScheduler.monotonicClockNs(),
        thermalStream: AsyncStream<ThermalLevel>,
        pressureStream: AsyncStream<MemoryPressure>,
        observers: AdaptiveKVSubsystemObservers = .init()
    ) {
        let (stream, continuation) = Self.makeDirectiveStream(maxHistory: config.maxHistoryCount)
        self.directives = stream
        self.directivesContinuation = continuation
        self.nowNs = nowNs
        self.thermalStream = thermalStream
        self.pressureInput = .direct(pressureStream)
        self.state = AdaptiveKVSchedulerState(config: config, initialTimestampNs: nowNs())
        self.subsystemObservers = observers
        self.registeredObservers = []
        self.monitorTask = nil
        self.isStopped = false
        self.observerDispatchCount = 0
        self.staleObserverSkips = 0
    }

    public init(
        config: AdaptiveKVSchedulerConfig = .init(),
        nowNs: @escaping @Sendable () -> UInt64 = AdaptiveKVScheduler.monotonicClockNs(),
        observers: AdaptiveKVSubsystemObservers = .init()
    ) {
        let (stream, continuation) = Self.makeDirectiveStream(maxHistory: config.maxHistoryCount)
        self.directives = stream
        self.directivesContinuation = continuation
        self.nowNs = nowNs
        self.thermalStream = nil
        self.pressureInput = nil
        self.state = AdaptiveKVSchedulerState(config: config, initialTimestampNs: nowNs())
        self.subsystemObservers = observers
        self.registeredObservers = []
        self.monitorTask = nil
        self.isStopped = false
        self.observerDispatchCount = 0
        self.staleObserverSkips = 0
    }

    private init(
        config: AdaptiveKVSchedulerConfig,
        nowNs: @escaping @Sendable () -> UInt64,
        thermalStream: AsyncStream<ThermalLevel>?,
        pressureInput: PressureInput,
        observers: AdaptiveKVSubsystemObservers
    ) {
        let (stream, continuation) = Self.makeDirectiveStream(maxHistory: config.maxHistoryCount)
        self.directives = stream
        self.directivesContinuation = continuation
        self.nowNs = nowNs
        self.thermalStream = thermalStream
        self.pressureInput = pressureInput
        self.state = AdaptiveKVSchedulerState(config: config, initialTimestampNs: nowNs())
        self.subsystemObservers = observers
        self.registeredObservers = []
        self.monitorTask = nil
        self.isStopped = false
        self.observerDispatchCount = 0
        self.staleObserverSkips = 0
    }

    public func start() {
        guard !isStopped, monitorTask == nil else { return }
        guard thermalStream != nil || pressureInput != nil else { return }
        monitorTask = Task {
            await self.consumeStreams()
        }
    }

    public func run() async {
        start()
        await waitUntilStopped()
    }

    public func stop() {
        guard !isStopped else { return }
        isStopped = true
        monitorTask?.cancel()
        monitorTask = nil
        directivesContinuation.finish()
        registeredObservers.removeAll()
    }

    public func waitUntilStopped() async {
        if let task = monitorTask {
            await task.value
        }
    }
}

extension AdaptiveKVScheduler {
    public static func monotonicClockNs() -> @Sendable () -> UInt64 {
        let origin = ContinuousClock.now
        return {
            AdaptiveKVSchedulerConfig.nanoseconds(from: ContinuousClock.now - origin)
        }
    }

    public static func connecting(
        coordinator: MemoryCoordinator,
        config: AdaptiveKVSchedulerConfig = .init(),
        nowNs: @escaping @Sendable () -> UInt64 = AdaptiveKVScheduler.monotonicClockNs(),
        thermalStream: AsyncStream<ThermalLevel>? = nil,
        observers: AdaptiveKVSubsystemObservers = .init()
    ) -> AdaptiveKVScheduler {
        AdaptiveKVScheduler(
            config: config,
            nowNs: nowNs,
            thermalStream: thermalStream,
            pressureInput: .coordinator(coordinator.changes),
            observers: observers
        )
    }

    public static func system(
        config: AdaptiveKVSchedulerConfig = .init(),
        nowNs: @escaping @Sendable () -> UInt64 = AdaptiveKVScheduler.monotonicClockNs(),
        observers: AdaptiveKVSubsystemObservers = .init()
    ) -> AdaptiveKVScheduler {
        AdaptiveKVScheduler(config: config, nowNs: nowNs, observers: observers)
    }

    public var currentRegime: AdaptiveKVRegime { state.regime }
    public var currentDirective: AdaptiveKVDirective { state.directive }
    public var currentEpoch: UInt64 { state.epoch }
    public var snapshot: AdaptiveKVMetricsSnapshot { state.snapshot }
    public var transitionHistory: [AdaptiveKVTransitionRecord] { state.recentTransitions }
    public var running: Bool { monitorTask != nil && !isStopped }
    public var stopped: Bool { isStopped }
    public var observerTelemetry: AdaptiveKVObserverTelemetry {
        AdaptiveKVObserverTelemetry(dispatches: observerDispatchCount, staleSkips: staleObserverSkips)
    }

    public func setSubsystemObservers(_ observers: AdaptiveKVSubsystemObservers) {
        guard !isStopped else { return }
        subsystemObservers = observers
    }

    @discardableResult
    public func addObserver(_ handler: @escaping @Sendable (AdaptiveKVDirective) async -> Void) -> UUID {
        let id = UUID()
        guard !isStopped else { return id }
        registeredObservers.append((id: id, handler: handler))
        return id
    }

    public func removeObserver(_ id: UUID) {
        registeredObservers.removeAll { $0.id == id }
    }
}

extension AdaptiveKVScheduler {
    @discardableResult
    public func submit(thermal: ThermalLevel, atNs: UInt64? = nil) async -> AdaptiveKVTransitionRecord? {
        await submit(event: .thermalChanged(thermal, atNs: atNs ?? nowNs()))
    }

    @discardableResult
    public func submit(
        pressure: MemoryPressure,
        availableBytes: Int64? = nil,
        atNs: UInt64? = nil
    ) async -> AdaptiveKVTransitionRecord? {
        await submit(event: .memoryPressureChanged(pressure, availableBytes: availableBytes, atNs: atNs ?? nowNs()))
    }

    @discardableResult
    public func tick(atNs: UInt64? = nil) async -> AdaptiveKVTransitionRecord? {
        await submit(event: .tick(atNs: atNs ?? nowNs()))
    }

    @discardableResult
    public func poll(
        thermalSource: @Sendable () -> ThermalLevel = ThermalLevel.current,
        pressureSource: some MemoryPressureSource = SystemMemoryPressure()
    ) async -> AdaptiveKVTransitionRecord? {
        let sample = pressureSource.sample()
        return await submit(
            event: .sample(
                thermal: thermalSource(),
                pressure: sample.pressure,
                availableBytes: sample.availableBytes,
                atNs: nowNs()
            )
        )
    }

    @discardableResult
    public func submit(event: AdaptiveKVEvent) async -> AdaptiveKVTransitionRecord? {
        guard !isStopped else { return nil }
        let previousEpoch = state.epoch
        let transition = state.reduce(event: event)
        guard state.epoch != previousEpoch else { return transition }
        let dispatchEpoch = state.epoch
        let directive = state.directive
        directivesContinuation.yield(directive)
        await notifyObservers(directive: directive, expectedEpoch: dispatchEpoch)
        return transition
    }
}

extension AdaptiveKVScheduler {
    private func notifyObservers(directive: AdaptiveKVDirective, expectedEpoch: UInt64) async {
        guard !isStopped, !Task.isCancelled, state.epoch == expectedEpoch else {
            staleObserverSkips &+= 1
            return
        }
        let callbacks = collectObserverCallbacks()
        for callback in callbacks {
            guard !isStopped, !Task.isCancelled, state.epoch == expectedEpoch else {
                staleObserverSkips &+= 1
                return
            }
            await callback(directive)
            guard !isStopped, !Task.isCancelled, state.epoch == expectedEpoch else {
                staleObserverSkips &+= 1
                return
            }
            observerDispatchCount &+= 1
        }
    }

    private func collectObserverCallbacks() -> [@Sendable (AdaptiveKVDirective) async -> Void] {
        subsystemObservers.callbacks + registeredObservers.map(\.handler)
    }

    private func consumeStreams() async {
        let thermal = thermalStream
        let pressure = pressureInput
        await withTaskGroup(of: Void.self) { group in
            if let thermal {
                group.addTask { [weak self] in
                    for await level in thermal {
                        guard !Task.isCancelled, let self else { break }
                        await self.submit(thermal: level)
                    }
                }
            }
            if let pressure {
                Self.addPressureTask(to: &group, input: pressure, scheduler: self)
            }
            await group.waitForAll()
        }
        monitorTask = nil
    }

    private static func addPressureTask(
        to group: inout TaskGroup<Void>,
        input: PressureInput,
        scheduler: AdaptiveKVScheduler
    ) {
        switch input {
        case .direct(let stream):
            group.addTask { [weak scheduler] in
                for await level in stream {
                    guard !Task.isCancelled, let scheduler else { break }
                    await scheduler.submit(pressure: level)
                }
            }
        case .coordinator(let stream):
            group.addTask { [weak scheduler] in
                for await memoryState in stream {
                    guard !Task.isCancelled, let scheduler else { break }
                    await scheduler.submit(
                        pressure: memoryState.sample.pressure,
                        availableBytes: memoryState.sample.availableBytes
                    )
                }
            }
        }
    }

    private static func makeDirectiveStream(
        maxHistory: Int
    ) -> (AsyncStream<AdaptiveKVDirective>, AsyncStream<AdaptiveKVDirective>.Continuation) {
        AsyncStream.makeStream(bufferingPolicy: .bufferingNewest(max(16, maxHistory)))
    }
}

extension AdaptiveKVLevers {
    public func effectiveCacheCeilings(from base: UMACacheCeilings) -> UMACacheCeilings {
        let adjustedConfig = adjustedTieredKVConfig(base.tieredKVConfig)
        let scaledChunk = effectivePrefillChunkTokens(baseTokens: base.prefillChunkTokens)
        let budgetShare: Double
        switch regime {
        case .nominal: budgetShare = 1.0
        case .elevated: budgetShare = 0.5
        case .critical: budgetShare = 0.25
        }
        let scaledBudget = ByteCount(max(0, Int64(Double(max(0, base.promptCacheBudgetBytes.rawValue)) * budgetShare)))
        let precisionLabel: String
        if let kvarnBits = kvarnCompressToL1Bits {
            precisionLabel = "l0_q\(kvL0Bits)_kvarn_\(kvarnBits)b"
        } else {
            precisionLabel = base.kvPrecisionDescription
        }
        return UMACacheCeilings(
            tieredKVConfig: adjustedConfig,
            promptCacheBudgetBytes: scaledBudget,
            kvarnTileCap: base.kvarnTileCap,
            kvarnMaxTokens: base.kvarnMaxTokens,
            kvarnTileTokens: base.kvarnTileTokens,
            prefillChunkTokens: scaledChunk,
            maxContextTokens: base.maxContextTokens,
            kvPrecisionDescription: precisionLabel
        )
    }
}
