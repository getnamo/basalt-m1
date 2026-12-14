import Foundation

public enum AdaptiveKVRegime: Int, Sendable, Codable, Equatable, Comparable, CaseIterable {
    case nominal = 0
    case elevated = 1
    case critical = 2

    public static func < (lhs: Self, rhs: Self) -> Bool {
        lhs.rawValue < rhs.rawValue
    }

    public var label: String {
        switch self {
        case .nominal: "nominal"
        case .elevated: "elevated"
        case .critical: "critical"
        }
    }

    public var steppedDown: AdaptiveKVRegime? {
        AdaptiveKVRegime(rawValue: rawValue - 1)
    }

    public static func target(thermal: ThermalLevel, pressure: MemoryPressure) -> AdaptiveKVRegime {
        if thermal == .critical || pressure == .critical {
            return .critical
        }
        if thermal == .fair || thermal == .serious || pressure == .warning {
            return .elevated
        }
        return .nominal
    }
}

public struct AdaptiveKVSchedulerConfig: Sendable, Codable, Equatable {
    public static let defaultStepDownCooldownNs: UInt64 = 30_000_000_000
    public static let defaultBaseSpeculativeDraftWidth = 4
    public static let defaultMaxHistoryCount = 64

    public var stepDownCooldownNs: UInt64
    public var baseSpeculativeDraftWidth: Int
    public var nominalPrefillChunkFraction: Double
    public var elevatedPrefillChunkFraction: Double
    public var criticalPrefillChunkFraction: Double
    public var maxHistoryCount: Int
    public var elevatedL0Bits: Int = 16
    public var criticalL0Bits: Int = 8
    public var elevatedKVarNL1Bits: Int = 8
    public var criticalKVarNL1Bits: Int = 4

    public init(
        stepDownCooldownNs: UInt64 = Self.defaultStepDownCooldownNs,
        baseSpeculativeDraftWidth: Int = Self.defaultBaseSpeculativeDraftWidth,
        nominalPrefillChunkFraction: Double = 1.0,
        elevatedPrefillChunkFraction: Double = 0.5,
        criticalPrefillChunkFraction: Double = 0.25,
        maxHistoryCount: Int = Self.defaultMaxHistoryCount
    ) {
        self.stepDownCooldownNs = stepDownCooldownNs
        self.baseSpeculativeDraftWidth = max(0, baseSpeculativeDraftWidth)
        self.nominalPrefillChunkFraction = Self.clampFraction(nominalPrefillChunkFraction, fallback: 1.0)
        self.elevatedPrefillChunkFraction = Self.clampFraction(elevatedPrefillChunkFraction, fallback: 0.5)
        self.criticalPrefillChunkFraction = Self.clampFraction(criticalPrefillChunkFraction, fallback: 0.25)
        self.maxHistoryCount = max(0, maxHistoryCount)
    }

    public static func nanoseconds(from duration: Duration) -> UInt64 {
        let (seconds, attoseconds) = duration.components
        if seconds < 0 || (seconds == 0 && attoseconds <= 0) {
            return 0
        }
        let secNs = seconds.multipliedReportingOverflow(by: 1_000_000_000)
        if secNs.overflow {
            return UInt64.max
        }
        let subNs = attoseconds / 1_000_000_000
        let total = secNs.partialValue.addingReportingOverflow(subNs)
        if total.overflow || total.partialValue < 0 {
            return UInt64.max
        }
        return UInt64(total.partialValue)
    }

    private static func clampFraction(_ value: Double, fallback: Double) -> Double {
        value.isFinite ? min(1.0, max(0.05, value)) : fallback
    }
}

public struct AdaptiveKVLevers: Sendable, Codable, Equatable {
    public let regime: AdaptiveKVRegime
    public let kvL0Bits: Int
    public let kvarnCompressToL1Bits: Int?
    public let prefillChunkFraction: Double
    public let cacheBlendEnabled: Bool
    public let evictColdToNVMeL2: Bool
    public let speculativeDraftWidth: Int
    public let paceCommandSubmissions: Bool
    public let reason: String

    public var isSpeculativeSuspended: Bool {
        speculativeDraftWidth == 0
    }

    public static func forRegime(
        _ regime: AdaptiveKVRegime,
        config: AdaptiveKVSchedulerConfig = .init(),
        reason: String? = nil
    ) -> AdaptiveKVLevers {
        let baseWidth = max(0, config.baseSpeculativeDraftWidth)
        switch regime {
        case .nominal:
            return AdaptiveKVLevers(
                regime: .nominal,
                kvL0Bits: 16,
                kvarnCompressToL1Bits: nil,
                prefillChunkFraction: config.nominalPrefillChunkFraction,
                cacheBlendEnabled: true,
                evictColdToNVMeL2: false,
                speculativeDraftWidth: baseWidth,
                paceCommandSubmissions: false,
                reason: reason ?? "nominal"
            )
        case .elevated:
            let halvedWidth = baseWidth > 0 ? max(1, baseWidth / 2) : 0
            return AdaptiveKVLevers(
                regime: .elevated,
                kvL0Bits: config.elevatedL0Bits,
                kvarnCompressToL1Bits: config.elevatedKVarNL1Bits,
                prefillChunkFraction: config.elevatedPrefillChunkFraction,
                cacheBlendEnabled: true,
                evictColdToNVMeL2: false,
                speculativeDraftWidth: halvedWidth,
                paceCommandSubmissions: false,
                reason: reason ?? "elevated"
            )
        case .critical:
            return AdaptiveKVLevers(
                regime: .critical,
                kvL0Bits: config.criticalL0Bits,
                kvarnCompressToL1Bits: config.criticalKVarNL1Bits,
                prefillChunkFraction: config.criticalPrefillChunkFraction,
                cacheBlendEnabled: false,
                evictColdToNVMeL2: true,
                speculativeDraftWidth: 0,
                paceCommandSubmissions: true,
                reason: reason ?? "critical"
            )
        }
    }

    public func effectivePrefillChunkTokens(baseTokens: Int) -> Int {
        let base = max(1, baseTokens)
        return max(1, Int((Double(base) * prefillChunkFraction).rounded(.down)))
    }

    public func adjustedTieredKVConfig(_ base: TieredKVConfig) -> TieredKVConfig {
        var next = base
        next.chunkTokens = effectivePrefillChunkTokens(baseTokens: base.chunkTokens)
        if evictColdToNVMeL2 {
            next.l0CapacityBytes = max(1, base.l0CapacityBytes / 2)
            if let budget = base.unifiedMemoryBudgetBytes {
                next.unifiedMemoryBudgetBytes = max(next.l0CapacityBytes, budget / 2)
            }
        }
        return next
    }

    public func adjustedSpeculativeBudget(_ budget: DynamicTreeBudget) -> DynamicTreeBudget? {
        guard speculativeDraftWidth > 0 else { return nil }
        let nextDepth = regime == .nominal ? budget.depth : max(1, budget.depth / 2)
        return DynamicTreeBudget(depth: nextDepth, width: min(budget.width, speculativeDraftWidth))
    }
}

public typealias AdaptiveKVDirective = AdaptiveKVLevers

public struct AdaptiveKVSignal: Sendable, Codable, Equatable {
    public let thermalLevel: ThermalLevel
    public let memoryPressure: MemoryPressure
    public let availableMemoryBytes: Int64?
    public let timestampNs: UInt64

    public init(
        thermalLevel: ThermalLevel = .nominal,
        memoryPressure: MemoryPressure = .normal,
        availableMemoryBytes: Int64? = nil,
        timestampNs: UInt64 = 0
    ) {
        self.thermalLevel = thermalLevel
        self.memoryPressure = memoryPressure
        self.availableMemoryBytes = availableMemoryBytes
        self.timestampNs = timestampNs
    }
}

public struct AdaptiveKVTransitionRecord: Sendable, Codable, Equatable {
    public let epoch: UInt64
    public let fromRegime: AdaptiveKVRegime
    public let toRegime: AdaptiveKVRegime
    public let signal: AdaptiveKVSignal
    public let reason: String

    public var thermalLevel: ThermalLevel { signal.thermalLevel }
    public var memoryPressure: MemoryPressure { signal.memoryPressure }
    public var availableMemoryBytes: Int64? { signal.availableMemoryBytes }
    public var timestampNs: UInt64 { signal.timestampNs }
    public var isEscalation: Bool { toRegime > fromRegime }

    public init(
        epoch: UInt64,
        fromRegime: AdaptiveKVRegime,
        toRegime: AdaptiveKVRegime,
        signal: AdaptiveKVSignal,
        reason: String
    ) {
        self.epoch = epoch
        self.fromRegime = fromRegime
        self.toRegime = toRegime
        self.signal = signal
        self.reason = reason
    }
}

public enum AdaptiveKVEvent: Sendable, Codable, Equatable {
    case thermalChanged(ThermalLevel, atNs: UInt64)
    case memoryPressureChanged(MemoryPressure, availableBytes: Int64? = nil, atNs: UInt64)
    case sample(thermal: ThermalLevel, pressure: MemoryPressure, availableBytes: Int64? = nil, atNs: UInt64)
    case tick(atNs: UInt64)
    case updateBaseDraftWidth(Int, atNs: UInt64)

    public static func thermal(_ level: ThermalLevel, at duration: Duration) -> AdaptiveKVEvent {
        .thermalChanged(level, atNs: AdaptiveKVSchedulerConfig.nanoseconds(from: duration))
    }

    public static func pressure(
        _ pressure: MemoryPressure,
        availableBytes: Int64? = nil,
        at duration: Duration
    ) -> AdaptiveKVEvent {
        .memoryPressureChanged(
            pressure,
            availableBytes: availableBytes,
            atNs: AdaptiveKVSchedulerConfig.nanoseconds(from: duration)
        )
    }

    public static func tick(at duration: Duration) -> AdaptiveKVEvent {
        .tick(atNs: AdaptiveKVSchedulerConfig.nanoseconds(from: duration))
    }

    var timestampNs: UInt64 {
        switch self {
        case .thermalChanged(_, let atNs),
             .memoryPressureChanged(_, _, let atNs),
             .sample(_, _, _, let atNs),
             .tick(let atNs),
             .updateBaseDraftWidth(_, let atNs):
            atNs
        }
    }
}

public struct AdaptiveKVMetricsSnapshot: Sendable, Codable, Equatable {
    public let epoch: UInt64
    public let regime: AdaptiveKVRegime
    public let directive: AdaptiveKVDirective
    public let thermalLevel: ThermalLevel
    public let memoryPressure: MemoryPressure
    public let availableMemoryBytes: Int64?
    public let lastEventTimestampNs: UInt64
    public let recoverySinceTimestampNs: UInt64?
    public let totalEventsProcessed: UInt64
    public let transitionCount: UInt64
    public let escalationCount: UInt64
    public let recoveryCount: UInt64
    public let recentTransitions: [AdaptiveKVTransitionRecord]
}

public struct AdaptiveKVSchedulerState: Sendable, Codable, Equatable {
    public private(set) var config: AdaptiveKVSchedulerConfig
    public private(set) var epoch: UInt64
    public private(set) var regime: AdaptiveKVRegime
    public private(set) var directive: AdaptiveKVDirective
    public private(set) var thermalLevel: ThermalLevel
    public private(set) var memoryPressure: MemoryPressure
    public private(set) var availableMemoryBytes: Int64?
    public private(set) var lastEventTimestampNs: UInt64
    public private(set) var recoverySinceTimestampNs: UInt64?
    public private(set) var totalEventsProcessed: UInt64
    public private(set) var transitionCount: UInt64
    public private(set) var escalationCount: UInt64
    public private(set) var recoveryCount: UInt64
    public private(set) var recentTransitions: [AdaptiveKVTransitionRecord]

    public init(config: AdaptiveKVSchedulerConfig = .init(), initialTimestampNs: UInt64 = 0) {
        self.config = config
        self.epoch = 0
        self.regime = .nominal
        self.directive = AdaptiveKVLevers.forRegime(.nominal, config: config, reason: "initial nominal")
        self.thermalLevel = .nominal
        self.memoryPressure = .normal
        self.availableMemoryBytes = nil
        self.lastEventTimestampNs = initialTimestampNs
        self.recoverySinceTimestampNs = nil
        self.totalEventsProcessed = 0
        self.transitionCount = 0
        self.escalationCount = 0
        self.recoveryCount = 0
        self.recentTransitions = []
    }

    public var snapshot: AdaptiveKVMetricsSnapshot {
        AdaptiveKVMetricsSnapshot(
            epoch: epoch,
            regime: regime,
            directive: directive,
            thermalLevel: thermalLevel,
            memoryPressure: memoryPressure,
            availableMemoryBytes: availableMemoryBytes,
            lastEventTimestampNs: lastEventTimestampNs,
            recoverySinceTimestampNs: recoverySinceTimestampNs,
            totalEventsProcessed: totalEventsProcessed,
            transitionCount: transitionCount,
            escalationCount: escalationCount,
            recoveryCount: recoveryCount,
            recentTransitions: recentTransitions
        )
    }

    public static func reduce(_ state: Self, _ event: AdaptiveKVEvent) -> Self {
        var next = state
        _ = next.reduce(event: event)
        return next
    }

    @discardableResult
    public mutating func reduce(event: AdaptiveKVEvent) -> AdaptiveKVTransitionRecord? {
        let timestampNs = max(lastEventTimestampNs, event.timestampNs)
        lastEventTimestampNs = timestampNs
        totalEventsProcessed &+= 1
        applySignal(from: event)
        let target = AdaptiveKVRegime.target(thermal: thermalLevel, pressure: memoryPressure)
        if target > regime {
            return applyTransition(to: target, atNs: timestampNs, isEscalation: true)
        }
        if target == regime {
            recoverySinceTimestampNs = nil
            return nil
        }
        return evaluateStepDown(target: target, atNs: timestampNs)
    }

    private mutating func applySignal(from event: AdaptiveKVEvent) {
        switch event {
        case .thermalChanged(let level, _):
            thermalLevel = level
        case .memoryPressureChanged(let pressure, let available, _):
            memoryPressure = pressure
            if let available { availableMemoryBytes = available }
        case .sample(let level, let pressure, let available, _):
            thermalLevel = level
            memoryPressure = pressure
            if let available { availableMemoryBytes = available }
        case .tick:
            break
        case .updateBaseDraftWidth(let width, _):
            config.baseSpeculativeDraftWidth = max(0, width)
            let updated = AdaptiveKVLevers.forRegime(regime, config: config, reason: directive.reason)
            if updated != directive {
                directive = updated
                epoch &+= 1
            }
        }
    }

    private mutating func evaluateStepDown(
        target: AdaptiveKVRegime,
        atNs timestampNs: UInt64
    ) -> AdaptiveKVTransitionRecord? {
        let since: UInt64
        if let existing = recoverySinceTimestampNs {
            since = existing
        } else {
            recoverySinceTimestampNs = timestampNs
            if config.stepDownCooldownNs > 0 {
                return nil
            }
            since = timestampNs
        }
        let elapsed = timestampNs >= since ? timestampNs - since : 0
        guard elapsed >= config.stepDownCooldownNs, let nextRegime = regime.steppedDown else {
            return nil
        }
        let record = applyTransition(to: nextRegime, atNs: timestampNs, isEscalation: false)
        recoverySinceTimestampNs = nextRegime > target ? timestampNs : nil
        return record
    }

    private mutating func applyTransition(
        to nextRegime: AdaptiveKVRegime,
        atNs timestampNs: UInt64,
        isEscalation: Bool
    ) -> AdaptiveKVTransitionRecord {
        let previous = regime
        regime = nextRegime
        epoch &+= 1
        transitionCount &+= 1
        if isEscalation {
            recoverySinceTimestampNs = nil
            escalationCount &+= 1
        } else {
            recoveryCount &+= 1
        }
        let verb = isEscalation ? "escalated" : "recovered"
        let reason = "\(verb) thermal=\(thermalLevel.rawValue) pressure=\(memoryPressure.rawValue) -> \(nextRegime.label)"
        directive = AdaptiveKVLevers.forRegime(nextRegime, config: config, reason: reason)
        let signal = AdaptiveKVSignal(
            thermalLevel: thermalLevel,
            memoryPressure: memoryPressure,
            availableMemoryBytes: availableMemoryBytes,
            timestampNs: timestampNs
        )
        let record = AdaptiveKVTransitionRecord(
            epoch: epoch,
            fromRegime: previous,
            toRegime: nextRegime,
            signal: signal,
            reason: reason
        )
        appendHistory(record)
        return record
    }

    private mutating func appendHistory(_ record: AdaptiveKVTransitionRecord) {
        guard config.maxHistoryCount > 0 else {
            recentTransitions.removeAll(keepingCapacity: false)
            return
        }
        recentTransitions.append(record)
        if recentTransitions.count > config.maxHistoryCount {
            recentTransitions.removeFirst(recentTransitions.count - config.maxHistoryCount)
        }
    }
}
