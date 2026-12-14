import Foundation

public struct ExpertCacheBudgetInput: Sendable, Equatable, Codable {
    public var host: ExpertArenaHost
    public var workload: ExpertArenaWorkload
    public var explicitCacheBytes: ByteCount?
    public var minimumFloorBytes: ByteCount

    public init(
        host: ExpertArenaHost,
        workload: ExpertArenaWorkload,
        explicitCacheBytes: ByteCount? = nil,
        minimumFloorBytes: ByteCount = ExpertCacheBudget.defaultMinimumFloorBytes
    ) {
        self.host = host
        self.workload = workload
        self.explicitCacheBytes = explicitCacheBytes
        self.minimumFloorBytes = minimumFloorBytes
    }
}

public struct ExpertCacheBudgetPlan: Sendable, Equatable, Codable {
    public enum Source: String, Sendable, Equatable, Codable {
        case deterministicArena = "deterministic_arena"
        case residentShareCap = "resident_share_cap"
        case tightHeadroomFallback = "tight_headroom_fallback"
        case lowMemoryGuard = "low_memory_guard"
        case explicitOverride = "explicit_override"
    }

    public struct Hardware: Sendable, Equatable, Codable {
        public let totalRAMBytes: ByteCount
        public let metalWorkingSetBytes: ByteCount
        public let macOSReserveBytes: ByteCount
        public let workingSetCapBytes: ByteCount
        public let observedAvailableMemoryBytes: ByteCount?

        public init(
            totalRAMBytes: ByteCount,
            metalWorkingSetBytes: ByteCount,
            macOSReserveBytes: ByteCount,
            workingSetCapBytes: ByteCount,
            observedAvailableMemoryBytes: ByteCount? = nil
        ) {
            self.totalRAMBytes = totalRAMBytes
            self.metalWorkingSetBytes = metalWorkingSetBytes
            self.macOSReserveBytes = macOSReserveBytes
            self.workingSetCapBytes = workingSetCapBytes
            self.observedAvailableMemoryBytes = observedAvailableMemoryBytes
        }

        enum CodingKeys: String, CodingKey {
            case totalRAMBytes = "total_ram_bytes"
            case metalWorkingSetBytes = "metal_working_set_bytes"
            case macOSReserveBytes = "macos_reserve_bytes"
            case workingSetCapBytes = "working_set_cap_bytes"
            case observedAvailableMemoryBytes = "observed_available_memory_bytes"
        }
    }

    public struct Footprint: Sendable, Equatable, Codable {
        public let denseWeightsBytes: ByteCount
        public let kvCacheBytes: ByteCount
        public let scratchOverheadBytes: ByteCount
        public let ngramRowCacheBytes: ByteCount
        public let expertBytesTotal: ByteCount
        public let fixedFootprintBytes: ByteCount

        public init(
            denseWeightsBytes: ByteCount,
            kvCacheBytes: ByteCount,
            scratchOverheadBytes: ByteCount,
            ngramRowCacheBytes: ByteCount,
            expertBytesTotal: ByteCount,
            fixedFootprintBytes: ByteCount
        ) {
            self.denseWeightsBytes = denseWeightsBytes
            self.kvCacheBytes = kvCacheBytes
            self.scratchOverheadBytes = scratchOverheadBytes
            self.ngramRowCacheBytes = ngramRowCacheBytes
            self.expertBytesTotal = expertBytesTotal
            self.fixedFootprintBytes = fixedFootprintBytes
        }

        enum CodingKeys: String, CodingKey {
            case denseWeightsBytes = "dense_weights_bytes"
            case kvCacheBytes = "kv_cache_bytes"
            case scratchOverheadBytes = "scratch_overhead_bytes"
            case ngramRowCacheBytes = "ngram_row_cache_bytes"
            case expertBytesTotal = "expert_bytes_total"
            case fixedFootprintBytes = "fixed_footprint_bytes"
        }
    }

    public struct Flags: Sendable, Equatable, Codable {
        public let usedExplicitOverride: Bool
        public let overrideWasClamped: Bool
        public let lowMemoryGuardApplied: Bool
        public let fitsBudget: Bool

        public init(
            usedExplicitOverride: Bool,
            overrideWasClamped: Bool,
            lowMemoryGuardApplied: Bool,
            fitsBudget: Bool
        ) {
            self.usedExplicitOverride = usedExplicitOverride
            self.overrideWasClamped = overrideWasClamped
            self.lowMemoryGuardApplied = lowMemoryGuardApplied
            self.fitsBudget = fitsBudget
        }

        enum CodingKeys: String, CodingKey {
            case usedExplicitOverride = "used_explicit_override"
            case overrideWasClamped = "override_was_clamped"
            case lowMemoryGuardApplied = "low_memory_guard_applied"
            case fitsBudget = "fits_budget"
        }
    }

    public let mode: ExpertArenaPlan.Mode
    public let source: Source
    public let cacheBytes: ByteCount
    public let hardware: Hardware
    public let footprint: Footprint
    public let flags: Flags

    public init(
        mode: ExpertArenaPlan.Mode,
        source: Source,
        cacheBytes: ByteCount,
        hardware: Hardware,
        footprint: Footprint,
        flags: Flags
    ) {
        self.mode = mode
        self.source = source
        self.cacheBytes = cacheBytes
        self.hardware = hardware
        self.footprint = footprint
        self.flags = flags
    }

    enum CodingKeys: String, CodingKey {
        case mode, source, hardware, footprint, flags
        case cacheBytes = "cache_bytes"
    }
}

extension ExpertCacheBudgetPlan {
    public var totalRAMBytes: ByteCount { hardware.totalRAMBytes }
    public var metalWorkingSetBytes: ByteCount { hardware.metalWorkingSetBytes }
    public var macOSReserveBytes: ByteCount { hardware.macOSReserveBytes }
    public var workingSetCapBytes: ByteCount { hardware.workingSetCapBytes }
    public var observedAvailableMemoryBytes: ByteCount? { hardware.observedAvailableMemoryBytes }
    public var fixedFootprintBytes: ByteCount { footprint.fixedFootprintBytes }
    public var usedExplicitOverride: Bool { flags.usedExplicitOverride }
    public var overrideWasClamped: Bool { flags.overrideWasClamped }
    public var lowMemoryGuardApplied: Bool { flags.lowMemoryGuardApplied }
    public var fitsBudget: Bool { flags.fitsBudget }

    public var headroomBytes: ByteCount {
        hardware.workingSetCapBytes > footprint.fixedFootprintBytes
            ? hardware.workingSetCapBytes - footprint.fixedFootprintBytes
            : .zero
    }

    public var projectedFootprintBytes: ByteCount {
        let (sum, overflow) = footprint.fixedFootprintBytes.rawValue.addingReportingOverflow(cacheBytes.rawValue)
        return overflow ? ByteCount(Int64.max) : ByteCount(max(0, sum))
    }

    public var reclamationExpectedBytes: ByteCount {
        guard let observed = hardware.observedAvailableMemoryBytes else { return .zero }
        let clamped = max(.zero, observed)
        return projectedFootprintBytes > clamped ? projectedFootprintBytes - clamped : .zero
    }

    public var summary: String {
        "cache \(formatRAMBytes(cacheBytes.rawValue)) [\(source.rawValue)] = cap \(formatRAMBytes(workingSetCapBytes.rawValue)) - fixed \(formatRAMBytes(fixedFootprintBytes.rawValue)) (dense \(formatRAMBytes(footprint.denseWeightsBytes.rawValue)) + KV \(formatRAMBytes(footprint.kvCacheBytes.rawValue)) + scratch \(formatRAMBytes(footprint.scratchOverheadBytes.rawValue))), total RAM \(formatRAMBytes(totalRAMBytes.rawValue)), OS reserve \(formatRAMBytes(macOSReserveBytes.rawValue))"
    }
}

public enum ExpertCacheBudget {
    public static let defaultMinimumFloorBytes = ByteCount(256 << 20)

    public static func deterministicHost(from host: ExpertArenaHost) -> ExpertArenaHost {
        let total = max(.zero, host.totalRAMBytes)
        return ExpertArenaHost(
            totalRAMBytes: total,
            availableMemoryBytes: total,
            metalWorkingSetBytes: max(.zero, host.metalWorkingSetBytes)
        )
    }

    public static func plan(_ input: ExpertCacheBudgetInput) -> ExpertCacheBudgetPlan {
        let deterministic = deterministicHost(from: input.host)
        let workload = sanitizeWorkload(input.workload)
        let base = ExpertArenaPlanner.plan(ExpertArenaInput(host: deterministic, workload: workload))
        let footprint = ExpertCacheBudgetPlan.Footprint(
            denseWeightsBytes: workload.denseWeightsBytes,
            kvCacheBytes: workload.kvCacheBytes,
            scratchOverheadBytes: workload.scratchOverheadBytes,
            ngramRowCacheBytes: workload.ngramRowCacheBytes,
            expertBytesTotal: workload.expertBytesTotal,
            fixedFootprintBytes: base.fixedFootprintBytes
        )
        let observed = max(.zero, input.host.availableMemoryBytes)
        if let explicit = input.explicitCacheBytes {
            return planExplicit(
                explicit: explicit,
                deterministic: deterministic,
                observedAvailable: observed,
                base: base,
                footprint: footprint
            )
        }
        return planAutomatic(
            deterministic: deterministic,
            observedAvailable: observed,
            minimumFloor: max(.zero, input.minimumFloorBytes),
            base: base,
            footprint: footprint
        )
    }

    public static func planForCurrentHost(
        workload: ExpertArenaWorkload,
        explicitCacheBytes: ByteCount? = nil,
        minimumFloorBytes: ByteCount = defaultMinimumFloorBytes
    ) -> ExpertCacheBudgetPlan {
        plan(ExpertCacheBudgetInput(
            host: .current(),
            workload: workload,
            explicitCacheBytes: explicitCacheBytes,
            minimumFloorBytes: minimumFloorBytes
        ))
    }

    private static func planExplicit(
        explicit: ByteCount,
        deterministic: ExpertArenaHost,
        observedAvailable: ByteCount,
        base: ExpertArenaPlan,
        footprint: ExpertCacheBudgetPlan.Footprint
    ) -> ExpertCacheBudgetPlan {
        let ramMinusOS = clampedSubtract(deterministic.totalRAMBytes, base.macOSReserveBytes)
        let metalCap = deterministic.metalWorkingSetBytes > .zero ? deterministic.metalWorkingSetBytes : ramMinusOS
        let hardwareCeiling = min(ramMinusOS, metalCap)
        let experts = footprint.expertBytesTotal
        let ceiling = experts > .zero ? min(hardwareCeiling, experts) : hardwareCeiling
        let requested = max(.zero, explicit)
        let cache = min(requested, ceiling)
        let clamped = explicit < .zero || requested > ceiling
        let mode: ExpertArenaPlan.Mode = (experts == .zero || cache >= experts) ? .resident : .streaming
        let workingSetCap = resolvedWorkingSetCap(mode: mode, deterministic: deterministic, base: base, footprint: footprint, cache: cache)
        let projected = saturatingAdd(footprint.fixedFootprintBytes, cache)
        let hardware = ExpertCacheBudgetPlan.Hardware(
            totalRAMBytes: deterministic.totalRAMBytes,
            metalWorkingSetBytes: deterministic.metalWorkingSetBytes,
            macOSReserveBytes: base.macOSReserveBytes,
            workingSetCapBytes: workingSetCap,
            observedAvailableMemoryBytes: observedAvailable
        )
        let flags = ExpertCacheBudgetPlan.Flags(
            usedExplicitOverride: true,
            overrideWasClamped: clamped,
            lowMemoryGuardApplied: hardwareCeiling == .zero,
            fitsBudget: workingSetCap > .zero && projected <= workingSetCap
        )
        return ExpertCacheBudgetPlan(
            mode: mode,
            source: .explicitOverride,
            cacheBytes: cache,
            hardware: hardware,
            footprint: footprint,
            flags: flags
        )
    }

    private static func planAutomatic(
        deterministic: ExpertArenaHost,
        observedAvailable: ByteCount,
        minimumFloor: ByteCount,
        base: ExpertArenaPlan,
        footprint: ExpertCacheBudgetPlan.Footprint
    ) -> ExpertCacheBudgetPlan {
        let share = shareBytes(for: footprint.expertBytesTotal)
        let headroom = clampedSubtract(base.workingSetCapBytes, footprint.fixedFootprintBytes)
        let resolution = resolveAutomaticCache(
            mode: base.mode,
            baseArena: base.arenaBytes,
            share: share,
            headroom: headroom,
            experts: footprint.expertBytesTotal,
            minimumFloor: minimumFloor
        )
        let projected = saturatingAdd(footprint.fixedFootprintBytes, resolution.cache)
        let fits = base.workingSetCapBytes > .zero && projected <= base.workingSetCapBytes && resolution.source != .lowMemoryGuard
        let hardware = ExpertCacheBudgetPlan.Hardware(
            totalRAMBytes: deterministic.totalRAMBytes,
            metalWorkingSetBytes: deterministic.metalWorkingSetBytes,
            macOSReserveBytes: base.macOSReserveBytes,
            workingSetCapBytes: base.workingSetCapBytes,
            observedAvailableMemoryBytes: observedAvailable
        )
        let flags = ExpertCacheBudgetPlan.Flags(
            usedExplicitOverride: false,
            overrideWasClamped: false,
            lowMemoryGuardApplied: resolution.lowMemoryGuard,
            fitsBudget: fits
        )
        return ExpertCacheBudgetPlan(
            mode: base.mode,
            source: resolution.source,
            cacheBytes: resolution.cache,
            hardware: hardware,
            footprint: footprint,
            flags: flags
        )
    }

    private static func resolveAutomaticCache(
        mode: ExpertArenaPlan.Mode,
        baseArena: ByteCount,
        share: ByteCount,
        headroom: ByteCount,
        experts: ByteCount,
        minimumFloor: ByteCount
    ) -> (cache: ByteCount, source: ExpertCacheBudgetPlan.Source, lowMemoryGuard: Bool) {
        if mode == .resident {
            return (min(share, baseArena), .residentShareCap, false)
        }
        if baseArena > .zero {
            return (baseArena, .deterministicArena, false)
        }
        if headroom == .zero || (experts > headroom && headroom < minimumFloor) {
            return (.zero, .lowMemoryGuard, true)
        }
        return (min(share, min(headroom, experts)), .tightHeadroomFallback, true)
    }

    private static func resolvedWorkingSetCap(
        mode: ExpertArenaPlan.Mode,
        deterministic: ExpertArenaHost,
        base: ExpertArenaPlan,
        footprint: ExpertCacheBudgetPlan.Footprint,
        cache: ByteCount
    ) -> ByteCount {
        guard mode != base.mode else { return base.workingSetCapBytes }
        let workload = ExpertArenaWorkload(
            denseWeightsBytes: footprint.denseWeightsBytes,
            kvCacheBytes: footprint.kvCacheBytes,
            scratchOverheadBytes: footprint.scratchOverheadBytes,
            expertBytesTotal: footprint.expertBytesTotal,
            ngramRowCacheBytes: footprint.ngramRowCacheBytes
        )
        let overrideGB = Double(max(Int64(1), cache.rawValue)) / Double(ExpertArenaPlanner.gib)
        return ExpertArenaPlanner.plan(
            ExpertArenaInput(host: deterministic, workload: workload, explicitOverrideGB: overrideGB)
        ).workingSetCapBytes
    }

    private static func sanitizeWorkload(_ workload: ExpertArenaWorkload) -> ExpertArenaWorkload {
        ExpertArenaWorkload(
            denseWeightsBytes: max(.zero, workload.denseWeightsBytes),
            kvCacheBytes: max(.zero, workload.kvCacheBytes),
            scratchOverheadBytes: max(.zero, workload.scratchOverheadBytes),
            expertBytesTotal: max(.zero, workload.expertBytesTotal),
            ngramRowCacheBytes: max(.zero, workload.ngramRowCacheBytes)
        )
    }

    private static func shareBytes(for experts: ByteCount) -> ByteCount {
        ByteCount(Int64(Double(max(.zero, experts).rawValue) * ExpertStreamingFootprint.expertCacheShare))
    }

    private static func clampedSubtract(_ lhs: ByteCount, _ rhs: ByteCount) -> ByteCount {
        lhs.rawValue > rhs.rawValue ? ByteCount(lhs.rawValue - rhs.rawValue) : .zero
    }

    private static func saturatingAdd(_ lhs: ByteCount, _ rhs: ByteCount) -> ByteCount {
        let (sum, overflow) = lhs.rawValue.addingReportingOverflow(rhs.rawValue)
        return overflow ? ByteCount(Int64.max) : ByteCount(max(0, sum))
    }
}
