import BasaltCore
import Foundation

public enum UMAGovernorError: Error, Sendable, Equatable, LocalizedError {
    case insufficientUMACapacity(plan: UMACapacityPlan)
    case invalidConfiguration(reason: String)
    case staleReservationEpoch(expected: UInt64, actual: UInt64)

    public var errorDescription: String? {
        switch self {
        case .insufficientUMACapacity(let plan):
            return plan.refusalReason ?? "Insufficient UMA memory capacity for model load."
        case .invalidConfiguration(let reason):
            return "Invalid UMA governor configuration: \(reason)"
        case .staleReservationEpoch(let expected, let actual):
            return "Stale UMA reservation epoch: expected \(expected), actual \(actual)."
        }
    }

    public var asBasaltError: BasaltError {
        switch self {
        case .insufficientUMACapacity(let plan):
            let requestedMB = Int(max(0, plan.totalWithExistingBytes) / 1_048_576)
            let availableMB = Int(max(0, plan.effectiveBudgetBytes) / 1_048_576)
            return .outOfMemory(requestedMB: requestedMB, availableMB: availableMB)
        case .invalidConfiguration(let reason):
            return .invalidRequestStructure(details: reason)
        case .staleReservationEpoch(let expected, let actual):
            return .invalidRequestStructure(details: "stale UMA reservation epoch \(expected) != \(actual)")
        }
    }
}

public struct UMAReservationToken: Sendable, Equatable, Codable, Hashable {
    public let id: UInt64
    public let epoch: UInt64
    public let generation: UInt64
    public let modelId: String
    public let reservedBytes: Int64
    public let plan: UMACapacityPlan

    public init(
        id: UInt64,
        epoch: UInt64,
        generation: UInt64,
        modelId: String,
        reservedBytes: Int64,
        plan: UMACapacityPlan
    ) {
        self.id = id
        self.epoch = epoch
        self.generation = generation
        self.modelId = modelId
        self.reservedBytes = reservedBytes
        self.plan = plan
    }

    public func hash(into hasher: inout Hasher) {
        hasher.combine(id)
        hasher.combine(epoch)
        hasher.combine(generation)
        hasher.combine(modelId)
        hasher.combine(reservedBytes)
    }
}

public struct UMAReservationLease: ~Copyable, Sendable {
    public let token: UMAReservationToken

    public var id: UInt64 { token.id }
    public var epoch: UInt64 { token.epoch }
    public var generation: UInt64 { token.generation }
    public var modelId: String { token.modelId }
    public var reservedBytes: Int64 { token.reservedBytes }
    public var plan: UMACapacityPlan { token.plan }

    init(token: UMAReservationToken) {
        self.token = token
    }

    public consuming func takeToken() -> UMAReservationToken {
        token
    }
}

public struct UMACacheCeilings: Sendable, Equatable, Codable {
    public let tieredKVConfig: TieredKVConfig
    public let promptCacheBudgetBytes: ByteCount
    public let kvarnTileCap: Int
    public let kvarnMaxTokens: Int
    public let kvarnTileTokens: Int
    public let prefillChunkTokens: Int
    public let maxContextTokens: Int
    public let kvPrecisionDescription: String
}

public struct MemoryGovernorSnapshot: Sendable, Equatable, Codable {
    public let epoch: UInt64
    public let generation: UInt64
    public let hardware: HardwareProfile
    public let reservedBytes: Int64
    public let remainingBudgetBytes: Int64
    public let reservations: [UMAReservationToken]
}

public struct MemoryGovernorLedger: Sendable, Equatable {
    public private(set) var epoch: UInt64 = 0
    public private(set) var generation: UInt64 = 0
    private var nextReservationID: UInt64 = 0
    private var active: [UInt64: UMAReservationToken] = [:]

    public init() {}

    public var totalReservedBytes: Int64 {
        active.values.reduce(Int64(0)) { partial, token in
            let (sum, overflow) = partial.addingReportingOverflow(token.reservedBytes)
            return overflow ? Int64.max : sum
        }
    }

    public var orderedReservations: [UMAReservationToken] {
        active.values.sorted { $0.id < $1.id }
    }

    public mutating func admit(
        modelId: String,
        spec: InferredModelSpec,
        hardware: HardwareProfile,
        request: UMACapacityRequest
    ) throws(UMAGovernorError) -> UMAReservationToken {
        let trimmed = modelId.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw .invalidConfiguration(reason: "modelId must not be empty")
        }
        guard !spec.requiresExoticIR else {
            throw .invalidConfiguration(reason: spec.diagnostic?.formattedMessage ?? "model requires exotic IR fallback")
        }
        guard spec.dimensions.dModel > 0, spec.dimensions.numLayers > 0 || !spec.layerSchedule.isEmpty else {
            throw .invalidConfiguration(reason: "dModel and numLayers must be positive")
        }
        guard request.maxContextLength >= 0, request.prefillChunkSize >= 1, request.batchSlots >= 1 else {
            throw .invalidConfiguration(reason: "context must be >= 0, prefillChunkSize and batchSlots >= 1")
        }
        var scopedRequest = request
        scopedRequest.existingReservedBytes = totalReservedBytes
        let plan = UMACapacityPlanner.plan(spec: spec, hardware: hardware, request: scopedRequest)
        guard plan.fits else {
            throw .insufficientUMACapacity(plan: plan)
        }
        epoch &+= 1
        nextReservationID &+= 1
        let token = UMAReservationToken(
            id: nextReservationID,
            epoch: epoch,
            generation: generation,
            modelId: trimmed,
            reservedBytes: plan.totalRequiredBytes,
            plan: plan
        )
        active[token.id] = token
        return token
    }

    public mutating func release(token: UMAReservationToken) -> Bool {
        guard let existing = active[token.id],
              existing.generation == token.generation,
              existing.epoch == token.epoch else {
            return false
        }
        active.removeValue(forKey: token.id)
        epoch &+= 1
        return true
    }

    public mutating func releaseAll() -> Int {
        let count = active.count
        guard count > 0 else { return 0 }
        active.removeAll()
        epoch &+= 1
        return count
    }

    public mutating func reset() {
        active.removeAll()
        epoch &+= 1
        generation &+= 1
    }
}

public actor MemoryGovernor {
    private let queryHardware: @Sendable () -> HardwareProfile
    private var cachedHardware: HardwareProfile?
    private var ledger = MemoryGovernorLedger()

    public init(memoryQuery: some PlatformMemoryQuery = SystemPlatformMemoryQuery()) {
        self.queryHardware = { HardwareProfile.current(using: memoryQuery) }
    }

    public init(hardwareProfile: HardwareProfile) {
        self.queryHardware = { hardwareProfile }
        self.cachedHardware = hardwareProfile
    }

    public var currentHardware: HardwareProfile {
        if let cachedHardware { return cachedHardware }
        let profile = queryHardware()
        cachedHardware = profile
        return profile
    }

    public var epoch: UInt64 { ledger.epoch }
    public var generation: UInt64 { ledger.generation }
    public var reservedBytes: Int64 { ledger.totalReservedBytes }

    public var snapshot: MemoryGovernorSnapshot {
        let hardware = currentHardware
        let reserved = ledger.totalReservedBytes
        return MemoryGovernorSnapshot(
            epoch: ledger.epoch,
            generation: ledger.generation,
            hardware: hardware,
            reservedBytes: reserved,
            remainingBudgetBytes: hardware.effectiveBudgetBytes - reserved,
            reservations: ledger.orderedReservations
        )
    }

    public func evaluate(
        spec: InferredModelSpec,
        request: UMACapacityRequest = UMACapacityRequest()
    ) -> UMACapacityPlan {
        var scoped = request
        scoped.existingReservedBytes = ledger.totalReservedBytes
        return UMACapacityPlanner.plan(spec: spec, hardware: currentHardware, request: scoped)
    }

    public func admitAndReserve(
        modelId: String,
        spec: InferredModelSpec,
        request: UMACapacityRequest = UMACapacityRequest()
    ) throws(UMAGovernorError) -> UMAReservationLease {
        let token = try ledger.admit(
            modelId: modelId,
            spec: spec,
            hardware: currentHardware,
            request: request
        )
        return UMAReservationLease(token: token)
    }

    @discardableResult
    public func release(_ lease: consuming UMAReservationLease) -> Bool {
        let token = lease.takeToken()
        return ledger.release(token: token)
    }

    @discardableResult
    public func release(token: UMAReservationToken) -> Bool {
        ledger.release(token: token)
    }

    @discardableResult
    public func releaseAll() -> Int {
        ledger.releaseAll()
    }

    public func reset(hardwareProfile: HardwareProfile? = nil) {
        ledger.reset()
        cachedHardware = hardwareProfile
    }

    @discardableResult
    public func refreshHardwareProfile(using probe: @Sendable () async -> HardwareProfile) async -> Bool {
        let expectedGeneration = ledger.generation
        let expectedEpoch = ledger.epoch
        let refreshed = await probe()
        guard ledger.generation == expectedGeneration, ledger.epoch == expectedEpoch else {
            return false
        }
        cachedHardware = refreshed
        return true
    }

    nonisolated public func withReservation<T: Sendable>(
        modelId: String,
        spec: InferredModelSpec,
        request: UMACapacityRequest = UMACapacityRequest(),
        operation: @Sendable (UMACapacityPlan) async throws -> T
    ) async throws -> T {
        let lease = try await admitAndReserve(modelId: modelId, spec: spec, request: request)
        let token = lease.takeToken()
        defer {
            await withTaskCancellationShield {
                _ = await release(token: token)
            }
        }
        return try await operation(token.plan)
    }
}

extension MemoryGovernor {
    public static func cacheCeilings(
        from plan: UMACapacityPlan,
        topology: KVMemoryTopology = .unifiedMemory,
        prefetchLookaheadLayers: Int = 1
    ) throws(UMAGovernorError) -> UMACacheCeilings {
        guard plan.fits else {
            throw .insufficientUMACapacity(plan: plan)
        }
        let tiered = plan.poolCaps.tieredKVConfig(
            topology: topology,
            prefetchLookaheadLayers: prefetchLookaheadLayers
        )
        do {
            try tiered.validate()
        } catch {
            throw .invalidConfiguration(reason: error.localizedDescription)
        }
        let tileTokens = max(1, min(plan.poolCaps.kvarnTileTokens, KVarNKVCache.tileTokens))
        return UMACacheCeilings(
            tieredKVConfig: tiered,
            promptCacheBudgetBytes: ByteCount(plan.poolCaps.unifiedMemoryBudgetBytes),
            kvarnTileCap: plan.poolCaps.kvarnTileCap,
            kvarnMaxTokens: plan.poolCaps.kvarnTileCap * tileTokens,
            kvarnTileTokens: tileTokens,
            prefillChunkTokens: plan.prefillChunkSize,
            maxContextTokens: plan.maxContextLength,
            kvPrecisionDescription: plan.kvDescription
        )
    }

    public static func configureTieredKV(
        from plan: UMACapacityPlan,
        topology: KVMemoryTopology = .unifiedMemory,
        prefetchLookaheadLayers: Int = 1
    ) throws(UMAGovernorError) -> TieredKVHierarchyCore {
        let ceilings = try cacheCeilings(
            from: plan,
            topology: topology,
            prefetchLookaheadLayers: prefetchLookaheadLayers
        )
        return TieredKVHierarchyCore(config: ceilings.tieredKVConfig)
    }

    public func cacheCeilings(
        for lease: borrowing UMAReservationLease,
        topology: KVMemoryTopology = .unifiedMemory,
        prefetchLookaheadLayers: Int = 1
    ) throws(UMAGovernorError) -> UMACacheCeilings {
        try Self.cacheCeilings(
            from: lease.plan,
            topology: topology,
            prefetchLookaheadLayers: prefetchLookaheadLayers
        )
    }
}
