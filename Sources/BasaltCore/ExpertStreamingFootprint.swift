import Foundation

public struct ExpertStreaming: Sendable, Equatable {
    public var cacheBytes: ByteCount?
    public var wireArena: Bool
    public var ngramRowCacheBytes: ByteCount?

    public init(
        cacheBytes: ByteCount? = nil,
        wireArena: Bool = true,
        ngramRowCacheBytes: ByteCount? = nil
    ) {
        self.cacheBytes = cacheBytes
        self.wireArena = wireArena
        self.ngramRowCacheBytes = ngramRowCacheBytes
    }

    public static func isDisabledByEnvironment(
        _ environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        if let raw = environment["BASALT_NO_EXPERT_STREAMING"]?.lowercased(), ["1", "true", "yes"].contains(raw) {
            return true
        }
        if let raw = environment["BASALT_EXPERT_STREAMING"]?.lowercased(), ["0", "false", "no"].contains(raw) {
            return true
        }
        return false
    }

    public static let defaultStreamingScratchBytes = ByteCount(3 * (1 << 28))

    public static func derivedScratchBytes(
        denseWeights: ByteCount,
        expertBytes: ByteCount,
        host: ExpertArenaHost = .current(),
        maxLayerExpertBytes: ByteCount = .zero
    ) -> ByteCount {
        let chunkTokens = ExpertArenaPlanner.recommendedPromptChunkTokens(mode: .streaming, totalRAM: host.totalRAMBytes)
        let chunkReserve = chunkTokens > ExpertArenaPlanner.streamingChunkBelow96GB
            ? ByteCount(ExpertArenaPlanner.gib * 3 / 2)
            : defaultStreamingScratchBytes
        let dense = max(.zero, denseWeights)
        let experts = max(.zero, expertBytes)
        let combined = ByteCount(dense.rawValue.addingReportingOverflow(experts.rawValue).partialValue)
        let modelWeightTotal = combined.rawValue < 0 ? ByteCount(Int64.max) : combined
        let threshold = ByteCount(4 * defaultStreamingScratchBytes.rawValue)
        let baseScratch: ByteCount
        if modelWeightTotal < threshold {
            let scaled = max(ByteCount(16 << 20), ByteCount(modelWeightTotal.rawValue / 4))
            baseScratch = min(chunkReserve, scaled)
        } else {
            baseScratch = chunkReserve
        }
        return max(baseScratch, min(chunkReserve, max(.zero, maxLayerExpertBytes)))
    }

    public func cache(forExperts experts: ByteCount) -> ByteCount {
        cacheBytes ?? ByteCount(Int64(Double(experts.rawValue) * ExpertStreamingFootprint.expertCacheShare))
    }

    public func resolvedCacheBytes(
        denseWeights: ByteCount,
        expertBytes: ByteCount,
        kvBytes: ByteCount = .zero,
        host: ExpertArenaHost = .current()
    ) -> ByteCount {
        budgetPlan(denseWeights: denseWeights, expertBytes: expertBytes, kvBytes: kvBytes, host: host).cacheBytes
    }

    public func resolvedCacheBytes(workload: ExpertArenaWorkload, host: ExpertArenaHost = .current()) -> ByteCount {
        budgetPlan(workload: workload, host: host).cacheBytes
    }

    public func budgetPlan(
        denseWeights: ByteCount,
        expertBytes: ByteCount,
        kvBytes: ByteCount = .zero,
        host: ExpertArenaHost = .current()
    ) -> ExpertCacheBudgetPlan {
        let scratch = Self.derivedScratchBytes(denseWeights: denseWeights, expertBytes: expertBytes, host: host)
        let workload = ExpertArenaWorkload(
            denseWeightsBytes: max(.zero, denseWeights),
            kvCacheBytes: max(.zero, kvBytes),
            scratchOverheadBytes: scratch,
            expertBytesTotal: max(.zero, expertBytes)
        )
        return budgetPlan(workload: workload, host: host)
    }

    public func budgetPlan(workload: ExpertArenaWorkload, host: ExpertArenaHost = .current()) -> ExpertCacheBudgetPlan {
        ExpertCacheBudget.plan(
            ExpertCacheBudgetInput(host: host, workload: workload, explicitCacheBytes: cacheBytes)
        )
    }

    public func arenaPlan(workload: ExpertArenaWorkload, host: ExpertArenaHost) -> ExpertArenaPlan {
        let overrideGB = cacheBytes.map { Double($0.rawValue) / Double(ExpertArenaPlanner.gib) }
        return ExpertArenaPlanner.plan(
            ExpertArenaInput(
                host: ExpertCacheBudget.deterministicHost(from: host),
                workload: workload,
                explicitOverrideGB: overrideGB
            )
        )
    }

    public func residentBytes(weights: ByteCount, modelId: String) -> ByteCount {
        let total = ModelDefinition.inferTotalParameters(id: modelId, name: "", ramMB: weights.rawValue >> 20)
        let active = ModelDefinition.inferActiveParameters(id: modelId, name: "", total: total)
        let footprint = ExpertStreamingFootprint(weights: weights, totalParameters: total, activeParameters: active, kv: .zero, streaming: self)
        return footprint.map { $0.residentWeights + $0.expertCache } ?? weights
    }
}

public struct ExpertStreamingFootprint: Sendable, Codable, Equatable {
    public static let expertCacheShare = 0.25

    public let residentWeights: ByteCount
    public let expertCache: ByteCount
    public let kv: ByteCount

    public var required: ByteCount { residentWeights + expertCache + kv }

    public init?(
        weights: ByteCount, totalParameters: Double, activeParameters: Double, kv: ByteCount, streaming: ExpertStreaming = ExpertStreaming()
    ) {
        guard activeParameters > 0, activeParameters < totalParameters else { return nil }
        let resident = ByteCount(Int64(Double(weights.rawValue) * activeParameters / totalParameters))
        residentWeights = resident
        expertCache = streaming.cache(forExperts: weights - resident)
        self.kv = kv
    }

    public init?(
        residentWeights: ByteCount, expertBytes: ByteCount, kv: ByteCount, streaming: ExpertStreaming = ExpertStreaming()
    ) {
        guard expertBytes > .zero else { return nil }
        self.residentWeights = max(.zero, residentWeights)
        expertCache = streaming.cache(forExperts: expertBytes)
        self.kv = kv
    }

    public init?(
        residentWeights: ByteCount,
        expertBytes: ByteCount,
        kv: ByteCount,
        host: ExpertArenaHost,
        streaming: ExpertStreaming = ExpertStreaming()
    ) {
        guard expertBytes > .zero else { return nil }
        let resident = max(.zero, residentWeights)
        self.residentWeights = resident
        self.expertCache = streaming.resolvedCacheBytes(
            denseWeights: resident,
            expertBytes: expertBytes,
            kvBytes: max(.zero, kv),
            host: host
        )
        self.kv = kv
    }

    public var summary: String {
        "resident weights \(formatRAMBytes(residentWeights.rawValue)) + expert cache \(formatRAMBytes(expertCache.rawValue)) + KV \(formatRAMBytes(kv.rawValue)) = \(formatRAMBytes(required.rawValue))"
    }
}
