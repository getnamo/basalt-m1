import Foundation
import MLX
import BasaltCore

enum PromptCacheBudget {
    static func automatic(workingSet: ByteCount, weights: ByteCount) -> ByteCount {
        max(0, workingSet - weights) / 2
    }

    static func automatic(
        workingSet: ByteCount,
        weights: ByteCount,
        gpuCacheLimit: ByteCount,
        wiresWorkingSet: Bool
    ) -> ByteCount {
        let free = max(0, workingSet - weights)
        guard wiresWorkingSet || free < HeadroomPolicy.tightMargin else {
            return automatic(workingSet: workingSet, weights: weights)
        }
        return max(0, free - gpuCacheLimit - HeadroomPolicy.decodeScratchReserve) / 2
    }

    static func gpuWorkingSet() -> ByteCount {
        ByteCount(GPU.maxRecommendedWorkingSetBytes() ?? Int(ProcessInfo.processInfo.physicalMemory) / 4 * 3)
    }

    static func anchorLimit(configured: Int, directive: MemoryDirective, headroom: ByteCount) -> Int {
        let base = max(0, configured)
        guard base > 0 else { return 0 }
        if directive == .critical { return 0 }
        if directive >= .tight || headroom < HeadroomPolicy.tightMargin { return min(base, 1) }
        return base
    }

    static func snapshotByteBudget(
        promptCacheBudget: ByteCount,
        singleSnapshotBytes: ByteCount,
        constrained: Bool
    ) -> ByteCount? {
        guard constrained, promptCacheBudget > 0 else { return nil }
        return min(promptCacheBudget, max(singleSnapshotBytes, promptCacheBudget / 2))
    }

    static let prefillCacheLimitFloor = 512 << 20
    static let prefillCacheFloorMinHeadroom = ByteCount(1 << 30)

    static func withPrefillCacheFloor<T>(_ body: () throws -> T) rethrows -> T {
        let previous = Memory.cacheLimit
        let headroom = max(0, gpuWorkingSet() - ByteCount(Memory.activeMemory))
        let raised = previous > 0 && previous < prefillCacheLimitFloor && headroom >= prefillCacheFloorMinHeadroom
        if raised { Memory.cacheLimit = prefillCacheLimitFloor }
        defer {
            if raised {
                Memory.cacheLimit = previous
                if Memory.cacheMemory > previous { Memory.clearCache() }
            }
        }
        return try body()
    }
}

struct HeadroomPolicy: Sendable, Equatable {
    static let tightMargin = ByteCount(3 << 29)
    static let criticalMargin = ByteCount(512 << 20)
    static let decodeScratchReserve = ByteCount(512 << 20)
    static let restoreHysteresis = ByteCount(256 << 20)

    let workingSet: ByteCount
    let activeMemory: ByteCount
    let promptCacheBytes: ByteCount
    let fullPromptCacheBudget: ByteCount
    let configuredGPUCacheLimit: Int?
    let configuredHybridAnchors: Int
    let wiresWorkingSet: Bool
    let coordinatorDirective: MemoryDirective
    let currentDirective: MemoryDirective
    let observedSnapshotBytes: ByteCount

    var headroom: ByteCount {
        max(0, workingSet - activeMemory)
    }

    var effectiveDirective: MemoryDirective {
        max(coordinatorDirective, headroomDirective)
    }

    private var headroomDirective: MemoryDirective {
        if headroom < Self.criticalMargin {
            return .critical
        }
        if currentDirective == .critical && headroom < Self.criticalMargin + Self.restoreHysteresis {
            return .critical
        }
        if headroom < Self.tightMargin {
            return .tight
        }
        if currentDirective >= .tight && headroom < Self.tightMargin + Self.restoreHysteresis {
            return .tight
        }
        return .relaxed
    }

    var cacheLimitBytes: Int? {
        configuredGPUCacheLimit.map { Int(Double($0) * effectiveDirective.cacheLimitShare) }
    }

    var promptCacheByteBudget: ByteCount {
        let scaled = ByteCount(Int64(Double(fullPromptCacheBudget.rawValue) * effectiveDirective.promptCacheShare))
        guard effectiveDirective < .critical else { return 0 }
        guard wiresWorkingSet || headroom < Self.tightMargin else { return scaled }
        let uncachedActive = max(0, activeMemory - promptCacheBytes)
        let cacheReserve = ByteCount(cacheLimitBytes ?? 0)
        let safeRoom = max(0, workingSet - uncachedActive - cacheReserve - Self.decodeScratchReserve)
        return min(scaled, safeRoom)
    }

    var effectiveHybridAnchors: Int {
        PromptCacheBudget.anchorLimit(
            configured: configuredHybridAnchors,
            directive: effectiveDirective,
            headroom: headroom)
    }

    var snapshotByteBudget: ByteCount? {
        PromptCacheBudget.snapshotByteBudget(
            promptCacheBudget: promptCacheByteBudget,
            singleSnapshotBytes: observedSnapshotBytes,
            constrained: wiresWorkingSet || effectiveDirective >= .tight || headroom < Self.tightMargin)
    }

    struct LimitsTarget: Equatable {
        let directive: MemoryDirective
        let promptCacheBudget: ByteCount
        let anchorLimit: Int
        let snapshotByteBudget: ByteCount?
        let cacheLimitBytes: Int?
    }

    var target: LimitsTarget {
        LimitsTarget(
            directive: effectiveDirective,
            promptCacheBudget: promptCacheByteBudget,
            anchorLimit: max(1, effectiveHybridAnchors),
            snapshotByteBudget: snapshotByteBudget,
            cacheLimitBytes: cacheLimitBytes)
    }
}

extension MLXInferenceEngine {
    func setHeadroomProbe(_ probe: (@Sendable () -> (workingSet: ByteCount, activeMemory: ByteCount))?) {
        headroomProbe = probe
    }

    func currentWorkingSetAndActive() -> (workingSet: ByteCount, activeMemory: ByteCount) {
        if let headroomProbe { return headroomProbe() }
        let workingSet = wiredLimitBytes.map(ByteCount.init) ?? PromptCacheBudget.gpuWorkingSet()
        return (workingSet, ByteCount(Memory.activeMemory))
    }

    func headroomPolicy(workingSet: ByteCount, activeMemory: ByteCount, promptCacheBytes: ByteCount) -> HeadroomPolicy {
        HeadroomPolicy(
            workingSet: workingSet,
            activeMemory: activeMemory,
            promptCacheBytes: promptCacheBytes,
            fullPromptCacheBudget: promptCacheFullBudget,
            configuredGPUCacheLimit: configuration.gpuCacheLimit,
            configuredHybridAnchors: configuration.hybridAnchors,
            wiresWorkingSet: configuration.wiresWorkingSet,
            coordinatorDirective: coordinatorDirective,
            currentDirective: appliedMemoryDirective,
            observedSnapshotBytes: observedSnapshotBytes)
    }

    func effectiveSearchAnchorLimit() -> Int {
        let (workingSet, activeMemory) = currentWorkingSetAndActive()
        let policy = headroomPolicy(workingSet: workingSet, activeMemory: activeMemory, promptCacheBytes: promptCaches.byteCount)
        let anchors = policy.effectiveHybridAnchors
        if observedSnapshotBytes > 0, let snapBudget = promptCaches.snapshotByteBudget, snapBudget < observedSnapshotBytes * 2 {
            return 0
        }
        return anchors
    }

    @discardableResult
    func reconcileMemoryLimits(workingSet: ByteCount? = nil, activeMemory: ByteCount? = nil) -> MemoryDirective {
        let sampled = currentWorkingSetAndActive()
        let policy = headroomPolicy(
            workingSet: workingSet ?? sampled.workingSet,
            activeMemory: activeMemory ?? sampled.activeMemory,
            promptCacheBytes: promptCaches.byteCount)
        let target = policy.target
        let current = HeadroomPolicy.LimitsTarget(
            directive: appliedMemoryDirective,
            promptCacheBudget: promptCaches.byteBudget,
            anchorLimit: promptCaches.anchorLimit,
            snapshotByteBudget: promptCaches.snapshotByteBudget,
            cacheLimitBytes: target.directive >= .tight ? appliedCacheLimit : target.cacheLimitBytes)
        guard target != current else { return appliedMemoryDirective }
        let previous = appliedMemoryDirective
        let loweredCacheLimit = applyCacheLimitIfNeeded(target.cacheLimitBytes, directive: target.directive, previous: previous)
        let evicted = rebudgetPromptCaches(target)
        if (target.directive > previous && target.directive.clearsCache) || (target.directive >= .tight && (evicted > 0 || loweredCacheLimit)) {
            Memory.clearCache()
        }
        if target.directive != previous || evicted > 0 {
            logger.info("Memory directive \(previous) → \(target.directive): prompt cache \(promptCaches.byteBudget.rawValue >> 20) MB, \(evicted) nodes evicted (headroom \(policy.headroom.rawValue >> 20) MB)")
        }
        appliedMemoryDirective = target.directive
        return target.directive
    }

    private func applyCacheLimitIfNeeded(_ cacheLimit: Int?, directive: MemoryDirective, previous: MemoryDirective) -> Bool {
        guard let cacheLimit, directive != previous || directive >= .tight else { return false }
        let lowered = appliedCacheLimit.map { cacheLimit < $0 } ?? true
        Memory.cacheLimit = cacheLimit
        appliedCacheLimit = cacheLimit
        return lowered
    }

    private func rebudgetPromptCaches(_ target: HeadroomPolicy.LimitsTarget) -> Int {
        let evictedBefore = promptCaches.evictions
        promptCaches.rebudget(target.promptCacheBudget, anchorLimit: target.anchorLimit, snapshotByteBudget: target.snapshotByteBudget)
        return promptCaches.evictions - evictedBefore
    }
}
