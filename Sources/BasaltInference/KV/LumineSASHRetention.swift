import Foundation
import BasaltCore
import MLX
import MLXLMCommon

public struct LumineSASHTimescales: Sendable, Codable, Equatable {
    public let anchorTokenLimit: Int
    public let keyframeStrideFrames: Int
    public let maxKeyframeTokens: Int
    public let recentWindowFrames: Int
    public let maxRecentWindowTokens: Int

    public init(
        anchorTokenLimit: Int = 512,
        keyframeStrideFrames: Int = 5,
        maxKeyframeTokens: Int = 768,
        recentWindowFrames: Int = 10,
        maxRecentWindowTokens: Int = 1280
    ) throws(BasaltError) {
        guard anchorTokenLimit >= 0, keyframeStrideFrames >= 1, maxKeyframeTokens >= 0,
              recentWindowFrames >= 1, maxRecentWindowTokens >= 0 else {
            throw .invalidRequestStructure(details: "SASH timescales require non-negative token limits and positive frame strides")
        }
        self.anchorTokenLimit = anchorTokenLimit
        self.keyframeStrideFrames = keyframeStrideFrames
        self.maxKeyframeTokens = maxKeyframeTokens
        self.recentWindowFrames = recentWindowFrames
        self.maxRecentWindowTokens = maxRecentWindowTokens
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let a = try c.decode(Int.self, forKey: .anchorTokenLimit)
        let k = try c.decode(Int.self, forKey: .keyframeStrideFrames)
        let mk = try c.decode(Int.self, forKey: .maxKeyframeTokens)
        let r = try c.decode(Int.self, forKey: .recentWindowFrames)
        let mr = try c.decode(Int.self, forKey: .maxRecentWindowTokens)
        try self.init(anchorTokenLimit: a, keyframeStrideFrames: k, maxKeyframeTokens: mk, recentWindowFrames: r, maxRecentWindowTokens: mr)
    }
}

public struct LumineSASHPolicy: Sendable, Codable, Equatable {
    public let timescales: LumineSASHTimescales
    public let highWatermarkTokens: Int
    public let targetResidentTokens: Int
    public let maxBudgetBytes: ByteCount
    public let bytesPerTokenEstimate: Int

    public var anchorTokenLimit: Int { timescales.anchorTokenLimit }
    public var keyframeStrideFrames: Int { timescales.keyframeStrideFrames }
    public var maxKeyframeTokens: Int { timescales.maxKeyframeTokens }
    public var recentWindowFrames: Int { timescales.recentWindowFrames }
    public var maxRecentWindowTokens: Int { timescales.maxRecentWindowTokens }

    public init(
        timescales: LumineSASHTimescales,
        highWatermarkTokens: Int,
        targetResidentTokens: Int,
        maxBudgetBytes: ByteCount,
        bytesPerTokenEstimate: Int
    ) throws(BasaltError) {
        guard highWatermarkTokens > 0, targetResidentTokens > 0,
              targetResidentTokens <= highWatermarkTokens,
              timescales.anchorTokenLimit <= targetResidentTokens,
              bytesPerTokenEstimate > 0, maxBudgetBytes.rawValue > 0 else {
            throw .invalidRequestStructure(details: "SASH policy requires positive bounds with anchor <= target <= highWatermark")
        }
        let peakBytes = Int64(highWatermarkTokens) * Int64(bytesPerTokenEstimate)
        guard peakBytes <= maxBudgetBytes.rawValue else {
            throw .outOfMemory(
                requestedMB: Int((peakBytes + 1_048_575) / 1_048_576),
                availableMB: Int(maxBudgetBytes.rawValue / 1_048_576)
            )
        }
        self.timescales = timescales
        self.highWatermarkTokens = highWatermarkTokens
        self.targetResidentTokens = targetResidentTokens
        self.maxBudgetBytes = maxBudgetBytes
        self.bytesPerTokenEstimate = bytesPerTokenEstimate
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let ts = try c.decode(LumineSASHTimescales.self, forKey: .timescales)
        let hw = try c.decode(Int.self, forKey: .highWatermarkTokens)
        let tr = try c.decode(Int.self, forKey: .targetResidentTokens)
        let mb = try c.decode(ByteCount.self, forKey: .maxBudgetBytes)
        let bp = try c.decode(Int.self, forKey: .bytesPerTokenEstimate)
        try self.init(timescales: ts, highWatermarkTokens: hw, targetResidentTokens: tr, maxBudgetBytes: mb, bytesPerTokenEstimate: bp)
    }

    public func estimatedBytes(forTokens tokens: Int) -> ByteCount {
        ByteCount(Int64(max(0, tokens)) * Int64(bytesPerTokenEstimate))
    }
}

public enum LumineSASHBudget: Sendable {
    public static let mac24GBWorkingSetBytes = ByteCount(Int64((ComposeMemoryTier.gb24.workingSetGB * 1_073_741_824.0).rounded()))
    public static let defaultDecodeScratchReserveBytes = ByteCount(1_610_612_736)

    public static func availableKVBytes(
        totalWorkingSetBytes: ByteCount = mac24GBWorkingSetBytes,
        weightsBytes: ByteCount,
        scratchReserveBytes: ByteCount = defaultDecodeScratchReserveBytes,
        kvShare: Double = 0.5
    ) throws(BasaltError) -> ByteCount {
        guard kvShare.isFinite, kvShare > 0, kvShare <= 0.95,
              weightsBytes.rawValue >= 0, scratchReserveBytes.rawValue >= 0 else {
            throw .invalidRequestStructure(details: "Invalid SASH memory budget parameters")
        }
        let headroom = totalWorkingSetBytes.rawValue - weightsBytes.rawValue - scratchReserveBytes.rawValue
        guard headroom > 0 else {
            throw .outOfMemory(
                requestedMB: Int((weightsBytes.rawValue + scratchReserveBytes.rawValue) / 1_048_576),
                availableMB: Int(totalWorkingSetBytes.rawValue / 1_048_576)
            )
        }
        return ByteCount(max(1, Int64((Double(headroom) * kvShare).rounded(.down))))
    }

    public static func policyForMac24GB(
        weightsBytes: ByteCount,
        geometry: KVCacheGeometry,
        kvPrecision: KVPrecision? = .k8v4,
        cadence: LumineCadence = .standard,
        anchorTokenLimit: Int = 512
    ) throws(BasaltError) -> LumineSASHPolicy {
        let kvBytes = try availableKVBytes(weightsBytes: weightsBytes)
        let rawBPT = geometry.bytesPerToken(kvPrecision)
        guard rawBPT.isFinite, rawBPT > 0 else {
            throw .invalidRequestStructure(details: "Non-finite KV bytesPerToken estimate")
        }
        let bytesPerToken = max(1, Int(rawBPT.rounded(.up)))
        let budgetCapTokens = Int(min(Int64(Int.max / 2), kvBytes.rawValue / Int64(bytesPerToken)))
        guard budgetCapTokens > anchorTokenLimit else {
            throw .outOfMemory(requestedMB: 1, availableMB: Int(kvBytes.rawValue / 1_048_576))
        }
        let frameReserve = min(256, max(0, (budgetCapTokens - anchorTokenLimit) / 4))
        let cappedBudget = max(anchorTokenLimit + 1, budgetCapTokens - frameReserve)
        let highWatermark = min(max(anchorTokenLimit + 512, 4096), cappedBudget)
        let target = max(anchorTokenLimit, Int((Double(highWatermark) * 0.65).rounded(.down)))
        let nonAnchor = max(0, target - anchorTokenLimit)
        let recentTokens = (nonAnchor * 5) / 8
        let keyframeTokens = nonAnchor - recentTokens
        let stride = max(1, Int(cadence.frameHz.rounded()))
        let recentFrames = max(1, Int((cadence.frameHz * 2.0).rounded()))
        let timescales = try LumineSASHTimescales(
            anchorTokenLimit: anchorTokenLimit,
            keyframeStrideFrames: stride,
            maxKeyframeTokens: keyframeTokens,
            recentWindowFrames: recentFrames,
            maxRecentWindowTokens: recentTokens
        )
        return try LumineSASHPolicy(
            timescales: timescales,
            highWatermarkTokens: highWatermark,
            targetResidentTokens: target,
            maxBudgetBytes: kvBytes,
            bytesPerTokenEstimate: bytesPerToken
        )
    }
}

public enum LumineKVSegmentKind: String, Sendable, Codable, Equatable {
    case anchor, keyframe, frame, action
}

public struct LumineKVSegment: Sendable, Codable, Equatable {
    public let id: UInt64
    public let kind: LumineKVSegmentKind
    public let frameIndex: Int
    public let timestampSeconds: Double
    public let logicalRange: Range<Int>
    public internal(set) var residentRange: Range<Int>
    public let pinnedKeyframe: Bool
    public var tokenCount: Int { residentRange.count }
}

public struct LumineSASHCompactionPlan: Sendable, Equatable {
    public let compactionStep: Int
    public let preCompactionTokens: Int
    public let postCompactionTokens: Int
    public let evictedTokenCount: Int
    public let keptResidentSpans: [Range<Int>]
    public let evictedResidentSpans: [Range<Int>]
    public let evictedLogicalSpans: [Range<Int>]
    public let retainedSegmentIDs: [UInt64]
    public let retainedKeyframeCount: Int
    public let retainedRecentFrameCount: Int
    public let estimatedResidentBytes: ByteCount
}

public struct LumineSASHTelemetry: Sendable, Codable, Equatable {
    public let totalLogicalTokens: Int
    public let residentTokens: Int
    public let peakResidentTokens: Int
    public let anchorTokens: Int
    public let keyframeTokens: Int
    public let recentTokens: Int
    public let totalEvictedTokens: Int
    public let compactionCount: Int
    public let peakEstimatedBytes: ByteCount
    public let budgetBytes: ByteCount
    public let highWatermarkTokens: Int

    public var withinBudget: Bool {
        peakEstimatedBytes <= budgetBytes && residentTokens <= highWatermarkTokens
    }
}

public struct LumineSASHPlanner: Sendable, Equatable {
    public let policy: LumineSASHPolicy
    public private(set) var segments: [LumineKVSegment] = []
    public private(set) var totalLogicalTokens: Int = 0
    public private(set) var residentTokens: Int = 0
    public private(set) var peakResidentTokens: Int = 0
    public private(set) var totalEvictedTokens: Int = 0
    public private(set) var compactionCount: Int = 0
    public private(set) var peakEstimatedBytes: ByteCount = .zero
    private var nextSegmentID: UInt64 = 1
    private var nextFrameIndex: Int = 0

    public init(policy: LumineSASHPolicy) { self.policy = policy }

    public mutating func appendAnchor(tokens: Int) throws(BasaltError) {
        guard tokens >= 0 else { throw .invalidRequestStructure(details: "Negative anchor token count \(tokens)") }
        guard tokens > 0 else { return }
        let currentAnchor = segments.filter { $0.kind == .anchor }.reduce(0) { $0 + $1.tokenCount }
        guard currentAnchor + tokens <= policy.anchorTokenLimit else {
            throw .contextLengthExceeded(maxTokens: policy.anchorTokenLimit, requested: currentAnchor + tokens)
        }
        appendSegment(kind: .anchor, frameIndex: -1, timestampSeconds: 0, tokens: tokens, pinnedKeyframe: false)
    }

    @discardableResult
    public mutating func appendFrame(
        tokens: Int,
        timestampSeconds: Double,
        isKeyframe: Bool? = nil
    ) throws(BasaltError) -> LumineSASHCompactionPlan? {
        try validateNonNegative(tokens: tokens, timestampSeconds: timestampSeconds)
        let frameIdx = nextFrameIndex
        nextFrameIndex += 1
        guard tokens > 0 else { return nil }
        let keyframe = isKeyframe ?? (frameIdx % policy.keyframeStrideFrames == 0)
        appendSegment(
            kind: keyframe ? .keyframe : .frame,
            frameIndex: frameIdx,
            timestampSeconds: timestampSeconds,
            tokens: tokens,
            pinnedKeyframe: keyframe
        )
        return compactIfNeeded()
    }

    @discardableResult
    public mutating func appendAction(
        tokens: Int,
        timestampSeconds: Double,
        frameIndex: Int? = nil
    ) throws(BasaltError) -> LumineSASHCompactionPlan? {
        try validateNonNegative(tokens: tokens, timestampSeconds: timestampSeconds)
        if let frameIndex, frameIndex < 0 {
            throw .invalidRequestStructure(details: "Negative frame index \(frameIndex)")
        }
        guard tokens > 0 else { return nil }
        let attachedFrame = frameIndex ?? max(0, nextFrameIndex - 1)
        appendSegment(kind: .action, frameIndex: attachedFrame, timestampSeconds: timestampSeconds, tokens: tokens, pinnedKeyframe: false)
        return compactIfNeeded()
    }

    public func planCompaction(force: Bool = false) -> LumineSASHCompactionPlan? {
        guard force ? residentTokens > policy.targetResidentTokens : residentTokens > policy.highWatermarkTokens else { return nil }
        let selection = LumineSASHCompactor.selectKeptIndices(segments: segments, policy: policy)
        let keptSegments = selection.indices.sorted().map { segments[$0] }
        let evictedSegments = segments.enumerated().filter { !selection.indices.contains($0.offset) }.map(\.element)
        let keptSpans = LumineSASHCompactor.coalesce(keptSegments.map(\.residentRange))
        let evictedSpans = LumineSASHCompactor.complement(of: keptSpans, in: residentTokens)
        guard !evictedSpans.isEmpty else { return nil }
        let postTokens = keptSpans.reduce(0) { $0 + $1.count }
        let evictedTokens = evictedSpans.reduce(0) { $0 + $1.count }
        return LumineSASHCompactionPlan(
            compactionStep: compactionCount + 1,
            preCompactionTokens: residentTokens,
            postCompactionTokens: postTokens,
            evictedTokenCount: evictedTokens,
            keptResidentSpans: keptSpans,
            evictedResidentSpans: evictedSpans,
            evictedLogicalSpans: LumineSASHCompactor.coalesce(evictedSegments.map(\.logicalRange)),
            retainedSegmentIDs: keptSegments.map(\.id),
            retainedKeyframeCount: selection.keyframes,
            retainedRecentFrameCount: selection.recentFrames,
            estimatedResidentBytes: policy.estimatedBytes(forTokens: postTokens)
        )
    }

    @discardableResult
    public mutating func compactNow() -> LumineSASHCompactionPlan? {
        guard let plan = planCompaction(force: true) else { return nil }
        apply(plan)
        return plan
    }

    @discardableResult
    public mutating func compactIfNeeded() -> LumineSASHCompactionPlan? {
        guard let plan = planCompaction(force: false) else { return nil }
        apply(plan)
        return plan
    }

    @discardableResult
    public mutating func trimTrailing(tokens: Int) -> Int {
        var remaining = max(0, tokens)
        var removed = 0
        while remaining > 0, let last = segments.last {
            if last.tokenCount <= remaining {
                remaining -= last.tokenCount
                removed += last.tokenCount
                segments.removeLast()
            } else {
                let keptCount = last.tokenCount - remaining
                segments[segments.count - 1].residentRange = last.residentRange.lowerBound ..< (last.residentRange.lowerBound + keptCount)
                removed += remaining
                remaining = 0
            }
        }
        residentTokens = max(0, residentTokens - removed)
        return removed
    }

    public var telemetry: LumineSASHTelemetry {
        let anchor = segments.filter { $0.kind == .anchor }.reduce(0) { $0 + $1.tokenCount }
        let keyframes = segments.filter { $0.kind == .keyframe }.reduce(0) { $0 + $1.tokenCount }
        return LumineSASHTelemetry(
            totalLogicalTokens: totalLogicalTokens,
            residentTokens: residentTokens,
            peakResidentTokens: peakResidentTokens,
            anchorTokens: anchor,
            keyframeTokens: keyframes,
            recentTokens: max(0, residentTokens - anchor - keyframes),
            totalEvictedTokens: totalEvictedTokens,
            compactionCount: compactionCount,
            peakEstimatedBytes: peakEstimatedBytes,
            budgetBytes: policy.maxBudgetBytes,
            highWatermarkTokens: policy.highWatermarkTokens
        )
    }

    private mutating func appendSegment(
        kind: LumineKVSegmentKind, frameIndex: Int, timestampSeconds: Double, tokens: Int, pinnedKeyframe: Bool
    ) {
        let logical = totalLogicalTokens ..< (totalLogicalTokens + tokens)
        let resident = residentTokens ..< (residentTokens + tokens)
        segments.append(LumineKVSegment(
            id: nextSegmentID, kind: kind, frameIndex: frameIndex, timestampSeconds: timestampSeconds,
            logicalRange: logical, residentRange: resident, pinnedKeyframe: pinnedKeyframe
        ))
        nextSegmentID += 1
        totalLogicalTokens += tokens
        residentTokens += tokens
        peakResidentTokens = max(peakResidentTokens, residentTokens)
        peakEstimatedBytes = max(peakEstimatedBytes, policy.estimatedBytes(forTokens: residentTokens))
    }

    private mutating func apply(_ plan: LumineSASHCompactionPlan) {
        let retained = Set(plan.retainedSegmentIDs)
        var rebuilt: [LumineKVSegment] = []
        rebuilt.reserveCapacity(plan.retainedSegmentIDs.count)
        var cursor = 0
        for var seg in segments where retained.contains(seg.id) {
            let length = seg.tokenCount
            seg.residentRange = cursor ..< (cursor + length)
            cursor += length
            rebuilt.append(seg)
        }
        segments = rebuilt
        residentTokens = cursor
        totalEvictedTokens += plan.evictedTokenCount
        compactionCount += 1
    }

    private func validateNonNegative(tokens: Int, timestampSeconds: Double) throws(BasaltError) {
        guard tokens >= 0 else { throw .invalidRequestStructure(details: "Negative token count \(tokens)") }
        guard timestampSeconds.isFinite, timestampSeconds >= 0 else {
            throw .invalidRequestStructure(details: "Invalid timestamp \(timestampSeconds)")
        }
    }
}

enum LumineSASHCompactor {
    static func selectKeptIndices(
        segments: [LumineKVSegment],
        policy: LumineSASHPolicy
    ) -> (indices: Set<Int>, keyframes: Int, recentFrames: Int) {
        var kept: Set<Int> = []
        var anchorTokens = 0
        for (i, seg) in segments.enumerated() where seg.kind == .anchor {
            kept.insert(i)
            anchorTokens += seg.tokenCount
        }
        let nonAnchorBudget = max(0, policy.targetResidentTokens - anchorTokens)
        let recentCap = min(policy.maxRecentWindowTokens, nonAnchorBudget)
        var recentTokens = 0, recentFrames: Set<Int> = []
        for i in segments.indices.reversed() where !kept.contains(i) {
            let seg = segments[i]
            let framesIfAdded = recentFrames.union([seg.frameIndex])
            let fitsRecent = framesIfAdded.count <= policy.recentWindowFrames && recentTokens + seg.tokenCount <= recentCap
            let fallbackNewest = recentTokens == 0 && seg.tokenCount <= nonAnchorBudget
            guard fitsRecent || fallbackNewest else { continue }
            kept.insert(i)
            recentTokens += seg.tokenCount
            recentFrames = framesIfAdded
        }
        let keyframeBudget = min(policy.maxKeyframeTokens, max(0, nonAnchorBudget - recentTokens))
        var keyframeTokens = 0, keyframeCount = 0
        for i in segments.indices.reversed() where !kept.contains(i) && segments[i].pinnedKeyframe {
            let seg = segments[i]
            guard keyframeTokens + seg.tokenCount <= keyframeBudget else { continue }
            kept.insert(i)
            keyframeTokens += seg.tokenCount
            keyframeCount += 1
        }
        return (kept, keyframeCount, recentFrames.count)
    }

    static func coalesce(_ ranges: [Range<Int>]) -> [Range<Int>] {
        let sorted = ranges.filter { !$0.isEmpty }.sorted { $0.lowerBound < $1.lowerBound }
        var merged: [Range<Int>] = []
        for range in sorted {
            if let last = merged.last, last.upperBound >= range.lowerBound {
                merged[merged.count - 1] = last.lowerBound ..< max(last.upperBound, range.upperBound)
            } else {
                merged.append(range)
            }
        }
        return merged
    }

    static func complement(of kept: [Range<Int>], in total: Int) -> [Range<Int>] {
        var evicted: [Range<Int>] = [], cursor = 0
        for span in kept {
            let clampedLow = max(cursor, min(total, span.lowerBound))
            let clampedHigh = max(clampedLow, min(total, span.upperBound))
            if clampedLow > cursor { evicted.append(cursor ..< clampedLow) }
            cursor = clampedHigh
        }
        if cursor < total { evicted.append(cursor ..< total) }
        return evicted
    }
}

public final class LumineSASHKVCache: KVCache {
    public let policy: LumineSASHPolicy
    public private(set) var planner: LumineSASHPlanner
    public private(set) var lastCompaction: LumineSASHCompactionPlan?
    private let exact: KVCacheSimple

    public init(policy: LumineSASHPolicy) {
        self.policy = policy
        self.planner = LumineSASHPlanner(policy: policy)
        self.exact = KVCacheSimple()
    }

    private init(source: LumineSASHKVCache, exact: KVCacheSimple) {
        self.policy = source.policy
        self.planner = source.planner
        self.lastCompaction = source.lastCompaction
        self.exact = exact
    }

    public static func replacingFullAttention(_ caches: [any KVCache], policy: LumineSASHPolicy) -> [any KVCache] {
        caches.map { type(of: $0) == KVCacheSimple.self ? LumineSASHKVCache(policy: policy) : $0 }
    }

    public var storedCount: Int { exact.offset }
    public var evictedCount: Int { planner.totalEvictedTokens }
    public var offset: Int { storedCount + evictedCount }
    public var maxSize: Int? { policy.highWatermarkTokens }
    public var isTrimmable: Bool { evictedCount == 0 }

    public func innerState() -> [MLXArray] { exact.innerState() }

    public var state: [MLXArray] {
        get { exact.state }
        set { preconditionFailure("LumineSASHKVCache is never restored from a serialized prompt cache") }
    }

    public var metaState: [String] {
        get {
            [
                policy.anchorTokenLimit, policy.highWatermarkTokens, policy.targetResidentTokens,
                planner.totalEvictedTokens, planner.compactionCount,
            ].map(String.init)
        }
        set { preconditionFailure("LumineSASHKVCache is never restored from a serialized prompt cache") }
    }

    public func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        let stored = exact.update(keys: keys, values: values)
        if let plan = recordAutomaticArrival(tokens: keys.dim(2)) {
            applyCompaction(plan)
        }
        return stored
    }

    public func ingestAnchor(keys: MLXArray, values: MLXArray) throws(BasaltError) -> (MLXArray, MLXArray) {
        let tokens = keys.dim(2)
        try planner.appendAnchor(tokens: tokens)
        return exact.update(keys: keys, values: values)
    }

    public func ingestFrame(
        keys: MLXArray,
        values: MLXArray,
        timestampSeconds: Double,
        isKeyframe: Bool? = nil
    ) throws(BasaltError) -> (keys: MLXArray, values: MLXArray, compaction: LumineSASHCompactionPlan?) {
        var nextPlanner = planner
        let plan = try nextPlanner.appendFrame(tokens: keys.dim(2), timestampSeconds: timestampSeconds, isKeyframe: isKeyframe)
        let stored = exact.update(keys: keys, values: values)
        planner = nextPlanner
        if let plan { applyCompaction(plan) }
        return (stored.0, stored.1, plan)
    }

    public func ingestAction(
        keys: MLXArray,
        values: MLXArray,
        timestampSeconds: Double,
        frameIndex: Int? = nil
    ) throws(BasaltError) -> (keys: MLXArray, values: MLXArray, compaction: LumineSASHCompactionPlan?) {
        var nextPlanner = planner
        let plan = try nextPlanner.appendAction(tokens: keys.dim(2), timestampSeconds: timestampSeconds, frameIndex: frameIndex)
        let stored = exact.update(keys: keys, values: values)
        planner = nextPlanner
        if let plan { applyCompaction(plan) }
        return (stored.0, stored.1, plan)
    }

    @discardableResult
    public func trim(_ n: Int) -> Int {
        let anchorCount = planner.segments.filter { $0.kind == .anchor }.reduce(0) { $0 + $1.tokenCount }
        let trimmable = evictedCount == 0 ? storedCount : max(0, storedCount - anchorCount)
        let removed = exact.trim(min(max(0, n), trimmable))
        _ = planner.trimTrailing(tokens: removed)
        return removed
    }

    public func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
        if n == 1 { return .none }
        if returnArray || windowSize.map({ n > $0 }) == true {
            return .array(createCausalMask(n: n, offset: storedCount, windowSize: windowSize))
        }
        return .causal
    }

    public func copy() -> any KVCache {
        guard let exactCopy = exact.copy() as? KVCacheSimple else {
            return LumineSASHKVCache(source: self, exact: KVCacheSimple())
        }
        return LumineSASHKVCache(source: self, exact: exactCopy)
    }

    private func recordAutomaticArrival(tokens: Int) -> LumineSASHCompactionPlan? {
        guard tokens > 0 else { return nil }
        if planner.segments.isEmpty, policy.anchorTokenLimit > 0 {
            let anchorPart = min(tokens, policy.anchorTokenLimit)
            _ = try? planner.appendAnchor(tokens: anchorPart)
            let remainder = tokens - anchorPart
            guard remainder > 0 else { return nil }
            return try? planner.appendFrame(tokens: remainder, timestampSeconds: 0)
        } else if tokens == 1 {
            let ts = Double(planner.totalLogicalTokens) * LumineCadence.standard.actionStepSeconds
            return try? planner.appendAction(tokens: 1, timestampSeconds: ts)
        } else {
            let ts = Double(planner.segments.filter { $0.kind == .frame || $0.kind == .keyframe }.count) * LumineCadence.standard.frameDurationSeconds
            return try? planner.appendFrame(tokens: tokens, timestampSeconds: ts)
        }
    }

    private func applyCompaction(_ plan: LumineSASHCompactionPlan) {
        lastCompaction = plan
        let tokens = exact.state
        guard tokens.count >= 2 else { return }
        if plan.postCompactionTokens == 0 {
            _ = exact.trim(exact.offset)
            return
        }
        exact.state = tokens.map { tensor in
            let slices = plan.keptResidentSpans.map { tensor[.ellipsis, $0, 0...] }
            return slices.count == 1 ? slices[0] : concatenated(slices, axis: 2)
        }
        eval(exact.innerState())
    }
}
